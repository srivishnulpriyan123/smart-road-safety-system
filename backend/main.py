"""FastAPI backend for the Smart Road Safety System (Stages 8.4, 8.5 & 8.6).

Run with:
    uvicorn backend.main:app --host 0.0.0.0 --port 8000
"""

from pathlib import Path
from typing import Any, List, Optional
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from backend.schemas import (
    AuditLogResponse,
    AuthTokenResponse,
    HazardCreateRequest,
    HazardResponse,
    HazardStatusUpdateRequest,
    HealthResponse,
    LoginRequest,
    NearbyHazardResponse,
    RegisterRequest,
    RoleUpdateRequest,
    UserResponse,
    VideoJobResponse,
)
from src.config import (
    ACTIVE_ALERT_STATUSES,
    ALERT_CAUTION_RADIUS_M,
    ALERT_HIGH_RADIUS_M,
    ALERT_WARNING_RADIUS_M,
    API_AUTH_RATE_LIMIT,
    API_MAX_REQUEST_MB,
    API_RATE_LIMIT,
    APP_ENV,
    CORS_ORIGINS,
    DATABASE_URL,
    FORCE_HTTPS,
    JOB_VIDEOS_DIR,
    MAX_IMAGE_SIZE_MB,
    MAX_VIDEO_UPLOAD_MB,
    REDIS_URL,
    ROLE_ADMIN,
    ROLE_CITIZEN,
    ROLE_MODERATOR,
    STORAGE_BACKEND,
    SUPPORTED_VIDEO_EXTENSIONS,
    ensure_directories,
)
from src.geo_utils import find_nearby_hazards
from src.repository import (
    AuditLogRepository,
    DatabaseManager,
    HazardRepository,
    RepositoryValidationError,
    UserRepository,
    VideoJobRepository,
)
from src.security import (
    AuthorizationError,
    RevocationStoreUnavailableError,
    SecurityError,
    TokenRevocationStore,
    can_moderate,
    create_access_token,
    decode_access_token,
    hash_password,
    public_hazard_view,
    require_role,
    validate_email,
    verify_password,
)
from src.storage import StorageProvider, StorageValidationError, get_storage_provider
from src.worker import enqueue_video_job, worker_health_status


def create_app(
    database_url: str = DATABASE_URL,
    storage_provider: Optional[StorageProvider] = None,
    enable_rate_limiting: bool = True,
    allow_worker_fallback: Optional[bool] = None,
    redis_url: str = REDIS_URL,
    redis_client: Optional[Any] = None,
    fail_closed_revocation: Optional[bool] = None,
    app_env: Optional[str] = None,
) -> FastAPI:
    """Application factory creating an isolated FastAPI instance."""
    ensure_directories()
    JOB_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    effective_env = (app_env or APP_ENV or "development").strip().lower()
    is_production = effective_env == "production"
    worker_fallback = (not is_production) if allow_worker_fallback is None else bool(allow_worker_fallback)
    fail_closed = is_production if fail_closed_revocation is None else bool(fail_closed_revocation)

    db_manager = DatabaseManager(database_url)
    db_manager.create_schema()
    hazards_repo = HazardRepository(db_manager)
    users_repo = UserRepository(db_manager)
    audit_repo = AuditLogRepository(db_manager)
    jobs_repo = VideoJobRepository(db_manager)
    storage = storage_provider or get_storage_provider()
    revocation_store = TokenRevocationStore(
        redis_url=redis_url,
        redis_client=redis_client,
        fail_closed=fail_closed,
    )

    limiter = Limiter(key_func=get_remote_address, enabled=enable_rate_limiting)

    api = FastAPI(
        title="Smart Road Safety System API",
        version="8.0.0",
        description="Multi-user backend for citizen hazards, RBAC, rider alerts & async AI jobs.",
    )
    api.state.limiter = limiter
    api.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    # Store dependencies on app.state for easy inspection in tests.
    api.state.db_manager = db_manager
    api.state.storage = storage
    api.state.revocation_store = revocation_store

    api.add_middleware(
        CORSMiddleware,
        allow_origins=list(CORS_ORIGINS),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @api.middleware("http")
    async def security_and_size_middleware(request: Request, call_next):
        max_bytes = int(float(API_MAX_REQUEST_MB) * 1024 * 1024)
        content_len = request.headers.get("content-length")
        if content_len and content_len.isdigit() and int(content_len) > max_bytes:
            return JSONResponse(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                content={"detail": f"Request exceeds maximum size limit ({API_MAX_REQUEST_MB:.0f} MB)."},
            )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if FORCE_HTTPS:
            response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
        return response

    def _extract_bearer(authorization: Optional[str]) -> str:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid Authorization Bearer token.",
            )
        return authorization.split(" ", 1)[1].strip()

    def get_current_user(authorization: Optional[str] = Header(default=None)) -> dict:
        token = _extract_bearer(authorization)
        try:
            payload = decode_access_token(token)
        except SecurityError as exc:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc
        jti = str(payload.get("jti") or "")
        try:
            if jti and revocation_store.is_revoked(jti):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Token has been revoked. Please log in again.",
                )
        except RevocationStoreUnavailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Authentication revocation service temporarily unavailable.",
            ) from exc
        try:
            user_id = int(payload["sub"])
            exp_ts = int(payload["exp"])
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Malformed authentication token claims.",
            ) from exc
        user = users_repo.get(user_id)
        if user is None or not user.get("is_active"):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User account inactive or missing.")
        user["_jti"] = jti
        user["_exp"] = exp_ts
        return user

    def get_optional_user(authorization: Optional[str] = Header(default=None)) -> Optional[dict]:
        if not authorization:
            return None
        try:
            return get_current_user(authorization)
        except HTTPException as exc:
            if exc.status_code == status.HTTP_503_SERVICE_UNAVAILABLE:
                raise
            return None

    # ---------------------- Health Endpoints ----------------------
    @api.get("/healthz", response_model=HealthResponse, tags=["Health"])
    def healthz():
        return HealthResponse(status="ok")

    @api.get("/readyz", response_model=HealthResponse, tags=["Health"])
    def readyz():
        db_ok = db_manager.ping()
        if not db_ok:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Database unreachable.")
        worker_info = worker_health_status(redis_url=redis_url)
        revocation_ok = revocation_store.ping()
        worker_info["revocation_store_ok"] = revocation_ok
        if fail_closed and not revocation_ok:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Redis revocation store unreachable.",
            )
        return HealthResponse(
            status="ready",
            database=db_ok,
            storage_backend=STORAGE_BACKEND,
            worker=worker_info,
        )

    # ---------------------- Auth Endpoints ----------------------
    @api.post("/api/auth/register", response_model=AuthTokenResponse, status_code=201, tags=["Auth"])
    @limiter.limit(API_AUTH_RATE_LIMIT)
    def register(request: Request, body: RegisterRequest):
        if body.password != body.confirm_password:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Password and confirmation password do not match.",
            )
        try:
            email = validate_email(body.email)
            pw_hash = hash_password(body.password)
            # First account registered in an empty DB becomes admin for clean bootstrap.
            # All subsequent public registrations always receive Citizen.
            role = ROLE_ADMIN if len(users_repo.list()) == 0 else ROLE_CITIZEN
            user = users_repo.create(email=email, full_name=body.full_name, password_hash=pw_hash, role=role)
        except (SecurityError, RepositoryValidationError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        audit_repo.record("user_register", user_id=int(user["id"]), record_type="user", record_id=user["id"], details=f"role={role}")
        token = create_access_token(int(user["id"]), str(user["email"]), str(user["role"]))
        return AuthTokenResponse(access_token=token, user=UserResponse(**user))

    @api.post("/api/auth/login", response_model=AuthTokenResponse, tags=["Auth"])
    @limiter.limit(API_AUTH_RATE_LIMIT)
    def login(request: Request, body: LoginRequest):
        email = str(body.email or "").strip().lower()
        user = users_repo.get_by_email(email, include_hash=True)
        if user is None or not verify_password(body.password, str(user.get("password_hash") or "")):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")
        if not user.get("is_active"):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account is disabled.")
        user.pop("password_hash", None)
        audit_repo.record("user_login", user_id=int(user["id"]), record_type="user", record_id=user["id"])
        token = create_access_token(int(user["id"]), str(user["email"]), str(user["role"]))
        return AuthTokenResponse(access_token=token, user=UserResponse(**user))

    @api.post("/api/auth/logout", tags=["Auth"])
    def logout(current_user: dict = Depends(get_current_user)):
        jti = str(current_user.get("_jti") or "")
        exp_ts = current_user.get("_exp")
        if jti:
            try:
                revocation_store.revoke(jti, exp_timestamp=int(exp_ts) if exp_ts is not None else None)
            except RevocationStoreUnavailableError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Token revocation service temporarily unavailable.",
                ) from exc
        audit_repo.record("user_logout", user_id=int(current_user["id"]), record_type="user", record_id=current_user["id"])
        return {"detail": "Logged out successfully."}

    @api.get("/api/auth/me", response_model=UserResponse, tags=["Auth"])
    def get_me(current_user: dict = Depends(get_current_user)):
        return UserResponse(**current_user)

    # ---------------------- Admin & Audit Endpoints ----------------------
    @api.get("/api/admin/users", response_model=List[UserResponse], tags=["Admin"])
    def list_users(current_user: dict = Depends(get_current_user)):
        try:
            require_role(str(current_user["role"]), (ROLE_ADMIN,))
        except AuthorizationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        return [UserResponse(**u) for u in users_repo.list()]

    @api.patch("/api/admin/users/{user_id}/role", response_model=UserResponse, tags=["Admin"])
    def change_user_role(user_id: int, body: RoleUpdateRequest, current_user: dict = Depends(get_current_user)):
        try:
            require_role(str(current_user["role"]), (ROLE_ADMIN,))
            res = users_repo.update_role(user_id, body.role)
        except AuthorizationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except RepositoryValidationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        if res is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
        prev_role, updated_user = res
        audit_repo.record(
            "user_role_update",
            user_id=int(current_user["id"]),
            record_type="user",
            record_id=user_id,
            previous_status=prev_role,
            new_status=body.role,
        )
        return UserResponse(**updated_user)

    @api.get("/api/admin/audit-logs", response_model=List[AuditLogResponse], tags=["Admin"])
    def list_audit_logs(limit: int = Query(100, ge=1, le=500), current_user: dict = Depends(get_current_user)):
        try:
            require_role(str(current_user["role"]), (ROLE_ADMIN,))
        except AuthorizationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        return [AuditLogResponse(**row) for row in audit_repo.list(limit=limit)]

    # ---------------------- Hazard Endpoints ----------------------
    # Declared BEFORE /api/hazards/{hazard_id} so static paths match first!
    @api.get("/api/hazards/counts", tags=["Hazards"])
    @limiter.limit(API_RATE_LIMIT)
    def get_hazard_counts(request: Request):
        return hazards_repo.counts()

    @api.get("/api/hazards/nearby", response_model=List[NearbyHazardResponse], tags=["Rider Alerts"])
    @limiter.limit(API_RATE_LIMIT)
    def get_nearby_hazards(
        request: Request,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
        high_radius_m: float = Query(ALERT_HIGH_RADIUS_M, ge=10.0, le=5000.0),
        warning_radius_m: float = Query(ALERT_WARNING_RADIUS_M, ge=10.0, le=5000.0),
        caution_radius_m: float = Query(ALERT_CAUTION_RADIUS_M, ge=10.0, le=10000.0),
        viewer: Optional[dict] = Depends(get_optional_user),
    ):
        reports = hazards_repo.list(limit=1000)
        nearby = find_nearby_hazards(
            rider_lat=lat,
            rider_lon=lon,
            reports=reports,
            high_radius_m=high_radius_m,
            warning_radius_m=max(high_radius_m, warning_radius_m),
            caution_radius_m=max(high_radius_m, warning_radius_m, caution_radius_m),
            included_statuses=ACTIVE_ALERT_STATUSES,
        )
        viewer_role = str(viewer["role"]) if viewer else None
        return [NearbyHazardResponse(**public_hazard_view(h, viewer_role=viewer_role)) for h in nearby]

    @api.post("/api/hazards", response_model=HazardResponse, status_code=201, tags=["Hazards"])
    @limiter.limit(API_RATE_LIMIT)
    def create_hazard(
        request: Request,
        body: HazardCreateRequest,
        current_user: dict = Depends(get_current_user),
    ):
        if (body.latitude is None) != (body.longitude is None):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide both latitude and longitude, or leave both blank.",
            )
        try:
            created = hazards_repo.create(
                hazard_type=body.hazard_type,
                title=body.title,
                description=body.description,
                latitude=body.latitude,
                longitude=body.longitude,
                location_text=body.location_text,
                severity=body.severity,
                reported_at=body.reported_at,
                reported_by_user_id=int(current_user["id"]),
            )
        except RepositoryValidationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        audit_repo.record(
            "hazard_create",
            user_id=int(current_user["id"]),
            record_type="hazard",
            record_id=created["id"],
            new_status=str(created["status"]),
        )
        return HazardResponse(**created)

    @api.get("/api/hazards", response_model=List[HazardResponse], tags=["Hazards"])
    @limiter.limit(API_RATE_LIMIT)
    def list_hazards(
        request: Request,
        category: Optional[str] = Query(default=None),
        status_filter: Optional[str] = Query(default=None, alias="status"),
        mask_coords: bool = Query(default=False),
        viewer: Optional[dict] = Depends(get_optional_user),
    ):
        rows = hazards_repo.list(category=category, status=status_filter)
        viewer_role = str(viewer["role"]) if viewer else None
        return [
            HazardResponse(**public_hazard_view(r, viewer_role=viewer_role, mask_exact_coords=mask_coords))
            for r in rows
        ]

    @api.get("/api/hazards/{hazard_id}", response_model=HazardResponse, tags=["Hazards"])
    def get_hazard(
        hazard_id: int,
        mask_coords: bool = Query(default=False),
        viewer: Optional[dict] = Depends(get_optional_user),
    ):
        row = hazards_repo.get(hazard_id)
        if row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Hazard report not found.")
        viewer_role = str(viewer["role"]) if viewer else None
        return HazardResponse(**public_hazard_view(row, viewer_role=viewer_role, mask_exact_coords=mask_coords))

    @api.post("/api/hazards/{hazard_id}/photo", response_model=HazardResponse, tags=["Hazards"])
    def upload_hazard_photo(
        hazard_id: int,
        file: UploadFile = File(...),
        current_user: dict = Depends(get_current_user),
    ):
        row = hazards_repo.get(hazard_id)
        if row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Hazard report not found.")
        if row.get("reported_by_user_id") != int(current_user["id"]) and not can_moderate(str(current_user["role"])):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Not authorized to modify this report's photo.")
        try:
            max_img_bytes = int(float(MAX_IMAGE_SIZE_MB) * 1024 * 1024)
            raw = file.file.read(max_img_bytes + 1)
            if len(raw) > max_img_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"Image file exceeds maximum allowed size ({MAX_IMAGE_SIZE_MB:.0f} MB).",
                )
            key = storage.upload_image(raw, file.filename or "upload.jpg")
            updated = hazards_repo.attach_photo(hazard_id, key)
        except HTTPException:
            raise
        except (StorageValidationError, RepositoryValidationError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        audit_repo.record(
            "hazard_photo_upload",
            user_id=int(current_user["id"]),
            record_type="hazard",
            record_id=hazard_id,
            details=f"key={key}",
        )
        return HazardResponse(**updated)

    @api.get("/api/hazards/{hazard_id}/photo", tags=["Hazards"])
    def get_hazard_photo(hazard_id: int):
        row = hazards_repo.get(hazard_id)
        if row is None or not row.get("photo_path"):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Photo not found.")
        key = str(row["photo_path"])
        data = storage.get_image_bytes(key)
        if data is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Stored image unavailable.")
        media_type = "image/png" if key.lower().endswith(".png") else "image/jpeg"
        return Response(
            content=data,
            media_type=media_type,
            headers={"Cache-Control": "private, max-age=300"},
        )

    @api.get("/api/hazards/{hazard_id}/photo-url", tags=["Hazards"])
    def get_hazard_photo_url(hazard_id: int):
        row = hazards_repo.get(hazard_id)
        if row is None or not row.get("photo_path"):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Photo not found.")
        key = str(row["photo_path"])
        url = storage.get_download_url(key)
        return {"hazard_id": hazard_id, "key": key, "presigned_url": url}

    @api.patch("/api/hazards/{hazard_id}/status", response_model=HazardResponse, tags=["Hazards"])
    def update_status(
        hazard_id: int,
        body: HazardStatusUpdateRequest,
        current_user: dict = Depends(get_current_user),
    ):
        try:
            require_role(str(current_user["role"]), (ROLE_MODERATOR, ROLE_ADMIN))
            result = hazards_repo.update_status(hazard_id, body.status)
        except AuthorizationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except RepositoryValidationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        if result is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Hazard report not found.")
        prev_status, updated = result
        audit_repo.record(
            "hazard_status_update",
            user_id=int(current_user["id"]),
            record_type="hazard",
            record_id=hazard_id,
            previous_status=prev_status,
            new_status=body.status,
        )
        return HazardResponse(**updated)

    @api.delete("/api/hazards/{hazard_id}", tags=["Hazards"])
    def delete_hazard(
        hazard_id: int,
        current_user: dict = Depends(get_current_user),
    ):
        try:
            require_role(str(current_user["role"]), (ROLE_MODERATOR, ROLE_ADMIN))
        except AuthorizationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        removed = hazards_repo.delete(hazard_id)
        if removed is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Hazard report not found.")
        if removed.get("photo_path"):
            storage.delete_object(str(removed["photo_path"]))
        audit_repo.record(
            "hazard_delete",
            user_id=int(current_user["id"]),
            record_type="hazard",
            record_id=hazard_id,
            previous_status=str(removed.get("status") or ""),
        )
        return {"detail": f"Hazard #{hazard_id} deleted."}

    # ---------------------- Async AI Video Jobs (Stage 8.6) ----------------------
    @api.post("/api/jobs", response_model=VideoJobResponse, status_code=202, tags=["Video Jobs"])
    @limiter.limit(API_RATE_LIMIT)
    def submit_video_job(
        request: Request,
        file: UploadFile = File(...),
        frame_step: int = Query(2, ge=1, le=10),
        conf_threshold: float = Query(0.25, ge=0.10, le=0.90),
        current_user: dict = Depends(get_current_user),
    ):
        suffix = Path(str(file.filename or "")).suffix.lower()
        allowed = {f".{ext}" for ext in SUPPORTED_VIDEO_EXTENSIONS}
        if suffix not in allowed:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported video format '{suffix}'. Allowed: {', '.join(SUPPORTED_VIDEO_EXTENSIONS)}.",
            )
        max_bytes = int(float(MAX_VIDEO_UPLOAD_MB) * 1024 * 1024)
        raw = file.file.read(max_bytes + 1)
        if not raw:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded video is empty.")
        if len(raw) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Video exceeds limit ({MAX_VIDEO_UPLOAD_MB:.0f} MB).",
            )

        staged_path = JOB_VIDEOS_DIR / f"srs_job_{uuid4().hex}{suffix}"
        staged_path.write_bytes(raw)
        try:
            job = enqueue_video_job(
                video_path=staged_path,
                filename=Path(str(file.filename or staged_path.name)).name,
                database_url=database_url,
                owner_user_id=int(current_user["id"]),
                frame_step=frame_step,
                conf_threshold=conf_threshold,
                redis_url=redis_url,
                allow_local_fallback=worker_fallback,
            )
        except Exception as exc:
            if staged_path.exists():
                staged_path.unlink(missing_ok=True)
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

        audit_repo.record(
            "video_job_submit",
            user_id=int(current_user["id"]),
            record_type="video_job",
            record_id=job["id"],
        )
        return VideoJobResponse(**job)

    @api.get("/api/jobs", response_model=List[VideoJobResponse], tags=["Video Jobs"])
    def list_jobs(current_user: dict = Depends(get_current_user)):
        owner_filter = None if can_moderate(str(current_user["role"])) else int(current_user["id"])
        return [VideoJobResponse(**j) for j in jobs_repo.list(owner_user_id=owner_filter)]

    @api.get("/api/jobs/{job_id}", response_model=VideoJobResponse, tags=["Video Jobs"])
    def get_job(job_id: str, current_user: dict = Depends(get_current_user)):
        job = jobs_repo.get(job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        if job.get("owner_user_id") != int(current_user["id"]) and not can_moderate(str(current_user["role"])):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Not authorized to view this job.")
        return VideoJobResponse(**job)

    @api.delete("/api/jobs/{job_id}", tags=["Video Jobs"])
    def delete_job(job_id: str, current_user: dict = Depends(get_current_user)):
        job = jobs_repo.get(job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        if job.get("owner_user_id") != int(current_user["id"]) and not can_moderate(str(current_user["role"])):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Not authorized to delete this job.")
        jobs_repo.delete(job_id)
        audit_repo.record(
            "video_job_delete",
            user_id=int(current_user["id"]),
            record_type="video_job",
            record_id=job_id,
        )
        return {"detail": f"Job {job_id} deleted."}

    return api


app = create_app()
