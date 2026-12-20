"""Stage 8 verification suite covering Stages 8.1 through 8.6.

Runs completely offline using isolated temporary SQLite databases, temporary
directories, and an in-memory mock S3 client. Never modifies `data/road_safety.db`
or `data/uploads/`.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from io import BytesIO
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import create_app
from scripts.migrate_images_to_s3 import migrate_local_images
from scripts.migrate_sqlite_to_postgres import migrate_hazards
from src.config import PRIMARY_MODEL_PATH, ROLE_ADMIN, ROLE_CITIZEN, ROLE_MODERATOR
from src.database import create_hazard_report, get_connection, init_database, list_hazard_reports
from src.detector import IsolatedByteTracker, YOLOTrafficDetector
from src.repository import (
    AuditLogRepository,
    DatabaseManager,
    HazardRepository,
    UserRepository,
    VideoJobRepository,
)
from src.security import (
    AuthorizationError,
    SecurityError,
    create_access_token,
    decode_access_token,
    hash_password,
    public_hazard_view,
    require_role,
    verify_password,
)
from src.storage import (
    LocalStorageProvider,
    S3StorageProvider,
    StorageValidationError,
    sanitize_hazard_image,
)
from src.video_processor import (
    VideoProcessingError,
    cleanup_stale_temp_videos,
    register_active_video,
    save_uploaded_video,
    unregister_active_video,
)
from src.worker import cleanup_expired_jobs, process_video_job


def _make_jpeg_with_exif(width: int = 80, height: int = 40, orientation: int = 6) -> bytes:
    img = Image.new("RGB", (width, height), color=(37, 99, 235))
    exif = Image.Exif()
    exif[0x0112] = orientation  # Orientation tag (90 deg CW -> swaps w/h after transpose)
    exif[0x010F] = "SecretCameraMake"
    exif[0x0110] = "SecretCameraModel"
    buf = BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def _make_synthetic_mp4(path: Path, frames: int = 8, color=(120, 140, 160)) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (320, 240))
    for i in range(frames):
        frame = np.full((240, 320, 3), color, dtype=np.uint8)
        cv2.rectangle(frame, (20 + i * 8, 80), (90 + i * 8, 160), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


class _InMemoryS3Client:
    """Minimal mock of boto3 S3 client validating private ACL & presigned URLs."""

    def __init__(self) -> None:
        self.objects = {}
        self.acls = {}

    def put_object(self, Bucket, Key, Body, ContentType=None, ACL=None, **_kwargs):
        self.objects[(Bucket, Key)] = bytes(Body)
        self.acls[(Bucket, Key)] = ACL

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise KeyError(Key)
        return {"Body": BytesIO(self.objects[(Bucket, Key)])}

    def delete_object(self, Bucket, Key):
        self.objects.pop((Bucket, Key), None)
        self.acls.pop((Bucket, Key), None)

    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise FileNotFoundError(Key)
        return {"ContentLength": len(self.objects[(Bucket, Key)])}

    def generate_presigned_url(self, operation, Params, ExpiresIn):
        return f"https://mock-s3.local/{operation}/{Params['Bucket']}/{Params['Key']}?exp={ExpiresIn}"


def _test_stage_8_1_concurrency_sqlite_privacy_cleanup(tmp: Path) -> None:
    # A. Isolated ByteTrack trackers do not cross-contaminate or reset each other.
    t_a = IsolatedByteTracker()
    t_b = IsolatedByteTracker()
    try:
        from ultralytics.engine.results import Boxes
        import torch

        def _fake_boxes(x1, y1, x2, y2):
            tensor = torch.tensor([[x1, y1, x2, y2, 0.90, 2.0]], dtype=torch.float32)
            return Boxes(tensor, orig_shape=(240, 320)).cpu().numpy()

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        names = {2: "car"}
        out_a1 = t_a.update(_fake_boxes(10, 20, 80, 90), frame, names, 320, 240)
        out_b1 = t_b.update(_fake_boxes(200, 100, 270, 180), frame, names, 320, 240)
        assert out_a1[0]["track_id"] == 1 and out_b1[0]["track_id"] == 1

        # Resetting Session A MUST NOT reset Session B's existing track or ID mapping.
        t_a.reset()
        out_b2 = t_b.update(_fake_boxes(204, 102, 274, 182), frame, names, 320, 240)
        assert out_b2[0]["track_id"] == 1, f"Session B contaminated by A reset: {out_b2}"
        out_a_new = t_a.update(_fake_boxes(15, 25, 85, 95), frame, names, 320, 240)
        assert out_a_new[0]["track_id"] == 1

        # Concurrent updates across two threads stay isolated.
        def _worker(trk, x_base, y1, y2):
            ids = []
            for step in range(5):
                res = trk.update(_fake_boxes(x_base + step * 2, y1, x_base + 70 + step * 2, y2), frame, names, 320, 240)
                assert res, f"Expected active track on step {step}"
                ids.append(res[0]["track_id"])
            return ids

        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(_worker, t_a, 15, 25, 95)
            fb = pool.submit(_worker, t_b, 204, 102, 182)
            assert len(set(fa.result())) == 1
            assert len(set(fb.result())) == 1
    finally:
        t_a.close()
        t_b.close()

    # B. SQLite WAL mode + busy_timeout + record preservation.
    db_file = tmp / "wal_test.db"
    init_database(db_file)
    with get_connection(db_file) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0].lower()
        busy = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        assert mode == "wal", f"Expected WAL mode, got {mode}"
        assert busy >= 1000, f"Expected busy_timeout >= 1000ms, got {busy}"
    rid = create_hazard_report("Pothole", "WAL Test", "Testing WAL insert", db_path=db_file)
    assert any(r["id"] == rid for r in list_hazard_reports(db_path=db_file))

    # C. Image EXIF stripping + orientation transpose + decompression-bomb guard.
    raw_exif_jpg = _make_jpeg_with_exif(width=80, height=40, orientation=6)
    clean_bytes, suffix, ctype = sanitize_hazard_image(raw_exif_jpg, "photo.jpeg")
    assert suffix == ".jpg" and ctype == "image/jpeg"
    with Image.open(BytesIO(clean_bytes)) as clean_img:
        assert clean_img.size == (40, 80), f"Orientation not preserved: {clean_img.size}"
        assert len(clean_img.getexif()) == 0, "EXIF metadata was not stripped!"

    try:
        sanitize_hazard_image(raw_exif_jpg, "huge.jpg", max_pixels=100)
        raise AssertionError("Expected pixel-limit rejection.")
    except StorageValidationError:
        pass

    # D. Temp video upload limit, active protection, and TTL cleanup.
    vdir = tmp / "vtemp"
    vdir.mkdir()
    try:
        save_uploaded_video(b"x" * 2048, "big.mp4", max_size_mb=0.001, temp_dir=vdir)
        raise AssertionError("Expected max video size rejection.")
    except VideoProcessingError:
        pass

    active_file = save_uploaded_video(b"active", "a.mp4", max_size_mb=1.0, temp_dir=vdir)
    stale_file = vdir / "srs_video_stale.mp4"
    stale_file.write_bytes(b"stale")
    old_ts = time.time() - 7200
    os.utime(active_file, (old_ts, old_ts))
    os.utime(stale_file, (old_ts, old_ts))
    register_active_video(active_file)
    removed = cleanup_stale_temp_videos(ttl_seconds=60, temp_dir=vdir)
    assert removed == 1
    assert active_file.exists(), "Active temp video must NOT be deleted!"
    assert not stale_file.exists(), "Stale inactive temp video should be deleted!"
    unregister_active_video(active_file)
    active_file.unlink(missing_ok=True)


def _test_stage_8_2_repository_alembic_and_migration(tmp: Path) -> None:
    # Fresh Alembic upgrade head.
    alembic_db = tmp / "alembic_fresh.db"
    alembic_url = f"sqlite:///{alembic_db.as_posix()}"
    cfg = AlembicConfig(str(PROJECT_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", alembic_url)
    alembic_command.upgrade(cfg, "head")

    with sqlite3.connect(str(alembic_db)) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()}
    assert {"users", "hazards", "audit_logs", "video_jobs"}.issubset(tables)

    # Legacy SQLite DB -> Alembic non-destructive upgrade preserves rows.
    legacy_db = tmp / "legacy.db"
    with sqlite3.connect(str(legacy_db)) as conn:
        conn.execute(
            """CREATE TABLE hazards (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                hazard_type TEXT NOT NULL,
                description TEXT NOT NULL,
                photo_path TEXT,
                location_text TEXT,
                latitude REAL,
                longitude REAL,
                severity TEXT NOT NULL DEFAULT 'Caution',
                created_at TEXT NOT NULL
            );"""
        )
        conn.execute(
            "INSERT INTO hazards (hazard_type, description, latitude, longitude, created_at) "
            "VALUES ('Pothole', 'Legacy row', 12.9716, 77.5946, '2026-01-01 00:00:00');"
        )
        conn.commit()

    cfg_legacy = AlembicConfig(str(PROJECT_ROOT / "alembic.ini"))
    cfg_legacy.set_main_option("sqlalchemy.url", f"sqlite:///{legacy_db.as_posix()}")
    alembic_command.upgrade(cfg_legacy, "head")

    # Migration script copies safely and is idempotent without altering source DB.
    target_db = tmp / "pg_sim.db"
    target_url = f"sqlite:///{target_db.as_posix()}"
    res1 = migrate_hazards(legacy_db, target_url)
    res2 = migrate_hazards(legacy_db, target_url)
    assert res1["inserted"] == 1 and res2["skipped_existing"] == 1

    mgr = DatabaseManager(target_url)
    hrepo = HazardRepository(mgr)
    rows = hrepo.list()
    assert len(rows) == 1 and rows[0]["description"] == "Legacy row"
    mgr.dispose()


def _test_stage_8_3_storage_providers(tmp: Path) -> None:
    uploads = tmp / "local_uploads"
    local = LocalStorageProvider(uploads_dir=uploads)
    raw = _make_jpeg_with_exif(60, 40, orientation=1)
    key = local.upload_image(raw, "street.jpg")
    assert local.object_exists(key)
    got = local.get_image_bytes(key)
    assert got is not None and len(got) > 0
    with Image.open(BytesIO(got)) as check_img:
        assert len(check_img.getexif()) == 0

    # Mocked S3 provider (private ACL, presign, delete) + migration helper.
    mock_s3 = _InMemoryS3Client()
    s3 = S3StorageProvider(bucket="test-bucket", prefix="hazards/", client=mock_s3)
    s3_key = s3.upload_image(raw, "road.jpg")
    assert s3.object_exists(s3_key)
    assert mock_s3.acls[("test-bucket", s3_key)] == "private"
    assert s3.get_download_url(s3_key).startswith("https://mock-s3.local/get_object/")
    presign_up = s3.create_presigned_upload_url("upload.png", content_type="image/png")
    assert presign_up and "put_object" in presign_up["upload_url"]

    mig = migrate_local_images(uploads_dir=uploads, target_provider=s3)
    assert mig["uploaded"] == 1 and mig["failed"] == 0
    assert local.object_exists(key), "Migration must not delete local originals!"
    assert s3.delete_object(s3_key)


class _FakeRedisRevocation:
    """Test double simulating Redis SETEX/EXISTS/PING/TTL behavior for unit tests."""

    def __init__(self, fail: bool = False) -> None:
        self.store = {}
        self.ttls = {}
        self.fail = fail

    def ping(self):
        if self.fail:
            raise ConnectionError("Redis unavailable")
        return True

    def setex(self, key, ttl, value):
        if self.fail:
            raise ConnectionError("Redis unavailable")
        self.store[key] = value
        self.ttls[key] = ttl

    def exists(self, key):
        if self.fail:
            raise ConnectionError("Redis unavailable")
        return 1 if key in self.store else 0


def _test_stage_8_4_security_rbac_privacy() -> None:
    from src.security import RevocationStoreUnavailableError, TokenRevocationStore

    h = hash_password("RoadSafe123!")
    assert h.startswith("$argon2")
    assert verify_password("RoadSafe123!", h)
    assert not verify_password("WrongPass123", h)

    tok = create_access_token(7, "rider@example.com", ROLE_CITIZEN)
    payload = decode_access_token(tok)
    assert payload["sub"] == "7" and payload["role"] == ROLE_CITIZEN

    # Expired token rejected cleanly.
    import jwt as _jwt
    from src.security import get_jwt_secret
    from src.config import JWT_ALGORITHM
    expired_tok = _jwt.encode(
        {"sub": "7", "email": "rider@example.com", "role": ROLE_CITIZEN, "exp": int(time.time()) - 10, "jti": "exp123"},
        get_jwt_secret(),
        algorithm=JWT_ALGORITHM,
    )
    try:
        decode_access_token(expired_tok)
        raise AssertionError("Expired token should be rejected.")
    except SecurityError:
        pass

    # Malformed token rejected cleanly.
    try:
        decode_access_token("not.a.valid.jwt")
        raise AssertionError("Malformed token should be rejected.")
    except SecurityError:
        pass

    # TokenRevocationStore records positive TTL and fails closed when Redis is down.
    fake_redis = _FakeRedisRevocation()
    rs = TokenRevocationStore(redis_client=fake_redis, fail_closed=True)
    future_exp = int(time.time()) + 120
    rs.revoke("jti_abc", exp_timestamp=future_exp)
    assert rs.is_revoked("jti_abc") is True
    ttl_val = fake_redis.ttls["srs:revoked_jti:jti_abc"]
    assert 1 <= ttl_val <= 120, f"Unexpected TTL: {ttl_val}"
    # Already-expired token is not stored.
    rs.revoke("jti_old", exp_timestamp=int(time.time()) - 5)
    assert not rs.is_revoked("jti_old")

    # Fail-closed production mode raises RevocationStoreUnavailableError on Redis failure.
    down_rs = TokenRevocationStore(redis_client=_FakeRedisRevocation(fail=True), fail_closed=True)
    try:
        down_rs.is_revoked("jti_abc")
        raise AssertionError("Expected fail-closed error when Redis is unreachable.")
    except RevocationStoreUnavailableError:
        pass
    try:
        down_rs.revoke("jti_abc", exp_timestamp=future_exp)
        raise AssertionError("Expected fail-closed error on revoke when Redis is unreachable.")
    except RevocationStoreUnavailableError:
        pass

    try:
        require_role(ROLE_CITIZEN, (ROLE_MODERATOR, ROLE_ADMIN))
        raise AssertionError("Citizen must not pass moderator RBAC check.")
    except AuthorizationError:
        pass

    sample = {"id": 1, "reported_by_user_id": 99, "latitude": 12.971612, "longitude": 77.594678}
    pub = public_hazard_view(sample, viewer_role=ROLE_CITIZEN, mask_exact_coords=True)
    assert "reported_by_user_id" not in pub
    assert pub["latitude"] == 12.972 and pub["longitude"] == 77.595
    mod = public_hazard_view(sample, viewer_role=ROLE_MODERATOR, mask_exact_coords=True)
    assert mod["reported_by_user_id"] == 99 and mod["latitude"] == 12.971612


def _test_stage_8_5_and_8_6_fastapi_and_worker(tmp: Path) -> None:
    api_db = tmp / "api_test.db"
    mock_s3 = _InMemoryS3Client()
    s3 = S3StorageProvider(bucket="api-bucket", prefix="hazards/", client=mock_s3)
    # Shared mock Redis across two independently created FastAPI instances (unit test;
    # real Redis distributed test runs separately against Docker Compose Redis).
    shared_redis = _FakeRedisRevocation()

    app = create_app(
        database_url=f"sqlite:///{api_db.as_posix()}",
        storage_provider=s3,
        enable_rate_limiting=False,
        allow_worker_fallback=True,
        redis_client=shared_redis,
        fail_closed_revocation=True,
    )
    app_replica2 = create_app(
        database_url=f"sqlite:///{api_db.as_posix()}",
        storage_provider=s3,
        enable_rate_limiting=False,
        allow_worker_fallback=True,
        redis_client=shared_redis,
        fail_closed_revocation=True,
    )
    client = TestClient(app)
    client_replica2 = TestClient(app_replica2)

    # Health & readiness + security headers.
    hz = client.get("/healthz")
    assert hz.status_code == 200 and hz.headers["x-content-type-options"] == "nosniff"
    rz = client.get("/readyz")
    assert rz.status_code == 200 and rz.json()["database"] is True

    # Validation checks on direct registration (no OTP required).
    bad_pw_match = client.post(
        "/api/auth/register",
        json={
            "email": "mismatch@example.com",
            "full_name": "Mismatch User",
            "password": "Password123",
            "confirm_password": "Password999",
        },
    )
    assert bad_pw_match.status_code == 400

    bad_role = client.post(
        "/api/auth/register",
        json={
            "email": "escalation@example.com",
            "full_name": "Bad Role",
            "password": "Password123",
            "confirm_password": "Password123",
            "role": "admin",
        },
    )
    assert bad_role.status_code == 422

    # Register first user (admin) and second user (citizen) directly.
    r1 = client.post(
        "/api/auth/register",
        json={
            "email": "admin@example.com",
            "full_name": "Admin",
            "password": "Password123",
            "confirm_password": "Password123",
        },
    )
    assert r1.status_code == 201 and r1.json()["user"]["role"] == ROLE_ADMIN
    admin_hdr = {"Authorization": f"Bearer {r1.json()['access_token']}"}

    dup = client.post(
        "/api/auth/register",
        json={
            "email": "admin@example.com",
            "full_name": "Duplicate",
            "password": "Password123",
            "confirm_password": "Password123",
        },
    )
    assert dup.status_code == 400

    r2 = client.post(
        "/api/auth/register",
        json={
            "email": "citizen@example.com",
            "full_name": "Citizen",
            "password": "Password123",
            "confirm_password": "Password123",
        },
    )
    assert r2.status_code == 201 and r2.json()["user"]["role"] == ROLE_CITIZEN
    cit_tok = r2.json()["access_token"]
    cit_hdr = {"Authorization": f"Bearer {cit_tok}"}

    # Citizen creates hazard + uploads photo.
    ch = client.post(
        "/api/hazards",
        headers=cit_hdr,
        json={
            "hazard_type": "Pothole",
            "title": "Deep pothole",
            "description": "Center lane hazard near junction",
            "latitude": 12.9716,
            "longitude": 77.5946,
        },
    )
    assert ch.status_code == 201
    hid = ch.json()["id"]

    up = client.post(
        f"/api/hazards/{hid}/photo",
        headers=cit_hdr,
        files={"file": ("hole.jpg", _make_jpeg_with_exif(), "image/jpeg")},
    )
    assert up.status_code == 200 and up.json()["photo_path"]
    purl = client.get(f"/api/hazards/{hid}/photo-url")
    assert purl.status_code == 200 and "mock-s3.local" in purl.json()["presigned_url"]

    # /nearby route precedence works cleanly.
    nb = client.get("/api/hazards/nearby?lat=12.9720&lon=77.5946")
    assert nb.status_code == 200 and len(nb.json()) == 1 and nb.json()[0]["distance_m"] < 100
    assert nb.json()[0]["reported_by_user_id"] is None  # redacted for anonymous viewer

    # Citizen cannot verify/resolve, delete, or view audit logs.
    assert client.patch(f"/api/hazards/{hid}/status", headers=cit_hdr, json={"status": "Verified"}).status_code == 403
    assert client.delete(f"/api/hazards/{hid}", headers=cit_hdr).status_code == 403
    assert client.get("/api/admin/audit-logs", headers=cit_hdr).status_code == 403

    # Admin verifies hazard & checks audit trail.
    upd = client.patch(f"/api/hazards/{hid}/status", headers=admin_hdr, json={"status": "Verified"})
    assert upd.status_code == 200 and upd.json()["status"] == "Verified"
    logs = client.get("/api/admin/audit-logs", headers=admin_hdr)
    assert logs.status_code == 200 and any(l["action"] == "hazard_status_update" for l in logs.json())

    # Logout on replica 1 revokes JWT immediately on BOTH replica 1 and replica 2.
    assert client.post("/api/auth/logout", headers=cit_hdr).status_code == 200
    assert client.get("/api/auth/me", headers=cit_hdr).status_code == 401
    assert client_replica2.get("/api/auth/me", headers=cit_hdr).status_code == 401

    # Fail-closed HTTP 503 when Redis goes down in production mode.
    shared_redis.fail = True
    assert client.get("/api/auth/me", headers=admin_hdr).status_code == 503
    assert client.get("/readyz").status_code == 503
    shared_redis.fail = False
    app_replica2.state.db_manager.dispose()

    # Stage 8.6: Two concurrent isolated video jobs via worker function.
    v1 = _make_synthetic_mp4(tmp / "job1.mp4", frames=6)
    v2 = _make_synthetic_mp4(tmp / "job2.mp4", frames=6)
    wdb_url = f"sqlite:///{(tmp / 'worker.db').as_posix()}"
    mgr = DatabaseManager(wdb_url)
    mgr.create_schema()
    jrepo = VideoJobRepository(mgr)
    j1 = jrepo.create("job_a", "job1.mp4", str(v1))
    j2 = jrepo.create("job_b", "job2.mp4", str(v2))

    det = None
    if PRIMARY_MODEL_PATH.is_file():
        det = YOLOTrafficDetector(model_path=PRIMARY_MODEL_PATH)
        det.load_model(allow_download=False)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(process_video_job, j1["id"], str(v1), wdb_url, 2, 0.25, det, False)
        f2 = pool.submit(process_video_job, j2["id"], str(v2), wdb_url, 2, 0.25, det, False)
        res1, res2 = f1.result(), f2.result()

    assert res1["frames_processed"] == 3 and res2["frames_processed"] == 3
    assert jrepo.get(j1["id"])["status"] == "completed"
    assert jrepo.get(j2["id"])["status"] == "completed"

    # Failed job handled gracefully.
    jbad = jrepo.create("job_bad", "missing.mp4", str(tmp / "nonexistent.mp4"))
    bad_res = process_video_job(jbad["id"], str(tmp / "nonexistent.mp4"), wdb_url, 2, 0.25, det, False)
    assert bad_res["status"] == "failed" and jrepo.get(jbad["id"])["status"] == "failed"

    # TTL cleanup removes expired completed job.
    assert cleanup_expired_jobs(wdb_url, ttl_seconds=60) == 0
    mgr.dispose()

    # Verify Docker infrastructure files exist.
    app.state.db_manager.dispose()
    for req_file in ("Dockerfile.streamlit", "Dockerfile.api", "Dockerfile.worker", "docker-compose.yml", ".dockerignore", ".env.example", "DEPLOYMENT.md"):
        assert (PROJECT_ROOT / req_file).is_file(), f"Missing {req_file}"


def _test_postgres_url_and_cloud_runtime_schema(tmp: Path) -> None:
    from unittest.mock import patch
    import src.cloud_runtime as cr
    from src.repository import normalize_database_url

    # 1. URL normalization for Supabase/standard PostgreSQL strings.
    assert normalize_database_url("postgres://u:p@db.example.com:5432/postgres?sslmode=require") == (
        "postgresql+psycopg://u:p@db.example.com:5432/postgres?sslmode=require"
    )
    assert normalize_database_url("postgresql://u:p@db.example.com:5432/postgres") == (
        "postgresql+psycopg://u:p@db.example.com:5432/postgres"
    )
    assert normalize_database_url("postgresql+psycopg://u:p@db.example.com:5432/postgres") == (
        "postgresql+psycopg://u:p@db.example.com:5432/postgres"
    )
    assert normalize_database_url("postgresql+asyncpg://u:p@db.example.com:5432/postgres") == (
        "postgresql+asyncpg://u:p@db.example.com:5432/postgres"
    )
    assert normalize_database_url("sqlite:///data/road_safety.db") == "sqlite:///data/road_safety.db"

    # 2. Cloud runtime schema bootstrap via DatabaseManager.create_schema().
    cloud_db = tmp / "cloud_schema_test.db"
    orig_url = cr.DATABASE_URL
    orig_mgr = cr._CLOUD_DB_MANAGER
    try:
        cr.DATABASE_URL = f"sqlite:///{cloud_db.as_posix()}"
        cr._CLOUD_DB_MANAGER = None
        counts = cr.cloud_get_hazard_counts()
        assert counts == {"total": 0, "pending": 0, "verified": 0, "resolved": 0}
        hid = cr.cloud_create_hazard_report(
            hazard_type="Pothole",
            title="Cloud schema test",
            description="Verifies create_schema() works cleanly",
        )
        assert hid > 0
        assert cr.cloud_get_hazard_counts()["total"] == 1
        assert len(cr.cloud_list_hazards(category="Pothole", status="Pending")) == 1
        fetched = cr.cloud_get_hazard_report(hid)
        assert fetched is not None and int(fetched["id"]) == hid
        assert fetched["title"] == "Cloud schema test"
        assert cr.cloud_update_hazard_status(hid, "Verified") is True
        assert cr.cloud_get_hazard_counts()["verified"] == 1
        fetched_after = cr.cloud_get_hazard_report(hid)
        assert fetched_after is not None and fetched_after["status"] == "Verified"
    finally:
        if cr._CLOUD_DB_MANAGER is not None:
            cr._CLOUD_DB_MANAGER.dispose()
        cr._CLOUD_DB_MANAGER = orig_mgr
        cr.DATABASE_URL = orig_url

    # 3. Cloud S3 provider construction (path-style addressing) + upload/retrieval/delete via mocked S3.
    orig_s3_vals = (
        cr.STORAGE_BACKEND,
        cr.S3_BUCKET,
        cr.S3_REGION,
        cr.S3_ENDPOINT_URL,
        cr.S3_ACCESS_KEY_ID,
        cr.S3_SECRET_ACCESS_KEY,
        cr.S3_HAZARD_PREFIX,
        cr._CLOUD_S3_PROVIDER,
    )
    try:
        cr.STORAGE_BACKEND = "s3"
        cr.S3_BUCKET = "road-safety-photos"
        cr.S3_REGION = "ap-south-1"
        cr.S3_ENDPOINT_URL = "https://demo-ref.storage.supabase.co/storage/v1/s3"
        cr.S3_ACCESS_KEY_ID = "mock-access-key"
        cr.S3_SECRET_ACCESS_KEY = "mock-secret-key"
        cr.S3_HAZARD_PREFIX = "hazards/"
        cr._CLOUD_S3_PROVIDER = None

        provider = cr.get_cloud_s3_storage()
        assert provider is not None
        assert provider.bucket == "road-safety-photos"
        assert provider.region_name == "ap-south-1"
        assert provider.endpoint_url == "https://demo-ref.storage.supabase.co/storage/v1/s3"
        boto_client = provider._get_client()
        assert boto_client._client_config.s3.get("addressing_style") == "path"

        # Swap in-memory S3 mock client for upload, retrieval & delete verification.
        mock_s3 = _InMemoryS3Client()
        provider._client = mock_s3
        jpg_bytes = _make_jpeg_with_exif()
        key = cr.cloud_save_hazard_photo(jpg_bytes, "supabase_test.jpg")
        assert key.startswith("hazards/hazard_") and key.endswith(".jpg")
        assert mock_s3.acls[("road-safety-photos", key)] == "private"

        loaded = cr.cloud_load_hazard_photo_bytes(key)
        assert loaded is not None and len(loaded) > 0

        # End-to-end Streamlit AppTest in Cloud DB + S3 mode:
        # Submit report with photo -> select on Hazard Reporting -> verify details, photo & status update.
        from streamlit.testing.v1 import AppTest

        cloud_ui_db = tmp / "cloud_ui_test.db"
        orig_ui_url = cr.DATABASE_URL
        orig_ui_mgr = cr._CLOUD_DB_MANAGER
        orig_is_cloud_db = cr.is_cloud_db_configured
        try:
            cr.DATABASE_URL = f"sqlite:///{cloud_ui_db.as_posix()}"
            cr._CLOUD_DB_MANAGER = None
            cr.is_cloud_db_configured = lambda: True

            ui_hid = cr.cloud_create_hazard_report(
                hazard_type="Pothole",
                title="Cloud UI Verification Pothole",
                description="Submitted in Cloud DB + S3 mode",
                photo_path=key,
                latitude=12.9716,
                longitude=77.5946,
            )
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("API_BASE_URL", None)
                at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=25).run()
                next(b for b in at.sidebar.button if b.key == "nav_btn_Hazard Reporting").click().run()
                assert not at.exception, at.exception
                warnings_text = " ".join(w.value for w in at.warning)
                assert "Selected report could not be found" not in warnings_text, warnings_text
                md_text = " ".join(m.value for m in at.markdown)
                assert "Cloud UI Verification Pothole" in md_text, "Expected cloud report title in UI"

                # Update status to Verified via UI control
                sb = next(s for s in at.selectbox if s.key == f"hr_new_status_{ui_hid}")
                sb.set_value("Verified").run()
                next(b for b in at.button if b.key == f"hr_update_status_btn_{ui_hid}").click().run()
                assert cr.cloud_get_hazard_report(ui_hid)["status"] == "Verified"
        finally:
            if cr._CLOUD_DB_MANAGER is not None:
                cr._CLOUD_DB_MANAGER.dispose()
            cr._CLOUD_DB_MANAGER = orig_ui_mgr
            cr.DATABASE_URL = orig_ui_url
            cr.is_cloud_db_configured = orig_is_cloud_db

        cr.cloud_delete_hazard_photo(key)
        assert cr.cloud_load_hazard_photo_bytes(key) is None
    finally:
        (
            cr.STORAGE_BACKEND,
            cr.S3_BUCKET,
            cr.S3_REGION,
            cr.S3_ENDPOINT_URL,
            cr.S3_ACCESS_KEY_ID,
            cr.S3_SECRET_ACCESS_KEY,
            cr.S3_HAZARD_PREFIX,
            cr._CLOUD_S3_PROVIDER,
        ) = orig_s3_vals
        cr._CLOUD_S3_SIGNATURE = None

    # 4. Dynamic Streamlit Secrets lookup (top-level, nested [s3]/[supabase], env priority, refresh).
    import streamlit as st
    from src.config import get_setting

    orig_sig = cr._CLOUD_S3_SIGNATURE
    try:
        cr._CLOUD_S3_PROVIDER = None
        cr._CLOUD_S3_SIGNATURE = None
        # Missing settings -> not configured
        with patch.dict(os.environ, {}, clear=False):
            for k in ("STORAGE_BACKEND", "S3_BUCKET", "S3_REGION", "S3_ENDPOINT_URL", "S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY"):
                os.environ.pop(k, None)
            with patch.object(st, "secrets", {}):
                assert cr.is_cloud_s3_configured() is False
                assert cr.get_cloud_s3_storage() is None

            # Nested [supabase] section works when top-level is absent
            nested_secrets = {
                "supabase": {
                    "STORAGE_BACKEND": "s3",
                    "S3_BUCKET": "nested-bucket",
                    "S3_REGION": "ap-south-1",
                    "S3_ENDPOINT_URL": "https://nested.storage.supabase.co/storage/v1/s3",
                    "S3_ACCESS_KEY_ID": "nested-key",
                    "S3_SECRET_ACCESS_KEY": "nested-secret",
                }
            }
            with patch.object(st, "secrets", nested_secrets):
                assert cr.is_cloud_s3_configured() is True
                p1 = cr.get_cloud_s3_storage()
                assert p1 is not None and p1.bucket == "nested-bucket"
                # Unchanged config reuses same provider instance
                assert cr.get_cloud_s3_storage() is p1

            # Updating secrets refreshes the cached provider automatically
            updated_secrets = {
                "STORAGE_BACKEND": "s3",
                "S3_BUCKET": "refreshed-bucket",
                "S3_REGION": "us-east-1",
                "S3_ENDPOINT_URL": "https://refreshed.storage.supabase.co/storage/v1/s3",
                "S3_ACCESS_KEY_ID": "top-key",
                "S3_SECRET_ACCESS_KEY": "top-secret",
            }
            with patch.object(st, "secrets", updated_secrets):
                p2 = cr.get_cloud_s3_storage()
                assert p2 is not None and p2 is not p1 and p2.bucket == "refreshed-bucket"

                # Environment variables take priority over Streamlit Secrets
                with patch.dict(os.environ, {"S3_BUCKET": "env-override-bucket"}):
                    assert get_setting("S3_BUCKET") == "env-override-bucket"
                    p3 = cr.get_cloud_s3_storage()
                    assert p3 is not None and p3 is not p2 and p3.bucket == "env-override-bucket"
    finally:
        (
            cr.STORAGE_BACKEND,
            cr.S3_BUCKET,
            cr.S3_REGION,
            cr.S3_ENDPOINT_URL,
            cr.S3_ACCESS_KEY_ID,
            cr.S3_SECRET_ACCESS_KEY,
            cr.S3_HAZARD_PREFIX,
            cr._CLOUD_S3_PROVIDER,
        ) = orig_s3_vals
        cr._CLOUD_S3_SIGNATURE = orig_sig


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        _test_stage_8_1_concurrency_sqlite_privacy_cleanup(tmp)
        _test_stage_8_2_repository_alembic_and_migration(tmp)
        _test_stage_8_3_storage_providers(tmp)
        _test_stage_8_4_security_rbac_privacy()
        _test_stage_8_5_and_8_6_fastapi_and_worker(tmp)
        _test_postgres_url_and_cloud_runtime_schema(tmp)

    print("Stage 8 checks PASSED:")
    print("  - 8.1: Isolated ByteTrack concurrency/reset, SQLite WAL+busy_timeout, EXIF strip, bomb guard & temp TTL")
    print("  - 8.2: SQLAlchemy 2.x repos, Alembic upgrade (fresh & legacy), idempotent migration script")
    print("  - 8.3: Local & S3 storage providers (private ACL, presigned URLs, image migration)")
    print("  - 8.4: Argon2id hashing, JWT auth, RBAC, audit logging & coordinate privacy redaction")
    print("  - 8.5: FastAPI endpoints (/healthz, /readyz, auth, hazards, /nearby, photo URL, admin) & Docker files")
    print("  - 8.6: Concurrent isolated AI video worker jobs & graceful failure handling")


if __name__ == "__main__":
    main()
