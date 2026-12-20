"""SQLAlchemy 2.x Repository Layer supporting SQLite (dev) and PostgreSQL (prod) (Stage 8.2)."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from typing import Dict, Iterator, List, Optional

from sqlalchemy import Engine, create_engine, event, func, select
from sqlalchemy.orm import Session, sessionmaker

from src.config import (
    DATABASE_URL,
    DB_MAX_OVERFLOW,
    DB_POOL_SIZE,
    HAZARD_CATEGORIES,
    HAZARD_STATUS_PENDING,
    HAZARD_STATUSES,
    ROLE_CITIZEN,
    SQLITE_BUSY_TIMEOUT_MS,
    USER_ROLES,
)
from src.geo_utils import GeoValidationError, parse_optional_coordinates
from src.models import AuditLog, Base, Hazard, User, VideoJob


class RepositoryValidationError(ValueError):
    """Raised when repository input fails validation."""


def _is_sqlite(url: str) -> bool:
    return url.strip().lower().startswith("sqlite")


def normalize_database_url(database_url: str = DATABASE_URL) -> str:
    """Normalize plain postgres:// / postgresql:// URLs to use psycopg v3."""
    url = str(database_url or DATABASE_URL).strip()
    lowered = url.lower()
    if lowered.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://"):]
    if lowered.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


def create_db_engine(database_url: str = DATABASE_URL) -> Engine:
    """Create a configured SQLAlchemy engine for SQLite or PostgreSQL."""
    url = normalize_database_url(database_url)
    if _is_sqlite(url):
        engine = create_engine(
            url,
            connect_args={
                "check_same_thread": False,
                "timeout": max(1.0, SQLITE_BUSY_TIMEOUT_MS / 1000.0),
            },
            future=True,
        )

        @event.listens_for(engine, "connect")
        def _configure_sqlite(dbapi_conn, _conn_record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute(f"PRAGMA busy_timeout={int(SQLITE_BUSY_TIMEOUT_MS)};")
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.close()

        return engine

    # PostgreSQL (or other networked RDBMS) with connection pooling & health ping.
    return create_engine(
        url,
        pool_size=DB_POOL_SIZE,
        max_overflow=DB_MAX_OVERFLOW,
        pool_pre_ping=True,
        pool_recycle=1800,
        future=True,
    )


class DatabaseManager:
    """Owns SQLAlchemy engine, session factory, safe rollback, and schema bootstrap."""

    def __init__(self, database_url: str = DATABASE_URL) -> None:
        self.database_url = database_url
        self.engine = create_db_engine(database_url)
        self._session_factory = sessionmaker(
            bind=self.engine,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )

    def create_schema(self) -> None:
        """Create missing tables safely (never drops existing tables or data)."""
        Base.metadata.create_all(bind=self.engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Yield a transactional SQLAlchemy session with automatic rollback on error."""
        db = self._session_factory()
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def ping(self) -> bool:
        """Lightweight readiness check executing `SELECT 1`."""
        try:
            with self.engine.connect() as conn:
                conn.execute(select(1))
            return True
        except Exception:
            return False

    def dispose(self) -> None:
        self.engine.dispose()


def _hazard_to_dict(row: Hazard) -> Dict[str, object]:
    return {
        "id": row.id,
        "hazard_type": row.hazard_type,
        "title": row.title,
        "description": row.description,
        "photo_path": row.photo_path,
        "location_text": row.location_text,
        "latitude": row.latitude,
        "longitude": row.longitude,
        "severity": row.severity,
        "status": row.status,
        "reported_by_user_id": row.reported_by_user_id,
        "created_at": row.created_at,
    }


def _user_to_dict(row: User, include_hash: bool = False) -> Dict[str, object]:
    data: Dict[str, object] = {
        "id": row.id,
        "email": row.email,
        "full_name": row.full_name,
        "role": row.role,
        "is_active": bool(row.is_active),
        "created_at": row.created_at.isoformat() if row.created_at else "",
    }
    if include_hash:
        data["password_hash"] = row.password_hash
    return data


def _audit_to_dict(row: AuditLog) -> Dict[str, object]:
    return {
        "id": row.id,
        "user_id": row.user_id,
        "action": row.action,
        "record_type": row.record_type,
        "record_id": row.record_id,
        "previous_status": row.previous_status,
        "new_status": row.new_status,
        "details": row.details,
        "created_at": row.created_at.isoformat() if row.created_at else "",
    }


def _job_to_dict(row: VideoJob) -> Dict[str, object]:
    result_obj = None
    if row.result_json:
        try:
            result_obj = json.loads(row.result_json)
        except json.JSONDecodeError:
            result_obj = None
    return {
        "id": row.id,
        "owner_user_id": row.owner_user_id,
        "filename": row.filename,
        "video_key": row.video_key,
        "status": row.status,
        "progress_pct": int(row.progress_pct),
        "frames_processed": int(row.frames_processed),
        "total_frames": int(row.total_frames),
        "result": result_obj,
        "error_message": row.error_message,
        "created_at": row.created_at.isoformat() if row.created_at else "",
        "updated_at": row.updated_at.isoformat() if row.updated_at else "",
    }


class HazardRepository:
    """Repository encapsulating all hazard CRUD operations."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    def create(
        self,
        hazard_type: str,
        title: str,
        description: str,
        photo_path: Optional[str] = None,
        latitude: Optional[object] = None,
        longitude: Optional[object] = None,
        reported_at: Optional[str] = None,
        status: str = HAZARD_STATUS_PENDING,
        location_text: Optional[str] = None,
        severity: str = "Caution",
        reported_by_user_id: Optional[int] = None,
    ) -> Dict[str, object]:
        category = str(hazard_type or "").strip()
        if category not in HAZARD_CATEGORIES:
            raise RepositoryValidationError(f"Unsupported hazard category '{category}'.")
        clean_title = str(title or "").strip()
        if not clean_title or len(clean_title) > 120:
            raise RepositoryValidationError("Short title is required (1–120 characters).")
        clean_desc = str(description or "").strip()
        if not clean_desc:
            raise RepositoryValidationError("Detailed description is required.")
        clean_status = str(status or HAZARD_STATUS_PENDING).strip()
        if clean_status not in HAZARD_STATUSES:
            raise RepositoryValidationError(f"Invalid status '{clean_status}'.")
        try:
            lat_val, lon_val = parse_optional_coordinates(latitude, longitude)
        except GeoValidationError as exc:
            raise RepositoryValidationError(str(exc)) from exc

        clean_photo = str(photo_path).strip() if photo_path else None
        if clean_photo and (".." in clean_photo or "\\" in clean_photo or clean_photo.startswith("/")):
            raise RepositoryValidationError("Unsafe photo key rejected.")

        ts_str = (
            str(reported_at).strip()
            if reported_at and str(reported_at).strip()
            else datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        )

        with self.db.session() as session:
            record = Hazard(
                hazard_type=category,
                title=clean_title,
                description=clean_desc,
                photo_path=clean_photo,
                location_text=str(location_text).strip() if location_text else None,
                latitude=lat_val,
                longitude=lon_val,
                severity=str(severity or "Caution"),
                status=clean_status,
                reported_by_user_id=reported_by_user_id,
                created_at=ts_str,
            )
            session.add(record)
            session.flush()
            return _hazard_to_dict(record)

    def get(self, hazard_id: int) -> Optional[Dict[str, object]]:
        with self.db.session() as session:
            row = session.get(Hazard, int(hazard_id))
            return _hazard_to_dict(row) if row else None

    def list(
        self,
        category: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 500,
    ) -> List[Dict[str, object]]:
        stmt = select(Hazard)
        if category and category != "All":
            stmt = stmt.where(Hazard.hazard_type == str(category))
        if status and status != "All":
            stmt = stmt.where(Hazard.status == str(status))
        stmt = stmt.order_by(Hazard.id.desc()).limit(max(1, min(1000, int(limit))))
        with self.db.session() as session:
            rows = session.scalars(stmt).all()
            return [_hazard_to_dict(r) for r in rows]

    def update_status(self, hazard_id: int, new_status: str) -> Optional[tuple]:
        """Update status and return `(previous_status, updated_dict)` or None."""
        clean_status = str(new_status or "").strip()
        if clean_status not in HAZARD_STATUSES:
            raise RepositoryValidationError(f"Invalid status '{clean_status}'.")
        with self.db.session() as session:
            row = session.get(Hazard, int(hazard_id))
            if row is None:
                return None
            prev = row.status
            row.status = clean_status
            session.flush()
            return prev, _hazard_to_dict(row)

    def attach_photo(self, hazard_id: int, photo_key: str) -> Optional[Dict[str, object]]:
        clean_key = str(photo_key or "").strip()
        if not clean_key or ".." in clean_key or "\\" in clean_key or clean_key.startswith("/"):
            raise RepositoryValidationError("Unsafe photo key rejected.")
        with self.db.session() as session:
            row = session.get(Hazard, int(hazard_id))
            if row is None:
                return None
            row.photo_path = clean_key
            session.flush()
            return _hazard_to_dict(row)

    def delete(self, hazard_id: int) -> Optional[Dict[str, object]]:
        with self.db.session() as session:
            row = session.get(Hazard, int(hazard_id))
            if row is None:
                return None
            snap = _hazard_to_dict(row)
            session.delete(row)
            return snap

    def counts(self) -> Dict[str, int]:
        stmt = select(Hazard.status, func.count(Hazard.id)).group_by(Hazard.status)
        with self.db.session() as session:
            rows = session.execute(stmt).all()
        by_status = {str(s): int(c) for s, c in rows}
        return {
            "total": sum(by_status.values()),
            "pending": by_status.get("Pending", 0),
            "verified": by_status.get("Verified", 0),
            "resolved": by_status.get("Resolved", 0),
        }


class UserRepository:
    """Repository for multi-user authentication accounts & roles."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    def create(
        self,
        email: str,
        full_name: str,
        password_hash: str,
        role: str = ROLE_CITIZEN,
    ) -> Dict[str, object]:
        clean_email = str(email or "").strip().lower()
        clean_role = str(role or ROLE_CITIZEN).strip().lower()
        if clean_role not in USER_ROLES:
            raise RepositoryValidationError(f"Unsupported role '{clean_role}'.")
        with self.db.session() as session:
            existing = session.scalar(select(User).where(User.email == clean_email))
            if existing is not None:
                raise RepositoryValidationError("An account with this email already exists.")
            user = User(
                email=clean_email,
                full_name=str(full_name or "").strip()[:120],
                password_hash=password_hash,
                role=clean_role,
                is_active=True,
            )
            session.add(user)
            session.flush()
            return _user_to_dict(user)

    def get_by_email(self, email: str, include_hash: bool = False) -> Optional[Dict[str, object]]:
        clean_email = str(email or "").strip().lower()
        with self.db.session() as session:
            user = session.scalar(select(User).where(User.email == clean_email))
            return _user_to_dict(user, include_hash=include_hash) if user else None

    def get(self, user_id: int) -> Optional[Dict[str, object]]:
        with self.db.session() as session:
            user = session.get(User, int(user_id))
            return _user_to_dict(user) if user else None

    def list(self) -> List[Dict[str, object]]:
        with self.db.session() as session:
            rows = session.scalars(select(User).order_by(User.id.asc())).all()
            return [_user_to_dict(r) for r in rows]

    def update_role(self, user_id: int, new_role: str) -> Optional[tuple]:
        clean_role = str(new_role or "").strip().lower()
        if clean_role not in USER_ROLES:
            raise RepositoryValidationError(f"Unsupported role '{clean_role}'.")
        with self.db.session() as session:
            user = session.get(User, int(user_id))
            if user is None:
                return None
            prev = user.role
            user.role = clean_role
            session.flush()
            return prev, _user_to_dict(user)


class AuditLogRepository:
    """Append-only security & moderation audit trail."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    def record(
        self,
        action: str,
        user_id: Optional[int] = None,
        record_type: str = "hazard",
        record_id: Optional[object] = None,
        previous_status: Optional[str] = None,
        new_status: Optional[str] = None,
        details: Optional[str] = None,
    ) -> Dict[str, object]:
        with self.db.session() as session:
            entry = AuditLog(
                user_id=user_id,
                action=str(action).strip()[:80],
                record_type=str(record_type).strip()[:64],
                record_id=str(record_id) if record_id is not None else None,
                previous_status=str(previous_status) if previous_status is not None else None,
                new_status=str(new_status) if new_status is not None else None,
                details=str(details)[:500] if details else None,
            )
            session.add(entry)
            session.flush()
            return _audit_to_dict(entry)

    def list(self, limit: int = 200) -> List[Dict[str, object]]:
        stmt = select(AuditLog).order_by(AuditLog.id.desc()).limit(max(1, min(1000, int(limit))))
        with self.db.session() as session:
            rows = session.scalars(stmt).all()
            return [_audit_to_dict(r) for r in rows]


class VideoJobRepository:
    """Tracks asynchronous AI video processing jobs (Stage 8.6)."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    def create(
        self,
        job_id: str,
        filename: str,
        video_key: str,
        owner_user_id: Optional[int] = None,
    ) -> Dict[str, object]:
        with self.db.session() as session:
            job = VideoJob(
                id=str(job_id),
                owner_user_id=owner_user_id,
                filename=str(filename)[:255],
                video_key=str(video_key)[:512],
                status="queued",
                progress_pct=0,
                frames_processed=0,
                total_frames=0,
            )
            session.add(job)
            session.flush()
            return _job_to_dict(job)

    def get(self, job_id: str) -> Optional[Dict[str, object]]:
        with self.db.session() as session:
            job = session.get(VideoJob, str(job_id))
            return _job_to_dict(job) if job else None

    def list(self, owner_user_id: Optional[int] = None, limit: int = 100) -> List[Dict[str, object]]:
        stmt = select(VideoJob)
        if owner_user_id is not None:
            stmt = stmt.where(VideoJob.owner_user_id == int(owner_user_id))
        stmt = stmt.order_by(VideoJob.created_at.desc()).limit(max(1, min(500, int(limit))))
        with self.db.session() as session:
            rows = session.scalars(stmt).all()
            return [_job_to_dict(r) for r in rows]

    def update(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        progress_pct: Optional[int] = None,
        frames_processed: Optional[int] = None,
        total_frames: Optional[int] = None,
        result: Optional[dict] = None,
        error_message: Optional[str] = None,
    ) -> Optional[Dict[str, object]]:
        with self.db.session() as session:
            job = session.get(VideoJob, str(job_id))
            if job is None:
                return None
            if status is not None:
                job.status = str(status)
            if progress_pct is not None:
                job.progress_pct = max(0, min(100, int(progress_pct)))
            if frames_processed is not None:
                job.frames_processed = int(frames_processed)
            if total_frames is not None:
                job.total_frames = int(total_frames)
            if result is not None:
                job.result_json = json.dumps(result)
            if error_message is not None:
                job.error_message = str(error_message)[:1000]
            job.updated_at = datetime.now(timezone.utc)
            session.flush()
            return _job_to_dict(job)

    def delete(self, job_id: str) -> Optional[Dict[str, object]]:
        with self.db.session() as session:
            job = session.get(VideoJob, str(job_id))
            if job is None:
                return None
            snap = _job_to_dict(job)
            session.delete(job)
            return snap


def _ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _otp_to_dict(row: EmailOTPVerification) -> Dict[str, object]:
    """Return OTP record WITHOUT exposing plaintext OTP (never stored) or secrets externally."""
    return {
        "id": row.id,
        "email": row.email,
        "otp_hash": row.otp_hash,
        "verification_token_hash": row.verification_token_hash,
        "status": row.status,
        "attempt_count": int(row.attempt_count),
        "request_ip": row.request_ip,
        "last_sent_at": _ensure_utc(row.last_sent_at),
        "expires_at": _ensure_utc(row.expires_at),
        "verified_at": _ensure_utc(row.verified_at),
        "consumed_at": _ensure_utc(row.consumed_at),
        "created_at": _ensure_utc(row.created_at),
    }


class EmailOTPRepository:
    """Persistent repository for hashed email OTPs and single-use verification tokens."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    def count_recent_by_email(self, email: str, since_dt: datetime) -> int:
        clean = str(email or "").strip().lower()
        cutoff = _ensure_utc(since_dt)
        with self.db.session() as session:
            stmt = select(func.count(EmailOTPVerification.id)).where(
                EmailOTPVerification.email == clean,
                EmailOTPVerification.created_at >= cutoff,
                EmailOTPVerification.status != "delivery_failed",
            )
            return int(session.scalar(stmt) or 0)

    def count_recent_by_ip(self, request_ip: str, since_dt: datetime) -> int:
        if not request_ip:
            return 0
        cutoff = _ensure_utc(since_dt)
        with self.db.session() as session:
            stmt = select(func.count(EmailOTPVerification.id)).where(
                EmailOTPVerification.request_ip == str(request_ip),
                EmailOTPVerification.created_at >= cutoff,
                EmailOTPVerification.status != "delivery_failed",
            )
            return int(session.scalar(stmt) or 0)

    def get_latest_by_email(self, email: str) -> Optional[Dict[str, object]]:
        clean = str(email or "").strip().lower()
        with self.db.session() as session:
            stmt = (
                select(EmailOTPVerification)
                .where(
                    EmailOTPVerification.email == clean,
                    EmailOTPVerification.status != "delivery_failed",
                )
                .order_by(EmailOTPVerification.created_at.desc())
                .limit(1)
            )
            row = session.scalar(stmt)
            return _otp_to_dict(row) if row else None

    def get_latest_pending(self, email: str) -> Optional[Dict[str, object]]:
        clean = str(email or "").strip().lower()
        with self.db.session() as session:
            stmt = (
                select(EmailOTPVerification)
                .where(
                    EmailOTPVerification.email == clean,
                    EmailOTPVerification.status == "pending",
                )
                .order_by(EmailOTPVerification.created_at.desc())
                .limit(1)
            )
            row = session.scalar(stmt)
            return _otp_to_dict(row) if row else None

    def invalidate_pending_for_email(self, email: str) -> int:
        clean = str(email or "").strip().lower()
        with self.db.session() as session:
            rows = session.scalars(
                select(EmailOTPVerification).where(
                    EmailOTPVerification.email == clean,
                    EmailOTPVerification.status.in_(("pending", "verified")),
                )
            ).all()
            for r in rows:
                r.status = "invalidated"
            return len(rows)

    def create(
        self,
        verification_id: str,
        email: str,
        otp_hash: str,
        expires_at: datetime,
        request_ip: Optional[str] = None,
        status: str = "pending",
    ) -> Dict[str, object]:
        now = datetime.now(timezone.utc)
        clean = str(email or "").strip().lower()
        with self.db.session() as session:
            row = EmailOTPVerification(
                id=str(verification_id),
                email=clean,
                otp_hash=str(otp_hash),
                status=str(status),
                attempt_count=0,
                request_ip=str(request_ip)[:64] if request_ip else None,
                last_sent_at=now,
                expires_at=_ensure_utc(expires_at),
                created_at=now,
            )
            session.add(row)
            session.flush()
            return _otp_to_dict(row)

    def mark_status(self, verification_id: str, new_status: str) -> bool:
        with self.db.session() as session:
            row = session.get(EmailOTPVerification, str(verification_id))
            if row is None:
                return False
            row.status = str(new_status)
            return True

    def record_failed_attempt(self, verification_id: str, max_attempts: int) -> int:
        with self.db.session() as session:
            row = session.get(EmailOTPVerification, str(verification_id))
            if row is None:
                return 0
            row.attempt_count = int(row.attempt_count) + 1
            if row.attempt_count >= int(max_attempts):
                row.status = "invalidated"
            return int(row.attempt_count)

    def mark_verified(
        self,
        verification_id: str,
        token_hash: str,
        token_expires_at: datetime,
    ) -> bool:
        now = datetime.now(timezone.utc)
        with self.db.session() as session:
            row = session.get(EmailOTPVerification, str(verification_id))
            if row is None or row.status != "pending":
                return False
            # Single-use OTP: invalidate OTP hash immediately and store only token hash.
            row.status = "verified"
            row.otp_hash = "consumed"
            row.verification_token_hash = str(token_hash)
            row.verified_at = now
            row.expires_at = _ensure_utc(token_expires_at)
            return True

    def consume_verified_token(self, email: str, token_hash: str) -> bool:
        """Atomically validate and consume a single-use email verification token."""
        clean = str(email or "").strip().lower()
        now = datetime.now(timezone.utc)
        with self.db.session() as session:
            stmt = (
                select(EmailOTPVerification)
                .where(
                    EmailOTPVerification.email == clean,
                    EmailOTPVerification.status == "verified",
                )
                .order_by(EmailOTPVerification.verified_at.desc())
            )
            rows = session.scalars(stmt).all()
            for row in rows:
                stored_hash = row.verification_token_hash or ""
                if stored_hash and hmac.compare_digest(stored_hash, str(token_hash)):
                    exp = _ensure_utc(row.expires_at)
                    if exp is None or exp < now:
                        row.status = "expired"
                        row.verification_token_hash = None
                        return False
                    row.status = "consumed"
                    row.verification_token_hash = None
                    row.consumed_at = now
                    return True
            return False
