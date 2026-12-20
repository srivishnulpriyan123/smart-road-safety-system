"""Cloud-compatible persistence helpers for Streamlit Community Cloud deployments.

Supports three modes without breaking Docker Compose or local SQLite tests:
1. API Mode (API_BASE_URL set) -> handled by BackendAPIClient in app.py.
2. Cloud DB Mode (non-SQLite DATABASE_URL set, e.g. Neon/Supabase PostgreSQL) ->
   uses SQLAlchemy DatabaseManager + HazardRepository, plus S3StorageProvider when
   S3 credentials are configured.
3. Local / Cloud Demo Mode -> uses local SQLite + data/uploads/.
"""

from datetime import datetime
from typing import Dict, List, Optional, Tuple

from src.config import (
    API_BASE_URL,
    DATABASE_URL,
    HAZARD_STATUS_PENDING,
    S3_ACCESS_KEY_ID,
    S3_BUCKET,
    S3_ENDPOINT_URL,
    S3_HAZARD_PREFIX,
    S3_REGION,
    S3_SECRET_ACCESS_KEY,
    STORAGE_BACKEND,
    get_setting,
)
from src.repository import DatabaseManager, HazardRepository
from src.storage import S3StorageProvider, StorageValidationError, sanitize_hazard_image

_CLOUD_DB_MANAGER: Optional[DatabaseManager] = None
_CLOUD_S3_PROVIDER: Optional[S3StorageProvider] = None
_CLOUD_S3_SIGNATURE: Optional[Tuple[object, ...]] = None


def _resolve_s3_config() -> Dict[str, Optional[str]]:
    """Resolve S3 settings dynamically from env / Streamlit Secrets, with module fallback."""
    backend = (get_setting("STORAGE_BACKEND", "") or STORAGE_BACKEND or "local").strip().lower()
    bucket = (get_setting("S3_BUCKET", "") or S3_BUCKET or "").strip()
    region = (get_setting("S3_REGION", "") or S3_REGION or "us-east-1").strip()
    endpoint_url = (get_setting("S3_ENDPOINT_URL", "") or S3_ENDPOINT_URL or "").strip() or None
    access_key = (get_setting("S3_ACCESS_KEY_ID", "") or S3_ACCESS_KEY_ID or "").strip() or None
    secret_key = (get_setting("S3_SECRET_ACCESS_KEY", "") or S3_SECRET_ACCESS_KEY or "").strip() or None
    prefix = (get_setting("S3_HAZARD_PREFIX", "") or S3_HAZARD_PREFIX or "hazards/").strip()
    return {
        "backend": backend,
        "bucket": bucket,
        "region": region,
        "endpoint_url": endpoint_url,
        "access_key": access_key,
        "secret_key": secret_key,
        "prefix": prefix,
    }


def is_cloud_db_configured() -> bool:
    """Return True when a non-SQLite DATABASE_URL is configured without API_BASE_URL."""
    if API_BASE_URL:
        return False
    url = str(DATABASE_URL or "").strip().lower()
    return bool(url) and not url.startswith("sqlite")


def is_cloud_s3_configured() -> bool:
    """Return True when S3-compatible object storage credentials are configured."""
    cfg = _resolve_s3_config()
    if cfg["backend"] == "s3" and cfg["bucket"] and cfg["access_key"] and cfg["secret_key"]:
        return True
    return bool(cfg["bucket"] and cfg["access_key"] and cfg["secret_key"] and cfg["endpoint_url"])


def get_cloud_repository() -> HazardRepository:
    """Return a cached PostgreSQL-backed HazardRepository, creating tables if needed."""
    global _CLOUD_DB_MANAGER
    if _CLOUD_DB_MANAGER is None:
        mgr = DatabaseManager(database_url=DATABASE_URL)
        mgr.create_schema()
        _CLOUD_DB_MANAGER = mgr
    return HazardRepository(_CLOUD_DB_MANAGER)


def get_cloud_s3_storage() -> Optional[S3StorageProvider]:
    """Return a cached S3StorageProvider, refreshing automatically if settings change."""
    global _CLOUD_S3_PROVIDER, _CLOUD_S3_SIGNATURE
    if not is_cloud_s3_configured():
        _CLOUD_S3_PROVIDER = None
        _CLOUD_S3_SIGNATURE = None
        return None
    cfg = _resolve_s3_config()
    sig = (
        cfg["bucket"],
        cfg["prefix"],
        cfg["endpoint_url"],
        cfg["region"],
        cfg["access_key"],
        cfg["secret_key"],
    )
    if _CLOUD_S3_PROVIDER is None or _CLOUD_S3_SIGNATURE != sig:
        _CLOUD_S3_PROVIDER = S3StorageProvider(
            bucket=str(cfg["bucket"]),
            prefix=str(cfg["prefix"]),
            endpoint_url=cfg["endpoint_url"],
            region_name=str(cfg["region"]),
            access_key_id=cfg["access_key"],
            secret_access_key=cfg["secret_key"],
        )
        _CLOUD_S3_SIGNATURE = sig
    return _CLOUD_S3_PROVIDER


def cloud_get_hazard_counts() -> Dict[str, int]:
    return get_cloud_repository().counts()


def cloud_list_hazards(category: str = "All", status: str = "All") -> List[dict]:
    return get_cloud_repository().list(category=category, status=status)


def cloud_get_hazard_report(hazard_id: int) -> Optional[dict]:
    return get_cloud_repository().get(int(hazard_id))


def cloud_save_hazard_photo(photo_bytes: bytes, original_name: str) -> str:
    """Sanitize and store a hazard photo in S3-compatible object storage."""
    s3 = get_cloud_s3_storage()
    if s3 is None:
        raise StorageValidationError(
            "Persistent object storage (S3) is not configured. "
            "Configure S3_BUCKET, S3_ACCESS_KEY_ID, and S3_SECRET_ACCESS_KEY in Streamlit Secrets, "
            "or submit the report without a photo."
        )
    clean_bytes, _suffix, _content_type = sanitize_hazard_image(photo_bytes, original_name)
    return s3.upload_image(clean_bytes, original_name)


def cloud_delete_hazard_photo(photo_key: Optional[str]) -> None:
    if not photo_key:
        return
    s3 = get_cloud_s3_storage()
    if s3 is not None:
        try:
            s3.delete_object(photo_key)
        except Exception:
            pass


def cloud_load_hazard_photo_bytes(photo_key: Optional[str]) -> Optional[bytes]:
    if not photo_key:
        return None
    s3 = get_cloud_s3_storage()
    if s3 is None:
        return None
    try:
        return s3.get_image_bytes(photo_key)
    except Exception:
        return None


def cloud_create_hazard_report(
    hazard_type: str,
    title: str,
    description: str,
    photo_path: Optional[str] = None,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    reported_at: Optional[datetime] = None,
    status: str = HAZARD_STATUS_PENDING,
) -> int:
    created = get_cloud_repository().create(
        hazard_type=hazard_type,
        title=title,
        description=description,
        photo_path=photo_path,
        latitude=latitude,
        longitude=longitude,
        reported_at=reported_at,
        status=status,
    )
    return int(created["id"])


def cloud_update_hazard_status(hazard_id: int, new_status: str) -> bool:
    return bool(get_cloud_repository().update_status(hazard_id, new_status))
