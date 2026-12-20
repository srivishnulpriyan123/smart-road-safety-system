"""Centralized image validation, EXIF stripping, and storage providers (Stages 8.1 & 8.3).

Supports:
- `LocalStorageProvider` (default for development & unit tests)
- `S3StorageProvider` (private AWS S3, Cloudflare R2, or MinIO buckets with presigned URLs)

Every uploaded hazard image is strictly validated for extension, byte size,
pixel count (decompression-bomb guard), and real decoded content, then
re-encoded to strip all EXIF / GPS / camera metadata while preserving visual orientation.
"""

from abc import ABC, abstractmethod
from io import BytesIO
from pathlib import Path
from typing import Optional, Tuple
from uuid import uuid4

from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import (
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIZE_MB,
    S3_ACCESS_KEY_ID,
    S3_BUCKET,
    S3_ENDPOINT_URL,
    S3_HAZARD_PREFIX,
    S3_PRESIGN_EXPIRES_S,
    S3_REGION,
    S3_SECRET_ACCESS_KEY,
    STORAGE_BACKEND,
    SUPPORTED_IMAGE_EXTENSIONS,
    UPLOADS_DIR,
)

# Guard against decompression-bomb attacks globally before decoding uploads.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


class StorageValidationError(ValueError):
    """Raised when an uploaded image fails format, size, pixel, or path validation."""


def _validate_object_key(key: str) -> str:
    """Reject traversal, empty keys, or unsafe absolute path characters."""
    cleaned = str(key or "").strip()
    if not cleaned or ".." in cleaned or cleaned.startswith("/") or "\\" in cleaned:
        raise StorageValidationError("Unsafe storage key rejected.")
    return cleaned


def sanitize_hazard_image(
    file_bytes: bytes,
    original_name: str,
    max_size_mb: float = MAX_IMAGE_SIZE_MB,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> Tuple[bytes, str, str]:
    """Validate an uploaded image, strip EXIF/metadata, and preserve orientation.

    Returns:
        `(clean_bytes, normalized_suffix, content_type)`
    """
    safe_name = Path(str(original_name or "")).name
    suffix = Path(safe_name).suffix.lower()
    allowed_exts = {f".{ext.lower().lstrip('.')}" for ext in SUPPORTED_IMAGE_EXTENSIONS}
    if suffix not in allowed_exts:
        allowed_text = ", ".join(sorted(ext.upper().lstrip(".") for ext in allowed_exts))
        raise StorageValidationError(
            f"Unsupported image format '{suffix or 'unknown'}'. Allowed: {allowed_text}."
        )

    if not file_bytes:
        raise StorageValidationError("Uploaded image file is empty (0 bytes).")

    max_bytes = int(float(max_size_mb) * 1024 * 1024)
    if len(file_bytes) > max_bytes:
        actual_mb = len(file_bytes) / (1024 * 1024)
        raise StorageValidationError(
            f"Image file is too large ({actual_mb:.2f} MB). Maximum allowed size is {max_size_mb:.0f} MB."
        )

    # First pass: verify integrity & pixel dimensions against decompression bombs.
    old_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(BytesIO(file_bytes)) as probe:
            img_format = (probe.format or "").upper()
            width, height = probe.size
            if width <= 0 or height <= 0:
                raise StorageValidationError("Image has invalid dimensions.")
            if width * height > max_pixels:
                raise StorageValidationError(
                    f"Image dimensions ({width}×{height}) exceed the maximum allowed pixel count."
                )
            probe.verify()
    except StorageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise StorageValidationError(
            "Image rejected by decompression-bomb protection (dimensions too large)."
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise StorageValidationError(
            "Uploaded file could not be verified as a valid JPG, JPEG, or PNG image."
        ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit

    if img_format not in ("JPEG", "PNG"):
        raise StorageValidationError(
            f"Unsupported image content format '{img_format or 'unknown'}'. Allowed: JPEG, PNG."
        )

    # Second pass: apply EXIF orientation and re-encode cleanly WITHOUT metadata/EXIF.
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(BytesIO(file_bytes)) as img:
            oriented = ImageOps.exif_transpose(img)
            output = BytesIO()
            if img_format == "JPEG":
                clean_img = oriented.convert("RGB")
                clean_img.save(output, format="JPEG", quality=90, optimize=True)
                clean_bytes = output.getvalue()
                norm_suffix = ".jpg" if suffix == ".jpeg" else suffix
                content_type = "image/jpeg"
            else:
                # Preserve transparency for PNG while stripping ancillary tEXt/eXIf chunks.
                mode = "RGBA" if oriented.mode in ("RGBA", "LA", "P") else "RGB"
                clean_img = oriented.convert(mode)
                clean_img.save(output, format="PNG", optimize=True)
                clean_bytes = output.getvalue()
                norm_suffix = ".png"
                content_type = "image/png"
    except Image.DecompressionBombError as exc:
        raise StorageValidationError(
            "Image rejected by decompression-bomb protection (dimensions too large)."
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise StorageValidationError(
            "Image could not be safely re-encoded without metadata."
        ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit

    return clean_bytes, norm_suffix, content_type


class StorageProvider(ABC):
    """Abstract storage interface for hazard photos and optional video artifacts."""

    @abstractmethod
    def upload_image(self, file_bytes: bytes, original_name: str) -> str:
        """Validate, strip EXIF, store image securely, and return its object key."""

    @abstractmethod
    def get_image_bytes(self, key: str) -> Optional[bytes]:
        """Retrieve raw image bytes for an authorized caller, or None if missing."""

    @abstractmethod
    def delete_object(self, key: str) -> bool:
        """Delete a stored object by key; return True if removed."""

    @abstractmethod
    def get_download_url(self, key: str, expires_in: int = S3_PRESIGN_EXPIRES_S) -> Optional[str]:
        """Return a short-lived presigned URL when backed by object storage."""

    @abstractmethod
    def create_presigned_upload_url(
        self,
        original_name: str,
        content_type: str = "image/jpeg",
        expires_in: int = S3_PRESIGN_EXPIRES_S,
    ) -> Optional[dict]:
        """Return presigned upload instructions for direct-to-bucket uploads."""

    @abstractmethod
    def object_exists(self, key: str) -> bool:
        """Return True if the object key currently exists."""


class LocalStorageProvider(StorageProvider):
    """Filesystem storage rooted strictly inside `uploads_dir` (dev/tests)."""

    def __init__(self, uploads_dir: Path = UPLOADS_DIR) -> None:
        self.uploads_dir = Path(uploads_dir)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, key: str) -> Path:
        cleaned = _validate_object_key(key)
        if "/" in cleaned:
            raise StorageValidationError("Local storage keys must be simple filenames.")
        base = self.uploads_dir.resolve()
        candidate = (base / cleaned).resolve()
        if candidate.parent != base:
            raise StorageValidationError("Unsafe destination path rejected.")
        return candidate

    def upload_image(self, file_bytes: bytes, original_name: str) -> str:
        clean_bytes, suffix, _ = sanitize_hazard_image(file_bytes, original_name)
        key = f"hazard_{uuid4().hex}{suffix}"
        target = self._safe_path(key)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        target.write_bytes(clean_bytes)
        return key

    def get_image_bytes(self, key: str) -> Optional[bytes]:
        try:
            target = self._safe_path(key)
        except StorageValidationError:
            return None
        if not target.is_file():
            return None
        return target.read_bytes()

    def delete_object(self, key: str) -> bool:
        try:
            target = self._safe_path(key)
        except StorageValidationError:
            return False
        if not target.is_file():
            return False
        target.unlink()
        return True

    def get_download_url(self, key: str, expires_in: int = S3_PRESIGN_EXPIRES_S) -> Optional[str]:
        return None

    def create_presigned_upload_url(
        self,
        original_name: str,
        content_type: str = "image/jpeg",
        expires_in: int = S3_PRESIGN_EXPIRES_S,
    ) -> Optional[dict]:
        return None

    def object_exists(self, key: str) -> bool:
        try:
            return self._safe_path(key).is_file()
        except StorageValidationError:
            return False


class S3StorageProvider(StorageProvider):
    """Private S3-compatible object storage (AWS S3, Cloudflare R2, or MinIO)."""

    def __init__(
        self,
        bucket: str = S3_BUCKET,
        prefix: str = S3_HAZARD_PREFIX,
        endpoint_url: Optional[str] = S3_ENDPOINT_URL,
        region_name: str = S3_REGION,
        access_key_id: Optional[str] = S3_ACCESS_KEY_ID,
        secret_access_key: Optional[str] = S3_SECRET_ACCESS_KEY,
        client: Optional[object] = None,
    ) -> None:
        self.bucket = bucket
        self.prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""
        self.endpoint_url = endpoint_url
        self.region_name = region_name
        self._client = client
        self._access_key_id = access_key_id
        self._secret_access_key = secret_access_key

    def _get_client(self):
        if self._client is not None:
            return self._client
        import boto3
        from botocore.config import Config

        kwargs = {
            "service_name": "s3",
            "region_name": self.region_name,
            "config": Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
            ),
        }
        if self.endpoint_url:
            kwargs["endpoint_url"] = self.endpoint_url
        if self._access_key_id and self._secret_access_key:
            kwargs["aws_access_key_id"] = self._access_key_id
            kwargs["aws_secret_access_key"] = self._secret_access_key
        self._client = boto3.client(**kwargs)
        return self._client

    def _full_key(self, key: str) -> str:
        cleaned = _validate_object_key(key)
        if self.prefix and cleaned.startswith(self.prefix):
            return cleaned
        return f"{self.prefix}{cleaned}"

    def upload_image(self, file_bytes: bytes, original_name: str) -> str:
        clean_bytes, suffix, content_type = sanitize_hazard_image(file_bytes, original_name)
        key = f"{self.prefix}hazard_{uuid4().hex}{suffix}"
        self._get_client().put_object(
            Bucket=self.bucket,
            Key=key,
            Body=clean_bytes,
            ContentType=content_type,
            ACL="private",
            CacheControl="private, max-age=300",
        )
        return key

    def get_image_bytes(self, key: str) -> Optional[bytes]:
        try:
            full_key = self._full_key(key)
            response = self._get_client().get_object(Bucket=self.bucket, Key=full_key)
            return response["Body"].read()
        except Exception:
            return None

    def delete_object(self, key: str) -> bool:
        try:
            full_key = self._full_key(key)
            self._get_client().delete_object(Bucket=self.bucket, Key=full_key)
            return True
        except Exception:
            return False

    def get_download_url(self, key: str, expires_in: int = S3_PRESIGN_EXPIRES_S) -> Optional[str]:
        full_key = self._full_key(key)
        return self._get_client().generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": full_key},
            ExpiresIn=max(30, min(3600, int(expires_in))),
        )

    def create_presigned_upload_url(
        self,
        original_name: str,
        content_type: str = "image/jpeg",
        expires_in: int = S3_PRESIGN_EXPIRES_S,
    ) -> Optional[dict]:
        suffix = Path(str(original_name or "")).suffix.lower()
        allowed_exts = {f".{ext.lower().lstrip('.')}" for ext in SUPPORTED_IMAGE_EXTENSIONS}
        if suffix not in allowed_exts:
            raise StorageValidationError(f"Unsupported upload extension: '{suffix}'.")
        if content_type not in ("image/jpeg", "image/png"):
            raise StorageValidationError(f"Unsupported content type: '{content_type}'.")

        norm_suffix = ".jpg" if suffix == ".jpeg" else suffix
        key = f"{self.prefix}hazard_{uuid4().hex}{norm_suffix}"
        url = self._get_client().generate_presigned_url(
            "put_object",
            Params={
                "Bucket": self.bucket,
                "Key": key,
                "ContentType": content_type,
                "ACL": "private",
            },
            ExpiresIn=max(30, min(900, int(expires_in))),
        )
        return {"key": key, "upload_url": url, "content_type": content_type, "expires_in": int(expires_in)}

    def object_exists(self, key: str) -> bool:
        try:
            full_key = self._full_key(key)
            self._get_client().head_object(Bucket=self.bucket, Key=full_key)
            return True
        except Exception:
            return False


def get_storage_provider(backend: Optional[str] = None) -> StorageProvider:
    """Instantiate the configured storage backend (`local` or `s3`)."""
    selected = (backend or STORAGE_BACKEND or "local").strip().lower()
    if selected == "s3":
        return S3StorageProvider()
    return LocalStorageProvider(uploads_dir=UPLOADS_DIR)
