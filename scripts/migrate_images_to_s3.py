"""Copy existing local hazard photos into S3-compatible object storage (Stage 8.3).

Never deletes local source files. Skips objects that already exist in target storage.

Usage:
    python scripts/migrate_images_to_s3.py --dry-run
    python scripts/migrate_images_to_s3.py
"""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SUPPORTED_IMAGE_EXTENSIONS, UPLOADS_DIR
from src.storage import S3StorageProvider, StorageProvider, sanitize_hazard_image


def migrate_local_images(
    uploads_dir: Path = UPLOADS_DIR,
    target_provider: StorageProvider | None = None,
    dry_run: bool = False,
) -> dict:
    """Validate, EXIF-strip, and copy local hazard images to an object storage provider."""
    allowed = {f".{ext.lower().lstrip('.')}" for ext in SUPPORTED_IMAGE_EXTENSIONS}
    files = sorted(
        p for p in Path(uploads_dir).iterdir()
        if p.is_file() and p.suffix.lower() in allowed
    ) if Path(uploads_dir).is_dir() else []

    stats = {"found": len(files), "uploaded": 0, "skipped_existing": 0, "failed": 0, "dry_run": dry_run}
    if dry_run or not files:
        return stats

    provider = target_provider or S3StorageProvider()
    for path in files:
        try:
            if provider.object_exists(path.name):
                stats["skipped_existing"] += 1
                continue
            raw = path.read_bytes()
            clean_bytes, _suffix, content_type = sanitize_hazard_image(raw, path.name)
            if hasattr(provider, "_get_client") and hasattr(provider, "bucket"):
                full_key = provider._full_key(path.name)
                provider._get_client().put_object(
                    Bucket=provider.bucket,
                    Key=full_key,
                    Body=clean_bytes,
                    ContentType=content_type,
                    ACL="private",
                    CacheControl="private, max-age=300",
                )
            else:
                provider.upload_image(raw, path.name)
            stats["uploaded"] += 1
        except Exception as exc:
            print(f"Failed migrating {path.name}: {exc}")
            stats["failed"] += 1
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate local hazard photos to S3/R2/MinIO.")
    parser.add_argument("--source", type=Path, default=UPLOADS_DIR, help="Local uploads directory")
    parser.add_argument("--dry-run", action="store_true", help="List image count without uploading")
    args = parser.parse_args()
    print(f"Image migration result: {migrate_local_images(args.source, dry_run=args.dry_run)}")


if __name__ == "__main__":
    main()
