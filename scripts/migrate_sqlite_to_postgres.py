"""Safe, non-destructive one-time migration from SQLite to PostgreSQL (Stage 8.2).

Never modifies or deletes the source SQLite database. Idempotent: skips rows whose
primary key `id` already exists in the destination database.

Usage:
    python scripts/migrate_sqlite_to_postgres.py --source data/road_safety.db --target postgresql+psycopg://user:pass@host:5432/dbname
    python scripts/migrate_sqlite_to_postgres.py --source data/road_safety.db --dry-run
"""

import argparse
from pathlib import Path
import sqlite3
import sys

from sqlalchemy import select, text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH
from src.models import Hazard
from src.repository import DatabaseManager


def read_sqlite_hazards(source_path: Path) -> list:
    """Open SQLite in read-only mode and read all existing hazard rows."""
    if not source_path.is_file():
        raise FileNotFoundError(f"Source SQLite database not found: {source_path}")
    uri = f"file:{source_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(hazards);").fetchall()}
        rows = conn.execute("SELECT * FROM hazards ORDER BY id ASC;").fetchall()
        results = []
        for row in rows:
            data = dict(row)
            results.append(
                {
                    "id": int(data["id"]),
                    "hazard_type": str(data.get("hazard_type") or "Other"),
                    "title": str(data.get("title") or "") if "title" in cols else "",
                    "description": str(data.get("description") or ""),
                    "photo_path": data.get("photo_path"),
                    "location_text": data.get("location_text"),
                    "latitude": data.get("latitude"),
                    "longitude": data.get("longitude"),
                    "severity": str(data.get("severity") or "Caution"),
                    "status": str(data.get("status") or "Pending") if "status" in cols else "Pending",
                    "created_at": str(data.get("created_at") or ""),
                }
            )
        return results
    finally:
        conn.close()


def migrate_hazards(source_path: Path, target_url: str, dry_run: bool = False) -> dict:
    """Copy hazard rows from SQLite into `target_url` without touching the source DB."""
    rows = read_sqlite_hazards(source_path)
    summary = {"source_rows": len(rows), "inserted": 0, "skipped_existing": 0, "dry_run": dry_run}
    if dry_run or not rows:
        return summary

    manager = DatabaseManager(target_url)
    manager.create_schema()
    try:
        with manager.session() as session:
            existing_ids = set(session.scalars(select(Hazard.id)).all())
            for r in rows:
                if r["id"] in existing_ids:
                    summary["skipped_existing"] += 1
                    continue
                session.add(Hazard(**r))
                summary["inserted"] += 1

        # Advance PostgreSQL serial/identity sequence past max migrated ID.
        if manager.engine.dialect.name == "postgresql":
            with manager.engine.begin() as conn:
                conn.execute(
                    text(
                        "SELECT setval(pg_get_serial_sequence('hazards', 'id'), "
                        "COALESCE((SELECT MAX(id) FROM hazards), 1), true);"
                    )
                )
    finally:
        manager.dispose()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy SQLite hazards into PostgreSQL safely.")
    parser.add_argument("--source", type=Path, default=DB_PATH, help="Source SQLite DB path")
    parser.add_argument("--target", type=str, default="", help="Target SQLAlchemy DATABASE_URL")
    parser.add_argument("--dry-run", action="store_true", help="Inspect source rows without writing")
    args = parser.parse_args()

    if not args.dry_run and not args.target:
        parser.error("--target DATABASE_URL is required unless --dry-run is specified.")

    result = migrate_hazards(args.source, args.target, dry_run=args.dry_run)
    print(f"Migration result: {result}")


if __name__ == "__main__":
    main()
