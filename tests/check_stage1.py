"""Lightweight sanity check for Stage 1 (no YOLO, no GPS, no pytest needed).

Run from project root:
    python tests/check_stage1.py
"""

import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, REQUIRED_DIRS, ensure_directories  # noqa: E402
from src.database import get_database_status, init_database  # noqa: E402
from src.detector import get_model_availability, get_planned_supported_sources  # noqa: E402
from src.geo_utils import PLANNED_ALERT_THRESHOLDS  # noqa: E402
from src.risk_engine import get_risk_module_specs  # noqa: E402


def main() -> None:
    ensure_directories()
    for folder in REQUIRED_DIRS:
        assert folder.is_dir(), f"Missing directory: {folder}"

    db_file = init_database(DB_PATH)
    assert db_file.is_file(), f"Database file not created: {db_file}"

    with sqlite3.connect(str(db_file)) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
    assert "hazards" in tables, f"Expected 'hazards' table, found: {tables}"

    status = get_database_status(DB_PATH)
    assert status["initialized"] is True

    models = get_model_availability()
    assert models.primary_model_active is False, "YOLO should not be active in Stage 1."
    assert models.pothole_model_active is False, "Pothole model should stay separate in Stage 1."
    assert len(get_planned_supported_sources()) == 3
    assert len(get_risk_module_specs()) == 4
    assert len(PLANNED_ALERT_THRESHOLDS) == 3

    print("Stage 1 checks PASSED:")
    print(f"  - Directories verified: {len(REQUIRED_DIRS)}")
    print(f"  - SQLite DB initialized: {db_file}")
    print(f"  - Hazard record count: {status['record_count']}")
    print(f"  - Primary YOLO active: {models.primary_model_active} (Stage 2)")
    print(f"  - Pothole model present: {models.pothole_model_present} (separate)")


if __name__ == "__main__":
    main()
