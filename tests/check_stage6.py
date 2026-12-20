"""Stage 6 verification script for the Citizen Hazard Reporting System.

Run from project root:
    python tests/check_stage6.py

Uses temporary SQLite databases and upload directories so real project data
under `data/` is never polluted.
"""

from io import BytesIO
from pathlib import Path
import sqlite3
import sys
import tempfile

from PIL import Image
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    HAZARD_CATEGORIES,
    HAZARD_STATUS_PENDING,
    HAZARD_STATUS_RESOLVED,
    HAZARD_STATUS_VERIFIED,
    MAX_IMAGE_SIZE_MB,
)
from src.database import (  # noqa: E402
    HazardValidationError,
    create_hazard_report,
    get_hazard_counts,
    get_hazard_report,
    init_database,
    list_hazard_reports,
    resolve_hazard_image_path,
    save_hazard_image,
    update_hazard_status,
)
from src.geo_utils import (  # noqa: E402
    GeoValidationError,
    build_hazard_map,
    build_map_markers,
    has_valid_coordinates,
    parse_optional_coordinates,
)


def _make_image_bytes(fmt: str = "PNG", color: tuple = (30, 144, 255)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 48), color=color).save(buf, format=fmt)
    return buf.getvalue()


def _expect_error(fn, exc_type, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} for: {label}")


def _test_safe_legacy_migration(tmp_dir: Path) -> None:
    legacy_db = tmp_dir / "legacy_stage1.db"
    with sqlite3.connect(str(legacy_db)) as conn:
        conn.execute(
            """
            CREATE TABLE hazards (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                hazard_type TEXT NOT NULL,
                description TEXT NOT NULL,
                photo_path TEXT,
                location_text TEXT,
                latitude REAL,
                longitude REAL,
                severity TEXT NOT NULL DEFAULT 'Caution',
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """
        )
        conn.execute(
            "INSERT INTO hazards (hazard_type, description, latitude, longitude) VALUES (?, ?, ?, ?);",
            ("Pothole", "Existing Stage 1 record preserved", 12.9716, 77.5946),
        )
        conn.commit()

    # Running init_database migrates cleanly without losing the existing row
    init_database(legacy_db)
    reports = list_hazard_reports(db_path=legacy_db)
    assert len(reports) == 1
    assert reports[0]["description"] == "Existing Stage 1 record preserved"
    assert reports[0]["status"] == HAZARD_STATUS_PENDING
    assert reports[0]["title"] == ""


def _test_coordinates_and_map_helpers() -> None:
    assert parse_optional_coordinates("", "") == (None, None)
    assert parse_optional_coordinates(None, None) == (None, None)
    assert parse_optional_coordinates("12.9716", "77.5946") == (12.9716, 77.5946)
    assert has_valid_coordinates(0.0, 0.0) is True
    assert has_valid_coordinates(None, 77.5) is False
    assert has_valid_coordinates(91.0, 77.5) is False
    assert has_valid_coordinates(12.9, -181.0) is False
    assert has_valid_coordinates("abc", "def") is False
    assert has_valid_coordinates(float("nan"), 10.0) is False

    for bad_lat, bad_lon, label in (
        ("12.9", "", "missing lon"),
        ("", "77.5", "missing lat"),
        ("95", "77.5", "lat > 90"),
        ("-91", "77.5", "lat < -90"),
        ("12.9", "181", "lon > 180"),
        ("12.9", "-190", "lon < -180"),
        ("abc", "77.5", "non-numeric"),
        ("nan", "77.5", "nan"),
        ("inf", "77.5", "inf"),
    ):
        _expect_error(
            lambda a=bad_lat, b=bad_lon: parse_optional_coordinates(a, b),
            GeoValidationError,
            label,
        )


def _test_image_validation_and_safety(tmp_dir: Path) -> None:
    uploads = tmp_dir / "uploads"
    png_bytes = _make_image_bytes("PNG")
    jpg_bytes = _make_image_bytes("JPEG")

    # Valid uploads produce unique filenames and never overwrite
    name1 = save_hazard_image(png_bytes, "pothole.png", uploads_dir=uploads)
    name2 = save_hazard_image(png_bytes, "pothole.png", uploads_dir=uploads)
    name3 = save_hazard_image(jpg_bytes, "damaged.jpg", uploads_dir=uploads)
    assert name1 != name2, "Duplicate upload filenames must be made unique."
    assert resolve_hazard_image_path(name1, uploads_dir=uploads) is not None
    assert resolve_hazard_image_path(name3, uploads_dir=uploads) is not None

    # Path traversal rejected safely
    assert resolve_hazard_image_path("../secret.png", uploads_dir=uploads) is None
    assert resolve_hazard_image_path("sub/file.png", uploads_dir=uploads) is None
    assert resolve_hazard_image_path("missing_file.png", uploads_dir=uploads) is None

    # Invalid extension, empty bytes, fake image content, oversized image
    _expect_error(
        lambda: save_hazard_image(png_bytes, "notes.txt", uploads_dir=uploads),
        HazardValidationError,
        "unsupported extension",
    )
    _expect_error(
        lambda: save_hazard_image(b"", "empty.jpg", uploads_dir=uploads),
        HazardValidationError,
        "empty image",
    )
    _expect_error(
        lambda: save_hazard_image(b"not an image!", "fake.jpg", uploads_dir=uploads),
        HazardValidationError,
        "fake jpg content",
    )
    oversized = b"0" * (int(MAX_IMAGE_SIZE_MB * 1024 * 1024) + 10)
    _expect_error(
        lambda: save_hazard_image(oversized, "huge.png", uploads_dir=uploads),
        HazardValidationError,
        "oversized image",
    )


def _test_crud_filters_status_and_map(tmp_dir: Path) -> None:
    db_file = tmp_dir / "stage6.db"
    uploads = tmp_dir / "uploads_crud"
    photo_name = save_hazard_image(_make_image_bytes("JPEG"), "road.jpg", uploads_dir=uploads)

    # Every supported hazard category can be submitted
    created_ids = []
    for idx, cat in enumerate(HAZARD_CATEGORIES):
        has_coords = idx < 3  # Leave last 2 reports without coordinates
        rid = create_hazard_report(
            hazard_type=cat,
            title=f"{cat} near junction {idx + 1}",
            description=f"Reported {cat.lower()} observed on main lane.",
            photo_path=photo_name if idx == 0 else None,
            latitude=f"{12.97 + idx * 0.01:.4f}" if has_coords else "",
            longitude=f"{77.59 + idx * 0.01:.4f}" if has_coords else "",
            reported_at=f"2026-12-19 18:0{idx}:00",
            db_path=db_file,
        )
        created_ids.append(rid)

    assert len(created_ids) == 5

    # Required-field & validation checks
    _expect_error(
        lambda: create_hazard_report("Unknown", "T", "D", db_path=db_file),
        HazardValidationError,
        "invalid category",
    )
    _expect_error(
        lambda: create_hazard_report("Pothole", "   ", "Desc", db_path=db_file),
        HazardValidationError,
        "empty title",
    )
    _expect_error(
        lambda: create_hazard_report("Pothole", "Title", "   ", db_path=db_file),
        HazardValidationError,
        "empty description",
    )
    _expect_error(
        lambda: create_hazard_report("Pothole", "T", "D", latitude="100", longitude="77", db_path=db_file),
        HazardValidationError,
        "invalid coordinates",
    )
    _expect_error(
        lambda: create_hazard_report("Pothole", "T", "D", photo_path="../bad.jpg", db_path=db_file),
        HazardValidationError,
        "unsafe photo path",
    )

    # Persistence & parameterized filtering (including SQLi-like string)
    all_reports = list_hazard_reports(db_path=db_file)
    assert len(all_reports) == 5
    assert list_hazard_reports(category="Pothole", db_path=db_file)[0]["hazard_type"] == "Pothole"
    assert len(list_hazard_reports(category="Pothole' OR '1'='1", db_path=db_file)) == 0

    # Status updates & counts
    assert update_hazard_status(created_ids[0], HAZARD_STATUS_VERIFIED, db_path=db_file) is True
    assert update_hazard_status(created_ids[1], HAZARD_STATUS_RESOLVED, db_path=db_file) is True
    _expect_error(
        lambda: update_hazard_status(created_ids[0], "InvalidStatus", db_path=db_file),
        HazardValidationError,
        "invalid status",
    )
    counts = get_hazard_counts(db_path=db_file)
    assert counts == {"total": 5, "pending": 3, "verified": 1, "resolved": 1}
    assert len(list_hazard_reports(status=HAZARD_STATUS_VERIFIED, db_path=db_file)) == 1
    assert get_hazard_report(created_ids[0], db_path=db_file)["photo_path"] == photo_name

    # Reports without coordinates stay in table but are excluded from map markers
    markers = build_map_markers(all_reports)
    assert len(markers) == 3
    fmap = build_hazard_map(all_reports)
    assert fmap is not None
    assert build_hazard_map([r for r in all_reports if r["latitude"] is None]) is None


def _test_streamlit_ui_pages() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=45)
    assert not at.exception, at.exception
    for page in ("Hazard Reporting", "Risk Detection", "Rider Alerts", "Road Monitoring"):
        at.sidebar.button(key=f"nav_btn_{page}").click().run(timeout=30)
        assert not at.exception, f"Exception on {page}: {at.exception}"


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        _test_safe_legacy_migration(tmp_dir)
        _test_coordinates_and_map_helpers()
        _test_image_validation_and_safety(tmp_dir)
        _test_crud_filters_status_and_map(tmp_dir)
    _test_streamlit_ui_pages()
    print("Stage 6 checks PASSED:")
    print("  - Non-destructive legacy Stage 1 DB migration preserved existing records")
    print("  - All 5 hazard categories, required fields & coordinate validation verified")
    print("  - Valid JPG/PNG uploads, unique filenames, traversal/fake/oversized rejections verified")
    print("  - Parameterized CRUD, SQLi safety, category/status filters & status updates verified")
    print("  - Reports without coordinates remain in table and are excluded from map markers")
    print("  - Folium map builds cleanly for valid coordinates and returns None when empty")
    print("  - All 4 Streamlit navigation pages render cleanly")


if __name__ == "__main__":
    main()
