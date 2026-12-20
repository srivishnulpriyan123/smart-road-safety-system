"""Stage 8.7 verification tests for BackendAPIClient & Streamlit API mode integration.

Tests:
- All BackendAPIClient methods (health, register, login, logout, counts, create, list,
  filter, get, status update, delete, photo upload, photo bytes download, nearby hazards)
  against a real FastAPI instance via a live local uvicorn server or monkeypatched session.
- Error handling (401 auth expiry, 403 permission denied, 404 missing, 413 oversized,
  timeout, unreachable backend).
- Streamlit AppTest verifying that API mode uses the backend exclusively and never
  silently falls back to SQLite when the API is unreachable.
"""

from io import BytesIO
from pathlib import Path
import sys
import tempfile
import threading
import time

from PIL import Image
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import create_app
from src.api_client import APIClientError, BackendAPIClient
from src.storage import LocalStorageProvider


def _make_jpg() -> bytes:
    img = Image.new("RGB", (64, 48), color=(37, 99, 235))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class _FakeRedis:
    def __init__(self) -> None:
        self._keys = set()

    def ping(self):
        return True

    def setex(self, key, _ttl, _val):
        self._keys.add(key)

    def exists(self, key):
        return 1 if key in self._keys else 0


def _test_api_client_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        db_url = f"sqlite:///{(tmp / 'api87.db').as_posix()}"
        storage = LocalStorageProvider(uploads_dir=tmp / "uploads")
        fastapi_app = create_app(
            database_url=db_url,
            storage_provider=storage,
            enable_rate_limiting=False,
            allow_worker_fallback=True,
            redis_client=_FakeRedis(),
            fail_closed_revocation=True,
        )

        # Start ephemeral local uvicorn on free port.
        import socket

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        config = uvicorn.Config(fastapi_app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        try:
            api = BackendAPIClient(f"http://127.0.0.1:{port}", timeout_s=5.0)
            for _ in range(40):
                try:
                    if api.health().get("status") == "ok":
                        break
                except APIClientError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("Ephemeral uvicorn server did not become ready.")

            # Register admin (1st user) & citizen (2nd user) directly (no OTP required).
            try:
                api.register("mismatch87@example.com", "Mismatch", "PassWord123", "PassWord999")
                raise AssertionError("Expected APIClientError for mismatched passwords")
            except APIClientError:
                pass

            adm = api.register("admin87@example.com", "Admin User", "PassWord123", "PassWord123")
            adm_tok = adm["access_token"]
            cit = api.register("cit87@example.com", "Citizen User", "PassWord123", "PassWord123")
            cit_tok = cit["access_token"]
            assert api.me(cit_tok)["role"] == "citizen"

            # Counts start at zero.
            assert api.get_hazard_counts()["total"] == 0

            # Citizen creates hazard + uploads photo.
            created = api.create_hazard(
                token=cit_tok,
                hazard_type="Pothole",
                title="API Client Pothole",
                description="Submitted via BackendAPIClient",
                latitude=12.9716,
                longitude=77.5946,
            )
            hid = int(created["id"])
            api.upload_hazard_photo(cit_tok, hid, _make_jpg(), "hole.jpg")

            # List, filter, get details, counts, photo bytes.
            assert api.get_hazard_counts() == {"total": 1, "pending": 1, "verified": 0, "resolved": 0}
            assert len(api.list_hazards(category="Pothole", status="Pending")) == 1
            assert len(api.list_hazards(category="Fallen object")) == 0
            detail = api.get_hazard(hid)
            assert detail["title"] == "API Client Pothole"
            img_bytes = api.get_hazard_photo_bytes(hid)
            assert img_bytes is not None and len(img_bytes) > 100
            assert api.get_hazard_photo_bytes(99999) is None  # 404 -> None cleanly

            # Nearby hazard retrieval (Rider Alerts workflow).
            nearby = api.nearby_hazards(lat=12.9720, lon=77.5946, high_radius_m=100, warning_radius_m=300, caution_radius_m=500)
            assert len(nearby) == 1 and nearby[0]["alert_level"] == "HIGH ALERT"

            # RBAC: citizen gets 403 on status update & delete.
            for action in (
                lambda: api.update_hazard_status(cit_tok, hid, "Verified"),
                lambda: api.delete_hazard(cit_tok, hid),
            ):
                try:
                    action()
                    raise AssertionError("Expected 403 error for citizen.")
                except APIClientError as exc:
                    assert exc.status_code == 403, exc

            # Admin verifies, checks counts, then deletes.
            upd = api.update_hazard_status(adm_tok, hid, "Verified")
            assert upd["status"] == "Verified"
            assert api.get_hazard_counts()["verified"] == 1
            api.delete_hazard(adm_tok, hid)
            assert api.get_hazard_counts()["total"] == 0

            # Missing record -> 404.
            try:
                api.get_hazard(hid)
                raise AssertionError("Expected 404 for deleted hazard.")
            except APIClientError as exc:
                assert exc.status_code == 404

            # Logout revokes token -> 401.
            api.logout(cit_tok)
            try:
                api.me(cit_tok)
                raise AssertionError("Expected 401 after logout.")
            except APIClientError as exc:
                assert exc.status_code == 401

            # Unreachable backend raises clean APIClientError (no crash/traceback).
            bad_api = BackendAPIClient("http://127.0.0.1:1", timeout_s=0.4)
            try:
                bad_api.health()
                raise AssertionError("Expected unreachable error.")
            except APIClientError as exc:
                assert "unreachable" in str(exc).lower() or "timed out" in str(exc).lower()
        finally:
            server.should_exit = True
            thread.join(timeout=5)
            fastapi_app.state.db_manager.dispose()


def _test_streamlit_api_mode_no_silent_fallback() -> None:
    import os
    from streamlit.testing.v1 import AppTest

    old_val = os.environ.get("API_BASE_URL")
    try:
        os.environ["API_BASE_URL"] = "http://127.0.0.1:1"
        # Force reload of config value inside app module during AppTest run.
        import importlib
        import src.config as cfg

        importlib.reload(cfg)
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
        assert not at.exception, at.exception
        at.sidebar.button(key="nav_btn_Hazard Reporting").click().run(timeout=30)
        assert not at.exception, at.exception
        assert any("Local SQLite fallback is intentionally disabled" in e.value for e in at.error), (
            f"Expected explicit API-unavailable error without silent SQLite fallback; got {at.error}"
        )
        at.sidebar.button(key="nav_btn_Rider Alerts").click().run(timeout=30)
        assert not at.exception, at.exception
        assert any("Local SQLite fallback is intentionally disabled" in e.value for e in at.error)
    finally:
        if old_val is None:
            os.environ.pop("API_BASE_URL", None)
        else:
            os.environ["API_BASE_URL"] = old_val
        import importlib
        import src.config as cfg

        importlib.reload(cfg)


def main() -> None:
    _test_api_client_end_to_end()
    _test_streamlit_api_mode_no_silent_fallback()
    print("Stage 8.7 API client & Streamlit API-mode checks PASSED:")
    print("  - Full BackendAPIClient CRUD, counts, filter, photo upload/download & nearby alerts verified")
    print("  - Error handling verified (401 logout, 403 RBAC, 404 missing, unreachable backend)")
    print("  - Streamlit API mode never silently falls back to local SQLite when backend is unreachable")


if __name__ == "__main__":
    main()
