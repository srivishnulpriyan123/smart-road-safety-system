"""HTTP client connecting Streamlit to the centralized FastAPI backend (Stages 8.5 & 8.7).

When `API_BASE_URL` is configured, Streamlit uses this client exclusively for
shared hazard reporting, image storage, authentication, RBAC, and rider proximity
queries — never silently mixing local SQLite data with remote PostgreSQL data.
"""

from typing import Dict, List, Optional

import requests

from src.config import (
    ALERT_CAUTION_RADIUS_M,
    ALERT_HIGH_RADIUS_M,
    ALERT_WARNING_RADIUS_M,
    API_BASE_URL,
)


class APIClientError(RuntimeError):
    """Raised when an API call fails, times out, or returns an HTTP error status."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class BackendAPIClient:
    """Typed wrapper around the Smart Road Safety FastAPI service."""

    def __init__(self, base_url: str = API_BASE_URL, timeout_s: float = 10.0) -> None:
        self.base_url = str(base_url or "").strip().rstrip("/")
        self.timeout_s = float(timeout_s)

    @property
    def configured(self) -> bool:
        return bool(self.base_url)

    def _headers(self, token: Optional[str] = None) -> Dict[str, str]:
        return {"Authorization": f"Bearer {token}"} if token else {}

    def _handle_response_error(self, resp: requests.Response) -> None:
        if resp.status_code < 400:
            return
        try:
            detail = resp.json().get("detail", "")
        except Exception:
            detail = ""
        detail_str = str(detail).strip()
        if resp.status_code == 401:
            msg = detail_str or "Authentication required or session expired. Please sign in again."
        elif resp.status_code == 403:
            msg = detail_str or "Permission denied. Your role cannot perform this action."
        elif resp.status_code == 404:
            msg = detail_str or "Requested record or image was not found."
        elif resp.status_code == 413:
            msg = detail_str or "Uploaded file exceeds the allowed size limit."
        elif resp.status_code == 429:
            msg = "Too many requests. Please wait a moment and try again."
        elif resp.status_code == 503:
            msg = detail_str or "Backend service is temporarily unavailable."
        else:
            msg = detail_str or f"Backend request failed (HTTP {resp.status_code})."
        raise APIClientError(msg, status_code=resp.status_code)

    def _request_raw(self, method: str, path: str, **kwargs) -> requests.Response:
        if not self.configured:
            raise APIClientError("API_BASE_URL is not configured.")
        url = f"{self.base_url}{path}"
        try:
            resp = requests.request(method, url, timeout=self.timeout_s, **kwargs)
        except requests.Timeout as exc:
            raise APIClientError("Backend request timed out. Please try again.") from exc
        except requests.RequestException as exc:
            raise APIClientError(f"Backend service unreachable: {type(exc).__name__}.") from exc
        self._handle_response_error(resp)
        return resp

    def _request(self, method: str, path: str, **kwargs):
        resp = self._request_raw(method, path, **kwargs)
        if not resp.content:
            return {}
        try:
            return resp.json()
        except ValueError as exc:
            raise APIClientError("Backend returned an invalid JSON response.") from exc

    # --- Health ---
    def health(self) -> dict:
        return self._request("GET", "/healthz")

    def ready(self) -> dict:
        return self._request("GET", "/readyz")

    # --- Auth ---
    def register(
        self,
        email: str,
        full_name: str,
        password: str,
        confirm_password: str,
    ) -> dict:
        return self._request(
            "POST",
            "/api/auth/register",
            json={
                "email": email,
                "full_name": full_name,
                "password": password,
                "confirm_password": confirm_password,
            },
        )

    def login(self, email: str, password: str) -> dict:
        return self._request(
            "POST",
            "/api/auth/login",
            json={"email": email, "password": password},
        )

    def logout(self, token: str) -> dict:
        return self._request("POST", "/api/auth/logout", headers=self._headers(token))

    def me(self, token: str) -> dict:
        return self._request("GET", "/api/auth/me", headers=self._headers(token))

    # --- Hazards CRUD ---
    def get_hazard_counts(self) -> Dict[str, int]:
        data = self._request("GET", "/api/hazards/counts")
        return {
            "total": int(data.get("total", 0)),
            "pending": int(data.get("pending", 0)),
            "verified": int(data.get("verified", 0)),
            "resolved": int(data.get("resolved", 0)),
        }

    def create_hazard(
        self,
        token: str,
        hazard_type: str,
        title: str,
        description: str,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        location_text: Optional[str] = None,
        severity: str = "Caution",
        reported_at: Optional[str] = None,
    ) -> dict:
        payload = {
            "hazard_type": hazard_type,
            "title": title,
            "description": description,
            "latitude": latitude,
            "longitude": longitude,
            "location_text": location_text,
            "severity": severity,
            "reported_at": reported_at,
        }
        return self._request("POST", "/api/hazards", json=payload, headers=self._headers(token))

    def list_hazards(
        self,
        category: Optional[str] = None,
        status: Optional[str] = None,
        token: Optional[str] = None,
        mask_coords: bool = False,
    ) -> List[dict]:
        params: Dict[str, object] = {}
        if category and category != "All":
            params["category"] = category
        if status and status != "All":
            params["status"] = status
        if mask_coords:
            params["mask_coords"] = "true"
        return self._request("GET", "/api/hazards", params=params, headers=self._headers(token))

    def get_hazard(
        self,
        hazard_id: int,
        token: Optional[str] = None,
        mask_coords: bool = False,
    ) -> dict:
        params = {"mask_coords": "true"} if mask_coords else None
        return self._request(
            "GET",
            f"/api/hazards/{int(hazard_id)}",
            params=params,
            headers=self._headers(token),
        )

    def update_hazard_status(self, token: str, hazard_id: int, new_status: str) -> dict:
        return self._request(
            "PATCH",
            f"/api/hazards/{int(hazard_id)}/status",
            json={"status": new_status},
            headers=self._headers(token),
        )

    def delete_hazard(self, token: str, hazard_id: int) -> dict:
        return self._request(
            "DELETE",
            f"/api/hazards/{int(hazard_id)}",
            headers=self._headers(token),
        )

    # --- Hazard Photos ---
    def upload_hazard_photo(
        self,
        token: str,
        hazard_id: int,
        file_bytes: bytes,
        filename: str,
    ) -> dict:
        lower = str(filename or "").lower()
        content_type = "image/png" if lower.endswith(".png") else "image/jpeg"
        return self._request(
            "POST",
            f"/api/hazards/{int(hazard_id)}/photo",
            headers=self._headers(token),
            files={"file": (filename or "upload.jpg", file_bytes, content_type)},
        )

    def get_hazard_photo_bytes(self, hazard_id: int) -> Optional[bytes]:
        try:
            resp = self._request_raw("GET", f"/api/hazards/{int(hazard_id)}/photo")
            return resp.content or None
        except APIClientError as exc:
            if exc.status_code == 404:
                return None
            raise

    def get_hazard_photo_url(self, hazard_id: int) -> Optional[str]:
        data = self._request("GET", f"/api/hazards/{int(hazard_id)}/photo-url")
        return data.get("presigned_url")

    # --- Rider Proximity Alerts ---
    def nearby_hazards(
        self,
        lat: float,
        lon: float,
        high_radius_m: float = ALERT_HIGH_RADIUS_M,
        warning_radius_m: float = ALERT_WARNING_RADIUS_M,
        caution_radius_m: float = ALERT_CAUTION_RADIUS_M,
        token: Optional[str] = None,
    ) -> List[dict]:
        return self._request(
            "GET",
            "/api/hazards/nearby",
            params={
                "lat": float(lat),
                "lon": float(lon),
                "high_radius_m": float(high_radius_m),
                "warning_radius_m": float(warning_radius_m),
                "caution_radius_m": float(caution_radius_m),
            },
            headers=self._headers(token),
        )
