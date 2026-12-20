"""Geolocation validation, Haversine distance, rider alerts, and map helpers (Stages 6 & 7).

Preserves Stage 1 `PLANNED_ALERT_THRESHOLDS` placeholder and all Stage 6 helpers.
No fake GPS coordinates are ever invented as live location data.
"""

import html
import math
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from src.config import (
    ACTIVE_ALERT_STATUSES,
    ALERT_CAUTION_RADIUS_M,
    ALERT_COOLDOWN_SECONDS,
    ALERT_HIGH_RADIUS_M,
    ALERT_LEVEL_CAUTION,
    ALERT_LEVEL_HIGH,
    ALERT_LEVEL_SAFE,
    ALERT_LEVEL_WARNING,
    ALERT_WARNING_RADIUS_M,
    HAZARD_STATUS_PENDING,
    HAZARD_STATUS_RESOLVED,
    HAZARD_STATUS_VERIFIED,
)

PLANNED_ALERT_THRESHOLDS = (
    ("Safe", "> 300 m", "No reported hazard immediately ahead."),
    ("Caution", "100 m – 300 m", "Approaching a reported hazard zone — reduce speed."),
    ("Danger", "< 100 m", "Close to a reported pothole or road obstacle."),
)

STATUS_MARKER_COLORS = {
    HAZARD_STATUS_PENDING: "orange",
    HAZARD_STATUS_VERIFIED: "red",
    HAZARD_STATUS_RESOLVED: "green",
}


class GeoValidationError(ValueError):
    """Raised when latitude/longitude values are incomplete or out of range."""


def has_valid_coordinates(latitude: object, longitude: object) -> bool:
    """Return True only when both latitude and longitude are finite and in range."""
    if latitude is None or longitude is None:
        return False
    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return False
    return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0


def parse_optional_coordinates(
    latitude: Optional[object],
    longitude: Optional[object],
) -> Tuple[Optional[float], Optional[float]]:
    """Parse optional manual lat/lon inputs strictly without inventing values."""
    lat_str = "" if latitude is None else str(latitude).strip()
    lon_str = "" if longitude is None else str(longitude).strip()

    if not lat_str and not lon_str:
        return None, None
    if bool(lat_str) != bool(lon_str):
        raise GeoValidationError(
            "Please enter both latitude and longitude, or leave both blank."
        )

    try:
        lat = float(lat_str)
        lon = float(lon_str)
    except ValueError as exc:
        raise GeoValidationError(
            "Latitude and longitude must be valid decimal numbers."
        ) from exc

    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise GeoValidationError("Latitude and longitude must be finite numbers.")
    if not (-90.0 <= lat <= 90.0):
        raise GeoValidationError("Latitude must be between -90 and 90 degrees.")
    if not (-180.0 <= lon <= 180.0):
        raise GeoValidationError("Longitude must be between -180 and 180 degrees.")

    return lat, lon


def build_map_markers(reports: Iterable[Dict[str, object]]) -> List[Dict[str, object]]:
    """Extract map marker dictionaries for reports with valid coordinates only."""
    markers: List[Dict[str, object]] = []
    for report in reports:
        lat = report.get("latitude")
        lon = report.get("longitude")
        if not has_valid_coordinates(lat, lon):
            continue
        status = str(report.get("status") or HAZARD_STATUS_PENDING)
        markers.append(
            {
                "id": int(report["id"]),
                "category": str(report.get("hazard_type") or "Other"),
                "title": str(report.get("title") or ""),
                "status": status,
                "latitude": float(lat),
                "longitude": float(lon),
                "created_at": str(report.get("created_at") or ""),
                "color": STATUS_MARKER_COLORS.get(status, "blue"),
            }
        )
    return markers


def build_hazard_map(reports: Iterable[Dict[str, object]]):
    """Build an interactive Folium map centered on real reported coordinates.

    Returns `None` if no reports have valid coordinates (never invents a location).
    """
    markers = build_map_markers(reports)
    if not markers:
        return None

    import folium

    avg_lat = sum(m["latitude"] for m in markers) / len(markers)
    avg_lon = sum(m["longitude"] for m in markers) / len(markers)
    zoom = 14 if len(markers) == 1 else 12

    fmap = folium.Map(location=[avg_lat, avg_lon], zoom_start=zoom, control_scale=True)
    for m in markers:
        safe_title = html.escape(m["title"] or f"Report #{m['id']}")
        safe_cat = html.escape(m["category"])
        safe_status = html.escape(m["status"])
        safe_time = html.escape(m["created_at"])
        popup_html = (
            f"<b>#{m['id']} — {safe_title}</b><br>"
            f"Category: {safe_cat}<br>"
            f"Status: {safe_status}<br>"
            f"Reported: {safe_time}<br>"
            f"Coords: {m['latitude']:.6f}, {m['longitude']:.6f}"
        )
        folium.Marker(
            location=[m["latitude"], m["longitude"]],
            tooltip=f"#{m['id']} {m['category']} ({m['status']})",
            popup=folium.Popup(popup_html, max_width=260),
            icon=folium.Icon(color=m["color"], icon="info-sign"),
        ).add_to(fmap)

    return fmap


# ---------------------------------------------------------------------------
# Stage 7: Haversine Distance, Proximity Alerts & Duplicate Prevention
# ---------------------------------------------------------------------------

EARTH_RADIUS_METERS = 6_371_000.0

ALERT_LEVEL_RANK = {
    ALERT_LEVEL_SAFE: 0,
    ALERT_LEVEL_CAUTION: 1,
    ALERT_LEVEL_WARNING: 2,
    ALERT_LEVEL_HIGH: 3,
}

ALERT_LEVEL_STYLES: Dict[str, Dict[str, str]] = {
    ALERT_LEVEL_SAFE: {
        "color": "#16a34a",
        "bg": "rgba(22, 163, 74, 0.14)",
        "border": "rgba(22, 163, 74, 0.45)",
        "marker": "green",
    },
    ALERT_LEVEL_CAUTION: {
        "color": "#ca8a04",
        "bg": "rgba(202, 138, 4, 0.14)",
        "border": "rgba(202, 138, 4, 0.45)",
        "marker": "beige",
    },
    ALERT_LEVEL_WARNING: {
        "color": "#ea580c",
        "bg": "rgba(234, 88, 12, 0.14)",
        "border": "rgba(234, 88, 12, 0.45)",
        "marker": "orange",
    },
    ALERT_LEVEL_HIGH: {
        "color": "#dc2626",
        "bg": "rgba(220, 38, 38, 0.16)",
        "border": "rgba(220, 38, 38, 0.50)",
        "marker": "red",
    },
}


def haversine_distance_meters(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """Compute great-circle distance in metres between two valid lat/lon pairs."""
    if not (has_valid_coordinates(lat1, lon1) and has_valid_coordinates(lat2, lon2)):
        raise GeoValidationError("Valid finite latitude/longitude pairs are required for distance calculation.")

    phi1 = math.radians(float(lat1))
    phi2 = math.radians(float(lat2))
    dphi = math.radians(float(lat2) - float(lat1))
    dlambda = math.radians(float(lon2) - float(lon1))

    a = (
        math.sin(dphi * 0.5) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda * 0.5) ** 2
    )
    a = max(0.0, min(1.0, a))
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return EARTH_RADIUS_METERS * c


def offset_coordinates_north(lat: float, lon: float, meters_north: float) -> Tuple[float, float]:
    """Shift coordinates northward by `meters_north` for explicitly labeled demo testing."""
    delta_lat = float(meters_north) / 111_320.0
    new_lat = max(-90.0, min(90.0, float(lat) + delta_lat))
    return round(new_lat, 6), round(float(lon), 6)


def format_distance(meters: float) -> str:
    """Format distance in metres or kilometres."""
    if meters < 1000.0:
        return f"{meters:.0f} m"
    return f"{meters / 1000.0:.2f} km"


def classify_proximity_alert(
    distance_m: float,
    high_radius_m: float = ALERT_HIGH_RADIUS_M,
    warning_radius_m: float = ALERT_WARNING_RADIUS_M,
    caution_radius_m: float = ALERT_CAUTION_RADIUS_M,
) -> str:
    """Classify a single distance in metres into HIGH ALERT, WARNING, CAUTION, or SAFE."""
    if distance_m <= high_radius_m:
        return ALERT_LEVEL_HIGH
    if distance_m <= warning_radius_m:
        return ALERT_LEVEL_WARNING
    if distance_m <= caution_radius_m:
        return ALERT_LEVEL_CAUTION
    return ALERT_LEVEL_SAFE


def find_nearby_hazards(
    rider_lat: float,
    rider_lon: float,
    reports: Iterable[Dict[str, object]],
    high_radius_m: float = ALERT_HIGH_RADIUS_M,
    warning_radius_m: float = ALERT_WARNING_RADIUS_M,
    caution_radius_m: float = ALERT_CAUTION_RADIUS_M,
    included_statuses: Tuple[str, ...] = ACTIVE_ALERT_STATUSES,
) -> List[Dict[str, object]]:
    """Return active hazards within `caution_radius_m`, sorted nearest first.

    Only Pending and Verified reports (by default) with valid coordinates are
    included. Resolved reports are excluded. Never invents direction of travel.
    """
    if not has_valid_coordinates(rider_lat, rider_lon):
        raise GeoValidationError("Rider coordinates are invalid or out of range.")

    # Ensure monotonic threshold ordering cleanly.
    high_r = max(1.0, float(high_radius_m))
    warn_r = max(high_r, float(warning_radius_m))
    caut_r = max(warn_r, float(caution_radius_m))

    nearby: List[Dict[str, object]] = []
    allowed_statuses = set(included_statuses)

    for rep in reports:
        status = str(rep.get("status") or HAZARD_STATUS_PENDING)
        if status not in allowed_statuses:
            continue
        hlat = rep.get("latitude")
        hlon = rep.get("longitude")
        if not has_valid_coordinates(hlat, hlon):
            continue

        dist_m = haversine_distance_meters(float(rider_lat), float(rider_lon), float(hlat), float(hlon))
        level = classify_proximity_alert(dist_m, high_r, warn_r, caut_r)
        if level == ALERT_LEVEL_SAFE:
            continue

        nearby.append(
            {
                "id": int(rep["id"]),
                "hazard_type": str(rep.get("hazard_type") or "Other"),
                "title": str(rep.get("title") or f"Hazard #{rep['id']}"),
                "description": str(rep.get("description") or ""),
                "status": status,
                "latitude": float(hlat),
                "longitude": float(hlon),
                "created_at": str(rep.get("created_at") or ""),
                "photo_path": rep.get("photo_path"),
                "distance_m": dist_m,
                "alert_level": level,
            }
        )

    nearby.sort(key=lambda item: item["distance_m"])
    return nearby


@dataclass
class AlertEmission:
    """Represents one proximity alert evaluation for a hazard ID."""

    hazard_id: int
    level: str
    distance_m: float
    title: str
    hazard_type: str
    status: str
    message: str


class RiderAlertTracker:
    """Deduplicates repeated proximity alerts while reactivating when riders return.

    Rules:
    - First entry into the alert radius emits a new alert.
    - Remaining in range at the same or lower level suppresses duplicates during
      cooldown.
    - Escalating to a higher alert level (e.g., CAUTION -> HIGH ALERT) emits an
      updated alert immediately.
    - Leaving the alert radius clears that hazard ID so returning later triggers
      a fresh alert (never permanently suppressed).
    """

    def __init__(self, cooldown_seconds: float = ALERT_COOLDOWN_SECONDS) -> None:
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        # {hazard_id: (last_level, last_emitted_timestamp)}
        self._active: Dict[int, Tuple[str, float]] = {}

    def reset(self) -> None:
        """Clear all active alert state."""
        self._active.clear()

    @property
    def active_hazard_ids(self) -> List[int]:
        """Return currently tracked active hazard IDs."""
        return sorted(self._active.keys())

    def evaluate(
        self,
        nearby_hazards: List[Dict[str, object]],
        now_ts: Optional[float] = None,
    ) -> List[AlertEmission]:
        """Return newly triggered or escalated alerts and clear out-of-range IDs."""
        ts = time.monotonic() if now_ts is None else float(now_ts)
        current_ids = {int(h["id"]) for h in nearby_hazards}

        # Clear hazards that are no longer within the alert radius so returning later reactivates them.
        for hid in list(self._active.keys()):
            if hid not in current_ids:
                del self._active[hid]

        emitted: List[AlertEmission] = []
        for h in nearby_hazards:
            hid = int(h["id"])
            level = str(h["alert_level"])
            dist_m = float(h["distance_m"])
            prev = self._active.get(hid)

            should_emit = False
            if prev is None:
                should_emit = True
            else:
                prev_level, prev_ts = prev
                if ALERT_LEVEL_RANK.get(level, 0) > ALERT_LEVEL_RANK.get(prev_level, 0):
                    should_emit = True
                elif self.cooldown_seconds > 0.0 and (ts - prev_ts) >= self.cooldown_seconds:
                    should_emit = True

            if should_emit:
                self._active[hid] = (level, ts)
                emitted.append(
                    AlertEmission(
                        hazard_id=hid,
                        level=level,
                        distance_m=dist_m,
                        title=str(h["title"]),
                        hazard_type=str(h["hazard_type"]),
                        status=str(h["status"]),
                        message=(
                            f"{level}: {h['hazard_type']} — '{h['title']}' "
                            f"within {format_distance(dist_m)} of rider location."
                        ),
                    )
                )

        return emitted


def build_rider_alert_map(
    rider_lat: float,
    rider_lon: float,
    nearby_hazards: Iterable[Dict[str, object]],
    high_radius_m: float = ALERT_HIGH_RADIUS_M,
    warning_radius_m: float = ALERT_WARNING_RADIUS_M,
    caution_radius_m: float = ALERT_CAUTION_RADIUS_M,
    location_source: str = "Manual Entry",
):
    """Build a Folium map showing the rider, alert rings, and nearby hazard markers."""
    if not has_valid_coordinates(rider_lat, rider_lon):
        return None

    import folium

    fmap = folium.Map(location=[float(rider_lat), float(rider_lon)], zoom_start=15, control_scale=True)

    # Alert zone circles centered on the rider position
    for radius, color, label in (
        (float(caution_radius_m), "#ca8a04", f"Caution ({caution_radius_m:.0f} m)"),
        (float(warning_radius_m), "#ea580c", f"Warning ({warning_radius_m:.0f} m)"),
        (float(high_radius_m), "#dc2626", f"High Alert ({high_radius_m:.0f} m)"),
    ):
        folium.Circle(
            location=[float(rider_lat), float(rider_lon)],
            radius=radius,
            color=color,
            weight=1.5,
            fill=True,
            fill_opacity=0.06,
            tooltip=label,
        ).add_to(fmap)

    safe_source = html.escape(str(location_source))
    folium.Marker(
        location=[float(rider_lat), float(rider_lon)],
        tooltip=f"Rider ({safe_source})",
        popup=folium.Popup(
            f"<b>Rider Location</b><br>Source: {safe_source}<br>"
            f"Coords: {float(rider_lat):.6f}, {float(rider_lon):.6f}",
            max_width=240,
        ),
        icon=folium.Icon(color="blue", icon="user"),
    ).add_to(fmap)

    for h in nearby_hazards:
        level = str(h.get("alert_level") or ALERT_LEVEL_CAUTION)
        marker_color = ALERT_LEVEL_STYLES.get(level, ALERT_LEVEL_STYLES[ALERT_LEVEL_CAUTION])["marker"]
        safe_title = html.escape(str(h.get("title") or f"Hazard #{h['id']}"))
        safe_cat = html.escape(str(h.get("hazard_type") or "Other"))
        safe_status = html.escape(str(h.get("status") or ""))
        safe_time = html.escape(str(h.get("created_at") or ""))
        dist_label = format_distance(float(h.get("distance_m") or 0.0))
        popup_html = (
            f"<b>{html.escape(level)} — #{h['id']} {safe_title}</b><br>"
            f"Category: {safe_cat}<br>"
            f"Distance: {dist_label}<br>"
            f"Status: {safe_status}<br>"
            f"Reported: {safe_time}"
        )
        folium.Marker(
            location=[float(h["latitude"]), float(h["longitude"])],
            tooltip=f"{level}: {safe_cat} ({dist_label})",
            popup=folium.Popup(popup_html, max_width=260),
            icon=folium.Icon(color=marker_color, icon="warning-sign"),
        ).add_to(fmap)

    return fmap
