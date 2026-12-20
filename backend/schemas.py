"""Pydantic v2 request and response schemas for the FastAPI backend (Stage 8.5)."""

from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: str = Field(..., min_length=5, max_length=255)
    full_name: str = Field(..., min_length=1, max_length=120)
    password: str = Field(..., min_length=8, max_length=128)
    confirm_password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)


class UserResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: int
    email: str
    full_name: str
    role: str
    is_active: bool
    created_at: str = ""


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class RoleUpdateRequest(BaseModel):
    role: str = Field(..., pattern="^(citizen|moderator|admin)$")


class HazardCreateRequest(BaseModel):
    hazard_type: str = Field(..., min_length=1, max_length=64)
    title: str = Field(..., min_length=1, max_length=120)
    description: str = Field(..., min_length=1, max_length=4000)
    latitude: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    location_text: Optional[str] = Field(default=None, max_length=255)
    severity: str = Field(default="Caution", max_length=32)
    reported_at: Optional[str] = Field(default=None, max_length=64)


class HazardStatusUpdateRequest(BaseModel):
    status: str = Field(..., pattern="^(Pending|Verified|Resolved)$")


class HazardResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: int
    hazard_type: str
    title: str
    description: str
    photo_path: Optional[str] = None
    location_text: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    severity: str
    status: str
    created_at: str
    reported_by_user_id: Optional[int] = None


class NearbyHazardResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: int
    hazard_type: str
    title: str
    description: str = ""
    photo_path: Optional[str] = None
    location_text: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    severity: str = "Caution"
    status: str
    created_at: str = ""
    reported_by_user_id: Optional[int] = None
    distance_m: float
    alert_level: str


class AuditLogResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: int
    user_id: Optional[int] = None
    action: str
    record_type: str
    record_id: Optional[str] = None
    previous_status: Optional[str] = None
    new_status: Optional[str] = None
    details: Optional[str] = None
    created_at: str


class VideoJobResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    owner_user_id: Optional[int] = None
    filename: str
    status: str
    progress_pct: int
    frames_processed: int
    total_frames: int
    result: Optional[Dict[str, object]] = None
    error_message: Optional[str] = None
    dispatch_mode: Optional[str] = None
    created_at: str = ""
    updated_at: str = ""


class HealthResponse(BaseModel):
    status: str
    service: str = "smart-road-safety-api"
    database: Optional[bool] = None
    storage_backend: Optional[str] = None
    worker: Optional[Dict[str, object]] = None
