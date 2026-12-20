"""Authentication, Argon2id hashing, JWT tokens, RBAC & privacy helpers (Stage 8.4).

Never stores plaintext passwords or logs secrets. If `AUTH_SECRET_KEY` is unset in
development, generates an ephemeral CSPRNG key in memory so no weak default secret
is ever shipped in source control.
"""

from datetime import datetime, timedelta, timezone
import logging
import re
import secrets
import threading
import time
from typing import Any, Dict, Iterable, Optional, Set

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
import jwt

from src.config import (
    APP_ENV,
    AUTH_SECRET_KEY,
    JWT_ALGORITHM,
    JWT_EXPIRE_MINUTES,
    MIN_PASSWORD_LENGTH,
    PUBLIC_COORD_DECIMALS,
    REDIS_URL,
    ROLE_ADMIN,
    ROLE_CITIZEN,
    ROLE_MODERATOR,
    USER_ROLES,
)

logger = logging.getLogger(__name__)
_PASSWORD_HASHER = PasswordHasher()
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_RUNTIME_DEV_SECRET = secrets.token_urlsafe(48)


class SecurityError(ValueError):
    """Raised on invalid credentials, password policy violations, or auth failures."""


class AuthorizationError(PermissionError):
    """Raised when an authenticated user lacks the required role."""


class RevocationStoreUnavailableError(RuntimeError):
    """Raised when Redis-backed JWT revocation is unavailable in fail-closed mode."""


class TokenRevocationStore:
    """Distributed JWT JTI revocation store backed by Redis with TTL expiration.

    - Stores revoked JTIs under `srs:revoked_jti:<jti>` with TTL equal to remaining
      token lifetime (`exp - now`).
    - When `fail_closed=True` (default in production), raises
      `RevocationStoreUnavailableError` if Redis cannot be reached — never silently
      accepting potentially revoked tokens.
    - When `fail_closed=False` (local dev/tests only), falls back to a warning-logged
      in-memory set if Redis is not reachable.
    """

    KEY_PREFIX = "srs:revoked_jti:"

    def __init__(
        self,
        redis_url: str = REDIS_URL,
        redis_client: Optional[Any] = None,
        fail_closed: Optional[bool] = None,
    ) -> None:
        self.redis_url = str(redis_url or REDIS_URL).strip()
        self._client = redis_client
        self.fail_closed = (APP_ENV == "production") if fail_closed is None else bool(fail_closed)
        self._dev_lock = threading.Lock()
        self._dev_revoked: Dict[str, float] = {}

    def _get_client(self):
        if self._client is not None:
            return self._client
        import redis

        self._client = redis.from_url(
            self.redis_url,
            decode_responses=True,
            socket_connect_timeout=1.5,
            socket_timeout=1.5,
        )
        return self._client

    def _prune_dev_expired(self, now_ts: float) -> None:
        expired = [k for k, exp_ts in self._dev_revoked.items() if exp_ts <= now_ts]
        for k in expired:
            del self._dev_revoked[k]

    def _key(self, jti: str) -> str:
        return f"{self.KEY_PREFIX}{jti}"

    def ping(self) -> bool:
        """Return True if Redis revocation store is reachable."""
        try:
            return bool(self._get_client().ping())
        except Exception:
            return False

    def revoke(self, jti: str, exp_timestamp: Optional[int] = None, default_ttl_s: int = JWT_EXPIRE_MINUTES * 60) -> None:
        """Persist a revoked JWT JTI until its expiration timestamp."""
        clean_jti = str(jti or "").strip()
        if not clean_jti:
            return
        now_ts = time.time()
        if exp_timestamp is not None:
            remaining = int(exp_timestamp - now_ts)
            if remaining <= 0:
                return  # Already expired; no need to store.
            ttl_s = max(1, remaining)
        else:
            ttl_s = max(60, int(default_ttl_s))

        try:
            client = self._get_client()
            client.setex(self._key(clean_jti), ttl_s, "1")
            return
        except Exception as exc:
            if self.fail_closed:
                raise RevocationStoreUnavailableError(
                    "Token revocation service (Redis) is unavailable."
                ) from exc
            logger.warning("Redis unavailable for JWT revocation; using dev-only in-memory fallback.")
            with self._dev_lock:
                self._prune_dev_expired(now_ts)
                self._dev_revoked[clean_jti] = now_ts + ttl_s

    def is_revoked(self, jti: str) -> bool:
        """Check whether a JWT JTI has been revoked."""
        clean_jti = str(jti or "").strip()
        if not clean_jti:
            return False
        try:
            client = self._get_client()
            if client.exists(self._key(clean_jti)):
                return True
        except Exception as exc:
            if self.fail_closed:
                raise RevocationStoreUnavailableError(
                    "Token revocation service (Redis) is unavailable."
                ) from exc
            logger.warning("Redis unavailable during JWT revocation check; using dev-only in-memory fallback.")
            with self._dev_lock:
                self._prune_dev_expired(time.time())
                return clean_jti in self._dev_revoked

        if not self.fail_closed:
            with self._dev_lock:
                self._prune_dev_expired(time.time())
                if clean_jti in self._dev_revoked:
                    return True
        return False


def get_jwt_secret() -> str:
    """Return configured secret key, rejecting empty secrets in production."""
    if AUTH_SECRET_KEY:
        return AUTH_SECRET_KEY
    if APP_ENV == "production":
        raise SecurityError(
            "AUTH_SECRET_KEY environment variable must be set in production."
        )
    return _RUNTIME_DEV_SECRET


def validate_email(email: str) -> str:
    cleaned = str(email or "").strip().lower()
    if not _EMAIL_RE.match(cleaned) or len(cleaned) > 255:
        raise SecurityError("Please provide a valid email address.")
    return cleaned


def validate_password_policy(password: str) -> None:
    """Enforce baseline password strength without restricting valid passphrases."""
    raw = str(password or "")
    if len(raw) < MIN_PASSWORD_LENGTH:
        raise SecurityError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters long.")
    if not any(ch.isalpha() for ch in raw) or not any(ch.isdigit() for ch in raw):
        raise SecurityError("Password must include at least one letter and one number.")


def hash_password(password: str) -> str:
    """Hash a password with Argon2id (never store plaintext)."""
    validate_password_policy(password)
    return _PASSWORD_HASHER.hash(password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a password against an Argon2id hash in constant time."""
    if not plain_password or not password_hash:
        return False
    try:
        return bool(_PASSWORD_HASHER.verify(password_hash, plain_password))
    except (VerifyMismatchError, InvalidHashError, ValueError):
        return False


def create_access_token(
    user_id: int,
    email: str,
    role: str,
    expires_minutes: int = JWT_EXPIRE_MINUTES,
) -> str:
    """Issue a signed JWT containing minimal identity claims."""
    if role not in USER_ROLES:
        raise SecurityError(f"Invalid role '{role}'.")
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(int(user_id)),
        "email": str(email),
        "role": str(role),
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=max(5, int(expires_minutes)))).timestamp()),
        "jti": secrets.token_hex(12),
    }
    return jwt.encode(payload, get_jwt_secret(), algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> Dict[str, object]:
    """Validate signature and expiration of a JWT access token."""
    raw = str(token or "").strip()
    if not raw:
        raise SecurityError("Authentication token is missing.")
    try:
        payload = jwt.decode(raw, get_jwt_secret(), algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError as exc:
        raise SecurityError("Authentication token has expired.") from exc
    except jwt.InvalidTokenError as exc:
        raise SecurityError("Invalid authentication token.") from exc
    return dict(payload)


def require_role(user_role: str, allowed_roles: Iterable[str]) -> None:
    """Enforce role-based access control."""
    allowed = {str(r).strip().lower() for r in allowed_roles}
    if str(user_role or "").strip().lower() not in allowed:
        raise AuthorizationError(
            f"Access denied: requires one of roles {sorted(allowed)}."
        )


def can_moderate(role: str) -> bool:
    return str(role or "").strip().lower() in (ROLE_MODERATOR, ROLE_ADMIN)


def can_admin(role: str) -> bool:
    return str(role or "").strip().lower() == ROLE_ADMIN


def can_submit(role: str) -> bool:
    return str(role or "").strip().lower() in (ROLE_CITIZEN, ROLE_MODERATOR, ROLE_ADMIN)


def round_coordinate_for_privacy(value: Optional[float], decimals: int = PUBLIC_COORD_DECIMALS) -> Optional[float]:
    """Round coordinates to reduce exact citizen location exposure on public views."""
    if value is None:
        return None
    try:
        return round(float(value), max(1, min(6, int(decimals))))
    except (TypeError, ValueError):
        return None


def public_hazard_view(
    hazard: Dict[str, object],
    viewer_role: Optional[str] = None,
    mask_exact_coords: bool = False,
) -> Dict[str, object]:
    """Redact reporter identity and optionally coarsen exact coordinates for public API."""
    view = dict(hazard)
    # Never expose internal reporter user ID to unprivileged/public callers.
    if not can_moderate(viewer_role or ""):
        view.pop("reported_by_user_id", None)
    if mask_exact_coords and not can_moderate(viewer_role or ""):
        view["latitude"] = round_coordinate_for_privacy(view.get("latitude"))
        view["longitude"] = round_coordinate_for_privacy(view.get("longitude"))
    return view
