"""Password hashing + JWT access/refresh tokens. Pure functions, no DB."""
from __future__ import annotations

import datetime as _dt
import uuid

import jwt
from passlib.context import CryptContext

from app.core.config import get_settings

# pbkdf2_sha256 as the primary scheme (pure-python, dependency-stable); bcrypt
# retained so existing bcrypt hashes still verify. Swap primary via config/ADR.
_pwd = CryptContext(schemes=["pbkdf2_sha256", "bcrypt"], deprecated="auto")


def hash_password(password: str) -> str:
    return _pwd.hash(password)


def verify_password(password: str, hashed: str) -> bool:
    return _pwd.verify(password, hashed)


def _create_token(subject: str, token_type: str, ttl: _dt.timedelta, extra: dict | None) -> str:
    settings = get_settings()
    now = _dt.datetime.now(_dt.timezone.utc)
    payload = {
        "sub": str(subject),
        "type": token_type,
        "iat": now,
        "exp": now + ttl,
        "jti": uuid.uuid4().hex,
    }
    if extra:
        payload.update(extra)
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def create_access_token(subject: str, **extra) -> str:
    s = get_settings()
    return _create_token(subject, "access", _dt.timedelta(minutes=s.access_token_ttl_minutes), extra)


def create_refresh_token(subject: str, **extra) -> str:
    s = get_settings()
    return _create_token(subject, "refresh", _dt.timedelta(days=s.refresh_token_ttl_days), extra)


def decode_token(token: str, expected_type: str | None = None) -> dict:
    settings = get_settings()
    payload = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    if expected_type and payload.get("type") != expected_type:
        raise jwt.InvalidTokenError(f"expected '{expected_type}' token, got '{payload.get('type')}'")
    return payload
