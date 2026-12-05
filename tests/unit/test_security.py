import datetime as dt

import jwt
import pytest

from app.core import security


def test_password_hash_roundtrip():
    h = security.hash_password("s3cret-pass")
    assert h != "s3cret-pass"
    assert security.verify_password("s3cret-pass", h)
    assert not security.verify_password("wrong", h)


def test_access_token_roundtrip():
    tok = security.create_access_token("user-123", org="acme")
    payload = security.decode_token(tok, expected_type="access")
    assert payload["sub"] == "user-123"
    assert payload["type"] == "access"
    assert payload["org"] == "acme"
    assert "jti" in payload


def test_refresh_type_mismatch_rejected():
    tok = security.create_refresh_token("user-123")
    with pytest.raises(jwt.InvalidTokenError):
        security.decode_token(tok, expected_type="access")


def test_expired_token_rejected(monkeypatch):
    def _expired(subject, token_type, ttl, extra):
        s = security.get_settings()
        now = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=1)
        payload = {"sub": subject, "type": token_type, "iat": now, "exp": now - ttl}
        return jwt.encode(payload, s.jwt_secret, algorithm=s.jwt_algorithm)

    monkeypatch.setattr(security, "_create_token", _expired)
    tok = security.create_access_token("u")
    with pytest.raises(jwt.ExpiredSignatureError):
        security.decode_token(tok)
