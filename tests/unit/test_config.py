from app.core.config import Settings


def test_defaults():
    s = Settings()
    assert s.embed_dim == 3072
    assert s.chat_model == "gpt-4o-mini"


def test_cors_csv_parsing():
    s = Settings(cors_origins="http://a.com, http://b.com")
    assert s.cors_origins == ["http://a.com", "http://b.com"]


def test_production_requires_a_real_jwt_secret():
    import pytest
    from pydantic import ValidationError

    from app.core.config import DEV_JWT_SECRET, Settings

    assert len(DEV_JWT_SECRET.encode()) >= 32
    Settings(environment="development", jwt_secret=DEV_JWT_SECRET)  # fine locally
    with pytest.raises(ValidationError):
        Settings(environment="production", jwt_secret=DEV_JWT_SECRET)
    with pytest.raises(ValidationError):
        Settings(environment="production", jwt_secret="short")
    Settings(environment="production", jwt_secret="x" * 40)
