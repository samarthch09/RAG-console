from app.core.config import Settings


def test_defaults():
    s = Settings()
    assert s.embed_dim == 1536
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


def test_plain_database_url_is_split_per_driver(monkeypatch):
    from app.core.config import Settings
    monkeypatch.delenv("SYNC_DATABASE_URL", raising=False)
    s = Settings(_env_file=None, database_url="postgresql://u:p@ep-x.neon.tech/db?sslmode=require&channel_binding=require")
    assert s.database_url == "postgresql+asyncpg://u:p@ep-x.neon.tech/db?ssl=require"
    assert s.sync_database_url == "postgresql+psycopg://u:p@ep-x.neon.tech/db?sslmode=require&channel_binding=require"
    assert Settings(_env_file=None, database_url="postgres://u:p@h:5432/db").database_url == \
        "postgresql+asyncpg://u:p@h:5432/db"


def test_explicit_driver_urls_are_left_alone(monkeypatch):
    from app.core.config import Settings
    s = Settings(_env_file=None, database_url="postgresql+asyncpg://a@h/db",
                 sync_database_url="postgresql+psycopg://b@h/db")
    assert (s.database_url, s.sync_database_url) == ("postgresql+asyncpg://a@h/db", "postgresql+psycopg://b@h/db")


def test_blank_jwt_secret_means_unset():
    import pytest
    from app.core.config import DEV_JWT_SECRET, Settings
    assert Settings(_env_file=None, jwt_secret="").jwt_secret == DEV_JWT_SECRET
    with pytest.raises(ValueError):   # and so a deployment with a blank secret still refuses to start
        Settings(_env_file=None, jwt_secret=" ", environment="production")
