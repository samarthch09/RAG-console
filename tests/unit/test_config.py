from app.core.config import Settings


def test_defaults():
    s = Settings()
    assert s.embed_dim == 3072
    assert s.chat_model == "gpt-4o-mini"


def test_cors_csv_parsing():
    s = Settings(cors_origins="http://a.com, http://b.com")
    assert s.cors_origins == ["http://a.com", "http://b.com"]
