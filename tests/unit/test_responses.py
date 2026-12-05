from app.core import responses
from app.core.exceptions import NotFoundError, RateLimitedError


def test_ok_and_err_shapes():
    assert responses.ok({"a": 1}) == {"data": {"a": 1}}
    assert responses.err("bad", "nope") == {"error": {"code": "bad", "message": "nope"}}


def test_paginate_math():
    out = responses.paginate(items=[1, 2, 3], total=23, page=1, page_size=10)
    assert out["data"]["meta"]["pages"] == 3
    assert out["data"]["meta"]["total"] == 23


def test_app_error_envelope():
    err = NotFoundError("document missing")
    assert err.status_code == 404
    assert err.to_envelope() == {"error": {"code": "not_found", "message": "document missing"}}
    assert RateLimitedError().status_code == 429
