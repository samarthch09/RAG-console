import json
import logging

from app.core.logging import JsonFormatter, request_id_var


def test_json_formatter_emits_request_id():
    token = request_id_var.set("req-abc")
    try:
        rec = logging.LogRecord("t", logging.INFO, __file__, 1, "hello", None, None)
        rec.document_id = "doc-1"
        out = json.loads(JsonFormatter().format(rec))
        assert out["message"] == "hello"
        assert out["request_id"] == "req-abc"
        assert out["document_id"] == "doc-1"
        assert out["level"] == "INFO"
    finally:
        request_id_var.reset(token)
