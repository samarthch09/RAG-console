"""Response envelope + pagination helpers shared by every endpoint."""
from __future__ import annotations

from typing import Any


def ok(data: Any) -> dict:
    return {"data": data}


def err(code: str, message: str, details: dict | None = None) -> dict:
    body = {"code": code, "message": message}
    if details:
        body["details"] = details
    return {"error": body}


def paginate(items: list, total: int, page: int, page_size: int) -> dict:
    pages = (total + page_size - 1) // page_size if page_size else 0
    return {
        "data": {
            "items": items,
            "meta": {"total": total, "page": page, "page_size": page_size, "pages": pages},
        }
    }
