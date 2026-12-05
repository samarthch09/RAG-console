"""Application error hierarchy. Deliberately framework-free so it can be unit
tested without importing FastAPI. HTTP wiring lives in app/api/errors.py."""
from __future__ import annotations


class AppError(Exception):
    status_code: int = 500
    code: str = "internal_error"
    message: str = "Internal server error"

    def __init__(self, message: str | None = None, *, code: str | None = None,
                 status_code: int | None = None, details: dict | None = None):
        if message is not None:
            self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.details = details or {}
        super().__init__(self.message)

    def to_envelope(self) -> dict:
        body = {"code": self.code, "message": self.message}
        if self.details:
            body["details"] = self.details
        return {"error": body}


class NotFoundError(AppError):
    status_code, code, message = 404, "not_found", "Resource not found"


class UnauthorizedError(AppError):
    status_code, code, message = 401, "unauthorized", "Authentication required"


class ForbiddenError(AppError):
    status_code, code, message = 403, "forbidden", "Access denied"


class ConflictError(AppError):
    status_code, code, message = 409, "conflict", "Resource conflict"


class ValidationError(AppError):
    status_code, code, message = 422, "validation_error", "Validation failed"


class RateLimitedError(AppError):
    status_code, code, message = 429, "rate_limited", "Too many requests"
