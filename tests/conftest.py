"""Suite-wide test settings, applied before the app reads its configuration."""
import os

# A test-only signing key of the recommended length (>= 32 bytes for HS256).
os.environ.setdefault("JWT_SECRET", "test-only-signing-key-0123456789abcdef")
