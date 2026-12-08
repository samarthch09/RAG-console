FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
COPY requirements/ requirements/
RUN pip install -r requirements.txt

COPY . .

# Run as an unprivileged user; uploads is the only directory the app writes to.
RUN useradd --create-home --uid 10001 index && mkdir -p uploads && chown index uploads
USER index

EXPOSE 8000 8001
# Default: the original console API (main.py). The platform runs from the same
# image with scripts/start-platform.sh (see docker-compose.yml and render.yaml).
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
