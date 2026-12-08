#!/bin/sh
# Start the platform API: apply migrations, then serve. Hosts like Render pass the
# port in $PORT; locally it defaults to 8001.
set -e
alembic upgrade head
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8001}" --proxy-headers --forwarded-allow-ips='*'
