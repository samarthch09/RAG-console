FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
COPY requirements/ requirements/
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000 8001
# Default: the original console API (main.py). The v2 platform API runs from the
# same image with a different command; see docker-compose.yml (service api-v2).
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
