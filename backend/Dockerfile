# Lightweight CPU-ready CareTrace AI FastAPI image
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/backend

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libtesseract-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt snowballstemmer

COPY backend /app/backend

# Create non-root runtime user and mountable data directory (never bake DB/uploads/secrets into image)
RUN useradd -m -u 10001 caretrace \
    && mkdir -p /app/data/uploads /app/data/processed /app/reports /app/experiments \
    && chown -R caretrace:caretrace /app

USER caretrace

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
