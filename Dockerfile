# Multi-stage build for Tradovate AI Trading Bot
FROM python:3.12-slim AS builder

WORKDIR /build

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# Runtime stage
FROM python:3.12-slim

# Create non-root user
RUN groupadd -r trader && useradd -r -g trader -m trader

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY src/ /app/src/

# Create runtime directories
RUN mkdir -p /app/data/cache /app/logs && \
    chown -R trader:trader /app/data /app/logs

USER trader

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    CONFIG_PATH=/app/config/config.yaml

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import os, time; f='/app/data/health.lock'; exit(0 if os.path.exists(f) and time.time() - os.path.getmtime(f) < 60 else 1)"

ENTRYPOINT ["python", "-m", "src.main"]
