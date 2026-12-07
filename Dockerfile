FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

WORKDIR /app

# Cai dat curl phuc vu healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Cai dat dependencies truoc de tan dung cache layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy ma nguon app va model artifact
COPY app/ ./app/
COPY artifacts/ ./artifacts/

# Tao non-root user de tang tinh bao mat
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# Healthcheck dinh ky
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Lenh khoi dong ung dung
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

