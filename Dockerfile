FROM python:3.11-slim
WORKDIR /app
ENV PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# Serving runs the ONNX exports of both models on onnxruntime: no torch / ultralytics, so the
# container fits in a 512 MB instance (Render free tier). Training deps live in requirements-model.txt.
COPY requirements-api.txt requirements-serve.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements-api.txt -r requirements-serve.txt

# run as a non-root user (uid 1000, which Hugging Face Spaces also uses); /data holds the
# history database, the drift reports and the downloaded model files
RUN useradd -m -u 1000 user && mkdir -p /data && chown user /data
ENV FIREWATCH_DB=/data/firewatch_history.db \
    DRIFT_REPORT_DIR=/data/drift \
    FIREWATCH_CACHE=/data/models \
    DRIFT_INTERVAL_SECONDS=3600 \
    DRIFT_AUTO_TRIGGER=1 \
    FIREWATCH_REQUIRE_REAL=1 \
    HOME=/home/user

COPY --chown=user src ./src
USER user
EXPOSE 8000
CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
