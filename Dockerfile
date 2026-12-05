FROM python:3.11-slim
WORKDIR /app
ENV PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# CPU-only torch first (the default PyPI wheel pulls ~2 GB of CUDA libraries we do not need).
# opencv-python-headless replaces opencv-python so no apt-get / libGL is needed.
COPY requirements-api.txt requirements-model.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-api.txt -r requirements-model.txt \
 && pip uninstall -y opencv-python \
 && pip install --no-deps --force-reinstall opencv-python-headless

# run as a non-root user (uid 1000, which Hugging Face Spaces also uses); /data holds the
# history database, the drift reports and the downloaded model files
RUN useradd -m -u 1000 user && mkdir -p /data && chown user /data
ENV FIREWATCH_DB=/data/firewatch_history.db \
    DRIFT_REPORT_DIR=/data/drift \
    FIREWATCH_CACHE=/data/models \
    DRIFT_INTERVAL_SECONDS=3600 \
    DRIFT_AUTO_TRIGGER=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    HOME=/home/user

COPY --chown=user src ./src
USER user
EXPOSE 8000
CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
