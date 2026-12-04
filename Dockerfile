FROM python:3.11-slim
WORKDIR /app
ENV PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
COPY requirements-api.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements-api.txt
COPY src ./src
EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]