# Общий образ Python-сервисов HW5: gateway, feature-service, model-service,
# stream-worker, monitor и одноразовый feature-loader. Контекст сборки — hw5/.
FROM python:3.12-slim-bookworm@sha256:54c85f3c47607a77f32adec749d3c81d1348bf25833671f512b26a9b6d778cb3

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120
WORKDIR /app
COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir --retries 10 --require-hashes -r /app/requirements.lock \
    && useradd --uid 10001 --create-home app
COPY config /app/config
COPY service/common /app/service/common
COPY service/gateway /app/service/gateway
COPY service/feature-service /app/service/feature-service
COPY service/model-service /app/service/model-service
COPY service/stream-worker /app/service/stream-worker
COPY service/monitor /app/service/monitor
COPY offline/feature-loader /app/offline/feature-loader
USER app
