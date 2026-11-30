FROM python:3.12-slim-bookworm@sha256:54c85f3c47607a77f32adec749d3c81d1348bf25833671f512b26a9b6d778cb3

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120
WORKDIR /opt/mlflow
COPY requirements.lock /opt/mlflow/requirements.lock
RUN pip install --no-cache-dir --retries 10 --require-hashes -r /opt/mlflow/requirements.lock
COPY register.py entrypoint.sh /opt/mlflow/
RUN chmod +x /opt/mlflow/entrypoint.sh
EXPOSE 5000
ENTRYPOINT ["/opt/mlflow/entrypoint.sh"]
