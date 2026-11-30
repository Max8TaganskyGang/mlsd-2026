#!/bin/sh
# MLflow tracking/registry server + регистрация готовых артефактов HW4 без обучения.
set -eu
rm -f /tmp/hw5-registered
mlflow server \
  --host 0.0.0.0 --port 5000 \
  --backend-store-uri "${MLFLOW_BACKEND_URI}" \
  --artifacts-destination "${MLFLOW_ARTIFACTS_DESTINATION}" \
  --serve-artifacts \
  --workers "${MLFLOW_WORKERS:-2}" &
SERVER=$!
trap 'kill -TERM "$SERVER" 2>/dev/null' TERM INT
python /opt/mlflow/register.py
touch /tmp/hw5-registered
wait "$SERVER"
