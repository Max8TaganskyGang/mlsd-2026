"""feature-build (одноразовый): вход → seaweedfs, запуск DAG hw4_feature_build, ожидание успеха.

Читает /input (read-only) и ничего там не меняет. Код выхода 0 — Parquet собран.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3
import requests
from botocore.exceptions import ClientError

INPUT_DIR = Path(os.environ.get("HW5_INPUT_PATH", "/input"))
BUCKET = os.environ.get("HW4_BUCKET", "hw4")
DAG_ID = "hw4_feature_build"
API = os.environ.get("AIRFLOW_API", "http://airflow-webserver:8080/api/v1")
AUTH = (os.environ.get("AIRFLOW_USER", "airflow"), os.environ.get("AIRFLOW_PASSWORD", "airflow"))
TIMEOUT = int(os.environ.get("HW4_BUILD_TIMEOUT", "3600"))


def log(message: str) -> None:
    print(f"[feature-build] {message}", flush=True)


def s3():
    return boto3.client(
        "s3",
        endpoint_url=os.environ.get("S3_ENDPOINT", "http://seaweedfs:8333"),
        aws_access_key_id=os.environ.get("S3_ACCESS_KEY", "hw5-local"),
        aws_secret_access_key=os.environ.get("S3_SECRET_KEY", "hw5-local-only"),
        region_name=os.environ.get("S3_REGION", "us-east-1"),
    )


def read_request() -> dict:
    request = json.loads((INPUT_DIR / "request.json").read_text(encoding="utf-8"))
    history = INPUT_DIR / request.get("input_path", "history.csv.gz")
    data = history.read_bytes()
    expected = request.get("input_sha256") or ""
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit(f"input sha256 mismatch for {history}")
    with gzip.open(history, "rt", encoding="utf-8") as stream:
        header = stream.readline().strip()
    log(f"input {history.name}: {len(data)} bytes, header={header}")
    return request


def upload(request: dict) -> None:
    client = s3()
    try:
        client.head_bucket(Bucket=BUCKET)
    except ClientError:
        client.create_bucket(Bucket=BUCKET)
    client.upload_file(str(INPUT_DIR / request.get("input_path", "history.csv.gz")), BUCKET, "input/history.csv.gz")
    client.put_object(Bucket=BUCKET, Key="input/request.json", Body=json.dumps(request).encode("utf-8"))
    log(f"input uploaded to s3://{BUCKET}/input/")


def wait_api() -> None:
    deadline = time.monotonic() + 900
    while True:
        try:
            reply = requests.get(f"{API}/dags/{DAG_ID}", auth=AUTH, timeout=10)
            if reply.status_code == 200:
                return
            log(f"waiting for DAG {DAG_ID}: HTTP {reply.status_code}")
        except requests.RequestException as error:
            log(f"waiting for airflow api: {error}")
        if time.monotonic() > deadline:
            raise SystemExit("airflow api / DAG not available")
        time.sleep(5)


def run_dag(request: dict) -> None:
    requests.patch(f"{API}/dags/{DAG_ID}", json={"is_paused": False}, auth=AUTH, timeout=30).raise_for_status()
    run_id = f"hw5-{request.get('execution_id', 'local')}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}"
    conf = {
        "snapshots": [s["as_of"][:10] for s in request.get("snapshots", [])],
        "dataset_version": request.get("dataset_version"),
    }
    reply = requests.post(
        f"{API}/dags/{DAG_ID}/dagRuns", json={"dag_run_id": run_id, "conf": conf}, auth=AUTH, timeout=30
    )
    reply.raise_for_status()
    log(f"triggered {DAG_ID} run {run_id} conf={conf}")
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        state = requests.get(f"{API}/dags/{DAG_ID}/dagRuns/{run_id}", auth=AUTH, timeout=30).json().get("state")
        if state == "success":
            log("DAG run succeeded")
            return
        if state == "failed":
            raise SystemExit(f"DAG run {run_id} failed; see airflow-scheduler logs")
        time.sleep(5)
    raise SystemExit(f"DAG run {run_id} timed out")


def main() -> int:
    request = read_request()
    upload(request)
    wait_api()
    run_dag(request)
    return 0


if __name__ == "__main__":
    sys.exit(main())
