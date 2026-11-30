"""Регистрация готовых артефактов HW4 в MLflow без обучения (идемпотентно).

Для каждого models/<name>/<version>/ проверяет manifest.json (SHA-256 файлов),
логирует артефакты в отдельный run и создаёт версию реестра с номером <version>.
Повторный запуск ничего не создаёт: существующие версии пропускаются.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

MODELS_DIR = Path(os.environ.get("HW5_MODELS_DIR", "/models"))
TRACKING_URI = os.environ.get("MLFLOW_REGISTER_URI", "http://127.0.0.1:5000")
EXPERIMENT = "hw4-models"
NAMES = ("hw4-logistic", "hw4-boosting")


def verify(version_dir: Path) -> dict:
    manifest = json.loads((version_dir / "manifest.json").read_text(encoding="utf-8"))
    for name, meta in manifest.get("files", {}).items():
        digest = hashlib.sha256((version_dir / name).read_bytes()).hexdigest()
        if digest != meta["sha256"]:
            raise SystemExit(f"sha256 mismatch: {version_dir / name}")
    return manifest


def wait_server(client: MlflowClient) -> None:
    deadline = time.monotonic() + 300
    while True:
        try:
            client.search_experiments(max_results=1)
            return
        except Exception as error:  # noqa: BLE001
            if time.monotonic() > deadline:
                raise
            print(f"waiting for mlflow: {error}", flush=True)
            time.sleep(2)


def ensure_bucket() -> None:
    """Бакет для артефактов MLflow в seaweedfs (если артефакты хранятся в S3)."""
    destination = os.environ.get("MLFLOW_ARTIFACTS_DESTINATION", "")
    if not destination.startswith("s3://"):
        return
    import boto3
    from botocore.exceptions import ClientError

    bucket = destination[len("s3://"):].split("/", 1)[0]
    client = boto3.client("s3", endpoint_url=os.environ.get("MLFLOW_S3_ENDPOINT_URL"))
    deadline = time.monotonic() + 300
    while True:
        try:
            try:
                client.head_bucket(Bucket=bucket)
            except ClientError:
                client.create_bucket(Bucket=bucket)
            return
        except Exception as error:  # noqa: BLE001
            if time.monotonic() > deadline:
                raise
            print(f"waiting for s3 bucket {bucket}: {error}", flush=True)
            time.sleep(2)


def main() -> int:
    ensure_bucket()
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(TRACKING_URI)
    wait_server(client)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(EXPERIMENT)
    for name in NAMES:
        model_dir = MODELS_DIR / name
        versions = sorted((p for p in model_dir.iterdir() if (p / "pipeline.joblib").is_file()), key=lambda p: int(p.name))
        try:
            client.get_registered_model(name)
        except MlflowException:
            client.create_registered_model(name, description=f"HW4 artifact {name} (registered without training)")
        existing = {mv.version for mv in client.search_model_versions(f"name='{name}'")}
        for version_dir in versions:
            version = version_dir.name
            if version in existing:
                print(f"{name} v{version}: already registered", flush=True)
                continue
            manifest = verify(version_dir)
            run = client.create_run(experiment_id, run_name=f"{name}-v{version}", tags={"hw": "hw5", "training": "none"})
            client.log_artifacts(run.info.run_id, str(version_dir), artifact_path="model")
            client.log_param(run.info.run_id, "family", manifest.get("family", ""))
            client.set_terminated(run.info.run_id)
            mv = client.create_model_version(
                name,
                source=f"{run.info.artifact_uri}/model",
                run_id=run.info.run_id,
                tags={"artifact_version": version},
            )
            if str(mv.version) != version:
                print(f"ERROR: {name}: registry gave v{mv.version}, expected v{version}", file=sys.stderr)
                return 1
            print(f"{name} v{version}: registered from {version_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
