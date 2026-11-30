"""model-service (8082): применение модели по паре model_name + model_version из MLflow.

Артефакты версии скачиваются через MLflow REST (registry + проксируемые артефакты),
SHA-256 сверяются с manifest.json, модель кэшируется в памяти. Обучения нет.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from hw5lib import settings  # noqa: E402
from hw5lib.web import App, HttpError, Request  # noqa: E402

log = logging.getLogger("hw5.model")
PORT = int(settings.env("PORT", "8082"))
CACHE_DIR = Path(settings.env("HW5_MODEL_CACHE", "/tmp/hw5-models"))
FEATURES = list(settings.FEATURE_ORDER)

_cache: dict[tuple[str, str], tuple[Any, list[str]]] = {}
_lock = threading.Lock()


class ModelNotFound(Exception):
    pass


def _get(url: str, timeout: float = 10) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def _mlflow_json(path: str, **params: str) -> dict:
    url = settings.MLFLOW_URL.rstrip("/") + path + "?" + urllib.parse.urlencode(params)
    try:
        return json.loads(_get(url).decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code in (400, 404):
            raise ModelNotFound(f"{params}") from error
        raise


def _artifact_base(source: str, run_id: str | None) -> str:
    """URL каталога артефактов версии на прокси MLflow."""
    base = settings.MLFLOW_URL.rstrip("/") + "/api/2.0/mlflow-artifacts/artifacts/"
    if source.startswith("mlflow-artifacts:"):
        path = source[len("mlflow-artifacts:"):].lstrip("/")
        return base + path
    if source.startswith("runs:/") and run_id:
        run = _mlflow_json("/api/2.0/mlflow/runs/get", run_id=run_id)
        artifact_uri = run["run"]["info"]["artifact_uri"]
        relative = source[len("runs:/"):].split("/", 1)[1] if "/" in source[len("runs:/"):] else ""
        return _artifact_base(artifact_uri.rstrip("/") + "/" + relative, None)
    raise ModelNotFound(f"unsupported artifact source {source}")


def _resolve(name: str, version: str) -> tuple[str, str | None]:
    """Каждый запрос сверяется с реестром MLflow: версия → (source, run_id)."""
    try:
        reply = _mlflow_json("/api/2.0/mlflow/model-versions/get", name=name, version=version)
    except ModelNotFound:
        raise
    except (OSError, ValueError) as error:
        raise HttpError(503, "model_unavailable", f"MLflow unreachable: {type(error).__name__}") from error
    info = reply.get("model_version") or {}
    if not info or not info.get("source"):
        raise ModelNotFound(f"{name} v{version}")
    return info["source"], info.get("run_id")


def load(name: str, version: str) -> tuple[Any, list[str]]:
    source, run_id = _resolve(name, version)
    key = (name, version, source)
    with _lock:
        if key in _cache:
            return _cache[key]
    try:
        base = _artifact_base(source, run_id)
        files = {}
        for artifact in ("manifest.json", "schema.json", "pipeline.joblib"):
            files[artifact] = _get(base.rstrip("/") + "/" + artifact, timeout=30)
    except ModelNotFound:
        raise
    except (OSError, ValueError) as error:
        raise HttpError(503, "model_unavailable", f"cannot download artifacts: {type(error).__name__}") from error
    try:
        manifest = json.loads(files["manifest.json"])
        covered = manifest.get("files") or {}
    except ValueError as error:
        raise HttpError(503, "model_unavailable", "manifest.json is malformed") from error
    for artifact in ("pipeline.joblib", "schema.json"):
        meta = covered.get(artifact)
        if not isinstance(meta, dict) or hashlib.sha256(files[artifact]).hexdigest() != meta.get("sha256"):
            raise HttpError(503, "model_unavailable", f"{artifact} does not match manifest sha256")
    try:
        schema = json.loads(files["schema.json"])
        order = list(schema.get("feature_order") or [])
    except (ValueError, AttributeError) as error:
        raise HttpError(409, "incompatible_model", "schema.json is malformed") from error
    if order != FEATURES:
        raise HttpError(409, "incompatible_model", f"model schema {order} does not match served features")
    target = CACHE_DIR / name / version
    target.mkdir(parents=True, exist_ok=True)
    (target / "pipeline.joblib").write_bytes(files["pipeline.joblib"])
    try:
        pipeline = joblib.load(target / "pipeline.joblib")
    except Exception as error:  # noqa: BLE001
        raise HttpError(503, "model_unavailable", f"cannot load pipeline: {type(error).__name__}") from error
    with _lock:
        _cache[key] = (pipeline, order)
    log.info("loaded %s v%s from MLflow (%s)", name, version, source)
    return pipeline, order


def _load_or_raise(name: str, version: str) -> tuple[Any, list[str]]:
    try:
        return load(name, version)
    except ModelNotFound as error:
        raise HttpError(404, "model_not_found", f"нет модели {name} v{version} в MLflow") from error


def predict(name: str, version: str, features: dict) -> float:
    pipeline, order = _load_or_raise(name, version)
    if not isinstance(features, dict) or set(FEATURES) - set(features):
        raise HttpError(409, "incompatible_model", "признаки не совпадают со схемой модели")
    try:
        row = np.array([[float(features[name]) for name in order]], dtype="float64")
    except (TypeError, ValueError) as error:
        raise HttpError(409, "incompatible_model", "признаки не приводятся к числам") from error
    try:
        probability = float(pipeline.predict_proba(row)[0, 1])
    except Exception as error:  # noqa: BLE001
        raise HttpError(503, "model_unavailable", f"model failed to predict: {type(error).__name__}") from error
    if not 0.0 <= probability <= 1.0:
        raise HttpError(503, "model_unavailable", "model produced invalid probability")
    return probability


def _model_ref(body: Any) -> tuple[str, str]:
    if not isinstance(body, dict):
        raise HttpError(400, "invalid_request", "ожидается объект")
    name, version = body.get("model_name"), body.get("model_version")
    if isinstance(version, int) and not isinstance(version, bool):
        version = str(version)
    if not isinstance(name, str) or not name or not isinstance(version, str) or not version:
        raise HttpError(400, "invalid_request", "model_name/model_version")
    return name, version


def build_app() -> App:
    app = App("model-service", "model_unavailable", 503)

    @app.route("GET", "/health")
    def health(_: Request):
        try:
            _get(settings.MLFLOW_URL.rstrip("/") + "/health", timeout=3)
        except OSError:
            return 503, {"status": "mlflow_unavailable"}
        return 200, {"status": "ok", "loaded": sorted({f"{key[0]}:{key[1]}" for key in _cache})}

    @app.route("POST", "/predict")
    def predict_route(request: Request):
        body = request.json()
        name, version = _model_ref(body)
        features = body.get("features")
        if not isinstance(features, dict):
            raise HttpError(400, "invalid_request", "features")
        return 200, {"probability": predict(name, version, features)}

    @app.route("POST", "/load")
    def load_route(request: Request):
        name, version = _model_ref(request.json())
        _, order = _load_or_raise(name, version)
        return 200, {"model_name": name, "model_version": version, "feature_order": order}

    return app


if __name__ == "__main__":
    settings.setup_logging()
    build_app().serve(PORT)
