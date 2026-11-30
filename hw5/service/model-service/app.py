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


def load(name: str, version: str) -> tuple[Any, list[str]]:
    key = (name, version)
    with _lock:
        if key in _cache:
            return _cache[key]
        reply = _mlflow_json("/api/2.0/mlflow/model-versions/get", name=name, version=version)
        info = reply.get("model_version") or {}
        if not info:
            raise ModelNotFound(f"{name} v{version}")
        base = _artifact_base(info["source"], info.get("run_id"))
        files = {}
        for artifact in ("manifest.json", "schema.json", "pipeline.joblib"):
            files[artifact] = _get(base.rstrip("/") + "/" + artifact, timeout=60)
        manifest = json.loads(files["manifest.json"])
        for artifact, meta in (manifest.get("files") or {}).items():
            if artifact in files and hashlib.sha256(files[artifact]).hexdigest() != meta.get("sha256"):
                raise RuntimeError(f"sha256 mismatch: {name} v{version} {artifact}")
        schema = json.loads(files["schema.json"])
        target = CACHE_DIR / name / version
        target.mkdir(parents=True, exist_ok=True)
        (target / "pipeline.joblib").write_bytes(files["pipeline.joblib"])
        pipeline = joblib.load(target / "pipeline.joblib")
        order = list(schema.get("feature_order") or [])
        _cache[key] = (pipeline, order)
        log.info("loaded %s v%s from MLflow (%s)", name, version, base)
        return _cache[key]


def predict(name: str, version: str, features: dict) -> float:
    try:
        pipeline, order = load(name, version)
    except ModelNotFound as error:
        raise HttpError(404, "model_not_found", str(error)) from error
    except (OSError, urllib.error.URLError, ValueError) as error:
        raise HttpError(503, "model_unavailable", f"MLflow: {error}") from error
    if order != FEATURES:
        raise HttpError(409, "incompatible_model", f"schema {order} != {FEATURES}")
    if not isinstance(features, dict) or set(FEATURES) - set(features):
        raise HttpError(409, "incompatible_model", "признаки не совпадают со схемой модели")
    try:
        row = np.array([[float(features[name]) for name in order]], dtype="float64")
    except (TypeError, ValueError) as error:
        raise HttpError(400, "invalid_request", "нечисловой признак") from error
    return float(pipeline.predict_proba(row)[0, 1])


def build_app() -> App:
    app = App("model-service")

    @app.route("GET", "/health")
    def health(_: Request):
        try:
            _get(settings.MLFLOW_URL.rstrip("/") + "/health", timeout=3)
        except OSError:
            return 503, {"status": "mlflow_unavailable"}
        return 200, {"status": "ok", "loaded": [f"{n}:{v}" for n, v in _cache]}

    @app.route("POST", "/predict")
    def predict_route(request: Request):
        body = request.json()
        if not isinstance(body, dict):
            raise HttpError(400, "invalid_request", "ожидается объект")
        name, version, features = body.get("model_name"), body.get("model_version"), body.get("features")
        if not isinstance(name, str) or not isinstance(version, (str, int)) or isinstance(version, bool):
            raise HttpError(400, "invalid_request", "model_name/model_version")
        if not isinstance(features, dict):
            raise HttpError(400, "invalid_request", "features")
        return 200, {"probability": predict(name, str(version), features)}

    @app.route("GET", "/models/{name}/{version}")
    def model_info(request: Request):
        try:
            _, order = load(request.params["name"], request.params["version"])
        except ModelNotFound as error:
            raise HttpError(404, "model_not_found", str(error)) from error
        except (OSError, ValueError) as error:
            raise HttpError(503, "model_unavailable", str(error)) from error
        return 200, {"model_name": request.params["name"], "model_version": request.params["version"], "feature_order": order}

    return app


if __name__ == "__main__":
    settings.setup_logging()
    build_app().serve(PORT)
