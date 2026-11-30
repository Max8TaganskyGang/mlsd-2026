"""gateway (8080): публичный вход HW4 + чтение сохранённых прогнозов HW5."""

from __future__ import annotations

import json
import logging
import sys
import urllib.parse
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import psycopg2  # noqa: E402

from hw5lib import db, monitoring, settings  # noqa: E402
from hw5lib.domain import Invalid, parse_date  # noqa: E402
from hw5lib.web import App, HttpError, Request, http_json  # noqa: E402

PORT = int(settings.env("PORT", "8080"))
log = logging.getLogger("hw5.gateway")
app = App("gateway", "not_ready", 503)
DECLARED = {"invalid_request", "client_not_found", "feature_not_found", "model_not_found",
            "incompatible_model", "features_unavailable", "model_unavailable", "not_ready"}


def _current_pair(cur) -> tuple[str, str, dict | None]:
    active = db.active_model(cur)
    if active:
        return active["model_name"], active["model_version"], active
    cfg = settings.models_config()
    return cfg.get("default_model", "hw4-logistic"), str(cfg.get("default_version", "1")), None


def _upstream(status: int | None, body: Any, fallback: str) -> HttpError:
    error = (body or {}).get("error", {}) if isinstance(body, dict) else {}
    code = error.get("code")
    if code in DECLARED and status and status >= 400:
        return HttpError(status, code, error.get("message", code))
    return HttpError(503, fallback, f"upstream HTTP {status}")


def _ensure_loadable(name: str, version: str, timeout: float = 10) -> None:
    """model-service загружает версию из MLflow (404/409/503 — объявленные ошибки)."""
    try:
        status, body = http_json(
            "POST", settings.MODEL_SERVICE_URL + "/load", {"model_name": name, "model_version": version}, timeout=timeout
        )
    except OSError as error:
        raise HttpError(503, "model_unavailable", "model-service unreachable") from error
    if status != 200:
        raise _upstream(status, body, "model_unavailable")


def _model_exists(name: str, version: str) -> bool:
    url = (
        settings.MLFLOW_URL.rstrip("/")
        + "/api/2.0/mlflow/model-versions/get?"
        + urllib.parse.urlencode({"name": name, "version": version})
    )
    try:
        status, _ = http_json("GET", url, timeout=10)
    except OSError as error:
        raise HttpError(503, "model_unavailable", f"MLflow: {type(error).__name__}") from error
    if status == 200:
        return True
    if status in (400, 404):
        return False
    raise HttpError(503, "model_unavailable", f"MLflow HTTP {status}")


def _serving_pair() -> tuple[str, str]:
    """Активная версия; до первой активации — версия по умолчанию из config/models.json."""
    with db.transaction() as cur:
        name, version, _ = _current_pair(cur)
    return name, version


def _require_active() -> dict:
    with db.transaction() as cur:
        active = db.active_model(cur)
    if not active:
        raise HttpError(503, "not_ready", "активная версия ещё не выбрана")
    return active


@app.route("GET", "/health")
def health(_: Request):
    try:
        with db.transaction() as cur:
            name, version, _active = _current_pair(cur)
        _ensure_loadable(name, version, timeout=5)
    except (psycopg2.Error, HttpError):
        return 503, {"status": "not_ready"}
    return 200, {"status": "ok", "model_name": name, "model_version": version}


@app.route("GET", "/model")
def model(_: Request):
    active = _require_active()
    return 200, {
        "model_name": active["model_name"],
        "model_version": active["model_version"],
        "activation_id": active["activation_id"],
        "state_id": active["state_id"],
    }


@app.route("POST", "/admin/activate")
def activate(request: Request):
    body = request.json()
    if not isinstance(body, dict):
        raise HttpError(400, "invalid_request", "ожидается объект")
    name, version, activation_id = body.get("model_name"), body.get("model_version"), body.get("activation_id")
    if isinstance(version, int) and not isinstance(version, bool):
        version = str(version)
    if not all(isinstance(v, str) and v for v in (name, version, activation_id)):
        raise HttpError(400, "invalid_request", "нужны model_name, model_version, activation_id")
    with db.transaction() as cur:
        cur.execute("SELECT * FROM hw4.activations WHERE activation_id = %s", (activation_id,))
        known = cur.fetchone()
    if known:
        return 200, {
            "model_name": known["model_name"],
            "model_version": known["model_version"],
            "activation_id": known["activation_id"],
            "state_id": known["state_id"],
        }
    if not _model_exists(name, version):
        raise HttpError(404, "model_not_found", f"{name} v{version} нет в MLflow")
    try:
        _ensure_loadable(name, version, timeout=20)
    except HttpError as error:
        if error.code in ("model_not_found", "incompatible_model"):
            raise
        # временная недоступность загрузки не блокирует активацию версии из реестра
        log.warning("activation %s: model %s v%s not preloaded: %s", activation_id, name, version, error.message)
    with db.transaction() as cur:
        cur.execute("LOCK TABLE hw4.activations IN EXCLUSIVE MODE")
        cur.execute("SELECT * FROM hw4.activations WHERE activation_id = %s", (activation_id,))
        known = cur.fetchone()
        if known is None:
            cur.execute("SELECT nextval('hw4.state_seq') AS n")
            state_id = f"state-{int(cur.fetchone()['n'])}"
            cur.execute(
                """
                INSERT INTO hw4.activations (activation_id, model_name, model_version, state_id, activated_at)
                VALUES (%s, %s, %s, %s, now())
                """,
                (activation_id, name, version, state_id),
            )
            cur.execute(
                """
                INSERT INTO hw4.active_model (id, model_name, model_version, activation_id, state_id, activated_at)
                VALUES (1, %s, %s, %s, %s, now())
                ON CONFLICT (id) DO UPDATE SET model_name = EXCLUDED.model_name,
                    model_version = EXCLUDED.model_version, activation_id = EXCLUDED.activation_id,
                    state_id = EXCLUDED.state_id, activated_at = EXCLUDED.activated_at
                """,
                (name, version, activation_id, state_id),
            )
            known = {"model_name": name, "model_version": version, "activation_id": activation_id, "state_id": state_id}
    return 200, {
        "model_name": known["model_name"],
        "model_version": known["model_version"],
        "activation_id": known["activation_id"],
        "state_id": known["state_id"],
    }


def _validate_item(item: Any) -> tuple[str, str]:
    if not isinstance(item, dict):
        raise HttpError(400, "invalid_request", "ожидается JSON-объект")
    client_id, as_of = item.get("client_id"), item.get("as_of")
    if not isinstance(client_id, str) or not client_id.strip():
        raise HttpError(400, "invalid_request", "client_id: непустая строка")
    try:
        parse_date(as_of)
    except Invalid as error:
        raise HttpError(400, "invalid_request", "as_of: YYYY-MM-DD") from error
    return client_id, as_of


def _fetch_features(client_id: str, as_of: str) -> dict:
    query = urllib.parse.urlencode({"client_id": client_id, "as_of": as_of})
    try:
        status, body = http_json("GET", settings.FEATURE_SERVICE_URL + "/features?" + query, timeout=4)
    except OSError as error:
        raise HttpError(503, "features_unavailable", "feature-service unreachable") from error
    if status != 200:
        raise _upstream(status, body, "features_unavailable")
    features = (body or {}).get("features") if isinstance(body, dict) else None
    if not isinstance(features, dict):
        raise HttpError(503, "features_unavailable", "feature-service returned invalid body")
    return features


def _score(pair: tuple[str, str], features: dict) -> float:
    try:
        status, reply = http_json(
            "POST",
            settings.MODEL_SERVICE_URL + "/predict",
            {"model_name": pair[0], "model_version": pair[1], "features": features},
            timeout=12,
        )
    except OSError as error:
        raise HttpError(503, "model_unavailable", "model-service unreachable") from error
    if status != 200:
        raise _upstream(status, reply, "model_unavailable")
    probability = (reply or {}).get("probability") if isinstance(reply, dict) else None
    if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
        raise HttpError(503, "model_unavailable", "model-service returned invalid probability")
    return float(probability)


def _predict_one(client_id: str, as_of: str, pair: tuple[str, str]) -> dict[str, Any]:
    features = _fetch_features(client_id, as_of)
    return {
        "client_id": client_id,
        "as_of": as_of,
        "probability": _score(pair, features),
        "model_name": pair[0],
        "model_version": pair[1],
        "feature_key": f"hw4:features:{client_id}:{as_of}",
    }


@app.route("POST", "/predict")
def predict(request: Request):
    client_id, as_of = _validate_item(request.json())
    return 200, _predict_one(client_id, as_of, _serving_pair())


@app.route("POST", "/predict/batch")
def predict_batch(request: Request):
    body = request.json()
    if not isinstance(body, dict) or not isinstance(body.get("items"), list):
        raise HttpError(400, "invalid_request", "items: список")
    items = body["items"]
    pair = _serving_pair()  # одна версия на пакет
    model_error: HttpError | None = None
    if items:
        try:
            _ensure_loadable(*pair)
        except HttpError as error:
            model_error = error
    results = []
    for index, item in enumerate(items):
        try:
            client_id, as_of = _validate_item(item)
            if model_error is not None:
                _fetch_features(client_id, as_of)
                raise model_error
            results.append({"index": index, "ok": True, **_predict_one(client_id, as_of, pair)})
        except HttpError as error:
            result: dict[str, Any] = {"index": index, "ok": False}
            if isinstance(item, dict):
                for field in ("client_id", "as_of"):
                    if field in item:
                        result[field] = item[field]
            result["error"] = {"code": error.code, "message": error.message}
            results.append(result)
    return 200, {"results": results}


@app.route("GET", "/predictions/{request_id}")
def prediction(request: Request):
    request_id = urllib.parse.unquote(request.params["request_id"])
    with db.transaction() as cur:
        cur.execute("SELECT body FROM hw5.predictions WHERE request_id = %s", (request_id,))
        row = cur.fetchone()
        if row:
            return 200, json.loads(row["body"])
        cur.execute("SELECT 1 FROM hw5.requests WHERE request_id = %s", (request_id,))
        if cur.fetchone():
            return 200, {"request_id": request_id, "status": "pending"}
    raise HttpError(404, "prediction_not_found", f"request_id {request_id} не принят")


if __name__ == "__main__":
    settings.setup_logging()
    db.wait_for_db()
    db.ensure_schema()
    app.serve(PORT)
