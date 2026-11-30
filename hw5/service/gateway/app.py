"""gateway (8080): публичный вход HW4 + чтение сохранённых прогнозов HW5."""

from __future__ import annotations

import json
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
app = App("gateway")


def _current_pair(cur) -> tuple[str, str, dict | None]:
    active = db.active_model(cur)
    if active:
        return active["model_name"], active["model_version"], active
    cfg = settings.models_config()
    return cfg.get("default_model", "hw4-logistic"), str(cfg.get("default_version", "1")), None


def _model_exists(name: str, version: str) -> bool:
    url = (
        settings.MLFLOW_URL.rstrip("/")
        + "/api/2.0/mlflow/model-versions/get?"
        + urllib.parse.urlencode({"name": name, "version": version})
    )
    try:
        status, _ = http_json("GET", url, timeout=10)
    except OSError as error:
        raise HttpError(503, "model_unavailable", f"MLflow: {error}") from error
    if status == 200:
        return True
    if status in (400, 404):
        return False
    raise HttpError(503, "model_unavailable", f"MLflow HTTP {status}")


@app.route("GET", "/health")
def health(_: Request):
    try:
        with db.transaction() as cur:
            name, version, _active = _current_pair(cur)
    except psycopg2.Error:
        return 503, {"status": "not_ready"}
    try:
        status, _ = http_json("GET", settings.MODEL_SERVICE_URL + "/health", timeout=3)
    except OSError:
        status = None
    if status != 200:
        return 503, {"status": "not_ready"}
    return 200, {"status": "ok", "model_name": name, "model_version": version}


@app.route("GET", "/model")
def model(_: Request):
    with db.transaction() as cur:
        active = db.active_model(cur)
    if not active:
        raise HttpError(503, "not_ready", "активная версия ещё не выбрана")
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


def _predict_one(item: Any, pair: tuple[str, str]) -> dict[str, Any]:
    if not isinstance(item, dict) or not isinstance(item.get("client_id"), str) or not item["client_id"]:
        raise HttpError(400, "invalid_request", "client_id")
    try:
        as_of = parse_date(item.get("as_of"))
    except Invalid as error:
        raise HttpError(400, "invalid_request", "as_of: YYYY-MM-DD") from error
    query = urllib.parse.urlencode({"client_id": item["client_id"], "as_of": as_of.isoformat()})
    try:
        status, body = http_json("GET", settings.FEATURE_SERVICE_URL + "/features?" + query, timeout=10)
    except OSError as error:
        raise HttpError(503, "features_unavailable", str(error)) from error
    if status == 404:
        code = (body or {}).get("error", {}).get("code", "feature_not_found")
        raise HttpError(404, code, (body or {}).get("error", {}).get("message", ""))
    if status != 200:
        raise HttpError(503, "features_unavailable", f"feature-service HTTP {status}")
    try:
        status, reply = http_json(
            "POST",
            settings.MODEL_SERVICE_URL + "/predict",
            {"model_name": pair[0], "model_version": pair[1], "features": body["features"]},
            timeout=30,
        )
    except OSError as error:
        raise HttpError(503, "model_unavailable", str(error)) from error
    if status != 200:
        error = (reply or {}).get("error", {})
        raise HttpError(status if status in (404, 409) else 503, error.get("code", "model_unavailable"), error.get("message", ""))
    return {
        "client_id": item["client_id"],
        "as_of": as_of.isoformat(),
        "probability": reply["probability"],
        "model_name": pair[0],
        "model_version": pair[1],
        "feature_key": f"hw4:features:{item['client_id']}:{as_of.isoformat()}",
    }


@app.route("POST", "/predict")
def predict(request: Request):
    body = request.json()
    with db.transaction() as cur:
        name, version, _ = _current_pair(cur)
    return 200, _predict_one(body, (name, version))


@app.route("POST", "/predict/batch")
def predict_batch(request: Request):
    body = request.json()
    if not isinstance(body, dict) or not isinstance(body.get("items"), list):
        raise HttpError(400, "invalid_request", "items")
    with db.transaction() as cur:
        name, version, _ = _current_pair(cur)
    results = []
    for item in body["items"]:
        try:
            results.append(_predict_one(item, (name, version)))
        except HttpError as error:
            results.append({"error": {"code": error.code, "message": error.message}})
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
