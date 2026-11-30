"""feature-service (8081): выдача офлайн-признаков HW4 из Redis (hw4:features:<client_id>:<as_of>)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import redis  # noqa: E402

from hw5lib import settings  # noqa: E402
from hw5lib.domain import Invalid, parse_date  # noqa: E402
from hw5lib.web import App, HttpError, Request  # noqa: E402

PORT = int(settings.env("PORT", "8081"))
PREFIX = "hw4:features:"
CLIENTS = "hw4:clients"

store = redis.Redis(host=settings.REDIS_HOST, port=settings.REDIS_PORT, decode_responses=True, socket_timeout=5)
app = App("feature-service", "features_unavailable", 503)


@app.route("GET", "/health")
def health(_: Request):
    try:
        store.ping()
    except redis.RedisError:
        return 503, {"status": "redis_unavailable"}
    return 200, {"status": "ok"}


@app.route("GET", "/features")
def features(request: Request):
    client_id = request.arg("client_id")
    as_of = request.arg("as_of")
    if not client_id or not client_id.strip() or not as_of:
        raise HttpError(400, "invalid_request", "нужны client_id и as_of")
    try:
        parse_date(as_of)
    except Invalid as error:
        raise HttpError(400, "invalid_request", "as_of: YYYY-MM-DD") from error
    try:
        raw = store.get(f"{PREFIX}{client_id}:{as_of}T00:00:00") or store.get(f"{PREFIX}{client_id}:{as_of}")
        known = raw is not None or bool(store.sismember(CLIENTS, client_id))
    except redis.RedisError as error:
        raise HttpError(503, "features_unavailable", str(error)) from error
    if raw is None:
        if not known:
            raise HttpError(404, "client_not_found", f"клиента {client_id} нет в истории")
        raise HttpError(404, "feature_not_found", f"нет ключа признаков {client_id}:{as_of}")
    payload = json.loads(raw)
    features = {k: v for k, v in payload.items() if k not in ("client_id", "as_of")}
    return 200, {"client_id": client_id, "as_of": as_of, "features": features}


if __name__ == "__main__":
    settings.setup_logging()
    app.serve(PORT)
