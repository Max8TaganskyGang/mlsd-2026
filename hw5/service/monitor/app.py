"""monitor (8084): качество входов, сдвиг, здоровье потока, зрелые метки, качество, алерты."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import redis  # noqa: E402

from hw5lib import db, monitoring, settings  # noqa: E402
from hw5lib.web import App, HttpError, Request  # noqa: E402

PORT = int(settings.env("PORT", "8084"))
store = redis.Redis(host=settings.REDIS_HOST, port=settings.REDIS_PORT, decode_responses=True, socket_timeout=10)
app = App("monitor")


@app.route("GET", "/health")
def health(_: Request):
    try:
        store.ping()
        with db.transaction() as cur:
            cur.execute("SELECT 1")
    except Exception:  # noqa: BLE001
        return 503, {"status": "not_ready"}
    return 200, {"status": "ok"}


@app.route("GET", "/monitor/report")
def report(_: Request):
    with db.transaction() as cur:
        result = monitoring.build_report(cur, store)
    with db.transaction() as cur:
        monitoring.evaluate_alerts(cur, store, result)
    return 200, result


@app.route("GET", "/monitor/alerts")
def alerts(_: Request):
    with db.transaction() as cur:
        return 200, {"alerts": monitoring.list_alerts(cur)}


@app.route("POST", "/monitor/alerts/{alert_id}/ack")
def ack(request: Request):
    with db.transaction() as cur:
        alert = monitoring.ack_alert(cur, request.params["alert_id"])
    if alert is None:
        raise HttpError(404, "alert_not_found", f"алерт {request.params['alert_id']} не найден")
    return 200, alert


if __name__ == "__main__":
    settings.setup_logging()
    db.wait_for_db()
    db.ensure_schema()
    app.serve(PORT)
