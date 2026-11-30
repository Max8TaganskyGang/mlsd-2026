"""stream-worker: приём транзакций и заданий из Redis Streams (контракт hw5-stream-v1).

Устройство:
- один поток обработки читает hw5:events и hw5:requests группой hw5-workers
  в порядке возрастания ID;
- каждое событие применяется одной транзакцией Postgres: состояние, фиксация
  event_id, счётчики и журнал терминального исхода (ключ — ID записи потока);
  XACK — только после commit, поэтому повторная доставка опознаётся по журналу;
- задания фиксируют признаки (и пару модели для ok) до вызова модели; результат
  пишется в hw5.predictions до XACK; ok-задания, которым недоступна модель или
  активная версия, ждут в памяти, не блокируя остальные записи;
- HTTP-ручки (8083) работают в отдельных потоках.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import sys
import threading
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import redis  # noqa: E402

from hw5lib import db, monitoring, settings  # noqa: E402
from hw5lib.domain import (  # noqa: E402
    Invalid,
    Row,
    compute_features,
    decode_payload,
    entry_key,
    has_window_purchase,
    parse_date,
    parse_event,
    parse_request,
)
from hw5lib.web import App, HttpError, Request, http_json  # noqa: E402

log = logging.getLogger("hw5.worker")

CONSUMER = settings.env("HW5_CONSUMER", "stream-worker")
PORT = int(settings.env("PORT", "8083"))
MODEL_CONNECT_TIMEOUT = float(settings.env("HW5_MODEL_CONNECT_TIMEOUT", "2"))
MODEL_TIMEOUT = float(settings.env("HW5_MODEL_TIMEOUT", "60"))
RETRY_SECONDS = float(settings.env("HW5_RETRY_SECONDS", "1"))
POINTS_EVENT = {"after_state_write"}
POINTS_REQUEST = {"after_choice_write", "after_result_write_before_ack"}
ALL_POINTS = {"after_receive"} | POINTS_EVENT | POINTS_REQUEST


def utc_now() -> str:
    return monitoring.utc_now_iso()


def call_model(pair: tuple[str, str], features: dict) -> tuple[int, Any]:
    """POST model-service /predict: короткий таймаут соединения (блокировка сети
    не останавливает поток надолго), длинный — на ответ (загрузка из MLflow)."""
    parts = urlsplit(settings.MODEL_SERVICE_URL)
    conn = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=MODEL_CONNECT_TIMEOUT)
    try:
        conn.connect()
        conn.sock.settimeout(MODEL_TIMEOUT)
        payload = json.dumps({"model_name": pair[0], "model_version": pair[1], "features": features})
        conn.request("POST", "/predict", body=payload, headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read()
        return response.status, json.loads(raw.decode("utf-8")) if raw else None
    finally:
        conn.close()


# --------------------------------------------------------------------- pause
class Pause:
    """Точки остановки: состояние только в памяти процесса (не переживает рестарт)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._resume = threading.Event()
        self.point: str | None = None
        self.kind: str | None = None
        self.paused_at: str | None = None
        self.detail: dict | None = None

    def arm(self, point: str, kind: str | None) -> dict:
        with self._lock:
            self.point = point
            self.kind = kind
            return {"armed": True, "point": point, "kind": kind}

    def state(self) -> dict:
        with self._lock:
            return {
                "armed": self.point is not None,
                "point": self.point,
                "kind": self.kind,
                "paused_at": self.paused_at,
                "detail": self.detail,
                "paused": self.paused_at is not None,
            }

    def resume(self) -> None:
        with self._lock:
            self.paused_at = None
            self.detail = None
            self._resume.set()

    def checkpoint(self, point: str, kind: str, detail: dict) -> None:
        with self._lock:
            if self.point != point:
                return
            if point == "after_receive" and self.kind != kind:
                return
            if point in POINTS_EVENT and kind != "event":
                return
            if point in POINTS_REQUEST and kind != "request":
                return
            # однократное срабатывание: точка разряжается
            self.point = None
            self.kind = None
            self.paused_at = utc_now()
            self.detail = dict(detail, point=point, kind=kind)
            self._resume.clear()
        log.warning("paused at %s: %s", point, detail)
        self._resume.wait()
        log.warning("resumed after %s", point)


# -------------------------------------------------------------------- worker
class Worker:
    def __init__(self) -> None:
        self.redis = redis.Redis(
            host=settings.REDIS_HOST, port=settings.REDIS_PORT, decode_responses=True, socket_timeout=30
        )
        self.pause = Pause()
        # ожидающие ok-задания: request_id -> (entry_id, next_attempt)
        self.waiting: dict[str, tuple[str, float]] = {}
        self.ready = threading.Event()

    # ---------------------------------------------------------------- setup
    def setup(self) -> None:
        db.wait_for_db()
        db.ensure_schema()
        for stream in (settings.EVENTS_STREAM, settings.REQUESTS_STREAM):
            while True:
                try:
                    self.redis.xgroup_create(stream, settings.GROUP, id="0", mkstream=True)
                    break
                except redis.ResponseError as error:
                    if "BUSYGROUP" in str(error):
                        break
                    raise
                except redis.ConnectionError as error:
                    log.info("redis недоступен: %s", error)
                    time.sleep(2)
        # забрать неподтверждённые записи прежних потребителей
        for stream in (settings.EVENTS_STREAM, settings.REQUESTS_STREAM):
            cursor = "0-0"
            while True:
                result = self.redis.xautoclaim(stream, settings.GROUP, CONSUMER, min_idle_time=0, start_id=cursor, count=500)
                cursor = result[0]
                if cursor in ("0-0", b"0-0"):
                    break
        self.ready.set()
        log.info("groups ready; consumer=%s", CONSUMER)

    # ---------------------------------------------------------------- loop
    def run(self) -> None:
        while True:
            try:
                self.setup()
                self._replay_own_pending()
                self._loop()
            except (redis.ConnectionError, redis.TimeoutError) as error:
                log.error("redis error: %s; reconnect", error)
                time.sleep(2)
            except Exception:  # noqa: BLE001
                log.exception("worker loop failed; restart in 2s")
                time.sleep(2)

    def _replay_own_pending(self) -> None:
        """Записи, доставленные этому потребителю ранее и не подтверждённые (после рестарта)."""
        for stream, handler in (
            (settings.EVENTS_STREAM, self.handle_event),
            (settings.REQUESTS_STREAM, self.handle_request),
        ):
            last = "0-0"
            while True:
                response = self.redis.xreadgroup(settings.GROUP, CONSUMER, {stream: last}, count=200)
                entries = response[0][1] if response else []
                entries = [(eid, fields) for eid, fields in entries if fields is not None]
                if not entries:
                    break
                for entry_id, fields in entries:
                    if handler == self.handle_request and self._is_waiting_entry(entry_id):
                        continue
                    handler(entry_id, fields)
                    last = entry_id
                last = entries[-1][0]

    def _is_waiting_entry(self, entry_id: str) -> bool:
        return any(eid == entry_id for eid, _ in self.waiting.values())

    def _loop(self) -> None:
        while True:
            response = self.redis.xreadgroup(
                settings.GROUP,
                CONSUMER,
                {settings.EVENTS_STREAM: ">", settings.REQUESTS_STREAM: ">"},
                count=200,
                block=200,
            )
            by_stream = {name: entries for name, entries in (response or [])}
            for entry_id, fields in by_stream.get(settings.EVENTS_STREAM, []):
                self.handle_event(entry_id, fields or {})
            for entry_id, fields in by_stream.get(settings.REQUESTS_STREAM, []):
                self.handle_request(entry_id, fields or {})
            self._retry_waiting()

    def _ack(self, stream: str, entry_id: str) -> None:
        self.redis.xack(stream, settings.GROUP, entry_id)

    # --------------------------------------------------------------- events
    def handle_event(self, entry_id: str, fields: dict) -> None:
        event_id = None
        try:
            payload = decode_payload(fields)
            if isinstance(payload, dict) and isinstance(payload.get("event_id"), str):
                event_id = payload["event_id"]
        except Invalid:
            payload = None
        detail = {"entry_id": entry_id, "event_id": event_id}
        self.pause.checkpoint("after_receive", "event", detail)

        ms, seq = entry_key(entry_id)
        outcome = None
        with db.transaction() as cur:
            cur.execute(
                "SELECT outcome FROM hw5.journal WHERE stream = %s AND entry_id = %s",
                (settings.EVENTS_STREAM, entry_id),
            )
            if cur.fetchone() is None:
                clock = db.fetch_clock(cur, lock=True)
                db.fetch_counters(cur, lock=True)
                outcome, reason = self._apply_event(cur, entry_id, fields, clock)
                cur.execute(
                    "INSERT INTO hw5.journal (stream, entry_id, ms, seq, outcome, ref) VALUES (%s, %s, %s, %s, %s, %s)",
                    (settings.EVENTS_STREAM, entry_id, ms, seq, outcome, event_id),
                )
                if reason:
                    cur.execute(
                        "INSERT INTO hw5.rejections (entry_id, kind, reason, detail) VALUES (%s, 'event', %s, %s)",
                        (entry_id, outcome, reason),
                    )
        if outcome is not None:
            log.info("event %s (%s): %s", entry_id, event_id, outcome)
            self.pause.checkpoint("after_state_write", "event", detail)
        self._ack(settings.EVENTS_STREAM, entry_id)

    def _apply_event(self, cur, entry_id: str, fields: dict, clock: dict) -> tuple[str, str | None]:
        db.bump(cur, received_total=1, window_received=1)
        try:
            event = parse_event(decode_payload(fields))
        except Invalid as error:
            db.bump(cur, invalid_events=1, window_invalid=1)
            return "invalid_event", error.detail
        cur.execute("SELECT * FROM hw5.events WHERE event_id = %s", (event.event_id,))
        known = cur.fetchone()
        if known is not None:
            if event.same_content(known):
                db.bump(cur, duplicates=1)
                return "duplicate", None
            db.bump(cur, conflicts=1)
            return "conflict", "content_mismatch"
        day = event.day
        if day < clock["closed_until"]:
            db.bump(cur, closed_past_rejected=1)
            return "closed_past", f"day {day.isoformat()} < closed_until {clock['closed_until'].isoformat()}"
        kind = event.kind
        cur.execute(
            """
            INSERT INTO hw5.events (event_id, entry_id, invoice_id, stock_code, description, quantity,
                                    invoice_at, unit_price, customer_id, country, day, kind)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                event.event_id,
                entry_id,
                event.invoice_id,
                event.stock_code,
                event.description,
                event.quantity,
                event.invoice_at,
                event.unit_price,
                event.customer_id,
                event.country,
                day,
                kind,
            ),
        )
        if event.customer_id == "":
            db.bump(cur, unattributed=1)
            return "unattributed", None
        deltas = {"attributed_new": 1}
        if kind == "other":
            deltas["non_purchase_rows"] = 1
        elif kind == "cancel":
            deltas["cancellations"] = 1
        db.bump(cur, **deltas)
        return "accepted", None

    # ------------------------------------------------------------- requests
    def handle_request(self, entry_id: str, fields: dict) -> None:
        request_id = None
        try:
            payload = decode_payload(fields)
            if isinstance(payload, dict) and isinstance(payload.get("request_id"), str):
                request_id = payload["request_id"]
        except Invalid:
            payload = None
        detail = {"entry_id": entry_id, "request_id": request_id}
        self.pause.checkpoint("after_receive", "request", detail)

        ms, seq = entry_key(entry_id)
        follow_up: str | None = None  # request_id ok-задания для завершения
        finished_no_history = False
        with db.transaction() as cur:
            cur.execute(
                "SELECT outcome FROM hw5.journal WHERE stream = %s AND entry_id = %s",
                (settings.REQUESTS_STREAM, entry_id),
            )
            if cur.fetchone() is not None:
                done = True
            else:
                done = False
                clock = db.fetch_clock(cur, lock=True)
                db.fetch_counters(cur, lock=True)
                outcome, reason, follow_up = self._accept_request(cur, entry_id, fields, clock)
                if outcome is not None:
                    cur.execute(
                        "INSERT INTO hw5.journal (stream, entry_id, ms, seq, outcome, ref) VALUES (%s, %s, %s, %s, %s, %s)",
                        (settings.REQUESTS_STREAM, entry_id, ms, seq, outcome, request_id),
                    )
                    if reason:
                        cur.execute(
                            "INSERT INTO hw5.rejections (entry_id, kind, reason, detail) VALUES (%s, 'request', %s, %s)",
                            (entry_id, outcome, reason),
                        )
                    finished_no_history = outcome == "no_history"
                    log.info("request %s (%s): %s", entry_id, request_id, outcome)
                    done = True
        if done:
            if finished_no_history:
                self.pause.checkpoint("after_result_write_before_ack", "request", detail)
            self._ack(settings.REQUESTS_STREAM, entry_id)
            return
        if follow_up:
            self.waiting.pop(follow_up, None)
            self._complete(follow_up)

    def _accept_request(self, cur, entry_id: str, fields: dict, clock: dict) -> tuple[str | None, str | None, str | None]:
        """Возвращает (терминальный исход | None, причина отказа, request_id для завершения)."""
        try:
            request = parse_request(decode_payload(fields))
        except Invalid as error:
            db.bump(cur, requests_invalid=1)
            return "invalid_request", error.detail, None
        cur.execute("SELECT * FROM hw5.requests WHERE request_id = %s", (request.request_id,))
        known = cur.fetchone()
        if known is not None:
            if not request.same_content(known):
                db.bump(cur, requests_conflict=1)
                return "conflict", "content_mismatch", None
            if known["entry_id"] == entry_id:
                # редоставка исходной записи: продолжаем по сохранённому выбору
                if known["state"] == "done":
                    return "completed", None, None
                return None, None, request.request_id
            # новая запись с тем же ID и содержимым — повтор идемпотентен
            return "repeat", None, None
        if request.as_of != clock["now"]:
            db.bump(cur, requests_invalid=1)
            return "invalid_request", f"as_of {request.as_of.isoformat()} != now {clock['now'].isoformat()}", None

        rows = self._client_rows(cur, request.client_id, request.as_of)
        if not rows or not has_window_purchase(rows, request.as_of):
            body = {
                "request_id": request.request_id,
                "client_id": request.client_id,
                "as_of": request.as_of.isoformat(),
                "status": "no_history",
                "features": None,
                "model_name": None,
                "model_version": None,
                "probability": None,
                "educational_now": clock["now"].isoformat(),
                "created_at": utc_now(),
            }
            cur.execute(
                """
                INSERT INTO hw5.requests (request_id, entry_id, client_id, as_of, educational_now, state)
                VALUES (%s, %s, %s, %s, %s, 'done')
                """,
                (request.request_id, entry_id, request.client_id, request.as_of, clock["now"]),
            )
            self._insert_prediction(cur, body)
            return "no_history", None, None

        features = compute_features(rows, request.as_of)
        cur.execute(
            """
            INSERT INTO hw5.requests (request_id, entry_id, client_id, as_of, features, educational_now, state)
            VALUES (%s, %s, %s, %s, %s, %s, 'pending')
            """,
            (request.request_id, entry_id, request.client_id, request.as_of, json.dumps(features), clock["now"]),
        )
        return None, None, request.request_id

    @staticmethod
    def _client_rows(cur, client_id: str, as_of) -> list[Row]:
        if client_id == "":
            return []
        cur.execute(
            """
            SELECT invoice_id, stock_code, quantity, unit_price, day, kind
              FROM hw5.events WHERE customer_id = %s AND day < %s
            """,
            (client_id, as_of),
        )
        return [
            Row(r["invoice_id"], r["stock_code"], int(r["quantity"]), Decimal(str(r["unit_price"])), r["day"], r["kind"])
            for r in cur.fetchall()
        ]

    def _insert_prediction(self, cur, body: dict) -> bool:
        cur.execute(
            """
            INSERT INTO hw5.predictions (request_id, client_id, as_of, status, model_name, model_version,
                                         probability, body)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (request_id) DO NOTHING
            """,
            (
                body["request_id"],
                body["client_id"],
                body["as_of"],
                body["status"],
                body["model_name"],
                body["model_version"],
                body["probability"],
                json.dumps(body),
            ),
        )
        inserted = cur.rowcount == 1
        if inserted:
            db.bump(cur, predictions_written=1)
        return inserted

    def _complete(self, request_id: str) -> None:
        """Фиксация пары (однократно) → вызов модели → результат → XACK исходной записи."""
        with db.transaction() as cur:
            cur.execute("SELECT * FROM hw5.requests WHERE request_id = %s FOR UPDATE", (request_id,))
            choice = dict(cur.fetchone())
            if choice["state"] == "done":
                entry_id = choice["entry_id"]
                pair = None
            else:
                entry_id = choice["entry_id"]
                pair = (choice["model_name"], choice["model_version"]) if choice["model_name"] else None
                if pair is None:
                    active = db.active_model(cur)
                    if active is None:
                        self._defer(request_id, entry_id, "no active model")
                        return
                    pair = (active["model_name"], active["model_version"])
                    cur.execute(
                        """
                        UPDATE hw5.requests SET model_name = %s, model_version = %s, pair_fixed_at = now()
                         WHERE request_id = %s AND model_name IS NULL
                        """,
                        (pair[0], pair[1], request_id),
                    )
                    log.info("request %s: pair fixed %s v%s", request_id, *pair)
        if choice["state"] == "done":
            self._finish_done(entry_id)
            return

        detail = {"entry_id": entry_id, "request_id": request_id}
        self.pause.checkpoint("after_choice_write", "request", detail)

        features = choice["features"]
        try:
            status, body = call_model(pair, features)
        except (OSError, http.client.HTTPException, ValueError) as error:
            self._defer(request_id, entry_id, f"model-service unreachable: {error}")
            return
        if status != 200 or not isinstance(body, dict) or not isinstance(body.get("probability"), (int, float)):
            self._defer(request_id, entry_id, f"model-service HTTP {status}: {body}")
            return
        probability = float(body["probability"])

        ms, seq = entry_key(entry_id)
        with db.transaction() as cur:
            db.fetch_counters(cur, lock=True)
            result = {
                "request_id": request_id,
                "client_id": choice["client_id"],
                "as_of": choice["as_of"].isoformat(),
                "status": "ok",
                "features": features,
                "model_name": pair[0],
                "model_version": pair[1],
                "probability": probability,
                "educational_now": choice["educational_now"].isoformat(),
                "created_at": utc_now(),
            }
            self._insert_prediction(cur, result)
            cur.execute("UPDATE hw5.requests SET state = 'done' WHERE request_id = %s", (request_id,))
            cur.execute(
                """
                INSERT INTO hw5.journal (stream, entry_id, ms, seq, outcome, ref) VALUES (%s, %s, %s, %s, 'ok', %s)
                ON CONFLICT DO NOTHING
                """,
                (settings.REQUESTS_STREAM, entry_id, ms, seq, request_id),
            )
        log.info("request %s: ok p=%r (%s v%s)", request_id, probability, *pair)
        self.waiting.pop(request_id, None)
        self.pause.checkpoint("after_result_write_before_ack", "request", detail)
        self._ack(settings.REQUESTS_STREAM, entry_id)

    def _finish_done(self, entry_id: str) -> None:
        ms, seq = entry_key(entry_id)
        with db.transaction() as cur:
            cur.execute(
                """
                INSERT INTO hw5.journal (stream, entry_id, ms, seq, outcome) VALUES (%s, %s, %s, %s, 'completed')
                ON CONFLICT DO NOTHING
                """,
                (settings.REQUESTS_STREAM, entry_id, ms, seq),
            )
        self._ack(settings.REQUESTS_STREAM, entry_id)

    def _defer(self, request_id: str, entry_id: str, why: str) -> None:
        if request_id not in self.waiting:
            log.warning("request %s waits: %s", request_id, why)
        self.waiting[request_id] = (entry_id, time.monotonic() + RETRY_SECONDS)

    def _retry_waiting(self) -> None:
        now = time.monotonic()
        for request_id, (entry_id, due) in sorted(self.waiting.items(), key=lambda item: entry_key(item[1][0])):
            if due <= now:
                self._complete(request_id)

    # --------------------------------------------------------------- status
    def boundary(self, cur, stream: str) -> str:
        nonterminal: list[tuple[int, int]] = []
        try:
            pending = self.redis.xpending_range(stream, settings.GROUP, min="-", max="+", count=10000)
        except redis.ResponseError:
            pending = []
        ids = [row["message_id"] for row in pending]
        if ids:
            cur.execute(
                "SELECT entry_id FROM hw5.journal WHERE stream = %s AND entry_id = ANY(%s)", (stream, ids)
            )
            terminal = {row["entry_id"] for row in cur.fetchall()}
            nonterminal = [entry_key(i) for i in ids if i not in terminal]
        if nonterminal:
            ms, seq = min(nonterminal)
            cur.execute(
                """
                SELECT entry_id FROM hw5.journal
                 WHERE stream = %s AND (ms, seq) < (%s, %s)
                 ORDER BY ms DESC, seq DESC LIMIT 1
                """,
                (stream, ms, seq),
            )
        else:
            cur.execute(
                "SELECT entry_id FROM hw5.journal WHERE stream = %s ORDER BY ms DESC, seq DESC LIMIT 1",
                (stream,),
            )
        row = cur.fetchone()
        return row["entry_id"] if row else "0-0"

    def status(self) -> dict[str, Any]:
        with db.transaction() as cur:
            clock = db.fetch_clock(cur)
            counters = db.fetch_counters(cur)
            health = monitoring.stream_health(self.redis)
            last_event = self.boundary(cur, settings.EVENTS_STREAM)
            last_request = self.boundary(cur, settings.REQUESTS_STREAM)
        return {
            "now": clock["now"].isoformat(),
            "closed_until": clock["closed_until"].isoformat(),
            "events_pending": health["events_pending"],
            "requests_pending": health["requests_pending"],
            "received_total": counters["received_total"],
            "invalid_events": counters["invalid_events"],
            "conflicts": counters["conflicts"],
            "closed_past_rejected": counters["closed_past_rejected"],
            "duplicates": counters["duplicates"],
            "unattributed": counters["unattributed"],
            "attributed_new": counters["attributed_new"],
            "requests_invalid": counters["requests_invalid"],
            "requests_conflict": counters["requests_conflict"],
            "predictions_written": counters["predictions_written"],
            "last_event_id": last_event,
            "last_request_id": last_request,
        }

    # ----------------------------------------------------------------- time
    def advance_time(self, payload: Any) -> dict[str, str]:
        if not isinstance(payload, dict) or not {"now", "closed_until"} <= set(payload):
            raise HttpError(400, "invalid_request", "ожидаются поля now и closed_until")
        try:
            new_now = parse_date(payload["now"])
            new_closed = parse_date(payload["closed_until"])
        except Invalid as error:
            raise HttpError(400, "invalid_request", "дата YYYY-MM-DD: " + error.detail) from error
        observed_until = settings.request_config()["observed_until"]
        with db.transaction() as cur:
            clock = db.fetch_clock(cur, lock=True)
            problems = []
            if new_now < clock["now"]:
                problems.append("now не может уменьшаться")
            if new_closed < clock["closed_until"]:
                problems.append("closed_until не может уменьшаться")
            if new_closed > new_now:
                problems.append("closed_until > now")
            if new_closed > observed_until:
                problems.append("closed_until > observed_until")
            if problems:
                raise HttpError(400, "invalid_request", "; ".join(problems))
            changed = (new_now, new_closed) != (clock["now"], clock["closed_until"])
            if changed:
                # оценить закрывающееся окно → обнулить окно → применить время
                monitoring.evaluate_input_quality(cur)
                cur.execute("UPDATE hw5.counters SET window_received = 0, window_invalid = 0 WHERE id = 1")
                cur.execute(
                    "UPDATE hw5.clock SET now = %s, closed_until = %s, updated_at = now() WHERE id = 1",
                    (new_now, new_closed),
                )
        if changed:
            with db.transaction() as cur:
                monitoring.evaluate_alerts(cur, self.redis)
        return {"now": new_now.isoformat(), "closed_until": new_closed.isoformat()}

    def rejections(self, limit: int) -> list[dict[str, Any]]:
        with db.transaction() as cur:
            cur.execute(
                "SELECT entry_id, kind, reason, detail, at FROM hw5.rejections ORDER BY id DESC LIMIT %s",
                (limit,),
            )
            return [
                {
                    "id": row["entry_id"],
                    "kind": row["kind"],
                    "reason": row["reason"],
                    "detail": row["detail"],
                    "at": monitoring.iso(row["at"]),
                }
                for row in cur.fetchall()
            ]


# ---------------------------------------------------------------------- http
def build_app(worker: Worker) -> App:
    app = App("stream-worker")

    @app.route("GET", "/health")
    def health(_: Request):
        if not worker.ready.is_set():
            return 503, {"status": "starting"}
        worker.redis.ping()
        with db.transaction() as cur:
            cur.execute("SELECT 1")
        return 200, {"status": "ok"}

    @app.route("GET", "/stream/status")
    def stream_status(_: Request):
        return 200, worker.status()

    @app.route("GET", "/stream/rejections")
    def stream_rejections(request: Request):
        raw = request.arg("limit") or "50"
        try:
            limit = max(1, min(10000, int(raw)))
        except ValueError as error:
            raise HttpError(400, "invalid_request", "limit") from error
        return 200, {"rejections": worker.rejections(limit)}

    @app.route("POST", "/admin/time")
    def admin_time(request: Request):
        return 200, worker.advance_time(request.json())

    @app.route("POST", "/admin/pause")
    def admin_pause(request: Request):
        body = request.json()
        if not isinstance(body, dict) or body.get("point") not in ALL_POINTS:
            raise HttpError(400, "invalid_request", "point: " + ", ".join(sorted(ALL_POINTS)))
        point = body["point"]
        kind = None
        if point == "after_receive":
            kind = body.get("kind")
            if kind not in ("event", "request"):
                raise HttpError(400, "invalid_request", "kind: event|request")
        state = worker.pause.arm(point, kind)
        return 200, {"armed": state["armed"], "point": point, "kind": kind}

    @app.route("GET", "/admin/pause")
    def admin_pause_state(_: Request):
        return 200, worker.pause.state()

    @app.route("POST", "/admin/resume")
    def admin_resume(_: Request):
        worker.pause.resume()
        return 200, {"resumed": True}

    return app


def main() -> None:
    settings.setup_logging()
    worker = Worker()
    threading.Thread(target=worker.run, name="stream-loop", daemon=True).start()
    build_app(worker).serve(PORT)


if __name__ == "__main__":
    main()
