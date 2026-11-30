"""Postgres: схема HW4/HW5 и короткие транзакции."""

from __future__ import annotations

import contextlib
import logging
import time
from typing import Iterator

import psycopg2
import psycopg2.extras

from . import settings

log = logging.getLogger("hw5.db")

COUNTER_FIELDS = (
    "received_total",
    "invalid_events",
    "conflicts",
    "closed_past_rejected",
    "duplicates",
    "unattributed",
    "attributed_new",
    "non_purchase_rows",
    "cancellations",
    "requests_invalid",
    "requests_conflict",
    "predictions_written",
    "window_received",
    "window_invalid",
)

SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS hw4;
CREATE SCHEMA IF NOT EXISTS hw5;

CREATE TABLE IF NOT EXISTS hw4.active_model (
    id smallint PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    model_name text NOT NULL,
    model_version text NOT NULL,
    activation_id text NOT NULL,
    state_id text NOT NULL,
    activated_at timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS hw4.activations (
    activation_id text PRIMARY KEY,
    model_name text NOT NULL,
    model_version text NOT NULL,
    state_id text NOT NULL,
    activated_at timestamptz NOT NULL
);
CREATE SEQUENCE IF NOT EXISTS hw4.state_seq;

CREATE TABLE IF NOT EXISTS hw5.clock (
    id smallint PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    now date NOT NULL,
    closed_until date NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS hw5.counters (
    id smallint PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    received_total bigint NOT NULL DEFAULT 0,
    invalid_events bigint NOT NULL DEFAULT 0,
    conflicts bigint NOT NULL DEFAULT 0,
    closed_past_rejected bigint NOT NULL DEFAULT 0,
    duplicates bigint NOT NULL DEFAULT 0,
    unattributed bigint NOT NULL DEFAULT 0,
    attributed_new bigint NOT NULL DEFAULT 0,
    non_purchase_rows bigint NOT NULL DEFAULT 0,
    cancellations bigint NOT NULL DEFAULT 0,
    requests_invalid bigint NOT NULL DEFAULT 0,
    requests_conflict bigint NOT NULL DEFAULT 0,
    predictions_written bigint NOT NULL DEFAULT 0,
    window_received bigint NOT NULL DEFAULT 0,
    window_invalid bigint NOT NULL DEFAULT 0
);
-- журнал терминальных исходов: ключ — ID записи потока
CREATE TABLE IF NOT EXISTS hw5.journal (
    stream text NOT NULL,
    entry_id text NOT NULL,
    ms bigint NOT NULL,
    seq bigint NOT NULL,
    outcome text NOT NULL,
    ref text,
    at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (stream, entry_id)
);
CREATE INDEX IF NOT EXISTS journal_order ON hw5.journal (stream, ms, seq);
-- принятые события (идентичность + состояние клиентов)
CREATE TABLE IF NOT EXISTS hw5.events (
    event_id text PRIMARY KEY,
    entry_id text NOT NULL,
    invoice_id text NOT NULL,
    stock_code text NOT NULL,
    description text NOT NULL,
    quantity bigint NOT NULL,
    invoice_at text NOT NULL,
    unit_price numeric NOT NULL,
    customer_id text NOT NULL,
    country text NOT NULL,
    day date NOT NULL,
    kind text NOT NULL,
    received_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS events_client_day ON hw5.events (customer_id, day);
-- зафиксированный выбор задания
CREATE TABLE IF NOT EXISTS hw5.requests (
    request_id text PRIMARY KEY,
    entry_id text NOT NULL,
    client_id text NOT NULL,
    as_of date NOT NULL,
    features jsonb,
    model_name text,
    model_version text,
    educational_now date NOT NULL,
    state text NOT NULL,
    accepted_at timestamptz NOT NULL DEFAULT now(),
    pair_fixed_at timestamptz
);
-- неизменяемые результаты
CREATE TABLE IF NOT EXISTS hw5.predictions (
    request_id text PRIMARY KEY,
    client_id text NOT NULL,
    as_of date NOT NULL,
    status text NOT NULL,
    model_name text,
    model_version text,
    probability double precision,
    body text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS hw5.rejections (
    id bigserial PRIMARY KEY,
    entry_id text NOT NULL,
    kind text NOT NULL,
    reason text NOT NULL,
    detail text,
    at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS hw5.alerts (
    seq bigserial PRIMARY KEY,
    id text UNIQUE NOT NULL,
    kind text NOT NULL,
    severity text NOT NULL,
    reason text NOT NULL,
    opened_at timestamptz NOT NULL,
    status text NOT NULL,
    acked_at timestamptz,
    counter_value bigint
);
"""


def connect():
    return psycopg2.connect(settings.PG_DSN, connect_timeout=5)


def wait_for_db(timeout: float = 300) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            connect().close()
            return
        except psycopg2.OperationalError as error:
            if time.monotonic() > deadline:
                raise
            log.info("postgres недоступен: %s", error)
            time.sleep(2)


def ensure_schema() -> None:
    """Идемпотентная схема и начальные значения только для чистой среды."""
    cfg = settings.request_config()
    with transaction() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(55055)")
        cur.execute(SCHEMA_SQL)
        cur.execute(
            "INSERT INTO hw5.clock (id, now, closed_until) VALUES (1, %s, %s) ON CONFLICT (id) DO NOTHING",
            (cfg["observed_from"], cfg["observed_from"]),
        )
        cur.execute("INSERT INTO hw5.counters (id) VALUES (1) ON CONFLICT (id) DO NOTHING")


@contextlib.contextmanager
def transaction() -> Iterator[psycopg2.extras.RealDictCursor]:
    conn = connect()
    try:
        with conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                yield cur
    finally:
        conn.close()


def fetch_clock(cur, lock: bool = False) -> dict:
    cur.execute("SELECT now, closed_until FROM hw5.clock WHERE id = 1" + (" FOR UPDATE" if lock else ""))
    return dict(cur.fetchone())


def fetch_counters(cur, lock: bool = False) -> dict:
    cur.execute("SELECT * FROM hw5.counters WHERE id = 1" + (" FOR UPDATE" if lock else ""))
    row = dict(cur.fetchone())
    row.pop("id", None)
    return {k: int(v) for k, v in row.items()}


def bump(cur, **deltas: int) -> None:
    if not deltas:
        return
    for name in deltas:
        if name not in COUNTER_FIELDS:
            raise ValueError(name)
    assignments = ", ".join(f"{name} = {name} + %s" for name in deltas)
    cur.execute(f"UPDATE hw5.counters SET {assignments} WHERE id = 1", tuple(deltas.values()))


def active_model(cur) -> dict | None:
    cur.execute(
        "SELECT model_name, model_version, activation_id, state_id, activated_at FROM hw4.active_model WHERE id = 1"
    )
    row = cur.fetchone()
    return dict(row) if row else None
