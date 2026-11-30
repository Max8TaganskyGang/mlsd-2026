"""Отчёт мониторинга (§11) и правила алертов. Общий код для monitor и stream-worker."""

from __future__ import annotations

import logging
import math
from datetime import date, datetime, timedelta, timezone
from typing import Any

from . import db, settings
from .domain import HORIZON_DAYS, HISTORY_DAYS, bin_index, probability_bin

log = logging.getLogger("hw5.monitoring")

DRIFT_THRESHOLD = 0.20
MIN_OBSERVATIONS = 200
LAG_SECONDS = 120
INPUT_QUALITY_MIN = 20
INPUT_QUALITY_SHARE = 0.05

PUBLIC_COUNTERS = (
    "received_total",
    "invalid_events",
    "conflicts",
    "closed_past_rejected",
    "duplicates",
    "unattributed",
    "attributed_new",
    "requests_invalid",
    "requests_conflict",
)


def utc_now_iso(value: datetime | None = None) -> str:
    value = value or datetime.now(timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso(value: datetime | None) -> str | None:
    return utc_now_iso(value) if value else None


# --------------------------------------------------------------------- stream
def stream_health(redis_client) -> dict[str, Any]:
    result = {"events_pending": 0, "requests_pending": 0, "oldest_pending_idle_seconds": 0}
    idle_ms = 0
    for stream, field in (
        (settings.EVENTS_STREAM, "events_pending"),
        (settings.REQUESTS_STREAM, "requests_pending"),
    ):
        try:
            summary = redis_client.xpending(stream, settings.GROUP)
            result[field] = int(summary.get("pending") or 0)
            if result[field]:
                rows = redis_client.xpending_range(stream, settings.GROUP, min="-", max="+", count=10000)
                for row in rows:
                    idle_ms = max(idle_ms, int(row.get("time_since_delivered") or 0))
        except Exception as error:  # noqa: BLE001 — группы может ещё не быть
            log.debug("xpending %s: %s", stream, error)
    result["oldest_pending_idle_seconds"] = idle_ms // 1000
    return result


# ---------------------------------------------------------------------- drift
def _distribution(cur, at: date) -> tuple[int, list[float]]:
    """Популяция сдвига: клиенты с приписанным принятым событием со днём < at."""
    cur.execute(
        """
        SELECT customer_id,
               count(DISTINCT invoice_id) FILTER (WHERE kind = 'purchase' AND day >= %s) AS orders
          FROM hw5.events
         WHERE customer_id <> '' AND day < %s
         GROUP BY customer_id
        """,
        (at - timedelta(days=HISTORY_DAYS), at),
    )
    counts = [0, 0, 0, 0, 0]
    for row in cur.fetchall():
        counts[bin_index(int(row["orders"]))] += 1
    n = sum(counts)
    bins = [c / n for c in counts] if n else [0.0] * 5
    return n, bins


def drift_section(cur, clock: dict) -> dict[str, Any]:
    cfg = settings.request_config()
    reference_until = cfg["reference_until"]
    ref_n, ref_bins = _distribution(cur, reference_until)
    cur_n, cur_bins = _distribution(cur, clock["now"])
    frozen = clock["closed_until"] >= reference_until
    statistic = None
    if ref_n and cur_n:
        statistic = 0.5 * sum(abs(p - q) for p, q in zip(ref_bins, cur_bins))
    if ref_n < MIN_OBSERVATIONS or cur_n < MIN_OBSERVATIONS or statistic is None:
        status = "insufficient_data"
    elif frozen and statistic >= DRIFT_THRESHOLD:
        status = "drift"
    else:
        status = "ok"
    return {
        "status": status,
        "statistic": statistic,
        "threshold": DRIFT_THRESHOLD,
        "min_observations": MIN_OBSERVATIONS,
        "reference": {
            "from": cfg["reference_from"].isoformat(),
            "until": reference_until.isoformat(),
            "n": ref_n,
            "bins": ref_bins,
            "frozen": frozen,
        },
        "current": {"n": cur_n, "bins": cur_bins},
    }


# ---------------------------------------------------------------- predictions
def predictions_section(cur) -> dict[str, Any]:
    cur.execute(
        "SELECT status, model_name, model_version, probability FROM hw5.predictions ORDER BY request_id"
    )
    rows = cur.fetchall()
    by_version: dict[str, dict[str, dict[str, Any]]] = {}
    ok = no_history = 0
    sums: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        if row["status"] == "ok":
            ok += 1
            sums.setdefault((row["model_name"], row["model_version"]), []).append(float(row["probability"]))
        else:
            no_history += 1
    for (name, version), probabilities in sorted(sums.items()):
        histogram = [0, 0, 0, 0, 0]
        for p in probabilities:
            histogram[probability_bin(p)] += 1
        by_version.setdefault(name, {})[version] = {
            "count": len(probabilities),
            "mean_probability": sum(probabilities) / len(probabilities),
            "histogram": histogram,
        }
    return {"total": len(rows), "ok": ok, "no_history": no_history, "by_version": by_version}


def _log_loss(pairs: list[tuple[float, int]]) -> float:
    eps = 1e-12
    total = 0.0
    for p, y in pairs:
        p = min(max(p, eps), 1 - eps)
        total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return total / len(pairs)


def _roc_auc(pairs: list[tuple[float, int]]) -> float | None:
    positives = [p for p, y in pairs if y == 1]
    negatives = [p for p, y in pairs if y == 0]
    if not positives or not negatives:
        return None
    score = 0.0
    for p in positives:
        for q in negatives:
            if p > q:
                score += 1.0
            elif p == q:
                score += 0.5
    return score / (len(positives) * len(negatives))


def labels_and_quality(cur, clock: dict) -> tuple[dict[str, int], dict[str, Any]]:
    cur.execute(
        """
        SELECT p.request_id, p.model_name, p.model_version, p.probability, p.as_of,
               EXISTS (
                   SELECT 1 FROM hw5.events e
                    WHERE e.customer_id = p.client_id AND e.kind = 'purchase'
                      AND e.day >= p.as_of AND e.day < p.as_of + %s
               ) AS label
          FROM hw5.predictions p
         WHERE p.status = 'ok'
         ORDER BY p.request_id
        """,
        (HORIZON_DAYS,),
    )
    matured = immature = 0
    groups: dict[tuple[str, str], list[tuple[float, int]]] = {}
    for row in cur.fetchall():
        horizon = row["as_of"] + timedelta(days=HORIZON_DAYS)
        if clock["now"] >= horizon and clock["closed_until"] >= horizon:
            matured += 1
            groups.setdefault((row["model_name"], row["model_version"]), []).append(
                (float(row["probability"]), 1 if row["label"] else 0)
            )
        else:
            immature += 1
    by_version: dict[str, dict[str, Any]] = {}
    for (name, version), pairs in sorted(groups.items()):
        auc = _roc_auc(pairs)
        by_version.setdefault(name, {})[version] = {
            "n": len(pairs),
            # пустой или одноклассовый набор: not_assessed, обе метрики null
            "log_loss": _log_loss(pairs) if auc is not None else None,
            "roc_auc": auc,
            "status": "ok" if auc is not None else "not_assessed",
        }
    return {"matured": matured, "immature": immature}, {"by_version": by_version}


def build_report(cur, redis_client) -> dict[str, Any]:
    clock = db.fetch_clock(cur)
    counters = db.fetch_counters(cur)
    quality_counters = {name: counters[name] for name in PUBLIC_COUNTERS}
    quality_counters["non_purchase_rows"] = counters["non_purchase_rows"]
    quality_counters["cancellations"] = counters["cancellations"]
    quality_counters["since_last_advance"] = {
        "received": counters["window_received"],
        "invalid_events": counters["window_invalid"],
    }
    labels, quality = labels_and_quality(cur, clock)
    return {
        "now": clock["now"].isoformat(),
        "closed_until": clock["closed_until"].isoformat(),
        "input_quality": quality_counters,
        "drift": drift_section(cur, clock),
        "predictions": predictions_section(cur),
        "stream_health": stream_health(redis_client),
        "labels": labels,
        "quality": quality,
    }


# --------------------------------------------------------------------- alerts
def _has_open(cur, kind: str) -> bool:
    cur.execute("SELECT 1 FROM hw5.alerts WHERE kind = %s AND status = 'open' LIMIT 1", (kind,))
    return cur.fetchone() is not None


def _open(cur, kind: str, severity: str, reason: str, counter: int | None = None) -> str | None:
    if _has_open(cur, kind):
        return None
    cur.execute("SELECT nextval(pg_get_serial_sequence('hw5.alerts', 'seq')) AS seq")
    seq = int(cur.fetchone()["seq"])
    alert_id = f"{kind}-{seq}"
    cur.execute(
        """
        INSERT INTO hw5.alerts (seq, id, kind, severity, reason, opened_at, status, counter_value)
        VALUES (%s, %s, %s, %s, %s, now(), 'open', %s)
        """,
        (seq, alert_id, kind, severity, reason, counter),
    )
    log.warning("alert opened: %s (%s)", alert_id, reason)
    return alert_id


def lock_alerts(cur) -> None:
    cur.execute("SELECT pg_advisory_xact_lock(55056)")


def evaluate_input_quality(cur) -> None:
    """Оценка закрывающегося окна; вызывается только при успешном продвижении времени."""
    lock_alerts(cur)
    counters = db.fetch_counters(cur)
    received = counters["window_received"]
    invalid = counters["window_invalid"]
    if received >= INPUT_QUALITY_MIN and invalid / received >= INPUT_QUALITY_SHARE:
        _open(
            cur,
            "input_quality",
            "warning",
            f"invalid_share={invalid}/{received}={invalid / received:.4f}>=0.05",
        )


def evaluate_alerts(cur, redis_client, report: dict[str, Any] | None = None) -> None:
    """drift, stream_lag, event_conflict по текущему состоянию."""
    lock_alerts(cur)
    clock = db.fetch_clock(cur)
    drift = report["drift"] if report else drift_section(cur, clock)
    if (
        drift["reference"]["frozen"]
        and drift["statistic"] is not None
        and drift["statistic"] >= DRIFT_THRESHOLD
        and drift["reference"]["n"] >= MIN_OBSERVATIONS
        and drift["current"]["n"] >= MIN_OBSERVATIONS
    ):
        # статистика в причине — полной точностью (repr float), сверяется с отчётом с допуском 1e-9
        _open(cur, "drift", "critical", f"half_l1={drift['statistic']!r}>=0.20")

    health = report["stream_health"] if report else stream_health(redis_client)
    if health["oldest_pending_idle_seconds"] >= LAG_SECONDS:
        _open(cur, "stream_lag", "warning", f"oldest_pending_idle_seconds={health['oldest_pending_idle_seconds']}>=120")

    counters = db.fetch_counters(cur)
    conflicts = counters["conflicts"] + counters["requests_conflict"]
    if not _has_open(cur, "event_conflict"):
        cur.execute(
            "SELECT counter_value FROM hw5.alerts WHERE kind = 'event_conflict' ORDER BY seq DESC LIMIT 1"
        )
        row = cur.fetchone()
        last = int(row["counter_value"] or 0) if row else 0
        if conflicts > last:
            _open(cur, "event_conflict", "warning", f"conflicts={conflicts}>{last}", counter=conflicts)


def alert_json(row: dict) -> dict[str, Any]:
    return {
        "id": row["id"],
        "kind": row["kind"],
        "severity": row["severity"],
        "reason": row["reason"],
        "opened_at": iso(row["opened_at"]),
        "status": row["status"],
        "acked_at": iso(row["acked_at"]),
    }


def list_alerts(cur) -> list[dict[str, Any]]:
    cur.execute("SELECT * FROM hw5.alerts ORDER BY seq DESC")
    return [alert_json(dict(row)) for row in cur.fetchall()]


def ack_alert(cur, alert_id: str) -> dict[str, Any] | None:
    cur.execute(
        """
        UPDATE hw5.alerts SET status = 'acknowledged', acked_at = COALESCE(acked_at, now())
         WHERE id = %s
        RETURNING *
        """,
        (alert_id,),
    )
    row = cur.fetchone()
    return alert_json(dict(row)) if row else None
