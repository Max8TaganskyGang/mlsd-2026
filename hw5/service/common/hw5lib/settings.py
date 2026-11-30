"""Настройки сервисов из переменных окружения и /input/request.json."""

from __future__ import annotations

import json
import logging
import os
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path


def env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


PG_DSN = env("HW5_PG_DSN", "postgresql://hw:hw@postgres:5432/hw")
REDIS_HOST = env("REDIS_HOST", "redis")
REDIS_PORT = int(env("REDIS_PORT", "6379"))
INPUT_DIR = Path(env("HW5_INPUT_PATH", "/input"))
MODEL_SERVICE_URL = env("MODEL_SERVICE_URL", "http://model-service:8082")
FEATURE_SERVICE_URL = env("FEATURE_SERVICE_URL", "http://feature-service:8081")
MLFLOW_URL = env("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MODELS_CONFIG = Path(env("HW5_MODELS_CONFIG", "/app/config/models.json"))

EVENTS_STREAM = "hw5:events"
REQUESTS_STREAM = "hw5:requests"
GROUP = "hw5-workers"

FEATURE_ORDER = (
    "order_count_90d",
    "total_amount_90d",
    "average_order_amount_90d",
    "days_since_last_order",
    "distinct_stock_codes_90d",
    "return_rate_90d",
    "order_count_30d",
    "total_amount_30d",
)


def setup_logging() -> None:
    logging.basicConfig(
        level=env("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _as_date(value: str) -> date:
    return datetime.strptime(value[:10], "%Y-%m-%d").date()


@lru_cache(maxsize=1)
def request_config() -> dict:
    """Границы учебного прогона из request.json (значения по умолчанию — toy)."""
    raw: dict = {}
    path = INPUT_DIR / "request.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logging.getLogger("hw5.settings").warning("request.json недоступен: %s", path)
    observed_from = _as_date(raw.get("observed_from") or env("HW5_OBSERVED_FROM", "2011-01-01"))
    observed_until = _as_date(raw.get("observed_until") or env("HW5_OBSERVED_UNTIL", "2011-04-01"))
    reference_until = _as_date(raw.get("reference_until") or env("HW5_REFERENCE_UNTIL", "2011-03-01"))
    reference_from = (
        _as_date(raw["reference_from"]) if raw.get("reference_from") else None
    )
    from datetime import timedelta

    if reference_from is None:
        reference_from = reference_until - timedelta(days=90)
    return {
        "observed_from": observed_from,
        "observed_until": observed_until,
        "reference_from": reference_from,
        "reference_until": reference_until,
        "history_days": int(raw.get("history_days") or 90),
        "horizon_days": int(raw.get("horizon_days") or 30),
        "snapshots": [s.get("as_of", "")[:10] for s in raw.get("snapshots") or []],
    }


@lru_cache(maxsize=1)
def models_config() -> dict:
    try:
        return json.loads(MODELS_CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"default_model": "hw4-logistic", "default_version": "1", "feature_order": list(FEATURE_ORDER)}
