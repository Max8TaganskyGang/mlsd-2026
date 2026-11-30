"""Правила контракта: схема событий и заданий, классификация строк, восемь признаков."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from typing import Any, Iterable

EVENT_FIELDS = frozenset(
    {
        "event_id",
        "invoice_id",
        "stock_code",
        "description",
        "quantity",
        "invoice_at",
        "unit_price",
        "customer_id",
        "country",
    }
)
EVENT_STRING_FIELDS = EVENT_FIELDS - {"quantity"}
REQUEST_FIELDS = frozenset({"request_id", "client_id", "as_of"})

_PRICE = re.compile(r"^-?\d+\.\d{6}$")
_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

SIX = Decimal("0.000001")
TWO = Decimal("0.01")
HISTORY_DAYS = 90
SHORT_DAYS = 30
HORIZON_DAYS = 30


class Invalid(Exception):
    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


def parse_date(value: Any) -> date:
    if not isinstance(value, str) or not _DATE.match(value):
        raise Invalid("date_format")
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as error:
        raise Invalid("date_value") from error


def decode_payload(fields: dict) -> Any:
    raw = fields.get("payload")
    if raw is None:
        raise Invalid("payload_missing")
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        return json.loads(raw)
    except ValueError as error:
        raise Invalid("payload_not_json") from error


@dataclass(frozen=True)
class Event:
    event_id: str
    invoice_id: str
    stock_code: str
    description: str
    quantity: int
    invoice_at: str
    unit_price: Decimal
    customer_id: str
    country: str

    @property
    def day(self) -> date:
        return datetime.strptime(self.invoice_at, "%Y-%m-%dT%H:%M:%S").date()

    @property
    def kind(self) -> str:
        return classify(self.invoice_id, self.quantity, self.unit_price)

    def same_content(self, row: dict) -> bool:
        """Сравнение по нормализованным значениям объявленных полей."""
        return (
            self.invoice_id == row["invoice_id"]
            and self.stock_code == row["stock_code"]
            and self.description == row["description"]
            and self.quantity == int(row["quantity"])
            and self.invoice_at == row["invoice_at"]
            and self.unit_price == Decimal(str(row["unit_price"]))
            and self.customer_id == row["customer_id"]
            and self.country == row["country"]
        )


def parse_event(payload: Any) -> Event:
    if not isinstance(payload, dict):
        raise Invalid("not_object")
    keys = set(payload)
    if keys != EVENT_FIELDS:
        missing = sorted(EVENT_FIELDS - keys)
        extra = sorted(keys - EVENT_FIELDS)
        raise Invalid("fields:" + ",".join(["-" + m for m in missing] + ["+" + e for e in extra]))
    for name in EVENT_STRING_FIELDS:
        if not isinstance(payload[name], str):
            raise Invalid("type:" + name)
    quantity = payload["quantity"]
    if isinstance(quantity, bool) or not isinstance(quantity, int):
        raise Invalid("type:quantity")
    if not payload["event_id"]:
        raise Invalid("empty:event_id")
    if not _PRICE.match(payload["unit_price"]):
        raise Invalid("format:unit_price")
    if not _TIMESTAMP.match(payload["invoice_at"]):
        raise Invalid("format:invoice_at")
    try:
        datetime.strptime(payload["invoice_at"], "%Y-%m-%dT%H:%M:%S")
        price = Decimal(payload["unit_price"])
    except (ValueError, InvalidOperation) as error:
        raise Invalid("value") from error
    return Event(
        event_id=payload["event_id"],
        invoice_id=payload["invoice_id"],
        stock_code=payload["stock_code"],
        description=payload["description"],
        quantity=quantity,
        invoice_at=payload["invoice_at"],
        unit_price=price,
        customer_id=payload["customer_id"],
        country=payload["country"],
    )


@dataclass(frozen=True)
class PredictionRequest:
    request_id: str
    client_id: str
    as_of: date

    def same_content(self, row: dict) -> bool:
        return self.client_id == row["client_id"] and self.as_of == row["as_of"]


def parse_request(payload: Any) -> PredictionRequest:
    if not isinstance(payload, dict):
        raise Invalid("not_object")
    if set(payload) != REQUEST_FIELDS:
        raise Invalid("fields")
    for name in REQUEST_FIELDS:
        if not isinstance(payload[name], str):
            raise Invalid("type:" + name)
    if not payload["request_id"]:
        raise Invalid("empty:request_id")
    return PredictionRequest(payload["request_id"], payload["client_id"], parse_date(payload["as_of"]))


def classify(invoice_id: str, quantity: int, unit_price: Decimal) -> str:
    """purchase | cancel | other (нулевые строки и прочее в агрегаты не входят)."""
    is_cancel_invoice = invoice_id[:1].lower() == "c"
    if not is_cancel_invoice and quantity > 0 and unit_price > 0:
        return "purchase"
    if is_cancel_invoice and quantity != 0 and unit_price != 0:
        return "cancel"
    return "other"


@dataclass(frozen=True)
class Row:
    invoice_id: str
    stock_code: str
    quantity: int
    unit_price: Decimal
    day: date
    kind: str


def compute_features(rows: Iterable[Row], as_of: date) -> dict[str, Any]:
    """Восемь признаков по строкам клиента со днём < as_of (Decimal, half-even)."""
    start90 = as_of - timedelta(days=HISTORY_DAYS)
    start30 = as_of - timedelta(days=SHORT_DAYS)
    orders90: set[str] = set()
    orders30: set[str] = set()
    cancels90: set[str] = set()
    stocks90: set[str] = set()
    total90 = Decimal(0)
    total30 = Decimal(0)
    last_purchase: date | None = None
    for row in rows:
        if row.day >= as_of:
            continue
        if row.kind == "purchase":
            if last_purchase is None or row.day > last_purchase:
                last_purchase = row.day
            if row.day >= start90:
                amount = Decimal(row.quantity) * row.unit_price
                orders90.add(row.invoice_id)
                stocks90.add(row.stock_code)
                total90 += amount
                if row.day >= start30:
                    orders30.add(row.invoice_id)
                    total30 += amount
        elif row.kind == "cancel" and row.day >= start90:
            cancels90.add(row.invoice_id)
    count90 = len(orders90)
    average = (total90 / count90).quantize(TWO, rounding=ROUND_HALF_EVEN) if count90 else Decimal("0.00")
    denominator = count90 + len(cancels90)
    return_rate = (
        (Decimal(len(cancels90)) / Decimal(denominator)).quantize(SIX, rounding=ROUND_HALF_EVEN)
        if denominator
        else Decimal("0").quantize(SIX)
    )
    return {
        "order_count_90d": count90,
        "total_amount_90d": str(total90.quantize(SIX, rounding=ROUND_HALF_EVEN)),
        "average_order_amount_90d": str(average),
        "days_since_last_order": (as_of - last_purchase).days if last_purchase else -1,
        "distinct_stock_codes_90d": len(stocks90),
        "return_rate_90d": str(return_rate),
        "order_count_30d": len(orders30),
        "total_amount_30d": str(total30.quantize(SIX, rounding=ROUND_HALF_EVEN)),
    }


def has_window_purchase(rows: Iterable[Row], as_of: date) -> bool:
    start90 = as_of - timedelta(days=HISTORY_DAYS)
    return any(r.kind == "purchase" and start90 <= r.day < as_of for r in rows)


def order_count_90d(rows: Iterable[Row], as_of: date) -> int:
    start90 = as_of - timedelta(days=HISTORY_DAYS)
    return len({r.invoice_id for r in rows if r.kind == "purchase" and start90 <= r.day < as_of})


def bin_index(order_count: int) -> int:
    if order_count <= 0:
        return 0
    if order_count == 1:
        return 1
    if order_count <= 3:
        return 2
    if order_count <= 7:
        return 3
    return 4


def probability_bin(p: float) -> int:
    for index, upper in enumerate((0.2, 0.4, 0.6, 0.8)):
        if p < upper:
            return index
    return 4


def entry_key(entry_id: str) -> tuple[int, int]:
    ms, _, seq = entry_id.partition("-")
    return int(ms), int(seq or 0)
