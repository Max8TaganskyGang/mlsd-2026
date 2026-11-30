"""feature-loader: Parquet офлайн-признаков из seaweedfs → Redis (hw4:features:<client_id>:<as_of>).

Одноразовый: завершается с кодом 0 после загрузки; идемпотентен (перезапись ключей).
"""

from __future__ import annotations

import json
import os
import sys
import time
from decimal import Decimal

import pyarrow.dataset as ds
import pyarrow.fs as pafs
import redis

S3_ENDPOINT = os.environ.get("S3_ENDPOINT", "http://seaweedfs:8333")
BUCKET = os.environ.get("HW4_BUCKET", "hw4")
FEATURES_PATH = os.environ.get("HW4_FEATURES_PATH", "offline/features/features.parquet")
PREFIX = "hw4:features:"
CLIENTS = "hw4:clients"
INT_FEATURES = ("order_count_90d", "days_since_last_order", "distinct_stock_codes_90d", "order_count_30d")
MONEY = ("total_amount_90d", "total_amount_30d")


def filesystem() -> pafs.S3FileSystem:
    endpoint = S3_ENDPOINT.removeprefix("https://").removeprefix("http://")
    return pafs.S3FileSystem(
        access_key=os.environ.get("S3_ACCESS_KEY", "hw5-local"),
        secret_key=os.environ.get("S3_SECRET_KEY", "hw5-local-only"),
        region=os.environ.get("S3_REGION", "us-east-1"),
        endpoint_override=endpoint,
        scheme="https" if S3_ENDPOINT.startswith("https://") else "http",
    )


def value(row: dict) -> dict:
    result = {name: int(row[name]) for name in INT_FEATURES}
    for name in MONEY:
        result[name] = f"{Decimal(str(row[name])):.6f}"
    result["average_order_amount_90d"] = f"{Decimal(str(row['average_order_amount_90d'])):.2f}"
    result["return_rate_90d"] = f"{Decimal(str(row['return_rate_90d'])):.6f}"
    order = (
        "order_count_90d",
        "total_amount_90d",
        "average_order_amount_90d",
        "days_since_last_order",
        "distinct_stock_codes_90d",
        "return_rate_90d",
        "order_count_30d",
        "total_amount_30d",
    )
    return {name: result[name] for name in order}


def main() -> int:
    store = redis.Redis(
        host=os.environ.get("REDIS_HOST", "redis"), port=int(os.environ.get("REDIS_PORT", "6379")), decode_responses=True
    )
    deadline = time.monotonic() + 300
    while True:
        try:
            dataset = ds.dataset(f"{BUCKET}/{FEATURES_PATH}", filesystem=filesystem(), format="parquet")
            break
        except (OSError, FileNotFoundError) as error:
            if time.monotonic() > deadline:
                print(f"features parquet unavailable: {error}", file=sys.stderr)
                return 1
            print(f"waiting for parquet: {error}", flush=True)
            time.sleep(3)
    loaded = 0
    pipe = store.pipeline(transaction=False)
    for batch in dataset.to_batches():
        for row in batch.to_pylist():
            client_id = str(row["client_id"])
            as_of_ts = str(row["as_of"])  # YYYY-MM-DDTHH:MM:SS
            if len(as_of_ts) == 10:
                as_of_ts += "T00:00:00"
            features = value(row)
            # ключ с меткой времени снимка (как as_of в Parquet) и с датой (как в API)
            for as_of in (as_of_ts, as_of_ts[:10]):
                payload = {"client_id": client_id, "as_of": as_of, **features}
                pipe.set(f"{PREFIX}{client_id}:{as_of}", json.dumps(payload, separators=(",", ":")))
            pipe.sadd(CLIENTS, client_id)
            loaded += 1
            if len(pipe) >= 2000:
                pipe.execute()
    pipe.execute()
    print(f"loaded {loaded} feature keys into redis", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
