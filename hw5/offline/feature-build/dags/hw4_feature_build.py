"""DAG офлайн-сборки признаков HW4: Spark читает историю из seaweedfs и пишет Parquet.

Вход кладёт одноразовый сервис feature-build (s3://hw4/input/...), он же запускает
этот DAG через REST API Airflow и ждёт успешного завершения.
"""

from __future__ import annotations

import os
import subprocess
from datetime import datetime

from airflow.decorators import dag, task
from airflow.operators.python import get_current_context

BUCKET = os.environ.get("HW4_BUCKET", "hw4")
INPUT_KEY = "input/history.csv.gz"
OUTPUT_KEY = "offline/features/features.parquet"
SPARK_JOB = os.environ.get("HW4_SPARK_JOB", "/opt/airflow/spark_jobs/hw4_features.py")


def s3_client():
    import boto3

    return boto3.client(
        "s3",
        endpoint_url=os.environ.get("S3_ENDPOINT", "http://seaweedfs:8333"),
        aws_access_key_id=os.environ.get("S3_ACCESS_KEY", "hw5-local"),
        aws_secret_access_key=os.environ.get("S3_SECRET_KEY", "hw5-local-only"),
        region_name=os.environ.get("S3_REGION", "us-east-1"),
    )


@dag(
    dag_id="hw4_feature_build",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=False,
    tags=["hw4", "hw5"],
)
def hw4_feature_build():
    @task
    def check_input() -> list[str]:
        conf = get_current_context()["dag_run"].conf or {}
        snapshots = [s[:10] for s in conf.get("snapshots", [])]
        if not snapshots:
            raise ValueError("snapshots are empty in dag_run.conf")
        head = s3_client().head_object(Bucket=BUCKET, Key=INPUT_KEY)
        print(f"input s3://{BUCKET}/{INPUT_KEY}: {head['ContentLength']} bytes; snapshots={snapshots}")
        return snapshots

    @task
    def build_features(snapshots: list[str]) -> str:
        client = s3_client()
        pages = client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=OUTPUT_KEY + "/")
        for page in pages:
            objects = [{"Key": item["Key"]} for item in page.get("Contents", [])]
            if objects:
                client.delete_objects(Bucket=BUCKET, Delete={"Objects": objects})
        subprocess.run(
            [
                "python",
                SPARK_JOB,
                "--input", f"s3a://{BUCKET}/{INPUT_KEY}",
                "--output", f"s3a://{BUCKET}/{OUTPUT_KEY}",
                "--snapshots", ",".join(snapshots),
            ],
            check=True,
        )
        return f"s3://{BUCKET}/{OUTPUT_KEY}"

    @task
    def verify_output(uri: str) -> int:
        client = s3_client()
        listing = client.list_objects_v2(Bucket=BUCKET, Prefix=OUTPUT_KEY + "/")
        parts = [o["Key"] for o in listing.get("Contents", []) if o["Key"].endswith(".parquet")]
        if not parts:
            raise RuntimeError(f"no parquet parts under {uri}")
        print(f"{uri}: {len(parts)} parquet part(s)")
        return len(parts)

    verify_output(build_features(check_input()))


hw4_feature_build()
