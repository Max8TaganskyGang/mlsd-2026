"""Spark-задача офлайн-признаков HW4 (контракт hw4-serving-v1 §3.2).

Вход: history.csv.gz (схема HW3). Выход: Parquet с колонками client_id, as_of
(YYYY-MM-DD) и восемью признаками на каждую дату снимка. Денежные значения —
Decimal, округление half-even (среднее и доля отмен — точной Decimal-арифметикой).
"""

from __future__ import annotations

import argparse
import os
import socket
from decimal import ROUND_HALF_EVEN, Decimal

from pyspark.sql import SparkSession, functions as F, types as T

APP_NAME = "hw4_feature_build"
MONEY = T.DecimalType(20, 6)
AVERAGE = T.DecimalType(20, 2)
RATE = T.DecimalType(10, 6)
COLUMNS = (
    "invoice_id",
    "stock_code",
    "description",
    "quantity",
    "invoice_at",
    "unit_price",
    "customer_id",
    "country",
)
INPUT_SCHEMA = T.StructType([T.StructField(name, T.StringType(), True) for name in COLUMNS])


def build_session(master: str) -> SparkSession:
    builder = SparkSession.builder.appName(APP_NAME).master(master)
    if master.startswith("spark://"):
        driver_host = os.environ.get("SPARK_DRIVER_HOST") or socket.gethostbyname(socket.gethostname())
        builder = (
            builder.config("spark.driver.host", driver_host)
            .config("spark.driver.bindAddress", "0.0.0.0")
            .config("spark.executor.memory", os.environ.get("SPARK_EXECUTOR_MEMORY", "768m"))
            .config("spark.executor.cores", os.environ.get("SPARK_EXECUTOR_CORES", "1"))
            .config("spark.cores.max", os.environ.get("SPARK_CORES_MAX", "1"))
        )
    endpoint = os.environ.get("S3_ENDPOINT", "http://seaweedfs:8333")
    return (
        builder.config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "512m"))
        .config("spark.sql.shuffle.partitions", os.environ.get("SPARK_SHUFFLE_PARTITIONS", "4"))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.hadoop.fs.s3a.endpoint", endpoint)
        .config("spark.hadoop.fs.s3a.endpoint.region", os.environ.get("S3_REGION", "us-east-1"))
        .config("spark.hadoop.fs.s3a.access.key", os.environ.get("S3_ACCESS_KEY", "hw5-local"))
        .config("spark.hadoop.fs.s3a.secret.key", os.environ.get("S3_SECRET_KEY", "hw5-local-only"))
        .config("spark.hadoop.fs.s3a.path.style.access", "true")
        .config("spark.hadoop.fs.s3a.connection.ssl.enabled", str(endpoint.startswith("https")).lower())
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config(
            "spark.hadoop.fs.s3a.aws.credentials.provider",
            "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider",
        )
        .getOrCreate()
    )


def _average(total, count):
    if not count:
        return Decimal("0.00")
    return (Decimal(total) / Decimal(count)).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)


def _rate(cancels, orders):
    denominator = (orders or 0) + (cancels or 0)
    if not denominator:
        return Decimal("0.000000")
    return (Decimal(cancels) / Decimal(denominator)).quantize(Decimal("0.000001"), rounding=ROUND_HALF_EVEN)


def features(raw, snapshots: list[str]):
    rows = (
        raw.where(F.col("customer_id").isNotNull() & (F.col("customer_id") != ""))
        .select(
            F.col("invoice_id"),
            F.col("stock_code"),
            F.col("customer_id").alias("client_id"),
            F.col("quantity").cast(T.LongType()).alias("quantity"),
            F.col("unit_price").cast(T.DecimalType(20, 6)).alias("unit_price"),
            F.to_date(F.to_timestamp("invoice_at", "yyyy-MM-dd'T'HH:mm:ss")).alias("day"),
        )
        .withColumn("is_c", F.lower(F.substring("invoice_id", 1, 1)) == F.lit("c"))
        .withColumn(
            "purchase", ~F.col("is_c") & (F.col("quantity") > 0) & (F.col("unit_price") > 0)
        )
        .withColumn(
            "cancel", F.col("is_c") & (F.col("quantity") != 0) & (F.col("unit_price") != 0)
        )
        .where(F.col("purchase") | F.col("cancel"))
        .withColumn("amount", (F.col("quantity").cast(T.DecimalType(20, 0)) * F.col("unit_price")))
    )
    spark = raw.sparkSession
    # as_of в Parquet — метка снимка YYYY-MM-DDTHH:MM:SS (как в request.json)
    dates = spark.createDataFrame([(f"{s}T00:00:00", s) for s in snapshots], "as_of string, day string").select(
        "as_of", F.to_date("day").alias("as_of_date")
    )
    joined = rows.crossJoin(F.broadcast(dates)).where(F.col("day") < F.col("as_of_date"))
    in90 = F.col("day") >= F.date_sub(F.col("as_of_date"), 90)
    in30 = F.col("day") >= F.date_sub(F.col("as_of_date"), 30)
    purchase90 = F.col("purchase") & in90
    purchase30 = F.col("purchase") & in30
    zero = F.lit(0).cast(MONEY)
    agg = joined.groupBy("client_id", "as_of", "as_of_date").agg(
        F.countDistinct(F.when(purchase90, F.col("invoice_id"))).alias("order_count_90d"),
        F.coalesce(F.sum(F.when(purchase90, F.col("amount"))), zero).alias("total_90"),
        F.max(F.when(F.col("purchase"), F.col("day"))).alias("last_purchase"),
        F.countDistinct(F.when(purchase90, F.col("stock_code"))).alias("distinct_stock_codes_90d"),
        F.countDistinct(F.when(F.col("cancel") & in90, F.col("invoice_id"))).alias("cancels_90d"),
        F.countDistinct(F.when(purchase30, F.col("invoice_id"))).alias("order_count_30d"),
        F.coalesce(F.sum(F.when(purchase30, F.col("amount"))), zero).alias("total_30"),
    )
    average = F.udf(_average, AVERAGE)
    rate = F.udf(_rate, RATE)
    return agg.select(
        F.col("client_id").cast(T.StringType()),
        F.col("as_of"),
        F.col("order_count_90d").cast(T.LongType()),
        F.col("total_90").cast(MONEY).alias("total_amount_90d"),
        average(F.col("total_90"), F.col("order_count_90d")).alias("average_order_amount_90d"),
        F.when(F.col("last_purchase").isNull(), F.lit(-1))
        .otherwise(F.datediff(F.col("as_of_date"), F.col("last_purchase")))
        .cast(T.LongType())
        .alias("days_since_last_order"),
        F.col("distinct_stock_codes_90d").cast(T.LongType()),
        rate(F.col("cancels_90d"), F.col("order_count_90d")).alias("return_rate_90d"),
        F.col("order_count_30d").cast(T.LongType()),
        F.col("total_30").cast(MONEY).alias("total_amount_30d"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--snapshots", required=True, help="даты YYYY-MM-DD через запятую")
    parser.add_argument("--master", default=os.environ.get("SPARK_MASTER_URL", "spark://spark-master:7077"))
    args = parser.parse_args()
    snapshots = [s.strip()[:10] for s in args.snapshots.split(",") if s.strip()]
    spark = build_session(args.master)
    try:
        raw = (
            spark.read.option("header", "true")
            .option("multiLine", "true")
            .option("quote", '"')
            .option("escape", '"')
            .option("mode", "FAILFAST")
            .schema(INPUT_SCHEMA)
            .csv(args.input)
        )
        result = features(raw, snapshots).coalesce(1)
        result.write.mode("overwrite").parquet(args.output)
        print(f"feature rows written: {spark.read.parquet(args.output).count()}", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
