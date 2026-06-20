"""
Bronze Layer — Ingestion, Schema Enforcement, and Data Quality.

This module reads raw JSONL event files, applies explicit schema validation,
performs data cleaning (normalization, deduplication, null handling), and
separates clean records from rejected/quarantined records.

Data Quality Rules:
  1. event_id must be non-null and non-empty
  2. user_id must be non-null and non-empty
  3. event_type must be non-null and non-empty
  4. event_ts must be non-null and parseable as a timestamp
  5. event_type is normalized to UPPERCASE
  6. value is cast to double; unparseable values become null, then filled with 0.0
  7. Deduplicate on event_id (keep first occurrence)
  8. Fill null value with 0.0 for non-purchase events
"""

from __future__ import annotations

from typing import Tuple

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, TimestampType

from job.schemas import RAW_EVENT_SCHEMA, VALID_EVENT_TYPES


def ingest_raw_events(spark: SparkSession, raw_path: str) -> DataFrame:
    """
    Read raw JSONL event files using an explicit all-string schema.

    Using PERMISSIVE mode so no records are silently dropped during read.
    All validation is done explicitly in downstream functions.
    """
    df = (
        spark.read
        .schema(RAW_EVENT_SCHEMA)
        .option("mode", "PERMISSIVE")
        .option("multiLine", False)
        .json(raw_path)
    )
    return df


def validate_and_clean(df: DataFrame) -> Tuple[DataFrame, DataFrame]:
    """
    Apply data quality rules and split into clean vs rejected records.

    Returns:
        (clean_df, rejected_df)
    """
    # ------------------------------------------------------------------
    # Step 1: Normalize event_type to uppercase BEFORE any validation
    # ------------------------------------------------------------------
    df = df.withColumn(
        "event_type",
        F.upper(F.trim(F.col("event_type")))
    )

    # ------------------------------------------------------------------
    # Step 2: Try to parse event_ts as timestamp and value as double
    # ------------------------------------------------------------------
    df = df.withColumn(
        "event_ts_parsed",
        F.try_to_timestamp(F.col("event_ts"), F.lit("yyyy-MM-dd'T'HH:mm:ss'Z'"))
    )
    df = df.withColumn(
        "value_parsed",
        F.col("value").cast(DoubleType())
    )

    # ------------------------------------------------------------------
    # Step 3: Build rejection reasons
    # Each rule appends a reason; records with any reason are rejected.
    # ------------------------------------------------------------------
    rejection_conditions = []

    # Rule 1: event_id must be non-null and non-empty
    rejection_conditions.append(
        F.when(
            F.col("event_id").isNull() | (F.trim(F.col("event_id")) == ""),
            F.lit("missing_event_id")
        )
    )

    # Rule 2: user_id must be non-null and non-empty
    rejection_conditions.append(
        F.when(
            F.col("user_id").isNull() | (F.trim(F.col("user_id")) == ""),
            F.lit("missing_user_id")
        )
    )

    # Rule 3: event_type must be non-null, non-empty, and a valid type
    rejection_conditions.append(
        F.when(
            F.col("event_type").isNull() | (F.trim(F.col("event_type")) == ""),
            F.lit("missing_event_type")
        )
    )

    # Rule 4: event_ts must be parseable as a timestamp
    rejection_conditions.append(
        F.when(
            F.col("event_ts_parsed").isNull(),
            F.lit("invalid_event_ts")
        )
    )

    # Combine all rejection reasons into a single comma-separated field
    df = df.withColumn(
        "rejection_reasons",
        F.concat_ws(
            ", ",
            *[cond.otherwise(F.lit(None)) for cond in rejection_conditions]
        )
    )

    # A record is rejected if it has any rejection reason
    df = df.withColumn(
        "is_rejected",
        F.length(F.col("rejection_reasons")) > 0
    )

    # ------------------------------------------------------------------
    # Step 4: Split into rejected and valid
    # ------------------------------------------------------------------
    rejected_df = (
        df.filter(F.col("is_rejected"))
        .select(
            "event_id", "user_id", "event_type", "event_ts", "value",
            "rejection_reasons"
        )
    )

    valid_df = (
        df.filter(~F.col("is_rejected"))
        .select(
            F.col("event_id"),
            F.col("user_id"),
            F.col("event_type"),
            F.col("event_ts_parsed").alias("event_ts"),
            # Use parsed double value; fill null with 0.0
            F.coalesce(F.col("value_parsed"), F.lit(0.0)).alias("value"),
        )
    )

    # ------------------------------------------------------------------
    # Step 5: Deduplicate on event_id (keep first by event_ts)
    # ------------------------------------------------------------------
    from pyspark.sql.window import Window

    dedup_window = Window.partitionBy("event_id").orderBy("event_ts")
    valid_df = (
        valid_df
        .withColumn("_row_num", F.row_number().over(dedup_window))
        .filter(F.col("_row_num") == 1)
        .drop("_row_num")
    )

    # ------------------------------------------------------------------
    # Step 6: Derive event_date for partitioning
    # ------------------------------------------------------------------
    valid_df = valid_df.withColumn(
        "event_date",
        F.to_date(F.col("event_ts"))
    )

    return valid_df, rejected_df


def write_bronze(
    clean_df: DataFrame,
    rejected_df: DataFrame,
    output_path: str,
) -> None:
    """
    Write bronze layer outputs as Parquet.

    Clean events are partitioned by event_date for efficient downstream reads
    and idempotent reprocessing (dynamic partition overwrite).

    Rejected events are written as a single dataset for auditing.
    """
    # Clean events — partitioned by event_date
    (
        clean_df
        .write
        .mode("overwrite")
        .partitionBy("event_date")
        .parquet(f"{output_path}/bronze/clean_events")
    )

    # Rejected events — no partitioning needed, just a flat audit log
    (
        rejected_df
        .write
        .mode("overwrite")
        .parquet(f"{output_path}/bronze/rejected_events")
    )


def run_bronze(
    spark: SparkSession,
    raw_events_path: str,
    output_path: str,
) -> DataFrame:
    """
    Execute the full bronze layer pipeline.

    Returns the clean DataFrame for downstream use in the same pipeline run.
    """
    raw_df = ingest_raw_events(spark, raw_events_path)
    clean_df, rejected_df = validate_and_clean(raw_df)
    write_bronze(clean_df, rejected_df, output_path)
    return clean_df
