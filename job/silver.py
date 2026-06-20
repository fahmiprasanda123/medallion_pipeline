"""
Silver Layer — Enrichment with user reference data.

This module reads clean bronze events, joins them with user reference data,
handles missing dimension records gracefully, and adds derived fields:

  - event_date:       DATE extracted from event_ts
  - is_purchase:      boolean, true when event_type == 'PURCHASE'
  - days_since_signup: integer days between event_date and user signup_date
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from job.schemas import USER_SCHEMA


def read_users(spark: SparkSession, users_path: str) -> DataFrame:
    """
    Read user reference data from CSV with explicit schema.

    Handles data quality issues in the reference data:
      - Parse signup_date; invalid dates become null
      - Fill empty country with 'UNKNOWN'
    """
    users_df = (
        spark.read
        .schema(USER_SCHEMA)
        .option("header", True)
        .csv(users_path)
    )

    # Parse signup_date — invalid values become null (use try_to_date for ANSI mode)
    users_df = users_df.withColumn(
        "signup_date",
        F.try_to_timestamp(F.col("signup_date"), F.lit("yyyy-MM-dd")).cast("date")
    )

    # Fill empty/null country with 'UNKNOWN'
    users_df = users_df.withColumn(
        "country",
        F.when(
            F.col("country").isNull() | (F.trim(F.col("country")) == ""),
            F.lit("UNKNOWN")
        ).otherwise(F.col("country"))
    )

    return users_df


def enrich_events(events_df: DataFrame, users_df: DataFrame) -> DataFrame:
    """
    Left join events with users and add derived fields.

    Left join preserves all events even when user reference is missing.
    Missing users get country='UNKNOWN' and signup_date=null.
    """
    # Left join — keeps all events
    enriched = events_df.join(
        users_df,
        on="user_id",
        how="left",
    )

    # Handle missing user records
    enriched = enriched.withColumn(
        "country",
        F.coalesce(F.col("country"), F.lit("UNKNOWN"))
    )

    # Derived field: event_date (already exists from bronze, but ensure it's here)
    enriched = enriched.withColumn(
        "event_date",
        F.to_date(F.col("event_ts"))
    )

    # Derived field: is_purchase
    enriched = enriched.withColumn(
        "is_purchase",
        F.col("event_type") == F.lit("PURCHASE")
    )

    # Derived field: days_since_signup
    # null if signup_date is null (unknown signup date)
    enriched = enriched.withColumn(
        "days_since_signup",
        F.when(
            F.col("signup_date").isNotNull(),
            F.datediff(F.col("event_date"), F.col("signup_date"))
        ).otherwise(F.lit(None).cast("int"))
    )

    # Select final columns in clean order
    enriched = enriched.select(
        "event_id",
        "user_id",
        "event_type",
        "event_ts",
        "value",
        "country",
        "signup_date",
        "event_date",
        "is_purchase",
        "days_since_signup",
    )

    return enriched


def write_silver(enriched_df: DataFrame, output_path: str) -> None:
    """
    Write silver layer output as Parquet, partitioned by event_date.

    Uses dynamic partition overwrite for idempotent reprocessing.
    """
    (
        enriched_df
        .write
        .mode("overwrite")
        .partitionBy("event_date")
        .parquet(f"{output_path}/silver/enriched_events")
    )


def run_silver(
    spark: SparkSession,
    clean_events_df: DataFrame,
    users_path: str,
    output_path: str,
) -> DataFrame:
    """
    Execute the full silver layer pipeline.

    Args:
        spark: SparkSession
        clean_events_df: Clean events from bronze layer.
                         If None, reads from bronze output parquet.
        users_path: Path to users reference CSV.
        output_path: Base output path.

    Returns:
        Enriched DataFrame for downstream use.
    """
    users_df = read_users(spark, users_path)
    enriched_df = enrich_events(clean_events_df, users_df)
    write_silver(enriched_df, output_path)
    return enriched_df
