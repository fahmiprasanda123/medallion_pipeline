"""
Gold Layer — Daily, country-level aggregations.

Produces analytics-ready metrics from enriched silver events:

  | event_date | country | total_events | total_value | total_purchases | unique_users |
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


def aggregate_daily_country_metrics(enriched_df: DataFrame) -> DataFrame:
    """
    Aggregate enriched events into daily, country-level metrics.

    Metrics:
      - total_events:    COUNT(*) of events per day+country
      - total_value:     SUM(value) — total monetary value
      - total_purchases: Count of PURCHASE events
      - unique_users:    COUNT(DISTINCT user_id)
    """
    metrics = (
        enriched_df
        .groupBy("event_date", "country")
        .agg(
            F.count("*").alias("total_events"),
            F.sum("value").alias("total_value"),
            F.sum(
                F.when(F.col("is_purchase"), F.lit(1)).otherwise(F.lit(0))
            ).alias("total_purchases"),
            F.countDistinct("user_id").alias("unique_users"),
        )
        .orderBy("event_date", "country")
    )
    return metrics


def write_gold(metrics_df: DataFrame, output_path: str) -> None:
    """
    Write gold layer output as Parquet, partitioned by event_date.

    Uses dynamic partition overwrite for idempotent reprocessing.
    When late-arriving events update a previous date partition, only
    that partition is rewritten — all other partitions remain untouched.
    """
    (
        metrics_df
        .write
        .mode("overwrite")
        .partitionBy("event_date")
        .parquet(f"{output_path}/gold/daily_country_metrics")
    )


def run_gold(
    spark: SparkSession,
    enriched_df: DataFrame,
    output_path: str,
) -> DataFrame:
    """
    Execute the full gold layer pipeline.

    Args:
        spark: SparkSession
        enriched_df: Enriched events from silver layer.
        output_path: Base output path.

    Returns:
        Aggregated metrics DataFrame.
    """
    metrics_df = aggregate_daily_country_metrics(enriched_df)
    write_gold(metrics_df, output_path)
    return metrics_df
