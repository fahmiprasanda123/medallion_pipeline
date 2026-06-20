"""
Tests for the Gold layer — daily country-level aggregations.
"""

import pytest
from datetime import date, datetime

from pyspark.sql import Row, functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, TimestampType,
    DoubleType, DateType, BooleanType, IntegerType,
)

from job.gold import aggregate_daily_country_metrics, run_gold


@pytest.fixture
def sample_enriched_df(spark):
    """
    Create a sample enriched DataFrame matching the silver output schema.

    Scenario:
      - 2025-01-01, ID: 2 events (1 purchase), user u1
      - 2025-01-01, US: 1 event (1 purchase), user u2
      - 2025-01-02, ID: 1 event (0 purchases), user u1
      - 2025-01-02, US: 1 event (0 purchases), user u2
    """
    schema = StructType([
        StructField("event_id", StringType()),
        StructField("user_id", StringType()),
        StructField("event_type", StringType()),
        StructField("event_ts", TimestampType()),
        StructField("value", DoubleType()),
        StructField("country", StringType()),
        StructField("signup_date", DateType()),
        StructField("event_date", DateType()),
        StructField("is_purchase", BooleanType()),
        StructField("days_since_signup", IntegerType()),
    ])

    data = [
        Row("e1", "u1", "CLICK", datetime(2025, 1, 1, 10, 0), 3.0,
            "ID", date(2024, 12, 1), date(2025, 1, 1), False, 31),
        Row("e3", "u1", "PURCHASE", datetime(2025, 1, 1, 10, 10), 25.0,
            "ID", date(2024, 12, 1), date(2025, 1, 1), True, 31),
        Row("e8", "u2", "PURCHASE", datetime(2025, 1, 1, 11, 30), 30.0,
            "US", date(2024, 12, 15), date(2025, 1, 1), True, 17),
        Row("e10", "u1", "CLICK", datetime(2025, 1, 2, 9, 0), 1.0,
            "ID", date(2024, 12, 1), date(2025, 1, 2), False, 32),
        Row("e11", "u2", "VIEW", datetime(2025, 1, 2, 9, 10), 2.0,
            "US", date(2024, 12, 15), date(2025, 1, 2), False, 18),
    ]

    return spark.createDataFrame(data, schema)


class TestAggregation:
    """Test daily country-level aggregation logic."""

    def test_produces_correct_number_of_groups(self, sample_enriched_df):
        """Should produce 4 groups: 2 dates × 2 countries."""
        metrics = aggregate_daily_country_metrics(sample_enriched_df)
        assert metrics.count() == 4

    def test_total_events_count(self, sample_enriched_df):
        """total_events should be the count of events per group."""
        metrics = aggregate_daily_country_metrics(sample_enriched_df)

        # 2025-01-01, ID: 2 events (e1, e3)
        row = metrics.filter(
            (F.col("event_date") == "2025-01-01") & (F.col("country") == "ID")
        ).collect()[0]
        assert row.total_events == 2

    def test_total_value_sum(self, sample_enriched_df):
        """total_value should be the sum of value per group."""
        metrics = aggregate_daily_country_metrics(sample_enriched_df)

        # 2025-01-01, ID: value 3.0 + 25.0 = 28.0
        row = metrics.filter(
            (F.col("event_date") == "2025-01-01") & (F.col("country") == "ID")
        ).collect()[0]
        assert row.total_value == 28.0

    def test_total_purchases_count(self, sample_enriched_df):
        """total_purchases should count only PURCHASE events."""
        metrics = aggregate_daily_country_metrics(sample_enriched_df)

        # 2025-01-01, ID: 1 purchase (e3)
        row_id = metrics.filter(
            (F.col("event_date") == "2025-01-01") & (F.col("country") == "ID")
        ).collect()[0]
        assert row_id.total_purchases == 1

        # 2025-01-02, US: 0 purchases
        row_us = metrics.filter(
            (F.col("event_date") == "2025-01-02") & (F.col("country") == "US")
        ).collect()[0]
        assert row_us.total_purchases == 0

    def test_unique_users_count(self, sample_enriched_df):
        """unique_users should count distinct user_ids per group."""
        metrics = aggregate_daily_country_metrics(sample_enriched_df)

        # 2025-01-01, ID: 1 unique user (u1)
        row = metrics.filter(
            (F.col("event_date") == "2025-01-01") & (F.col("country") == "ID")
        ).collect()[0]
        assert row.unique_users == 1

    def test_has_expected_columns(self, sample_enriched_df):
        """Metrics should have the 6 required columns."""
        metrics = aggregate_daily_country_metrics(sample_enriched_df)
        expected = {
            "event_date", "country", "total_events",
            "total_value", "total_purchases", "unique_users",
        }
        assert set(metrics.columns) == expected


class TestGoldEndToEnd:
    """Test the full gold pipeline."""

    def test_writes_metrics_parquet(self, spark, sample_enriched_df, tmp_output):
        """Gold should write aggregated metrics as partitioned parquet."""
        run_gold(spark, sample_enriched_df, tmp_output)

        metrics = spark.read.parquet(f"{tmp_output}/gold/daily_country_metrics")
        assert metrics.count() == 4

    def test_idempotent_rerun(self, spark, sample_enriched_df, tmp_output):
        """Running gold twice should produce the same results."""
        run_gold(spark, sample_enriched_df, tmp_output)
        run_gold(spark, sample_enriched_df, tmp_output)

        metrics = spark.read.parquet(f"{tmp_output}/gold/daily_country_metrics")
        assert metrics.count() == 4
