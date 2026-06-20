"""
Tests for the Silver layer — enrichment with user reference data.
"""

import pytest
from pyspark.sql import functions as F

from job.bronze import ingest_raw_events, validate_and_clean
from job.silver import read_users, enrich_events, run_silver


@pytest.fixture
def clean_events(spark, sample_events_path):
    """Get clean events from bronze for silver tests."""
    raw = ingest_raw_events(spark, sample_events_path)
    clean, _ = validate_and_clean(raw)
    return clean


class TestUserReference:
    """Test user reference data loading."""

    def test_reads_all_users(self, spark, sample_users_path):
        """Should read all 4 users from CSV."""
        users = read_users(spark, sample_users_path)
        assert users.count() == 4

    def test_parses_valid_signup_date(self, spark, sample_users_path):
        """Valid signup_date should be parsed correctly."""
        users = read_users(spark, sample_users_path)
        u1 = users.filter(F.col("user_id") == "u1").collect()[0]
        assert u1.signup_date is not None
        assert str(u1.signup_date) == "2024-12-01"

    def test_invalid_signup_date_becomes_null(self, spark, sample_users_path):
        """Invalid signup_date like 'invalid_date' should become null."""
        users = read_users(spark, sample_users_path)
        u3 = users.filter(F.col("user_id") == "u3").collect()[0]
        assert u3.signup_date is None

    def test_empty_country_becomes_unknown(self, spark, sample_users_path):
        """Empty country should be filled with 'UNKNOWN'."""
        users = read_users(spark, sample_users_path)
        u4 = users.filter(F.col("user_id") == "u4").collect()[0]
        assert u4.country == "UNKNOWN"


class TestEnrichment:
    """Test event enrichment logic."""

    def test_left_join_preserves_all_events(self, spark, clean_events, sample_users_path):
        """All clean events should be preserved even if user not found."""
        users = read_users(spark, sample_users_path)
        enriched = enrich_events(clean_events, users)
        assert enriched.count() == clean_events.count()

    def test_event_date_derived(self, spark, clean_events, sample_users_path):
        """event_date should be the date portion of event_ts."""
        users = read_users(spark, sample_users_path)
        enriched = enrich_events(clean_events, users)

        e1 = enriched.filter(F.col("event_id") == "e1").collect()[0]
        assert str(e1.event_date) == "2025-01-01"

    def test_is_purchase_flag(self, spark, clean_events, sample_users_path):
        """is_purchase should be true for PURCHASE events, false otherwise."""
        users = read_users(spark, sample_users_path)
        enriched = enrich_events(clean_events, users)

        # e3 is a PURCHASE event
        e3 = enriched.filter(F.col("event_id") == "e3").collect()[0]
        assert e3.is_purchase is True

        # e1 is a CLICK event
        e1 = enriched.filter(F.col("event_id") == "e1").collect()[0]
        assert e1.is_purchase is False

    def test_days_since_signup_calculated(self, spark, clean_events, sample_users_path):
        """days_since_signup should be datediff(event_date, signup_date)."""
        users = read_users(spark, sample_users_path)
        enriched = enrich_events(clean_events, users)

        # u1 signed up 2024-12-01, e1 event on 2025-01-01 → 31 days
        e1 = enriched.filter(F.col("event_id") == "e1").collect()[0]
        assert e1.days_since_signup == 31

    def test_days_since_signup_null_for_invalid_signup(self, spark, clean_events, sample_users_path):
        """days_since_signup should be null when signup_date is unparseable."""
        users = read_users(spark, sample_users_path)
        enriched = enrich_events(clean_events, users)

        # u3 has invalid signup_date → days_since_signup should be null
        e5 = enriched.filter(F.col("event_id") == "e5").collect()[0]
        assert e5.days_since_signup is None

    def test_missing_user_gets_unknown_country(self, spark, sample_users_path):
        """Events for users not in reference should get country='UNKNOWN'."""
        from pyspark.sql import Row
        from pyspark.sql.types import (
            StructType, StructField, StringType, TimestampType, DoubleType, DateType
        )
        from datetime import datetime, date

        # Create an event with a user_id not in users reference
        schema = StructType([
            StructField("event_id", StringType()),
            StructField("user_id", StringType()),
            StructField("event_type", StringType()),
            StructField("event_ts", TimestampType()),
            StructField("value", DoubleType()),
            StructField("event_date", DateType()),
        ])
        events = spark.createDataFrame([
            Row(
                event_id="x1",
                user_id="unknown_user",
                event_type="CLICK",
                event_ts=datetime(2025, 1, 1, 10, 0, 0),
                value=1.0,
                event_date=date(2025, 1, 1),
            )
        ], schema)

        users = read_users(spark, sample_users_path)
        enriched = enrich_events(events, users)

        row = enriched.collect()[0]
        assert row.country == "UNKNOWN"

    def test_enriched_has_all_expected_columns(self, spark, clean_events, sample_users_path):
        """Enriched dataframe should have all expected columns."""
        users = read_users(spark, sample_users_path)
        enriched = enrich_events(clean_events, users)

        expected_cols = {
            "event_id", "user_id", "event_type", "event_ts", "value",
            "country", "signup_date", "event_date", "is_purchase",
            "days_since_signup",
        }
        assert set(enriched.columns) == expected_cols


class TestSilverEndToEnd:
    """Test the full silver pipeline."""

    def test_writes_enriched_events_parquet(
        self, spark, clean_events, sample_users_path, tmp_output
    ):
        """Silver should write enriched events as partitioned parquet."""
        run_silver(spark, clean_events, sample_users_path, tmp_output)

        enriched = spark.read.parquet(f"{tmp_output}/silver/enriched_events")
        assert enriched.count() == clean_events.count()
