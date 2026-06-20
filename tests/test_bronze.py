"""
Tests for the Bronze layer — ingestion, schema enforcement, and data quality.
"""

import pytest
from pyspark.sql import functions as F

from job.bronze import ingest_raw_events, validate_and_clean, run_bronze


class TestIngestion:
    """Test raw event ingestion."""

    def test_reads_all_records(self, spark, sample_events_path):
        """All records from both JSONL files should be read."""
        df = ingest_raw_events(spark, sample_events_path)
        # day1 has 9 records, day2 has 8 records = 17 total
        assert df.count() == 17

    def test_schema_has_expected_columns(self, spark, sample_events_path):
        """Raw schema should have the 5 expected string columns."""
        df = ingest_raw_events(spark, sample_events_path)
        expected = {"event_id", "user_id", "event_type", "event_ts", "value"}
        assert set(df.columns) == expected


class TestValidation:
    """Test data quality validation and cleaning rules."""

    def test_rejects_null_user_id(self, spark, sample_events_path):
        """Records with null user_id should be rejected."""
        raw = ingest_raw_events(spark, sample_events_path)
        _, rejected = validate_and_clean(raw)

        rejected_ids = {
            row.event_id
            for row in rejected.select("event_id").collect()
            if row.event_id is not None
        }
        # e4 has null user_id
        assert "e4" in rejected_ids

    def test_rejects_empty_user_id(self, spark, sample_events_path):
        """Records with empty string user_id should be rejected."""
        raw = ingest_raw_events(spark, sample_events_path)
        _, rejected = validate_and_clean(raw)

        rejected_ids = {
            row.event_id
            for row in rejected.select("event_id").collect()
        }
        # e14 has empty user_id
        assert "e14" in rejected_ids

    def test_rejects_invalid_timestamp(self, spark, sample_events_path):
        """Records with unparseable timestamps should be rejected."""
        raw = ingest_raw_events(spark, sample_events_path)
        _, rejected = validate_and_clean(raw)

        rejected_ids = {
            row.event_id
            for row in rejected.select("event_id").collect()
            if row.event_id is not None
        }
        # e4 has "invalid_ts", e16 has month 13
        assert "e4" in rejected_ids
        assert "e16" in rejected_ids

    def test_rejects_null_timestamp(self, spark, sample_events_path):
        """Records with null event_ts should be rejected."""
        raw = ingest_raw_events(spark, sample_events_path)
        _, rejected = validate_and_clean(raw)

        rejected_ids = {
            row.event_id
            for row in rejected.select("event_id").collect()
        }
        # e7 has null event_ts
        assert "e7" in rejected_ids

    def test_rejects_null_event_type(self, spark, sample_events_path):
        """Records with null event_type should be rejected."""
        raw = ingest_raw_events(spark, sample_events_path)
        _, rejected = validate_and_clean(raw)

        rejected_ids = {
            row.event_id
            for row in rejected.select("event_id").collect()
        }
        # e15 has null event_type
        assert "e15" in rejected_ids

    def test_rejected_records_have_reasons(self, spark, sample_events_path):
        """All rejected records should have non-empty rejection_reasons."""
        raw = ingest_raw_events(spark, sample_events_path)
        _, rejected = validate_and_clean(raw)

        reasons = [
            row.rejection_reasons
            for row in rejected.select("rejection_reasons").collect()
        ]
        assert all(r and len(r) > 0 for r in reasons)

    def test_normalizes_event_type_to_uppercase(self, spark, sample_events_path):
        """Lowercase event_type like 'click' should be normalized to 'CLICK'."""
        raw = ingest_raw_events(spark, sample_events_path)
        clean, _ = validate_and_clean(raw)

        # e6 had event_type "click" — should now be "CLICK"
        e6 = clean.filter(F.col("event_id") == "e6").collect()
        assert len(e6) == 1
        assert e6[0].event_type == "CLICK"

    def test_casts_string_value_to_double(self, spark, sample_events_path):
        """String value like '30' should be cast to 30.0."""
        raw = ingest_raw_events(spark, sample_events_path)
        clean, _ = validate_and_clean(raw)

        # e8 had value "30" as string
        e8 = clean.filter(F.col("event_id") == "e8").collect()
        assert len(e8) == 1
        assert e8[0].value == 30.0

    def test_fills_null_value_with_zero(self, spark, sample_events_path):
        """Null value fields should be filled with 0.0."""
        raw = ingest_raw_events(spark, sample_events_path)
        clean, _ = validate_and_clean(raw)

        # e2 and e9 had null values
        e2 = clean.filter(F.col("event_id") == "e2").collect()
        assert len(e2) == 1
        assert e2[0].value == 0.0

    def test_deduplicates_on_event_id(self, spark, sample_events_path):
        """Duplicate event_id (e3 in both files) should result in one record."""
        raw = ingest_raw_events(spark, sample_events_path)
        clean, _ = validate_and_clean(raw)

        e3_count = clean.filter(F.col("event_id") == "e3").count()
        assert e3_count == 1

    def test_clean_events_count(self, spark, sample_events_path):
        """
        Expected clean events after validation:
          Total: 17
          Rejected: e4 (null user + invalid ts), e7 (null ts),
                    e14 (empty user), e15 (null event_type),
                    e16 (invalid ts month 13) = 5 rejected
          Remaining valid: 12, but e3 is duplicated → 11 unique clean events
        """
        raw = ingest_raw_events(spark, sample_events_path)
        clean, rejected = validate_and_clean(raw)

        assert clean.count() == 11
        assert rejected.count() == 5


class TestBronzeEndToEnd:
    """Test the full bronze pipeline writes correct outputs."""

    def test_writes_clean_events_parquet(self, spark, sample_events_path, tmp_output):
        """Bronze should write clean events as partitioned parquet."""
        run_bronze(spark, sample_events_path, tmp_output)

        clean_df = spark.read.parquet(f"{tmp_output}/bronze/clean_events")
        assert clean_df.count() == 11

    def test_writes_rejected_events_parquet(self, spark, sample_events_path, tmp_output):
        """Bronze should write rejected events as parquet."""
        run_bronze(spark, sample_events_path, tmp_output)

        rejected_df = spark.read.parquet(f"{tmp_output}/bronze/rejected_events")
        assert rejected_df.count() == 5

    def test_idempotent_rerun(self, spark, sample_events_path, tmp_output):
        """Running bronze twice should produce the same results."""
        run_bronze(spark, sample_events_path, tmp_output)
        run_bronze(spark, sample_events_path, tmp_output)

        clean_df = spark.read.parquet(f"{tmp_output}/bronze/clean_events")
        assert clean_df.count() == 11
