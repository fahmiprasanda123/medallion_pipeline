"""
Explicit PySpark schemas for raw event data and user reference data.

We define two schemas for events:
  - RAW_EVENT_SCHEMA: Permissive schema (all StringType) for initial ingestion.
    This lets us read even malformed records without losing data.
  - TARGET_EVENT_SCHEMA: The strict target schema after casting/validation.

For users:
  - USER_SCHEMA: Schema for the reference CSV with user_id, country, signup_date.
"""

from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    DoubleType,
    TimestampType,
    DateType,
    BooleanType,
)

# ---------------------------------------------------------------------------
# Raw event schema — all fields as strings so we can capture everything
# and apply our own validation logic rather than losing records silently.
# ---------------------------------------------------------------------------
RAW_EVENT_SCHEMA = StructType([
    StructField("event_id", StringType(), nullable=True),
    StructField("user_id", StringType(), nullable=True),
    StructField("event_type", StringType(), nullable=True),
    StructField("event_ts", StringType(), nullable=True),
    StructField("value", StringType(), nullable=True),
])

# ---------------------------------------------------------------------------
# Target event schema — what clean bronze records look like after casting.
# ---------------------------------------------------------------------------
TARGET_EVENT_SCHEMA = StructType([
    StructField("event_id", StringType(), nullable=False),
    StructField("user_id", StringType(), nullable=False),
    StructField("event_type", StringType(), nullable=False),
    StructField("event_ts", TimestampType(), nullable=False),
    StructField("value", DoubleType(), nullable=True),
])

# ---------------------------------------------------------------------------
# User reference schema
# ---------------------------------------------------------------------------
USER_SCHEMA = StructType([
    StructField("user_id", StringType(), nullable=True),
    StructField("country", StringType(), nullable=True),
    StructField("signup_date", StringType(), nullable=True),
])

# ---------------------------------------------------------------------------
# Silver enriched event schema (for documentation purposes)
# ---------------------------------------------------------------------------
ENRICHED_EVENT_SCHEMA = StructType([
    StructField("event_id", StringType(), nullable=False),
    StructField("user_id", StringType(), nullable=False),
    StructField("event_type", StringType(), nullable=False),
    StructField("event_ts", TimestampType(), nullable=False),
    StructField("value", DoubleType(), nullable=True),
    StructField("country", StringType(), nullable=True),
    StructField("signup_date", DateType(), nullable=True),
    StructField("event_date", DateType(), nullable=False),
    StructField("is_purchase", BooleanType(), nullable=False),
    StructField("days_since_signup", DoubleType(), nullable=True),
])

# ---------------------------------------------------------------------------
# Gold daily country metrics schema (for documentation purposes)
# ---------------------------------------------------------------------------
GOLD_METRICS_SCHEMA = StructType([
    StructField("event_date", DateType(), nullable=False),
    StructField("country", StringType(), nullable=False),
    StructField("total_events", DoubleType(), nullable=False),
    StructField("total_value", DoubleType(), nullable=True),
    StructField("total_purchases", DoubleType(), nullable=False),
    StructField("unique_users", DoubleType(), nullable=False),
])

# Valid event types after normalization
VALID_EVENT_TYPES = {"CLICK", "VIEW", "PURCHASE"}
