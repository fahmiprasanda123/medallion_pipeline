"""
Shared pytest fixtures for PySpark tests.

Provides a single SparkSession shared across all tests in the session,
and a temporary output directory for each test function.
"""

import os
import shutil
import sys
import tempfile

import pytest
from pyspark.sql import SparkSession

# Ensure Spark workers use the same Python as the driver (venv Python).
# Without this, the worker may pick up a different system Python version.
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable


@pytest.fixture(scope="session")
def spark():
    """
    Create a local SparkSession for testing.

    Session-scoped to avoid the overhead of creating a new SparkSession
    for each test. Dynamic partition overwrite is enabled to match
    production pipeline configuration.
    """
    session = (
        SparkSession.builder
        .master("local[1]")
        .appName("test-pipeline")
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.fixture
def tmp_output(tmp_path):
    """Provide a temporary output directory for each test."""
    output_dir = str(tmp_path / "output")
    os.makedirs(output_dir, exist_ok=True)
    yield output_dir


@pytest.fixture
def sample_events_path(tmp_path, spark):
    """
    Create sample JSONL event files for testing.

    Includes various data quality issues:
      - null user_id, invalid timestamp
      - null event_ts
      - lowercase event_type
      - string value
      - null value
      - duplicate event_id
      - empty user_id
      - null event_type
      - invalid date (month 13)
    """
    events_dir = str(tmp_path / "raw_events")
    os.makedirs(events_dir, exist_ok=True)

    day1 = [
        '{"event_id":"e1","user_id":"u1","event_type":"CLICK","event_ts":"2025-01-01T10:00:00Z","value":3}',
        '{"event_id":"e2","user_id":"u2","event_type":"VIEW","event_ts":"2025-01-01T10:05:00Z","value":null}',
        '{"event_id":"e3","user_id":"u1","event_type":"PURCHASE","event_ts":"2025-01-01T10:10:00Z","value":25}',
        '{"event_id":"e4","user_id":null,"event_type":"CLICK","event_ts":"invalid_ts","value":1}',
        '{"event_id":"e5","user_id":"u3","event_type":"CLICK","event_ts":"2025-01-01T11:00:00Z","value":1}',
        '{"event_id":"e6","user_id":"u1","event_type":"click","event_ts":"2025-01-01T11:05:00Z","value":2}',
        '{"event_id":"e7","user_id":"u2","event_type":"VIEW","event_ts":null,"value":4}',
        '{"event_id":"e8","user_id":"u2","event_type":"PURCHASE","event_ts":"2025-01-01T11:30:00Z","value":"30"}',
        '{"event_id":"e9","user_id":"u1","event_type":"VIEW","event_ts":"2025-01-01T12:00:00Z","value":null}',
    ]

    day2 = [
        '{"event_id":"e10","user_id":"u1","event_type":"CLICK","event_ts":"2025-01-02T09:00:00Z","value":1}',
        '{"event_id":"e11","user_id":"u2","event_type":"VIEW","event_ts":"2025-01-02T09:10:00Z","value":2}',
        '{"event_id":"e12","user_id":"u1","event_type":"PURCHASE","event_ts":"2025-01-02T09:30:00Z","value":20}',
        '{"event_id":"e3","user_id":"u1","event_type":"PURCHASE","event_ts":"2025-01-01T10:10:00Z","value":25}',
        '{"event_id":"e13","user_id":"u2","event_type":"VIEW","event_ts":"2024-12-31T23:50:00Z","value":1}',
        '{"event_id":"e14","user_id":"","event_type":"CLICK","event_ts":"2025-01-02T10:00:00Z","value":1}',
        '{"event_id":"e15","user_id":"u1","event_type":null,"event_ts":"2025-01-02T10:05:00Z","value":3}',
        '{"event_id":"e16","user_id":"u1","event_type":"PURCHASE","event_ts":"2025-13-01T00:00:00Z","value":5}',
    ]

    with open(os.path.join(events_dir, "day_2025-01-01.jsonl"), "w") as f:
        f.write("\n".join(day1) + "\n")

    with open(os.path.join(events_dir, "day_2025-01-02.jsonl"), "w") as f:
        f.write("\n".join(day2) + "\n")

    return events_dir


@pytest.fixture
def sample_users_path(tmp_path):
    """Create a sample users CSV for testing."""
    users_path = str(tmp_path / "users.csv")
    with open(users_path, "w") as f:
        f.write("user_id,country,signup_date\n")
        f.write("u1,ID,2024-12-01\n")
        f.write("u2,US,2024-12-15\n")
        f.write("u3,SG,invalid_date\n")
        f.write("u4,,2024-11-01\n")
    return users_path
