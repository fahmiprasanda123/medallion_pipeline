# Data Engineer – PySpark Medallion Pipeline

A batch data pipeline built with PySpark that follows the **Medallion Architecture** (Bronze → Silver → Gold) to ingest, clean, enrich, and aggregate user event data.

## Pipeline Design

```
raw JSONL files ──► Bronze (Ingest + Clean) ──► Silver (Enrich) ──► Gold (Aggregate)
                         │                          │                     │
                    Rejected events            Enriched events     Daily metrics
                    (quarantine)               + derived fields    by country
```

### Bronze Layer — Ingestion & Data Quality
- Reads raw JSONL event files using an **explicit all-string schema** (`PERMISSIVE` mode) so no records are silently dropped
- Applies validation rules and separates **clean events** from **rejected/quarantined events**
- Each rejected record includes a `rejection_reasons` field for auditability

### Silver Layer — Enrichment
- **Left joins** clean events with user reference data (CSV) — preserves events even when user is not found
- Handles reference data quality issues (invalid dates, empty countries)
- Adds derived fields: `event_date`, `is_purchase`, `days_since_signup`

### Gold Layer — Aggregation
- Produces **daily, country-level metrics**:
  - `total_events` — count of events
  - `total_value` — sum of event values
  - `total_purchases` — count of purchase events
  - `unique_users` — count of distinct users

## Data Quality Rules

| Rule | Description | Action |
|------|-------------|--------|
| Missing `event_id` | Null or empty | **Reject** |
| Missing `user_id` | Null or empty | **Reject** |
| Missing `event_type` | Null or empty | **Reject** |
| Invalid `event_ts` | Null or unparseable timestamp | **Reject** |
| Invalid `event_ts` date | e.g., month 13 | **Reject** |
| Lowercase `event_type` | e.g., `click` | **Normalize** to `CLICK` |
| String `value` | e.g., `"30"` | **Cast** to double |
| Null `value` | Missing numeric value | **Fill** with `0.0` |
| Duplicate `event_id` | Same event appearing multiple times | **Deduplicate** (keep first by timestamp) |
| Missing user reference | `user_id` not in users CSV | **Fill** country with `UNKNOWN` |
| Invalid `signup_date` | e.g., `invalid_date` | **Set** to null, `days_since_signup` becomes null |
| Empty `country` | Empty string in users CSV | **Fill** with `UNKNOWN` |

## Incremental / Late Data Strategy

**Approach: Dynamic Partition Overwrite**

- Spark is configured with `spark.sql.sources.partitionOverwriteMode = dynamic`
- All outputs are partitioned by `event_date` and written with `mode("overwrite")`
- This means: only the partitions touched by the current run are overwritten; untouched partitions remain intact

**Why this approach:**
1. **Idempotent**: Re-running with the same input produces identical output — no duplicates
2. **Late data**: A late-arriving event (e.g., an event from Dec 31 arriving in the Jan 2 file) is correctly placed in its date partition, and the aggregate for that date is recalculated
3. **Simple**: No Delta Lake or merge/upsert complexity — works with plain Parquet and local Spark
4. **Tradeoff**: The entire partition is rewritten on each run. With daily partitions this is acceptable for batch workloads

## Output Structure

```
output/
├── bronze/
│   ├── clean_events/          # Partitioned by event_date
│   │   ├── event_date=2024-12-31/
│   │   ├── event_date=2025-01-01/
│   │   └── event_date=2025-01-02/
│   └── rejected_events/       # Flat (audit log)
├── silver/
│   └── enriched_events/       # Partitioned by event_date
│       ├── event_date=2024-12-31/
│       ├── event_date=2025-01-01/
│       └── event_date=2025-01-02/
└── gold/
    └── daily_country_metrics/ # Partitioned by event_date
        ├── event_date=2024-12-31/
        ├── event_date=2025-01-01/
        └── event_date=2025-01-02/
```

All outputs are written in **Parquet** format.

## How to Run

### Prerequisites
- Python 3.13+
- [uv](https://docs.astral.sh/uv/) (Python package manager)
- Java 17 or 21 (required by PySpark 4.x — Java 22+ is **not** supported)

### Setup

Install `uv` if you don't have it:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

Install dependencies:
```bash
cd distribute
uv sync --all-groups
```

### Set JAVA_HOME (if needed)

If your default Java is not 17 or 21, set `JAVA_HOME` before running:
```bash
# macOS example (adjust path to your JDK 17 installation)
export JAVA_HOME=/Library/Java/JavaVirtualMachines/jdk-17.0.2.jdk/Contents/Home
```

### Unset SPARK_HOME (if needed)

If you have a system-level Spark installation (e.g., via Homebrew), **unset `SPARK_HOME`** so PySpark uses the version installed in the virtualenv:
```bash
unset SPARK_HOME
```

### Run the Pipeline
```bash
cd distribute
uv run python -m job.pipeline --config config/pipeline.yaml
```

### Run Tests
```bash
cd distribute
uv run pytest tests/ -v
```

### Run a Specific Test
```bash
cd distribute
uv run pytest tests/test_bronze.py -v
uv run pytest tests/test_silver.py -v
uv run pytest tests/test_gold.py -v
```

## Project Structure

```
distribute/
├── config/
│   └── pipeline.yaml          # Pipeline configuration (paths, quality rules)
├── data/
│   ├── raw/events/            # Raw JSONL input files
│   └── reference/users.csv    # User reference data
├── job/
│   ├── __init__.py
│   ├── pipeline.py            # Main orchestrator (entry point)
│   ├── schemas.py             # Explicit PySpark schemas
│   ├── bronze.py              # Bronze layer (ingestion + cleaning)
│   ├── silver.py              # Silver layer (enrichment)
│   └── gold.py                # Gold layer (aggregation)
├── tests/
│   ├── __init__.py
│   ├── conftest.py            # Shared test fixtures (SparkSession, sample data)
│   ├── test_bronze.py         # Bronze layer tests
│   ├── test_silver.py         # Silver layer tests
│   └── test_gold.py           # Gold layer tests
├── output/                    # Generated pipeline output (gitignored)
├── pyproject.toml             # Project dependencies
├── .python-version            # Python version
└── README.md                  # This file
```

## Assumptions & Design Decisions

1. **All-string ingestion schema**: Raw data is read with all fields as strings to avoid silent data loss during schema enforcement. Validation and casting is done explicitly in code.
2. **Deduplication by `event_id`**: When the same `event_id` appears multiple times (e.g., e3 in both day files), we keep the first occurrence ordered by `event_ts`.
3. **Value fill with 0.0**: Null values for the `value` field are filled with 0.0 (reasonable default for VIEW/CLICK events). For PURCHASE events, if value were null it would also be filled — this is a conservative choice.
4. **Left join for enrichment**: Events are always preserved even if the user doesn't exist in the reference table. Missing users get `country='UNKNOWN'`.
5. **No Delta Lake**: The exercise uses plain Parquet with dynamic partition overwrite for simplicity. In production, Delta Lake / Iceberg would provide merge/upsert, schema evolution, and time travel.
