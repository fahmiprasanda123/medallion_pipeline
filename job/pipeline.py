"""
Main pipeline orchestrator.

Executes the Medallion Architecture pipeline in sequence:
  Bronze → Silver → Gold

Each layer reads from its predecessor's output. The pipeline is idempotent:
rerunning with the same input produces the same output (dynamic partition
overwrite ensures only touched partitions are replaced).

Usage:
    python job/pipeline.py --config config/pipeline.yaml
"""

import argparse
import os
import sys
import logging

# Ensure Spark workers use the same Python as the driver (venv Python).
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import yaml
from pyspark.sql import SparkSession

from job.bronze import run_bronze
from job.silver import run_silver
from job.gold import run_gold


# ----------------------------
# Logging
# ----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ----------------------------
# Config
# ----------------------------
def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ----------------------------
# Spark
# ----------------------------
def get_spark(app_name: str = "de-pipeline") -> SparkSession:
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        .getOrCreate()
    )


# ----------------------------
# Main
# ----------------------------
def main(config_path: str):
    config = load_config(config_path)
    spark = get_spark()

    # Resolve paths relative to the project root (current working directory)
    project_root = os.getcwd()
    raw_events_path = os.path.join(project_root, config["paths"]["raw_events"])
    users_path = os.path.join(project_root, config["paths"]["users"])
    output_path = os.path.join(project_root, config["paths"]["output"])

    logger.info("=" * 60)
    logger.info("Starting Medallion Pipeline")
    logger.info("=" * 60)
    logger.info(f"  Raw events : {raw_events_path}")
    logger.info(f"  Users ref  : {users_path}")
    logger.info(f"  Output     : {output_path}")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Bronze Layer — Ingestion & Data Quality
    # ------------------------------------------------------------------
    logger.info("[BRONZE] Starting ingestion and data quality checks...")
    clean_events_df = run_bronze(spark, raw_events_path, output_path)
    bronze_count = clean_events_df.count()
    logger.info(f"[BRONZE] Complete — {bronze_count} clean events")

    # ------------------------------------------------------------------
    # Silver Layer — Enrichment
    # ------------------------------------------------------------------
    logger.info("[SILVER] Starting enrichment with user reference data...")
    enriched_df = run_silver(spark, clean_events_df, users_path, output_path)
    silver_count = enriched_df.count()
    logger.info(f"[SILVER] Complete — {silver_count} enriched events")

    # ------------------------------------------------------------------
    # Gold Layer — Aggregations
    # ------------------------------------------------------------------
    logger.info("[GOLD] Starting daily country-level aggregations...")
    metrics_df = run_gold(spark, enriched_df, output_path)
    gold_count = metrics_df.count()
    logger.info(f"[GOLD] Complete — {gold_count} metric rows")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Pipeline Complete!")
    logger.info("=" * 60)

    logger.info("\n--- Gold Layer Preview ---")
    metrics_df.show(truncate=False)

    spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the Medallion Architecture data pipeline."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to pipeline config YAML file",
    )
    args = parser.parse_args()
    main(args.config)
