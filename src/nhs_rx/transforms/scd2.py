"""Keeping history when NHS practices change (a "Slowly Changing Dimension, Type 2").

Practices get renamed, merge, or move to a different ICB. If we simply overwrote
the practice table, old months would appear under the new ICB and trends would be wrong.

So instead of overwriting, we keep every version of a practice:

    practice_code | icb_code | valid_from | valid_to   | is_current
    A81001        | QHM      | 2025-09-01 | 2026-01-31 | false   <- old version
    A81001        | QXX      | 2026-02-01 | 9999-12-31 | true    <- current version

Each month we do three simple steps:
    1. find practices that are NEW or whose details CHANGED
    2. close the old version of the changed ones (is_current = false)
    3. add the new versions (is_current = true)
"""

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

KEY = "practice_code"  # the column that identifies a practice
# If any of these columns change, we save a new version of the practice
TRACKED = ["practice_name", "postcode", "icb_code", "icb_name", "sub_icb_code", "sub_icb_name"]
NO_END_DATE = "9999-12-31"  # the current version has no end date yet


def with_row_hash(df: DataFrame) -> DataFrame:
    """Add a 'fingerprint' of the tracked columns.

    Comparing one fingerprint is simpler than comparing six columns: if any of
    them changes, the fingerprint changes too.
    """
    joined_text = F.concat_ws("||", *[F.coalesce(F.col(c), F.lit("")) for c in TRACKED])
    return df.withColumn("row_hash", F.sha2(joined_text, 256))


def as_current_rows(df: DataFrame) -> DataFrame:
    """Turn the latest practice details into 'current' history rows."""
    return df.select(
        KEY,
        *TRACKED,
        "row_hash",
        F.col("effective_from").alias("valid_from"),
        F.to_date(F.lit(NO_END_DATE)).alias("valid_to"),
        F.lit(True).alias("is_current"),
    )


def scd2_merge(spark: SparkSession, target_table: str, latest: DataFrame) -> None:
    """Update the practice history table with this month's practice details."""
    from delta.tables import DeltaTable

    latest = with_row_hash(latest)

    # First run: no history yet, so every practice starts as its current version
    if not spark.catalog.tableExists(target_table):
        as_current_rows(latest).write.format("delta").saveAsTable(target_table)
        return

    # Step 1: practices that are new or changed.
    # A "left anti join" keeps rows from `latest` that have NO match in the current
    # history - i.e. no row with the same code AND the same fingerprint.
    current = spark.table(target_table).filter("is_current").select(KEY, "row_hash")
    new_or_changed = latest.join(current, on=[KEY, "row_hash"], how="left_anti")

    if new_or_changed.isEmpty():
        return  # nothing changed this month

    # Step 2: close the old version of practices that changed.
    # MERGE = "for every matching row, update it" (brand-new practices have no match).
    history = DeltaTable.forName(spark, target_table)
    (
        history.alias("old")
        .merge(
            new_or_changed.alias("new"),
            f"old.{KEY} = new.{KEY} AND old.is_current = true",
        )
        .whenMatchedUpdate(
            set={
                "is_current": "false",
                "valid_to": "date_sub(new.effective_from, 1)",  # ended the day before
            }
        )
        .execute()
    )

    # Step 3: add the new versions as the current rows
    as_current_rows(new_or_changed).write.format("delta").mode("append").saveAsTable(target_table)
