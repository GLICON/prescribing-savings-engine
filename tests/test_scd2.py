"""Tests for the practice history table (SCD Type 2). Needs Delta Lake for MERGE."""

import datetime as dt

import pandas as pd
import pytest

from nhs_rx.transforms.scd2 import scd2_merge

# Mark every test in this file as a "spark" test (slower; skip with: pytest -m "not spark")
pytestmark = pytest.mark.spark
# A throwaway table just for this test
TABLE = "spark_catalog.default.test_dim_practice"


def practices(spark, icb_for_z2: str, month: str):
    """Two practices; we choose which ICB practice Z2 is in for each run."""
    # Build the rows in pandas (easy to read), then turn them into a Spark DataFrame
    return spark.createDataFrame(
        pd.DataFrame(
            {
                "practice_code": ["Z1", "Z2"],
                "practice_name": ["PRACTICE ONE", "PRACTICE TWO"],
                "postcode": ["ZZ1", "ZZ2"],
                "icb_code": ["QZA", icb_for_z2],
                "icb_name": ["ICB A", f"ICB {icb_for_z2}"],
                "sub_icb_code": ["01X", "02X"],
                "sub_icb_name": ["SUB A", "SUB B"],
                "effective_from": [dt.date.fromisoformat(month)] * 2,
            }
        )
    )


def test_history_is_kept_when_a_practice_moves_icb(spark):
    """When a practice moves ICB, the old row is closed and a new one added."""
    # `spark` comes from tests/conftest.py - pytest passes it in automatically
    spark.sql(f"DROP TABLE IF EXISTS {TABLE}")  # start clean every time

    # Load three months in a row, like the monthly pipeline would
    scd2_merge(spark, TABLE, practices(spark, "QZA", "2025-09-01"))  # first load
    scd2_merge(spark, TABLE, practices(spark, "QZA", "2025-10-01"))  # nothing changed
    scd2_merge(spark, TABLE, practices(spark, "QZB", "2025-11-01"))  # Z2 moves ICB

    # Read the table back and check the history looks right
    df = spark.table(TABLE).toPandas()
    z2 = df[df.practice_code == "Z2"].sort_values("valid_from")
    assert len(df[df.practice_code == "Z1"]) == 1  # unchanged practice: one row
    assert list(z2.icb_code) == ["QZA", "QZB"]  # old and new ICB both kept
    assert list(z2.is_current) == [False, True]
    assert z2.iloc[0].valid_to == dt.date(2025, 10, 31)  # closed the day before the move
