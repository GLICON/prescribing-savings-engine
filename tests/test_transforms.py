"""Tests for the PySpark transformations, using tiny hand-made DataFrames.

Each test builds a handful of rows where we can work out the right answer by hand,
then checks the code gets the same answer.
"""

import pandas as pd
import pytest

from nhs_rx.transforms import bronze, gold, silver

pytestmark = pytest.mark.spark  # label: these tests start Spark (slower)

# The columns of a real EPD file that our code uses
EPD_COLS = [
    "YEAR_MONTH",
    "ICB_CODE",
    "ICB_NAME",
    "PCO_CODE",
    "PCO_NAME",
    "PRACTICE_CODE",
    "PRACTICE_NAME",
    "POSTCODE",
    "BNF_CODE",
    "BNF_DESCRIPTION",
    "BNF_CHEMICAL_SUBSTANCE",
    "CHEMICAL_SUBSTANCE_BNF_DESCR",
    "ITEMS",
    "TOTAL_QUANTITY",
    "NIC",
    "ACTUAL_COST",
]


def epd(spark, rows):
    """Make a bronze-style EPD DataFrame (all text, lower-case column names)."""
    # .astype(str) = everything as text, just like the raw CSV that lands in bronze
    df = spark.createDataFrame(pd.DataFrame(rows, columns=EPD_COLS).astype(str))
    return bronze.clean_column_names(df)


def row(practice, bnf, desc, items, qty, nic):
    """One fake prescribing row - only the values a test cares about are parameters."""
    # Same order as EPD_COLS above
    return [
        "202509",
        "QZA",
        "ICB A",
        "01X",
        "SUB A",
        practice,
        f"PRACTICE {practice}",
        "ZZ1",
        bnf,
        desc,
        bnf[:9],
        "Atorvastatin",
        items,
        qty,
        nic,  # NIC (list price)
        nic,  # ACTUAL_COST - kept the same as NIC to keep the maths simple
    ]


# --- Bronze ---


def test_column_names_are_cleaned(spark):
    """Silver turns raw column names into clean snake_case."""
    # Spaces and brackets should become underscores, everything lower case
    df = spark.createDataFrame([(1, 2)], ["LSOA code (2021)", "ICB_NAME"])
    assert bronze.clean_column_names(df).columns == ["lsoa_code_2021", "icb_name"]


# --- Silver ---


def test_duplicate_pack_rows_are_added_up(spark):
    """Two rows for the same practice and product become one."""
    # The same practice + drug appears twice (e.g. two pack sizes) -> should become one row
    rows = [
        row("Z1", "0212000B0AAABAB", "Atorvastatin 20mg tabs", 2, 56, 1.0),
        row("Z1", "0212000B0AAABAB", "Atorvastatin 20mg tabs", 3, 84, 1.5),
    ]
    out = silver.clean_prescribing(epd(spark, rows)).collect()
    assert len(out) == 1  # merged into one row
    assert out[0]["items"] == 5 and out[0]["nic"] == pytest.approx(2.5)


# --- Gold: savings ---


def test_saving_is_brand_cost_minus_generic_cost(spark):
    """Saving = brand cost minus the same quantity at the generic price."""
    rows = [
        # Generic: 1,000 tablets for £10 -> £0.01 per tablet nationally
        row("Z1", "0212000B0AAABAB", "Atorvastatin 20mg tabs", 10, 1000, 10.0),
        # Brand: 100 tablets for £20. At generic price they'd cost £1 -> saving £19
        row("Z2", "0212000B0BBABAB", "Lipitor 20mg tabs", 2, 100, 20.0),
    ]
    rx = silver.clean_prescribing(epd(spark, rows))
    exclusions = ["0408010"]  # atorvastatin is not on the list, so it counts
    savings = gold.generic_savings(rx, exclusions).collect()
    assert len(savings) == 1  # only the branded row can have a saving
    assert savings[0]["potential_saving"] == pytest.approx(19.0)


def test_excluded_drugs_never_show_a_saving(spark):
    """Drugs on the brand exclusion list never show a saving."""
    # Lamotrigine (epilepsy) should be prescribed by brand - it's on the exclusion list
    rows = [
        row("Z1", "0408010G0AAABAB", "Lamotrigine 100mg tabs", 10, 1000, 10.0),
        row("Z2", "0408010G0BBABAB", "Lamictal 100mg tabs", 2, 100, 20.0),
    ]
    rx = silver.clean_prescribing(epd(spark, rows))
    exclusions = ["0408010"]  # lamotrigine's BNF prefix
    assert gold.generic_savings(rx, exclusions).count() == 0


def test_cheaper_brand_gives_zero_not_negative_saving(spark):
    """A brand cheaper than its generic gives 0, not a negative saving."""
    # If the brand is CHEAPER than generic, the saving is 0 (we never show a negative)
    rows = [
        row("Z1", "0212000B0AAABAB", "Atorvastatin 20mg tabs", 10, 100, 10.0),
        row("Z2", "0212000B0BBABAB", "Cheap brand 20mg tabs", 2, 100, 5.0),
    ]
    rx = silver.clean_prescribing(epd(spark, rows))
    exclusions = ["9999"]  # a prefix that matches nothing = no exclusions
    assert gold.generic_savings(rx, exclusions).collect()[0]["potential_saving"] == 0.0


def test_modified_release_is_flagged(spark):
    """Modified-release products are spotted from the description."""
    # "m/r" in the description = modified release, which shouldn't be switched blindly
    rows = [row("Z1", "0602010V0BBAAAA", "Adalat LA 30mg m/r tabs", 1, 28, 5.0)]
    assert silver.clean_prescribing(epd(spark, rows)).collect()[0]["is_modified_release"]


# --- Silver: practice details ---


def test_deprivation_is_weighted_by_patients(spark):
    """A practice's IMD score is weighted by where its patients live."""
    # 75 patients in a score-40 area, 25 in a score-0 area -> weighted score 30
    lsoa = spark.createDataFrame(
        pd.DataFrame(
            {
                "practice_code": ["Z1", "Z1"],
                "lsoa_code": ["E1", "E2"],
                "sex": ["ALL", "ALL"],
                "number_of_patients": ["75", "25"],
            }
        )
    )
    imd = spark.createDataFrame(
        pd.DataFrame(
            {
                "lsoa_code_2021": ["E1", "E2"],
                "index_of_multiple_deprivation_imd_score": ["40", "0"],
            }
        )
    )
    out = silver.practice_deprivation(lsoa, imd).collect()[0]
    assert out["imd_score"] == pytest.approx(30.0)
    assert out["pct_patients_matched"] == pytest.approx(100.0)  # both areas found in IMD


def test_patients_are_not_double_counted(spark):
    """Male and female rows are added up once, not counted twice."""
    # File has MALE + FEMALE rows only -> they should be added together
    age = spark.createDataFrame(
        pd.DataFrame(
            {
                "org_type": ["GP"] * 4,
                "org_code": ["Z1"] * 4,
                "sex": ["MALE", "FEMALE", "MALE", "FEMALE"],
                "age_group_5": ["0_4", "0_4", "65_69", "65_69"],
                "number_of_patients": ["300", "300", "200", "200"],
                "extract_date": ["x"] * 4,
            }
        )
    )
    out = silver.clean_practice_patients(age).collect()[0]
    assert out["list_size"] == 1000  # 300 + 300 + 200 + 200
    assert out["pct_65_plus"] == pytest.approx(40.0)  # 400 of 1,000 patients are 65+
