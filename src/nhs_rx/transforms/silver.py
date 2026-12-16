"""Silver layer: clean the bronze data and give each column the right type."""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from nhs_rx.bnf import spark_generic_equivalent, spark_is_branded

# The EPD file must have these columns (bronze has already made them lower case)
EPD_COLUMNS = [
    "year_month",
    "practice_code",
    "practice_name",
    "icb_code",
    "icb_name",
    "pco_code",
    "pco_name",
    "postcode",
    "bnf_code",
    "bnf_description",
    "bnf_chemical_substance",
    "chemical_substance_bnf_descr",
    "items",
    "total_quantity",
    "nic",
    "actual_cost",
]

# Words that mean a slow-release tablet. These shouldn't be switched to a generic without a
# clinical review, so gold leaves them out.
MODIFIED_RELEASE_WORDS = ["m/r", "modified", "prolonged", "gastro-resistant", " xl", " sr ", " cr "]

# Column names in the IMD 2025 file (File 7) after bronze has cleaned them
IMD_AREA_COLUMN = "lsoa_code_2021"
IMD_SCORE_COLUMN = "index_of_multiple_deprivation_imd_score"


def clean_prescribing(bronze_epd: DataFrame) -> DataFrame:
    """Bronze EPD -> one row per month, practice and product, with proper types."""
    # Stop straight away if NHSBSA has changed the file layout
    for column in EPD_COLUMNS:
        if column not in bronze_epd.columns:
            raise ValueError(f"The EPD file is missing the column '{column}'")

    df = bronze_epd

    # Older files don't have a SNOMED code, so add an empty one
    if "snomed_code" not in df.columns:
        df = df.withColumn("snomed_code", F.lit(None).cast("string"))

    # Bronze keeps everything as text, so convert to numbers and dates
    df = df.withColumn("month", F.to_date(F.col("year_month"), "yyyyMM"))  # 202509 -> 2025-09-01
    df = df.withColumn("items", F.col("items").cast("long"))
    df = df.withColumn("total_quantity", F.col("total_quantity").cast("double"))
    df = df.withColumn("nic", F.col("nic").cast("double"))
    df = df.withColumn("actual_cost", F.col("actual_cost").cast("double"))
    df = df.withColumn("bnf_code", F.trim(F.col("bnf_code")))
    df = df.withColumn("practice_code", F.upper(F.trim(F.col("practice_code"))))

    # Remove rows we can't use. "-" is used for unknown cost centres.
    df = df.filter(F.col("practice_code").isNotNull())
    df = df.filter(F.col("practice_code") != "-")
    df = df.filter(F.col("bnf_code").isNotNull())
    df = df.filter(F.col("month").isNotNull())

    # The same product can appear more than once (different pack sizes), so add them up
    df = df.groupBy("month", "practice_code", "bnf_code").agg(
        F.first("practice_name").alias("practice_name"),
        F.first("postcode").alias("postcode"),
        F.first("icb_code").alias("icb_code"),
        F.first("icb_name").alias("icb_name"),
        F.first("pco_code").alias("sub_icb_code"),
        F.first("pco_name").alias("sub_icb_name"),
        F.first("bnf_description").alias("bnf_description"),
        F.first("bnf_chemical_substance").alias("chemical_code"),
        F.first("chemical_substance_bnf_descr").alias("chemical_name"),
        F.first("snomed_code").alias("snomed_code"),
        F.sum("items").alias("items"),
        F.sum("total_quantity").alias("quantity"),
        F.sum("nic").alias("nic"),
        F.sum("actual_cost").alias("actual_cost"),
    )

    # Flags the gold layer needs
    df = df.withColumn("is_branded", spark_is_branded(F.col("bnf_code")))
    df = df.withColumn("generic_bnf_code", spark_generic_equivalent(F.col("bnf_code")))

    description = F.lower(F.coalesce(F.col("bnf_description"), F.lit("")))
    is_modified_release = F.lit(False)
    for word in MODIFIED_RELEASE_WORDS:
        is_modified_release = is_modified_release | description.contains(word)
    df = df.withColumn("is_modified_release", is_modified_release)

    return df


def practice_attributes(silver_rx: DataFrame) -> DataFrame:
    """One row per practice with its details from the latest month (input for scd2.py)."""
    latest_month = silver_rx.groupBy("practice_code").agg(F.max("month").alias("month"))
    latest_rows = silver_rx.join(latest_month, ["practice_code", "month"])

    return latest_rows.groupBy("practice_code").agg(
        F.first("practice_name").alias("practice_name"),
        F.first("postcode").alias("postcode"),
        F.first("icb_code").alias("icb_code"),
        F.first("icb_name").alias("icb_name"),
        F.first("sub_icb_code").alias("sub_icb_code"),
        F.first("sub_icb_name").alias("sub_icb_name"),
        F.max("month").alias("effective_from"),
    )


def clean_practice_patients(bronze_age: DataFrame) -> DataFrame:
    """Patients by age band -> list size and % aged 65+ for each GP practice."""
    df = bronze_age

    # The file also has rows for PCNs and ICBs, so keep GP practices only
    if "org_type" in df.columns:
        df = df.filter(F.upper(F.col("org_type")) == "GP")

    # Some files have MALE, FEMALE and ALL rows. Using all three would count everyone twice.
    if df.filter(F.upper(F.col("sex")) == "ALL").count() > 0:
        df = df.filter(F.upper(F.col("sex")) == "ALL")
    else:
        df = df.filter(F.upper(F.col("sex")) != "ALL")

    # Skip the "ALL ages" total row, we add up the age bands ourselves
    df = df.filter(F.upper(F.col("age_group_5")) != "ALL")

    df = df.withColumn("patients", F.col("number_of_patients").cast("long"))
    # First number of the band: "65_69" -> 65, "95+" -> 95
    band = F.regexp_replace(F.col("age_group_5"), "\\+", "")
    df = df.withColumn("age_start", F.split(band, "_").getItem(0).cast("int"))
    df = df.withColumn("practice_code", F.upper(F.trim(F.col("org_code"))))

    df = df.groupBy("practice_code").agg(
        F.sum("patients").alias("list_size"),
        F.sum(F.when(F.col("age_start") >= 65, F.col("patients")).otherwise(0)).alias(
            "patients_65_plus"
        ),
        F.max("extract_date").alias("extract_date"),
    )
    df = df.withColumn(
        "pct_65_plus", F.round(F.col("patients_65_plus") / F.col("list_size") * 100, 2)
    )
    return df


def practice_deprivation(bronze_lsoa: DataFrame, bronze_imd: DataFrame) -> DataFrame:
    """Give each practice a deprivation score from where its patients live.

    Uses a weighted average: an area with more of the practice's patients counts for more.
    """
    for column in [IMD_AREA_COLUMN, IMD_SCORE_COLUMN]:
        if column not in bronze_imd.columns:
            raise ValueError(f"The IMD file is missing the column '{column}'")

    imd = bronze_imd.select(
        F.col(IMD_AREA_COLUMN).alias("lsoa_code"),
        F.col(IMD_SCORE_COLUMN).cast("double").alias("imd_score"),
    )

    patients = bronze_lsoa
    # Same MALE / FEMALE / ALL issue as in clean_practice_patients
    if patients.filter(F.upper(F.col("sex")) == "ALL").count() > 0:
        patients = patients.filter(F.upper(F.col("sex")) == "ALL")
    else:
        patients = patients.filter(F.upper(F.col("sex")) != "ALL")

    patients = patients.select(
        F.upper(F.trim(F.col("practice_code"))).alias("practice_code"),
        F.col("lsoa_code"),
        F.col("number_of_patients").cast("long").alias("patients"),
    )

    # Left join so areas missing from the IMD file are kept (their score is empty)
    df = patients.join(imd, "lsoa_code", "left")
    df = df.withColumn("score_x_patients", F.col("imd_score") * F.col("patients"))
    df = df.withColumn(
        "matched_patients", F.when(F.col("imd_score").isNotNull(), F.col("patients"))
    )

    df = df.groupBy("practice_code").agg(
        F.sum("score_x_patients").alias("total_score"),
        F.sum("matched_patients").alias("matched_patients"),
        F.sum("patients").alias("all_patients"),
    )
    # e.g. 75 patients in a score-40 area and 25 in a score-0 area -> 3000 / 100 = 30
    df = df.withColumn("imd_score", F.col("total_score") / F.col("matched_patients"))
    # How many patients we found an IMD score for (a data quality check)
    df = df.withColumn(
        "pct_patients_matched", F.col("matched_patients") / F.col("all_patients") * 100
    )
    return df.select("practice_code", "imd_score", "pct_patients_matched")
