"""Entry points for the Databricks job (one function per layer).

databricks.yml runs each of these as a task, in order:
    bronze  ->  silver  ->  gold  ->  stats

Each task is IDEMPOTENT: re-running a month replaces that month's data rather
than adding duplicates, so a failed run can simply be retried.
"""

import argparse  # reads the "--month=2025-09" style settings passed to each task
from importlib import resources  # finds data files that ship inside our package

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F  # Spark's column functions (F.col, F.sum, ...)

from nhs_rx import stats
from nhs_rx.transforms import bronze, gold, scd2, silver

# Helpers shared by all four layers


def get_spark() -> SparkSession:
    """Return the Spark session.

    On Databricks a session already exists, so this just picks it up. Locally,
    run_local.py creates one first and this returns that one.
    """
    return SparkSession.builder.getOrCreate()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the settings passed in by databricks.yml (or by run_local.py).

    argv=None means "read them from the command line", which is what happens on
    Databricks. Tests and run_local.py pass a list instead.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--catalog", default="workspace")  # top level in Unity Catalog
    p.add_argument("--schema", default="nhs_rx")  # our "database" inside the catalog
    p.add_argument("--landing", required=True, help="folder holding the raw files")
    p.add_argument("--month", required=True, help="YYYY-MM to process")
    # Practices smaller than this are left out of rates (too few patients = unstable rates)
    p.add_argument("--min-list-size", type=int, default=1000)
    return p.parse_args(argv)


def tbl(args: argparse.Namespace, name: str) -> str:
    return f"{args.catalog}.{args.schema}.{name}"


def write_slice(spark: SparkSession, df: DataFrame, table: str, predicate: str | None) -> None:
    """Write a Delta table, replacing only the rows that match `predicate` (e.g. one month).

    Why not just "append"? If a run fails half-way and is retried, appending would
    create duplicate rows. Replacing "month = 2025-09" makes re-runs safe.

    predicate=None replaces the whole table (used for small reference tables).
    """
    # mergeSchema = allow new columns to be added to the table automatically
    writer = df.write.format("delta").option("mergeSchema", "true")
    if predicate and spark.catalog.tableExists(table):
        # Delete the rows matching the predicate, then write the new ones (one atomic step)
        writer.mode("overwrite").option("replaceWhere", predicate).saveAsTable(table)
    else:
        # First run (table doesn't exist yet) or a full refresh
        writer.mode("overwrite").saveAsTable(table)
    print(f"  wrote {table} ({predicate or 'full refresh'})")


def read_csv(spark: SparkSession, path: str) -> DataFrame:
    """Read CSV file(s) with headers, keeping every column as text.

    Bronze rule: don't change the data on the way in. inferSchema=False stops Spark
    guessing types, e.g. turning practice code "01234" into the number 1234.
    `path` can be a single file or a folder of files (Spark reads them all).
    """
    return spark.read.option("header", True).option("inferSchema", False).csv(path)


def load_exclusions() -> list[str]:
    """Return the BNF code prefixes from brand_exclusions.csv, e.g. ["0408010", "0301", ...].

    The CSV ships inside the Python package (the wheel), so it's available on
    Databricks without uploading it separately.
    """
    with resources.files("nhs_rx.reference").joinpath("brand_exclusions.csv").open() as f:
        table = pd.read_csv(f, dtype=str)  # tiny file, so pandas is fine
    return table["bnf_prefix"].tolist()


# Layer 1: BRONZE - raw files -> raw Delta tables


def run_bronze(argv: list[str] | None = None) -> None:
    """Raw files in the landing folder -> bronze Delta tables."""
    args, spark = parse_args(argv), get_spark()
    # Make sure the schema exists (does nothing if it alredy does)
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {args.catalog}.{args.schema}")
    m = args.month

    # Prescribing data: Dagster splits each month into gzipped parts
    # (epd/2025-09/part-0000.csv.gz, part-0001.csv.gz, ...). Spark reads the whole folder.
    epd = bronze.to_bronze(read_csv(spark, f"{args.landing}/epd/{m}/"), "epd", m)
    # Only replace this month's rows - earlier months stay untouched
    write_slice(spark, epd, tbl(args, "bronze_epd"), f"_period = '{m}'")

    # Reference files (patients, deprivation): small, so we replace them completely
    # each run with the newest copy that Dagster uploaded.
    for name, path in [
        ("bronze_practice_age", f"{args.landing}/patients/latest/practice_age.csv"),
        ("bronze_practice_lsoa", f"{args.landing}/patients/latest/practice_lsoa.csv"),
        ("bronze_imd", f"{args.landing}/imd/imd2025_file7.csv"),
    ]:
        write_slice(spark, bronze.to_bronze(read_csv(spark, path), name, m), tbl(args, name), None)


# Layer 2: SILVER - clean, typed, de-duplicated tables


def run_silver(argv: list[str] | None = None) -> None:
    """Bronze -> cleaned silver tables, including the practice history (SCD2)."""
    args, spark = parse_args(argv), get_spark()
    m = args.month

    # 1. Prescribing: read only this month's bronze rows, clean them, save them
    bronze_epd = spark.table(tbl(args, "bronze_epd")).filter(F.col("_period") == m)
    rx = silver.clean_prescribing(bronze_epd)
    write_slice(spark, rx, tbl(args, "silver_prescribing"), f"month = '{m}-01'")

    # 2. Practice history: record any change of name / ICB since last month (SCD Type 2)
    rx_month = spark.table(tbl(args, "silver_prescribing")).filter(F.col("month") == f"{m}-01")
    scd2.scd2_merge(spark, tbl(args, "silver_dim_practice"), silver.practice_attributes(rx_month))

    # 3. Patients: list size and % aged 65+ for every practice
    patients = silver.clean_practice_patients(spark.table(tbl(args, "bronze_practice_age")))
    write_slice(spark, patients, tbl(args, "silver_practice_patients"), None)

    # 4. Deprivation: one patient-weighted IMD score per practice
    deprivation = silver.practice_deprivation(
        spark.table(tbl(args, "bronze_practice_lsoa")), spark.table(tbl(args, "bronze_imd"))
    )
    write_slice(spark, deprivation, tbl(args, "silver_practice_deprivation"), None)


# Layer 3: GOLD - business-ready tables that answer the project's questions


def run_gold(argv: list[str] | None = None) -> None:
    """Silver -> gold business tables (savings, rankings, practice rates)."""
    args, spark = parse_args(argv), get_spark()
    month_filter = f"month = '{args.month}-01'"  # e.g. month = '2025-09-01'
    rx = spark.table(tbl(args, "silver_prescribing")).filter(month_filter)

    # 1. Savings: every branded product with a cheaper generic, per practice
    savings = gold.generic_savings(rx, load_exclusions())
    write_slice(spark, savings, tbl(args, "gold_generic_savings"), month_filter)

    # Re-read what we just saved, so the next steps don't recalculate the savings
    savings = spark.table(tbl(args, "gold_generic_savings")).filter(month_filter)

    # 2. Rankings: the top 20 switches in each ICB (the headline table)
    write_slice(
        spark,
        gold.top_switches_by_icb(savings),
        tbl(args, "gold_top_switches_by_icb"),
        month_filter,
    )

    # 3. Practice table: rates per 1,000 patients + deprivation + age (input for stats)
    pm = gold.practice_month(
        rx,
        savings,
        spark.table(tbl(args, "silver_practice_patients")),
        spark.table(tbl(args, "silver_practice_deprivation")),
        min_list_size=args.min_list_size,
    )
    write_slice(spark, pm, tbl(args, "gold_practice_month"), month_filter)

    # 4. National totals per drug (Dagster compares these with OpenPrescribing)
    write_slice(spark, gold.chemical_month(rx), tbl(args, "gold_chemical_month"), month_filter)


# Layer 4: STATS - hypothesis test and deprivation-adjusted rates


def run_stats(argv: list[str] | None = None) -> None:
    """Gold practice table -> regression results and deprivation-adjusted rates."""
    args, spark = parse_args(argv), get_spark()
    month_filter = f"month = '{args.month}-01'"
    # ~6,000 practices is small, so we switch from Spark to pandas for the statistics
    pdf = spark.table(tbl(args, "gold_practice_month")).filter(month_filter).toPandas()

    # Collect results for both measures, then save them all at the end
    results, practice_frames, icb_frames = [], [], []
    for metric in ["items_per_1000", "cost_per_1000"]:
        # Regression + hypothesis test; `adjusted` = practices with expected rate and O/E ratio
        result, adjusted = stats.run_deprivation_test(pdf, metric, args.month)
        print(" ", result["conclusion"])  # the plain-English conclusion appears in the job log
        results.append(result)

        # Label each practice: "As expected" / "Higher than expected (unexplained variation)"
        adjusted = stats.flag_unexplained_variation(adjusted)

        # Keep just the columns the reports need
        practice_frames.append(
            adjusted[
                [
                    "month",
                    "metric",
                    "practice_code",
                    "practice_name",
                    "icb_code",
                    "icb_name",
                    "list_size",
                    "imd_score",
                    "imd_quintile",
                    "pct_65_plus",
                    "observed",
                    "expected",
                    "oe_ratio",
                    "z_score",
                    "variation_flag",
                ]
            ]
        )
        # ICB-level adjusted rates (indirect standardisation)
        icb_frames.append(stats.icb_adjusted_rates(adjusted))

    # One row per metric with the test results (p-value, coefficient, conclusion)
    tests = pd.DataFrame(results)
    tests["month"] = pd.to_datetime(tests["month"] + "-01").dt.date  # "2025-09" -> a real date
    write_slice(
        spark, spark.createDataFrame(tests), tbl(args, "gold_deprivation_tests"), month_filter
    )
    # pd.concat stacks the two metrics' tables on top of each other
    write_slice(
        spark,
        spark.createDataFrame(pd.concat(practice_frames)),
        tbl(args, "gold_practice_variation"),
        month_filter,
    )
    write_slice(
        spark,
        spark.createDataFrame(pd.concat(icb_frames)),
        tbl(args, "gold_icb_adjusted_rates"),
        month_filter,
    )
