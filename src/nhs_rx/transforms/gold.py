"""GOLD layer = business-ready tables that answer the project's questions.

gold_generic_savings      -> every branded product a practice prescribed, and how much
                             cheaper the generic would have been
gold_top_switches_by_icb  -> the biggest switches in each ICB (the headline table)
gold_practice_month       -> one row per practice per month with rates per 1,000 patients,
                             deprivation and age - the input for the statistics
gold_chemical_month       -> national totals per drug, used to check against OpenPrescribing
"""

from pyspark.sql import DataFrame, Window  # Window = "calculate within groups" (ranking etc.)
from pyspark.sql import functions as F


def generic_unit_prices(silver_rx: DataFrame) -> DataFrame:
    """National average price per unit of each GENERIC product, per month.

    "Price per unit" = total cost / total quantity (e.g. £ per tablet). Using the
    national average (rather than one practice's price) gives a fair benchmark.
    """
    return (
        # Characters 10-11 of the BNF code are "AA" for generic products
        silver_rx.filter(F.substring("bnf_code", 10, 2) == "AA")
        # One row per generic product per month, across ALL practices in England
        .groupBy("month", "bnf_code")
        .agg(
            # e.g. £50,000 spent on 2,000,000 tablets -> £0.025 per tablet
            (F.sum("nic") / F.sum("quantity")).alias("generic_price_per_unit"),
            F.first("bnf_description").alias("generic_description"),
        )
        # Rename so it joins neatly onto the branded rows' generic_bnf_code column
        .withColumnRenamed("bnf_code", "generic_bnf_code")
    )


def remove_excluded(df: DataFrame, prefixes: list[str]) -> DataFrame:
    """Drop products whose BNF code starts with any prefix in brand_exclusions.csv.

    These are medicines where prescribing by brand is clinically recommended
    (e.g. some antiepileptics, inhalers, biologics) so they are NOT savings.
    """
    for prefix in prefixes:
        # ~ means NOT: keep only rows whose code does NOT start with this prefix
        df = df.filter(~F.col("bnf_code").startswith(prefix))
    return df


def generic_savings(
    silver_rx: DataFrame, exclusions: list[str], exclude_modified_release: bool = True
) -> DataFrame:
    """For each branded product a practice prescribed: what would the generic have cost?

    saving = what was spent on the brand - (same quantity x generic price per unit)
    Negative values (brand already cheaper) are set to zero - you can't "save" by switching.
    """
    # Step 1: start from branded products only
    branded = silver_rx.filter("is_branded")

    # Step 2: remove products where a switch would not be appropriate
    if exclude_modified_release:
        branded = branded.filter(~F.col("is_modified_release"))  # ~ means NOT
    branded = remove_excluded(branded, exclusions)

    # Step 3: attach the national generic price. An "inner" join drops brands whose
    # generic wasn't prescribed anywhere that month (no price = no fair comparison).
    priced = branded.join(generic_unit_prices(silver_rx), ["month", "generic_bnf_code"], "inner")

    return (
        # Step 4: what the same quantity would have cost as the generic
        priced.withColumn("generic_cost", F.col("quantity") * F.col("generic_price_per_unit"))
        # Step 5: the saving, never below zero (greatest = the larger of the two values)
        .withColumn(
            "potential_saving", F.greatest(F.col("nic") - F.col("generic_cost"), F.lit(0.0))
        )
        # Step 6: keep the columns reports need, with clear names
        .select(
            "month",
            "icb_code",
            "icb_name",
            "sub_icb_code",
            "sub_icb_name",
            "practice_code",
            "practice_name",
            "chemical_code",
            "chemical_name",
            F.col("bnf_code").alias("branded_bnf_code"),
            F.col("bnf_description").alias("branded_description"),
            "generic_bnf_code",
            "generic_description",
            "items",
            "quantity",
            "nic",
            "generic_cost",
            "potential_saving",
        )
    )


def top_switches_by_icb(savings: DataFrame, top_n: int = 20) -> DataFrame:
    """Rank the branded -> generic switches by total saving within each ICB and month."""
    # Add up each switch (brand -> generic) across all practices in the ICB
    by_switch = savings.groupBy(
        "month",
        "icb_code",
        "icb_name",
        "branded_bnf_code",
        "branded_description",
        "generic_bnf_code",
        "generic_description",
    ).agg(
        F.round(F.sum("potential_saving"), 2).alias("potential_saving"),
        F.sum("items").alias("branded_items"),
        F.countDistinct("practice_code").alias("practices"),  # how many practices prescribe it
    )
    # A "window" ranks rows WITHIN each ICB (and month), biggest saving = rank 1
    rank_window = Window.partitionBy("month", "icb_code").orderBy(F.desc("potential_savings"))
    return (
        by_switch.filter(F.col("potential_saving") > 0)  # ignore switches that save nothing
        .withColumn("rank_in_icb", F.row_number().over(rank_window))
        .filter(F.col("rank_in_icb") <= top_n)  # keep the top 20 per ICB
    )


def practice_month(
    silver_rx: DataFrame,
    savings: DataFrame,
    patients: DataFrame,
    deprivation: DataFrame,
    min_list_size: int = 1000,
) -> DataFrame:
    """One row per practice per month with rates per 1,000 registered patients.

    Rates "per 1,000 patients" let us compare a 3,000-patient village surgery
    fairly with a 30,000-patient city practice.
    """
    # Total prescribing per practice (all products added together)
    totals = silver_rx.groupBy("month", "practice_code").agg(
        F.first("practice_name").alias("practice_name"),
        F.first("icb_code").alias("icb_code"),
        F.first("icb_name").alias("icb_name"),
        F.sum("items").alias("items"),
        F.sum("actual_cost").alias("actual_cost"),
        # Count only the branded items (when branded -> items, otherwise 0)
        F.sum(F.when(F.col("is_branded"), F.col("items")).otherwise(0)).alias("branded_items"),
    )
    # Total potential saving per practice
    practice_savings = savings.groupBy("month", "practice_code").agg(
        F.sum("potential_saving").alias("potential_saving")
    )

    joined = (
        # left join: practices with no savings still stay in the table
        totals.join(practice_savings, ["month", "practice_code"], "left")
        # inner join: only real GP practices have registered patients, so this also
        # removes hospitals, out-of-hours services etc. that appear in the EPD
        .join(patients.select("practice_code", "list_size", "pct_65_plus"), "practice_code")
        # left join: a practice with no deprivation score is kept (score is just empty)
        .join(deprivation.select("practice_code", "imd_score"), "practice_code", "left")
        # very small practices give unstable rates, so leave them out
        .filter(F.col("list_size") >= min_list_size)
        # practices with no branded switches get a saving of 0 instead of empty
        .fillna({"potential_saving": 0.0})
    )

    return (
        # Rates: divide by patients, multiply by 1,000
        joined.withColumn("items_per_1000", F.col("items") / F.col("list_size") * 1000)
        .withColumn("cost_per_1000", F.col("actual_cost") / F.col("list_size") * 1000)
        .withColumn("saving_per_1000", F.col("potential_saving") / F.col("list_size") * 1000)
        # Share of items that were branded, as a percentage
        .withColumn("branded_items_pct", F.col("branded_items") / F.col("items") * 100)
    )


def chemical_month(silver_rx: DataFrame) -> DataFrame:
    """National totals per chemical per month (for the OpenPrescribing comparison)."""
    # e.g. all forms and strengths of atorvastatin added together for England
    return silver_rx.groupBy("month", "chemical_code", "chemical_name").agg(
        F.sum("items").alias("items"),
        F.round(F.sum("actual_cost"), 2).alias("actual_cost"),
        F.round(F.sum("nic"), 2).alias("nic"),
    )
