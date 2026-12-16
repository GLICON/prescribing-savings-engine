"""BRONZE layer = the raw data, exactly as published, plus a few "where did this come from" columns.

We never edit bronze. If a later step has a bug, we can always rebuild from here
without downloading anything again.
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def clean_column_names(df: DataFrame) -> DataFrame:
    """Make column names Delta-friendly: lower_snake_case, no spaces or brackets.

    e.g. 'LSOA code (2021)' -> 'lsoa_code_2021', 'ICB_NAME' -> 'icb_name'
    """
    import re  # "regular expressions" - pattern matching on text

    for old in df.columns:
        # Replace every run of non-letters/digits with "_", trim stray "_", lower-case
        new = re.sub(r"[^0-9a-zA-Z]+", "_", old).strip("_").lower()
        if new != old:  # only rename when something actually changed
            df = df.withColumnRenamed(old, new)
    return df


def to_bronze(raw: DataFrame, source_name: str, period: str) -> DataFrame:
    """Raw CSV DataFrame -> bronze DataFrame (all columns kept as text).

    Audit columns start with "_" so they are easy to tell apart from NHS columns:
      _source       which dataset (e.g. 'epd')
      _period       which month / release the file covers
      _source_file  the exact file the row came from (Spark's hidden _metadata column)
      _ingested_at  when we loaded it
    """
    # Grab the file path first - the hidden _metadata column is only available on
    # the DataFrame straight after it is read.
    df = raw.select("*", F.col("_metadata.file_path").alias("source_file_path"))
    df = clean_column_names(df)
    # Add the audit columns. F.lit() = "the same fixed value on every row"
    return (
        df.withColumnRenamed("source_file_path", "_source_file")
        .withColumn("_source", F.lit(source_name))
        .withColumn("_period", F.lit(period))
        .withColumn("_ingested_at", F.current_timestamp())
    )
