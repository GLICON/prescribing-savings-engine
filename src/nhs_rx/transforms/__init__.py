"""PySpark transformations for the medallion layers.

Every function here takes DataFrames in and returns DataFrames out - no reading
or writing. That keeps them easy to test on a laptop with tiny sample data, while
src/nhs_rx/jobs.py handles reading and writing the Delta tables.
"""
