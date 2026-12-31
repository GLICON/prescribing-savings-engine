# Prescribing Variation & Savings Engine

![CI](https://github.com/GLICON/nhs-prescribing-savings/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-Databricks-FF3621?logo=databricks&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark-3.5-E25A1C?logo=apachespark&logoColor=white)
![Delta Lake](https://img.shields.io/badge/Delta_Lake-3.2-00ADD4?logo=delta&logoColor=white)
![Dagster](https://img.shields.io/badge/Dagster-orchestration-4F43DD)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI%2FCD-2088FF?logo=githubactions&logoColor=white)
![Power BI](https://img.shields.io/badge/Power_BI-dashboard-F2C811?logo=powerbi&logoColor=black)
![Excel](https://img.shields.io/badge/Excel-workbook-217346?logo=microsoftexcel&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

> Independent portfolio project, built on open NHS England data. Not affiliated with or endorsed by the NHS.

A monthly data pipeline on **open NHS England prescribing data**. It finds where GP practices
could save money by switching branded medicines to equivalent generics, and tests whether
deprivation explains the differences in prescribing between practices.

## The problem

GP practices sometimes prescribe a **branded** medicine when a cheaper, clinically equivalent
**generic** exists, and prescribing varies a lot between practices with similar patients.
ICB medicines teams have limited time, so they need to know **where to look first**.

**Question:** Where would switching to generics save the most money? And after allowing for
deprivation and age, how much of the difference between practices is left unexplained?

**Headline** *(filled in after the first real run, using `sql/02_problem_statement.sql`)*:

> **£X a month (about £Y a year)** in potential generic-switching savings is concentrated in
> **N practices**, which hold 80% of the total. After adjusting for deprivation and age,
> **M practices** show higher-than-expected prescribing: unexplained variation worth discussing.

## How it works

```
NHSBSA API ──┐
NHS England ─┼─> Dagster (download + upload) ─> Databricks: bronze -> silver -> gold -> stats
IMD 2025 ────┘                                        │
                                                      ├─> Power BI dashboard
OpenPrescribing API ── sense check ───────────────────┴─> Excel savings workbook
```

| Layer | What happens |
|---|---|
| **Bronze** | Raw data exactly as published, plus where and when it was loaded |
| **Silver** | Clean types, one row per practice × product × month, practice history kept when names or ICBs change |
| **Gold** | Generic-switch savings, top 20 switches per ICB, rates per 1,000 patients |
| **Stats** | Regression test of deprivation, expected rates, "unexplained variation" flags |

## Tech stack

| Tool | What it does here |
|---|---|
| **Python** | All the code |
| **SQL** | Reporting views and the headline query |
| **Dagster** | Runs the monthly pipeline in order, on a schedule, and shows what ran |
| **Databricks** (Free Edition) | Cloud platform that runs the Spark jobs and stores the tables |
| **PySpark** | Processes ~18 million rows a month quickly |
| **Delta Lake** | Table format with safe overwrites, MERGE and history |
| **GitHub + Actions** | Code history, pull requests, automatic tests and deployment |
| **statsmodels / SciPy** | Regression and hypothesis testing |
| **Power BI** | Interactive dashboard |
| **Excel** | Savings workbook for medicines teams |

## Method in brief

* **Saving** = what was spent on a brand − the same quantity at the national average generic price.
  Never below zero.
* **Excluded**: medicines that should be prescribed by brand (e.g. some antiepileptics, inhalers,
  insulins, biologics) and modified-release products.
* **Deprivation**: each practice's score is the patient-weighted IMD 2025 score of where its
  patients live.
* **Test**: OLS regression `rate ~ IMD score + % aged 65+` with robust (HC3) p-values.
  H0 = deprivation has no effect.
* **Unexplained variation**: observed ÷ expected ≥ 1.2 **and** z-score > 1.96.

## Safety and language

* Practice level and above only. No individual prescriber is named.
* Findings are described as **"unexplained variation"**, never "bad practice".
* Savings are **estimates** that need clinical review, not targets.

## Run it in my terminal (fake sample data)

```bash
python3.11 -m venv nhs_pse
source nhs_pse/bin/activate
pip install -e ".[spark,reports,dev,orchestration]"
python scripts/make_sample_data.py
python scripts/run_local.py
pytest
```

## Data sources (Open Government Licence v3.0)

* NHSBSA – English Prescribing Dataset (EPD) with SNOMED code
* NHS England – Patients Registered at a GP Practice
* MHCLG – English Indices of Deprivation 2025
* Bennett Institute – OpenPrescribing API (benchmark)

## Engineering log

A running record of problems found while building this project and how I handled them.
Newest first.

| Date | What happened | What I did | Status |
|---|---|---|---|
| 31 Dec 2026 | Free Edition blocked new runs after hitting its daily quota (serverless auto-retries had doubled each failed run). Then stats failed: pandas 3's Arrow-backed strings broke Spark's pandas-to-Spark conversion | Turned off auto-retries, batched fixes into one run, and pinned `pandas<3`. **✅First full run on sample data: all four tasks green*.** | Fixed in PR #44 |
| 20 Dec 2026 | First Databricks runs failed before reading any data: my requirements upgraded libraries over Databricks' own, so old statsmodels broke on newer SciPy, then PyArrow broke on NumPy 2. | Required `statsmodels>=0.14.5` and pinned `numpy<2`. | Fixed in PR #44 |
| 20 Dec 2026 | The first Databricks runs failed before any data was read. My package's requirements upgraded SciPy and then NumPy 2 on top of Databricks' preinstalled libraries: first the old statsmodels broke (`_lazywhere` removed from SciPy), then PyArrow, which Spark needs, broke on NumPy 2. | Required `statsmodels>=0.14.5` and pinned `numpy<2` in `pyproject.toml` so my packages stay compatible with Databricks' own. | Fixed issues|
| 23 Nov 2026 | OpenPrescribing's API started returning a Cloudflare `403 Forbidden` to scripted requests, even with a custom User-Agent. | It is only an outside cross-check, so `scripts/check_apis.py` now warns instead of failing. Logged it as a GitHub issue. | Workaround in place. Moving the cross-check to NHSBSA Prescription Cost Analysis |
| 23 Nov 2026 | NHSBSA's "run SQL on the data" endpoint returned `400` for the newest month. | Not needed: the pipeline downloads the monthly file instead. The check script reports it and carries on. | No action needed |
