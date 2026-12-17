"""Statistics: does deprivation explain the differences in prescribing between practices?

The gold practice table is small (about 6,000 practices a month), so this uses pandas
and statsmodels instead of Spark.

Steps:
1. Fit a regression: rate = a + b x IMD score + c x % aged 65+
   (age is included because older patients need more medicines)
2. Test b. H0 = deprivation has no effect. If p < 0.05 we reject H0.
3. Use the model to get an expected rate for each practice. Observed / expected
   (the O/E ratio) above 1 means more than similar practices.
"""

import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats as sps

P_VALUE_LIMIT = 0.05
Z_LIMIT = 1.96  # outside the middle 95% of practices


def run_deprivation_test(df, metric, month):
    """Run the regression for one metric (e.g. items_per_1000) and one month.

    Returns a dict of results and the practice table with expected rates added.
    """
    # the regression can't use rows with gaps
    data = df.dropna(subset=[metric, "imd_score", "pct_65_plus"]).copy()
    if len(data) < 30:
        raise ValueError(f"Only {len(data)} practices with complete data - too few to test.")

    # HC3 = robust p-values, because the spread of rates is uneven between practices
    formula = metric + " ~ imd_score + pct_65_plus"
    model = smf.ols(formula, data=data).fit(cov_type="HC3")

    imd_coef = model.params["imd_score"]
    imd_p = model.pvalues["imd_score"]
    ci = model.conf_int().loc["imd_score"]

    # second check with no straight-line assumption: do the rankings move together?
    rho, rho_p = sps.spearmanr(data["imd_score"], data[metric])

    # a sentence for Power BI and the job log
    if imd_p < P_VALUE_LIMIT:
        if imd_coef > 0:
            direction = "higher"
        else:
            direction = "lower"
        conclusion = (
            f"Deprivation significantly predicts {metric} (p={imd_p:.3g}). After allowing "
            f"for age, each 10-point rise in IMD score is linked to a {abs(imd_coef) * 10:,.1f} "
            f"{direction} rate. The model explains {model.rsquared:.0%} of the variation."
        )
    else:
        conclusion = (
            f"No significant link between deprivation and {metric} after allowing for age "
            f"(p={imd_p:.3g})."
        )

    # one row for gold_deprivation_tests
    result = {
        "month": month,
        "metric": metric,
        "n_practices": int(model.nobs),
        "imd_coefficient": float(imd_coef),
        "imd_ci_low": float(ci[0]),
        "imd_ci_high": float(ci[1]),
        "imd_p_value": float(imd_p),
        "age_coefficient": float(model.params["pct_65_plus"]),
        "r_squared": float(model.rsquared),
        "spearman_rho": float(rho),
        "spearman_p_value": float(rho_p),
        "significant": bool(imd_p < P_VALUE_LIMIT),
        "conclusion": conclusion,
    }

    # expected rate for each practice, given its deprivation and age
    data["expected"] = model.predict(data)
    data["observed"] = data[metric]
    data["oe_ratio"] = data["observed"] / data["expected"]

    # z-score of the gap. Beyond +/-1.96 is outide the middle 95%
    data["gap"] = data["observed"] - data["expected"]
    data["z_score"] = (data["gap"] - data["gap"].mean()) / data["gap"].std()
    data = data.drop(columns=["gap"])
    data["metric"] = metric

    # 5 equal groups by IMD score. Higher score = more deprived, so group 1 = most deprived
    data["imd_quintile"] = pd.qcut(data["imd_score"], 5, labels=[1, 2, 3, 4, 5])
    data["imd_quintile"] = data["imd_quintile"].astype(int)

    return result, data


def flag_unexplained_variation(data, oe_threshold=1.2):
    """Give each practice a neutral label. Never "bad practice".

    Flagged only if BOTH the O/E ratio is big enough AND the z-score is unusual.
    """
    data = data.copy()
    data["variation_flag"] = "As expected"

    higher = (data["oe_ratio"] >= oe_threshold) & (data["z_score"] > Z_LIMIT)
    lower = (data["oe_ratio"] <= 1 / oe_threshold) & (data["z_score"] < -Z_LIMIT)

    data.loc[higher, "variation_flag"] = "Higher than expected (unexplained variation)"
    data.loc[lower, "variation_flag"] = "Lower than expected"
    return data


# adjusted rate = (ICB observed / ICB expected) x national rate
# i.e. the rate the ICB would have with the national mix of deprivation and age
def icb_adjusted_rates(data):
    df = data.copy()

    # rates are per 1,000 patients, so turn them back into counts before adding up
    df["observed_count"] = df["observed"] * df["list_size"] / 1000
    df["expected_count"] = df["expected"] * df["list_size"] / 1000

    group_cols = ["month", "metric", "icb_code", "icb_name"]
    sum_cols = ["observed_count", "expected_count", "list_size"]
    icb = df.groupby(group_cols, as_index=False)[sum_cols].sum()

    national_rate = df["observed_count"].sum() / df["list_size"].sum() * 1000

    icb["oe_ratio"] = icb["observed_count"] / icb["expected_count"]
    icb["crude_rate"] = icb["observed_count"] / icb["list_size"] * 1000  # before adjusting
    icb["adjusted_rate"] = icb["oe_ratio"] * national_rate
    return icb
