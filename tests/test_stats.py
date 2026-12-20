"""Tests for the statistics: does the regression find an effect we deliberately planted?"""

import numpy as np
import pandas as pd
import pytest

from nhs_rx.stats import flag_unexplained_variation, icb_adjusted_rates, run_deprivation_test

# A "fixture" is test data that pytest builds and passes in to any test that asks for it
# by name (each test below has a `practices` argument).


@pytest.fixture()
def practices():
    """500 fake practices where items rise by 2 per IMD point (plus random noise)."""
    rng = np.random.default_rng(0)  # fixed seed = same "random" numbers every run
    n = 500
    imd = rng.uniform(5, 60, n)
    age = rng.uniform(10, 30, n)
    return pd.DataFrame(
        {
            "month": ["2025-09-01"] * n,
            "practice_code": [f"Z{i:05d}" for i in range(n)],
            "practice_name": "x",
            "icb_code": rng.choice(["A", "B"], n),
            "icb_name": "x",
            "list_size": rng.integers(2000, 15000, n),
            "imd_score": imd,
            "pct_65_plus": age,
            # The planted rule: +2 items per IMD point and +5 per % aged 65+, plus noise
            "items_per_1000": 800 + 2.0 * imd + 5.0 * age + rng.normal(0, 20, n),
        }
    )


def test_planted_effect_is_found(practices):
    # _ means "I don't need the second thing returned"
    result, _ = run_deprivation_test(practices, "items_per_1000", "2025-09")
    assert result["significant"]
    assert result["imd_coefficient"] == pytest.approx(2.0, abs=0.3)  # close to the planted 2.0
    assert result["imd_ci_low"] > 0  # the whole 95% confidence interval is above zero


def test_no_effect_when_there_is_none(practices):
    rng = np.random.default_rng(1)
    # Replace prescribing with pure noise - deprivation now has NO effect
    practices["items_per_1000"] = 900 + rng.normal(0, 20, len(practices))
    result, _ = run_deprivation_test(practices, "items_per_1000", "2025-09")
    assert result["imd_p_value"] > 0.01  # so the test should NOT find one


def test_too_few_practices_raises(practices):
    # 10 practices is too few for a fair test, so the function should refuse with an error
    with pytest.raises(ValueError):
        run_deprivation_test(practices.head(10), "items_per_1000", "2025-09")


def test_outlier_is_flagged_with_neutral_wording(practices):
    practices.loc[0, "items_per_1000"] *= 2  # one practice prescribes double
    _, adjusted = run_deprivation_test(practices, "items_per_1000", "2025-09")
    flagged = flag_unexplained_variation(adjusted)
    assert flagged.loc[0, "variation_flag"] == "Higher than expected (unexplained variation)"
    # Safety rule: never use judgemental language
    assert not flagged["variation_flag"].str.contains("bad|poor|over", case=False).any()


def test_icb_adjusted_rates_have_one_row_per_icb(practices):
    _, adjusted = run_deprivation_test(practices, "items_per_1000", "2025-09")
    icb = icb_adjusted_rates(adjusted)
    assert set(icb["icb_code"]) == {"A", "B"}  # both fake ICBs are there
    assert icb["oe_ratio"].between(0.9, 1.1).all()  # no ICB effect was planted
