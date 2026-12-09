import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abtest import power as pw  # noqa: E402
from abtest import stats as st  # noqa: E402

sm_proportion = pytest.importorskip("statsmodels.stats.proportion")
sm_power = pytest.importorskip("statsmodels.stats.power")


# ---------------------------------------------------------------- z-test ----
@pytest.mark.parametrize("xc,nc,xt,nt", [(8502, 44700, 8279, 45489), (120, 1000, 150, 1000), (5, 50, 9, 60)])
def test_ztest_matches_statsmodels(xc, nc, xt, nt):
    mine = st.two_proportion_ztest(xc, nc, xt, nt)
    z, p = sm_proportion.proportions_ztest([xt, xc], [nt, nc], alternative="two-sided")
    assert mine.z == pytest.approx(z, rel=1e-9)
    assert mine.p_value == pytest.approx(p, rel=1e-9)


def test_newcombe_interval_matches_statsmodels():
    xc, nc, xt, nt = 8502, 44700, 8279, 45489
    mine = st.two_proportion_ztest(xc, nc, xt, nt)
    lo, hi = sm_proportion.confint_proportions_2indep(xt, nt, xc, nc, method="newcomb")
    assert mine.ci_low == pytest.approx(lo, abs=1e-6)
    assert mine.ci_high == pytest.approx(hi, abs=1e-6)


def test_wilson_matches_statsmodels():
    lo, hi = st.wilson_interval(37, 120)
    slo, shi = sm_proportion.proportion_confint(37, 120, method="wilson")
    assert (lo, hi) == pytest.approx((slo, shi), abs=1e-9)


def test_ci_contains_point_estimate_and_zero_iff_not_significant():
    r = st.two_proportion_ztest(500, 1000, 520, 1000)
    assert r.ci_low < r.diff < r.ci_high
    assert r.p_value > 0.05 and r.ci_low < 0 < r.ci_high
    r = st.two_proportion_ztest(500, 1000, 600, 1000)
    assert r.p_value < 0.05 and not (r.ci_low < 0 < r.ci_high)


def test_permutation_and_bootstrap_agree_with_ztest():
    xc, nc, xt, nt = 8502, 44700, 8279, 45489
    z = st.two_proportion_ztest(xc, nc, xt, nt)
    perm_p = st.permutation_test_proportions(xc, nc, xt, nt, n_perm=300_000, seed=1)
    assert perm_p == pytest.approx(z.p_value, abs=3e-4)
    lo, hi = st.bootstrap_diff_proportions(xc, nc, xt, nt, n_boot=200_000, seed=1)
    assert lo == pytest.approx(z.ci_low, abs=5e-4)
    assert hi == pytest.approx(z.ci_high, abs=5e-4)


# ------------------------------------------------------------------ SRM -----
def test_srm_flags_broken_split_and_passes_fair_split():
    assert st.srm_check(50_000, 50_300)["p_value"] > 0.05
    assert st.srm_check(50_000, 52_000)["p_value"] < 0.001


# ---------------------------------------------------------------- Holm ------
def test_holm_matches_statsmodels():
    multitest = pytest.importorskip("statsmodels.stats.multitest")
    p = [0.01, 0.04, 0.03, 0.005, 0.5]
    expected = multitest.multipletests(p, method="holm")[1]
    assert st.holm_adjust(p) == pytest.approx(list(expected))


# ---------------------------------------------------------------- power -----
def test_sample_size_matches_statsmodels():
    p1, delta = 0.18, 0.01
    mine = pw.sample_size_per_arm(p1, delta, alpha=0.05, power=0.8)
    es = sm_proportion.proportion_effectsize(p1 + delta, p1)  # Cohen's h
    ref = sm_power.NormalIndPower().solve_power(es, power=0.8, alpha=0.05, ratio=1.0)
    # Cohen's-h (arcsine) approximation differs slightly from the exact-variance formula.
    assert mine == pytest.approx(ref, rel=0.02)


def test_power_at_computed_sample_size_is_target():
    n = pw.sample_size_per_arm(0.18, 0.01, power=0.8)
    assert pw.power_two_proportions(0.18, 0.19, n) == pytest.approx(0.8, abs=0.002)
    assert pw.power_two_proportions(0.18, 0.19, n - 500) < 0.8


def test_mde_is_inverse_of_power():
    n = 44_700
    mde = pw.minimum_detectable_effect(0.19, n)
    assert pw.power_two_proportions(0.19, 0.19 + mde, n) == pytest.approx(0.8, abs=1e-6)


def test_power_is_monotone_in_effect_and_n():
    assert pw.power_two_proportions(0.2, 0.21, 10_000) < pw.power_two_proportions(0.2, 0.22, 10_000)
    assert pw.power_two_proportions(0.2, 0.21, 10_000) < pw.power_two_proportions(0.2, 0.21, 20_000)
    # At zero effect, "power" is just the false-positive rate.
    assert pw.power_two_proportions(0.2, 0.2, 10_000) == pytest.approx(0.05, abs=1e-3)


# ---------------------------------------------- simulation-based checks ------
def test_aa_false_positive_rate_is_nominal():
    """With no true effect the z-test should reject ~5% of the time."""
    rng = np.random.default_rng(42)
    sims, n, p = 4000, 2000, 0.18
    xc = rng.binomial(n, p, sims)
    xt = rng.binomial(n, p, sims)
    pooled = (xc + xt) / (2 * n)
    z = (xt / n - xc / n) / np.sqrt(pooled * (1 - pooled) * 2 / n)
    rate = np.mean(2 * sps.norm.sf(np.abs(z)) < 0.05)
    assert rate == pytest.approx(0.05, abs=0.012)


def test_simulated_power_matches_analytic_power():
    rng = np.random.default_rng(7)
    sims, p1, p2 = 4000, 0.18, 0.20
    n = pw.sample_size_per_arm(p1, p2 - p1, power=0.8)
    xc = rng.binomial(n, p1, sims)
    xt = rng.binomial(n, p2, sims)
    pooled = (xc + xt) / (2 * n)
    z = (xt / n - xc / n) / np.sqrt(pooled * (1 - pooled) * 2 / n)
    sim_power = np.mean(2 * sps.norm.sf(np.abs(z)) < 0.05)
    assert sim_power == pytest.approx(0.8, abs=0.03)


def test_ci_coverage_is_near_nominal():
    rng = np.random.default_rng(3)
    sims, n, p1, p2 = 2000, 1500, 0.2, 0.23
    covered = 0
    for _ in range(sims):
        xc, xt = rng.binomial(n, p1), rng.binomial(n, p2)
        r = st.two_proportion_ztest(xc, n, xt, n)
        covered += r.ci_low <= (p2 - p1) <= r.ci_high
    assert covered / sims == pytest.approx(0.95, abs=0.015)


# ------------------------------------------------------------ Bayesian ------
def test_bayesian_probability_symmetry_and_agreement_with_frequentist():
    b = st.bayesian_proportions(500, 1000, 500, 1000, seed=1)
    assert b["prob_treatment_better"] == pytest.approx(0.5, abs=0.01)
    strong = st.bayesian_proportions(100, 1000, 200, 1000, seed=1)
    assert strong["prob_treatment_better"] > 0.999


def test_mann_whitney_matches_scipy_and_detects_shift():
    rng = np.random.default_rng(0)
    a = rng.lognormal(2.0, 1.0, 3000)
    b = rng.lognormal(2.15, 1.0, 3000)
    mine = st.mann_whitney(a, b)
    ref = sps.mannwhitneyu(b, a, alternative="two-sided")
    assert mine["p_value"] == pytest.approx(ref.pvalue)
    assert mine["prob_superiority"] > 0.5
