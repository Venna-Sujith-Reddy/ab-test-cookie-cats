"""Statistical procedures for a two-arm A/B test.

Everything here is implemented from first principles on top of numpy/scipy and
is cross-checked against scipy / statsmodels in ``tests/``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


# --------------------------------------------------------------------------- #
# Experiment integrity
# --------------------------------------------------------------------------- #
def srm_check(n_control: int, n_treatment: int, expected_control_share: float = 0.5) -> dict:
    """Sample-ratio-mismatch test: did randomisation produce the intended split?

    A very small p-value (conventionally < 0.001) means assignment is broken
    and *no downstream result should be trusted*.
    """
    total = n_control + n_treatment
    expected = np.array([total * expected_control_share, total * (1 - expected_control_share)])
    chi2, p = stats.chisquare([n_control, n_treatment], expected)
    return {"chi2": float(chi2), "p_value": float(p), "share_control": n_control / total}


# --------------------------------------------------------------------------- #
# Proportions (binary metrics such as retention)
# --------------------------------------------------------------------------- #
def wilson_interval(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    z = stats.norm.ppf(1 - alpha / 2)
    p = x / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(centre - half), float(centre + half)


@dataclass
class ProportionTest:
    n_control: int
    n_treatment: int
    p_control: float
    p_treatment: float
    diff: float  # treatment - control (absolute)
    ci_low: float  # Newcombe hybrid-score CI for the difference
    ci_high: float
    rel_lift: float  # diff / p_control
    z: float  # pooled two-sided z statistic
    p_value: float


def two_proportion_ztest(
    x_control: int, n_control: int, x_treatment: int, n_treatment: int, alpha: float = 0.05
) -> ProportionTest:
    """Two-sided pooled z-test for H0: p_t == p_c, with a Newcombe CI for the difference.

    The test statistic uses the pooled variance (correct under H0); the confidence
    interval uses Newcombe's method 10 (built from Wilson intervals), which keeps
    good coverage where the Wald interval does not.
    """
    p_c, p_t = x_control / n_control, x_treatment / n_treatment
    pooled = (x_control + x_treatment) / (n_control + n_treatment)
    se0 = np.sqrt(pooled * (1 - pooled) * (1 / n_control + 1 / n_treatment))
    z = (p_t - p_c) / se0
    p_value = 2 * stats.norm.sf(abs(z))

    l1, u1 = wilson_interval(x_control, n_control, alpha)
    l2, u2 = wilson_interval(x_treatment, n_treatment, alpha)
    diff = p_t - p_c
    lo = diff - np.sqrt((p_t - l2) ** 2 + (u1 - p_c) ** 2)
    hi = diff + np.sqrt((u2 - p_t) ** 2 + (p_c - l1) ** 2)
    return ProportionTest(
        n_control, n_treatment, p_c, p_t, diff, float(lo), float(hi),
        diff / p_c if p_c > 0 else float("nan"), float(z), float(p_value),
    )


def permutation_test_proportions(
    x_control: int, n_control: int, x_treatment: int, n_treatment: int,
    n_perm: int = 200_000, seed: int = 0,
) -> float:
    """Exact-in-distribution permutation test (two-sided) for a difference in proportions.

    Under H0 labels are exchangeable, so the number of "successes" landing in the
    control arm is Hypergeometric(N, K, n_control). Sampling that directly is
    equivalent to shuffling labels but much faster.
    """
    rng = np.random.default_rng(seed)
    N, K = n_control + n_treatment, x_control + x_treatment
    sim_xc = rng.hypergeometric(K, N - K, n_control, size=n_perm)
    sim_diff = (K - sim_xc) / n_treatment - sim_xc / n_control
    obs = x_treatment / n_treatment - x_control / n_control
    # +1 smoothing keeps the p-value away from an impossible exact zero.
    return float((np.sum(np.abs(sim_diff) >= abs(obs) - 1e-15) + 1) / (n_perm + 1))


def bootstrap_diff_proportions(
    x_control: int, n_control: int, x_treatment: int, n_treatment: int,
    n_boot: int = 100_000, alpha: float = 0.05, seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for p_t - p_c (resamples each arm's Binomial count)."""
    rng = np.random.default_rng(seed)
    pc = rng.binomial(n_control, x_control / n_control, n_boot) / n_control
    pt = rng.binomial(n_treatment, x_treatment / n_treatment, n_boot) / n_treatment
    d = pt - pc
    return float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))


# --------------------------------------------------------------------------- #
# Continuous, heavy-tailed metrics (e.g. game rounds)
# --------------------------------------------------------------------------- #
def welch_ttest(a: np.ndarray, b: np.ndarray) -> dict:
    t, p = stats.ttest_ind(b, a, equal_var=False)
    return {"diff_means": float(np.mean(b) - np.mean(a)), "t": float(t), "p_value": float(p)}


def mann_whitney(a: np.ndarray, b: np.ndarray) -> dict:
    u, p = stats.mannwhitneyu(b, a, alternative="two-sided")
    # Probability of superiority: P(treatment > control) + 0.5 P(tie)
    ps = u / (len(a) * len(b))
    return {"u": float(u), "p_value": float(p), "prob_superiority": float(ps)}


def bootstrap_diff_means(
    a: np.ndarray, b: np.ndarray, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0,
    stat=np.mean,
) -> tuple[float, float]:
    """Percentile bootstrap CI for stat(b) - stat(a)."""
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = stat(rng.choice(b, len(b))) - stat(rng.choice(a, len(a)))
    return float(np.quantile(diffs, alpha / 2)), float(np.quantile(diffs, 1 - alpha / 2))


# --------------------------------------------------------------------------- #
# Multiple comparisons
# --------------------------------------------------------------------------- #
def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (controls family-wise error)."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running_max)
    return adjusted.tolist()


# --------------------------------------------------------------------------- #
# Bayesian view (Beta-Binomial)
# --------------------------------------------------------------------------- #
def bayesian_proportions(
    x_control: int, n_control: int, x_treatment: int, n_treatment: int,
    prior: tuple[float, float] = (1.0, 1.0), draws: int = 400_000, seed: int = 0,
) -> dict:
    """Posterior comparison with independent Beta(a, b) priors (default: uniform)."""
    rng = np.random.default_rng(seed)
    a, b = prior
    pc = rng.beta(a + x_control, b + n_control - x_control, draws)
    pt = rng.beta(a + x_treatment, b + n_treatment - x_treatment, draws)
    d = pt - pc
    return {
        "prob_treatment_better": float(np.mean(d > 0)),
        "expected_loss_ship_treatment": float(np.mean(np.maximum(-d, 0))),  # pp given up if wrong
        "expected_loss_keep_control": float(np.mean(np.maximum(d, 0))),
        "diff_mean": float(d.mean()),
        "credible_interval_95": (float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))),
    }
