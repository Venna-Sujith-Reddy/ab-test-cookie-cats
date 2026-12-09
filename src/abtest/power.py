"""Power and sample-size calculations for a two-sided two-proportion test."""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize, stats


def power_two_proportions(p_control: float, p_treatment: float, n_per_arm: float,
                          alpha: float = 0.05) -> float:
    """Power of the two-sided pooled z-test at the alternative (p_control, p_treatment).

    Uses the standard normal approximation with the pooled variance under H0 and the
    unpooled variance under H1, and includes the (tiny) opposite-tail rejection region.
    """
    z_a = stats.norm.ppf(1 - alpha / 2)
    p_bar = (p_control + p_treatment) / 2
    se0 = math.sqrt(2 * p_bar * (1 - p_bar) / n_per_arm)
    se1 = math.sqrt((p_control * (1 - p_control) + p_treatment * (1 - p_treatment)) / n_per_arm)
    delta = p_treatment - p_control
    upper = stats.norm.sf((z_a * se0 - delta) / se1)
    lower = stats.norm.cdf((-z_a * se0 - delta) / se1)
    return float(upper + lower)


def sample_size_per_arm(p_control: float, mde_abs: float, alpha: float = 0.05,
                        power: float = 0.8) -> int:
    """Smallest n per arm to detect an absolute change of ``mde_abs`` with the given power."""
    p_treatment = p_control + mde_abs
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    p_bar = (p_control + p_treatment) / 2
    n = ((z_a * math.sqrt(2 * p_bar * (1 - p_bar))
          + z_b * math.sqrt(p_control * (1 - p_control) + p_treatment * (1 - p_treatment))) ** 2
         / mde_abs**2)
    return int(math.ceil(n))


def minimum_detectable_effect(p_control: float, n_per_arm: float, alpha: float = 0.05,
                              power: float = 0.8) -> float:
    """Smallest absolute effect detectable with ``power`` given a fixed sample size (sensitivity analysis)."""
    f = lambda d: power_two_proportions(p_control, p_control + d, n_per_arm, alpha) - power
    return float(optimize.brentq(f, 1e-6, min(0.5, 1 - p_control - 1e-6)))


def power_curve(p_control: float, n_per_arm: float, effects: np.ndarray, alpha: float = 0.05):
    return np.array([power_two_proportions(p_control, p_control + e, n_per_arm, alpha) for e in effects])
