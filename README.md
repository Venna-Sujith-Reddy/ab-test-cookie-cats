# A/B Test Analysis: Cookie Cats gate placement

[![CI](https://github.com/Venna-Sujith-Reddy/ab-test-cookie-cats/actions/workflows/ci.yml/badge.svg)](https://github.com/Venna-Sujith-Reddy/ab-test-cookie-cats/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/Python-blue) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

End-to-end analysis of a real public A/B test: sample-size and power analysis, integrity checks,
significance tests with confidence intervals, a Bayesian cross-check, and a one-page decision memo.

**Question:** a mobile puzzle game moved its first "gate" (a forced wait) from level 30 to level 40.
Did that change player retention?

**Answer (from the data):** keep the gate at level 30. Day-7 retention dropped from **19.02%** to
**18.20%** (-0.82 pp, 95% CI -1.33 to -0.31 pp, p = 0.0016, Holm-adjusted p = 0.0047).
Read the full write-up in **[reports/decision_memo.md](reports/decision_memo.md)**.

![effect sizes](outputs/figures/effect_sizes.png)

## What's in here

| Piece | Where |
|---|---|
| Decision memo (the deliverable a PM would read) | [reports/decision_memo.md](reports/decision_memo.md) |
| Analysis pipeline (data checks, power, tests, figures, memo) | [analysis.py](analysis.py) |
| Statistics implemented from first principles | [src/abtest/stats.py](src/abtest/stats.py), [src/abtest/power.py](src/abtest/power.py) |
| 18 tests, incl. cross-checks vs statsmodels and simulation checks | [tests/test_stats.py](tests/test_stats.py) |
| Raw numbers behind every claim | [outputs/results.json](outputs/results.json) |
| Figures | [outputs/figures/](outputs/figures/) |
| Data and provenance | [data/](data/README.md) |

## Method

1. **Integrity checks:** one row per user, no missing values, sample-ratio-mismatch (SRM) chi-square test.
   The split is 49.56/50.44 (p = 0.0086): it does not trip the conventional 0.001 alarm, but it is flagged in the
   memo, and I verified the conclusion holds on 300 random equal-size subsamples.
2. **Power analysis:** sample size for a 1 pp change in day-7 retention (80% power, alpha 0.05) is
   24,660 per arm; the experiment had 44,700+ per arm, which can detect effects down to 0.74 pp.
   Power curves and sample-size-vs-MDE are in `outputs/figures/`.
3. **Pre-specified plan:** primary metric day-7 retention; day-1 retention and game rounds as secondary,
   Holm-adjusted; ship rule based on a non-inferiority margin (the exact plan is in the `analysis.py` docstring).
   Caveat: I looked at the summary rates before writing the plan, so this is a documented analysis plan,
   not a registered one.
4. **Tests:** pooled two-proportion z-test with a Newcombe CI, confirmed by a permutation test and a bootstrap CI.
   For the heavy-tailed rounds metric: Mann-Whitney, Welch t, log-scale t, bootstrap of mean and median,
   and sensitivity to the single 49,854-round outlier.
5. **Bayesian cross-check:** Beta-Binomial posterior, P(gate_40 better) and expected loss.
6. **Deliberate omissions:** no slicing by rounds played (a post-treatment variable would bias the comparison);
   no CUPED (there is no pre-experiment covariate); no sequential testing (single fixed-horizon analysis).

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python analysis.py        # regenerates figures, results.json and the memo
.venv/bin/python -m pytest -q       # 18 tests
```

## Verification of the statistics

`tests/test_stats.py` checks the hand-written code against `statsmodels`/`scipy` (z-test, Newcombe and Wilson
intervals, Holm correction, sample size), and with simulations: the A/A false-positive rate is ~5%, simulated power
at the computed sample size is ~80%, and 95% intervals cover the true difference ~95% of the time.

## Limits

* One public dataset, one experiment; there is no revenue, so I cannot say whether later gating pays off elsewhere.
* The cause of the 49.56/50.44 split cannot be determined from this data.
* Effects are measured at 1 and 7 days only.

---

Built by [Sujith Venna](https://github.com/Venna-Sujith-Reddy) · [LinkedIn](https://linkedin.com/in/vennasujithreddy) · MIT licensed.
