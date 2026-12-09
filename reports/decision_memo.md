# Decision memo: move the first gate from level 30 to level 40?

**To:** Product / Game Design  **From:** Data Science  **Experiment:** Cookie Cats gate placement (public dataset, 90,189 players)

## Recommendation

**Keep the gate at level 30. Do not ship gate_40.**

Day-7 retention was **19.02%** with the gate at level 30 and **18.20%** at level 40,
a change of **-0.82 pp** (95% CI -1.33 pp to -0.31 pp, p = 0.0016, Holm-adjusted p = 0.0047).
The whole interval is below zero (even its mildest end, -0.31 pp, is a loss) and its lower end is well past our -0.5 pp tolerance, so this is a likely loss, not noise.
That is roughly **820 fewer returning players per 100,000 installs** (95% range 312 to 1,328).

## What we tested

* **Change:** first gate moves from level 30 (control, `gate_30`, n = 44,700) to level 40 (treatment, `gate_40`, n = 45,489).
* **Primary metric:** day-7 retention. **Secondary / guardrails:** day-1 retention, rounds played in the first 14 days. All three are Holm-adjusted.
* **Decision rule (set before testing):** ship only if the 95% CI for the day-7 change sits entirely above -0.5 pp. Revenue is not in this dataset, so there is no measured upside to weigh against a retention loss.

## Results

| Metric | gate_30 | gate_40 | Change | 95% CI | p (raw) | p (Holm) |
|---|---|---|---|---|---|---|
| **Day-7 retention** (primary) | 19.02% | 18.20% | -0.82 pp (-4.3% relative) | -1.33 pp to -0.31 pp | 0.0016 | 0.0047 |
| Day-1 retention | 44.82% | 44.23% | -0.59 pp (-1.3% relative) | -1.24 pp to +0.06 pp | 0.0744 | 0.1004 |
| Rounds in 14 days (mean / median) | 52.5 / 17 | 51.3 / 16 | no reliable difference | n/a | 0.050 (Mann-Whitney) | 0.100 |

* Day-7 retention is the only metric with strong evidence. The permutation test (0.0016) and bootstrap CI (-1.33 pp to -0.31 pp) agree with the z-test.
* Bayesian view (uniform prior): P(gate_40 is better on day-7 retention) = **0.08%**. If we shipped gate_40 and it is worse, we would expect to give up about 0.82 pp.
* Day-1 retention also leans negative (-0.59 pp) but is not conclusive on its own (p = 0.074); it is consistent with the day-7 story.
* Rounds played: heavy-tailed (one player logged 49,854 rounds). The mean difference is -1.16 rounds (Welch p = 0.38); the rank-based test is borderline (p = 0.050 raw, 0.100 after Holm adjustment). Treat engagement volume as unchanged.

## Was the experiment sensitive enough?

* Sized for a **1.0 pp** change in day-7 retention (baseline 19.0%, 80% power, alpha 0.05) we needed **24,660 players per arm**. We had **44,700**, so the test was well powered for that effect (power 97%).
* At the actual sample size the smallest effect we could reliably detect (80% power) was **0.74 pp** on day-7 retention. A true effect smaller than that could be missed, but the observed effect (-0.82 pp) is above it.
* Detecting a change as small as 0.5 pp would have needed about 97,682 per arm.

## Data quality and caveats

* **Sample-ratio check (yellow flag).** The split is 49.56% / 50.44% instead of 50/50 (chi-square p = 0.0086). That does not trip the usual 0.001 alarm threshold used to invalidate a test, so I did not discard the experiment, but p < 0.01 is a modest imbalance that I cannot explain from this dataset. As a robustness check, re-running the day-7 test on 300 random subsamples with equal arm sizes gave a median difference of -0.82 pp and p < 0.05 in 100% of subsamples, so the conclusion does not hinge on the imbalance itself. If assignment logs are available, confirming why 789 more players landed in gate_40 should happen before any rollout decision is treated as final.
* **No clean pre-period.** Retention and rounds are measured after assignment, so I did not slice results by rounds played: that would condition on a post-treatment variable and bias the comparison.
* **No revenue data.** A gate later in the game could in principle raise monetisation. If so, that upside needs to be measured and weighed against about 0.8 pp lower day-7 retention.
* 3,599 players are recorded as day-7 retained but not day-1 retained. That is plausible (they came back on day 7 but skipped day 1) and not treated as an error.
* One extreme outlier (49,854 rounds) was kept in the dataset. It affects only the mean-based round comparison, which is why rank-based and log-scale tests are reported.
* This is a single experiment on a public dataset. It shows that the later gate coincided with lower retention; it does not explain *why*, and I have not tested any mechanism.

## Suggested next steps

1. Keep the gate at level 30.
2. If design still wants a later gate, test intermediate placements (for example level 35) with monetisation tracked alongside retention.
3. Confirm the assignment mechanism behind the 49.56/50.44 split.

*Reproduce: `python analysis.py` (all numbers above are generated from `outputs/results.json`).*

![Retention by arm](../outputs/figures/retention_by_arm.png)
![Effect sizes](../outputs/figures/effect_sizes.png)
