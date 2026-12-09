"""Run the full Cookie Cats A/B analysis and write figures, results.json and the decision memo.

    python analysis.py

Analysis plan (fixed before running the hypothesis tests):
  * Unit of randomisation / analysis: player (userid), one row per player.
  * Hypothesis: moving the first gate from level 30 to level 40 changes retention.
  * Primary metric: 7-day retention (``retention_7``), two-sided, alpha = 0.05.
  * Secondary / guardrail metrics: 1-day retention, rounds played in the first 14 days.
    Holm-adjusted across the three metrics.
  * Integrity gate: sample-ratio-mismatch test, flagged when p < 0.001.
  * Planning MDE: 1.0 percentage point absolute on 7-day retention.
  * Ship rule: adopt gate_40 only if the 95% CI for the change in 7-day retention lies entirely
    above a -0.5 pp non-inferiority margin. (Revenue is not in this dataset, so there is no
    measured upside to trade against a retention loss.)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from abtest import power as pw  # noqa: E402
from abtest import stats as st  # noqa: E402

ALPHA = 0.05
POWER = 0.80
PLANNING_MDE = 0.01
NON_INFERIORITY_MARGIN = -0.005
SRM_THRESHOLD = 0.001
FIG = ROOT / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
(ROOT / "reports").mkdir(exist_ok=True)

C_COL, T_COL = "#4C72B0", "#DD8452"


def pct(x: float, digits: int = 2) -> str:
    return f"{100 * x:.{digits}f}%"


def pp(x: float, digits: int = 2) -> str:
    return f"{100 * x:+.{digits}f} pp"


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "cookie_cats.csv")
    results: dict = {}

    # ------------------------------------------------------------------ 1. data quality
    ctrl = df[df.version == "gate_30"]
    treat = df[df.version == "gate_40"]
    n_c, n_t = len(ctrl), len(treat)
    quality = {
        "rows": int(len(df)),
        "unique_users": int(df.userid.nunique()),
        "missing_values": int(df.isna().sum().sum()),
        "arms": {"gate_30": n_c, "gate_40": n_t},
        "zero_round_players": {
            "gate_30": float((ctrl.sum_gamerounds == 0).mean()),
            "gate_40": float((treat.sum_gamerounds == 0).mean()),
        },
        "max_rounds": int(df.sum_gamerounds.max()),
        "top_outlier_user": int(df.loc[df.sum_gamerounds.idxmax(), "userid"]),
        "retention7_without_retention1": int(((~df.retention_1) & df.retention_7).sum()),
    }
    assert quality["rows"] == quality["unique_users"], "duplicate users"
    srm = st.srm_check(n_c, n_t)
    quality["srm"] = srm
    quality["srm_flag"] = srm["p_value"] < SRM_THRESHOLD
    results["data_quality"] = quality

    # ------------------------------------------------------------------ 2. power analysis
    base7 = float(ctrl.retention_7.mean())
    n_needed = pw.sample_size_per_arm(base7, PLANNING_MDE, ALPHA, POWER)
    mde_actual = pw.minimum_detectable_effect(base7, min(n_c, n_t), ALPHA, POWER)
    n_needed_mde_half = pw.sample_size_per_arm(base7, PLANNING_MDE / 2, ALPHA, POWER)
    base1 = float(ctrl.retention_1.mean())
    results["power"] = {
        "alpha": ALPHA,
        "target_power": POWER,
        "baseline_retention_7": base7,
        "planning_mde_abs": PLANNING_MDE,
        "n_per_arm_needed_for_planning_mde": n_needed,
        "n_per_arm_needed_for_half_mde": n_needed_mde_half,
        "n_per_arm_actual_min": min(n_c, n_t),
        "mde_at_actual_n_retention_7": mde_actual,
        "mde_at_actual_n_retention_1": pw.minimum_detectable_effect(base1, min(n_c, n_t), ALPHA, POWER),
        "power_at_planning_mde_actual_n": pw.power_two_proportions(
            base7, base7 + PLANNING_MDE, min(n_c, n_t), ALPHA),
    }

    # ------------------------------------------------------------------ 3. hypothesis tests
    metrics = {}
    for name in ["retention_7", "retention_1"]:
        xc, xt = int(ctrl[name].sum()), int(treat[name].sum())
        z = st.two_proportion_ztest(xc, n_c, xt, n_t, ALPHA)
        perm_p = st.permutation_test_proportions(xc, n_c, xt, n_t, n_perm=400_000, seed=1)
        boot = st.bootstrap_diff_proportions(xc, n_c, xt, n_t, n_boot=200_000, seed=1)
        bayes = st.bayesian_proportions(xc, n_c, xt, n_t, seed=1)
        metrics[name] = {
            "control_rate": z.p_control, "treatment_rate": z.p_treatment,
            "control_ci": st.wilson_interval(xc, n_c), "treatment_ci": st.wilson_interval(xt, n_t),
            "diff_abs": z.diff, "diff_ci": (z.ci_low, z.ci_high), "rel_lift": z.rel_lift,
            "z": z.z, "p_value": z.p_value, "permutation_p": perm_p, "bootstrap_ci": boot,
            "bayes": bayes,
        }
    rounds_c, rounds_t = ctrl.sum_gamerounds.to_numpy(), treat.sum_gamerounds.to_numpy()
    welch = st.welch_ttest(rounds_c, rounds_t)
    mw = st.mann_whitney(rounds_c, rounds_t)
    boot_mean = st.bootstrap_diff_means(rounds_c, rounds_t, n_boot=3000, seed=1)
    boot_median = st.bootstrap_diff_means(rounds_c, rounds_t, n_boot=3000, seed=1, stat=np.median)
    no_outlier = df[df.sum_gamerounds < df.sum_gamerounds.max()]
    welch_trim = st.welch_ttest(
        no_outlier[no_outlier.version == "gate_30"].sum_gamerounds.to_numpy(),
        no_outlier[no_outlier.version == "gate_40"].sum_gamerounds.to_numpy())
    log_c, log_t = np.log1p(rounds_c), np.log1p(rounds_t)
    welch_log = st.welch_ttest(log_c, log_t)
    metrics["sum_gamerounds"] = {
        "control_mean": float(rounds_c.mean()), "treatment_mean": float(rounds_t.mean()),
        "control_median": float(np.median(rounds_c)), "treatment_median": float(np.median(rounds_t)),
        "welch": welch, "mann_whitney": mw, "bootstrap_mean_diff_ci": boot_mean,
        "bootstrap_median_diff_ci": boot_median,
        "welch_without_top_outlier": welch_trim, "welch_on_log1p": welch_log,
        "p_value": mw["p_value"],  # the pre-chosen test for a heavy-tailed metric
    }
    raw_p = [metrics["retention_7"]["p_value"], metrics["retention_1"]["p_value"],
             metrics["sum_gamerounds"]["p_value"]]
    adj = st.holm_adjust(raw_p)
    for name, a in zip(["retention_7", "retention_1", "sum_gamerounds"], adj):
        metrics[name]["p_holm"] = a
    results["metrics"] = metrics

    # ------------------------------------------------------------------ 4. decision
    primary = metrics["retention_7"]
    lo, hi = primary["diff_ci"]
    if lo > NON_INFERIORITY_MARGIN:
        decision = "ship_gate_40"
    else:
        decision = "keep_gate_30"
    per_100k = {
        "point": primary["diff_abs"] * 100_000,
        "low": lo * 100_000,
        "high": hi * 100_000,
    }
    results["decision"] = {"rule_margin": NON_INFERIORITY_MARGIN, "outcome": decision,
                           "players_per_100k_installs": per_100k}
    assert decision == "keep_gate_30", "memo prose below assumes this outcome; revisit it"

    # ------------------------------------------------------------------ 5. robustness to the SRM yellow flag
    # The arms differ in size by a few hundred players. Re-balance by randomly dropping players
    # from the larger arm, re-run the primary test, and repeat to see if the result depends on it.
    rng = np.random.default_rng(11)
    p_vals, diffs = [], []
    for _ in range(300):
        seed = int(rng.integers(1_000_000_000))
        if n_c > n_t:
            sub_c, sub_t = ctrl.sample(n=n_t, random_state=seed), treat
        else:
            sub_c, sub_t = ctrl, treat.sample(n=n_c, random_state=seed)
        r = st.two_proportion_ztest(int(sub_c.retention_7.sum()), len(sub_c),
                                    int(sub_t.retention_7.sum()), len(sub_t))
        p_vals.append(r.p_value)
        diffs.append(r.diff)
    results["srm_balanced_subsample"] = {
        "median_p": float(np.median(p_vals)), "share_p_below_0.05": float(np.mean(np.array(p_vals) < 0.05)),
        "median_diff": float(np.median(diffs)),
    }

    # ------------------------------------------------------------------ figures
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

    # (a) retention by arm
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
    for ax, name, title in zip(axes, ["retention_1", "retention_7"], ["Day-1 retention", "Day-7 retention (primary)"]):
        m = metrics[name]
        vals = [m["control_rate"], m["treatment_rate"]]
        cis = [m["control_ci"], m["treatment_ci"]]
        err = [[v - c[0] for v, c in zip(vals, cis)], [c[1] - v for v, c in zip(vals, cis)]]
        ax.bar(["gate_30\n(control)", "gate_40\n(treatment)"], vals, yerr=err, capsize=6,
               color=[C_COL, T_COL], width=0.55)
        ax.set_title(f"{title}\nΔ = {pp(m['diff_abs'])}, p = {m['p_value']:.4f}", fontsize=10)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        lo_y = min(vals) - 0.03
        ax.set_ylim(lo_y, max(vals) + 0.03)
        for i, v in enumerate(vals):
            ax.text(i, v + (err[1][i]) + 0.002, pct(v), ha="center", fontsize=9)
    fig.suptitle("Retention by experiment arm (95% Wilson intervals; y-axis truncated)", fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "retention_by_arm.png", bbox_inches="tight")
    plt.close(fig)

    # (b) effect sizes with CIs vs the non-inferiority margin
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for i, (name, label) in enumerate([("retention_7", "Day-7 retention"), ("retention_1", "Day-1 retention")]):
        m = metrics[name]
        ax.errorbar(m["diff_abs"] * 100, i, xerr=[[100 * (m["diff_abs"] - m["diff_ci"][0])],
                                                  [100 * (m["diff_ci"][1] - m["diff_abs"])]],
                    fmt="o", color=T_COL, capsize=5)
        ax.text(m["diff_ci"][1] * 100 + 0.08, i, f"{pp(m['diff_abs'])}  [{100*m['diff_ci'][0]:.2f}, {100*m['diff_ci'][1]:.2f}]", va="center", fontsize=8)
    ax.axvline(0, color="black", lw=1)
    ax.axvline(NON_INFERIORITY_MARGIN * 100, color="crimson", ls="--", lw=1)
    ax.text(NON_INFERIORITY_MARGIN * 100, 1.55, " non-inferiority\n margin (-0.5 pp)", color="crimson", fontsize=7, va="top")
    ax.set_yticks([0, 1], ["Day-7 retention", "Day-1 retention"])
    ax.set_ylim(-0.6, 1.7)
    ax.set_xlim(-1.8, 1.6)
    ax.set_xlabel("gate_40 minus gate_30 (percentage points), 95% CI")
    fig.tight_layout()
    fig.savefig(FIG / "effect_sizes.png", bbox_inches="tight")
    plt.close(fig)

    # (c) power curve
    effects = np.linspace(0, 0.02, 200)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for n, label, col in [(min(n_c, n_t), f"actual n = {min(n_c, n_t):,} per arm", "black"),
                          (n_needed, f"n = {n_needed:,} (sized for 1 pp)", "grey"),
                          (5000, "n = 5,000 per arm", "lightgrey")]:
        ax.plot(effects * 100, pw.power_curve(base7, n, effects, ALPHA), label=label, color=col)
    ax.axhline(POWER, color="crimson", ls=":", lw=1)
    ax.axvline(mde_actual * 100, color="black", ls=":", lw=1)
    ax.annotate(f"MDE at actual n:\n{mde_actual*100:.2f} pp", (mde_actual * 100, 0.3),
                xytext=(mde_actual * 100 + 0.15, 0.25), fontsize=8)
    ax.axvline(abs(primary["diff_abs"]) * 100, color=T_COL, lw=1.5)
    ax.text(abs(primary["diff_abs"]) * 100 + 0.03, 0.05, "observed |Δ|", color=T_COL, fontsize=8)
    ax.set_xlabel("true absolute change in day-7 retention (pp)")
    ax.set_ylabel("power (two-sided α = 0.05)")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title(f"Power for day-7 retention (baseline {pct(base7, 1)})", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "power_curve.png", bbox_inches="tight")
    plt.close(fig)

    # (d) sample size vs MDE
    mdes = np.linspace(0.003, 0.03, 120)
    ns = [pw.sample_size_per_arm(base7, m, ALPHA, POWER) for m in mdes]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(mdes * 100, ns, color="black")
    ax.axhline(min(n_c, n_t), color=C_COL, ls="--", lw=1)
    ax.text(2.0, min(n_c, n_t) * 1.04, f"actual n ≈ {min(n_c, n_t):,}", color=C_COL, fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("minimum detectable effect (pp, absolute)")
    ax.set_ylabel("required n per arm (log scale)")
    ax.set_title("Sample size needed for 80% power, baseline day-7 retention", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "sample_size_vs_mde.png", bbox_inches="tight")
    plt.close(fig)

    # (e) game rounds distribution
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    bins = np.logspace(0, np.log10(df.sum_gamerounds.max() + 1), 50)
    for data, col, lab in [(rounds_c, C_COL, "gate_30"), (rounds_t, T_COL, "gate_40")]:
        axes[0].hist(data[data > 0], bins=bins, alpha=0.55, color=col, label=lab)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("rounds in first 14 days (log scale, zeros omitted)")
    axes[0].set_ylabel("players")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Heavy-tailed: one player has 49,854 rounds", fontsize=9)
    axes[1].bar(["mean diff\n(raw)", "mean diff\n(top outlier removed)"],
                [welch["diff_means"], welch_trim["diff_means"]], color=["#888", "#444"], width=0.5)
    axes[1].axhline(0, color="black", lw=1)
    axes[1].set_ylabel("gate_40 − gate_30, rounds")
    axes[1].set_title(f"One outlier moves the mean gap\n(Welch p = {welch['p_value']:.2f} vs {welch_trim['p_value']:.2f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "gamerounds.png", bbox_inches="tight")
    plt.close(fig)

    # (f) bayesian posterior for the primary metric
    rng = np.random.default_rng(5)
    xc, xt = int(ctrl.retention_7.sum()), int(treat.retention_7.sum())
    d = rng.beta(1 + xt, 1 + n_t - xt, 200_000) - rng.beta(1 + xc, 1 + n_c - xc, 200_000)
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.hist(d * 100, bins=120, color=T_COL, alpha=0.8, density=True)
    ax.axvline(0, color="black", lw=1)
    ax.axvline(NON_INFERIORITY_MARGIN * 100, color="crimson", ls="--", lw=1)
    ax.set_xlabel("gate_40 − gate_30 day-7 retention (pp)")
    ax.set_ylabel("posterior density")
    ax.set_title(f"Posterior of the day-7 effect: P(gate_40 better) = {primary['bayes']['prob_treatment_better']:.4f}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "posterior_retention_7.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------ persist + memo
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o

    (ROOT / "outputs" / "results.json").write_text(json.dumps(clean(results), indent=2))
    write_memo(results)
    print(json.dumps(clean({k: results[k] for k in ["data_quality", "power", "decision", "srm_balanced_subsample"]}), indent=2))
    for name in ["retention_7", "retention_1", "sum_gamerounds"]:
        m = metrics[name]
        print(name, {k: v for k, v in m.items() if k in ("diff_abs", "diff_ci", "p_value", "p_holm", "permutation_p")})


def write_memo(r: dict) -> None:
    q, p, m, dec = r["data_quality"], r["power"], r["metrics"], r["decision"]
    r7, r1, gr = m["retention_7"], m["retention_1"], m["sum_gamerounds"]
    srm = q["srm"]
    bal = r["srm_balanced_subsample"]
    pl = dec["players_per_100k_installs"]
    memo = f"""# Decision memo: move the first gate from level 30 to level 40?

**To:** Product / Game Design  **From:** Data Science  **Experiment:** Cookie Cats gate placement (public dataset, {q['rows']:,} players)

## Recommendation

**Keep the gate at level 30. Do not ship gate_40.**

Day-7 retention was **{pct(r7['control_rate'])}** with the gate at level 30 and **{pct(r7['treatment_rate'])}** at level 40,
a change of **{pp(r7['diff_abs'])}** (95% CI {pp(r7['diff_ci'][0])} to {pp(r7['diff_ci'][1])}, p = {r7['p_value']:.4f}, Holm-adjusted p = {r7['p_holm']:.4f}).
The whole interval is below zero (even its mildest end, {pp(r7['diff_ci'][1])}, is a loss) and its lower end is well past our -0.5 pp tolerance, so this is a likely loss, not noise.
That is roughly **{abs(pl['point']):,.0f} fewer returning players per 100,000 installs** (95% range {abs(pl['high']):,.0f} to {abs(pl['low']):,.0f}).

## What we tested

* **Change:** first gate moves from level 30 (control, `gate_30`, n = {q['arms']['gate_30']:,}) to level 40 (treatment, `gate_40`, n = {q['arms']['gate_40']:,}).
* **Primary metric:** day-7 retention. **Secondary / guardrails:** day-1 retention, rounds played in the first 14 days. All three are Holm-adjusted.
* **Decision rule (set before testing):** ship only if the 95% CI for the day-7 change sits entirely above -0.5 pp. Revenue is not in this dataset, so there is no measured upside to weigh against a retention loss.

## Results

| Metric | gate_30 | gate_40 | Change | 95% CI | p (raw) | p (Holm) |
|---|---|---|---|---|---|---|
| **Day-7 retention** (primary) | {pct(r7['control_rate'])} | {pct(r7['treatment_rate'])} | {pp(r7['diff_abs'])} ({100*r7['rel_lift']:+.1f}% relative) | {pp(r7['diff_ci'][0])} to {pp(r7['diff_ci'][1])} | {r7['p_value']:.4f} | {r7['p_holm']:.4f} |
| Day-1 retention | {pct(r1['control_rate'])} | {pct(r1['treatment_rate'])} | {pp(r1['diff_abs'])} ({100*r1['rel_lift']:+.1f}% relative) | {pp(r1['diff_ci'][0])} to {pp(r1['diff_ci'][1])} | {r1['p_value']:.4f} | {r1['p_holm']:.4f} |
| Rounds in 14 days (mean / median) | {gr['control_mean']:.1f} / {gr['control_median']:.0f} | {gr['treatment_mean']:.1f} / {gr['treatment_median']:.0f} | no reliable difference | n/a | {gr['p_value']:.3f} (Mann-Whitney) | {gr['p_holm']:.3f} |

* Day-7 retention is the only metric with strong evidence. The permutation test ({r7['permutation_p']:.4f}) and bootstrap CI ({pp(r7['bootstrap_ci'][0])} to {pp(r7['bootstrap_ci'][1])}) agree with the z-test.
* Bayesian view (uniform prior): P(gate_40 is better on day-7 retention) = **{100*r7['bayes']['prob_treatment_better']:.2f}%**. If we shipped gate_40 and it is worse, we would expect to give up about {100*r7['bayes']['expected_loss_ship_treatment']:.2f} pp.
* Day-1 retention also leans negative ({pp(r1['diff_abs'])}) but is not conclusive on its own (p = {r1['p_value']:.3f}); it is consistent with the day-7 story.
* Rounds played: heavy-tailed (one player logged {q['max_rounds']:,} rounds). The mean difference is {gr['welch']['diff_means']:+.2f} rounds (Welch p = {gr['welch']['p_value']:.2f}); the rank-based test is borderline (p = {gr['mann_whitney']['p_value']:.3f} raw, {gr['p_holm']:.3f} after Holm adjustment). Treat engagement volume as unchanged.

## Was the experiment sensitive enough?

* Sized for a **1.0 pp** change in day-7 retention (baseline {pct(p['baseline_retention_7'], 1)}, 80% power, alpha 0.05) we needed **{p['n_per_arm_needed_for_planning_mde']:,} players per arm**. We had **{p['n_per_arm_actual_min']:,}**, so the test was well powered for that effect (power {100*p['power_at_planning_mde_actual_n']:.0f}%).
* At the actual sample size the smallest effect we could reliably detect (80% power) was **{100*p['mde_at_actual_n_retention_7']:.2f} pp** on day-7 retention. A true effect smaller than that could be missed, but the observed effect ({pp(r7['diff_abs'])}) is above it.
* Detecting a change as small as 0.5 pp would have needed about {p['n_per_arm_needed_for_half_mde']:,} per arm.

## Data quality and caveats

* **Sample-ratio check (yellow flag).** The split is {100*srm['share_control']:.2f}% / {100-100*srm['share_control']:.2f}% instead of 50/50 (chi-square p = {srm['p_value']:.4f}). That does not trip the usual 0.001 alarm threshold used to invalidate a test, so I did not discard the experiment, but p < 0.01 is a modest imbalance that I cannot explain from this dataset. As a robustness check, re-running the day-7 test on 300 random subsamples with equal arm sizes gave a median difference of {pp(bal['median_diff'])} and p < 0.05 in {100*bal['share_p_below_0.05']:.0f}% of subsamples, so the conclusion does not hinge on the imbalance itself. If assignment logs are available, confirming why 789 more players landed in gate_40 should happen before any rollout decision is treated as final.
* **No clean pre-period.** Retention and rounds are measured after assignment, so I did not slice results by rounds played: that would condition on a post-treatment variable and bias the comparison.
* **No revenue data.** A gate later in the game could in principle raise monetisation. If so, that upside needs to be measured and weighed against about {abs(r7['diff_abs'])*100:.1f} pp lower day-7 retention.
* {q['retention7_without_retention1']:,} players are recorded as day-7 retained but not day-1 retained. That is plausible (they came back on day 7 but skipped day 1) and not treated as an error.
* One extreme outlier ({q['max_rounds']:,} rounds) was kept in the dataset. It affects only the mean-based round comparison, which is why rank-based and log-scale tests are reported.
* This is a single experiment on a public dataset. It shows that the later gate coincided with lower retention; it does not explain *why*, and I have not tested any mechanism.

## Suggested next steps

1. Keep the gate at level 30.
2. If design still wants a later gate, test intermediate placements (for example level 35) with monetisation tracked alongside retention.
3. Confirm the assignment mechanism behind the {100*srm['share_control']:.2f}/{100-100*srm['share_control']:.2f} split.

*Reproduce: `python analysis.py` (all numbers above are generated from `outputs/results.json`).*

![Retention by arm](../outputs/figures/retention_by_arm.png)
![Effect sizes](../outputs/figures/effect_sizes.png)
"""
    (ROOT / "reports" / "decision_memo.md").write_text(memo)


if __name__ == "__main__":
    main()
