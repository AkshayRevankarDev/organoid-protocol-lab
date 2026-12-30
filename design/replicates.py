"""Noise floor, and what happens when technical replicates are counted as
biological ones.

Two experiments, both run on the simulator:

1. Noise floor. The same protocol repeated across days, matrix lots and
   operators. The spread of those repeats sets the smallest difference any
   screen can detect.
2. Pseudo-replication. Two arms given the identical protocol, so every
   difference found is a false positive. Testing organoids as independent and
   testing runs as independent give very different false positive rates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from design.lab import Lab, reference_settings


def noise_floor(n_repeats: int = 18, seed: int = 101) -> dict:
    """Repeat one protocol across days, lots and operators."""
    cond = reference_settings()
    lab = Lab(seed=seed)
    frames = [lab.run_batch([cond] * 3, label=f"noise_day{d}") for d in range(n_repeats // 3)]
    df = pd.concat(frames, ignore_index=True)

    sd_total = float(df["pass_rate"].std(ddof=1))
    within = df.groupby("batch")["pass_rate"].std(ddof=1).mean()
    between = float(df.groupby("batch")["pass_rate"].mean().std(ddof=1))
    p_bar = float(df["pass_rate"].mean())
    binomial_sd = float(np.sqrt(p_bar * (1 - p_bar) / df["n_organoids"].iloc[0]))
    return {
        "runs": int(len(df)), "days": int(df["batch"].nunique()),
        "lots": sorted(df["matrix_lot"].unique().tolist()),
        "operators": sorted(df["operator"].unique().tolist()),
        "mean_pass_rate": round(p_bar, 3),
        "sd_across_all_runs": round(sd_total, 4),
        "sd_within_a_day": round(float(within), 4),
        "sd_between_days": round(between, 4),
        "sd_from_organoid_counting_alone": round(binomial_sd, 4),
        "data": df,
    }


def minimum_detectable_effect(sd: float, alpha: float = 0.05, power: float = 0.8) -> pd.DataFrame:
    """Two-sample comparison of pass rates, runs as the unit."""
    rows = []
    for n in (3, 4, 6, 8, 12):
        tcrit = stats.t.ppf(1 - alpha / 2, 2 * n - 2)
        tpow = stats.t.ppf(power, 2 * n - 2)
        rows.append({"runs_per_arm": n,
                     "min_detectable_difference_in_pass_rate":
                         round(float((tcrit + tpow) * sd * np.sqrt(2.0 / n)), 3)})
    return pd.DataFrame(rows)


def pseudo_replication(n_sim: int = 400, runs_per_arm: int = 6,
                       technical_replicates: int = 3, seed: int = 202) -> dict:
    """Both arms get the identical protocol, so every rejection is a false one.

    Five ways of analysing the same null experiment:
      1. arms on separate days, organoid counts pooled and tested
      2. arms on separate days, run-level pass rates tested
      3. arms interleaved on one plate-day, run-level pass rates tested unpaired
      4. the same interleaved experiment, paired by cell line
      5. each well re-imaged three times and every image counted as a run
    """
    cond = reference_settings()
    gen = np.random.default_rng(seed)

    counts = {"organoids_pooled_separate_days": 0, "runs_separate_days": 0,
              "runs_interleaved_same_day": 0, "runs_interleaved_paired_by_line": 0,
              "technical_as_biological": 0}
    for _ in range(n_sim):
        # Arms run on different days: the arm is confounded with the plate day.
        lab = Lab(seed=int(gen.integers(1 << 30)), organoids_per_condition=48)
        a = lab.run_batch([cond] * runs_per_arm, label="A")
        b = lab.run_batch([cond] * runs_per_arm, label="B")

        table = np.array([[a["n_pass"].sum(), a["n_organoids"].sum() - a["n_pass"].sum()],
                          [b["n_pass"].sum(), b["n_organoids"].sum() - b["n_pass"].sum()]])
        p_org = (float(stats.fisher_exact(table)[1]) if table.min() == 0
                 else float(stats.chi2_contingency(table)[1]))
        counts["organoids_pooled_separate_days"] += p_org < 0.05
        counts["runs_separate_days"] += (
            stats.ttest_ind(a["pass_rate"], b["pass_rate"]).pvalue < 0.05)

        # Same arms, interleaved on one plate-day, so the day cancels.
        lab2 = Lab(seed=int(gen.integers(1 << 30)), organoids_per_condition=48)
        both = lab2.run_batch([cond] * (2 * runs_per_arm), label="interleaved")
        both["arm"] = ["A" if i % 2 == 0 else "B" for i in range(len(both))]
        counts["runs_interleaved_same_day"] += (
            stats.ttest_ind(both.loc[both["arm"] == "A", "pass_rate"],
                            both.loc[both["arm"] == "B", "pass_rate"]).pvalue < 0.05)

        # Same interleaved experiment, paired by cell line.
        pair = both.pivot_table(index="line", columns="arm", values="pass_rate", aggfunc="mean")
        if len(pair) > 1:
            counts["runs_interleaved_paired_by_line"] += (
                stats.ttest_rel(pair["A"], pair["B"]).pvalue < 0.05)

        # Technical replicates of the interleaved experiment counted as runs.
        tech = {}
        for arm in ("A", "B"):
            base = both.loc[both["arm"] == arm, "pass_rate"].to_numpy()
            noise = gen.normal(0, 0.01, (len(base), technical_replicates))
            tech[arm] = np.clip(base[:, None] + noise, 0, 1).ravel()
        counts["technical_as_biological"] += (
            stats.ttest_ind(tech["A"], tech["B"]).pvalue < 0.05)

    out = {"simulations": n_sim, "runs_per_arm": runs_per_arm,
           "technical_replicates_per_run": technical_replicates,
           "nominal_alpha": 0.05}
    out.update({f"false_positive_rate_{k}": round(v / n_sim, 3) for k, v in counts.items()})
    return out
