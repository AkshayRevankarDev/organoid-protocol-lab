"""Variable importance with uncertainty, and grading against the hidden truth.

Bootstrap resampling is done over runs, not over organoids. Organoids inside a
run share a donor, a batch, a plate and a matrix lot, so resampling them would
treat technical replicates as independent evidence and shrink the intervals to
something the data does not support.

Importance is reported on the same scale as the ground truth in
data/ground_truth.json: the change in logit(pass rate) when a variable moves
from the 25th to the 75th percentile of its range.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis import models
from common.paths import DATA, rng

IQR_STEP = 0.5  # on the centered unit scale, 25th to 75th percentile is 0.5


def _iqr_effects(fitted: models.Fitted) -> pd.Series:
    """Linear terms only. A symmetric 25th to 75th contrast cancels the squared
    term exactly, so this is comparable to the Morris ground truth."""
    coef = fitted.coefficients()
    linear = coef[[c for c in coef.index if not c.endswith("^2")]]
    return linear * IQR_STEP


def bootstrap_importance(df: pd.DataFrame, spec: models.Spec, alpha: float,
                         n_boot: int = 500, seed_stream: int = 11) -> pd.DataFrame:
    gen = rng(seed_stream)
    point = _iqr_effects(models.fit(spec, df, alpha=alpha))
    draws = []
    for _ in range(n_boot):
        idx = gen.integers(0, len(df), len(df))
        sample = df.iloc[idx].reset_index(drop=True)
        if sample["n_pass"].sum() in (0, sample["n_organoids"].sum()):
            continue
        try:
            draws.append(_iqr_effects(models.fit(spec, sample, alpha=alpha)))
        except Exception:
            continue
    d = pd.DataFrame(draws)
    out = pd.DataFrame({
        "variable": point.index,
        "effect": point.to_numpy(),
        "lo95": d.quantile(0.025).reindex(point.index).to_numpy(),
        "hi95": d.quantile(0.975).reindex(point.index).to_numpy(),
        "sd": d.std(ddof=1).reindex(point.index).to_numpy(),
    })
    out["excludes_zero"] = (out["lo95"] > 0) | (out["hi95"] < 0)
    out["n_bootstraps"] = len(d)
    return out.sort_values("effect", key=np.abs, ascending=False).reset_index(drop=True)


def curvature(fitted: models.Fitted) -> pd.DataFrame:
    coef = fitted.coefficients()
    sq = coef[[c for c in coef.index if c.endswith("^2")]]
    return pd.DataFrame({"variable": [c[:-2] for c in sq.index], "quadratic_coef": sq.to_numpy()})


def grade_against_truth(imp: pd.DataFrame) -> dict:
    gt = json.loads((DATA / "ground_truth.json").read_text())
    truth = pd.DataFrame(gt["true_importance"]).T
    labels = pd.Series(gt["driver_labels"])
    merged = imp.set_index("variable").join(truth).join(labels.rename("label"))

    rho = spearmanr(merged["effect"].abs(), merged["mu_star"]).statistic
    sign_ok = merged.loc[labels[labels != "inert"].index]
    sign_agree = float((np.sign(sign_ok["effect"]) == np.sign(sign_ok["mu"])).mean())

    flagged = set(merged.index[merged["excludes_zero"]])
    drivers = set(labels[labels == "driver"].index)
    inert = set(labels[labels == "inert"].index)
    return {
        "spearman_rank_vs_truth": round(float(rho), 3),
        "sign_agreement_on_non_inert": round(sign_agree, 3),
        "drivers_recovered": sorted(drivers & flagged),
        "drivers_missed": sorted(drivers - flagged),
        "inert_variables_falsely_flagged": sorted(inert & flagged),
        "n_flagged": len(flagged),
        "mean_abs_error_logit": round(float((merged["effect"] - merged["mu"]).abs().mean()), 3),
        "table": merged.reset_index(),
    }
