"""Detectors for the four artifacts, each returning a decision and a statistic.

Every detector works from the protocol-adjusted residual where it can, because
an artifact and a real protocol effect look the same until the protocol is
accounted for.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from analysis import models
from analysis.data import design

ALPHA = 0.05


def _residual_logit(df: pd.DataFrame, alpha: float = 0.02) -> np.ndarray:
    """Observed minus predicted on the logit scale, from a protocol-only model."""
    spec = models.SPECS["ridge_quadratic"]
    fitted = models.fit(spec, df, alpha=alpha)
    p_hat = np.clip(fitted.predict(df), 1e-4, 1 - 1e-4)
    p_obs = np.clip((df["n_pass"].to_numpy() + 0.5) / (df["n_organoids"].to_numpy() + 1.0),
                    1e-4, 1 - 1e-4)
    return np.log(p_obs / (1 - p_obs)) - np.log(p_hat / (1 - p_hat))


def detect_edge_effect(wells: pd.DataFrame) -> dict:
    """Compare edge and interior wells inside each run, then combine.

    Comparing edge against interior across the whole plate set would confound the
    plate position with whatever run the well belonged to, so the comparison is
    made within a run and the per-run differences are tested against zero.
    """
    diffs = []
    for run_id, grp in wells.groupby("run_id"):
        edge = grp.loc[grp["edge"], "pass_rate"]
        inner = grp.loc[~grp["edge"], "pass_rate"]
        if len(edge) and len(inner):
            diffs.append(float(edge.mean() - inner.mean()))
    if len(diffs) < 5:
        return {"detected": False, "reason": "too few runs with both edge and interior wells",
                "n_runs_usable": len(diffs)}
    t = stats.ttest_1samp(diffs, 0.0)
    return {"detected": bool(t.pvalue < ALPHA and np.mean(diffs) < 0),
            "mean_edge_minus_interior": round(float(np.mean(diffs)), 4),
            "p_value": round(float(t.pvalue), 5),
            "n_runs_usable": len(diffs)}


def detect_mislabel(df: pd.DataFrame) -> dict:
    """Flag a run whose protocol-adjusted residual is far from its own line's
    residuals and close to another line's."""
    resid = _residual_logit(df)
    work = df[["run_id", "line"]].copy()
    work["resid"] = resid
    line_mean = work.groupby("line")["resid"].mean()
    line_sd = work.groupby("line")["resid"].std(ddof=1).replace(0, np.nan)
    pooled_sd = float(work["resid"].std(ddof=1))

    scores = []
    for _, row in work.iterrows():
        own = abs(row["resid"] - line_mean[row["line"]]) / (line_sd.get(row["line"], pooled_sd) or pooled_sd)
        others = {l: abs(row["resid"] - line_mean[l]) / pooled_sd
                  for l in line_mean.index if l != row["line"]}
        best_other = min(others, key=others.get)
        scores.append({"run_id": row["run_id"], "line": row["line"],
                       "z_own_line": own, "best_other_line": best_other,
                       "z_best_other": others[best_other],
                       "margin": own - others[best_other]})
    table = pd.DataFrame(scores).sort_values("margin", ascending=False)
    top = table.iloc[0]
    return {"detected": bool(top["margin"] > 1.0 and top["z_own_line"] > 1.5),
            "flagged_run": str(top["run_id"]),
            "margin": round(float(top["margin"]), 3),
            "z_own_line": round(float(top["z_own_line"]), 3),
            "table": table}


def detect_drift(df: pd.DataFrame) -> dict:
    """Trend in the protocol-adjusted residual against batch order."""
    resid = _residual_logit(df)
    order = df["batch"].str.slice(1).astype(int).to_numpy()
    batch_mean = pd.Series(resid).groupby(order).mean()
    r = stats.spearmanr(batch_mean.index, batch_mean.to_numpy())
    slope = stats.linregress(order, resid)
    # CUSUM on batch means, standardised, for the chart.
    z = (batch_mean - batch_mean.mean()) / (batch_mean.std(ddof=1) or 1.0)
    cusum = z.cumsum()
    return {"detected": bool(slope.pvalue < ALPHA),
            "slope_logit_per_batch": round(float(slope.slope), 4),
            "p_value": round(float(slope.pvalue), 5),
            "spearman_batch_means": round(float(r.statistic), 3),
            "max_abs_cusum": round(float(cusum.abs().max()), 3),
            "cusum": cusum}


def detect_bad_lot(df: pd.DataFrame) -> dict:
    """Lot-wise protocol-adjusted residuals, each lot against the rest.

    Lot is heavily confounded with batch in this dataset, so a hit here is a
    reason to go and look, not an attribution.
    """
    resid = _residual_logit(df)
    work = df[["run_id", "matrix_lot", "batch"]].copy()
    work["resid"] = resid
    rows = []
    for lot, grp in work.groupby("matrix_lot"):
        rest = work[work["matrix_lot"] != lot]["resid"]
        if len(grp) < 3 or len(rest) < 3:
            continue
        t = stats.ttest_ind(grp["resid"], rest, equal_var=False)
        rows.append({"matrix_lot": lot, "n_runs": len(grp),
                     "mean_residual": round(float(grp["resid"].mean()), 3),
                     "p_value": round(float(t.pvalue), 5),
                     "n_batches": int(grp["batch"].nunique())})
    table = pd.DataFrame(rows).sort_values("mean_residual")
    if table.empty:
        return {"detected": False, "table": table}
    worst = table.iloc[0]
    return {"detected": bool(worst["p_value"] < ALPHA and worst["mean_residual"] < 0),
            "flagged_lot": str(worst["matrix_lot"]),
            "mean_residual": float(worst["mean_residual"]),
            "p_value": float(worst["p_value"]),
            "table": table}
