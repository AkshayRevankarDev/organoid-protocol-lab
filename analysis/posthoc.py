"""Prospective test: fit on the 40 runs, predict 12 runs generated afterwards.

The held-out runs use new protocol variants, new batches, later passages and one
cell line that does not appear in the training data at all. This is the only
number in the repository that says anything about prediction, as opposed to fit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis import models, validation
from analysis.data import binomial_logloss, load_runs, weighted_brier, weighted_mae
from analysis.mixed import fit_mixed


def _scores(df: pd.DataFrame, p: np.ndarray) -> dict:
    n = df["n_organoids"].to_numpy()
    y = df["pass_rate"].to_numpy()
    return {
        "n_runs": int(len(df)),
        "brier": round(weighted_brier(y, p, n), 4),
        "mae_pass_rate": round(weighted_mae(y, p, n), 4),
        "logloss": round(binomial_logloss(df["n_pass"].to_numpy(), n, p), 4),
    }


def run(spec_names: list[str] | None = None) -> pd.DataFrame:
    train = load_runs("runs.csv")
    future = load_runs("posthoc_runs.csv")
    seen_lines = set(train["line"])
    future = future.assign(line_seen=future["line"].isin(seen_lines))

    rows = []
    for name in spec_names or ["intercept_only", "ridge_linear", "ridge_quadratic",
                               "ridge_quadratic_adjusted", "lasso_linear"]:
        spec = models.SPECS[name]
        a = validation.select_alpha(spec, train)
        f = models.fit(spec, train, alpha=a)
        p = f.predict(future)
        for label, sub in (("all", future), ("seen_lines", future[future["line_seen"]]),
                           ("new_line", future[~future["line_seen"]])):
            if len(sub) == 0:
                continue
            rows.append({"model": name, "subset": label,
                         **_scores(sub, p[sub.index.to_numpy()])})

    m = fit_mixed(train)
    p = m.predict(future.assign(line=future["line"].where(future["line"].isin(seen_lines), "UNSEEN"),
                                batch="UNSEEN"))
    for label, sub in (("all", future), ("seen_lines", future[future["line_seen"]]),
                       ("new_line", future[~future["line_seen"]])):
        if len(sub) == 0:
            continue
        rows.append({"model": "mixed_line_batch", "subset": label,
                     **_scores(sub, p[sub.index.to_numpy()])})

    return pd.DataFrame(rows)


def baseline_spread(future: pd.DataFrame) -> dict:
    """What a model has to beat: the spread of the held-out pass rates themselves."""
    return {
        "mean_pass_rate": round(float(future["pass_rate"].mean()), 3),
        "sd_pass_rate": round(float(future["pass_rate"].std(ddof=1)), 3),
        "range": [round(float(future["pass_rate"].min()), 3),
                  round(float(future["pass_rate"].max()), 3)],
    }
