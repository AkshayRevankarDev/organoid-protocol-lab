"""Hybrid model: the fitted ODE supplies one feature, a penalised regression
corrects whatever it gets wrong.

The mechanistic feature is the quality score the fitted ODE predicts for a run's
protocol settings. The ODE parameters come from the time courses in module 3 and
never see a pass rate, so the feature is not fitted to the outcome it predicts.

One caveat matters more than the numbers: the simulator that produced the data
and the model being fitted are the same equations. This is therefore the best
case a mechanistic model can have, and a real project would not get it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis import models
from common.paths import DATA
from mech import fitting as F
from sim import core, protocol

FEATURE_FILE = DATA / "mech_feature.csv"


def build_feature(theta_hat: np.ndarray) -> pd.DataFrame:
    """Quality predicted by the fitted ODE for every run in both datasets."""
    k = F.kinetics_from(theta_hat)
    rows = []
    for name in ("runs.csv", "posthoc_runs.csv"):
        df = pd.read_csv(DATA / name)
        for _, row in df.iterrows():
            p = {v: row[v] for v in protocol.NAMES}
            rows.append({"run_id": row["run_id"], "source": name,
                         "q_fitted": core.quality_score(p, k),
                         "q_truth_params": core.quality_score(p)})
    out = pd.DataFrame(rows)
    out.to_csv(FEATURE_FILE, index=False)
    return out


def _lookup() -> dict:
    feat = pd.read_csv(FEATURE_FILE)
    return dict(zip(feat["run_id"], feat["q_fitted"]))


def make_specs() -> dict[str, models.Spec]:
    table = _lookup()
    mean_q = float(np.mean(list(table.values())))
    sd_q = float(np.std(list(table.values()))) or 1.0

    def mech_feature(df: pd.DataFrame) -> pd.Series:
        q = df["run_id"].map(table)
        if q.isna().any():
            raise KeyError("mechanistic feature missing for some runs")
        return (q - mean_q) / sd_q

    def feat_mech(x: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"q_mech": mech_feature(df).to_numpy()}, index=x.index)

    def feat_hybrid(x: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        out = x.copy()
        out["q_mech"] = mech_feature(df).to_numpy()
        return out

    return {
        "mechanistic_only": models.Spec("mechanistic_only", feat_mech, "ridge",
                                        models.ALPHA_GRID,
                                        "one feature: quality predicted by the fitted ODE"),
        "hybrid_mech_plus_ml": models.Spec("hybrid_mech_plus_ml", feat_hybrid, "ridge",
                                           models.ALPHA_GRID,
                                           "ODE feature plus the 15 protocol variables"),
    }
