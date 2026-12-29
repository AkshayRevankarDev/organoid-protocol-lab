"""Loading and design-matrix construction shared by the analysis modules."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.paths import DATA
from sim import protocol

NUISANCE = ["line", "batch", "plate", "matrix_lot", "operator", "passage"]


def load_runs(name: str = "runs.csv") -> pd.DataFrame:
    df = pd.read_csv(DATA / name)
    df["n_fail"] = df["n_organoids"] - df["n_pass"]
    return df


def design(df: pd.DataFrame) -> pd.DataFrame:
    """Protocol variables, unit scaled and centered on the design midpoint."""
    return protocol.center_frame(df)


def to_organoid_level(df: pd.DataFrame) -> pd.DataFrame:
    """One row per organoid. Needed for the mixed model and for showing what
    happens when organoids are treated as independent samples."""
    x = design(df)
    rows = []
    for i, row in df.iterrows():
        n_pass, n_fail = int(row["n_pass"]), int(row["n_fail"])
        base = {"run_id": row["run_id"], "line": row["line"], "batch": row["batch"],
                "plate": row["plate"], "matrix_lot": row["matrix_lot"],
                "operator": row["operator"], "passage": row["passage"]}
        base.update({k: float(x.loc[i, k]) for k in protocol.NAMES})
        for y, n in ((1, n_pass), (0, n_fail)):
            for _ in range(n):
                rows.append({**base, "passed": y})
    return pd.DataFrame(rows)


def weighted_brier(y_rate: np.ndarray, p_hat: np.ndarray, n: np.ndarray) -> float:
    return float(np.sum(n * (y_rate - p_hat) ** 2) / np.sum(n))


def weighted_mae(y_rate: np.ndarray, p_hat: np.ndarray, n: np.ndarray) -> float:
    return float(np.sum(n * np.abs(y_rate - p_hat)) / np.sum(n))


def binomial_logloss(n_pass: np.ndarray, n: np.ndarray, p_hat: np.ndarray) -> float:
    p = np.clip(p_hat, 1e-6, 1 - 1e-6)
    ll = n_pass * np.log(p) + (n - n_pass) * np.log(1 - p)
    return float(-ll.sum() / n.sum())
