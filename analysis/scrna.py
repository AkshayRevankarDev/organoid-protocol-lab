"""The 8 runs with single-cell data. Descriptive only, on purpose.

Eight runs is enough to describe composition and to check that it moves in the
direction the pass rate suggests. It is not enough to test 15 protocol variables
against composition, and this module says so with a number instead of a feeling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis.data import design, load_runs
from common.paths import DATA
from sim import protocol

STATES = ["cells_stem", "cells_progenitor", "cells_differentiated", "cells_stressed"]


def load() -> pd.DataFrame:
    sc = pd.read_csv(DATA / "scrna_composition.csv")
    runs = load_runs()
    return sc.merge(runs, on=["run_id", "line", "batch"], how="left")


def compositions(sc: pd.DataFrame) -> pd.DataFrame:
    frac = sc[STATES].div(sc["n_cells"], axis=0)
    frac.columns = [c.replace("cells_", "frac_") for c in STATES]
    return pd.concat([sc[["run_id", "line", "batch", "pass_rate"]], frac.round(4)], axis=1)


def clr(sc: pd.DataFrame) -> pd.DataFrame:
    """Centered log ratio. Compositions are not free to move independently, so
    raw fractions should not be correlated against anything directly."""
    x = sc[STATES].to_numpy(dtype=float) + 0.5
    x = x / x.sum(axis=1, keepdims=True)
    log = np.log(x)
    return pd.DataFrame(log - log.mean(axis=1, keepdims=True),
                        columns=[c.replace("cells_", "clr_") for c in STATES])


def composition_vs_pass_rate(sc: pd.DataFrame) -> pd.DataFrame:
    c = clr(sc)
    rows = []
    for col in c.columns:
        r = spearmanr(c[col], sc["pass_rate"])
        rows.append({"component": col, "spearman": round(float(r.statistic), 3),
                     "p_value": round(float(r.pvalue), 4)})
    return pd.DataFrame(rows)


def detectable_correlation(n: int, alpha: float = 0.05) -> float:
    """Smallest |Spearman rho| that would reach significance at this n.

    Uses the usual t approximation, rho * sqrt((n - 2) / (1 - rho^2)) ~ t(n - 2).
    """
    from scipy.stats import t

    tc = t.ppf(1 - alpha / 2, n - 2)
    return float(np.sqrt(tc**2 / (tc**2 + n - 2)))


def confounding_of_the_subset(sc: pd.DataFrame) -> dict:
    full = load_runs()
    return {
        "n_runs_with_scrna": int(len(sc)),
        "lines_covered": sorted(sc["line"].unique().tolist()),
        "batches_covered": sorted(sc["batch"].unique().tolist()),
        "batches_in_full_dataset": int(full["batch"].nunique()),
        "pass_rate_range_subset": [round(float(sc["pass_rate"].min()), 3),
                                   round(float(sc["pass_rate"].max()), 3)],
        "pass_rate_range_full": [round(float(full["pass_rate"].min()), 3),
                                 round(float(full["pass_rate"].max()), 3)],
        "min_detectable_spearman_at_n8": round(detectable_correlation(len(sc)), 3),
        "comparisons_if_all_variables_tested": len(protocol.NAMES) * len(STATES),
    }
