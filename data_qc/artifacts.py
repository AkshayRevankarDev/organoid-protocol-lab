"""Inject known artifacts into a copy of the data, so detectors can be scored.

Four artifacts, each one something that has a specific signature in the data:

edge effect     wells on the outside of the plate dry faster and pass less
mislabelled line one run's line label is wrong
protocol drift  the assay slides over calendar time while the protocol is fixed
bad matrix lot  one lot of matrix gives a lower pass rate than the others

The well-level table is built here rather than in sim/, because the historical
40 runs were recorded only at run level. It assumes the historical plates used
all 96 wells, which is the habit module 4 recommends dropping.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.paths import DATA

ROWS = list("ABCDEFGH")
COLS = list(range(1, 13))
WELLS = [f"{r}{c}" for r in ROWS for c in COLS]
WELLS_PER_RUN = 6


def is_edge(well: str) -> bool:
    return well[0] in (ROWS[0], ROWS[-1]) or int(well[1:]) in (COLS[0], COLS[-1])


def well_level(runs: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Split each run's organoids across six wells on a 96-well plate."""
    gen = np.random.default_rng(seed)
    rows = []
    for _, run in runs.iterrows():
        wells = gen.choice(WELLS, size=WELLS_PER_RUN, replace=False)
        n_per = np.full(WELLS_PER_RUN, int(run["n_organoids"]) // WELLS_PER_RUN)
        n_per[: int(run["n_organoids"]) % WELLS_PER_RUN] += 1
        p = float(run["pass_rate"])
        for well, n in zip(wells, n_per):
            rows.append({"run_id": run["run_id"], "line": run["line"],
                         "batch": run["batch"], "matrix_lot": run["matrix_lot"],
                         "well": str(well), "edge": is_edge(str(well)),
                         "n_organoids": int(n),
                         "n_pass": int(gen.binomial(int(n), min(max(p, 0.0), 1.0)))})
    df = pd.DataFrame(rows)
    df["pass_rate"] = df["n_pass"] / df["n_organoids"]
    return df


def inject_edge_effect(wells: pd.DataFrame, odds_ratio: float, seed: int) -> pd.DataFrame:
    """Multiply the odds of passing in edge wells by odds_ratio, then resample."""
    gen = np.random.default_rng(seed)
    out = wells.copy()
    p = np.clip(out["pass_rate"].to_numpy(), 1e-4, 1 - 1e-4)
    odds = p / (1 - p)
    odds = np.where(out["edge"].to_numpy(), odds * odds_ratio, odds)
    p_new = odds / (1 + odds)
    out["n_pass"] = gen.binomial(out["n_organoids"].to_numpy(), p_new)
    out["pass_rate"] = out["n_pass"] / out["n_organoids"]
    return out


def inject_mislabel(runs: pd.DataFrame, seed: int, n_runs: int = 1) -> tuple[pd.DataFrame, list[str]]:
    """Swap the line label on one run for a different line."""
    gen = np.random.default_rng(seed)
    out = runs.copy()
    picked = list(gen.choice(out["run_id"].to_numpy(), size=n_runs, replace=False))
    lines = sorted(out["line"].unique())
    for run_id in picked:
        current = out.loc[out["run_id"] == run_id, "line"].iloc[0]
        other = [l for l in lines if l != current]
        out.loc[out["run_id"] == run_id, "line"] = str(gen.choice(other))
    return out, [str(r) for r in picked]


def inject_drift(runs: pd.DataFrame, per_batch_logit: float, seed: int) -> pd.DataFrame:
    """Add a steady slide in pass rate across batch order, protocol unchanged."""
    gen = np.random.default_rng(seed)
    out = runs.copy()
    order = out["batch"].str.slice(1).astype(int)
    order = order - order.min()
    p = np.clip(out["pass_rate"].to_numpy(), 1e-4, 1 - 1e-4)
    logit = np.log(p / (1 - p)) + per_batch_logit * order.to_numpy()
    p_new = 1.0 / (1.0 + np.exp(-logit))
    out["n_pass"] = gen.binomial(out["n_organoids"].to_numpy(), p_new)
    out["pass_rate"] = out["n_pass"] / out["n_organoids"]
    return out


def inject_bad_lot(runs: pd.DataFrame, lot: str, shift_logit: float, seed: int) -> pd.DataFrame:
    gen = np.random.default_rng(seed)
    out = runs.copy()
    p = np.clip(out["pass_rate"].to_numpy(), 1e-4, 1 - 1e-4)
    logit = np.log(p / (1 - p)) + np.where(out["matrix_lot"].to_numpy() == lot, shift_logit, 0.0)
    p_new = 1.0 / (1.0 + np.exp(-logit))
    out["n_pass"] = gen.binomial(out["n_organoids"].to_numpy(), p_new)
    out["pass_rate"] = out["n_pass"] / out["n_organoids"]
    return out


def load_historical() -> pd.DataFrame:
    """The 40 runs as recorded. These already contain real batch, lot, operator
    and passage structure, so they are not a clean control for scoring."""
    df = pd.read_csv(DATA / "runs.csv")
    df["n_fail"] = df["n_organoids"] - df["n_pass"]
    return df


def nuisance_free(seed: int) -> pd.DataFrame:
    """A control dataset with the same protocol settings and donor biology but
    no batch, plate, lot, operator or passage effect.

    Built from the hidden truth, and used only to score the detectors. Scoring a
    detector against the historical runs would charge it with false alarms for
    finding the lot effect that is genuinely in that data.
    """
    import json

    from sim import core, protocol

    gt = json.loads((DATA / "ground_truth.json").read_text())
    line_fx = {r["line"]: r for r in gt["line_effects"]}
    gen = np.random.default_rng(seed)
    df = pd.read_csv(DATA / "runs.csv")
    logit = []
    for _, row in df.iterrows():
        q = core.quality_score({v: row[v] for v in protocol.NAMES})
        fx = line_fx[row["line"]]
        wnt_c = protocol.VAR["wnt_dose"].to_unit(row["wnt_dose"]) - 0.5
        logit.append(gt["alpha"] * (q - gt["q50"])
                     + fx["line_intercept"] + fx["line_wnt_sens"] * wnt_c)
    p = 1.0 / (1.0 + np.exp(-np.asarray(logit)))
    out = df.copy()
    out["n_pass"] = gen.binomial(out["n_organoids"].to_numpy(), p)
    out["pass_rate"] = out["n_pass"] / out["n_organoids"]
    out["n_fail"] = out["n_organoids"] - out["n_pass"]
    return out
