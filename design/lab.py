"""A simulated lab that executes proposed conditions under the same nuisance
structure as the 40 historical runs.

Every call costs one simulated differentiation run. The optimisers below are
charged for every run they ask for, which is the only honest way to compare a
sequential method against a one-shot design.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common.paths import DATA
from sim import core, generate, protocol

GT = json.loads((DATA / "ground_truth.json").read_text())
ALPHA = GT["alpha"]
Q50 = GT["q50"]


def true_pass_rate(settings: dict) -> float:
    """Population-level pass rate with no donor, batch, lot or operator effect.

    This is the quantity an optimiser is really chasing. It is available here
    only because this is a simulation; the lab never sees it.
    """
    q = core.quality_score(settings)
    return float(1.0 / (1.0 + np.exp(-ALPHA * (q - Q50))))


class Lab:
    """Executes batches of conditions. One batch is one differentiation day."""

    def __init__(self, seed: int, lines=("LINE_A", "LINE_B", "LINE_C"),
                 organoids_per_condition: int = 48):
        self.gen = np.random.default_rng(seed)
        self.lines = list(lines)
        self.n_org = organoids_per_condition
        self.line_intercept = {l: self.gen.normal(0.0, 0.55) for l in self.lines}
        self.line_wnt_sens = {l: self.gen.normal(0.0, 0.70) for l in self.lines}
        self.lots = list(generate.LOTS)
        self.batch_count = 0
        self.runs_used = 0
        self.log: list[dict] = []

    def run_batch(self, conditions: list[dict], label: str = "") -> pd.DataFrame:
        """One plate-day. Returns observed counts per condition."""
        batch = f"X{self.batch_count:02d}"
        self.batch_count += 1
        batch_fx = self.gen.normal(0.0, generate.SD_BATCH)
        lot = self.lots[self.batch_count % len(self.lots)]
        operator = generate.OPERATORS[self.batch_count % len(generate.OPERATORS)]
        rows = []
        for i, cond in enumerate(conditions):
            line = self.lines[i % len(self.lines)]
            wnt_c = protocol.VAR["wnt_dose"].to_unit(cond["wnt_dose"]) - 0.5
            plate_fx = self.gen.normal(0.0, generate.SD_PLATE)
            q = core.quality_score(cond)
            logit = (ALPHA * (q - Q50)
                     + self.line_intercept[line]
                     + self.line_wnt_sens[line] * wnt_c
                     + batch_fx + plate_fx
                     + generate.LOT_EFFECT[lot]
                     + generate.OPERATOR_EFFECT[operator])
            p = 1.0 / (1.0 + np.exp(-logit))
            n_pass = int(self.gen.binomial(self.n_org, p))
            self.runs_used += 1
            rows.append({**cond, "label": label, "batch": batch, "line": line,
                         "matrix_lot": lot, "operator": operator,
                         "n_organoids": self.n_org, "n_pass": n_pass,
                         "pass_rate": n_pass / self.n_org,
                         "true_pass_rate": true_pass_rate(cond),
                         "run_index": self.runs_used})
        df = pd.DataFrame(rows)
        self.log.append({"batch": batch, "label": label, "n_conditions": len(conditions)})
        return df


def baseline_settings() -> dict:
    """Best historical run, used to hold the variables that are not optimised."""
    runs = pd.read_csv(DATA / "runs.csv")
    best = runs.sort_values("pass_rate", ascending=False).iloc[0]
    return {v: float(best[v]) for v in protocol.NAMES}


def reference_settings(target_rate: float = 0.5) -> dict:
    """A historical run near the middle of the pass-rate range.

    The noise-floor study uses this rather than the best run, because a protocol
    that already passes almost everything cannot show how variable the assay is.
    """
    runs = pd.read_csv(DATA / "runs.csv")
    row = runs.iloc[(runs["pass_rate"] - target_rate).abs().argmin()]
    return {v: float(row[v]) for v in protocol.NAMES}


def space_optimum(space: list[str], fixed: dict, n_grid: int = 3000,
                  n_polish: int = 6, seed: int = 7) -> tuple[float, dict]:
    """Best achievable true pass rate inside a search space.

    Random search followed by local polishing from the best starts. Used only to
    compute regret, which is why it is allowed to call the simulator directly.
    Without the polishing step a lucky optimiser can beat the reference and
    produce a negative regret.
    """
    from scipy.optimize import minimize

    gen = np.random.default_rng(seed)
    u = gen.random((n_grid, len(space)))

    def value(unit_vec) -> float:
        cond = dict(fixed)
        for name, x in zip(space, np.clip(unit_vec, 0.0, 1.0)):
            cond[name] = float(protocol.VAR[name].from_unit(float(x)))
        return true_pass_rate(cond)

    vals = np.array([value(row) for row in u])
    order = np.argsort(vals)[::-1]
    best_u, best_val = u[order[0]], float(vals[order[0]])
    for i in order[:n_polish]:
        res = minimize(lambda z: -value(z), u[i], method="Nelder-Mead",
                       options={"xatol": 1e-3, "fatol": 1e-6, "maxiter": 400})
        if -res.fun > best_val:
            best_val, best_u = float(-res.fun), res.x
    cond = dict(fixed)
    for name, x in zip(space, np.clip(best_u, 0.0, 1.0)):
        cond[name] = float(protocol.VAR[name].from_unit(float(x)))
    return best_val, cond
