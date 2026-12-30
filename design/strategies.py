"""Three ways to spend 40 runs: random, a fractional factorial run in blocks, and
sequential Bayesian optimisation.

All three are charged the same budget and run through the same simulated lab, in
batches of 8 conditions, which is what fits on one plate once edge wells are
dropped and controls are placed.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from pyDOE3 import fracfact

from design.lab import Lab, true_pass_rate
from sim import protocol

# One thread per worker process: compare() already runs seeds in parallel.
torch.set_num_threads(1)

BATCH_SIZE = 8
N_ROUNDS = 5
TURNAROUND_DAYS = 14


def _to_settings(unit_row: np.ndarray, space: list[str], fixed: dict) -> dict:
    cond = dict(fixed)
    for name, u in zip(space, unit_row):
        cond[name] = float(protocol.VAR[name].from_unit(float(np.clip(u, 0.0, 1.0))))
    return cond


# ------------------------------------------------------------------ random ---

def run_random(space, fixed, seed) -> pd.DataFrame:
    lab = Lab(seed=seed)
    gen = np.random.default_rng(seed + 10_000)
    out = []
    for r in range(N_ROUNDS):
        u = gen.random((BATCH_SIZE, len(space)))
        conds = [_to_settings(row, space, fixed) for row in u]
        d = lab.run_batch(conds, label=f"random_r{r}")
        d["round"] = r
        out.append(d)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------- doe ---

def factorial_design(n_factors: int, n_runs: int, seed: int) -> np.ndarray:
    """Half-fraction two-level factorial in the unit cube, plus centre points, in
    random order so each plate gets a random block. Falls back to a random Latin design if the
    generator string does not fit the number of factors."""
    gens = {4: "a b c abc", 5: "a b c d abcd", 6: "a b c d e abcde",
            7: "a b c d e f abcdef"}
    if n_factors in gens:
        d = fracfact(gens[n_factors])
        u = (d + 1.0) / 2.0  # -1, +1 to 0, 1
    else:
        u = np.random.default_rng(seed).random((n_runs, n_factors))
    gen = np.random.default_rng(seed)
    if len(u) > n_runs:
        keep = gen.choice(len(u), n_runs - BATCH_SIZE, replace=False)
        u = u[keep]
    centre = np.full((n_runs - len(u), n_factors), 0.5)
    # Centre points are jittered slightly so they are not all the same condition.
    centre = np.clip(centre + gen.normal(0, 0.06, centre.shape), 0, 1)
    u = np.vstack([u, centre])
    return u[gen.permutation(len(u))]


def run_doe(space, fixed, seed) -> pd.DataFrame:
    lab = Lab(seed=seed)
    u = factorial_design(len(space), BATCH_SIZE * N_ROUNDS, seed)
    out = []
    for r in range(N_ROUNDS):
        block = u[r * BATCH_SIZE:(r + 1) * BATCH_SIZE]
        conds = [_to_settings(row, space, fixed) for row in block]
        d = lab.run_batch(conds, label=f"doe_r{r}")
        d["round"] = r
        out.append(d)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------- bo ---

def _logit(p: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Logit with a continuity correction, so 0 and 1 are usable observations."""
    p_adj = (p * n + 0.5) / (n + 1.0)
    return np.log(p_adj / (1.0 - p_adj))


def run_bo(space, fixed, seed, n_init: int = BATCH_SIZE) -> pd.DataFrame:
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood

    torch.manual_seed(seed)
    lab = Lab(seed=seed)
    gen = np.random.default_rng(seed + 20_000)
    bounds = torch.stack([torch.zeros(len(space)), torch.ones(len(space))]).double()

    u = gen.random((n_init, len(space)))
    conds = [_to_settings(row, space, fixed) for row in u]
    d = lab.run_batch(conds, label="bo_r0")
    d["round"] = 0
    frames = [d]
    train_x = torch.tensor(u, dtype=torch.double)

    for r in range(1, N_ROUNDS):
        obs = pd.concat(frames, ignore_index=True)
        y = _logit(obs["pass_rate"].to_numpy(), obs["n_organoids"].to_numpy())
        train_y = torch.tensor(y, dtype=torch.double).unsqueeze(-1)
        train_y = (train_y - train_y.mean()) / (train_y.std() + 1e-8)
        model = SingleTaskGP(train_x, train_y)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        acqf = qLogNoisyExpectedImprovement(model=model, X_baseline=train_x)
        cand, _ = optimize_acqf(acqf, bounds=bounds, q=BATCH_SIZE,
                                num_restarts=8, raw_samples=128,
                                options={"batch_limit": 4, "maxiter": 120})
        u_new = cand.detach().numpy()
        conds = [_to_settings(row, space, fixed) for row in u_new]
        d = lab.run_batch(conds, label=f"bo_r{r}")
        d["round"] = r
        frames.append(d)
        train_x = torch.cat([train_x, cand.detach().double()], dim=0)
    return pd.concat(frames, ignore_index=True)


# ------------------------------------------------------------------ regret ---

METHODS = {"random": run_random, "doe": run_doe, "bayesopt": run_bo}


def regret_curve(df: pd.DataFrame, optimum: float) -> pd.DataFrame:
    """Simple regret after each round, measured on the true pass rate of the
    best condition tried so far. The lab never sees this column.

    pick_regret is the same thing for the condition with the best observed pass
    rate, which is the one a lab would actually carry forward.
    """
    rows = []
    best = -np.inf
    for r in sorted(df["round"].unique()):
        best = max(best, float(df.loc[df["round"] <= r, "true_pass_rate"].max()))
        pick = df.loc[df.loc[df["round"] <= r, "pass_rate"].idxmax(), "true_pass_rate"]
        rows.append({"round": int(r), "runs_used": int((df["round"] <= r).sum()),
                     "days_elapsed": int((r + 1) * TURNAROUND_DAYS),
                     "best_true_pass_rate": best, "regret": optimum - best,
                     "pick_regret": optimum - float(pick)})
    return pd.DataFrame(rows)


def _one_seed(name: str, space: list[str], fixed: dict, optimum: float, seed: int) -> pd.DataFrame:
    curve = regret_curve(METHODS[name](space, fixed, seed), optimum)
    return curve.assign(method=name, seed=seed)


def compare(space: list[str], fixed: dict, optimum: float, seeds: range) -> pd.DataFrame:
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(_one_seed, name, space, fixed, optimum, int(seed))
                for name in METHODS for seed in seeds]
        out = [j.result() for j in jobs]
    return pd.concat(out, ignore_index=True)
