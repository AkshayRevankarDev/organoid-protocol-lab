"""Fit the mechanistic ODE to the simulated time courses.

Parameters are fitted on the log scale so they stay positive. The observations
are marker fractions, live cell count and viability at six days on eight runs,
with the same noise model the data were generated with.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from common.paths import DATA
from sim import core, protocol

FIT_PARAMS = list(core.FIT_PARAMS)
# The default finite-difference step is about the size of the ODE solver tolerance,
# which makes the Jacobian mostly noise.
DIFF_STEP = 1e-4
SIGMA = {"frac": 0.035, "log_live": 0.09, "viability": 0.02}


def load_observations() -> tuple[pd.DataFrame, pd.DataFrame]:
    tc = pd.read_csv(DATA / "timecourses.csv")
    runs = pd.read_csv(DATA / "runs.csv").set_index("run_id")
    settings = runs.loc[tc["run_id"].unique(), protocol.NAMES]
    return tc, settings


def kinetics_from(theta_log: np.ndarray) -> core.Kinetics:
    k = core.Kinetics()
    for name, value in zip(FIT_PARAMS, np.exp(theta_log)):
        setattr(k, name, float(value))
    return k


def predict(theta_log: np.ndarray, tc: pd.DataFrame, settings: pd.DataFrame) -> pd.DataFrame:
    k = kinetics_from(theta_log)
    out = []
    for run_id, grp in tc.groupby("run_id", sort=False):
        p = {v: settings.loc[run_id, v] for v in protocol.NAMES}
        days = grp["day"].to_numpy()
        t = np.unique(np.concatenate([[0.0], days]))
        sol_t, y = core.simulate(p, k, t_end=float(t.max()), t_eval=t)
        index = {float(v): i for i, v in enumerate(sol_t)}
        for d in days:
            S, P, D, X = y[:4, index[float(d)]]
            live = max(S + P + D, 1e-9)
            out.append({"run_id": run_id, "day": d,
                        "frac_S": S / live, "frac_P": P / live, "frac_D": D / live,
                        "live_k_cells": live,
                        "viability": live / max(live + X, 1e-9)})
    return pd.DataFrame(out)


def residuals(theta_log: np.ndarray, tc: pd.DataFrame, settings: pd.DataFrame) -> np.ndarray:
    pred = predict(theta_log, tc, settings)
    merged = tc.merge(pred, on=["run_id", "day"], suffixes=("_obs", "_pred"))
    r = [
        (merged["frac_S_obs"] - merged["frac_S_pred"]) / SIGMA["frac"],
        (merged["frac_P_obs"] - merged["frac_P_pred"]) / SIGMA["frac"],
        (merged["frac_D_obs"] - merged["frac_D_pred"]) / SIGMA["frac"],
        (np.log(np.clip(merged["live_k_cells_obs"], 1e-9, None))
         - np.log(np.clip(merged["live_k_cells_pred"], 1e-9, None))) / SIGMA["log_live"],
        (merged["viability_obs"] - merged["viability_pred"]) / SIGMA["viability"],
    ]
    return np.concatenate([np.asarray(v, dtype=float) for v in r])


def start_point(jitter: float = 0.0, seed: int = 0) -> np.ndarray:
    truth = np.array([getattr(core.GROUND_TRUTH, n) for n in FIT_PARAMS])
    # Start away from the truth so the fit is not handed the answer.
    start = truth * np.array([2.0, 0.4, 2.2, 3.0, 0.5, 2.0, 0.5, 2.0][:len(FIT_PARAMS)])
    if jitter:
        start = start * np.exp(np.random.default_rng(seed).normal(0, jitter, len(start)))
    return np.log(start)


def fit(tc: pd.DataFrame, settings: pd.DataFrame, theta0: np.ndarray | None = None):
    theta0 = start_point() if theta0 is None else theta0
    res = least_squares(residuals, theta0, args=(tc, settings), method="trf",
                        bounds=(np.log(1e-4), np.log(1e3)), xtol=1e-10, ftol=1e-10,
                        diff_step=DIFF_STEP)
    return res


def standard_errors(res) -> np.ndarray:
    """Local standard errors on the log scale, used to size the profile grids."""
    return np.sqrt(np.diag(np.linalg.inv(res.jac.T @ res.jac)))


def chi2(theta_log: np.ndarray, tc: pd.DataFrame, settings: pd.DataFrame) -> float:
    r = residuals(theta_log, tc, settings)
    return float(np.sum(r**2))


def profile(param: str, theta_hat: np.ndarray, tc: pd.DataFrame, settings: pd.DataFrame,
            span: float, n_points: int = 13) -> pd.DataFrame:
    """Profile likelihood: fix one parameter, re-optimise the rest."""
    i = FIT_PARAMS.index(param)
    grid = theta_hat[i] + np.linspace(-span, span, n_points)
    others = [j for j in range(len(FIT_PARAMS)) if j != i]
    rows = []
    for g in grid:
        def f(sub):
            full = theta_hat.copy()
            full[others] = sub
            full[i] = g
            return residuals(full, tc, settings)
        r = least_squares(f, theta_hat[others], method="trf",
                          bounds=(np.log(1e-4), np.log(1e3)), xtol=1e-6, ftol=1e-6,
                          diff_step=DIFF_STEP, max_nfev=30)
        rows.append({"param": param, "log_value": float(g), "value": float(np.exp(g)),
                     "chi2": float(np.sum(r.fun**2))})
    out = pd.DataFrame(rows)
    out["delta_chi2"] = out["chi2"] - out["chi2"].min()
    return out


def profile_minimum(prof: pd.DataFrame) -> float:
    """log value where this profile is lowest. Re-optimising inside the profile
    can find a marginally better fit than the multistart optimum did, so the interval
    is taken around the profile's own minimum rather than around the estimate."""
    return float(prof.loc[prof["chi2"].idxmin(), "log_value"])


def _crossing(prof: pd.DataFrame, centre: float, side: str, threshold: float):
    """Where the profile crosses the threshold. A profile is close to a parabola, so
    its square root is interpolated: interpolating the parabola itself between grid
    points puts the crossing too close to the minimum. Returns None when it never crosses inside the scanned window."""
    part = prof[prof["log_value"] <= centre] if side == "left" else prof[prof["log_value"] >= centre]
    part = part.sort_values("log_value", ascending=(side != "left"))
    prev = None
    for _, row in part.iterrows():
        if prev is not None and prev["delta_chi2"] <= threshold < row["delta_chi2"]:
            a, b, t = np.sqrt([prev["delta_chi2"], row["delta_chi2"], threshold])
            f = (t - a) / (b - a)
            return float(np.exp(prev["log_value"] + f * (row["log_value"] - prev["log_value"])))
        prev = row
    return None


def identifiability(profiles: dict[str, pd.DataFrame], theta_hat: np.ndarray,
                    threshold: float = 3.84) -> pd.DataFrame:
    """A parameter is called identifiable when the profile crosses the threshold
    on both sides inside the window that was scanned."""
    rows = []
    for name, prof in profiles.items():
        i = FIT_PARAMS.index(name)
        hat = float(np.exp(theta_hat[i]))
        centre = profile_minimum(prof)
        lo = _crossing(prof, centre, "left", threshold)
        hi = _crossing(prof, centre, "right", threshold)
        truth = float(getattr(core.GROUND_TRUTH, name))
        rows.append({
            "param": name,
            "estimate": round(hat, 4),
            "profile_best": round(float(np.exp(centre)), 4),
            "truth": round(truth, 4),
            "ci_low": round(lo, 4) if lo is not None else np.nan,
            "ci_high": round(hi, 4) if hi is not None else np.nan,
            "width_factor": round(hi / lo, 2) if (lo and hi) else np.nan,
            "truth_in_ci": bool(lo is not None and hi is not None and lo <= truth <= hi),
            "status": "identifiable" if (lo and hi) else
                      ("one sided" if (lo or hi) else "flat in the scanned window"),
            "scanned_factor": round(float(np.exp(prof["log_value"].max() - prof["log_value"].min())), 1),
        })
    return pd.DataFrame(rows)
