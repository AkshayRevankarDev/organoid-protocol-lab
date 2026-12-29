"""Mechanistic ODE for one organoid run. In-silico ground truth.

States (all in units of 1000 cells except M and N):
    S  stem / progenitor pool that self-renews
    P  committed progenitor
    D  differentiated cells, the thing we want
    X  dead cells
    M  effective morphogen activity (arb)
    N  nutrient in the well (arb, 1.0 = fresh medium)

The same right-hand side is used three ways in this repo:
    1. to generate the hidden ground truth (sim/generate.py)
    2. as the model being fitted to time courses (mech/fitting.py)
    3. as the mechanistic half of the hybrid model (mech/hybrid.py)
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.integrate import solve_ivp

from sim.protocol import VAR

STATES = ["S", "P", "D", "X", "M", "N"]
T_END = 14.0  # days, the protocol endpoint


@dataclass
class Kinetics:
    """Kinetic parameters. Defaults are the ground truth used to make the data."""

    rS: float = 0.75      # stem proliferation rate, 1/day
    rP: float = 0.35      # progenitor proliferation rate, 1/day
    kSP: float = 0.70     # morphogen-driven S to P commitment, 1/day
    kPD: float = 0.75     # P to D differentiation, 1/day
    kOff: float = 0.12    # loss of D under sustained morphogen (over-exposure), 1/day
    muS: float = 0.30     # starvation death rates, 1/day
    muP: float = 0.22
    muD: float = 0.10
    K: float = 60.0       # carrying capacity, 1000 cells
    KM: float = 1.1       # half-saturation of morphogen activity
    KN: float = 0.15      # half-saturation of nutrient
    kdeg: float = 0.75    # morphogen clearance, 1/day
    consume: float = 0.012  # nutrient consumption per 1000 live cells per day
    o2_opt: float = 8.0   # oxygen optimum, percent
    o2_width: float = 6.5
    death_o2: float = 1.4  # extra death away from the oxygen optimum
    stiff_gain: float = 0.12  # mild stiffness modulation of commitment

    def as_dict(self) -> dict:
        return asdict(self)


GROUND_TRUTH = Kinetics()

FIT_PARAMS = ["rS", "kSP", "kPD", "kOff", "muS", "KM", "kdeg", "consume"]


def _protocol_terms(p: dict, k: Kinetics):
    """Translate protocol settings into ODE inputs."""
    wnt_on = float(p["wnt_on_day"])
    wnt_off = wnt_on + float(p["wnt_duration"])
    amp = float(p["wnt_dose"])
    kdeg = k.kdeg * (1.0 + 0.30 * float(p["inhibitor_dose"]))

    # Periodic media changes are approximated as continuous replenishment at a
    # rate set by how often the medium is changed. This is an approximation and
    # is called out in the README.
    interval_days = float(p["media_change_interval_h"]) / 24.0
    mixing = 0.75 + 0.25 * (float(p["shaking_rpm"]) / 90.0)
    rho = mixing / interval_days
    n_feed = float(p["glucose_mm"]) / 17.5  # 17.5 mM maps to N = 1.0

    fO2 = float(np.exp(-0.5 * ((float(p["o2_percent"]) - k.o2_opt) / k.o2_width) ** 2))
    stiff = 1.0 + k.stiff_gain * (float(p["matrix_stiffness_kpa"]) - 1.6) / 1.4
    rock_h = float(p["rock_inhibitor_h"])
    return wnt_on, wnt_off, amp, kdeg, rho, n_feed, fO2, stiff, rock_h


def rhs(t, y, p: dict, k: Kinetics):
    S, P, D, X, M, N = y
    wnt_on, wnt_off, amp, kdeg, rho, n_feed, fO2, stiff, rock_h = _protocol_terms(p, k)

    S = max(S, 0.0); P = max(P, 0.0); D = max(D, 0.0)
    M = max(M, 0.0); N = max(N, 0.0)
    live = S + P + D

    hM = M / (k.KM + M)
    fN = N / (k.KN + N)
    crowd = max(0.0, 1.0 - live / k.K)

    # ROCK inhibitor suppresses early dissociation-induced death.
    rock = 1.0 - 0.45 * (1.0 if t * 24.0 < rock_h else 0.0)
    death = (1.0 - fN) * (1.0 + k.death_o2 * (1.0 - fO2)) * rock

    grow_S = k.rS * fO2 * fN * crowd * (1.0 - hM) * S
    grow_P = k.rP * fO2 * fN * crowd * P
    commit = k.kSP * stiff * hM * S
    diff = k.kPD * hM * P

    dS = grow_S - commit - k.muS * death * S
    dP = commit + grow_P - diff - k.muP * death * P
    overshoot = k.kOff * hM * D  # sustained morphogen pushes D cells off target
    dD = diff - k.muD * death * D - overshoot
    dX = k.muS * death * S + k.muP * death * P + k.muD * death * D + overshoot
    u = amp if (wnt_on <= t < wnt_off) else 0.0
    dM = u - kdeg * M
    dN = rho * (n_feed - N) - k.consume * live * fN
    return [dS, dP, dD, dX, dM, dN]


def initial_state(p: dict) -> list[float]:
    s0 = float(p["seeding_density"]) / 1000.0
    # Long dissociation costs a few cells up front.
    loss = 0.02 * (float(p["dissociation_min"]) - 2.0)
    s0 = s0 * max(0.5, 1.0 - loss * 0.03)
    return [s0, 0.0, 0.0, 0.0, 0.0, 1.0]


def simulate(p: dict, k: Kinetics = GROUND_TRUTH, t_end: float = T_END, n_out: int = 64,
             t_eval=None):
    """Integrate one run. Returns (t, Y) with Y shaped (6, len(t))."""
    t_eval = np.linspace(0.0, t_end, n_out) if t_eval is None else np.asarray(t_eval, dtype=float)

    # The morphogen switches on and off, and the ROCK inhibitor is withdrawn, at
    # fixed times. Stepping an adaptive solver across a discontinuity makes the
    # objective surface rough, which shows up later as a jagged profile
    # likelihood, so the integration is split at those times instead.
    breaks = {0.0, float(t_end)}
    for b in (float(p["wnt_on_day"]), float(p["wnt_on_day"]) + float(p["wnt_duration"]),
              float(p["rock_inhibitor_h"]) / 24.0):
        if 0.0 < b < t_end:
            breaks.add(b)
    edges = sorted(breaks)

    y0 = np.asarray(initial_state(p), dtype=float)
    out = np.empty((6, len(t_eval)))
    filled = np.zeros(len(t_eval), dtype=bool)
    for a, b in zip(edges[:-1], edges[1:]):
        mask = (t_eval >= a) & (t_eval <= b) & (~filled)
        sol = solve_ivp(rhs, (a, b), y0, args=(p, k), method="LSODA",
                        rtol=1e-8, atol=1e-10, dense_output=True)
        if not sol.success:
            raise RuntimeError(f"integration failed: {sol.message}")
        if mask.any():
            out[:, mask] = sol.sol(t_eval[mask])
            filled |= mask
        y0 = sol.y[:, -1]   # carry the state across the switch
    return t_eval, np.clip(out, 0.0, None)


def endpoint_features(p: dict, k: Kinetics = GROUND_TRUTH) -> dict:
    """Readouts a lab could actually measure at the protocol endpoint."""
    t, y = simulate(p, k)
    S, P, D, X, M, N = y[:, -1]
    live = S + P + D
    total = live + X
    diff_frac = D / live if live > 1e-9 else 0.0
    viability = live / total if total > 1e-9 else 0.0
    m_auc = float(np.trapezoid(y[4], t))
    return {
        "S_end": S, "P_end": P, "D_end": D, "X_end": X,
        "live_end": live, "diff_frac": diff_frac, "viability": viability,
        "m_auc": m_auc, "size_proxy": live,
    }


def quality_score(p: dict, k: Kinetics = GROUND_TRUTH) -> float:
    """Single number standing in for the lab's morphology plus marker QC call.

    An organoid passes when it is mostly alive, has enough differentiated cells
    and has reached a usable size. The product makes all three necessary.
    """
    f = endpoint_features(p, k)
    size_ok = 1.0 / (1.0 + np.exp(-(f["live_end"] - 12.0) / 3.0))
    return float(f["diff_frac"] * f["viability"] * size_ok)
