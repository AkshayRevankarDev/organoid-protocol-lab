"""Protocol variable definitions and the correlation structure a lab would impose.

In silico only. These are plausible knobs for a directed differentiation protocol,
not values taken from any real published protocol.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Var:
    name: str
    low: float
    high: float
    unit: str
    note: str
    integer: bool = False

    def clip(self, x):
        return np.clip(x, self.low, self.high)

    def from_unit(self, u):
        """Map u in [0, 1] to the variable range."""
        x = self.low + u * (self.high - self.low)
        return np.round(x) if self.integer else x

    def to_unit(self, x):
        return (np.asarray(x, dtype=float) - self.low) / (self.high - self.low)


# 15 protocol variables. Five of them drive the outcome in the ground-truth
# simulator (see sim/core.py); the rest are nuisance knobs the lab also varies.
VARIABLES: list[Var] = [
    Var("wnt_dose", 0.0, 6.0, "arb", "morphogen input amplitude"),
    Var("wnt_on_day", 0.0, 8.0, "day", "day the morphogen is switched on"),
    Var("wnt_duration", 1.0, 8.0, "day", "days the morphogen stays on"),
    Var("inhibitor_dose", 0.0, 4.0, "arb", "raises morphogen clearance rate"),
    Var("media_change_interval_h", 12.0, 96.0, "h", "time between media changes"),
    Var("glucose_mm", 5.0, 25.0, "mM", "glucose in the feed medium"),
    Var("o2_percent", 1.0, 21.0, "%", "incubator oxygen"),
    Var("matrix_stiffness_kpa", 0.2, 3.0, "kPa", "matrix stiffness"),
    Var("matrix_conc_pct", 30.0, 90.0, "%", "matrix concentration"),
    Var("rock_inhibitor_h", 0.0, 48.0, "h", "ROCK inhibitor exposure after plating"),
    Var("shaking_rpm", 0.0, 90.0, "rpm", "orbital shaking speed"),
    Var("seeding_density", 300.0, 5000.0, "cells/organoid", "cells seeded per organoid"),
    Var("plating_volume_ul", 20.0, 80.0, "uL", "droplet volume"),
    Var("dissociation_min", 2.0, 20.0, "min", "dissociation time before plating"),
    Var("temperature_c", 36.5, 38.0, "C", "incubator temperature"),
]

NAMES = [v.name for v in VARIABLES]
VAR = {v.name: v for v in VARIABLES}

# Which variables actually matter is NOT asserted here. It is measured from the
# simulator itself by a Morris elementary-effects screen in sim/generate.py and
# written to data/ground_truth.json. Asserting it by hand would be a claim the
# code does not support.

# Correlations the lab's own habits create between knobs, on the unit scale.
# Read as: pairs of variables that tend to be changed together.
CORRELATED_PAIRS: list[tuple[str, str, float]] = [
    ("wnt_dose", "inhibitor_dose", 0.72),          # dose escalations done together
    ("matrix_stiffness_kpa", "matrix_conc_pct", 0.88),  # same lot prep
    ("media_change_interval_h", "glucose_mm", -0.63),   # feed less often, feed richer
    ("shaking_rpm", "plating_volume_ul", 0.45),
    ("wnt_duration", "wnt_on_day", -0.40),              # late start, shorter window
    ("seeding_density", "dissociation_min", 0.35),
]


def correlation_matrix() -> pd.DataFrame:
    k = len(NAMES)
    c = np.eye(k)
    idx = {n: i for i, n in enumerate(NAMES)}
    for a, b, r in CORRELATED_PAIRS:
        c[idx[a], idx[b]] = c[idx[b], idx[a]] = r
    # Nearest positive definite by eigenvalue flooring, then rescale to unit diagonal.
    w, v = np.linalg.eigh(c)
    w = np.clip(w, 1e-6, None)
    c = v @ np.diag(w) @ v.T
    d = np.sqrt(np.diag(c))
    c = c / np.outer(d, d)
    return pd.DataFrame(c, index=NAMES, columns=NAMES)


def sample_designs(n: int, generator: np.random.Generator) -> pd.DataFrame:
    """Draw correlated protocol settings via a Gaussian copula."""
    c = correlation_matrix().to_numpy()
    lo = np.linalg.cholesky(c)
    z = generator.standard_normal((n, len(NAMES))) @ lo.T
    from scipy.stats import norm

    u = norm.cdf(z)
    cols = {v.name: v.from_unit(u[:, i]) for i, v in enumerate(VARIABLES)}
    return pd.DataFrame(cols)


def to_unit_frame(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({v.name: v.to_unit(df[v.name]) for v in VARIABLES}, index=df.index)


def center_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Unit-scaled and centered at the design midpoint, which is what the
    statistical models are fitted on."""
    return to_unit_frame(df) - 0.5


CENTER = {v.name: v.from_unit(0.5) for v in VARIABLES}
