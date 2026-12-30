"""Export a reduced reaction network to SBML with tellurium and check it against
the SciPy integration of the same equations.

Only the morphogen-driven commitment chain is exported, because the full model
has protocol inputs that switch on and off in time and a continuous feeding term,
neither of which belongs in a plain reaction network. Exporting the part that is
a reaction network, and saying which part was left out, is the honest version.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from common.paths import DATA, ROOT

ANTIMONY = """
model organoid_commitment
    // Morphogen-driven commitment chain, constant morphogen input off.
    S = 10; P = 0; D = 0; M = {M0};
    kSP = {kSP}; kPD = {kPD}; KM = {KM}; kdeg = {kdeg}; kOff = {kOff};

    J1: S -> P; kSP * (M / (KM + M)) * S;
    J2: P -> D; kPD * (M / (KM + M)) * P;
    J3: D -> ; kOff * (M / (KM + M)) * D;
    J4: M -> ; kdeg * M;
end
"""


def antimony_text(params: dict, m0: float = 3.0) -> str:
    return ANTIMONY.format(M0=m0, **{k: params[k] for k in ("kSP", "kPD", "KM", "kdeg", "kOff")})


def scipy_reference(params: dict, m0: float, t_end: float, n: int):
    def rhs(t, y):
        S, P, D, M = y
        h = M / (params["KM"] + M)
        return [-params["kSP"] * h * S,
                params["kSP"] * h * S - params["kPD"] * h * P,
                params["kPD"] * h * P - params["kOff"] * h * D,
                -params["kdeg"] * M]

    t_eval = np.linspace(0, t_end, n)
    sol = solve_ivp(rhs, (0, t_end), [10.0, 0.0, 0.0, m0], t_eval=t_eval,
                    method="LSODA", rtol=1e-10, atol=1e-12)
    return sol.t, sol.y


def compare(params: dict, m0: float = 3.0, t_end: float = 14.0, n: int = 141,
            out_dir=None) -> dict:
    import tellurium as te

    text = antimony_text(params, m0)
    r = te.loada(text)
    result = r.simulate(0, t_end, n, selections=["time", "S", "P", "D", "M"])
    sbml = r.getCurrentSBML()
    out_dir = DATA if out_dir is None else Path(out_dir)
    (out_dir / "organoid_commitment.xml").write_text(sbml)
    (out_dir / "organoid_commitment.ant").write_text(text)

    t_ref, y_ref = scipy_reference(params, m0, t_end, n)
    te_y = np.asarray(result)[:, 1:].T  # S, P, D, M
    diff = np.abs(te_y - y_ref)
    return {
        "max_abs_difference": float(diff.max()),
        "max_relative_difference": float((diff / np.maximum(np.abs(y_ref), 1e-9)).max()),
        "species": ["S", "P", "D", "M"],
        "n_timepoints": int(n),
        "sbml_bytes": len(sbml),
        # Relative, so the report does not carry the absolute path of whoever ran it.
        "sbml_path": os.path.relpath(out_dir / "organoid_commitment.xml", ROOT),
        "left_out_of_the_sbml": [
            "the timed morphogen input (switched on and off by protocol settings)",
            "the nutrient balance with continuous feeding",
            "crowding and the oxygen response, which are not mass-action reactions",
        ],
    }
