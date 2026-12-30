"""Posterior over the ODE parameters with PyMC.

The ODE is not differentiable through PyTensor here, so the likelihood is wrapped
in a black-box Op and sampled with DEMetropolisZ. That is slower per effective
sample than NUTS would be, so effective sample sizes are reported next to every
interval.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from pytensor.graph.op import Op

from mech import fitting as F


class _LogLike(Op):
    itypes = [pt.dvector]
    otypes = [pt.dscalar]

    def __init__(self, tc, settings):
        self.tc = tc
        self.settings = settings

    def perform(self, node, inputs, outputs):
        theta = inputs[0]
        try:
            r = F.residuals(theta, self.tc, self.settings)
            ll = -0.5 * float(np.sum(r**2))
        except Exception:
            ll = -1e12
        if not np.isfinite(ll):
            ll = -1e12
        outputs[0][0] = np.array(ll)


def sample(tc: pd.DataFrame, settings: pd.DataFrame, theta_hat: np.ndarray,
           draws: int = 5000, tune: int = 1500, chains: int = 4, seed: int = 20261229):
    loglike = _LogLike(tc, settings)
    with pm.Model() as model:
        # Lognormal priors centred on the deliberately wrong starting guess, not on the
        # fitted value: centring on the fit would use the data twice.
        theta = pm.Normal("log_theta", mu=F.start_point(), sigma=1.0, shape=len(theta_hat))
        pm.Potential("likelihood", loglike(theta))
        idata = pm.sample(draws=draws, tune=tune, chains=chains, cores=chains,
                          initvals={"log_theta": theta_hat},
                          step=pm.DEMetropolisZ(), random_seed=seed,
                          progressbar=False, compute_convergence_checks=True)
    return idata


def summarise(idata, theta_hat: np.ndarray) -> pd.DataFrame:
    import arviz as az

    s = az.summary(idata, var_names=["log_theta"], round_to=6, hdi_prob=0.95)
    s = s.reset_index(drop=True)
    s.insert(0, "param", F.FIT_PARAMS)
    out = pd.DataFrame({
        "param": F.FIT_PARAMS,
        "posterior_median": np.exp(idata.posterior["log_theta"].median(("chain", "draw")).to_numpy()).round(4),
        "hdi_low": np.exp(s["hdi_2.5%"].to_numpy()).round(4),
        "hdi_high": np.exp(s["hdi_97.5%"].to_numpy()).round(4),
        "ess_bulk": s["ess_bulk"].round(0),
        "r_hat": s["r_hat"].round(3),
        "least_squares": np.exp(theta_hat).round(4),
    })
    out["hdi_width_factor"] = (out["hdi_high"] / out["hdi_low"]).round(2)
    return out
