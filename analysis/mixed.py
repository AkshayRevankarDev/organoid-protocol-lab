"""Binomial mixed model with random intercepts for cell line and batch.

Fitted at organoid level by variational Bayes. Unseen lines and batches get the
prior mean of zero, which is what makes leave-one-line-out honest: the model is
not allowed to borrow a donor effect it has never seen.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

from analysis.data import design, to_organoid_level
from common.paths import rng
from sim import protocol


@dataclass
class MixedFitted:
    name: str
    columns: list[str]
    fe: np.ndarray
    line_effects: dict
    batch_effects: dict
    vc_sd: dict

    def predict(self, df: pd.DataFrame, use_random: bool = True) -> np.ndarray:
        x = design(df)[self.columns]
        eta = self.fe[0] + x.to_numpy() @ self.fe[1:]
        if use_random:
            eta = eta + df["line"].map(self.line_effects).fillna(0.0).to_numpy()
            eta = eta + df["batch"].map(self.batch_effects).fillna(0.0).to_numpy()
        return 1.0 / (1.0 + np.exp(-eta))

    def coefficients(self) -> pd.Series:
        return pd.Series(self.fe[1:], index=self.columns)


def fit_mixed(df: pd.DataFrame, columns: list[str] | None = None) -> MixedFitted:
    cols = columns or protocol.NAMES
    long = to_organoid_level(df)
    exog = sm.add_constant(long[cols].to_numpy(), has_constant="add")
    dummies = {k: pd.get_dummies(long[k], prefix=k).astype(float) for k in ("line", "batch")}
    exog_vc = np.hstack([dummies["line"].to_numpy(), dummies["batch"].to_numpy()])
    n_line = dummies["line"].shape[1]
    ident = np.concatenate([np.zeros(n_line, dtype=int),
                            np.ones(dummies["batch"].shape[1], dtype=int)])
    # fit_vb draws its starting values from fresh OS entropy unless it is given a
    # generator, which made every fitted score move in the eighth decimal.
    res = BinomialBayesMixedGLM(long["passed"].to_numpy(), exog, exog_vc, ident,
                                vcp_p=2.0, fe_p=2.0).fit_vb(verbose=False, rng=rng(31))
    vc_mean = np.asarray(res.vc_mean)
    line_fx = dict(zip([c[len("line_"):] for c in dummies["line"].columns], vc_mean[:n_line]))
    batch_fx = dict(zip([c[len("batch_"):] for c in dummies["batch"].columns], vc_mean[n_line:]))
    sd = {"line": float(np.exp(res.vcp_mean[0])), "batch": float(np.exp(res.vcp_mean[1]))}
    return MixedFitted("mixed_line_batch", cols, np.asarray(res.fe_mean), line_fx, batch_fx, sd)
