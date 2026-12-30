"""Models for pass rate as a function of protocol settings.

Each model predicts a pass probability per run from the 15 protocol variables.
Several are kept because they fail in different ways, and the validation scheme
in analysis/validation.py decides which failure matters.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from analysis.data import design, to_organoid_level
from sim import protocol

ALPHA_GRID = np.geomspace(1e-5, 1e-1, 11)


# --------------------------------------------------------------- features ---

def feat_linear(x: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    return x.copy()


def feat_quadratic(x: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    out = x.copy()
    for c in x.columns:
        out[f"{c}^2"] = x[c] ** 2
    return out


NUISANCE_COLUMNS = ["lot_LOT_2", "lot_LOT_3", "op_OP_2", "passage_c"]


def nuisance_block(df: pd.DataFrame) -> pd.DataFrame:
    """Observed nuisance factors as fixed covariates, in a fixed column order so
    that a fold missing a lot still produces the same design."""
    out = pd.DataFrame(index=df.index)
    out["lot_LOT_2"] = (df["matrix_lot"] == "LOT_2").astype(float).to_numpy()
    out["lot_LOT_3"] = (df["matrix_lot"] == "LOT_3").astype(float).to_numpy()
    out["op_OP_2"] = (df["operator"] == "OP_2").astype(float).to_numpy()
    out["passage_c"] = (df["passage"].to_numpy() - 12.0) / 8.0
    return out


def feat_quadratic_adjusted(x: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    out = feat_quadratic(x, df)
    nb = nuisance_block(df)
    nb.index = out.index
    return pd.concat([out, nb], axis=1)


def variable_clusters(x: pd.DataFrame, threshold: float = 0.55) -> dict[str, list[str]]:
    """Group protocol variables the realised design cannot separate.

    Distance is 1 - |Spearman correlation| between columns of the design that was
    actually run, so it reflects the experiments, not the intended ranges.
    """
    corr = np.array(x.corr(method="spearman").abs().to_numpy(), dtype=float, copy=True)
    np.fill_diagonal(corr, 1.0)
    dist = 1.0 - corr
    dist = (dist + dist.T) / 2.0
    np.fill_diagonal(dist, 0.0)
    z = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(z, t=threshold, criterion="distance")
    out: dict[str, list[str]] = {}
    for name, lab in zip(x.columns, labels):
        out.setdefault(f"F{lab}", []).append(name)
    return out


def make_group_features(groups: dict[str, list[str]], x_ref: pd.DataFrame, quadratic: bool = True):
    """Collapse each cluster to one factor: the signed mean of its members.

    Signs come from x_ref once. Taking them from whatever rows are passed in would
    let a factor flip direction between a training fold and its test fold.
    """
    signs = {}
    for g, members in groups.items():
        s = np.sign(x_ref[members].corr(method="spearman").iloc[0].to_numpy())
        signs[g] = np.where(s == 0, 1.0, s)

    def fn(x: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        cols = {}
        for g, members in sorted(groups.items()):
            cols[g] = (x[members].to_numpy() * signs[g]).mean(axis=1)
        out = pd.DataFrame(cols, index=x.index)
        return feat_quadratic(out, df) if quadratic else out
    return fn


# ------------------------------------------------------------------ fitting ---

@dataclass
class Spec:
    name: str
    features: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]
    penalty: str | None = "ridge"     # ridge, lasso or None
    alphas: np.ndarray = field(default_factory=lambda: ALPHA_GRID)
    description: str = ""


@dataclass
class Fitted:
    spec: Spec
    columns: list[str]
    params: np.ndarray
    alpha: float

    @property
    def name(self) -> str:
        return self.spec.name

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if not self.columns:
            eta = np.full(len(df), self.params[0])
        else:
            x = self.spec.features(design(df), df)[self.columns]
            eta = self.params[0] + x.to_numpy() @ self.params[1:]
        return 1.0 / (1.0 + np.exp(-eta))

    def coefficients(self) -> pd.Series:
        return pd.Series(self.params[1:], index=self.columns)


def fit(spec: Spec, df: pd.DataFrame, alpha: float | None = None) -> Fitted:
    if spec.penalty is None and spec.name == "intercept_only":
        rate = df["n_pass"].sum() / df["n_organoids"].sum()
        rate = min(max(rate, 1e-4), 1 - 1e-4)
        return Fitted(spec, [], np.array([np.log(rate / (1 - rate))]), 0.0)

    x = spec.features(design(df), df)
    a = 0.0 if spec.penalty is None else (alpha if alpha is not None else spec.alphas[len(spec.alphas) // 2])

    if a <= 0:
        endog = np.column_stack([df["n_pass"].to_numpy(), df["n_fail"].to_numpy()])
        exog = sm.add_constant(x.to_numpy(), has_constant="add")
        res = sm.GLM(endog, exog, family=sm.families.Binomial()).fit(maxiter=200)
        return Fitted(spec, list(x.columns), np.asarray(res.params), a)

    # Binomial counts are equivalent to two weighted Bernoulli rows per run, which
    # lets scikit-learn's penalised solvers do the work. Much faster than
    # statsmodels fit_regularized here and gives the same objective.
    xx = np.vstack([x.to_numpy(), x.to_numpy()])
    yy = np.concatenate([np.ones(len(df)), np.zeros(len(df))])
    ww = np.concatenate([df["n_pass"].to_numpy(), df["n_fail"].to_numpy()]).astype(float)
    keep = ww > 0
    n_trials = float(ww.sum())
    clf = LogisticRegression(
        l1_ratio=1.0 if spec.penalty == "lasso" else 0.0,
        C=1.0 / (a * n_trials),
        solver="liblinear" if spec.penalty == "lasso" else "lbfgs",
        max_iter=2000, tol=1e-7, fit_intercept=True, random_state=0,
    )
    clf.fit(xx[keep], yy[keep], sample_weight=ww[keep])
    params = np.concatenate([clf.intercept_, clf.coef_.ravel()])
    return Fitted(spec, list(x.columns), params, a)


SPECS: dict[str, Spec] = {
    "intercept_only": Spec("intercept_only", feat_linear, None, np.array([0.0]),
                           "no protocol information at all"),
    "ridge_linear": Spec("ridge_linear", feat_linear, "ridge", ALPHA_GRID,
                         "15 linear terms, L2 penalty"),
    "lasso_linear": Spec("lasso_linear", feat_linear, "lasso", ALPHA_GRID,
                         "15 linear terms, L1 penalty, for selection"),
    "ridge_quadratic": Spec("ridge_quadratic", feat_quadratic, "ridge", ALPHA_GRID,
                            "linear plus squared terms, so an optimum can be represented"),
    "glm_unpenalised": Spec("glm_unpenalised", feat_linear, None, np.array([0.0]),
                            "maximum likelihood, no penalty, shown because it overfits"),
    "ridge_quadratic_adjusted": Spec("ridge_quadratic_adjusted", feat_quadratic_adjusted,
                                     "ridge", ALPHA_GRID,
                                     "quadratic plus matrix lot, operator and passage as covariates"),
}
