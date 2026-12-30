"""Validation schemes, and what the choice of scheme does to the numbers.

Random k-fold over runs leaks donor, batch, lot and operator structure into the
training set. Leave-one-line-out and leave-one-batch-out do not. The gap between
them is only partly leakage: held-out groups are also harder to predict. The intercept-only
model has nothing to memorise, so its own gap is subtracted to get the net columns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from analysis import models
from analysis.data import binomial_logloss, weighted_brier, weighted_mae
from analysis.mixed import fit_mixed
from common.paths import MASTER_SEED


def schemes(df: pd.DataFrame) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    idx = np.arange(len(df))
    out = {}
    kf = KFold(n_splits=5, shuffle=True, random_state=MASTER_SEED)
    out["random_kfold"] = [(tr, te) for tr, te in kf.split(idx)]
    for key, label in (("line", "leave_one_line_out"), ("batch", "leave_one_batch_out")):
        groups = df[key].to_numpy()
        n = len(np.unique(groups))
        gk = GroupKFold(n_splits=n)
        out[label] = [(tr, te) for tr, te in gk.split(idx, groups=groups)]
    return out


def _score(df_te: pd.DataFrame, p_hat: np.ndarray) -> dict:
    n = df_te["n_organoids"].to_numpy()
    y = df_te["pass_rate"].to_numpy()
    return {
        "brier": weighted_brier(y, p_hat, n),
        "mae": weighted_mae(y, p_hat, n),
        "logloss": binomial_logloss(df_te["n_pass"].to_numpy(), n, p_hat),
    }


def select_alpha(spec: models.Spec, df: pd.DataFrame) -> float:
    """Pick the penalty by leave-one-batch-out inside the training data only."""
    if spec.penalty is None:
        return 0.0
    folds = schemes(df)["leave_one_batch_out"]
    best, best_score = spec.alphas[0], np.inf
    for a in spec.alphas:
        losses = []
        for tr, te in folds:
            try:
                f = models.fit(spec, df.iloc[tr].reset_index(drop=True), alpha=a)
                losses.append(_score(df.iloc[te], f.predict(df.iloc[te]))["logloss"])
            except Exception:
                losses.append(np.inf)
        m = float(np.mean(losses))
        if m < best_score:
            best, best_score = a, m
    return float(best)


def cross_validate(spec: models.Spec, df: pd.DataFrame, scheme: str,
                   nested_alpha: bool = True) -> dict:
    """Nested: the penalty is chosen inside each training fold, never on test data."""
    rows = []
    alphas = []
    for tr, te in schemes(df)[scheme]:
        df_tr = df.iloc[tr].reset_index(drop=True)
        df_te = df.iloc[te]
        a = select_alpha(spec, df_tr) if (nested_alpha and spec.penalty) else None
        alphas.append(a if a is not None else 0.0)
        f = models.fit(spec, df_tr, alpha=a)
        rows.append(_score(df_te, f.predict(df_te)))
    out = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    out.update({"model": spec.name, "scheme": scheme, "alpha_mean": float(np.mean(alphas))})
    return out


def cross_validate_mixed(df: pd.DataFrame, scheme: str) -> dict:
    rows = []
    for tr, te in schemes(df)[scheme]:
        df_tr = df.iloc[tr].reset_index(drop=True)
        df_te = df.iloc[te]
        m = fit_mixed(df_tr)
        # Random effects are used only for groups seen in training.
        seen_line = set(df_tr["line"]); seen_batch = set(df_tr["batch"])
        p = m.predict(df_te.assign(
            line=df_te["line"].where(df_te["line"].isin(seen_line), "UNSEEN"),
            batch=df_te["batch"].where(df_te["batch"].isin(seen_batch), "UNSEEN"),
        ))
        rows.append(_score(df_te, p))
    out = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    out.update({"model": "mixed_line_batch", "scheme": scheme, "alpha_mean": 0.0})
    return out


def leakage_table(df: pd.DataFrame, spec_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for name in spec_names:
        for scheme in ("random_kfold", "leave_one_batch_out", "leave_one_line_out"):
            rows.append(cross_validate(models.SPECS[name], df, scheme))
    for scheme in ("random_kfold", "leave_one_batch_out", "leave_one_line_out"):
        rows.append(cross_validate_mixed(df, scheme))
    out = pd.DataFrame(rows)
    wide = out.pivot(index="model", columns="scheme", values="brier")
    wide["inflation_batch"] = wide["leave_one_batch_out"] - wide["random_kfold"]
    wide["inflation_line"] = wide["leave_one_line_out"] - wide["random_kfold"]
    for key in ("batch", "line"):
        gap = wide[f"inflation_{key}"]
        wide[f"net_{key}"] = gap - gap["intercept_only"]
    return out, wide.reset_index()
