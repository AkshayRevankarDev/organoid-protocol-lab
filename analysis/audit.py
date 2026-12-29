"""Data audit. This runs before any model is fitted.

The job here is to find out what the 40 runs can and cannot answer: which
variables are separable, which nuisance factors are confounded with each other,
how much replication there is, and how noisy a single pass rate is.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from analysis.data import design
from analysis.models import variable_clusters
from sim import protocol

CATEGORICALS = ["line", "batch", "matrix_lot", "operator", "plate"]


def coverage(df: pd.DataFrame) -> pd.DataFrame:
    cov = pd.crosstab(df["variant"], df["line"])
    cov["lines_covered"] = (cov > 0).sum(axis=1)
    return cov.reset_index()


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    tab = pd.crosstab(a, b).to_numpy()
    if min(tab.shape) < 2:
        return float("nan")
    chi2 = sm.stats.Table(tab).test_nominal_association().statistic
    n = tab.sum()
    return float(np.sqrt((chi2 / n) / (min(tab.shape) - 1)))


def confounding_matrix(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=CATEGORICALS, columns=CATEGORICALS, dtype=float)
    for a in CATEGORICALS:
        for b in CATEGORICALS:
            out.loc[a, b] = 1.0 if a == b else cramers_v(df[a], df[b])
    return out.round(3)


def passage_confounding(df: pd.DataFrame) -> dict:
    batch_index = df["batch"].str.slice(1).astype(int)
    return {
        "spearman_passage_vs_batch": float(pd.Series(df["passage"]).corr(batch_index, method="spearman")),
        "passage_range_per_line": df.groupby("line")["passage"].agg(["min", "max"]).to_dict(orient="index"),
    }


def vif_table(df: pd.DataFrame) -> pd.DataFrame:
    x = design(df)
    exog = sm.add_constant(x.to_numpy(), has_constant="add")
    rows = [{"variable": c, "vif": float(variance_inflation_factor(exog, i + 1))}
            for i, c in enumerate(x.columns)]
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


def realised_correlations(df: pd.DataFrame, cutoff: float = 0.5) -> pd.DataFrame:
    x = design(df)
    c = x.corr(method="spearman")
    rows = []
    for i, a in enumerate(x.columns):
        for b in x.columns[i + 1:]:
            r = float(c.loc[a, b])
            if abs(r) >= cutoff:
                rows.append({"a": a, "b": b, "spearman": round(r, 3)})
    return pd.DataFrame(rows).sort_values("spearman", key=np.abs, ascending=False).reset_index(drop=True)


def protocol_vs_nuisance(df: pd.DataFrame) -> pd.DataFrame:
    """How much of each protocol variable is explained by nuisance groupings.

    A high value means that variable was not spread evenly across batches or
    lots, so its effect cannot be separated from them.
    """
    x = design(df)
    rows = []
    for name in protocol.NAMES:
        row = {"variable": name}
        for key in ("line", "batch", "matrix_lot", "operator"):
            d = pd.get_dummies(df[key], drop_first=True).astype(float)
            res = sm.OLS(x[name].to_numpy(), sm.add_constant(d.to_numpy())).fit()
            row[f"r2_{key}"] = round(float(res.rsquared), 3)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("r2_batch", ascending=False).reset_index(drop=True)


def replication(df: pd.DataFrame) -> dict:
    by_variant_line = df.groupby(["variant", "line"]).size()
    by_variant = df.groupby("variant").size()
    return {
        "n_runs": int(len(df)),
        "n_variants": int(df["variant"].nunique()),
        "variant_line_combinations": int(len(by_variant_line)),
        "repeated_variant_line_pairs": int((by_variant_line > 1).sum()),
        "variants_on_all_three_lines": int((pd.crosstab(df["variant"], df["line"]) > 0).sum(axis=1).eq(3).sum()),
        "max_runs_per_variant": int(by_variant.max()),
        "runs_per_batch": df.groupby("batch").size().to_dict(),
    }


def overdispersion(df: pd.DataFrame) -> dict:
    """Is a run's pass count consistent with binomial sampling of organoids?

    Pearson dispersion from an intercept-only binomial GLM. A value far above 1
    means run-to-run biology dominates organoid-to-organoid sampling, which is
    the reason to count runs, not organoids, as the sample size.
    """
    endog = np.column_stack([df["n_pass"], df["n_organoids"] - df["n_pass"]])
    res = sm.GLM(endog, np.ones((len(df), 1)), family=sm.families.Binomial()).fit()
    pearson = float(res.pearson_chi2 / res.df_resid)
    p_bar = df["n_pass"].sum() / df["n_organoids"].sum()
    binom_sd = np.sqrt(p_bar * (1 - p_bar) / df["n_organoids"].mean())
    return {
        "pearson_dispersion": round(pearson, 2),
        "observed_sd_pass_rate": round(float(df["pass_rate"].std(ddof=1)), 3),
        "binomial_only_sd": round(float(binom_sd), 3),
        "effective_sample_size_note":
            "40 runs, not {} organoids".format(int(df["n_organoids"].sum())),
    }


def effective_df(df: pd.DataFrame) -> dict:
    x = design(df)
    clusters = variable_clusters(x)
    return {
        "n_protocol_variables": len(protocol.NAMES),
        "n_separable_factors": len(clusters),
        "clusters": clusters,
        "runs_per_factor": round(len(df) / max(len(clusters), 1), 1),
    }
