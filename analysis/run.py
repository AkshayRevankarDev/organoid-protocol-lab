"""Module 2 entry point: the first-two-weeks analysis of the 40 simulated runs."""
from __future__ import annotations

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import audit, importance, models, posthoc, scrna, validation
from analysis.data import design, load_runs
from common.paths import DATA, REPORTS, save_fig, save_table

warnings.filterwarnings("ignore")

MAIN_SPECS = ["intercept_only", "ridge_linear", "lasso_linear",
              "ridge_quadratic", "ridge_quadratic_adjusted", "glm_unpenalised"]


# ------------------------------------------------------------------ figures ---

def fig_design(df: pd.DataFrame) -> None:
    x = design(df)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    c = x.corr(method="spearman")
    im = axes[0].imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0].set_xticks(range(len(c)), c.columns, rotation=90, fontsize=6)
    axes[0].set_yticks(range(len(c)), c.columns, fontsize=6)
    axes[0].set_title("Realised correlation between protocol variables", fontsize=9)
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    cov = pd.crosstab(df["variant"], df["line"])
    im2 = axes[1].imshow(cov, cmap="Greys", vmin=0, vmax=cov.to_numpy().max())
    axes[1].set_xticks(range(cov.shape[1]), cov.columns, fontsize=7)
    axes[1].set_yticks(range(cov.shape[0]), cov.index, fontsize=6)
    axes[1].set_title("Runs per protocol variant and line (partial design)", fontsize=9)
    fig.colorbar(im2, ax=axes[1], fraction=0.046)
    save_fig(fig, "analysis_design_audit.png"); plt.close(fig)


def fig_validation(long: pd.DataFrame) -> None:
    piv = long.pivot(index="model", columns="scheme", values="brier")
    order = ["random_kfold", "leave_one_batch_out", "leave_one_line_out"]
    piv = piv[order].sort_values("leave_one_batch_out")
    fig, ax = plt.subplots(figsize=(8.5, 4))
    w = 0.26
    pos = np.arange(len(piv))
    for i, col in enumerate(order):
        ax.bar(pos + i * w, piv[col], width=w, label=col)
    ax.set_xticks(pos + w, piv.index, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Brier score (lower is better)")
    ax.set_title("Same models, three validation schemes", fontsize=10)
    ax.legend(fontsize=8)
    save_fig(fig, "analysis_validation.png"); plt.close(fig)


def fig_importance(imp: pd.DataFrame, truth: pd.DataFrame) -> None:
    d = imp.set_index("variable").join(truth)
    d = d.sort_values("effect")
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    y = np.arange(len(d))
    ax.hlines(y, d["lo95"], d["hi95"], color="steelblue", lw=2)
    ax.plot(d["effect"], y, "o", color="steelblue", label="estimated (95% bootstrap)")
    ax.plot(d["mu"], y, "x", color="crimson", label="hidden ground truth")
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(y, d.index, fontsize=8)
    ax.set_xlabel("change in logit(pass rate), 25th to 75th percentile")
    ax.set_title("Estimated effects against the truth the simulator used", fontsize=10)
    ax.legend(fontsize=8)
    save_fig(fig, "analysis_importance.png"); plt.close(fig)


def fig_posthoc(train: pd.DataFrame, future: pd.DataFrame, spec_name: str, alpha: float) -> None:
    f = models.fit(models.SPECS[spec_name], train, alpha=alpha)
    p = f.predict(future)
    fig, ax = plt.subplots(figsize=(5, 4.6))
    seen = future["line"].isin(set(train["line"]))
    ax.scatter(p[seen.to_numpy()], future.loc[seen, "pass_rate"], label="lines seen in training")
    ax.scatter(p[~seen.to_numpy()], future.loc[~seen, "pass_rate"], marker="^", label="new line")
    lim = [0, max(0.6, float(max(p.max(), future["pass_rate"].max())) + 0.05)]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("predicted pass rate"); ax.set_ylabel("observed pass rate")
    ax.set_title(f"12 runs generated after the model was built\n({spec_name})", fontsize=9)
    ax.legend(fontsize=8)
    save_fig(fig, "analysis_posthoc.png"); plt.close(fig)


# ------------------------------------------------------- decline-to-draw ---

def declined_conclusions(df: pd.DataFrame, diag: dict) -> list[str]:
    """Built from the diagnostics actually computed above, not from a fixed list."""
    out = []
    clusters = {k: v for k, v in diag["effective_df"]["clusters"].items() if len(v) > 1}
    if diag["max_vif"] > 10:
        out.append(
            f"No statement that a single named variable caused a change in pass rate. "
            f"The largest variance inflation factor in this design is {diag['max_vif']:.0f}, "
            f"and the {len(diag['effective_df']['clusters'])} separable factors below bundle "
            f"variables that were moved together: " +
            "; ".join(f"{k}: {', '.join(v)}" for k, v in clusters.items()) + ".")
    v_lot = diag["confounding"].loc["batch", "matrix_lot"]
    if v_lot > 0.5:
        out.append(
            f"No statement about matrix lot. Lot and batch have Cramer's V {v_lot:.2f} in this "
            f"design, so a lot effect and a batch effect are too entangled to separate with 40 runs.")
    if abs(diag["passage"]["spearman_passage_vs_batch"]) > 0.8:
        out.append(
            f"No statement about passage number. Passage and batch order have Spearman "
            f"{diag['passage']['spearman_passage_vs_batch']:.2f}, so passage drift, operator "
            f"change and calendar drift cannot be told apart.")
    if diag["overdispersion"]["pearson_dispersion"] > 2:
        out.append(
            f"No p-value or interval computed as if organoids were independent. Pearson "
            f"dispersion is {diag['overdispersion']['pearson_dispersion']}, so the "
            f"{int(df['n_organoids'].sum())} organoids carry roughly the information of "
            f"{len(df)} runs.")
    if diag["grade"]["inert_variables_falsely_flagged"]:
        out.append(
            "No variable treated as real on the strength of a bootstrap interval alone. In this "
            "run the method flagged " +
            ", ".join(diag["grade"]["inert_variables_falsely_flagged"]) +
            ", which have next to no effect in the simulator, while missing " +
            (", ".join(diag["grade"]["drivers_missed"]) or "nothing") + ".")
    if diag["replication"]["variants_on_all_three_lines"] < diag["replication"]["n_variants"] / 2:
        out.append(
            f"No line-specific recommendation. Only "
            f"{diag['replication']['variants_on_all_three_lines']} of "
            f"{diag['replication']['n_variants']} protocol variants were run on all three lines, "
            f"so a line by protocol interaction is not estimable for most variants.")
    sc = diag["scrna"]
    out.append(
        f"No mechanism from the single-cell data. With {sc['n_runs_with_scrna']} runs, only a "
        f"Spearman correlation above {sc['min_detectable_spearman_at_n8']} could reach p < 0.05, "
        f"and testing every protocol variable against every cell state would be "
        f"{sc['comparisons_if_all_variables_tested']} comparisons.")
    row = diag["wide"].set_index("model").loc[diag["best_model"]]
    out.append(
        f"No quoting of the random k-fold number as performance on a new batch. For "
        f"{diag['best_model']} the Brier score changes by {row['inflation_batch']:+.3f} when whole "
        f"batches are held out, and by {row['net_batch']:+.3f} net of the change in a model that "
        f"has nothing to memorise.")
    c = diag["chosen"]
    if c["lo95"] <= 0:
        out.append(
            f"No claim that the model predicts new runs usefully. On the 12 later runs the model "
            f"cross-validation chose changes mean absolute error by {-c['gain']:+.3f} against "
            f"predicting the training mean; the 95% bootstrap interval on the gain is "
            f"[{c['lo95']:.3f}, {c['hi95']:.3f}].")
    return out


# ------------------------------------------------------------------- main ---

def main() -> None:
    df = load_runs()
    gt = json.loads((DATA / "ground_truth.json").read_text())
    truth = pd.DataFrame(gt["true_importance"]).T

    # 1. audit
    conf = audit.confounding_matrix(df)
    vif = audit.vif_table(df)
    corr_pairs = audit.realised_correlations(df)
    pvn = audit.protocol_vs_nuisance(df)
    rep = audit.replication(df)
    disp = audit.overdispersion(df)
    eff = audit.effective_df(df)
    save_table(vif, "audit_vif.csv")
    save_table(corr_pairs, "audit_correlated_pairs.csv")
    save_table(pvn, "audit_protocol_vs_nuisance.csv")
    save_table(conf.reset_index(names="factor"), "audit_confounding.csv")
    fig_design(df)

    # 2. models and validation
    long, wide = validation.leakage_table(df, MAIN_SPECS)
    # Rounded: these solvers are iterative, and digits past here are solver roundoff,
    # not a difference anyone could act on.
    save_table(long.round(6), "validation_long.csv")
    save_table(wide.round(6), "validation_by_scheme.csv")
    fig_validation(long)
    best_model = str(wide[wide["model"].isin(MAIN_SPECS)]
                     .sort_values("leave_one_batch_out").iloc[0]["model"])

    # 3. importance with uncertainty, graded against the hidden truth
    spec = models.SPECS["ridge_quadratic"]
    alpha = validation.select_alpha(spec, df)
    imp = importance.bootstrap_importance(df, spec, alpha, n_boot=500)
    grade = importance.grade_against_truth(imp)
    graded_table = grade.pop("table")
    save_table(imp, "importance_bootstrap.csv")
    save_table(graded_table, "importance_vs_truth.csv")
    fig_importance(imp, truth)

    # factor level: the question the design can actually answer
    groups = eff["clusters"]
    gspec = models.Spec("grouped_ridge", models.make_group_features(groups, design(df)), "ridge",
                        models.ALPHA_GRID, "one factor per inseparable cluster")
    galpha = validation.select_alpha(gspec, df)
    gimp = importance.bootstrap_importance(df, gspec, galpha, n_boot=500, seed_stream=12)
    driver_set = set(gt["true_drivers"])
    gimp["members"] = gimp["variable"].map(lambda g: ", ".join(groups.get(g, [])))
    gimp["contains_true_driver"] = gimp["variable"].map(
        lambda g: bool(set(groups.get(g, [])) & driver_set))
    save_table(gimp, "importance_factor_level.csv")

    # 4. single cell
    sc = scrna.load()
    comp = scrna.compositions(sc)
    sc_corr = scrna.composition_vs_pass_rate(sc)
    sc_diag = scrna.confounding_of_the_subset(sc)
    save_table(comp, "scrna_compositions.csv")
    save_table(sc_corr, "scrna_vs_pass_rate.csv")

    # 5. prospective test on runs made after the model
    ph = posthoc.run(MAIN_SPECS)
    save_table(ph, "posthoc_scores.csv")
    future = load_runs("posthoc_runs.csv")
    # The headline is the model cross-validation chose before these runs existed.
    # The best of the rest is picked on the test runs, so it is only a hindsight number.
    chosen = posthoc.gain_over_mean(best_model)
    scored = ph[(ph["subset"] == "all") & ph["model"].isin(MAIN_SPECS)
                & (ph["model"] != "intercept_only")]
    hindsight = posthoc.gain_over_mean(str(scored.sort_values("mae_pass_rate").iloc[0]["model"]))
    save_table(pd.DataFrame([{"choice": "cross_validation", **chosen},
                             {"choice": "hindsight", **hindsight}]).round(4), "posthoc_gain.csv")
    fig_posthoc(df, future, best_model, validation.select_alpha(models.SPECS[best_model], df))

    diag = {
        "max_vif": float(vif["vif"].max()), "confounding": conf,
        "passage": audit.passage_confounding(df), "overdispersion": disp,
        "replication": rep, "effective_df": eff, "grade": grade, "scrna": sc_diag,
        "wide": wide, "best_model": best_model,
        "chosen": chosen, "hindsight": hindsight,
    }
    declines = declined_conclusions(df, diag)

    # ------------------------------------------------------------- report ---
    lines = [
        "# Module 2: what two weeks with 40 simulated runs can and cannot settle",
        "",
        "In-silico data throughout. The hidden truth in data/ground_truth.json is used only",
        "to grade the analysis at the end, never to fit anything.",
        "",
        "## 1. Audit before any model",
        "",
        f"- {rep['n_runs']} runs, {rep['n_variants']} protocol variants, "
        f"{rep['variant_line_combinations']} variant by line combinations",
        f"- {rep['variants_on_all_three_lines']} variants were run on all three lines; "
        f"{rep['repeated_variant_line_pairs']} variant by line pairs were repeated at all",
        f"- largest variance inflation factor: {vif['vif'].max():.0f} "
        f"({vif.iloc[0]['variable']})",
        f"- {len(corr_pairs)} variable pairs correlate at |rho| >= 0.5 in the runs actually done",
        f"- 15 protocol variables collapse to {eff['n_separable_factors']} separable factors, "
        f"about {eff['runs_per_factor']} runs per factor",
        f"- Pearson dispersion {disp['pearson_dispersion']}: run to run variation, protocol "
        f"differences included, is far larger than binomial sampling of organoids ({disp['observed_sd_pass_rate']} observed sd "
        f"against {disp['binomial_only_sd']} expected from counting alone)",
        "",
        "Confounding between the nuisance factors (Cramer's V):",
        "", "```", conf.to_string(), "```", "",
        "Separable factors:", "",
        "```",
        "\n".join(f"{k}: {', '.join(v)}" for k, v in sorted(eff["clusters"].items())),
        "```",
        "",
        "## 2. Validation scheme decides the answer",
        "",
        "Brier score, lower is better. Nested: the penalty is chosen inside each training fold.",
        "", "```", wide.round(4).to_string(index=False), "```", "",
        f"Best model under leave-one-batch-out: {best_model}.",
        "Random k-fold splits runs from the same batch across train and test. The inflation",
        "columns are the rise in score when whole groups are held out. Not all of that is",
        "leakage: intercept_only has nothing to memorise and still rises, because a whole batch",
        "is harder to predict than a random fifth of the runs. The net columns subtract that.",
        "",
        "## 3. Variable importance, and how wrong it is",
        "",
        f"Ridge with squared terms, penalty {alpha:.4g} chosen by leave-one-batch-out,",
        "500 bootstrap resamples taken over runs.",
        "", "```",
        graded_table[["variable", "effect", "lo95", "hi95", "excludes_zero", "mu", "mu_star", "label"]]
        .round(3).to_string(index=False),
        "```", "",
        f"- rank correlation with the truth: {grade['spearman_rank_vs_truth']}",
        f"- true drivers recovered: {grade['drivers_recovered'] or 'none'}",
        f"- true drivers missed: {grade['drivers_missed'] or 'none'}",
        f"- variables labelled inert that were flagged: "
        f"{grade['inert_variables_falsely_flagged'] or 'none'}",
        f"- mean absolute error of the effect estimates: {grade['mean_abs_error_logit']} in "
        f"logit units",
        "",
        "At factor level, where the design is not degenerate. Each factor is the signed mean",
        "of its members, with signs taken from the first member listed, so a factor's sign is",
        "only interpretable relative to that member:",
        "", "```",
        gimp[["variable", "members", "effect", "lo95", "hi95", "excludes_zero",
              "contains_true_driver"]].round(3).to_string(index=False),
        "```", "",
        "## 4. Single-cell subset",
        "",
        "```", json.dumps(sc_diag, indent=2), "```", "",
        "Composition against pass rate, centered log ratio:", "",
        "```", sc_corr.to_string(index=False), "```", "",
        "## 5. The only prospective number here",
        "",
        "Fit on the 40 runs, then predict 12 runs generated afterwards with new protocol",
        "variants, new batches, later passages and one cell line never seen.",
        "", "```", ph.to_string(index=False), "```", "",
        f"Held-out pass rates: {posthoc.baseline_spread(future)}",
        f"The model chosen by leave-one-batch-out, before these runs existed, is {chosen['model']}.",
        f"Its mean absolute error is {chosen['mae']:.4f} against {chosen['mae'] + chosen['gain']:.4f} "
        f"for predicting the training mean: a gain of {chosen['gain']:.3f}, 95% paired bootstrap",
        f"interval [{chosen['lo95']:.3f}, {chosen['hi95']:.3f}] over 12 runs. That is the result.",
        "",
        f"In hindsight the best of these models was {hindsight['model']}, with error "
        f"{hindsight['mae']:.4f} and a gain of",
        f"{hindsight['gain']:.3f} [{hindsight['lo95']:.3f}, {hindsight['hi95']:.3f}]. It was picked "
        "by looking at the 12 runs, so it is optimistic and is",
        "not a prospective result.",
        "",
        "The new_line rows cover 3 runs whose pass rates sit near the overall mean. A low error",
        "there is not evidence that a model transfers to a new donor.",
        "",
        "## 6. Conclusions I decline to draw from this dataset",
        "",
    ]
    lines += [f"{i + 1}. {t}" for i, t in enumerate(declines)]
    lines += [
        "",
        "## 7. What I would ask the lab for",
        "",
        "In priority order, with the reason each one exists:",
        "",
        "1. A noise floor. The same protocol repeated across at least three days, two matrix",
        "   lots and two operators, on all three lines. Without it no effect size has a scale,",
        f"   and the current dispersion of {disp['pearson_dispersion']} mixes",
        "   protocol effects with run to run noise and cannot say how much is which.",
        "2. A blocked screen that breaks the correlations above. The pairs in",
        "   results/tables/audit_correlated_pairs.csv were always moved together, so the design,",
        "   not the biology, is what makes them inseparable.",
        "3. One matrix lot held back and used across several batches, so lot can be",
        "   separated from batch.",
        "4. Every candidate variant run on all three lines before any line-specific claim.",
        "5. Single-cell on paired high and low pass-rate runs from the same batch, rather than",
        "   eight scattered runs, if the single-cell data is meant to answer anything causal.",
        "",
        "Module 4 turns items 1 and 2 into an actual design and a sequential plan.",
    ]
    (REPORTS / "02_analysis.md").write_text("\n".join(lines) + "\n")
    print(f"module 2 done: {len(declines)} declined conclusions, best model {best_model}, "
          f"prospective MAE gain {chosen['gain']:.3f} "
          f"[{chosen['lo95']:.3f}, {chosen['hi95']:.3f}]")


if __name__ == "__main__":
    main()
