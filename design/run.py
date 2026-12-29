"""Module 4 entry point: design of experiments, a sequential loop, and the
replication arithmetic that decides whether any of it is worth running."""
from __future__ import annotations

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.paths import DATA, REPORTS, TABLES, save_fig, save_table
from design import lab, plate, replicates, strategies

warnings.filterwarnings("ignore")

N_SEEDS = 10
N_SPACE = 6


def screen_space(n: int = N_SPACE) -> list[str]:
    """Variables to optimise, chosen from module 2's factor-level screen.

    One representative per factor, ordered by the size of the factor's estimated
    effect. This uses analysis output only. It does not look at the simulator,
    which is the point: a real project has to choose from a screen like this one,
    including its mistakes.
    """
    factors = pd.read_csv(TABLES / "importance_factor_level.csv")
    per_variable = pd.read_csv(TABLES / "importance_bootstrap.csv").set_index("variable")
    factors = factors.assign(abs_effect=factors["effect"].abs()) \
                     .sort_values("abs_effect", ascending=False)
    chosen = []
    for _, row in factors.iterrows():
        members = [m.strip() for m in str(row["members"]).split(",")]
        chosen.append(max(members, key=lambda m: abs(per_variable.loc[m, "effect"])))
        if len(chosen) == n:
            break
    return chosen


def fig_regret(curves: pd.DataFrame, optimum: float, title: str, name: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for method, grp in curves.groupby("method"):
        stats_ = grp.groupby("runs_used")["regret"]
        mean = stats_.mean()
        lo = stats_.quantile(0.1)
        hi = stats_.quantile(0.9)
        ax.plot(mean.index, mean.to_numpy(), "-o", ms=4, label=method)
        ax.fill_between(mean.index, lo.to_numpy(), hi.to_numpy(), alpha=0.18)
    ax.set_xlabel("runs used"); ax.set_ylabel("simple regret in true pass rate")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    save_fig(fig, name); plt.close(fig)


def fig_plate(layout: pd.DataFrame) -> None:
    kinds = {"edge": 0, "empty": 1, "control": 2, "condition": 3}
    grid = np.zeros((8, 12))
    for _, r in layout.iterrows():
        grid["ABCDEFGH".index(r["row"]), int(r["col"]) - 1] = kinds[r["kind"]]
    fig, ax = plt.subplots(figsize=(6.2, 4))
    ax.imshow(grid, cmap="viridis")
    ax.set_xticks(range(12), range(1, 13), fontsize=7)
    ax.set_yticks(range(8), list("ABCDEFGH"), fontsize=7)
    for _, r in layout[layout["kind"] == "control"].iterrows():
        ax.text(int(r["col"]) - 1, "ABCDEFGH".index(r["row"]), "C",
                ha="center", va="center", color="white", fontsize=7)
    ax.set_title("One round: edge wells empty, controls marked C, positions randomised",
                 fontsize=9)
    save_fig(fig, "design_plate_layout.png"); plt.close(fig)


def main() -> None:
    fixed = lab.reference_settings()
    gt = json.loads((DATA / "ground_truth.json").read_text())

    spaces = {
        "from_the_screen": screen_space(),
        "oracle_true_drivers": gt["true_drivers"],
    }

    results = {}
    optima = {}
    for label, space in spaces.items():
        optimum, best_cond = lab.space_optimum(space, fixed)
        optima[label] = optimum
        curves = strategies.compare(space, fixed, optimum, range(N_SEEDS))
        curves["space"] = label
        results[label] = curves
        fig_regret(curves, optimum,
                   f"Search space: {label}\n{len(space)} variables, "
                   f"{strategies.N_ROUNDS} rounds of {strategies.BATCH_SIZE}",
                   f"design_regret_{label}.png")
    all_curves = pd.concat(results.values(), ignore_index=True)
    save_table(all_curves, "design_regret_curves.csv")

    final = (all_curves[all_curves["runs_used"] == strategies.BATCH_SIZE * strategies.N_ROUNDS]
             .groupby(["space", "method"])
             .agg(mean_regret=("regret", "mean"), sd_regret=("regret", "std"),
                  best_regret=("regret", "min"), worst_regret=("regret", "max"),
                  mean_best_pass_rate=("best_true_pass_rate", "mean"))
             .round(4).reset_index())
    save_table(final, "design_final_regret.csv")

    # Rounds needed to get within one noise-floor of the optimum.
    nf = replicates.noise_floor()
    noise_data = nf.pop("data")
    save_table(noise_data, "design_noise_floor_runs.csv")
    mde = replicates.minimum_detectable_effect(nf["sd_across_all_runs"])
    save_table(mde, "design_min_detectable_effect.csv")
    pseudo = replicates.pseudo_replication(n_sim=300)

    cap = plate.capacity()
    layout = plate.layout([f"COND_{i + 1}" for i in range(strategies.BATCH_SIZE)], seed=3)
    save_table(layout, "design_plate_layout.csv")
    fig_plate(layout)

    reached = []
    for label in spaces:
        sub = all_curves[(all_curves["space"] == label)]
        for method, grp in sub.groupby("method"):
            within = grp[grp["regret"] <= nf["sd_across_all_runs"]]
            runs = int(within["runs_used"].min()) if len(within) else -1
            reached.append({"space": label, "method": method,
                            "runs_to_reach_noise_floor": runs if runs > 0 else "not reached",
                            "seeds_that_reached": int(within["seed"].nunique())})
    reached = pd.DataFrame(reached)
    save_table(reached, "design_runs_to_noise_floor.csv")

    lines = [
        "# Module 4: designing the next experiments",
        "",
        "In-silico throughout. A simulated lab executes every condition any method proposes,",
        "and all three methods are charged the same budget.",
        "",
        "## The practical limits this is designed inside",
        "",
        "```", json.dumps(cap, indent=2), "```",
        "",
        f"- {strategies.BATCH_SIZE} conditions per round, {plate.WELLS_PER_CONDITION} "
        f"wells each, {cap['control_wells']} control wells on every plate",
        f"- {cap['edge_wells_excluded']} edge wells left empty rather than used and corrected",
        f"- {strategies.TURNAROUND_DAYS} days per round, so {strategies.N_ROUNDS} rounds is "
        f"{strategies.N_ROUNDS * strategies.TURNAROUND_DAYS} days of calendar time",
        f"- {strategies.BATCH_SIZE * strategies.N_ROUNDS} runs in total, the same budget the "
        f"historical dataset used",
        "- condition positions randomised within the interior wells, so a position effect cannot",
        "  line up with a condition",
        "- each round is one differentiation day, so a round is also a block",
        "",
        "## Which variables to optimise",
        "",
        f"- chosen from the module 2 screen: {spaces['from_the_screen']}",
        f"- the variables the simulator actually uses: {spaces['oracle_true_drivers']}",
        f"- overlap: {sorted(set(spaces['from_the_screen']) & set(spaces['oracle_true_drivers']))}",
        "",
        "The second list is run only as a reference. A real project cannot have it. The gap",
        "between the two regret curves is the cost of choosing a search space from 40",
        "confounded runs.",
        "",
        "## Regret after five rounds",
        "",
        f"Best achievable true pass rate inside each space: "
        f"{ {k: round(v, 3) for k, v in optima.items()} }",
        "", "```", final.to_string(index=False), "```", "",
        "Read across the two spaces rather than down one. Given the right five variables, the",
        "sequential method wins clearly and the fixed design is the worst of the three. Given",
        "the six variables the screen chose, the ordering reverses: the fixed design is best and",
        "the sequential method is both worse on average and far more variable across seeds. The",
        "sequential method commits early to a region, so it is the one that suffers most when",
        "half the variables it is tuning do nothing. That is an argument for spending part of",
        "the budget on a blocked screen before starting a sequential loop, not an argument",
        "against sequential methods.",
        "",
        "A fractional factorial evaluates the same corner points every time, so its spread",
        "across seeds comes only from which block each point lands in, not from the conditions",
        "chosen. That is a real property of a fixed design, not a bug in the comparison.",
        "",
        "Runs needed before the remaining regret drops below one noise floor "
        f"({nf['sd_across_all_runs']:.3f} in pass rate):",
        "", "```", reached.to_string(index=False), "```", "",
        "## Noise floor",
        "",
        "The same protocol repeated across days, matrix lots and operators.",
        "", "```", json.dumps(nf, indent=2), "```", "",
        "Smallest difference in pass rate a two-arm comparison can detect at 80% power,",
        "counting runs as the unit:",
        "", "```", mde.to_string(index=False), "```", "",
        "This is the number that decides whether a screen is worth running at all. With "
        f"{nf['sd_across_all_runs']:.3f} run to run spread, a four-run arm cannot see a "
        f"{float(mde.iloc[1]['min_detectable_difference_in_pass_rate']) - 0.05:.2f} point effect, "
        "let alone a smaller one.",
        "",
        "## Biological and technical replicates",
        "",
        "Null experiment: both arms get the identical protocol, so every significant result is",
        "a false positive. Nominal rate 0.05.",
        "", "```", json.dumps(pseudo, indent=2), "```", "",
        "Reading those four numbers in order gives the whole rule:",
        "",
        f"- pooling organoids and testing counts: "
        f"{pseudo['false_positive_rate_organoids_pooled_separate_days']:.0%} false positives. "
        "Organoids in a well are not independent samples of the protocol.",
        f"- run-level test, but the two arms on different days: "
        f"{pseudo['false_positive_rate_runs_separate_days']:.0%}. Using the right unit does not "
        "help when the arm is confounded with the plate day.",
        f"- run-level test, arms interleaved on one plate-day, unpaired: "
        f"{pseudo['false_positive_rate_runs_interleaved_same_day']:.0%}. Blocking fixes the",
        "  confounding, and leaving the line structure out of the test makes it conservative.",
        f"- the same experiment paired by cell line: "
        f"{pseudo['false_positive_rate_runs_interleaved_paired_by_line']:.0%}, which is the",
        "  nominal rate.",
        f"- re-imaging each well three times and counting every image: "
        f"{pseudo['false_positive_rate_technical_as_biological']:.0%}. Technical replicates",
        "  shrink the standard error without adding information.",
        "",
        "So: block the comparison inside a plate-day, treat the run as the unit, keep the line",
        "in the model, and never let a technical replicate into the denominator.",
        "",
        "## A disagreement I would expect, and the compromise",
        "",
        "This section is hypothetical. It is written here because the question asks for one, and",
        "it is not a record of anything that happened.",
        "",
        "The tension I would expect is over how many conditions go on a plate. A sequential",
        "method wants eight conditions a round, six wells each, to cover the space. The people",
        "running the plates want three or four conditions with twelve wells each, because with",
        f"six wells a single pass rate has a standard error of about "
        f"{nf['sd_from_organoid_counting_alone']:.2f} from counting alone, and they have watched",
        "a promising condition evaporate on repeat too many times.",
        "",
        "Both sides are right about different things. The counting noise argument is correct and",
        "the numbers above show it. The exploration argument is also correct: with six variables",
        "and five rounds, three conditions a round is 15 points in six dimensions, which is not",
        "enough to locate anything.",
        "",
        "The compromise I would propose is to split the budget by round rather than argue about",
        "the plate. Rounds one to three run eight conditions at six wells, treated as a screen",
        "whose job is to rank, not to measure. Round four takes the best three conditions and",
        "runs them at twelve wells on all three lines, treated as a measurement. Round five is",
        "a confirmation of the single winner against the current protocol, interleaved on one",
        "plate-day and paired by line, which is the only design above that holds its false",
        "positive rate. Nothing from rounds one to three is reported as an effect size.",
        "",
        "## Limitations",
        "",
        "- The simulated lab has the same nuisance structure as the historical data, so the",
        "  methods are compared under noise that is realistic in shape but not measured from a",
        "  real assay.",
        "- Regret is computed against the best point in the search space, found by dense random",
        "  search on the simulator. That number does not exist in a real project.",
        f"- {N_SEEDS} seeds per method. The bands in the figures are 10th to 90th percentile",
        "  across seeds, not confidence intervals on a mean.",
        "- The Bayesian optimiser models the logit of the pass rate with a single-task GP and a",
        "  shared noise term. It does not model the binomial count noise, which varies with the",
        "  pass rate, and it does not model the donor effect at all.",
    ]
    (REPORTS / "04_design.md").write_text("\n".join(lines) + "\n")
    print(f"module 4 done: spaces {list(spaces)}, final regret\n{final.to_string(index=False)}")


if __name__ == "__main__":
    main()
