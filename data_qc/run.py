"""Module 5 entry point: inject known artifacts, run the detectors, report the
rates honestly including the ones that are bad."""
from __future__ import annotations

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.paths import REPORTS, save_fig, save_table
from data_qc import artifacts, detectors

warnings.filterwarnings("ignore")

N_REPEATS = 40
EDGE_ODDS_RATIO = 0.55      # edge wells pass at about half the odds
DRIFT_PER_BATCH = -0.18     # logit units per batch
LOT_SHIFT = -0.9            # logit units on one lot


def score(name: str, detect, make_dirty, make_clean, n: int = N_REPEATS) -> dict:
    hits, false_alarms, extras = 0, 0, []
    for seed in range(n):
        dirty = make_dirty(seed)
        res = detect(dirty)
        hits += bool(res["detected"])
        extras.append(res)
        clean = make_clean(seed)
        false_alarms += bool(detect(clean)["detected"])
    return {"artifact": name, "repeats": n,
            "detection_rate": round(hits / n, 3),
            "false_alarm_rate_on_clean_data": round(false_alarms / n, 3),
            "_results": extras}


def fig_plate_heatmap(wells: pd.DataFrame, title: str, name: str) -> None:
    grid = np.full((8, 12), np.nan)
    agg = wells.groupby("well").apply(
        lambda g: g["n_pass"].sum() / g["n_organoids"].sum(), include_groups=False)
    for well, value in agg.items():
        grid["ABCDEFGH".index(well[0]), int(well[1:]) - 1] = value
    fig, ax = plt.subplots(figsize=(6.2, 4))
    im = ax.imshow(grid, cmap="viridis")
    fig.colorbar(im, ax=ax, label="pass rate")
    ax.set_xticks(range(12), range(1, 13), fontsize=7)
    ax.set_yticks(range(8), list("ABCDEFGH"), fontsize=7)
    ax.set_title(title, fontsize=9)
    save_fig(fig, name); plt.close(fig)


def fig_cusum(clean, dirty) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(clean.index, clean.to_numpy(), "-o", ms=4, label="clean")
    ax.plot(dirty.index, dirty.to_numpy(), "-s", ms=4, label="drift injected")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("batch"); ax.set_ylabel("cumulative standardised residual")
    ax.set_title("Control chart on the protocol-adjusted residual", fontsize=9)
    ax.legend(fontsize=8)
    save_fig(fig, "qc_cusum.png"); plt.close(fig)


def main() -> None:
    historical = artifacts.load_historical()

    def clean(seed: int) -> pd.DataFrame:
        return artifacts.nuisance_free(seed)

    clean_runs = clean(0)

    # ------------------------------------------------------------ edge effect ---
    edge = score(
        "plate edge effect",
        detectors.detect_edge_effect,
        lambda s: artifacts.inject_edge_effect(
            artifacts.well_level(clean(s), seed=s), EDGE_ODDS_RATIO, seed=s + 500),
        lambda s: artifacts.well_level(clean(s), seed=s),
    )
    wells_clean = artifacts.well_level(clean_runs, seed=0)
    wells_dirty = artifacts.inject_edge_effect(wells_clean, EDGE_ODDS_RATIO, seed=500)
    fig_plate_heatmap(wells_clean, "Clean wells", "qc_plate_clean.png")
    fig_plate_heatmap(wells_dirty, "Edge effect injected", "qc_plate_edge_effect.png")

    # -------------------------------------------------------------- mislabel ---
    truth_labels = {}

    def make_mislabel(seed):
        dirty, picked = artifacts.inject_mislabel(clean(seed), seed=seed)
        truth_labels[seed] = picked
        return dirty

    mislabel = score("mislabelled cell line", detectors.detect_mislabel,
                     make_mislabel, clean)
    correct = sum(1 for seed, res in enumerate(mislabel["_results"])
                  if res["detected"] and res["flagged_run"] in truth_labels.get(seed, []))
    mislabel["detected_and_identified_the_right_run"] = round(correct / mislabel["repeats"], 3)

    # ----------------------------------------------------------------- drift ---
    drift = score("protocol drift across batches", detectors.detect_drift,
                  lambda s: artifacts.inject_drift(clean(s), DRIFT_PER_BATCH, seed=s),
                  clean)
    fig_cusum(detectors.detect_drift(clean_runs)["cusum"],
              detectors.detect_drift(artifacts.inject_drift(clean_runs, DRIFT_PER_BATCH, 0))["cusum"])

    # --------------------------------------------------------------- bad lot ---
    bad_lot_name = "LOT_2"

    def make_lot(seed):
        return artifacts.inject_bad_lot(clean(seed), bad_lot_name, LOT_SHIFT, seed=seed)

    lot = score("bad matrix lot", detectors.detect_bad_lot, make_lot, clean)
    lot_right = sum(1 for res in lot["_results"]
                    if res["detected"] and res.get("flagged_lot") == bad_lot_name)
    lot["detected_and_named_the_right_lot"] = round(lot_right / lot["repeats"], 3)

    # What the detectors say about the runs as they were actually recorded.
    hist = {
        "drift": {k: v for k, v in detectors.detect_drift(historical).items() if k != "cusum"},
        "bad_lot": {k: v for k, v in detectors.detect_bad_lot(historical).items() if k != "table"},
        "mislabel": {k: v for k, v in detectors.detect_mislabel(historical).items() if k != "table"},
    }
    save_table(detectors.detect_bad_lot(historical)["table"], "qc_historical_lot_residuals.csv")

    summary = pd.DataFrame([{k: v for k, v in d.items() if not k.startswith("_")}
                            for d in (edge, mislabel, drift, lot)])
    save_table(summary, "qc_detection_rates.csv")
    save_table(detectors.detect_bad_lot(make_lot(0))["table"], "qc_lot_residuals.csv")
    save_table(detectors.detect_mislabel(make_mislabel(0))["table"].head(10),
               "qc_mislabel_scores.csv")

    lines = [
        "# Module 5: catching artifacts that are not biology",
        "",
        "Four artifacts are injected into a copy of the simulated data, each one with a known",
        "size and a known location, and each detector is scored on how often it fires when the",
        "artifact is present and how often it fires when it is not.",
        "",
        "## What was injected",
        "",
        f"- plate edge effect: odds of passing multiplied by {EDGE_ODDS_RATIO} in edge wells",
        f"- mislabelled cell line: one run of {len(clean_runs)} given another line's label",
        f"- protocol drift: {DRIFT_PER_BATCH} logit units per batch, protocol unchanged",
        f"- bad matrix lot: {LOT_SHIFT} logit units on {bad_lot_name}",
        "",
        "The well-level table used for the edge effect is built in data_qc/artifacts.py by",
        "splitting each run's organoids across six wells of a full 96-well plate. The 40",
        "historical runs were only ever recorded at run level, so this is a reconstruction, and",
        "it assumes the historical plates used edge wells at all.",
        "",
        "## Detection rates",
        "",
        "```", summary.to_string(index=False), "```", "",
        "The control dataset is not the 40 runs as recorded. Those already contain real batch,",
        "lot, operator and passage structure, so a detector that fired on them would be right,",
        "not wrong. The control is a rebuilt version of the same 40 protocol settings with the",
        "same donor biology and none of that nuisance structure, which is what makes the false",
        "alarm column mean something.",
        "",
        "## Reading these numbers",
        "",
        f"- The edge effect is the easiest of the four, at {edge['detection_rate']:.0%}, because",
        "  the comparison can be made inside a run. Edge and interior wells of one run share the",
        "  protocol, the donor, the batch and the operator, so nothing else can explain the gap.",
        f"- The mislabelled line is detected {mislabel['detection_rate']:.0%} of the time and the",
        f"  right run is named {mislabel['detected_and_identified_the_right_run']:.0%} of the",
        f"  time, against a false alarm rate of "
        f"{mislabel['false_alarm_rate_on_clean_data']:.0%} on data with no swap in it. That is",
        "  no better than guessing. One swapped label moves one residual, and run to run",
        "  variation is already large, so the swap is invisible. This detector should not be",
        "  shipped. A label check belongs upstream in sample tracking, not downstream in the",
        "  statistics.",
        f"- Drift is detected {drift['detection_rate']:.0%} of the time at "
        f"{abs(DRIFT_PER_BATCH)} logit units per batch, which is a large drift. The detector",
        "  needs the protocol to be adjusted for first, otherwise a protocol that happened to",
        "  change over the same period produces the same trend.",
        f"- The bad lot is detected {lot['detection_rate']:.0%} of the time and the right lot is",
        f"  named {lot['detected_and_named_the_right_lot']:.0%} of the time. This is the",
        "  detector to distrust most: module 2 showed lot and batch have Cramer's V around 0.7",
        "  in this dataset, so a lot hit and a batch hit are close to the same event. The",
        "  detector is a reason to pull the lot records and look, not evidence about the lot.",
        "",
        "## The same detectors on the 40 runs as recorded",
        "",
        "```", json.dumps(hist, indent=2, default=str), "```", "",
        "These are not false alarms. The historical data really does drift and really does have",
        "a weak lot, because the simulator put them there. What the detectors cannot do is say",
        "which of the two it is: module 2 measured Cramer's V around 0.7 between lot and batch",
        "in this design, so the drift signal and the lot signal are largely the same evidence.",
        "",
        "## What would make these easier",
        "",
        "1. Record well positions. The edge detector only works because positions exist; the",
        "   other three would all improve with a position column.",
        "2. Run the same control condition on every plate. Drift detection on a fixed control is",
        "   a one-line control chart and needs no protocol model at all.",
        "3. Break the lot and batch confounding deliberately, by holding one lot back and using",
        "   it across several weeks. Without that, no amount of statistics separates them.",
        "4. Keep a sample manifest with line identity verified independently, for example by",
        "   genotyping, rather than inferring a swap from residuals.",
    ]
    (REPORTS / "05_data_quality.md").write_text("\n".join(lines) + "\n")
    print("module 5 done:\n" + summary.to_string(index=False))


if __name__ == "__main__":
    main()
