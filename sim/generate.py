"""Build the in-silico datasets: 40 differentiation runs plus a held-out future set.

Nothing here is real data. The hidden structure written to data/ground_truth.json
is what analysis/ is later graded against.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from common.paths import DATA, rng, write_json
from sim import core, protocol

LINES = ["LINE_A", "LINE_B", "LINE_C"]
NEW_LINE = "LINE_D"
LOTS = ["LOT_1", "LOT_2", "LOT_3"]
OPERATORS = ["OP_1", "OP_2"]

ALPHA = 11.0   # steepness of quality to pass-rate mapping


def calibrate_q50(n: int = 200) -> float:
    """Quality at which half the organoids pass, set to the median quality over a
    random sweep of the design space so pass rates are spread across 0 to 1
    instead of piling up at one end."""
    designs = protocol.sample_designs(n, rng(99))
    q = [core.quality_score({v: row[v] for v in protocol.NAMES}) for _, row in designs.iterrows()]
    return float(np.median(q))


Q50 = calibrate_q50()

# Nuisance magnitudes, on the logit scale.
SD_BATCH = 0.33
SD_PLATE = 0.18
LOT_EFFECT = {"LOT_1": 0.0, "LOT_2": -0.12, "LOT_3": -0.85}   # LOT_3 is a bad lot
OPERATOR_EFFECT = {"OP_1": 0.0, "OP_2": -0.22}
PASSAGE_SLOPE = -0.11   # per passage above passage 12


def _line_effects(gen: np.random.Generator, names: list[str]) -> pd.DataFrame:
    """Donor intercept and donor-specific morphogen sensitivity."""
    return pd.DataFrame({
        "line": names,
        "line_intercept": gen.normal(0.0, 0.55, len(names)),
        "line_wnt_sens": gen.normal(0.0, 0.70, len(names)),
    })


def _variant_library(gen: np.random.Generator, n_variants: int) -> pd.DataFrame:
    v = protocol.sample_designs(n_variants, gen)
    v.insert(0, "variant", [f"V{i + 1:02d}" for i in range(n_variants)])
    return v


def _assign_runs(gen: np.random.Generator, variants: pd.DataFrame, n_runs: int,
                 lines: list[str], batch_start: int, passage_start: int) -> pd.DataFrame:
    """Partial design: each variant goes on one to three lines, never all on all."""
    rows = []
    vlist = list(variants["variant"])
    while len(rows) < n_runs:
        for v in vlist:
            if len(rows) >= n_runs:
                break
            k = int(gen.integers(1, 4))
            for line in gen.choice(lines, size=min(k, len(lines)), replace=False):
                if len(rows) >= n_runs:
                    break
                rows.append({"variant": v, "line": str(line)})
    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=int(gen.integers(1 << 30))).reset_index(drop=True)
    df.insert(0, "run_id", [f"R{batch_start * 100 + i:04d}" for i in range(len(df))])

    # Runs are done in batches of five on consecutive differentiation days.
    per_batch = 5
    df["batch"] = [f"B{batch_start + i // per_batch:02d}" for i in range(len(df))]
    batch_index = df["batch"].str.slice(1).astype(int)
    # Matrix lots are used up in blocks of time, so lot is heavily but not
    # perfectly confounded with batch: a few runs reach back to an older vial.
    lot_idx = np.minimum((batch_index - batch_start) // 3, len(LOTS) - 1).to_numpy()
    reach_back = (gen.random(len(df)) < 0.18) & (lot_idx > 0)
    lot_idx = np.where(reach_back, lot_idx - 1, lot_idx)
    df["matrix_lot"] = [LOTS[i] for i in lot_idx]
    # One operator works the early batches, the other the later ones, with overlap.
    df["operator"] = [
        OPERATORS[0] if (b - batch_start) < 3 else (OPERATORS[1] if gen.random() < 0.8 else OPERATORS[0])
        for b in batch_index
    ]
    # Passage number climbs with calendar time within each line.
    df["passage"] = [passage_start + int(b - batch_start) + int(gen.integers(0, 2)) for b in batch_index]
    # Two runs can share a plate when they are in the same batch.
    plate_ids = []
    for b, sub in df.groupby("batch", sort=False):
        n_plates = max(1, len(sub) // 2)
        for j in range(len(sub)):
            plate_ids.append(f"P_{b}_{j % n_plates + 1}")
    df["plate"] = plate_ids
    return df.merge(variants, on="variant", how="left")


def _pass_counts(df: pd.DataFrame, line_fx: pd.DataFrame, gen: np.random.Generator):
    q = np.array([core.quality_score({v: row[v] for v in protocol.NAMES})
                  for _, row in df.iterrows()])
    fx = df.merge(line_fx, on="line", how="left")
    wnt_c = protocol.VAR["wnt_dose"].to_unit(df["wnt_dose"].to_numpy()) - 0.5

    batch_fx = {b: gen.normal(0.0, SD_BATCH) for b in sorted(df["batch"].unique())}
    plate_fx = {p: gen.normal(0.0, SD_PLATE) for p in sorted(df["plate"].unique())}

    logit = (
        ALPHA * (q - Q50)
        + fx["line_intercept"].to_numpy()
        + fx["line_wnt_sens"].to_numpy() * wnt_c
        + df["batch"].map(batch_fx).to_numpy()
        + df["plate"].map(plate_fx).to_numpy()
        + df["matrix_lot"].map(LOT_EFFECT).to_numpy()
        + df["operator"].map(OPERATOR_EFFECT).to_numpy()
        + PASSAGE_SLOPE * (df["passage"].to_numpy() - 12.0)
    )
    p = 1.0 / (1.0 + np.exp(-logit))
    n_org = gen.integers(24, 73, len(df))
    n_pass = gen.binomial(n_org, p)
    out = df.copy()
    out["quality_true"] = q
    out["p_pass_true"] = p
    out["n_organoids"] = n_org
    out["n_pass"] = n_pass
    out["pass_rate"] = n_pass / n_org
    return out, {"batch_fx": batch_fx, "plate_fx": plate_fx}


def _true_importance(n_backgrounds: int = 24) -> dict:
    """Ground-truth importance by a Morris elementary-effects screen.

    For each variable, move it from the 25th to the 75th percentile of its range
    at many randomly drawn backgrounds and record the change in logit(pass rate).
    mu_star is the mean absolute effect, sigma its spread across backgrounds,
    which is large when the variable interacts with the others. A single
    one-at-a-time sweep at the design center would miss those interactions.
    """
    gen = rng(50)
    backgrounds = protocol.sample_designs(n_backgrounds, gen)
    out = {}
    for v in protocol.VARIABLES:
        effects = []
        for _, bg in backgrounds.iterrows():
            lo = {n: bg[n] for n in protocol.NAMES}
            hi = dict(lo)
            lo[v.name] = v.from_unit(0.25)
            hi[v.name] = v.from_unit(0.75)
            effects.append(ALPHA * (core.quality_score(hi) - core.quality_score(lo)))
        effects = np.asarray(effects)
        out[v.name] = {
            "mu": float(effects.mean()),
            "mu_star": float(np.abs(effects).mean()),
            "sigma": float(effects.std(ddof=1)),
        }
    return out


def classify_drivers(importance: dict, strong: float = 0.35, weak: float = 0.1) -> dict:
    """Label variables from the measured effect sizes, not by assertion."""
    labels = {}
    for name, d in importance.items():
        if d["mu_star"] >= strong:
            labels[name] = "driver"
        elif d["mu_star"] >= weak:
            labels[name] = "weak"
        else:
            labels[name] = "inert"
    return labels


def _timecourses(df: pd.DataFrame, gen: np.random.Generator, n_runs: int = 8) -> pd.DataFrame:
    """Flow-cytometry style readouts on a few runs: marker fractions plus live count."""
    picks = df.sort_values("wnt_dose").iloc[np.linspace(0, len(df) - 1, n_runs).astype(int)]
    days = np.array([0.0, 2.0, 4.0, 7.0, 10.0, 14.0])
    rows = []
    for _, row in picks.iterrows():
        p = {v: row[v] for v in protocol.NAMES}
        t, y = core.simulate(p, n_out=400)
        for d in days:
            i = int(np.argmin(np.abs(t - d)))
            S, P, D, X, M, N = y[:, i]
            live = max(S + P + D, 1e-9)
            # Gating noise on fractions, counting noise on the total.
            fr = np.array([S, P, D]) / live
            fr = np.clip(fr + gen.normal(0.0, 0.035, 3), 1e-4, None)
            fr = fr / fr.sum()
            live_obs = max(live * np.exp(gen.normal(0.0, 0.09)), 1e-6)
            rows.append({
                "run_id": row["run_id"], "line": row["line"], "batch": row["batch"],
                "day": d, "live_k_cells": live_obs,
                "frac_S": fr[0], "frac_P": fr[1], "frac_D": fr[2],
                "viability": float((S + P + D) / max(S + P + D + X, 1e-9)) + float(gen.normal(0, 0.02)),
            })
    return pd.DataFrame(rows)


def _pseudo_scrna(df: pd.DataFrame, gen: np.random.Generator, n_runs: int = 8) -> pd.DataFrame:
    """Cell-state composition for 8 runs, with a batch effect on top of biology."""
    picks = df.sample(n_runs, random_state=int(gen.integers(1 << 30)))
    rows = []
    for _, row in picks.iterrows():
        p = {v: row[v] for v in protocol.NAMES}
        f = core.endpoint_features(p)
        comp = np.array([f["S_end"], f["P_end"], f["D_end"], f["X_end"]], dtype=float)
        comp = np.clip(comp, 1e-6, None)
        logit = np.log(comp / comp.sum())
        # Technical batch effect: a shift on the composition logits, by batch.
        # Python's hash() of a string is salted per process, so a stable digest is
        # used instead: otherwise this file changes between runs.
        batch_code = int(hashlib.md5(str(row["batch"]).encode()).hexdigest()[:8], 16)
        shift = gen.normal(0.0, 0.25, 4) * (batch_code % 7 - 3) / 3.0
        prob = np.exp(logit + shift)
        prob = prob / prob.sum()
        n_cells = int(gen.integers(1500, 2600))
        counts = gen.multinomial(n_cells, prob)
        rows.append({
            "run_id": row["run_id"], "line": row["line"], "batch": row["batch"],
            "n_cells": n_cells,
            "cells_stem": counts[0], "cells_progenitor": counts[1],
            "cells_differentiated": counts[2], "cells_stressed": counts[3],
        })
    return pd.DataFrame(rows).sort_values("run_id").reset_index(drop=True)


KEEP = (["run_id", "variant", "line", "batch", "plate", "matrix_lot", "operator", "passage"]
        + protocol.NAMES + ["n_organoids", "n_pass", "pass_rate"])


def main() -> None:
    gen = rng(1)
    variants = _variant_library(gen, 16)
    line_fx = _line_effects(gen, LINES)

    runs = _assign_runs(gen, variants, 40, LINES, batch_start=1, passage_start=12)
    runs, nuisance = _pass_counts(runs, line_fx, gen)

    # Held-out future experiments: new batches, new lots, and one line never seen.
    gen2 = rng(2)
    new_variants = _variant_library(gen2, 6)
    new_variants["variant"] = ["W" + v[1:] for v in new_variants["variant"]]
    all_lines = LINES + [NEW_LINE]
    line_fx_all = pd.concat([line_fx, _line_effects(gen2, [NEW_LINE])], ignore_index=True)
    future = _assign_runs(gen2, new_variants, 12, all_lines, batch_start=20, passage_start=18)
    future, _ = _pass_counts(future, line_fx_all, gen2)

    runs[KEEP].to_csv(DATA / "runs.csv", index=False)
    future[KEEP].to_csv(DATA / "posthoc_runs.csv", index=False)
    _timecourses(runs, rng(3)).to_csv(DATA / "timecourses.csv", index=False)
    _pseudo_scrna(runs, rng(4)).to_csv(DATA / "scrna_composition.csv", index=False)
    protocol.correlation_matrix().to_csv(DATA / "design_correlation.csv")

    importance = _true_importance()
    labels = classify_drivers(importance)
    write_json(DATA / "ground_truth.json", {
        "note": "Hidden truth. analysis/ must not read this except to grade itself.",
        "kinetics": core.GROUND_TRUTH.as_dict(),
        "alpha": ALPHA, "q50": Q50,
        "importance_method": "Morris elementary effects, 24 backgrounds, 25th to 75th percentile step, units are logit(pass rate)",
        "true_importance": importance,
        "driver_labels": labels,
        "true_drivers": [k for k, v in labels.items() if v == "driver"],
        "weak_drivers": [k for k, v in labels.items() if v == "weak"],
        "inert": [k for k, v in labels.items() if v == "inert"],
        "line_effects": line_fx_all.to_dict(orient="records"),
        "lot_effect": LOT_EFFECT,
        "operator_effect": OPERATOR_EFFECT,
        "passage_slope": PASSAGE_SLOPE,
        "sd_batch": SD_BATCH, "sd_plate": SD_PLATE,
        "batch_effects": nuisance["batch_fx"],
        "correlated_pairs": protocol.CORRELATED_PAIRS,
        "t_end_days": core.T_END,
    })
    # The truth columns are kept out of runs.csv on purpose; keep them aside.
    runs[["run_id", "quality_true", "p_pass_true"]].to_csv(DATA / "runs_truth.csv", index=False)
    future[["run_id", "quality_true", "p_pass_true"]].to_csv(DATA / "posthoc_truth.csv", index=False)

    print(f"runs.csv: {len(runs)} runs, {runs['line'].nunique()} lines, "
          f"{runs['batch'].nunique()} batches, pass rate "
          f"{runs['pass_rate'].min():.2f} to {runs['pass_rate'].max():.2f} "
          f"(mean {runs['pass_rate'].mean():.2f})")
    print(f"posthoc_runs.csv: {len(future)} runs, lines {sorted(future['line'].unique())}")
    print(f"q50 calibrated to {Q50:.3f}; drivers {[k for k, v in labels.items() if v == 'driver']}")


if __name__ == "__main__":
    main()
