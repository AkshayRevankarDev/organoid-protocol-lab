"""Module 1 entry point: build the datasets and the simulator figures."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.paths import DATA, REPORTS, save_fig, save_table
from sim import core, generate, protocol, rd


def fig_trajectories() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    settings = [
        ("morphogen off", {"wnt_dose": 0.0}),
        ("design center", {}),
        ("late, long pulse", {"wnt_on_day": 6.0, "wnt_duration": 7.0, "o2_percent": 8.0}),
    ]
    for ax, (label, over) in zip(axes, settings):
        p = dict(protocol.CENTER); p.update(over)
        t, y = core.simulate(p, n_out=300)
        for i, name in enumerate(["S", "P", "D", "X"]):
            ax.plot(t, y[i], label=name)
        ax2 = ax.twinx()
        ax2.plot(t, y[4], color="grey", ls="--", lw=1, label="M")
        ax2.plot(t, y[5], color="black", ls=":", lw=1, label="N")
        ax2.set_ylim(0, None)
        ax.set_title(f"{label}\nquality {core.quality_score(p):.2f}", fontsize=9)
        ax.set_xlabel("day"); ax.set_ylabel("cells (thousands)")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Simulated organoid runs (in silico, grey dashed M, dotted N on right axis)", fontsize=10)
    save_fig(fig, "sim_trajectories.png"); plt.close(fig)


def fig_response_surface() -> None:
    doses = np.linspace(0, 6, 25)
    days = np.linspace(0, 8, 25)
    z = np.empty((len(days), len(doses)))
    for i, d in enumerate(days):
        for j, w in enumerate(doses):
            p = dict(protocol.CENTER); p["wnt_on_day"] = d; p["wnt_dose"] = w
            z[i, j] = core.quality_score(p)
    fig, ax = plt.subplots(figsize=(5.2, 4))
    c = ax.contourf(doses, days, z, levels=18)
    fig.colorbar(c, ax=ax, label="quality score")
    ax.set_xlabel("wnt_dose"); ax.set_ylabel("wnt_on_day")
    ax.set_title("Dose by timing surface at the design center", fontsize=10)
    save_fig(fig, "sim_response_surface.png"); plt.close(fig)


def fig_rd() -> None:
    radii = np.linspace(0.05, 0.6, 18)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for rpm, n_bulk, style in [(45, 0.8, "-"), (0, 0.8, "--"), (45, 0.35, ":")]:
        vf = [rd.viable_fraction(r, n_bulk, rpm) for r in radii]
        axes[0].plot(radii, vf, style, label=f"{rpm} rpm, bulk N {n_bulk}")
    axes[0].axhline(1.0, color="grey", lw=0.6)
    axes[0].set_xlabel("organoid radius (mm)"); axes[0].set_ylabel("viable volume fraction")
    axes[0].set_title("Lumped model assumes this is always 1.0", fontsize=9)
    axes[0].legend(fontsize=7)

    for r_mm in [0.15, 0.3, 0.5]:
        r, n = rd.solve_profile(r_mm, 0.8, 45)
        axes[1].plot(r, n, label=f"R = {r_mm} mm")
    axes[1].axhline(rd.N_DEATH, color="red", lw=0.8, ls="--", label="necrosis threshold")
    axes[1].set_xlabel("radius (mm)"); axes[1].set_ylabel("nutrient")
    axes[1].set_title("Radial nutrient profiles", fontsize=9); axes[1].legend(fontsize=7)
    fig.suptitle("Reaction-diffusion: when the well-mixed assumption breaks", fontsize=10)
    save_fig(fig, "sim_reaction_diffusion.png"); plt.close(fig)


def table_coverage() -> pd.DataFrame:
    runs = pd.read_csv(DATA / "runs.csv")
    cov = pd.crosstab(runs["variant"], runs["line"])
    cov["n_lines"] = (cov > 0).sum(axis=1)
    cov = cov.reset_index()
    save_table(cov, "design_coverage.csv")
    return cov


def report() -> None:
    runs = pd.read_csv(DATA / "runs.csv")
    gt = json.loads((DATA / "ground_truth.json").read_text())
    cov = table_coverage()
    imp = pd.DataFrame(gt["true_importance"]).T.sort_values("mu_star", ascending=False)
    crit = {f"{rpm} rpm": round(rd.critical_radius(0.8, rpm), 3) for rpm in (0, 45, 90)}
    r30 = rd.radius_from_cells(30.0)

    lines = [
        "# Module 1: simulator and datasets",
        "",
        "Everything below comes from an in-silico simulator. There are no real organoids,",
        "no real donors and no real experiments anywhere in this repository.",
        "",
        f"- runs.csv: {len(runs)} runs, {runs['line'].nunique()} lines, "
        f"{runs['batch'].nunique()} batches, {runs['variant'].nunique()} protocol variants",
        f"- pass rate across runs: min {runs['pass_rate'].min():.2f}, median "
        f"{runs['pass_rate'].median():.2f}, max {runs['pass_rate'].max():.2f}",
        f"- organoids per run: {runs['n_organoids'].min()} to {runs['n_organoids'].max()}",
        f"- variants run on all three lines: {(cov['n_lines'] == 3).sum()} of {len(cov)}",
        f"- matrix lots: {runs['matrix_lot'].nunique()}, operators: {runs['operator'].nunique()}, "
        f"passage range {runs['passage'].min()} to {runs['passage'].max()}",
        "",
        "## Measured ground-truth importance",
        "",
        "Morris elementary effects on the simulator itself, 24 random backgrounds,",
        "25th to 75th percentile step, in logit(pass rate) units. Which variables matter",
        "is measured here, not asserted.",
        "",
        "```",
        imp.round(3).to_string(),
        "```",
        "",
        f"Drivers: {gt['true_drivers']}",
        f"Weak: {gt['weak_drivers']}",
        f"Inert: {gt['inert']}",
        "",
        "## When the lumped ODE is not enough",
        "",
        f"Critical radius for a necrotic core at bulk nutrient 0.8: {crit}.",
        f"A 30,000 cell organoid has radius {r30:.2f} mm, which sits just under the",
        "45 rpm threshold and above the static-culture threshold. So the lumped model is",
        "defensible for shaken culture at this size and not defensible for static culture",
        "or for larger organoids.",
        "",
        "## Known approximations",
        "",
        "- Periodic media changes are modelled as continuous replenishment at a rate set by",
        "  the media change interval, not as discrete feeding events.",
        "- The morphogen is a single effective activity, not separate ligand and receptor pools.",
        "- Organoid-to-organoid variation inside a run is folded into binomial sampling of",
        "  the pass count rather than simulated per organoid.",
    ]
    (REPORTS / "01_simulator.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    generate.main()
    fig_trajectories()
    fig_response_surface()
    fig_rd()
    report()
    print("module 1 done: data/ and results/reports/01_simulator.md")


if __name__ == "__main__":
    main()
