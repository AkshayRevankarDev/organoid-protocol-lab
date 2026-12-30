"""Checks on the analysis pipeline: reproducibility, leakage, and the SBML export."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from analysis import models, validation
from analysis.data import load_runs
from common.paths import DATA, rng
from sim import core, generate, protocol


def test_rng_streams_are_reproducible():
    a = rng(5).standard_normal(8)
    b = rng(5).standard_normal(8)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, rng(6).standard_normal(8))


def test_generated_dataset_is_reproducible():
    gen_a = rng(1)
    gen_b = rng(1)
    va = generate._variant_library(gen_a, 4)
    vb = generate._variant_library(gen_b, 4)
    pd.testing.assert_frame_equal(va, vb)


def test_runs_file_matches_its_own_counts():
    df = load_runs()
    assert len(df) == 40
    assert (df["n_pass"] <= df["n_organoids"]).all()
    assert np.allclose(df["pass_rate"], df["n_pass"] / df["n_organoids"])


def test_ground_truth_is_not_in_the_modelling_inputs():
    """runs.csv must not leak the hidden quality or probability columns."""
    df = pd.read_csv(DATA / "runs.csv")
    for forbidden in ("quality_true", "p_pass_true"):
        assert forbidden not in df.columns


@pytest.mark.parametrize("scheme,key", [("leave_one_batch_out", "batch"),
                                        ("leave_one_line_out", "line")])
def test_group_cv_folds_do_not_share_their_group(scheme, key):
    df = load_runs()
    for train, test in validation.schemes(df)[scheme]:
        assert not (set(df.iloc[train][key]) & set(df.iloc[test][key]))


def test_random_kfold_does_share_batches():
    """The point of the leakage comparison: random k-fold really does leak."""
    df = load_runs()
    shared = [bool(set(df.iloc[tr]["batch"]) & set(df.iloc[te]["batch"]))
              for tr, te in validation.schemes(df)["random_kfold"]]
    assert any(shared)


def test_every_run_is_tested_exactly_once_per_scheme():
    df = load_runs()
    for scheme, folds in validation.schemes(df).items():
        seen = np.concatenate([te for _, te in folds])
        assert sorted(seen) == list(range(len(df))), scheme


def test_design_matrix_is_centred():
    df = load_runs()
    x = protocol.center_frame(df)
    assert x.to_numpy().min() >= -0.5 - 1e-9
    assert x.to_numpy().max() <= 0.5 + 1e-9


def test_models_predict_probabilities():
    df = load_runs()
    for name in ("intercept_only", "ridge_linear", "ridge_quadratic"):
        p = models.fit(models.SPECS[name], df, alpha=0.01).predict(df)
        assert ((p > 0) & (p < 1)).all()
        assert len(p) == len(df)


def test_penalty_shrinks_coefficients():
    df = load_runs()
    weak = models.fit(models.SPECS["ridge_linear"], df, alpha=1e-5).coefficients()
    strong = models.fit(models.SPECS["ridge_linear"], df, alpha=1.0).coefficients()
    assert strong.abs().sum() < weak.abs().sum()


def test_sbml_export_matches_scipy(tmp_path):
    """Written to a temporary directory so the test does not overwrite the
    export that mech/run.py produced from the fitted parameters."""
    from mech import sbml

    result = sbml.compare(core.GROUND_TRUTH.as_dict(), out_dir=tmp_path)
    assert result["max_abs_difference"] < 1e-3
    assert (tmp_path / "organoid_commitment.xml").exists()


def test_plate_layout_leaves_edge_wells_empty():
    from design import plate

    layout = plate.layout([f"C{i}" for i in range(8)], seed=1)
    edge = layout[layout["kind"] == "edge"]
    assert len(edge) == 36
    assert (edge["content"] == "EDGE_LEFT_EMPTY").all()
    conditions = layout[layout["kind"] == "condition"]
    assert len(conditions) == 8 * plate.WELLS_PER_CONDITION
    assert layout[layout["kind"] == "control"].shape[0] == 6


def test_plate_layout_randomises_positions():
    from design import plate

    a = plate.layout(["C1", "C2"], seed=1)
    b = plate.layout(["C1", "C2"], seed=2)
    assert not a["content"].equals(b["content"])


def test_importance_is_reproducible():
    from analysis import importance

    df = load_runs()
    spec = models.SPECS["ridge_linear"]
    a = importance.bootstrap_importance(df, spec, 0.01, n_boot=25)
    b = importance.bootstrap_importance(df, spec, 0.01, n_boot=25)
    pd.testing.assert_frame_equal(a, b)


def test_ground_truth_labels_cover_every_variable():
    gt = json.loads((DATA / "ground_truth.json").read_text())
    assert set(gt["driver_labels"]) == set(protocol.NAMES)
    assert len(gt["true_drivers"]) >= 3


def test_pseudo_scrna_is_stable_across_processes():
    """Guards against a salted string hash leaking into the generated data."""
    import subprocess
    import sys

    code = ("import pandas as pd;"
            "from common.paths import rng;"
            "from sim import generate;"
            "df = pd.read_csv('data/runs.csv');"
            "print(generate._pseudo_scrna(df, rng(4)).to_csv(index=False))")
    outs = [subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, check=True).stdout for _ in range(2)]
    assert outs[0] == outs[1]


def test_profile_interval_is_right_on_a_known_parabola():
    """A coarse grid must still recover the exact 1.96 standard error interval."""
    from mech import fitting

    se = 0.05
    log_value = np.linspace(-0.3, 0.3, 13)
    prof = pd.DataFrame({"log_value": log_value, "delta_chi2": (log_value / se) ** 2})
    hi = fitting._crossing(prof, 0.0, "right", 3.84)
    lo = fitting._crossing(prof, 0.0, "left", 3.84)
    assert np.isclose(np.log(hi), np.sqrt(3.84) * se)
    assert np.isclose(np.log(lo), -np.sqrt(3.84) * se)


def test_group_factor_signs_do_not_depend_on_the_rows_scored():
    df = load_runs()
    x = protocol.center_frame(df)
    fn = models.make_group_features(models.variable_clusters(x), x)
    whole = fn(x, df)
    for start in range(0, len(df), 5):
        rows = slice(start, start + 5)
        pd.testing.assert_frame_equal(fn(x.iloc[rows], df.iloc[rows]), whole.iloc[rows])


def test_mixed_model_is_seeded():
    """statsmodels fit_vb starts from fresh OS entropy unless it is given a
    generator, which silently made every mixed-model score irreproducible."""
    from analysis.mixed import fit_mixed

    df = load_runs()
    a, b = fit_mixed(df), fit_mixed(df)
    assert np.array_equal(a.fe, b.fe)
    assert a.line_effects == b.line_effects
