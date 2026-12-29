"""Shared paths and small helpers. Everything in this repo is in-silico."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
REPORTS = RESULTS / "reports"

for _d in (DATA, RESULTS, FIGURES, TABLES, REPORTS):
    _d.mkdir(parents=True, exist_ok=True)

# Every module derives its RNG from this.
MASTER_SEED = 20261229


def rng(stream: int) -> np.random.Generator:
    """Deterministic generator per named stream id."""
    return np.random.default_rng(MASTER_SEED + stream)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_default) + "\n")


def _default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save_fig(fig, name: str) -> Path:
    path = FIGURES / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    return path


def save_table(df, name: str) -> Path:
    path = TABLES / name
    df.to_csv(path, index=False)
    return path
