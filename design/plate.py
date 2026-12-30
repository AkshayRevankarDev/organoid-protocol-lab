"""Plate layout: 96 wells, edge wells excluded, controls on every plate,
condition positions randomised.

Edge wells evaporate faster than interior wells, so they are left empty rather
than used and then corrected for. That costs 36 of 96 wells and cuts a plate
from 15 conditions to 9. A round uses 8 of those 9.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ROWS = list("ABCDEFGH")
COLS = list(range(1, 13))
CONTROLS = {"CTRL_POS": 2, "CTRL_NEG": 2, "CTRL_BASELINE": 2}
WELLS_PER_CONDITION = 6


def interior_wells() -> list[str]:
    return [f"{r}{c}" for r in ROWS[1:-1] for c in COLS[1:-1]]


def layout(condition_names: list[str], seed: int) -> pd.DataFrame:
    gen = np.random.default_rng(seed)
    wells = interior_wells()
    needed = sum(CONTROLS.values()) + len(condition_names) * WELLS_PER_CONDITION
    if needed > len(wells):
        raise ValueError(f"{needed} wells needed, {len(wells)} interior wells available")

    assignments = []
    for name, n in CONTROLS.items():
        assignments += [name] * n
    for name in condition_names:
        assignments += [name] * WELLS_PER_CONDITION
    assignments += ["EMPTY"] * (len(wells) - len(assignments))
    gen.shuffle(assignments)

    rows = []
    for well, content in zip(wells, assignments):
        rows.append({"well": well, "row": well[0], "col": int(well[1:]),
                     "content": content,
                     "kind": "control" if content.startswith("CTRL") else
                             ("empty" if content == "EMPTY" else "condition")})
    edge = [{"well": f"{r}{c}", "row": r, "col": c, "content": "EDGE_LEFT_EMPTY",
             "kind": "edge"} for r in ROWS for c in COLS
            if r in (ROWS[0], ROWS[-1]) or c in (COLS[0], COLS[-1])]
    return pd.concat([pd.DataFrame(rows), pd.DataFrame(edge)], ignore_index=True)


def capacity() -> dict:
    wells = interior_wells()
    for_conditions = len(wells) - sum(CONTROLS.values())
    return {
        "wells_on_plate": len(ROWS) * len(COLS),
        "edge_wells_excluded": len(ROWS) * len(COLS) - len(wells),
        "interior_wells": len(wells),
        "control_wells": sum(CONTROLS.values()),
        "wells_available_for_conditions": for_conditions,
        "wells_per_condition": WELLS_PER_CONDITION,
        "conditions_per_plate": for_conditions // WELLS_PER_CONDITION,
    }
