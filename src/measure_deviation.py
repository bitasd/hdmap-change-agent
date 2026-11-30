"""Phases 3-4: per-element deviation (cm) + verdict and confidence for one TbV log, plus a synthetic shift test.

Usage: .venv/bin/python src/measure_deviation.py data/<LOG_ID> [--labels data/tbv_labels/tbv_val_split_annotations.json]

Writes docs/results/deviation_<LOG_ID>.csv and docs/results/synthetic_shift_<LOG_ID>.csv.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from confidence import score, score_table
from deviation import inside_crosswalks, measure_boundary, measure_crosswalk, painted_boundaries
from paint import ground_mask, paint_mask
from tbv_io import load_city_points, load_map

SHIFTS_M = (0.10, 0.25, 0.50, -0.25)  # synthetic map errors to inject (+ = left / along road)
LABEL_RADIUS_M = 3.0  # element counts as "in a labeled change" if this close to the label polyline


def labeled_change_shapes(labels_path: Path | None, log_id: str) -> list[np.ndarray] | None:
    """This log's labeled map changes as city-frame 2D shapes, one per event (None if no labels file).

    A lane change is a polyline through its endpoints; a crosswalk change is its closed polygon (or its
    center point if no polygon is given).
    """
    if labels_path is None or not labels_path.exists():
        return None
    shapes = []
    for entry in json.loads(labels_path.read_text()):
        if entry["log_id"] != log_id:
            continue
        for ev in entry["events"]:
            if ev.get("change_endpoints"):
                shapes.append(np.array([p["City Coords"] for p in ev["change_endpoints"]], dtype=float))
            elif ev.get("polygon"):
                poly = np.array(ev["polygon"], dtype=float)
                shapes.append(np.vstack([poly, poly[:1]]))
            elif "City Coords" in ev:
                shapes.append(np.array([ev["City Coords"]], dtype=float))
    return shapes


def densify_shape(shape: np.ndarray, n: int = 50) -> np.ndarray:
    if len(shape) == 1:
        return shape
    return np.concatenate([np.linspace(a, b, n) for a, b in zip(shape[:-1], shape[1:])])


def near_label(xy: np.ndarray, shapes: list[np.ndarray] | None) -> bool | None:
    """True if a map element comes within LABEL_RADIUS_M of any labeled change (None if no labels)."""
    if shapes is None:
        return None
    return any(bool((np.linalg.norm(xy[:, None] - densify_shape(sh)[None], axis=-1) < LABEL_RADIUS_M).any())
               for sh in shapes)


def measure_log(xyz, intensity, rng, avm, label_shapes=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure every painted map element, then re-measure with known shifts injected.

    Returns:
        table: one row per element (status, offset, coverage, ...), all statuses included.
        shifts: one row per (measured element, injected shift) with the recovery error.
    """
    is_ground = ground_mask(xyz)
    is_paint = paint_mask(intensity, rng, is_ground)
    paint_xy = xyz[is_paint, :2]
    near_ground = is_ground & (rng < 25)  # same range limit as paint
    ground_xy, ground_i = xyz[near_ground, :2], intensity[near_ground]
    lane_paint = paint_xy[~inside_crosswalks(paint_xy, avm)]  # crosswalk stripes would pollute lane lines

    rows, shift_rows = [], []
    elements = [(eid, mark, xy, lambda s, xy=xy: measure_boundary(lane_paint, ground_xy, ground_i, xy, s))
                for eid, mark, xy in painted_boundaries(avm)]
    elements += [(f"xwalk_{pc.id}", "CROSSWALK", pc.polygon[:, :2],
                  lambda s, pc=pc: measure_crosswalk(paint_xy, ground_xy, ground_i, pc, s))
                 for pc in avm.get_scenario_ped_crossings()]

    for eid, kind, xy, measure in elements:
        base = measure(0.0)
        rows.append({"element": eid, "type": kind} | base | {"labeled_change": near_label(xy, label_shapes)})
        if np.isnan(base["offset_cm"]):
            continue
        for shift in SHIFTS_M:
            after = measure(shift)
            recovered = base["offset_cm"] - after["offset_cm"]  # map moved +d -> paint looks d further the other way
            verdict = score(pd.Series({"type": kind} | after))
            shift_rows.append({"element": eid, "type": kind, "base_offset_cm": base["offset_cm"],
                               "injected_cm": round(100 * shift), "recovered_cm": round(recovered, 1),
                               "error_cm": round(recovered - 100 * shift, 1),
                               "verdict_after": verdict["verdict"], "confidence_after": verdict["confidence"]})
    return pd.DataFrame(rows), pd.DataFrame(shift_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log_dir", type=Path)
    parser.add_argument("--labels", type=Path, default=Path("data/tbv_labels/tbv_val_split_annotations.json"))
    parser.add_argument("--out", type=Path, default=Path("docs/results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log_id = args.log_dir.name

    xyz, intensity, rng, _ = load_city_points(args.log_dir, every=2)
    avm = load_map(args.log_dir)
    table, shifts = measure_log(xyz, intensity, rng, avm, labeled_change_shapes(args.labels, log_id))
    table = score_table(table)

    # Changes first (most confident on top), then matches, then uncertain.
    order = {"moved": 0, "paint_missing": 1, "matches": 2, "uncertain": 3}
    first = ["element", "type", "verdict", "confidence", "offset_cm", "sigma_cm", "status", "labeled_change"]
    observed = (table[table.status != "not_observed"]
                .assign(_o=lambda t: t.verdict.map(order))
                .sort_values(["_o", "confidence"], ascending=[True, False]).drop(columns=["_o"]))
    observed = observed[first + [c for c in observed.columns if c not in first]]
    observed.to_csv(args.out / f"deviation_{log_id}.csv", index=False)
    shifts.to_csv(args.out / f"synthetic_shift_{log_id}.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"{len(table)} painted map elements:", table.verdict.value_counts().to_dict(), "\n")
    print(observed[first].to_string(index=False))
    print("\nSynthetic shift test: |error| <= 5 cm, share of measured elements")
    ok = shifts.assign(ok=shifts.error_cm.abs() <= 5)
    print(ok.pivot_table(index="type", columns="injected_cm", values="ok", aggfunc="mean").round(2).to_string())


if __name__ == "__main__":
    main()
