"""Phase 5: run the full pipeline on several labeled TbV logs and score it.

Usage: .venv/bin/python src/evaluate.py [--labels data/tbv_labels/tbv_val_split_annotations.json]

Each log in LOGS must be downloaded to data/<LOG_ID>/ (no cameras needed). Writes:
  docs/results/eval/<LOG_ID>.csv   every observed element: verdict, confidence, near the label or not
  docs/results/eval_summary.csv    one row per log
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from confidence import TOLERANCE_CM, score_table
from measure_deviation import labeled_change_shapes, measure_log
from tbv_io import load_city_points, load_map

DEV_LOG = "01bb304d7bd835f8bbef7086b688e35e__Summer_2019"  # every threshold was tuned on this one
LOGS = {
    DEV_LOG: "dev: 4 lanes -> 2 + bike lane, dashed line removed (WDC)",
    "1SKq8bGqPRZq6PUbFgTwVLyMZEwtiD2S__Summer_2020": "road narrowed, centerline shifted",
    "8zeNElNT6mNvKxUAzB0IooE0qo8I75e9__Summer_2020": "repaved, lines removed (PIT)",
    "nrrQP1daZFx5oKBfIcMEt4J004o3QSeK__Summer_2020": "1 crosswalk removed, 2 kept",
    "WKdv3YSBogcfx2ivUoSlNNRwX7gNDxiA__Autumn_2020": "crosswalk removed (MIA)",
    "iq1DbXgcmkBLNjBydqZ2b3uAVCESglqa__Summer_2020": "new crosswalk (no map element to check)",
    "4jptcpHjg76VmiNmHtb8x2qKkIBeBeBW__Summer_2020": "same street as 1SKq, after the map update",
    "fzt2N0vjcQ0qiV5APbtelI6beq8tMtEE__Summer_2020": "same street as 1SKq, after the map update",
    "Ixz1DHSjVyEyCNM7sF0EfXy1HxgDgjtP__Winter_2021": "no change",
    "iIvOTBBXaRQmpWkFTFC9WLRoeNoDSLA8__Autumn_2020": "repaved but no change",
}
CHANGE_VERDICTS = ("moved", "paint_missing")


def evaluate_log(log_dir: Path, labels_path: Path, label_entry: dict) -> tuple[dict, pd.DataFrame]:
    shapes = labeled_change_shapes(labels_path, log_dir.name)
    xyz, intensity, rng, _ = load_city_points(log_dir, every=2)
    table, shifts = measure_log(xyz, intensity, rng, load_map(log_dir), shapes)
    table = score_table(table)

    flags = table[table.verdict.isin(CHANGE_VERDICTS)]
    labeled = table[table.labeled_change.fillna(False).astype(bool)]

    # Synthetic test, scored as verdicts (same rule as walkthrough step 14).
    syn = shifts.merge(table[["element", "verdict"]], on="element")
    syn = syn[syn.verdict == "matches"]
    expected = np.where((syn.base_offset_cm - syn.injected_cm).abs() > TOLERANCE_CM, "moved", "matches")
    outcome = pd.Series(np.where(syn.verdict_after == expected, "correct",
                                 np.where(syn.verdict_after == "uncertain", "uncertain", "wrong")))

    row = {
        "log": log_dir.name,
        "note": LOGS[log_dir.name],
        "truth": "mismatch" if label_entry["events"] else "match",
        "change_types": ",".join(sorted({ev["change_type"] for ev in label_entry["events"]})),
        "elements_seen": int((table.verdict != "not_observed").sum()),
        **{f"n_{v}": int((table.verdict == v).sum()) for v in ("matches", "moved", "paint_missing", "uncertain")},
        "max_flag_conf": round(float(flags.confidence.max()), 2) if len(flags) else 0.0,
        "labeled_elements": len(labeled),
        "labeled_seen": int((labeled.verdict != "not_observed").sum()),
        "labeled_flagged": int(labeled.verdict.isin(CHANGE_VERDICTS).sum()),
        "flags_off_label": int((~flags.labeled_change.fillna(False).astype(bool)).sum()),
        "labeled_verdicts": ";".join(f"{e}={v}({c:.2f})" for e, v, c in labeled[["element", "verdict", "confidence"]].values
                                     if v != "not_observed"),
        "syn_tests": len(outcome),
        "syn_correct": int((outcome == "correct").sum()),
        "syn_uncertain": int((outcome == "uncertain").sum()),
        "syn_wrong": int((outcome == "wrong").sum()),
        "syn_within_5cm": round(float((shifts.error_cm.abs() <= 5).mean()), 2) if len(shifts) else np.nan,
    }
    return row, table[table.verdict != "not_observed"]


def log_level_scores(summary: pd.DataFrame, threshold: float) -> dict:
    """Precision / recall of "this map needs an update" (any flag with confidence >= threshold)."""
    pred = summary.max_flag_conf >= threshold
    truth = summary.truth == "mismatch"
    tp, fp, fn = int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())
    # Localized: the alarm includes at least one flag on the labeled change itself.
    tp_loc = int((pred & truth & (summary.labeled_flagged > 0)).sum())
    return {"threshold": threshold, "TP": tp, "FP": fp, "FN": fn, "TN": int((~pred & ~truth).sum()),
            "precision": round(tp / (tp + fp), 2) if tp + fp else np.nan,
            "recall": round(tp / (tp + fn), 2) if tp + fn else np.nan,
            "recall_localized": round(tp_loc / (tp + fn), 2) if tp + fn else np.nan}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=Path("data/tbv_labels/tbv_val_split_annotations.json"))
    parser.add_argument("--out", type=Path, default=Path("docs/results"))
    args = parser.parse_args()
    (args.out / "eval").mkdir(parents=True, exist_ok=True)
    entries = {e["log_id"]: e for e in json.loads(args.labels.read_text())}

    rows = []
    for log_id in LOGS:
        row, elements = evaluate_log(Path("data") / log_id, args.labels, entries[log_id])
        elements.to_csv(args.out / "eval" / f"{log_id}.csv", index=False)
        rows.append(row)
        print(f"{row['truth']:8s} {log_id[:8]}  flags: {row['n_moved']} moved, {row['n_paint_missing']} missing "
              f"(max {row['max_flag_conf']:.2f}); labeled elements flagged {row['labeled_flagged']}/{row['labeled_seen']} "
              f"seen; off-label flags {row['flags_off_label']}", flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out / "eval_summary.csv", index=False)

    held_out = summary[summary.log != DEV_LOG]
    pd.set_option("display.width", 220)
    print("\nHeld-out logs (dev log excluded), 'map needs an update' at confidence >= t:")
    print(pd.DataFrame([log_level_scores(held_out, t) for t in (0.5, 0.7, 0.9)]).to_string(index=False))
    syn = held_out[["syn_tests", "syn_correct", "syn_uncertain", "syn_wrong"]].sum()
    print(f"\nSynthetic verdicts, held-out: {syn.syn_correct} correct, {syn.syn_uncertain} uncertain, "
          f"{syn.syn_wrong} wrong of {syn.syn_tests}")


if __name__ == "__main__":
    main()
