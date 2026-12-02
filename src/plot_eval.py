"""Phase 5 figures: flags on every evaluated log, and why crosswalks raise false alarms.

Usage: .venv/bin/python src/plot_eval.py [--out docs/figures]
Reads docs/results/eval/<version>_<set>/ (written by src/evaluate.py): figure 15 = first evaluation
(v1 rules, seen logs), figure 17 = fresh logs with the v2 rules (if run). Figure 16 also needs the two
logs it shows under data/.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from deviation import crosswalk_axes
from evaluate import ALARM_THRESHOLD
from make_figures import AQUA, INK, INK_2, INTENSITY_CMAP, MUTED, ORANGE, save
from paint import ground_mask
from tbv_io import load_city_points, load_map

CHANGE_VERDICTS = ("moved", "paint_missing")
# (log, crosswalk id, what it shows) for figure 16, all on logs labeled "no change".
XWALK_CASES = [
    ("4jptcpHjg76VmiNmHtb8x2qKkIBeBeBW__Summer_2020", 7951873, "flagged paint missing: no paint at all"),
    ("iIvOTBBXaRQmpWkFTFC9WLRoeNoDSLA8__Autumn_2020", 9792147, "flagged moved: stripes longer than the polygon"),
]


def flags_by_log(results: Path, title: str, alarm: float | None = None) -> plt.Figure:
    summary = pd.read_csv(results / "summary.csv")
    summary = summary.sort_values("truth", ascending=False, kind="stable").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(12, 0.62 * len(summary) + 1.5))
    rng = np.random.default_rng(0)
    for i, r in summary.iterrows():
        t = pd.read_csv(results / "logs" / f"{r.log}.csv")
        flags = t[t.verdict.isin(CHANGE_VERDICTS)]
        on_label = flags.labeled_change.fillna(False).astype(bool)
        y = i + rng.uniform(-0.22, 0.22, len(flags))
        color = np.where(flags.type == "CROSSWALK", AQUA, ORANGE)
        ax.scatter(flags.confidence[~on_label], y[~on_label], s=28, c=color[~on_label], alpha=0.8, linewidth=0)
        ax.scatter(flags.confidence[on_label], y[on_label], s=70, c=color[on_label], edgecolor=INK, linewidth=1.5)
        seen = f"{r.labeled_flagged}/{r.labeled_seen} labeled flagged" if r.truth == "mismatch" else "no change"
        ax.text(1.03, i, seen, va="center", color=INK_2, fontsize=9)
    ax.axvline(0.5, color=INK_2, lw=0.8, ls="--")
    if alarm is not None:
        ax.axvline(alarm, color=INK, lw=1.2)
        ax.text(alarm, -0.45, f" drive alarm ≥ {alarm}", color=INK, va="top", fontsize=9)
    labels = [f"{'DEV  ' if r.note.startswith('dev') else ''}{r.truth.upper()}  {r.log[:8]}  {r.note.removeprefix('dev: ')}"
              for _, r in summary.iterrows()]
    ax.set_yticks(range(len(summary)), labels, fontsize=8.5)
    ax.set_ylim(len(summary) - 0.5, -0.5)  # top to bottom; keeps rows without flags visible
    ax.set_xlim(0.45, 1.25)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("confidence of each flag (moved / paint missing)")
    ax.scatter([], [], s=28, c=ORANGE, label="lane line")
    ax.scatter([], [], s=28, c=AQUA, label="crosswalk")
    ax.scatter([], [], s=70, c=MUTED, edgecolor=INK, linewidth=1.5, label="on the labeled change")
    ax.legend(loc="lower left", fontsize=9)
    ax.set_title(title)
    return fig


def crosswalk_failures(data: Path) -> plt.Figure:
    fig, axes = plt.subplots(1, len(XWALK_CASES), figsize=(15, 5.5))
    for ax, (log, cid, what) in zip(axes, XWALK_CASES):
        xyz, intensity, rng, _ = load_city_points(data / log, every=2)
        ground = ground_mask(xyz) & (rng < 25)
        pc = {p.id: p for p in load_map(data / log).get_scenario_ped_crossings()}[cid]
        center, u, v, width, half_len = crosswalk_axes(pc)
        rel = xyz[ground, :2] - center
        pu, pv, inten = rel @ u, rel @ v, intensity[ground]
        near = (np.abs(pu) < width / 2 + 3) & (np.abs(pv) < half_len + 1)
        o = np.argsort(inten[near])
        ax.scatter(pv[near][o], pu[near][o], c=inten[near][o], cmap=INTENSITY_CMAP, vmin=0, vmax=110, s=1.5,
                   rasterized=True)
        for edge in (-width / 2, width / 2):
            ax.axhline(edge, color=AQUA, lw=2)
        ax.set_title(f"16{'ab'[axes.tolist().index(ax)]}. {log[:8]} xwalk_{cid}\n{what}", fontsize=11)
        ax.set_xlabel("across the road (m)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("along the road (m)\n(aqua = map crosswalk edges)")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("docs/results/eval"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    save(flags_by_log(args.results / "v1_seen", "15. Every flag on every evaluated drive (first rules)"),
         args.out, "15_eval_flags.png")
    if (args.results / "v2_fresh" / "summary.csv").exists():
        save(flags_by_log(args.results / "v2_fresh", "17. Fresh drives, new crosswalk rules", ALARM_THRESHOLD),
             args.out, "17_eval_fresh.png")
    if all((args.data / log).is_dir() for log, _, _ in XWALK_CASES):
        save(crosswalk_failures(args.data), args.out, "16_crosswalk_false_alarms.png")


if __name__ == "__main__":
    main()
