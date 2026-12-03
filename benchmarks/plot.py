"""Recall vs work per query (index seed 0) for every dataset, as light and dark SVGs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("svg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ORDER = (
    "t2i-1M",
    "deep-1M",
    "turing-1M",
    "spacev-1M",
    "sift-128-euclidean",
    "glove-100-angular",
    "nytimes-256-angular",
)
TITLES = {
    "t2i-1M": "Text-to-Image-1M · text queries",
    "deep-1M": "DEEP-1M · L2",
    "sift-128-euclidean": "SIFT-1M · L2",
    "glove-100-angular": "GloVe-100 · cosine",
    "turing-1M": "MS Turing-1M · web queries",
    "spacev-1M": "MS SpaceV-1M · web queries",
    "nytimes-256-angular": "NYTimes-256 · cosine",
}
X_FROM = {"sift-128-euclidean": 0.80, "glove-100-angular": 0.70, "nytimes-256-angular": 0.70}
MARK = 0.95
X_TO = 0.99

THEMES = {  # validated categorical slots 1-2 and text/grid tokens of the reference palette
    "light": dict(
        surface="#ffffff", text="#191919", muted="#666666", grid="#e7e7e7", tuned="#257de0", base="#f47230"
    ),
    "dark": dict(
        surface="#191919", text="#efefef", muted="#9c9c9c", grid="#303030", tuned="#338ced", base="#e76624"
    ),
}


def panel(ax: Any, r: dict[str, Any], t: dict[str, str]) -> None:
    lo = X_FROM.get(r["dataset"], 0.7)
    series = (("centroids", "Centroids (Faiss)", t["base"]), ("ivf_tune", "ivf-tune", t["tuned"]))
    curves = r["work"]["seeds"]["0"]["curves"]
    for key, label, color in series:
        pts = [
            (x, y) for x, y in zip(curves[key]["recall"], curves[key]["work"], strict=True) if x >= lo - 0.02
        ]
        ax.plot(
            [x for x, _ in pts],
            [y for _, y in pts],
            color=color,
            lw=2,
            solid_joinstyle="round",
            solid_capstyle="round",
            label=label,
            zorder=3,
        )
    ax.set_yscale("log")
    ax.set_xlim(lo, X_TO)
    ax.axvline(MARK, color=t["grid"], lw=1, zorder=1)
    ax.grid(True, which="major", color=t["grid"], lw=1)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=t["muted"], length=0, labelsize=9)
    ax.yaxis.set_minor_locator(NullLocator())
    ymin, ymax = ax.get_ylim()
    ticks = [v for v in (2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6) if ymin <= v <= ymax]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    ax.set_title(
        TITLES.get(r["dataset"], r["dataset"]),
        color=t["text"],
        fontsize=11,
        loc="left",
        fontweight="semibold",
    )
    ax.set_xlabel("recall@10", color=t["muted"], fontsize=9)

    w = r["work"]["seeds_mean"][f"{MARK:.2f}"]
    lo_ci, hi_ci = w["ci95"]
    cpu = [
        v[f"{MARK:.2f}"]["change_end_to_end"]["median"] for v in r["timing_1t"].values() if f"{MARK:.2f}" in v
    ]
    note = f"{100 * w['change']:+.1f}% work [{100 * lo_ci:+.1f}, {100 * hi_ci:+.1f}]"
    if cpu:
        note += f"\n{100 * sum(cpu) / len(cpu):+.1f}% CPU, 1 thread"
    ax.annotate(
        f"{note}\nat {MARK:.2f} recall",
        xy=(0.02, 0.97),
        xycoords="axes fraction",
        ha="left",
        va="top",
        fontsize=9,
        color=t["text"],
    )


def draw(mode: str, results: list[dict[str, Any]]) -> Path:
    t = THEMES[mode]
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    cols = min(4, len(results))
    nrows = -(-len(results) // cols)
    fig, grid = plt.subplots(nrows, cols, figsize=(4.6 * cols, 3.5 * nrows + 0.6), squeeze=False)
    fig.patch.set_facecolor(t["surface"])
    axes = [list(grid.ravel())]
    for ax in axes[0][len(results) :]:
        ax.set_visible(False)
    for ax, r in zip(axes[0], results, strict=False):
        ax.set_facecolor(t["surface"])
        panel(ax, r, t)
    axes[0][0].set_ylabel("distance evaluations per query (log)", color=t["muted"], fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    leg = fig.legend(
        handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.99, 1.0)
    )
    for text in leg.get_texts():
        text.set_color(t["text"])
    fig.suptitle(
        "Search work vs recall, lower is better",
        x=0.01,
        ha="left",
        color=t["text"],
        fontsize=12,
        fontweight="semibold",
    )
    fig.text(
        0.01,
        0.905,
        "Faiss IVF-Flat, 1,024 lists, 1M vectors (NYTimes 240k); held-out test queries; "
        "changes are means of 3 k-means seeds",
        color=t["muted"],
        fontsize=9,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = RESULTS / f"work-{mode}.svg"
    fig.savefig(out, facecolor=t["surface"], metadata={"Date": None})
    plt.close(fig)
    return out


def main() -> None:
    results = [
        json.loads((RESULTS / f"{n}.json").read_text()) for n in ORDER if (RESULTS / f"{n}.json").exists()
    ]
    for mode in THEMES:
        print(draw(mode, results))


if __name__ == "__main__":
    main()
