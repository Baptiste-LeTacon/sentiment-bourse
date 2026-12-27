"""Draw the README charts from studies/results. Run run.py and run_risk.py first."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "studies" / "results"
IMAGES = ROOT / "docs" / "img"

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#a3a3a3"

ORDER = ["-5", "-4", "-3", "-2", "-1", "night", "day", "1", "2", "3", "4", "5"]
LABELS = ["−5", "−4", "−3", "−2", "−1", "night", "day", "+1", "+2", "+3", "+4", "+5"]
PANELS = [
    ("market", "Market tone and SPY", "basis points per SD of tone", 1),
    ("news", "News, across companies", "rank correlation (%)", 100),
    ("tweets", "Tweets, across companies", "rank correlation (%)", 100),
]

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def timing(results: dict) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 8.6), sharex=True, layout="constrained")
    for ax, (name, title, unit, scale) in zip(axes, PANELS, strict=True):
        ax.axhline(0, color=MUTED, lw=1)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for x, key in enumerate(ORDER):
            e = results[name]["profile"][key]
            color = ORANGE if key.startswith("-") else BLUE if key == "day" else GREY
            ax.plot([x, x], [e["low"] * scale, e["high"] * scale], color=color, lw=2)
            ax.plot(x, e["value"] * scale, "o", ms=8, color=color, mec=SURFACE, mew=1.5)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_ylabel(unit, fontsize=9)
    axes[-1].set_xticks(range(len(ORDER)), LABELS)
    axes[-1].set_xlabel("Session, relative to when the tone is known")
    handles = [
        plt.Line2D([], [], color=c, marker="o", lw=2, ms=8, label=text)
        for c, text in [
            (ORANGE, "sessions already past"),
            (BLUE, "next open to close: the test"),
            (GREY, "other times, not tested"),
        ]
    ]
    fig.legend(handles=handles, loc="outside upper left", ncols=3, frameon=False, fontsize=9)
    fig.savefig(IMAGES / "timing.png", dpi=160)
    plt.close(fig)


STEPS = [
    ("without_controls", "nothing"),
    ("without_vix", "past volatility"),
    ("main", "+ VIX\n(the test)"),
    ("after_falls", "+ recent falls\n(added later)"),
]


def announced_risk(results: dict) -> None:
    """Extra risk that goes with one standard deviation of each signal."""
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.9), sharey=True, layout="constrained")
    panels = [("tone", "Tone more negative", -1), ("attention", "More articles than usual", 1)]
    for ax, (name, title, sign) in zip(axes, panels, strict=True):
        ax.axhline(0, color=MUTED, lw=1)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for x, (key, _) in enumerate(STEPS):
            e = results[name][key]
            e = e["main"] if key == "after_falls" else e
            low, mid, high = ((np.exp(sign * e[k]) - 1) * 100 for k in ("low", "value", "high"))
            color = {"main": BLUE, "after_falls": ORANGE}.get(key, GREY)
            ax.plot([x, x], [low, high], color=color, lw=2)
            ax.plot(x, mid, "o", ms=8, color=color, mec=SURFACE, mew=1.5)
            ax.annotate(
                f"{mid:+.0f}%", (x, mid), (9, 0), textcoords="offset points", va="center", color=INK
            )
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(STEPS)), [label for _, label in STEPS], fontsize=8.5)
        ax.set_xlim(-0.4, len(STEPS) - 0.3)
    axes[0].set_ylabel("variance of the next session (%)", fontsize=9)
    fig.supxlabel("What the reference already knows", fontsize=9, color=MUTED)
    fig.savefig(IMAGES / "risk.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    IMAGES.mkdir(parents=True, exist_ok=True)
    timing(json.loads((RESULTS / "study.json").read_text()))
    announced_risk(json.loads((RESULTS / "risk.json").read_text()))
