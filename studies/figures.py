"""Draw the README chart from studies/results. Run studies/run.py first."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "studies" / "results"
IMAGES = ROOT / "docs" / "img"

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#a3a3a3"

ORDER = ["-5", "-4", "-3", "-2", "-1", "night", "day", "1", "2", "3", "4", "5"]
LABELS = ["−5", "−4", "−3", "−2", "−1", "nuit", "jour", "+1", "+2", "+3", "+4", "+5"]
PANELS = [
    ("market", "Ton du marché et SPY", "points de base par écart-type de ton", 1),
    ("news", "Actualités, entre entreprises", "corrélation de rang (%)", 100),
    ("tweets", "Tweets, entre entreprises", "corrélation de rang (%)", 100),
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
    axes[-1].set_xlabel("Séance, par rapport au moment où le ton est connu")
    handles = [
        plt.Line2D([], [], color=c, marker="o", lw=2, ms=8, label=text)
        for c, text in [
            (ORANGE, "séances déjà passées"),
            (BLUE, "de l'ouverture à la clôture suivante : le test"),
            (GREY, "autres moments, hors test"),
        ]
    ]
    fig.legend(handles=handles, loc="outside upper left", ncols=3, frameon=False, fontsize=9)
    fig.savefig(IMAGES / "moment.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    IMAGES.mkdir(parents=True, exist_ok=True)
    timing(json.loads((RESULTS / "study.json").read_text()))
