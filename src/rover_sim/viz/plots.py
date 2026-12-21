"""Matplotlib figures for runs, styled to match the web app's map-sheet palette."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PAPER = "#f2ede1"
SHEET = "#faf7ef"
INK = "#1f2328"
INK2 = "#4a4f55"
RULE = "#d8cdb4"
CONTOUR = "#9c7a55"
RUST = "#a3412a"
SAGE = "#5f7651"
OCHRE = "#c08326"
BASALT = "#4c5a68"


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SHEET)
    for s in ax.spines.values():
        s.set_color(RULE)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=RULE, linewidth=0.6)
    ax.set_title(title, color=INK, fontsize=11, loc="left", fontweight="semibold")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def collapse_plot(
    path: Path,
    panels: list[dict],
    holdout: tuple[np.ndarray, np.ndarray] | None = None,
    suptitle: str = "Predicted vs simulated score of search winners",
) -> Path:
    """One panel per run: winners' surrogate prediction (x) vs simulator truth (y).

    panels: [{"title", "pred", "true", "success" (bool array)}]
    Points below the diagonal are mirages: the surrogate promised more than the
    simulator delivered.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.8), facecolor=PAPER, squeeze=False)
    lo = -0.02
    if holdout is None:  # winners only: zoom to where they are, shared across panels
        vals = np.concatenate([np.r_[np.asarray(p["pred"]), np.asarray(p["true"])] for p in panels])
        lo = max(-0.02, float(np.floor((vals.min() - 0.03) * 20) / 20))
    for ax, pnl in zip(axes[0], panels):
        _style(ax, pnl["title"], "surrogate predicted score", "simulated (true) score")
        ax.plot([-0.05, 1.05], [-0.05, 1.05], color=CONTOUR, lw=1, ls=(0, (6, 3)), zorder=1)
        if holdout is not None:
            ax.scatter(holdout[0], holdout[1], s=8, color=BASALT, alpha=0.18, lw=0, zorder=2, label="random held-out")
        pred, true, ok = np.asarray(pnl["pred"]), np.asarray(pnl["true"]), np.asarray(pnl["success"], bool)
        for p_, t_ in zip(pred, true):
            ax.plot([p_, p_], [p_, t_], color=RUST if t_ < p_ - 0.05 else RULE, lw=0.8, zorder=2)
        ax.scatter(pred[ok], true[ok], s=42, color=SAGE, edgecolor=INK, lw=0.6, zorder=3, label="winner, completed")
        ax.scatter(
            pred[~ok], true[~ok], s=46, marker="X", color=RUST, edgecolor=INK, lw=0.5, zorder=3, label="winner, failed"
        )
        ax.set_xlim(lo, 1.01)
        ax.set_ylim(lo, 1.01)
        ax.set_aspect("equal")
        ax.legend(loc="upper left", fontsize=8, frameon=False, labelcolor=INK2)
    fig.suptitle(suptitle, color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=PAPER)
    plt.close(fig)
    return path


def error_vs_distance_plot(path: Path, dist: np.ndarray, err: np.ndarray, title: str) -> Path:
    """Scatter of prediction error against distance from the nearest training design."""
    fig, ax = plt.subplots(figsize=(5.4, 3.8), facecolor=PAPER)
    _style(ax, title, "slots differing from nearest training design", "predicted - true score")
    ax.axhline(0, color=CONTOUR, lw=1, ls=(0, (6, 3)))
    jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(dist))
    ax.scatter(np.asarray(dist) + jitter, err, s=30, color=OCHRE, edgecolor=INK, lw=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=PAPER)
    plt.close(fig)
    return path


def curve_plot(path: Path, series: dict[str, list[float]], title: str, xlabel: str, ylabel: str) -> Path:
    """Line plot of named series against index."""
    fig, ax = plt.subplots(figsize=(6, 3.6), facecolor=PAPER)
    _style(ax, title, xlabel, ylabel)
    colors = [BASALT, OCHRE, SAGE, RUST, CONTOUR]
    for (name, ys), c in zip(series.items(), colors):
        ax.plot(range(len(ys)), ys, color=c, lw=1.8, label=name)
    ax.legend(fontsize=8, frameon=False, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=PAPER)
    plt.close(fig)
    return path
