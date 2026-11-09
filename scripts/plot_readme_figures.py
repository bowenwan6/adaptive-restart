"""Draw the README figures from the committed evaluation outputs.

    python scripts/plot_readme_figures.py      # needs matplotlib

Reads results/eval_v1_short/{pareto.csv,summary.json} and writes
docs/figures/{pareto,forecaster_auroc,restart_vs_continue}.png.
"""

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "eval_v1_short"
OUT = ROOT / "docs" / "figures"

# One colour per entity, the same in every figure.
FIXED = "#2a78d6"     # think to the budget, then forced answer; also Continue
FORECAST = "#1baf7a"  # Re-FORC-style rule and its forecaster
ORACLE = "#eb6834"    # oracle stop
RESTART = "#b8326e"   # Restart
INK, MUTED, GRID, BG = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#fcfcfb"
LINE = dict(linewidth=2.2, marker="o", markersize=7, markeredgecolor=BG, markeredgewidth=1.5)


def axes(title):
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=200)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=10, length=0)
    ax.set_title(title, loc="left", fontsize=11.5, color=INK)
    return fig, ax


def label_axes(ax, x, y):
    ax.set_xlabel(x, color=MUTED, fontsize=10.5)
    ax.set_ylabel(y, color=MUTED, fontsize=10.5)


def legend(ax, loc):
    ax.legend(loc=loc, frameon=False, fontsize=9.5, labelcolor=INK)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def pareto():
    rows = list(csv.DictReader((SRC / "pareto.csv").open()))

    def series(rule, param=""):
        pts = sorted((int(r["budget"]), float(r["mean_tokens"]), 100 * float(r["accuracy"]))
                     for r in rows if r["rule"] == rule and r["param"] == param)
        return [p[1] for p in pts], [p[2] for p in pts], [p[0] for p in pts]

    fig, ax = axes("Qwen3-14B on MATH-500 (indices 10–109, 100 problems × 4 samples)\n"
                   "hard total budgets B = 512 … 8192 tokens")
    fx, fy, budgets = series("fixed")
    ax.plot(fx, fy, color=FIXED, label="Think to the budget, then forced answer", **LINE)
    rx, ry, _ = series("forecast", "0.0001")
    ax.plot(rx, ry, color=FORECAST, label="Re-FORC-style stop (λ = 1e-4)", **LINE)
    ox, oy, _ = series("oracle")
    ax.plot(ox, oy, color=ORACLE, label="Oracle stop (upper bound)", **LINE)

    for x, y, b in zip(fx, fy, budgets):
        text = "B=512 (all rules)" if b == 512 else f"B={b // 1024}K"
        ax.annotate(text, (x, y), xytext=(6, -14), textcoords="offset points", fontsize=8.5, color=MUTED)
    ax.annotate("Fixed budget", (fx[-1], fy[-1]), xytext=(9, -3), textcoords="offset points", fontsize=10, color=INK)
    ax.annotate("Re-FORC-style", (rx[-1], ry[-1]), xytext=(0, 12), textcoords="offset points",
                fontsize=10, color=INK, ha="center")
    ax.annotate("Oracle stop", (ox[-1], oy[-1]), xytext=(9, -3), textcoords="offset points", fontsize=10, color=INK)

    ax.set_xlim(300, 3200)
    ax.set_ylim(50, 100)
    label_axes(ax, "Mean charged tokens per answer (thinking + forced answer + probes)", "Accuracy (%)")
    legend(ax, "lower right")
    save(fig, "pareto.png")


def forecaster(summary):
    cv = summary["cv_metrics"]
    horizons = [m["horizon"] for m in cv]
    auroc = [m["auroc"] for m in cv]
    worst_ece = math.ceil(max(m["ece"] for m in cv) * 100) / 100
    states = f"{cv[-1]['n']:,}–{cv[0]['n']:,}"

    fig, ax = axes("Forecaster ψ(h | s): right answer after h more tokens?\n"
                   f"5-fold CV on {states} dev states, grouped by problem; ECE ≤ {worst_ece:.2f}")
    xs = list(range(len(horizons)))
    ax.plot(xs, auroc, color=FORECAST, **LINE)
    for i in (0, len(xs) - 1):
        ax.annotate(f"{auroc[i]:.2f}", (xs[i], auroc[i]), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=10, color=INK)
    ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("chance", (xs[-1], 0.5), xytext=(0, 4), textcoords="offset points", ha="right",
                fontsize=9, color=MUTED)

    ax.set_xticks(xs, ["0" if h == 0 else (f"{h // 1024}K" if h >= 1024 else str(h)) for h in horizons])
    ax.set_xlim(-0.3, len(xs) - 0.7)
    ax.set_ylim(0.45, 0.9)
    label_axes(ax, "Horizon h (extra thinking tokens before the forced answer)", "AUROC")
    save(fig, "forecaster_auroc.png")


def restart(summary):
    rows = summary["restart"]["forced"]
    budgets = [r["budget"] for r in rows]
    q_continue = [r["mean_q_continue"] for r in rows]
    q_restart = [r["mean_q_restart"] for r in rows]
    share = [r["share_restart_better"] for r in rows]

    fig, ax = axes("Restart vs Continue from the same partial state (MATH-500 10–109)\n"
                   f"forced answer at budget B; Restart is better in only {min(share):.1%}–{max(share):.1%} of states")
    xs = list(range(len(budgets)))
    ax.plot(xs, q_continue, color=FIXED, label="Continue: the same trace runs on to B", **LINE)
    ax.plot(xs, q_restart, color=RESTART, label="Restart: a fresh trace gets the B − t left", **LINE)
    ax.annotate("Continue", (xs[-1], q_continue[-1]), xytext=(9, -3), textcoords="offset points",
                fontsize=10, color=INK)
    ax.annotate("Restart", (xs[-1], q_restart[-1]), xytext=(9, -3), textcoords="offset points",
                fontsize=10, color=INK)
    for i in (0, len(xs) - 1):
        ax.vlines(xs[i], q_restart[i], q_continue[i], color=MUTED, linewidth=1, linestyle=(0, (2, 2)), zorder=1)
        mid = (q_continue[i] + q_restart[i]) / 2
        ax.annotate(f"gap {q_continue[i] - q_restart[i]:.2f}", (xs[i], mid), xytext=(8, -3),
                    textcoords="offset points", fontsize=9, color=MUTED)

    ax.set_xticks(xs, [f"{b // 1024}K" for b in budgets])
    ax.set_xlim(-0.3, len(xs) - 0.4)
    ax.set_ylim(0.5, 0.85)
    label_axes(ax, "Total budget B (tokens)", "Mean chance of a correct answer, Q(s, a)")
    legend(ax, "lower right")
    save(fig, "restart_vs_continue.png")


def main():
    summary = json.loads((SRC / "summary.json").read_text())
    pareto()
    forecaster(summary)
    restart(summary)
    print(f"wrote {OUT.relative_to(ROOT)}/{{pareto,forecaster_auroc,restart_vs_continue}}.png")


if __name__ == "__main__":
    main()
