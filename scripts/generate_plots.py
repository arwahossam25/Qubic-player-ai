"""Generate visual performance and geometry plots for the Qubic 4x4x4 AI project.

Outputs 5 high-resolution PNG charts to docs/plots/:
  1. plot_1_pruning_and_optimization_nodes.png
  2. plot_2_execution_time_comparison.png
  3. plot_3_heuristic_comparison.png
  4. plot_4_optimization_ablation.png
  5. plot_5_cubic_board_geometry.png

Run from the Qubic-player-ai root directory:
    python -m scripts.generate_plots
    python -m scripts.generate_plots --geometry-only
    python -m scripts.generate_plots --rerun-tournament
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from src.ai.heuristic import CELL_LINE_COUNT, evaluate_heuristic_1, evaluate_heuristic_2
from src.ai.heuristic_experiments import exp_speed, exp_tournament, midgame
from src.ai.minimax import SearchStats, find_best_move
from src.ai.optimizer import (
    OptimizationStats,
    find_best_move_optimized,
    iterative_deepening_search,
)
from src.game.board import BOARD_SIZE, HUMAN

PLOTS_DIR = Path(__file__).resolve().parents[1] / "docs" / "plots"

# Palette aligned with the Qubic GUI theme + clear high-contrast accents.
COLOR_PLAIN = "#7C6F8E"       # Muted purple-gray (Plain Minimax)
COLOR_BASE_AB = "#4E79A7"     # Steel blue (Base Alpha-Beta)
COLOR_OPT_AB = "#E15759"      # Coral red (Optimized Alpha-Beta)
COLOR_IDDFS = "#59A14F"       # Emerald green (Optimized IDDFS)
COLOR_H1 = "#6B8E9B"          # Slate teal (Heuristic 1)
COLOR_H2 = "#C96B50"          # Warm terracotta (Heuristic 2, matches GUI AI color)
COLOR_DRAW = "#B0A8B9"        # Soft neutral gray


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.set_axisbelow(True)


def _measure_base(board, depth: int, heuristic_fn, use_alpha_beta: bool) -> dict:
    stats = SearchStats()
    t0 = time.perf_counter()
    move = find_best_move(
        board,
        depth=depth,
        ai_player=HUMAN,
        evaluate_fn=heuristic_fn,
        use_alpha_beta=use_alpha_beta,
        stats=stats,
    )
    elapsed = time.perf_counter() - t0
    return {
        "nodes": stats.nodes_visited,
        "pruned": stats.pruned_branches,
        "cutoffs": stats.cutoffs,
        "time": elapsed,
        "move": move,
    }


def _measure_optimized(
    board,
    depth: int,
    heuristic_fn,
    use_move_ordering: bool = True,
    use_tt: bool = True,
    iddfs: bool = False,
) -> dict:
    stats = OptimizationStats()
    if iddfs:
        move = iterative_deepening_search(
            board,
            max_depth=depth,
            ai_player=HUMAN,
            evaluate_fn=heuristic_fn,
            use_move_ordering=use_move_ordering,
            use_transposition_table=use_tt,
            stats=stats,
        )
    else:
        move = find_best_move_optimized(
            board,
            depth=depth,
            ai_player=HUMAN,
            evaluate_fn=heuristic_fn,
            use_alpha_beta=True,
            use_move_ordering=use_move_ordering,
            use_transposition_table=use_tt,
            stats=stats,
        )
    return {
        "nodes": stats.nodes_visited,
        "pruned": stats.pruned_branches,
        "cutoffs": stats.cutoffs,
        "tt_hits": stats.tt_hits,
        "tt_cutoffs": stats.tt_cutoffs,
        "time": stats.elapsed_seconds,
        "move": move,
    }


def collect_benchmarks(rerun_tournament: bool = False) -> dict:
    board = midgame()
    heuristics = {"H1": evaluate_heuristic_1, "H2": evaluate_heuristic_2}

    print("1/4 Measuring Plain Minimax, Base Alpha-Beta, and Optimized search...")
    data: dict = {"search": {}, "ablation_d3": {}, "ablation_d4": {}}

    for h_name, h_fn in heuristics.items():
        h_data = {}
        for d in (1, 2, 3, 4):
            d_entry = {}
            if d <= 3:
                d_entry["plain"] = _measure_base(board, d, h_fn, use_alpha_beta=False)
                d_entry["base_ab"] = _measure_base(board, d, h_fn, use_alpha_beta=True)
            d_entry["opt_ab"] = _measure_optimized(board, d, h_fn, True, True, iddfs=False)
            d_entry["iddfs"] = _measure_optimized(board, d, h_fn, True, True, iddfs=True)
            h_data[d] = d_entry
        data["search"][h_name] = h_data

    print("2/4 Measuring optimization ablation steps (H2 at depths 3 and 4)...")
    data["ablation_d3"] = {
        "Base Alpha-Beta\n(minimax.py)": _measure_base(
            board, 3, evaluate_heuristic_2, use_alpha_beta=True
        ),
        "+ Bitboards &\nMake/Unmake": _measure_optimized(
            board, 3, evaluate_heuristic_2, use_move_ordering=False, use_tt=False
        ),
        "+ Move Ordering": _measure_optimized(
            board, 3, evaluate_heuristic_2, use_move_ordering=True, use_tt=False
        ),
        "+ Transposition\nTable": _measure_optimized(
            board, 3, evaluate_heuristic_2, use_move_ordering=True, use_tt=True
        ),
        "+ Iterative\nDeepening": _measure_optimized(
            board, 3, evaluate_heuristic_2, use_move_ordering=True, use_tt=True, iddfs=True
        ),
    }

    data["ablation_d4"] = {
        "Bitboards Only\n(No Ordering)": _measure_optimized(
            board, 4, evaluate_heuristic_2, use_move_ordering=False, use_tt=False
        ),
        "+ Move Ordering": _measure_optimized(
            board, 4, evaluate_heuristic_2, use_move_ordering=True, use_tt=False
        ),
        "+ Transposition\nTable": _measure_optimized(
            board, 4, evaluate_heuristic_2, use_move_ordering=True, use_tt=True
        ),
        "+ Iterative\nDeepening": _measure_optimized(
            board, 4, evaluate_heuristic_2, use_move_ordering=True, use_tt=True, iddfs=True
        ),
    }

    print("3/4 Measuring heuristic evaluation speed...")
    speed = exp_speed(n=500)
    data["eval_speed_ms"] = {"H1": speed[1], "H2": speed[2]}

    if rerun_tournament:
        print("4/4 Running H1 vs H2 self-play tournaments...")
        t2 = exp_tournament(30, 2)
        t3 = exp_tournament(8, 3)
        data["tournament"] = {2: (30, t2), 3: (8, t3)}
    else:
        print("4/4 Loading recorded H1 vs H2 tournament results (use --rerun-tournament to recompute)...")
        data["tournament"] = {
            2: (30, {"H1": 9, "H2": 16, "draw": 5}),
            3: (8, {"H1": 3, "H2": 4, "draw": 1}),
        }

    return data


def plot_1_nodes(data: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)
    fig.patch.set_facecolor("white")

    categories = ["Heuristic 1 (H1)\nDepth = 3", "Heuristic 2 (H2)\nDepth = 3"]
    plain_vals = [data["search"]["H1"][3]["plain"]["nodes"], data["search"]["H2"][3]["plain"]["nodes"]]
    base_vals = [data["search"]["H1"][3]["base_ab"]["nodes"], data["search"]["H2"][3]["base_ab"]["nodes"]]
    opt_vals = [data["search"]["H1"][3]["opt_ab"]["nodes"], data["search"]["H2"][3]["opt_ab"]["nodes"]]

    x = np.arange(len(categories))
    width = 0.24

    b1 = ax1.bar(x - width, plain_vals, width, label="Plain Minimax", color=COLOR_PLAIN, zorder=3)
    b2 = ax1.bar(x, base_vals, width, label="Base Alpha-Beta", color=COLOR_BASE_AB, zorder=3)
    b3 = ax1.bar(x + width, opt_vals, width, label="Optimized Alpha-Beta", color=COLOR_OPT_AB, zorder=3)

    ax1.set_yscale("log")
    ax1.set_ylim(1_000, 750_000)
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Nodes Visited (Log Scale)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Search Space Reduction at Depth 3", fontsize=11.5, fontweight="bold", pad=12)
    _style_axes(ax1)
    ax1.legend(frameon=False, fontsize=9, loc="upper right")

    for idx in range(2):
        p_n, a_n, o_n = plain_vals[idx], base_vals[idx], opt_vals[idx]
        saved_ab = 100.0 * (1.0 - a_n / p_n)
        saved_opt = 100.0 * (1.0 - o_n / p_n)

        ax1.text(b1[idx].get_x() + width / 2, p_n * 1.12, f"{p_n:,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax1.text(
            b2[idx].get_x() + width / 2,
            a_n * 1.12,
            f"{a_n:,}\n(-{saved_ab:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
            color=COLOR_BASE_AB,
            fontweight="bold",
        )
        ax1.text(
            b3[idx].get_x() + width / 2,
            o_n * 1.12,
            f"{o_n:,}\n(-{saved_opt:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
            color=COLOR_OPT_AB,
            fontweight="bold",
        )

    depths_1_3 = [1, 2, 3]
    depths_1_4 = [1, 2, 3, 4]
    plain_d = [data["search"]["H2"][d]["plain"]["nodes"] for d in depths_1_3]
    base_d = [data["search"]["H2"][d]["base_ab"]["nodes"] for d in depths_1_3]
    opt_d = [data["search"]["H2"][d]["opt_ab"]["nodes"] for d in depths_1_4]
    iddfs_d = [data["search"]["H2"][d]["iddfs"]["nodes"] for d in depths_1_4]

    ax2.plot(depths_1_3, plain_d, marker="o", linewidth=2.3, color=COLOR_PLAIN, label="Plain Minimax (H2)")
    ax2.plot(depths_1_3, base_d, marker="s", linewidth=2.3, color=COLOR_BASE_AB, label="Base Alpha-Beta (H2)")
    ax2.plot(depths_1_4, opt_d, marker="^", linewidth=2.3, color=COLOR_OPT_AB, label="Optimized Alpha-Beta (H2)")
    ax2.plot(depths_1_4, iddfs_d, marker="D", linewidth=2.0, linestyle="--", color=COLOR_IDDFS, label="Optimized IDDFS (H2)")

    ax2.set_yscale("log")
    ax2.set_xticks(depths_1_4)
    ax2.set_xticklabels([f"Depth {d}" for d in depths_1_4], fontsize=10, fontweight="bold")
    ax2.set_ylim(40, 600_000)
    ax2.set_ylabel("Nodes Visited (Log Scale)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Tree Growth by Depth (H2 — Midgame)", fontsize=11.5, fontweight="bold", pad=12)
    _style_axes(ax2)
    ax2.legend(frameon=False, fontsize=8.8, loc="upper left")

    ax2.annotate(
        f"Depth 4 Opt:\n{opt_d[-1]:,} nodes",
        xy=(4, opt_d[-1]),
        xytext=(3.2, opt_d[-1] * 3.8),
        arrowprops={"arrowstyle": "->", "color": COLOR_OPT_AB, "lw": 1.2},
        fontsize=8.5,
        fontweight="bold",
        color=COLOR_OPT_AB,
    )

    fig.suptitle(
        "Impact of Alpha-Beta Pruning & Search Optimization on Nodes Visited",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = PLOTS_DIR / "plot_1_pruning_and_optimization_nodes.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_2_execution_time(data: dict) -> Path:
    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=180)
    fig.patch.set_facecolor("white")

    groups = [
        ("H1 (Depth 3)", data["search"]["H1"][3]),
        ("H2 (Depth 3)", data["search"]["H2"][3]),
        ("H1 (Depth 4)", data["search"]["H1"][4]),
        ("H2 (Depth 4)", data["search"]["H2"][4]),
    ]

    x = np.arange(len(groups))
    width = 0.2

    plain_t = [g[1]["plain"]["time"] if "plain" in g[1] else np.nan for g in groups]
    base_t = [g[1]["base_ab"]["time"] if "base_ab" in g[1] else np.nan for g in groups]
    opt_t = [g[1]["opt_ab"]["time"] for g in groups]
    iddfs_t = [g[1]["iddfs"]["time"] for g in groups]

    bars_plain = ax.bar(x - 1.5 * width, np.nan_to_num(plain_t, nan=0.0), width, label="Plain Minimax", color=COLOR_PLAIN, zorder=3)
    bars_base = ax.bar(x - 0.5 * width, np.nan_to_num(base_t, nan=0.0), width, label="Base Alpha-Beta", color=COLOR_BASE_AB, zorder=3)
    bars_opt = ax.bar(x + 0.5 * width, opt_t, width, label="Optimized Alpha-Beta (MO + TT + Bitboard)", color=COLOR_OPT_AB, zorder=3)
    bars_iddfs = ax.bar(x + 1.5 * width, iddfs_t, width, label="Optimized IDDFS", color=COLOR_IDDFS, zorder=3)

    for i, val in enumerate(plain_t):
        if np.isnan(val):
            bars_plain[i].set_visible(False)
        else:
            ax.text(bars_plain[i].get_x() + width / 2, val + 0.08, f"{val:.2f}s", ha="center", va="bottom", fontsize=8, fontweight="bold")

    for i, val in enumerate(base_t):
        if np.isnan(val):
            bars_base[i].set_visible(False)
        else:
            ax.text(bars_base[i].get_x() + width / 2, val + 0.08, f"{val:.2f}s", ha="center", va="bottom", fontsize=8, fontweight="bold", color=COLOR_BASE_AB)

    for i, val in enumerate(opt_t):
        ax.text(bars_opt[i].get_x() + width / 2, val + 0.08, f"{val:.2f}s", ha="center", va="bottom", fontsize=8, fontweight="bold", color=COLOR_OPT_AB)

    for i, val in enumerate(iddfs_t):
        ax.text(bars_iddfs[i].get_x() + width / 2, val + 0.08, f"{val:.2f}s", ha="center", va="bottom", fontsize=8, fontweight="bold", color=COLOR_IDDFS)

    ax.text(
        2.6,
        max(max(np.nan_to_num(plain_t, nan=0.0)), max(iddfs_t)) * 0.62,
        "At Depth 4, Optimized search runs in ~1–2s\nwhile unoptimized Minimax is impractical\nfor real-time play.",
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8F6FA", "edgecolor": "#C9BED4"},
    )

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Execution Time (Seconds)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(max(np.nan_to_num(plain_t, nan=0.0)), max(iddfs_t)) * 1.18)
    ax.set_title("Search Execution Time — Before vs. After Optimization (Midgame Position)", fontsize=13, fontweight="bold", pad=12)
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper right")

    plt.tight_layout()
    out_path = PLOTS_DIR / "plot_2_execution_time_comparison.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_3_heuristics(data: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=180)
    fig.patch.set_facecolor("white")

    labels = ["Depth 2\n(30 Games)", "Depth 3\n(8 Games)"]
    h1_wins = [data["tournament"][2][1]["H1"], data["tournament"][3][1]["H1"]]
    h2_wins = [data["tournament"][2][1]["H2"], data["tournament"][3][1]["H2"]]
    draws = [data["tournament"][2][1]["draw"], data["tournament"][3][1]["draw"]]

    x = np.arange(len(labels))
    width = 0.24
    b1 = ax1.bar(x - width, h1_wins, width, label="H1 Wins (Line Count)", color=COLOR_H1, zorder=3)
    b2 = ax1.bar(x, h2_wins, width, label="H2 Wins (Line + Tactics)", color=COLOR_H2, zorder=3)
    b3 = ax1.bar(x + width, draws, width, label="Draws", color=COLOR_DRAW, zorder=3)

    totals = [data["tournament"][2][0], data["tournament"][3][0]]
    for idx in range(2):
        tot = totals[idx]
        for bar, val in ((b1[idx], h1_wins[idx]), (b2[idx], h2_wins[idx]), (b3[idx], draws[idx])):
            pct = 100.0 * val / tot
            ax1.text(
                bar.get_x() + width / 2,
                val + 0.35,
                f"{val}\n({pct:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Number of Games", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, max(h2_wins) * 1.28)
    ax1.set_title("A. H1 vs. H2 Self-Play Tournament (Alpha-Beta)", fontsize=11.5, fontweight="bold", pad=12)
    _style_axes(ax1)
    ax1.legend(frameon=False, fontsize=9, loc="upper right")

    h1_ms = data["eval_speed_ms"]["H1"]
    h2_ms = data["eval_speed_ms"]["H2"]
    ratio = h2_ms / h1_ms if h1_ms > 0 else 1.0

    bars = ax2.bar(
        ["Heuristic 1\n(Open-Line Count)", "Heuristic 2\n(Lines + Tempo + Forks)"],
        [h1_ms, h2_ms],
        width=0.45,
        color=[COLOR_H1, COLOR_H2],
        zorder=3,
    )
    ax2.text(bars[0].get_x() + 0.225, h1_ms + h2_ms * 0.03, f"{h1_ms:.4f} ms\n(Baseline 1.0×)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=COLOR_H1)
    ax2.text(bars[1].get_x() + 0.225, h2_ms + h2_ms * 0.03, f"{h2_ms:.4f} ms\n({ratio:.2f}× cost)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=COLOR_H2)

    ax2.set_ylim(0, h2_ms * 1.38)
    ax2.set_ylabel("Average Time per Evaluation (ms)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Computational Cost per Board Evaluation", fontsize=11.5, fontweight="bold", pad=12)
    _style_axes(ax2)

    fig.suptitle(
        "Heuristic 1 vs. Heuristic 2 (Playing Strength & Evaluation Cost)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = PLOTS_DIR / "plot_3_heuristic_comparison.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_4_ablation(data: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=180)
    fig.patch.set_facecolor("white")

    labels_3 = list(data["ablation_d3"].keys())
    nodes_3 = [v["nodes"] for v in data["ablation_d3"].values()]
    times_3 = [v["time"] for v in data["ablation_d3"].values()]
    colors_3 = [COLOR_BASE_AB, "#8E7DBE", "#F28E2B", COLOR_OPT_AB, COLOR_IDDFS]

    x3 = np.arange(len(labels_3))
    b3 = ax1.bar(x3, nodes_3, width=0.56, color=colors_3, zorder=3)
    for bar, n, t in zip(b3, nodes_3, times_3):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            n + max(nodes_3) * 0.025,
            f"{n:,}\n({t:.2f}s)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )

    ax1.set_xticks(x3)
    ax1.set_xticklabels(labels_3, fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0, max(nodes_3) * 1.24)
    ax1.set_ylabel("Nodes Visited", fontsize=10, fontweight="bold")
    ax1.set_title("A. Step-by-Step Optimization at Depth 3 (H2)", fontsize=11.5, fontweight="bold", pad=12)
    _style_axes(ax1)

    labels_4 = list(data["ablation_d4"].keys())
    nodes_4 = [v["nodes"] for v in data["ablation_d4"].values()]
    times_4 = [v["time"] for v in data["ablation_d4"].values()]
    tt_hits_4 = [v.get("tt_hits", 0) for v in data["ablation_d4"].values()]
    colors_4 = ["#8E7DBE", "#F28E2B", COLOR_OPT_AB, COLOR_IDDFS]

    x4 = np.arange(len(labels_4))
    b4 = ax2.bar(x4, nodes_4, width=0.52, color=colors_4, zorder=3)
    ax2.set_yscale("log")
    ax2.set_ylim(5_000, max(nodes_4) * 3.5)

    for bar, n, t, hits in zip(b4, nodes_4, times_4, tt_hits_4):
        tt_note = f"\nTT hits: {hits}" if hits > 0 else ""
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            n * 1.15,
            f"{n:,}\n({t:.2f}s){tt_note}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    ax2.set_xticks(x4)
    ax2.set_xticklabels(labels_4, fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Nodes Visited (Log Scale)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Optimization Impact at Depth 4 (H2)", fontsize=11.5, fontweight="bold", pad=12)
    _style_axes(ax2)

    fig.suptitle(
        "Individual Contribution of Each Optimization Technique (Before vs. After)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = PLOTS_DIR / "plot_4_optimization_ablation.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_5_geometry() -> Path:
    """Visualize the 3D 4x4x4 cube winning-line types and per-cell strategic weights (7 vs 4)."""
    fig = plt.figure(figsize=(14.0, 6.2), dpi=180)
    fig.patch.set_facecolor("white")

    outer = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.18, top=0.80, bottom=0.07, left=0.04, right=0.97)

    # --- Left Panel: 3D Cube with winning line examples ---
    ax3d = fig.add_subplot(outer[0], projection="3d")
    ax3d.set_facecolor("white")

    # Draw subtle translucent horizontal layer planes + 64 cell points.
    grid_x, grid_y = np.meshgrid(np.arange(BOARD_SIZE), np.arange(BOARD_SIZE))
    for layer in range(BOARD_SIZE):
        ax3d.plot_surface(
            grid_x,
            grid_y,
            np.full_like(grid_x, layer, dtype=float),
            alpha=0.06,
            color="#493752",
            edgecolor="#C9BED4",
            linewidth=0.4,
        )

    coords = [(c, r, l) for l in range(BOARD_SIZE) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)]
    xs, ys, zs = zip(*coords)
    ax3d.scatter(xs, ys, zs, c="#D8C8E0", edgecolors="#6B5B7B", s=45, alpha=0.65, depthshade=False)

    # Highlight 3 winning line families (axis-parallel, plane diagonal, 3D space diagonal).
    examples = [
        ([(c, 0, 0) for c in range(BOARD_SIZE)], COLOR_BASE_AB, "Axis-Parallel Line (48 total)"),
        ([(r, r, 1) for r in range(BOARD_SIZE)], COLOR_IDDFS, "Plane Diagonal Line (24 total)"),
        ([(i, i, i) for i in range(BOARD_SIZE)], COLOR_H2, "3D Space Diagonal (4 total)"),
    ]
    for pts, color, label in examples:
        px, py, pz = zip(*pts)
        ax3d.plot(px, py, pz, color=color, linewidth=3.4, marker="o", markersize=9, label=label, zorder=10)

    ax3d.set_xticks(range(BOARD_SIZE))
    ax3d.set_yticks(range(BOARD_SIZE))
    ax3d.set_zticks(range(BOARD_SIZE))
    ax3d.set_xticklabels([f"C{i+1}" for i in range(BOARD_SIZE)], fontsize=8.5)
    ax3d.set_yticklabels([f"R{i+1}" for i in range(BOARD_SIZE)], fontsize=8.5)
    ax3d.set_zticklabels([f"L{i+1}" for i in range(BOARD_SIZE)], fontsize=8.5, fontweight="bold")
    ax3d.set_xlabel("Column", fontsize=9.5, labelpad=6)
    ax3d.set_ylabel("Row", fontsize=9.5, labelpad=6)
    ax3d.set_zlabel("Layer", fontsize=9.5, labelpad=6)
    ax3d.view_init(elev=22, azim=-58)
    ax3d.set_title("A. 4×4×4 Cube Geometry & 76 Winning Lines", fontsize=11.5, fontweight="bold", pad=10)
    ax3d.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D8C8E0", fontsize=8.5)

    # --- Right Panel: 2x2 Grid of Layers showing Winning Lines per Cell (7 vs 4) ---
    right_grid = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1], hspace=0.35, wspace=0.22)
    counts_3d = np.array(CELL_LINE_COUNT).reshape((BOARD_SIZE, BOARD_SIZE, BOARD_SIZE))

    for layer in range(BOARD_SIZE):
        ax_hm = fig.add_subplot(right_grid[layer // 2, layer % 2])
        layer_counts = counts_3d[layer]

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                val = int(layer_counts[r, c])
                cell_bg = COLOR_H2 if val == 7 else "#EAE4F0"
                txt_color = "white" if val == 7 else "#30243A"
                rect = plt.Rectangle((c, BOARD_SIZE - 1 - r), 1, 1, facecolor=cell_bg, edgecolor="white", linewidth=2.0)
                ax_hm.add_patch(rect)
                ax_hm.text(
                    c + 0.5,
                    BOARD_SIZE - 1 - r + 0.5,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color=txt_color,
                )

        ax_hm.set_xlim(0, BOARD_SIZE)
        ax_hm.set_ylim(0, BOARD_SIZE)
        ax_hm.set_aspect("equal")
        ax_hm.set_xticks([0.5, 1.5, 2.5, 3.5])
        ax_hm.set_yticks([0.5, 1.5, 2.5, 3.5])
        ax_hm.set_xticklabels([f"C{i+1}" for i in range(BOARD_SIZE)], fontsize=8)
        ax_hm.set_yticklabels([f"R{BOARD_SIZE - i}" for i in range(BOARD_SIZE)], fontsize=8)
        ax_hm.tick_params(length=0)
        layer_role = "Outer Corners = 7 lines" if layer in (0, 3) else "Inner Centers = 7 lines"
        ax_hm.set_title(f"Layer {layer + 1} ({layer_role})", fontsize=9.8, fontweight="bold", pad=6)

    fig.text(
        0.74,
        0.875,
        "B. Winning Lines per Cell (Orange = 7, Light = 4)",
        ha="center",
        fontsize=11.5,
        fontweight="bold",
    )

    fig.suptitle(
        "Qubic 4×4×4 — Spatial Structure (64 Cells, 76 Winning Lines, & Cell Centrality)",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )
    out_path = PLOTS_DIR / "plot_5_cubic_board_geometry.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    if "--geometry-only" in sys.argv:
        paths = [plot_5_geometry()]
    else:
        rerun_tournament = "--rerun-tournament" in sys.argv
        data = collect_benchmarks(rerun_tournament=rerun_tournament)
        paths = [
            plot_1_nodes(data),
            plot_2_execution_time(data),
            plot_3_heuristics(data),
            plot_4_ablation(data),
            plot_5_geometry(),
        ]
    print("\nGenerated plots:")
    for p in paths:
        print(f" - {p}")


if __name__ == "__main__":
    main()
