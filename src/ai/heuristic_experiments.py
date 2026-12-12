"""
heuristic_experiments.py -- numbers/tables for the report, using the TEAM's modules
====================================================================================
Uses src.game (Member 1) and src.ai.minimax (Members 2 & 3) together with our heuristics.

Run from the repo root:
    python -m src.ai.heuristic_experiments            (full)
    python -m src.ai.heuristic_experiments --quick    (fast sanity run)

Experiments
  1. Effect of Alpha-Beta pruning, once per heuristic
  2. Effect of the heuristic: H1 vs H2 tournament (colours alternated)
  3. Cost of one evaluation
"""
from pathlib import Path
import random
import sys
import time

from src.game.board import AI, HUMAN, create_board, get_valid_moves, make_move
from src.game.rules import check_winner, is_draw
from src.ai.minimax import SearchStats, find_best_move
from src.ai.heuristic import evaluate_heuristic_1, evaluate_heuristic_2

EVALUATORS = {1: evaluate_heuristic_1, 2: evaluate_heuristic_2}


def midgame():
    b = create_board()
    for p, m in [(HUMAN, (1, 1, 1)), (AI, (2, 2, 2)), (HUMAN, (1, 2, 1)),
                 (AI, (0, 0, 0)), (HUMAN, (2, 1, 1)), (AI, (3, 3, 3))]:
        b = make_move(b, m, p)
    return b


def exp_pruning(depths):
    rows, b = [], midgame()
    for h in (1, 2):
        for d in depths:
            res = {}
            for ab in (False, True):
                st = SearchStats(); t = time.time()
                mv = find_best_move(b, d, HUMAN, EVALUATORS[h], use_alpha_beta=ab, stats=st)
                res[ab] = (st.nodes_visited, time.time() - t, mv)
            (n0, t0, m0), (n1, t1, m1) = res[False], res[True]
            rows.append((h, d, n0, t0, n1, t1, 100 * (1 - n1 / n0), m0 == m1))
    return rows


def exp_tournament(games, depth, seed=7):
    rng = random.Random(seed)
    score = {"H1": 0, "H2": 0, "draw": 0}
    for g in range(games):
        h_of = {HUMAN: 1, AI: 2} if g % 2 == 0 else {HUMAN: 2, AI: 1}   # alternate colours
        b, to_move = create_board(), HUMAN
        for _ in range(2):                                              # 2 random opening plies
            b = make_move(b, rng.choice(get_valid_moves(b)), to_move)
            to_move = AI if to_move == HUMAN else HUMAN
        while True:
            w = check_winner(b)
            if w is not None:
                score["H%d" % h_of[w]] += 1
                break
            if is_draw(b):
                score["draw"] += 1
                break
            m = find_best_move(b, depth, to_move, EVALUATORS[h_of[to_move]])
            b = make_move(b, m, to_move)
            to_move = AI if to_move == HUMAN else HUMAN
    return score


def exp_speed(n=300):
    rng = random.Random(3)
    boards = []
    for _ in range(40):
        b, p = create_board(), HUMAN
        for _ in range(rng.randint(6, 30)):
            b = make_move(b, rng.choice(get_valid_moves(b)), p)
            p = AI if p == HUMAN else HUMAN
        boards.append(b)
    out = {}
    for h in (1, 2):
        t = time.time()
        for i in range(n):
            EVALUATORS[h](boards[i % 40], AI)
        out[h] = (time.time() - t) / n * 1000
    return out


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    depths = (2,) if quick else (2, 3)
    tournaments = [(4, 2)] if quick else [(30, 2), (8, 3)]       # (games, depth)

    lines = []
    def out(s=""):
        print(s); lines.append(s)

    out("## 1. Effect of Alpha-Beta pruning (same position, same heuristic, no move ordering)")
    out("| Heuristic | Depth | Minimax nodes | Minimax s | Alpha-Beta nodes | Alpha-Beta s | Nodes saved | Same move |")
    out("|---|---|---|---|---|---|---|---|")
    for h, d, n0, t0, n1, t1, saved, same in exp_pruning(depths):
        out(f"| H{h} | {d} | {n0:,} | {t0:.2f} | {n1:,} | {t1:.2f} | {saved:.1f}% | {same} |")

    out("\n## 2. Heuristic 1 vs Heuristic 2 (Alpha-Beta, colours alternated, 2 random opening plies)")
    out("| Depth | Games | H1 wins | H2 wins | Draws |\n|---|---|---|---|---|")
    for games, depth in tournaments:
        s = exp_tournament(games, depth)
        out("| %d | %d | %d | %d | %d |" % (depth, games, s["H1"], s["H2"], s["draw"]))

    out("\n## 3. Cost of one evaluation")
    sp = exp_speed()
    out("| Heuristic | ms / evaluation |\n|---|---|\n| H1 | %.4f |\n| H2 | %.4f |" % (sp[1], sp[2]))

    out_path = Path(__file__).resolve().parents[2] / "docs" / "experiment_results.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
