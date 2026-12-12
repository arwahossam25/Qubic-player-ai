"""
heuristic.py  --  Heuristic Design (Members 4 & 5)
=====================================================
Cubic (Qubic) 4x4x4 evaluation functions.

Team conventions (from the README)
----------------------------------
* board[layer][row][col]            -> 4 layers x 4 rows x 4 columns
* cell values: 0 = Empty, 1 = Human, 2 = AI
* a move is a tuple (layer, row, col)
* evaluate_board(board, ai_player) returns a number from the AI's view:
      > 0  good for the AI        < 0  good for the Human        0  neutral

This module is self-contained: it builds its own list of the 76 winning
lines, so it works even before the Game Engine is finished.  The list is
identical to what the engine's get_winning_lines() should return, so the two
can be cross-checked (see test_heuristic.py).

Two heuristics are provided (the Cover Sheet asks for two):

* Heuristic 1  "Line Count"      -- classic open-line counting.
* Heuristic 2  "Line + Tactics"  -- Heuristic 1 plus turn-aware threat
                                    detection and fork (double-threat) potential.

Heuristic 2 = Heuristic 1 + extra terms, so the effect of every extra term can
be measured separately in the report (ablation-friendly).
"""
from itertools import product

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
SIZE = 4
WIN_LEN = 4
EMPTY, HUMAN, AI = 0, 1, 2

WIN_SCORE = 1_000_000          # a finished, won game (minimax may add a depth bonus)

# Open line = a winning line that contains pieces of ONE player only.
# index = number of that player's pieces in the line (1, 2 or 3).
LINE_WEIGHTS = (0, 1, 10, 100)

# ---- Heuristic 2 extras ---------------------------------------------------
IMMEDIATE_WIN = 500_000        # side to move already has a winning cell
UNSTOPPABLE   = 400_000        # opponent has >= 2 distinct winning cells (can block only one)
FORCED_BLOCK  = 1_500          # exactly one enemy winning cell -> side to move is forced to block
FORK_WEIGHT   = 250            # empty cell shared by >= 2 lines that each hold 2 of my pieces
                               # (playing there creates a double threat)

FIRST_PLAYER = HUMAN           # who moves first when both sides have equal piece counts

DEFAULT_HEURISTIC = 2


# --------------------------------------------------------------------------
# Pre-computed geometry (built once at import time)
# --------------------------------------------------------------------------
def _build_winning_lines():
    """All 76 winning lines of a 4x4x4 cube as tuples of (layer, row, col)."""
    directions = [d for d in product((-1, 0, 1), repeat=3) if d != (0, 0, 0)]
    lines = set()
    for start in product(range(SIZE), repeat=3):
        for d in directions:
            cells = tuple(
                (start[0] + i * d[0], start[1] + i * d[1], start[2] + i * d[2])
                for i in range(WIN_LEN)
            )
            if all(0 <= v < SIZE for cell in cells for v in cell):
                lines.add(min(cells, cells[::-1]))      # same line from both ends -> keep once
    return sorted(lines)


WINNING_LINES = _build_winning_lines()
assert len(WINNING_LINES) == 76, "a 4x4x4 cube has exactly 76 winning lines"


def get_winning_lines():
    """Same contract as the Game Engine's get_winning_lines()."""
    return list(WINNING_LINES)


def _idx(cell):
    layer, row, col = cell
    return layer * 16 + row * 4 + col


_LINES_IDX = [tuple(_idx(c) for c in line) for line in WINNING_LINES]

# how many winning lines pass through each cell (corners & centre cells = 7, others = 4)
CELL_LINE_COUNT = [0] * 64
for _line in _LINES_IDX:
    for _i in _line:
        CELL_LINE_COUNT[_i] += 1


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _flatten(board):
    """board[layer][row][col] -> flat list of 64 values (index = layer*16 + row*4 + col)."""
    return [v for layer in board for row in layer for v in row]


def _check_player(ai_player):
    if ai_player not in (HUMAN, AI):
        raise ValueError("ai_player must be 1 or 2")
    return 3 - ai_player        # opponent


def infer_player_to_move(flat):
    """Who moves next?  The side with fewer pieces; on a tie the first player."""
    n_h = flat.count(HUMAN)
    n_a = flat.count(AI)
    if n_h < n_a:
        return HUMAN
    if n_a < n_h:
        return AI
    return FIRST_PLAYER


# --------------------------------------------------------------------------
# Heuristic 1 -- Line Count
# --------------------------------------------------------------------------
def evaluate_heuristic_1(board, ai_player, player_to_move=None):
    """
    Score = sum over the 76 lines of  +w(k)  for lines holding only the AI's k pieces
                                      -w(k)  for lines holding only the opponent's k pieces
    A line holding pieces of both players is dead (can never be completed) -> 0.

    `player_to_move` is accepted only so that every evaluator has the same signature
    (board, ai_player, player_to_move); Heuristic 1 does not use it.
    """
    opp = _check_player(ai_player)
    flat = _flatten(board)
    score = 0
    for line in _LINES_IDX:
        mine = theirs = 0
        for i in line:
            v = flat[i]
            if v == ai_player:
                mine += 1
            elif v == opp:
                theirs += 1
        if theirs == 0:
            if mine == WIN_LEN:
                return WIN_SCORE
            score += LINE_WEIGHTS[mine]
        elif mine == 0:
            if theirs == WIN_LEN:
                return -WIN_SCORE
            score -= LINE_WEIGHTS[theirs]
    return score


# --------------------------------------------------------------------------
# Heuristic 2 -- Line Count + Tactics
# --------------------------------------------------------------------------
def _scan_heuristic_2(board, ai_player, player_to_move):
    """Shared by evaluate_heuristic_2 and explain_board. Returns a dict of components."""
    opp = _check_player(ai_player)
    flat = _flatten(board)
    if player_to_move is None:
        player_to_move = infer_player_to_move(flat)

    line_score = 0
    my_win_cells, opp_win_cells = set(), set()      # distinct empty cells that complete a line
    my_two, opp_two = {}, {}                        # empty cell -> number of "2-piece open lines" through it

    for line in _LINES_IDX:
        mine = theirs = 0
        for i in line:
            v = flat[i]
            if v == ai_player:
                mine += 1
            elif v == opp:
                theirs += 1

        if theirs == 0:                              # open for the AI (or empty)
            if mine == WIN_LEN:
                return {"terminal": WIN_SCORE}
            line_score += LINE_WEIGHTS[mine]
            if mine == 3:
                my_win_cells.update(i for i in line if flat[i] == EMPTY)
            elif mine == 2:
                for i in line:
                    if flat[i] == EMPTY:
                        my_two[i] = my_two.get(i, 0) + 1
        elif mine == 0:                              # open for the opponent
            if theirs == WIN_LEN:
                return {"terminal": -WIN_SCORE}
            line_score -= LINE_WEIGHTS[theirs]
            if theirs == 3:
                opp_win_cells.update(i for i in line if flat[i] == EMPTY)
            elif theirs == 2:
                for i in line:
                    if flat[i] == EMPTY:
                        opp_two[i] = opp_two.get(i, 0) + 1

    # --- threat / tempo term -------------------------------------------------
    ai_to_move = (player_to_move == ai_player)
    tempo = 0
    if ai_to_move:
        if my_win_cells:
            tempo = IMMEDIATE_WIN                    # AI just plays the winning cell
        elif len(opp_win_cells) >= 2:
            tempo = -UNSTOPPABLE                     # AI can block only one of them
        elif len(opp_win_cells) == 1:
            tempo = -FORCED_BLOCK
    else:
        if opp_win_cells:
            tempo = -IMMEDIATE_WIN
        elif len(my_win_cells) >= 2:
            tempo = UNSTOPPABLE
        elif len(my_win_cells) == 1:
            tempo = FORCED_BLOCK

    # --- fork (double-threat potential) term ---------------------------------
    my_forks = sum(1 for n in my_two.values() if n >= 2)
    opp_forks = sum(1 for n in opp_two.values() if n >= 2)
    fork = (my_forks - opp_forks) * FORK_WEIGHT

    return {
        "terminal": None,
        "line_score": line_score,
        "tempo": tempo,
        "fork": fork,
        "my_win_cells": len(my_win_cells),
        "opp_win_cells": len(opp_win_cells),
        "my_forks": my_forks,
        "opp_forks": opp_forks,
        "ai_to_move": ai_to_move,
    }


def evaluate_heuristic_2(board, ai_player, player_to_move=None):
    """
    Score = H1 line score
          + tempo term  (turn-aware: immediate win / unstoppable double threat / forced block)
          + fork term   (empty cells that would create a double threat)
    """
    r = _scan_heuristic_2(board, ai_player, player_to_move)
    if r["terminal"] is not None:
        return r["terminal"]
    return r["line_score"] + r["tempo"] + r["fork"]


# --------------------------------------------------------------------------
# Public API used by the rest of the team
# --------------------------------------------------------------------------
def evaluate_board(board, ai_player, player_to_move=None, heuristic=DEFAULT_HEURISTIC):
    """
    Required interface:  evaluate_board(board, ai_player)
    Same shape as minimax's evaluate_fn:  evaluate_board(board, ai_player, player_to_move)

    Returns an int from the AI's perspective (positive = good for the AI).
    `player_to_move` (optional, used by heuristic 2 only) is whose turn it is at the
    evaluated state (HUMAN or AI); if omitted it is inferred from the piece counts.
    `heuristic` selects 1 or 2 (default 2) -- pass it by keyword.
    """
    if heuristic == 1:
        return evaluate_heuristic_1(board, ai_player, player_to_move)
    if heuristic == 2:
        return evaluate_heuristic_2(board, ai_player, player_to_move)
    raise ValueError("heuristic must be 1 or 2")


def explain_board(board, ai_player, player_to_move=None):
    """
    Human-readable breakdown of Heuristic 2 (for the GUI / the report).
    Lets the interface show *why* the AI prefers a position.
    """
    r = _scan_heuristic_2(board, ai_player, player_to_move)
    if r["terminal"] is not None:
        return {"total": r["terminal"], "note": "game already decided"}
    r["total"] = r["line_score"] + r["tempo"] + r["fork"]
    return r
