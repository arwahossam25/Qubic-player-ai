"""Search optimizations for Cubic (4x4x4) Minimax with Alpha-Beta Pruning.

Implements Member 6's optimization techniques without altering the underlying
Minimax + Alpha-Beta algorithm:
1. Move Ordering (PV/TT move, immediate wins, forced blocks, tactical line potential,
   and 7-line vs 4-line cell centrality).
2. Transposition Table (exact 64-bit bitboard keys with EXACT/LOWER/UPPER bounds
   and ply-normalized terminal win scores).
3. Iterative Deepening (progressive depth search with PV carry-over and optional
   time budget).
4. In-place bitboard + make/unmake recursion for fast win/draw checks and zero
   per-node board copying.
"""

from __future__ import annotations

import inspect
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Optional

from src.ai.heuristic import evaluate_heuristic_2
from src.game.board import AI, BOARD_SIZE, EMPTY, HUMAN, get_valid_moves
from src.game.rules import WINNING_LINES, check_winner

Board = list[list[list[int]]]
Move = tuple[int, int, int]
EvaluateFn = Callable[..., float]

WIN_SCORE = 1_000_000_000
_MATE_THRESHOLD = WIN_SCORE - 10_000
_EXACT = 0
_LOWERBOUND = 1
_UPPERBOUND = 2

# Precomputed bitboard geometry for the 4x4x4 cube (64 cells -> bits 0..63).
_ALL_MOVES: tuple[Move, ...] = tuple(
    (layer, row, col)
    for layer in range(BOARD_SIZE)
    for row in range(BOARD_SIZE)
    for col in range(BOARD_SIZE)
)
_MOVE_TO_IDX: dict[Move, int] = {move: idx for idx, move in enumerate(_ALL_MOVES)}


def _cell_to_idx(move: Move) -> int:
    layer, row, col = move
    return layer * 16 + row * 4 + col


_LINE_MASKS: tuple[int, ...] = tuple(
    sum(1 << _cell_to_idx(cell) for cell in line) for line in WINNING_LINES
)

_CELL_LINE_MASKS: tuple[tuple[int, ...], ...] = tuple(
    tuple(mask for mask in _LINE_MASKS if (mask >> idx) & 1) for idx in range(64)
)
_CELL_LINE_COUNTS: tuple[int, ...] = tuple(len(masks) for masks in _CELL_LINE_MASKS)


@dataclass
class OptimizationStats:
    """Tracks search performance and optimization metrics."""

    nodes_visited: int = 0
    pruned_branches: int = 0
    cutoffs: int = 0
    tt_hits: int = 0
    tt_cutoffs: int = 0
    completed_depth: int = 0
    elapsed_seconds: float = 0.0
    best_score: float = 0.0
    depth_nodes: dict[int, int] = field(default_factory=dict)


@dataclass
class _TTEntry:
    depth: int
    flag: int
    value: float
    best_move_idx: Optional[int]


class TranspositionTable:
    """Exact-key transposition table keyed by (ai_bits, opp_bits, maximizing_player)."""

    def __init__(self, max_entries: int = 200_000) -> None:
        self.max_entries = max_entries
        self._table: dict[tuple[int, int, bool], _TTEntry] = {}

    def __len__(self) -> int:
        return len(self._table)

    def clear(self) -> None:
        self._table.clear()

    def get(self, key: tuple[int, int, bool]) -> Optional[_TTEntry]:
        return self._table.get(key)

    def store(
        self,
        key: tuple[int, int, bool],
        depth: int,
        flag: int,
        value: float,
        best_move_idx: Optional[int],
    ) -> None:
        existing = self._table.get(key)
        if existing is not None:
            # Prefer deeper search results; keep known best move if new one is absent.
            if depth < existing.depth:
                return
            if best_move_idx is None:
                best_move_idx = existing.best_move_idx
        elif len(self._table) >= self.max_entries:
            # Simple FIFO eviction to bound memory during long sessions.
            oldest_key = next(iter(self._table))
            del self._table[oldest_key]

        self._table[key] = _TTEntry(
            depth=depth,
            flag=flag,
            value=value,
            best_move_idx=best_move_idx,
        )


def _get_opponent(player: int) -> int:
    return HUMAN if player == AI else AI


def _validate_inputs(
    board: Board,
    depth: int,
    ai_player: int,
    evaluate_fn: EvaluateFn,
    min_depth: int = 1,
) -> None:
    if not isinstance(board, list) or len(board) != BOARD_SIZE:
        raise ValueError(f"Board must be a list of {BOARD_SIZE} layers.")
    for layer in board:
        if not isinstance(layer, list) or len(layer) != BOARD_SIZE:
            raise ValueError(f"Each layer must be a list of {BOARD_SIZE} rows.")
        for row in layer:
            if not isinstance(row, list) or len(row) != BOARD_SIZE:
                raise ValueError(f"Each row must be a list of {BOARD_SIZE} cells.")
            for cell in row:
                if isinstance(cell, bool) or cell not in (EMPTY, HUMAN, AI):
                    raise ValueError(f"Board cell values must be in {(EMPTY, HUMAN, AI)}.")

    if isinstance(depth, bool) or not isinstance(depth, int) or depth < min_depth:
        raise ValueError(f"Search depth must be an integer >= {min_depth}.")
    if isinstance(ai_player, bool) or ai_player not in (HUMAN, AI):
        raise ValueError(f"ai_player must be HUMAN ({HUMAN}) or AI ({AI}).")
    if not callable(evaluate_fn):
        raise ValueError("evaluate_fn must be callable.")


def _supports_player_to_move(evaluate_fn: EvaluateFn) -> bool:
    try:
        sig = inspect.signature(evaluate_fn)
    except (TypeError, ValueError):
        return False

    positional = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
    return positional >= 3


def _board_to_bitboards(board: Board, ai_player: int) -> tuple[int, int, int]:
    """Convert 4x4x4 board into (ai_bits, opp_bits, empty_count)."""
    opp = _get_opponent(ai_player)
    ai_bits = 0
    opp_bits = 0
    empty_count = 0
    idx = 0
    for layer in board:
        for row in layer:
            for cell in row:
                if cell == ai_player:
                    ai_bits |= 1 << idx
                elif cell == opp:
                    opp_bits |= 1 << idx
                else:
                    empty_count += 1
                idx += 1
    return ai_bits, opp_bits, empty_count


def _clone_board(board: Board) -> Board:
    return [[row.copy() for row in layer] for layer in board]


def _has_won_at(player_bits: int, move_idx: int) -> bool:
    for mask in _CELL_LINE_MASKS[move_idx]:
        if (player_bits & mask) == mask:
            return True
    return False


def _score_move_idx(
    move_idx: int,
    my_bits: int,
    opp_bits: int,
    tt_move_idx: Optional[int],
) -> int:
    """Fast tactical priority score for move ordering using precomputed line masks."""
    if move_idx == tt_move_idx:
        return 1_000_000_000

    bit = 1 << move_idx
    my_after = my_bits | bit
    opp_after = opp_bits | bit

    priority = _CELL_LINE_COUNTS[move_idx]  # 7 for corners & center, 4 otherwise
    my_twos = 0
    opp_twos = 0

    for mask in _CELL_LINE_MASKS[move_idx]:
        # 1. Immediate win for side to move
        if (my_after & mask) == mask:
            return 500_000_000
        # 2. Immediate block against opponent's 3-in-a-row
        if (opp_after & mask) == mask:
            priority += 50_000_000
            continue

        has_mine = (my_bits & mask) != 0
        has_opp = (opp_bits & mask) != 0

        if not has_opp:
            count = (my_bits & mask).bit_count()
            if count == 2:
                my_twos += 1
                priority += 5_000
            elif count == 1:
                priority += 300
            else:
                priority += 40
        elif not has_mine:
            count = (opp_bits & mask).bit_count()
            if count == 2:
                opp_twos += 1
                priority += 3_000
            elif count == 1:
                priority += 150

    if my_twos >= 2:
        priority += 100_000  # Fork creation
    if opp_twos >= 2:
        priority += 60_000   # Fork prevention

    return priority


def _get_ordered_move_indices(
    occupied_bits: int,
    my_bits: int,
    opp_bits: int,
    use_move_ordering: bool,
    tt_move_idx: Optional[int],
) -> list[int]:
    empty_indices = [idx for idx in range(64) if not ((occupied_bits >> idx) & 1)]
    if not use_move_ordering:
        if tt_move_idx is not None and tt_move_idx in empty_indices:
            empty_indices.remove(tt_move_idx)
            empty_indices.insert(0, tt_move_idx)
        return empty_indices

    empty_indices.sort(
        key=lambda idx: _score_move_idx(idx, my_bits, opp_bits, tt_move_idx),
        reverse=True,
    )
    return empty_indices


def order_moves(
    board: Board,
    valid_moves: list[Move],
    current_player: int,
    tt_move: Optional[Move] = None,
) -> list[Move]:
    """Order legal moves from most promising to least promising for current_player."""
    if not valid_moves:
        return []
    my_bits, opp_bits, _ = _board_to_bitboards(board, current_player)
    tt_move_idx = _MOVE_TO_IDX.get(tt_move) if tt_move is not None else None
    return sorted(
        valid_moves,
        key=lambda m: _score_move_idx(_MOVE_TO_IDX[m], my_bits, opp_bits, tt_move_idx),
        reverse=True,
    )


def _to_tt_score(score: float, ply: int) -> float:
    if score > _MATE_THRESHOLD:
        return score + ply
    if score < -_MATE_THRESHOLD:
        return score - ply
    return score


def _from_tt_score(score: float, ply: int) -> float:
    if score > _MATE_THRESHOLD:
        return score - ply
    if score < -_MATE_THRESHOLD:
        return score + ply
    return score


class _SearchCancelled(Exception):
    """Internal exception raised when iterative deepening hits its time limit."""


class _OptimizedSearcher:
    """Stateful Alpha-Beta Minimax searcher with TT, Move Ordering, and time checks."""

    def __init__(
        self,
        ai_player: int,
        evaluate_fn: EvaluateFn,
        pass_turn: bool,
        use_alpha_beta: bool,
        use_move_ordering: bool,
        tt: Optional[TranspositionTable],
        stats: Optional[OptimizationStats],
        deadline: Optional[float],
        root_pv_idx: Optional[int] = None,
    ) -> None:
        self.ai_player = ai_player
        self.opponent = _get_opponent(ai_player)
        self.evaluate_fn = evaluate_fn
        self.pass_turn = pass_turn
        self.use_alpha_beta = use_alpha_beta
        self.use_move_ordering = use_move_ordering
        self.tt = tt
        self.stats = stats
        self.deadline = deadline
        self.root_pv_idx = root_pv_idx
        self._check_counter = 0

    def _check_timeout(self) -> None:
        if self.deadline is None:
            return
        self._check_counter += 1
        if (self._check_counter & 1023) == 0 and time.perf_counter() >= self.deadline:
            raise _SearchCancelled()

    def _evaluate_leaf(self, board: Board, player_to_move: int) -> float:
        score = (
            self.evaluate_fn(board, self.ai_player, player_to_move)
            if self.pass_turn
            else self.evaluate_fn(board, self.ai_player)
        )
        if isinstance(score, bool) or not isinstance(score, (int, float)) or math.isnan(score):
            raise ValueError("evaluate_fn must return a valid numeric score.")
        return float(score)

    def alphabeta(
        self,
        work_board: Board,
        ai_bits: int,
        opp_bits: int,
        empty_count: int,
        depth: int,
        ply: int,
        alpha: float,
        beta: float,
        maximizing_player: bool,
    ) -> tuple[float, Optional[int]]:
        self._check_timeout()

        if self.stats is not None:
            self.stats.nodes_visited += 1

        if empty_count == 0:
            return 0.0, None

        if depth == 0:
            player_to_move = self.ai_player if maximizing_player else self.opponent
            return self._evaluate_leaf(work_board, player_to_move), None

        orig_alpha = alpha
        orig_beta = beta
        tt_key = (ai_bits, opp_bits, maximizing_player)
        tt_move_idx: Optional[int] = self.root_pv_idx if ply == 0 else None

        if self.tt is not None and self.use_alpha_beta:
            entry = self.tt.get(tt_key)
            if entry is not None:
                if entry.best_move_idx is not None:
                    tt_move_idx = entry.best_move_idx
                if entry.depth >= depth:
                    if self.stats is not None:
                        self.stats.tt_hits += 1
                    stored_val = _from_tt_score(entry.value, ply)
                    if entry.flag == _EXACT:
                        if self.stats is not None:
                            self.stats.tt_cutoffs += 1
                        return stored_val, entry.best_move_idx
                    if entry.flag == _LOWERBOUND:
                        alpha = max(alpha, stored_val)
                    elif entry.flag == _UPPERBOUND:
                        beta = min(beta, stored_val)
                    if alpha >= beta:
                        if self.stats is not None:
                            self.stats.tt_cutoffs += 1
                        return stored_val, entry.best_move_idx

        occupied = ai_bits | opp_bits
        if maximizing_player:
            moves = _get_ordered_move_indices(
                occupied, ai_bits, opp_bits, self.use_move_ordering, tt_move_idx
            )
            best_score = float("-inf")
            best_move_idx: Optional[int] = None
            total_moves = len(moves)

            for i, move_idx in enumerate(moves):
                layer, row, col = _ALL_MOVES[move_idx]
                bit = 1 << move_idx
                next_ai_bits = ai_bits | bit

                if _has_won_at(next_ai_bits, move_idx):
                    score = float(WIN_SCORE - (ply + 1))
                else:
                    work_board[layer][row][col] = self.ai_player
                    score, _ = self.alphabeta(
                        work_board,
                        next_ai_bits,
                        opp_bits,
                        empty_count - 1,
                        depth - 1,
                        ply + 1,
                        alpha,
                        beta,
                        False,
                    )
                    work_board[layer][row][col] = EMPTY

                if score > best_score:
                    best_score = score
                    best_move_idx = move_idx

                if self.use_alpha_beta:
                    alpha = max(alpha, score)
                    if beta <= alpha:
                        remaining = total_moves - i - 1
                        if self.stats is not None and remaining > 0:
                            self.stats.pruned_branches += remaining
                            self.stats.cutoffs += 1
                        break
        else:
            moves = _get_ordered_move_indices(
                occupied, opp_bits, ai_bits, self.use_move_ordering, tt_move_idx
            )
            best_score = float("inf")
            best_move_idx = None
            total_moves = len(moves)

            for i, move_idx in enumerate(moves):
                layer, row, col = _ALL_MOVES[move_idx]
                bit = 1 << move_idx
                next_opp_bits = opp_bits | bit

                if _has_won_at(next_opp_bits, move_idx):
                    score = float(-(WIN_SCORE - (ply + 1)))
                else:
                    work_board[layer][row][col] = self.opponent
                    score, _ = self.alphabeta(
                        work_board,
                        ai_bits,
                        next_opp_bits,
                        empty_count - 1,
                        depth - 1,
                        ply + 1,
                        alpha,
                        beta,
                        True,
                    )
                    work_board[layer][row][col] = EMPTY

                if score < best_score:
                    best_score = score
                    best_move_idx = move_idx

                if self.use_alpha_beta:
                    beta = min(beta, score)
                    if beta <= alpha:
                        remaining = total_moves - i - 1
                        if self.stats is not None and remaining > 0:
                            self.stats.pruned_branches += remaining
                            self.stats.cutoffs += 1
                        break

        if self.tt is not None and self.use_alpha_beta:
            if best_score <= orig_alpha:
                flag = _UPPERBOUND
            elif best_score >= orig_beta:
                flag = _LOWERBOUND
            else:
                flag = _EXACT
            self.tt.store(
                tt_key,
                depth=depth,
                flag=flag,
                value=_to_tt_score(best_score, ply),
                best_move_idx=best_move_idx,
            )

        return best_score, best_move_idx


def find_best_move_optimized(
    board: Board,
    depth: int,
    ai_player: int = AI,
    evaluate_fn: EvaluateFn = evaluate_heuristic_2,
    use_alpha_beta: bool = True,
    use_move_ordering: bool = True,
    use_transposition_table: bool = True,
    stats: Optional[OptimizationStats] = None,
) -> Optional[Move]:
    """Find the best move at a fixed depth using Move Ordering and Transposition Tables."""
    _validate_inputs(board, depth, ai_player, evaluate_fn, min_depth=1)
    start_time = time.perf_counter()

    if check_winner(board) is not None or not get_valid_moves(board):
        return None

    ai_bits, opp_bits, empty_count = _board_to_bitboards(board, ai_player)
    work_board = _clone_board(board)
    tt = TranspositionTable() if (use_transposition_table and use_alpha_beta) else None
    searcher = _OptimizedSearcher(
        ai_player=ai_player,
        evaluate_fn=evaluate_fn,
        pass_turn=_supports_player_to_move(evaluate_fn),
        use_alpha_beta=use_alpha_beta,
        use_move_ordering=use_move_ordering,
        tt=tt,
        stats=stats,
        deadline=None,
    )

    score, best_idx = searcher.alphabeta(
        work_board=work_board,
        ai_bits=ai_bits,
        opp_bits=opp_bits,
        empty_count=empty_count,
        depth=depth,
        ply=0,
        alpha=float("-inf"),
        beta=float("inf"),
        maximizing_player=True,
    )

    if stats is not None:
        stats.completed_depth = depth
        stats.best_score = score
        stats.elapsed_seconds = time.perf_counter() - start_time
        stats.depth_nodes[depth] = stats.nodes_visited

    return _ALL_MOVES[best_idx] if best_idx is not None else None


def iterative_deepening_search(
    board: Board,
    max_depth: int,
    ai_player: int = AI,
    evaluate_fn: EvaluateFn = evaluate_heuristic_2,
    time_limit: Optional[float] = None,
    use_move_ordering: bool = True,
    use_transposition_table: bool = True,
    stats: Optional[OptimizationStats] = None,
) -> Optional[Move]:
    """Run Iterative Deepening Alpha-Beta search up to max_depth (or time_limit seconds).

    Each completed depth seeds the Transposition Table so the next depth explores
    the previous best move (PV move) first, maximizing Alpha-Beta pruning.
    """
    _validate_inputs(board, max_depth, ai_player, evaluate_fn, min_depth=1)
    if time_limit is not None and (
        isinstance(time_limit, bool)
        or not isinstance(time_limit, (int, float))
        or math.isnan(time_limit)
        or time_limit <= 0
    ):
        raise ValueError("time_limit must be a positive number or None.")

    start_time = time.perf_counter()

    if check_winner(board) is not None or not get_valid_moves(board):
        return None

    ai_bits, opp_bits, empty_count = _board_to_bitboards(board, ai_player)
    work_board = _clone_board(board)
    tt = TranspositionTable() if use_transposition_table else None
    pass_turn = _supports_player_to_move(evaluate_fn)

    # Fallback move in case time_limit triggers unexpectedly early.
    ordered_root = _get_ordered_move_indices(
        ai_bits | opp_bits, ai_bits, opp_bits, use_move_ordering, None
    )
    best_move_idx: Optional[int] = ordered_root[0] if ordered_root else None
    best_score = 0.0

    # Complete depth 1 without timeout so we always return a searched move.
    searcher_d1 = _OptimizedSearcher(
        ai_player=ai_player,
        evaluate_fn=evaluate_fn,
        pass_turn=pass_turn,
        use_alpha_beta=True,
        use_move_ordering=use_move_ordering,
        tt=tt,
        stats=stats,
        deadline=None,
    )
    score, move_idx = searcher_d1.alphabeta(
        work_board=work_board,
        ai_bits=ai_bits,
        opp_bits=opp_bits,
        empty_count=empty_count,
        depth=1,
        ply=0,
        alpha=float("-inf"),
        beta=float("inf"),
        maximizing_player=True,
    )
    if move_idx is not None:
        best_move_idx = move_idx
        best_score = score
    if stats is not None:
        stats.completed_depth = 1
        stats.best_score = best_score
        stats.depth_nodes[1] = stats.nodes_visited

    # Stop early on forced mate found at depth 1.
    if best_score >= WIN_SCORE - 1:
        if stats is not None:
            stats.elapsed_seconds = time.perf_counter() - start_time
        return _ALL_MOVES[best_move_idx] if best_move_idx is not None else None

    deadline = (start_time + time_limit) if time_limit is not None else None
    prev_nodes = stats.nodes_visited if stats is not None else 0

    for current_depth in range(2, min(max_depth, empty_count) + 1):
        if deadline is not None and time.perf_counter() >= deadline:
            break

        # Keep TT across depths; if TT disabled, seed root PV via move ordering.
        searcher = _OptimizedSearcher(
            ai_player=ai_player,
            evaluate_fn=evaluate_fn,
            pass_turn=pass_turn,
            use_alpha_beta=True,
            use_move_ordering=use_move_ordering,
            tt=tt,
            stats=stats,
            deadline=deadline,
            root_pv_idx=best_move_idx,
        )
        try:
            score, move_idx = searcher.alphabeta(
                work_board=work_board,
                ai_bits=ai_bits,
                opp_bits=opp_bits,
                empty_count=empty_count,
                depth=current_depth,
                ply=0,
                alpha=float("-inf"),
                beta=float("inf"),
                maximizing_player=True,
            )
            if move_idx is not None:
                best_move_idx = move_idx
                best_score = score
            if stats is not None:
                stats.completed_depth = current_depth
                stats.best_score = best_score
                stats.depth_nodes[current_depth] = stats.nodes_visited - prev_nodes
                prev_nodes = stats.nodes_visited

            if best_score > _MATE_THRESHOLD:
                break
        except _SearchCancelled:
            break

    if stats is not None:
        stats.elapsed_seconds = time.perf_counter() - start_time

    return _ALL_MOVES[best_move_idx] if best_move_idx is not None else None
