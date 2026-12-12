import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import List, Optional, Tuple

from src.game.board import AI, BOARD_SIZE, EMPTY, HUMAN, get_valid_moves, make_move
from src.game.rules import check_winner

Board = list[list[list[int]]]
Move = tuple[int, int, int]
EvaluateFn = Callable[..., float]

WIN_SCORE = 1_000_000_000
_VALID_CELL_VALUES = (EMPTY, HUMAN, AI)


@dataclass
class SearchStats:
    """Tracks search metrics for Minimax and Alpha-Beta Pruning."""

    nodes_visited: int = 0
    pruned_branches: int = 0
    cutoffs: int = 0


def _neutral_evaluate(board: Board, ai_player: int) -> float:
    """Default neutral evaluator used when no heuristic function is injected."""
    return 0.0


def _get_opponent(player: int) -> int:
    return HUMAN if player == AI else AI


def _validate_player(ai_player: int) -> None:
    if isinstance(ai_player, bool) or ai_player not in (HUMAN, AI):
        raise ValueError(f"ai_player must be HUMAN ({HUMAN}) or AI ({AI}).")


def _validate_board(board: Board) -> None:
    if not isinstance(board, list) or len(board) != BOARD_SIZE:
        raise ValueError(f"Board must be a list of {BOARD_SIZE} layers.")

    for layer in board:
        if not isinstance(layer, list) or len(layer) != BOARD_SIZE:
            raise ValueError(f"Each layer must be a list of {BOARD_SIZE} rows.")

        for row in layer:
            if not isinstance(row, list) or len(row) != BOARD_SIZE:
                raise ValueError(f"Each row must be a list of {BOARD_SIZE} cells.")

            for cell in row:
                if isinstance(cell, bool) or cell not in _VALID_CELL_VALUES:
                    raise ValueError(
                        f"Board cell values must be in {_VALID_CELL_VALUES}."
                    )


def _validate_depth(depth: int, min_depth: int) -> None:
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < min_depth:
        raise ValueError(f"Search depth must be an integer >= {min_depth}.")


def _validate_evaluate_fn(evaluate_fn: EvaluateFn) -> None:
    if not callable(evaluate_fn):
        raise ValueError("evaluate_fn must be callable.")




def _validate_bound(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(value):
        raise ValueError(f"{name} must be a valid number.")



def _validate_use_alpha_beta(use_alpha_beta: bool) -> None:
    if not isinstance(use_alpha_beta, bool):
        raise ValueError("use_alpha_beta must be a boolean.")



def _supports_player_to_move(evaluate_fn: EvaluateFn) -> bool:
    """Return True if evaluate_fn accepts a 3rd positional argument (player_to_move)."""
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


def _evaluate_leaf(
    board: Board,
    ai_player: int,
    evaluate_fn: EvaluateFn,
    player_to_move: int,
    pass_turn: bool,
) -> float:
    score = (
        evaluate_fn(board, ai_player, player_to_move)
        if pass_turn
        else evaluate_fn(board, ai_player)
    )
    if isinstance(score, bool) or not isinstance(score, (int, float)) or math.isnan(score):
        raise ValueError("evaluate_fn must return a valid numeric score.")
    return float(score)


def _minimax_recursive(
    board: Board,
    depth: int,
    alpha: float,
    beta: float,
    maximizing_player: bool,
    ai_player: int,
    evaluate_fn: EvaluateFn,
    use_alpha_beta: bool,
    stats: SearchStats | None,
    pass_turn: bool = False,
) -> float:
    if stats is not None:
        stats.nodes_visited += 1

    winner = check_winner(board)
    if winner is not None:
        if winner == ai_player:
            return float(WIN_SCORE + depth)
        return float(-WIN_SCORE - depth)

    valid_moves = get_valid_moves(board)
    if not valid_moves:
        return 0.0

    opponent = _get_opponent(ai_player)

    if depth == 0:
        player_to_move = ai_player if maximizing_player else opponent
        return _evaluate_leaf(board, ai_player, evaluate_fn, player_to_move, pass_turn)

    if maximizing_player:
        max_eval = float("-inf")
        total_moves = len(valid_moves)

        for idx, move in enumerate(valid_moves):
            next_board = make_move(board, move, ai_player)
            eval_score = _minimax_recursive(
                next_board,
                depth - 1,
                alpha,
                beta,
                False,
                ai_player,
                evaluate_fn,
                use_alpha_beta,
                stats,
                pass_turn,
            )

            # if eval_score > max_eval:
            #      max_eval = eval_score

            max_eval = max(max_eval, eval_score)

            if use_alpha_beta:
                # if eval_score > alpha:
                #     alpha = eval_score
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    remaining = total_moves - idx - 1
                    if stats is not None and remaining > 0:
                        stats.pruned_branches += remaining
                        stats.cutoffs += 1
                    break

        return max_eval

    min_eval = float("inf")
    total_moves = len(valid_moves)

    for idx, move in enumerate(valid_moves):
        next_board = make_move(board, move, opponent)
        eval_score = _minimax_recursive(
            next_board,
            depth - 1,
            alpha,
            beta,
            True,
            ai_player,
            evaluate_fn,
            use_alpha_beta,
            stats,
            pass_turn,
        )
        # if eval_score < min_eval:
        #     min_eval = eval_score
        min_eval = min(min_eval, eval_score)

        if use_alpha_beta:
            # if eval_score < beta:
            #     beta = eval_score
            beta = min(beta, eval_score)
            if beta <= alpha:
                remaining = total_moves - idx - 1
                if stats is not None and remaining > 0:
                    stats.pruned_branches += remaining
                    stats.cutoffs += 1
                break

    return min_eval


def minimax(
    board: Board,
    depth: int,
    alpha: float = float("-inf"),
    beta: float = float("inf"),
    maximizing_player: bool = True,
    ai_player: int = AI,
    evaluate_fn: EvaluateFn = _neutral_evaluate,
    use_alpha_beta: bool = True,
    stats: Optional[SearchStats] = None,
) -> float:
    """Evaluate a board state using recursive Minimax with optional Alpha-Beta pruning.

    Args:
        board: 4x4x4 game board (board[layer][row][col]).
        depth: Remaining search depth (>= 0).
        alpha: Lower bound for MAX player.
        beta: Upper bound for MIN player.
        maximizing_player: True if current turn belongs to MAX (ai_player), False for MIN.
        ai_player: Player ID representing the AI (HUMAN=1 or AI=2).
        evaluate_fn: Injected heuristic function with signature evaluate_fn(board, ai_player).
        use_alpha_beta: Enable Alpha-Beta pruning when True; plain Minimax when False.
        stats: Optional SearchStats instance to record visited nodes and pruned branches.

    Returns:
        Minimax evaluation score from ai_player's perspective.
    """
    _validate_board(board)
    _validate_depth(depth, min_depth=0)
    _validate_bound(alpha, "alpha")
    _validate_bound(beta, "beta")
    if not isinstance(maximizing_player, bool):
        raise ValueError("maximizing_player must be a boolean.")
    _validate_player(ai_player)
    _validate_evaluate_fn(evaluate_fn)
    _validate_use_alpha_beta(use_alpha_beta)
    pass_turn = _supports_player_to_move(evaluate_fn)

    return _minimax_recursive(
        board=board,
        depth=depth,
        alpha=float(alpha),
        beta=float(beta),
        maximizing_player=maximizing_player,
        ai_player=ai_player,
        evaluate_fn=evaluate_fn,
        use_alpha_beta=use_alpha_beta,
        stats=stats,
        pass_turn=pass_turn,
    )


def find_best_move(
    board: Board,
    depth: int,
    ai_player: int = AI,
    evaluate_fn: EvaluateFn = _neutral_evaluate,
    use_alpha_beta: bool = True,
    stats: Optional[SearchStats] = None,
) -> Optional[Move]:
    """Find and return the best legal move (layer, row, col) for ai_player.

    Returns None if the game is already terminal (a player has won or the board is full).
    """
    _validate_board(board)
    _validate_depth(depth, min_depth=1)
    _validate_player(ai_player)
    _validate_evaluate_fn(evaluate_fn)
    _validate_use_alpha_beta(use_alpha_beta)
    pass_turn = _supports_player_to_move(evaluate_fn)

    if stats is not None:
        stats.nodes_visited += 1

    if check_winner(board) is not None :
        return None

    valid_moves = get_valid_moves(board)
    if not valid_moves:
        return None

    best_move: Optional[Move] = None
    best_score = float("-inf")
    alpha = float("-inf")
    beta = float("inf")
    total_moves = len(valid_moves)

    for idx, move in enumerate(valid_moves):
        next_board = make_move(board, move, ai_player)
        score = _minimax_recursive(
            board=next_board,
            depth=depth - 1,
            alpha=alpha,
            beta=beta,
            maximizing_player=False,
            ai_player=ai_player,
            evaluate_fn=evaluate_fn,
            use_alpha_beta=use_alpha_beta,
            stats=stats,
            pass_turn=pass_turn,
        )

        if score > best_score:
            best_score = score
            best_move = move

        if use_alpha_beta:
            # if score > alpha:
            #     alpha = score
            alpha = max(alpha, score)
            if beta <= alpha:
                remaining = total_moves - idx - 1
                if stats is not None and remaining > 0:
                    stats.pruned_branches += remaining
                    stats.cutoffs += 1
                break

    return best_move
