"""Unit tests for src/ai/optimizer.py -- run from the repo root:
    python -m unittest tests.test_optimizer -v
"""

import copy
import unittest

from src.ai.heuristic import evaluate_heuristic_1, evaluate_heuristic_2
from src.ai.minimax import WIN_SCORE as MINIMAX_WIN_SCORE
from src.ai.minimax import SearchStats, find_best_move, minimax
from src.ai.optimizer import (
    WIN_SCORE as OPT_WIN_SCORE,
    OptimizationStats,
    TranspositionTable,
    find_best_move_optimized,
    iterative_deepening_search,
    order_moves,
)
from src.game.board import AI, BOARD_SIZE, EMPTY, HUMAN, create_board, get_valid_moves, make_move
from tests.test_minimax import fill_non_winning_pattern


class TestMoveOrdering(unittest.TestCase):
    def test_immediate_win_and_block_prioritized(self):
        board = create_board()
        # AI has 3 in a row needing (0, 0, 3)
        board[0][0][0] = AI
        board[0][0][1] = AI
        board[0][0][2] = AI
        # HUMAN has 3 in a row needing (1, 1, 3)
        board[1][1][0] = HUMAN
        board[1][1][1] = HUMAN
        board[1][1][2] = HUMAN

        ordered = order_moves(board, get_valid_moves(board), current_player=AI)
        self.assertEqual(ordered[0], (0, 0, 3))
        self.assertEqual(ordered[1], (1, 1, 3))

    def test_tt_move_placed_first(self):
        board = create_board()
        valid = get_valid_moves(board)
        tt_move = (2, 3, 1)
        ordered = order_moves(board, valid, current_player=AI, tt_move=tt_move)
        self.assertEqual(ordered[0], tt_move)
        self.assertEqual(set(ordered), set(valid))

    def test_center_and_corner_beat_edge_on_empty_board(self):
        board = create_board()
        ordered = order_moves(board, get_valid_moves(board), current_player=AI)
        # First 16 moves should be the 16 cells with 7 winning lines (8 corners + 8 inner centers).
        seven_line_cells = {
            (l, r, c)
            for l in range(BOARD_SIZE)
            for r in range(BOARD_SIZE)
            for c in range(BOARD_SIZE)
            if l in (0, 3) and r in (0, 3) and c in (0, 3)
            or l in (1, 2) and r in (1, 2) and c in (1, 2)
        }
        self.assertEqual(set(ordered[:16]), seven_line_cells)


class TestTranspositionTable(unittest.TestCase):
    def test_store_lookup_and_eviction(self):
        tt = TranspositionTable(max_entries=2)
        tt.store((1, 0, True), depth=2, flag=0, value=50.0, best_move_idx=5)
        tt.store((2, 0, True), depth=2, flag=0, value=60.0, best_move_idx=6)
        self.assertEqual(len(tt), 2)

        # Shallower overwrite should be ignored
        tt.store((1, 0, True), depth=1, flag=0, value=10.0, best_move_idx=1)
        self.assertEqual(tt.get((1, 0, True)).value, 50.0)

        # Third distinct key evicts oldest
        tt.store((3, 0, True), depth=2, flag=0, value=70.0, best_move_idx=7)
        self.assertEqual(len(tt), 2)
        self.assertIsNone(tt.get((1, 0, True)))
        self.assertIsNotNone(tt.get((3, 0, True)))


class TestOptimizedSearch(unittest.TestCase):
    def test_immediate_win_and_block(self):
        win_board = create_board()
        win_board[0][0][0] = AI
        win_board[0][0][1] = AI
        win_board[0][0][2] = AI
        win_board[3][3][3] = HUMAN

        self.assertEqual(
            find_best_move_optimized(win_board, depth=2, ai_player=AI),
            (0, 0, 3),
        )
        self.assertEqual(
            iterative_deepening_search(win_board, max_depth=3, ai_player=AI),
            (0, 0, 3),
        )

        block_board = create_board()
        block_board[2][1][0] = HUMAN
        block_board[2][1][1] = HUMAN
        block_board[2][1][2] = HUMAN
        block_board[0][0][0] = AI

        self.assertEqual(
            find_best_move_optimized(block_board, depth=2, ai_player=AI),
            (2, 1, 3),
        )
        self.assertEqual(
            iterative_deepening_search(block_board, max_depth=3, ai_player=AI),
            (2, 1, 3),
        )

    def test_matches_minimax_value_on_constrained_board(self):
        empty_cells = [
            (0, 0, 0),
            (0, 1, 2),
            (1, 1, 1),
            (1, 2, 3),
            (2, 0, 3),
            (2, 3, 0),
            (3, 2, 1),
        ]
        board = fill_non_winning_pattern(create_board(), empty_cells=empty_cells)

        for heuristic in (evaluate_heuristic_1, evaluate_heuristic_2):
            for depth in (2, 4):
                plain_score = minimax(
                    board,
                    depth=depth,
                    maximizing_player=True,
                    ai_player=AI,
                    evaluate_fn=heuristic,
                    use_alpha_beta=False,
                )
                opt_stats = OptimizationStats()
                opt_move = find_best_move_optimized(
                    board,
                    depth=depth,
                    ai_player=AI,
                    evaluate_fn=heuristic,
                    stats=opt_stats,
                )
                self.assertIn(opt_move, empty_cells)

                id_stats = OptimizationStats()
                id_move = iterative_deepening_search(
                    board,
                    max_depth=depth,
                    ai_player=AI,
                    evaluate_fn=heuristic,
                    stats=id_stats,
                )
                self.assertIn(id_move, empty_cells)
                self.assertEqual(id_stats.completed_depth, depth)

                if abs(plain_score) >= MINIMAX_WIN_SCORE:
                    # Terminal outcome: both must agree on winner sign and exact ply count.
                    plain_ply = depth - (abs(plain_score) - MINIMAX_WIN_SCORE)
                    opt_ply = OPT_WIN_SCORE - abs(opt_stats.best_score)
                    id_ply = OPT_WIN_SCORE - abs(id_stats.best_score)
                    self.assertEqual(opt_stats.best_score > 0, plain_score > 0)
                    self.assertEqual(id_stats.best_score > 0, plain_score > 0)
                    self.assertEqual(opt_ply, plain_ply)
                    self.assertEqual(id_ply, plain_ply)
                else:
                    self.assertEqual(opt_stats.best_score, plain_score)
                    self.assertEqual(id_stats.best_score, plain_score)

    def test_prefers_faster_win_with_tt_enabled(self):
        board = fill_non_winning_pattern(
            create_board(),
            empty_cells=[(0, 1, 0), (0, 1, 3), (2, 1, 1), (3, 3, 2)],
        )
        board[3][1][3] = HUMAN

        move = iterative_deepening_search(
            board, max_depth=3, ai_player=AI, evaluate_fn=evaluate_heuristic_2
        )
        self.assertEqual(move, (2, 1, 1))

    def test_reduces_nodes_vs_unordered_alpha_beta_on_midgame(self):
        board = create_board()
        for player, move in [
            (HUMAN, (1, 1, 1)),
            (AI, (2, 2, 2)),
            (HUMAN, (1, 2, 1)),
            (AI, (0, 0, 0)),
            (HUMAN, (2, 1, 1)),
            (AI, (3, 3, 3)),
        ]:
            board = make_move(board, move, player)

        base_stats = SearchStats()
        find_best_move(
            board,
            depth=3,
            ai_player=HUMAN,
            evaluate_fn=evaluate_heuristic_2,
            use_alpha_beta=True,
            stats=base_stats,
        )

        opt_stats = OptimizationStats()
        opt_move = find_best_move_optimized(
            board,
            depth=3,
            ai_player=HUMAN,
            evaluate_fn=evaluate_heuristic_2,
            stats=opt_stats,
        )

        self.assertIsNotNone(opt_move)
        self.assertLess(opt_stats.nodes_visited, base_stats.nodes_visited)

        # At depth=4 on midgame, transpositions (e.g. A1->H1->A2 == A2->H1->A1)
        # trigger real Transposition Table hits and cutoffs.
        tt_stats = OptimizationStats()
        find_best_move_optimized(
            board,
            depth=4,
            ai_player=HUMAN,
            evaluate_fn=evaluate_heuristic_1,
            stats=tt_stats,
        )
        self.assertGreater(tt_stats.tt_hits, 0)
        self.assertGreater(tt_stats.tt_cutoffs, 0)

    def test_board_unchanged_and_terminal_returns_none(self):
        board = create_board()
        board[0][0][0] = HUMAN
        snapshot = copy.deepcopy(board)

        move = iterative_deepening_search(board, max_depth=2, ai_player=AI, time_limit=0.5)
        self.assertIsNotNone(move)
        self.assertEqual(board, snapshot)

        won = create_board()
        for c in range(BOARD_SIZE):
            won[0][0][c] = AI
        self.assertIsNone(find_best_move_optimized(won, depth=2, ai_player=AI))
        self.assertIsNone(iterative_deepening_search(won, max_depth=2, ai_player=AI))

    def test_iterative_deepening_time_limit_and_validation(self):
        board = create_board()
        stats = OptimizationStats()
        move = iterative_deepening_search(
            board,
            max_depth=5,
            ai_player=AI,
            time_limit=0.05,
            stats=stats,
        )
        self.assertIsNotNone(move)
        self.assertGreaterEqual(stats.completed_depth, 1)

        with self.assertRaises(ValueError):
            iterative_deepening_search(board, max_depth=2, ai_player=AI, time_limit=0)
        with self.assertRaises(ValueError):
            find_best_move_optimized(board, depth=0, ai_player=AI)


if __name__ == "__main__":
    unittest.main(verbosity=2)
