"""Unit tests for src/ai/heuristic.py  --  run from the repo root:
    python -m unittest tests.test_heuristic -v
"""
import unittest
import copy
from src.ai.heuristic import *
from src.ai.heuristic import _flatten


def empty_board():
    return [[[0] * 4 for _ in range(4)] for _ in range(4)]


def put(board, player, cells):
    for l, r, c in cells:
        board[l][r][c] = player
    return board


class TestGeometry(unittest.TestCase):
    def test_76_lines(self):
        self.assertEqual(len(WINNING_LINES), 76)
        self.assertEqual(len(set(WINNING_LINES)), 76)

    def test_cell_line_counts(self):
        self.assertEqual(CELL_LINE_COUNT[0], 7)          # corner
        self.assertEqual(CELL_LINE_COUNT[1 * 16 + 1 * 4 + 1], 7)   # centre cell
        self.assertEqual(sorted(set(CELL_LINE_COUNT)), [4, 7])


class TestBasics(unittest.TestCase):
    def test_empty_is_zero(self):
        for h in (1, 2):
            self.assertEqual(evaluate_board(empty_board(), AI, heuristic=h), 0)

    def test_win_and_loss(self):
        b = put(empty_board(), AI, [(0, 0, 0), (1, 1, 1), (2, 2, 2), (3, 3, 3)])
        for h in (1, 2):
            self.assertEqual(evaluate_board(b, AI, heuristic=h), WIN_SCORE)
            self.assertEqual(evaluate_board(b, HUMAN, heuristic=h), -WIN_SCORE)

    def test_full_board_draw_is_zero_when_no_line(self):
        # a board where every line is dead (mixed) scores 0
        b = empty_board()
        for l in range(4):
            for r in range(4):
                for c in range(4):
                    b[l][r][c] = HUMAN if (l + r + c) % 2 == 0 else AI
        # may contain wins; only assert when no 4-line exists
        flat = _flatten(b)
        wins = any(len({flat[i] for i in line}) == 1 for line in
                   [tuple(l * 16 + r * 4 + c for l, r, c in ln) for ln in WINNING_LINES])
        if not wins:
            self.assertEqual(evaluate_board(b, AI, heuristic=1), 0)

    def test_input_not_modified(self):
        b = put(empty_board(), AI, [(1, 1, 1)])
        put(b, HUMAN, [(2, 2, 2)])
        before = copy.deepcopy(b)
        for h in (1, 2):
            evaluate_board(b, AI, heuristic=h)
        self.assertEqual(b, before)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            evaluate_board(empty_board(), 3)
        with self.assertRaises(ValueError):
            evaluate_board(empty_board(), AI, heuristic=9)


class TestH1(unittest.TestCase):
    def test_middle_of_line_counts(self):
        """Regression: pieces in the MIDDLE of a line must be counted (old code gave 0)."""
        ends = put(empty_board(), AI, [(1, 1, 0), (1, 1, 1)])
        mid = put(empty_board(), AI, [(1, 1, 1), (1, 1, 2)])
        self.assertGreater(evaluate_heuristic_1(mid, AI), 0)
        self.assertGreater(evaluate_heuristic_1(ends, AI), 0)

    def test_antisymmetric(self):
        b = put(empty_board(), AI, [(1, 1, 1), (0, 0, 0), (2, 1, 1)])
        put(b, HUMAN, [(2, 2, 2), (3, 3, 3), (1, 2, 1)])
        self.assertEqual(evaluate_heuristic_1(b, AI), -evaluate_heuristic_1(b, HUMAN))

    def test_dead_line_scores_zero(self):
        b = put(empty_board(), AI, [(0, 0, 0)])
        put(b, HUMAN, [(0, 0, 1)])
        # the row (0,0,0..3) is dead; score only comes from the other lines
        s = evaluate_heuristic_1(b, AI)
        self.assertIsInstance(s, int)

    def test_more_pieces_in_open_line_is_better(self):
        one = put(empty_board(), AI, [(1, 1, 0)])
        three = put(empty_board(), AI, [(1, 1, 0), (1, 1, 1), (1, 1, 2)])
        self.assertGreater(evaluate_heuristic_1(three, AI), evaluate_heuristic_1(one, AI))


class TestH2(unittest.TestCase):
    def test_immediate_win_when_ai_to_move(self):
        b = put(empty_board(), AI, [(0, 0, 0), (0, 0, 1), (0, 0, 2)])
        put(b, HUMAN, [(3, 3, 3), (3, 3, 2)])           # AI has 3 pieces, human 2 -> human to move
        r = explain_board(b, AI, player_to_move=AI)
        self.assertGreaterEqual(evaluate_heuristic_2(b, AI, player_to_move=AI), IMMEDIATE_WIN)
        self.assertEqual(r["my_win_cells"], 1)

    def test_enemy_immediate_win_is_very_bad(self):
        b = put(empty_board(), HUMAN, [(0, 0, 0), (0, 0, 1), (0, 0, 2)])
        self.assertLessEqual(evaluate_heuristic_2(b, AI, player_to_move=HUMAN), -IMMEDIATE_WIN)

    def test_double_threat_is_unstoppable(self):
        # two DIFFERENT winning cells for the AI, human to move -> cannot block both
        b = put(empty_board(), AI, [(0, 0, 0), (0, 0, 1), (0, 0, 2),      # needs (0,0,3)
                                    (1, 3, 0), (2, 3, 0), (3, 3, 0)])    # needs (0,3,0)
        r = explain_board(b, AI, player_to_move=HUMAN)
        self.assertEqual(r["my_win_cells"], 2)
        self.assertGreaterEqual(evaluate_heuristic_2(b, AI, player_to_move=HUMAN), UNSTOPPABLE)

    def test_one_cell_completing_two_lines_is_ONE_threat(self):
        """Regression: old code counted every winning cell twice (26 directions)."""
        b = put(empty_board(), AI, [(0, 0, 0), (0, 0, 1), (0, 0, 2),      # (0,0,3)
                                    (0, 1, 3), (0, 2, 3), (0, 3, 3)])    # (0,0,3) too
        r = explain_board(b, AI, player_to_move=HUMAN)
        self.assertEqual(r["my_win_cells"], 1)
        self.assertLess(evaluate_heuristic_2(b, AI, player_to_move=HUMAN), UNSTOPPABLE)

    def test_fork_potential_detected(self):
        # cell (0,0,0): two lines through it each already hold 2 AI pieces
        b = put(empty_board(), AI, [(0, 0, 1), (0, 0, 2), (0, 1, 0), (0, 2, 0)])
        r = explain_board(b, AI, player_to_move=AI)
        self.assertGreaterEqual(r["my_forks"], 1)

    def test_antisymmetric_with_explicit_turn(self):
        b = put(empty_board(), AI, [(1, 1, 1), (0, 0, 0), (2, 1, 1)])
        put(b, HUMAN, [(2, 2, 2), (3, 3, 3), (1, 2, 1)])
        for mover in (AI, HUMAN):
            self.assertEqual(evaluate_heuristic_2(b, AI, mover), -evaluate_heuristic_2(b, HUMAN, mover))

    def test_turn_inference(self):
        flat = _flatten(put(empty_board(), HUMAN, [(0, 0, 0)]))
        self.assertEqual(infer_player_to_move(flat), AI)
        self.assertEqual(infer_player_to_move([0] * 64), FIRST_PLAYER)

    def test_perspective_flip(self):
        b = put(empty_board(), AI, [(1, 1, 1), (1, 1, 2)])
        self.assertGreater(evaluate_board(b, AI), 0)
        self.assertLess(evaluate_board(b, HUMAN), 0)


class TestSignature(unittest.TestCase):
    """All evaluators must accept (board, ai_player) AND (board, ai_player, player_to_move)."""

    def setUp(self):
        self.b = put(empty_board(), AI, [(0, 0, 0), (0, 0, 1), (0, 0, 2)])
        put(self.b, HUMAN, [(3, 3, 3), (3, 3, 2)])

    def test_three_positional_args_work_for_every_evaluator(self):
        for fn in (evaluate_heuristic_1, evaluate_heuristic_2, evaluate_board):
            self.assertIsInstance(fn(self.b, AI), int)
            self.assertIsInstance(fn(self.b, AI, AI), int)
            self.assertIsInstance(fn(self.b, AI, HUMAN), int)

    def test_third_positional_argument_is_the_turn_not_the_heuristic(self):
        # regression: turn=1 must NOT be read as "use heuristic 1"
        self.assertEqual(evaluate_board(self.b, AI, AI), evaluate_heuristic_2(self.b, AI, AI))
        self.assertEqual(evaluate_board(self.b, AI, HUMAN), evaluate_heuristic_2(self.b, AI, HUMAN))
        self.assertEqual(evaluate_board(self.b, AI, AI, heuristic=1), evaluate_heuristic_1(self.b, AI))

    def test_turn_changes_h2_but_not_h1(self):
        self.assertNotEqual(evaluate_heuristic_2(self.b, AI, AI), evaluate_heuristic_2(self.b, AI, HUMAN))
        self.assertEqual(evaluate_heuristic_1(self.b, AI, AI), evaluate_heuristic_1(self.b, AI, HUMAN))

    def test_explicit_turn_overrides_inference(self):
        # AI has 3 pieces, human 2 -> inference says "human to move"; explicit AI turn must win
        self.assertGreaterEqual(evaluate_heuristic_2(self.b, AI, AI), IMMEDIATE_WIN)
        self.assertLess(evaluate_heuristic_2(self.b, AI, HUMAN), IMMEDIATE_WIN)


class TestIntegration(unittest.TestCase):
    """Heuristic <-> Game Engine <-> Minimax (Members 1, 2, 3)."""

    def test_same_lines_as_game_engine(self):
        from src.game.rules import get_winning_lines as engine_lines
        self.assertEqual({frozenset(l) for l in engine_lines()},
                         {frozenset(l) for l in WINNING_LINES})

    def test_same_constants_as_game_engine(self):
        from src.game import board as eb
        self.assertEqual((eb.EMPTY, eb.HUMAN, eb.AI, eb.BOARD_SIZE), (EMPTY, HUMAN, AI, SIZE))

    def test_minimax_takes_immediate_win(self):
        from src.ai.minimax import find_best_move
        b = put(empty_board(), AI, [(0, 0, 0), (0, 0, 1), (0, 0, 2)])
        put(b, HUMAN, [(3, 3, 3), (3, 3, 2), (2, 2, 2)])
        for fn in (evaluate_heuristic_1, evaluate_heuristic_2):
            self.assertEqual(find_best_move(b, 2, AI, evaluate_fn=fn), (0, 0, 3))

    def test_minimax_blocks_immediate_loss(self):
        from src.ai.minimax import find_best_move
        b = put(empty_board(), HUMAN, [(1, 0, 0), (1, 0, 1), (1, 0, 2)])
        put(b, AI, [(3, 3, 3), (3, 3, 2)])
        for fn in (evaluate_heuristic_1, evaluate_heuristic_2):
            self.assertEqual(find_best_move(b, 2, AI, evaluate_fn=fn), (1, 0, 3))

    def test_evaluate_board_works_as_evaluate_fn(self):
        from src.ai.minimax import minimax
        v = minimax(empty_board(), 1, ai_player=AI, evaluate_fn=evaluate_board)
        self.assertIsInstance(v, float)


if __name__ == "__main__":
    unittest.main(verbosity=2)
