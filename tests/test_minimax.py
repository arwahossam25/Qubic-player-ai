import copy
import unittest

from src.ai.minimax import (
    WIN_SCORE,
    SearchStats,
    find_best_move,
    minimax,
)
from src.game.board import (
    AI,
    BOARD_SIZE,
    EMPTY,
    HUMAN,
    create_board,
    get_valid_moves,
    make_move,
)
from src.game.rules import WINNING_LINES


def temporary_heuristic(board, ai_player):
    """Temporary test-only evaluation function injected for testing Minimax."""
    opponent = HUMAN if ai_player == AI else AI
    score = 0

    for line in WINNING_LINES:
        ai_count = 0
        opp_count = 0
        for layer, row, col in line:
            cell = board[layer][row][col]
            if cell == ai_player:
                ai_count += 1
            elif cell == opponent:
                opp_count += 1

        if ai_count > 0 and opp_count == 0:
            score += 10 ** ai_count
        elif opp_count > 0 and ai_count == 0:
            score -= 10 ** opp_count

    return score


def create_near_full_draw_board():
    """Return a known draw board from game engine tests with configurable cells."""
    return [
        [
            [1, 1, 2, 1],
            [1, 2, 2, 2],
            [2, 1, 1, 2],
            [1, 2, 2, 1],
        ],
        [
            [1, 2, 1, 1],
            [1, 2, 2, 1],
            [1, 2, 1, 1],
            [2, 1, 2, 2],
        ],
        [
            [1, 2, 1, 1],
            [1, 1, 2, 2],
            [1, 2, 2, 1],
            [2, 1, 2, 2],
        ],
        [
            [2, 2, 1, 2],
            [2, 1, 1, 2],
            [1, 2, 2, 1],
            [2, 2, 1, 2],
        ],
    ]


def fill_non_winning_pattern(board, empty_cells):
    """Fill all cells except `empty_cells` using a non-winning base draw pattern."""
    base = create_near_full_draw_board()
    empty_set = set(empty_cells)
    for layer in range(BOARD_SIZE):
        for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):
                if (layer, row, col) in empty_set:
                    board[layer][row][col] = EMPTY
                else:
                    board[layer][row][col] = base[layer][row][col]
    return board


class TestMinimaxAI(unittest.TestCase):
    def test_immediate_winning_move(self):
        board = create_board()
        board[1][2][0] = AI
        board[1][2][1] = AI
        board[1][2][2] = AI
        # Opponent also has 2 in a row elsewhere
        board[0][0][0] = HUMAN
        board[0][0][1] = HUMAN

        move = find_best_move(board, depth=1, ai_player=AI, evaluate_fn=temporary_heuristic)
        self.assertEqual(move, (1, 2, 3))

    def test_immediate_space_diagonal_win(self):
        board = create_board()
        board[0][0][0] = AI
        board[1][1][1] = AI
        board[2][2][2] = AI

        move = find_best_move(board, depth=1, ai_player=AI, evaluate_fn=temporary_heuristic)
        self.assertEqual(move, (3, 3, 3))

    def test_prefers_faster_win(self):
        # Constrain to 4 empty cells where (0, 1, 0) and (0, 1, 3) win in 3 plies,
        # while (2, 1, 1) and (3, 3, 2) win immediately in 1 ply.
        board = fill_non_winning_pattern(
            create_board(),
            empty_cells=[(0, 1, 0), (0, 1, 3), (2, 1, 1), (3, 3, 2)],
        )
        # Break the unrelated immediate win at (0, 1, 0) without creating any win.
        board[3][1][3] = HUMAN

        delayed_score = minimax(
            make_move(board, (0, 1, 0), AI),
            depth=2,
            maximizing_player=False,
            ai_player=AI,
            evaluate_fn=temporary_heuristic,
        )
        immediate_score = minimax(
            make_move(board, (2, 1, 1), AI),
            depth=2,
            maximizing_player=False,
            ai_player=AI,
            evaluate_fn=temporary_heuristic,
        )
        self.assertGreater(immediate_score, delayed_score)

        move = find_best_move(board, depth=3, ai_player=AI, evaluate_fn=temporary_heuristic)
        self.assertEqual(move, (2, 1, 1))

    def test_blocks_opponent_winning_move(self):
        board = create_board()
        board[2][0][1] = HUMAN
        board[2][1][1] = HUMAN
        board[2][2][1] = HUMAN

        # At depth >= 2, AI sees HUMAN winning on the next turn if not blocked
        move = find_best_move(board, depth=2, ai_player=AI, evaluate_fn=temporary_heuristic)
        self.assertEqual(move, (2, 3, 1))

    def test_delays_unavoidable_loss(self):
        # Setup a small board where HUMAN has an immediate win at (0, 0, 3) AND
        # another guaranteed win on a later turn regardless, so AI must block (0, 0, 3)
        # to delay the unavoidable loss.
        board = fill_non_winning_pattern(
            create_board(),
            empty_cells=[(0, 0, 3), (1, 0, 2), (1, 0, 3), (2, 0, 3)],
        )
        # Immediate HUMAN threat at (0, 0, 3)
        board[0][0][0] = HUMAN
        board[0][0][1] = HUMAN
        board[0][0][2] = HUMAN
        # Delayed HUMAN fork threat at row 0 of layer 1 & col 3 of layers 1-2
        board[1][0][0] = HUMAN
        board[1][0][1] = HUMAN

        move = find_best_move(board, depth=3, ai_player=AI, evaluate_fn=temporary_heuristic)
        self.assertEqual(move, (0, 0, 3))

    def test_max_and_min_behavior(self):
        # Constrain to 2 win-free legal moves: (0, 1, 3) and (0, 3, 1)
        board = fill_non_winning_pattern(
            create_board(),
            empty_cells=[(0, 1, 3), (0, 3, 1)],
        )

        # Custom evaluator scoring based strictly on which cell was placed
        def custom_eval(b, ai_player):
            if b[0][1][3] == ai_player and b[0][3][1] == EMPTY:
                return 25
            if b[0][3][1] == ai_player and b[0][1][3] == EMPTY:
                return 80
            if b[0][1][3] != EMPTY and b[0][3][1] != EMPTY:
                # Both filled: if ai_player moved to (0,1,3) and opponent to (0,3,1) -> 10
                # if ai_player moved to (0,3,1) and opponent to (0,1,3) -> -50
                return 10 if b[0][1][3] == ai_player else -50
            return 0

        # Depth 1 (MAX chooses between 25 and 80) -> picks (0, 3, 1)
        score_max = minimax(
            board,
            depth=1,
            maximizing_player=True,
            ai_player=AI,
            evaluate_fn=custom_eval,
        )
        self.assertEqual(score_max, 80.0)
        best_d1 = find_best_move(board, depth=1, ai_player=AI, evaluate_fn=custom_eval)
        self.assertEqual(best_d1, (0, 3, 1))

        # Depth 2:
        # AI -> (0,1,3), Opponent -> (0,3,1) => 10
        # AI -> (0,3,1), Opponent -> (0,1,3) => -50
        # MAX picks (0, 1, 3) with score 10
        best_d2 = find_best_move(board, depth=2, ai_player=AI, evaluate_fn=custom_eval)
        self.assertEqual(best_d2, (0, 1, 3))

        # Verify MIN directly chooses the minimum value when maximizing_player=False
        def min_eval(b, ai_player):
            opponent = HUMAN if ai_player == AI else AI
            if b[0][1][3] == opponent:
                return 15
            if b[0][3][1] == opponent:
                return -40
            return 0

        score_min = minimax(
            board,
            depth=1,
            maximizing_player=False,
            ai_player=AI,
            evaluate_fn=min_eval,
        )
        self.assertEqual(score_min, -40.0)

    def test_alpha_beta_matches_plain_minimax_and_prunes(self):
        # Position with 7 empty cells and depth 4 -> manageable for plain minimax,
        # rich enough to trigger significant Alpha-Beta pruning.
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

        plain_stats = SearchStats()
        ab_stats = SearchStats()

        plain_move = find_best_move(
            board,
            depth=4,
            ai_player=AI,
            evaluate_fn=temporary_heuristic,
            use_alpha_beta=False,
            stats=plain_stats,
        )
        ab_move = find_best_move(
            board,
            depth=4,
            ai_player=AI,
            evaluate_fn=temporary_heuristic,
            use_alpha_beta=True,
            stats=ab_stats,
        )

        self.assertEqual(ab_move, plain_move)
        self.assertEqual(plain_stats.pruned_branches, 0)
        self.assertGreater(ab_stats.pruned_branches, 0)
        self.assertGreater(ab_stats.cutoffs, 0)
        self.assertLess(ab_stats.nodes_visited, plain_stats.nodes_visited)

        # Also compare minimax() root score directly
        plain_score = minimax(
            board,
            depth=4,
            maximizing_player=True,
            ai_player=AI,
            evaluate_fn=temporary_heuristic,
            use_alpha_beta=False,
        )
        ab_score = minimax(
            board,
            depth=4,
            maximizing_player=True,
            ai_player=AI,
            evaluate_fn=temporary_heuristic,
            use_alpha_beta=True,
        )
        self.assertEqual(ab_score, plain_score)

        print(
            f"[Pruning Benchmark depth=4] Plain nodes={plain_stats.nodes_visited}, "
            f"Alpha-Beta nodes={ab_stats.nodes_visited}, "
            f"pruned_branches={ab_stats.pruned_branches}, cutoffs={ab_stats.cutoffs}"
        )

    def test_alpha_beta_equality_cutoff_beta_le_alpha(self):
        # Verify beta <= alpha prunes even when beta == alpha (using win-free empty cells)
        empty_cells = [(0, 1, 3), (0, 3, 1), (1, 0, 0), (1, 0, 2)]
        board = fill_non_winning_pattern(create_board(), empty_cells=empty_cells)

        # Constant evaluator returns 5 for every leaf -> beta == alpha at second child
        def constant_eval(b, ai_player):
            return 5

        plain_stats = SearchStats()
        ab_stats = SearchStats()

        plain_score = minimax(
            board,
            depth=2,
            maximizing_player=True,
            ai_player=AI,
            evaluate_fn=constant_eval,
            use_alpha_beta=False,
            stats=plain_stats,
        )
        ab_score = minimax(
            board,
            depth=2,
            maximizing_player=True,
            ai_player=AI,
            evaluate_fn=constant_eval,
            use_alpha_beta=True,
            stats=ab_stats,
        )

        self.assertEqual(ab_score, 5.0)
        self.assertEqual(ab_score, plain_score)
        self.assertGreater(ab_stats.pruned_branches, 0)
        self.assertLess(ab_stats.nodes_visited, plain_stats.nodes_visited)

    def test_different_search_depths(self):
        # Build a 2-ply trap:
        # Only 4 empty cells remain; opponent has 3-in-a-row ready at (2, 2, 3)
        # Use a blind evaluator that always returns 0 for non-terminal states:
        # - depth=1 cannot see the opponent's reply win, so it picks the first empty cell (0, 0, 0)
        # - depth=2 sees the opponent winning at (2, 2, 3) if not blocked, so it blocks (2, 2, 3)
        board = fill_non_winning_pattern(
            create_board(),
            empty_cells=[(0, 0, 0), (1, 1, 1), (2, 2, 3), (3, 3, 3)],
        )
        board[2][2][0] = HUMAN
        board[2][2][1] = HUMAN
        board[2][2][2] = HUMAN

        zero_eval = lambda b, p: 0

        move_d1 = find_best_move(board, depth=1, ai_player=AI, evaluate_fn=zero_eval)
        move_d2 = find_best_move(board, depth=2, ai_player=AI, evaluate_fn=zero_eval)

        self.assertEqual(move_d1, (0, 0, 0))
        self.assertEqual(move_d2, (2, 2, 3))

    def test_both_player_ids(self):
        # Test AI playing as HUMAN (1) against opponent (2)
        board_win = create_board()
        board_win[3][0][0] = HUMAN
        board_win[3][1][1] = HUMAN
        board_win[3][2][2] = HUMAN

        move_as_p1 = find_best_move(
            board_win, depth=1, ai_player=HUMAN, evaluate_fn=temporary_heuristic
        )
        self.assertEqual(move_as_p1, (3, 3, 3))

        # Test AI playing as HUMAN (1) blocking AI (2)
        board_block = create_board()
        board_block[0][0][3] = AI
        board_block[1][0][3] = AI
        board_block[2][0][3] = AI

        block_as_p1 = find_best_move(
            board_block, depth=2, ai_player=HUMAN, evaluate_fn=temporary_heuristic
        )
        self.assertEqual(block_as_p1, (3, 0, 3))

        # Test AI playing as AI (2) blocking HUMAN (1)
        board_block_p2 = create_board()
        board_block_p2[0][0][3] = HUMAN
        board_block_p2[1][0][3] = HUMAN
        board_block_p2[2][0][3] = HUMAN

        block_as_p2 = find_best_move(
            board_block_p2, depth=2, ai_player=AI, evaluate_fn=temporary_heuristic
        )
        self.assertEqual(block_as_p2, (3, 0, 3))

    def test_terminal_states_before_depth_limit(self):
        # Winning board evaluated at depth=0 must return terminal win score, not evaluate_fn
        called = False

        def sentinel_eval(b, ai_player):
            nonlocal called
            called = True
            return 42

        win_board = create_board()
        for col in range(BOARD_SIZE):
            win_board[0][0][col] = AI

        win_score = minimax(
            win_board, depth=0, maximizing_player=True, ai_player=AI, evaluate_fn=sentinel_eval
        )
        self.assertEqual(win_score, float(WIN_SCORE))
        self.assertFalse(called)

        # Losing board at depth=3
        loss_score = minimax(
            win_board, depth=3, maximizing_player=True, ai_player=HUMAN, evaluate_fn=sentinel_eval
        )
        self.assertEqual(loss_score, float(-WIN_SCORE - 3))
        self.assertFalse(called)

        # Draw board at depth=0
        draw_board = create_near_full_draw_board()
        draw_score = minimax(
            draw_board, depth=0, maximizing_player=True, ai_player=AI, evaluate_fn=sentinel_eval
        )
        self.assertEqual(draw_score, 0.0)
        self.assertFalse(called)

    def test_full_and_already_won_boards_return_none(self):
        draw_board = create_near_full_draw_board()
        self.assertIsNone(find_best_move(draw_board, depth=2, ai_player=AI))

        won_board = create_board()
        for idx in range(BOARD_SIZE):
            won_board[idx][0][0] = HUMAN
        self.assertIsNone(find_best_move(won_board, depth=2, ai_player=AI))

    def test_original_board_unchanged_and_move_is_legal(self):
        board = create_board()
        board[0][1][2] = HUMAN
        board[2][2][2] = AI
        snapshot = copy.deepcopy(board)

        move = find_best_move(board, depth=2, ai_player=AI, evaluate_fn=temporary_heuristic)

        self.assertEqual(board, snapshot)
        self.assertIsNotNone(move)
        self.assertIn(move, get_valid_moves(board))

        next_board = make_move(board, move, AI)
        self.assertEqual(next_board[move[0]][move[1]][move[2]], AI)
        self.assertEqual(board, snapshot)

    def test_invalid_inputs(self):
        valid_board = create_board()

        # Invalid boards
        with self.assertRaises(ValueError):
            find_best_move(None, depth=1, ai_player=AI)
        with self.assertRaises(ValueError):
            find_best_move([[]], depth=1, ai_player=AI)

        bad_cell_board = create_board()
        bad_cell_board[0][0][0] = 99
        with self.assertRaises(ValueError):
            find_best_move(bad_cell_board, depth=1, ai_player=AI)

        bool_cell_board = create_board()
        bool_cell_board[0][0][0] = True
        with self.assertRaises(ValueError):
            find_best_move(bool_cell_board, depth=1, ai_player=AI)

        # Invalid depths
        for bad_depth in (0, -1, 1.5, True, "2"):
            with self.assertRaises(ValueError):
                find_best_move(valid_board, depth=bad_depth, ai_player=AI)

        for bad_minimax_depth in (-1, 1.5, False, None):
            with self.assertRaises(ValueError):
                minimax(valid_board, depth=bad_minimax_depth, ai_player=AI)

        # Invalid ai_player
        for bad_player in (0, 3, -1, True, None):
            with self.assertRaises(ValueError):
                find_best_move(valid_board, depth=1, ai_player=bad_player)

        # Invalid evaluate_fn
        for bad_eval in (None, 123, "heuristic"):
            with self.assertRaises(ValueError):
                find_best_move(valid_board, depth=1, ai_player=AI, evaluate_fn=bad_eval)

        # evaluate_fn returning invalid value
        with self.assertRaises(ValueError):
            minimax(valid_board, depth=0, ai_player=AI, evaluate_fn=lambda b, p: None)
        with self.assertRaises(ValueError):
            minimax(valid_board, depth=0, ai_player=AI, evaluate_fn=lambda b, p: float("nan"))
        with self.assertRaises(ValueError):
            minimax(valid_board, depth=0, ai_player=AI, evaluate_fn=lambda b, p: True)

        # Invalid alpha/beta/maximizing_player in minimax
        with self.assertRaises(ValueError):
            minimax(valid_board, depth=0, alpha=float("nan"))
        with self.assertRaises(ValueError):
            minimax(valid_board, depth=0, beta=None)
        with self.assertRaises(ValueError):
            minimax(valid_board, depth=0, maximizing_player="yes")

    def test_passes_player_to_move_when_supported(self):
        seen_turns = []

        def turn_aware_eval(board, ai_player, player_to_move=None):
            seen_turns.append(player_to_move)
            return 0.0

        board = create_board()
        # Equal piece counts (1 AI, 1 HUMAN), yet AI is about to move (AI started first).
        board[0][0][0] = AI
        board[3][3][3] = HUMAN

        # depth=1 -> AI plays, so at leaf it is HUMAN's turn
        minimax(board, depth=1, maximizing_player=True, ai_player=AI, evaluate_fn=turn_aware_eval)
        self.assertTrue(all(turn == HUMAN for turn in seen_turns))

        seen_turns.clear()
        # depth=2 -> AI plays then HUMAN plays, so at leaf it is AI's turn (even though counts are equal)
        minimax(board, depth=2, maximizing_player=True, ai_player=AI, evaluate_fn=turn_aware_eval)
        self.assertTrue(all(turn == AI for turn in seen_turns))


if __name__ == "__main__":
    unittest.main(verbosity=2)
