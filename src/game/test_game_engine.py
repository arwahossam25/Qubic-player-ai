from src.game.board import (
    AI,
    BOARD_SIZE,
    EMPTY,
    HUMAN,
    create_board,
    get_valid_moves,
    make_move,
)
from src.game.rules import (
    DIRECTIONS,  # noqa: F401
    WINNING_LENGTH,
    WINNING_LINES,
    check_winner,
    get_winning_line,
    get_winning_lines,
    is_draw,
)


def test_create_board():

    board = create_board()

    assert len(board) == 4
    assert len(board[0]) == 4
    assert len(board[0][0]) == 4

    for layer in board:
        for row in layer:
            for cell in row:
                assert cell == EMPTY

    print("test_create_board passed")


def test_get_valid_moves():

    board = create_board()

    moves = get_valid_moves(board)

    assert len(moves) == 64

    assert (0, 0, 0) in moves
    assert (3, 3, 3) in moves

    assert all(
        0 <= layer < BOARD_SIZE
        and 0 <= row < BOARD_SIZE
        and 0 <= col < BOARD_SIZE
        for layer, row, col in moves
    )

    print("test_get_valid_moves passed")


def test_make_move():

    board = create_board()

    new_board = make_move(
        board,
        (1, 2, 3),
        HUMAN
    )

    assert new_board[1][2][3] == HUMAN

    assert board[1][2][3] == EMPTY

    print("test_make_move passed")


def test_invalid_player():

    board = create_board()

    try:
        make_move(board, (0, 0, 0), 5)

    except ValueError:
        pass

    else:
        assert False, "Invalid player should raise ValueError"

    print("test_invalid_player passed")


def test_invalid_coordinates():

    board = create_board()

    invalid_moves = [
        (-1, 0, 0),
        (4, 0, 0),
        (0, -1, 0),
        (0, 4, 0),
        (0, 0, -1),
        (0, 0, 4),
    ]

    for move in invalid_moves:

        try:
            make_move(board, move, HUMAN)

        except ValueError:
            pass

        else:
            assert False, f"Invalid move accepted: {move}"

    print("test_invalid_coordinates passed")


def test_occupied_cell():

    board = create_board()

    board[0][0][0] = HUMAN

    try:
        make_move(board, (0, 0, 0), AI)

    except ValueError:
        pass

    else:
        assert False, "Occupied cell should raise ValueError"

    print("test_occupied_cell passed")


def test_winning_lines():

    winning_lines = get_winning_lines()

    assert len(winning_lines) == 76

    assert len(set(winning_lines)) == 76

    assert WINNING_LINES is winning_lines

    print("test_winning_lines passed")


def test_horizontal_win():

    board = create_board()

    for col in range(WINNING_LENGTH):
        board[0][0][col] = HUMAN

    assert check_winner(board) == HUMAN

    print("test_horizontal_win passed")


def test_vertical_win():

    board = create_board()

    for row in range(WINNING_LENGTH):
        board[0][row][0] = AI

    assert check_winner(board) == AI

    print("test_vertical_win passed")


def test_layer_win():

    board = create_board()

    for layer in range(WINNING_LENGTH):
        board[layer][0][0] = HUMAN

    assert check_winner(board) == HUMAN

    print("test_layer_win passed")


def test_diagonal_win():

    board = create_board()

    for index in range(WINNING_LENGTH):
        board[index][index][index] = AI

    assert check_winner(board) == AI

    print("test_diagonal_win passed")


def test_face_diagonal_win():

    board = create_board()

    for index in range(WINNING_LENGTH):
        board[0][index][index] = HUMAN

    assert check_winner(board) == HUMAN

    print("test_face_diagonal_win passed")


def test_get_winning_line():

    board = create_board()

    for index in range(WINNING_LENGTH):
        board[index][index][index] = AI

    winning_line = get_winning_line(board)

    assert winning_line is not None
    assert len(winning_line) == 4

    for layer, row, col in winning_line:
        assert board[layer][row][col] == AI

    print("test_get_winning_line passed")


def test_no_winner():

    board = create_board()

    board[0][0][0] = HUMAN
    board[1][1][1] = AI

    assert check_winner(board) is None

    print("test_no_winner passed")


def test_is_draw():

    draw_board = [
        [[1, 1, 2, 1],
         [1, 2, 2, 2],
         [2, 1, 1, 2],
         [1, 2, 2, 1]],

        [[1, 2, 1, 1],
         [1, 2, 2, 1],
         [1, 2, 1, 1],
         [2, 1, 2, 2]],

        [[1, 2, 1, 1],
         [1, 1, 2, 2],
         [1, 2, 2, 1],
         [2, 1, 2, 2]],

        [[2, 2, 1, 2],
         [2, 1, 1, 2],
         [1, 2, 2, 1],
         [2, 2, 1, 2]]
    ]

    assert is_draw(draw_board)

    print("test_is_draw passed")


def test_not_draw():

    board = create_board()

    assert not is_draw(board)

    print("test_not_draw passed")


def run_all_tests():

    tests = [
        test_create_board,
        test_get_valid_moves,
        test_make_move,
        test_invalid_player,
        test_invalid_coordinates,
        test_occupied_cell,
        test_winning_lines,
        test_horizontal_win,
        test_vertical_win,
        test_layer_win,
        test_diagonal_win,
        test_face_diagonal_win,
        test_get_winning_line,
        test_no_winner,
        test_is_draw,
        test_not_draw,
    ]

    for test in tests:
        test()

    print("\nAll tests passed successfully!")


if __name__ == "__main__":
    run_all_tests()