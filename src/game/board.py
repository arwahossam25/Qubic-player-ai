BOARD_SIZE = 4

EMPTY = 0
HUMAN = 1
AI = 2


def create_board():
    board = []

    for layer in range(BOARD_SIZE):
        current_layer = []

        for row in range(BOARD_SIZE):
            current_row = [EMPTY] * BOARD_SIZE
            current_layer.append(current_row)

        board.append(current_layer)

    return board


def get_valid_moves(board):
    valid_moves = []

    for layer in range(BOARD_SIZE):
        for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):

                if board[layer][row][col] == EMPTY:
                    move = (layer + 1, row + 1, col + 1)
                    valid_moves.append(move)

    return valid_moves


def make_move(board, move, player):
    layer, row, col = move

    if player not in (HUMAN, AI):
        raise ValueError("Player must be HUMAN or AI.")

    if not (
        1 <= layer <= BOARD_SIZE
        and 1 <= row <= BOARD_SIZE
        and 1 <= col <= BOARD_SIZE
    ):
        raise ValueError("Move is outside the board.")

    layer -= 1
    row -= 1
    col -= 1

    if board[layer][row][col] != EMPTY:
        raise ValueError("Cell is already occupied.")

    new_board = []

    for current_layer in board:
        copied_layer = []

        for current_row in current_layer:
            copied_row = current_row.copy()
            copied_layer.append(copied_row)

        new_board.append(copied_layer)

    new_board[layer][row][col] = player

    return new_board