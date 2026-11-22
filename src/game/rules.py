from board import BOARD_SIZE, EMPTY

WINNING_LENGTH = 4

# 0=constant, 1= changing by 1 front to back , -1= changing by 1 back to front 
DIRECTIONS = [
        #fundamental directions inside each layer (horizontal and vertical and between the layers )
        (0, 0, 1),
        (0, 1, 0),
        (1, 0, 0),

        #diagonal directions inside each layer (face diagonals)
        (0, 1, 1),
        (0, 1, -1),
        (1, 0, 1),
        (1, 0, -1),
        (1, 1, 0),
        (1, -1, 0),

        #diagonal directions across layers (space diagonals)
        (1, 1, 1),
        (1, 1, -1),
        (1, -1, 1),
        (1, -1, -1)
    ]

def generate_winning_lines():
    winning_lines = [] # 76 possible winning lines 

    for layer in range(BOARD_SIZE):
        for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):

                for dl, dr, dc in DIRECTIONS:

                    line = []

                    for step in range(WINNING_LENGTH):
                        new_layer = layer + step * dl
                        new_row = row + step * dr
                        new_col = col + step * dc

                        if not (
                            0 <= new_layer < BOARD_SIZE
                            and 0 <= new_row < BOARD_SIZE
                            and 0 <= new_col < BOARD_SIZE
                        ):
                            break

                        line.append(
                               (new_layer, new_row, new_col)
                        )
                            

                    if len(line) == WINNING_LENGTH:
                        winning_lines.append(tuple(line))

    return tuple(winning_lines)


WINNING_LINES = generate_winning_lines()

def get_winning_lines():
    return WINNING_LINES

def get_winning_line(board):

    for line in WINNING_LINES:

        first_layer, first_row, first_col = line[0]
        player = board[first_layer][first_row][first_col]

        if player == EMPTY:
            continue

        for layer, row, col in line[1:]:

            if board[layer][row][col] != player:
                break

        else:
            return line

    return None

def check_winner(board):
    winning_line = get_winning_line(board)

    if winning_line is None:
        return None
    
    layer, row, col = winning_line[0]

    return board[layer][row][col]

def is_draw(board):
    if check_winner(board) is not None:
        return False

    for layer in range(BOARD_SIZE):
        for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):
                
                if board[layer][row][col] == EMPTY:
                    return False

    return True