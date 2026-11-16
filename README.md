# cubic-player-ai
An Intelligent Cubic Player using Minimax, Alpha-Beta Pruning, and Heuristic Functions.

==> General Rules:

1. Board Representation : 
        board[layer][row][col]
    
    -That means 4 layers, with each layer containing 4 rows, and each row containing 4 columns.

2. Field values: 
        Value	Meaning
            0	Empty
            1	Human Player
            2	AI Player

3. Move Representation:
    - Each move will be a Tuple: (layer, row, col)
    - make_move() will return a new board after applying the move,
  without modifying the original board.

4. Game Engine Functions:
    => create_board()
    => get_valid_moves(board)
    => make_move(board, move, player)
    => check_winner(board)
    => is_draw(board)
    => get_winning_lines()

5. Heuristic Function:
    => evaluate_board(board, ai_player)
    
    'It takes the board as input and returns a number representing an evaluation of the game state from the AI's perspective.'

    - Positive heuristic scores represent favorable states for the AI.
    - Negative heuristic scores represent favorable states for the Human.
    - Zero represents a neutral state.

6. Minimax Function:
    => find_best_move(board, depth, ai_player)

    'It takes the game state as input and returns the best move the AI ​​can make.'
