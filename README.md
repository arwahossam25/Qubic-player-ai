# Qubic-player-ai

- Introduction: This project aims to create an intelligent player for Cubic, a variant of Tic-Tac-Toe played on a
4x4x4 three-dimensional grid. The player will make strategic moves using artificial intelligence techniques,
specifically the Minimax algorithm, Alpha-Beta Pruning, and heuristic functions.

------------------------------------------

==>Team Responsibilities :

==> Member 1 (Arwa Hossam ) — Game Engine & GUI

- Design the 4×4×4 game board representation.
- Implement valid move handling.
- Implement winning conditions and draw detection.
- Manage game states.
- Build the graphical user interface.
- Connect the GUI with the game logic.

==> Members 2 & 3 (Mohamed Ali , Mustafa Medhat) — Minimax & Alpha-Beta Pruning

- Implement the recursive Minimax algorithm.
- Handle MAX and MIN player roles.
- Implement Alpha-Beta Pruning.
- Determine search depth.
- Return the best move for the AI.

==> Members 4 & 5 (Mahmoud Abbass , Mahmoud Samy) — Heuristic Design

- Design the Cubic-specific evaluation function.
- Define scoring rules for board patterns.
- Evaluate winning opportunities and threats.
- Determine suitable heuristic weights.

==> Member 6 (Karim Saeed) — Optimization & Integration 

- Improve AI performance.
- Apply Move Ordering and Iterative Deepening.
- Explore Transposition Tables.
- Integrate Game Engine, AI, and GUI modules.

------------------------------------------

==> General Rules:

1. Board Representation : 
        board[layer][row][col]
    
    -That means 4 layers, with each layer containing 4 rows, and each row containing 4 columns.

2. Field values: 
        Value='Meaning'
            0 = 'Empty' , 
            1 = 'Human Player' , 
            2 = 'AI Player'

3. Move Representation:
    - Each move will be a Tuple: (layer, row, col)
    - make_move() will return a new board after applying the move,
  without modifying the original board.

4. Game Engine Functions:
    => create_board() //   
    => get_valid_moves(board) //   
    => make_move(board, move, player) //   
    => check_winner(board) //   
    => is_draw(board) //   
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
