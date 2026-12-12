# Heuristic Design — Members 4 & 5 (Cubic 4×4×4)

## 1. Integration (for Members 1, 2, 3, 6)

Files: `src/ai/heuristic.py` (code), `src/ai/test_heuristic.py` (tests), `src/ai/heuristic_experiments.py` (report data).

```python
from src.ai.heuristic import evaluate_board, evaluate_heuristic_1, evaluate_heuristic_2, explain_board
from src.ai.minimax import find_best_move
from src.game.board import AI

# Both heuristics already have the signature  fn(board, ai_player)  that minimax expects:
move = find_best_move(board, depth=3, ai_player=AI, evaluate_fn=evaluate_heuristic_2)   # Heuristic 2
move = find_best_move(board, depth=3, ai_player=AI, evaluate_fn=evaluate_heuristic_1)   # Heuristic 1
move = find_best_move(board, depth=3, ai_player=AI, evaluate_fn=evaluate_board)         # default = H2
info = explain_board(board, AI)        # breakdown (lines / threats / forks) for the GUI
```

* `board[layer][row][col]`, values `0` empty, `1` human, `2` AI — the README convention.
* Returns a number from the **AI's** perspective: `> 0` good for AI, `< 0` good for Human, `0` neutral.
* Never modifies the board. Does not import the other modules (it builds its own 76 winning lines);
  a test checks they are identical to `src.game.rules.get_winning_lines()`.
* Terminal positions: `minimax.py` checks `check_winner` / draw before calling the heuristic and uses
  `WIN_SCORE = 1e9` (+ depth bonus). Heuristic scores never exceed ~5·10^5, so they can never outrank a real win.
* Whose turn it is (Heuristic 2 needs it): every evaluator accepts `(board, ai_player)` **and**
  `(board, ai_player, player_to_move)`. If the turn is not passed, H2 infers it from piece counts
  (fewer pieces moves; tie → `FIRST_PLAYER`, default Human) — exact only when moves alternate and Human starts.
  If minimax passes the turn (the `minimax_pass_turn.patch` suggested to Members 2 & 3, backward compatible with 2-argument
  heuristics), no assumption is needed and either side can start.
* `evaluate_board(board, ai_player, player_to_move=None, heuristic=2)` — pass `heuristic=1` **by keyword**.

## 2. State representation (report item)

A state is the 64-cell board plus the side to move. The state space is at most 3^64 board
fillings (far fewer reachable). A 4×4×4 cube has **76 winning lines**: 48 axis-parallel
(16 per axis), 24 plane diagonals (8 per orientation × 3), and 4 space diagonals.
Corners and the 8 centre cells lie on 7 lines; all other cells on 4.

## 3. Heuristic 1 — Line Count

For each of the 76 lines, with `k` = number of pieces of one player and no pieces of the other:

| k | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| weight | 1 | 10 | 100 | win (±1,000,000) |

`H1 = Σ AI open lines − Σ Human open lines`. A line holding both colours is dead and scores 0.
Weights grow ×10 because each extra piece makes a line roughly an order of magnitude more valuable.
Cell importance (centre/corners) emerges automatically: those cells sit on 7 lines instead of 4.

## 4. Heuristic 2 — Line Count + Tactics

`H2 = H1 + Tempo + Fork`

**Tempo (turn-aware threat term).** A *winning cell* is an empty cell that completes a line of three.
Let the side to move be S:

| Situation | Score (AI view) |
|---|---|
| AI to move, AI has a winning cell | +500,000 (`IMMEDIATE_WIN`) |
| AI to move, Human has ≥ 2 distinct winning cells | −400,000 (`UNSTOPPABLE`: AI can block only one) |
| AI to move, Human has exactly 1 | −1,500 (`FORCED_BLOCK`) |
| Human to move: mirror image of the three rows above | |

Counting *distinct* winning cells matters: one cell completing two lines is still a single threat.

**Fork term.** An empty cell lying on ≥ 2 lines that each hold two of one player's pieces (and none of
the opponent's) lets that player create a double threat next move: `±250` per such cell.

## 5. Weight selection

Weights follow a strict hierarchy so that a lower tier can never outvote a higher one:
`dead line (0) < 1-in-line (1) < 2 (10) < 3 (100) < fork (250) < forced block (1,500) < unstoppable (400k) < immediate win (500k) < actual win (1M)`.
They are all named constants at the top of `heuristic.py` for easy tuning.

## 6. Experimental results (`python -m src.ai.heuristic_experiments`, run with the team's engine + minimax)

Full tables are generated into `experiment_results.md`. Summary:

* **Alpha-Beta, once per heuristic** — same chosen move as plain Minimax, with 82.5 % fewer nodes at depth 2 and
  91.1 % (H1) / 93.9 % (H2) fewer at depth 3 (188,501 → 16,839 for H1, → 11,416 for H2), *without* move ordering.
* **H1 vs H2** (Alpha-Beta, colours alternated, 2 random opening plies): depth 2 — H2 16 wins, H1 9, 5 draws
  (30 games); depth 3 — H2 4, H1 3, 1 draw (8 games). H2 is ahead, but the samples are small, so the report should
  say "tends to" rather than "is better".
* **Cost** — ≈ 0.017 ms per evaluation for H2 vs ≈ 0.011 ms for H1 (≈ 1.6× slower).

## 7. Cover-sheet coverage

| Cover-sheet item | Where |
|---|---|
| Representation of states / actions | §2 + README conventions |
| Design of Heuristic Function 1 | §3, `evaluate_heuristic_1` |
| Design of Heuristic Function 2 | §4, `evaluate_heuristic_2` |
| Minimax / Alpha-Beta using each heuristic | `heuristic_experiments.py` (uses `find_best_move(..., use_alpha_beta=False/True)`) + Members 2 & 3's module |
| Discussion & analysis of heuristics and pruning | §6 and `experiment_results.md` |
| Implementation | `heuristic.py` + `test_heuristic.py` (24 tests incl. integration with engine and minimax) |
