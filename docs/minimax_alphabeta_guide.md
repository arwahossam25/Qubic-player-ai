# Minimax & Alpha-Beta Pruning Guide — Members 2 & 3 (Cubic 4×4×4)

## 1. Overview & Module Integration

Files:
- `src/ai/minimax.py` — Recursive Minimax with optional Alpha-Beta Pruning and `SearchStats`.
- `src/ai/optimizer.py` — Alpha-Beta enhancements (Move Ordering, Bitboards, Transposition Table, Iterative Deepening).
- `tests/test_minimax.py` — Unit tests covering correctness, pruning equivalence, turn passing, and edge cases.
- `tests/compare_algorithms.py` — Fixed-board comparison across Minimax, Alpha-Beta, `H1`, and `H2`.

```python
from src.ai.heuristic import evaluate_heuristic_1, evaluate_heuristic_2
from src.ai.minimax import SearchStats, find_best_move, minimax
from src.game.board import AI

stats = SearchStats()

# Plain Minimax (no pruning)
move_plain = find_best_move(
    board, depth=3, ai_player=AI, evaluate_fn=evaluate_heuristic_2, use_alpha_beta=False, stats=stats
)

# Minimax with Alpha-Beta Pruning
move_ab = find_best_move(
    board, depth=3, ai_player=AI, evaluate_fn=evaluate_heuristic_2, use_alpha_beta=True, stats=stats
)
```

### Key Integration Details
* **Board & Move Conventions:** Uses `board[layer][row][col]` (`0 = EMPTY`, `1 = HUMAN`, `2 = AI`) and `(layer, row, col)` move tuples from `src/game/board.py`.
* **Immutability:** Neither `minimax()` nor `find_best_move()` mutates the input `board`; legal moves create new copies via `make_move()`.
* **Pluggable Heuristics (`evaluate_fn`):** Accepts any callable taking `(board, ai_player)` **or** `(board, ai_player, player_to_move)`. `minimax.py` inspects the signature once at search entry (`_supports_player_to_move`) and passes the exact side to move at each leaf node—so Heuristic 2 works accurately whether `HUMAN` or `AI` moves first.
* **Return Value:** `find_best_move()` returns `(layer, row, col)` or `None` if the board is already terminal (win or draw).

---

## 2. Minimax Algorithm

Minimax models a two-player zero-sum deterministic game under optimal play:
* **MAX (`ai_player`):** Selects the move maximizing the backed-up score.
* **MIN (`opponent`):** Selects the move minimizing the backed-up score.

### Terminal & Depth-Limit Scoring
At each node in `_minimax_recursive`:
1. **Win / Loss (`check_winner(board) is not None`):**
   * AI win: `+(WIN_SCORE + depth)` where `WIN_SCORE = 1_000_000_000`.
   * Opponent win: `-(WIN_SCORE + depth)`.
   * Adding remaining `depth` ensures the AI **prefers faster wins** and **delays unavoidable losses** as long as possible.
2. **Draw (`not valid_moves`):** Returns `0.0`.
3. **Depth Limit (`depth == 0`):** Calls `evaluate_fn` (either `evaluate_heuristic_1` or `evaluate_heuristic_2`) to estimate the non-terminal board state.

---

## 3. Alpha-Beta Pruning

Alpha-Beta Pruning eliminates branches that cannot influence the root Minimax choice while preserving the exact Minimax value:
* **Alpha ($\alpha$):** Best (highest) score guaranteed so far for **MAX** along the path from the root (initialized to $-\infty$).
* **Beta ($\beta$):** Best (lowest) score guaranteed so far for **MIN** along the path from the root (initialized to $+\infty$).

### Cutoff Rule
* At a **MAX** node: update $\alpha = \max(\alpha, \text{eval})$. If $\beta \le \alpha$, prune all remaining sibling moves (beta cutoff).
* At a **MIN** node: update $\beta = \min(\beta, \text{eval})$. If $\beta \le \alpha$, prune all remaining sibling moves (alpha cutoff).

### Search Metrics (`SearchStats`)
Passing `stats=SearchStats()` records:
* `nodes_visited` — Total nodes entered during the search.
* `pruned_branches` — Total unexplored sibling moves skipped due to cutoffs.
* `cutoffs` — Number of $\beta \le \alpha$ cutoff events triggered.

---

## 4. Search Optimizations (`src/ai/optimizer.py`)

To search deeper within interactive response times while keeping the same Minimax + Alpha-Beta framework:
1. **Move Ordering (`order_moves`):** Explores the Transposition Table / PV move first, followed by immediate winning moves, forced blocks, fork setups, open-line improvements, and high-centrality cells (corners and inner centers lying on 7 winning lines vs. 4).
2. **64-Bit Bitboards & Make/Unmake:** Maps the 4×4×4 board into two 64-bit integer masks (`ai_bits`, `opp_bits`), checking wins via bitwise operations on precomputed line masks without copying the board per node.
3. **Transposition Table (`TranspositionTable`):** Caches evaluated states keyed by `(ai_bits, opp_bits, maximizing_player)` with depth, bound flag (`EXACT`, `LOWERBOUND`, `UPPERBOUND`), best move, and ply-normalized terminal scores.
4. **Iterative Deepening (`iterative_deepening_search`):** Searches depth `1, 2, ..., max_depth` with an optional `time_limit`, reusing the previous depth's best move to order the next depth.

---

## 5. Verification & Experimental Results

* **Unit Tests:**
  * `python -m unittest tests.test_minimax -v` (15 tests): validates immediate wins/blocks, faster-win preference, loss delay, MAX/MIN behavior, Alpha-Beta vs. plain Minimax score/move equivalence, $\beta = \alpha$ cutoff, turn-passing (`player_to_move`), terminal priority, and input validation.
  * `python -m unittest tests.test_optimizer -v` (10 tests): validates move ordering, TT storage/eviction, value equivalence with plain Minimax, faster-win preservation, and node reduction.
* **Observed Pruning & Optimization Impact (`midgame` position, see `docs/experiment_results.md`):**
  * **Plain Minimax vs. Alpha-Beta (no move ordering, depth 3):** `188,501` nodes reduced to `16,839` (`91.1%` saved) with H1, and `11,416` (`93.9%` saved) with H2, returning the exact same move.
  * **Base Alpha-Beta vs. Optimized Alpha-Beta (depth 3):** Nodes drop further from `16,839` to `3,589` (`0.193s`) with H1, and from `11,416` to `4,075` (`0.377s`) with H2. At depth 4, Optimized Alpha-Beta visits `12,795` nodes (`0.900s`) with H1 and Iterative Deepening visits `17,853` nodes (`1.383s`) with H2.
