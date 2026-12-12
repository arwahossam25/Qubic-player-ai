## 1. Effect of Alpha-Beta pruning (same position, same heuristic, no move ordering)
| Heuristic | Depth | Minimax nodes | Minimax s | Alpha-Beta nodes | Alpha-Beta s | Nodes saved | Same move |
|---|---|---|---|---|---|---|---|
| H1 | 2 | 3,365 | 0.06 | 588 | 0.01 | 82.5% | True |
| H1 | 3 | 188,501 | 3.50 | 16,839 | 0.31 | 91.1% | True |
| H2 | 2 | 3,365 | 0.07 | 588 | 0.01 | 82.5% | True |
| H2 | 3 | 188,501 | 4.34 | 11,416 | 0.26 | 93.9% | True |

## 2. Heuristic 1 vs Heuristic 2 (Alpha-Beta, colours alternated, 2 random opening plies)
| Depth | Games | H1 wins | H2 wins | Draws |
|---|---|---|---|---|
| 2 | 30 | 9 | 16 | 5 |
| 3 | 8 | 3 | 4 | 1 |

## 3. Cost of one evaluation
| Heuristic | ms / evaluation |
|---|---|
| H1 | 0.0108 |
| H2 | 0.0169 |
