"""Fair comparison between the four required Qubic search configurations."""

import time

from src.ai.heuristic import evaluate_heuristic_1, evaluate_heuristic_2
from src.ai.minimax import SearchStats, find_best_move, minimax
from src.game.board import AI, HUMAN, create_board, make_move
from src.game.rules import check_winner

# -------------------- EXPERIMENT SETTINGS --------------------

SEARCH_DEPTH = 3
RUNS = 3

# The same fixed board is used for all four experiments.
# Four Human moves and three AI moves, so AI is next to play.
TEST_MOVES = [
    (HUMAN, (1, 1, 1)),
    (AI, (2, 2, 2)),
    (HUMAN, (1, 2, 1)),
    (AI, (0, 0, 0)),
    (HUMAN, (2, 1, 1)),
    (AI, (3, 3, 3)),
    (HUMAN, (0, 2, 2)),
]


# -------------------- ALGORITHM CONFIGURATIONS --------------------

ALGORITHMS = [
    {
        "name": "Minimax",
        "evaluate_fn": None,
        "use_alpha_beta": False,
    },
    {
        "name": "Minimax + Alpha-Beta",
        "evaluate_fn": None,
        "use_alpha_beta": True,
    },
    {
        "name": "Alpha-Beta + H1",
        "evaluate_fn": evaluate_heuristic_1,
        "use_alpha_beta": True,
    },
    {
        "name": "Alpha-Beta + H2",
        "evaluate_fn": evaluate_heuristic_2,
        "use_alpha_beta": True,
    },
]


# -------------------- CREATE TEST BOARD --------------------

def create_test_board():
    board = create_board()

    for player, move in TEST_MOVES:
        board = make_move(board, move, player)

    if check_winner(board) is not None:
        raise ValueError("The test board is already in a winning state.")

    return board


# -------------------- GET EXACT EVALUATION SCORE --------------------

def get_best_move_score(board, best_move, evaluate_fn):
    """Calculate the exact score of the selected move without pruning."""

    if best_move is None:
        return 0.0

    next_board = make_move(board, best_move, AI)

    return minimax(
        board=next_board,
        depth=SEARCH_DEPTH - 1,
        maximizing_player=False,
        ai_player=AI,
        evaluate_fn=evaluate_fn if evaluate_fn is not None else (
            lambda current_board, player: 0.0
        ),
        use_alpha_beta=False,
    )


# -------------------- RUN ONE EXPERIMENT --------------------

def run_experiment(board, algorithm):
    evaluate_fn = algorithm["evaluate_fn"]
    use_alpha_beta = algorithm["use_alpha_beta"]

    times = []
    final_move = None
    final_stats = None

    for _ in range(RUNS):
        stats = SearchStats()

        start_time = time.perf_counter()

        move = find_best_move(
            board=board,
            depth=SEARCH_DEPTH,
            ai_player=AI,
            use_alpha_beta=use_alpha_beta,
            stats=stats,
            **(
                {"evaluate_fn": evaluate_fn}
                if evaluate_fn is not None
                else {}
            ),
        )

        elapsed_time = time.perf_counter() - start_time

        times.append(elapsed_time)
        final_move = move
        final_stats = stats

    average_time = sum(times) / len(times)

    evaluation_score = get_best_move_score(
        board,
        final_move,
        evaluate_fn,
    )

    return {
        "name": algorithm["name"],
        "time": average_time,
        "nodes_visited": final_stats.nodes_visited,
        "nodes_pruned": final_stats.pruned_branches,
        "best_move": final_move,
        "evaluation_score": evaluation_score,
    }


# -------------------- PRINT RESULTS --------------------

def print_results(results):
    print("\n" + "=" * 105)
    print("             QUBIC 4x4x4 - ALGORITHM COMPARISON")
    print("=" * 105)

    print(f"Search Depth : {SEARCH_DEPTH}")
    print(f"Number of Runs : {RUNS}")
    print("Board : Same fixed board for all experiments")
    print("Move Ordering : Same original board move order")
    print("-" * 105)

    header = (
        f"{'Algorithm':<25}"
        f"{'Time (sec)':<15}"
        f"{'Nodes Visited':<17}"
        f"{'Nodes Pruned':<15}"
        f"{'Best Move':<20}"
        f"{'Evaluation Score':<15}"
    )

    print(header)
    print("-" * 105)

    for result in results:
        print(
            f"{result['name']:<25}"
            f"{result['time']:<15.6f}"
            f"{result['nodes_visited']:<17}"
            f"{result['nodes_pruned']:<15}"
            f"{str(result['best_move']):<20}"
            f"{result['evaluation_score']:<15.2f}"
        )

    print("=" * 105)


# -------------------- MAIN --------------------

def main():
    board = create_test_board()

    print("Running experiments...")
    print("Please wait.\n")

    results = []

    for algorithm in ALGORITHMS:
        print(f"Running: {algorithm['name']} ...")

        result = run_experiment(board, algorithm)
        results.append(result)

    print_results(results)


if __name__ == "__main__":
    main()