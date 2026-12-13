"""Tkinter interface for the 4x4x4 Qubic player."""

import threading
import time
import tkinter as tk
from tkinter import messagebox

from src.ai.heuristic import evaluate_heuristic_1, evaluate_heuristic_2, explain_board
from src.ai.minimax import SearchStats, find_best_move
from src.ai.optimizer import OptimizationStats, iterative_deepening_search
from src.game.board import AI, HUMAN, create_board, make_move
from src.game.rules import check_winner, get_winning_line, is_draw

# -------------------- SETTINGS --------------------
WINDOW_TITLE = "Qubic - 4x4x4"
BACKGROUND = "#30243A"
PANEL = "#493752"
BUTTON_COLOR = "#F0E8F3"
LAST_AI_BG = "#FFE6CC"
HUMAN_COLOR = "#8962AC"
AI_COLOR = "#C96B50"
TEXT_COLOR = "#FFF8FF"
MUTED_TEXT = "#D8C8E0"
WIN_COLOR = "#42A66C"

DIFFICULTIES = {"Easy": 1, "Medium": 2, "Hard": 3}
FIRST_PLAYERS = ("Human (X)", "AI (O)")
SEARCH_MODES = (
    "Minimax (plain)",
    "Minimax + Alpha-Beta (plain)",
    "Minimax + Alpha-Beta + H1",
    "Minimax + Alpha-Beta + H2",
    "Optimized Alpha-Beta + H2",
)
DEFAULT_SEARCH_MODE = "Optimized Alpha-Beta + H2"
# -------------------- GAME GUI --------------------

class QubicGame:

    def __init__(self, root):

        self.root = root
        self.root.title(WINDOW_TITLE)
        # Open window maximized.
        self.root.state("zoomed")
        self.root.configure(bg=BACKGROUND)
        # Adjust cell size based on screen height.
        screen_height = self.root.winfo_screenheight()
        self.cell_font = max(8, min(15, screen_height // 75))
        self.cell_width = max(2, min(4, screen_height // 250))

        self.board = create_board()
        self.current_player = HUMAN
        self.human_moves = 0
        self.ai_moves = 0
        self.game_over = False
        self.ai_thinking = False
        self.ai_after_id = None
        self.search_generation = 0
        self.start_time = None
        self.elapsed_time = 0

        self.difficulty = tk.StringVar(value="Medium")
        self.search_mode = tk.StringVar(value=DEFAULT_SEARCH_MODE)
        self.first_player = tk.StringVar(value="Human (X)")
        self.buttons = []
        self.winning_cells = set()
        self.last_ai_move = None

        self.create_interface()
        self.update_timer()

    # -------------------- INTERFACE --------------------
    def _label(self, parent, text, font, bg, fg=TEXT_COLOR, **kwargs):
        return tk.Label(parent, text=text, font=font, bg=bg, fg=fg, **kwargs)

    def _make_button(self, parent, text, command, **kwargs):
        return tk.Button(parent, text=text, command=command, **kwargs)

    def create_interface(self):
        # Main title.
        self._label(self.root, "QUBIC 4 x 4 x 4", ("Arial", 23, "bold"), BACKGROUND).pack(pady=5)

        # ---------------- GAME INFORMATION ----------------
        info_frame = tk.Frame(self.root, bg=PANEL)
        info_frame.pack(fill="x", padx=15, pady=5)

        self.turn_label = self._label(info_frame, "Your Turn (Human)", ("Arial", 13, "bold"), PANEL)
        self.turn_label.pack(side="left", padx=15, pady=8)

        self.human_label = self._label(info_frame, "Human Moves: 0", ("Arial", 11), PANEL)
        self.human_label.pack(side="left", padx=15)

        self.ai_label = self._label(info_frame, "AI Moves: 0", ("Arial", 11), PANEL)
        self.ai_label.pack(side="left", padx=15)

        self.timer_label = self._label(info_frame, "Time: 00:00", ("Arial", 11, "bold"), PANEL)
        self.timer_label.pack(side="left", padx=15)

        # ---------------- MAIN AREA ----------------
        main_frame = tk.Frame(self.root, bg=BACKGROUND)
        main_frame.pack(fill="both", expand=True, padx=15, pady=5)
        for column, weight in enumerate((1, 2, 1)):
            main_frame.grid_columnconfigure(column, weight=weight)

        # ---------------- CONTROLS ----------------
        control_frame = tk.Frame(main_frame, bg=BACKGROUND)
        control_frame.grid(row=0, column=0, sticky="n", padx=10, pady=15)

        self._label(control_frame, "AI Search Method", ("Arial", 12, "bold"), BACKGROUND).pack(pady=5)

        self.search_menu = tk.OptionMenu(control_frame, self.search_mode, *SEARCH_MODES)
        self.search_menu.config(font=("Arial", 9), width=30)
        self.search_menu.pack(pady=4)

        self._label(control_frame, "Search Depth", ("Arial", 12, "bold"), BACKGROUND).pack(pady=(10, 5))

        options_frame = tk.Frame(control_frame, bg=BACKGROUND)
        options_frame.pack(pady=5)

        self.difficulty_menu = tk.OptionMenu(options_frame, self.difficulty, *DIFFICULTIES.keys())
        self.difficulty_menu.config(font=("Arial", 10), width=9)
        self.difficulty_menu.pack(side="left", padx=4)

        self.new_game_button = self._make_button(options_frame, "New Game", self.new_game, font=("Arial", 10, "bold"), bg=HUMAN_COLOR, fg="white", activebackground=PANEL, activeforeground="white")
        self.new_game_button.pack(side="left", padx=4)

        self._label(control_frame, "First Player", ("Arial", 12, "bold"), BACKGROUND).pack(pady=(10, 4))
        self.first_player_menu = tk.OptionMenu(
            control_frame,
            self.first_player,
            *FIRST_PLAYERS,
            command=self._on_first_player_selected,
        )
        self.first_player_menu.config(font=("Arial", 10), width=14)
        self.first_player_menu.pack(pady=4)

        self._label(control_frame, "Choose the search method and\ncompare H1 with H2 separately.", ("Arial", 9), BACKGROUND, justify="center").pack(pady=6)

        # ---------------- AI DECISION & STATS ----------------
        stats_frame = tk.Frame(control_frame, bg=PANEL, padx=10, pady=8)
        stats_frame.pack(fill="x", pady=(8, 0))

        self._label(stats_frame, "AI DECISION & STATS", ("Arial", 11, "bold"), PANEL).pack(pady=(0, 6))

        self.ai_move_label = self._label(stats_frame, "Last Move: -", ("Arial", 9, "bold"), PANEL, anchor="w", justify="left")
        self.ai_move_label.pack(fill="x", pady=1)

        self.ai_reason_label = self._label(stats_frame, "Reason: Waiting for AI move.", ("Arial", 9), PANEL, fg=MUTED_TEXT, anchor="w", justify="left", wraplength=240)
        self.ai_reason_label.pack(fill="x", pady=(1, 5))

        self.ai_stats_label = self._label(
            stats_frame,
            "Search Time: -\nNodes Visited: -\nPruned Branches: -\nPosition Score: -",
            ("Arial", 9),
            PANEL,
            anchor="w",
            justify="left",
        )
        self.ai_stats_label.pack(fill="x")

        # ---------------- GAME BOARD ----------------
        self.board_frame = tk.Frame(main_frame, bg=BACKGROUND)
        self.board_frame.grid(row=0, column=1, sticky="n", pady=2)

        for layer in range(4):

            layer_frame = tk.Frame(self.board_frame, bg=PANEL, padx=5, pady=2)
            layer_frame.pack(pady=2)

            self._label(layer_frame, f"LAYER {layer + 1}", ("Arial", 11, "bold"), PANEL).pack(pady=(0, 2))

            grid_frame = tk.Frame(layer_frame, bg=PANEL)
            grid_frame.pack()
            layer_buttons = []

            for row in range(4):
                row_buttons = []
                for col in range(4):

                    button = self._make_button(
                        grid_frame,
                        " ",
                        lambda l=layer, r=row, c=col: self.human_move(l, r, c),
                        font=("Arial", self.cell_font, "bold"),
                        width=self.cell_width,
                        height=1,
                        bg=BUTTON_COLOR,
                        fg=BACKGROUND,
                        activebackground="#D5C5DF",
                        disabledforeground=BACKGROUND,
                    )
                    button.grid(row=row, column=col, padx=1, pady=1)
                    row_buttons.append(button)

                layer_buttons.append(row_buttons)

            self.buttons.append(layer_buttons)

        # Legend
        self._label(self.board_frame, "X = Human     O = AI     Orange Cell = Last AI Move", ("Arial", 10, "bold"), BACKGROUND).pack(pady=3)

        # ---------------- MOVE HISTORY ----------------

        history_frame = tk.Frame(main_frame, bg=PANEL, padx=8, pady=8)
        history_frame.grid(row=0, column=2, sticky="n", padx=10, pady=15)

        self._label(history_frame, "MOVE HISTORY", ("Arial", 13, "bold"), PANEL).pack(pady=5)

        history_scrollbar = tk.Scrollbar(history_frame)
        history_scrollbar.pack(side="right", fill="y")

        self.history_text = tk.Text(
            history_frame,
            width=30,
            height=25,
            font=("Arial", 10),
            bg=BUTTON_COLOR,
            fg=BACKGROUND,
            wrap="word",
            state="disabled",
            yscrollcommand=history_scrollbar.set,
        )

        self.history_text.pack(side="left", fill="both")
        history_scrollbar.config(command=self.history_text.yview)

    # -------------------- MOVE HISTORY HELPER --------------------
    def add_history(self, player_name, move):

        layer, row, col = move
        move_number = self.human_moves + self.ai_moves

        self.history_text.config(state="normal")
        self.history_text.insert(tk.END, f"{move_number:02d}. {player_name} played\n    Layer {layer + 1}, Row {row + 1}, Column {col + 1}\n\n")
        self.history_text.config(state="disabled")
        self.history_text.see(tk.END)

    def _on_first_player_selected(self, _value):
        if self.human_moves == 0 and self.ai_moves == 0 and not self.ai_thinking and not self.game_over:
            self.new_game()

    def _schedule_ai_turn(self, delay_ms=350):
        self.current_player = AI
        self.ai_thinking = True
        self.update_information()
        self.root.update_idletasks()
        self.ai_after_id = self.root.after(delay_ms, self.ai_move)

    # -------------------- HUMAN MOVE --------------------
    def human_move(self, layer, row, col):

        if self.game_over or self.ai_thinking or self.current_player != HUMAN:
            return

        if self.board[layer][row][col] != 0:
            return
        # Start timer with the first move.
        if self.start_time is None:
            self.start_time = time.time()

        move = (layer, row, col)
        self.board = make_move(self.board, move, HUMAN)
        self.human_moves += 1
        self.add_history("Human", move)
        self.update_board()

        if self.check_game_end():
            return

        self._schedule_ai_turn(delay_ms=250)

    # -------------------- AI MOVE --------------------
    def choose_ai_move(self, board_snapshot, mode, depth):

        # Optimized Alpha-Beta + H2
        if mode == "Optimized Alpha-Beta + H2":
            stats = OptimizationStats()
            move = iterative_deepening_search(
                board=board_snapshot,
                max_depth=depth,
                ai_player=AI,
                evaluate_fn=evaluate_heuristic_2,
                time_limit=1.0,
                stats=stats,
            )
            return move, stats

        # Required algorithm configurations
        search_modes = {
            "Minimax (plain)": (None, False),
            "Minimax + Alpha-Beta (plain)": (None, True),
            "Minimax + Alpha-Beta + H1": (evaluate_heuristic_1, True),
            "Minimax + Alpha-Beta + H2": (evaluate_heuristic_2, True),
        }

        evaluate_fn, use_alpha_beta = search_modes[mode]
        stats = SearchStats()

        search_options = {"use_alpha_beta": use_alpha_beta, "stats": stats}
        if evaluate_fn is not None:
            search_options["evaluate_fn"] = evaluate_fn

        move = find_best_move(board_snapshot, depth=depth, ai_player=AI, **search_options)
        return move, stats

    def _summarize_ai_decision(self, board_before, board_after):
        if check_winner(board_after) == AI:
            return "Completed 4-in-a-row to win!", explain_board(board_after, AI, player_to_move=HUMAN)

        before_info = explain_board(board_before, AI, player_to_move=AI)
        after_info = explain_board(board_after, AI, player_to_move=HUMAN)

        if before_info.get("opp_win_cells", 0) > after_info.get("opp_win_cells", 0):
            reason = "Blocked opponent's immediate winning threat."
        elif after_info.get("my_win_cells", 0) >= 2:
            reason = "Created an unstoppable double threat (2 winning cells)."
        elif after_info.get("my_win_cells", 0) == 1:
            reason = "Created a direct 3-in-a-row winning threat."
        elif after_info.get("my_forks", 0) > before_info.get("my_forks", 0):
            reason = "Built a fork setup across intersecting lines."
        else:
            reason = "Improved open-line balance and 3D board control."
        return reason, after_info

    def _update_ai_stats_panel(self, move, stats, elapsed, mode, reason, info):
        layer, row, col = move
        self.ai_move_label.config(text=f"Last Move: L{layer + 1}, R{row + 1}, C{col + 1} ({mode})")
        self.ai_reason_label.config(text=f"Reason: {reason}")

        extra_lines = []
        if isinstance(stats, OptimizationStats):
            extra_lines.append(f"Depth Reached: {stats.completed_depth} | TT Hits: {stats.tt_hits:,}")

        total_score = info.get("total", 0)
        line_score = info.get("line_score")
        threats_text = ""
        if line_score is not None:
            threats_text = (
                f"\nLine Score: {line_score:+d} | Forks (AI/H): "
                f"{info.get('my_forks', 0)}/{info.get('opp_forks', 0)}"
            )

        extra_text = ("\n" + "\n".join(extra_lines)) if extra_lines else ""
        self.ai_stats_label.config(
            text=(
                f"Search Time: {elapsed:.3f}s\n"
                f"Nodes Visited: {stats.nodes_visited:,}\n"
                f"Pruned Branches: {stats.pruned_branches:,} (Cutoffs: {stats.cutoffs:,})"
                f"{extra_text}\n"
                f"Position Score (H2): {total_score:+,}"
                f"{threats_text}"
            )
        )

    def ai_move(self):

        if self.game_over:
            self.ai_thinking = False
            return

        self.ai_after_id = None
        if self.start_time is None:
            self.start_time = time.time()

        depth = DIFFICULTIES[self.difficulty.get()]
        mode = self.search_mode.get()
        gen = self.search_generation
        board_snapshot = [[row.copy() for row in layer] for layer in self.board]

        def worker():
            start = time.perf_counter()
            move, stats = self.choose_ai_move(board_snapshot, mode, depth)
            elapsed = time.perf_counter() - start
            try:
                self.root.after(0, self._on_ai_move_ready, gen, move, stats, elapsed, mode)
            except tk.TclError:
                pass

        threading.Thread(target=worker, daemon=True).start()

    def _on_ai_move_ready(self, gen, move, stats, elapsed, mode):

        if gen != self.search_generation or self.game_over:
            return

        self.ai_thinking = False

        if move is None:
            self.check_game_end()
            return

        board_before = self.board
        self.board = make_move(self.board, move, AI)
        self.last_ai_move = move
        self.ai_moves += 1

        reason, info = self._summarize_ai_decision(board_before, self.board)
        self._update_ai_stats_panel(move, stats, elapsed, mode, reason, info)

        self.add_history("AI", move)
        self.update_board()

        if self.check_game_end():
            return

        self.current_player = HUMAN
        self.update_information()

    # -------------------- BOARD UPDATE --------------------
    def update_board(self):

        for layer in range(4):
            for row in range(4):
                for col in range(4):

                    value = self.board[layer][row][col]
                    button = self.buttons[layer][row][col]

                    if value == HUMAN:
                        button.config(text="X", fg=HUMAN_COLOR, disabledforeground=HUMAN_COLOR, state="disabled")

                    elif value == AI:
                        button.config(text="O", fg=AI_COLOR, disabledforeground=AI_COLOR, state="disabled")

                    else:
                        button.config(text=" ", fg=BACKGROUND, state="normal")
                    # Highlight winning cells or last AI move.
                    if (layer, row, col) in self.winning_cells:
                        color = WIN_COLOR
                    elif (layer, row, col) == self.last_ai_move:
                        color = LAST_AI_BG
                    else:
                        color = BUTTON_COLOR
                    button.config(bg=color)

        self.update_information()

    # -------------------- GAME STATUS --------------------
    def update_information(self):

        turn_text = "Your Turn (Human)" if self.current_player == HUMAN else "AI is Thinking..."
        if self.game_over:
            turn_text = "Game Over"

        self.turn_label.config(text=turn_text)
        self.human_label.config(text=f"Human Moves: {self.human_moves}")
        self.ai_label.config(text=f"AI Moves: {self.ai_moves}")

    def check_game_end(self):

        winner = check_winner(self.board)
        if winner is not None:

            self.game_over = True
            self.ai_thinking = False
            winning_line = get_winning_line(self.board)
            if winning_line is not None:
                self.winning_cells = set(winning_line)

            self.update_board()
            message = "Congratulations! You Win!" if winner == HUMAN else "AI Wins! Better luck next time."
            self.turn_label.config(text="Game Over")
            messagebox.showinfo("Game Over", message)
            return True

        if is_draw(self.board):

            self.game_over = True
            self.ai_thinking = False
            self.turn_label.config(text="Game Over")
            messagebox.showinfo("Game Over", "It's a Draw!")
            return True

        return False

    # -------------------- TIMER --------------------
    def update_timer(self):

        if self.start_time is not None and not self.game_over:
            self.elapsed_time = int(time.time() - self.start_time)

        minutes, seconds = divmod(self.elapsed_time, 60)
        self.timer_label.config(text=f"Time: {minutes:02d}:{seconds:02d}")

        self.root.after(1000, self.update_timer)

    # -------------------- NEW GAME --------------------

    def new_game(self):

        self.search_generation += 1
        if self.ai_after_id is not None:
            self.root.after_cancel(self.ai_after_id)
            self.ai_after_id = None

        ai_starts = self.first_player.get() == "AI (O)"
        self.board = create_board()
        self.current_player = AI if ai_starts else HUMAN
        self.human_moves = 0
        self.ai_moves = 0
        self.game_over = False
        self.ai_thinking = False
        self.start_time = None
        self.elapsed_time = 0
        self.winning_cells = set()
        self.last_ai_move = None
        # Reset move history
        self.history_text.config(state="normal")
        self.history_text.delete("1.0", tk.END)
        self.history_text.config(state="disabled")

        self.ai_move_label.config(text="Last Move: -")
        self.ai_reason_label.config(text="Reason: Waiting for AI move.")
        self.ai_stats_label.config(
            text="Search Time: -\nNodes Visited: -\nPruned Branches: -\nPosition Score: -"
        )

        self.update_board()
        self.timer_label.config(text="Time: 00:00")

        if ai_starts:
            self._schedule_ai_turn(delay_ms=250)
        else:
            self.turn_label.config(text="Your Turn (Human)")


# -------------------- RUN GAME --------------------

def main():

    root = tk.Tk()
    QubicGame(root)
    root.mainloop()


if __name__ == "__main__":
    main()
