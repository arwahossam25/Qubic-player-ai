"""Tkinter interface for the 4x4x4 Qubic player."""

import time
import tkinter as tk
from tkinter import messagebox

from src.ai.heuristic import evaluate_heuristic_1, evaluate_heuristic_2
from src.ai.minimax import find_best_move
from src.ai.optimizer import iterative_deepening_search
from src.game.board import AI, HUMAN, create_board, make_move
from src.game.rules import check_winner, get_winning_line, is_draw

# -------------------- SETTINGS --------------------
WINDOW_TITLE = "Qubic - 4x4x4"
BACKGROUND = "#30243A"
PANEL = "#493752"
BUTTON_COLOR = "#F0E8F3"
HUMAN_COLOR = "#8962AC"
AI_COLOR = "#C96B50"
TEXT_COLOR = "#FFF8FF"
WIN_COLOR = "#42A66C"

DIFFICULTIES = {"Easy": 1, "Medium": 2, "Hard": 3}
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
        self.start_time = None
        self.elapsed_time = 0

        self.difficulty = tk.StringVar(value="Medium")
        self.search_mode = tk.StringVar(value=DEFAULT_SEARCH_MODE)
        self.buttons = []
        self.winning_cells = set()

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

        self._label(control_frame, "Choose the search method and\ncompare H1 with H2 separately.", ("Arial", 9), BACKGROUND, justify="center").pack(pady=8)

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
        self._label(self.board_frame, "X = Human     O = AI", ("Arial", 10, "bold"), BACKGROUND).pack(pady=3)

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

        self.current_player = AI
        self.ai_thinking = True
        self.update_information()
        # Refresh the screen before AI starts searching.
        self.root.update_idletasks()
        self.ai_after_id = self.root.after(600, self.ai_move)

    # -------------------- AI MOVE --------------------
    def choose_ai_move(self, depth):

        mode = self.search_mode.get()

        # Optimized Alpha-Beta + H2
        if mode == "Optimized Alpha-Beta + H2":
            return iterative_deepening_search(
                board=self.board,
                max_depth=depth,
                ai_player=AI,
                evaluate_fn=evaluate_heuristic_2,
                time_limit=1.0,
            )

        # Required algorithm configurations
        search_modes = {
            "Minimax (plain)": (None, False),
            "Minimax + Alpha-Beta (plain)": (None, True),
            "Minimax + Alpha-Beta + H1": (evaluate_heuristic_1, True),
            "Minimax + Alpha-Beta + H2": (evaluate_heuristic_2, True),
        }

        evaluate_fn, use_alpha_beta = search_modes[mode]

        search_options = {"use_alpha_beta": use_alpha_beta}
        if evaluate_fn is not None:
            search_options["evaluate_fn"] = evaluate_fn

        return find_best_move(self.board, depth=depth, ai_player=AI, **search_options)

    def ai_move(self):

        if self.game_over:
            self.ai_thinking = False
            return

        self.ai_after_id = None
        depth = DIFFICULTIES[self.difficulty.get()]
        move = self.choose_ai_move(depth)
        self.ai_thinking = False

        if move is None:
            self.check_game_end()
            return

        self.board = make_move(self.board, move, AI)
        self.ai_moves += 1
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
                    # Highlight winning cells.
                    color = WIN_COLOR if (layer, row, col) in self.winning_cells else BUTTON_COLOR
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

        if self.ai_after_id is not None:
            self.root.after_cancel(self.ai_after_id)
            self.ai_after_id = None

        self.board = create_board()
        self.current_player = HUMAN
        self.human_moves = 0
        self.ai_moves = 0
        self.game_over = False
        self.ai_thinking = False
        self.start_time = None
        self.elapsed_time = 0
        self.winning_cells = set()
        # Reset move history
        self.history_text.config(state="normal")
        self.history_text.delete("1.0", tk.END)
        self.history_text.config(state="disabled")

        self.update_board()
        self.timer_label.config(text="Time: 00:00")
        self.turn_label.config(text="Your Turn (Human)")


# -------------------- RUN GAME --------------------

def main():

    root = tk.Tk()
    QubicGame(root)
    root.mainloop()


if __name__ == "__main__":
    main()
