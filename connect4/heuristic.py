"""Heuristic evaluation for Connect Four.

The evaluation returns a score from the point of view of ``player``: positive
means the position is favourable, negative means unfavourable. Terminal wins
are given a large score so deeper search always prefers winning; non-terminal
scores use window counting (a classic Connect Four heuristic).
"""

from __future__ import annotations

from connect4.game import (
    COLS,
    EMPTY,
    ROWS,
    WIN_LENGTH,
    Board,
    opponent,
)

# Terminal scores. The large magnitude dominates all window scores.
WIN_SCORE = 1_000_000
LOSS_SCORE = -1_000_000
DRAW_SCORE = 0

# Non-terminal window weights. Comments explain each design choice.
THREE_WEIGHT = 50  # Three in a row with an empty cell: strong near-threat.
TWO_WEIGHT = 10  # Two in a row with two empty cells: long-term potential.
CENTER_WEIGHT = 6  # Center control: more winning lines pass through center.
BLOCK_WEIGHT = 1.15  # Blocking opponent threats is slightly better than building.


def center_column_score(board: Board, player: int) -> int:
    """Reward center-column control from ``player``'s point of view."""
    center_col = COLS // 2
    count = sum(
        1 for row in range(ROWS) if board.piece_at(row, center_col) == player
    )
    return CENTER_WEIGHT * count


def _build_windows() -> tuple[tuple[tuple[int, int], ...], ...]:
    """Precompute all 69 four-cell windows once (performance optimisation)."""
    windows: list[tuple[tuple[int, int], ...]] = []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for row in range(ROWS):
            for col in range(COLS):
                end_row = row + dr * (WIN_LENGTH - 1)
                end_col = col + dc * (WIN_LENGTH - 1)
                if 0 <= end_row < ROWS and 0 <= end_col < COLS:
                    windows.append(
                        tuple((row + dr * i, col + dc * i) for i in range(WIN_LENGTH))
                    )
    return tuple(windows)


WINDOWS = _build_windows()


def count_windows(board: Board, player: int) -> tuple[int, int]:
    """Count 4-cell windows containing 3 player cells + 1 empty, and 2+2.

    Returns:
        (three_windows, two_windows)
    """
    three = 0
    two = 0
    grid = board.grid
    for window in WINDOWS:
        values = (grid[r][c] for r, c in window)
        mine = 0
        empty = 0
        for value in values:
            if value == player:
                mine += 1
            elif value == EMPTY:
                empty += 1
        if empty == 1 and mine == 3:
            three += 1
        elif empty == 0 and mine == 2:
            two += 1
    return three, two


def evaluate(board: Board, player: int) -> int:
    """Evaluate ``board`` for ``player``.

    The score is integer-valued to keep minimax comparisons deterministic.
    Terminal detection is exact; non-terminal evaluation is an estimate.
    """
    if board.winning_line_around_last(player):
        return WIN_SCORE
    if board.winning_line_around_last(opponent(player)):
        return LOSS_SCORE
    if board.is_draw():
        return DRAW_SCORE

    my_three, my_two = count_windows(board, player)
    opp_three, opp_two = count_windows(board, opponent(player))
    center = center_column_score(board, player)

    my_score = my_three * THREE_WEIGHT + my_two * TWO_WEIGHT + center
    opp_score = (
        opp_three * THREE_WEIGHT + opp_two * TWO_WEIGHT
    ) * BLOCK_WEIGHT
    return int(my_score - opp_score)
