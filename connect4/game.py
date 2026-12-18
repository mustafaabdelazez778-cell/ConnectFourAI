"""Connect Four board representation and rules.

The board is a 6-row x 7-column grid. Rows are indexed from top (0) to bottom
(5), and columns from left (0) to right (6). Red is represented by 1 and
yellow by -1; 0 means an empty cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

EMPTY = 0
RED = 1
YELLOW = -1
PLAYERS = (RED, YELLOW)
ROWS = 6
COLS = 7
WIN_LENGTH = 4


@dataclass(frozen=True, slots=True)
class WinLine:
    """Coordinates of the four cells forming a win."""

    cells: tuple[tuple[int, int], ...]


class Board:
    """Immutable-style Connect Four board with mutable internal state."""

    __slots__ = ("grid", "moves", "last_move")

    def __init__(self, grid: list[list[int]] | None = None) -> None:
        """Create an empty board or copy an existing grid."""
        if grid is None:
            self.grid = [[EMPTY for _ in range(COLS)] for _ in range(ROWS)]
        else:
            if len(grid) != ROWS or any(len(row) != COLS for row in grid):
                raise ValueError(f"Board grid must be {ROWS}x{COLS}.")
            self.grid = [row[:] for row in grid]
        self.moves: list[int] = []
        self.last_move: tuple[int, int] | None = None

    def copy(self) -> Board:
        """Return a deep copy of the board and its move history."""
        clone = Board(self.grid)
        clone.moves = self.moves[:]
        clone.last_move = self.last_move
        return clone

    def is_valid_move(self, col: int) -> bool:
        """Return True if a piece can legally be dropped in ``col``."""
        return 0 <= col < COLS and self.grid[0][col] == EMPTY

    def legal_moves(self) -> list[int]:
        """Return legal columns in ascending order."""
        return [col for col in range(COLS) if self.is_valid_move(col)]

    def drop_piece(self, col: int, player: int) -> tuple[int, int]:
        """Drop ``player`` in ``col`` and return the landing (row, col).

        Raises:
            ValueError: If the column is full or the player is invalid.
        """
        if player not in PLAYERS:
            raise ValueError(f"Invalid player {player}; use RED=1 or YELLOW=-1.")
        if not self.is_valid_move(col):
            raise ValueError(f"Column {col} is invalid or full.")
        row = self._next_open_row(col)
        self.grid[row][col] = player
        self.moves.append(col)
        self.last_move = (row, col)
        return row, col

    def undo_move(self, col: int) -> None:
        """Remove the last piece from column ``col`` (used by the search)."""
        if not self.moves or self.moves[-1] != col:
            raise ValueError("Cannot undo a move that was not last played.")
        row = self._next_open_row_after_undo(col)
        self.grid[row][col] = EMPTY
        self.moves.pop()
        self.last_move = self._last_position() if self.moves else None

    def _last_position(self) -> tuple[int, int]:
        """Recompute the last landed cell from the move history."""
        col = self.moves[-1]
        for row in range(ROWS):
            if self.grid[row][col] != EMPTY:
                return row, col
        raise ValueError("Move history is inconsistent.")

    def _next_open_row(self, col: int) -> int:
        """Find the lowest empty row in a column."""
        for row in range(ROWS - 1, -1, -1):
            if self.grid[row][col] == EMPTY:
                return row
        raise ValueError(f"Column {col} is full.")

    def _next_open_row_after_undo(self, col: int) -> int:
        """Find the row cleared by undoing the column's last piece."""
        for row in range(ROWS):
            if self.grid[row][col] != EMPTY:
                return row
        raise ValueError(f"Column {col} has no piece to undo.")

    def winning_line(self, player: int) -> WinLine | None:
        """Return four connected cells for ``player``, or None."""
        directions: Iterable[tuple[int, int]] = ((0, 1), (1, 0), (1, 1), (1, -1))
        for dr, dc in directions:
            for row in range(ROWS):
                for col in range(COLS):
                    cells = [(row + dr * i, col + dc * i) for i in range(WIN_LENGTH)]
                    if all(self._inside(r, c) and self.grid[r][c] == player for r, c in cells):
                        return WinLine(tuple(cells))
        return None

    def winning_line_around_last(self, player: int) -> WinLine | None:
        """Fast win check: only lines passing through the last played cell.

        Search adds/removes one piece at a time, so any new win must include
        the most recent move. This avoids scanning the full board per node.
        """
        if self.last_move is None:
            return self.winning_line(player)
        row, col = self.last_move
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            if self.grid[row][col] != player:
                continue
            back = 0
            while back < WIN_LENGTH - 1:
                r, c = row - dr * (back + 1), col - dc * (back + 1)
                if not self._inside(r, c) or self.grid[r][c] != player:
                    break
                back += 1
            forward = 0
            while forward < WIN_LENGTH - 1:
                r, c = row + dr * (forward + 1), col + dc * (forward + 1)
                if not self._inside(r, c) or self.grid[r][c] != player:
                    break
                forward += 1
            if back + forward + 1 >= WIN_LENGTH:
                cells = tuple(
                    (row + dr * i, col + dc * i) for i in range(-back, forward + 1)
                )
                return WinLine(cells[:WIN_LENGTH])
        return None

    def is_win(self, player: int) -> bool:
        """Return True when ``player`` has four connected pieces."""
        return self.winning_line(player) is not None

    def is_draw(self) -> bool:
        """Return True when the board is full with no winner."""
        return not self.is_win(RED) and not self.is_win(YELLOW) and all(
            self.grid[0][col] != EMPTY for col in range(COLS)
        )

    def is_terminal(self) -> bool:
        """Return True for a win or a draw."""
        return self.is_win(RED) or self.is_win(YELLOW) or self.is_draw()

    def piece_at(self, row: int, col: int) -> int:
        """Return the cell value with bounds checking."""
        if not self._inside(row, col):
            raise IndexError(f"Cell ({row}, {col}) is outside the board.")
        return self.grid[row][col]

    @staticmethod
    def _inside(row: int, col: int) -> bool:
        return 0 <= row < ROWS and 0 <= col < COLS

    def __str__(self) -> str:
        chars = {EMPTY: ".", RED: "R", YELLOW: "Y"}
        rows = [" ".join(chars[value] for value in row) for row in self.grid]
        return "\n".join(rows) + "\n" + " ".join(str(c) for c in range(COLS))

    def __repr__(self) -> str:
        return f"Board(moves={self.moves!r})"


def opponent(player: int) -> int:
    """Return the opposing player's value."""
    if player not in PLAYERS:
        raise ValueError(f"Invalid player {player}.")
    return -player
