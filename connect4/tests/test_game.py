"""Unit tests for Connect Four rules and board helpers."""

from __future__ import annotations

import random
import sys
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from connect4.game import COLS, EMPTY, RED, ROWS, YELLOW, Board, opponent
    from connect4.heuristic import evaluate
except ModuleNotFoundError:  # pragma: no cover - flat-layout fallback
    from game import COLS, EMPTY, RED, ROWS, YELLOW, Board, opponent
    from heuristic import evaluate


@lru_cache(maxsize=1)
def find_draw_board() -> Board:
    """Find a deterministic full-board draw by seeded random self-play."""
    rng = random.Random(42)
    for _ in range(20_000):
        board = Board()
        player = RED
        while True:
            legal = board.legal_moves()
            if not legal:
                break
            board.drop_piece(rng.choice(legal), player)
            if board.is_win(player):
                break
            player = opponent(player)
        if board.is_draw():
            return board
    raise AssertionError("No draw board found; random search limit exhausted")


def test_empty_board_dimensions_and_legal_moves() -> None:
    board = Board()
    assert len(board.grid) == ROWS
    assert all(len(row) == COLS for row in board.grid)
    assert board.legal_moves() == [0, 1, 2, 3, 4, 5, 6]
    assert board.last_move is None
    assert not board.is_terminal()


def test_legal_moves_on_partially_filled_board() -> None:
    board = Board()
    for _ in range(6):
        board.drop_piece(0, RED)
    assert 0 not in board.legal_moves()
    assert board.legal_moves() == [1, 2, 3, 4, 5, 6]


def test_drop_piece_lands_at_bottom_and_updates_last_move() -> None:
    board = Board()
    assert board.drop_piece(0, RED) == (5, 0)
    assert board.piece_at(5, 0) == RED
    assert board.last_move == (5, 0)
    assert board.drop_piece(0, YELLOW) == (4, 0)
    assert board.last_move == (4, 0)
    assert board.moves == [0, 0]


def test_invalid_column_and_full_column_are_rejected() -> None:
    board = Board()
    with pytest.raises(ValueError):
        board.drop_piece(-1, RED)
    with pytest.raises(ValueError):
        board.drop_piece(COLS, RED)
    for _ in range(ROWS):
        board.drop_piece(1, RED)
    with pytest.raises(ValueError):
        board.drop_piece(1, YELLOW)


def test_invalid_player_is_rejected() -> None:
    board = Board()
    with pytest.raises(ValueError):
        board.drop_piece(0, 2)


def test_undo_restores_grid_and_last_move_in_same_column() -> None:
    board = Board()
    board.drop_piece(3, RED)
    grid_after_first = [row[:] for row in board.grid]
    board.drop_piece(3, YELLOW)
    assert board.last_move == (4, 3)
    grid_before_undo = [row[:] for row in board.grid]

    board.undo_move(3)
    assert board.last_move == (5, 3)
    assert board.moves == [3]
    assert board.grid == grid_after_first
    assert board.grid[4][3] == EMPTY

    board.drop_piece(3, YELLOW)
    assert board.grid == grid_before_undo
    assert board.last_move == (4, 3)


def test_undo_wrong_column_raises() -> None:
    board = Board()
    board.drop_piece(2, RED)
    with pytest.raises(ValueError):
        board.undo_move(3)


def test_horizontal_win_and_fast_check() -> None:
    board = Board()
    for col in range(3):
        board.drop_piece(col, RED)
        board.drop_piece(col, YELLOW)
    board.drop_piece(3, RED)
    line = board.winning_line(RED)
    fast = board.winning_line_around_last(RED)
    assert board.is_win(RED)
    assert line is not None and line.cells == ((5, 0), (5, 1), (5, 2), (5, 3))
    assert fast is not None and set(fast.cells) <= set(line.cells)


def test_vertical_win_and_fast_check() -> None:
    board = Board()
    for _ in range(4):
        board.drop_piece(2, YELLOW)
        if not board.is_win(YELLOW):
            board.drop_piece(1, RED)
    line = board.winning_line(YELLOW)
    fast = board.winning_line_around_last(YELLOW)
    assert board.is_win(YELLOW)
    assert line is not None and len(line.cells) == 4
    assert fast is not None and set(fast.cells) <= set(line.cells)


def test_positive_diagonal_win_and_fast_check() -> None:
    board = Board()
    for col, player in [
        (0, RED), (1, YELLOW), (2, YELLOW), (3, YELLOW),
        (1, RED), (2, YELLOW), (3, YELLOW),
        (2, RED), (3, YELLOW), (3, RED),
    ]:
        board.drop_piece(col, player)
    line = board.winning_line(RED)
    fast = board.winning_line_around_last(RED)
    assert line is not None
    assert line.cells == ((2, 3), (3, 2), (4, 1), (5, 0))
    assert fast is not None and set(fast.cells) <= set(line.cells)


def test_negative_diagonal_win_and_fast_check() -> None:
    board = Board()
    for col, player in [
        (3, RED), (4, YELLOW), (5, YELLOW), (6, YELLOW),
        (4, RED), (5, YELLOW), (6, YELLOW),
        (5, RED), (6, YELLOW), (6, RED),
    ]:
        board.drop_piece(col, player)
    line = board.winning_line(RED)
    fast = board.winning_line_around_last(RED)
    assert line is not None
    assert line.cells == ((2, 6), (3, 5), (4, 4), (5, 3))
    assert fast is not None and set(fast.cells) <= set(line.cells)


def test_fast_win_check_matches_full_scan_on_random_games() -> None:
    rng = random.Random(2026)
    wins_checked = 0
    for _ in range(300):
        board = Board()
        player = RED
        while True:
            legal = board.legal_moves()
            if not legal or board.is_terminal():
                break
            board.drop_piece(rng.choice(legal), player)
            if board.is_win(player):
                full = board.winning_line(player)
                fast = board.winning_line_around_last(player)
                assert (full is not None) == (fast is not None)
                if fast is not None:
                    assert full is not None
                    assert set(fast.cells) <= set(full.cells)
                wins_checked += 1
                break
            player = opponent(player)
    assert wins_checked > 0


def test_full_board_draw_detection() -> None:
    board = find_draw_board()
    assert len(board.moves) == ROWS * COLS
    assert not board.is_win(RED) and not board.is_win(YELLOW)
    assert board.legal_moves() == []
    assert board.is_draw()
    assert board.is_terminal()


def test_evaluate_empty_board_is_zero() -> None:
    assert evaluate(Board(), RED) == 0
    assert evaluate(Board(), YELLOW) == 0


def test_copy_is_independent() -> None:
    board = Board()
    board.drop_piece(3, RED)
    clone = board.copy()
    clone.drop_piece(3, YELLOW)
    assert board.moves == [3]
    assert clone.moves == [3, 3]
    assert board.grid[4][3] == EMPTY
    assert clone.grid[4][3] == YELLOW
