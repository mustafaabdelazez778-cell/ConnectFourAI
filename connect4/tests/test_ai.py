"""Unit tests for Minimax, Alpha-Beta pruning, and move ordering."""

from __future__ import annotations

import inspect
import random
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from connect4.ai import choose_move
    from connect4.game import RED, YELLOW, Board, opponent
except ModuleNotFoundError:  # pragma: no cover - flat-layout fallback
    from ai import choose_move
    from game import RED, YELLOW, Board, opponent


_SUPPORTS_EXACT = "exact_column_scores" in inspect.signature(choose_move).parameters


def search(
    board: Board,
    player: int,
    depth: int,
    algorithm: str,
    *,
    use_ordering: bool = True,
    exact: bool = False,
) -> Any:
    """Compatibility wrapper for both choose_move signatures."""
    kwargs: dict[str, Any] = {"use_ordering": use_ordering}
    if _SUPPORTS_EXACT:
        kwargs["exact_column_scores"] = exact
    return choose_move(board, player, depth, algorithm, **kwargs)


def elapsed_of(stats: Any) -> float:
    value = getattr(stats, "elapsed_seconds", None)
    if value is None:
        value = getattr(stats, "elapsed", 0.0)
    return float(value)


@lru_cache(maxsize=1)
def draw_board() -> Board:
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
    raise AssertionError("No draw board found")


def fixed_positions() -> list[Board]:
    """Regression positions: empty, center-heavy, and two midgame grids."""
    rng_positions: list[Board] = []
    rng = random.Random(7)
    for _ in range(2):
        board = Board()
        player = RED
        for _ in range(4):
            board.drop_piece(rng.choice(board.legal_moves()), player)
            player = opponent(player)
        rng_positions.append(board)

    center = Board()
    for col, player in [(3, RED), (3, YELLOW), (2, RED), (4, YELLOW)]:
        center.drop_piece(col, player)

    return [Board(), center, *rng_positions]


def test_choose_move_returns_legal_move_and_metrics() -> None:
    board = Board()
    for algorithm in ("minimax", "alpha-beta"):
        stats = search(board, RED, 2, algorithm)
        assert stats.best_move in board.legal_moves()
        assert stats.nodes > 0
        assert elapsed_of(stats) >= 0.0
        assert stats.score is not None


def test_minimax_and_alpha_beta_agree_depths_2_to_4() -> None:
    """Score AND best move must match on several fixed positions."""
    for board in fixed_positions():
        for depth in (2, 3, 4):
            plain = search(board, RED, depth, "minimax", exact=True)
            pruned = search(board, RED, depth, "alpha-beta", exact=True)
            assert plain.score == pruned.score, f"score mismatch at depth {depth}: {board}"
            assert plain.best_move == pruned.best_move, (
                f"move mismatch at depth {depth}: {board}"
            )


def test_immediate_winning_move_is_detected() -> None:
    board = Board()
    for col in (0, 1, 2):
        board.drop_piece(col, RED)
        board.drop_piece(6, YELLOW)
    stats = search(board, RED, 2, "alpha-beta")
    assert stats.best_move == 3
    assert stats.score > 900_000


def test_immediate_opponent_win_is_blocked() -> None:
    board = Board()
    # YELLOW threatens column 3; RED fillers are spread out so RED has no
    # immediate win of its own and must block instead.
    for col, filler in ((0, 6), (1, 5), (2, 6)):
        board.drop_piece(col, YELLOW)
        board.drop_piece(filler, RED)
    stats = search(board, RED, 2, "alpha-beta")
    assert stats.best_move == 3


def test_alpha_beta_explores_fewer_nodes_than_minimax_at_depth_4() -> None:
    strict_improvement = False
    for board in fixed_positions():
        plain = search(board, RED, 4, "minimax")
        pruned = search(board, RED, 4, "alpha-beta")
        assert pruned.nodes <= plain.nodes
        strict_improvement = strict_improvement or pruned.nodes < plain.nodes
    assert strict_improvement


def test_move_ordering_reduces_nodes_at_depth_4() -> None:
    """Center-first ordering must help on at least one fixed position."""
    rng = random.Random(7)
    positions: list[Board] = [Board()]
    for _ in range(16):
        board = Board()
        player = RED
        for _ in range(4):
            board.drop_piece(rng.choice(board.legal_moves()), player)
            player = opponent(player)
        positions.append(board)

    strict_improvement = False
    for board in positions:
        ordered = search(board, RED, 4, "alpha-beta", use_ordering=True)
        unordered = search(board, RED, 4, "alpha-beta", use_ordering=False)
        # Scores must agree; tie-breaking may differ because move order differs.
        assert ordered.score == unordered.score
        strict_improvement = strict_improvement or ordered.nodes < unordered.nodes
    assert strict_improvement, "center-first ordering never reduced nodes"


def test_exact_column_scores_match_minimax_when_supported() -> None:
    if not _SUPPORTS_EXACT:
        pytest.skip("This ai.py version does not expose exact_column_scores")
    board = fixed_positions()[1]
    plain = search(board, RED, 3, "minimax", exact=True)
    exact = search(board, RED, 3, "alpha-beta", exact=True)
    assert exact.score == plain.score
    assert exact.best_move == plain.best_move


def test_full_board_returns_no_move() -> None:
    board = draw_board()
    stats = search(board, RED, 2, "alpha-beta")
    assert stats.best_move is None
    assert stats.nodes == 0


def test_invalid_algorithm_raises() -> None:
    with pytest.raises(ValueError):
        search(Board(), RED, 2, "random")
