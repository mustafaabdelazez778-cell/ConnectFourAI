"""Game-tree search: Minimax and Alpha-Beta Pruning.

Implemented from scratch for the AI lab project. Both algorithms share the
same evaluation function and terminal logic so their chosen scores can be
compared directly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from connect4.game import Board, EMPTY, ROWS, opponent
from connect4.heuristic import LOSS_SCORE, WIN_SCORE, evaluate

CENTER_ORDER = (3, 2, 4, 1, 5, 0, 6)


@dataclass(slots=True)
class SearchStats:
    """Measurements collected during one search."""

    nodes: int = 0
    elapsed: float = 0.0
    score: int = 0
    best_move: int | None = None

    @property
    def nodes_per_second(self) -> float:
        """Search throughput (0.0 when time is not measured)."""
        return self.nodes / self.elapsed if self.elapsed > 0 else 0.0


def ordered_moves(board: Board, *, order: tuple[int, ...] | None = None) -> list[int]:
    """Return legal columns ordered center-first (good for alpha-beta)."""
    sequence = order or CENTER_ORDER
    legal = set(board.legal_moves())
    return [col for col in sequence if col in legal]


def _terminal_score(board: Board, player: int, depth: int) -> int | None:
    """Return an exact score for terminal states; None otherwise."""
    if board.winning_line_around_last(player):
        return WIN_SCORE + depth  # Prefer quicker wins.
    if board.winning_line_around_last(opponent(player)):
        return LOSS_SCORE - depth  # Prefer slower losses.
    if not board.legal_moves():
        return 0
    return None


class Searcher:
    """Reusable counter and timer wrapper for search algorithms."""

    def __init__(self) -> None:
        self.nodes = 0

    def run(
        self,
        board: Board,
        player: int,
        depth: int,
        *,
        use_ordering: bool = True,
        use_pruning: bool = True,
    ) -> SearchStats:
        """Run the selected search and return stats plus the best move."""
        if depth < 1:
            raise ValueError("Search depth must be at least 1.")
        self.nodes = 0
        start = time.perf_counter()
        moves = ordered_moves(board) if use_ordering else board.legal_moves()
        if not moves:
            score = evaluate(board, player)
            return SearchStats(0, time.perf_counter() - start, score, None)

        best_move: int | None = None
        best_score = LOSS_SCORE - 1_000
        alpha, beta = LOSS_SCORE - 1_000_000, WIN_SCORE + 1_000_000

        for col in moves:
            row, _ = board.drop_piece(col, player)
            if use_pruning:
                score = self._alphabeta(board, depth - 1, alpha, beta, player, False)
            else:
                score = self._minimax(board, depth - 1, player, False)
            board.undo_move(col)
            if score > best_score:
                best_score = score
                best_move = col
            alpha = max(alpha, best_score)

        elapsed = time.perf_counter() - start
        return SearchStats(self.nodes, elapsed, best_score, best_move)

    def _minimax(self, board: Board, depth: int, root_player: int, maximizing: bool) -> int:
        """Plain minimax recursion; no pruning, no move ordering at inner nodes."""
        self.nodes += 1
        terminal = _terminal_score(board, root_player, depth)
        if terminal is not None:
            return terminal
        if depth == 0:
            return evaluate(board, root_player)

        current = root_player if maximizing else opponent(root_player)
        if maximizing:
            value = LOSS_SCORE - 1_000_000
            for col in board.legal_moves():
                board.drop_piece(col, current)
                value = max(value, self._minimax(board, depth - 1, root_player, False))
                board.undo_move(col)
            return value

        value = WIN_SCORE + 1_000_000
        for col in board.legal_moves():
            board.drop_piece(col, opponent(root_player))
            value = min(value, self._minimax(board, depth - 1, root_player, True))
            board.undo_move(col)
        return value

    def _alphabeta(
        self,
        board: Board,
        depth: int,
        alpha: int,
        beta: int,
        root_player: int,
        maximizing: bool,
    ) -> int:
        """Alpha-beta recursion with center-first move ordering."""
        self.nodes += 1
        terminal = _terminal_score(board, root_player, depth)
        if terminal is not None:
            return terminal
        if depth == 0:
            return evaluate(board, root_player)

        if maximizing:
            value = LOSS_SCORE - 1_000_000
            for col in ordered_moves(board):
                board.drop_piece(col, root_player)
                value = max(
                    value,
                    self._alphabeta(board, depth - 1, alpha, beta, root_player, False),
                )
                board.undo_move(col)
                alpha = max(alpha, value)
                if alpha >= beta:
                    break  # Beta cutoff: remaining moves cannot improve max.
            return value

        value = WIN_SCORE + 1_000_000
        for col in ordered_moves(board):
            board.drop_piece(col, opponent(root_player))
            value = min(
                value,
                self._alphabeta(board, depth - 1, alpha, beta, root_player, True),
            )
            board.undo_move(col)
            beta = min(beta, value)
            if alpha >= beta:
                break  # Alpha cutoff: remaining moves cannot improve min.
        return value


def choose_move(
    board: Board,
    player: int,
    depth: int,
    algorithm: str = "minimax",
    *,
    use_ordering: bool = True,
) -> SearchStats:
    """Public API used by UI, benchmarks and tests."""
    normalized = algorithm.strip().lower()
    if normalized not in {"minimax", "alpha-beta", "alphabeta", "alpha_beta"}:
        raise ValueError("algorithm must be 'minimax' or 'alpha-beta'.")
    use_pruning = normalized != "minimax"
    return Searcher().run(
        board,
        player,
        depth,
        use_ordering=use_ordering,
        use_pruning=use_pruning,
    )


def column_scores(
    board: Board,
    player: int,
    depth: int,
    algorithm: str = "alpha-beta",
) -> dict[int, int]:
    """Evaluate every legal move and return ``{column: score}``."""
    scores: dict[int, int] = {}
    for col in board.legal_moves():
        child = board.copy()
        child.drop_piece(col, player)
        stats = choose_move(child, player, max(1, depth - 1), algorithm)
        scores[col] = stats.score
    return scores


def random_policy_move(board: Board, rng: Callable[[], float] | None = None) -> int:
    """Choose a legal column uniformly at random (for benchmark opponent)."""
    import random

    legal = board.legal_moves()
    if not legal:
        raise ValueError("No legal moves available.")
    chooser = rng or random.random
    return legal[int(chooser() * len(legal))]
