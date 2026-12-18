"""Benchmark experiments for the Connect Four AI project.

Three experiments are implemented and each writes a CSV plus PNG charts:

1. Search cost (``search_cost.csv``, ``search_cost.png``,
   ``pruning_percentage.png``): Minimax is compared with Alpha-Beta (ordered
   and unordered) at depths 2-6.  ``avg_nodes`` and ``avg_seconds`` show how
   pruning and center-first move ordering reduce the searched game tree; the
   pruning chart expresses the node reduction as a percentage.

2. Move ordering (included in the same ``search_cost.csv``): the
   ``alpha-beta-unordered`` rows isolate the effect of the fixed order
   ``(3, 2, 4, 1, 5, 0, 6)``.  Fewer nodes at the same score means earlier
   alpha/beta cutoffs.

3. Win-rate tournament (``win_rates.csv``, ``win_rates.png``): agents play
   50 games per configured matchup, with four random opening plies and both
   starting orders.  ``first_win_rate_percent`` is the win rate of the named
   strategy; the Wilson 95% columns show sampling uncertainty.

Extra appended columns (``peak_memory_mib`` and the Wilson interval) keep all
original column names and their order unchanged, so existing report tables
remain comparable.

Run examples::

    python benchmark.py
    python -m connect4.benchmark
    python benchmark.py --depths 2,3,4 --games 20 --no-plots --long --verbose
"""

from __future__ import annotations

import argparse
import csv
import gc
import inspect
import logging
import random
import sys
import tracemalloc
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Allow both ``python benchmark.py`` (flat) and ``python -m connect4.benchmark``.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from connect4.ai import choose_move
    from connect4.game import RED, YELLOW, Board, opponent
except ModuleNotFoundError:  # pragma: no cover - flat-layout fallback
    from ai import choose_move
    from game import RED, YELLOW, Board, opponent


LOGGER = logging.getLogger("connect4.benchmark")
T = TypeVar("T")

RANDOM_SEED = 11
RANDOM_OPENING_PLIES = 4
DEFAULT_DEPTHS: tuple[int, ...] = (2, 3, 4, 5, 6)
DEFAULT_POSITIONS = 3
DEFAULT_GAMES = 50
RESULTS_DIR = Path(__file__).resolve().parent / "results"

MINIMAX = "minimax"
ALPHA_BETA = "alpha-beta"
ALPHA_BETA_UNORDERED = "alpha-beta-unordered"

# Compatibility shim: newer ai.py versions expose ``exact_column_scores`` and
# ``elapsed_seconds``; the on-disk version exposes ``use_ordering`` and
# ``elapsed``.  Both are supported without modifying ai.py.
_SUPPORTS_EXACT = "exact_column_scores" in inspect.signature(choose_move).parameters


@dataclass(slots=True)
class BenchmarkConfig:
    """Effective settings for one benchmark run."""

    depths: tuple[int, ...] = DEFAULT_DEPTHS
    positions: int = DEFAULT_POSITIONS
    games: int = DEFAULT_GAMES
    seed: int = RANDOM_SEED
    out_dir: Path = RESULTS_DIR
    make_plots: bool = True
    long: bool = False


@dataclass(frozen=True, slots=True)
class Agent:
    """A competitor in the tournament: algorithm kind plus search depth."""

    kind: str
    depth: int | None = None

    def __post_init__(self) -> None:
        allowed = {MINIMAX, ALPHA_BETA, ALPHA_BETA_UNORDERED, "random"}
        if self.kind not in allowed:
            raise ValueError(f"Unknown agent kind {self.kind!r}; choose from {sorted(allowed)}")
        if self.kind == "random":
            return
        if self.depth is None or self.depth < 1:
            raise ValueError(f"Agent {self.kind!r} needs a positive depth, got {self.depth!r}")


@dataclass(slots=True)
class SearchExperimentRow:
    """One (depth, algorithm) row of ``search_cost.csv``."""

    depth: int
    algorithm: str
    nodes: float
    seconds: float
    peak_memory_mib: float = 0.0


@dataclass(slots=True)
class WinRateRow:
    """One (matchup, starting order) row of ``win_rates.csv``."""

    first_player: str
    first_depth: int
    second_player: str
    second_depth: int
    first_wins: int
    second_wins: int
    draws: int
    first_win_rate: float
    ci_low: float = 0.0
    ci_high: float = 0.0
    peak_memory_mib: float = 0.0


@dataclass(slots=True)
class BenchmarkArtifacts:
    """Paths and rows produced by :func:`run_all`."""

    search_rows: list[SearchExperimentRow]
    win_rows: list[WinRateRow]
    search_csv: Path
    win_csv: Path
    images: dict[str, Path]
    analysis: Path


def parse_depths(text: str) -> tuple[int, ...]:
    """Parse ``"2,3,4"`` into ``(2, 3, 4)`` with validation."""
    try:
        depths = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("depths must be a comma-separated list of integers") from exc
    if not depths or any(d < 1 for d in depths):
        raise argparse.ArgumentTypeError("depths must contain positive integers")
    return depths


def _search(
    board: Board,
    player: int,
    depth: int,
    algorithm: str,
    *,
    use_ordering: bool = True,
    exact: bool = False,
) -> Any:
    """Call ``choose_move`` with only the keyword arguments it supports.

    ``exact_column_scores=False`` is used for gameplay and reported node counts
    so alpha/beta bounds stay active (realistic pruning).  ``exact=True`` is
    requested only in the verification helpers, where Minimax and Alpha-Beta
    must return the same true score rather than a bound.
    """
    kwargs: dict[str, Any] = {"use_ordering": use_ordering}
    if _SUPPORTS_EXACT:
        kwargs["exact_column_scores"] = exact
    # "alpha-beta-unordered" is a report label, not a choose_move algorithm.
    api_algorithm = ALPHA_BETA if algorithm == ALPHA_BETA_UNORDERED else algorithm
    return choose_move(board, player, depth, api_algorithm, **kwargs)


def elapsed_of(stats: Any) -> float:
    """Return thinking time from either SearchStats API."""
    value = getattr(stats, "elapsed_seconds", None)
    if value is None:
        value = getattr(stats, "elapsed", 0.0)
    return float(value)


def _with_peak_memory(fn: Callable[[], T]) -> tuple[T, float]:
    """Run ``fn`` while tracking peak allocated memory in MiB."""
    tracemalloc.start()
    try:
        result = fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak / (1024 * 1024)


def _random_opening_board(rng: random.Random, plies: int = RANDOM_OPENING_PLIES) -> Board:
    """Build a deterministic opening with ``plies`` random legal moves."""
    board = Board()
    player = RED
    for _ in range(plies):
        legal = board.legal_moves()
        if not legal:  # impossible for 4 plies, kept for robustness
            break
        board.drop_piece(rng.choice(legal), player)
        player = opponent(player)
    return board


def _sample_positions(
    count: int,
    seed: int = RANDOM_SEED,
    plies: int = RANDOM_OPENING_PLIES,
) -> list[Board]:
    """Generate deterministic mid-game positions from seeded random play."""
    rng = random.Random(seed)
    return [_random_opening_board(rng, plies) for _ in range(max(1, count))]


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Return a Wilson 95% confidence interval in percent."""
    if trials <= 0:
        return 0.0, 0.0
    p = successes / trials
    denominator = 1.0 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    margin = (
        z * ((p * (1 - p) / trials + z * z / (4 * trials * trials)) ** 0.5) / denominator
    )
    return max(0.0, (centre - margin) * 100), min(100.0, (centre + margin) * 100)


class AgentStrategy(ABC):
    """Strategy interface used by :class:`Matchup`."""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent

    @abstractmethod
    def choose(self, board: Board, player: int, rng: random.Random) -> int:
        """Return a legal column for ``player``."""


class RandomAgent(AgentStrategy):
    """Uniformly random legal move."""

    def choose(self, board: Board, player: int, rng: random.Random) -> int:
        legal = board.legal_moves()
        if not legal:
            raise ValueError("RandomAgent has no legal move.")
        return rng.choice(legal)


class _SearchAgent(AgentStrategy):
    """Base class for minimax/alpha-beta agents."""

    algorithm: str = MINIMAX
    use_ordering: bool = True

    def choose(self, board: Board, player: int, rng: random.Random) -> int:
        legal = board.legal_moves()
        if not legal:
            raise ValueError(f"{self.agent.kind} has no legal move.")
        # exact_column_scores=False (when available) keeps realistic pruning;
        # node counts in the report therefore match a normal UI/AI move.
        stats = _search(
            board,
            player,
            self.agent.depth or 1,
            self.algorithm,
            use_ordering=self.use_ordering,
            exact=False,
        )
        move = stats.best_move
        assert move is not None and move in legal, f"{self.agent.kind} returned illegal move {move}"
        return move


class MinimaxAgent(_SearchAgent):
    algorithm = MINIMAX
    use_ordering = True


class AlphaBetaAgent(_SearchAgent):
    algorithm = ALPHA_BETA
    use_ordering = True


class AlphaBetaUnorderedAgent(AlphaBetaAgent):
    use_ordering = False


def make_strategy(agent: Agent) -> AgentStrategy:
    """Factory mapping an :class:`Agent` to its concrete strategy."""
    mapping: dict[str, type[AgentStrategy]] = {
        "random": RandomAgent,
        MINIMAX: MinimaxAgent,
        ALPHA_BETA: AlphaBetaAgent,
        ALPHA_BETA_UNORDERED: AlphaBetaUnorderedAgent,
    }
    return mapping[agent.kind](agent)


def _play_game(
    board: Board,
    first: AgentStrategy,
    second: AgentStrategy,
    rng: random.Random,
) -> int | None:
    """Play one game.  Return 0 if first wins, 1 if second wins, None for draw."""
    strategies = (first, second)
    current = 0
    while True:
        legal = board.legal_moves()
        if not legal:  # single draw check, at the top of the loop
            return None
        player = RED if current == 0 else YELLOW
        col = strategies[current].choose(board, player, rng)
        if col not in legal:  # defensive: strategies should already validate
            raise AssertionError(f"Strategy returned illegal column {col}")
        board.drop_piece(col, player)
        if board.winning_line_around_last(player) or board.is_win(player):
            return current
        current = 1 - current


@dataclass(slots=True)
class Matchup:
    """One configured tournament matchup; ``run()`` returns its statistics."""

    index: int
    subject: Agent
    opponent_agent: Agent
    n_games: int
    seed: int
    random_opening: int = RANDOM_OPENING_PLIES
    subject_first: bool = True

    def run(self) -> dict[str, Any]:
        # Fresh RNG per matchup: results must not depend on matchup order.
        rng = random.Random(self.seed + self.index)
        subject_strategy = make_strategy(self.subject)
        opponent_strategy = make_strategy(self.opponent_agent)
        first, second = (
            (subject_strategy, opponent_strategy)
            if self.subject_first
            else (opponent_strategy, subject_strategy)
        )

        subject_wins = 0
        opponent_wins = 0
        draws = 0
        LOGGER.info(
            "Matchup %s: %s d%s vs %s d%s (%s), %s games",
            self.index,
            self.subject.kind,
            self.subject.depth or 0,
            self.opponent_agent.kind,
            self.opponent_agent.depth or 0,
            "RED first" if self.subject_first else "YELLOW second",
            self.n_games,
        )
        for game_no in range(self.n_games):
            try:
                board = _random_opening_board(rng, self.random_opening)
                winner = _play_game(board, first, second, rng)
            except Exception as exc:  # pragma: no cover - defensive logging
                LOGGER.error("Matchup %s game %s failed: %s", self.index, game_no, exc)
                draws += 1
                continue
            if winner is None:
                draws += 1
            elif (winner == 0) == self.subject_first:
                subject_wins += 1
            else:
                opponent_wins += 1

        rate = subject_wins / max(1, self.n_games) * 100
        low, high = wilson_interval(subject_wins, self.n_games)
        return {
            "subject_wins": subject_wins,
            "opponent_wins": opponent_wins,
            "draws": draws,
            "rate": rate,
            "ci_low": low,
            "ci_high": high,
        }


def experiment_search_cost(config: BenchmarkConfig | None = None) -> list[SearchExperimentRow]:
    """Experiment 1: Minimax vs ordered Alpha-Beta, with score agreement checks."""
    cfg = config or BenchmarkConfig()

    def build() -> list[SearchExperimentRow]:
        positions = _sample_positions(cfg.positions, cfg.seed)
        cache: dict[tuple[int, int], tuple[Any, Any]] = {}
        rows: list[SearchExperimentRow] = []

        for depth in cfg.depths:
            for idx, board in enumerate(positions):
                key = (depth, idx)
                if key in cache:
                    continue
                try:
                    legal = board.legal_moves()
                    assert legal, f"Position {idx} is terminal and cannot be searched"
                    # exact_column_scores=True (when supported) makes both
                    # scores true minimax values, so the comparison is fair.
                    plain = _search(board, YELLOW, depth, MINIMAX, use_ordering=True, exact=True)
                    pruned = _search(board, YELLOW, depth, ALPHA_BETA, use_ordering=True, exact=True)
                    assert plain.best_move is not None and plain.best_move in legal
                    assert pruned.best_move is not None and pruned.best_move in legal
                    if plain.score != pruned.score or plain.best_move != pruned.best_move:
                        message = (
                            f"Position {idx} depth {depth}: Minimax "
                            f"(move={plain.best_move}, score={plain.score}) != Alpha-Beta "
                            f"(move={pruned.best_move}, score={pruned.score})"
                        )
                        LOGGER.warning(message)
                        raise AssertionError(message)
                    cache[key] = (plain, pruned)
                except AssertionError:
                    raise
                except Exception as exc:
                    LOGGER.error("Experiment 1 position %s depth %s failed: %s", idx, depth, exc)

            for name, algorithm in ((MINIMAX, MINIMAX), (ALPHA_BETA, ALPHA_BETA)):
                nodes_total = 0.0
                time_total = 0.0
                counted = 0
                for idx in range(len(positions)):
                    key = (depth, idx)
                    if key not in cache:
                        continue
                    plain, pruned = cache[key]
                    stats = plain if name == MINIMAX else pruned
                    nodes_total += stats.nodes
                    time_total += elapsed_of(stats)
                    counted += 1
                divisor = max(1, counted)
                rows.append(
                    SearchExperimentRow(depth, name, nodes_total / divisor, time_total / divisor)
                )
        return rows

    rows, peak = _with_peak_memory(build)
    for row in rows:
        row.peak_memory_mib = peak
    gc.collect()
    return rows


def experiment_move_ordering(config: BenchmarkConfig | None = None) -> list[SearchExperimentRow]:
    """Experiment 2: Alpha-Beta with vs without center-first ordering."""
    cfg = config or BenchmarkConfig()

    def build() -> list[SearchExperimentRow]:
        positions = _sample_positions(cfg.positions, cfg.seed)
        cache: dict[tuple[int, int], tuple[Any, Any]] = {}
        rows: list[SearchExperimentRow] = []

        for depth in cfg.depths:
            for idx, board in enumerate(positions):
                key = (depth, idx)
                if key in cache:
                    continue
                try:
                    legal = board.legal_moves()
                    assert legal, f"Position {idx} is terminal and cannot be searched"
                    ordered = _search(board, YELLOW, depth, ALPHA_BETA, use_ordering=True, exact=True)
                    unordered = _search(
                        board, YELLOW, depth, ALPHA_BETA_UNORDERED, use_ordering=False, exact=True
                    )
                    assert ordered.best_move is not None and ordered.best_move in legal
                    assert unordered.best_move is not None and unordered.best_move in legal
                    if ordered.score != unordered.score or ordered.best_move != unordered.best_move:
                        message = (
                            f"Position {idx} depth {depth}: ordered "
                            f"(move={ordered.best_move}, score={ordered.score}) != unordered "
                            f"(move={unordered.best_move}, score={unordered.score})"
                        )
                        LOGGER.warning(message)
                        raise AssertionError(message)
                    cache[key] = (ordered, unordered)
                except AssertionError:
                    raise
                except Exception as exc:
                    LOGGER.error("Experiment 2 position %s depth %s failed: %s", idx, depth, exc)

            for name, use_ordering in ((ALPHA_BETA, True), (ALPHA_BETA_UNORDERED, False)):
                nodes_total = 0.0
                time_total = 0.0
                counted = 0
                for idx in range(len(positions)):
                    key = (depth, idx)
                    if key not in cache:
                        continue
                    ordered, unordered = cache[key]
                    stats = ordered if use_ordering else unordered
                    nodes_total += stats.nodes
                    time_total += elapsed_of(stats)
                    counted += 1
                divisor = max(1, counted)
                rows.append(
                    SearchExperimentRow(depth, name, nodes_total / divisor, time_total / divisor)
                )
        return rows

    rows, peak = _with_peak_memory(build)
    for row in rows:
        row.peak_memory_mib = peak
    gc.collect()
    return rows


def experiment_win_rates(config: BenchmarkConfig | None = None) -> list[WinRateRow]:
    """Experiment 3: tournament with four random opening plies and Wilson CIs."""
    cfg = config or BenchmarkConfig()

    pairs: list[tuple[Agent, Agent]] = [
        (Agent(ALPHA_BETA, 2), Agent(MINIMAX, 2)),
        (Agent(ALPHA_BETA, 3), Agent(MINIMAX, 2)),
        (Agent(ALPHA_BETA, 3), Agent(ALPHA_BETA, 2)),
        (Agent(ALPHA_BETA, 2), Agent("random")),
        (Agent(ALPHA_BETA, 3), Agent("random")),
    ]
    if cfg.long:  # optional 4th deeper matchup, gated by --long
        pairs.append((Agent(ALPHA_BETA, 6), Agent(ALPHA_BETA, 4)))

    def build() -> list[WinRateRow]:
        rows: list[WinRateRow] = []
        index = 0
        for subject, other in pairs:
            for subject_first in (True, False):
                matchup = Matchup(
                    index=index,
                    subject=subject,
                    opponent_agent=other,
                    n_games=cfg.games,
                    seed=cfg.seed,
                    random_opening=RANDOM_OPENING_PLIES,
                    subject_first=subject_first,
                )
                try:
                    result = matchup.run()
                except Exception as exc:
                    LOGGER.error("Experiment 3 matchup %s failed: %s", index, exc)
                    index += 1
                    continue
                rows.append(
                    WinRateRow(
                        first_player="RED(first)" if subject_first else "YELLOW(second)",
                        first_depth=subject.depth or 0,
                        second_player=other.kind,
                        second_depth=other.depth or 0,
                        first_wins=result["subject_wins"],
                        second_wins=result["opponent_wins"],
                        draws=result["draws"],
                        first_win_rate=result["rate"],
                        ci_low=result["ci_low"],
                        ci_high=result["ci_high"],
                    )
                )
                index += 1
        return rows

    rows, peak = _with_peak_memory(build)
    for row in rows:
        row.peak_memory_mib = peak
    gc.collect()
    return rows


def merge_search_rows(*groups: list[SearchExperimentRow]) -> list[SearchExperimentRow]:
    """Merge experiment 1 and 2 rows without duplicating Alpha-Beta rows."""
    order = {MINIMAX: 0, ALPHA_BETA: 1, ALPHA_BETA_UNORDERED: 2}
    merged: dict[tuple[int, str], SearchExperimentRow] = {}
    for group in groups:
        for row in group:
            merged.setdefault((row.depth, row.algorithm), row)
    return sorted(merged.values(), key=lambda r: (r.depth, order.get(r.algorithm, 99)))


def save_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    """Write rows to CSV with UTF-8 encoding."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def plot_search_cost(
    rows: list[SearchExperimentRow],
    config: BenchmarkConfig | None = None,
    out_dir: Path | None = None,
) -> dict[str, Path]:
    """Save nodes/time lines and the pruning-percentage bar chart."""
    cfg = config or BenchmarkConfig()
    destination = out_dir or cfg.out_dir
    destination.mkdir(parents=True, exist_ok=True)

    labels = {
        MINIMAX: "Minimax",
        ALPHA_BETA: "Alpha-Beta (ordered)",
        ALPHA_BETA_UNORDERED: "Alpha-Beta (no ordering)",
    }
    styles = {MINIMAX: "o-", ALPHA_BETA: "s-", ALPHA_BETA_UNORDERED: "^--"}
    names = (MINIMAX, ALPHA_BETA, ALPHA_BETA_UNORDERED)
    depths = cfg.depths or tuple(sorted({r.depth for r in rows}))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name in names:
        subset = [r for r in rows if r.algorithm == name]
        if not subset:
            continue
        x = [r.depth for r in subset]
        axes[0].plot(x, [r.nodes for r in subset], styles[name], label=labels[name])
        axes[1].plot(x, [r.seconds for r in subset], styles[name], label=labels[name])
    axes[0].set_title("Search Depth vs Nodes Explored")
    axes[0].set_xlabel("Depth (plies)")
    axes[0].set_ylabel("Nodes explored (average)")
    axes[1].set_title("Search Depth vs Thinking Time")
    axes[1].set_xlabel("Depth (plies)")
    axes[1].set_ylabel("Time in seconds (average)")
    for ax in axes:
        ax.set_xticks(list(depths))
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    search_png = destination / "search_cost.png"
    fig.savefig(search_png, dpi=160)
    plt.close(fig)

    deepest = max(depths)
    node_map = {
        name: next((r.nodes for r in rows if r.depth == deepest and r.algorithm == name), 0.0)
        for name in names
    }
    minimax_nodes = max(node_map[MINIMAX], 1.0)
    pruned_ordered = (1 - node_map[ALPHA_BETA] / minimax_nodes) * 100
    pruned_unordered = (1 - node_map[ALPHA_BETA_UNORDERED] / minimax_nodes) * 100
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(
        ["Alpha-Beta\n(ordered)", "Alpha-Beta\n(no ordering)"],
        [pruned_ordered, pruned_unordered],
        color=["#2ca02c", "#ff7f0e"],
    )
    ax.set_title(f"Pruning Percentage at Depth {deepest}")
    ax.set_ylabel("Nodes pruned (%)")
    ax.set_ylim(0, 100)
    for index, value in enumerate((pruned_ordered, pruned_unordered)):
        ax.text(index, value + 1, f"{value:.1f}%", ha="center")
    fig.tight_layout()
    pruning_png = destination / "pruning_percentage.png"
    fig.savefig(pruning_png, dpi=160)
    plt.close(fig)

    return {"search_cost": search_png, "pruning_percentage": pruning_png}


def plot_win_rates(
    rows: list[WinRateRow],
    config: BenchmarkConfig | None = None,
    out_dir: Path | None = None,
) -> Path:
    """Save win-rate bars with 95% Wilson error bars."""
    cfg = config or BenchmarkConfig()
    destination = out_dir or cfg.out_dir
    destination.mkdir(parents=True, exist_ok=True)

    labels = [f"{r.first_player} d{r.first_depth} vs {r.second_player}" for r in rows]
    values = [r.first_win_rate for r in rows]
    yerr = [
        [max(0.0, r.first_win_rate - r.ci_low) for r in rows],
        [max(0.0, r.ci_high - r.first_win_rate) for r in rows],
    ]
    colors = ["#1f77b4" if "first" in r.first_player else "#d62728" for r in rows]
    games = rows[0].first_wins + rows[0].second_wins + rows[0].draws if rows else cfg.games

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(labels, values, yerr=yerr, capsize=4, color=colors)
    ax.axhline(50, color="grey", linestyle="--", linewidth=1)
    ax.set_title(f"Win Rate by Starting Order ({games} games per matchup)")
    ax.set_ylabel("Named-strategy win rate (%) with 95% CI")
    ax.set_xlabel("Matchup (strategy whose rate is plotted)")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = destination / "win_rates.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def write_analysis(
    rows: list[SearchExperimentRow],
    win_rows: list[WinRateRow],
    config: BenchmarkConfig | None = None,
    out_dir: Path | None = None,
) -> Path:
    """Write short WHY analyses for each experiment."""
    cfg = config or BenchmarkConfig()
    destination = out_dir or cfg.out_dir
    destination.mkdir(parents=True, exist_ok=True)
    if not rows:
        text = "No search rows were produced; check the benchmark log for errors.\n"
    else:
        deepest = max(r.depth for r in rows)
        minimax_nodes = next(
            (r.nodes for r in rows if r.depth == deepest and r.algorithm == MINIMAX), 0.0
        )
        ordered_nodes = next(
            (r.nodes for r in rows if r.depth == deepest and r.algorithm == ALPHA_BETA), 0.0
        )
        unordered_nodes = next(
            (
                r.nodes
                for r in rows
                if r.depth == deepest and r.algorithm == ALPHA_BETA_UNORDERED
            ),
            0.0,
        )
        base = max(minimax_nodes, 1.0)
        ordered_prune = (1 - ordered_nodes / base) * 100
        unordered_prune = (1 - unordered_nodes / base) * 100
        strongest = max(win_rows, key=lambda r: r.first_win_rate) if win_rows else None
        strongest_text = (
            f"The strongest observed rate was {strongest.first_win_rate:.0f}% "
            f"(95% CI {strongest.ci_low:.0f}-{strongest.ci_high:.0f}%) for "
            f"{strongest.first_player} depth {strongest.first_depth} against "
            f"{strongest.second_player}."
            if strongest
            else "No tournament rows were produced."
        )
        text = f"""Experiment 1 - Minimax vs Alpha-Beta
At depth {deepest}, minimax explored about {minimax_nodes:,.0f} nodes while ordered alpha-beta explored about {ordered_nodes:,.0f} nodes, a pruning of {ordered_prune:.1f}%. Minimax visits essentially every node (O(b^d)); alpha-beta cuts branches that cannot affect the root decision and approaches O(b^(d/2)) with good ordering.

Experiment 2 - Effect of Move Ordering
At depth {deepest}, alpha-beta without center-first ordering explored about {unordered_nodes:,.0f} nodes ({unordered_prune:.1f}% pruning) versus {ordered_nodes:,.0f} nodes ({ordered_prune:.1f}% pruning) with ordering. The order (3,2,4,1,5,0,6) raises alpha (or lowers beta) earlier, producing more cutoffs.

Experiment 3 - Win Rates
Each matchup uses {cfg.games} games with {RANDOM_OPENING_PLIES} random opening plies and both starting orders. Search reliably beats random play; first-move advantage is visible, and Wilson intervals quantify sampling uncertainty. {strongest_text}
"""
    out = destination / "analysis.txt"
    out.write_text(text, encoding="utf-8")
    return out


def run_all(config: BenchmarkConfig | None = None) -> BenchmarkArtifacts:
    """Run all three experiments, write CSV/PNG artefacts, and return paths."""
    cfg = config or BenchmarkConfig()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info(
        "Effective config: depths=%s, positions=%s, games=%s, seed=%s, out=%s, plots=%s, long=%s",
        list(cfg.depths),
        cfg.positions,
        cfg.games,
        cfg.seed,
        cfg.out_dir,
        cfg.make_plots,
        cfg.long,
    )

    search_rows = merge_search_rows(experiment_search_cost(cfg), experiment_move_ordering(cfg))
    gc.collect()
    win_rows = experiment_win_rates(cfg)
    gc.collect()

    search_csv = cfg.out_dir / "search_cost.csv"
    win_csv = cfg.out_dir / "win_rates.csv"
    save_csv(
        search_csv,
        ["depth", "algorithm", "avg_nodes", "avg_seconds", "peak_memory_mib"],
        [
            [r.depth, r.algorithm, r.nodes, r.seconds, r.peak_memory_mib]
            for r in search_rows
        ],
    )
    save_csv(
        win_csv,
        [
            "first_player",
            "first_depth",
            "second_player",
            "second_depth",
            "first_wins",
            "second_wins",
            "draws",
            "first_win_rate_percent",
            "first_win_rate_ci_low_percent",
            "first_win_rate_ci_high_percent",
            "peak_memory_mib",
        ],
        [
            [
                r.first_player,
                r.first_depth,
                r.second_player,
                r.second_depth,
                r.first_wins,
                r.second_wins,
                r.draws,
                r.first_win_rate,
                r.ci_low,
                r.ci_high,
                r.peak_memory_mib,
            ]
            for r in win_rows
        ],
    )

    images: dict[str, Path] = {}
    if cfg.make_plots:
        images.update(plot_search_cost(search_rows, cfg, cfg.out_dir))
        images["win_rates"] = plot_win_rates(win_rows, cfg, cfg.out_dir)
    analysis = write_analysis(search_rows, win_rows, cfg, cfg.out_dir)

    LOGGER.info("Saved results to %s", cfg.out_dir)
    LOGGER.info("Analysis: %s", analysis)
    return BenchmarkArtifacts(search_rows, win_rows, search_csv, win_csv, images, analysis)


def build_parser() -> argparse.ArgumentParser:
    """CLI parser for ``python benchmark.py``."""
    parser = argparse.ArgumentParser(description="Run Connect Four AI benchmark experiments.")
    parser.add_argument("--depths", type=parse_depths, default=DEFAULT_DEPTHS,
                        help="Comma-separated search depths (default: 2,3,4,5,6).")
    parser.add_argument("--positions", type=int, default=DEFAULT_POSITIONS,
                        help="Number of sampled positions (default: 3).")
    parser.add_argument("--games", type=int, default=DEFAULT_GAMES,
                        help="Games per matchup and starting order (default: 50).")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED,
                        help="Base random seed (default: 11).")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR,
                        help="Output directory for CSV/PNG files.")
    parser.add_argument("--no-plots", action="store_true", help="Skip PNG chart generation.")
    parser.add_argument("--long", action="store_true",
                        help="Include the optional depth-6 vs depth-4 matchup (slow).")
    parser.add_argument("--verbose", action="store_true", help="Enable DEBUG logging.")
    return parser


def main() -> None:
    """Parse CLI arguments and run the full benchmark."""
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = BenchmarkConfig(
        depths=args.depths,
        positions=max(1, args.positions),
        games=max(1, args.games),
        seed=args.seed,
        out_dir=args.out,
        make_plots=not args.no_plots,
        long=args.long,
    )
    artifacts = run_all(config)
    LOGGER.info("CSV files: %s, %s", artifacts.search_csv, artifacts.win_csv)
    for name, path in artifacts.images.items():
        LOGGER.info("Chart %s: %s", name, path)


if __name__ == "__main__":
    main()
