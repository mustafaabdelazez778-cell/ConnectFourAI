"""Streamlit UI for the Connect Four AI project.

Run from the project root or from inside ``connect4/``::

    streamlit run app.py
    streamlit run connect4/app.py

The first tab plays against the AI, the second tab runs the benchmark and
shows its CSV tables and PNG charts, and the third tab explains the algorithms.
"""

from __future__ import annotations

import inspect
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import streamlit as st

# Support both flat execution (streamlit run app.py) and package execution.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from connect4 import benchmark as benchmark_module
    from connect4.ai import choose_move
    from connect4.game import COLS, ROWS, RED, YELLOW, Board, opponent
except ModuleNotFoundError:  # pragma: no cover - flat-layout fallback
    import benchmark as benchmark_module
    from ai import choose_move
    from game import COLS, ROWS, RED, YELLOW, Board, opponent


_SUPPORTS_EXACT = "exact_column_scores" in inspect.signature(choose_move).parameters

st.set_page_config(page_title="Connect Four AI", page_icon="🎯", layout="centered")

CELL_SIZE = 52
RED_COLOR = "#e74c3c"
YELLOW_COLOR = "#f1c40f"
EMPTY_COLOR = "#ecf0f1"


def _ai_search(
    board: Board,
    player: int,
    depth: int,
    algorithm: str,
    *,
    use_ordering: bool = True,
    exact: bool = False,
) -> Any:
    """Compatibility wrapper for the two supported choose_move signatures."""
    kwargs: dict[str, Any] = {"use_ordering": use_ordering}
    if _SUPPORTS_EXACT:
        kwargs["exact_column_scores"] = exact
    return choose_move(board, player, depth, algorithm, **kwargs)


def _elapsed_of(stats: Any) -> float:
    """Return thinking time from either SearchStats API."""
    value = getattr(stats, "elapsed_seconds", None)
    if value is None:
        value = getattr(stats, "elapsed", 0.0)
    return float(value)


def _parse_depths(text: str) -> tuple[int, ...]:
    depths = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not depths or any(d < 1 for d in depths):
        raise ValueError("Enter positive depths separated by commas, e.g. 2,3,4,5,6.")
    return depths


def reset_game(start: str, algorithm: str, depth: int, mode: str) -> None:
    """Create a fresh game in st.session_state."""
    human = RED if start == "Human (Red) starts" else YELLOW
    st.session_state.board = Board()
    st.session_state.human = human
    st.session_state.ai = opponent(human)
    st.session_state.current = RED
    st.session_state.winner = None
    st.session_state.win_cells = ()
    st.session_state.last_stats = None
    st.session_state.move_info = None
    st.session_state.settings = (algorithm, depth, start, mode)
    st.session_state.status = (
        "Your turn — click a column."
        if human == RED
        else "AI starts — thinking…"
    )


def _finish_or_continue() -> None:
    """Detect a terminal position after a move and update session state."""
    board: Board = st.session_state.board
    for player in (RED, YELLOW):
        line = board.winning_line(player)
        if line is not None:
            st.session_state.winner = player
            st.session_state.win_cells = line.cells
            label = "You win!" if player == st.session_state.human else "AI wins!"
            st.session_state.status = f"🏆 {label} — four in a row."
            return
    if board.is_draw():
        st.session_state.winner = 0
        st.session_state.win_cells = ()
        st.session_state.status = "🤝 Draw — the board is full."
        return
    st.session_state.status = (
        "Your turn — click a column."
        if st.session_state.current == st.session_state.human
        else "AI thinking…"
    )


def ai_move(player: int | None = None) -> None:
    """Compute and apply one AI move, storing search statistics for display."""
    board: Board = st.session_state.board
    mover = player if player is not None else st.session_state.ai
    algorithm = st.session_state.settings[0]
    depth = st.session_state.settings[1]
    stats = _ai_search(board, mover, depth, algorithm, use_ordering=True, exact=False)
    if stats.best_move is None:
        return
    board.drop_piece(stats.best_move, mover)
    st.session_state.last_stats = stats
    st.session_state.move_info = {"algorithm": algorithm, "depth": depth, "player": mover}
    st.session_state.current = opponent(mover)
    _finish_or_continue()


def play_column(col: int) -> None:
    """Human click handler; ignored when the game is over or column is full."""
    board: Board = st.session_state.board
    if st.session_state.winner is not None or not board.is_valid_move(col):
        return
    player = st.session_state.current
    board.drop_piece(col, player)
    st.session_state.current = opponent(player)
    _finish_or_continue()


def render_board(board: Board) -> None:
    """Draw the 6x7 grid with coloured discs and win/last-move highlights."""
    win_cells = set(st.session_state.get("win_cells") or ())
    last = board.last_move

    header = st.columns(COLS)
    for col, holder in enumerate(header):
        holder.markdown(
            f"<div style='text-align:center;font-weight:700;'>{col + 1}</div>",
            unsafe_allow_html=True,
        )

    for row in range(ROWS):
        cells = st.columns(COLS)
        for col, holder in enumerate(cells):
            value = board.piece_at(row, col)
            if value == RED:
                color, label = RED_COLOR, "R"
            elif value == YELLOW:
                color, label = YELLOW_COLOR, "Y"
            else:
                color, label = EMPTY_COLOR, ""
            border = "4px solid #2c3e50" if (row, col) in win_cells else "2px solid #d0d3d4"
            if last == (row, col):
                border = "4px solid #8e44ad"
            holder.markdown(
                f"""
                <div style="
                    width:{CELL_SIZE}px;height:{CELL_SIZE}px;border-radius:50%;
                    background:{color};border:{border};
                    display:flex;align-items:center;justify-content:center;
                    color:#2c3e50;font-weight:bold;margin:auto;">
                    {label}
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.caption("R = Red • Y = Yellow • purple border = last move • dark border = winning four")


def compute_column_scores(
    board: Board, player: int, depth: int, algorithm: str
) -> dict[int, int]:
    """Evaluate every legal column by searching the resulting child board."""
    scores: dict[int, int] = {}
    for col in board.legal_moves():
        child = board.copy()
        child.drop_piece(col, player)
        stats = _ai_search(child, player, max(1, depth - 1), algorithm, use_ordering=True)
        scores[col] = stats.score
    return scores


with st.sidebar:
    st.header("Game settings")
    start_choice = st.selectbox("Who starts?", ("Human (Red) starts", "AI starts"))
    algorithm = st.selectbox("AI algorithm", ("minimax", "alpha-beta"))
    depth = st.slider("Search depth", 2, 6, 4)
    mode = st.radio("Mode", ("Human vs AI", "AI vs AI (bonus)"))
    show_scores = st.checkbox("Show column scores (bonus)", value=False)
    st.caption("Changing a setting restarts the game.")
    if st.button("Restart game", type="primary"):
        reset_game(start_choice, algorithm, depth, mode)
        st.rerun()

tab_game, tab_benchmark, tab_about = st.tabs(["🎮 Play", "📊 Benchmark", "ℹ️ About"])

with tab_game:
    st.subheader("Connect Four — Minimax vs Alpha-Beta")
    settings = (algorithm, depth, start_choice, mode)
    if "board" not in st.session_state or st.session_state.get("settings") != settings:
        reset_game(start_choice, algorithm, depth, mode)
        if st.session_state.current == st.session_state.ai:
            ai_move()
        st.rerun()

    if st.session_state.winner is None:
        if mode == "AI vs AI":
            guard = 0
            while st.session_state.winner is None and guard < 100:
                ai_move(st.session_state.current)
                guard += 1
            st.rerun()
        elif st.session_state.current == st.session_state.ai:
            ai_move()
            st.rerun()

    if st.session_state.winner is not None:
        winner = st.session_state.winner
        if winner == 0:
            st.info("🤝 Draw — the board is full. Restart to play again.")
        else:
            label = "You win!" if winner == st.session_state.human else "AI wins!"
            st.success(f"🏆 {label} — four in a row. Restart to play again.")
    else:
        st.write(st.session_state.status)

    render_board(st.session_state.board)

    drop_cols = st.columns(COLS)
    for col, holder in enumerate(drop_cols):
        valid = st.session_state.board.is_valid_move(col) and st.session_state.winner is None
        holder.button(
            "▼" if valid else "—",
            key=f"drop-{col}",
            disabled=not valid,
            on_click=play_column,
            args=(col,),
        )

    st.subheader("AI move statistics")
    stats = st.session_state.get("last_stats")
    if stats is None:
        st.info("Make a move to see algorithm, depth, nodes, time and score.")
    else:
        info = st.session_state.get("move_info") or {}
        metric_cols = st.columns(4)
        metric_cols[0].metric("Algorithm", info.get("algorithm", algorithm))
        metric_cols[1].metric("Depth", info.get("depth", depth))
        metric_cols[2].metric("Nodes visited", f"{stats.nodes:,}")
        metric_cols[3].metric("Thinking time", f"{_elapsed_of(stats):.4f} s")
        st.write(f"**Evaluation score:** {stats.score} (positive favours the player who moved)")

    if show_scores and st.session_state.winner is None:
        with st.expander("Column scores (from the AI's point of view)"):
            scores = compute_column_scores(
                st.session_state.board, st.session_state.ai, depth, algorithm
            )
            for col, value in scores.items():
                st.write(f"Column {col + 1}: {value}")


with tab_benchmark:
    st.subheader("Run the benchmark from the UI")
    st.caption(
        "Uses the same experiments as benchmark.py: search cost, move-ordering "
        "effect, and a Wilson-CI win-rate tournament with 4-ply random openings."
    )
    config_cols = st.columns(3)
    depths_text = config_cols[0].text_input("Depths (comma list)", "2,3,4,5,6")
    positions = config_cols[1].number_input("Sampled positions", 1, 10, 3)
    games = config_cols[2].number_input("Games per matchup", 10, 200, 50)

    if st.button("Run benchmark", type="primary"):
        try:
            cfg = benchmark_module.BenchmarkConfig(
                depths=_parse_depths(depths_text),
                positions=int(positions),
                games=int(games),
                seed=11,
                out_dir=benchmark_module.RESULTS_DIR,
                make_plots=True,
            )
        except ValueError as exc:
            st.error(str(exc))
        else:
            with st.spinner("Running experiments — this can take a few minutes…"):
                artifacts = benchmark_module.run_all(cfg)
            st.session_state.benchmark_artifacts = artifacts
            st.success("Benchmark complete — CSV tables and charts are below.")

    artifacts = st.session_state.get("benchmark_artifacts")
    if artifacts is None:
        st.info("Press **Run benchmark** to generate results.")
    else:
        st.subheader("Search cost (CSV)")
        st.table([asdict(row) for row in artifacts.search_rows])
        st.subheader("Win rates (CSV)")
        st.table([asdict(row) for row in artifacts.win_rows])
        for key, path in artifacts.images.items():
            if Path(path).exists():
                st.image(str(path), caption=key.replace("_", " ").title())
        st.caption(
            f"CSV files: `{artifacts.search_csv}`, `{artifacts.win_csv}` • "
            f"Analysis: `{artifacts.analysis}`"
        )


with tab_about:
    st.subheader("About this project")
    st.markdown(
        """
        **Minimax** searches the full game tree to a fixed depth. MAX (the
        player to move at the root) chooses the highest child value; MIN chooses
        the lowest. Because Connect Four has about 7 legal moves per turn, the
        tree grows roughly as O(b^d), so deeper search becomes expensive.

        **Alpha-Beta Pruning** carries two bounds, alpha and beta. Once a branch
        is proven worse than an already examined alternative, the remaining
        siblings are skipped. The result is identical to Minimax, but the node
        count drops substantially — ideally toward O(b^(d/2)).

        **Move ordering** decides which child is searched first. This project
        uses the fixed center-first order `(3, 2, 4, 1, 5, 0, 6)` because center
        columns participate in the most winning lines. Good early moves raise
        alpha (or lower beta) sooner, which produces more cutoffs.

        **Evaluation** scores 4-cell windows: three-in-a-row with one empty,
        two-in-a-row with two empties, center control, and opponent blocking.
        Terminal wins use ±1,000,000 adjusted by depth, so quicker wins and
        slower losses are preferred.

        **exact_column_scores**: the UI and normal gameplay keep this disabled
        (when the API exposes it) so alpha/beta bounds remain active and the
        reported node counts reflect realistic pruning. Verification experiments
        request exact root scores so Minimax and Alpha-Beta can be compared
        fairly.
        """
    )
    st.caption("Thebes Academy • AI Lab Project • Python + Streamlit")
