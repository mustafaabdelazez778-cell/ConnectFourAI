# Connect Four AI — Thebes Academy AI Lab Project

## Overview

A complete university-level Connect Four project in Python. The AI uses
**Minimax** and **Alpha-Beta Pruning** implemented from scratch, with a fixed
center-first move ordering `(3, 2, 4, 1, 5, 0, 6)`, a window-based evaluation
function, a node counter and a thinking-time timer. A Streamlit app lets a
human play against the AI, run the benchmark from the browser, and read a short
explanation of the algorithms. A pytest suite verifies rules, search agreement,
pruning, ordering, and terminal detection.

## Project Structure

```text
ConnectFourAI/
  connect4/
    game.py            Board rules, legal moves, drop/undo, win/draw detection
    heuristic.py       Window evaluation and terminal score constants
    ai.py              Minimax, Alpha-Beta, ordering, node counter, timer
    benchmark.py       Three experiments; writes CSV + PNG + analysis.txt
    app.py             Streamlit UI: Play / Benchmark / About
    tests/
      test_game.py     Board-rule and heuristic tests
      test_ai.py       Search correctness and performance tests
    requirements.txt   Pinned dependencies
    README.md          This file
    Report.md          Written report (separate deliverable)
    results/           Generated CSV/PNG artefacts (created by benchmark.py)
```

## Setup

Python 3.10+ is required (`int | None` syntax is used).

PowerShell:

```powershell
cd "C:\Users\DELL\Documents\Default Project\ConnectFourAI"
py -m pip install -r connect4/requirements.txt
```

Git Bash:

```bash
cd "/c/Users/DELL/Documents/Default Project/ConnectFourAI"
python -m pip install -r connect4/requirements.txt
```

## Run UI

From inside `connect4/`:

```powershell
cd "C:\Users\DELL\Documents\Default Project\ConnectFourAI\connect4"
py -m streamlit run app.py
```

Or from the project root:

```powershell
py -m streamlit run connect4/app.py
```

Open the URL shown by Streamlit (usually `http://localhost:8501`). The **Play**
tab lets you choose the algorithm, depth (2–6), who starts, and optionally
shows column scores. After every AI move it displays nodes visited, thinking
time, and the evaluation score. The **Benchmark** tab runs the experiments and
renders the CSV tables and PNG charts inline. The **About** tab summarises the
theory.

## Run Benchmarks

```powershell
cd "C:\Users\DELL\Documents\Default Project\ConnectFourAI\connect4"
py benchmark.py
```

CLI options:

```text
--depths 2,3,4,5,6   comma-separated search depths
--positions 3        number of sampled midgame positions
--games 50           games per matchup and starting order
--seed 11            base RNG seed (each matchup uses seed + index)
--out DIR            output directory (default: connect4/results)
--no-plots           skip PNG charts
--long               add the optional depth-6 vs depth-4 matchup
--verbose            DEBUG logging
```

Example:

```bash
python benchmark.py --depths 2,3,4 --games 20 --no-plots --verbose
```

Outputs in `connect4/results/`:

- `search_cost.csv` — original columns `depth, algorithm, avg_nodes,
  avg_seconds` plus appended `peak_memory_mib`
- `win_rates.csv` — original eight columns plus Wilson 95% interval columns and
  `peak_memory_mib`
- `search_cost.png`, `pruning_percentage.png`, `win_rates.png`
- `analysis.txt` — short interpretation of the three experiments

## Run Tests

```powershell
cd "C:\Users\DELL\Documents\Default Project\ConnectFourAI\connect4"
py -m pytest tests/ -v
```

Coverage includes: horizontal/vertical/both diagonal wins, fast win check vs
full scan, full-board draw, invalid/full column, undo correctness, legal moves,
empty-board evaluation, Minimax/Alpha-Beta score and move agreement at depths
2–4, immediate win, immediate block, fewer nodes for Alpha-Beta, fewer nodes
with move ordering, exact column scores (when the API supports it), and
`best_move=None` on a full board.

## Results Interpretation

- **`avg_nodes`**: Minimax grows exponentially with depth. Alpha-Beta visits
  far fewer nodes because alpha/beta cutoffs prune branches that cannot change
  the root decision.
- **`avg_seconds`**: Should follow the node count closely. It is the measured
  thinking time per search, in seconds.
- **`pruning_percentage.png`**: `(1 - alpha_beta_nodes / minimax_nodes) * 100`
  at the deepest tested depth. Higher is better.
- **`alpha-beta-unordered` rows**: Compare with ordered Alpha-Beta. The
  center-first order usually produces earlier cutoffs, hence fewer nodes at the
  same score.
- **`first_win_rate_percent`**: Win rate of the named strategy. The Wilson
  interval shows uncertainty; wider intervals mean a larger sample is needed.
- **`peak_memory_mib`**: Peak traced allocation for the experiment, useful for
  discussing algorithmic resource use.

## Limitations

- Depth is fixed; iterative deepening and transposition tables are not used.
- The heuristic is an estimate, not a solved Connect Four evaluator; it can
  misrank long tactical sequences beyond the search horizon.
- Tournaments use random 4-ply openings, so results are statistical rather than
  a proof of optimal play. The depth-6 matchup is gated behind `--long` because
  it is slow.
- The Streamlit benchmark tab runs synchronously and will block the app while
  a long benchmark is in progress.
- Compatibility note: `benchmark.py`, `app.py` and the tests detect whether
  `ai.py` exposes `exact_column_scores`/`elapsed_seconds` or the older
  `use_ordering`/`elapsed` API. No changes were made to `ai.py` or `game.py`.

## Team

Thebes Academy — AI Lab Project, 2026–2027. Add your team member names here
before submission.
