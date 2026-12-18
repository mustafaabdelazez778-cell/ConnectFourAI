# Connect Four AI — Minimax, Alpha-Beta & Streamlit
Play Connect Four against a from-scratch AI, compare search algorithms with reproducible benchmarks, and inspect the results in a browser.
Python 3.10+ · 24 pytest checks (23 passed, 1 skipped) · MIT licensed

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Tests](https://img.shields.io/badge/tests-23%20passed%2C%201%20skipped-brightgreen)
![License: MIT](https://img.shields.io/badge/license-MIT-yellow)

## Overview

Connect Four AI is a university AI-lab project that implements the game, the heuristic, and the search algorithms from scratch — no ready-made game-AI library. It ships a browser UI for playing against the AI, a Strategy-pattern benchmark that measures pruning and win rates, and an automated test suite.

The code lives in [`connect4/`](connect4/). This README is the landing page; for deeper developer documentation see [`connect4/README.md`](connect4/README.md).

## Features

- **Minimax** with fixed-depth search and a domain-specific window heuristic.
- **Alpha-Beta pruning** with center-first move ordering `(3, 2, 4, 1, 5, 0, 6)`.
- **Streamlit UI** — play human-vs-AI or AI-vs-AI, choose algorithm and depth 2-6, see win-line highlighting and per-move nodes/time/score.
- **Benchmark suite** — three reproducible experiments writing CSV tables, PNG charts, and `analysis.txt`.
- **24 tests** — 23 passed, 1 skipped (the skip is an API-compatibility check).
- **Wilson 95% confidence intervals** on tournament win rates.
- **Reproducible RNG** — a fresh seeded generator per matchup (`seed + matchup index`).
- **CLI** — `--depths`, `--positions`, `--games`, `--seed`, `--out`, `--no-plots`, `--long`, `--verbose`.
- **OOP Strategy pattern** — interchangeable agent strategies behind a small ABC.

## Project Structure

```text
ConnectFourAI/
├── README.md                 <- you are here (landing page)
├── LICENSE                   <- MIT
├── .gitignore
├── docs/
│   └── sample-results/       <- committed sample CSVs + chart
├── connect4/                 <- all source code lives here
│   ├── README.md             <- developer-level documentation
│   ├── Report.md             <- written project report
│   ├── DEMO-CHECKLIST.md
│   ├── requirements.txt
│   ├── app.py                <- Streamlit UI
│   ├── benchmark.py          <- experiments + CLI
│   ├── ai.py                 <- Minimax / Alpha-Beta (untouched)
│   ├── game.py               <- board rules (untouched)
│   ├── heuristic.py
│   ├── __init__.py
│   ├── tests/
│   │   ├── test_ai.py
│   │   ├── test_game.py
│   │   └── __init__.py
│   ├── docs/screenshots/     <- UI screenshot notes
│   └── results/              <- generated locally, git-ignored
```

## Quick Start

```powershell
git clone https://github.com/mustafaabdelazez778-cell/ConnectFourAI.git
cd ConnectFourAI/connect4
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`).

## Run Tests

```powershell
cd ConnectFourAI/connect4
python -m pytest tests/ -v
```

Expected: **23 passed, 1 skipped in ~52s**. The skip is the `exact_column_scores` compatibility check, which only runs when the installed `ai.py` exposes that keyword.

## Run Benchmarks

Fast smoke run (seconds):

```powershell
cd ConnectFourAI/connect4
python benchmark.py --depths 2,3 --positions 2 --games 4 --no-plots
```

Full default run:

```powershell
python benchmark.py
```

Optional deeper/verbose run:

```powershell
python benchmark.py --long --verbose
```

`--long` adds the depth-6 vs depth-4 matchup (slow); `--verbose` enables DEBUG logging. Outputs go to `connect4/results/` and are regenerated on every run.

## Key Results

Source: [`connect4/results/search_cost.csv`](connect4/results/search_cost.csv). These figures come from the reduced smoke configuration (`--depths 2,3 --positions 2 --games 4`), not the full 50-game run.

| Depth | Algorithm | Avg nodes | Avg seconds |
|---:|---|---:|---:|
| 2 | minimax | 56.0 | 0.3691 |
| 2 | alpha-beta | 27.5 | 0.1821 |
| 2 | alpha-beta-unordered | 33.5 | 0.2870 |
| 3 | minimax | 399.0 | 1.9890 |
| 3 | alpha-beta | 161.0 | 0.6605 |
| 3 | alpha-beta-unordered | 170.5 | 0.6622 |

At depth 3, ordered Alpha-Beta visits 161 nodes versus 399 for Minimax — about 60% fewer. Committed sample output is in [`docs/sample-results/`](docs/sample-results/).

## Engineering Highlights

- OOP + Strategy pattern: `AgentStrategy` ABC with `RandomAgent`, `MinimaxAgent`, `AlphaBetaAgent`, `AlphaBetaUnorderedAgent`.
- Dataclasses for `Agent`, `BenchmarkConfig`, `Matchup`, result rows and artifacts.
- Minimax/Alpha-Beta disagreement raises `AssertionError(position index, depth)` instead of logging a warning.
- Fresh `random.Random(seed + matchup_index)` per matchup, so results never depend on execution order.
- Wilson 95% intervals written to CSV and drawn as error bars in `win_rates.png`.
- `tracemalloc` peak-memory column appended to both CSVs.
- `logging` with `--verbose` replaces `print`; `gc.collect()` and `plt.close(fig)` keep runs clean.
- `argparse` CLI plus an effective-config log line for reproducible experiments.

## Documentation

- [Written project report](connect4/Report.md)
- [Demo checklist](connect4/DEMO-CHECKLIST.md)
- [Developer documentation](connect4/README.md)
- [Screenshots](connect4/docs/screenshots/)
- [Sample benchmark output](docs/sample-results/)

Generated files under `connect4/results/` are intentionally ignored by Git; run the benchmark to recreate them.

## Team

- **Mustafa Abdelazez** — [GitHub profile](https://github.com/mustafaabdelazez778-cell)
- *Add teammate names and IDs here before submission if this is a group project.*

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Mustafa Abdelazez.
