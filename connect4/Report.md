# CONNECT FOUR AI — MINIMAX AND ALPHA-BETA PRUNING

## Artificial Intelligence Lab — Practical Project Report

---

### Cover page

**Course:** Artificial Intelligence Lab (CS, Level 4)  
**Institution:** Thebes Academy  
**Academic year:** 2026–2027, First Semester  
**Project title:** Connect Four AI — Minimax and Alpha-Beta Pruning  
**Student names:** Mustafa Abdelazez, **[Name 2]**, **[Name 3]**  
**Student IDs:** **[ID 1]**, **[ID 2]**, **[ID 3]**  
**Submission date:** **[DD/MM/2026]**  
**Tools:** Python 3.12, Streamlit, Matplotlib, pytest

---

## 1. Abstract

This project implements a complete Connect Four game and an artificial opponent based on game-tree search. The game logic is written from scratch in Python without using any ready-made game-AI library. Two search algorithms are implemented: plain Minimax and Alpha-Beta Pruning with center-first move ordering. A domain-specific heuristic evaluates non-terminal board states by counting dangerous four-cell windows, rewarding center control, and penalising unblocked opponent threats. A Streamlit interface allows a human to play against the AI, select the algorithm and search depth (1–8), and observe the number of explored nodes, thinking time, and evaluation score after every AI move. Experiments compare the two algorithms at depths 2–6, measure the effect of move ordering, and report win rates against a weaker AI and a random player. Results show that alpha-beta explores dramatically fewer nodes than minimax, with further improvement from move ordering, while the tournament confirms a strong first-player advantage and 100% wins over random play. The project demonstrates core AI concepts: adversarial search, evaluation functions, pruning, and empirical evaluation.

---

## 2. Introduction and problem definition

Connect Four is a two-player, perfect-information, zero-sum game played on a 6×7 grid. Players alternate by dropping a disc into a column; the disc falls to the lowest empty row. The first player to connect four discs horizontally, vertically, or diagonally wins. If the board fills without a winner, the game is a draw.

The problem addressed in this project is to build an AI agent that chooses strong moves without any external game-AI library, and to compare two fundamental search strategies. The agent must:

1. represent the board and enforce all game rules;
2. generate legal moves efficiently;
3. evaluate non-terminal positions using a heuristic;
4. search the game tree with Minimax and Alpha-Beta Pruning;
5. provide an interactive interface and empirical evidence of performance.

The project satisfies the course requirements: Python implementation, selected AI technique (game searching), simple Streamlit UI, and evaluation with explanation of results.

---

## 3. Background

### 3.1 Game-tree search

A game tree represents all possible sequences of moves. Each node is a board state, each edge is a legal move, and leaf nodes are evaluated when the search depth limit is reached or the game ends. For Connect Four the branching factor is at most 7, so a full tree of depth *d* contains up to O(7^d) nodes. Exhaustive search to the end of the game is infeasible (the game tree has about 10^14 nodes), so practical agents use a depth limit and a heuristic evaluation function.

### 3.2 Minimax

Minimax assumes the opponent plays optimally. The MAX player tries to maximise the evaluation score; the MIN player tries to minimise it. The value of a node is:

```
value(s) = max value(child)      if MAX to move
value(s) = min value(child)      if MIN to move
```

**Pseudocode:**

```
function MINIMAX(state, depth, maximizing):
    if terminal(state) or depth == 0:
        return EVALUATE(state)

    if maximizing:
        best = -INFINITY
        for each child in successors(state):
            best = max(best, MINIMAX(child, depth-1, false))
    else:
        best = +INFINITY
        for each child in successors(state):
            best = min(best, MINIMAX(child, depth-1, true))
    return best
```

Minimax visits essentially every node in the limited tree; its time complexity is O(b^d), where *b* is the branching factor and *d* is the depth.

### 3.3 Alpha-Beta Pruning

Alpha-beta carries two bounds down the recursion:

- **alpha**: best value found so far for MAX;
- **beta**: best value found so far for MIN.

If `alpha >= beta`, the current branch cannot influence the final decision and is cut off.

**Pseudocode:**

```
function ALPHABETA(state, depth, alpha, beta, maximizing):
    if terminal(state) or depth == 0:
        return EVALUATE(state)

    if maximizing:
        best = -INFINITY
        for each child in SUCCESSORS_ORDERED(state):
            best = max(best, ALPHABETA(child, depth-1, alpha, beta, false))
            alpha = max(alpha, best)
            if alpha >= beta: break       # beta cutoff
    else:
        best = +INFINITY
        for each child in SUCCESSORS_ORDERED(state):
            best = min(best, ALPHABETA(child, depth-1, alpha, beta, true))
            beta = min(beta, best)
            if alpha >= beta: break       # alpha cutoff
    return best
```

**Worked example (small tree).** At a MIN node the first child returns 4, so `beta = 4`. When exploring the next MAX child, its first grandchild returns 6. Since MAX will return at least 6 and MIN already has 4 available, MIN will never choose this branch. The remaining grandchildren are pruned. With ideal move ordering the effective branching factor falls from *b* to roughly √b, giving best-case time near O(b^(d/2)).

### 3.4 Move ordering

Ordering children before search is critical because cutoffs happen earlier when good moves are examined first. In Connect Four, the centre column participates in the largest number of winning lines, so this project examines columns in the order 3, 2, 4, 1, 5, 0, 6.

---

## 4. System design

### 4.1 Architecture

The program is a layered modular application:

```
[ Streamlit UI: app.py ]
        |
        v
[ Search API: ai.py ] ---> [ Heuristic: heuristic.py ]
        |                          |
        v                          v
[ Board rules: game.py ] <--- Board state
        |
        v
[ benchmark.py ] --> CSV + PNG charts + analysis.txt
```

- **game.py** owns state, rules, legal moves, and terminal detection. No UI or search logic.
- **heuristic.py** receives a board and returns a score; it knows nothing about search.
- **ai.py** implements `choose_move(board, player, depth, algorithm)`. It calls the board and heuristic modules and records node count and elapsed time.
- **app.py** handles session state and rendering only.
- **benchmark.py** imports the same AI functions to guarantee that experiments measure the code used by the UI.

### 4.2 File structure

```
connect4/
  game.py
  heuristic.py
  ai.py
  benchmark.py
  app.py
  tests/test_game.py
  tests/test_ai.py
  requirements.txt
  README.md
  Report.md
  results/            (created by benchmark.py)
```

### 4.3 Data structures

- The board is `list[list[int]]`, 6 rows × 7 columns. Values: `0` empty, `1` red, `-1` yellow.
- Moves are stored as a list of column indices. `undo_move(col)` removes the last piece, which makes recursive search cheap (no full board copying at every node).
- `last_move` stores `(row, col)` and enables a fast win check that examines only lines passing through the most recent piece (constant time instead of scanning all 69 windows).
- All 69 four-cell windows are precomputed once at import time for the heuristic.

---

## 5. Implementation details

### 5.1 Game rules (`game.py`)

`Board.drop_piece(col, player)` validates the column, finds the lowest empty row, places the piece, and records history. `winning_line(player)` scans four directions (horizontal, vertical, and both diagonals). `is_draw()` checks that the board is full and no player has won. `copy()` is available for analysis helpers.

### 5.2 Heuristic design (`heuristic.py`)

The evaluation is from the moving player's perspective:

```
score = (3 * THREE + 2 * TWO + center) - 1.15 * (opp_3 * THREE + opp_2 * TWO)
```

| Weight | Value | Meaning |
|---|---:|---|
| `THREE_WEIGHT` | 50 | A window with 3 own discs and 1 empty is an immediate threat: one move from a win. High weight makes the AI create and block such threats. |
| `TWO_WEIGHT` | 10 | A window with 2 own discs and 2 empties represents future potential. It is useful but much weaker than a near-win. |
| `CENTER_WEIGHT` | 6 | Each own disc in the centre column. The centre belongs to the largest number of windows, so it improves both attack and defence. |
| `BLOCK_WEIGHT` | 1.15 | Multiplies the opponent's window score. Slightly above 1 makes blocking a threat marginally more valuable than building an equivalent threat. |
| `WIN_SCORE` | 1,000,000 | Exact terminal win. Dominates every heuristic score so deeper search always prefers an actual win. |
| `LOSS_SCORE` | -1,000,000 | Exact terminal loss. Search prefers the slowest loss via `depth` adjustment. |

### 5.3 Minimax and alpha-beta (`ai.py`)

Both algorithms share `_terminal_score`, which returns exact win/loss/draw values and otherwise evaluates the leaf. The public function `choose_move(...)` selects the algorithm and returns `SearchStats` containing `nodes`, `elapsed`, `score`, and `best_move`.

Move ordering for alpha-beta uses the centre-first tuple `(3, 2, 4, 1, 5, 0, 6)`. The same ordering is applied at the root for both algorithms so comparisons focus on pruning rather than tie-breaking differences.

### 5.4 Node counting and timing

`Searcher.nodes` is incremented at every recursive call. `time.perf_counter()` wraps the search. These measurements are reported in the UI and averaged in the benchmark.

---

## 6. User interface description

The Streamlit app (`app.py`) provides:

- board rendering with coloured circles: red = human, yellow = AI;
- purple border for the last move and dark border for the winning four cells;
- buttons labelled with column numbers and disabled for full columns;
- sidebar controls: who starts, algorithm (`minimax` / `alpha-beta`), depth slider (1–8), restart button;
- after every AI move: algorithm, depth, nodes explored, thinking time, evaluation score;
- bonus controls: AI vs AI mode and a column-score toggle.

Screenshots to insert here:

- **[SCREENSHOT 1: Main UI, human to move, initial board]**
- **[SCREENSHOT 2: After an AI move showing statistics panel]**
- **[SCREENSHOT 3: Winning board with four highlighted cells]**
- **[SCREENSHOT 4: AI vs AI mode or column-score toggle]**

---

## 7. Experiments and results

`benchmark.py` runs three experiments and writes CSV, PNG, and analysis files into `connect4/results/`.

### Experiment 1 — Search cost: Minimax vs Alpha-Beta

Measured at depths 2–6, averaged over three deterministic mid-game positions.

| Depth | Minimax nodes | Alpha-Beta (ordered) nodes | Alpha-Beta (unordered) nodes | Minimax time (s) | Alpha-Beta time (s) |
|---:|---:|---:|---:|---:|---:|
| 2 | 56 | 20 | 32 | 0.035 | 0.007 |
| 3 | 399 | 127 | 145 | 0.233 | 0.064 |
| 4 | 2,800 | 226 | 401 | 1.657 | 0.104 |
| 5 | 19,606 | 1,112 | 1,542 | 12.438 | 0.736 |
| 6 | 135,879 | 2,500 | 4,631 | 74.737 | 0.888 |

**[CHART 1: search_cost.png — nodes and time vs depth]**

Pruning percentage at depth 6: ordered alpha-beta ≈ **98.2%**, unordered ≈ **96.6%**.

**[CHART 2: pruning_percentage.png]**

**Analysis.** Minimax grows close to O(7^d), so node counts and time rise sharply with depth. Alpha-beta cuts branches that cannot change the final minimax value. With centre-first ordering, strong moves are considered early, alpha/beta bounds tighten quickly, and many later branches are skipped. The best-case complexity approaches O(b^(d/2)); the measured gap at depth 6 is close to two orders of magnitude in nodes.

### Experiment 2 — Effect of move ordering

At depth 6, unordered alpha-beta explored 4,631 nodes versus 2,500 with ordering — a further ~46% reduction relative to unordered search.

**Analysis.** Column 3 participates in the most potential wins; examining it first usually produces a high score early at MAX nodes (raising alpha) or a low score early at MIN nodes (lowering beta). Earlier bound updates cause earlier cutoffs. Without ordering, the algorithm often explores weak moves first and delays pruning. Ordering itself costs almost nothing here (a fixed tuple lookup), so the benefit is essentially free.

### Experiment 3 — Win rates

Fifty games per matchup, both starting orders, with a random first move to diversify games.

| Matchup (named strategy vs opponent) | Named strategy moves | Named wins | Opponent wins | Draws | Named win rate |
|---|---|---:|---:|---:|---:|
| Alpha-Beta d2 vs Minimax d2 | RED (first) | 41 | 9 | 0 | 82% |
| Alpha-Beta d2 vs Minimax d2 | YELLOW (second) | 6 | 44 | 0 | 12% |
| Alpha-Beta d3 vs Minimax d2 | RED (first) | 30 | 20 | 0 | 60% |
| Alpha-Beta d3 vs Minimax d2 | YELLOW (second) | 13 | 37 | 0 | 26% |
| Alpha-Beta d3 vs Alpha-Beta d2 | RED (first) | 30 | 20 | 0 | 60% |
| Alpha-Beta d3 vs Alpha-Beta d2 | YELLOW (second) | 15 | 35 | 0 | 30% |
| Alpha-Beta d2 vs Random | RED (first) | 50 | 0 | 0 | 100% |
| Alpha-Beta d2 vs Random | YELLOW (second) | 50 | 0 | 0 | 100% |
| Alpha-Beta d3 vs Random | RED (first) | 50 | 0 | 0 | 100% |
| Alpha-Beta d3 vs Random | YELLOW (second) | 50 | 0 | 0 | 100% |

Note: every game begins with one random RED move to diversify positions. Therefore the “YELLOW (second)” rows still contain that initial RED piece, which is a small extra advantage for the opponent.

**[CHART 3: win_rates.png]**

**Analysis.** Both Alpha-Beta depths beat the random player in 100% of the 50 games, confirming that even shallow search is far stronger than random play. Against Minimax depth 2, Alpha-Beta depth 2 won 82% when moving first but only 12% when moving second; the same pattern appears in the other matchups (60% first vs 26%/30% second). This shows a strong first-player advantage in Connect Four, consistent with the known theoretical result that RED can force a win with perfect play. The depth-3 player did not beat depth 2 by a large margin in this small sample, because the random opening move and the first-move advantage dominate; a larger tournament would give a cleaner depth comparison. Random play has no threat detection and loses every game against either search depth.

---

## 8. Challenges and limitations

1. **Combinatorial explosion.** Plain minimax at depth 6 already explores more than 100,000 nodes per position; depth 8 is only practical with alpha-beta.
2. **Heuristic imperfection.** Window counting does not recognise all tactical patterns (e.g. double threats at odd/even rows). A deeper search often compensates, but the evaluation is still an approximation.
3. **Streamlit responsiveness.** Long searches can block the UI. The project uses `st.session_state` correctly and computes one move per rerun; iterative deepening with a time budget would improve responsiveness further.
4. **Project constraints.** No ready-made game-AI libraries were used; only Streamlit (UI) and Matplotlib (charts) are external dependencies.
5. **No official rubric file was supplied**, so assumptions (board visualisation, experiment sizes, report structure) follow the project brief and standard AI-lab expectations.

---

## 9. Conclusion and future work

The project delivered a complete, tested Connect Four implementation with two game-search algorithms, an explained heuristic, an interactive Streamlit UI, and reproducible experiments. Measurements confirm the theoretical complexity difference: alpha-beta with move ordering prunes the vast majority of nodes and allows deeper, stronger play at the same time budget.

Future improvements:

- **Iterative deepening**: search depths 1..N in sequence and stop at a time limit; reuses shallower results for move ordering.
- **Transposition tables**: cache evaluated board states using a Zobrist hash to avoid re-searching transpositions.
- **Better evaluation**: detect "odd/even" threats and forced-win squares specific to Connect Four.
- **Health check**: use a known solver or tablebase for perfect play as a baseline.
- **UI enhancements**: animate drops, show a move history list, and export game logs.

---

## 10. References

1. Russell, S. & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4th ed.), Chapter 5: Adversarial Search.
2. Korf, R. E. (1980). Artificial intelligence search techniques applied to Connect-Four. *1990 AAAI proceedings* (retrospective).
3. Allis, L. V. (1988). *A Knowledge-Based Approach of Connect-Four*. PhD thesis, Vrije Universiteit Amsterdam.
4. Streamlit documentation — https://docs.streamlit.io/
5. Matplotlib documentation — https://matplotlib.org/
6. Python documentation — https://docs.python.org/3/

---

## 11. Appendix — Full source code

> The complete source code is submitted in the project folder: `game.py`, `heuristic.py`, `ai.py`, `benchmark.py`, `app.py`, `tests/test_game.py`, `tests/test_ai.py`, `requirements.txt`, `README.md`. The code is also included in full in the answer accompanying this report.
