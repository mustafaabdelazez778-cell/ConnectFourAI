# Demo video / screenshot checklist

Use this checklist when recording the submission demo or taking screenshots for the report.

## Before recording
- [ ] `py -m pip install -r connect4/requirements.txt`
- [ ] `py -m pytest -q connect4/tests` passes (12 tests).
- [ ] `py -m connect4.benchmark` completes and `connect4/results/` contains CSV, PNG, and `analysis.txt`.
- [ ] Browser tab is clean (no other tabs/notifications).
- [ ] Streamlit starts: `py -m streamlit run connect4/app.py`.

## Screenshots (insert into report Section 6)
- [ ] **S1 — Initial board:** human starts, empty 6×7 grid, sidebar visible.
- [ ] **S2 — After AI move:** statistics panel shows algorithm, depth, nodes, time, evaluation score.
- [ ] **S3 — Winning board:** four red or yellow circles outlined with dark winning border; last move has purple border.
- [ ] **S4 — Bonus features:** AI vs AI running, or column-score toggle expanded.

## Demo video (2–4 minutes)
- [ ] Show folder structure / README briefly.
- [ ] Run `pytest` and show “12 passed”.
- [ ] Open the Streamlit app; explain sidebar controls.
- [ ] Play as human at default depth 4 with alpha-beta; make 3–4 moves.
- [ ] Point to the stats after an AI move and explain nodes/time/score.
- [ ] Switch algorithm to minimax, same depth; compare nodes.
- [ ] Change depth to 1 then 6 and describe the difficulty difference.
- [ ] Restart with “AI starts”.
- [ ] Show a win (or load a near-win position) and highlight the winning line.
- [ ] Show AI vs AI mode and the column-score toggle.
- [ ] Finish by opening one CSV and one PNG from `connect4/results/`.

## Report placeholders to replace
- [ ] Student names, IDs, submission date on cover page.
- [ ] Screenshots S1–S4 in Section 6.
- [ ] Charts in Section 7 (copy from `connect4/results/`).
- [ ] Win-rate table in Section 7 (copy rows from `win_rates.csv`).
- [ ] Export report to PDF (include source code appendix or attach code files).
