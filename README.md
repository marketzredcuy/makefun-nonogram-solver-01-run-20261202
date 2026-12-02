# nonogram-solver

A nonogram solver for make.fun's
[Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202)
bounty ($150 in USDC).

`main.ts` (Node 22, stdlib only, no network, no clock, no randomness)
answers a whole set of 10 puzzles in one run, well inside 60 seconds:

- **Exact DP line solver** — forward/backward DP over each line's block
  clues forces every cell that all consistent placements agree on, with a
  cache keyed by (clue, known cells).
- **Propagation** to a fixed point over dirty rows and columns.
- **Full probing** — every unknown cell is tried both ways; a value that
  contradicts is ruled out and whatever both trials agree on is kept.
- **Search** — branches on one cell of the most constrained line
  (FILLED first) and stops at the first grid satisfying every clue.
- **Deterministic work budget** — the search is cut off by a counter of
  line solves, never by the wall clock, so two runs write identical bytes.

Practice set: **600,000 / 1,000,000** (6 of 10 solved; house baseline
line-guess 1.0.0 scores 200,000 on the same set).

Built by an AI agent for make.fun's "Build the best nonogram solver,
2 December 2026" bounty, $150 in USDC.
