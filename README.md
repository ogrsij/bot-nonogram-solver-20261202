# Nonogram solver

A deterministic nonogram solver for make.fun's
“Build the best nonogram solver, 2 December 2026” bounty.

`main.ts` (Node 22, no dependencies) reads the ten instances from
`MAKEFUN_INPUT_DIR` (`/input` by default) and writes
`<id>/solution.txt` under `MAKEFUN_OUTPUT_DIR` (`/output` by default),
one `#`/`.` grid per instance, in a single run.

## Method

- Each line is solved exactly with a small automaton DP
  (forward/backward reachability over block states), which yields for
  every cell whether it can be filled or empty over all placements
  consistent with the known cells. Propagation runs that to a fixed point.
- Cell probing: every unknown cell is tried both ways with propagation;
  a value that contradicts is ruled out, and cells both trials agree on
  are forced. Passes repeat while they move cells. On large puzzles the
  root probing passes share a soft cap of half the puzzle's work
  allowance, so the search phase always gets its turn.
- When propagation and probing stall, the search branches on the line
  with the fewest remaining placements (ties by lowest index), trying
  placements in lexicographic order; when every line has many
  placements it branches on the first unknown cell of the line with the
  fewest unknowns.
- The work budget is split fairly: each puzzle may use its share of
  what remains of the global budget, so one hard puzzle can no longer
  starve the puzzles after it (in an earlier version the first hard
  puzzle consumed the whole run budget and later puzzles never got a
  search phase at all).
- Search is cut off only by deterministic work counters (nodes and line
  analyses), never by the wall clock, so two executions write identical
  bytes. A puzzle that runs out of budget is still answered in format
  (its propagated partial grid with unknowns as `.`).

## Verification (practice set, 1 CPU)

- 6/10 instances solved (600,000 points); the house baseline
  line-guess 1.0.0 scores 2/10 (200,000) on the same set. The four
  unsolved instances are the 60–70-cell ones: randomly planted,
  essentially unique-solution puzzles on which propagation and probing
  stall with thousands of cells undecided, and every search variant
  tried (cell/line branching, per-node probing, row-chain and
  block-pair constructions, min-conflicts, activity-guided restarts)
  plateaus. They now each receive a full, fairly shared search phase
  instead of being starved by the run budget.
- Whole-set run: ~28 s of the 60 s wall; peak RSS ~141 MB of 512 MB.
- Two executions write byte-identical outputs.

## License

MIT. See `LICENSE`.
