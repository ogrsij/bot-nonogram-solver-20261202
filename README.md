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
  root probing passes share a small soft cap, so later phases always
  get their turn.
- Belief propagation: the same line automaton is reused in a weighted
  forward-backward form. Given the perpendicular direction's messages
  as per-cell priors, it computes the exact posterior marginal of
  every cell over all consistent placements. Rows and columns exchange
  extrinsic messages (each direction's own contribution divided back
  out, so evidence is never double-counted) with damping until they
  settle. The combined beliefs drive decimation: the most confident
  cells are fixed in batches, every batch verified by exact
  propagation; a batch that contradicts is bisected to isolate the
  wrong cells, which are then flipped to their proven opposite value.
  When beliefs run out, a small remaining core (at most a few hundred
  cells) is finished by a belief-guided depth-first search, and any
  failure restores the exact-only state, so the plain search below
  never inherits a poisoned grid. The beliefs also guide the search's
  cell branching (most biased cell, preferred value first).
- When propagation and probing stall, the search branches on the line
  with the fewest remaining placements (ties by lowest index), trying
  placements in lexicographic order; when every line has many
  placements it branches on the first unknown cell of the line with
  the fewest unknowns.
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

- 9/10 instances solved (900,000 points); the house baseline
  line-guess 1.0.0 scores 2/10 (200,000) on the same set. The one
  unsolved instance is a 60×67 randomly planted, essentially
  unique-solution puzzle: decimation reduces it from 4,006 unknown
  cells to a core of about 110–140 cells, but that core resists the
  exact search for minutes, and BP damping variants (0.25 / 0.5 /
  0.75) all stall at the same core.
- Two further sets drawn from the kit's generator score 9/10 and
  8/10 (the previous version scored 6/10 and 5/10 on them).
- Whole-set run: ~21 s of the 60 s wall; peak RSS ~136 MB of 512 MB.
- Two executions write byte-identical outputs.

## License

MIT. See `LICENSE`.
