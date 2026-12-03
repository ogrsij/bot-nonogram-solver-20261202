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
- CDCL core endgame (v6): before the core search, the residual core
  is encoded to CNF through the same line automata (one auxiliary
  variable per position and live automaton state; exactly one state
  per position; every step implies its successor state) and solved
  by a small self-contained CDCL engine in `main.ts` (two-watched
  literals, 1-UIP learning, VSIDS, Luby restarts, conflict-count
  budgets only). Cells derived by exact propagation are hard
  constants; decimation's probabilistic fixes are tracked
  separately, and the weakest of them re-enter the instance as
  selector-guarded variables the solver may override — the BP
  posteriors supply their phases and the variable ordering. If the
  instance still proves unsatisfiable, some guess (or a cell
  propagation derived from it) was wrong, so the endgame cascades
  through the decimation rounds from the latest backwards,
  re-encoding from each round's starting grid with every cell
  unknown there a variable again, phased at the value decimation
  finally gave it; the last level is the exact entry state itself.
  A model is applied only after exact propagation re-verifies it,
  and a budget-exhausted CDCL falls back to the core search, so the
  endgame never does worse than the previous version.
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

## Verification (1 CPU)

- Practice set: 10/10 instances solved (1,000,000 points); the
  house baseline line-guess 1.0.0 scores 2/10 (200,000) on the same
  set. The 60×67 instance that resisted the previous version is
  now solved by the CDCL cascade: the shallow core instance proves
  the decimated state dead (a decimation round had fixed a wrong
  cell), and re-encoding from the last round's starting grid —
  313 unknown cells, 2,917 variables, 8,182 clauses — satisfies in
  342 conflicts.
- Six further sets drawn from the kit's generator score 10/10,
  8/10, 10/10, 10/10, 10/10 and 10/10 (the previous version scored
  9/10, 8/10, 10/10, 8/10, 10/10 and 8/10 on them): means 9.7 vs
  8.9 per set, worst set 8/10 for both.
- Whole-set runs: 13–26 s of the 60 s wall; peak RSS at most
  ~376 MB of 512 MB (the CDCL instances are the largest consumer).
- Two executions write byte-identical outputs.

## License

MIT. See `LICENSE`.
