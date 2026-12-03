// Nonogram solver: exact line DP propagation + belief propagation
// (BP) with decimation + backtracking search.
//
// v7 hardens the CDCL endgame after an external code review:
// the solver's cost is charged by watched-literal scans as well
// as conflicts (scan counts track CPU far better than conflicts
// alone on propagation-heavy instances: ~350 scans/conflict on
// small cores, ~1600 on the large cascade instances), the
// endgame budget is split across the shallow attempt and the
// cascade levels — a shallow 'unknown' (or a hard contradiction
// found while encoding the shallow instance) now falls through
// to the cascade with whatever budget remains, instead of ending
// the endgame on the spot — deep cascade instances are size-
// capped (their builds, not learnt clauses, were the real peak-
// memory driver), and a learnt-clause database reduction (LBD /
// activity based, with pool compaction) remains as a safety
// valve for very long solves only: at the solve lengths these
// budgets allow, aggressive reduction measurably hurt.
//
// v6 adds a CDCL SAT endgame for the residual core that BP
// decimation leaves behind: the still-unknown cells (plus a bounded
// set of decimation-fixed cells, reopened as selector-guarded
// variables) are encoded to CNF through the same line automata and
// solved by a small self-contained CDCL engine (watched literals,
// 1-UIP learning, VSIDS, Luby restarts, conflict-count budgets
// only). Cells derived by exact propagation stay hard constants;
// only probabilistically fixed cells can be overridden by the
// solver, which is exactly the assumption relaxation the core
// needs. A CDCL proof of unsatisfiability means the decimated
// state is dead and decimation backtracks, as with the old core
// search; a budget-exhausted CDCL falls back to that search, so
// the endgame never does worse than v5 by construction.
//
// v5 adds a belief-propagation phase between exact probing and the
// backtracking search. The line automaton DP is reused in a weighted
// forward-backward form: given per-cell prior probabilities of
// "filled" from the perpendicular direction, it computes the exact
// posterior marginal of every cell over all placements consistent
// with the known cells. Rows and columns exchange marginals with
// damping until they settle; the combined beliefs then either drive
// decimation (fix the most biased cells, verified by exact
// propagation, with limited backtracking) or guide the search's
// cell branching (most biased cell first, BP-preferred value first),
// depending on BP_MODE. Exact propagation and probing remain the
// only authority: BP never decides a cell on its own in guide mode,
// and decimation fixes are always re-checked by propagation.
//
// Deterministic by construction: no clock reads, no randomness, fixed
// iteration order everywhere. Search is cut off only by deterministic
// work counters (nodes and line analyses), never by wall time.
//
// Input:  MAKEFUN_INPUT_DIR (default /input) holding i001..i010/puzzle.txt
// Output: MAKEFUN_OUTPUT_DIR (default /output) with <id>/solution.txt
// puzzle.txt: "<width> <height>", then one line of block lengths per row
// (top to bottom), then one per column (left to right); an empty clue is "0".
// solution.txt: one line per row of '#' (filled) / '.' (empty).
//
// Method: each line is solved exactly with a small automaton DP
// (forward/backward reachability over block states), which yields for
// every cell whether it can be filled / can be empty over all placements
// consistent with the known cells. Propagation runs that to a fixed
// point; when it stalls, the search branches on the line with the fewest
// remaining placements (ties: lowest index), trying placements in
// lexicographic order. A failed or over-budget search still writes a
// well-formed grid (unknown cells as '.'), so every instance is answered.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Set true only for local measurement runs; the submitted file keeps false.
const DEBUG = false;

// Deterministic work budget (counts search nodes and line analyses).
// Calibrated after measuring the practice set; must keep the whole run
// far inside the 60 s wall on one CPU. The per-puzzle cap is computed
// dynamically (see solvePuzzle): each puzzle is guaranteed a fair
// share of the remaining global budget, so one hard puzzle can no
// longer starve the puzzles after it.
const NODE_LIMIT = 2000000;
const WORK_LIMIT = 120000; // fallback; normally replaced dynamically
const GLOBAL_WORK_LIMIT = Number(process.env.GLOBAL_WORK_LIMIT ?? 800000);
const PROBE_BIG_CAP = Number(process.env.PROBE_BIG_CAP ?? 12000); // root-probing soft cap for large puzzles: BP decimation is far stronger there, so probing only gets a small slice

let workUnits = 0; // line analyses performed (cumulative over the run)
let searchNodes = 0; // search nodes entered (cumulative over the run)
let budgetExceeded = false; // this puzzle's work budget is spent
let globalExceeded = false; // the run's total work budget is spent
let workBase = 0; // workUnits at the start of the current puzzle
let nodeBase = 0; // searchNodes at the start of the current puzzle
let puzzleWorkLimit = WORK_LIMIT; // this puzzle's work allowance
let puzzlesLeft = 1; // puzzles remaining including the current one

// ------------------------------------------------- belief propagation
// Mode: 'off' | 'dec' (decimation) | 'guide' (search guidance) |
// 'both'. The BP_* constants are the adopted configuration; the env
// overrides exist only for local measurement and default to them.
const BP_MODE = process.env.BP_MODE ?? 'both';
const BP_SWEEPS = Number(process.env.BP_SWEEPS ?? 40); // max message sweeps per BP run
const BP_DAMP = Number(process.env.BP_DAMP ?? 0.5); // damping on message updates
const BP_TOL = 1e-4; // sweep convergence threshold (max message change)
const BP_EPS = 0.001; // prior clamp, keeps every placement's weight > 0
const BP_MSG_EPS = 1e-6; // message clamp: stored messages for unknown cells stay inside (0, 1), so the extrinsic division never sees 0/0
const BP_BATCH_BIAS = Number(process.env.BP_BATCH_BIAS ?? 0.35); // batch decimation threshold on |belief - 1/2|
const BP_BATCH_CAP = 256; // max cells fixed per decimation batch
const BP_MIN_BIAS = Number(process.env.BP_MIN_BIAS ?? 0.03); // single-cell decimation threshold
const BP_WORK_FRACTION = Number(process.env.BP_WORK_FRACTION ?? 0.6); // share of the puzzle allowance BP may spend
const BP_ENDGAME_WORK = Number(process.env.BP_ENDGAME_WORK ?? 60000); // exact-search slice per decimation endgame
let bpWorkCap = Infinity; // absolute workUnits ceiling for BP in this puzzle
let guideBelief = null; // Float64Array of beliefs for search guidance, or null

// ---------------------------------------------------------------- parsing

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ------------------------------------------------------- line automaton
//
// States: (j, r) with j blocks completed and r cells of block j placed
// (r = 0 between blocks), plus gap states (j, -1): j blocks completed and
// the next cell must be empty (the mandatory separator after a block).
// Start (0, 0); accept (k, 0) where k is the number of blocks.
// transE[s] / transF[s] are the next state when the cell is empty /
// filled, or -1 when that value is impossible from s.

function buildAutomaton(clue) {
  const k = clue.length;
  const states = [];
  const idOf = new Map();
  const add = (j, r) => {
    const key = j + ',' + r;
    if (!idOf.has(key)) {
      idOf.set(key, states.length);
      states.push([j, r]);
    }
    return idOf.get(key);
  };
  for (let j = 0; j < k; j++) for (let r = 0; r < clue[j]; r++) add(j, r);
  add(k, 0);
  for (let j = 1; j < k; j++) add(j, -1);
  const S = states.length;
  const start = idOf.get('0,0');
  const accept = idOf.get(k + ',0');
  const transE = new Int32Array(S).fill(-1);
  const transF = new Int32Array(S).fill(-1);
  for (let s = 0; s < S; s++) {
    const [j, r] = states[s];
    if (r === -1) {
      transE[s] = idOf.get(j + ',0');
    } else {
      // Consuming a filled cell from (j, r): either continue block j,
      // or complete it (a 1-cell block completes at once) and move on
      // to the mandatory gap state, or to accept for the last block.
      if (r === 0) transE[s] = s; // stay between blocks
      if (j < k) {
        if (r + 1 < clue[j]) transF[s] = idOf.get(j + ',' + (r + 1));
        else if (j + 1 === k) transF[s] = accept;
        else transF[s] = idOf.get(j + 1 + ',-1');
      }
    }
  }
  return { S, start, accept, transE, transF };
}

// Reusable scratch for line analysis. A line of length n <= 70 has at
// most 71 automaton states, so stride 128 is ample.
const LINE_STRIDE = 128;
const FWD = new Uint8Array(71 * LINE_STRIDE);
const BWD = new Uint8Array(71 * LINE_STRIDE);
// Shared result buffers for analyzeLine (callers consume them before
// the next analyzeLine call; enumeratePlacements uses FWD/BWD only).
const CAN_FILL = new Uint8Array(71);
const CAN_EMPTY = new Uint8Array(71);

// Analyse one line against its known cells.
// known: Int8Array, 0 unknown, 1 filled, 2 empty.
// Writes forward/backward reachability into FWD/BWD (indexed i * stride
// + state) and returns { ok, canFill, canEmpty }. canFill/canEmpty are
// Uint8Array(n): whether some consistent placement fills / empties cell i.
function analyzeLine(auto, known, n) {
  workUnits++;
  const { S, start, accept, transE, transF } = auto;
  FWD.fill(0, 0, (n + 1) * LINE_STRIDE);
  BWD.fill(0, 0, (n + 1) * LINE_STRIDE);
  FWD[start] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * LINE_STRIDE;
    const nbase = (i + 1) * LINE_STRIDE;
    const allowEmpty = known[i] !== 1;
    const allowFilled = known[i] !== 2;
    for (let s = 0; s < S; s++) {
      if (!FWD[base + s]) continue;
      if (allowEmpty && transE[s] >= 0) FWD[nbase + transE[s]] = 1;
      if (allowFilled && transF[s] >= 0) FWD[nbase + transF[s]] = 1;
    }
  }
  BWD[n * LINE_STRIDE + accept] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * LINE_STRIDE;
    const nbase = (i + 1) * LINE_STRIDE;
    const allowEmpty = known[i] !== 1;
    const allowFilled = known[i] !== 2;
    for (let s = 0; s < S; s++) {
      let ok = false;
      if (allowEmpty && transE[s] >= 0 && BWD[nbase + transE[s]]) ok = true;
      else if (allowFilled && transF[s] >= 0 && BWD[nbase + transF[s]]) ok = true;
      BWD[base + s] = ok ? 1 : 0;
    }
  }
  const ok = FWD[n * LINE_STRIDE + accept] === 1;
  const canFill = CAN_FILL;
  const canEmpty = CAN_EMPTY;
  canFill.fill(0, 0, n);
  canEmpty.fill(0, 0, n);
  if (ok) {
    for (let i = 0; i < n; i++) {
      const base = i * LINE_STRIDE;
      const nbase = (i + 1) * LINE_STRIDE;
      const allowEmpty = known[i] !== 1;
      const allowFilled = known[i] !== 2;
      for (let s = 0; s < S; s++) {
        if (!FWD[base + s]) continue;
        if (allowFilled && transF[s] >= 0 && BWD[nbase + transF[s]]) canFill[i] = 1;
        if (allowEmpty && transE[s] >= 0 && BWD[nbase + transE[s]]) canEmpty[i] = 1;
      }
    }
  }
  return { ok, canFill, canEmpty };
}

// Weighted forward-backward on the same automaton, for belief
// propagation. prior[i] is the incoming probability that cell i is
// filled (from the perpendicular direction's messages). Returns the
// exact posterior marginal P(filled) of every cell over all
// placements consistent with the known cells, each placement weighted
// by the product of its cells' priors. Both passes are normalized
// per step; the per-cell ratio filled/(filled+empty) is unaffected
// by the independent scalings, so the marginals stay exact.
// Scratch buffers are shared; the returned marg array is BP_MARG and
// must be consumed before the next call. Costs 3 work units (float
// work in both directions plus the marginal extraction).
const BPF = new Float64Array(71 * LINE_STRIDE);
const BPB = new Float64Array(71 * LINE_STRIDE);
const BP_MARG = new Float64Array(71);

function analyzeLineBP(auto, known, n, prior) {
  workUnits += 3;
  const { S, start, accept, transE, transF } = auto;
  const wF = new Float64Array(n);
  const wE = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let q = prior[i];
    if (q < BP_EPS) q = BP_EPS;
    else if (q > 1 - BP_EPS) q = 1 - BP_EPS;
    wF[i] = known[i] === 2 ? 0 : q;
    wE[i] = known[i] === 1 ? 0 : 1 - q;
  }
  BPF.fill(0, 0, (n + 1) * LINE_STRIDE);
  BPF[start] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * LINE_STRIDE;
    const nbase = (i + 1) * LINE_STRIDE;
    for (let s = 0; s < S; s++) {
      const a = BPF[base + s];
      if (a === 0) continue;
      if (wE[i] > 0 && transE[s] >= 0) BPF[nbase + transE[s]] += a * wE[i];
      if (wF[i] > 0 && transF[s] >= 0) BPF[nbase + transF[s]] += a * wF[i];
    }
    let sum = 0;
    for (let s = 0; s < S; s++) sum += BPF[nbase + s];
    if (sum === 0) return { ok: false, marg: BP_MARG };
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) BPF[nbase + s] *= inv;
  }
  if (BPF[n * LINE_STRIDE + accept] === 0) return { ok: false, marg: BP_MARG };
  BPB.fill(0, 0, (n + 1) * LINE_STRIDE);
  BPB[n * LINE_STRIDE + accept] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * LINE_STRIDE;
    const nbase = (i + 1) * LINE_STRIDE;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      if (wE[i] > 0 && transE[s] >= 0) v += wE[i] * BPB[nbase + transE[s]];
      if (wF[i] > 0 && transF[s] >= 0) v += wF[i] * BPB[nbase + transF[s]];
      BPB[base + s] = v;
      sum += v;
    }
    if (sum > 0) {
      const inv = 1 / sum;
      for (let s = 0; s < S; s++) BPB[base + s] *= inv;
    }
  }
  for (let i = 0; i < n; i++) {
    const base = i * LINE_STRIDE;
    const nbase = (i + 1) * LINE_STRIDE;
    let f = 0;
    let e = 0;
    for (let s = 0; s < S; s++) {
      const a = BPF[base + s];
      if (a === 0) continue;
      if (wF[i] > 0 && transF[s] >= 0) f += a * wF[i] * BPB[nbase + transF[s]];
      if (wE[i] > 0 && transE[s] >= 0) e += a * wE[i] * BPB[nbase + transE[s]];
    }
    const tot = f + e;
    BP_MARG[i] = tot > 0 ? f / tot : prior[i];
  }
  return { ok: true, marg: BP_MARG };
}

// Count the placements of a line consistent with its known cells,
// capped at cap + 1 (returns cap + 1 when there are more). Cheap DP
// over (position, state) with capped counts; used to pick the line
// with the fewest placements without enumerating them all.
// Scratch arrays are reused across calls (no allocation per call),
// and it exits early once the live path count already exceeds the cap.
const CNT_A = new Int32Array(LINE_STRIDE);
const CNT_B = new Int32Array(LINE_STRIDE);
function countPlacements(auto, known, n, cap) {
  const { S, start, accept, transE, transF } = auto;
  let cur = CNT_A;
  let nxt = CNT_B;
  cur.fill(0, 0, S);
  nxt.fill(0, 0, S);
  cur[start] = 1;
  for (let i = 0; i < n; i++) {
    nxt.fill(0, 0, S);
    const allowEmpty = known[i] !== 1;
    const allowFilled = known[i] !== 2;
    for (let s = 0; s < S; s++) {
      const c = cur[s];
      if (!c) continue;
      if (allowEmpty && transE[s] >= 0) {
        const t = nxt[transE[s]] + c;
        nxt[transE[s]] = t > cap ? cap + 1 : t;
      }
      if (allowFilled && transF[s] >= 0) {
        const t = nxt[transF[s]] + c;
        nxt[transF[s]] = t > cap ? cap + 1 : t;
      }
    }
    const tmp = cur;
    cur = nxt;
    nxt = tmp;
  }
  return cur[accept];
}

// Enumerate the placements of a line consistent with its known cells,
// using the FWD/BWD masks left by analyzeLine. Each placement is a
// BigInt mask of filled cells. Returns null when the count exceeds cap.
function enumeratePlacements(auto, known, n, cap) {
  const { transE, transF, accept } = auto;
  const out = [];
  const dfs = (i, s, mask) => {
    if (out.length > cap) return;
    if (i === n) {
      if (s === accept) out.push(mask);
      return;
    }
    const allowEmpty = known[i] !== 1;
    const allowFilled = known[i] !== 2;
    const nbase = (i + 1) * LINE_STRIDE;
    if (allowEmpty && transE[s] >= 0 && BWD[nbase + transE[s]]) {
      dfs(i + 1, transE[s], mask);
    }
    if (out.length > cap) return;
    if (allowFilled && transF[s] >= 0 && BWD[nbase + transF[s]]) {
      dfs(i + 1, transF[s], mask | (1n << BigInt(i)));
    }
  };
  dfs(0, auto.start, 0n);
  return out.length > cap ? null : out;
}

// ---------------------------------------------------------------- puzzle

function makePuzzle(p) {
  const { width: W, height: H, rows, cols } = p;
  const pz = {
    W, H,
    grid: new Int8Array(W * H), // 0 unknown, 1 filled, 2 empty
    // assump[i]: 0 when cell i was not fixed by a decimation guess,
    // otherwise the value (1/2) a decimation step guessed for it.
    // Exact propagation never writes here, so at any moment this
    // marks exactly the probabilistically fixed cells on the
    // current decimation path.
    assump: new Int8Array(W * H),
    unknown: W * H,
    rowAuto: rows.map((c) => buildAutomaton(c)),
    colAuto: cols.map((c) => buildAutomaton(c)),
    rowDirty: new Uint8Array(H).fill(1),
    colDirty: new Uint8Array(W).fill(1),
    rowKnown: new Int8Array(W),
    colKnown: new Int8Array(H),
  };
  return pz;
}

function markAllDirty(pz) {
  pz.rowDirty.fill(1);
  pz.colDirty.fill(1);
}

// Snapshot / restore the full propagation state (grid, unknown count
// and dirty flags), so a failed trial resumes exactly where it left
// off instead of re-solving every line.
function snapshotState(pz) {
  return { grid: pz.grid.slice(), assump: pz.assump.slice(), unknown: pz.unknown, rowDirty: pz.rowDirty.slice(), colDirty: pz.colDirty.slice() };
}
function restoreState(pz, snap) {
  pz.grid.set(snap.grid);
  pz.assump.set(snap.assump);
  pz.unknown = snap.unknown;
  pz.rowDirty.set(snap.rowDirty);
  pz.colDirty.set(snap.colDirty);
}

// Propagate line solving to a fixed point.
// Returns 'solved' | 'ok' | 'contradiction'.
function propagate(pz) {
  const { W, H, grid } = pz;
  for (;;) {
    let changed = false;
    for (let y = 0; y < H; y++) {
      if (!pz.rowDirty[y]) continue;
      pz.rowDirty[y] = 0;
      for (let x = 0; x < W; x++) pz.rowKnown[x] = grid[y * W + x];
      const a = analyzeLine(pz.rowAuto[y], pz.rowKnown, W);
      if (!a.ok) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (pz.rowKnown[x] !== 0) continue;
        if (a.canFill[x] && !a.canEmpty[x]) {
          grid[y * W + x] = 1;
          pz.unknown--;
          pz.colDirty[x] = 1;
          changed = true;
        } else if (!a.canFill[x] && a.canEmpty[x]) {
          grid[y * W + x] = 2;
          pz.unknown--;
          pz.colDirty[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!pz.colDirty[x]) continue;
      pz.colDirty[x] = 0;
      for (let y = 0; y < H; y++) pz.colKnown[y] = grid[y * W + x];
      const a = analyzeLine(pz.colAuto[x], pz.colKnown, H);
      if (!a.ok) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (pz.colKnown[y] !== 0) continue;
        if (a.canFill[y] && !a.canEmpty[y]) {
          grid[y * W + x] = 1;
          pz.unknown--;
          pz.rowDirty[y] = 1;
          changed = true;
        } else if (!a.canFill[y] && a.canEmpty[y]) {
          grid[y * W + x] = 2;
          pz.unknown--;
          pz.rowDirty[y] = 1;
          changed = true;
        }
      }
    }
    if (!changed) break;
    // Do NOT return 'solved' here: cells forced by the column pass
    // below have dirtied rows that still need re-checking against
    // their clues. Loop until a full pass changes nothing; only then
    // is a grid with no unknowns known to satisfy every line.
  }
  return pz.unknown === 0 ? 'solved' : 'ok';
}

// Apply a placement mask to one line's cells in the grid.
function applyPlacement(pz, isRow, idx, mask) {
  const { W, H, grid } = pz;
  if (isRow) {
    for (let x = 0; x < W; x++) {
      const v = ((mask >> BigInt(x)) & 1n) === 1n ? 1 : 2;
      if (grid[idx * W + x] === 0) {
        grid[idx * W + x] = v;
        pz.unknown--;
        pz.colDirty[x] = 1;
      }
    }
  } else {
    for (let y = 0; y < H; y++) {
      const v = ((mask >> BigInt(y)) & 1n) === 1n ? 1 : 2;
      if (grid[y * W + idx] === 0) {
        grid[y * W + idx] = v;
        pz.unknown--;
        pz.rowDirty[y] = 1;
      }
    }
  }
}

const PLACEMENT_CAP = 96;
// Unknown-cell ceiling for counting a line's placements: a line with
// more unknowns has astronomically many placements anyway, so counting
// it is wasted work; such lines are left to cell branching.
const COUNT_UNKNOWN_MAX = 20;

// Pick the line (row or column) with the fewest placements (>= 2),
// counting placements with a capped DP instead of enumerating them.
// Only lines with at most COUNT_UNKNOWN_MAX unknowns are counted.
// Returns null when no line qualifies (caller falls back to cell
// branching), or { isRow, idx, count }.
function pickBranchLine(pz) {
  const { W, H, grid } = pz;
  let best = null;
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === 0) unk++;
    if (unk === 0 || unk > COUNT_UNKNOWN_MAX) continue;
    for (let x = 0; x < W; x++) pz.rowKnown[x] = grid[y * W + x];
    const c = countPlacements(pz.rowAuto[y], pz.rowKnown, W, PLACEMENT_CAP);
    if (c === 0) return { contradiction: true };
    if (c > PLACEMENT_CAP) continue;
    if (!best || c < best.count) best = { isRow: true, idx: y, count: c };
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === 0) unk++;
    if (unk === 0 || unk > COUNT_UNKNOWN_MAX) continue;
    for (let y = 0; y < H; y++) pz.colKnown[y] = grid[y * W + x];
    const c = countPlacements(pz.colAuto[x], pz.colKnown, H, PLACEMENT_CAP);
    if (c === 0) return { contradiction: true };
    if (c > PLACEMENT_CAP) continue;
    if (!best || c < best.count) best = { isRow: false, idx: x, count: c };
  }
  return best;
}

// The unknown cell to branch on: the first unknown cell of the line
// (row or column) with the fewest unknown cells. Ties: lowest index.
function branchCell(pz) {
  const { W, H, grid } = pz;
  let best = -1, bestCount = Infinity, bestIsRow = true, bestIdx = -1;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === 0) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; bestIsRow = true; bestIdx = y; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === 0) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; bestIsRow = false; bestIdx = x; }
  }
  return { cell: best, isRow: bestIsRow, idx: bestIdx, count: bestCount };
}

// Fill the known array of one line from the grid.
function lineKnown(pz, isRow, idx) {
  const { W, H, grid } = pz;
  if (isRow) {
    for (let x = 0; x < W; x++) pz.rowKnown[x] = grid[idx * W + x];
    return pz.rowKnown;
  }
  for (let y = 0; y < H; y++) pz.colKnown[y] = grid[y * W + idx];
  return pz.colKnown;
}

// Probe one line: try each of its placements (list of BigInt masks),
// propagate after each, and intersect the surviving propagated grids.
// Cells equal in every surviving grid are forced. Returns 'ok'
// (progress made or nothing forced), 'contradiction', or 'solved'.
// Only called when the placement list is short.
function probeLine(pz, isRow, idx, list) {
  const { W, H } = pz;
  const survivors = [];
  const survivorMasks = [];
  for (const mask of list) {
    const snap = snapshotState(pz);
    applyPlacement(pz, isRow, idx, mask);
    const st = propagate(pz);
    if (st === 'contradiction') {
      restoreState(pz, snap);
      continue;
    }
    if (st === 'solved') return 'solved'; // keep the solved grid as-is
    survivors.push(pz.grid.slice());
    survivorMasks.push(mask);
    restoreState(pz, snap);
  }
  if (survivors.length === 0) return 'contradiction';
  if (survivors.length === 1) {
    // Only one placement survives: apply it in full.
    applyPlacement(pz, isRow, idx, survivorMasks[0]);
    return 'ok';
  }
  let forced = 0;
  const first = survivors[0];
  for (let i = 0; i < W * H; i++) {
    if (pz.grid[i] !== 0) continue;
    const v = first[i];
    // Only force a decided cell: when every survivor leaves the cell
    // unknown (v === 0) there is nothing to force, and counting it
    // would corrupt the unknown count.
    if (v === 0) continue;
    let same = true;
    for (let k = 1; k < survivors.length; k++) {
      if (survivors[k][i] !== v) { same = false; break; }
    }
    if (same) {
      pz.grid[i] = v;
      pz.unknown--;
      const x = i % W, y = (i / W) | 0;
      pz.rowDirty[y] = 1;
      pz.colDirty[x] = 1;
      forced++;
    }
  }
  return forced > 0 ? 'ok' : 'stalled';
}

// One pass of cell probing: for every unknown cell, try it filled and
// empty, each followed by propagation. A value that contradicts is
// ruled out (the other value, with its whole propagated grid, is
// adopted); cells both trials agree on are forced. Returns 'solved',
// 'ok' (forced at least one cell), 'stalled' (a full pass moved
// nothing), 'contradiction' or 'budget'.
function cellProbePass(pz) {
  const { W, H } = pz;
  const total = W * H;
  let moved = false;
  for (let cell = 0; cell < total; cell++) {
    if (pz.grid[cell] !== 0) continue;
    if (workUnits > probeSoftLimit) { probeSoftHit = true; return moved ? 'ok' : 'stalled'; }
    if (workUnits > GLOBAL_WORK_LIMIT) { globalExceeded = true; return 'budget'; }
    if (workUnits - workBase > puzzleWorkLimit) { budgetExceeded = true; return 'budget'; }
    const y = (cell / W) | 0, x = cell % W;
    const snap = snapshotState(pz);
    // Trial FILLED.
    pz.grid[cell] = 1; pz.unknown--;
    pz.rowDirty[y] = 1; pz.colDirty[x] = 1;
    const stA = propagate(pz);
    if (stA === 'solved') return 'solved'; // keep the solved grid as-is
    let gridA = null, unkA = 0;
    if (stA !== 'contradiction') { gridA = pz.grid.slice(); unkA = pz.unknown; }
    restoreState(pz, snap);
    // Trial EMPTY.
    pz.grid[cell] = 2; pz.unknown--;
    pz.rowDirty[y] = 1; pz.colDirty[x] = 1;
    const stB = propagate(pz);
    if (stB === 'solved') return 'solved'; // keep the solved grid as-is
    let gridB = null, unkB = 0;
    if (stB !== 'contradiction') { gridB = pz.grid.slice(); unkB = pz.unknown; }
    restoreState(pz, snap);
    if (stA === 'contradiction' && stB === 'contradiction') return 'contradiction';
    if (stA === 'contradiction') {
      pz.grid.set(gridB); pz.unknown = unkB; // adopt the surviving trial whole
      pz.rowDirty.fill(0); pz.colDirty.fill(0);
      moved = true;
    } else if (stB === 'contradiction') {
      pz.grid.set(gridA); pz.unknown = unkA;
      pz.rowDirty.fill(0); pz.colDirty.fill(0);
      moved = true;
    } else {
      let forced = 0;
      for (let i = 0; i < total; i++) {
        if (pz.grid[i] !== 0) continue;
        if (gridA[i] !== 0 && gridA[i] === gridB[i]) {
          pz.grid[i] = gridA[i];
          pz.unknown--;
          pz.rowDirty[(i / W) | 0] = 1;
          pz.colDirty[i % W] = 1;
          forced++;
        }
      }
      if (forced > 0) moved = true;
    }
  }
  return moved ? 'ok' : 'stalled';
}

// ------------------------------------------------- BP message state
// pz.msgR / pz.msgC hold the latest marginal each row / column
// computed for every cell; pz.belief is the combined estimate
// (normalized product of the two directions). Messages persist
// across BP runs within a puzzle (warm start) and are re-synced to
// the grid at the start of every run, so the whole process stays
// deterministic: same puzzle state, same messages, same beliefs.
const BP_PRIOR = new Float64Array(71);

function bpEnsure(pz) {
  const total = pz.W * pz.H;
  if (pz.msgR) return;
  pz.msgR = new Float64Array(total).fill(0.5);
  pz.msgC = new Float64Array(total).fill(0.5);
  pz.belief = new Float64Array(total).fill(0.5);
}

// Extrinsic message from a line marginal m and the incoming
// message q that was used as its prior: divide q's contribution
// back out and renormalize. Both inputs are clamped away from 0
// and 1 first, so the division is always finite.
function extrinsic(m, q) {
  const qq = q < BP_MSG_EPS ? BP_MSG_EPS : q > 1 - BP_MSG_EPS ? 1 - BP_MSG_EPS : q;
  const mm = m < BP_MSG_EPS ? BP_MSG_EPS : m > 1 - BP_MSG_EPS ? 1 - BP_MSG_EPS : m;
  const ef = mm / qq;
  const ee = (1 - mm) / (1 - qq);
  const s = ef + ee;
  return s > 0 && Number.isFinite(s) ? ef / s : mm;
}

// Run belief propagation on the current (partially known) grid:
// alternate row and column sweeps, each line's marginals computed
// exactly by analyzeLineBP with the perpendicular messages as
// priors, damped updates, until the largest message change drops
// below BP_TOL or the sweep cap is hit. Returns 'ok', 'budget' (a
// work cap stopped it; beliefs are still usable) or 'contradiction'
// (cannot occur once exact propagation has run, handled anyway).
function bpRun(pz) {
  bpEnsure(pz);
  const { W, H, grid } = pz;
  const total = W * H;
  for (let i = 0; i < total; i++) {
    if (grid[i] === 1) { pz.msgR[i] = 1; pz.msgC[i] = 1; pz.belief[i] = 1; }
    else if (grid[i] === 2) { pz.msgR[i] = 0; pz.msgC[i] = 0; pz.belief[i] = 0; }
    else {
      // A cell that was known in an earlier, since-restored branch
      // can hold an exact 0/1 message; pull it back inside (0, 1)
      // so it can serve as a prior and as an extrinsic divisor.
      if (pz.msgR[i] < BP_MSG_EPS) pz.msgR[i] = BP_MSG_EPS;
      else if (pz.msgR[i] > 1 - BP_MSG_EPS) pz.msgR[i] = 1 - BP_MSG_EPS;
      if (pz.msgC[i] < BP_MSG_EPS) pz.msgC[i] = BP_MSG_EPS;
      else if (pz.msgC[i] > 1 - BP_MSG_EPS) pz.msgC[i] = 1 - BP_MSG_EPS;
    }
  }
  for (let sw = 0; sw < BP_SWEEPS; sw++) {
    if (workUnits > GLOBAL_WORK_LIMIT) { globalExceeded = true; return 'budget'; }
    if (workUnits - workBase > puzzleWorkLimit) { budgetExceeded = true; return 'budget'; }
    if (workUnits > bpWorkCap) return 'budget';
    let maxDelta = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        pz.rowKnown[x] = grid[y * W + x];
        BP_PRIOR[x] = pz.msgC[y * W + x];
      }
      const r = analyzeLineBP(pz.rowAuto[y], pz.rowKnown, W, BP_PRIOR);
      if (!r.ok) return 'contradiction';
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        if (grid[idx] !== 0) continue;
        // Extrinsic message: the row's marginal at this cell already
        // includes the column's incoming message (it was the prior),
        // so divide that contribution back out before storing the
        // row's own message. Without this, the two directions count
        // each other's evidence twice and the beliefs run away to
        // 0/1 within a few sweeps.
        const ext = extrinsic(r.marg[x], BP_PRIOR[x]);
        const nv = BP_DAMP * pz.msgR[idx] + (1 - BP_DAMP) * ext;
        const d = Math.abs(nv - pz.msgR[idx]);
        if (d > maxDelta) maxDelta = d;
        pz.msgR[idx] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        pz.colKnown[y] = grid[y * W + x];
        BP_PRIOR[y] = pz.msgR[y * W + x];
      }
      const r = analyzeLineBP(pz.colAuto[x], pz.colKnown, H, BP_PRIOR);
      if (!r.ok) return 'contradiction';
      for (let y = 0; y < H; y++) {
        const idx = y * W + x;
        if (grid[idx] !== 0) continue;
        // Extrinsic message, as in the row sweep above.
        const ext = extrinsic(r.marg[y], BP_PRIOR[y]);
        const nv = BP_DAMP * pz.msgC[idx] + (1 - BP_DAMP) * ext;
        const d = Math.abs(nv - pz.msgC[idx]);
        if (d > maxDelta) maxDelta = d;
        pz.msgC[idx] = nv;
      }
    }
    if (maxDelta < BP_TOL) break;
  }
  for (let i = 0; i < total; i++) {
    if (grid[i] !== 0) continue;
    let r = pz.msgR[i];
    let c = pz.msgC[i];
    if (r < 1e-6) r = 1e-6; else if (r > 1 - 1e-6) r = 1 - 1e-6;
    if (c < 1e-6) c = 1e-6; else if (c > 1 - 1e-6) c = 1 - 1e-6;
    const f = r * c;
    const e = (1 - r) * (1 - c);
    pz.belief[i] = f / (f + e);
  }
  return 'ok';
}

// Apply a batch of BP-confident cells at their MAP values,
// bisecting on contradiction: a subset that propagates cleanly is
// kept, a subset that contradicts is split, and a single cell that
// contradicts on its own is reported as rejected — its MAP value
// is refuted at the current state, so (whenever the current state
// is satisfiable) the opposite value is proven. Accepted fixes
// stay applied. Returns { rejected, solved, aborted }.
function fixBatch(pz, cells) {
  if (cells.length === 0) return { rejected: [], solved: false, aborted: false };
  if (workUnits > GLOBAL_WORK_LIMIT) { globalExceeded = true; return { rejected: cells, solved: false, aborted: true }; }
  const { W, grid } = pz;
  const snap = snapshotState(pz);
  for (const cell of cells) {
    if (grid[cell] !== 0) continue; // settled by an earlier subset's propagation
    grid[cell] = pz.belief[cell] >= 0.5 ? 1 : 2;
    pz.assump[cell] = grid[cell]; // a decimation guess, not an exact deduction
    pz.unknown--;
    pz.rowDirty[(cell / W) | 0] = 1;
    pz.colDirty[cell % W] = 1;
  }
  const st = propagate(pz);
  if (st === 'solved') return { rejected: [], solved: true, aborted: false };
  if (st === 'ok') return { rejected: [], solved: false, aborted: false };
  restoreState(pz, snap);
  if (cells.length === 1) return { rejected: cells, solved: false, aborted: false };
  const mid = cells.length >> 1;
  const a = fixBatch(pz, cells.slice(0, mid));
  if (a.solved || a.aborted) return a;
  const b = fixBatch(pz, cells.slice(mid));
  return { rejected: a.rejected.concat(b.rejected), solved: b.solved, aborted: b.aborted };
}

// BP decimation. Batch phase (iterative, monotone): ask BP for its
// confident cells, fix them through fixBatch (wrong guesses are
// isolated by bisection and flipped to their proven opposite), and
// repeat at the new state. Endgame phase (recursive): when BP has
// nothing confident left, hand a small remaining core to the exact
// search from the current decimated state, or branch on the single
// most biased cell with backtracking over decimation decisions.
// Returns true when the grid is solved.
function bpDecimate(pz, depth) {
  if (depth > 3000) return false;
  if (workUnits > GLOBAL_WORK_LIMIT) { globalExceeded = true; return false; }
  if (workUnits - workBase > puzzleWorkLimit) { budgetExceeded = true; return false; }
  const st = propagate(pz);
  if (st === 'solved') return true;
  if (st === 'contradiction') return false;
  if (budgetExceeded || globalExceeded) return false;
  const { W, H, grid } = pz;
  const total = W * H;
  // Failure anywhere in the heuristic phases restores this entry
  // state (exact deductions only), so the caller's exact search
  // never inherits a poisoned grid.
  const entrySnap = snapshotState(pz);
  const roundSnaps = []; // state at the start of each decimation round, for the CDCL cascade
  let stale = false;
  for (;;) {
    if (workUnits > GLOBAL_WORK_LIMIT) { globalExceeded = true; restoreState(pz, entrySnap); return false; }
    if (workUnits - workBase > puzzleWorkLimit) { budgetExceeded = true; restoreState(pz, entrySnap); return false; }
    const bpBefore = workUnits;
    const br = bpRun(pz);
    if (br === 'contradiction') { restoreState(pz, entrySnap); return false; }
    if (budgetExceeded || globalExceeded) { restoreState(pz, entrySnap); return false; }
    // If BP stopped on its own sub-cap before completing even one
    // full sweep, the beliefs were not refreshed at this state and
    // decimating on stale beliefs just thrashes.
    if (br === 'budget' && workUnits - bpBefore < 3 * (W + H)) { stale = true; break; }
    const batchCells = [];
    for (let i = 0; i < total; i++) {
      if (grid[i] !== 0) continue;
      if (Math.abs(pz.belief[i] - 0.5) >= BP_BATCH_BIAS) batchCells.push(i);
    }
    if (batchCells.length < 2) break;
    batchCells.sort((a, b) => Math.abs(pz.belief[b] - 0.5) - Math.abs(pz.belief[a] - 0.5) || a - b);
    const roundCells = batchCells.slice(0, BP_BATCH_CAP);
    const roundSnap = snapshotState(pz);
    roundSnaps.push(roundSnap);
    const res = fixBatch(pz, roundCells);
    if (res.solved) return true;
    if (res.aborted) { restoreState(pz, entrySnap); return false; }
    if (res.rejected.length > 0) {
      let flipContra = false;
      for (const cell of res.rejected) {
        if (grid[cell] !== 0) continue;
        grid[cell] = pz.belief[cell] >= 0.5 ? 2 : 1; // opposite of the refuted MAP value
        pz.assump[cell] = grid[cell]; // still a guess-driven fix (premised on this round's other fixes)
        pz.unknown--;
        pz.rowDirty[(cell / W) | 0] = 1;
        pz.colDirty[cell % W] = 1;
      }
      const st2 = propagate(pz);
      if (st2 === 'solved') return true;
      if (st2 === 'contradiction') flipContra = true;
      if (flipContra) {
        // A flip contradicted: some accepted fix in this round (or
        // the flip's own premise) was wrong. Restore the round,
        // re-apply only the accepted fixes (fixBatch is
        // deterministic, so this reproduces them exactly), and
        // move to the endgame with the smaller core.
        restoreState(pz, roundSnap);
        fixBatch(pz, roundCells);
        if (pz.unknown === 0) return propagate(pz) === 'solved';
        break;
      }
    }
    if (pz.unknown === 0) return propagate(pz) === 'solved';
  }
  const cands = [];
  if (!stale) {
    for (let i = 0; i < total; i++) {
      if (grid[i] !== 0) continue;
      const bias = Math.abs(pz.belief[i] - 0.5);
      if (bias >= BP_MIN_BIAS) cands.push([bias, i]);
    }
    cands.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  }
  // Endgame: BP has nothing confident left to fix (or its beliefs
  // went stale) while the remaining core is small. Hand the current
  // decimated state — not the restored entry state — to the exact
  // search with a bounded slice of the budget. If the search proves
  // the state dead, returning false makes decimation backtrack one
  // decision; a solution found here is exact.
  // Small remaining core with BP beliefs available: a dedicated
  // depth-first search that branches on the most biased unknown
  // cell (beliefs refreshed every few levels while BP budget
  // remains). Far cheaper per node than re-running the whole
  // decimation loop, so it explores much more of the core.
  if (pz.unknown <= 400 && pz.msgR) {
    // v6: try the CDCL core endgame first. 'dead' is a proof that
    // this decimated state has no completion, so it backtracks
    // exactly like an exhausted core search; 'unknown' (budget or
    // size) falls through to the core search unchanged.
    const cd = cdclEndgame(pz, entrySnap, roundSnaps);
    if (cd === 'solved') return true;
    if (cd === 'dead') { restoreState(pz, entrySnap); return false; }
    if (globalExceeded) { restoreState(pz, entrySnap); return false; }
    if (coreSearch(pz, 0)) return true;
    if (globalExceeded) { restoreState(pz, entrySnap); return false; }
    budgetExceeded = false; // the puzzle cap inside coreSearch may have set it; the caller's search re-checks it itself
    restoreState(pz, entrySnap);
    return false;
  }
  if (stale || cands.length === 0 || (pz.unknown <= 200 && cands[0][0] < BP_BATCH_BIAS)) {
    if (pz.unknown > 400) { restoreState(pz, entrySnap); return false; } // core too large for this handoff
    const savedLimit = puzzleWorkLimit;
    const used = workUnits - workBase;
    puzzleWorkLimit = Math.min(savedLimit, used + BP_ENDGAME_WORK);
    const okSearch = search(pz);
    puzzleWorkLimit = savedLimit;
    if (okSearch) return true;
    if (globalExceeded) { restoreState(pz, entrySnap); return false; }
    budgetExceeded = false; // the artificial endgame cap may have set it
    restoreState(pz, entrySnap);
    return false;
  }
  const cell = cands[0][1];
  const first = pz.belief[cell] >= 0.5 ? 1 : 2;
  for (const v of [first, 3 - first]) {
    const snap = snapshotState(pz);
    grid[cell] = v;
    pz.unknown--;
    pz.rowDirty[(cell / W) | 0] = 1;
    pz.colDirty[cell % W] = 1;
    if (bpDecimate(pz, depth + 1)) return true;
    restoreState(pz, snap);
    if (budgetExceeded || globalExceeded) return false;
  }
  restoreState(pz, entrySnap);
  return false;
}

// ------------------------------------------------- CDCL core endgame
//
// When BP decimation stalls on a small residual core, encode that
// core exactly and hand it to a small CDCL SAT solver written for
// this file (two-watched literals, 1-UIP clause learning, VSIDS
// with index tie-breaks, Luby restarts). No clock anywhere: the
// only cutoff is a conflict counter.
//
// Which cells are variables:
//   - every still-unknown cell;
//   - up to CDCL_SOFT_CAP cells that decimation fixed
//     probabilistically (pz.assump) during the current decimation
//     call and that share a line with an unknown cell, weakest
//     belief first. A soft cell is NOT a hard unit: it enters
//     through a selector variable with the clause (not sel or
//     cell = guessed value), and the solver is free to set sel
//     false and flip the cell — the assumption relaxation. Its
//     phase and activity still make the solver try the BP value
//     first, so a correct guess costs nothing.
// Every other known cell is a hard constant: those were derived
// by exact propagation (or fixed by an ancestor decimation level,
// whose own backtracking handles them), and exact deductions are
// the only cells that may be hard.
//
// Encoding: for every line touching a variable cell, the line's
// automaton is encoded with one auxiliary variable per (position,
// live state) where the live-state set (forward-reachable and
// backward-reachable under the line's constant cells) has size at
// least two; outside the span of variable cells the path is
// forced, so those positions need no variable. Clauses: exactly
// one state per position, and every (state, cell value) step
// implies the automaton's successor state. A model therefore
// restricts to a genuine completion of the grid, and every
// completion induces a model: the encoding is exact.
const CDCL_SOFT_CAP = 32;
const CDCL_CONFLICT_BUDGET = Number(process.env.CDCL_CONFLICT_BUDGET ?? 120000);
const CDCL_CASCADE_BUDGET = Number(process.env.CDCL_CASCADE_BUDGET ?? 200000);
const CDCL_MAX_VARS = 500000;
const CDCL_MAX_CLAUSES = 1600000;
// v7: cascade (deep) instances get much tighter caps. Relaxing
// rounds grows the instance fast, and the deep levels past a
// certain size have near-zero yield for a large memory cost: one
// 92k-variable / 249k-clause build ratchets the process peak RSS
// and is never returned by the GC. Every observed winning level
// is far below these caps (largest: ~27k vars / ~78k clauses).
const CDCL_DEEP_MAX_VARS = Number(process.env.CDCL_DEEP_MAX_VARS ?? 40000);
const CDCL_DEEP_MAX_CLAUSES = Number(process.env.CDCL_DEEP_MAX_CLAUSES ?? 130000);
// v7: the solver also counts watched-literal scans (one per clause
// visited during propagation) and unit propagations. Measured on
// the practice/gen cores, scans per conflict run ~350 on small
// instances and ~1600 on the large cascade instances (most
// assignments there come from propagation, not decisions), so a
// pure conflict counter underprices wide instances several-fold.
// But charging scans as the primary meter (tried at 1000/work
// unit) starved the endgame: v6's conflict accounting had been
// calibrated into the global budget, and the scan-honest rate
// cut effective endgame budgets ~5x, losing gen4 i007. The
// adopted scheme keeps v6's conflict meter and adds scans as
// (a) a surcharge of one work unit per CDCL_SCANS_PER_WORK scans
// on top of the conflict charge, and (b) a per-attempt cap of
// CDCL_MAX_SCANS_PER_CONFLICT scans per conflict of budget, so a
// pathological instance whose propagation explodes relative to
// its conflicts is still cut off deterministically.
const CDCL_SCANS_PER_WORK = Number(process.env.CDCL_SCANS_PER_WORK ?? 20000);
const CDCL_CONFLICTS_PER_WORK = Number(process.env.CDCL_CONFLICTS_PER_WORK ?? 4);
const CDCL_MAX_SCANS_PER_CONFLICT = Number(process.env.CDCL_MAX_SCANS_PER_CONFLICT ?? 2500);
// v7: learnt-clause database reduction, kept as a safety valve
// for very long solves only. When the learnt count passes a high
// growing threshold, the worst quarter (by LBD, then clause
// activity; glue clauses spared) is deleted, sparing clauses that
// currently reason a trail assignment, and the literal pool is
// compacted. Calibration on the gen4 cores showed aggressive
// reduction (threshold ~2k) is a net LOSS on these structured
// instances — conflicts +18% and peak RSS up, because the solves
// here are budget-bounded (tens of thousands of conflicts, so
// the learnt store stays modest) while compaction copies and
// lost lemmas cost real work. The observed peak-RSS driver is
// instance size, bounded separately by the deep-instance caps.
const CDCL_REDUCE_FIRST = Number(process.env.CDCL_REDUCE_FIRST ?? 30000);
const CDCL_REDUCE_GROWTH = Number(process.env.CDCL_REDUCE_GROWTH ?? 1.15);
let cdclConflictsTotal = 0; // diagnostics only
let cdclScansTotal = 0; // diagnostics only

// Two instance shapes share this builder:
//   shallow (deep = false): constants are the current grid minus
//     the soft cells; phases come from BP beliefs.
//   deep (deep = true): constants are the decimation entry grid
//     (exact deductions only); every cell that was unknown at
//     entry is a variable, phased at the value decimation gave
//     it (or its belief when still unknown). This is the full
//     relaxation: cells propagation derived from a wrong guess
//     are variables again, so a poisoned decimation can still be
//     rescued. Used only when the shallow instance proves the
//     current state dead.
function buildCoreSat(pz, entryGrid, deep) {
  const { W, H, grid } = pz;
  const total = W * H;
  const maxVars = deep ? CDCL_DEEP_MAX_VARS : CDCL_MAX_VARS;
  const maxClauses = deep ? CDCL_DEEP_MAX_CLAUSES : CDCL_MAX_CLAUSES;
  const base = deep ? entryGrid : grid;
  const isVar = new Uint8Array(total);
  for (let i = 0; i < total; i++) if (base[i] === 0) isVar[i] = 1;
  let soft = [];
  if (!deep) {
    // Soft candidates: decimation guesses from this call (unknown
    // in the entry state), still at their guessed value, on a line
    // that still has an unknown cell.
    const softCand = [];
    for (let i = 0; i < total; i++) {
      if (grid[i] === 0 || pz.assump[i] === 0 || pz.assump[i] !== grid[i]) continue;
      if (entryGrid[i] !== 0) continue;
      const x = i % W, y = (i / W) | 0;
      let adj = false;
      for (let xx = 0; xx < W && !adj; xx++) if (grid[y * W + xx] === 0) adj = true;
      for (let yy = 0; yy < H && !adj; yy++) if (grid[yy * W + x] === 0) adj = true;
      if (adj) softCand.push(i);
    }
    softCand.sort((a, b) => Math.abs(pz.belief[a] - 0.5) - Math.abs(pz.belief[b] - 0.5) || a - b);
    soft = softCand.slice(0, CDCL_SOFT_CAP);
    for (const i of soft) isVar[i] = 1;
  }

  let nVars = 0;
  const cellVar = new Int32Array(total); // var id per variable cell, else 0
  const cellVars = []; // [cell, varId] in allocation order
  const phase = [false]; // 1-based; index 0 unused
  const activity = [0];
  const alloc = (ph, act) => {
    nVars++;
    phase.push(ph);
    activity.push(act);
    return nVars;
  };
  for (let i = 0; i < total; i++) {
    if (!isVar[i]) continue;
    const b = pz.belief ? pz.belief[i] : 0.5;
    let vid;
    if (deep && grid[i] !== 0) {
      // Decimation settled this cell: phase at its value, and let
      // the least certain guesses be decided earliest.
      vid = alloc(grid[i] === 1, 50 + 600 * (1 - Math.abs(b - 0.5) * 2));
    } else {
      vid = alloc(b >= 0.5, 100 + 1000 * Math.abs(b - 0.5));
    }
    cellVar[i] = vid;
    cellVars.push([i, vid]);
  }
  const clauses = [];
  const pushClause = (lits) => {
    clauses.push(lits);
    return clauses.length <= maxClauses && nVars <= maxVars;
  };

  // Encode one line. vals[k]: 0 = variable cell, 1 = filled
  // constant, 2 = empty constant. vids[k]: SAT var id when
  // vals[k] === 0. Returns false when the line is unsatisfiable
  // under its constants (hard UNSAT) or the size caps are hit
  // (the caller distinguishes via the caps check).
  const encodeLine = (auto, n, vals, vids) => {
    const { S, start, accept, transE, transF } = auto;
    const allowF = (k) => vals[k] !== 2;
    const allowE = (k) => vals[k] !== 1;
    const F = new Uint8Array((n + 1) * S);
    const B = new Uint8Array((n + 1) * S);
    F[start] = 1;
    for (let k = 0; k < n; k++) {
      for (let s = 0; s < S; s++) {
        if (!F[k * S + s]) continue;
        if (allowE(k) && transE[s] >= 0) F[(k + 1) * S + transE[s]] = 1;
        if (allowF(k) && transF[s] >= 0) F[(k + 1) * S + transF[s]] = 1;
      }
    }
    B[n * S + accept] = 1;
    for (let k = n - 1; k >= 0; k--) {
      for (let s = 0; s < S; s++) {
        if ((allowE(k) && transE[s] >= 0 && B[(k + 1) * S + transE[s]]) ||
            (allowF(k) && transF[s] >= 0 && B[(k + 1) * S + transF[s]])) B[k * S + s] = 1;
      }
    }
    const live = []; // live state list per position
    for (let k = 0; k <= n; k++) {
      const list = [];
      for (let s = 0; s < S; s++) if (F[k * S + s] && B[k * S + s]) list.push(s);
      if (list.length === 0) return false;
      live.push(list);
    }
    // Auxiliary state variables where a position is not forced.
    const aux = new Int32Array((n + 1) * S); // var id or 0
    for (let k = 0; k <= n; k++) {
      if (live[k].length < 2) continue;
      for (const s of live[k]) {
        aux[k * S + s] = alloc(false, 1);
        if (nVars > maxVars) return false;
      }
      if (!pushClause(live[k].map((s) => aux[k * S + s]))) return false; // at least one state
      // At most one state: pairwise for short lists, otherwise a
      // sequential counter (Sinz) encoding, linear in the list.
      const xs = live[k].map((s) => aux[k * S + s]);
      if (xs.length <= 8) {
        for (let a = 0; a < xs.length; a++) {
          for (let b = a + 1; b < xs.length; b++) {
            if (!pushClause([-xs[a], -xs[b]])) return false;
          }
        }
      } else {
        const sv = [];
        for (let j = 0; j < xs.length - 1; j++) {
          sv.push(alloc(false, 1));
          if (nVars > maxVars) return false;
        }
        if (!pushClause([-xs[0], sv[0]])) return false;
        for (let j = 1; j < xs.length - 1; j++) {
          if (!pushClause([-xs[j], sv[j]])) return false;
          if (!pushClause([-sv[j - 1], sv[j]])) return false;
          if (!pushClause([-xs[j], -sv[j - 1]])) return false;
        }
        if (!pushClause([-xs[xs.length - 1], -sv[sv.length - 1]])) return false;
      }
    }
    // Transition clauses.
    for (let k = 0; k < n; k++) {
      for (const s of live[k]) {
        const sLit = live[k].length >= 2 ? aux[k * S + s] : 0;
        for (let v = 0; v < 2; v++) { // 0 = empty, 1 = filled
          if (v === 0 && !allowE(k)) continue;
          if (v === 1 && !allowF(k)) continue;
          const t = v === 1 ? transF[s] : transE[s];
          const cellLit = vals[k] === 0 ? (v === 1 ? vids[k] : -vids[k]) : 0;
          if (t < 0 || !(F[(k + 1) * S + t] && B[(k + 1) * S + t])) {
            // (state s, value v) is a dead combination: forbid it.
            const parts = [];
            if (sLit) parts.push(-sLit);
            if (cellLit) parts.push(-cellLit);
            if (parts.length === 0) return false; // constants alone contradict
            if (!pushClause(parts)) return false;
            continue;
          }
          if (live[k + 1].length < 2) continue; // successor state is forced: nothing to imply
          const parts = [];
          if (sLit) parts.push(-sLit);
          if (cellLit) parts.push(-cellLit);
          parts.push(aux[(k + 1) * S + t]);
          if (!pushClause(parts)) return false;
        }
      }
    }
    return true;
  };

  const vals = new Int8Array(71);
  const vids = new Int32Array(71);
  for (let y = 0; y < H; y++) {
    let has = false;
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      vals[x] = isVar[i] ? 0 : base[i];
      vids[x] = cellVar[i];
      if (isVar[i]) has = true;
    }
    if (!has) continue;
    if (!encodeLine(pz.rowAuto[y], W, vals, vids)) {
      return clauses.length > maxClauses || nVars > maxVars ? null : { unsatHard: true };
    }
  }
  for (let x = 0; x < W; x++) {
    let has = false;
    for (let y = 0; y < H; y++) {
      const i = y * W + x;
      vals[y] = isVar[i] ? 0 : base[i];
      vids[y] = cellVar[i];
      if (isVar[i]) has = true;
    }
    if (!has) continue;
    if (!encodeLine(pz.colAuto[x], H, vals, vids)) {
      return clauses.length > maxClauses || nVars > maxVars ? null : { unsatHard: true };
    }
  }
  // Selector clauses for soft cells: (not sel or cell = guess).
  for (const cell of soft) {
    const sel = alloc(true, 1e6);
    const lit = grid[cell] === 1 ? cellVar[cell] : -cellVar[cell];
    if (!pushClause([-sel, lit])) return null;
  }
  if (nVars > maxVars || clauses.length > maxClauses) return null;
  return { nVars, clauses, phase, activity, cellVars, soft };
}

// A compact CDCL solver. Deterministic: fixed heap tie-breaks
// (higher activity, then lower variable id), Luby restarts, and
// deterministic budgets as the only cutoffs: a conflict count and
// a watched-literal scan count (v7). Learnt clauses carry an LBD
// and an activity; at restarts the learnt database is reduced
// (worst quarter by LBD/activity deleted, glue clauses and
// current reasons spared) and the literal pool compacted,
// bounding memory on long solves.
function cdclSolve(nVars, clauses, phaseInit, actInit, budget) {
  const conflictBudget = budget.conflicts;
  const scanBudget = budget.scans;
  const assign = new Int8Array(nVars + 1); // 0 unassigned, 1 true, -1 false
  const lvl = new Int32Array(nVars + 1);
  const reason = new Int32Array(nVars + 1).fill(-1);
  const activity = new Float64Array(nVars + 1);
  const savedPhase = new Int8Array(nVars + 1);
  for (let v = 1; v <= nVars; v++) {
    activity[v] = actInit[v] || 0;
    savedPhase[v] = phaseInit[v] ? 1 : -1;
  }
  let pool = [];
  let cOff = [];
  let cSize = [];
  let cLearn = []; // per clause: learnt (reducible) or original
  let cLbd = []; // per learnt clause: literal block distance
  let cAct = []; // per clause: activity (bumped on conflict use)
  let watch = new Map(); // literal -> array of clause ids watching it
  let learntCount = 0;
  let clauseInc = 1;
  let scans = 0; // clause visits inside propagate
  let props = 0; // unit propagations performed
  const watchPush = (lit, ci) => {
    let a = watch.get(lit);
    if (!a) { a = []; watch.set(lit, a); }
    a.push(ci);
  };
  const addClause = (lits, learnt = false, lbd = 0) => {
    const ci = cOff.length;
    cOff.push(pool.length);
    cSize.push(lits.length);
    cLearn.push(learnt);
    cLbd.push(lbd);
    cAct.push(0);
    if (learnt) learntCount++;
    for (const l of lits) pool.push(l);
    watchPush(lits[0], ci);
    if (lits.length > 1) watchPush(lits[1], ci);
    return ci;
  };
  const bumpClause = (ci) => {
    cAct[ci] += clauseInc;
    if (cAct[ci] > 1e100) {
      for (let i = 0; i < cAct.length; i++) cAct[i] *= 1e-100;
      clauseInc *= 1e-100;
    }
  };
  for (const c of clauses) {
    if (c.length === 0) return { status: 'unsat', conflicts: 0, scans: 0, props: 0 };
    addClause(c);
  }
  const trail = [];
  const trailLim = [];
  let qhead = 0;
  let decisionLevel = 0;
  const valueLit = (l) => {
    const a = assign[l < 0 ? -l : l];
    return a === 0 ? 0 : (l > 0 ? a : -a);
  };
  const enqueue = (l, rsn) => {
    const v = l < 0 ? -l : l;
    const val = l > 0 ? 1 : -1;
    if (assign[v] !== 0) return assign[v] === val;
    assign[v] = val;
    savedPhase[v] = val;
    lvl[v] = decisionLevel;
    reason[v] = rsn;
    trail.push(l);
    return true;
  };
  // Decision heap: max activity, ties to the lower variable id.
  const heap = [];
  const inHeap = new Int32Array(nVars + 1).fill(-1);
  const heapLess = (a, b) => activity[a] > activity[b] || (activity[a] === activity[b] && a < b);
  const heapSwap = (i, j) => {
    const t = heap[i]; heap[i] = heap[j]; heap[j] = t;
    inHeap[heap[i]] = i; inHeap[heap[j]] = j;
  };
  const heapUp = (i) => {
    const v = heap[i];
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!heapLess(v, heap[p])) break;
      heap[i] = heap[p]; inHeap[heap[i]] = i; i = p;
    }
    heap[i] = v; inHeap[v] = i;
  };
  const heapDown = (i) => {
    const v = heap[i];
    for (;;) {
      let c = 2 * i + 1;
      if (c >= heap.length) break;
      if (c + 1 < heap.length && heapLess(heap[c + 1], heap[c])) c++;
      if (!heapLess(heap[c], v)) break;
      heap[i] = heap[c]; inHeap[heap[i]] = i; i = c;
    }
    heap[i] = v; inHeap[v] = i;
  };
  const heapInsert = (v) => {
    if (inHeap[v] >= 0) return;
    inHeap[v] = heap.length;
    heap.push(v);
    heapUp(heap.length - 1);
  };
  const heapPop = () => {
    const top = heap[0];
    const last = heap.pop();
    inHeap[top] = -1;
    if (heap.length > 0) {
      heap[0] = last; inHeap[last] = 0;
      heapDown(0);
    }
    return top;
  };
  for (let v = 1; v <= nVars; v++) heapInsert(v);
  let varInc = 1;
  const bump = (v) => {
    activity[v] += varInc;
    if (activity[v] > 1e100) {
      for (let u = 1; u <= nVars; u++) activity[u] *= 1e-100;
      varInc *= 1e-100;
    }
    if (inHeap[v] >= 0) heapUp(inHeap[v]);
  };
  const cancelUntil = (level) => {
    if (decisionLevel <= level) return;
    for (let i = trail.length - 1; i >= trailLim[level]; i--) {
      const v = trail[i] < 0 ? -trail[i] : trail[i];
      assign[v] = 0;
      reason[v] = -1;
      heapInsert(v);
    }
    trail.length = trailLim[level];
    trailLim.length = level;
    qhead = trail.length;
    decisionLevel = level;
  };
  const propagate = () => {
    let confl = -1;
    while (qhead < trail.length) {
      const p = trail[qhead++];
      const ws = watch.get(-p);
      if (!ws) continue;
      let i = 0;
      while (i < ws.length) {
        const ci = ws[i];
        scans++;
        const off = cOff[ci];
        const sz = cSize[ci];
        if (sz === 1) { confl = ci; qhead = trail.length; break; }
        // Keep the falsified watched literal at position 1.
        if (pool[off] === -p) {
          pool[off] = pool[off + 1];
          pool[off + 1] = -p;
        }
        const other = pool[off];
        if (valueLit(other) === 1) { i++; continue; }
        let moved = false;
        for (let k = 2; k < sz; k++) {
          if (valueLit(pool[off + k]) !== -1) {
            const nl = pool[off + k];
            pool[off + k] = pool[off + 1];
            pool[off + 1] = nl;
            watchPush(nl, ci);
            ws.splice(i, 1);
            moved = true;
            break;
          }
        }
        if (moved) continue;
        if (valueLit(other) === -1) { confl = ci; qhead = trail.length; break; }
        if (!enqueue(other, ci)) { confl = ci; qhead = trail.length; break; }
        props++;
        i++;
      }
      if (confl >= 0) break;
    }
    return confl;
  };
  const seen = new Uint8Array(nVars + 1);
  const lbdSeen = new Int32Array(nVars + 2);
  let lbdMark = 0;
  const analyze = (conflCi) => {
    const learnt = [0];
    let pathC = 0;
    let btlevel = 0;
    let ci = conflCi;
    let p = 0;
    let idx = trail.length - 1;
    let first = true;
    do {
      if (ci >= 0) bumpClause(ci);
      const off = cOff[ci];
      const sz = cSize[ci];
      for (let k = 0; k < sz; k++) {
        const q = pool[off + k];
        if (!first && q === p) continue;
        const v = q < 0 ? -q : q;
        if (seen[v] || lvl[v] === 0) continue;
        seen[v] = 1;
        bump(v);
        if (lvl[v] >= decisionLevel) pathC++;
        else {
          learnt.push(q);
          if (lvl[v] > btlevel) btlevel = lvl[v];
        }
      }
      first = false;
      while (!seen[trail[idx] < 0 ? -trail[idx] : trail[idx]]) idx--;
      p = trail[idx];
      idx--;
      seen[p < 0 ? -p : p] = 0;
      pathC--;
      ci = reason[p < 0 ? -p : p];
    } while (pathC > 0);
    learnt[0] = -p;
    for (let k = 1; k < learnt.length; k++) seen[learnt[k] < 0 ? -learnt[k] : learnt[k]] = 0;
    // LBD: distinct decision levels among the learnt literals.
    lbdMark++;
    let lbd = 0;
    for (let k = 0; k < learnt.length; k++) {
      const lv = lvl[learnt[k] < 0 ? -learnt[k] : learnt[k]];
      if (lbdSeen[lv] !== lbdMark) { lbdSeen[lv] = lbdMark; lbd++; }
    }
    return { learnt, btlevel, lbd };
  };
  // Learnt-database reduction (v7): delete the worst quarter of
  // the deletable learnt clauses — higher LBD first, then lower
  // activity — sparing glue clauses (LBD <= 3) and any clause
  // that currently reasons a trail assignment, then compact the
  // literal pool and rebuild the watches so the freed memory is
  // real. Called only at decision level 0 (right after a
  // restart), where the locked set is just the level-0 reasons.
  // Deterministic: the sort keys end with the clause id.
  const reduceDB = () => {
    const locked = new Set();
    for (const l of trail) {
      const r = reason[l < 0 ? -l : l];
      if (r >= 0) locked.add(r);
    }
    const cand = [];
    for (let ci = 0; ci < cOff.length; ci++) {
      // Glue clauses (LBD <= 3) are never deleted: on these
      // structured instances they carry the search, and deleting
      // half the database per round measurably doubled conflict
      // counts on the gen4 cores during v7 calibration.
      if (cLearn[ci] && cLbd[ci] > 3 && !locked.has(ci)) cand.push(ci);
    }
    cand.sort((a, b) => cLbd[a] - cLbd[b] || cAct[b] - cAct[a] || a - b);
    const keep = new Uint8Array(cOff.length).fill(1);
    const nDel = cand.length >> 2; // delete only the worst quarter
    for (let k = cand.length - nDel; k < cand.length; k++) keep[cand[k]] = 0;
    if (nDel === 0) return;
    const remap = new Int32Array(cOff.length).fill(-1);
    const nPool = [];
    const nOff = [];
    const nSize = [];
    const nLearn = [];
    const nLbd = [];
    const nAct = [];
    for (let ci = 0; ci < cOff.length; ci++) {
      if (!keep[ci]) continue;
      remap[ci] = nOff.length;
      nOff.push(nPool.length);
      nSize.push(cSize[ci]);
      nLearn.push(cLearn[ci]);
      nLbd.push(cLbd[ci]);
      nAct.push(cAct[ci]);
      const off = cOff[ci];
      for (let k = 0; k < cSize[ci]; k++) nPool.push(pool[off + k]);
    }
    pool = nPool; cOff = nOff; cSize = nSize;
    cLearn = nLearn; cLbd = nLbd; cAct = nAct;
    learntCount -= nDel;
    for (let v = 1; v <= nVars; v++) {
      if (reason[v] >= 0) reason[v] = remap[reason[v]];
    }
    watch = new Map();
    for (let ci = 0; ci < cOff.length; ci++) {
      watchPush(pool[cOff[ci]], ci);
      if (cSize[ci] > 1) watchPush(pool[cOff[ci] + 1], ci);
    }
  };
  // Unit clauses first (level 0).
  for (let ci = 0; ci < cOff.length; ci++) {
    if (cSize[ci] === 1 && !enqueue(pool[cOff[ci]], ci)) {
      return { status: 'unsat', conflicts: 0, scans, props };
    }
  }
  const luby = (i) => {
    // Luby sequence (i >= 1): 1, 2, 1, 1, 2, 4, ... deterministic.
    let size = 1, seq = 0;
    while (size < i + 1) { seq++; size = 2 * size + 1; }
    let x = i;
    while (size - 1 !== x) {
      size = (size - 1) >> 1;
      seq--;
      x = x % size;
    }
    return 1 << seq;
  };
  let conflicts = 0;
  let restarts = 0;
  let conflictAtRestart = 0;
  let reduceLimit = CDCL_REDUCE_FIRST;
  for (;;) {
    const confl = propagate();
    if (confl >= 0) {
      conflicts++;
      if (decisionLevel === 0) return { status: 'unsat', conflicts, scans, props };
      if (conflicts > conflictBudget || scans > scanBudget) return { status: 'unknown', conflicts, scans, props };
      const { learnt, btlevel, lbd } = analyze(confl);
      cancelUntil(btlevel);
      const ci = addClause(learnt, true, lbd);
      enqueue(learnt[0], ci);
      varInc *= 1 / 0.95;
      clauseInc *= 1 / 0.999;
    } else {
      if (scans > scanBudget) return { status: 'unknown', conflicts, scans, props };
      if (conflicts - conflictAtRestart >= luby(restarts + 1) * 100) {
        restarts++;
        conflictAtRestart = conflicts;
        cancelUntil(0);
        if (learntCount > reduceLimit && nVars >= 3000) {
          reduceDB();
          reduceLimit = Math.floor(reduceLimit * CDCL_REDUCE_GROWTH) + 1;
        }
        continue;
      }
      if (trail.length === nVars) return { status: 'sat', conflicts, scans, props, assign };
      let v = -1;
      while (heap.length > 0) {
        const cand = heapPop();
        if (assign[cand] === 0) { v = cand; break; }
      }
      if (v < 0) return { status: 'sat', conflicts, scans, props, assign };
      trailLim.push(trail.length);
      decisionLevel++;
      enqueue(savedPhase[v] > 0 ? v : -v, -1);
    }
  }
}

// Solve the residual core with CDCL. Returns 'solved' (grid
// completed and re-verified by exact propagation), 'dead' (the
// current decimated state provably has no completion) or
// 'unknown' (no CDCL verdict within budget / instance too large;
// the caller falls back to the v5 core search).
const CDCL_DEBUG = process.env.CDCL_DEBUG === '1';

// Run one CDCL attempt over a built instance and, on SAT, apply
// the model to the grid and re-verify with exact propagation.
// Returns the solver status ('sat' only after verification).
function cdclAttempt(pz, inst, budget) {
  const res = cdclSolve(inst.nVars, inst.clauses, inst.phase, inst.activity, budget);
  cdclConflictsTotal += res.conflicts;
  cdclScansTotal += res.scans;
  // Charge the shared work budget for the encoding and the search:
  // v6's conflict charge plus a watched-literal scan surcharge
  // (v7), so wide propagation-heavy instances pay closer to their
  // real CPU while the run's total effort stays comparable to
  // v5's accounting.
  workUnits += Math.ceil(inst.clauses.length / 50) + Math.ceil(res.conflicts / 4) + Math.ceil(res.scans / CDCL_SCANS_PER_WORK);
  if (workUnits > GLOBAL_WORK_LIMIT) globalExceeded = true;
  if (CDCL_DEBUG) console.error(`cdcl: ${res.status} conflicts=${res.conflicts} scans=${res.scans} props=${res.props} vars=${inst.nVars} clauses=${inst.clauses.length}`);
  if (res.status !== 'sat') return res.status;
  const snap = snapshotState(pz);
  const { W, grid } = pz;
  for (const [cell, vid] of inst.cellVars) {
    const val = res.assign[vid] === 1 ? 1 : 2;
    grid[cell] = val;
    if (pz.assump[cell] !== 0) pz.assump[cell] = val;
    pz.rowDirty[(cell / W) | 0] = 1;
    pz.colDirty[cell % W] = 1;
  }
  let unk = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) unk++;
  pz.unknown = unk;
  if (propagate(pz) === 'solved') return 'sat';
  restoreState(pz, snap);
  return 'unknown'; // unreachable if the encoding is right; stay safe
}

// The budget an attempt may actually use, expressed in solver
// counters. allocWork is the attempt's share of this puzzle's
// remaining fair-share allowance in work units; the level's
// conflict cap applies on top. The conflict budget derives from
// the allocation at CDCL_CONFLICTS_PER_WORK per work unit, and
// the scan budget is that conflict budget times
// CDCL_MAX_SCANS_PER_CONFLICT, so whichever the instance burns
// faster stops it, and CDCL can never starve the puzzles after
// this one.
function cdclBudget(conflictCap, allocWork) {
  const leftWork = puzzleWorkLimit - (workUnits - workBase);
  const work = Math.max(0, Math.min(allocWork, leftWork));
  const conflicts = Math.min(conflictCap, Math.floor(work * CDCL_CONFLICTS_PER_WORK));
  return {
    conflicts,
    scans: conflicts * CDCL_MAX_SCANS_PER_CONFLICT,
  };
}

function cdclEndgame(pz, entrySnap, roundSnaps) {
  // v7: the endgame's CDCL attempts share this puzzle's remaining
  // allowance (as in v6 the endgame may use all of it), split
  // across the levels: the shallow attempt is capped at half, and
  // each cascade level at half of what is left (the last level
  // may use the rest); unspent allowance flows to the next level
  // automatically since only actual charges are tracked. A
  // shallow 'unknown' or a hard contradiction found while
  // encoding the shallow instance no longer ends the endgame
  // (v6 returned at once); the cascade runs with whatever
  // budget remains.
  const cdclWork = Math.max(0, puzzleWorkLimit - (workUnits - workBase));
  const endgameStart = workUnits; // CDCL spend is tracked against cdclWork from here
  const inst = buildCoreSat(pz, entrySnap.grid, false);
  if (!inst) { if (CDCL_DEBUG) console.error('cdcl: shallow instance too large'); return 'unknown'; }
  if (inst.unsatHard) {
    if (CDCL_DEBUG) console.error('cdcl: hard unsat in shallow encoding; cascading');
  } else {
    const st = cdclAttempt(pz, inst, cdclBudget(CDCL_CONFLICT_BUDGET, Math.floor(cdclWork / 2)));
    if (st === 'sat') return 'solved';
    if (CDCL_DEBUG && st === 'unknown') console.error('cdcl: shallow unknown; cascading with remaining budget');
  }
  // The shallow instance is UNSAT: some decimation guess (or a
  // cell propagation derived from one) was wrong, and merely
  // freeing the guesses cannot repair it, because the derived
  // cells stay fixed. Cascade through the decimation rounds from
  // the latest backwards: at each level the instance's constants
  // are that round's starting grid (exact deductions plus the
  // guesses of earlier rounds) and every cell still unknown
  // there is a variable again, phased at the value the final
  // decimation gave it. A level's SAT rescues the puzzle; UNSAT
  // relaxes one round further; the last level is the entry state
  // itself, whose UNSAT is a genuine dead end.
  const bases = [];
  const seenUnk = new Set();
  for (let i = roundSnaps.length - 1; i >= 0; i--) {
    const g = roundSnaps[i].grid;
    let u = 0;
    for (let k = 0; k < g.length; k++) if (g[k] === 0) u++;
    if (seenUnk.has(u)) continue;
    seenUnk.add(u);
    bases.push(g);
  }
  {
    let u = 0;
    for (let k = 0; k < entrySnap.grid.length; k++) if (entrySnap.grid[k] === 0) u++;
    if (!seenUnk.has(u)) bases.push(entrySnap.grid);
  }
  for (let bi = 0; bi < bases.length; bi++) {
    const baseGrid = bases[bi];
    if (workUnits > GLOBAL_WORK_LIMIT) { globalExceeded = true; return 'unknown'; }
    const leftCdcl = cdclWork - (workUnits - endgameStart);
    if (leftCdcl < 1250) return 'unknown'; // too little left to be worth an attempt
    const isLast = bi === bases.length - 1;
    const alloc = isLast ? leftCdcl : Math.floor(leftCdcl / 2);
    const budget = cdclBudget(CDCL_CASCADE_BUDGET, alloc);
    const dinst = buildCoreSat(pz, baseGrid, true);
    if (!dinst) { if (CDCL_DEBUG) console.error('cdcl: cascade instance too large'); return 'unknown'; }
    if (dinst.unsatHard) continue; // this base already contradicts a line: relax further
    const dst = cdclAttempt(pz, dinst, budget);
    if (dst === 'sat') return 'solved';
    if (dst === 'unknown') {
      // v7: an exhausted level no longer ends the cascade; relax
      // one round further with whatever budget remains.
      if (CDCL_DEBUG) console.error('cdcl: cascade level unknown; relaxing further if budget remains');
      continue;
    }
    // UNSAT at this level: relax one round further.
  }
  return 'dead';
}

// Exact depth-first search over a small remaining core, guided by
// the current BP beliefs: branch on the most biased unknown cell,
// BP-preferred value first, exact propagation at every node.
// Beliefs are refreshed every 8 levels while the BP work sub-cap
// lasts. Deterministic (fixed scan order, index tie-breaks) and
// bounded by the ordinary hard work caps.
function coreSearch(pz, depth) {
  if (depth > 4000) return false;
  if (workUnits > GLOBAL_WORK_LIMIT) { globalExceeded = true; return false; }
  if (workUnits - workBase > puzzleWorkLimit) { budgetExceeded = true; return false; }
  const st = propagate(pz);
  if (st === 'solved') return true;
  if (st === 'contradiction') return false;
  if (budgetExceeded || globalExceeded) return false;
  if (depth % 8 === 0 && workUnits < bpWorkCap) {
    if (bpRun(pz) === 'contradiction') return false;
    if (budgetExceeded || globalExceeded) return false;
  }
  const { W, grid } = pz;
  const total = W * pz.H;
  let cell = -1;
  let bestBias = -1;
  for (let i = 0; i < total; i++) {
    if (grid[i] !== 0) continue;
    const b = Math.abs(pz.belief[i] - 0.5);
    if (b > bestBias) { bestBias = b; cell = i; }
  }
  if (cell < 0) return false;
  const first = pz.belief[cell] >= 0.5 ? 1 : 2;
  for (const v of [first, 3 - first]) {
    const snap = snapshotState(pz);
    grid[cell] = v;
    pz.unknown--;
    pz.rowDirty[(cell / W) | 0] = 1;
    pz.colDirty[cell % W] = 1;
    if (coreSearch(pz, depth + 1)) return true;
    restoreState(pz, snap);
    if (budgetExceeded || globalExceeded) return false;
  }
  return false;
}

const PROBE_MAX = 12;
// Soft work ceiling for one in-search probing pass; when a pass hits
// it, the fixes made so far are kept and the search moves on to
// branching (the per-puzzle budget is NOT marked exceeded).
let probeSoftLimit = Infinity;
let probeSoftHit = false;

function search(pz, depth = 0) {
  searchNodes++;
  if (workUnits > GLOBAL_WORK_LIMIT) {
    globalExceeded = true;
    return false;
  }
  if (searchNodes - nodeBase > NODE_LIMIT || workUnits - workBase > puzzleWorkLimit) {
    budgetExceeded = true;
    return false;
  }
  let st = propagate(pz);
  if (st === 'contradiction') return false;
  if (st === 'solved') return true;
  if (budgetExceeded || globalExceeded) return false;
  // Probe the most constrained line while it pays off: trying each of
  // its placements and intersecting the results forces cells that
  // every solution agrees on, without deepening the search.
  for (let round = 0; round < 8; round++) {
    const pick = pickBranchLine(pz);
    if (pick && pick.contradiction) return false;
    if (!pick || pick.count > PROBE_MAX) break;
    const known = lineKnown(pz, pick.isRow, pick.idx);
    const auto = pick.isRow ? pz.rowAuto[pick.idx] : pz.colAuto[pick.idx];
    const n = pick.isRow ? pz.W : pz.H;
    const a = analyzeLine(auto, known, n);
    if (!a.ok) return false;
    const list = enumeratePlacements(auto, known, n, PROBE_MAX);
    if (list === null) break;
    const pr = probeLine(pz, pick.isRow, pick.idx, list);
    if (pr === 'contradiction') return false;
    if (pr === 'solved') return true;
    if (pr === 'stalled') break;
    st = propagate(pz);
    if (st === 'contradiction') return false;
    if (st === 'solved') return true;
    if (budgetExceeded || globalExceeded) return false;
  }
  const pick = pickBranchLine(pz);
  if (pick && pick.contradiction) return false;
  if (pick) {
    const known = lineKnown(pz, pick.isRow, pick.idx);
    const auto = pick.isRow ? pz.rowAuto[pick.idx] : pz.colAuto[pick.idx];
    const n = pick.isRow ? pz.W : pz.H;
    const a = analyzeLine(auto, known, n);
    if (!a.ok) return false;
    const list = enumeratePlacements(auto, known, n, PLACEMENT_CAP);
    if (list !== null) {
      for (const mask of list) {
        const snap = snapshotState(pz);
        applyPlacement(pz, pick.isRow, pick.idx, mask);
        if (search(pz, depth + 1)) return true;
        if (budgetExceeded || globalExceeded) return false;
        restoreState(pz, snap);
      }
      return false;
    }
  }
  // Every line has many placements: branch on one cell. With BP
  // beliefs available, take the most biased unknown cell and try
  // its BP-preferred value first; otherwise the first unknown cell
  // of the line with the fewest unknown cells, filled first.
  let cell = -1;
  let order = null;
  if (guideBelief) {
    let bestBias = -1;
    const total = pz.W * pz.H;
    for (let i = 0; i < total; i++) {
      if (pz.grid[i] !== 0) continue;
      const b = Math.abs(guideBelief[i] - 0.5);
      if (b > bestBias) { bestBias = b; cell = i; }
    }
    if (cell >= 0) order = guideBelief[cell] >= 0.5 ? [1, 2] : [2, 1];
  }
  if (cell < 0) {
    const bc = branchCell(pz);
    if (bc.cell < 0) return false; // no unknown cells but not solved: contradiction upstream
    cell = bc.cell;
    order = [1, 2];
  }
  const cx = cell % pz.W, cy = (cell / pz.W) | 0;
  for (const v of order) {
    const snap = snapshotState(pz);
    pz.grid[cy * pz.W + cx] = v;
    pz.unknown--;
    pz.rowDirty[cy] = 1;
    pz.colDirty[cx] = 1;
    if (search(pz, depth + 1)) return true;
    if (budgetExceeded || globalExceeded) return false;
    restoreState(pz, snap);
  }
  return false;
}

function gridText(pz) {
  const { W, H, grid } = pz;
  const rows = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === 1 ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// Independent check: recompute every line's clues from the grid and
// compare with the puzzle. Used only as a DEBUG assertion in solvePuzzle.
function verifyGrid(p, pz) {
  const { W, H, grid } = pz;
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === 1) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    const cells = [];
    for (let x = 0; x < W; x++) cells.push(grid[y * W + x]);
    if (!same(clueOf(cells), p.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const cells = [];
    for (let y = 0; y < H; y++) cells.push(grid[y * W + x]);
    if (!same(clueOf(cells), p.cols[x])) return false;
  }
  return true;
}

function solvePuzzle(p) {
  workBase = workUnits;
  nodeBase = searchNodes;
  budgetExceeded = false;
  guideBelief = null;
  // Fair-share cap: this puzzle may use its share of what is left of
  // the global budget (at least 60k units), so later puzzles are
  // never starved by an early hard one.
  puzzleWorkLimit = Math.max(60000, Math.floor((GLOBAL_WORK_LIMIT - workUnits) / puzzlesLeft));
  const pz = makePuzzle(p);
  let st = propagate(pz);
  if (st === 'solved') return gridText(pz);
  if (st === 'contradiction') return gridText(pz); // cannot happen for a drawn puzzle; still answer in format
  if (!globalExceeded) {
    // Cell probing at the root: usually the strongest single step
    // after line propagation, and it often settles the medium
    // puzzles outright. Passes repeat while they move cells (the
    // reduction accelerates as cells settle, so no pass cap). For
    // large puzzles the passes share a soft cap of half the puzzle
    // allowance, so the search phase always gets its turn.
    const bigPuzzle = p.width * p.height > 2500;
    for (;;) {
      if (bigPuzzle) {
        probeSoftLimit = workBase + Math.min(Math.floor(puzzleWorkLimit / 2), PROBE_BIG_CAP);
        probeSoftHit = false;
      }
      const pr = cellProbePass(pz);
      probeSoftLimit = Infinity;
      if (bigPuzzle && probeSoftHit) break;
      if (pr === 'solved') return gridText(pz);
      if (pr === 'contradiction') return gridText(pz);
      if (pr === 'budget' || pr === 'stalled') break;
      st = propagate(pz);
      if (st === 'solved') return gridText(pz);
      if (st === 'contradiction') return gridText(pz);
      if (globalExceeded || budgetExceeded) break;
    }
  }
  if (globalExceeded) return gridText(pz); // run budget spent: answer the propagated grid
  // Belief-propagation phase: the exact methods stalled, so let BP
  // estimate every unknown cell from both directions at once. BP
  // gets at most BP_WORK_FRACTION of this puzzle's allowance, so
  // the exact search always keeps the rest of the budget.
  if (BP_MODE !== 'off' && !budgetExceeded) {
    bpWorkCap = workBase + Math.floor(puzzleWorkLimit * BP_WORK_FRACTION);
    if (BP_MODE === 'dec' || BP_MODE === 'both') {
      if (bpDecimate(pz, 0)) {
        if (DEBUG && !verifyGrid(p, pz)) console.error('BUG: BP decimation claimed solved but grid fails verification');
        return gridText(pz);
      }
      const st2 = propagate(pz);
      if (st2 === 'solved') return gridText(pz);
    }
    if ((BP_MODE === 'guide' || BP_MODE === 'both') && !globalExceeded && !budgetExceeded) {
      bpWorkCap = workBase + Math.floor(puzzleWorkLimit * BP_WORK_FRACTION);
      if (bpRun(pz) === 'ok') guideBelief = pz.belief;
    }
  }
  if (search(pz)) {
    if (DEBUG && !verifyGrid(p, pz)) console.error('BUG: search claimed solved but grid fails verification');
    return gridText(pz);
  }
  // Over budget or search failed: answer the propagated partial grid
  // with unknowns as '.', which is always well-formed.
  return gridText(pz);
}

// ------------------------------------------------------------------ main

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I, { withFileTypes: true })
  .filter((d) => d.isDirectory())
  .map((d) => d.name)
  .sort();
for (let ii = 0; ii < ids.length; ii++) {
  const id = ids[ii];
  puzzlesLeft = ids.length - ii;
  const before = { work: workUnits, nodes: searchNodes };
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const text = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), text);
  if (DEBUG) {
    console.error(`${id}: ${puzzle.width}x${puzzle.height} work=${workUnits - before.work} nodes=${searchNodes - before.nodes} budgetExceeded=${budgetExceeded}`);
  }
}
if (DEBUG) console.error(`total work=${workUnits} nodes=${searchNodes} budgetExceeded=${budgetExceeded}`);
