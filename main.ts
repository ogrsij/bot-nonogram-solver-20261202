// Nonogram solver: exact line DP propagation + backtracking search.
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
const GLOBAL_WORK_LIMIT = 500000;

let workUnits = 0; // line analyses performed (cumulative over the run)
let searchNodes = 0; // search nodes entered (cumulative over the run)
let budgetExceeded = false; // this puzzle's work budget is spent
let globalExceeded = false; // the run's total work budget is spent
let workBase = 0; // workUnits at the start of the current puzzle
let nodeBase = 0; // searchNodes at the start of the current puzzle
let puzzleWorkLimit = WORK_LIMIT; // this puzzle's work allowance
let puzzlesLeft = 1; // puzzles remaining including the current one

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
  return { grid: pz.grid.slice(), unknown: pz.unknown, rowDirty: pz.rowDirty.slice(), colDirty: pz.colDirty.slice() };
}
function restoreState(pz, snap) {
  pz.grid.set(snap.grid);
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

const PROBE_MAX = 12;
// Soft work ceiling for a probing pass; when a pass hits it, the
// fixes made so far are kept and probing stops for now (the
// per-puzzle budget is NOT marked exceeded).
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
  // Every line has many placements: branch on the first unknown cell
  // of the line with the fewest unknown cells.
  const bc = branchCell(pz);
  if (bc.cell < 0) return false; // no unknown cells but not solved: contradiction upstream
  const cx = bc.cell % pz.W, cy = (bc.cell / pz.W) | 0;
  for (const v of [1, 2]) {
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
        probeSoftLimit = workBase + Math.floor(puzzleWorkLimit / 2);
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
