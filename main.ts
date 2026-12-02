// nonogram-solver: exact DP line solver + full probing + search.
// Node 22, stdlib only, no network, no clock, no randomness: the same input
// always produces the same bytes. One run answers a whole set (10 puzzles)
// inside a deterministic work budget, so the two graded executions agree.
//
// How it works, in short:
//  - Every line (row or column) is solved exactly with a forward/backward DP
//    over its block clues: a cell is forced when every placement consistent
//    with the known cells agrees on it. Results are cached per (clue, state).
//  - Propagation runs dirty lines to a fixed point.
//  - When propagation stalls, full probing tries both values of every
//    unknown cell and keeps whatever both trials agree on, ruling out any
//    value that contradicts.
//  - When that stalls too, the search branches on a single cell of the
//    most constrained line (fewest unknown cells, FILLED first), recursing
//    with propagation + probing. It stops at the first fully valid grid.
//  - Work is counted in line solves (a deterministic counter, never the wall
//    clock), so a budget cut-off cannot make two runs differ.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets, in abstract work units (1 per line-solve call, 10 per cache
// miss, 50 per search node). Calibrated on the practice set: the whole set
// must stay far under the 60 s wall on 1 CPU, and a single hard puzzle must
// never eat the budget of the other nine.
const TOTAL_WORK = 1500000;
const ENUM_CAP = 128; // enumerate a line's placements only when at most this many
const COUNT_CAP = 1000000; // placement counts are capped here (we only need "few")
const PROBE_WORK_PER_NODE = 100000; // probing work allowed inside one search node
const PROBE_PASSES_PER_NODE = 10;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

interface LineResult {
  ok: boolean;
  forced: Int8Array; // per cell: UNKNOWN / FILLED / EMPTY (only meaningful when ok)
  count: number; // consistent placements, capped at COUNT_CAP + 1
  placements: bigint[] | null; // all placements as bitmasks, when count <= ENUM_CAP
}

// Exact line solve: forward/backward DP over the block clues, O(k * L) with
// prefix sums for the known-cell tests. `line` holds UNKNOWN / FILLED / EMPTY.
// Returns the cells forced in every consistent placement, plus how many
// placements survive (capped) and, when few, the placements themselves.
function solveLine(line: Int8Array, clue: number[]): LineResult {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  // Prefix counts of FILLED / EMPTY cells, so "no filled in [a,b)" is O(1).
  const prefF = new Int32Array(W1);
  const prefE = new Int32Array(W1);
  for (let i = 0; i < L; i++) {
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a: number, b: number): boolean => prefF[b] - prefF[a] === 0;
  const noEmpty = (a: number, b: number): boolean => prefE[b] - prefE[a] === 0;
  // fwd[j * W1 + i]: blocks 0..j-1 fit inside [0, i).
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return { ok: false, forced: line, count: 0, placements: null };
  // bwd[j * (L + 2) + i]: blocks j..k-1 fit inside [i, L).
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  // Forced cells: a cell is filled when some block covers it in a feasible
  // placement and no feasible placement leaves it empty, and vice versa.
  const forced = new Int8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] !== UNKNOWN) { forced[c] = line[c]; continue; }
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty = true; break; }
    }
    let canFill = false;
    for (let j = 0; j < k && !canFill; j++) {
      const len = clue[j];
      const sMin = Math.max(0, c - len + 1);
      const sMax = Math.min(c, L - len);
      for (let s = sMin; s <= sMax; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (right) { canFill = true; break; }
      }
    }
    if (!canEmpty && !canFill) return { ok: false, forced: line, count: 0, placements: null };
    forced[c] = canFill && !canEmpty ? FILLED : !canFill && canEmpty ? EMPTY : UNKNOWN;
  }
  // Placement count, capped: dp[j][i] = ways to place the first j blocks in [0, i).
  const dp: number[] = new Array((k + 1) * W1).fill(0);
  const capAdd = (a: number, b: number): number => {
    const s = a + b;
    return s > COUNT_CAP ? COUNT_CAP + 1 : s;
  };
  for (let i = 0; i <= L; i++) dp[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? dp[j * W1 + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v = capAdd(v, dp[s]);
        else if (s >= 1 && line[s - 1] !== FILLED) v = capAdd(v, dp[(j - 1) * W1 + s - 1]);
      }
      dp[j * W1 + i] = v;
    }
  }
  const count = dp[k * W1 + L];
  // Enumerate placements as bitmasks when few survive.
  let placements: bigint[] | null = null;
  if (count <= ENUM_CAP) {
    placements = [];
    const gen = (j: number, pos: number, mask: bigint): boolean => {
      if (placements!.length > ENUM_CAP) return false;
      if (j === k) { placements!.push(mask); return true; }
      const len = clue[j];
      let rest = 0;
      for (let t = j + 1; t < k; t++) rest += clue[t] + 1;
      for (let s = pos; s + len + rest <= L; s++) {
        // Every cell skipped before this block stays empty in the final
        // placement, so none of them may be a known FILLED cell.
        if (!noFilled(pos, s)) continue;
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        let m = mask;
        for (let c = s; c < e; c++) m |= 1n << BigInt(c);
        if (!gen(j + 1, e + 1, m)) return false;
      }
      return true;
    };
    gen(0, 0, 0n);
    if (placements.length > ENUM_CAP) placements = null;
  }
  return { ok: true, forced, count, placements };
}

// One puzzle's solver state: grid, line cache, work accounting.
class Solver {
  p: Puzzle;
  grid: Int8Array;
  cache = new Map<string, LineResult>();
  work = 0;
  budget: number;
  outOfWork = false;

  constructor(p: Puzzle, budget: number) {
    this.p = p;
    this.grid = new Int8Array(p.width * p.height);
    this.budget = budget;
  }

  private key(clue: number[], line: Int8Array): string {
    let s = clue.join(',') + '|';
    for (let i = 0; i < line.length; i++) s += '012'[line[i]];
    return s;
  }

  private lineSolve(line: Int8Array, clue: number[]): LineResult {
    if (this.work >= this.budget) {
      this.outOfWork = true;
      return { ok: true, forced: line, count: COUNT_CAP + 1, placements: null };
    }
    this.work += 1;
    const k = this.key(clue, line);
    const hit = this.cache.get(k);
    if (hit) return hit;
    this.work += 9;
    const r = solveLine(line, clue);
    if (this.cache.size > 200000) this.cache.clear();
    this.cache.set(k, r);
    return r;
  }

  // Propagate dirty lines to a fixed point on `grid` (in place).
  // Only the lines marked dirty are (re)solved; a line is marked dirty when
  // one of its cells changes. `null` dirty sets mean "everything dirty".
  // Returns 'solved' | 'stuck' | 'contradiction' | 'out'.
  propagate(grid: Int8Array, rowDirtyIn: Uint8Array | null = null, colDirtyIn: Uint8Array | null = null): string {
    const { width: W, height: H } = this.p;
    const rowDirty = rowDirtyIn ?? new Uint8Array(H).fill(1);
    const colDirty = colDirtyIn ?? new Uint8Array(W).fill(1);
    const rowBuf = new Int8Array(W);
    const colBuf = new Int8Array(H);
    for (;;) {
      let changed = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
        // No skip for fully known lines: solving one is what catches a
        // contradiction the moment its last cell is set.
        const r = this.lineSolve(rowBuf, this.p.rows[y]);
        if (this.outOfWork) return 'out';
        if (!r.ok) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (r.forced[x] !== rowBuf[x]) {
            grid[y * W + x] = r.forced[x];
            colDirty[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
        const r = this.lineSolve(colBuf, this.p.cols[x]);
        if (this.outOfWork) return 'out';
        if (!r.ok) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (r.forced[y] !== colBuf[y]) {
            grid[y * W + x] = r.forced[y];
            rowDirty[y] = 1;
            changed = true;
          }
        }
      }
      if (!changed) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array): boolean {
    const { width: W, height: H } = this.p;
    const clueOf = (cells: Int8Array): number[] => {
      const out: number[] = [];
      let run = 0;
      for (let i = 0; i < cells.length; i++) {
        if (cells[i] === FILLED) run++;
        else if (run > 0) { out.push(run); run = 0; }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
    const rowBuf = new Int8Array(W);
    const colBuf = new Int8Array(H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
      if (!same(clueOf(rowBuf), this.p.rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      if (!same(clueOf(colBuf), this.p.cols[x])) return false;
    }
    return true;
  }

  // The most constrained line: fewest unknown cells (rows first, then
  // columns, lowest index first — fully deterministic). Branching is on a
  // single cell of this line (FILLED first): trying a whole line's
  // placements at once proved far worse on the practice set — a wrong
  // placement commits ~20 cells to a deep wrong subtree, while one wrong
  // cell is refuted cheaply.
  private pickLine(grid: Int8Array): { isRow: boolean; index: number } | null {
    const { width: W, height: H } = this.p;
    let bestIsRow = true;
    let bestIndex = -1;
    let bestUnknown = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestUnknown) { bestUnknown = n; bestIsRow = true; bestIndex = y; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestUnknown) { bestUnknown = n; bestIsRow = false; bestIndex = x; }
    }
    if (bestIndex < 0) return null;
    return { isRow: bestIsRow, index: bestIndex };
  }

  // Full probing: try both values of EVERY unknown cell; a value that
  // contradicts is ruled out, and whatever both trials agree on is kept.
  // Passes repeat until a full pass moves nothing. This is what collapses
  // the search tree on the 40-50 tier: single-cell trials determine cells
  // that line solving alone cannot.
  private probe(grid: Int8Array): string {
    const probeStart = this.work;
    for (let pass = 0; pass < PROBE_PASSES_PER_NODE; pass++) {
      if (this.work - probeStart > PROBE_WORK_PER_NODE || this.outOfWork) return 'stuck';
      let moved = false;
      let allDirty = false;
      const changedCells: number[] = [];
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work - probeStart > PROBE_WORK_PER_NODE || this.outOfWork) return 'stuck';
        const results: (Int8Array | null)[] = [];
        let solved: Int8Array | null = null;
        let contradiction = 0;
        for (const v of [FILLED, EMPTY]) {
          const g = grid.slice();
          g[cell] = v;
          // Only the trial cell's own row and column can have changed.
          const dr = new Uint8Array(this.p.height);
          const dc = new Uint8Array(this.p.width);
          dr[(cell / this.p.width) | 0] = 1;
          dc[cell % this.p.width] = 1;
          const s = this.propagate(g, dr, dc);
          if (s === 'out') return 'out';
          if (s === 'solved') { solved = g; break; }
          if (s === 'contradiction') { contradiction++; results.push(null); }
          else results.push(g);
        }
        if (solved) { grid.set(solved); return 'solved'; }
        if (contradiction === 2) return 'contradiction';
        if (contradiction === 1) {
          const survivor = results[0] ?? results[1];
          if (survivor) { grid.set(survivor); moved = true; allDirty = true; }
          continue;
        }
        const a = results[0];
        const b = results[1];
        if (a && b) {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
              grid[i] = a[i];
              moved = true;
              changedCells.push(i);
            }
          }
        }
      }
      if (!moved) return 'stuck';
      // Re-propagate only the lines touched by this pass's adoptions.
      let s: string;
      if (allDirty) {
        s = this.propagate(grid);
      } else {
        const dr = new Uint8Array(this.p.height);
        const dc = new Uint8Array(this.p.width);
        for (const i of changedCells) {
          dr[(i / this.p.width) | 0] = 1;
          dc[i % this.p.width] = 1;
        }
        s = this.propagate(grid, dr, dc);
      }
      if (s !== 'stuck') return s;
    }
    return 'stuck';
  }

  // Depth-first search: propagate, probe, then branch on a whole line.
  private dfs(grid: Int8Array): Int8Array | null {
    this.work += 50;
    if (this.outOfWork || this.work >= this.budget) { this.outOfWork = true; return null; }
    const s = this.propagate(grid);
    if (s === 'solved') return grid;
    if (s !== 'stuck') return null;
    const p = this.probe(grid);
    if (p === 'solved') return grid;
    if (p !== 'stuck') return null;
    const pick = this.pickLine(grid);
    if (!pick || this.outOfWork) return null;
    const { width: W, height: H } = this.p;
    // Branch on the first unknown cell of the most constrained line.
    let cell = -1;
    if (pick.isRow) {
      for (let x = 0; x < W; x++) if (grid[pick.index * W + x] === UNKNOWN) { cell = pick.index * W + x; break; }
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + pick.index] === UNKNOWN) { cell = y * W + pick.index; break; }
    }
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const r = this.dfs(g);
      if (r) return r;
      if (this.outOfWork) return null;
    }
    return null;
  }

  solve(): { grid: Int8Array; solved: boolean; work: number } {
    const grid = new Int8Array(this.p.width * this.p.height);
    const r = this.dfs(grid);
    if (r) return { grid: r, solved: true, work: this.work };
    return { grid, solved: false, work: this.work };
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let line = '';
    for (let x = 0; x < p.width; x++) line += grid[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(line);
  }
  return rows.join('\n') + '\n';
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles: { id: string; p: Puzzle }[] = [];
  for (const id of ids) {
    try {
      puzzles.push({ id, p: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) });
    } catch {
      // A directory without a readable puzzle is skipped; nothing is written for it.
    }
  }
  // Deterministic budget split: each puzzle gets a share of the remaining
  // work proportional to its area — except the tiers are treated by what
  // the practice set proved: the 40-50 tier is where the search actually
  // wins, so it gets a big floor, and the 60-70 tier is a lottery ticket,
  // so it is capped and cannot starve the rest.
  let remaining = TOTAL_WORK;
  let areaLeft = puzzles.reduce((a, q) => a + q.p.width * q.p.height, 0);
  for (const { id, p } of puzzles) {
    const area = p.width * p.height;
    areaLeft -= area;
    let share = Math.floor((remaining * area) / (area + areaLeft));
    if (area >= 1500 && area < 3000 && share < 450000) share = Math.min(450000, remaining);
    if (area >= 3500 && share > 200000) share = 200000;
    if (share < 20000) share = Math.min(20000, remaining);
    const solver = new Solver(p, share);
    const { grid } = solver.solve();
    remaining -= solver.work;
    if (remaining < 0) remaining = 0;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
  }
}

main();
