// Nonogram solver v4: full DP line solving (cached) + propagation +
// full cell probing at every node (both values tried, contradictions rule
// values out, agreements are forced) + line-level MRV branching when a line
// has few placements, else cell branching. Node 22, stdlib only.
// Deterministic: every budget is counted in work units (line solves +
// placement counts), never in wall-clock time, so two executions write
// identical bytes. Scoring is binary per puzzle (1000 or 0).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const TOTAL_WORK = 4000000;
let workUsed = 0;

// ---- line-solve cache: key = clue + '|' + line state ----
const lineCache = new Map();
const CACHE_MAX = 120000;

let scFwd = new Uint8Array(0);
let scBwd = new Uint8Array(0);
let scPreF = new Int32Array(0);
let scPreE = new Int32Array(0);
let scCanE = new Uint8Array(0);
let scMark = new Int32Array(0);
function scratch(L, k) {
  const n1 = (k + 1) * (L + 1);
  const n2 = (k + 1) * (L + 2);
  if (scFwd.length < n1) scFwd = new Uint8Array(n1);
  if (scBwd.length < n2) scBwd = new Uint8Array(n2);
  if (scPreF.length < L + 1) { scPreF = new Int32Array(L + 1); scPreE = new Int32Array(L + 1); }
  if (scCanE.length < L) scCanE = new Uint8Array(L);
  if (scMark.length < L + 1) scMark = new Int32Array(L + 1);
}

// Solve one line exactly (standard forward/backward DP). `line` holds
// UNKNOWN/FILLED/EMPTY, `clue` the block lengths, `out` the forced cells.
// Returns false on contradiction.
function solveLineRaw(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  scratch(L, k);
  const fwd = scFwd, bwd = scBwd, preF = scPreF, preE = scPreE;
  // scratch buffers are reused across calls: zero the regions this call uses
  fwd.fill(0, 0, (k + 1) * (L + 1));
  bwd.fill(0, 0, (k + 1) * (L + 2));
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;
  const noFilled = (a, b) => preF[b] - preF[a] === 0;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  const canE = scCanE, mark = scMark;
  for (let c = 0; c < L; c++) {
    canE[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
    }
  }
  for (let c = 0; c <= L; c++) mark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      mark[s]++; mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0;
    const e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

function solveLine(line, clue, out) {
  let key = clue.join(',');
  key += '|';
  for (let i = 0; i < line.length; i++) key += line[i];
  const hit = lineCache.get(key);
  if (hit !== undefined) {
    if (hit === false) return false;
    out.set(hit);
    return true;
  }
  const ok = solveLineRaw(line, clue, out);
  if (lineCache.size >= CACHE_MAX) lineCache.clear();
  lineCache.set(key, ok ? Int8Array.from(out) : false);
  return ok;
}

// Count placements of a line consistent with known cells, capped at cap+1.
function countPlacements(line, clue, cap) {
  workUsed++;
  const L = line.length, k = clue.length;
  const preF = new Int32Array(L + 1), preE = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;
  const noFilled = (a, b) => preF[b] - preF[a] === 0;
  const C = cap + 1;
  let prev = new Float64Array(L + 1);
  for (let i = 0; i <= L; i++) prev[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const cur = new Float64Array(L + 1);
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? cur[i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += prev[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += prev[s - 1];
      }
      cur[i] = v > C ? C : v;
    }
    prev = cur;
  }
  return prev[L] > cap ? cap + 1 : prev[L];
}

// Enumerate all placements of a line (full line states), at most `limit`.
// Caller must have counted first (count <= limit).
function enumPlacements(line, clue, limit) {
  const L = line.length, k = clue.length;
  const out = [];
  const cur = Int8Array.from(line);
  const suf = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suf[j] = suf[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  const rec = (j, from) => {
    if (out.length >= limit) return;
    for (let i = from; i < L; i++) cur[i] = line[i];
    if (j === k) {
      for (let i = from; i < L; i++) if (line[i] === FILLED) return;
      for (let i = from; i < L; i++) cur[i] = EMPTY;
      out.push(Int8Array.from(cur));
      return;
    }
    const len = clue[j];
    const maxS = L - suf[j];
    for (let s = from; s <= maxS; s++) {
      let blocked = false;
      for (let i = from; i < s; i++) if (line[i] === FILLED) { blocked = true; break; }
      if (blocked) break;
      let segOk = true;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { segOk = false; break; }
      if (!segOk) continue;
      const e = s + len;
      if (j === k - 1) {
        for (let i = e; i < L; i++) if (line[i] === FILLED) { segOk = false; break; }
        if (!segOk) continue;
      } else if (e < L && line[e] === FILLED) continue;
      for (let i = from; i < s; i++) cur[i] = EMPTY;
      for (let i = s; i < e; i++) cur[i] = FILLED;
      if (e < L && j < k - 1) cur[e] = EMPTY;
      rec(j + 1, e + 1);
      if (out.length >= limit) return;
    }
  };
  rec(0, 0);
  return out;
}

function lineClue(cells) {
  const out = [];
  let r = 0;
  for (const c of cells) {
    if (c === FILLED) r++;
    else if (r > 0) { out.push(r); r = 0; }
  }
  if (r > 0) out.push(r);
  return out;
}

function verify(puz, grid) {
  const { W, H, rows, cols } = puz;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = new Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

// Changed-cell tracking for trials: propagate appends written cell indices
// here when `track` is set; callers snapshot/restore chgLen.
let chg = new Int32Array(0);
let chgLen = 0;
let seenStamp = new Int32Array(0);
let seenCur = 0;

let propRowBuf = new Int8Array(0), propRowOut = new Int8Array(0);
let propColBuf = new Int8Array(0), propColOut = new Int8Array(0);

// Propagate line solving to a fixpoint. Returns 'solved'|'stuck'|'contradiction'|'budget'.
function propagate(puz, grid, budget, dirtyR, dirtyC, track) {
  const { W, H, rows, cols } = puz;
  const rowDirty = dirtyR ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyC ?? new Uint8Array(W).fill(1);
  if (propRowBuf.length < W) { propRowBuf = new Int8Array(W); propRowOut = new Int8Array(W); }
  if (propColBuf.length < H) { propColBuf = new Int8Array(H); propColOut = new Int8Array(H); }
  const rowBuf = propRowBuf, rowOut = propRowOut, colBuf = propColBuf, colOut = propColOut;
  if (track && chg.length < grid.length * 2) chg = new Int32Array(grid.length * 2);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      if (++workUsed > budget) return 'budget';
      if (!solveLine(rowBuf.subarray(0, W), rows[y], rowOut.subarray(0, W))) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          if (track) chg[chgLen++] = y * W + x;
          colDirty[x] = 1; more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      if (++workUsed > budget) return 'budget';
      if (!solveLine(colBuf.subarray(0, H), cols[x], colOut.subarray(0, H))) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          if (track) chg[chgLen++] = y * W + x;
          rowDirty[y] = 1; more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puz, grid) ? 'solved' : 'contradiction';
}

function getLine(puz, grid, isRow, idx, buf) {
  const { W } = puz;
  if (isRow) for (let x = 0; x < W; x++) buf[x] = grid[idx * W + x];
  else for (let y = 0; y < puz.H; y++) buf[y] = grid[y * W + idx];
}
function setLine(puz, grid, isRow, idx, line) {
  const { W } = puz;
  if (isRow) for (let x = 0; x < W; x++) grid[idx * W + x] = line[x];
  else for (let y = 0; y < puz.H; y++) grid[y * W + idx] = line[y];
}

// Trial: set one cell, propagate a copy (dirty = its row+col only).
// Returns {status, grid, changed} where changed lists cells the trial set.
function trial(puz, grid, cell, value, budget) {
  const g = grid.slice();
  g[cell] = value;
  const { W, H } = puz;
  const dr = new Uint8Array(H), dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1; dc[cell % W] = 1;
  if (chg.length < grid.length * 2) chg = new Int32Array(grid.length * 2);
  const mark = chgLen;
  chg[chgLen++] = cell;
  const status = propagate(puz, g, budget, dr, dc, true);
  const changed = chg.subarray(mark, chgLen);
  chgLen = mark;
  return { status, grid: g, changed: Int32Array.from(changed) };
}

// Unknown cells ordered by their row's unknown count (most constrained first).
function orderedCells(puz, grid) {
  const { W, H } = puz;
  const rowCount = new Int32Array(H);
  const cells = [];
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { rowCount[y]++; cells.push(y * W + x); }
  }
  const rowRank = new Int32Array(H);
  const order = [...Array(H).keys()].sort((a, b) => rowCount[a] - rowCount[b] || a - b);
  for (let r = 0; r < H; r++) rowRank[order[r]] = r;
  cells.sort((a, b) => rowRank[(a / W) | 0] - rowRank[(b / W) | 0] || a - b);
  return cells;
}

// Full cell probing: try both values of every unknown cell (most constrained
// first). A contradicting value is ruled out; cells both trials agree on are
// forced. Repeats passes until nothing moves. Returns a propagate-like status.
function probeAll(puz, grid, budget) {
  const { W, H } = puz;
  if (seenStamp.length < W * H) seenStamp = new Int32Array(W * H);
  for (let pass = 0; pass < 3; pass++) {
    const cells = orderedCells(puz, grid);
    if (cells.length === 0) return propagate(puz, grid, budget);
    let moved = false;
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      if (workUsed > budget) return 'budget';
      const a = trial(puz, grid, cell, FILLED, budget);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      if (workUsed > budget) return 'budget';
      const b = trial(puz, grid, cell, EMPTY, budget);
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') { grid.set(b.grid); moved = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); moved = true; }
      else {
        // intersect: cells both trials set to the same value
        seenCur++;
        let changed = false;
        const consider = (list, other) => {
          for (const i of list) {
            if (seenStamp[i] === seenCur) continue;
            seenStamp[i] = seenCur;
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]; changed = true;
            }
          }
        };
        consider(a.changed, b.grid);
        consider(b.changed, a.grid);
        if (changed) {
          moved = true;
          const s = propagate(puz, grid, budget);
          if (s === 'solved') return 'solved';
          if (s === 'contradiction' || s === 'budget') return s;
        }
      }
    }
    if (!moved) break;
  }
  return 'stuck';
}

// Line with the fewest placements (>1), rows then columns.
function bestLine(puz, grid, maxCount) {
  const { W, H, rows, cols } = puz;
  const buf = new Int8Array(Math.max(W, H));
  let best = null;
  for (let y = 0; y < H; y++) {
    getLine(puz, grid, true, y, buf);
    let unk = 0; for (let x = 0; x < W; x++) if (buf[x] === UNKNOWN) unk++;
    if (unk === 0) continue;
    const c = countPlacements(buf.subarray(0, W), rows[y], maxCount);
    if (c > 1 && c <= maxCount && (!best || c < best.count)) {
      best = { isRow: true, idx: y, count: c, line: Int8Array.from(buf.subarray(0, W)) };
      if (c === 2) return best;
    }
  }
  for (let x = 0; x < W; x++) {
    getLine(puz, grid, false, x, buf);
    let unk = 0; for (let y = 0; y < H; y++) if (buf[y] === UNKNOWN) unk++;
    if (unk === 0) continue;
    const c = countPlacements(buf.subarray(0, H), cols[x], maxCount);
    if (c > 1 && c <= maxCount && (!best || c < best.count)) {
      best = { isRow: false, idx: x, count: c, line: Int8Array.from(buf.subarray(0, H)) };
      if (c === 2) return best;
    }
  }
  return best;
}

function branchCell(puz, grid) {
  const { W, H } = puz;
  let best = -1, bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

function search(puz, budget) {
  const start = new Int8Array(puz.W * puz.H);
  const settle = (grid) => {
    let s = propagate(puz, grid, budget);
    if (s !== 'stuck') return s;
    return probeAll(puz, grid, budget);
  };
  const visit = (grid, depth) => {
    if (workUsed > budget) return null;
    const s = settle(grid);
    if (s === 'solved') return grid;
    if (s !== 'stuck') return null;
    const b = bestLine(puz, grid, 512);
    if (b) {
      const clue = b.isRow ? puz.rows[b.idx] : puz.cols[b.idx];
      const placements = enumPlacements(b.line, clue, 512);
      for (const p of placements) {
        const g = grid.slice();
        setLine(puz, g, b.isRow, b.idx, p);
        const r = visit(g, depth + 1);
        if (r) return r;
        if (workUsed > budget) return null;
      }
      return null;
    }
    const cell = branchCell(puz, grid);
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const r = visit(g, depth + 1);
      if (r) return r;
      if (workUsed > budget) return null;
    }
    return null;
  };
  return visit(start, 0);
}

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { W: width, H: height, rows, cols };
}

function gridText(puz, grid) {
  const out = [];
  for (let y = 0; y < puz.H; y++) {
    let row = '';
    for (let x = 0; x < puz.W; x++) row += grid[y * puz.W + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---- deterministic PRNG (mulberry32, fixed seed) ----
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Sample a random valid placement of a row clue: distribute the slack over
// the k+1 gaps (internal gaps >= 1) by uniform cut points.
function samplePlacement(clue, W, rng) {
  const k = clue.length;
  const cells = new Int8Array(W);
  if (k === 0) return cells;
  let sum = 0;
  for (const l of clue) sum += l;
  const slack = W - sum - (k - 1);
  const m = k + 1;
  const cuts = new Set();
  while (cuts.size < m - 1) cuts.add(Math.floor(rng() * (slack + m - 1)));
  const sorted = [...cuts].sort((a, b) => a - b);
  const gaps = new Array(m);
  let prev = -1;
  for (let i = 0; i < m - 1; i++) { gaps[i] = sorted[i] - prev - 1; prev = sorted[i]; }
  gaps[m - 1] = slack + m - 2 - prev;
  let pos = gaps[0];
  for (let j = 0; j < k; j++) {
    for (let i = 0; i < clue[j]; i++) cells[pos++] = FILLED;
    pos += 1 + gaps[j + 1];
  }
  return cells;
}

// Exact minimum cell flips to make a line satisfy its target clue.
// DP over (blocks placed, prefix length); buffers reused (sequential use).
let mfPre = new Int32Array(0);
let mfPrev = new Float64Array(0);
let mfCur = new Float64Array(0);
function colCostOf(colCells, target) {
  const n = colCells.length, k = target.length;
  if (mfPre.length < n + 1) mfPre = new Int32Array(n + 1);
  if (mfPrev.length < n + 1) { mfPrev = new Float64Array(n + 1); mfCur = new Float64Array(n + 1); }
  const pre = mfPre;
  for (let i = 0; i < n; i++) pre[i + 1] = pre[i] + (colCells[i] === FILLED ? 1 : 0);
  let prev = mfPrev, cur = mfCur;
  for (let i = 0; i <= n; i++) prev[i] = pre[i];
  for (let j = 1; j <= k; j++) {
    const len = target[j - 1];
    cur[0] = Infinity;
    for (let i = 1; i <= n; i++) {
      let v = cur[i - 1] + (colCells[i - 1] === FILLED ? 1 : 0);
      const s2 = i - len;
      if (s2 >= 0) {
        let place;
        if (j === 1) place = pre[s2] + (len - (pre[i] - pre[s2]));
        else if (s2 >= 1) place = prev[s2 - 1] + (1 - (pre[s2] - pre[s2 - 1])) + (len - (pre[i] - pre[s2]));
        else place = Infinity;
        if (place < v) v = place;
      }
      cur[i] = v;
    }
    const tmp = prev; prev = cur; cur = tmp;
  }
  return prev[n];
}

// ---- WalkSAT-style local search on the full grid ----
// Cost = sum over ALL lines (rows + cols) of block-edit distance to the clue.
// Move = flip one cell in a violated line. Deterministic: fixed-seed PRNG.
function walkSat(puz, maxMoves, seed) {
  const { W, H, rows, cols } = puz;
  const rng = mulberry32(seed);
  const grid = new Int8Array(W * H);
  for (let i = 0; i < grid.length; i++) grid[i] = rng() < 0.5 ? FILLED : EMPTY;
  const rowBuf = new Int8Array(Math.max(W, H));
  const lineCost = (isRow, idx) => {
    if (isRow) { for (let x = 0; x < W; x++) rowBuf[x] = grid[idx * W + x]; return colCostOf(rowBuf.subarray(0, W), rows[idx]); }
    for (let y = 0; y < H; y++) rowBuf[y] = grid[y * W + idx];
    return colCostOf(rowBuf.subarray(0, H), cols[idx]);
  };
  const rowCost = new Int32Array(H);
  const colCostArr = new Int32Array(W);
  let total = 0;
  for (let y = 0; y < H; y++) { rowCost[y] = lineCost(true, y); total += rowCost[y]; }
  for (let x = 0; x < W; x++) { colCostArr[x] = lineCost(false, x); total += colCostArr[x]; }
  if (total === 0) return verify(puz, grid) ? grid : null;
  let best = total, bestGrid = grid.slice(), sinceBest = 0;
  const flip = (cell) => { grid[cell] = grid[cell] === FILLED ? EMPTY : FILLED; };
  for (let move = 0; move < maxMoves; move++) {
    if (total === 0) break;
    const frac = move / maxMoves;
    const temp = 2.0 * Math.pow(0.01, frac);
    // pick a violated line (row or col)
    let isRow, idx;
    for (let t = 0; t < 10; t++) {
      if (rng() < 0.5) { const y = Math.floor(rng() * H); if (rowCost[y] > 0) { isRow = true; idx = y; break; } }
      else { const x = Math.floor(rng() * W); if (colCostArr[x] > 0) { isRow = false; idx = x; break; } }
    }
    if (isRow === undefined) { // no violated line found by sampling: scan
      let found = false;
      for (let y = 0; y < H; y++) if (rowCost[y] > 0) { isRow = true; idx = y; found = true; break; }
      if (!found) for (let x = 0; x < W; x++) if (colCostArr[x] > 0) { isRow = false; idx = x; found = true; break; }
      if (!found) break;
    }
    // one random cell in that line
    const L = isRow ? W : H;
    const p = Math.floor(rng() * L);
    const cell = isRow ? idx * W + p : p * W + idx;
    const cy = (cell / W) | 0, cx = cell % W;
    flip(cell);
    const bestNewR = lineCost(true, cy);
    const bestNewC = lineCost(false, cx);
    const bestDelta = (bestNewR - rowCost[cy]) + (bestNewC - colCostArr[cx]);
    flip(cell);
    const bestCell = cell;
    if (bestDelta > 0 && rng() >= Math.exp(-bestDelta / Math.max(temp, 1e-9))) continue;
    const y = (bestCell / W) | 0, x = bestCell % W;
    flip(bestCell);
    rowCost[y] = bestNewR; colCostArr[x] = bestNewC;
    total += bestDelta;
    if (total < best) {
      best = total; bestGrid = grid.slice(); sinceBest = 0;
      if (total === 0) break;
    } else {
      sinceBest++;
      if (sinceBest > 80000) {
        for (let i = 0; i < grid.length; i++) grid[i] = rng() < 0.5 ? FILLED : EMPTY;
        total = 0;
        for (let yy = 0; yy < H; yy++) { rowCost[yy] = lineCost(true, yy); total += rowCost[yy]; }
        for (let xx = 0; xx < W; xx++) { colCostArr[xx] = lineCost(false, xx); total += colCostArr[xx]; }
        sinceBest = 0;
      }
    }
  }
  if (best === 0 && verify(puz, bestGrid)) return bestGrid;
  return null;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, puz: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
const totalCells = puzzles.reduce((s, p) => s + p.puz.W * p.puz.H, 0);
let capSoFar = 0;
for (const { id, puz } of puzzles) {
  const cells = puz.W * puz.H;
  const big = cells >= 2500;
  // DFS first: small puzzles get a full proportional cap. Big puzzles resist
  // DFS (root probing alone eats the budget), so they get only a token probe
  // and most of their time goes to WalkSAT instead.
  capSoFar += big ? 3000 : Math.max(20000, Math.floor(TOTAL_WORK * cells / totalCells));
  const cap = Math.min(capSoFar, TOTAL_WORK);
  let solved = search(puz, cap);
  if (!solved) {
    // WalkSAT fallback (exact min-flips cost, fixed-seed PRNG, move budget).
    const moves = big ? 80000 : 100000;
    solved = walkSat(puz, moves, 987654321 + cells);
  }
  const grid = solved ?? (() => {
    const g = new Int8Array(puz.W * puz.H);
    propagate(puz, g, workUsed + 20000);
    return g;
  })();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puz, grid));
}
