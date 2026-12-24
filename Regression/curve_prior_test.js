// Usage: node curve_prior_test.js
// Does a prior on the unitless "shape" number of curve models help forecasts (last 30%)? Also AR(2) with a joint prior.
// Priors are learned from datasets/data.txt (leaving out the dataset being scored). regression.js is not changed.
'use strict';
const fs = require('fs'), path = require('path');
const R = require('./regression'), { CANDIDATES } = require('./model_candidates'), { parseGroups } = require('./data_parser');
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const sdOf = a => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v - m) ** 2))) || 1; };

function prepare(group, x, y) {
  const o = x.map((_, i) => i).sort((a, b) => x[a] - x[b] || a - b), xs = o.map(i => x[i]), ys = o.map(i => y[i]), t = Math.floor(xs.length * 0.7);
  return xs.length - t >= 2 && t >= 8 && xs[t - 1] > xs[0] ? { group, xs, ys, trX: xs.slice(0, t), trY: ys.slice(0, t), teX: xs.slice(t), teY: ys.slice(t) } : null;
}
const real = parseGroups(fs.readFileSync('datasets/data.txt', 'utf8')).groups.filter(g => g.columns[1]).map((g, i) => prepare('d' + i, g.columns[0], g.columns[1])).filter(Boolean);
const synth = require('./synthetic_generator').makeSyntheticSeries(600, { start: 5000 }).map((s, i) => prepare('s' + i, s.xs, s.ys)).filter(Boolean);
const DL = '/mnt/c/Users/natha/Downloads';
const col = (file, names) => { const rows = fs.readFileSync(path.join(DL, file), 'utf8').trim().split(/\r?\n/).map(l => l.split(',')); return names.map(n => ({ name: n, y: rows.slice(1).map(r => parseFloat(r[rows[0].indexOf(n)])).filter(v => Number.isFinite(v) && v !== 0) })); };
const econ = [...col('CPIAUCSL.csv', ['CPIAUCSL']), ...col('DGS10.csv', ['DGS10']), ...col('fredgraph.csv', ['FEDFUNDS', 'MPRIME', 'TB3MS']), ...col('sp500_gspc_history.csv', ['Close']), ...col('data.csv', ['Dividend', 'Earnings', 'PE10'])].flatMap(s => {
  const n = Math.floor(s.y.length / 30), step = Math.max(1, n / 40), out = [];
  for (let k = 0; k < n; k += step) out.push(prepare(s.name, Array.from({ length: 30 }, (_, i) => i + 1), s.y.slice(Math.floor(k) * 30, Math.floor(k) * 30 + 30)));
  return out.filter(Boolean);
});

// least squares for the "linear" coefficients of the given basis columns
function solve(cols, y) {
  const k = cols.length, A = cols.map(a => [...cols.map(b => a.reduce((s, v, i) => s + v * b[i], 0)), a.reduce((s, v, i) => s + v * y[i], 0)]);
  for (let i = 0; i < k; i++) { if (!(Math.abs(A[i][i]) > 1e-12)) return null; for (let j = i + 1; j < k; j++) { const f = A[j][i] / A[i][i]; for (let c = i; c <= k; c++) A[j][c] -= f * A[i][c]; } }
  const b = new Array(k).fill(0);
  for (let i = k - 1; i >= 0; i--) { let v = A[i][k]; for (let j = i + 1; j < k; j++) v -= A[i][j] * b[j]; b[i] = v / A[i][i]; }
  return b;
}
const range = (lo, hi, n) => Array.from({ length: n }, (_, i) => lo + (hi - lo) * i / (n - 1));
// shape = unitless number(s); basis(shape, u, x) = columns fitted by least squares; off = the part fixed by the shape
const SHAPES = {
  'line (slope)': { lib: (x, y) => R.runRegression(x, y, { degree: 1 }), grid: range(-12, 12, 481).map(g => [g]), basis: () => [() => 1], off: (g, d) => u => g[0] * d.sy * u },
  'quadratic (bend)': { lib: (x, y) => R.runRegression(x, y, { degree: 2 }), grid: range(-30, 30, 601).map(g => [g]), basis: () => [() => 1, u => u], off: (g, d) => u => g[0] * d.sy * u * u },
  'exponential (growth rate)': { lib: R.fitExponential, grid: range(-10, 10, 401).map(g => [g]), basis: g => [u => Math.exp(g[0] * u)] },
  'exponential + offset': { lib: R.fitExponentialOffset, grid: range(-10, 10, 400).map(g => [g]), basis: g => [() => 1, u => Math.exp(g[0] * u)] },
  'power (exponent)': { lib: R.fitPower, positiveX: true, grid: range(-4, 4, 321).map(g => [g]), basis: g => [(u, x) => Math.pow(x, g[0])] },
  'power + offset': { lib: R.fitPowerOffset, positiveX: true, grid: range(-4, 4, 320).map(g => [g]), basis: g => [() => 1, (u, x) => Math.pow(x, g[0])] },
  'S-curve (steepness, middle)': { lib: R.fitLogisticOffset, grid: range(1, 25, 49).flatMap(k => range(-0.2, 1.4, 41).map(m => [k, m])), basis: g => [() => 1, u => 1 / (1 + Math.exp(-g[0] * (u - g[1])))] },
};
function profile(shape, d) { // error of the best fit at every grid value of the shape number
  const x0 = d.trX[0], w = d.trX[d.trX.length - 1] - x0, sy = sdOf(d.trY), U = x => (x - x0) / w;
  if (shape.positiveX && !(d.xs[0] > 0)) return null;
  const u = d.trX.map(U), pts = [];
  for (const g of shape.grid) {
    const fs_ = shape.basis(g), off = shape.off ? shape.off(g, { sy }) : () => 0, cols = fs_.map(f => u.map((v, i) => f(v, d.trX[i]))), y = d.trY.map((v, i) => v - off(u[i])), b = solve(cols, y);
    if (!b) continue;
    const predict = x => off(U(x)) + fs_.reduce((s, f, j) => s + b[j] * f(U(x), x), 0);
    const sse = d.trX.reduce((s, x, i) => s + (d.trY[i] - predict(x)) ** 2, 0);
    if (Number.isFinite(sse)) pts.push({ g, sse, predict });
  }
  if (!pts.length) return null;
  const best = pts.reduce((a, p) => p.sse < a.sse ? p : a);
  const s2 = Math.max(best.sse / Math.max(1, d.trX.length - best.g.length - shape.basis(best.g).length), 1e-12 * sy * sy);
  return { pts, best, s2 };
}
function priorFrom(list) { // one centre and spread per shape number, from the best fits
  return list[0].map((_, j) => { const v = list.map(g => g[j]), mu = median(v), sp = 1.4826 * median(v.map(a => Math.abs(a - mu))); return { mu, sd: Math.max(sp, 0.25) }; });
}
const pickMAP = (p, prior, wide) => p.pts.reduce((a, q) => { const c = q.sse / p.s2 + q.g.reduce((s, v, j) => s + ((v - prior[j].mu) / (prior[j].sd * wide)) ** 2, 0); return c < a.c ? { c, q } : a; }, { c: Infinity }).q;

// AR(2): joint prior on (phi1, phi2), so the link between the two is respected
function ar2raw(d) {
  const y = d.trY, n = y.length - 2, c1 = y.slice(1, -1), c2 = y.slice(0, -2), t = y.slice(2), m = [mean(c1), mean(c2), mean(t)];
  const a = c1.map(v => v - m[0]), b = c2.map(v => v - m[1]), z = t.map(v => v - m[2]), dot = (p, q) => p.reduce((s, v, i) => s + v * q[i], 0);
  const X = [[dot(a, a), dot(a, b)], [dot(a, b), dot(b, b)]], xy = [dot(a, z), dot(b, z)], det = X[0][0] * X[1][1] - X[0][1] ** 2;
  if (!(det > 1e-9 * X[0][0] * X[1][1])) return null;
  const phi = [(X[1][1] * xy[0] - X[0][1] * xy[1]) / det, (X[0][0] * xy[1] - X[0][1] * xy[0]) / det];
  const s2 = Math.max(z.reduce((s, v, i) => s + (v - phi[0] * a[i] - phi[1] * b[i]) ** 2, 0) / Math.max(1, n - 3), 1e-12 * sdOf(y) ** 2);
  return { X, xy, s2, phi, m };
}
const inv2 = M => { const d = M[0][0] * M[1][1] - M[0][1] * M[1][0]; return [[M[1][1] / d, -M[0][1] / d], [-M[1][0] / d, M[0][0] / d]]; };
function ar2prior(list) {
  const clip = list.map(p => p.map(v => Math.max(-2, Math.min(2, v)))), mu = [0, 1].map(j => median(clip.map(p => p[j])));
  const sd = [0, 1].map(j => Math.max(0.15, 1.4826 * median(clip.map(p => Math.abs(p[j] - mu[j])))));
  const [rx, ry] = [0, 1].map(j => clip.map(p => p[j] - mean(clip.map(q => q[j]))));
  const rho = Math.max(-0.9, Math.min(0.9, mean(rx.map((v, i) => v * ry[i])) / (sdOf(clip.map(p => p[0])) * sdOf(clip.map(p => p[1])))));
  return { mu, cov: [[sd[0] ** 2, rho * sd[0] * sd[1]], [rho * sd[0] * sd[1], sd[1] ** 2]], rho, sd };
}
function ar2fit(d, prior, wide) {
  const r = ar2raw(d); if (!r) return null;
  const P = inv2(prior.cov.map(row => row.map(v => v * wide * wide))), A = r.X.map((row, i) => row.map((v, j) => v / r.s2 + P[i][j])), rhs = [0, 1].map(i => r.xy[i] / r.s2 + P[i][0] * prior.mu[0] + P[i][1] * prior.mu[1]), V = inv2(A);
  const [p1, p2] = [0, 1].map(i => V[i][0] * rhs[0] + V[i][1] * rhs[1]), c = r.m[2] - p1 * r.m[0] - p2 * r.m[1], n = d.trY.length;
  return (x, prev) => c + p1 * prev + p2 * (d.ys[d.xs.indexOf(x) - 2] ?? d.trY[n - 2]); // two rows back is known at that point
}

const score = (d, predict) => { try { const full = R.computeR2FullVarianceSequential(d.ys, d.trY[d.trY.length - 1], d.teX, d.teY, predict), k = R.computeSkillSequential(d.trY, d.teX, d.teY, predict); return k && Number.isFinite(full) && Number.isFinite(k.skill) ? { full, skill: k.skill } : null; } catch (e) { return null; } };
function lowTrim(rows) {
  const V = rows[0].length, flags = rows.map(() => 0);
  for (let v = 0; v < V; v++) { const c = rows.map(r => r[v]), m = median(c), mad = median(c.filter(x => x <= m).map(x => m - x)); if (mad > 0) c.forEach((x, i) => { if (x < m - 1.5 * 1.4826 * mad) flags[i]++; }); }
  const keep = rows.filter((_, i) => flags[i] < V / 2);
  return Array.from({ length: V }, (_, v) => mean(keep.map(r => r[v])));
}
let seed = 7; const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
function report(label, names, res) {
  if (!res.length) return console.log(`  ${label}: nothing to score`);
  const rows = res.map(r => r.o.map(o => Math.max(o.full, -5))) /* floor, so one runaway forecast cannot swamp the average */, t = lowTrim(rows), groups = [...new Set(res.map(r => r.group))].map(g => rows.filter((_, i) => res[i].group === g)), boot = names.map(() => []);
  for (let b = 0; b < 1000; b++) { const s = lowTrim(groups.flatMap(() => groups[Math.floor(rand() * groups.length)])); s.forEach((v, i) => boot[i].push(v - s[0])); }
  console.log(`  ${label} (${res.length} datasets)`);
  names.forEach((n, v) => { boot[v].sort((a, b) => a - b); console.log('    ' + n.padEnd(30) + t[v].toFixed(4).padStart(9) + (t[v] - t[0]).toFixed(4).padStart(9) + `  [${boot[v][25].toFixed(4)}, ${boot[v][974].toFixed(4)}]`.padEnd(22) + ` med skill ${median(res.map(r => r.o[v].skill)).toFixed(3)}  better ${res.filter(r => r.o[v].full > r.o[0].full + .001).length} worse ${res.filter(r => r.o[v].full < r.o[0].full - .001).length}`); });
}
const SETS = { 'data.txt': real, 'new made-up': synth, 'economic (30 rows)': econ };
for (const [name, shape] of Object.entries(SHAPES)) {
  const cache = new Map(), prof = d => { if (!cache.has(d)) cache.set(d, profile(shape, d)); return cache.get(d); };
  const found = real.map(d => { const p = prof(d); return p ? p.best.g : null; }), all = priorFrom(found.filter(Boolean));
  console.log(`\n=== ${name} ===  usual value: ` + all.map(p => `${p.mu.toFixed(2)} (spread ${p.sd.toFixed(2)})`).join(', '));
  const names = ['tool today', 'same fit, no prior', 'with prior', 'with weak prior (2x wider)'];
  for (const [set, list] of Object.entries(SETS)) {
    const res = list.map((d, i) => {
      const p = prof(d); if (!p) return null;
      let lib; try { lib = shape.lib(d.trX, d.trY); } catch (e) { return null; }
      const prior = set === 'data.txt' ? priorFrom(found.filter((g, j) => g && j !== i)) : all;
      const o = [score(d, lib.predict), score(d, p.best.predict), score(d, pickMAP(p, prior, 1).predict), score(d, pickMAP(p, prior, 2).predict)];
      return o.every(Boolean) ? { group: d.group, o } : null;
    }).filter(Boolean);
    report(set, names, res);
  }
}
const found2 = real.map(d => { const r = ar2raw(d); return r ? r.phi : null; }), all2 = ar2prior(found2.filter(Boolean));
console.log(`\n=== AR(2), joint prior ===  usual values: ${all2.mu.map(v => v.toFixed(2))} spread ${all2.sd.map(v => v.toFixed(2))} link ${all2.rho.toFixed(2)}`);
for (const [set, list] of Object.entries(SETS)) {
  const res = list.map((d, i) => {
    const prior = set === 'data.txt' ? ar2prior(found2.filter((g, j) => g && j !== i)) : all2;
    let lib, a, b; try { lib = R.fitAR2(d.trX, d.trY); a = ar2fit(d, prior, 1); b = ar2fit(d, prior, 2); } catch (e) { return null; }
    if (!a || !b) return null;
    // the tool's own numbers, used one step at a time like the others (its predict() forecasts many steps ahead instead)
    const oneStep = (x, prev) => lib.c + lib.phi1 * prev + lib.phi2 * (d.ys[d.xs.indexOf(x) - 2] ?? d.trY[d.trY.length - 2]);
    const o = [score(d, oneStep), score(d, a), score(d, b), score(d, lib.predict)];
    return o.every(Boolean) ? { group: d.group, o } : null;
  }).filter(Boolean);
  report(set, ['tool numbers, one step', 'joint prior', 'weak joint prior', 'tool today (many steps)'], res);
}
