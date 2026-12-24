'use strict';
// Shared pieces for the 0-1 (log-loss) generator: seeded random numbers, small logistic fits, series statistics.
const rng = seed => { let s = (seed % 2147483646) + 1; const u = () => (s = (s * 48271) % 2147483647) / 2147483647; u.n = () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u()); return u; };
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const sig = z => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
const ll = (y, p) => { p = Math.min(1 - 1e-6, Math.max(1e-6, p)); return -(y * Math.log(p) + (1 - y) * Math.log(1 - p)); };
const standardize = a => { const m = mean(a), sd = Math.sqrt(mean(a.map(v => (v - m) ** 2))) || 1; return a.map(v => (v - m) / sd); };
function solve(A, b) { const k = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let i = 0; i < k; i++) for (let j = i + 1; j < k; j++) { const f = M[j][i] / M[i][i]; for (let c = i; c <= k; c++) M[j][c] -= f * M[i][c]; }
  const x = new Array(k).fill(0); for (let i = k - 1; i >= 0; i--) { let v = M[i][k]; for (let j = i + 1; j < k; j++) v -= M[i][j] * x[j]; x[i] = v / M[i][i]; } return x; }
// Newton logistic fit on columns [1, z] (deg 1) or [1, z, z^2] (deg 2); tiny ridge keeps separated data finite.
function fitLogit(z, y, deg, ridge = 0.01) { const k = deg + 1, b = new Array(k).fill(0), f = v => deg === 2 ? [1, v, v * v] : [1, v], X = z.map(f);
  for (let it = 0; it < 12; it++) { const g = new Array(k).fill(0), H = Array.from({ length: k }, (_, i) => new Array(k).fill(0).map((v, j) => i === j ? ridge : 0));
    for (let i = 0; i < z.length; i++) { const r = X[i]; let e = 0; for (let j = 0; j < k; j++) e += b[j] * r[j]; const p = sig(e), w = p * (1 - p);
      for (let j = 0; j < k; j++) { g[j] += (y[i] - p) * r[j]; for (let c = 0; c < k; c++) H[j][c] += w * r[j] * r[c]; } }
    for (let j = 1; j < k; j++) g[j] -= ridge * b[j];
    const step = solve(H, g); let big = 0; step.forEach((d, j) => { const c = Math.max(-3, Math.min(3, d)); b[j] += c; big = Math.max(big, Math.abs(c)); }); if (big < 1e-4) break; }
  return v => { const r = f(v); let e = 0; for (let j = 0; j < k; j++) e += b[j] * r[j]; return sig(e); }; }
const skillOf = (trZ, trY, teZ, teY) => { const p = fitLogit(trZ, trY, 1), m = mean(trY); const a = mean(teZ.map((v, i) => ll(teY[i], p(v)))), b = mean(teY.map(v => ll(v, m))); return b > 1e-9 ? Math.max(-1, Math.min(1, 1 - a / b)) : 0; };
const NAMES = ['log rows', 'rarer class share', 'distinct X share', 'X lopsidedness', 'X heavy tails', 'ranking power (AUC)', 'trend strength', 'bend strength', 'skill, mixed rows', 'skill, last 30%'];
function features(xs, ys, seed = 1) {
  const n = xs.length, o = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b] || a - b), x = o.map(i => xs[i]), y = o.map(i => ys[i]), z = standardize(x), p = mean(y);
  const skew = mean(z.map(v => v ** 3)), kurt = mean(z.map(v => v ** 4)) - 3;
  let rank = 0, i = 0, sum = 0; while (i < n) { let j = i; while (j < n && x[j] === x[i]) j++; rank = (i + j + 1) / 2; for (let k = i; k < j; k++) sum += y[k] * rank; i = j; }
  const n1 = p * n, n0 = n - n1, auc = (sum - n1 * (n1 + 1) / 2) / (n1 * n0);
  const dev = f => z.reduce((s, v, i) => s + ll(y[i], f(v)), 0), d0 = dev(() => p), f1 = fitLogit(z, y, 1), d1 = dev(f1), d2 = dev(fitLogit(z, y, 2));
  const u = rng(seed), idx = z.map((_, i) => [u(), i]).sort((a, b) => a[0] - b[0]).map(a => a[1]), folds = Math.min(5, Math.floor(n / 3));
  let cvA = 0, cvB = 0;
  for (let k = 0; k < folds; k++) { const te = idx.filter((_, i) => i % folds === k), set = new Set(te), tr = idx.filter(i => !set.has(i)); const f = fitLogit(tr.map(i => z[i]), tr.map(i => y[i]), 1), m = mean(tr.map(i => y[i])); te.forEach(i => { cvA += ll(y[i], f(z[i])); cvB += ll(y[i], m); }); }
  const t = Math.floor(n * 0.7);
  return [Math.log(n), Math.min(p, 1 - p), new Set(x).size / n, Math.min(8, Math.abs(skew)), Math.asinh(kurt), Math.abs(auc - 0.5),
    Math.sqrt(Math.max(0, 2 * (d0 - d1))), Math.sqrt(Math.max(0, 2 * (d1 - d2))), Math.max(-1, Math.min(1, 1 - cvA / (cvB || 1))), skillOf(z.slice(0, t), y.slice(0, t), z.slice(t), y.slice(t))];
}
module.exports = { rng, mean, sig, ll, standardize, fitLogit, features, NAMES };
