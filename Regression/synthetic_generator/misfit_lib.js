const L = require('./noiselib.js'); const { fs, R, Reg, CANDIDATES, P, rand, setSeed, norm, mean, med, sdv, erf, lgam, nm } = L;
Math.random = rand;
const { groups } = P.parseGroups(fs.readFileSync(R + 'datasets/data.txt', 'utf8'));
const byName = Object.fromEntries(CANDIDATES.map(c => [c.name, c]));
const GEN = ['quadratic (degree 2)', 'S-curve (logistic)', 'exponential', 'logarithmic', 'power', 'power with offset', 'Theil-Sen (robust line)'];
const PA = { 'quadratic (degree 2)': 3, 'S-curve (logistic)': 3, exponential: 2, logarithmic: 2, power: 2, 'power with offset': 3, 'Theil-Sen (robust line)': 2 };
const short = n => n.replace(' (degree 2)', '').replace(' (logistic)', '').replace(' (robust line)', '');
const mad = a => { const m = med(a); return med(a.map(v => Math.abs(v - m))); };
// ---- flexible baseline: Chebyshev polynomial, degree chosen by BIC
function chebFit(xs, ys, deg) {
  const lo = Math.min(...xs), hi = Math.max(...xs), u = xs.map(x => hi > lo ? 2 * (x - lo) / (hi - lo) - 1 : 0), p = deg + 1;
  const B = u.map(t => { const r = [1, t]; for (let k = 2; k < p; k++) r.push(2 * t * r[k - 1] - r[k - 2]); return r.slice(0, p); });
  const A = Array.from({ length: p }, (_, i) => Array.from({ length: p }, (_, j) => B.reduce((s, r) => s + r[i] * r[j], 0) + (i === j ? 1e-9 : 0))), b = Array.from({ length: p }, (_, i) => B.reduce((s, r, k) => s + r[i] * ys[k], 0));
  for (let c = 0; c < p; c++) { let q = c; for (let r = c + 1; r < p; r++) if (Math.abs(A[r][c]) > Math.abs(A[q][c])) q = r; [A[c], A[q]] = [A[q], A[c]]; [b[c], b[q]] = [b[q], b[c]]; for (let r = c + 1; r < p; r++) { const f = A[r][c] / A[c][c]; for (let k = c; k < p; k++) A[r][k] -= f * A[c][k]; b[r] -= f * b[c]; } }
  const w = new Array(p).fill(0); for (let r = p - 1; r >= 0; r--) { let s = b[r]; for (let k = r + 1; k < p; k++) s -= A[r][k] * w[k]; w[r] = s / A[r][r]; }
  return B.map(r => r.reduce((s, v, i) => s + v * w[i], 0));
}
function flex(xs, ys) {
  const n = xs.length, dmax = Math.min(10, Math.floor(n / 3) - 1); if (dmax < 3) return null;
  let best = null; for (let d = 3; d <= dmax; d++) { const f = chebFit(xs, ys, d), sse = ys.reduce((s, y, i) => s + (y - f[i]) ** 2, 0); if (!(sse > 0)) continue; const bic = n * Math.log(sse / n) + (d + 1) * Math.log(n); if (!best || bic < best.bic) best = { d, bic, sse, f }; }
  if (!best) return null; const c = Math.sqrt(n / (n - best.d - 1)); best.e = ys.map((y, i) => (y - best.f[i]) * c); return best;
}
const lag1 = e => { let a = 0, b = 0; for (let t = 1; t < e.length; t++) { a += e[t] * e[t - 1]; b += e[t - 1] ** 2; } return b > 0 ? a / b : 0; };
function misfit(A, xs, ys, predict) {   // BIC test: does the flexible polynomial beat model A even after paying for extra parameters?
  const n = xs.length, fl = flex(xs, ys); if (!fl) return null; const sseA = ys.reduce((s, y, i) => s + (y - predict(xs[i])) ** 2, 0); if (!(sseA > 0)) return null;
  const bicA = n * Math.log(sseA / n) + PA[A] * Math.log(n); return { delta: bicA - fl.bic, share: Math.max(0, 1 - fl.sse / sseA) };
}
// ---- instances: generator fit to a real dataset (R2>=0.5), n>=15
const insts = [];
groups.forEach((g, gi) => {
  const [xs, yr] = g.columns, n = xs.length; if (n < 15) return; const ordered = xs.every((v, i) => i === 0 || v > xs[i - 1]);
  const fl = flex(xs, yr); if (!fl) return;
  for (const A of GEN) { let gen; try { setSeed(gi); gen = byName[A].fit(xs, yr); } catch (e) { continue; } if (!(gen.r2 >= 0.5)) continue; const truth = xs.map(x => gen.predict(x)); if (!truth.every(Number.isFinite)) continue; const rm = mad(yr.map((y, i) => y - truth[i])); if (!(rm > 0)) continue; insts.push({ gi, A, xs, yr, truth, rm, ordered, n, title: g.title, gen, flexMad: mad(fl.e), flexE: fl.e }); }
}); 
const LN2PI = Math.log(2 * Math.PI), Phi = x => 0.5 * (1 + erf(x / Math.SQRT2));
const FAM = {
  normal:   { ks: 0, init: [], lpdf: (z, sh) => -0.5 * LN2PI - 0.5 * z * z },
  Laplace:  { ks: 0, init: [], lpdf: (z) => -Math.LN2 - Math.abs(z) },
  logistic: { ks: 0, init: [], lpdf: (z) => -Math.abs(z) - 2 * Math.log1p(Math.exp(-Math.abs(z))) },
  't': { ks: 1, init: [Math.log(3)], lpdf: (z, [a]) => { const v = 0.5 + Math.exp(Math.min(a, 6.9)); return lgam((v + 1) / 2) - lgam(v / 2) - 0.5 * Math.log(v * Math.PI) - (v + 1) / 2 * Math.log1p(z * z / v); } },
  'gen. normal': { ks: 1, init: [Math.log(1.5)], lpdf: (z, [a]) => { const b = Math.exp(Math.min(a, 3.9)); return Math.log(b / 2) - lgam(1 / b) - Math.abs(z) ** b; } },
  'skew-normal': { ks: 1, init: [0.5], lpdf: (z, [a]) => Math.LN2 - 0.5 * LN2PI - 0.5 * z * z + Math.log(Math.max(Phi(a * z), 1e-300)) },
  'asym. Laplace': { ks: 1, init: [0], lpdf: (z, [a]) => { const k = Math.exp(a); return Math.log(k / (1 + k * k)) - (z >= 0 ? z * k : -z / k); } },
};
const FN = Object.keys(FAM);
// log-likelihood of one dataset: scale s (log), location u, shape sh
const ll = (f, d, sh, logS, u) => { const s = Math.exp(logS); let t = -d.z.length * logS; for (const z of d.z) { const v = FAM[f].lpdf((z - u) / s, sh); if (!Number.isFinite(v)) return -1e12; t += v; } return t; };
// per-dataset free fit: shape, scale, location
const STARTS = { 't': [[Math.log(0.5)], [Math.log(3)], [Math.log(30)]], 'gen. normal': [[Math.log(0.7)], [Math.log(1.5)], [Math.log(4)]], 'skew-normal': [[-2], [0.5], [3]], 'asym. Laplace': [[-0.7], [0], [0.7]] };
function fitFree(f, d) { const ks = FAM[f].ks; let best = null; for (const sh of (ks ? STARTS[f] : [[]])) for (const ls of [0, -0.7]) { const r = nm(p => -ll(f, d, p.slice(0, ks), p[ks], p[ks + 1]), [...sh, ls, 0], 500); if (!best || r.f < best.f) best = r; } return { nll: best.f, p: best.x }; }
// per-dataset with FIXED scale logS and shape sh: optimise location only
const fitLoc = (f, d, sh, logS) => { let lo = -3, hi = 3; const g = u => -ll(f, d, sh, logS, u); for (let i = 0; i < 40; i++) { const a = lo + (hi - lo) * 0.382, b = lo + (hi - lo) * 0.618; if (g(a) < g(b)) hi = b; else lo = a; } const u = (lo + hi) / 2; return { nll: g(u), u }; };
function fitFreeScale(f, d, sh) { const r = nm(p => -ll(f, d, sh, p[0], p[1]), [0, 0], 300); return { nll: r.f, p: r.x }; }
module.exports = { L, groups, byName, GEN, PA, short, mad, chebFit, flex, lag1, misfit, insts, FAM, ll, fitFree, STARTS };
