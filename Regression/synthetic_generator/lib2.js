const M = require('./misfit_lib.js'); const { L, byName, chebFit, lag1, mad, fitFree } = M; const { fs, R, Reg, P, mean, med, sdv, setSeed, rand, norm, nm } = L;
const GEN = M.GEN;
const { groups } = P.parseGroups(fs.readFileSync(require('path').join(__dirname, 'corpus.txt'), 'utf8'));
// similar datasets share one unit of weight
function clusterOf(t, i) {
  let m;
  if ((m = /^PHYS .* (position|velocity|acceleration) vs time/.exec(t))) return process.env.PHYS_ONE ? 'phys' : 'phys-' + m[1];
  if (/^CROSS (studying|Student_Analysis|SES)/.test(t)) return 'cross-study-vs-grade';
  if (/^CROSS countries/.test(t)) return 'cross-countries';
  if (/quizlet|Quizlet/i.test(t)) return 'quizlet';
  if (/^Bachelor/.test(t)) return 'bachelor-salary';
  if (/^income by (age|year)/.test(t)) return 'income-by';
  if (/^congress/.test(t)) return 'congress';
  return 'own-' + i;
}
const cl = groups.map((g, i) => clusterOf(g.title, i)), cnt = {}; cl.forEach(c => (cnt[c] = (cnt[c] || 0) + 1));
const W = cl.map(c => 1 / cnt[c]);   // each cluster adds up to 1
function flex2(xs, ys, cap = 20) {
  const n = xs.length, dmax = Math.min(cap, Math.floor(n / 3) - 1); if (dmax < 3) return null;
  let best = null; for (let d = 3; d <= dmax; d++) { let f; try { f = chebFit(xs, ys, d); } catch (e) { continue; } if (!f.every(Number.isFinite)) continue; const sse = ys.reduce((s, y, i) => s + (y - f[i]) ** 2, 0); if (!(sse > 0)) continue; const bic = n * Math.log(sse / n) + (d + 1) * Math.log(n); if (!best || bic < best.bic) best = { d, bic, sse, f }; }
  if (!best) return null; const c = Math.sqrt(n / (n - best.d - 1)); best.e = ys.map((y, i) => (y - best.f[i]) * c); return best;
}
const wmean = (a, w) => a.reduce((s, v, i) => s + v * w[i], 0) / w.reduce((s, v) => s + v, 0);
const wsd = (a, w) => { const m = wmean(a, w); return Math.sqrt(wmean(a.map(v => (v - m) ** 2), w)); };
const wq = (a, w, p) => { const o = a.map((v, i) => [v, w[i]]).sort((x, y) => x[0] - y[0]), T = w.reduce((s, v) => s + v, 0); let c = 0; for (const [v, ww] of o) { c += ww; if (c >= p * T) return v; } return o[o.length - 1][0]; };
const inv = (v, xs, ys) => { if (v <= xs[0]) return ys[0]; for (let i = 1; i < xs.length; i++) if (v <= xs[i]) return ys[i - 1] + (ys[i] - ys[i - 1]) * (v - xs[i - 1]) / (xs[i] - xs[i - 1] || 1); return ys[ys.length - 1]; };
module.exports = { M, L, GEN, groups, cl, cnt, W, flex2, wmean, wsd, wq, inv, byName, lag1, mad, fitFree, mean, med, sdv, setSeed, rand, norm, nm, fs, Reg };
