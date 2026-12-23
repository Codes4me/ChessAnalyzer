// synthetic datasets for ALL 10 pool model types
const Z = require('./lib2.js'); const { L, GEN, groups, W, flex2, byName, lag1, mad, mean, sdv, setSeed, rand, norm, inv, fs } = Z; const { makeNoise } = require('./noisegen.js');
const PAR = JSON.parse(fs.readFileSync(require('path').join(__dirname, 'noise_params3.json')));
const TYPES = [...GEN, 'RANSAC (robust line)', 'AR(1)', 'ARIMA'];            // 10 pool model types as TRUE generators
function build(subset) {
  const byType = Object.fromEntries(TYPES.map(t => [t, []])); const madC = {};
  groups.forEach((g, gi) => { const [xs, yr] = g.columns, n = xs.length; if (n < 12 || /Plies vs Perft/.test(g.title) || (subset && !subset.has(gi))) return; const ord = xs.every((v, i) => i === 0 || v > xs[i - 1]);
    const fl = flex2(xs, yr); if (!fl) return; const e = fl.e.map(v => v - mean(fl.e)), madc = mad(fl.e) / inv(ord ? lag1(e) : 0, PAR.phiEst, PAR.rEst); const sx = [...xs].sort((a, b) => a - b);
    for (const A of GEN) { let f; try { setSeed(gi); f = byName[A].fit(xs, yr); } catch (er) { continue; } if (!(f.r2 >= 0.5)) continue; const tr = xs.map(x => f.predict(x)); if (!tr.every(Number.isFinite)) continue; const rm = mad(yr.map((y, i) => y - tr[i]));
      const inst = { kind: 'curve', gi, predict: f.predict, xs: sx, ord, mad: Math.min(madc, rm), w: W[gi] }; byType[A].push(inst); if (A.startsWith('Theil')) byType['RANSAC (robust line)'].push({ ...inst, outliers: true }); }
    if (ord && n >= 15) { const y = yr, mu = mean(y), c = y.map(v => v - mu), phi = Math.max(-0.9, Math.min(0.98, lag1(c))), sd = sdv(y); byType['AR(1)'].push({ kind: 'ar1', gi, mu, phi, sig: sd * Math.sqrt(1 - phi * phi), y0: y[0], xs: sx, ord: true, w: W[gi] });
      const d = y.slice(1).map((v, i) => v - y[i]), dm = mean(d), dc = d.map(v => v - dm), pd = Math.max(-0.9, Math.min(0.95, lag1(dc))), sdd = sdv(d); byType['ARIMA'].push({ kind: 'arima', gi, d: dm, phi: pd, sig: sdd * Math.sqrt(1 - pd * pd), y0: y[0], xs: sx, ord: true, w: W[gi] }); } });
  return byType;
}
const sizeCum = (() => { let s = 0; return W.map(v => (s += v)); })();
const pickW = (items, key) => { let s = 0; const c = items.map(i => (s += i[key])); const u = rand() * s; return items[c.findIndex(v => v >= u)]; };
function draw(inst) {
  const it = pickW(inst, 'w'), u = rand() * sizeCum[sizeCum.length - 1], gi = sizeCum.findIndex(v => v >= u), n = Math.max(10, Math.min(400, groups[gi].columns[0].length));
  const q = i => { const p = i / (n - 1) * (it.xs.length - 1), lo = Math.floor(p), hi = Math.min(lo + 1, it.xs.length - 1); return it.xs[lo] + (it.xs[hi] - it.xs[lo]) * (p - lo); };
  let xs = Array.from({ length: n }, (_, i) => q(i)), ys;
  if (it.kind === 'curve') { if (!it.ord) for (let i = n - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [xs[i], xs[j]] = [xs[j], xs[i]]; } const nz = makeNoise(n, it.mad, PAR.noise, it.ord); ys = xs.map((x, i) => it.predict(x) + nz.e[i]);
    if (it.outliers) { const k = Math.max(2, Math.round(0.2 * n)), s = it.mad * 1.4826 || 1; for (let c = 0; c < k; c++) { const i = Math.floor(rand() * n); ys[i] += (rand() < 0.5 ? -1 : 1) * (5 + 3 * rand()) * s; } } }
  else if (it.kind === 'ar1') { ys = [it.y0]; for (let i = 1; i < n; i++) ys.push(it.mu + it.phi * (ys[i - 1] - it.mu) + it.sig * norm()); }
  else { ys = [it.y0]; let dprev = it.d; for (let i = 1; i < n; i++) { const dn = it.d + it.phi * (dprev - it.d) + it.sig * norm(); ys.push(ys[i - 1] + dn); dprev = dn; } }
  return { xs, ys, n, gi: it.gi };
}
module.exports = { TYPES, build, draw };
