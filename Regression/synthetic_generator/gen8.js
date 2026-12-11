// gen4: draws x structure, scale, whole-number status and rounding from a smoothed bootstrap of measured dataset properties;
// curve SHAPE and NOISE come from donor instances (gen3s.build) in standardized units.
const Z = require('./lib2.js'); const { groups, W, rand, norm, fs } = Z; const { makeNoise } = require('./noisegen.js'); const G3 = require('./gen3s.js'); const { med, mean, sd, decOf } = require('./feat.js');
const PAR = JSON.parse(fs.readFileSync(require('path').join(__dirname, 'noise_params3.json')));
const q90 = a => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(0.9 * (s.length - 1))]; };
function props(xs0, ys0) { const n = xs0.length, sorted = xs0.every((v, i) => i === 0 || v >= xs0[i - 1]), xs = [...xs0].sort((a, b) => a - b), gaps = xs.slice(1).map((v, i) => v - xs[i]), pg = gaps.filter(g => g > 0), xInt = xs.every(Number.isInteger), yInt = ys0.every(Number.isInteger), gm = mean(gaps);
  const pos = ys0.every(v => v > 0), nonneg = !pos && ys0.every(v => v >= 0), ym = med(ys0), ysd = sd(ys0) || 1e-9, eps = Math.max(Math.abs(ym) * 0.01, 1e-9);
  const y5 = yInt ? ys0.filter(v => v % 5 === 0).length / n : 0; const zeroShare = ys0.filter(v => v === 0).length / n;
  return { n, ord: sorted, xmin: xs[0], step: pg.length ? med(pg) : 1, xrange: (xs[n - 1] - xs[0]) || 1, gapCV: Math.abs(sd(pg.length ? pg : [1]) / (mean(pg.length ? pg : [1]) || 1)), tieP: gaps.filter(g => g === 0).length / gaps.length, index: xInt && xs[0] <= 1 && gaps.every(g => g === 1), xInt, xDec: xInt ? 0 : Math.min(6, q90(xs.map(decOf))),
    yPos: pos, yNonNeg: nonneg, zeroShare, yInt, yDec: yInt ? 0 : Math.min(6, q90(ys0.map(decOf))), y5, ymed: ym, ysd, yCvl: (pos || nonneg) ? Math.max(0.005, sd(ys0.map(v => Math.log(Math.max(v, eps))))) : 0 }; }
const gaussJ = s => norm() * s;
function makeGen(subset, opts = {}) {
  const o = { jitter: 0.1, typeW: null, noiseScale: 1, nonneg: true, ties: true, heap5: true, fixRange: true, linFirst: false, trendAR: 0, zeros: true, ...opts };
  const byType = G3.build(subset), EXTRA = ['flat noise', 'sine wave', 'step change', 'wiggle'], types = [...G3.TYPES.filter(t => byType[t].length), ...EXTRA];
  const pr = []; groups.forEach((g, gi) => { if (!subset.has(gi) || g.columns[0].length < 8) return; pr.push({ ...props(g.columns[0], g.columns[1]), w: W[gi] }); });
  const T = pr.reduce((s, p) => s + p.w, 0), pickW = (arr, key = 'w') => { let s = 0; const u = rand() * arr.reduce((a, b) => a + b[key], 0); for (const a of arr) { s += a[key]; if (s >= u) return a; } return arr[arr.length - 1]; };
  const tw = o.typeW || types.map(() => 1);
  const std = it => { // standardized shape on u in [0,1] (+ noise in z units)
    if (it.kind === 'curve') { const g = Array.from({ length: 200 }, (_, i) => it.predict(it.xs[0] + (it.xs[it.xs.length - 1] - it.xs[0]) * i / 199)); const m = mean(g), s = sd(g) || 1e-9; return { kind: 'curve', f: u => (it.predict(it.xs[0] + (it.xs[it.xs.length - 1] - it.xs[0]) * u) - m) / s, madz: it.mad / s, ord: it.ord, outliers: it.outliers }; }
    return { kind: it.kind, it, ord: true }; };
  const stdCache = new Map(); const getStd = it => { if (!stdCache.has(it)) stdCache.set(it, std(it)); return stdCache.get(it); };
  function draw() {
    const P = pickW(pr), n = Math.max(8, Math.round(pickW(pr).n)), s = Math.pow(10, gaussJ(o.jitter)), tI = (() => { const u = rand() * tw.reduce((a, b) => a + b, 0); let c = 0; for (let k = 0; k < types.length; k++) { c += tw[k]; if (c >= u) return k; } return types.length - 1; })();
    const tn = types[tI]; let sh;
    if (EXTRA.includes(tn)) { const cs = G3.TYPES.filter(q => byType[q].length && byType[q][0].kind === 'curve').flatMap(q => byType[q]), madz = getStd(cs[Math.floor(rand() * cs.length)]).madz; let f;
      if (tn === 'flat noise') f = () => 0; else if (tn === 'sine wave') { const c = 0.5 + 3.5 * rand(), ph = rand(); f = u => Math.sin(2 * Math.PI * (c * u + ph)); } else if (tn === 'step change') { const c = 0.2 + 0.6 * rand(), c2 = rand() < 0.4 ? c + (1 - c) * rand() : 2, h2 = rand() * 2 - 0.5; f = u => u < c ? 0 : u < c2 ? 1 : 1 + h2; }
      else { const K = 3, cs_ = Array.from({ length: K }, () => [0.3 + 2.7 * rand(), rand(), rand() + 0.2]); f = u => cs_.reduce((s, [c, p, a]) => s + a * Math.sin(2 * Math.PI * (c * u + p)), 0); }
      sh = { kind: 'curve', f, madz: tn === 'flat noise' ? 1 : madz, ord: true }; } else sh = getStd(pickW(byType[tn]));
    // x
    let step = P.step, xmin = P.xmin; if (!P.index && !(P.xInt && step === 1)) { step *= s; if (Math.abs(xmin) > 1) xmin *= s; }
    const cv = P.gapCV, sig = Math.sqrt(Math.log(1 + cv * cv)), xs = []; let c = xmin;
    if (o.fixRange && !P.index) step = (P.xrange * (!(P.xInt && P.step === 1) ? s : 1)) / Math.max(1, n - 1); for (let i = 0; i < n; i++) { xs.push(c); let gp = step * (cv > 0 ? Math.exp(sig * norm() - sig * sig / 2) : 1); if (P.xInt) gp = Math.max(1, Math.round(gp)); if (o.ties && rand() < P.tieP) gp = 0; c += gp; }
    const rx = v => P.xInt ? Math.round(v) : (P.xDec ? Math.round(v * 10 ** P.xDec) / 10 ** P.xDec : v), X = xs.map(rx);
    // standardized y
    const span = xs[n - 1] - xs[0] || 1; let v;
    if (sh.kind === 'curve') { const nz = makeNoise(n, sh.madz * o.noiseScale, PAR.noise, sh.ord); v = xs.map((x, i) => sh.f((x - xs[0]) / span) + nz.e[i]); if (sh.outliers) { const k = Math.max(2, Math.round(0.2 * n)); for (let q = 0; q < k; q++) v[Math.floor(rand() * n)] += (rand() < 0.5 ? -1 : 1) * (5 + 3 * rand()) * (sh.madz * 1.4826 || 0.1); } }
    else if (sh.kind === 'ar1') { const a = sh.it; v = [norm()]; for (let i = 1; i < n; i++) v.push(a.phi * v[i - 1] + Math.sqrt(1 - a.phi * a.phi) * norm()); }
    else { const a = sh.it; v = [0]; let dp = a.d; for (let i = 1; i < n; i++) { const dn = a.d + a.phi * (dp - a.d) + a.sig * norm(); v.push(v[i - 1] + dn); dp = dn; } }
    if (o.trendAR && sh.kind !== 'curve') { const sg = rand() < 0.5 ? -1 : 1, sv = sd(v) || 1; v = v.map((q, i) => q / sv + sg * o.trendAR * Math.sqrt(3) * (2 * i / Math.max(1, n - 1) - 1)); }
    const m0 = med(v), s0 = sd(v) || 1; const zz = v.map(q => (q - m0) / s0);
    let ymed = P.ymed * s, ysd = P.ysd * s, y; const wantPos = P.yPos || (o.nonneg && P.yNonNeg);
    if (!wantPos) y = zz.map(q => ymed + ysd * q); else { y = o.linFirst ? zz.map(q => ymed + ysd * q) : null; if (!y || y.some(q => P.yPos ? q <= 0 : q < 0)) y = zz.map(q => ymed * Math.exp(P.yCvl * q)); }
    if (o.zeros && P.yNonNeg && P.zeroShare > 0) { const k = Math.max(1, Math.round(P.zeroShare * n)), thr = [...y].sort((p, q) => p - q)[k - 1]; y = y.map(q => q <= thr ? 0 : q); }
    if (P.yInt) { y = y.map(Math.round); if (o.heap5 && P.y5 > 0.2) { const ex = (P.y5 - 0.2) / 0.8; y = y.map(q => rand() < ex ? 5 * Math.round(q / 5) : q); } } else if (P.yDec) y = y.map(q => Math.round(q * 10 ** P.yDec) / 10 ** P.yDec);
    let xo = X, yo = y; if (!P.ord) { const idx = X.map((_, i) => i); for (let i = n - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; } xo = idx.map(i => X[i]); yo = idx.map(i => y[i]); }
    return { xs: xo, ys: yo, n, type: types[tI] };
  }
  return { draw, types, props: pr };
}
module.exports = { makeGen, props };
