// gen10: noise -> AR(1) persistence (from a real dataset's one-step R^2) -> add a linear trend whose strength is
// solved so that AR(1)'s 70/30 TEST R^2 on this series equals that same real dataset's test R^2.
const Z = require('./lib2.js'); const { L, groups, W, rand, norm } = Z; const { CANDIDATES, Reg } = L;
const G8 = require('./gen8.js'); const { mean, sd } = require('./feat.js'); const ar1 = CANDIDATES.find(c => c.name === 'AR(1)');
const G9 = require('./gen9.js'); const G3 = require('./gen3s.js'); const DON = new Map(); function donors(subset) { const key = [...subset].sort((a, b) => a - b).join(','); if (DON.has(key)) return DON.get(key); const by = G3.build(subset), out = []; for (const t of Object.keys(by)) for (const it of by[t]) { if (it.kind !== 'curve') continue; const g = Array.from({ length: 200 }, (_, i) => it.predict(it.xs[0] + (it.xs[it.xs.length - 1] - it.xs[0]) * i / 199)); if (!g.every(Number.isFinite)) continue; const m = g.reduce((a, b) => a + b, 0) / 200, sd_ = Math.sqrt(g.reduce((a, b) => a + (b - m) ** 2, 0) / 200) || 1e-9; out.push(u => (it.predict(it.xs[0] + (it.xs[it.xs.length - 1] - it.xs[0]) * u) - m) / sd_); } DON.set(key, out); return out; }
function testR2(xs, ys) { const n = xs.length, tl = Math.floor(n * 0.7); if (n - tl < 2) return NaN; try { const f = ar1.fit(xs.slice(0, tl), ys.slice(0, tl)); const v = Reg.computeR2FullVarianceSequential(ys, ys[tl - 1], xs.slice(tl), ys.slice(tl), f.predict); return Number.isFinite(v) ? Math.max(-1, Math.min(1, v)) : -1; } catch (e) { return -1; } }
function realPairs() { const out = []; groups.forEach((g, gi) => { const x = g.columns[0], y = g.columns[1]; if (x.length < 10) return; try { const r = ar1.fit(x, y).r2, t = testR2(x, y); if (Number.isFinite(r) && Number.isFinite(t)) out.push({ r: Math.max(0, r), t, w: W[gi], gi, phi: ar1.fit(x, y).phi }); } catch (e) {} }); return out; }

// ---- fitted distribution for AR(1) persistence: P(phi<0), P(phi>=1), beta (or logit-normal) on |phi| in (0,1) ----
const lgam = z => { const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5]; let y = z, t = z + 5.5; t -= (z + .5) * Math.log(t); let s = 1.000000000190015; for (const q of c) s += q / ++y; return -t + Math.log(2.5066282746310005 * s / z); };
const CLP = v => Math.min(1 - 1e-3, Math.max(1e-3, v));
function fitBeta(xs) { const T = xs.reduce((s, r) => s + r[1], 0); const f = q => { const al = Math.exp(q[0]), be = Math.exp(q[1]); return -xs.reduce((s, [x, w]) => s + w * ((al - 1) * Math.log(x) + (be - 1) * Math.log(1 - x) - (lgam(al) + lgam(be) - lgam(al + be))), 0) / T; };
  let P = [[0, 0], [0.8, 0], [0, 0.8]], F = P.map(f); for (let it = 0; it < 250; it++) { const o = [0, 1, 2].sort((i, j) => F[i] - F[j]); P = o.map(i => P[i]); F = o.map(i => F[i]); const c = [(P[0][0] + P[1][0]) / 2, (P[0][1] + P[1][1]) / 2]; const r = [c[0] + (c[0] - P[2][0]), c[1] + (c[1] - P[2][1])], fr = f(r);
    if (fr < F[0]) { const e = [c[0] + 2 * (c[0] - P[2][0]), c[1] + 2 * (c[1] - P[2][1])], fe = f(e); if (fe < fr) { P[2] = e; F[2] = fe; } else { P[2] = r; F[2] = fr; } } else if (fr < F[1]) { P[2] = r; F[2] = fr; } else { const k = [c[0] + 0.5 * (P[2][0] - c[0]), c[1] + 0.5 * (P[2][1] - c[1])], fk = f(k); if (fk < F[2]) { P[2] = k; F[2] = fk; } else for (const i of [1, 2]) { P[i] = [P[0][0] + 0.5 * (P[i][0] - P[0][0]), P[0][1] + 0.5 * (P[i][1] - P[0][1])]; F[i] = f(P[i]); } } }
  const bi = F.indexOf(Math.min(...F)); return { al: Math.exp(P[bi][0]), be: Math.exp(P[bi][1]) }; }
function gammaDraw(k) { if (k < 1) return gammaDraw(k + 1) * Math.pow(rand(), 1 / k); const d = k - 1 / 3, c = 1 / Math.sqrt(9 * d); for (;;) { let x, v; do { x = norm(); v = 1 + c * x; } while (v <= 0); v = v ** 3; const u = rand(); if (Math.log(u) < 0.5 * x * x + d - d * v + d * Math.log(v)) return d * v; } }
const betaDraw = (al, be) => { const a = gammaDraw(al), b = gammaDraw(be); return a / (a + b); };
function makePhiSampler(pairs, kind) { const T = pairs.reduce((s, p) => s + p.w, 0), frac = f => pairs.filter(f).reduce((s, p) => s + p.w, 0) / T; const pNeg = frac(p => p.phi < 0), pHi = frac(p => p.phi >= 1);
  const inside = pairs.filter(p => Math.abs(p.phi) < 1).map(p => [CLP(Math.abs(p.phi)), p.w]);
  if (kind === 'logit') { const W_ = inside.reduce((s, r) => s + r[1], 0), lt = v => Math.log(v / (1 - v)), m = inside.reduce((s, [v, w]) => s + w * lt(v), 0) / W_, sd2 = inside.reduce((s, [v, w]) => s + w * (lt(v) - m) ** 2, 0) / W_;
    return () => { const u = rand(); if (u < pHi) return 0.999; const t = m + Math.sqrt(sd2) * norm(), v = 1 / (1 + Math.exp(-t)); return (rand() < pNeg / (1 - pHi) ? -1 : 1) * v; }; }
  const b = fitBeta(inside); return () => { const u = rand(); if (u < pHi) return 0.999; return (rand() < pNeg / (1 - pHi) ? -1 : 1) * Math.min(0.999, betaDraw(b.al, b.be)); }; }

// ---- model for the trend target: z = log(1.02 - testR2); kind = 'line' (Gaussian around a line in phi), 'gauss1' (one Gaussian, ignores phi), 'gauss2' (two Gaussians, ignores phi)
function makeTargetSampler(pairs, kind) { const rows = pairs.filter(p => Number.isFinite(p.t)).map(p => ({ x: Math.min(1, Math.max(0, p.phi)), z: Math.log(1.02 - p.t), w: p.w })), T = rows.reduce((s, r) => s + r.w, 0);
  const m = rows.reduce((s, r) => s + r.w * r.z, 0) / T, v = rows.reduce((s, r) => s + r.w * (r.z - m) ** 2, 0) / T;
  if (kind === 'gauss1') return () => m + Math.sqrt(v) * norm();
  if (kind === 'gauss2') { const NP = (x, mu, sg) => -0.5 * Math.log(2 * Math.PI * sg * sg) - (x - mu) ** 2 / (2 * sg * sg); let pi = 0.5, mu = [m - Math.sqrt(v), m + Math.sqrt(v)], sg = [Math.sqrt(v), Math.sqrt(v)];
    for (let it = 0; it < 100; it++) { const g = rows.map(r => { const a = pi * Math.exp(NP(r.z, mu[0], sg[0])), b = (1 - pi) * Math.exp(NP(r.z, mu[1], sg[1])); return a / (a + b + 1e-300); }); const W0 = rows.reduce((t, r, i) => t + r.w * g[i], 0), W1 = T - W0; pi = Math.min(0.98, Math.max(0.02, W0 / T));
      mu = [rows.reduce((t, r, i) => t + r.w * g[i] * r.z, 0) / W0, rows.reduce((t, r, i) => t + r.w * (1 - g[i]) * r.z, 0) / W1]; sg = [Math.max(0.05, Math.sqrt(rows.reduce((t, r, i) => t + r.w * g[i] * (r.z - mu[0]) ** 2, 0) / W0)), Math.max(0.05, Math.sqrt(rows.reduce((t, r, i) => t + r.w * (1 - g[i]) * (r.z - mu[1]) ** 2, 0) / W1))]; }
    return () => { const k = rand() < pi ? 0 : 1; return mu[k] + sg[k] * norm(); }; }
  const mx = rows.reduce((s, r) => s + r.w * r.x, 0) / T, vx = rows.reduce((s, r) => s + r.w * (r.x - mx) ** 2, 0) / T, cxy = rows.reduce((s, r) => s + r.w * (r.x - mx) * (r.z - m), 0) / T, b = vx > 0 ? cxy / vx : 0, a0 = m - b * mx;
  const sres = Math.sqrt(rows.reduce((s, r) => s + r.w * (r.z - a0 - b * r.x) ** 2, 0) / T); return x => a0 + b * x + sres * norm(); }

// ---- noise kinds for the base series ----
const curvesN = CANDIDATES.filter(c => /quadratic|S-curve|logarithmic|power with offset|Theil/.test(c.name)); const rcacheN = new Map();
function residN(gi) { if (rcacheN.has(gi)) return rcacheN.get(gi); const g = groups[gi], x = g.columns[0], y = g.columns[1]; let best = null, br = -Infinity; const m = mean(y);
  if (x.length >= 12) for (const c of curvesN) { try { const f = c.fit(x, y), p = x.map(v => f.predict(v)); if (!p.every(Number.isFinite)) continue; let A = 0, B = 0; y.forEach((v, i) => { A += (v - p[i]) ** 2; B += (v - m) ** 2; }); const r = B > 0 ? 1 - A / B : -1; if (r > br) { br = r; best = p; } } catch (e) {} }
  let out = []; if (best) { const r = y.map((v, i) => v - best[i]), s = sd(r); if (s > 0) out = r.map(v => v / s); } rcacheN.set(gi, out); return out; }
function makeNoiseSampler(kind, subset) { const chi = k => { let s = 0; for (let i = 0; i < k; i++) s += norm() ** 2; return s; };
  if (kind === 'gauss') return () => norm();
  if (kind === 't5') return () => norm() / Math.sqrt(chi(5) / 5);
  if (kind === 't3') return () => norm() / Math.sqrt(chi(3) / 3);
  if (kind === 'laplace') return () => { const u = rand() - 0.5; return -Math.sign(u) * Math.log(1 - 2 * Math.abs(u)); };
  if (kind === 'scalemix') return () => norm() * (rand() < 0.1 ? 3 : 1);
  if (kind === 'pooled') { const pool = []; [...subset].forEach(gi => residN(gi).forEach(v => pool.push(v))); return () => pool[Math.floor(rand() * pool.length)]; }
  return null; }

// ---- time structure applied to the standardized noise array ----
function timeStructure(kind, e) { const n = e.length; if (!kind) return e; const u = i => (n > 1 ? i / (n - 1) : 0);
  if (kind === 'hetero') { const k = 0.9 * norm(); return e.map((v, i) => v * Math.exp(k * (u(i) - 0.5))); }
  if (kind === 'garch') { let l = 0; return e.map(v => { l = 0.9 * l + 0.45 * norm(); return v * Math.exp(l); }); }
  if (kind === 'burst') { const a = Math.floor(rand() * n * 0.7), len = Math.max(2, Math.round(n * (0.1 + 0.3 * rand()))); return e.map((v, i) => i >= a && i < a + len ? v * 3 : v); }
  if (kind === 'shift') { const k = 1 + Math.floor(rand() * 3), at = Array.from({ length: k }, () => Math.floor(rand() * n)), sz = at.map(() => norm() * 1.2); return e.map((v, i) => v + at.reduce((s, a, j) => s + (i >= a ? sz[j] : 0), 0)); }
  if (kind === 'cycle') { const A = Math.abs(norm()) * 0.8, per = 3 + 9 * rand(), ph = rand() * 2 * Math.PI; return e.map((v, i) => v + A * Math.sin(2 * Math.PI * i / per + ph)); }
  return e; }

// ---- parametric curve shapes (no donor datasets). parameters drawn from ranges read off the real fits ----
function paramShape(famW) { const fams = ['quad', 'scurve', 'exp', 'log', 'power'], w = famW || [1, 1, 1, 1, 1], T = w.reduce((a, b) => a + b, 0); let u = rand() * T, k = 0; for (; k < 5; k++) { u -= w[k]; if (u <= 0) break; } const f = fams[Math.min(k, 4)], ln = (m, s) => Math.exp(Math.log(m) + s * norm());
  if (f === 'quad') { const c1 = 5 * norm(), c2 = 4.5 * norm(); return x => c1 * x + c2 * x * x; }
  if (f === 'scurve') { const st = ln(3, 1), mid = -0.2 + 1.4 * rand(), sg = rand() < 0.5 ? -1 : 1; return x => sg / (1 + Math.exp(-st * (x - mid))); }
  if (f === 'exp') { const g = 0.4 + 1.0 * norm(); return x => Math.exp(g * x); }
  if (f === 'log') { const a = ln(5, 0.8); return x => Math.log(1 + a * x); }
  const p = ln(0.8, 0.7); return x => Math.pow(x, p); }
function makeGen12u(subset, opts = {}) { const typeOrder = JSON.parse(require('fs').readFileSync(require('path').join(__dirname, 'gen7_config.json'))).typeOrder;
  const flat = typeOrder.map((_, i) => i === typeOrder.indexOf('flat noise') ? 1 : 0); const g8 = G8.makeGen(subset, { typeW: flat });
  const tg = opts.pairs || (global.__RPU2 = global.__RPU2 || realPairs()).filter(p => subset.has(p.gi)), TW = tg.reduce((s, t) => s + t.w, 0); const TM = opts.tModel ? (() => { const f = makeTargetSampler(tg, opts.tModel); return opts.tModel === 'line' ? f : () => f(); })() : null; const NOISE = opts.noiseKind ? makeNoiseSampler(opts.noiseKind, subset) : null; const PHI = opts.phiZero ? (() => 0) : opts.phiDist ? makePhiSampler(tg, opts.phiDist) : null;
  const pick = () => { let u = rand() * TW, s = 0; for (const t of tg) { s += t.w; if (s >= u) return t; } return tg[tg.length - 1]; };
  function draw() { const s = g8.draw(), n = s.n; if (n < 10) return s; const T0 = pick(); let T = T0; const idx = s.xs.map((_, i) => i).sort((a, b) => s.xs[a] - s.xs[b]); const xs = idx.map(i => s.xs[i]), ys = idx.map(i => s.ys[i]);
    const nonneg = ys.every(v => v >= 0), isInt = ys.every(Number.isInteger), m0 = mean(ys), s0 = sd(ys) || 1; const noise = timeStructure(opts.timeNoise, NOISE ? Array.from({ length: n }, NOISE) : ys.map(v => (v - m0) / s0));
    const phi = PHI ? PHI() : (() => { let lo = 0, hi = 0.9999; if (T.r <= 0.001) return 0; for (let b = 0; b < 30; b++) { const p = (lo + hi) / 2, o = [noise[0]]; for (let i = 1; i < n; i++) o.push(p * o[i - 1] + Math.sqrt(1 - p * p) * noise[i]); if (G9.r2one(o) < T.r) lo = p; else hi = p; } return (lo + hi) / 2; })(); if (TM) { const zz = TM(Math.min(1, Math.max(0, phi))); T = { ...T0, t: Math.max(-1, Math.min(0.9995, 1.02 - Math.exp(zz))) }; }
    let base = [noise[0]]; for (let i = 1; i < n; i++) base.push(phi * base[i - 1] + Math.sqrt(1 - phi * phi) * noise[i]);
    const lin = rand() < (opts.pLin == null ? 0.5 : opts.pLin), DN = donors(subset), SM = opts.shapeMode || 'donor', useP = !lin && (SM === 'param' || (SM === 'mix' && rand() < 0.5)), useD = !lin && !useP && DN.length && rand() < (opts.pDonor == null ? 1 : opts.pDonor), dfun = useD ? DN[Math.floor(rand() * DN.length)] : null, pfun = useP ? paramShape(opts.famW) : null; const sg = rand() < 0.5 ? -1 : 1; const kind = rand(), pw = Math.exp((rand() * 2 - 1) * Math.log(4)), cc = 0.2 + 0.6 * rand(), kk = 4 + 12 * rand();
    let h = base.map((_, i) => { const u = i / (n - 1); return pfun ? pfun(u) : dfun ? dfun(u) : lin ? u : kind < 0.4 ? Math.pow(u, pw) : kind < 0.7 ? (u - cc) ** 2 : 1 / (1 + Math.exp(-kk * (u - cc))); }); const hm = mean(h), hs = sd(h) || 1; h = h.map(q => (q - hm) / hs);
    const mk = tau => { const v = base.map((q, i) => q + sg * tau * h[i]); const mz = mean(v), sz = sd(v) || 1; return v.map(q => (q - mz) / sz); };
    let lo = 0, hi = 40; let t0 = testR2(xs, mk(0)); let tau = 0;
    // phiAdjust: the trend below can only RAISE test R^2. When the noise alone already beats the target, lower the
    // carry-over until it matches, instead of leaving a wandering trendless series (Auto's curves chase the wander).
    if (opts.phiAdjust && t0 > T.t && phi > 0) { const mkBase = p => { const b = [noise[0]]; for (let i = 1; i < n; i++) b.push(p * b[i - 1] + Math.sqrt(1 - p * p) * noise[i]); return b; }; let a = 0, z = Math.min(phi, 0.999); for (let it = 0; it < 12; it++) { const m = (a + z) / 2; base = mkBase(m); if (testR2(xs, mk(0)) > T.t) z = m; else a = m; } base = mkBase(a); t0 = testR2(xs, mk(0)); }
    if (t0 < T.t) { for (let b = 0; b < 25; b++) { const m = (lo + hi) / 2; if (testR2(xs, mk(m)) < T.t) lo = m; else hi = m; } tau = (lo + hi) / 2; }
    // smoothShare: this share of series is nearly noise-free (formula-like data, common in the real corpus).
    if (opts.smoothShare && rand() < opts.smoothShare) tau = 30 * Math.pow(10, rand()); const best = mk(tau); let y = best.map(v => m0 + s0 * v); if (nonneg) y = y.map(v => Math.max(0, v)); if (isInt) y = y.map(Math.round);
    const back = new Array(n); idx.forEach((orig, k) => back[orig] = y[k]); return { ...s, ys: back, type: 'noise->AR1+mixed trend' }; }
  return { draw, pairs: tg }; }
module.exports = { makeGen12u, realPairs, testR2 };
