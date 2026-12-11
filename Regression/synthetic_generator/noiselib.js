const fs = require('fs');
const R = require('path').join(__dirname, '..') + require('path').sep;
const Reg = require(R + 'regression'), { CANDIDATES } = require(R + 'model_candidates'), P = require(R + 'data_parser');
let seed = 1; const rand = () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const setSeed = v => { seed = v; };
const norm = () => Math.sqrt(-2 * Math.log(Math.max(1e-12, rand()))) * Math.cos(2 * Math.PI * rand());
const mean = a => a.reduce((s, v) => s + v, 0) / a.length, med = a => { const s = [...a].sort((x, y) => x - y), h = s.length >> 1; return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2; };
const sdv = a => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v - m) ** 2))); };
const erf = x => { const a = Math.abs(x); let r; if (a < 2) { let tt = a, s = a; for (let n = 1; n < 60; n++) { tt *= -a * a / n; s += tt / (2 * n + 1); } r = 2 / Math.sqrt(Math.PI) * s; } else { let f = 0; for (let n = 80; n > 0; n--) f = (n / 2) / (a + f); r = 1 - Math.exp(-a * a) / Math.sqrt(Math.PI) / (a + f); } return x < 0 ? -r : r; };
const lgam = z => { const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5]; let x = z, y = z, tmp = x + 5.5; tmp -= (x + 0.5) * Math.log(tmp); let s = 1.000000000190015; for (const cj of c) s += cj / ++y; return -tmp + Math.log(2.5066282746310005 * s / x); };
function nm(f, x0, it = 600) { const n = x0.length; let S = [x0, ...x0.map((_, i) => x0.map((v, j) => j === i ? (v === 0 ? 0.05 : v * 1.2) : v))].map(x => ({ x, f: f(x) })); for (let k = 0; k < it; k++) { S.sort((a, b) => a.f - b.f); const c = Array.from({ length: n }, (_, j) => S.slice(0, n).reduce((s, p) => s + p.x[j], 0) / n), w = S[n], refl = c.map((v, j) => v + (v - w.x[j])), fr = f(refl); if (fr < S[0].f) { const ex = c.map((v, j) => v + 2 * (v - w.x[j])), fe = f(ex); S[n] = fe < fr ? { x: ex, f: fe } : { x: refl, f: fr }; } else if (fr < S[n - 1].f) S[n] = { x: refl, f: fr }; else { const co = c.map((v, j) => v + 0.5 * (w.x[j] - v)), fc = f(co); if (fc < w.f) S[n] = { x: co, f: fc }; else S = S.map((p, i) => i === 0 ? p : { x: p.x.map((v, j) => S[0].x[j] + 0.5 * (v - S[0].x[j])), f: 0 }).map(p => p.f === 0 ? { x: p.x, f: f(p.x) } : p); } } S.sort((a, b) => a.f - b.f); return S[0]; }

module.exports = { fs, R, Reg, CANDIDATES, P, rand, setSeed, norm, mean, med, sdv, erf, lgam, nm };
