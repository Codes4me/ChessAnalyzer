// features of one dataset (x,y), used for the real-vs-synthetic classifier; plus classifiers and weighted AUC
const med = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const mean = a => a.reduce((s, v) => s + v, 0) / a.length, sd = a => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v - m) ** 2))); };
const decOf = v => { if (Number.isInteger(v)) return 0; let d = 0; const x = Math.abs(v); while (d < 8 && Math.abs(x * 10 ** d - Math.round(x * 10 ** d)) > 1e-7 * Math.max(1, x * 10 ** d)) d++; return d; };
const l10 = v => Math.log10(Math.max(Math.abs(v), 1e-9));
const FEATS = ['log10 n', 'x sorted', 'x whole', 'x starts 0/1', 'x row index', 'x even steps', 'x has ties', 'x distinct share', 'log10 |x median|', 'log10 x range', 'x gap CV', 'y whole', 'y positive', 'y has negative', 'y decimals', 'y distinct share', 'log10 |y median|', 'log10 y sd', 'y sd/|median|', 'y mult of 5 share', 'y lag-1 autocorr', 'y skew', 'y kurtosis', 'trend R2 (y on rank)', 'sd(diff y)/sd(y)', 'x-y rank corr'];
function feat(xs0, ys0) {
  const n = xs0.length, sorted = xs0.every((v, i) => i === 0 || v >= xs0[i - 1]), idx = xs0.map((_, i) => i).sort((a, b) => xs0[a] - xs0[b] || a - b), xs = idx.map(i => xs0[i]), ys = idx.map(i => ys0[i]);
  const gaps = xs.slice(1).map((v, i) => v - xs[i]), gm = mean(gaps), xr = xs[n - 1] - xs[0], xInt = xs.every(Number.isInteger), yInt = ys.every(Number.isInteger);
  const ym = mean(ys), ys_ = sd(ys) || 1e-12, z = ys.map(v => (v - ym) / ys_), lag = (() => { let s = 0; for (let i = 1; i < n; i++) s += z[i] * z[i - 1]; return s / n; })();
  const rk = a => { const o = a.map((v, i) => [v, i]).sort((p, q) => p[0] - q[0]), r = new Array(a.length); o.forEach(([, i], k) => r[i] = k); return r; };
  const r1 = rk(xs), r2 = rk(ys), cr = (() => { const m1 = mean(r1), m2 = mean(r2); const c = mean(r1.map((v, i) => (v - m1) * (r2[i] - m2))) / (sd(r1) * sd(r2) || 1); return c; })();
  const tr = (() => { const t = Array.from({ length: n }, (_, i) => i), mt = mean(t), c = mean(t.map((v, i) => (v - mt) * (ys[i] - ym))) / (sd(t) * ys_); return c * c; })();
  const d = ys.slice(1).map((v, i) => v - ys[i]);
  const ymed = med(ys);
  return [Math.log10(n), +sorted, +xInt, +(xs[0] === 0 || xs[0] === 1), +(xInt && xs[0] <= 1 && gaps.every(g => g === 1)), +(Math.abs(sd(gaps)) < 0.01 * Math.abs(gm || 1)), +(gaps.some(g => g === 0)), new Set(xs).size / n, l10(med(xs)), l10(xr || 1e-9), (sd(gaps) / (Math.abs(gm) || 1)), +yInt, +ys.every(v => v > 0), +ys.some(v => v < 0), Math.min(6, Math.max(...ys.map(decOf))), new Set(ys).size / n, l10(ymed), l10(ys_), ys_ / (Math.abs(ymed) || 1e-9) > 50 ? Math.log10(50) : Math.log10(ys_ / (Math.abs(ymed) || 1e-9) + 1e-9), ys.filter(v => Number.isInteger(v) && v % 5 === 0).length / n, lag, mean(z.map(v => v ** 3)), mean(z.map(v => v ** 4)), tr, (sd(d) / ys_), cr];
}
// ---- classifiers: logistic (L2) and bagged depth-4 trees ----
function logistic(X, y, w, lam = 1, its = 400) { const p = X[0].length, mu = Array(p).fill(0), sg = Array(p).fill(1); for (let j = 0; j < p; j++) { mu[j] = mean(X.map(r => r[j])); sg[j] = sd(X.map(r => r[j])) || 1; } const Z = X.map(r => r.map((v, j) => (v - mu[j]) / sg[j])); let b = Array(p + 1).fill(0), W = w.reduce((a, c) => a + c, 0);
  for (let it = 0; it < its; it++) { const g = Array(p + 1).fill(0); Z.forEach((r, i) => { let s = b[p]; for (let j = 0; j < p; j++) s += b[j] * r[j]; const pr = 1 / (1 + Math.exp(-s)), e = (pr - y[i]) * w[i] / W; for (let j = 0; j < p; j++) g[j] += e * r[j]; g[p] += e; }); for (let j = 0; j <= p; j++) b[j] -= 0.8 * (g[j] + (j < p ? lam * b[j] / Z.length : 0)); }
  return x => { const r = x.map((v, j) => (v - mu[j]) / sg[j]); let s = b[p]; for (let j = 0; j < p; j++) s += b[j] * r[j]; return s; }; }
function tree(X, y, w, depth, rng) { const p = X[0].length, leaf = () => { const a = w.reduce((s, v, i) => s + v * y[i], 0), t = w.reduce((s, v) => s + v, 0); return { v: a / (t || 1) }; };
  if (depth === 0 || X.length < 6 || new Set(y).size < 2) return leaf(); let best = null; const fs_ = []; while (fs_.length < Math.max(3, Math.round(Math.sqrt(p)))) { const f = Math.floor(rng() * p); if (!fs_.includes(f)) fs_.push(f); }
  for (const f of fs_) { const vals = [...new Set(X.map(r => r[f]))].sort((a, b) => a - b); for (let k = 0; k < Math.min(vals.length - 1, 12); k++) { const th = vals.length > 13 ? vals[Math.floor((k + 1) * vals.length / 13)] : (vals[k] + vals[k + 1]) / 2; let wl = 0, al = 0, wr = 0, ar = 0; X.forEach((r, i) => { if (r[f] <= th) { wl += w[i]; al += w[i] * y[i]; } else { wr += w[i]; ar += w[i] * y[i]; } }); if (wl < 1e-9 || wr < 1e-9) continue; const gl = 2 * al / wl * (1 - al / wl) * wl, gr = 2 * ar / wr * (1 - ar / wr) * wr; if (!best || gl + gr < best.g) best = { g: gl + gr, f, th }; } }
  if (!best) return leaf(); const L = [], R = []; X.forEach((r, i) => (r[best.f] <= best.th ? L : R).push(i)); const sub = ix => [ix.map(i => X[i]), ix.map(i => y[i]), ix.map(i => w[i])];
  const [XL, yL, wL] = sub(L), [XR, yR, wR] = sub(R); return { f: best.f, th: best.th, l: tree(XL, yL, wL, depth - 1, rng), r: tree(XR, yR, wR, depth - 1, rng) }; }
const tpred = (t, x) => t.v !== undefined ? t.v : tpred(x[t.f] <= t.th ? t.l : t.r, x);
function forest(X, y, w, rng, T = 80) { const ts = []; for (let k = 0; k < T; k++) { const ix = X.map(() => Math.floor(rng() * X.length)); ts.push(tree(ix.map(i => X[i]), ix.map(i => y[i]), ix.map(i => w[i]), 4, rng)); } return x => mean(ts.map(t => tpred(t, x))); }
function wAUC(sc, y, w) { let num = 0, den = 0; for (let i = 0; i < sc.length; i++) if (y[i] === 1) for (let j = 0; j < sc.length; j++) if (y[j] === 0) { const ww = w[i] * w[j]; den += ww; num += ww * (sc[i] > sc[j] ? 1 : sc[i] === sc[j] ? 0.5 : 0); } return num / den; }
module.exports = { feat, FEATS, logistic, forest, wAUC, med, mean, sd, decOf };
