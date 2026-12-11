// gen9: start from pure noise (gen8 'flat noise': x structure, scale, rounding from gen8), fit AR(1) to it,
// move each point toward its one-step fit by a factor k, chosen so a REFIT AR(1) has the target one-step R^2
// (target = AR(1) r2 of a random real dataset, cluster-weighted).
const Z = require('./lib2.js'); const { L, groups, W, rand } = Z; const { CANDIDATES } = L;
const G8 = require('./gen8.js'); const { mean, sd } = require('./feat.js'); const ar1 = CANDIDATES.find(c => c.name === 'AR(1)');
function ols(y) { const n = y.length - 1; let sx = 0, sy = 0; for (let i = 0; i < n; i++) { sx += y[i]; sy += y[i + 1]; } const mx = sx / n, my = sy / n; let sxy = 0, sxx = 0; for (let i = 0; i < n; i++) { sxy += (y[i] - mx) * (y[i + 1] - my); sxx += (y[i] - mx) ** 2; } const phi = sxx > 0 ? sxy / sxx : 0; return { phi, c: my - phi * mx }; }
function r2one(y) { const f = ols(y), my = mean(y.slice(1)); let A = 0, B = 0; for (let i = 1; i < y.length; i++) { A += (y[i] - f.c - f.phi * y[i - 1]) ** 2; B += (y[i] - my) ** 2; } return B > 0 ? 1 - A / B : 0; }
function realTargets() { const out = []; groups.forEach((g, gi) => { const x = g.columns[0], y = g.columns[1]; if (x.length < 8) return; try { const r = ar1.fit(x, y).r2; if (Number.isFinite(r)) out.push({ r: Math.max(0, r), w: W[gi] }); } catch (e) {} }); return out; }
function makeGen9(subset, opts = {}) { const o = { mode: 'refit', ...opts }; const typeOrder = JSON.parse(require('fs').readFileSync(require('path').join(__dirname, 'gen7_config.json'))).typeOrder;
  const flat = typeOrder.map((_, i) => i === typeOrder.indexOf('flat noise') ? 1 : 0); const g8 = G8.makeGen(subset, { typeW: flat });
  const tg = o.targets || realTargets(), TW = tg.reduce((s, t) => s + t.w, 0);
  const pick = () => { let u = rand() * TW, s = 0; for (const t of tg) { s += t.w; if (s >= u) return t.r; } return tg[tg.length - 1].r; };
  function draw() { const s = g8.draw(), n = s.n; if (n < 10) return s; const tgt = pick(); const idx = s.xs.map((_, i) => i).sort((a, b) => s.xs[a] - s.xs[b]); const ys = idx.map(i => s.ys[i]);
    const nonneg = ys.every(v => v >= 0), isInt = ys.every(Number.isInteger), m0 = mean(ys), s0 = sd(ys) || 1; let z = ys.map(v => (v - m0) / s0);
    // grow persistence: y_t = f(y_{t-1}) + k * (noise_t - f(y_{t-1})) is a recursion; use it with phi from target
    // k solved so that refit R^2 hits target (recursion form: y_t = phi*y_{t-1} + sqrt(1-phi^2)*e_t, phi = sqrt(target))
    let lo = 0, hi = 0.9999, best = z; const noise = z;
    const build = phi => { const o2 = [noise[0]]; for (let i = 1; i < n; i++) o2.push(phi * o2[i - 1] + Math.sqrt(1 - phi * phi) * noise[i]); return o2; };
    if (tgt > 0.001) { for (let b = 0; b < 30; b++) { const phi = (lo + hi) / 2, r = r2one(build(phi)); if (r < tgt) lo = phi; else hi = phi; } best = build((lo + hi) / 2); }
    const mz = mean(best), sz = sd(best) || 1; let y = best.map(v => m0 + s0 * (v - mz) / sz); if (nonneg) y = y.map(v => Math.max(0, v)); if (isInt) y = y.map(Math.round);
    const back = new Array(n); idx.forEach((orig, k) => back[orig] = y[k]); return { ...s, ys: back, type: 'noise->AR1' }; }
  return { draw, targets: tg }; }
module.exports = { makeGen9, realTargets, r2one };
