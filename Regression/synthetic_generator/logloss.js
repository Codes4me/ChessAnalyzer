'use strict';
// Synthetic 0-1 data for testing log-loss fits: a number X and a yes/no Y.
//   makeLogLossSeries(count, { start, drawShare }) -> [{ xs, ys, trueP }]
// trueP is the chance of a 1 used to draw each row, so a fit can be scored against the truth.
// The settings in logloss_params.json were tuned by logloss_check.js on public datasets (half of them;
// the other half checks the match). drawShare turns that share of rows into 0.5 (chess-style draws); it
// was NOT matched to any real data and is 0 by default.
const { rng, mean, sig, standardize } = require('./logloss_lib');
let saved = null; try { saved = require('./logloss_params.json'); } catch (e) { /* not tuned yet */ }

function one(seed, t, drawShare = 0) {
  const u = rng(seed * 7919 + 13); for (let i = 0; i < 5; i++) u();
  const n = Math.max(15, Math.min(500, Math.round(Math.exp(t.logN + t.logNsd * u.n()))));
  const rare = sig(t.rare + t.rareSd * u.n()) / 2, p = u() < 0.5 ? rare : 1 - rare;
  // X: a few integer levels, or a continuous shape that is normal, flat or skewed
  const kind = u(), sk = Math.exp(t.skew + 0.6 * u.n());
  let x;
  if (kind < sig(t.levelsShare)) { const L = Math.max(4, Math.round(Math.exp(t.levels + 0.7 * u.n()))), lean = Math.exp(1.2 * u.n()); x = Array.from({ length: n }, () => Math.floor(L * u() ** lean)); }
  else { const skewed = u() < sig(t.skewShare), flat = u() < sig(t.flatShare); x = Array.from({ length: n }, () => skewed ? Math.exp(sk * u.n()) : flat ? u() : u.n()); if (u() < sig(t.roundShare)) { const step = (Math.max(...x) - Math.min(...x)) / Math.exp(3 + u.n()) || 1; x = x.map(v => Math.round(v / step) * step); } }
  x.sort((a, b) => a - b);
  const z = standardize(x);
  // true curve on the log-odds scale: maybe nothing, else a slope, plus sometimes a bend
  const b = u() < sig(t.nullShare) ? 0 : (u() < 0.5 ? -1 : 1) * Math.exp(t.slope + t.slopeSd * u.n());
  const c = u() < sig(t.bendShare) ? Math.exp(t.bend + 0.6 * u.n()) * (u() < 0.5 ? -1 : 1) : 0;
  const eta = z.map(v => Math.max(-40, Math.min(40, b * v + c * (v * v - 1))));
  let lo = -60, hi = 60; for (let i = 0; i < 40; i++) { const m = (lo + hi) / 2; if (mean(eta.map(e => sig(m + e))) < p) lo = m; else hi = m; }
  const trueP = eta.map(e => sig((lo + hi) / 2 + e));
  let y; for (let tries = 0; tries < 50; tries++) { y = trueP.map(q => u() < q ? 1 : 0); const k = y.reduce((s, v) => s + v, 0); if (k >= 3 && n - k >= 3) break; y = null; }
  if (!y) return null;
  if (drawShare > 0) y = y.map(v => u() < drawShare ? 0.5 : v);
  return { xs: x, ys: y, trueP };
}
function makeLogLossSeries(count, { start = 1, drawShare = 0, params = saved } = {}) {
  if (!params) throw new Error('logloss_params.json is missing: run node logloss_check.js first.');
  const out = [];
  for (let s = start; out.length < count; s++) { const d = one(s, params, drawShare); if (d) out.push(d); }
  return out;
}
module.exports = { makeLogLossSeries };
