const L = require('./noiselib.js'); const { rand, norm, med, mean } = L;
const gammaSample = k => { if (k < 1) return gammaSample(k + 1) * Math.pow(rand(), 1 / k); const d = k - 1 / 3, c = 1 / Math.sqrt(9 * d); for (;;) { let x, v; do { x = norm(); v = 1 + c * x; } while (v <= 0); v = v ** 3; const u = rand(); if (Math.log(u) < 0.5 * x * x + d - d * v + d * Math.log(v)) return d * v; } };
const gnSample = b => (rand() < 0.5 ? -1 : 1) * Math.pow(gammaSample(1 / b), 1 / b);
const mad = a => { const m = med(a); return med(a.map(v => Math.abs(v - m))); };
// params: { lbMean, lbSd, phiIcpt, phiSlope, phiSd, mode }  mode 'naive' = independent normal
function makeNoise(n, madTarget, P, ordered, fixed) {
  let beta = 2, phi = 0;
  if (fixed) { beta = fixed.beta ?? 2; phi = fixed.phi ?? 0; }
  else if (P.mode !== 'naive') { beta = Math.min(30, Math.max(0.3, Math.exp(P.lbMean + P.lbSd * norm()))); if (ordered) phi = Math.tanh(P.phiIcpt + P.phiSlope * Math.log(n) + P.phiSd * norm()); }
  const e = []; let prev = 0; for (let t = 0; t < n + 60; t++) { prev = phi * prev + gnSample(beta); if (t >= 60) e.push(prev); }
  const m = med(e), md = mad(e); if (!(md > 0)) return { e: e.map(() => 0), beta, phi };
  return { e: e.map(v => (v - m) * madTarget / md), beta, phi };
}
module.exports = { makeNoise, gnSample, mad };
