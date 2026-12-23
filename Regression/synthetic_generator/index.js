// Synthetic x-y series generator (parametric; unlimited fresh draws).
//
//   const { makeSyntheticSeries } = require('./synthetic_generator');
//   const series = makeSyntheticSeries(300);            // [{ xs, ys, n, seed }, ...]
//   const more = makeSyntheticSeries(300, { start: 5000 });
//
// What it does: each series is autocorrelated (AR(1)-style) noise plus a straight or bent
// trend; the trend strength is solved so a one-step AR(1) forecast reaches a drawn test R^2.
// Sizes, x spacing, value scale and curve shapes are drawn from properties of the real
// corpus (corpus.txt). It borrows fitted shapes and statistics, not data points.
//
// Quality (Dec 2026, with phiAdjust + smoothShare 0.2): outcome misfit chi^2 19.2 over 13 targets (a typical resample
// of the real data gives 11.5; p about 0.16), real-vs-synthetic classifier AUC 0.74 forest / 0.65 logistic (0.5 =
// cannot tell apart). Known gap: Auto still trails AR(1) by 0.07 here against 0.02 on real data (was 0.145).
const Z = require('./lib2.js');
const { makeGen12u } = require('./generator.js');

const OPTS = { pLin: 0.25, pDonor: 1, phiDist: 'beta', tModel: 'gauss2', phiAdjust: true, smoothShare: 0.2 };
// Drop phiAdjust and smoothShare to get the earlier version (used for the c=13 and blend backtests).
let gen = null;

// minN/maxN: size limits (the evaluations used 12..400). Draw k always uses seed 77000+k,
// so the same call returns the same series.
function makeSyntheticSeries(count = 300, { start = 0, minN = 12, maxN = 400 } = {}) {
  const prevRandom = Math.random;
  Math.random = Z.rand;
  try {
    if (!gen) gen = makeGen12u(new Set(Z.groups.map((_, i) => i)), OPTS);
    const out = [];
    for (let k = start; out.length < count && k < start + count * 20 + 100; k++) {
      Z.setSeed(77000 + k);
      const s = gen.draw();
      if (s.n < minN || s.n > maxN || !s.ys.every(Number.isFinite)) continue;
      out.push({ xs: s.xs, ys: s.ys, n: s.n, seed: 77000 + k });
    }
    return out;
  } finally {
    Math.random = prevRandom;
  }
}

module.exports = { makeSyntheticSeries, OPTS };

if (require.main === module) {
  const n = +process.argv[2] || 5;
  console.log(JSON.stringify(makeSyntheticSeries(n)));
}
