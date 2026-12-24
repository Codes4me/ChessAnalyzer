// Usage: node refit_vs_tailquantile_test.js
// The tool's robust refit (down-weights far points) against removing tail-quantile outliers and refitting.
// Each model that has a robust refit: fit on the first 70%, score on the last 30% (full-variance).
// Then again with 5% bad points planted in the training rows.
'use strict';
const R = require('./regression');
const { CANDIDATES } = require('./model_candidates');
const { mean, median, rng, load, score, lowTrim } = require('./value_and_resid_outlier_test');

const spread = a => { const m = median(a); return 1.4826 * median(a.map(x => Math.abs(x - m))); };
function line(x, y, degree) { // small least-squares fit for degree 1 and 2, in the shape maybeRobustRefit expects
  const A = Array.from({ length: degree + 1 }, (_, i) => Array.from({ length: degree + 2 }, (_, j) => x.reduce((s, v, k) => s + v ** i * (j <= degree ? v ** j : y[k]), 0)));
  for (let c = 0; c <= degree; c++) { let p = c; for (let r = c + 1; r <= degree; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r; [A[c], A[p]] = [A[p], A[c]]; if (!A[c][c]) throw new Error('singular');
    for (let r = 0; r <= degree; r++) if (r !== c) { const f = A[r][c] / A[c][c]; for (let j = c; j <= degree + 1; j++) A[r][j] -= f * A[c][j]; } }
  const coeffs = A.map((r, i) => r[degree + 1] / r[i]);
  return { coeffs, degree, predict: v => coeffs.reduce((s, c, i) => s + c * v ** i, 0) };
}
const quad = CANDIDATES.find(c => c.name === 'quadratic (degree 2)');
const MODELS = {
  'straight line': [(x, y) => line(x, y, 1), (f, x, y) => R.maybeRobustRefit(f, x, y, 1)],
  quadratic: [(x, y) => quad.fit(x, y), (f, x, y) => R.maybeRobustRefit(f, x, y, 2)],
  exponential: [(x, y) => R.fitExponential(x, y), (f, x, y) => R.maybeRobustRefitLogLinear(f, x, y, 'exponential')],
  power: [(x, y) => CANDIDATES.find(c => c.name === 'power').fit(x, y), (f, x, y) => R.maybeRobustRefitLogLinear(f, x, y, 'power')],
  logarithmic: [(x, y) => CANDIDATES.find(c => c.name === 'logarithmic').fit(x, y), (f, x, y) => R.maybeRobustRefitLogLinear(f, x, y, 'logarithmic')],
};
const RULES = ['plain fit', 'robust refit (now)', 'tail-quantile removal', 'removal, then robust refit'];

function run(d, [fit, refit], trY) {
  const base = fit(d.trX, trY);
  const soft = refit(base, d.trX, trY);
  const res = trY.map((y, i) => y - base.predict(d.trX[i])), m = mean(res);
  const b = R.errorDistributionOutlierBounds(res.map(e => e - m));
  const keep = res.map(e => !b || (e - m >= b.lower && e - m <= b.upper));
  let cut = base, both = soft.fit;
  const x = d.trX.filter((_, i) => keep[i]), y = trY.filter((_, i) => keep[i]);
  if (y.length < trY.length && y.length >= Math.max(4, 0.6 * trY.length)) {
    try { cut = fit(x, y); both = refit(cut, x, y).fit; } catch (e) { cut = base; both = soft.fit; }
  }
  const r2 = [base, soft.fit, cut, both].map(f => score(d, trY, f));
  if (!r2.every(Number.isFinite)) throw new Error('bad score');
  return { r2, changed: [false, soft.switched, cut !== base, cut !== base || soft.switched] };
}

function report(label, recs) {
  const rows = recs.map(r => r.r2), t = lowTrim(rows), rand = rng(7), boot = RULES.map(() => []);
  for (let k = 0; k < 2000; k++) { const s = lowTrim(rows.map(() => rows[Math.floor(rand() * rows.length)])).scores; s.forEach((v, i) => boot[i].push(v - s[1])); }
  console.log(`--- ${label}: ${recs.length} fits, ${t.kept} kept`);
  console.log('rule'.padEnd(30) + 'score    vs now   95% range            changed  better/worse than now');
  RULES.forEach((n, i) => { boot[i].sort((a, b) => a - b); console.log(n.padEnd(30) + t.scores[i].toFixed(4) + (t.scores[i] - t.scores[1]).toFixed(4).padStart(9) + `   [${boot[i][50].toFixed(4)}, ${boot[i][1949].toFixed(4)}]`
    + String(recs.filter(r => r.changed[i]).length).padStart(8) + `   ${recs.filter(r => r.r2[i] > r.r2[1] + 0.001).length}/${recs.filter(r => r.r2[i] < r.r2[1] - 0.001).length}`); });
}

const data = load('datasets/data.txt'), all = [], allPlanted = [];
for (const [name, model] of Object.entries(MODELS)) {
  const real = [], planted = [], rand = rng(1234);
  for (const d of data) {
    let r; try { r = run(d, model, d.trY); } catch (e) { continue; }
    real.push(r);
    const base = model[0](d.trX, d.trY), sd = spread(d.trY.map((y, i) => y - base.predict(d.trX[i])));
    for (let k = 0; k < 5 && sd > 0; k++) {
      const y = d.trY.slice(), bad = new Set(), want = Math.max(1, Math.round(y.length * 0.05));
      while (bad.size < want) bad.add(Math.floor(rand() * y.length));
      bad.forEach(i => { y[i] += (rand() < 0.5 ? -1 : 1) * (4 + 4 * rand()) * sd; });
      try { planted.push(run(d, model, y)); } catch (e) { /* cannot fit */ }
    }
  }
  console.log(`\n=== ${name} ===`); report('real data', real); report('planted bad points', planted);
  all.push(...real); allPlanted.push(...planted);
}
console.log('\n=== all five together ==='); report('real data', all); report('planted bad points', allPlanted);
