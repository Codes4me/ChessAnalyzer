// Usage: node param_prior_test.js <ma|ar> [synthetic-series-count]
// Does a prior on the unitless time-series coefficients improve forecasts (last 30%)?
// Runs a temporary copy of regression.js with a hook where each coefficient is shrunk; the real file is not touched.
// "corpus prior" = centre and spread of that coefficient on the OTHER real datasets (the one being tested is left out).
'use strict';
const fs = require('fs'), path = require('path'), os = require('os');

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'prior-'));
let src = fs.readFileSync(path.join(__dirname, 'regression.js'), 'utf8').replace(/\r\n/g, '\n');
const hook = (old, neu, count) => { const parts = src.split(old); if (parts.length - 1 !== count) throw new Error(`hook "${old}" found ${parts.length - 1} times, expected ${count}`); src = parts.join(neu); };
hook('phis = fit.coeffs.map(v => v * shrink);', "phis = fit.coeffs.map((v, i) => globalThis.__coef('ar', 'ari' + i, v, pairs, shrink));", 2);
hook('phis = step2.coeffs.slice(0, p).map(v => v * shrink);', "phis = step2.coeffs.slice(0, p).map((v, i) => globalThis.__coef('ar', 'ari' + i, v, pairs, shrink));", 1);
hook('thetas = step2.coeffs.slice(p, p + q).map(v => limitMA(v * shrink));', "thetas = step2.coeffs.slice(p, p + q).map(v => limitMA(globalThis.__coef('ma', 'arimaMA', v, pairs, shrink)));", 1);
hook('phis = step2.coeffs.slice(0, arLags.length).map(v => v * shrink);', "phis = step2.coeffs.slice(0, arLags.length).map((v, i) => globalThis.__coef('ar', 'sar' + i, v, pairs, shrink));", 1);
hook('thetas = step2.coeffs.slice(arLags.length).map(v => limitMA(v * shrink));', "thetas = step2.coeffs.slice(arLags.length).map(v => limitMA(globalThis.__coef('ma', 'sarMA', v, pairs, shrink)));", 1);
hook('const phi = phiOls * pairs / (pairs + shrinkage);', "const phi = globalThis.__coef('ar', 'ar1', phiOls, pairs, pairs / (pairs + shrinkage));", 1);
hook('const phi1 = fit.coeffs[0] * shrink;', "const phi1 = globalThis.__coef('ar', 'ar2a', fit.coeffs[0], pairs, shrink);", 1);
hook('const phi2 = fit.coeffs[1] * shrink;', "const phi2 = globalThis.__coef('ar', 'ar2b', fit.coeffs[1], pairs, shrink);", 1);
hook('const phi = step2.coeffs[0] * shrink;', "const phi = globalThis.__coef('ar', 'armaAR', step2.coeffs[0], pairs, shrink);", 1);
hook('const theta = limitMA(step2.coeffs[1] * shrink);', "const theta = limitMA(globalThis.__coef('ma', 'armaMA', step2.coeffs[1], pairs, shrink));", 1);
fs.writeFileSync(path.join(tmp, 'regression.js'), src);
for (const f of ['model_candidates.js', 'data_parser.js']) fs.copyFileSync(path.join(__dirname, f), path.join(tmp, f));

const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const seOf = (v, pairs) => Math.max(1 - Math.min(v * v, 1), 0.1) / pairs; // variance of an AR/MA estimate

let target = 'ma', rule = 'current', priors = {}, seen = null;
globalThis.__coef = (kind, key, v, pairs, shrink) => {
  if (seen) (seen[key] = seen[key] || []).push([v, seOf(v, pairs)]);
  if (kind !== target || rule === 'current') return v * shrink;
  if (rule === 'no shrinking') return v;
  const p = rule === 'corpus prior' ? priors[key] : { mu: 0, var: Number(rule.split(' ').pop()) ** 2 };
  if (!p) return v * shrink;
  const s = seOf(v, pairs);
  return (v / s + p.mu / p.var) / (1 / s + 1 / p.var);
};
const R = require(path.join(tmp, 'regression.js'));
const { selectByExtrapolation } = require(path.join(tmp, 'model_candidates.js'));
const { parseGroups } = require(path.join(tmp, 'data_parser.js'));

function prepare(title, x, y) {
  const o = x.map((_, i) => i).sort((a, b) => x[a] - x[b] || a - b), xs = o.map(i => x[i]), ys = o.map(i => y[i]), t = Math.floor(xs.length * 0.7);
  return xs.length - t >= 2 && t >= 8 ? { title, xs, ys, trX: xs.slice(0, t), trY: ys.slice(0, t), teX: xs.slice(t), teY: ys.slice(t) } : null;
}
const real = parseGroups(fs.readFileSync(path.join(__dirname, 'datasets/data.txt'), 'utf8')).groups.filter(g => g.columns[1]).map(g => prepare(g.title, g.columns[0], g.columns[1])).filter(Boolean);
const nSynth = +(process.argv[3] || 600);
const synth = require('./synthetic_generator').makeSyntheticSeries(nSynth).map((s, i) => prepare('s' + i, s.xs, s.ys)).filter(Boolean);
target = process.argv[2] || 'ma';

const MODELS = {
  ARIMA: d => R.fitARIMAAuto(d.trX, d.trY), 'ARMA(1,1)': d => R.fitARMA11(d.trX, d.trY), ...(target === 'ar' ? { 'AR(1)': d => R.fitAR1(d.trX, d.trY), 'AR(2)': d => R.fitAR2(d.trX, d.trY) } : {}),
  'Auto pick': d => selectByExtrapolation(d.xs, d.ys, {}).candidate.fit(d.trX, d.trY),
};
// collect the raw estimates on every real dataset (training rows only)
const found = real.map(d => { seen = {}; for (const [n, f] of Object.entries(MODELS)) if (n !== 'Auto pick') { try { f(d); } catch (e) { /* too short */ } } if (target === 'ar') { try { R.fitARIMA(d.trX, d.trY, { p: 2, d: 1, q: 0 }); } catch (e) { /* too short */ } } const s = seen; seen = null; return s; });
function priorFrom(skip) {
  const pool = {};
  found.forEach((s, i) => { if (i !== skip) for (const [k, list] of Object.entries(s)) (pool[k] = pool[k] || []).push([median(list.map(a => a[0])), median(list.map(a => a[1]))]); });
  const out = {};
  for (const [k, list] of Object.entries(pool)) {
    if (list.length < 8) continue;
    const mu = median(list.map(a => a[0])), spread = 1.4826 * median(list.map(a => Math.abs(a[0] - mu)));
    out[k] = { mu, var: Math.max(spread ** 2 - median(list.map(a => a[1])), 0.01), n: list.length };
  }
  return out;
}
const all = priorFrom(-1);
console.log('Prior learned from the real datasets:', Object.entries(all).map(([k, p]) => `${k}: centre ${p.mu.toFixed(2)}, spread ${Math.sqrt(p.var).toFixed(2)} (${p.n})`).join('; '));

const RULES = ['current', 'no shrinking', 'corpus prior', 'centre 0, spread 0.25', 'centre 0, spread 0.5', 'centre 0, spread 1'];
function evaluate(d, make, i) {
  return RULES.map(r => {
    rule = r; priors = i === null ? all : priorFrom(i);
    try {
      const f = make(d), k = R.computeSkillSequential(d.trY, d.teX, d.teY, f.predict);
      const full = R.computeR2FullVarianceSequential(d.ys, d.trY[d.trY.length - 1], d.teX, d.teY, f.predict);
      return k && Number.isFinite(k.skill) && Number.isFinite(full) ? { skill: k.skill, full } : null;
    } catch (e) { return null; }
  });
}
function lowTrim(rows) {
  const flags = rows.map(() => 0), V = rows[0].length;
  for (let v = 0; v < V; v++) { const c = rows.map(r => r[v]), m = median(c), mad = median(c.filter(x => x <= m).map(x => m - x)); if (mad > 0) c.forEach((x, i) => { if (x < m - 1.5 * 1.4826 * mad) flags[i]++; }); }
  const keep = rows.filter((_, i) => flags[i] < V / 2);
  return { kept: keep.length, scores: Array.from({ length: V }, (_, v) => mean(keep.map(r => r[v]))) };
}
let seed = 7; const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
for (const [set, list] of [['real', real], ['made-up', synth]]) {
  for (const [name, make] of Object.entries(MODELS)) {
    const res = list.map((d, i) => evaluate(d, make, set === 'real' ? i : null)).filter(r => r.every(Boolean));
    const rows = res.map(r => r.map(o => o.full)), t = lowTrim(rows), boot = RULES.map(() => []);
    for (let b = 0; b < 1000; b++) { const s = lowTrim(rows.map(() => rows[Math.floor(rand() * rows.length)])).scores; s.forEach((v, i) => boot[i].push(v - s[0])); }
    console.log(`\n=== ${name}, ${set}: ${res.length} datasets, ${t.kept} kept ===`);
    console.log('rule'.padEnd(26) + 'trimmed full-var  vs current  95% range           median skill  changed better worse');
    RULES.forEach((r, v) => {
      boot[v].sort((a, b) => a - b);
      const better = res.filter(x => x[v].full > x[0].full + 0.001).length, worse = res.filter(x => x[v].full < x[0].full - 0.001).length;
      console.log(r.padEnd(26) + t.scores[v].toFixed(4).padStart(10) + (t.scores[v] - t.scores[0]).toFixed(4).padStart(17) + `   [${boot[v][25].toFixed(4)}, ${boot[v][974].toFixed(4)}]`
        + median(res.map(x => x[v].skill)).toFixed(4).padStart(10) + String(res.filter(x => Math.abs(x[v].full - x[0].full) > 1e-9).length).padStart(9) + String(better).padStart(7) + String(worse).padStart(6));
    });
  }
}
fs.rmSync(tmp, { recursive: true, force: true });
