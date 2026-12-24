// Usage: node tie_tolerance_noise_test.js <real|synth> <shard> <shards> <out.jsonl>   then   node tie_tolerance_noise_test.js report <files...>
// Does a bigger tie-break tolerance help when the data is noisy?
// "Ceiling" = best R2 any model could be expected to reach = 1 - noise variance / y variance, from the first 70% only.
// Noise: scatter among repeated x, else around the line between neighbouring points. (Signal/noise = sqrt(c/(1-c)).)
// Same selection, refit on 70% and test on the last 30% (full-variance, one step at a time) as backtest_models.js.
'use strict';
const fs = require('fs');
const R = require('./regression');
const { parseGroups } = require('./data_parser');
const { selectByExtrapolation } = require('./model_candidates');
const { mean, median, rng, lowTrim } = require('./value_and_resid_outlier_test');

const RULES = [
  ['current: cap 0.48', (t, c, L) => Math.min(3 / L, 0.48)],
  ['cap 1 always', (t, c, L) => Math.min(3 / L, 1)],
  ['no cap, always', (t, c, L) => 3 / L],
  ...[0.5, 0.8].flatMap(T => [1, Infinity].map(cap => [`cap ${cap === 1 ? 1 : 'off'} if ceiling < ${T}`, (t, c, L) => Math.min(3 / L, c < T ? cap : 0.48)])),
  ...[0.5, 1, 2].map(k => [`cap 0.48 + ${k} x (1 - ceiling)`, (t, c, L) => Math.min(3 / L, 0.48 + k * (1 - c))]),
  ...[0.1, 0.25, 0.5].map(k => [`whole tolerance + ${k} x (1 - ceiling)`, (t, c, L) => Math.min(3 / L, 0.48) + k * (1 - c)]),
];

function noise(x, y) {
  const g = new Map(); x.forEach((v, i) => g.set(v, [...(g.get(v) || []), y[i]]));
  let ss = 0, df = 0; for (const v of g.values()) if (v.length > 1) { const m = mean(v); v.forEach(q => ss += (q - m) ** 2); df += v.length - 1; }
  if (df >= 5) return ss / df;
  const e = [];
  for (let b = 1; b < x.length - 1; b++) {
    const a = b - 1, c = b + 1, w = x[c] === x[a] ? 0.5 : (x[c] - x[b]) / (x[c] - x[a]);
    e.push(Math.abs(y[b] - w * y[a] - (1 - w) * y[c]) / Math.sqrt(1 + w * w + (1 - w) ** 2));
  }
  return (1.4826 * median(e)) ** 2;
}

function evaluate(xs, ys) {
  const order = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b] || a - b);
  xs = order.map(i => xs[i]); ys = order.map(i => ys[i]);
  const n = xs.length, t = Math.floor(n * 0.7);
  if (n - t < 2 || t < 4) return null;
  const trX = xs.slice(0, t), trY = ys.slice(0, t), teX = xs.slice(t), teY = ys.slice(t);
  let L = Math.floor(n * 0.7) - Math.floor(n * 0.5);
  if (Math.floor(n * 0.5) < 2 || L < 2) L = n - Math.floor(n * 0.7);
  const m = mean(trY), v = mean(trY.map(y => (y - m) ** 2));
  if (!(v > 0)) return null;
  const c = Math.max(0, Math.min(1, 1 - noise(trX, trY) / v));
  const cache = new Map(), out = [];
  for (const [, rule] of RULES) {
    const tol = rule(t, c, L);
    if (!cache.has(tol)) {
      let res = null;
      try {
        const s = selectByExtrapolation(xs, ys, { tolerance: tol });
        const fit = s.candidate.fit(trX, trY);
        const r2 = R.computeR2FullVarianceSequential(ys, trY[t - 1], teX, teY, fit.predict);
        if (Number.isFinite(r2)) res = { r2, model: s.name };
      } catch (e) { /* cannot select or refit */ }
      cache.set(tol, res);
    }
    out.push(cache.get(tol));
  }
  if (!out[0]) return null;
  return { n, checkLen: L, ceiling: c, out: out.map(o => o || out[0]) };
}

const [mode, ...args] = process.argv.slice(2);
if (mode !== 'report') {
  const shard = +args[0], shards = +args[1], file = args[2];
  const list = mode === 'real'
    ? parseGroups(fs.readFileSync('datasets/data.txt', 'utf8')).groups.filter(g => g.columns[1]).map(g => ({ title: g.title, xs: g.columns[0], ys: g.columns[1] })).filter((_, i) => i % shards === shard)
    : require('./synthetic_generator').makeSyntheticSeries(Math.ceil(1200 / shards), { start: shard * 5000 });
  for (const d of list) {
    const r = evaluate(d.xs, d.ys);
    if (r) fs.appendFileSync(file, JSON.stringify({ kind: mode, title: d.title, ...r }) + '\n');
  }
} else {
  const all = args.flatMap(f => fs.existsSync(f) ? fs.readFileSync(f, 'utf8').trim().split('\n').map(JSON.parse) : []);
  for (const kind of ['real', 'synth']) {
    const recs = all.filter(r => r.kind === kind);
    for (const [label, sub] of [['all', recs], ['noisy only (ceiling < 0.5)', recs.filter(r => r.ceiling < 0.5)], ['small only (10 or fewer check rows)', recs.filter(r => r.checkLen <= 10)]]) {
      if (sub.length < 5) { console.log(`\n${kind} ${label}: only ${sub.length} datasets`); continue; }
      const rows = sub.map(r => r.out.map(o => o.r2)), t = lowTrim(rows), rand = rng(7), boot = RULES.map(() => []);
      for (let b = 0; b < 2000; b++) { const s = lowTrim(rows.map(() => rows[Math.floor(rand() * rows.length)])).scores; s.forEach((x, v) => boot[v].push(x - s[0])); }
      console.log(`\n=== ${kind}, ${label}: ${sub.length} datasets, ${t.kept} kept, current score ${t.scores[0].toFixed(4)} ===`);
      console.log('rule'.padEnd(40) + 'vs current  95% range            picks changed better worse');
      RULES.forEach(([name], v) => {
        boot[v].sort((a, b) => a - b);
        const ch = sub.filter(r => r.out[v].model !== r.out[0].model);
        console.log(name.padEnd(40) + (t.scores[v] - t.scores[0]).toFixed(4).padStart(9) + '   [' + boot[v][50].toFixed(4) + ', ' + boot[v][1949].toFixed(4) + ']' + String(ch.length).padStart(10)
          + String(ch.filter(r => r.out[v].r2 > r.out[0].r2 + 0.001).length).padStart(8) + String(ch.filter(r => r.out[v].r2 < r.out[0].r2 - 0.001).length).padStart(6));
      });
    }
  }
}
