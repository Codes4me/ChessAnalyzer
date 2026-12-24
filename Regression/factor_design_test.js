// Usage: node factor_design_test.js [experiments]
// Basic checks, then made-up experiments with a known answer: are the right factors found,
// and do the planned runs beat random runs of the same count?
'use strict';
const assert = require('assert');
const F = require('./factor_design');

const factors = () => [
  { name: 'A', type: 'number', low: 10, high: 20, low0: 10, high0: 20 },
  { name: 'B', type: 'integer', low: 1, high: 9, low0: 1, high0: 9 },
  { name: 'C', type: 'categorical', levels: ['Option A', 'Option B', 'Option C'] },
  { name: 'D', type: 'binary', levels: ['Off', 'On'] },
  { name: 'E', type: 'number', low: 0, high: 1, low0: 0, high0: 1 },
];

// basics
const c3 = F.contrasts(3);
for (let j = 0; j < 2; j++) assert(Math.abs(c3.reduce((s, r) => s + r[j], 0)) < 1e-12, 'columns balanced');
c3.forEach(r => assert(Math.abs(r[0] ** 2 + r[1] ** 2 - 1) < 1e-12, 'options equally far out'));
assert.deepStrictEqual(F.choices(factors()[1]), [1, 5, 9]);
const first = F.plan(factors(), 16, { seed: 3 });
assert.strictEqual(first.length, 16);
assert(first.filter(p => p.why === 'repeat').length >= 2);
for (const p of first) p.row.forEach((v, i) => assert(F.choices(factors()[i]).includes(v)));
assert.throws(() => F.checkFactors([{ name: 'x', type: 'number', low: 2, high: 1 }]));
assert.throws(() => F.checkFactors([{ name: 'x', type: 'integer', low: 0, high: 3 }]));
assert.throws(() => F.analyze(factors(), first.slice(0, 4).map(p => p.row), [1, 1, 1, 1]));

// made-up experiments: 2 factors matter, sometimes their pair does too
const EXPERIMENTS = +(process.argv[2] || 30), SIZE = +(process.argv[3] || 2);
const rand = F.makeRng(99), normal = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
const tally = { planned: { found: 0, real: 0, false: 0, idle: 0, err: 0 }, random: { found: 0, real: 0, false: 0, idle: 0, err: 0 } };
const t0 = Date.now();
for (let e = 0; e < EXPERIMENTS; e++) {
  const f = factors(), ids = [0, 1, 2, 3, 4].sort(() => rand() - 0.5), active = ids.slice(0, 2), pair = rand() < 0.5;
  const effect = f.map((x, i) => active.includes(i) ? (x.levels ? x.levels.map(() => 0) : 0) : null);
  active.forEach(i => { if (f[i].levels) { const l = f[i].levels.map((_, k) => k === 0 ? 1 : -1 / (f[i].levels.length - 1)); effect[i] = l.map(v => SIZE * v); } else effect[i] = (rand() < 0.5 ? -SIZE : SIZE); });
  const part = (i, row) => f[i].levels ? effect[i][f[i].levels.indexOf(row[i])] : effect[i] * F.code(f[i], row[i]);
  const truth = row => 50 + active.reduce((s, i) => s + part(i, row), 0) + (pair ? part(active[0], row) * part(active[1], row) / 2 : 0);
  const all = F.choices(f[0]).flatMap(a => F.choices(f[1]).flatMap(b => f[2].levels.flatMap(c => f[3].levels.flatMap(d => F.choices(f[4]).map(x => [a, b, c, d, x])))));
  for (const kind of ['planned', 'random']) {
    let rows = [], y = [];
    for (const [round, count] of [14, 8].entries()) {
      const next = kind === 'planned'
        ? F.plan(f, count, { done: round ? { rows, y } : null, seed: e * 7 + round + 1 }).map(p => p.row)
        : Array.from({ length: count }, () => all[Math.floor(rand() * all.length)]);
      for (const r of next) { rows.push(r); y.push(truth(r) + normal()); }
    }
    const model = F.analyze(f, rows, y, { seed: e + 1 }), s = F.summarize(f, model, rows), t = tally[kind];
    s.factors.forEach((x, i) => { if (active.includes(i)) { t.real++; if (x.chance >= 0.5) t.found++; } else { t.idle++; if (x.chance >= 0.5) t.false++; } });
    t.err += Math.sqrt(all.reduce((a, r) => a + (F.predict(model, r).value - truth(r)) ** 2, 0) / all.length) / EXPERIMENTS;
  }
}
console.log(`${EXPERIMENTS} made-up experiments, 5 factors (2 matter), 14 + 8 runs, noise = 1, effects = ${SIZE}`);
for (const [k, t] of Object.entries(tally)) console.log(`${k.padEnd(8)} real factors found ${(100 * t.found / t.real).toFixed(0)}%   idle factors flagged ${(100 * t.false / t.idle).toFixed(0)}%   prediction error ${t.err.toFixed(2)}`);
console.log(`seconds: ${((Date.now() - t0) / 1000).toFixed(0)}`);
