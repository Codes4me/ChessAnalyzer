// Usage: node r2_corrected_rank_test.js [splits]  (r2_summary_compare_test.js plus the size-corrected scores)
// Which way of scoring best tells versions of Auto selection apart?
// Scores per dataset (last 30%): raw R2, full-variance R2, skill (1 - MSE / MSE of guessing the training average).
// Ways to average over datasets: plain, median, low-side trim by majority flag (current main score),
// tail-quantile trim (each version on its own, or by majority flag).
// Test: split the datasets in two random halves. Does a version's gain over "current" on one half agree with the other half?
'use strict';
const fs = require('fs');
const path = require('path');
const Regression = require('./regression');
// load backtest_models.js without running its main()
const src = fs.readFileSync(path.join(__dirname, 'backtest_models.js'), 'utf8').replace(/\nmain\(\);\s*$/, '\nmodule.exports = { evaluateDataset, COMPARISON_VERSIONS, DataParser };');
const mod = { exports: {} };
new Function('require', 'module', src)(p => require(p.startsWith('.') ? path.join(__dirname, p) : p), mod);
const { evaluateDataset, COMPARISON_VERSIONS, DataParser } = mod.exports;

const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
let seed = 7; const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };

const groups = DataParser.parseGroups(fs.readFileSync('datasets/data.txt', 'utf8')).groups;
const runs = COMPARISON_VERSIONS.map(([, o]) => groups.map(g => evaluateDataset(g, o)));
const used = groups.map((_, i) => i).filter(i => !runs[0][i].skipped);
// skill needs the training average: same rows in x order as evaluateDataset uses
const skillOf = (g, r) => {
  const [x, y] = g.columns, order = x.map((_, i) => i).sort((a, b) => x[a] - x[b] || a - b), ys = order.map(i => y[i]);
  const t = Math.floor(ys.length * 0.7), test = ys.slice(t), all = mean(ys), tr = mean(ys.slice(0, t));
  const ssAll = ys.reduce((s, v) => s + (v - all) ** 2, 0), ssRes = (1 - r.testR2FullVariance) * ssAll, ssBase = test.reduce((s, v) => s + (v - tr) ** 2, 0);
  return ssBase > 0 ? 1 - ssRes / ssBase : NaN;
};
const table = {}; // score -> [dataset][version]
const good = used.filter(i => Number.isFinite(skillOf(groups[i], runs[0][i])));
for (const [name, get] of [['raw R2', (g, r) => r.testR2], ['full-variance R2', (g, r) => r.testR2FullVariance], ['skill score', skillOf]]) {
  table[name] = good.map(i => runs.map(run => get(groups[i], run[i].skipped ? runs[0][i] : run[i])));
}

const testRows = g => g.columns[0].length - Math.floor(g.columns[0].length * 0.7);
const corrected = (base, a) => good.map((i, k) => { const x = a(testRows(groups[i])); return table[base][k].map(v => 1 - x * (1 - v)); });
table['skill, 1+2.55/t'] = corrected('skill score', t => 1 + 2.55 / t);
table['full-var, 1+23.27/sqrt t'] = corrected('full-variance R2', t => 1 + 23.27 / Math.sqrt(t));
table['full-var, 2.99+5.31/sqrt t'] = corrected('full-variance R2', t => 2.99 + 5.31 / Math.sqrt(t));
const lowMad = col => { const m = median(col), mad = median(col.filter(x => x <= m).map(x => m - x)); return col.map(x => mad > 0 && x < m - 1.5 * 1.4826 * mad); };
const tailq = col => { const m = median(col), b = Regression.errorDistributionOutlierBounds(col.map(x => x - m)); return b ? col.map(x => x - m < b.lower || x - m > b.upper) : lowMad(col); };
const tailqLow = col => { const m = median(col), b = Regression.errorDistributionOutlierBounds(col.map(x => x - m)); return b ? col.map(x => x - m < b.lower) : lowMad(col); };
const columns = rows => rows[0].map((_, v) => rows.map(r => r[v]));
const majority = flag => rows => { const flags = columns(rows).map(flag), keep = rows.map((_, i) => flags.filter(f => f[i]).length < flags.length / 2); const k = rows.filter((_, i) => keep[i]); return columns(k.length ? k : rows).map(mean); };
const own = flag => rows => columns(rows).map(col => { const f = flag(col), k = col.filter((_, i) => !f[i]); return mean(k.length ? k : col); });
const WAYS = [
  ['plain average', rows => columns(rows).map(mean)],
  ['median', rows => columns(rows).map(median)],
  ['low-side trim, majority flag', majority(lowMad)],
  ['tail-quantile trim, each version', own(tailq)],
  ['tail-quantile low side, majority', majority(tailqLow)],
];

const SPLITS = +(process.argv[2] || 300), N = good.length;
const corr = (a, b) => { const ma = mean(a), mb = mean(b); let ab = 0, aa = 0, bb = 0; a.forEach((v, i) => { ab += (v - ma) * (b[i] - mb); aa += (v - ma) ** 2; bb += (b[i] - mb) ** 2; }); return aa > 0 && bb > 0 ? ab / Math.sqrt(aa * bb) : 0; };
const ranks = a => a.map(v => a.filter(x => x < v).length + (a.filter(x => x === v).length - 1) / 2);
const halves = Array.from({ length: SPLITS }, () => { const o = [...Array(N).keys()]; for (let i = N - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [o[i], o[j]] = [o[j], o[i]]; } return [o.slice(0, N >> 1), o.slice(N >> 1)]; });

console.log(`${N} datasets, ${COMPARISON_VERSIONS.length} versions, ${SPLITS} random half splits.`);
console.log('agree = rank agreement between halves of each version\'s gain (1 = same, 0 = luck). same winner = the best version on one half beats "current" on the other half.\n');
console.log('score'.padEnd(18) + 'way to average'.padEnd(36) + 'current  kept   agree   winner beats current on other half / loses');
for (const [sname, rows] of Object.entries(table)) {
  for (const [wname, way] of WAYS) {
    let agree = 0, win = 0, lose = 0;
    for (const [a, b] of halves) {
      const x = way(a.map(i => rows[i])), y = way(b.map(i => rows[i]));
      const gx = x.map(v => v - x[0]), gy = y.map(v => v - y[0]);
      agree += corr(ranks(gx), ranks(gy));
      for (const [p, q] of [[gx, gy], [gy, gx]]) { const best = p.indexOf(Math.max(...p)); if (best) { if (q[best] > 1e-9) win++; else if (q[best] < -1e-9) lose++; } }
    }
    const flagged = wname.includes('majority') ? columns(rows).map(wname.includes('tail') ? tailqLow : lowMad) : wname.includes('each') ? [tailq(columns(rows)[0])] : null;
    const kept = flagged ? rows.filter((_, i) => flagged.filter(f => f[i]).length < flagged.length / 2 + (flagged.length === 1 ? 0.25 : 0)).length : N;
    console.log(sname.padEnd(18) + wname.padEnd(36) + way(rows)[0].toFixed(3).padStart(7) + String(kept).padStart(6) + (agree / SPLITS).toFixed(3).padStart(8)
      + `   ${(100 * win / (2 * SPLITS)).toFixed(0)}% / ${(100 * lose / (2 * SPLITS)).toFixed(0)}%`);
  }
}

// Cross check: rank the versions on one half with one score, compare with another score's ranking on the other half.
const PICK = [['median', 1], ['low-side trim', 2]];
const items = Object.keys(table).flatMap(s => PICK.map(([label, w]) => ({ name: `${s}, ${label}`, rows: table[s], way: WAYS[w][1] })));
const gains = items.map(it => halves.map(pair => pair.map(h => { const x = it.way(h.map(i => it.rows[i])); return ranks(x.map(v => v - x[0])); })));
const M = items.map((_, a) => items.map((__, b) => mean(halves.map((_h, k) => (corr(gains[a][k][0], gains[b][k][1]) + corr(gains[a][k][1], gains[b][k][0])) / 2))));
console.log('\nCross check (row: score used to rank on one half; column: score that judges on the other half)');
console.log(''.padEnd(34) + items.map((_, i) => `(${i + 1})`.padStart(7)).join('') + '   average over the other scores');
items.forEach((it, a) => {
  const others = items.map((_, b) => b).filter(b => items[b].rows !== it.rows);
  console.log(`(${a + 1}) ${it.name}`.padEnd(34) + M[a].map(v => v.toFixed(2).padStart(7)).join('') + mean(others.map(b => M[a][b])).toFixed(3).padStart(12));
});
