// Usage: node quad_prior_test.js
// Prior on how much the quadratic bends, tested with the tool's own fitting steps (manual pick and Auto).
// bend g = c2 * (x range)^2 / sd(y), usual value -0.20, spread 4.30 (learned from datasets/data.txt).
// Runs temporary copies of the tool files; the real files are not touched.
'use strict';
const fs = require('fs'), path = require('path'), os = require('os');
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
function build(prior) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'quad-'));
  for (const f of ['regression.js', 'model_candidates.js', 'data_parser.js', 'backtest_models.js']) fs.copyFileSync(path.join(__dirname, f), path.join(tmp, f));
  if (prior) {
    const m = path.join(tmp, 'model_candidates.js');
    const old = 'RegressionLib.runRegression(xs, ys, { degree: 2 }) },', c = fs.readFileSync(m, 'utf8');
    if (c.split(old).length !== 2) throw new Error('quadratic candidate line not found exactly once');
    fs.writeFileSync(m, c.replace(old, 'RegressionLib.withBendPrior(RegressionLib.runRegression(xs, ys, { degree: 2 }), xs, ys) },'));
  }
  return { tmp, R: require(path.join(tmp, 'regression.js')), M: require(path.join(tmp, 'model_candidates.js')), P: require(path.join(tmp, 'data_parser.js')) };
}
const V = [build(false), build(true)];
function prepare(group, x, y) {
  const o = x.map((_, i) => i).sort((a, b) => x[a] - x[b] || a - b), xs = o.map(i => x[i]), ys = o.map(i => y[i]), t = Math.floor(xs.length * 0.7);
  return xs.length - t >= 2 && t >= 8 ? { group, xs, ys, trX: xs.slice(0, t), trY: ys.slice(0, t), teX: xs.slice(t), teY: ys.slice(t) } : null;
}
const real = V[0].P.parseGroups(fs.readFileSync(path.join(__dirname, 'datasets/data.txt'), 'utf8')).groups.filter(g => g.columns[1]).map((g, i) => prepare('d' + i, g.columns[0], g.columns[1])).filter(Boolean);
const synth = JSON.parse(fs.readFileSync(path.join(__dirname, 'quad_prior_synth.json'))).map((s, i) => prepare('s' + i, s.xs, s.ys)).filter(Boolean);
const col = (file, names) => { const rows = fs.readFileSync(path.join('/mnt/c/Users/natha/Downloads', file), 'utf8').trim().split(/\r?\n/).map(l => l.split(',')); return names.map(n => ({ name: n, y: rows.slice(1).map(r => parseFloat(r[rows[0].indexOf(n)])).filter(v => Number.isFinite(v) && v !== 0) })); };
const econ = [...col('CPIAUCSL.csv', ['CPIAUCSL']), ...col('DGS10.csv', ['DGS10']), ...col('fredgraph.csv', ['FEDFUNDS', 'MPRIME', 'TB3MS']), ...col('sp500_gspc_history.csv', ['Close']), ...col('data.csv', ['Dividend', 'Earnings', 'PE10'])].flatMap(s => {
  const n = Math.floor(s.y.length / 30), step = Math.max(1, n / 40), out = [];
  for (let k = 0; k < n; k += step) out.push(prepare(s.name, Array.from({ length: 30 }, (_, i) => i + 1), s.y.slice(Math.floor(k) * 30, Math.floor(k) * 30 + 30)));
  return out.filter(Boolean);
});
const robust = (v, fit, d) => v.R.maybeRobustRefit(fit, d.trX, d.trY, 2);
const MODELS = {
  'manual quadratic': (i, d) => { const r = robust(V[0], V[0].R.runRegression(d.trX, d.trY, { degree: 2 }), d); if (i === 0 || r.fit.coeffs.length !== 3) return r.fit; return r.switched ? r.fit : V[1].R.withBendPrior(r.fit, d.trX, d.trY); },
  'Auto pick': (i, d) => V[i].M.selectByExtrapolation(d.xs, d.ys, {}).candidate.fit(d.trX, d.trY),
};
function lowTrim(rows) {
  const flags = rows.map(() => 0);
  for (let v = 0; v < 2; v++) { const c = rows.map(r => r[v]), m = median(c), mad = median(c.filter(x => x <= m).map(x => m - x)); if (mad > 0) c.forEach((x, i) => { if (x < m - 1.5 * 1.4826 * mad) flags[i]++; }); }
  const keep = rows.filter((_, i) => flags[i] < 1);
  return [0, 1].map(v => mean(keep.map(r => r[v])));
}
let seed = 7; const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
const sample = robust(V[0], V[0].R.runRegression(real[0].trX, real[0].trY, { degree: 2 }), real[0]);
console.log('maybeRobustRefit returns:', Object.keys(sample).join(', '));
for (const [set, list] of Object.entries({ 'data.txt (prior learned here)': real, 'new made-up': synth, 'economic (30 rows)': econ })) {
  for (const [name, make] of Object.entries(MODELS)) {
    const res = list.map(d => {
      const o = [0, 1].map(i => { try { const R = V[0].R, f = make(i, d), k = R.computeSkillSequential(d.trY, d.teX, d.teY, f.predict), full = R.computeR2FullVarianceSequential(d.ys, d.trY[d.trY.length - 1], d.teX, d.teY, f.predict); return k && Number.isFinite(full) && Number.isFinite(k.skill) ? { full: Math.max(full, -5), skill: k.skill } : null; } catch (e) { return null; } });
      return o.every(Boolean) ? { group: d.group, o } : null;
    }).filter(Boolean);
    const rows = res.map(r => r.o.map(o => o.full)), t = lowTrim(rows), groups = [...new Set(res.map(r => r.group))].map(g => rows.filter((_, i) => res[i].group === g)), boot = [];
    for (let b = 0; b < 2000; b++) { const s = lowTrim(groups.flatMap(() => groups[Math.floor(rand() * groups.length)])); boot.push(s[1] - s[0]); }
    boot.sort((a, b) => a - b);
    console.log(`\n${set} | ${name} | ${res.length} datasets`);
    console.log(`  score ${t[0].toFixed(4)} -> ${t[1].toFixed(4)}  change ${(t[1] - t[0]).toFixed(4)}  95% range [${boot[50].toFixed(4)}, ${boot[1949].toFixed(4)}]   median skill ${median(res.map(r => r.o[0].skill)).toFixed(4)} -> ${median(res.map(r => r.o[1].skill)).toFixed(4)}   better ${res.filter(r => r.o[1].full > r.o[0].full + .001).length}, worse ${res.filter(r => r.o[1].full < r.o[0].full - .001).length}`);
  }
}
const { execFileSync } = require('child_process');
const report = path.join(V[1].tmp, 'bt.txt');
execFileSync('node', ['backtest_models.js', path.join(__dirname, 'datasets/data.txt'), report], { cwd: V[1].tmp, stdio: 'ignore' });
console.log('\nFull backtest with the prior in Auto:');
console.log(fs.readFileSync(report, 'utf8').split('\n').filter(l => /full-variance denominator\):|^MEDIAN|^TRIMMED|beat BOTH|^  current /.test(l.trim()) || /^  current /.test(l)).join('\n'));
for (const v of V) fs.rmSync(v.tmp, { recursive: true, force: true });
