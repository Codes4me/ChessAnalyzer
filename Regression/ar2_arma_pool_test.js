// Usage: node ar2_arma_pool_test.js
// Should AR(2) and/or ARMA(1,1) join Auto's pool, now that they forecast one step at a time?
// Adds them in temporary copies of the tool; the real files are not touched.
'use strict';
const fs = require('fs'), path = require('path'), os = require('os');
const { execFileSync } = require('child_process');
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const AR2 = "  { name: 'AR(2)', params: 3, minFit: 5, fit: (xs, ys) => RegressionLib.fitAR2(xs, ys) },\n";
const ARMA = "  { name: 'ARMA(1,1)', params: 3, minFit: 6, fit: (xs, ys) => RegressionLib.fitARMA11(xs, ys) },\n";
const NAMES = ['current', '+ AR(2)', '+ ARMA', '+ both'];
const V = ['', AR2, ARMA, AR2 + ARMA].map(add => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'pool-'));
  for (const f of ['regression.js', 'model_candidates.js', 'data_parser.js', 'backtest_models.js']) fs.copyFileSync(path.join(__dirname, f), path.join(tmp, f));
  const m = path.join(tmp, 'model_candidates.js'), c = fs.readFileSync(m, 'utf8'), at = c.indexOf("  { name: 'ARIMA',");
  if (at < 0) throw new Error('ARIMA candidate line not found');
  fs.writeFileSync(m, c.slice(0, at) + add + c.slice(at));
  return { tmp, R: require(path.join(tmp, 'regression.js')), M: require(path.join(tmp, 'model_candidates.js')), P: require(path.join(tmp, 'data_parser.js')) };
});
function prepare(group, x, y) {
  const o = x.map((_, i) => i).sort((a, b) => x[a] - x[b] || a - b), xs = o.map(i => x[i]), ys = o.map(i => y[i]), t = Math.floor(xs.length * 0.7);
  return xs.length - t >= 2 && t >= 8 ? { group, xs, ys, trX: xs.slice(0, t), trY: ys.slice(0, t), teX: xs.slice(t), teY: ys.slice(t) } : null;
}
const real = V[0].P.parseGroups(fs.readFileSync(path.join(__dirname, 'datasets/data.txt'), 'utf8')).groups.filter(g => g.columns[1]).map((g, i) => prepare('d' + i, g.columns[0], g.columns[1])).filter(Boolean);
const synth = JSON.parse(fs.readFileSync(path.join(__dirname, 'quad_prior_synth.json'))).map((s, i) => prepare('s' + i, s.xs, s.ys)).filter(Boolean);
const col = (file, names) => { const rows = fs.readFileSync(path.join('/mnt/c/Users/natha/Downloads', file), 'utf8').trim().split(/\r?\n/).map(l => l.split(',')); return names.map(n => ({ name: n, y: rows.slice(1).map(r => parseFloat(r[rows[0].indexOf(n)])).filter(v => Number.isFinite(v) && v !== 0) })); };
const series = [...col('CPIAUCSL.csv', ['CPIAUCSL']), ...col('DGS10.csv', ['DGS10']), ...col('fredgraph.csv', ['FEDFUNDS', 'MPRIME', 'TB3MS']), ...col('sp500_gspc_history.csv', ['Close']), ...col('data.csv', ['Dividend', 'Earnings', 'PE10'])];
const econ = len => series.flatMap(s => {
  const n = Math.floor(s.y.length / len), step = Math.max(1, n / 40), out = [];
  for (let k = 0; k < n; k += step) out.push(prepare(s.name, Array.from({ length: len }, (_, i) => i + 1), s.y.slice(Math.floor(k) * len, Math.floor(k) * len + len)));
  return out.filter(Boolean);
});
function lowTrim(rows) {
  const n = rows[0].length, flags = rows.map(() => 0);
  for (let v = 0; v < n; v++) { const c = rows.map(r => r[v]), m = median(c), mad = median(c.filter(x => x <= m).map(x => m - x)); if (mad > 0) c.forEach((x, i) => { if (x < m - 1.5 * 1.4826 * mad) flags[i]++; }); }
  const keep = rows.filter((_, i) => flags[i] < n / 2);
  return Array.from({ length: n }, (_, v) => mean(keep.map(r => r[v])));
}
let seed = 7; const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
for (const [set, list] of Object.entries({ 'data.txt': real, 'made-up series': synth, 'economic, 30 rows': econ(30), 'economic, 100 rows': econ(100) })) {
  const res = list.map(d => {
    const o = V.map(v => {
      try {
        const c = v.M.selectByExtrapolation(d.xs, d.ys, {}).candidate, f = c.fit(d.trX, d.trY), R = v.R;
        const k = R.computeSkillSequential(d.trY, d.teX, d.teY, f.predict), full = R.computeR2FullVarianceSequential(d.ys, d.trY[d.trY.length - 1], d.teX, d.teY, f.predict);
        return k && Number.isFinite(full) && Number.isFinite(k.skill) ? { name: c.name, full: Math.max(full, -5), skill: k.skill } : null;
      } catch (e) { return null; }
    });
    return o.every(Boolean) ? { group: d.group, o } : null;
  }).filter(Boolean);
  const rows = res.map(r => r.o.map(o => o.full)), t = lowTrim(rows), groups = [...new Set(res.map(r => r.group))].map(g => rows.filter((_, i) => res[i].group === g)), boot = NAMES.map(() => []);
  for (let b = 0; b < 1000; b++) { const s = lowTrim(groups.flatMap(() => groups[Math.floor(rand() * groups.length)])); s.forEach((x, i) => boot[i].push(x - s[0])); }
  console.log(`\n=== ${set} (${res.length} datasets) ===`);
  NAMES.forEach((n, v) => {
    boot[v].sort((a, b) => a - b);
    console.log('  ' + n.padEnd(9) + ` score ${t[v].toFixed(4)}  change ${(t[v] - t[0]).toFixed(4)} [${boot[v][25].toFixed(4)}, ${boot[v][974].toFixed(4)}]  med skill ${median(res.map(r => r.o[v].skill)).toFixed(4)}  better ${res.filter(r => r.o[v].full > r.o[0].full + .001).length} worse ${res.filter(r => r.o[v].full < r.o[0].full - .001).length}  picked ${res.filter(r => /^AR\(2\)|^ARMA/.test(r.o[v].name)).length}`);
  });
}
console.log('\n=== Full backtest on data.txt ===');
V.forEach((v, i) => {
  const out = path.join(v.tmp, 'bt.txt');
  execFileSync('node', ['backtest_models.js', path.join(__dirname, 'datasets/data.txt'), out], { cwd: v.tmp, stdio: 'ignore' });
  const t = fs.readFileSync(out, 'utf8'), g = re => (t.match(re) || [])[1];
  console.log('  ' + NAMES[i].padEnd(9) + ` main score ${g(/\n  current\s+(-?[\d.]+)/)}  median skill ${g(/MEDIAN SKILL \(vs[^:]*: (-?[\d.]+)/)}  size-adjusted ${g(/ADJUSTED FOR TEST SIZE[^:]*: (-?[\d.]+)/)}  median full-var ${g(/MEDIAN TEST R² \(full-variance denominator\): (-?[\d.]+)/)}  AR(2)/ARMA picks ${(t.match(/model: (AR\(2\)|ARMA)/g) || []).length}`);
});
for (const v of V) fs.rmSync(v.tmp, { recursive: true, force: true });
