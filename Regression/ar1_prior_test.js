// Usage: node ar1_prior_test.js
// AR(1) prior (centre 0.81, spread 0.24, learned from data.txt) applied in fitAR1 ONLY, checked on data it did not come from.
// The prior is now in regression.js. The comparison runs temporary copies; the real file is not touched.
'use strict';
const fs = require('fs'), path = require('path'), os = require('os');
const DOWNLOADS = process.argv[2] || '/mnt/c/Users/natha/Downloads';
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

function build(prior) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ar1-'));
  let src = fs.readFileSync(path.join(__dirname, 'regression.js'), 'utf8').replace(/\r\n/g, '\n');
  if (!prior) { // put the old rule (pull toward 0) back, to compare against
    const now = 'const phi = (phiOls / noise + AR1_PRIOR.mean / priorVar) / (1 / noise + 1 / priorVar);';
    if (src.split(now).length !== 2) throw new Error('fitAR1 line not found exactly once');
    src = src.replace(now, 'const phi = phiOls * pairs / (pairs + 1.5);');
  }
  fs.writeFileSync(path.join(tmp, 'regression.js'), src);
  for (const f of ['model_candidates.js', 'data_parser.js']) fs.copyFileSync(path.join(__dirname, f), path.join(tmp, f));
  return { tmp, R: require(path.join(tmp, 'regression.js')), M: require(path.join(tmp, 'model_candidates.js')), P: require(path.join(tmp, 'data_parser.js')) };
}
const V = [build(false), build(true)];

function prepare(group, x, y) {
  const o = x.map((_, i) => i).sort((a, b) => x[a] - x[b] || a - b), xs = o.map(i => x[i]), ys = o.map(i => y[i]), t = Math.floor(xs.length * 0.7);
  return xs.length - t >= 2 && t >= 8 ? { group, xs, ys, trX: xs.slice(0, t), trY: ys.slice(0, t), teX: xs.slice(t), teY: ys.slice(t) } : null;
}
const corpus = V[0].P.parseGroups(fs.readFileSync(path.join(__dirname, 'datasets/data.txt'), 'utf8')).groups.filter(g => g.columns[1]).map((g, i) => prepare('d' + i, g.columns[0], g.columns[1])).filter(Boolean);
const synth = require('./synthetic_generator').makeSyntheticSeries(600, { start: 5000 }).map((s, i) => prepare('s' + i, s.xs, s.ys)).filter(Boolean);

// economic series, cut into back-to-back pieces (no overlap); zeros and blanks are "missing" in these files
function columns(file, names) {
  const rows = fs.readFileSync(path.join(DOWNLOADS, file), 'utf8').trim().split(/\r?\n/).map(l => l.split(','));
  return names.map(n => { const j = rows[0].indexOf(n); if (j < 0) throw new Error(file + ' has no column ' + n); return { name: n, y: rows.slice(1).map(r => parseFloat(r[j])).filter(v => Number.isFinite(v) && v !== 0) }; });
}
const series = [...columns('CPIAUCSL.csv', ['CPIAUCSL']), ...columns('DGS10.csv', ['DGS10']), ...columns('fredgraph.csv', ['FEDFUNDS', 'MPRIME', 'TB3MS']), ...columns('sp500_gspc_history.csv', ['Close']), ...columns('data.csv', ['Dividend', 'Earnings', 'PE10'])];
const econ = len => series.flatMap(s => {
  const n = Math.floor(s.y.length / len), step = Math.max(1, n / 40), out = [];
  for (let k = 0; k < n; k += step) { const a = Math.floor(k) * len; out.push(prepare(s.name, Array.from({ length: len }, (_, i) => i), s.y.slice(a, a + len))); }
  return out.filter(Boolean);
});

function lowTrim(rows) {
  const flags = rows.map(() => 0);
  for (let v = 0; v < 2; v++) { const c = rows.map(r => r[v]), m = median(c), mad = median(c.filter(x => x <= m).map(x => m - x)); if (mad > 0) c.forEach((x, i) => { if (x < m - 1.5 * 1.4826 * mad) flags[i]++; }); }
  const keep = rows.filter((_, i) => flags[i] < 1);
  return { kept: keep.length, scores: [0, 1].map(v => mean(keep.map(r => r[v]))) };
}
let seed = 7; const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
const MODELS = { 'AR(1)': (v, d) => v.R.fitAR1(d.trX, d.trY), 'Auto pick': (v, d) => v.M.selectByExtrapolation(d.xs, d.ys, {}).candidate.fit(d.trX, d.trY) };
const SETS = { 'your data.txt (prior came from here)': corpus, 'fresh made-up series': synth, 'economic series, 30 rows each': econ(30), 'economic series, 100 rows each': econ(100) };
for (const [set, list] of Object.entries(SETS)) {
  for (const [name, make] of Object.entries(MODELS)) {
    const res = list.map(d => {
      const out = V.map(v => {
        try {
          const f = make(v, d), k = v.R.computeSkillSequential(d.trY, d.teX, d.teY, f.predict), full = v.R.computeR2FullVarianceSequential(d.ys, d.trY[d.trY.length - 1], d.teX, d.teY, f.predict);
          return k && Number.isFinite(k.skill) && Number.isFinite(full) ? { skill: k.skill, full } : null;
        } catch (e) { return null; }
      });
      return out.every(Boolean) ? { group: d.group, o: out } : null;
    }).filter(Boolean);
    const rows = res.map(r => r.o.map(o => o.full)), t = lowTrim(rows);
    // resample whole series (not single pieces) so pieces of one series are not counted as independent
    const groups = [...new Set(res.map(r => r.group))].map(g => rows.filter((_, i) => res[i].group === g)), boot = [];
    for (let b = 0; b < 2000; b++) { const s = lowTrim(groups.flatMap(() => groups[Math.floor(rand() * groups.length)])).scores; boot.push(s[1] - s[0]); }
    boot.sort((a, b) => a - b);
    console.log(`\n${set} | ${name} | ${res.length} datasets, ${t.kept} kept`);
    console.log(`  trimmed score ${t.scores[0].toFixed(4)} -> ${t.scores[1].toFixed(4)}  change ${(t.scores[1] - t.scores[0]).toFixed(4)}  95% range [${boot[50].toFixed(4)}, ${boot[1949].toFixed(4)}]`);
    console.log(`  median skill ${median(res.map(r => r.o[0].skill)).toFixed(4)} -> ${median(res.map(r => r.o[1].skill)).toFixed(4)}  better ${res.filter(r => r.o[1].full > r.o[0].full + 0.001).length}, worse ${res.filter(r => r.o[1].full < r.o[0].full - 0.001).length}`);
  }
}
for (const v of V) fs.rmSync(v.tmp, { recursive: true, force: true });
