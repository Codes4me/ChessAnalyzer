// Usage: node scurve_prior_test.js
// Prior on the S-curve's steepness and middle, tested with the tool's own steps: both manual S-curves and Auto.
// Runs temporary copies of the tool files; the real files are not touched.
'use strict';
const fs = require('fs'), path = require('path'), os = require('os');
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const { parseGroups } = require('./data_parser');
function prepare(group, x, y) {
  const o = x.map((_, i) => i).sort((a, b) => x[a] - x[b] || a - b), xs = o.map(i => x[i]), ys = o.map(i => y[i]), t = Math.floor(xs.length * 0.7);
  return xs.length - t >= 2 && t >= 8 ? { group, xs, ys, trX: xs.slice(0, t), trY: ys.slice(0, t), teX: xs.slice(t), teY: ys.slice(t) } : null;
}
const real = parseGroups(fs.readFileSync(path.join(__dirname, 'datasets/data.txt'), 'utf8')).groups.filter(g => g.columns[1]).map((g, i) => prepare('d' + i, g.columns[0], g.columns[1])).filter(Boolean);
const synth = JSON.parse(fs.readFileSync(path.join(__dirname, 'quad_prior_synth.json'))).map((s, i) => prepare('s' + i, s.xs, s.ys)).filter(Boolean);
const col = (file, names) => { const rows = fs.readFileSync(path.join('/mnt/c/Users/natha/Downloads', file), 'utf8').trim().split(/\r?\n/).map(l => l.split(',')); return names.map(n => ({ name: n, y: rows.slice(1).map(r => parseFloat(r[rows[0].indexOf(n)])).filter(v => Number.isFinite(v) && v !== 0) })); };
const econ = [...col('CPIAUCSL.csv', ['CPIAUCSL']), ...col('DGS10.csv', ['DGS10']), ...col('fredgraph.csv', ['FEDFUNDS', 'MPRIME', 'TB3MS']), ...col('sp500_gspc_history.csv', ['Close']), ...col('data.csv', ['Dividend', 'Earnings', 'PE10'])].flatMap(s => {
  const n = Math.floor(s.y.length / 30), step = Math.max(1, n / 40), out = [];
  for (let k = 0; k < n; k += step) out.push(prepare(s.name, Array.from({ length: 30 }, (_, i) => i + 1), s.y.slice(Math.floor(k) * 30, Math.floor(k) * 30 + 30)));
  return out.filter(Boolean);
});

// Prior on the S-curve's shape: steepness |k| (per x range) and middle m (0 = first x, 1 = last x).
const grid = [];
for (let i = 0; i < 49; i++) for (let j = 0; j < 41; j++) grid.push([1 + 0.5 * i, -0.2 + 0.04 * j]);
function profile(offset, xs, ys) { // best least-squares fit at every (k, m) on the grid
  const n = xs.length, x0 = Math.min(...xs), w = Math.max(...xs) - x0, my = mean(ys), pts = [];
  if (!(w > 0) || n < 5) return null;
  const u = xs.map(x => (x - x0) / w), syy = ys.reduce((s, v) => s + (v - my) ** 2, 0);
  for (const [k, m] of grid) for (const sign of offset ? [1] : [1, -1]) {
    let ss = 0, sy = 0, sS = 0; const S = new Array(n);
    for (let i = 0; i < n; i++) { const v = 1 / (1 + Math.exp(-sign * k * (u[i] - m))); S[i] = v; sS += v; ss += v * v; sy += v * ys[i]; }
    let a, d;
    if (offset) { const ms = sS / n, sxx = ss - n * ms * ms; if (!(sxx > 1e-10)) continue; a = (sy - ms * my * n) / sxx; d = my - a * ms; }
    else { if (!(ss > 1e-10)) continue; a = sy / ss; d = 0; }
    let sse = 0; for (let i = 0; i < n; i++) sse += (ys[i] - a * S[i] - d) ** 2;
    pts.push({ g: [k, m], sse, predict: x => a / (1 + Math.exp(-sign * k * ((x - x0) / w - m))) + d });
  }
  if (!pts.length) return null;
  const best = pts.reduce((p, q) => q.sse < p.sse ? q : p);
  return { pts, best, s2: Math.max(best.sse / Math.max(1, n - (offset ? 4 : 3)), 1e-12 * syy / n) };
}
const priorFrom = list => [0, 1].map(j => { const v = list.map(g => g[j]), mu = median(v); return { mu, sd: Math.max(0.25, 1.4826 * median(v.map(a => Math.abs(a - mu)))) }; });
const pick = (p, prior) => p.pts.reduce((a, q) => { const c = q.sse / p.s2 + q.g.reduce((s, v, j) => s + ((v - prior[j].mu) / prior[j].sd) ** 2, 0); return c < a.c ? { c, q } : a; }, { c: Infinity }).q;
const found = [false, true].map(off => real.map(d => { const p = profile(off, d.trX, d.trY); return p ? p.best.g : null; }));
const priors = found.map(f => priorFrom(f.filter(Boolean)));
priors.forEach((p, i) => console.log(`${i ? 'with offset' : 'plain'} S-curve usual shape: steepness ${p[0].mu.toFixed(1)} (spread ${p[0].sd.toFixed(1)}), middle ${p[1].mu.toFixed(2)} (spread ${p[1].sd.toFixed(2)})`));
// apply to a finished fit; mode 'grid' = same search with no prior (to separate the two effects)
function reshape(mode, offset, fit, xs, ys, prior) {
  const p = profile(offset, xs, ys); if (!p) return fit;
  return { ...fit, predict: (mode === 'grid' ? p.best : pick(p, prior)).predict };
}

const { execFileSync } = require('child_process');
const MODES = ['tool today', 'same search, no prior', 'with prior'];
function build(mode) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'scurve-'));
  for (const f of ['regression.js', 'model_candidates.js', 'data_parser.js', 'backtest_models.js']) fs.copyFileSync(path.join(__dirname, f), path.join(tmp, f));
  if (mode !== 'tool today') {
    const m = path.join(tmp, 'model_candidates.js'), c = fs.readFileSync(m, 'utf8'), old = "fit: (xs, ys) => RegressionLib.fitLogisticCurve(xs, ys) },";
    if (c.split(old).length !== 2) throw new Error('S-curve candidate line not found exactly once');
    // the same functions, written into the copy so the copied backtest can use them
    const code = `const mean = a => a.reduce((s, v) => s + v, 0) / a.length;\nconst grid = ${JSON.stringify(grid)};\n${profile}\nconst pick = ${pick};\n${reshape}\n`;
    fs.writeFileSync(path.join(tmp, 'scurve.js'), code + 'module.exports = reshape;\n');
    fs.writeFileSync(m, c.replace(old, `fit: (xs, ys) => require('./scurve.js')('${mode === 'with prior' ? 'prior' : 'grid'}', false, RegressionLib.fitLogisticCurve(xs, ys), xs, ys, ${JSON.stringify(priors[0])}) },`));
  }
  return { tmp, R: require(path.join(tmp, 'regression.js')), M: require(path.join(tmp, 'model_candidates.js')) };
}
const V = MODES.map(build), R = V[0].R;
const manual = offset => (i, d, prior) => {
  if (offset) { const f = R.fitLogisticOffset(d.trX, d.trY); return i === 0 ? f : reshape(i === 1 ? 'grid' : 'prior', true, f, d.trX, d.trY, prior); }
  const r = R.maybeRobustRefitLogistic(R.fitLogisticCurve(d.trX, d.trY), d.trX, d.trY); // the page's own steps
  return i === 0 || r.switched ? r.fit : reshape(i === 1 ? 'grid' : 'prior', false, r.fit, d.trX, d.trY, prior);
};
const MODELS = { 'manual plain S-curve': [manual(false), 0], 'manual S-curve with offset': [manual(true), 1], 'Auto pick': [(i, d) => V[i].M.selectByExtrapolation(d.xs, d.ys, {}).candidate.fit(d.trX, d.trY), 0] };
function lowTrim(rows) {
  const flags = rows.map(() => 0);
  for (let v = 0; v < 3; v++) { const c = rows.map(r => r[v]), m = median(c), mad = median(c.filter(x => x <= m).map(x => m - x)); if (mad > 0) c.forEach((x, i) => { if (x < m - 1.5 * 1.4826 * mad) flags[i]++; }); }
  const keep = rows.filter((_, i) => flags[i] < 2);
  return [0, 1, 2].map(v => mean(keep.map(r => r[v])));
}
let seed = 7; const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
for (const [set, list] of [['data.txt (prior learned here)', real], ['made-up series', synth], ['economic (30 rows)', econ]]) {
  for (const [name, [make, which]] of Object.entries(MODELS)) {
    const res = list.map(d => {
      const j = real.indexOf(d), prior = j < 0 ? priors[which] : priorFrom(found[which].filter((g, k) => g && k !== j)); // leave own dataset out
      const o = [0, 1, 2].map(i => { try { const f = make(i, d, prior), k = R.computeSkillSequential(d.trY, d.teX, d.teY, f.predict), full = R.computeR2FullVarianceSequential(d.ys, d.trY[d.trY.length - 1], d.teX, d.teY, f.predict); return k && Number.isFinite(full) && Number.isFinite(k.skill) ? { full: Math.max(full, -5), skill: k.skill } : null; } catch (e) { return null; } });
      return o.every(Boolean) ? { group: d.group, o } : null;
    }).filter(Boolean);
    const rows = res.map(r => r.o.map(o => o.full)), t = lowTrim(rows), groups = [...new Set(res.map(r => r.group))].map(g => rows.filter((_, i) => res[i].group === g)), boot = [[], [], []];
    for (let b = 0; b < 1000; b++) { const s = lowTrim(groups.flatMap(() => groups[Math.floor(rand() * groups.length)])); s.forEach((x, i) => boot[i].push(x - s[0])); }
    console.log(`\n${set} | ${name} | ${res.length} datasets`);
    MODES.forEach((m, v) => { boot[v].sort((a, b) => a - b); console.log('  ' + m.padEnd(23) + ` score ${t[v].toFixed(4)}  change ${(t[v] - t[0]).toFixed(4)} [${boot[v][25].toFixed(4)}, ${boot[v][974].toFixed(4)}]  med skill ${median(res.map(r => r.o[v].skill)).toFixed(4)}  better ${res.filter(r => r.o[v].full > r.o[0].full + .001).length} worse ${res.filter(r => r.o[v].full < r.o[0].full - .001).length}`); });
  }
}
console.log('\nFull backtest on data.txt (Auto):');
V.forEach((v, i) => {
  const out = path.join(v.tmp, 'bt.txt');
  execFileSync('node', ['backtest_models.js', path.join(__dirname, 'datasets/data.txt'), out], { cwd: v.tmp, stdio: 'ignore' });
  const t = fs.readFileSync(out, 'utf8'), g = re => (t.match(re) || [])[1];
  console.log('  ' + MODES[i].padEnd(23) + ` main score ${g(/\n  current\s+(-?[\d.]+)/)}  median skill ${g(/MEDIAN SKILL \(vs[^:]*: (-?[\d.]+)/)}  size-adjusted ${g(/ADJUSTED FOR TEST SIZE[^:]*: (-?[\d.]+)/)}  median full-var ${g(/MEDIAN TEST R² \(full-variance denominator\): (-?[\d.]+)/)}`);
});
for (const v of V) fs.rmSync(v.tmp, { recursive: true, force: true });
