// Usage: node value_and_resid_outlier_test.js [data-file]
// Remove a training point only if it is an outlier on BOTH its value and its residual.
// Residuals are tried raw, AR(1)-corrected (r_t - phi*r_{t-1}) and two-sided AR(1)
// (must be unusual coming from the point before AND from the point after).
// Each dataset: rows in x order, flag and refit on the first 70% only, score on the last 30%.
// Part 1: real data. Part 2: bad points planted in the training rows (recall / false removals / R2).
'use strict';
const fs = require('fs');
const DataParser = require('./data_parser');
const R = require('./regression');
const { selectByExtrapolation, CANDIDATES } = require('./model_candidates');

const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
function rng(seed) { let s = seed >>> 0; return () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

// ---- detectors: array of numbers -> array of true/false ----
function madFlags(v) {
  const m = median(v), below = v.filter(x => x <= m).map(x => m - x), above = v.filter(x => x > m).map(x => x - m);
  const l = below.length >= 2 ? median(below) : 0, r = above.length >= 2 ? median(above) : 0;
  return v.map(x => (l > 0 && x < m - 1.5 * 1.4826 * l) || (r > 0 && x > m + 1.5 * 1.4826 * r));
}
function tailqFlags(v) {
  const m = mean(v), c = v.map(x => x - m);
  let b = null; try { b = R.errorDistributionOutlierBounds(c); } catch (e) { /* no bounds */ }
  return b ? c.map(x => x < b.lower || x > b.upper) : madFlags(v); // same idea as the page: fall back when no fit
}

// ---- lag correction ----
function phiOf(v) {
  const m = median(v), s = 1.4826 * median(v.map(x => Math.abs(x - m)));
  const c = v.map(x => s > 0 ? Math.max(-2.5 * s, Math.min(2.5 * s, x - m)) : x - m); // clip so outliers don't set phi
  let num = 0, den = 0;
  for (let i = 0; i < c.length; i++) { den += c[i] * c[i]; if (i) num += c[i] * c[i - 1]; }
  return den > 0 ? Math.max(-0.98, Math.min(0.98, num / den)) : 0;
}
// Forward: compare with the point before. Backward: compare with the point after.
function lagged(v, dir) {
  const p = phiOf(v), m = median(v);
  return v.map((x, i) => { const j = i - dir; return j >= 0 && j < v.length ? (x - m) - p * (v[j] - m) : (x - m) * Math.sqrt(1 - p * p); });
}
const and = (a, b) => a.map((x, i) => x && b[i]);

const RULES = [['no removal', () => null]];
for (const [dn, d] of [['mad', madFlags], ['tailq', tailqFlags]]) {
  const V = y => d(y), Va = y => d(lagged(y, 1));
  const Rr = r => d(r), Ra = r => d(lagged(r, 1)), R2s = r => and(d(lagged(r, 1)), d(lagged(r, -1)));
  RULES.push(
    [`${dn}: value`, (y) => V(y)],
    [`${dn}: resid`, (y, r) => Rr(r)],
    [`${dn}: resid AR1`, (y, r) => Ra(r)],
    [`${dn}: resid AR1 2-side`, (y, r) => R2s(r)],
    [`${dn}: value+resid`, (y, r) => and(V(y), Rr(r))],
    [`${dn}: value+resid AR1`, (y, r) => and(V(y), Ra(r))],
    [`${dn}: value+resid 2-side`, (y, r) => and(V(y), R2s(r))],
    [`${dn}: AR1value+resid AR1`, (y, r) => and(Va(y), Ra(r))],
  );
}

const FAMILIES = {
  'Straight line': () => (x, y) => {
    const mx = mean(x), my = mean(y);
    let num = 0, den = 0; x.forEach((v, i) => { num += (v - mx) * (y[i] - my); den += (v - mx) ** 2; });
    if (!den) throw new Error('no spread in x');
    return { predict: v => my + (num / den) * (v - mx) };
  },
  'Exponential': () => (x, y) => R.fitExponential(x, y),
  'S-curve': () => (x, y) => R.fitLogisticCurve(x, y),
  'Auto pick': (d) => {
    const s = selectByExtrapolation(d.xs, d.ys, { fitFrac: 0.5, checkFrac: 0.2 });
    d.pick = s.name;
    return (x, y) => s.candidate.fit(x, y);
  },
  'Auto pick, no time series': (d) => {
    const candidatePool = CANDIDATES.filter(c => !/AR\(|ARIMA|persistence/i.test(c.name));
    const s = selectByExtrapolation(d.xs, d.ys, { fitFrac: 0.5, checkFrac: 0.2, candidatePool });
    d.pick = s.name;
    return (x, y) => s.candidate.fit(x, y);
  },
};

function load(file) {
  return DataParser.parseGroups(fs.readFileSync(file, 'utf8')).groups.map(g => {
    let xs = g.columns[0], ys = g.columns[1];
    if (!ys) return null;
    const order = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b] || a - b);
    xs = order.map(i => xs[i]); ys = order.map(i => ys[i]);
    const n = xs.length, t = Math.floor(n * 0.7);
    if (t < 10 || n - t < 2) return null;
    return { title: g.title, xs, ys, trX: xs.slice(0, t), trY: ys.slice(0, t), teX: xs.slice(t), teY: ys.slice(t) };
  }).filter(Boolean);
}

const score = (d, trY, fit) => R.computeR2FullVarianceSequential(d.ys, trY[trY.length - 1], d.teX, d.teY, fit.predict);

// Flag once from one full fit, refit once on what is left.
function runDataset(d, fitter, trY) {
  const base = fitter(d.trX, trY);
  const resid = trY.map((y, i) => y - base.predict(d.trX[i]));
  if (!resid.every(Number.isFinite)) throw new Error('bad residuals');
  const baseR2 = score(d, trY, base);
  if (!Number.isFinite(baseR2)) throw new Error('bad score');
  const n = trY.length, skipRemoval = /AR\(|ARIMA|persistence/i.test(d.pick || ''); // gaps would break lag models
  return RULES.map(([, rule]) => {
    const f = skipRemoval ? null : rule(trY, resid);
    const count = f ? f.filter(Boolean).length : 0;
    if (!count || n - count < Math.max(4, 0.6 * n)) return { r2: baseR2, flags: null, removed: 0 }; // never drop over 40%
    try {
      const x = d.trX.filter((_, i) => !f[i]), y = trY.filter((_, i) => !f[i]);
      const r2 = score(d, trY, fitter(x, y));
      if (Number.isFinite(r2)) return { r2, flags: f, removed: count };
    } catch (e) { /* refit failed: keep all points */ }
    return { r2: baseR2, flags: null, removed: 0 };
  });
}

// Drop a dataset for everyone only if half or more of the rules did badly on it.
function lowTrim(rows) { // rows[d][v] = R2
  const V = rows[0].length, count = rows.map(() => 0);
  for (let v = 0; v < V; v++) {
    const col = rows.map(r => r[v]), m = median(col), below = col.filter(x => x <= m).map(x => m - x), mad = median(below);
    if (mad > 0) col.forEach((x, i) => { if (x < m - 1.5 * 1.4826 * mad) count[i]++; });
  }
  let kept = rows.filter((_, i) => count[i] < V / 2);
  if (!kept.length) kept = rows;
  return { kept: kept.length, scores: Array.from({ length: V }, (_, v) => mean(kept.map(r => r[v]))) };
}

function bootstrap(rows, B = 2000) {
  const rand = rng(7), diffs = RULES.map(() => []);
  for (let b = 0; b < B; b++) {
    const s = lowTrim(rows.map(() => rows[Math.floor(rand() * rows.length)])).scores;
    s.forEach((x, v) => diffs[v].push(x - s[0]));
  }
  return diffs.map(a => { a.sort((x, y) => x - y); return [a[Math.floor(0.025 * B)], a[Math.floor(0.975 * B)]]; });
}

if (require.main === module) {
const data = load(process.argv[2] || 'datasets/data.txt');
console.log(`${data.length} datasets (10+ training rows).`);
for (const [family, make] of Object.entries(FAMILIES)) {
  const used = [];
  for (const d of data) {
    try {
      d.pick = null;
      const fitter = make(d);
      used.push({ d, fitter, pick: d.pick, out: runDataset(d, fitter, d.trY) });
    } catch (e) { /* family cannot fit this dataset */ }
  }
  const rows = used.map(u => u.out.map(o => o.r2)), t = lowTrim(rows), ci = bootstrap(rows);
  console.log(`\n=== ${family} — real data: ${used.length} datasets, ${t.kept} kept ===`);
  console.log('rule'.padEnd(30) + 'score   vs none   95% range            changed better worse  pts removed');
  RULES.forEach(([name], v) => {
    const ch = used.filter(u => u.out[v].removed);
    const better = ch.filter(u => u.out[v].r2 > u.out[0].r2 + 0.001).length, worse = ch.filter(u => u.out[v].r2 < u.out[0].r2 - 0.001).length;
    const pts = used.reduce((s, u) => s + u.out[v].removed, 0) / used.reduce((s, u) => s + u.d.trY.length, 0);
    console.log(name.padEnd(30) + t.scores[v].toFixed(4) + '  ' + (t.scores[v] - t.scores[0]).toFixed(4).padStart(7) + '   [' + ci[v].map(x => x.toFixed(4)).join(', ') + ']'.padEnd(3)
      + String(ch.length).padStart(5) + String(better).padStart(7) + String(worse).padStart(6) + (100 * pts).toFixed(1).padStart(9) + '%');
  });

  // Part 2: plant bad points in the training rows, same plant for every rule.
  const rand = rng(1234), TRIALS = 5;
  const stat = RULES.map(() => ({ hit: 0, planted: 0, fp: 0, clean: 0 })), planted = [];
  for (const u of used) {
    d_loop: {
      const { d, fitter } = u; d.pick = u.pick;
      const base = fitter(d.trX, d.trY), res = d.trY.map((y, i) => y - base.predict(d.trX[i]));
      const m = median(res), sd = 1.4826 * median(res.map(x => Math.abs(x - m)));
      if (!(sd > 0)) break d_loop;
      const sum = RULES.map(() => 0); let ok = 0;
      for (let k = 0; k < TRIALS; k++) {
        const y = d.trY.slice(), bad = new Set(), want = Math.max(1, Math.round(y.length * 0.05));
        while (bad.size < want) bad.add(Math.floor(rand() * y.length));
        bad.forEach(i => { y[i] += (rand() < 0.5 ? -1 : 1) * (4 + 4 * rand()) * sd; });
        let out; try { out = runDataset(d, fitter, y); } catch (e) { continue; }
        ok++;
        out.forEach((o, v) => {
          sum[v] += o.r2; stat[v].planted += bad.size; stat[v].clean += y.length - bad.size;
          if (o.flags) o.flags.forEach((f, i) => { if (f) bad.has(i) ? stat[v].hit++ : stat[v].fp++; });
        });
      }
      if (ok) planted.push(sum.map(s => s / ok));
    }
  }
  const p = lowTrim(planted);
  console.log(`--- ${family} — 5% planted bad points (4-8x normal noise): ${planted.length} datasets, ${p.kept} kept`);
  console.log('rule'.padEnd(30) + 'score   vs none  bad found  good removed  removals that were bad');
  RULES.forEach(([name], v) => {
    const s = stat[v];
    console.log(name.padEnd(30) + p.scores[v].toFixed(4) + '  ' + (p.scores[v] - p.scores[0]).toFixed(4).padStart(7)
      + (100 * s.hit / s.planted).toFixed(0).padStart(9) + '%' + (100 * s.fp / s.clean).toFixed(1).padStart(12) + '%'
      + (s.hit + s.fp ? (100 * s.hit / (s.hit + s.fp)).toFixed(0) + '%' : '-').padStart(16));
  });
}
}
module.exports = { mean, median, rng, load, score, lowTrim, FAMILIES };
