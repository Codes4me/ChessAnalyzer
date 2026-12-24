// Usage: node adaptive_outlier_cutoff_test.js [data-file]
// Follow-up to value_and_resid_outlier_test.js:
//  1) widen the outlier cutoff when the training fit's R2 is low, or the noise is high
//     (noise = spread of point-to-point jumps in y / spread of y, so it does not depend on the model);
//  2) split the results by the error distribution of the residuals of the Auto-picked model
//     fitted to the FULL dataset (uses test rows: explains, cannot be used as a rule).
'use strict';
const R = require('./regression');
const { mean, median, rng, load, score, lowTrim, FAMILIES } = require('./value_and_resid_outlier_test');

const spread = a => { const m = median(a); return 1.4826 * median(a.map(x => Math.abs(x - m))); };

function flags(kind, v, mult) {
  if (kind === 'tailq') {
    const m = mean(v), c = v.map(x => x - m);
    let b = null; try { b = R.errorDistributionOutlierBounds(c); } catch (e) { /* fall back to mad */ }
    if (b) return c.map(x => x < b.lower * mult || x > b.upper * mult);
  }
  const m = median(v), below = v.filter(x => x <= m).map(x => m - x), above = v.filter(x => x > m).map(x => x - m);
  const l = below.length >= 2 ? median(below) : 0, r = above.length >= 2 ? median(above) : 0, k = 1.5 * 1.4826 * mult;
  return v.map(x => (l > 0 && x < m - k * l) || (r > 0 && x > m + k * r));
}

const DETECTORS = [
  ['mad resid', (y, r, m) => flags('mad', r, m)],
  ['tailq resid', (y, r, m) => flags('tailq', r, m)],
  ['tailq value+resid', (y, r, m) => { const v = flags('tailq', y, m), e = flags('tailq', r, m); return v.map((x, i) => x && e[i]); }],
];
const WIDENERS = [['fixed cutoff', () => 1]];
for (const c of [0.5, 1, 2]) WIDENERS.push([`low R2, strength ${c}`, q => 1 + c * (1 - q.r2)]);
for (const c of [0.5, 1, 2]) WIDENERS.push([`high noise, strength ${c}`, q => 1 + c * q.noise]);
WIDENERS.push(['no removal if R2 < 0.5', q => q.r2 < 0.5 ? Infinity : 1]);
const RULES = [{ name: 'no removal', det: -1, wid: -1 }];
DETECTORS.forEach(([dn], det) => WIDENERS.forEach(([wn], wid) => RULES.push({ name: `${dn}: ${wn}`, det, wid })));

function run(d, fitter, trY) {
  const base = fitter(d.trX, trY), resid = trY.map((y, i) => y - base.predict(d.trX[i]));
  const baseR2 = score(d, trY, base);
  if (!resid.every(Number.isFinite) || !Number.isFinite(baseR2)) throw new Error('bad fit');
  const my = mean(trY), tot = trY.reduce((s, y) => s + (y - my) ** 2, 0);
  const r2 = tot > 0 ? Math.max(0, Math.min(1, 1 - resid.reduce((s, e) => s + e * e, 0) / tot)) : 0;
  const sy = spread(trY), jumps = trY.slice(1).map((y, i) => y - trY[i]);
  const q = { r2, noise: sy > 0 ? Math.min(1, spread(jumps) / Math.SQRT2 / sy) : 1 };
  const n = trY.length, skip = /AR\(|ARIMA|persistence/i.test(d.pick || ''), cache = new Map();
  const none = { r2: baseR2, f: null, removed: 0 };
  return RULES.map(rule => {
    if (skip || rule.det < 0) return none;
    const mult = WIDENERS[rule.wid][1](q);
    if (!Number.isFinite(mult)) return none;
    const f = DETECTORS[rule.det][1](trY, resid, mult), count = f.filter(Boolean).length;
    if (!count || n - count < Math.max(4, 0.6 * n)) return none;
    const key = f.map(Number).join('');
    if (!cache.has(key)) {
      let out = none;
      try {
        const s = score(d, trY, fitter(d.trX.filter((_, i) => !f[i]), trY.filter((_, i) => !f[i])));
        if (Number.isFinite(s)) out = { r2: s, f, removed: count };
      } catch (e) { /* keep all points */ }
      cache.set(key, out);
    }
    return cache.get(key);
  });
}

// Pick the widener (per detector) on the datasets drawn, score it on the datasets never drawn.
function honestPick(rows, det, B = 2000) {
  const rand = rng(11), ids = RULES.map((r, v) => [r, v]).filter(([r]) => r.det === det).map(([, v]) => v);
  const gainFixed = [], gainNone = [], picks = new Map();
  for (let b = 0; b < B; b++) {
    const drawn = rows.map(() => Math.floor(rand() * rows.length)), seen = new Set(drawn), out = rows.filter((_, i) => !seen.has(i));
    if (out.length < 6) continue;
    const tr = lowTrim(drawn.map(i => rows[i])).scores, best = ids.reduce((a, v) => tr[v] > tr[a] ? v : a), te = lowTrim(out).scores;
    gainFixed.push(te[best] - te[ids[0]]); gainNone.push(te[best] - te[0]);
    picks.set(best, (picks.get(best) || 0) + 1);
  }
  const top = [...picks].sort((a, b) => b[1] - a[1]).slice(0, 3).map(([v, c]) => `${WIDENERS[RULES[v].wid][0]} ${Math.round(100 * c / gainFixed.length)}%`);
  return `${DETECTORS[det][0].padEnd(20)} vs fixed ${mean(gainFixed).toFixed(4)}   vs no removal ${mean(gainNone).toFixed(4)}   most often picked: ${top.join(', ')}`;
}

function shape(d, fitter, xs, ys) {
  try {
    const fit = fitter(xs, ys), res = ys.map((y, i) => y - fit.predict(xs[i])), m = mean(res);
    const c = R.chooseErrorDistribution(res.map(e => e - m));
    return c ? c.best.name : 'unknown';
  } catch (e) { return 'unknown'; }
}

const data = load(process.argv[2] || 'datasets/data.txt');
for (const family of ['Auto pick, no time series', 'Auto pick']) {
  const used = [];
  for (const d of data) {
    try {
      d.pick = null;
      const fitter = FAMILIES[family](d), out = run(d, fitter, d.trY);
      used.push({ d, fitter, pick: d.pick, out, full: shape(d, fitter, d.xs, d.ys), train: shape(d, fitter, d.trX, d.trY) });
    } catch (e) { /* cannot fit */ }
  }
  const rand = rng(1234), planted = [];
  for (const u of used) {
    const { d, fitter } = u; d.pick = u.pick;
    const base = fitter(d.trX, d.trY), sd = spread(d.trY.map((y, i) => y - base.predict(d.trX[i])));
    if (!(sd > 0)) continue;
    const stats = RULES.map(() => ({ r2: 0, hit: 0, bad: 0, fp: 0, clean: 0 })); let ok = 0;
    for (let k = 0; k < 5; k++) {
      const y = d.trY.slice(), bad = new Set(), want = Math.max(1, Math.round(y.length * 0.05));
      while (bad.size < want) bad.add(Math.floor(rand() * y.length));
      bad.forEach(i => { y[i] += (rand() < 0.5 ? -1 : 1) * (4 + 4 * rand()) * sd; });
      let out; try { out = run(d, fitter, y); } catch (e) { continue; }
      ok++;
      out.forEach((o, v) => { const s = stats[v]; s.r2 += o.r2; s.bad += bad.size; s.clean += y.length - bad.size; if (o.f) o.f.forEach((f, i) => { if (f) bad.has(i) ? s.hit++ : s.fp++; }); });
    }
    if (ok) planted.push({ full: u.full, stats, r2: stats.map(s => s.r2 / ok) });
  }
  const rows = used.map(u => u.out.map(o => o.r2)), t = lowTrim(rows), pr = planted.map(p => p.r2), pt = lowTrim(pr);
  console.log(`\n=== ${family}: ${used.length} datasets, ${t.kept} kept (planted: ${planted.length}, ${pt.kept} kept) ===`);
  console.log('rule'.padEnd(44) + 'real: vs none  better worse removed | planted: vs none  found  good removed');
  RULES.forEach((rule, v) => {
    const better = used.filter(u => u.out[v].r2 > u.out[0].r2 + 0.001).length, worse = used.filter(u => u.out[v].r2 < u.out[0].r2 - 0.001).length;
    const rem = used.reduce((s, u) => s + u.out[v].removed, 0) / used.reduce((s, u) => s + u.d.trY.length, 0);
    const sum = k => planted.reduce((s, p) => s + p.stats[v][k], 0);
    console.log(rule.name.padEnd(44) + (t.scores[v] - t.scores[0]).toFixed(4).padStart(9) + String(better).padStart(9) + String(worse).padStart(6) + (100 * rem).toFixed(1).padStart(7) + '% |'
      + (pt.scores[v] - pt.scores[0]).toFixed(4).padStart(15) + (100 * sum('hit') / sum('bad')).toFixed(0).padStart(8) + '%' + (100 * sum('fp') / sum('clean')).toFixed(1).padStart(10) + '%');
  });
  console.log('\nStrength chosen only on other datasets (average gain on datasets not used to choose):');
  DETECTORS.forEach((_, det) => console.log('  real    ' + honestPick(rows, det)));
  DETECTORS.forEach((_, det) => console.log('  planted ' + honestPick(pr, det)));

  // Split by residual shape. Same datasets dropped as above, so groups add up to the overall table.
  const keep = (list, get) => { // same drop rule as lowTrim
    const count = list.map(() => 0);
    RULES.forEach((_, v) => { const col = list.map(x => get(x)[v]), m = median(col), mad = median(col.filter(x => x <= m).map(x => m - x)); if (mad > 0) col.forEach((x, i) => { if (x < m - 1.5 * 1.4826 * mad) count[i]++; }); });
    return list.filter((_, i) => count[i] < RULES.length / 2);
  };
  const keptReal = keep(used, u => u.out.map(o => o.r2)), keptPlant = keep(planted, p => p.r2);
  for (const [label, key, list, get] of [['FULL data residuals, real', 'full', keptReal, u => u.out.map(o => o.r2)], ['FULL data residuals, planted', 'full', keptPlant, p => p.r2], ['TRAINING residuals only, real', 'train', keptReal, u => u.out.map(o => o.r2)]]) {
    console.log(`\nBy shape of ${label} (average change vs no removal; better/worse)`);
    for (const g of [...new Set(list.map(u => u[key]))].sort()) {
      const sub = list.filter(u => u[key] === g);
      console.log(`  ${g} (${sub.length} datasets)`);
      RULES.forEach((rule, v) => {
        if (rule.det < 0 || !/fixed|R2, strength 1$|noise, strength 1$/.test(rule.name)) return;
        const diff = sub.map(u => get(u)[v] - get(u)[0]);
        console.log('    ' + rule.name.padEnd(44) + mean(diff).toFixed(4).padStart(9) + '   median ' + median(diff).toFixed(4).padStart(8) + `   ${diff.filter(x => x > 0.001).length}/${diff.filter(x => x < -0.001).length}`);
      });
    }
  }
}
