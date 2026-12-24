// Usage: node r2_gain_removal_test.js <shard> <shards> <out.jsonl>   then   node r2_gain_removal_test.js report <out files...>
// Remove a training point only if leaving it out raises the training fit's R2 much more than chance.
// "Chance": fake datasets = fitted curve + noise only; record the biggest R2 gain from leaving one point out.
// Remove the real point if its gain beats 95% (or 99%) of those, then repeat (new fake datasets each time).
// Auto pick without time series models, chosen once; flags use the first 70% only; scored on the last 30%.
// For speed only the 10 biggest misses and the 2 first / 2 last x are tried (same screen on the fake data).
'use strict';
const fs = require('fs');
const R = require('./regression');
const { mean, median, rng, load, score, lowTrim, FAMILIES } = require('./value_and_resid_outlier_test');

const RULES = ['no removal', 'tail-quantile residuals', 'R2 gain, normal noise, 95%', 'R2 gain, normal noise, 99%', 'R2 gain, fitted noise shape, 95%', 'R2 gain, fitted noise shape, 99%'];
const spread = a => { const m = median(a); return 1.4826 * median(a.map(x => Math.abs(x - m))); };
const r2of = (fit, x, y) => { const m = mean(y); let res = 0, tot = 0; y.forEach((v, i) => { res += (v - fit.predict(x[i])) ** 2; tot += (v - m) ** 2; }); return tot > 0 ? 1 - res / tot : NaN; };
const drop = (a, i) => a.filter((_, j) => j !== i);

function bestGain(fitter, x, y, fit) {
  const full = r2of(fit, x, y), n = x.length;
  const cand = new Set([0, 1, n - 2, n - 1]);
  y.map((v, i) => [Math.abs(v - fit.predict(x[i])), i]).sort((a, b) => b[0] - a[0]).slice(0, 10).forEach(([, i]) => cand.add(i));
  let best = { gain: 0, i: -1 };
  for (const i of cand) {
    try {
      const xx = drop(x, i), yy = drop(y, i), gain = r2of(fitter(xx, yy), xx, yy) - full;
      if (gain > best.gain) best = { gain, i };
    } catch (e) { /* this point cannot be left out */ }
  }
  return best;
}

// Noise with the chosen shape. Spread is taken from the middle of the residuals, so an outlier cannot widen it much.
function noiseMaker(res, shaped, rand) {
  const normal = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
  const sd = spread(res) || Math.sqrt(mean(res.map(e => e * e)));
  if (!shaped) return () => sd * normal();
  const m = mean(res), c = R.chooseErrorDistribution(res.map(e => e - m));
  if (!c) return () => sd * normal();
  const p = c.best.params;
  if (c.best.name === 'Laplace') return () => (rand() < 0.5 ? -1 : 1) * -p.b * Math.log(1 - rand());
  if (c.best.name === 'Cauchy') return () => p.gamma * Math.tan(Math.PI * (rand() - 0.5));
  if (c.best.name === 'Student-t') return () => { const k = Math.max(1, Math.round(p.nu)); let s = 0; for (let j = 0; j < k; j++) s += normal() ** 2; return p.sigma * normal() / Math.sqrt(s / k); };
  return () => p.sigma * normal();
}

// Returns flags for the 95% and 99% levels.
function gainFlags(fitter, x, y, shaped, seed) {
  const rand = rng(seed), n = x.length, sims = n > 150 ? 99 : 199;
  const out = [0.95, 0.99].map(level => ({ level, f: new Array(n).fill(false) }));
  for (const o of out) {
    let idx = x.map((_, i) => i);
    while (idx.length - 1 >= Math.max(4, 0.8 * n)) { // never remove more than 20%
      const xx = idx.map(i => x[i]), yy = idx.map(i => y[i]);
      let fit, best; try { fit = fitter(xx, yy); best = bestGain(fitter, xx, yy, fit); } catch (e) { break; }
      if (best.i < 0 || best.gain < 0.001) break;
      const pred = xx.map(v => fit.predict(v)), draw = noiseMaker(yy.map((v, i) => v - pred[i]), shaped, rand);
      let beaten = 0, done = 0;
      const allow = (1 - o.level) * sims;
      for (let s = 0; s < sims && beaten <= allow; s++) { // stop early once the point cannot pass
        const fake = pred.map(v => v + draw());
        try { const g = bestGain(fitter, xx, fake, fitter(xx, fake)).gain; done++; if (g >= best.gain) beaten++; } catch (e) { /* skip */ }
      }
      if (beaten > allow || done < sims / 2) break;
      o.f[idx[best.i]] = true; idx = drop(idx, best.i);
    }
  }
  return out.map(o => o.f);
}

function run(d, fitter, trY, seed) {
  const base = fitter(d.trX, trY), baseR2 = score(d, trY, base);
  if (!Number.isFinite(baseR2)) throw new Error('bad fit');
  const res = trY.map((y, i) => y - base.predict(d.trX[i])), m = mean(res);
  const b = R.errorDistributionOutlierBounds(res.map(e => e - m));
  const flags = [null, b ? res.map(e => e - m < b.lower || e - m > b.upper) : null,
    ...gainFlags(fitter, d.trX, trY, false, seed), ...gainFlags(fitter, d.trX, trY, true, seed + 1)];
  return flags.map(f => {
    const none = { r2: baseR2, flags: [] };
    const gone = f ? f.map((v, i) => v ? i : -1).filter(i => i >= 0) : [];
    if (!gone.length || trY.length - gone.length < Math.max(4, 0.6 * trY.length)) return none;
    try {
      const r2 = score(d, trY, fitter(d.trX.filter((_, i) => !f[i]), trY.filter((_, i) => !f[i])));
      return Number.isFinite(r2) ? { r2, flags: gone } : none;
    } catch (e) { return none; }
  });
}

if (process.argv[2] !== 'report') {
  const [shard, shards, file] = [+process.argv[2], +process.argv[3], process.argv[4]];
  load('datasets/data.txt').forEach((d, id) => {
    if (id % shards !== shard) return;
    let fitter, real;
    try { d.pick = null; fitter = FAMILIES['Auto pick, no time series'](d); real = run(d, fitter, d.trY, 100 + id); } catch (e) { return; }
    const rec = { id, title: d.title, n: d.trY.length, pick: d.pick, real, planted: [] };
    const rand = rng(1234 + id), base = fitter(d.trX, d.trY), sd = spread(d.trY.map((y, i) => y - base.predict(d.trX[i])));
    for (let k = 0; k < 3 && sd > 0; k++) {
      const y = d.trY.slice(), bad = new Set(), want = Math.max(1, Math.round(y.length * 0.05));
      while (bad.size < want) bad.add(Math.floor(rand() * y.length));
      bad.forEach(i => { y[i] += (rand() < 0.5 ? -1 : 1) * (4 + 4 * rand()) * sd; });
      try { rec.planted.push({ bad: [...bad], n: y.length, out: run(d, fitter, y, 1000 * (k + 1) + id) }); } catch (e) { /* cannot fit */ }
    }
    fs.appendFileSync(file, JSON.stringify(rec) + '\n');
  });
} else {
  const recs = process.argv.slice(3).flatMap(f => fs.readFileSync(f, 'utf8').trim().split('\n').map(JSON.parse)).sort((a, b) => a.id - b.id);
  const rows = recs.map(r => r.real.map(o => o.r2)), t = lowTrim(rows);
  const pl = recs.filter(r => r.planted.length), pRows = pl.map(r => RULES.map((_, v) => mean(r.planted.map(p => p.out[v].r2)))), pt = lowTrim(pRows);
  const rand = rng(7), boot = RULES.map(() => []);
  for (let b = 0; b < 2000; b++) { const s = lowTrim(rows.map(() => rows[Math.floor(rand() * rows.length)])).scores; s.forEach((x, v) => boot[v].push(x - s[0])); }
  console.log(`Auto pick, no time series: ${recs.length} datasets, ${t.kept} kept (planted: ${pl.length}, ${pt.kept} kept)`);
  console.log('rule'.padEnd(36) + 'real: vs none   95% range           better worse removed | planted: vs none  found  good removed');
  RULES.forEach((name, v) => {
    const better = recs.filter(r => r.real[v].r2 > r.real[0].r2 + 0.001).length, worse = recs.filter(r => r.real[v].r2 < r.real[0].r2 - 0.001).length;
    const rem = recs.reduce((s, r) => s + r.real[v].flags.length, 0) / recs.reduce((s, r) => s + r.n, 0);
    let hit = 0, bad = 0, fp = 0, clean = 0;
    pl.forEach(r => r.planted.forEach(p => { const h = p.out[v].flags.filter(i => p.bad.includes(i)).length; hit += h; fp += p.out[v].flags.length - h; bad += p.bad.length; clean += p.n - p.bad.length; }));
    boot[v].sort((a, b) => a - b);
    console.log(name.padEnd(36) + (t.scores[v] - t.scores[0]).toFixed(4).padStart(9) + '   [' + boot[v][50].toFixed(4) + ', ' + boot[v][1949].toFixed(4) + ']' + String(better).padStart(7) + String(worse).padStart(6) + (100 * rem).toFixed(1).padStart(7) + '% |'
      + (pt.scores[v] - pt.scores[0]).toFixed(4).padStart(15) + (100 * hit / bad).toFixed(0).padStart(8) + '%' + (100 * fp / clean).toFixed(1).padStart(10) + '%');
  });
  console.log('\nReal data: datasets whose score moved more than 0.02');
  RULES.forEach((name, v) => { if (v) { console.log('  ' + name); recs.filter(r => Math.abs(r.real[v].r2 - r.real[0].r2) > 0.02).forEach(r => console.log(`    ${r.title.slice(0, 50).padEnd(52)}${r.pick.padEnd(26)}${r.real[0].r2.toFixed(3)} -> ${r.real[v].r2.toFixed(3)}  (${r.real[v].flags.length} of ${r.n} removed)`)); } });
}
