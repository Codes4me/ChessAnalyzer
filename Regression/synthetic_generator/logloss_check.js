'use strict';
// node logloss_check.js          -> check the saved settings against the held-back real data
// node logloss_check.js --tune   -> re-tune the settings on the build half first, then check
const fs = require('fs'), path = require('path');
const { rng, mean, features, NAMES } = require('./logloss_lib');
const { makeLogLossSeries } = require('./logloss');
const real = require('./logloss_real.json');
const F = list => list.map((d, i) => features(d.xs, d.ys, i + 1));
const build = F(real.filter(r => r.half === 'build')), test = F(real.filter(r => r.half === 'test'));
const sorted = (M, j) => M.map(r => r[j]).sort((a, b) => a - b), q = (s, p) => s[Math.min(s.length - 1, Math.floor(p * s.length))];
const sd = NAMES.map((_, j) => { const v = sorted(build, j), m = mean(v); return Math.sqrt(mean(v.map(a => (a - m) ** 2))) || 1; });
const distance = (A, B) => NAMES.map((_, j) => { const a = sorted(A, j), b = sorted(B, j); let s = 0; for (let k = 0; k < 40; k++) s += Math.abs(q(a, (k + 0.5) / 40) - q(b, (k + 0.5) / 40)); return s / 40 / sd[j]; });
const ks = (A, B, j) => { const a = sorted(A, j), b = sorted(B, j); let i = 0, k = 0, d = 0; while (i < a.length && k < b.length) { const v = Math.min(a[i], b[k]); while (i < a.length && a[i] <= v) i++; while (k < b.length && b[k] <= v) k++; d = Math.max(d, Math.abs(i / a.length - k / b.length)); } return d; };
// can a nearest-neighbour judge tell the two groups apart? 0.5 = no, 1 = always
function judge(A, B) { const n = Math.min(A.length, B.length), u = rng(5), pick = M => M.map(r => [u(), r]).sort((a, b) => a[0] - b[0]).slice(0, n).map(a => a[1]);
  const all = [...pick(A).map(r => [r, 0]), ...pick(B).map(r => [r, 1])], z = all.map(([r]) => r.map((v, j) => v / sd[j]));
  const score = all.map((_, i) => { const near = z.map((v, k) => [k === i ? Infinity : v.reduce((s, a, j) => s + (a - z[i][j]) ** 2, 0), all[k][1]]).sort((a, b) => a[0] - b[0]).slice(0, 15); return mean(near.map(a => a[1])); });
  let win = 0, tot = 0; all.forEach((a, i) => all.forEach((b, k) => { if (a[1] === 1 && b[1] === 0) { tot++; win += score[i] > score[k] ? 1 : score[i] === score[k] ? 0.5 : 0; } })); return win / tot; }
const START = { logN: 4.5, logNsd: 1, rare: 0, rareSd: 1, skew: -0.3, levelsShare: -1, levels: 2.3, skewShare: -1, flatShare: -1, roundShare: 0, nullShare: -1, slope: -0.3, slopeSd: 1, bendShare: -2, bend: -1 };
const make = (params, count, start) => F(makeLogLossSeries(count, { params, start }));
if (process.argv.includes('--tune')) {
  const u = rng(99), loss = t => mean(distance(make(t, 600, 1), build));
  let best = { ...START }, bl = loss(best), step = 0.6;
  for (let it = 0; it < 900; it++) {
    const t = { ...best }, keys = Object.keys(t);
    for (let m = 0, k = 1 + Math.floor(u() * 3); m < k; m++) { const name = keys[Math.floor(u() * keys.length)]; t[name] += step * u.n(); }
    t.logNsd = Math.abs(t.logNsd); t.rareSd = Math.abs(t.rareSd); t.slopeSd = Math.abs(t.slopeSd);
    const l = loss(t); if (l < bl) { bl = l; best = t; }
    if (it % 150 === 149) { step *= 0.75; console.log('  tuning round', it + 1, 'gap', bl.toFixed(3)); }
  }
  fs.writeFileSync(path.join(__dirname, 'logloss_params.json'), JSON.stringify(best, null, 1));
  delete require.cache[require.resolve('./logloss_params.json')];
}
const params = JSON.parse(fs.readFileSync(path.join(__dirname, 'logloss_params.json')));
const syn = make(params, 600, 100000), plain = make(START, 600, 100000);
console.log(`\nreal series: ${build.length} to build, ${test.length} held back. Synthetic: ${syn.length} new ones.`);
console.log('\nmiddle value (and 10th..90th percentile); "gap" = biggest difference in the two spreads (0 = same)');
console.log('statistic'.padEnd(22), 'held-back real'.padEnd(22), 'synthetic'.padEnd(22), 'gap', ' real-vs-real gap');
const show = (M, j) => { const s = sorted(M, j), f = v => (j === 0 ? Math.exp(v).toFixed(0) : v.toFixed(2)); return `${f(q(s, .5))} (${f(q(s, .1))}..${f(q(s, .9))})`; };
NAMES.forEach((name, j) => console.log((j === 0 ? 'rows' : name).padEnd(22), show(test, j).padEnd(22), show(syn, j).padEnd(22), ks(test, syn, j).toFixed(2), '  ', ks(test, build, j).toFixed(2)));
console.log('\naverage distance from held-back real:  synthetic', mean(distance(syn, test)).toFixed(3), '| untuned generator', mean(distance(plain, test)).toFixed(3), '| the other real half', mean(distance(build, test)).toFixed(3));
console.log('judge telling them apart (0.5 = cannot):  synthetic', judge(syn, test).toFixed(3), '| untuned', judge(plain, test).toFixed(3), '| other real half', judge(build, test).toFixed(3));
