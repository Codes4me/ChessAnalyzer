// Usage: node initial_range_estimate.js [data-file]
// Datasets whose x is in neither ascending nor descending order: how big is a typical step between
// consecutive rows (no sorting), as a share of the whole x range, and how big is the y change next to the noise?
'use strict';
const fs = require('fs');
const { parseGroups } = require('./data_parser');
const median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const range = a => Math.max(...a) - Math.min(...a);
const steps = a => a.slice(1).map((v, i) => Math.abs(v - a[i]));
const ordered = a => a.every((v, i) => !i || v >= a[i - 1]) || a.every((v, i) => !i || v <= a[i - 1]);
const share = a => ordered(a) ? 1 : a.slice(1).filter((v, i) => v >= a[i]).length / (a.length - 1);

// Noise: scatter among rows with the same x. Without enough repeats: scatter around the line between sorted neighbours.
function noise(x, y) {
  const g = new Map(); x.forEach((v, i) => g.set(v, [...(g.get(v) || []), y[i]]));
  let ss = 0, df = 0; for (const v of g.values()) if (v.length > 1) { const m = mean(v); v.forEach(q => ss += (q - m) ** 2); df += v.length - 1; }
  if (df >= 5) return { sd: Math.sqrt(ss / df), how: 'repeats' };
  const o = x.map((_, i) => i).sort((a, b) => x[a] - x[b]), e = [];
  for (let k = 1; k < o.length - 1; k++) { // Gasser neighbour estimate
    const [a, b, c] = [o[k - 1], o[k], o[k + 1]], w = x[c] === x[a] ? 0.5 : (x[c] - x[b]) / (x[c] - x[a]);
    e.push(Math.abs(y[b] - w * y[a] - (1 - w) * y[c]) / Math.sqrt(1 + w * w + (1 - w) ** 2));
  }
  return { sd: 1.4826 * median(e), how: 'neighbours' };
}

const rows = [];
let total = 0;
for (const g of parseGroups(fs.readFileSync(process.argv[2] || 'datasets/data.txt', 'utf8')).groups) {
  const [x, y] = g.columns;
  if (!y || x.length < 5) continue;
  total++;
  if (ordered(x) || !range(x) || !range(y)) continue;
  const n = noise(x, y);
  rows.push({ title: g.title.slice(0, 48), n: x.length, up: share(x), yOrdered: ordered(y),
    med: median(steps(x)) / range(x), first: Math.abs(x[1] - x[0]) / range(x),
    rand: median(x.flatMap((a, i) => x.slice(i + 1).map(b => Math.abs(a - b)))) / range(x),
    snr: n.sd > 0 ? median(steps(y)) / n.sd : NaN, how: n.how });
}
console.log(`${rows.length} of ${total} datasets have x out of order.\n`);
console.log('dataset'.padEnd(50) + 'rows  steps up  median step  random pair  first step  y-step/noise  noise from');
const pc = v => (100 * v).toFixed(0).padStart(5) + '%';
rows.sort((a, b) => a.med - b.med).forEach(r => console.log(r.title.padEnd(50) + String(r.n).padStart(4) + pc(r.up).padStart(10) + pc(r.med).padStart(13) + pc(r.rand).padStart(13) + pc(r.first).padStart(12)
  + (Number.isFinite(r.snr) ? r.snr.toFixed(2) : '-').padStart(14) + '  ' + r.how + (r.yOrdered ? '  (y is in order)' : '')));
const q = (k, p) => { const s = rows.map(r => r[k]).filter(Number.isFinite).sort((a, b) => a - b); const i = p * (s.length - 1), l = Math.floor(i); return s[l] + (s[Math.ceil(i)] - s[l]) * (i - l); };
const summary = (label, list) => { if (!list.length) return; console.log(`\n${label}: ${list.length} datasets`); for (const [k, name, f] of [['med', 'median step / x range', pc], ['first', 'first step / x range', pc], ['rand', 'random pair / x range', pc], ['snr', 'y step / noise', v => v.toFixed(2)]]) { const s = list.map(r => r[k]).filter(Number.isFinite).sort((a, b) => a - b); const at = p => { const i = p * (s.length - 1), l = Math.floor(i); return s[l] + (s[Math.ceil(i)] - s[l]) * (i - l); }; console.log(`  ${name.padEnd(24)} middle ${f(at(0.5))}   middle half ${f(at(0.25))} to ${f(at(0.75))}`); } };
summary('All out-of-order', rows);
summary('Jumping around (30-70% of steps go up)', rows.filter(r => r.up >= 0.3 && r.up <= 0.7));
