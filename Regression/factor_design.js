// Factor test planner: picks runs, learns from results, picks the next runs. Works in the browser and in node.
//
// Model: y = constant + factor effects + pair effects + curves (middle setting) + noise.
// Each effect is either "active" or not. Starting chances come from published reviews:
//   Li, Sudarsanam & Frey (2006), 113 results from two-level factorial experiments:
//     factor 41%; pair 33% if both factors matter, 4.5% if one does, 0.48% if neither does.
//   Ockuly, Weese et al. (slides), 263 results from curved designs: curve 45%, mostly on factors that matter.
// Effect size compared with noise is NOT known from either source, so a spread of values is tried and the data decides.
// Choices of mine (not from the reviews): pair effects half as big as factor effects, curves 0.6 as big.
(function (root) {
  'use strict';

  const PRIOR = { main: 0.41, pair: [0.0048, 0.045, 0.33], curve: [0.15, 0.55], pairScale: 0.5, curveScale: 0.6 };
  const SIZES = [0.5, 1, 2, 4, 8, 16];            // typical active effect (half of low-to-high) divided by noise
  const SIZE_WEIGHT = [0.2, 0.3, 0.25, 0.15, 0.07, 0.03];

  function makeRng(seed) {
    let s = seed >>> 0;
    return function () { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }

  // ---------- factors ----------
  // {name, type:'categorical', levels:[...]}, {name, type:'binary', levels:[a,b]}, {name, type:'number'|'integer', low, high, low0, high0}
  const isNumeric = f => f.type === 'number' || f.type === 'integer';

  function checkFactors(factors) {
    if (!factors.length) throw new Error('Add at least one factor.');
    if (factors.length > 10) throw new Error('Use 10 factors or fewer.');
    for (const f of factors) {
      if (isNumeric(f)) {
        if (!Number.isFinite(f.low) || !Number.isFinite(f.high) || !(f.high > f.low)) throw new Error(`${f.name}: high must be bigger than low.`);
        if (f.type === 'integer' && (!Number.isInteger(f.low) || !Number.isInteger(f.high) || f.low < 1)) throw new Error(`${f.name}: use whole numbers, 1 or more.`);
      } else {
        if (f.levels.length < 2 || f.levels.length > 6) throw new Error(`${f.name}: use 2 to 6 options.`);
        if (new Set(f.levels).size !== f.levels.length) throw new Error(`${f.name}: two options have the same name.`);
      }
    }
  }

  // Coded scale is fixed by the FIRST range, so widening later does not change what old runs mean.
  function code(f, value) {
    const lo = f.low0 ?? f.low, hi = f.high0 ?? f.high;
    return (value - (lo + hi) / 2) / ((hi - lo) / 2);
  }

  // Settings to choose among for one factor.
  function choices(f, fine) {
    if (!isNumeric(f)) return f.levels.slice();
    const at = fine ? [0, 0.25, 0.5, 0.75, 1] : [0, 0.5, 1];
    const vals = at.map(p => f.low + p * (f.high - f.low)).map(v => f.type === 'integer' ? Math.round(v) : +v.toPrecision(6));
    return [...new Set(vals)];
  }

  // Columns for a factor with k options: each column is balanced, and every option is equally far from the average.
  function contrasts(k) {
    const scale = Math.sqrt(k / (k - 1));
    return Array.from({ length: k }, (_, level) => Array.from({ length: k - 1 }, (_, j) => {
      const c = j + 1, norm = Math.sqrt(c * (c + 1));
      return scale * (level < c ? 1 : level === c ? -c : 0) / norm;
    }));
  }

  // ---------- terms ----------
  function buildTerms(factors) {
    const tables = factors.map(f => isNumeric(f) ? null : contrasts(f.levels.length));
    const base = (i, row) => {
      const f = factors[i];
      if (isNumeric(f)) return [code(f, row[i])];
      const level = f.levels.indexOf(row[i]);
      if (level < 0) throw new Error(`${f.name}: "${row[i]}" is not one of the options.`);
      return tables[i][level];
    };
    const terms = [];
    factors.forEach((f, i) => terms.push({ type: 'main', f: [i], scale: 1, width: isNumeric(f) ? 1 : f.levels.length - 1, cols: row => base(i, row) }));
    for (let i = 0; i < factors.length; i++) for (let j = i + 1; j < factors.length; j++) {
      terms.push({ type: 'pair', f: [i, j], scale: PRIOR.pairScale, width: terms[i].width * terms[j].width,
        cols: row => { const a = base(i, row), b = base(j, row), out = []; for (const x of a) for (const y of b) out.push(x * y); return out; } });
    }
    factors.forEach((f, i) => {
      if (isNumeric(f) && choices(f).length > 2) terms.push({ type: 'curve', f: [i], scale: PRIOR.curveScale, width: 1, cols: row => [code(f, row[i]) ** 2] });
    });
    let at = 0;
    for (const t of terms) { t.start = at; at += t.width; }
    terms.columns = at;
    return terms;
  }

  const rowVector = (terms, row) => { const out = []; for (const t of terms) for (const v of t.cols(row)) out.push(v); return out; };

  // Chance that a term is active, given which single factors are active.
  function chance(term, on, mainChance) {
    if (term.type === 'main') return mainChance;
    if (term.type === 'curve') return PRIOR.curve[on[term.f[0]] ? 1 : 0];
    return PRIOR.pair[(on[term.f[0]] ? 1 : 0) + (on[term.f[1]] ? 1 : 0)];
  }

  function logPrior(terms, nMain, gamma, mainChance) {
    let s = 0;
    for (let t = 0; t < terms.length; t++) { const p = chance(terms[t], gamma, mainChance); s += Math.log(gamma[t] ? p : 1 - p); }
    return s;
  }

  // ---------- linear algebra ----------
  function cholesky(A) {
    const n = A.length, L = A.map(r => new Float64Array(n));
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
      let s = A[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) { if (!(s > 0)) throw new Error('matrix is not positive'); L[i][i] = Math.sqrt(s); } else L[i][j] = s / L[j][j];
    }
    return L;
  }
  const forward = (L, b) => { const x = new Float64Array(b.length); for (let i = 0; i < b.length; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i][k] * x[k]; x[i] = s / L[i][i]; } return x; };
  const backward = (L, b) => { const n = b.length, x = new Float64Array(n); for (let i = n - 1; i >= 0; i--) { let s = b[i]; for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k]; x[i] = s / L[i][i]; } return x; };

  // ---------- learning from results ----------
  // Tries many combinations of active effects (Gibbs sampling) and averages over them, weighted by how well each explains the data.
  function analyze(factors, rows, y, { mainChance = PRIOR.main, sweeps = 1500, burn = 300, seed = 1 } = {}) {
    checkFactors(factors);
    const n = y.length;
    if (n < 3) throw new Error('Enter at least 3 results.');
    const terms = buildTerms(factors), P = terms.columns, nMain = factors.length, rand = makeRng(seed);
    const X = rows.map(r => rowVector(terms, r));
    const colMean = Array.from({ length: P }, (_, j) => X.reduce((s, r) => s + r[j], 0) / n);
    const yMean = y.reduce((s, v) => s + v, 0) / n;
    const Z = X.map(r => r.map((v, j) => v - colMean[j])), w = y.map(v => v - yMean);
    const yy = w.reduce((s, v) => s + v * v, 0);
    if (!(yy > 0)) throw new Error('All results are the same, so there is nothing to learn yet.');
    const XtX = Array.from({ length: P }, () => new Float64Array(P)), Xty = new Float64Array(P);
    for (let r = 0; r < n; r++) for (let i = 0; i < P; i++) { Xty[i] += Z[r][i] * w[r]; for (let j = 0; j <= i; j++) XtX[i][j] += Z[r][i] * Z[r][j]; }
    for (let i = 0; i < P; i++) for (let j = 0; j < i; j++) XtX[j][i] = XtX[i][j];
    const floor = 0.002 * yy; // stops the noise estimate collapsing to zero when there are few runs

    function fit(gamma, size) {
      const idx = [], v = [];
      terms.forEach((t, k) => { if (gamma[k]) for (let c = 0; c < t.width; c++) { idx.push(t.start + c); v.push((size * t.scale) ** 2); } });
      const A = idx.map((i, a) => idx.map((j, b) => XtX[i][j] + (a === b ? 1 / v[a] : 0)));
      const L = cholesky(A), z = forward(L, idx.map(i => Xty[i]));
      let explained = 0; for (const q of z) explained += q * q;
      const S = Math.max(yy - explained, 0) + floor;
      let logDet = 0; for (let a = 0; a < idx.length; a++) logDet += 2 * Math.log(L[a][a]) + Math.log(v[a]);
      return { idx, L, z, S, logLik: -0.5 * logDet - (n - 1) / 2 * Math.log(S) };
    }

    const gamma = new Array(terms.length).fill(false);
    let size = 1, cur = fit(gamma, size);
    const include = new Array(terms.length).fill(0);
    const sumBeta = new Float64Array(P), sumOuter = Array.from({ length: P }, () => new Float64Array(P));
    let sumVar = 0, sumSize = 0, kept = 0;
    for (let sweep = 0; sweep < sweeps; sweep++) {
      for (let t = 0; t < terms.length; t++) {
        const flipped = gamma.slice(); flipped[t] = !flipped[t];
        const other = fit(flipped, size);
        const d = other.logLik + logPrior(terms, nMain, flipped, mainChance) - cur.logLik - logPrior(terms, nMain, gamma, mainChance);
        if (rand() < 1 / (1 + Math.exp(-d))) { gamma[t] = flipped[t]; cur = other; }
      }
      const fits = SIZES.map(s => fit(gamma, s));
      const top = Math.max(...fits.map(f => f.logLik));
      const wts = fits.map((f, i) => Math.exp(f.logLik - top) * SIZE_WEIGHT[i]);
      let pick = rand() * wts.reduce((a, b) => a + b, 0), k = 0;
      while (k < wts.length - 1 && (pick -= wts[k]) > 0) k++;
      size = SIZES[k]; cur = fits[k];
      if (sweep < burn || sweep % 3) continue;
      kept++;
      gamma.forEach((g, i) => { if (g) include[i]++; });
      const noiseVar = cur.S / Math.max(1, n - 1);
      sumVar += noiseVar; sumSize += size;
      const m = cur.idx.length ? backward(cur.L, cur.z) : [];
      // covariance of the included coefficients = noiseVar * (A^-1)
      const inv = cur.idx.map((_, a) => backward(cur.L, forward(cur.L, cur.idx.map((__, b) => a === b ? 1 : 0))));
      cur.idx.forEach((i, a) => {
        sumBeta[i] += m[a];
        cur.idx.forEach((j, b) => { sumOuter[i][j] += m[a] * m[b] + noiseVar * inv[a][b]; });
      });
    }
    const beta = Array.from(sumBeta, v => v / kept);
    const cov = sumOuter.map((r, i) => Array.from(r, (v, j) => v / kept - beta[i] * beta[j]));
    const intercept = yMean - beta.reduce((s, b, j) => s + b * colMean[j], 0);
    const noiseVar = sumVar / kept;
    return { terms, beta, cov, intercept, colMean, noiseVar, noise: Math.sqrt(noiseVar), size: sumSize / kept, n,
      chance: include.map(c => c / kept), repeatNoise: repeatNoise(rows, y) };
  }

  // Noise measured only from runs with exactly the same settings.
  function repeatNoise(rows, y) {
    const groups = new Map();
    rows.forEach((r, i) => { const k = JSON.stringify(r); groups.set(k, [...(groups.get(k) || []), y[i]]); });
    let ss = 0, df = 0;
    for (const g of groups.values()) if (g.length > 1) { const m = g.reduce((a, b) => a + b, 0) / g.length; g.forEach(v => { ss += (v - m) ** 2; }); df += g.length - 1; }
    return df ? { sd: Math.sqrt(ss / df), pairs: df } : null;
  }

  function predict(model, row) {
    const x = rowVector(model.terms, row);
    let value = model.intercept, variance = model.noiseVar / model.n;
    for (let i = 0; i < x.length; i++) {
      value += model.beta[i] * x[i];
      const di = x[i] - model.colMean[i];
      for (let j = 0; j < x.length; j++) variance += di * (x[j] - model.colMean[j]) * model.cov[i][j];
    }
    return { value, sd: Math.sqrt(Math.max(0, variance)) };
  }

  // ---------- choosing runs ----------
  function candidateRows(factors, fine, rand, limit = 3000) {
    const lists = factors.map(f => choices(f, fine));
    const total = lists.reduce((s, l) => s * l.length, 1);
    if (total <= limit) return lists.reduce((rows, l) => rows.flatMap(r => l.map(v => [...r, v])), [[]]);
    const seen = new Map();
    for (let tries = 0; seen.size < limit && tries < limit * 3; tries++) {
      const row = lists.map(l => l[Math.floor(rand() * l.length)]);
      seen.set(JSON.stringify(row), row);
    }
    return [...seen.values()];
  }

  // Uncertainty (in units of noise variance) about every coefficient, plus the constant in slot 0.
  function startingUncertainty(terms, nMain, mainChance, model) {
    const P = terms.columns + 1, S = Array.from({ length: P }, () => new Float64Array(P));
    S[0][0] = 100;
    if (model) {
      for (let i = 0; i < terms.columns; i++) for (let j = 0; j < terms.columns; j++) S[i + 1][j + 1] = model.cov[i][j] / model.noiseVar;
      for (let i = 1; i < P; i++) S[i][i] += 1e-4;
    } else {
      const meanSize2 = SIZES.reduce((s, v, i) => s + v * v * SIZE_WEIGHT[i], 0) / 4; // /4: do not assume very big effects before any data
      const p = mainChance, pairP = (1 - p) ** 2 * PRIOR.pair[0] + 2 * p * (1 - p) * PRIOR.pair[1] + p * p * PRIOR.pair[2];
      const curveP = (1 - p) * PRIOR.curve[0] + p * PRIOR.curve[1];
      for (const t of terms) {
        const q = t.type === 'main' ? p : t.type === 'pair' ? pairP : curveP;
        for (let c = 0; c < t.width; c++) S[t.start + c + 1][t.start + c + 1] = q * meanSize2 * t.scale ** 2;
      }
    }
    return S;
  }

  // Picks `count` runs that together remove the most uncertainty (Bayesian D-optimal style, greedy then swaps).
  function pickRuns(S0, X, count) {
    const P = S0.length;
    const update = (S, x) => { // add one run
      const Sx = S.map(r => { let s = 0; for (let j = 0; j < P; j++) s += r[j] * x[j]; return s; });
      let d = 1; for (let i = 0; i < P; i++) d += x[i] * Sx[i];
      for (let i = 0; i < P; i++) { const a = Sx[i] / d; if (a) for (let j = 0; j < P; j++) S[i][j] -= a * Sx[j]; }
      return d;
    };
    const gain = (S, x) => { let d = 0; for (let i = 0; i < P; i++) { if (!x[i]) continue; const r = S[i]; let s = 0; for (let j = 0; j < P; j++) s += r[j] * x[j]; d += x[i] * s; } return d; };
    const fresh = chosen => { const S = S0.map(r => Float64Array.from(r)); let logDet = 0; for (const c of chosen) logDet += Math.log(update(S, X[c])); return { S, logDet }; };
    const best = S => { let arg = 0, top = -Infinity; for (let c = 0; c < X.length; c++) { const g = gain(S, X[c]); if (g > top + 1e-12) { top = g; arg = c; } } return arg; };
    const chosen = [];
    const S = S0.map(r => Float64Array.from(r));
    for (let k = 0; k < count; k++) { const c = best(S); chosen.push(c); update(S, X[c]); }
    let score = fresh(chosen).logDet;
    for (let pass = 0; pass < 3; pass++) {
      let changed = false;
      for (let k = 0; k < count; k++) {
        const rest = chosen.filter((_, i) => i !== k), c = best(fresh(rest).S);
        const next = fresh([...rest, c]).logDet;
        if (next > score + 1e-9) { chosen[k] = c; score = next; changed = true; }
      }
      if (!changed) break;
    }
    return chosen;
  }

  const suggestedRuns = factors => {
    const columns = factors.reduce((s, f) => s + (isNumeric(f) ? 1 : f.levels.length - 1), 0);
    return Math.max(8, 2 * columns + 4);
  };

  // Plan the next runs. done = {rows, y} or null for the first round. goal: 'learn' | 'max' | 'min'.
  function plan(factors, count, { done = null, goal = 'learn', mainChance = PRIOR.main, seed = 1, model = null } = {}) {
    checkFactors(factors);
    if (!Number.isInteger(count) || count < 1 || count > 100) throw new Error('Choose between 1 and 100 runs.');
    const rand = makeRng(seed + 17), first = !done || done.y.length < 3;
    if (!first && !model) model = analyze(factors, done.rows, done.y, { mainChance, seed });
    const terms = first ? buildTerms(factors) : model.terms;
    const cands = candidateRows(factors, !first, rand);
    const X = cands.map(r => [1, ...rowVector(terms, r)]);
    let S = startingUncertainty(terms, factors.length, mainChance, first ? null : model);
    // Repeats are how noise gets measured: about 1 run in 5 in round one, 1 in 8 later.
    let repeats = count >= 4 ? Math.max(first ? 2 : 1, Math.round(count * (first ? 0.2 : 0.12))) : 0;
    const picks = [];
    let guess = null;
    if (!first && goal !== 'learn' && count >= 2) {
      const sign = goal === 'max' ? 1 : -1;
      let top = -Infinity;
      cands.forEach(r => { const p = predict(model, r), v = sign * p.value + p.sd; if (v > top) { top = v; guess = r; } });
    }
    const spots = count - repeats - (guess ? 1 : 0);
    for (const c of pickRuns(S, X, spots)) picks.push({ row: cands[c], why: 'learn' });
    if (guess) picks.push({ row: guess, why: 'best guess' });
    // repeat runs spread evenly through the chosen ones
    const n = picks.length;
    for (let k = 0; k < repeats; k++) picks.push({ row: picks[Math.floor((k + 0.5) * n / repeats) % n].row, why: 'repeat' });
    for (let i = picks.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [picks[i], picks[j]] = [picks[j], picks[i]]; } // random run order
    return picks.map(p => ({ row: p.row.slice(), why: p.why }));
  }

  // ---------- plain-language summary ----------
  function summarize(factors, model, rows, goal = 'learn') {
    const noise = model.noise, out = { factors: [], pairs: [], notes: [] };
    factors.forEach((f, i) => {
      const main = model.terms.findIndex(t => t.type === 'main' && t.f[0] === i);
      const curve = model.terms.findIndex(t => t.type === 'curve' && t.f[0] === i);
      // average prediction at each setting, over the runs done so far
      const settings = choices(f, false);
      const level = settings.map(v => rows.reduce((s, r) => { const c = r.slice(); c[i] = v; return s + predict(model, c).value; }, 0) / rows.length);
      const hi = level.indexOf(Math.max(...level)), lo = level.indexOf(Math.min(...level));
      const swing = level[hi] - level[lo];
      const matters = Math.max(model.chance[main], curve >= 0 ? model.chance[curve] : 0);
      const item = { name: f.name, chance: matters, swing, ratio: swing / noise, bestAt: settings[hi], worstAt: settings[lo], widen: null };
      if (isNumeric(f) && matters < 0.5) {
        const half = (f.high - f.low) / 2;
        let low = f.low - half, high = f.high + half;
        if (f.type === 'integer') { low = Math.max(1, Math.round(low)); high = Math.round(high); } else if (f.low >= 0) low = Math.max(0, low);
        item.widen = { low: +low.toPrecision(6), high: +high.toPrecision(6) };
      }
      out.factors.push(item);
    });
    model.terms.forEach((t, k) => { if (t.type === 'pair' && model.chance[k] >= 0.3) out.pairs.push({ a: factors[t.f[0]].name, b: factors[t.f[1]].name, chance: model.chance[k] }); });
    out.pairs.sort((a, b) => b.chance - a.chance);
    if (!model.repeatNoise) out.notes.push('No repeated runs have results yet, so the noise figure is a guess. Run the repeats.');
    if (model.n < model.terms.length) out.notes.push('There are still fewer results than possible effects. Treat these numbers as early signs.');
    if (goal !== 'learn') {
      const sign = goal === 'max' ? 1 : -1, rand = makeRng(5);
      let best = null;
      for (const r of candidateRows(factors, true, rand)) { const p = predict(model, r); if (!best || sign * p.value > sign * best.value) best = { row: r, value: p.value, sd: p.sd }; }
      out.best = best;
    }
    return out;
  }

  const api = { PRIOR, choices, code, contrasts, buildTerms, checkFactors, analyze, predict, plan, summarize, suggestedRuns, repeatNoise, makeRng, isNumeric };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.FactorDesign = api;
})(typeof window !== 'undefined' ? window : this);
