// Fits a polynomial regression (degree 1 = straight line, 2 = curve with one
// bend, 3 = curve with two bends, etc.) to X/Y data using least squares.

// Math.min(...arr)/Math.max(...arr) spread every element into a function
// call — past roughly 65k-130k elements (varies by JS engine), that blows
// the call stack with "Maximum call stack size exceeded". A plain loop has
// no such limit, so use these for any array that might be data-set-sized
// (a real CSV can easily have 100k+ rows) rather than reaching for
// Math.min/max directly.
function arrayMin(arr) {
  let m = Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] < m) m = arr[i];
  return m;
}
function arrayMax(arr) {
  let m = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
  return m;
}

// Recommends a histogram bin count by actually fitting a regression for
// it (optimal_bins_regression.js), rather than reaching for a textbook
// rule (Sturges/Scott/Freedman-Diaconis): for many synthetic samples
// (varying n AND shape -- Gaussian, Laplace, Student-t, log-normal), the
// REAL optimal bin count was found by grid-searching every candidate bin
// count and keeping whichever minimized a (degrees-of-freedom-reduced)
// chi-square against that sample's own best-fit distribution (the same
// Gaussian/Laplace/Student-t machinery chooseErrorDistribution already
// uses) -- then bins~f(n, kurtosis) was fit against that real optimum.
//
// Outliers are excluded by rescaling to the middle 5th-95th percentile,
// NOT a symmetric 1.5*MAD fence -- that was tried first and found to be
// wrong for skewed data: confirmed directly on synthetic log-normal data,
// a symmetric MAD fence dropped 16% of the sample with EVERY dropped
// point coming from one tail (0% from the other) -- a symmetric distance
// rule just doesn't make sense applied to an asymmetric distribution.
// Percentile trimming keeps exactly the middle 90% regardless of which
// way (or how much) the data is skewed, by construction.
//
// A second predictor (sample kurtosis of the trimmed data, plus its
// interaction with sqrt(n)) was added after finding that shape matters
// MORE than sample size alone: at the same n=2000, the real optimal bin
// count ranged from 13 (log-normal) to 69 (Gaussian) -- over 5x apart --
// so an n-only formula was fundamentally underspecified (R²=0.63,
// out-of-sample mean error 5.08 bins). Adding kurtosis roughly halved
// that error (R²=0.90, out-of-sample mean error 2.88 bins).
//
// The raw sample kurtosis is then SHRUNK toward 0 (the Gaussian/"no
// evidence of non-normal tails yet" prior) before being used, same
// shrink-toward-a-neutral-prior idea this project already uses for
// AR(1)'s phi: kurtosis_used = kurtosis_raw * n/(n+900). Sample kurtosis
// is a notoriously high-variance estimator at small n, so a single small
// sample's raw value can easily be mostly noise. Swept k from 0 (no
// shrinkage) up to 10000 and validated out-of-sample each time (Part 4,
// optimal_bins_regression.js): k=900 is a genuine interior minimum (a
// real U-shape, not "more shrinkage is always better"), cutting
// out-of-sample mean error further from 2.88 to 2.00 bins. Notably,
// TRAINING R² kept climbing all the way to k=10000 even as out-of-sample
// error got worse past k=900 -- picking k by training fit alone would
// have picked the wrong answer, which is exactly why this was validated
// out-of-sample instead.
//
// |Sample skewness| (sign doesn't matter -- a shape skewed either way
// should cost the same bin budget) was added next, with its OWN
// shrinkage constant (no reason to assume skewness needs the same amount
// of shrinkage as kurtosis just because they're both central moments) --
// swept and found k=600. Accepted on a STRICTER test than out-of-sample
// MAE alone: held-out log-likelihood (Gaussian residuals, sigma fixed
// from each candidate model's own held-out residuals, so no model could
// borrow another's sigma to look better). Adding skewness improved
// held-out log-likelihood from -100.67 to -94.16 (Part 5, same script) --
// a large, clearly real improvement, not a marginal one. A version with
// an extra sqrt(n)*skewness interaction term was also tried and came out
// very slightly worse (-94.21) than this simpler, interaction-free form,
// so the simpler one is what's used.
function recommendedHistogramBins(values, { fallback = 20 } = {}) {
  if (values.length < 15) return fallback; // too few to estimate reliably
  const sorted = [...values].sort((a, b) => a - b);
  const percentileOf = p => {
    const idx = p * (sorted.length - 1);
    const lo = Math.floor(idx), hi = Math.ceil(idx);
    return lo === hi ? sorted[lo] : sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
  };
  const lo = percentileOf(0.05), hi = percentileOf(0.95);
  const trimmed = values.filter(v => v >= lo && v <= hi);
  if (trimmed.length < 15) return fallback;

  const m = trimmed.reduce((a, v) => a + v, 0) / trimmed.length;
  const sd = Math.sqrt(trimmed.reduce((a, v) => a + (v - m) ** 2, 0) / trimmed.length);
  const n = trimmed.length;
  const rawKurtosis = sd > 0 ? trimmed.reduce((a, v) => a + ((v - m) / sd) ** 4, 0) / trimmed.length - 3 : 0;
  const rawSkewness = sd > 0 ? trimmed.reduce((a, v) => a + ((v - m) / sd) ** 3, 0) / trimmed.length : 0;
  const kurtosis = rawKurtosis * n / (n + 900); // shrink toward the Gaussian prior (0) -- see comment above
  const absSkewShrunk = Math.abs(rawSkewness) * n / (n + 600); // own shrinkage constant, separately validated
  const sqrtN = Math.sqrt(n);

  // Coefficients from optimal_bins_regression.js's Part 5 fit (kurtosis
  // k=900, skewness k=600), accepted on held-out log-likelihood.
  const a = -0.433706, b = 0.512906, c = 34.559888, d = -2.414417, e = -11.638164;
  const bins = a + b * sqrtN + c * kurtosis + d * sqrtN * kurtosis + e * absSkewShrunk;
  // Floor of 3, not 2: the training grid search itself never explored
  // fewer than 3 bins (minBins=3 in optimal_bins_regression.js), so this
  // formula was never validated to mean anything below that.
  return Math.max(3, Math.min(200, Math.round(bins)));
}

// Goes one step further than recommendedHistogramBins above: instead of
// PREDICTING a bin count from a formula trained on synthetic data, this
// directly runs the REAL search that formula was only ever trained to
// approximate (same method as findOptimalBins in
// optimal_bins_regression.js: trim to the 5th-95th percentile core, fit
// whichever of Gaussian/Laplace/Student-t chooseErrorDistribution picks
// for THAT core, then grid-search bin WIDTH by chi-square goodness-of-fit
// against it) -- an exact answer for the dataset on hand, not an
// approximation learned from other, synthetic data.
//
// Fits the distribution on the trimmed CORE, not the full data -- this
// matters, and isn't just mirroring the training script out of habit: a
// first version of this function reused whatever distribution fit the
// histogram's OVERLAY already had (fit on the full, untrimmed data, same
// as every other overlay fit in this project). That full-data fit's
// sigma/scale is measurably inflated by the same far tail points search
// should properly ignore (confirmed directly: 9.94 vs 7.82 on one 2000-
// point Gaussian test case -- a ~27% difference) -- a few genuinely
// far-out points widen the fitted curve just enough that almost every bin
// near those edges reads as "too sparse to trust" (expected < 5) long
// before the bins covering the dense middle do, which crashed the whole
// search down to single-digit bin counts even for clean, mostly-Gaussian
// data. Refitting on the core avoids that: the core's own fit is a
// tighter, truer description of its own shape, so the chi-square search
// run against it doesn't get spuriously poisoned by the very outliers it
// was never trying to bin finely in the first place.
//
// Searches bin WIDTH on that core, not bin COUNT on the full range, then
// applies that one winning width across the full range to get the bin
// count the chart actually renders (drawHistogram always spans full
// min-max) -- mirroring what classic rules (Scott/Freedman-Diaconis)
// already do by construction: pick a width from the reliable part of the
// data, then just tile the whole range with it.
//
// GATES on the winning width's own goodness-of-fit before trusting it,
// which is what makes this noise-robust -- found the hard way. Tested
// under 5% added noise (simulating real-world x/y measurement error)
// against the CLEAN data's own true distribution, a first version (no
// gate) lost to the plain formula above at n>=1000 with heavy tails
// (confirmed: n=1000 Laplace, formula's chi-square=0.98 vs this search's
// 1.87). The cause wasn't bin width specifically -- it traced back to
// chooseErrorDistribution itself sometimes picking a MEDIOCRE distribution
// for the noisy core (confirmed directly: for that Laplace case, it fit
// "Gaussian" by BIC, but every bin count from 3 up to the sparsity floor
// scored reduced chi-square between 3.4 and 17.5 -- NEVER close to the ~1
// a genuinely correct fit should hover around at any valid resolution).
// Once the underlying fit is that mediocre, tiling its winning width out
// across the full range just magnifies the mismatch into many more bins,
// which is exactly backwards. The fix: after finding the best-scoring
// candidate, check whether that score is even statistically consistent
// with a correct fit (chiSquareUpperCritical's Wilson-Hilferty-based
// critical value at alpha=0.10) -- if not, no candidate width here was
// trustworthy, so defer entirely to the formula rather than confidently
// tiling a bad fit onto the chart.
//
// Binary-searches a sorted copy of the core to count each candidate's
// bars in O(bins*log n), and computes the distribution's integral ONCE
// (it doesn't depend on bin count, only each candidate's bin width does)
// rather than redoing a 300-step numeric integral per candidate -- matters
// once a dataset reaches tens of thousands of rows, where the difference
// is instant versus a multi-second freeze on a single click.
//
// Returns null (caller should fall back to recommendedHistogramBins above)
// when there's too little data (<15, or <15 left in the trimmed core), no
// distribution fit was possible, every candidate core bin count is too
// sparse for chi-square to mean anything even at the floor of 3 bins, or
// the best candidate still fails the goodness-of-fit gate above.
function findOptimalHistogramBins(values, { minBins = 3, maxCoreBins = 200, maxTotalBins = 500 } = {}) {
  const n = values.length;
  if (n < 15) return null;

  const fullSorted = [...values].sort((a, b) => a - b);
  const fullMin = fullSorted[0], fullMax = fullSorted[n - 1];
  const fullRange = (fullMax - fullMin) || 1;

  // 5th-95th percentile core -- same percentile-by-rank trim used
  // elsewhere in this file (NOT a symmetric MAD fence, which was found
  // wrong for skewed data -- see recommendedHistogramBins's comment).
  const percentileOf = p => {
    const idx = p * (fullSorted.length - 1);
    const lo = Math.floor(idx), hi = Math.ceil(idx);
    return lo === hi ? fullSorted[lo] : fullSorted[lo] + (fullSorted[hi] - fullSorted[lo]) * (idx - lo);
  };
  const loP = percentileOf(0.05), hiP = percentileOf(0.95);
  const core = fullSorted.filter(v => v >= loP && v <= hiP); // already sorted, since fullSorted was
  if (core.length < 15) return null;
  const coreMin = core[0], coreMax = core[core.length - 1];
  const coreRange = (coreMax - coreMin) || 1;

  const coreMean = core.reduce((a, v) => a + v, 0) / core.length;
  const chosen = chooseErrorDistribution(core.map(v => v - coreMean));
  if (!chosen) return null;
  const { name: distName, params: distParams, k: distK } = chosen.best;

  let shapeFn = null;
  if (distName === 'Gaussian') { const { sigma } = distParams; shapeFn = d => Math.exp(-0.5 * (d / sigma) ** 2); }
  else if (distName === 'Laplace') { const { b } = distParams; shapeFn = d => Math.exp(-Math.abs(d) / b); }
  else if (distName === 'Student-t') { const { sigma, nu } = distParams; shapeFn = d => Math.pow(1 + (d * d) / (nu * sigma * sigma), -(nu + 1) / 2); }
  if (!shapeFn) return null;

  const STEPS = 300, dx = coreRange / STEPS;
  let area = 0;
  for (let s = 0; s <= STEPS; s++) {
    const v = coreMin + s * dx;
    const w = (s === 0 || s === STEPS) ? 0.5 : 1; // trapezoidal rule
    area += shapeFn(v - coreMean) * w * dx;
  }
  if (area <= 0) return null;

  // Index of the first core value >= v -- avoids rescanning the whole
  // core per candidate bin count the way a fresh counts-array pass would.
  const countBelow = v => {
    let lo = 0, hi = core.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (core[mid] < v) lo = mid + 1; else hi = mid; }
    return lo;
  };

  // Picks the GLOBAL LOWEST reduced chi-square among candidates with
  // enough degrees of freedom for that score to mean anything (df >=
  // MIN_GATE_DF), then gates ONLY that single winner before trusting it --
  // not a step-by-step walk that requires every candidate along the way
  // to individually pass. A sequential walk (reject at the first
  // candidate whose score exceeds a textbook per-step critical value) was
  // tried first and rejected: requiring dozens of consecutive per-bin-
  // count tests to all independently pass even a lenient per-step test
  // compounds to a MUCH stricter effective standard (0.9^30 is under 5%)
  // -- confirmed directly, it made the search fall back to the formula on
  // 9-10 of 10 replications even on clean, noise-free synthetic data with
  // no model misspecification at all. One gate check on one chosen
  // candidate doesn't have that compounding problem.
  //
  // The df floor below exists for a different, narrower reason: without
  // it, a very coarse, low-power candidate (e.g. bins=3, df=1) can
  // trivially win the global minimum simply because so few bins barely
  // constrains the fit at all, regardless of whether the distribution fit
  // is actually any good (confirmed directly: one noisy n=1000 Laplace
  // case picked bins=3 over bins=16-22's genuinely better scores purely
  // for this reason, and tiled out, that pick scored 9.9 against the
  // clean reference -- nearly 8x worse than the formula's 1.25).
  // Excluding low-df candidates from winning at all closes that gap.
  const MIN_GATE_DF = 2;
  const cappedMax = Math.min(maxCoreBins, Math.floor(core.length / 2));
  let best = null;
  for (let bins = minBins; bins <= cappedMax; bins++) {
    const binWidth = coreRange / bins;
    const scale = (core.length * binWidth) / area;
    let chiSq = 0, invalid = false, prevCount = 0;
    for (let i = 0; i < bins; i++) {
      const edge = i === bins - 1 ? core.length : countBelow(coreMin + (i + 1) * binWidth);
      const observed = edge - prevCount;
      prevCount = edge;
      const v = coreMin + (i + 0.5) * binWidth;
      const expected = shapeFn(v - coreMean) * scale;
      if (expected < 5) { invalid = true; break; } // too sparse for chi-square to mean anything at this bin count
      chiSq += (observed - expected) ** 2 / expected;
    }
    if (invalid) break; // once too sparse, every larger bin count will be too -- stop searching
    const df = bins - distK - 1;
    if (df < MIN_GATE_DF) continue; // too little power at this resolution for its score to mean anything -- not eligible to win
    const reduced = chiSq / df; // reduced chi-square: comparable across different bin counts, unlike raw chi-square
    if (!best || reduced < best.score) best = { bins, binWidth, score: reduced };
  }
  if (!best) return null; // no candidate ever reached enough degrees of freedom to be trustworthy

  // One gate check on the single winner, against an EMPIRICALLY
  // calibrated threshold -- not the textbook chi-square critical value
  // (tried first, rejected): that assumes a correctly-specified,
  // untruncated MLE fit, but this search deliberately fits the
  // distribution AFTER percentile-trimming the core (see this function's
  // other comments for why), and an ordinary MLE on a trimmed remainder
  // is itself a biased estimator of that remainder's own spread -- it
  // doesn't correct for having removed the tails first. That bias is real
  // and systematic, not a bug to fix here: calibrated directly (several
  // hundred genuinely correctly-specified synthetic cases, Gaussian/
  // Laplace/Student-t(5), n=100-3000), this search's own best-achievable
  // reduced chi-square on truly clean, matching data has a MEDIAN around
  // 1.7-2.2 (not the textbook ~1) and a p99 around 3.8-4.2 depending on n
  // -- so a gate built on the textbook ~1 expectation rejects the vast
  // majority of genuinely good fits as "too poor," which is exactly what
  // happened when this was first tried (fell back to the formula on clean
  // data almost every time). GATE_THRESHOLD below sits just above that
  // calibration's p99 across all tested n -- loose enough to pass nearly
  // all genuinely matching data, tight enough to still catch the real
  // misfit case that motivated this gate in the first place (that case's
  // best score was 4.4).
  const GATE_THRESHOLD = 4.2;
  if (best.score > GATE_THRESHOLD) return null;

  // Tile the FULL range with the winning width from the reliable core --
  // this is what makes the returned count line up with what drawHistogram
  // actually renders (always over the full min-max), not just the core.
  const totalBins = Math.round(fullRange / best.binWidth);
  return { bins: Math.max(minBins, Math.min(maxTotalBins, totalBins)), distName };
}

// A handful of fits below (RANSAC, Theil-Sen on large datasets, Least
// Median/Trimmed Squares, trimmed exponential) sample random point pairs
// instead of checking every one. They used the browser's own Math.random(),
// which is NOT seeded — so calling the exact same fit on the exact same
// data twice could pick a different winner each time (confirmed: RANSAC
// picked a different model and a check R² of 0.042 vs -0.198 on the same
// dataset across two runs). mulberry32 is a small, fast, deterministic PRNG
// — seeding it with a fixed constant makes every one of these fits a pure
// function of its inputs again: same data in, same result out, every time.
function createSeededRandom(seed) {
  let state = seed >>> 0;
  return function random() {
    state |= 0;
    state = (state + 0x6D2B79F5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const RNG_SEED = 0x5eed1234;

function solveLinearSystem(A, b) {
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let row = col + 1; row < n; row++) {
      if (Math.abs(M[row][col]) > Math.abs(M[pivot][col])) pivot = row;
    }
    [M[col], M[pivot]] = [M[pivot], M[col]];
    if (Math.abs(M[col][col]) < 1e-12) throw new Error('Could not solve — data may be degenerate (e.g. all the same X value).');

    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const factor = M[row][col] / M[col][col];
      for (let k = col; k <= n; k++) M[row][k] -= factor * M[col][k];
    }
  }

  return M.map((row, i) => row[n] / row[i]);
}

// A^-1, by solving A*x = e_j (the j-th column of the identity matrix) for
// each j with the Gaussian elimination above — reuses solveLinearSystem
// rather than a separate Gauss-Jordan implementation. Only ever called on
// small matrices (one row/column per fitted parameter, so 2-5 in almost
// every model here), so re-solving from scratch per column is cheap.
function invertMatrix(A) {
  const n = A.length;
  const inv = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let col = 0; col < n; col++) {
    const e = new Array(n).fill(0);
    e[col] = 1;
    const x = solveLinearSystem(A, e);
    for (let row = 0; row < n; row++) inv[row][col] = x[row];
  }
  return inv;
}

// --- Student's t distribution (for exact OLS confidence intervals) ---
// Standard Numerical-Recipes-style implementation: log-gamma via Lanczos,
// then the regularized incomplete beta function via its continued-fraction
// expansion, which gives the t-distribution's CDF directly (the textbook
// identity P(T<=t) = 1 - 0.5*I_x(df/2, 1/2), x = df/(df+t^2), for t>0, and
// the mirror image for t<0). There's no closed-form inverse, so the
// critical value for a given confidence level is found by bisection on
// that CDF — cheap, since it converges to double precision in ~60 steps
// and this only ever runs once per fit, not once per bootstrap resample.
function logGamma(x) {
  const cof = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
  let y = x, tmp = x + 5.5;
  tmp -= (x + 0.5) * Math.log(tmp);
  let ser = 1.000000000190015;
  for (let j = 0; j < 6; j++) { y += 1; ser += cof[j] / y; }
  return -tmp + Math.log(2.5066282746310005 * ser / x);
}

function betaContinuedFraction(x, a, b) {
  const MAXIT = 200, EPS = 3e-14, FPMIN = 1e-300;
  const qab = a + b, qap = a + 1, qam = a - 1;
  let c = 1, d = 1 - qab * x / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= MAXIT; m++) {
    const m2 = 2 * m;
    let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    h *= d * c;
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return h;
}

function regularizedIncompleteBeta(x, a, b) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  return x < (a + 1) / (a + b + 2)
    ? bt * betaContinuedFraction(x, a, b) / a
    : 1 - bt * betaContinuedFraction(1 - x, b, a) / b;
}

function studentTCDF(t, df) {
  const x = df / (df + t * t);
  const ib = regularizedIncompleteBeta(x, df / 2, 0.5);
  return t > 0 ? 1 - 0.5 * ib : 0.5 * ib;
}

function studentTInverseCDF(p, df) {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  if (p === 0.5) return 0;
  let lo = -1000, hi = 1000;
  for (let i = 0; i < 100; i++) {
    const mid = (lo + hi) / 2;
    if (studentTCDF(mid, df) < p) lo = mid; else hi = mid;
  }
  return (lo + hi) / 2;
}

// The exact, closed-form confidence interval for ordinary-least-squares
// coefficients: CI = estimate +/- t(df, 1-alpha/2) * SE, where SE comes
// from the residual variance and the normal-equations matrix A = X^T*X
// (every OLS fit in this file already builds A to solve for its
// coefficients in the first place — this just reuses it instead of
// rebuilding the design matrix). "Exact" under the standard OLS assumption
// of normally-distributed errors; still the standard, well-established
// approximation otherwise. Unlike bootstrapParameterCI, this is a single
// matrix inversion — no resampling, no iteration count to tune, and it's
// deterministic (no seed).
function olsParameterCI(A, ssRes, n, coeffs, confidence = 0.95, T = null) {
  const p = A.length;
  const df = n - p;
  // Need at least 1 residual degree of freedom for a residual variance to
  // exist at all — a model with as many parameters as data points has
  // nothing left over to estimate uncertainty from.
  if (df < 1) return null;
  const s2 = Math.max(0, ssRes) / df;
  let Ainv = invertMatrix(A);
  // T (optional): the fit was solved in a different basis (see fitPolynomial's X shift). Coefficients in the
  // reported basis are T * (solved coefficients), so their covariance is T * cov * T^T.
  if (T) Ainv = T.map(ti => T.map(tj => { let sum = 0; for (let k = 0; k < p; k++) for (let l = 0; l < p; l++) sum += ti[k] * Ainv[k][l] * tj[l]; return sum; }));
  const tCritical = studentTInverseCDF(1 - (1 - confidence) / 2, df);
  const coeffs_ = coeffs.map((c, j) => {
    const se = Math.sqrt(Math.max(0, s2 * Ainv[j][j]));
    // t-test, H0: "this coefficient is really 0" — same estimate/se this CI
    // already computed, just read the other way. Two-tailed, using the
    // exact same Student-t distribution (and the same df) the CI's own
    // tCritical comes from, so the two always agree: p < 0.05 here iff 0
    // falls outside the 95% CI above.
    const t = se > 0 ? c / se : (c === 0 ? 0 : Infinity);
    const pValue = se > 0 ? 2 * (1 - studentTCDF(Math.abs(t), df)) : (c === 0 ? 1 : 0);
    return { estimate: c, se, lower: c - tCritical * se, upper: c + tCritical * se, t, pValue };
  });
  // "coeffs" (not coeffCIs) to match bootstrapParameterCI's result shape —
  // formatParameterCIs renders both the same way regardless of which one
  // produced them.
  return { exact: true, df, tCritical, params: {}, coeffs: coeffs_ };
}

// F-distribution CDF, via the same regularized-incomplete-beta relationship
// Student's t CDF above already uses: P(F <= f) =
// I_{d1*f/(d1*f+d2)}(d1/2, d2/2). No new numerical machinery needed — this
// is just a different way of reading the same beta function.
function fDistributionCDF(f, d1, d2) {
  if (f <= 0) return 0;
  const x = (d1 * f) / (d1 * f + d2);
  return regularizedIncompleteBeta(x, d1 / 2, d2 / 2);
}

// Overall F-test for a fitted model: H0 is "none of the predictors help at
// all — this model does no better than always predicting the mean".
// Compares the fitted model's SSE against the intercept-only baseline's SSE
// (= SST), the textbook F = ((SST-SSE)/p) / (SSE/(n-p-1)), generalized to
// whatever predictedYs/p a caller hands in — same formula whether that's a
// straight line (p=1), a polynomial (p=degree), or a multi-variable fit (p
// = number of X columns). This is the model-level complement to the
// per-coefficient t-tests above: a model can have one "significant"
// coefficient and still fail this, or vice versa, when predictors are
// correlated with each other.
function overallFTest(ys, predictedYs, p, weights = null) {
  const n = ys.length;
  const w = weights || new Array(n).fill(1);
  const wSum = w.reduce((s, v) => s + v, 0);
  const yMean = ys.reduce((s, y, i) => s + w[i] * y, 0) / wSum;
  let sse = 0, sst = 0;
  for (let i = 0; i < n; i++) { sse += w[i] * (ys[i] - predictedYs[i]) ** 2; sst += w[i] * (ys[i] - yMean) ** 2; }
  const df1 = p, df2 = n - p - 1;
  if (df2 < 1 || sse <= 0 || sst <= sse) return null;
  const F = ((sst - sse) / df1) / (sse / df2);
  if (!isFinite(F) || F < 0) return null;
  const pValue = 1 - fDistributionCDF(F, df1, df2);
  return { F, df1, df2, pValue };
}

// Fits y = c0 + c1*x + c2*x^2 + ... + cDegree*x^degree
//
// `weights` (optional, one per point) turns this into Weighted Least
// Squares: every normal-equations entry and every squared residual gets
// scaled by that point's weight before summing, same as replacing a point
// of weight 5 with 5 identical copies of it. Omitting weights (or passing
// all 1s) reproduces plain OLS exactly — every sum below is just the
// unweighted sum in that case. Typical sources for the weight: sample size
// (more observations behind a point = more precision = more weight, so
// weight = n) or measurement error (weight = 1/error^2, the standard
// inverse-variance convention — a point with twice the uncertainty gets a
// quarter the say).
// When X sits far from zero compared with its own spread (years like 2020, timestamps like 1.7e9), the powers
// x^0..x^(2*degree) differ by dozens of orders of magnitude and the normal equations lose most or all of their
// digits -- e.g. a plain line through X = 1.7e9 + 1..60 came out 80% of the data's spread off. Solving in
// x - mean(x) is the same least-squares fit with none of that. The shift only engages when |mean| exceeds
// POLY_SHIFT_RATIO x the X range, so ordinary data takes exactly the old path, bit for bit. The coefficients
// and their intervals are still REPORTED for plain x (converted back below), since many callers read them.
const POLY_SHIFT_RATIO = 10;
function fitPolynomial(xs, ys, degree, weights = null) {
  const n = xs.length;
  const w = weights || new Array(n).fill(1);
  const terms = degree + 1;
  let xMin = Infinity, xMax = -Infinity, xSum = 0;
  for (let i = 0; i < n; i++) { if (xs[i] < xMin) xMin = xs[i]; if (xs[i] > xMax) xMax = xs[i]; xSum += xs[i]; }
  const shift = (xMax > xMin && Math.abs(xSum / n) > POLY_SHIFT_RATIO * (xMax - xMin)) ? xSum / n : 0;

  const A = Array.from({ length: terms }, () => new Array(terms).fill(0));
  const b = new Array(terms).fill(0);

  for (let i = 0; i < n; i++) {
    const powers = [1];
    for (let p = 1; p <= degree * 2; p++) powers.push(powers[p - 1] * (xs[i] - shift));
    for (let r = 0; r < terms; r++) {
      for (let c = 0; c < terms; c++) A[r][c] += w[i] * powers[r + c];
      b[r] += w[i] * powers[r] * ys[i];
    }
  }

  const solved = solveLinearSystem(A, b);
  // Back to plain-x coefficients: c_j = sum_k solved_k * C(k,j) * (-shift)^(k-j)  (T below is that linear map).
  let T = null, coeffs = solved;
  if (shift !== 0) {
    const binom = (k, j) => { let r = 1; for (let t = 1; t <= j; t++) r = r * (k - t + 1) / t; return r; };
    T = Array.from({ length: terms }, (_, j) => Array.from({ length: terms }, (_, k) => (k >= j ? binom(k, j) * Math.pow(-shift, k - j) : 0)));
    coeffs = T.map(row => row.reduce((sum, t, k) => sum + t * solved[k], 0));
  }

  const predict = shift === 0
    ? x => coeffs.reduce((sum, c, p) => sum + c * Math.pow(x, p), 0)
    : x => solved.reduce((sum, c, p) => sum + c * Math.pow(x - shift, p), 0);

  const r2 = computeR2Weighted(xs, ys, predict, w);
  let ssRes = 0;
  for (let i = 0; i < n; i++) ssRes += w[i] * (ys[i] - predict(xs[i])) ** 2;

  // A is already X^T*W*X (that's exactly what the double loop above built,
  // one normal-equations entry at a time) — olsParameterCI reuses it
  // directly rather than reconstructing a design matrix from scratch. The
  // same formula (s^2 = weighted ssRes / df, Var(coeffs) = s^2 * A^-1) is
  // the standard WLS parameter covariance whenever weights are proportional
  // to 1/variance, so nothing in olsParameterCI itself needs to change.
  const ci = olsParameterCI(A, ssRes, n, coeffs, 0.95, T);

  return { degree, coeffs, r2, predict, ci };
}

// Number formatting for equations/parameters. Ordinary values keep the old
// 4-decimal look; a value that would round to 0.0000 (e.g. a slope of 3.7e-5
// when X is in the millions) is shown with 4 significant digits in scientific
// notation instead, so a tiny-but-real coefficient isn't printed as zero.
function fmtCoef(v) {
  if (typeof v !== 'number' || !Number.isFinite(v)) return String(v);
  if (v === 0 || Math.abs(v) >= 1e-3) return v.toFixed(4);
  return v.toPrecision(4);
}

function formatEquation(coeffs) {
  return coeffs
    .map((c, p) => {
      const rounded = fmtCoef(c);
      if (p === 0) return rounded;
      if (p === 1) return `${rounded}*x`;
      return `${rounded}*x^${p}`;
    })
    .reverse()
    .join(' + ')
    .replace(/\+ -/g, '- ');
}

// Usual bend of a quadratic across datasets/data.txt, unitless: c2 * (x range)^2 / sd(y). Pulls a
// hand-picked quadratic toward it (mostly matters with few rows or noisy data). Not used by Auto: it did
// not help there (quad_prior_test.js).
const BEND_PRIOR = { mean: -0.20, spread: 4.30 };

function withBendPrior(fit, xs, ys) {
  const n = xs.length, mx = xs.reduce((s, v) => s + v, 0) / n, my = ys.reduce((s, v) => s + v, 0) / n;
  const w = Math.max(...xs) - Math.min(...xs), sy = Math.sqrt(ys.reduce((s, v) => s + (v - my) ** 2, 0) / n);
  if (!(w > 0 && sy > 0 && n > 3)) return fit;
  const u = xs.map(x => (x - mx) / w), u2 = u.map(v => v * v), m2 = u2.reduce((s, v) => s + v, 0) / n;
  const suu = u.reduce((s, v) => s + v * v, 0), slope2 = u.reduce((s, v, i) => s + v * (u2[i] - m2), 0) / suu;
  const q = u2.map((v, i) => v - m2 - slope2 * u[i]), sqq = q.reduce((s, v) => s + v * v, 0);
  if (!(sqq > 1e-12)) return fit;
  const c2 = fit.coeffs[2] * w * w, sse = xs.reduce((s, x, i) => s + (ys[i] - fit.predict(x)) ** 2, 0);
  const noise = Math.max(sse / (n - 3), 1e-12 * sy * sy) / (sqq * sy * sy), priorVar = BEND_PRIOR.spread ** 2;
  const g = (c2 / sy / noise + BEND_PRIOR.mean / priorVar) / (1 / noise + 1 / priorVar), a2 = g * sy;
  const rest = ys.map((y, i) => y - a2 * u2[i]), mr = rest.reduce((s, v) => s + v, 0) / n;
  const a1 = u.reduce((s, v, i) => s + v * (rest[i] - mr), 0) / suu, a0 = mr;
  const predict = x => { const t = (x - mx) / w; return a0 + a1 * t + a2 * t * t; };
  const coeffs = [a0 - a1 * mx / w + a2 * mx * mx / (w * w), a1 / w - 2 * a2 * mx / (w * w), a2 / (w * w)];
  return { ...fit, coeffs, predict, ci: null, r2: computeR2(xs, ys, predict), bendPrior: true };
}

// Tries degrees 1..maxDegree and returns the fit with the best R²,
// unless a specific degree is requested.
function runRegression(xs, ys, { degree = null, maxDegree = 3, weights = null } = {}) {
  if (xs.length !== ys.length) throw new Error('X and Y must have the same number of values.');
  if (xs.length < 2) throw new Error('Need at least 2 data points.');

  if (degree !== null) {
    if (xs.length < degree + 1) throw new Error(`Need at least ${degree + 1} points to fit a degree-${degree} curve.`);
    return fitPolynomial(xs, ys, degree, weights);
  }

  let best = null;
  for (let d = 1; d <= Math.min(maxDegree, xs.length - 1); d++) {
    const fit = fitPolynomial(xs, ys, d, weights);
    if (!best || fit.r2 > best.r2 + 0.001) best = fit; // require a real improvement, not noise
  }
  return best;
}

// Fits y = a*x — a straight line forced through the origin (no intercept
// term). Different from the regular linear fit whenever the data doesn't
// actually cross zero at x=0 — this is for when you specifically want that
// constraint (e.g. "zero input must mean zero output").
function fitProportional(xs, ys, weights = null) {
  const w = weights || new Array(xs.length).fill(1);
  let sxy = 0, sxx = 0;
  for (let i = 0; i < xs.length; i++) { sxy += w[i] * xs[i] * ys[i]; sxx += w[i] * xs[i] * xs[i]; }
  if (sxx === 0) throw new Error('Proportional fit needs at least one nonzero X value.');
  const a = sxy / sxx;
  const predict = x => a * x;
  let ssRes = 0;
  for (let i = 0; i < xs.length; i++) ssRes += w[i] * (ys[i] - a * xs[i]) ** 2;
  const ci = olsParameterCI([[sxx]], ssRes, xs.length, [a]);
  return { type: 'proportional', a, r2: computeR2Weighted(xs, ys, predict, w), predict, ci };
}

function formatProportionalEquation({ a }) {
  return `${fmtCoef(a)}*x`;
}

// Fits y = a / (1 + e^(-(b*x + c))) — an S-shaped logistic growth curve.
// For any trial slope b and shift c, the best height a has a closed form
// (a = sum(s*y) / sum(s*s), s = the unit S-curve at each x), so only (b, c)
// are searched: a grid of 70 starting points, then Nelder-Mead polishing from
// the 4 best. This replaced plain gradient descent on all three parameters,
// which stopped far from the least-squares optimum on most real datasets
// (R² better on 83 of 109, worse on none; e.g. 0.64 -> 1.00 on "Plies vs
// Perft") and was ~3x slower. The `iters` / `lr` options are still accepted
// (callers pass them) but no longer needed. X and Y are normalized first so
// b and c live on a small, comparable scale.
function fitLogisticCurve(xs, ys, options = {}) {
  const n = xs.length;
  if (n < 3) throw new Error('Need at least 3 data points to fit an S-curve.');

  const mean = arr => arr.reduce((s, v) => s + v, 0) / arr.length;
  const xMean = mean(xs);
  const xStd = Math.sqrt(mean(xs.map(x => (x - xMean) ** 2))) || 1;
  const xn = xs.map(x => (x - xMean) / xStd);

  const yScale = arrayMax(ys.map(Math.abs)) || 1;
  const yn = ys.map(y => y / yScale);
  const LIMIT = 60;                       // |b|, |c| beyond this is a step function anyway

  const sigma = z => 1 / (1 + Math.exp(-Math.max(-50, Math.min(50, z))));
  const sse = (b, c) => {
    if (Math.abs(b) > LIMIT || Math.abs(c) > LIMIT) return Infinity;
    let sy = 0, ss = 0, yy = 0;
    for (let i = 0; i < n; i++) { const s = sigma(b * xn[i] + c); sy += s * yn[i]; ss += s * s; yy += yn[i] * yn[i]; }
    return ss > 1e-12 ? yy - sy * sy / ss : Infinity;
  };

  const starts = [];
  for (const b of [-8, -4, -2, -1, -0.4, 0.4, 1, 2, 4, 8]) for (const c of [-4, -2, -0.7, 0, 0.7, 2, 4]) starts.push({ b, c, f: sse(b, c) });
  starts.sort((p, q) => p.f - q.f);

  let best = null;
  for (const st of starts.slice(0, 4)) {
    let S = [[st.b, st.c], [st.b + 0.5, st.c], [st.b, st.c + 0.5]].map(p => ({ p, f: sse(p[0], p[1]) }));
    for (let it = 0; it < 120; it++) {
      S.sort((u, v) => u.f - v.f);
      const cen = [(S[0].p[0] + S[1].p[0]) / 2, (S[0].p[1] + S[1].p[1]) / 2], w = S[2];
      const r = [2 * cen[0] - w.p[0], 2 * cen[1] - w.p[1]], fr = sse(r[0], r[1]);
      if (fr < S[0].f) {
        const e = [3 * cen[0] - 2 * w.p[0], 3 * cen[1] - 2 * w.p[1]], fe = sse(e[0], e[1]);
        S[2] = fe < fr ? { p: e, f: fe } : { p: r, f: fr };
      } else if (fr < S[1].f) {
        S[2] = { p: r, f: fr };
      } else {
        const co = [(cen[0] + w.p[0]) / 2, (cen[1] + w.p[1]) / 2], fc = sse(co[0], co[1]);
        if (fc < w.f) S[2] = { p: co, f: fc };
        else S = [S[0], ...[S[1], S[2]].map(u => { const q = [(S[0].p[0] + u.p[0]) / 2, (S[0].p[1] + u.p[1]) / 2]; return { p: q, f: sse(q[0], q[1]) }; })];
      }
    }
    S.sort((u, v) => u.f - v.f);
    if (!best || S[0].f < best.f) best = { b: S[0].p[0], c: S[0].p[1], f: S[0].f };
  }
  if (!best || !Number.isFinite(best.f)) {
    throw new Error('The S-curve fit did not converge — this data may not follow a logistic shape.');
  }

  let sy = 0, ss = 0;
  for (let i = 0; i < n; i++) { const s = sigma(best.b * xn[i] + best.c); sy += s * yn[i]; ss += s * s; }
  const a = sy / ss;

  // Undo the x/y normalization to get parameters in the original data's units.
  const finalA = a * yScale;
  const finalB = best.b / xStd;
  const finalC = best.c - (best.b * xMean) / xStd;

  const predict = x => finalA / (1 + Math.exp(-(finalB * x + finalC)));

  const yMean = mean(ys);
  let ssRes = 0, ssTot = 0;
  for (let i = 0; i < n; i++) {
    ssRes += (ys[i] - predict(xs[i])) ** 2;
    ssTot += (ys[i] - yMean) ** 2;
  }
  const r2 = ssTot === 0 ? 1 : 1 - ssRes / ssTot;

  return { type: 'logistic-curve', a: finalA, b: finalB, c: finalC, r2, predict };
}

function formatLogisticEquation({ a, b, c }) {
  const sign = c >= 0 ? '+' : '-';
  return `${fmtCoef(a)} / (1 + e^(-(${fmtCoef(b)}*x ${sign} ${fmtCoef(Math.abs(c))})))`;
}

// Average log-loss (binary cross-entropy) of a predict(x) function against
// actual Y values — Y can be any fraction in [0,1] (a draw scored 0.5 is a
// perfectly valid soft label), not just exact 0/1. Predictions are clamped
// away from the exact 0/1 boundary since log(0) is -Infinity — an
// unclamped model that ever predicts a hard 0 or 1 and is wrong would
// otherwise blow the whole score up to Infinity.
function logLoss(xs, ys, predict) {
  const eps = 1e-9;
  let total = 0;
  for (let i = 0; i < xs.length; i++) {
    const p = Math.min(1 - eps, Math.max(eps, predict(xs[i])));
    total += -(ys[i] * Math.log(p) + (1 - ys[i]) * Math.log(1 - p));
  }
  return total / xs.length;
}

// Fits y = 1 / (1 + e^(-(b*x + c))) — the S-curve with its ceiling fixed to
// 1 (a genuine 0-1 probability, never an amplitude that could drift above 1
// on new data) — by directly minimizing log-loss via gradient descent
// (this is exactly textbook logistic regression), rather than the
// least-squares fit fitLogisticCurve uses. Only makes sense, and is only
// offered in the UI, when Y is entirely within [0,1] — a win/draw/loss
// chess result (1/0.5/0) is the motivating case, and log-loss handles a
// 0.5 "soft" label as a first-class value, not a rounding compromise.
function fitLogisticProbability(xs, ys, { iters = 8000, lr = 0.3 } = {}) {
  const n = xs.length;
  if (n < 3) throw new Error('Need at least 3 data points to fit an S-curve.');
  if (ys.some(y => y < 0 || y > 1)) {
    throw new Error('Log-loss fitting needs every Y value between 0 and 1.');
  }

  const mean = arr => arr.reduce((s, v) => s + v, 0) / arr.length;
  const xMean = mean(xs);
  const xStd = Math.sqrt(mean(xs.map(x => (x - xMean) ** 2))) || 1;
  const xn = xs.map(x => (x - xMean) / xStd);

  const sigma = z => 1 / (1 + Math.exp(-Math.max(-50, Math.min(50, z))));

  let b = 0, c = 0;
  for (let it = 0; it < iters; it++) {
    let gb = 0, gc = 0;
    for (let i = 0; i < n; i++) {
      // Gradient of average log-loss w.r.t. z = b*x + c simplifies to
      // (predicted probability - actual label) — the classic logistic
      // regression gradient, no chain-rule mess like the least-squares
      // fit above needs.
      const err = sigma(b * xn[i] + c) - ys[i];
      gb += err * xn[i];
      gc += err;
    }
    b -= lr * (gb / n);
    c -= lr * (gc / n);
    if (!Number.isFinite(b) || !Number.isFinite(c)) {
      throw new Error('The log-loss S-curve fit did not converge — this data may not follow a logistic shape.');
    }
  }

  const finalB = b / xStd;
  const finalC = c - (b * xMean) / xStd;
  const predict = x => sigma(finalB * x + finalC);

  return { type: 'logistic-probability', a: 1, b: finalB, c: finalC, logLoss: logLoss(xs, ys, predict), r2: computeR2(xs, ys, predict), predict };
}

// Skill score for the log-loss S-curve, from the fit on ALL rows. raw = 1 - model's error / error of always
// guessing the average. Error = total log-loss, minus the part no prediction can avoid (only nonzero for
// in-between values such as a 0.5 draw). raw leans high on small data.
// lower = a 95% lower bound on the true skill. The fit's gain over the average is first shrunk toward zero
// (z = 3 on its square-root scale), then 3.57 x spread x (1 + 30 / rows) is taken off; spread is 1 for pure
// 0/1 results, smaller with draws. Sized on simulated data (15-500 rows) so every group of row count and
// trend strength had the truth at or above it at least 95% of the time; on public datasets (15-100 rows)
// about 97%. It is very low on small data.
function computeLogLossSkill(ys, predict) {
  const n = ys.length;
  if (n < 15) return null; // not tested below 15 rows
  const ybar = ys.reduce((s, v) => s + v, 0) / n;
  const loss = (y, p) => { const q = Math.max(1e-12, Math.min(1 - 1e-12, p)); return -(y * Math.log(q) + (1 - y) * Math.log(1 - q)); };
  let model = 0, base = 0, variance = 0;
  ys.forEach((y, i) => {
    const unavoidable = y > 0 && y < 1 ? loss(y, y) : 0;
    model += loss(y, predict(i)) - unavoidable;
    base += loss(y, ybar) - unavoidable;
    variance += (y - ybar) ** 2 / n;
  });
  if (!(base > 1e-9)) return null; // every Y the same: nothing to beat
  const spread = variance / (ybar * (1 - ybar));
  const gain = Math.max(0, base - model);
  const kept = spread * 0.5 * Math.max(0, Math.sqrt(2 * gain / spread) - 3) ** 2;
  return { raw: 1 - model / base, lower: (kept - 3.57 * spread * (1 + 30 / n)) / base };
}

// Multinomial logistic regression (softmax regression): generalizes
// fitLogisticProbability above from a SINGLE probability (treating
// win/draw/loss as one "expected score" curve, which conflates win and
// draw probability into one number) to K separate, independently-shaped
// probability curves, one per outcome class. This is the genuinely
// different thing a true 3-class model can do that a 1-curve "expected
// score" fit structurally can't: chess theory says draw probability isn't
// monotonic in rating difference (it PEAKS between closely-matched
// players and falls off toward both lopsided extremes), a shape a single
// sigmoid has no way to represent even in principle, no matter how it's
// tuned -- a sigmoid is monotonic by construction.
//
// Standard softmax-regression setup: K classes get K sets of (weight,
// bias), but only K-1 are actually free -- the K-th class's logit is
// pinned at 0 (classes[K-1] is the reference class), since only the
// RELATIVE sizes of the logits affect the softmax probabilities; leaving
// all K free would make the solution non-unique (adding the same constant
// to every class's logit changes nothing). Fit by gradient descent on the
// categorical cross-entropy (log-loss generalized to K>2 classes) --
// same gradient form as fitLogisticProbability's binary case
// (predicted probability - actual indicator), just one such gradient per
// (class, non-reference) pair instead of one.
function fitMultinomialLogistic(xs, labels, { classLabels = null, iters = 4000, lr = 0.3 } = {}) {
  const n = xs.length;
  if (n < 8) throw new Error('Need at least 8 data points to fit a multinomial logistic model.');
  const classes = classLabels || Array.from(new Set(labels)).sort((a, b) => a - b);
  const K = classes.length;
  if (K < 2) throw new Error('Need at least 2 distinct outcome classes.');
  const classIdx = labels.map(l => classes.indexOf(l));
  if (classIdx.some(i => i < 0)) throw new Error('Found a label value not in classLabels.');

  const mean = arr => arr.reduce((s, v) => s + v, 0) / arr.length;
  const xMean = mean(xs);
  const xStd = Math.sqrt(mean(xs.map(x => (x - xMean) ** 2))) || 1;
  const xn = xs.map(x => (x - xMean) / xStd);

  let w = new Array(K - 1).fill(0), b = new Array(K - 1).fill(0);
  function softmaxProbs(xVal) {
    const logits = new Array(K).fill(0); // last entry (reference class) stays pinned at 0
    for (let c = 0; c < K - 1; c++) logits[c] = w[c] * xVal + b[c];
    const maxLogit = Math.max(...logits); // subtract the max before exponentiating, for numerical stability -- standard softmax trick, doesn't change the result
    const exps = logits.map(l => Math.exp(l - maxLogit));
    const sum = exps.reduce((s, v) => s + v, 0);
    return exps.map(e => e / sum);
  }
  for (let it = 0; it < iters; it++) {
    const gw = new Array(K - 1).fill(0), gb = new Array(K - 1).fill(0);
    for (let i = 0; i < n; i++) {
      const probs = softmaxProbs(xn[i]);
      for (let c = 0; c < K - 1; c++) {
        const err = probs[c] - (classIdx[i] === c ? 1 : 0);
        gw[c] += err * xn[i];
        gb[c] += err;
      }
    }
    for (let c = 0; c < K - 1; c++) { w[c] -= lr * (gw[c] / n); b[c] -= lr * (gb[c] / n); }
    if (w.some(v => !Number.isFinite(v)) || b.some(v => !Number.isFinite(v))) {
      throw new Error('The multinomial logistic fit did not converge.');
    }
  }

  const finalW = w.map(v => v / xStd);
  const finalB = b.map((v, c) => v - (w[c] * xMean) / xStd);
  function predictProbsAt(x) {
    const logits = new Array(K).fill(0);
    for (let c = 0; c < K - 1; c++) logits[c] = finalW[c] * x + finalB[c];
    const maxLogit = Math.max(...logits);
    const exps = logits.map(l => Math.exp(l - maxLogit));
    const sum = exps.reduce((s, v) => s + v, 0);
    return exps.map(e => e / sum);
  }
  let correct = 0, totalLogLoss = 0;
  for (let i = 0; i < n; i++) {
    const probs = predictProbsAt(xs[i]);
    const predictedClass = probs.indexOf(Math.max(...probs));
    if (predictedClass === classIdx[i]) correct++;
    totalLogLoss -= Math.log(Math.max(1e-12, probs[classIdx[i]]));
  }
  return {
    type: 'multinomial-logistic', classes, w: finalW, b: finalB,
    accuracy: correct / n, logLoss: totalLogLoss / n,
    predictProbs: predictProbsAt,
    predictClass: x => classes[predictProbsAt(x).indexOf(Math.max(...predictProbsAt(x)))],
  };
}

// Fits y = a/(1 + e^(-(b*x + c))) + d — the S-curve above, but able to sit
// on a floor other than 0 (it ranges from d up to a+d instead of 0 to a).
// Adam (adaptive per-parameter step sizes) and multi-start over a/b's signs
// — same reasoning as the exponential-with-offset fit: an extra free
// parameter makes this surface harder to optimize than the plain S-curve,
// and whether the curve rises or falls depends on the sign of a and b
// together, not either one alone.
function fitLogisticOffset(xs, ys, { iters = 4000, lr = 0.1, beta1 = 0.9, beta2 = 0.999, eps = 1e-8 } = {}) {
  const n = xs.length;
  if (n < 5) throw new Error('Need at least 5 data points to fit an S-curve with offset.');

  const mean = arr => arr.reduce((s, v) => s + v, 0) / arr.length;
  const xMean = mean(xs);
  const xStd = Math.sqrt(mean(xs.map(x => (x - xMean) ** 2))) || 1;
  const xn = xs.map(x => (x - xMean) / xStd);

  const yScale = arrayMax(ys.map(Math.abs)) || 1;
  const yn = ys.map(y => y / yScale);
  const yMeanN = mean(yn);

  const sigma = z => 1 / (1 + Math.exp(-Math.max(-50, Math.min(50, z))));

  let best = null;
  for (const a0 of [1, -1]) {
    for (const b0 of [1, -1]) {
      let a = a0, b = b0, c = 0, d = yMeanN;
      let ma = 0, mb = 0, mc = 0, md = 0, va = 0, vb = 0, vc = 0, vd = 0;
      let diverged = false;

      for (let it = 1; it <= iters; it++) {
        let ga = 0, gb = 0, gc = 0, gd = 0;
        for (let i = 0; i < n; i++) {
          const s = sigma(b * xn[i] + c);
          const err = (a * s + d) - yn[i];
          ga += err * s;
          gb += err * a * s * (1 - s) * xn[i];
          gc += err * a * s * (1 - s);
          gd += err;
        }
        ga = 2 * ga / n; gb = 2 * gb / n; gc = 2 * gc / n; gd = 2 * gd / n;

        ma = beta1 * ma + (1 - beta1) * ga; va = beta2 * va + (1 - beta2) * ga * ga;
        mb = beta1 * mb + (1 - beta1) * gb; vb = beta2 * vb + (1 - beta2) * gb * gb;
        mc = beta1 * mc + (1 - beta1) * gc; vc = beta2 * vc + (1 - beta2) * gc * gc;
        md = beta1 * md + (1 - beta1) * gd; vd = beta2 * vd + (1 - beta2) * gd * gd;

        const bc1 = 1 - beta1 ** it, bc2 = 1 - beta2 ** it;
        a -= lr * (ma / bc1) / (Math.sqrt(va / bc2) + eps);
        b -= lr * (mb / bc1) / (Math.sqrt(vb / bc2) + eps);
        c -= lr * (mc / bc1) / (Math.sqrt(vc / bc2) + eps);
        d -= lr * (md / bc1) / (Math.sqrt(vd / bc2) + eps);
        if (![a, b, c, d].every(Number.isFinite)) { diverged = true; break; }
      }
      if (diverged) continue;

      let ssRes = 0, ssTot = 0;
      for (let i = 0; i < n; i++) {
        ssRes += (yn[i] - (a * sigma(b * xn[i] + c) + d)) ** 2;
        ssTot += (yn[i] - yMeanN) ** 2;
      }
      const r2 = ssTot === 0 ? 1 : 1 - ssRes / ssTot;
      if (!best || r2 > best.r2) best = { a, b, c, d, r2 };
    }
  }
  if (!best) throw new Error('The S-curve-with-offset fit did not converge for this data.');

  // Undo the x normalization: b*xn + c = b*(x-xMean)/xStd + c
  //                                     = (b/xStd)*x + (c - b*xMean/xStd)
  const finalB = best.b / xStd;
  const finalC = best.c - (best.b * xMean) / xStd;
  const finalA = best.a * yScale;
  const finalD = best.d * yScale;

  const predict = x => finalA / (1 + Math.exp(-(finalB * x + finalC))) + finalD;
  return { type: 'logistic-offset', a: finalA, b: finalB, c: finalC, d: finalD, r2: computeR2(xs, ys, predict), predict };
}

function formatLogisticOffsetEquation({ a, b, c, d }) {
  const cSign = c >= 0 ? '+' : '-';
  const dSign = d >= 0 ? '+' : '-';
  return `${fmtCoef(a)} / (1 + e^(-(${fmtCoef(b)}*x ${cSign} ${fmtCoef(Math.abs(c))}))) ${dSign} ${fmtCoef(Math.abs(d))}`;
}

// Splits the data into two groups by Y value — points equal to
// `constantValue` (a flat stretch, e.g. all zeros) and everything else — and
// fits a flat line to the first group, a straight line to the second. The
// fitted line only applies for X between the lowest and highest X seen among
// the non-constant points; everywhere else predict() just returns the
// constant. Good for data like "0% most of the time, ramping down over a
// specific stretch, then 0% again."
function fitPiecewiseConstantLinear(xs, ys, { constantValue = null } = {}) {
  if (xs.length !== ys.length) throw new Error('X and Y must have the same number of values.');

  if (constantValue === null) {
    const counts = new Map();
    ys.forEach(y => counts.set(y, (counts.get(y) || 0) + 1));
    let bestVal = ys[0], bestCount = 0;
    for (const [val, count] of counts) {
      if (count > bestCount) { bestVal = val; bestCount = count; }
    }
    constantValue = bestVal;
  }

  const linXs = [], linYs = [];
  xs.forEach((x, i) => { if (ys[i] !== constantValue) { linXs.push(x); linYs.push(ys[i]); } });
  const constPoints = xs.length - linXs.length;

  // Both halves of the piecewise shape need enough points to actually mean
  // something — a "constant" backed by 1-2 points, or a "line" fit through
  // 1-2 points, is just noise wearing a shape. Require at least 3 points on
  // each side (6 total) or skip the model entirely rather than let it win
  // on an unearned perfect fit to a handful of points.
  if (constPoints < 3 || linXs.length < 3) {
    throw new Error(`Need at least 3 points on both the constant part (got ${constPoints}) and the linear part (got ${linXs.length}) to fit a piecewise constant+linear model.`);
  }

  const lineFit = fitPolynomial(linXs, linYs, 1);
  const activeMin = arrayMin(linXs);
  const activeMax = arrayMax(linXs);

  const predict = x => (x >= activeMin && x <= activeMax) ? lineFit.predict(x) : constantValue;

  const yMean = ys.reduce((a, v) => a + v, 0) / ys.length;
  let ssRes = 0, ssTot = 0;
  for (let i = 0; i < xs.length; i++) {
    ssRes += (ys[i] - predict(xs[i])) ** 2;
    ssTot += (ys[i] - yMean) ** 2;
  }
  const r2 = ssTot === 0 ? 1 : 1 - ssRes / ssTot;

  return {
    type: 'piecewise-constant-linear',
    constantValue,
    activeMin,
    activeMax,
    slope: lineFit.coeffs[1],
    intercept: lineFit.coeffs[0],
    r2,
    predict,
  };
}

function formatPiecewiseEquation(fit) {
  return `${fit.constantValue}  (for x outside [${fit.activeMin}, ${fit.activeMax}])\n` +
         `  ${fmtCoef(fit.slope)}*x + ${fmtCoef(fit.intercept)}  (for x in [${fit.activeMin}, ${fit.activeMax}])`;
}

// Restricted ("natural") cubic spline regression: y = b0 + b1*x + sum_j
// bj*Xj, where each Xj is a cubic basis term tied to one interior knot
// (Harrell's standard construction). The key property this is built for:
// the fitted curve is a smooth cubic BETWEEN knots, but turns perfectly
// LINEAR before the first knot and after the last one. A plain,
// unrestricted spline doesn't have that property -- its last cubic piece
// can shoot off in any direction just past the edge of the data. Since
// this tool extrapolates fits beyond the observed X range, that would be
// unsafe; the restriction trades a little flexibility at the very ends for
// predictable, bounded extrapolation.
//
// Knot count defaults to a conservative function of N (3..6, roughly one
// knot per 6 points) since each extra knot is another parameter free to
// chase noise -- the same caution fitPiecewiseConstantLinear above takes
// with its "need 3 points on both sides" guard.
function fitNaturalCubicSpline(xs, ys, { numKnots = null } = {}) {
  const n = xs.length;
  if (xs.length !== ys.length) throw new Error('X and Y must have the same number of values.');
  if (numKnots === null) numKnots = Math.max(3, Math.min(6, Math.floor(n / 6)));
  if (numKnots < 3) throw new Error(`Need at least 3 knots for a natural cubic spline (only room for ${numKnots} with ${n} points).`);

  // One extra parameter of slack beyond the knot count itself -- a flexible
  // shape fit to barely more points than it has parameters is just
  // interpolation wearing a model's clothes.
  const minPoints = numKnots + 5;
  if (n < minPoints) throw new Error(`Need at least ${minPoints} points for a ${numKnots}-knot spline (got ${n}).`);

  const sortedX = [...xs].sort((a, b) => a - b);
  const knots = [];
  for (let i = 0; i < numKnots; i++) {
    const p = i / (numKnots - 1); // evenly spaced percentiles, 0..1
    const idx = p * (n - 1);
    const lo = Math.floor(idx), hi = Math.ceil(idx);
    knots.push(lo === hi ? sortedX[lo] : sortedX[lo] + (idx - lo) * (sortedX[hi] - sortedX[lo]));
  }
  // Guard against ties collapsing two knots onto the same X value (e.g. many
  // repeated X's) -- a zero-width span between knots divides by zero below.
  for (let i = 1; i < knots.length; i++) {
    if (knots[i] <= knots[i - 1]) knots[i] = knots[i - 1] + 1e-9;
  }

  const tLast = knots[numKnots - 1], tPenult = knots[numKnots - 2];
  const span = tLast - tPenult;
  const nonlinearTerms = numKnots - 2;
  const terms = 2 + nonlinearTerms; // intercept + linear + nonlinear basis terms

  function row(x) {
    const cube = v => (v > 0 ? v * v * v : 0);
    const r = [1, x];
    for (let j = 0; j < nonlinearTerms; j++) {
      const tj = knots[j];
      r.push(cube(x - tj) - cube(x - tPenult) * (tLast - tj) / span + cube(x - tLast) * (tPenult - tj) / span);
    }
    return r;
  }

  const A = Array.from({ length: terms }, () => new Array(terms).fill(0));
  const b = new Array(terms).fill(0);
  for (let i = 0; i < n; i++) {
    const r = row(xs[i]);
    for (let a = 0; a < terms; a++) {
      for (let c = 0; c < terms; c++) A[a][c] += r[a] * r[c];
      b[a] += r[a] * ys[i];
    }
  }

  const coeffs = solveLinearSystem(A, b);
  const predict = x => row(x).reduce((sum, v, idx) => sum + v * coeffs[idx], 0);
  const r2 = computeR2(xs, ys, predict);

  return { type: 'natural-cubic-spline', knots, coeffs, r2, predict, params: terms };
}

function formatSplineEquation(fit) {
  return `natural cubic spline, ${fit.knots.length} knots at x = [${fit.knots.map(k => k.toFixed(2)).join(', ')}] (linear beyond the first/last knot)`;
}

// Pool Adjacent Violators (PAVA), weighted -- the standard O(n) algorithm
// for isotonic regression. Walks the already-ordered values left to right,
// keeping a stack of "blocks" (each a run of points averaged into one
// level). Whenever the new point's value would be LOWER than the block
// before it (a "violation" of the non-decreasing constraint), it merges
// that block into the previous one (weighted average) and keeps merging
// backward until the constraint holds again. What's left when every point
// has been processed is the closest non-decreasing step function to the
// data, in the least-squares sense -- provably optimal, not a heuristic.
function poolAdjacentViolators(values, weights) {
  const n = values.length;
  const blockSum = [], blockWeight = [], blockCount = [];
  for (let i = 0; i < n; i++) {
    blockSum.push(values[i] * weights[i]);
    blockWeight.push(weights[i]);
    blockCount.push(1);
    while (blockSum.length > 1) {
      const top = blockSum.length - 1;
      const meanTop = blockSum[top] / blockWeight[top];
      const meanPrev = blockSum[top - 1] / blockWeight[top - 1];
      if (meanPrev <= meanTop) break;
      blockSum[top - 1] += blockSum[top];
      blockWeight[top - 1] += blockWeight[top];
      blockCount[top - 1] += blockCount[top];
      blockSum.pop(); blockWeight.pop(); blockCount.pop();
    }
  }
  const fitted = new Array(n);
  let idx = 0;
  for (let b = 0; b < blockSum.length; b++) {
    const mean = blockSum[b] / blockWeight[b];
    for (let c = 0; c < blockCount[b]; c++) fitted[idx++] = mean;
  }
  return fitted;
}

// Isotonic regression: the closest curve to the data that's only allowed to
// move in ONE direction as X increases (always non-decreasing, or always
// non-increasing -- whichever direction fits better is picked
// automatically unless `increasing` is forced). No formula, no smoothness
// assumption -- just a staircase of flat steps that respects that one rule
// and otherwise follows the data as closely as possible. Good for data you
// KNOW should only climb (or only fall), but whose exact shape you don't
// want to guess at (could jump, could level off, could creep). Bad for
// anything cyclical or genuinely reversing -- it will flatten that out.
// Repeated X values are pre-averaged (weighted by how many share that X) so
// the fitted step function stays a proper function of X; between knots, the
// prediction is linearly interpolated (still exactly monotonic, since the
// knot values already are); past the first/last knot, it holds flat rather
// than extrapolating a slope -- the safe, shape-respecting choice.
function fitIsotonic(xs, ys, { increasing = null } = {}) {
  const n = xs.length;
  if (xs.length !== ys.length) throw new Error('X and Y must have the same number of values.');
  if (n < 5) throw new Error(`Need at least 5 points to fit an isotonic curve (got ${n}).`);

  const order = xs.map((x, i) => i).sort((a, b) => xs[a] - xs[b]);
  const sortedX = order.map(i => xs[i]);
  const sortedY = order.map(i => ys[i]);

  const knotX = [], groupedY = [], groupedW = [];
  for (let i = 0; i < n; i++) {
    if (knotX.length && knotX[knotX.length - 1] === sortedX[i]) {
      const last = knotX.length - 1;
      groupedY[last] = (groupedY[last] * groupedW[last] + sortedY[i]) / (groupedW[last] + 1);
      groupedW[last] += 1;
    } else {
      knotX.push(sortedX[i]);
      groupedY.push(sortedY[i]);
      groupedW.push(1);
    }
  }

  function predictFrom(knotYs) {
    return x => {
      if (x <= knotX[0]) return knotYs[0];
      if (x >= knotX[knotX.length - 1]) return knotYs[knotX.length - 1];
      let lo = 0, hi = knotX.length - 1;
      while (hi - lo > 1) {
        const mid = (lo + hi) >> 1;
        if (knotX[mid] <= x) lo = mid; else hi = mid;
      }
      const t = (x - knotX[lo]) / (knotX[hi] - knotX[lo]);
      return knotYs[lo] + t * (knotYs[hi] - knotYs[lo]);
    };
  }

  const directions = increasing === null ? [true, false] : [increasing];
  let best = null;
  for (const inc of directions) {
    const vals = inc ? groupedY : groupedY.map(v => -v);
    const fittedRaw = poolAdjacentViolators(vals, groupedW);
    const knotYs = inc ? fittedRaw : fittedRaw.map(v => -v);
    const predict = predictFrom(knotYs);
    const r2 = computeR2(xs, ys, predict);
    if (!best || r2 > best.r2) best = { increasing: inc, knotYs, predict, r2 };
  }

  // Effective parameter count for adjusted-R²/AIC-style comparisons: the
  // number of distinct flat levels actually used, not the raw knot count --
  // a 20-point fit that pooled down to 3 levels is only about as flexible
  // as a 3-parameter model, not a 20-parameter one.
  const distinctLevels = new Set(best.knotYs.map(v => v.toFixed(9))).size;

  return { type: 'isotonic', increasing: best.increasing, knots: knotX, values: best.knotYs, r2: best.r2, predict: best.predict, params: Math.max(2, distinctLevels) };
}

function formatIsotonicEquation(fit) {
  return `isotonic (${fit.increasing ? 'non-decreasing' : 'non-increasing'}) step fit through ${fit.knots.length} x-values, ${fit.params} distinct levels (flat beyond the data range)`;
}

// Nadaraya-Watson kernel regression: at each query X, predict a weighted
// average of every Y in the data, where the weight falls off the farther
// that point's X is from the query (a Gaussian bell curve centered on the
// query X). No formula and no shape constraint at all -- purely "look at
// whatever's nearby and average it," which makes it flexible in a totally
// different way than the spline/isotonic fits above: it has no global
// structure, just local smoothing.
//
// `bandwidth` controls how wide "nearby" means. Too narrow and it just
// memorizes each point (overfits); too wide and it washes out into one
// flat average. Rather than pick a fixed default, the bandwidth is chosen
// per-dataset by leave-one-out cross-validation over a grid spanning very
// local to very smooth -- the same "let the data pick the knob" approach
// knnPredictionInterval elsewhere in this file uses, rather than a single
// magic constant that only suits some datasets.
//
// Like isotonic above, this has no sensible way to extrapolate -- the
// Gaussian weights vanish once X is many bandwidths outside the data, so
// prediction just holds flat at the boundary value past the edges, rather
// than guessing at a trend the method has no basis for.
function fitKernelRegression(xs, ys, { bandwidth = null } = {}) {
  const n = xs.length;
  if (xs.length !== ys.length) throw new Error('X and Y must have the same number of values.');
  if (n < 6) throw new Error(`Need at least 6 points to fit a kernel regression (got ${n}).`);

  const xMin = arrayMin(xs), xMax = arrayMax(xs);
  const range = (xMax - xMin) || 1;

  function rawPredict(h) {
    return x => {
      let wSum = 0, wySum = 0;
      for (let i = 0; i < n; i++) {
        const z = (x - xs[i]) / h;
        const w = Math.exp(-0.5 * z * z);
        wSum += w; wySum += w * ys[i];
      }
      if (wSum < 1e-300) {
        let bestI = 0, bestD = Infinity;
        for (let i = 0; i < n; i++) { const d = Math.abs(x - xs[i]); if (d < bestD) { bestD = d; bestI = i; } }
        return ys[bestI];
      }
      return wySum / wSum;
    };
  }

  function clampedPredict(h) {
    const raw = rawPredict(h);
    return x => raw(x < xMin ? xMin : (x > xMax ? xMax : x));
  }

  let bestH = bandwidth, bestParams;
  if (bestH === null) {
    const grid = [0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0].map(f => f * range);
    let bestCV = Infinity;
    for (const h of grid) {
      let sse = 0, count = 0;
      for (let i = 0; i < n; i++) {
        let wSum = 0, wySum = 0;
        for (let j = 0; j < n; j++) {
          if (j === i) continue;
          const z = (xs[i] - xs[j]) / h;
          const w = Math.exp(-0.5 * z * z);
          wSum += w; wySum += w * ys[j];
        }
        if (wSum < 1e-300) continue; // no neighbors at this bandwidth -- leave-one-out undefined for this point
        sse += (ys[i] - wySum / wSum) ** 2;
        count++;
      }
      if (count < n * 0.5) continue; // this bandwidth leaves too many points undefined to trust
      const cv = sse / count;
      if (cv < bestCV) { bestCV = cv; bestH = h; }
    }
    if (bestH === null) bestH = 0.25 * range; // every grid value failed the coverage check -- fall back to a moderate default
  }

  const predict = clampedPredict(bestH);
  const r2 = computeR2(xs, ys, predict);
  // Effective parameter count, same spirit as isotonic's distinct-level
  // count above: a narrower bandwidth acts like more independent local
  // "parameters" -- roughly how many non-overlapping bandwidth-widths fit
  // across the data's range, capped so it never claims more parameters
  // than there are data points.
  bestParams = Math.max(2, Math.min(n, Math.round(range / bestH)));

  return { type: 'kernel', bandwidth: bestH, r2, predict, params: bestParams };
}

function formatKernelEquation(fit) {
  return `Nadaraya-Watson kernel regression, bandwidth=${fit.bandwidth.toFixed(3)} (chosen by leave-one-out cross-validation; flat beyond the data range)`;
}

// R² in the original Y units, given any predict(x) function — used by many
// fits below, including those that work on *transformed* data (where
// fitPolynomial's own r2 would be measuring fit quality in the wrong (transformed) units, not the data's real units).
function computeR2(xs, ys, predict) {
  const yMean = ys.reduce((a, v) => a + v, 0) / ys.length;
  let ssRes = 0, ssTot = 0;
  for (let i = 0; i < xs.length; i++) {
    ssRes += (ys[i] - predict(xs[i])) ** 2;
    ssTot += (ys[i] - yMean) ** 2;
  }
  return ssTot === 0 ? 1 : 1 - ssRes / ssTot;
}

// Weighted R²: same idea as computeR2, but every squared term (both the
// "unexplained" residual and the "total" spread around the mean) is scaled
// by that point's weight first — so a point given weight 5 counts as much
// toward both numerator and denominator as 5 copies of an ordinary point
// would. The mean itself is also weighted, for the same reason a weighted
// average uses weights in its denominator too. Reduces to plain computeR2
// exactly when every weight is 1 (verified by construction: sumW becomes n,
// yMeanW becomes the plain mean, and every term is unscaled).
function computeR2Weighted(xs, ys, predict, weights) {
  const sumW = weights.reduce((s, w) => s + w, 0);
  const yMeanW = ys.reduce((s, v, i) => s + weights[i] * v, 0) / sumW;
  let ssRes = 0, ssTot = 0;
  for (let i = 0; i < xs.length; i++) {
    ssRes += weights[i] * (ys[i] - predict(xs[i])) ** 2;
    ssTot += weights[i] * (ys[i] - yMeanW) ** 2;
  }
  return ssTot === 0 ? 1 : 1 - ssRes / ssTot;
}

// Same idea as computeR2, but the denominator (ssTot, "how much is there to
// explain") comes from the FULL dataset's variance, not just the variance of
// whichever points are being scored. Plain computeR2 on a held-out test
// slice re-centers itself on that slice's own mean — if the slice happens to
// have near-zero variance (e.g. the tail of a curve that's already
// plateaued), even a small absolute miss gets divided by a near-zero
// denominator and produces an astronomically bad score that has nothing to
// do with how wrong the prediction actually was. Confirmed on this data:
// "PSI vs mean Polsby-Popper score"'s held-out test R² was -9408 by plain
// computeR2 (ssTot from 3 nearly-identical test points), because the model
// missed by only ~0.03-0.07 in absolute terms — computeR2FullVariance scores
// that same miss against the dataset's real overall spread instead, which is
// a fixed, stable "baseline to beat" per dataset rather than a moving target
// set by chance depending on which points landed in the holdout.
function computeR2FullVariance(allYs, testXs, testYs, predict) {
  const fullMean = allYs.reduce((a, v) => a + v, 0) / allYs.length;
  let ssRes = 0, ssTot = 0;
  for (let i = 0; i < testXs.length; i++) ssRes += (testYs[i] - predict(testXs[i])) ** 2;
  for (let i = 0; i < allYs.length; i++) ssTot += (allYs[i] - fullMean) ** 2;
  return ssTot === 0 ? 1 : 1 - ssRes / ssTot;
}

// Sequential (walk-forward) version of computeR2 / computeR2FullVariance:
// instead of calling predict(x) with no other context, each step also
// passes the REAL previous row's y (startY for the first test row, then the
// real testYs[i-1] for every row after) as a second argument. Every
// candidate's predict() either uses this (the time-series models, to do a
// genuine one-step-ahead forecast instead of a blind multi-step recursion)
// or ignores it (every other candidate type, unaffected). No leakage: the
// value passed for predicting row i is always from row i-1 or earlier,
// never row i itself or anything later — by the time predict() is asked
// about row i, row i's own true value hasn't been looked at yet.
// Rows that share an x are simultaneous: the "previous real y" for a row is the mean of the most recent
// EARLIER x (not another row at the same x), so a repeated x gets one forecast, matching how the
// time-series fits now average y per x. With all-distinct x this is exactly the previous row, as before.
function previousYByX(startY, testXs, testYs) {
  const prev = new Array(testXs.length);
  let prevMean = startY, groupStart = 0;
  for (let i = 0; i < testXs.length; i++) {
    if (i > 0 && testXs[i] !== testXs[i - 1]) {
      let sum = 0; for (let j = groupStart; j < i; j++) sum += testYs[j];
      prevMean = sum / (i - groupStart); groupStart = i;
    }
    prev[i] = prevMean;
  }
  return prev;
}
// history[i] = every real value known after training when row i is predicted (empty for the first x; one
// value per x). A model that needs more than the single previous value (AR(2), ARMA, ARIMA, SARIMAX)
// rebuilds its state from this, so it keeps no memory between calls and re-scoring gives the same answer.
function previousHistoryByX(testXs, prevYs) {
  const hist = new Array(testXs.length);
  let seen = [];
  for (let i = 0; i < testXs.length; i++) {
    if (i > 0 && testXs[i] !== testXs[i - 1]) seen = seen.concat(prevYs[i]);
    hist[i] = seen;
  }
  return hist;
}
function computeR2Sequential(startY, testXs, testYs, predict) {
  const yMean = testYs.reduce((a, v) => a + v, 0) / testYs.length;
  const prevYs = previousYByX(startY, testXs, testYs);
  let ssRes = 0, ssTot = 0;
  const hist = previousHistoryByX(testXs, prevYs);
  for (let i = 0; i < testXs.length; i++) {
    ssRes += (testYs[i] - predict(testXs[i], prevYs[i], undefined, hist[i])) ** 2;
    ssTot += (testYs[i] - yMean) ** 2;
  }
  return ssTot === 0 ? 1 : 1 - ssRes / ssTot;
}
function computeR2FullVarianceSequential(allYs, startY, testXs, testYs, predict) {
  const fullMean = allYs.reduce((a, v) => a + v, 0) / allYs.length;
  const prevYs = previousYByX(startY, testXs, testYs);
  let ssRes = 0, ssTot = 0;
  const hist = previousHistoryByX(testXs, prevYs);
  for (let i = 0; i < testXs.length; i++) {
    ssRes += (testYs[i] - predict(testXs[i], prevYs[i], undefined, hist[i])) ** 2;
  }
  for (let i = 0; i < allYs.length; i++) ssTot += (allYs[i] - fullMean) ** 2;
  return ssTot === 0 ? 1 : 1 - ssRes / ssTot;
}

// Skill score on held-out rows: 1 - (model's squared error) / (squared error of always guessing the
// training rows' average). 0 = no better than that guess. `adjusted` stretches the distance from 1 by
// (1 + 2.55 / test rows): on 396 datasets with random splits this brought the median skill of each
// size group close to the median ordinary R^2 (r2_size_correction_forms_test.py). It was fitted on
// random splits and on medians, so for a single last-30% split treat it as a rough, stricter reading.
// c is the number in that formula. The page passes a per-model one (SKILL_ADJUST) for tested models, hand-picked or Auto's winner;
// everything else uses 2.55.
// Returns null when the average already hits every test row exactly but the model does not.
function computeSkillSequential(trainYs, testXs, testYs, predict, c = 2.55) {
  const trainMean = trainYs.reduce((a, v) => a + v, 0) / trainYs.length;
  const prevYs = previousYByX(trainYs[trainYs.length - 1], testXs, testYs);
  let ssRes = 0, ssBase = 0;
  const hist = previousHistoryByX(testXs, prevYs);
  for (let i = 0; i < testXs.length; i++) {
    ssRes += (testYs[i] - predict(testXs[i], prevYs[i], undefined, hist[i])) ** 2;
    ssBase += (testYs[i] - trainMean) ** 2;
  }
  if (ssBase === 0 && ssRes !== 0) return null;
  const skill = ssBase === 0 ? 1 : 1 - ssRes / ssBase;
  return { skill, adjusted: 1 - (1 + c / testXs.length) * (1 - skill) };
}

// Test-size adjustment number per model, sized on made-up data so that the adjusted skill's average was not
// more than 0.005 above the true skill (the higher of two tuning batches, rounded up; a few groups still read
// up to about 0.04 high on fresh data). Models and settings not tested keep 2.55.
const SKILL_ADJUST = { reciprocal: 0.3, ar1: 0.9, ar2: 0.9, logarithmic: 1.2, power: 1.3, 'power-offset': 1.3,
  exponential: 1.4, linear: 1.4, 'theil-sen': 1.5, 'exp-offset': 1.5, 'logistic-curve': 1.7, quadratic: 2.9,
  arima: 3.7, cubic: 4.8, proportional: 8.4 };
// Auto's winner (by candidate name) -> the same table.
const SKILL_ADJUST_AUTO = { 'quadratic (degree 2)': 'quadratic', 'S-curve (logistic)': 'logistic-curve',
  logarithmic: 'logarithmic', power: 'power', 'power with offset': 'power-offset',
  'Theil-Sen (robust line)': 'theil-sen', 'AR(1)': 'ar1', ARIMA: 'arima' };
function skillAdjustForAuto(candidateName) {
  return SKILL_ADJUST[SKILL_ADJUST_AUTO[candidateName]] || 2.55;
}

// Robust refit gate — covers the log-linear family (exponential,
// power, logarithmic) via maybeRobustRefitLogLinear, quadratic (fitPolynomial's
// output, identified by having a `degree` instead of a `type` —
// fitPolynomial doesn't set `type`) via the same maybeRobustRefit the
// manual "Curve fit" path uses on identical data,
// and S-curve/logistic via maybeRobustRefitLogistic (MAD pre-trim —
// see its own comment in regression.js for why that beat the other
// three candidates tested: Huber, Tukey biweight, LTS-style). Before
// this, Auto-selection's quadratic and S-curve winners skipped the
// gate entirely — a dataset with one bad outlier row got a plain fit
// with no warning through Auto-selection, while picking the same
// model manually would trigger it.
function applyRobustRefit(fit, fitXs, fitYs) {
  let robust = null;
  if (fit.type === 'exponential' || fit.type === 'power' || fit.type === 'logarithmic') {
    robust = maybeRobustRefitLogLinear(fit, fitXs, fitYs, fit.type);
  } else if (fit.type === undefined && fit.degree !== undefined) {
    robust = maybeRobustRefit(fit, fitXs, fitYs, fit.degree);
  } else if (fit.type === 'logistic-curve') {
    robust = maybeRobustRefitLogistic(fit, fitXs, fitYs);
  }
  return robust && robust.switched ? { fit: robust.fit, note: `\n  Robust refit: ${robust.reason}` } : { fit, note: '' };
}

// Fits y = a * e^(b*x) — steady growth/decay by a constant percentage each
// step. Linearized as ln(y) = ln(a) + b*x, so it reuses the straight-line
// fit above; only works when every Y is positive (e^anything is never <= 0).
function fitExponentialLogSpace(xs, ys, weights = null) {
  if (ys.some(y => y <= 0)) throw new Error('Exponential fit needs every Y value to be greater than 0.');
  const w = weights || new Array(xs.length).fill(1);
  // y = a*e^(bx) is really just OLS in disguise: ln(y) = ln(a) + b*x is a
  // straight line, so fitPolynomial's own exact CI (on ln(a) and b, in
  // that transformed space) is reused below rather than re-deriving one —
  // exp() is monotonic, so exponentiating the ln(a) bounds is still an
  // exact-coverage CI for a itself, and b needs no transform at all since
  // it's the same number in both spaces. Weights pass straight through —
  // they describe confidence in each (x, y) pair, which doesn't change
  // just because y got log-transformed for fitting purposes.
  const lineFit = fitPolynomial(xs, ys.map(Math.log), 1, w);
  const a = Math.exp(lineFit.coeffs[0]);
  const b = lineFit.coeffs[1];
  const predict = x => a * Math.exp(b * x);
  const ci = lineFit.ci && {
    exact: true, df: lineFit.ci.df, tCritical: lineFit.ci.tCritical,
    params: {
      a: { lower: Math.exp(lineFit.ci.coeffs[0].lower), upper: Math.exp(lineFit.ci.coeffs[0].upper) },
      b: { lower: lineFit.ci.coeffs[1].lower, upper: lineFit.ci.coeffs[1].upper },
    },
  };
  return { type: 'exponential', a, b, r2: computeR2Weighted(xs, ys, predict, w), predict, ci };
}

// Fits y = a*e^(bx) by least squares on the ORIGINAL scale, like every other
// model here (quadratic, S-curve, power with offset...) and like the R² the
// selection step scores it with. For a trial b the best a has a closed form
// (a = sum(w*e*y) / sum(w*e*e), e = e^(b*x)), so only b is searched: a coarse
// grid, then golden-section refinement around the 3 best grid points.
// The previous version (kept as fitExponentialLogSpace) fitted a straight line
// to ln(y). That is exact when errors are multiplicative but, on additive
// errors, misses the curve (raw-scale R² averaged 0.67 vs 0.85 for this fit on
// 24 real datasets; "CROSS diamonds" 0.22 vs 0.80, "Python Triangles" -1.63 vs
// 0.97) and left structured residuals that made Durbin-Watson, White and
// Shapiro-Wilk flag 27-29% of clean data. Still requires every Y > 0.
// When the raw residual spread clearly grows with the curve (multiplicative
// errors), the log-space fit is the right model, so it is used instead (rule
// below). Otherwise the CI is nonlinear least squares with sandwich standard
// errors, Student-t with n-2 degrees of freedom.
function fitExponential(xs, ys, weights = null) {
  if (ys.some(y => y <= 0)) throw new Error('Exponential fit needs every Y value to be greater than 0.');
  const n = xs.length;
  const w = weights || new Array(n).fill(1);
  const start = fitPolynomial(xs, ys.map(Math.log), 1, w);          // log-space line: starting point
  const sumW = w.reduce((q, v) => q + v, 0);
  const xm = xs.reduce((q, x, i) => q + w[i] * x, 0) / sumW;
  const xr = (Math.max(...xs) - Math.min(...xs)) || 1;
  const xn = xs.map(x => (x - xm) / xr);
  const eOf = (bn, i) => Math.exp(Math.max(-50, Math.min(50, bn * xn[i])));
  let yy = 0; for (let i = 0; i < n; i++) yy += w[i] * ys[i] * ys[i];
  const sse = bn => {
    let sy = 0, ss = 0;
    for (let i = 0; i < n; i++) { const e = eOf(bn, i); sy += w[i] * e * ys[i]; ss += w[i] * e * e; }
    return ss > 0 ? yy - sy * sy / ss : Infinity;
  };
  const b0 = start.coeffs[1] * xr;
  const grid = [];
  for (let g = -20; g <= 20.0001; g += 0.5) grid.push({ g, f: sse(g) });
  grid.push({ g: b0, f: sse(b0) });
  grid.sort((p, q) => p.f - q.f);
  let bestB = null, bestF = Infinity;
  const phi = (Math.sqrt(5) - 1) / 2;
  for (const cand of grid.slice(0, 3)) {
    let lo = cand.g - 0.5, hi = cand.g + 0.5;
    let c = hi - phi * (hi - lo), d = lo + phi * (hi - lo), fc = sse(c), fd = sse(d);
    for (let it = 0; it < 70; it++) {
      if (fc < fd) { hi = d; d = c; fd = fc; c = hi - phi * (hi - lo); fc = sse(c); }
      else { lo = c; c = d; fc = fd; d = lo + phi * (hi - lo); fd = sse(d); }
    }
    const mid = (lo + hi) / 2, fm = sse(mid);
    if (fm < bestF) { bestF = fm; bestB = mid; }
  }
  if (!Number.isFinite(bestF)) return fitExponentialLogSpace(xs, ys, weights);
  let sy = 0, ss = 0;
  for (let i = 0; i < n; i++) { const e = eOf(bestB, i); sy += w[i] * e * ys[i]; ss += w[i] * e * e; }
  const aN = sy / ss;
  const a = aN * Math.exp(-bestB * xm / xr), b = bestB / xr;
  // a = aN * exp(-b * mean(x)) underflows to exactly 0 once |b * x| passes ~700 (X in the hundred-thousands or
  // timestamps), which turned every prediction into NaN. Past a safe margin, evaluate in the shifted form
  // instead -- the same curve. Below it the original formula is kept, so ordinary data is unchanged bit for bit.
  const xAbsMax = Math.max(Math.abs(Math.min(...xs)), Math.abs(Math.max(...xs)));
  const aUsable = Number.isFinite(a) && a > 0 && Math.abs(b) * xAbsMax < 300;
  const predict = aUsable ? (x => a * Math.exp(b * x)) : (x => aN * Math.exp(bestB * (x - xm) / xr));

  // Multiplicative-errors rule: slope g of ln(residual^2) on ln(curve), halved,
  // must exceed 0.4 and be more than 2 standard errors above 0 (needs 8+
  // points). On synthetic data with log-normal, proportional-additive and
  // constant-additive errors (n = 8..100) this kept the 95% interval at 91-97%
  // in every case; raw-only fell to 76-83% on the first two at n = 100,
  // log-space-only to 0.1% on the third, and gating on White's test gave 68% on
  // the third at n = 100.
  if (n >= 8) {
    const fv = xs.map(x => predict(x)), res = xs.map((x, i) => ys[i] - fv[i]);
    const mse = res.reduce((q, r) => q + r * r, 0) / n;
    if (mse > 0) {
      const u = fv.map(t => Math.log(t)), v = res.map(r => Math.log(r * r + 1e-9 * mse));
      const mu = u.reduce((q, t) => q + t, 0) / n, mv = v.reduce((q, t) => q + t, 0) / n;
      const sxx = u.reduce((q, t) => q + (t - mu) ** 2, 0);
      if (sxx > 0) {
        const slope = u.reduce((q, t, i) => q + (t - mu) * (v[i] - mv), 0) / sxx;
        const rs = v.reduce((q, t, i) => q + (t - mv - slope * (u[i] - mu)) ** 2, 0) / (n - 2);
        const se = Math.sqrt(rs / sxx);
        if (slope / 2 > 0.4 && se > 0 && slope / se > 2) return fitExponentialLogSpace(xs, ys, weights);
      }
    }
  }

  // CI: Jacobian columns in the normalized parameters (aN, bN), then a
  // heteroscedasticity-robust sandwich covariance (HC3-style: each squared
  // residual divided by (1 - leverage)^2, floored at 0.25 so one extreme point
  // cannot inflate it more than 4x), then the delta method to (a, b).
  let ci = null;
  const df = n - 2;
  if (df >= 1) {
    let j11 = 0, j12 = 0, j22 = 0;
    const rows = [];
    for (let i = 0; i < n; i++) {
      const e = eOf(bestB, i), d1 = e, d2 = aN * xn[i] * e, r = ys[i] - aN * e;
      j11 += w[i] * d1 * d1; j12 += w[i] * d1 * d2; j22 += w[i] * d2 * d2;
      rows.push({ d1, d2, r, wi: w[i] });
    }
    const det = j11 * j22 - j12 * j12;
    if (det > 0 && Number.isFinite(det)) {
      const i11 = j22 / det, i12 = -j12 / det, i22 = j11 / det;       // (J'WJ)^-1
      let m11 = 0, m12 = 0, m22 = 0;
      for (const { d1, d2, r, wi } of rows) {
        const h = wi * (i11 * d1 * d1 + 2 * i12 * d1 * d2 + i22 * d2 * d2);
        const f = (wi * r) ** 2 / Math.max(1 - h, 0.25) ** 2;
        m11 += f * d1 * d1; m12 += f * d1 * d2; m22 += f * d2 * d2;
      }
      const t11 = i11 * m11 + i12 * m12, t12 = i11 * m12 + i12 * m22, t21 = i12 * m11 + i22 * m12, t22 = i12 * m12 + i22 * m22;
      const vA = t11 * i11 + t12 * i12, cAB = t11 * i12 + t12 * i22, vB = t21 * i12 + t22 * i22;
      const m = xm / xr, ga = [Math.exp(-bestB * m), -m * a];
      const seA = Math.sqrt(Math.max(0, ga[0] * ga[0] * vA + 2 * ga[0] * ga[1] * cAB + ga[1] * ga[1] * vB));
      const seB = Math.sqrt(Math.max(0, vB)) / xr;
      const tCritical = studentTInverseCDF(0.975, df);
      ci = {
        exact: false, method: 'nonlinear-least-squares', df, tCritical,
        params: { a: { lower: a - tCritical * seA, upper: a + tCritical * seA }, b: { lower: b - tCritical * seB, upper: b + tCritical * seB } },
      };
    }
  }
  return { type: 'exponential', a, b, r2: computeR2Weighted(xs, ys, predict, w), predict, ci };
}

// --- Multiple independent variables ---
// X here is an array of ROWS, one per data point, each row itself an array
// of that point's values across all the independent variables — e.g.
// X[i] = [x1_i, x2_i, x3_i]. There's always exactly ONE constant/intercept
// for the whole fit, not one per variable — the same role `c` plays in the
// single-variable fits above, just shared across every predictor instead
// of belonging to any one of them.

// R² for a predict(xRow) function that takes a whole row (multiple
// variables) instead of a single x — same math as computeR2 above, just
// indexed by row instead of by scalar x.
function computeR2Multi(X, y, predict) {
  const n = y.length;
  const yMean = y.reduce((s, v) => s + v, 0) / n;
  let ssRes = 0, ssTot = 0;
  for (let i = 0; i < n; i++) {
    ssRes += (y[i] - predict(X[i])) ** 2;
    ssTot += (y[i] - yMean) ** 2;
  }
  return ssTot === 0 ? 1 : 1 - ssRes / ssTot;
}

// Weighted version, same relationship to computeR2Multi as
// computeR2Weighted has to computeR2.
function computeR2MultiWeighted(X, y, predict, weights) {
  const n = y.length;
  const sumW = weights.reduce((s, w) => s + w, 0);
  const yMeanW = y.reduce((s, v, i) => s + weights[i] * v, 0) / sumW;
  let ssRes = 0, ssTot = 0;
  for (let i = 0; i < n; i++) {
    ssRes += weights[i] * (y[i] - predict(X[i])) ** 2;
    ssTot += weights[i] * (y[i] - yMeanW) ** 2;
  }
  return ssTot === 0 ? 1 : 1 - ssRes / ssTot;
}

// Ordinary least squares with any number of predictors: y = c + b1*x1 +
// b2*x2 + ... — the multivariate generalization of fitPolynomial's normal
// equations (design matrix [1, x1, x2, ...] instead of [1, x, x^2, ...]),
// reusing the same solveLinearSystem Gaussian elimination. This is the
// building block both fitMultiLeastTrimmedSquares and fitMultiExponential
// are made of.
function fitMultiLinear(X, y, weights = null) {
  const n = X.length;
  const k = X[0].length;
  const terms = k + 1;
  const w = weights || new Array(n).fill(1);

  const A = Array.from({ length: terms }, () => new Array(terms).fill(0));
  const b = new Array(terms).fill(0);
  for (let i = 0; i < n; i++) {
    const row = [1, ...X[i]];
    for (let r = 0; r < terms; r++) {
      for (let c = 0; c < terms; c++) A[r][c] += w[i] * row[r] * row[c];
      b[r] += w[i] * row[r] * y[i];
    }
  }

  const solved = solveLinearSystem(A, b);
  const intercept = solved[0];
  const coeffs = solved.slice(1);
  const predict = xRow => intercept + xRow.reduce((s, v, j) => s + v * coeffs[j], 0);

  let ssRes = 0;
  for (let i = 0; i < n; i++) ssRes += w[i] * (y[i] - predict(X[i])) ** 2;
  // olsParameterCI's coeffs order must match A/b's row order: [intercept, ...coeffs].
  const ci = olsParameterCI(A, ssRes, n, [intercept, ...coeffs]);

  return { intercept, coeffs, r2: computeR2MultiWeighted(X, y, predict, w), predict, ci };
}

// Multivariate Least Trimmed Squares: the same elemental-subset approach as
// the single-variable fitLeastTrimmedSquares below (fit an exact line
// through a random minimal subset, score it by trimmed squared residuals
// over ALL points, keep the best, then refit ordinary least squares on
// just the h points that subset says are inliers) — generalized so the
// "line" is a hyperplane through p = (number of variables + 1) points
// instead of 2. One shared intercept, never one per variable — trimming
// which POINTS count as outliers is a separate question from how many
// predictor variables there are, so there's nothing to "repeat" here.
function fitMultiLeastTrimmedSquares(X, y, { trimFraction = 0.90, iterations = 500, seed = RNG_SEED } = {}) {
  const n = X.length;
  if (!n) throw new Error('Need at least some data points for a multi-variable fit.');
  const k = X[0].length;
  const p = k + 1; // parameters to solve for: 1 intercept + k slopes
  if (n < p + 2) throw new Error(`Need at least ${p + 2} data points for a ${k}-variable least-trimmed-squares fit.`);
  const h = Math.max(p + 1, Math.round(n * trimFraction));
  const random = createSeededRandom(seed);

  let best = null;
  for (let it = 0; it < iterations; it++) {
    const idx = new Set();
    let attempts = 0;
    while (idx.size < p && attempts < 50) { idx.add(Math.floor(random() * n)); attempts++; }
    if (idx.size < p) continue;
    const rows = [...idx];

    const A = rows.map(i => [1, ...X[i]]);
    const bVec = rows.map(i => y[i]);
    let beta;
    try { beta = solveLinearSystem(A, bVec); } catch (e) { continue; } // subset was degenerate (e.g. collinear points) — try another

    const predict = xRow => beta[0] + xRow.reduce((s, v, j) => s + v * beta[j + 1], 0);
    const sqResiduals = X.map((xRow, i) => (y[i] - predict(xRow)) ** 2);
    const trimmedSum = [...sqResiduals].sort((a, c) => a - c).slice(0, h).reduce((s, v) => s + v, 0);
    if (!best || trimmedSum < best.trimmedSum) best = { beta, trimmedSum };
  }
  if (!best) throw new Error('Could not find a valid fit through this data — check for duplicate or collinear rows.');

  const bestPredict = xRow => best.beta[0] + xRow.reduce((s, v, j) => s + v * best.beta[j + 1], 0);
  const absResiduals = X.map((xRow, i) => Math.abs(y[i] - bestPredict(xRow)));
  const trimmedIdx = absResiduals.map((r, i) => i).sort((a, c) => absResiduals[a] - absResiduals[c]).slice(0, h);
  const refit = fitMultiLinear(trimmedIdx.map(i => X[i]), trimmedIdx.map(i => y[i]));

  const predict = xRow => refit.intercept + xRow.reduce((s, v, j) => s + v * refit.coeffs[j], 0);
  return {
    type: 'multi-lts', intercept: refit.intercept, coeffs: refit.coeffs,
    trimmedCount: h, totalCount: n, r2: computeR2Multi(X, y, predict), predict,
  };
}

// Multivariate exponential: y = a * e^(b1*x1 + b2*x2 + ...) — one constant
// `a` (the same role fitExponential's `a` plays), not one per variable.
// Linearizes exactly like the single-variable version: ln(y) = ln(a) +
// b1*x1 + b2*x2 + ..., which is just ordinary multivariate linear
// regression on ln(y) — reuses fitMultiLinear directly.
function fitMultiExponential(X, y, weights = null) {
  if (y.some(v => v <= 0)) throw new Error('Exponential fit needs every Y value to be greater than 0.');
  const w = weights || new Array(y.length).fill(1);
  const lineFit = fitMultiLinear(X, y.map(Math.log), w);
  const a = Math.exp(lineFit.intercept);
  const coeffs = lineFit.coeffs;
  const predict = xRow => a * Math.exp(xRow.reduce((s, v, j) => s + v * coeffs[j], 0));
  return { type: 'multi-exponential', a, coeffs, r2: computeR2MultiWeighted(X, y, predict, w), predict };
}

function formatMultiLinearEquation({ intercept, coeffs }, varNames) {
  const terms = coeffs.map((c, j) => `${fmtCoef(c)}*${varNames[j]}`);
  return `${fmtCoef(intercept)} + ${terms.join(' + ')}`;
}

// ---------------------------------------------------------------------------
// Weight penalization: ridge (L2), lasso (L1), and elastic net (a mix of
// both) for multi-variable regression. Unlike fitMultiLinear above, these
// don't just minimize squared error -- they minimize squared error PLUS a
// penalty on how large the coefficients get, which: (1) keeps a model with
// several correlated X columns from blowing up any one coefficient trying
// to split credit between them (ridge's specialty), and/or (2) can shrink
// a coefficient all the way to exactly 0, effectively dropping that
// variable (lasso's specialty -- useful as a form of automatic variable
// selection). Elastic net (alpha between 0 and 1) blends the two.
//
// Ridge has a closed-form solution (same normal-equations solve
// fitMultiLinear already uses, just with lambda added to the diagonal).
// Lasso/elastic net have no closed form because the L1 penalty isn't
// differentiable at 0, so those use coordinate descent -- the standard
// algorithm for this (same one glmnet/scikit-learn use under the hood):
// optimize one coefficient at a time, holding all the others fixed, via a
// "soft threshold" update, and repeat until nothing moves.

// Standardizes every X column (weighted mean 0, weighted variance 1) and
// centers y -- coordinate descent's soft-threshold step assumes every
// column is on a comparable scale, otherwise the penalty bites a
// large-raw-scale column harder than a small-raw-scale one for no
// principled reason. Shared by fitElasticNet and the auto-lambda search
// below so both standardize the exact same way.
function standardizeDesignMatrix(X, y, weights) {
  const n = X.length, k = X[0].length;
  const w = weights || new Array(n).fill(1);
  const wSum = w.reduce((s, v) => s + v, 0);
  const means = new Array(k), sds = new Array(k);
  const Xs = Array.from({ length: n }, () => new Array(k));
  for (let j = 0; j < k; j++) {
    let mean = 0; for (let i = 0; i < n; i++) mean += w[i] * X[i][j]; mean /= wSum;
    let variance = 0; for (let i = 0; i < n; i++) variance += w[i] * (X[i][j] - mean) ** 2; variance /= wSum;
    const sd = Math.sqrt(variance) || 1;
    means[j] = mean; sds[j] = sd;
    for (let i = 0; i < n; i++) Xs[i][j] = (X[i][j] - mean) / sd;
  }
  let yMean = 0; for (let i = 0; i < n; i++) yMean += w[i] * y[i]; yMean /= wSum;
  const ys = y.map(v => v - yMean);
  return { Xs, ys, means, sds, yMean, w, wSum, n, k };
}
function softThreshold(z, gamma) {
  if (z > gamma) return z - gamma;
  if (z < -gamma) return z + gamma;
  return 0;
}

// Elastic net: minimizes weighted squared error + lambda*alpha*sum(|b_j|)
// + lambda*(1-alpha)/2*sum(b_j^2). alpha=1 is pure lasso, alpha=0 is pure
// ridge (though fitRidge below uses ridge's own closed form instead, which
// is exact and doesn't need iterating), anything between is a genuine
// elastic-net blend. Coordinate descent tracks a running residual vector
// and updates it incrementally as each coefficient changes (the standard
// efficient implementation), rather than recomputing every prediction from
// scratch on every pass.
function fitElasticNet(X, y, { lambda = 1, alpha = 1, iterations = 1000, tol = 1e-8, weights = null } = {}) {
  const { Xs, ys, means, sds, yMean, w, k, n } = standardizeDesignMatrix(X, y, weights);
  const colSS = new Array(k).fill(0);
  for (let j = 0; j < k; j++) for (let i = 0; i < n; i++) colSS[j] += w[i] * Xs[i][j] * Xs[i][j];

  let beta = new Array(k).fill(0);
  let resid = ys.slice(); // ys - Xs*beta; starts at ys since beta starts at 0
  const l1 = lambda * alpha, l2 = lambda * (1 - alpha);

  for (let iter = 0; iter < iterations; iter++) {
    let maxChange = 0;
    for (let j = 0; j < k; j++) {
      let rho = 0;
      for (let i = 0; i < n; i++) rho += w[i] * Xs[i][j] * (resid[i] + beta[j] * Xs[i][j]);
      const z = colSS[j] + l2;
      const newBeta = z > 0 ? softThreshold(rho, l1) / z : 0;
      const delta = newBeta - beta[j];
      if (delta !== 0) { for (let i = 0; i < n; i++) resid[i] -= delta * Xs[i][j]; beta[j] = newBeta; }
      maxChange = Math.max(maxChange, Math.abs(delta));
    }
    if (maxChange < tol) break;
  }

  const coeffs = beta.map((b, j) => b / sds[j]);
  const intercept = yMean - coeffs.reduce((s, c, j) => s + c * means[j], 0);
  const predict = xRow => intercept + xRow.reduce((s, v, j) => s + v * coeffs[j], 0);
  let ssRes = 0; for (let i = 0; i < n; i++) ssRes += w[i] * (y[i] - predict(X[i])) ** 2;
  return { type: 'elastic-net', intercept, coeffs, lambda, alpha, nonzero: coeffs.filter(c => c !== 0).length, r2: computeR2MultiWeighted(X, y, predict, w), predict };
}
// Ridge alone: y = b0 + Xb, minimizing ||y-Xb||^2 + lambda*sum(b_j^2),
// intercept NOT penalized. Closed-form via the same normal-equations solve
// fitMultiLinear uses, just with lambda added to the diagonal for every
// coefficient except the intercept's own row/col (index 0) -- no iterating
// needed, unlike lasso/elastic net above.
function fitRidge(X, y, { lambda = 1, weights = null } = {}) {
  const n = X.length, k = X[0].length, terms = k + 1;
  const w = weights || new Array(n).fill(1);
  const A = Array.from({ length: terms }, () => new Array(terms).fill(0));
  const b = new Array(terms).fill(0);
  for (let i = 0; i < n; i++) {
    const row = [1, ...X[i]];
    for (let r = 0; r < terms; r++) { for (let c = 0; c < terms; c++) A[r][c] += w[i] * row[r] * row[c]; b[r] += w[i] * row[r] * y[i]; }
  }
  for (let j = 1; j < terms; j++) A[j][j] += lambda;
  const solved = solveLinearSystem(A, b);
  const intercept = solved[0], coeffs = solved.slice(1);
  const predict = xRow => intercept + xRow.reduce((s, v, j) => s + v * coeffs[j], 0);
  let ssRes = 0; for (let i = 0; i < n; i++) ssRes += w[i] * (y[i] - predict(X[i])) ** 2;
  return { type: 'ridge', intercept, coeffs, lambda, r2: computeR2MultiWeighted(X, y, predict, w), predict };
}

// lambda_max: the smallest lambda (at a given alpha) that drives every
// lasso-penalized coefficient to exactly 0 -- the standard glmnet
// convention for picking a sane SEARCH RANGE, since "large enough to zero
// everything out" depends entirely on the data's own scale and
// correlations, not a fixed number that would work the same on every
// dataset. On standardized columns, coordinate j first leaves 0 exactly
// when |rho_j| (at beta=0, rho_j = sum(w*Xs_j*ys)) exceeds lambda*alpha, so
// the max over j IS that threshold.
function lassoLambdaMax(X, y, alpha, weights = null) {
  const { Xs, ys, w, k, n } = standardizeDesignMatrix(X, y, weights);
  let maxRho = 0;
  for (let j = 0; j < k; j++) {
    let rho = 0; for (let i = 0; i < n; i++) rho += w[i] * Xs[i][j] * ys[i];
    maxRho = Math.max(maxRho, Math.abs(rho));
  }
  return alpha > 0 ? maxRho / alpha : maxRho || 1;
}

// Auto-selects lambda (and, if alpha isn't pinned, alpha too) via the same
// internal FIT/CHECK split + held-out-R² discipline as fitARIMAAuto and
// fitProphetStyleAuto -- consistent with every other "Auto" fit in this
// file. candidateAlphas defaults to lasso/elastic-net-mix/ridge so a single
// call can pick whichever of the three actually helps THIS dataset, rather
// than forcing the caller to already know which one to try.
const PENALTY_LAMBDA_FRACTIONS = [0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1];
function fitPenalizedAuto(X, y, { weights = null, candidateAlphas = [1, 0.5, 0] } = {}) {
  const n = X.length, k = X[0].length;
  if (n < k + 8) throw new Error(`Need more rows for penalized-regression auto lambda selection (have ${n}, ${k} X columns).`);
  const fitLen = Math.max(k + 4, Math.floor(n * 0.7));
  const fitX = X.slice(0, fitLen), fitY = y.slice(0, fitLen), fitW = weights ? weights.slice(0, fitLen) : null;
  const checkX = X.slice(fitLen), checkY = y.slice(fitLen), checkW = weights ? weights.slice(fitLen) : null;

  let best = null;
  if (checkX.length >= 3) {
    for (const alpha of candidateAlphas) {
      const lambdaMax = alpha > 0 ? lassoLambdaMax(fitX, fitY, alpha, fitW) : lassoLambdaMax(fitX, fitY, 1, fitW) * 10; // pure ridge has no lambda_max of its own -- borrow lasso's scale and search wider
      for (const frac of PENALTY_LAMBDA_FRACTIONS) {
        const lambda = lambdaMax * frac;
        let fit; try { fit = fitElasticNet(fitX, fitY, { lambda, alpha, weights: fitW }); } catch (e) { continue; }
        let ssRes = 0, ssTot = 0;
        const cw = checkW || new Array(checkX.length).fill(1);
        const checkMean = checkY.reduce((s, v, i) => s + cw[i] * v, 0) / cw.reduce((s, v) => s + v, 0);
        for (let i = 0; i < checkX.length; i++) { ssRes += cw[i] * (checkY[i] - fit.predict(checkX[i])) ** 2; ssTot += cw[i] * (checkY[i] - checkMean) ** 2; }
        const checkR2 = ssTot === 0 ? 1 : 1 - ssRes / ssTot;
        if (!best || checkR2 > best.checkR2) best = { alpha, lambda, checkR2 };
      }
    }
  }
  if (!best) best = { alpha: 0.5, lambda: 0 }; // too little data to validate a choice -- fall back to plain OLS (lambda=0)
  const final = fitElasticNet(X, y, { lambda: best.lambda, alpha: best.alpha, weights });
  return { ...final, autoCheckR2: best.checkR2 };
}

// Regularized polynomial: fits a HIGHER-degree polynomial than
// runRegression's own discrete degree search normally risks (runRegression
// caps at maxDegree=3 by default specifically because an unpenalized
// degree-4/5 fit on a short series chases noise), then lets ridge's own
// penalty control how much of that extra flexibility actually gets used --
// auto-selected the same FIT/CHECK way fitPenalizedAuto already works,
// rather than a human picking a flat degree cutoff. This is the single-X
// candidate-pool's entry point into weight penalization: a different
// mechanism for controlling model complexity (shrinkage, not a discrete
// degree choice) than every other single-X candidate in the pool uses, so
// it's a genuinely new thing to test there, not just another curve shape.
// x is rescaled to roughly [-1,1] first (xMid/xHalfRange) purely for
// numerical conditioning -- raw x^5 on, say, a "year" column with x~2000
// would be astronomically large before standardizeDesignMatrix even gets a
// chance to rescale it, which can blow up floating-point precision well
// before the ridge penalty ever gets involved.
function fitRegularizedPolynomial(xs, ys, { maxDegree = 5, weights = null } = {}) {
  const n = xs.length;
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  const xMid = (xMin + xMax) / 2, xHalfRange = (xMax - xMin) / 2 || 1;
  const scaled = xs.map(x => (x - xMid) / xHalfRange);
  const X = scaled.map(x => Array.from({ length: maxDegree }, (_, p) => x ** (p + 1)));
  const fit = fitPenalizedAuto(X, ys, { weights, candidateAlphas: [0] }); // ridge only -- see comment above
  const predict = x => {
    const xs_ = (x - xMid) / xHalfRange;
    return fit.intercept + fit.coeffs.reduce((s, c, p) => s + c * xs_ ** (p + 1), 0);
  };
  let ssRes = 0, ssTot = 0;
  const w = weights || new Array(n).fill(1);
  const wSum = w.reduce((s, v) => s + v, 0);
  const yMean = ys.reduce((s, y, i) => s + w[i] * y, 0) / wSum;
  for (let i = 0; i < n; i++) { ssRes += w[i] * (ys[i] - predict(xs[i])) ** 2; ssTot += w[i] * (ys[i] - yMean) ** 2; }
  const r2 = ssTot === 0 ? 1 : 1 - ssRes / ssTot;
  return { type: 'regularized-polynomial', maxDegree, lambda: fit.lambda, coeffs: fit.coeffs, intercept: fit.intercept, r2, predict };
}

function formatMultiExponentialEquation({ a, coeffs }, varNames) {
  const terms = coeffs.map((c, j) => `${fmtCoef(c)}*${varNames[j]}`);
  return `${fmtCoef(a)} * e^(${terms.join(' + ')})`;
}

// ---------------------------------------------------------------------------
// Standardizing features for IMPORTANCE comparison -- putting several X
// columns on the same scale so a multi-variable model's coefficients can be
// read as "which variable moves y the most", not just "which has the
// biggest raw units". A plain z-score ((x-mean)/sd) answers that correctly
// only when the feature's own spread is well-behaved; on a SKEWED feature, a
// handful of extreme values inflate the std, which squashes everyone else's
// z-score toward 0 and makes that variable look artificially UNimportant
// next to a better-behaved one with the same real effect size.
//
// Two methods:
//   'zscore' -- the usual z-score, but mean/sd are computed from the
//   PERCENTILE-TRIMMED core (5th-95th, same trim findOptimalHistogramBins
//   already uses elsewhere in this file) rather than the raw data, so a few
//   outliers don't single-handedly set everyone else's scale. Every point
//   still gets a z-score (nothing is dropped) -- only the mean/sd estimate
//   itself ignores the tails.
//   'normal-quantile' -- rank-based inverse-normal transform (aka RankIT /
//   Blom's formula, the same order-statistic formula shapiroWilkTest
//   already uses for its own reference distribution): convert each value to
//   its rank, map that rank to a quantile, then look up that quantile's
//   position on a standard normal curve. This is fully distribution-free --
//   it doesn't matter whether the original feature was skewed, bimodal, or
//   had a heavy tail, every transformed feature comes out with EXACTLY the
//   same (standard normal) shape, so coefficients built on top of them are
//   always comparing like with like. The tradeoff: it's a rank transform,
//   so it only preserves ORDER within a feature, not the original spacing
//   between values -- two points that were close together in the raw data
//   end up EXACTLY as far apart (in rank terms) as two points that were far
//   apart, as long as no other points sit between them.
function zScoreStandardize(values, { trimPercentile = 0.05 } = {}) {
  const n = values.length;
  const sorted = [...values].sort((a, b) => a - b);
  const lo = sorted[Math.floor(trimPercentile * n)];
  const hi = sorted[Math.min(n - 1, Math.ceil((1 - trimPercentile) * n) - 1)];
  const core = values.filter(v => v >= lo && v <= hi);
  const coreN = core.length || n;
  const corePool = core.length ? core : values;
  const mean = corePool.reduce((s, v) => s + v, 0) / coreN;
  const sd = Math.sqrt(corePool.reduce((s, v) => s + (v - mean) ** 2, 0) / coreN) || 1;
  return values.map(v => (v - mean) / sd);
}
function normalQuantileStandardize(values) {
  const n = values.length;
  // Average ranks for ties (the standard, textbook way to rank data with
  // repeated values) -- an untied rank would arbitrarily break ties by
  // original order, which would make the transform non-deterministic with
  // respect to which value "deserves" the higher quantile.
  const order = values.map((v, i) => i).sort((a, b) => values[a] - values[b]);
  const ranks = new Array(n);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && values[order[j + 1]] === values[order[i]]) j++;
    const avgRank = (i + j) / 2 + 1; // 1-indexed average rank across the tied block
    for (let k = i; k <= j; k++) ranks[order[k]] = avgRank;
    i = j + 1;
  }
  return ranks.map(r => studentTInverseNormalApprox((r - 0.375) / (n + 0.25)));
}
// Skewness (Fisher-Pearson, population formula -- consistent with this
// project's other skewness usage, e.g. skewNormalErrorFit's seed estimate).
function sampleSkewness(values) {
  const n = values.length;
  const mean = values.reduce((s, v) => s + v, 0) / n;
  const sd = Math.sqrt(values.reduce((s, v) => s + (v - mean) ** 2, 0) / n);
  if (sd === 0) return 0;
  return values.reduce((s, v) => s + ((v - mean) / sd) ** 3, 0) / n;
}
// 'auto' picks the normal-quantile transform only when there's a REAL,
// detectable skew to protect against -- Shapiro-Wilk (reused as-is, same
// calibrated threshold the rest of this file already trusts) flags "this
// doesn't look like a symmetric, well-behaved distribution" ,and a plain
// skewness magnitude check confirms it's actually lopsided (SW alone would
// also fire on e.g. a heavy-tailed but SYMMETRIC distribution, where the
// trimmed z-score already handles the problem fine and a rank transform
// would just throw away real spacing information for no reason).
const SKEW_STANDARDIZE_THRESHOLD = 0.75;
function standardizeForImportance(values, { method = 'auto' } = {}) {
  let chosen = method;
  if (method === 'auto') {
    const sw = shapiroWilkTest(values);
    const skew = sampleSkewness(values);
    chosen = (sw && shapiroWilkLooksNonNull(sw.pValue) && Math.abs(skew) > SKEW_STANDARDIZE_THRESHOLD) ? 'normal-quantile' : 'zscore';
  }
  const standardized = chosen === 'normal-quantile' ? normalQuantileStandardize(values) : zScoreStandardize(values);
  return { method: chosen, values: standardized };
}

// Fits y = a * x^b — a constant-percentage relationship between X and Y
// (common for scaling laws). Linearized as ln(y) = ln(a) + b*ln(x); needs
// every X and Y to be positive.
function fitPower(xs, ys, weights = null) {
  if (xs.some(x => x <= 0)) throw new Error('Power fit needs every X value to be greater than 0.');
  if (ys.some(y => y <= 0)) throw new Error('Power fit needs every Y value to be greater than 0.');
  const w = weights || new Array(xs.length).fill(1);
  // Same reasoning as fitExponential's CI above: ln(y) = ln(a) + b*ln(x)
  // is a straight line in (ln x, ln y) space, so reuse that OLS fit's
  // exact CI instead of re-deriving one.
  const lineFit = fitPolynomial(xs.map(Math.log), ys.map(Math.log), 1, w);
  const a = Math.exp(lineFit.coeffs[0]);
  const b = lineFit.coeffs[1];
  const predict = x => a * Math.pow(x, b);
  const ci = lineFit.ci && {
    exact: true, df: lineFit.ci.df, tCritical: lineFit.ci.tCritical,
    params: {
      a: { lower: Math.exp(lineFit.ci.coeffs[0].lower), upper: Math.exp(lineFit.ci.coeffs[0].upper) },
      b: { lower: lineFit.ci.coeffs[1].lower, upper: lineFit.ci.coeffs[1].upper },
    },
  };
  return { type: 'power', a, b, r2: computeR2Weighted(xs, ys, predict, w), predict, ci };
}

// Fits y = a * ln(x) + b — fast initial change that levels off, without
// ever fully plateauing the way the S-curve does. Needs every X positive.
function fitLogarithmic(xs, ys, weights = null) {
  const w = weights || new Array(xs.length).fill(1);
  // ln(x) is undefined at x<=0, but a dataset whose X naturally starts at
  // or below 0 (e.g. "ply 0" in a game-tree dataset, or a year expressed
  // as an offset from some baseline) shouldn't be flatly rejected just
  // because of where its own index happens to start. Auto-shift X so
  // every value is positive instead: shift comes from this call's own
  // data (so each bootstrap resample picks its own, which widens the CI
  // on shifted data), chosen so the smallest
  // shifted X lands at exactly 1 (ln(1)=0, a clean, arbitrary-epsilon-free
  // anchor) rather than picking some tiny fudge factor.
  const minX = Math.min(...xs);
  const shift = minX > 0 ? 0 : 1 - minX;
  const shiftedXs = shift === 0 ? xs : xs.map(x => x + shift);
  // Plain OLS with ln(x+shift) as the input feature — unlike fitExponential/
  // fitPower, Y itself is never transformed, so lineFit's CI needs no
  // exp() back-transform at all, just relabeling (coeffs[0] is b here,
  // coeffs[1] is a — see the assignments right below).
  const lineFit = fitPolynomial(shiftedXs.map(Math.log), ys, 1, w);
  const b = lineFit.coeffs[0];
  const a = lineFit.coeffs[1];
  const predict = x => a * Math.log(x + shift) + b;
  const ci = lineFit.ci && {
    exact: true, df: lineFit.ci.df, tCritical: lineFit.ci.tCritical,
    params: {
      b: { lower: lineFit.ci.coeffs[0].lower, upper: lineFit.ci.coeffs[0].upper },
      a: { lower: lineFit.ci.coeffs[1].lower, upper: lineFit.ci.coeffs[1].upper },
    },
  };
  return { type: 'logarithmic', a, b, shift, r2: computeR2Weighted(xs, ys, predict, w), predict, ci };
}

function formatExponentialEquation({ a, b }) {
  return `${fmtCoef(a)} * e^(${fmtCoef(b)}*x)`;
}

// Fits y = a*e^(b*u) + c via Adam (adaptive per-parameter step sizes), for
// whatever `u` the caller supplies — u=x gives the exponential-with-offset
// fit below; u=ln(x) gives the power-law-with-offset fit (a*x^b+c) further
// down, since a*e^(b*ln(x)) = a*x^b. Shared because it's the same nonlinear
// shape and the same hard-to-optimize surface either way: plain gradient
// descent needed 50,000+ iterations to even approach the right answer on a
// test decay curve, because a, b, and c pull the loss at very different
// scales — Adam's per-parameter scaling gets the same case right in 4,000.
function fitAExpBUPlusC(us, ys, { iters = 4000, lr = 0.1, beta1 = 0.9, beta2 = 0.999, eps = 1e-8 } = {}) {
  const n = us.length;
  const mean = arr => arr.reduce((s, v) => s + v, 0) / arr.length;
  const uMean = mean(us);
  const uStd = Math.sqrt(mean(us.map(u => (u - uMean) ** 2))) || 1;
  const un = us.map(u => (u - uMean) / uStd);

  const yScale = arrayMax(ys.map(Math.abs)) || 1;
  const yn = ys.map(y => y / yScale);
  const yMeanN = mean(yn);

  // Clamps the exponent before exponentiating — without this, a bad step
  // early in training can send b*un past ~700 and overflow to Infinity,
  // which then propagates to NaN and never recovers.
  const safeExp = z => Math.exp(Math.max(-50, Math.min(50, z)));

  // Whether the curve rises or falls depends on the sign of a AND b
  // together (a<0 with b<0 still rises, just like a>0 with b>0 does) — so a
  // single "guess the direction from correlation" start can lock onto the
  // wrong region and never recover (verified: it did, on a decaying curve
  // with a<0). Trying all 4 sign combinations and keeping whichever
  // converges best sidesteps that instead of trying to out-guess it.
  let best = null;
  for (const a0 of [1, -1]) {
    for (const b0 of [1, -1]) {
      let a = a0, b = b0, c = yMeanN;
      let ma = 0, mb = 0, mc = 0, va = 0, vb = 0, vc = 0;
      let diverged = false;

      for (let it = 1; it <= iters; it++) {
        let ga = 0, gb = 0, gc = 0;
        for (let i = 0; i < n; i++) {
          const e = safeExp(b * un[i]);
          const err = (a * e + c) - yn[i];
          ga += err * e;
          gb += err * a * e * un[i];
          gc += err;
        }
        ga = 2 * ga / n; gb = 2 * gb / n; gc = 2 * gc / n;

        ma = beta1 * ma + (1 - beta1) * ga; va = beta2 * va + (1 - beta2) * ga * ga;
        mb = beta1 * mb + (1 - beta1) * gb; vb = beta2 * vb + (1 - beta2) * gb * gb;
        mc = beta1 * mc + (1 - beta1) * gc; vc = beta2 * vc + (1 - beta2) * gc * gc;

        const bc1 = 1 - beta1 ** it, bc2 = 1 - beta2 ** it;
        a -= lr * (ma / bc1) / (Math.sqrt(va / bc2) + eps);
        b -= lr * (mb / bc1) / (Math.sqrt(vb / bc2) + eps);
        c -= lr * (mc / bc1) / (Math.sqrt(vc / bc2) + eps);
        if (![a, b, c].every(Number.isFinite)) { diverged = true; break; }
      }
      if (diverged) continue;

      let ssRes = 0, ssTot = 0;
      for (let i = 0; i < n; i++) {
        ssRes += (yn[i] - (a * safeExp(b * un[i]) + c)) ** 2;
        ssTot += (yn[i] - yMeanN) ** 2;
      }
      const r2 = ssTot === 0 ? 1 : 1 - ssRes / ssTot;
      if (!best || r2 > best.r2) best = { a, b, c, r2 };
    }
  }
  if (!best) return null;

  // Undo the u normalization: b*un = b*(u-uMean)/uStd = (b/uStd)*u - b*uMean/uStd
  // e^(that) = e^(-b*uMean/uStd) * e^((b/uStd)*u) — the constant factor just
  // folds into a. Undo the y scaling by multiplying a and c back out.
  const finalB = best.b / uStd;
  const finalA = best.a * Math.exp(-(best.b * uMean) / uStd) * yScale;
  const finalC = best.c * yScale;
  return { a: finalA, b: finalB, c: finalC };
}

// Fits y = a*e^(b*x) + c — like the plain exponential fit above, but lets
// the curve level off at any value c instead of being forced toward 0.
// (Desmos's exp(ax+b)+c is the same shape: exp(ax+b) = e^b * e^(ax), so
// that b just becomes this a's scale — same 3 free numbers either way.)
function fitExponentialOffset(xs, ys, opts) {
  if (xs.length < 4) throw new Error('Need at least 4 data points to fit an exponential-with-offset curve.');
  const fit = fitAExpBUPlusC(xs, ys, opts);
  if (!fit) throw new Error('The exponential-with-offset fit did not converge for this data.');
  const predict = x => fit.a * Math.exp(fit.b * x) + fit.c;
  return { type: 'exponential-offset', a: fit.a, b: fit.b, c: fit.c, r2: computeR2(xs, ys, predict), predict };
}

function formatExponentialOffsetEquation({ a, b, c }) {
  const sign = c >= 0 ? '+' : '-';
  return `${fmtCoef(a)} * e^(${fmtCoef(b)}*x) ${sign} ${fmtCoef(Math.abs(c))}`;
}
function formatPowerEquation({ a, b }) {
  return `${fmtCoef(a)} * x^${fmtCoef(b)}`;
}

// Fits y = a*x^b + c — the plain power fit, but able to level off at any
// value c instead of always decaying to 0. Since a*e^(b*ln(x)) = a*x^b,
// this is the exact same nonlinear shape as the exponential-with-offset fit
// above with u=ln(x) substituted for x — so it reuses that same Adam fit.
// Needs every X positive (ln(x) is undefined otherwise).
function fitPowerOffset(xs, ys, opts) {
  if (xs.some(x => x <= 0)) throw new Error('Power-with-offset fit needs every X value to be greater than 0.');
  if (xs.length < 4) throw new Error('Need at least 4 data points to fit a power-with-offset curve.');
  const fit = fitAExpBUPlusC(xs.map(Math.log), ys, opts);
  if (!fit) throw new Error('The power-with-offset fit did not converge for this data.');
  const predict = x => fit.a * Math.pow(x, fit.b) + fit.c;
  return { type: 'power-offset', a: fit.a, b: fit.b, c: fit.c, r2: computeR2(xs, ys, predict), predict };
}

function formatPowerOffsetEquation({ a, b, c }) {
  const sign = c >= 0 ? '+' : '-';
  return `${fmtCoef(a)} * x^${fmtCoef(b)} ${sign} ${fmtCoef(Math.abs(c))}`;
}
function formatLogarithmicEquation({ a, b, shift }) {
  const sign = b >= 0 ? '+' : '-';
  const xTerm = shift ? `(x + ${fmtCoef(shift)})` : '(x)';
  const shiftNote = shift ? `  (X auto-shifted by +${fmtCoef(shift)} so every value is > 0 before taking ln)` : '';
  return `${fmtCoef(a)} * ln${xTerm} ${sign} ${fmtCoef(Math.abs(b))}${shiftNote}`;
}

// Fits y = a/x + b — approaches a flat asymptote (b) as x grows, unlike the
// power fit which decays all the way to 0. Linearized as a straight line
// against the feature 1/x; needs every X to be nonzero.
function fitReciprocal(xs, ys) {
  if (xs.some(x => x === 0)) throw new Error('Reciprocal fit needs every X value to be nonzero.');
  const lineFit = fitPolynomial(xs.map(x => 1 / x), ys, 1);
  const b = lineFit.coeffs[0];
  const a = lineFit.coeffs[1];
  const predict = x => a / x + b;
  return { type: 'reciprocal', a, b, r2: computeR2(xs, ys, predict), predict };
}

function formatReciprocalEquation({ a, b }) {
  const sign = b >= 0 ? '+' : '-';
  return `${fmtCoef(a)} / x ${sign} ${fmtCoef(Math.abs(b))}`;
}

// With the straight-line term, the line's total rise or fall across the data is limited to this many times the
// data's y-range (the sine is re-fitted with the slope held at the limit when the free fit goes beyond it).
// Held-out backtest (373 real series, fit on 70%, score last 30%; mean change in R2 vs plain sine, floored at -1):
// no limit +0.018, cap 1 +0.034, cap 0.5 +0.042, cap 0.3 +0.044 [0.000, 0.086], cap 0.2 +0.011, cap 0.1 -0.011.
// An unlimited line can run away on short series (e.g. Rain POE 0.0 -> -24, pop vs gov seats 0.05 -> -148).
const SINE_LINE_MAX_DRIFT = 0.3;

// Fits y = a*sin(b*x + c) + d — a repeating wave: a = height above/below the
// midline, b = how fast it cycles, c = how far it's shifted sideways, d =
// the midline itself.
// For a FIXED frequency the other three numbers are an ordinary straight-line
// fit (y = A*sin(wx) + B*cos(wx) + d, with a = sqrt(A^2+B^2) and c = atan2(B, A)),
// so only the frequency needs searching. Gradient descent from a few guessed
// frequencies (the old method) got stuck: on a year of daily temperatures
// (one cycle, 365 rows) it found R^2 0.01 where the best sine gets 0.995.
// Now: scan frequencies from 0.25 to 12 cycles across the data in steps of
// 0.05, solve the line fit at each, then polish the best one by golden-section
// search. `iters` and `lr` are accepted for compatibility and ignored.
function fitSinusoidal(xs, ys, { iters, lr, trend = false, maxDrift = SINE_LINE_MAX_DRIFT, near = null } = {}) {
  const n = xs.length;
  if (n < (trend ? 5 : 4)) throw new Error(`Need at least ${trend ? 5 : 4} data points to fit a sinusoidal curve${trend ? ' with a straight-line term' : ''}.`);
  const mean = arr => arr.reduce((s, v) => s + v, 0) / arr.length;
  const xMean = mean(xs), yMean = mean(ys);
  const xc = xs.map(x => x - xMean);
  const span = arrayMax(xs) - arrayMin(xs);
  if (!(span > 0)) throw new Error('Every X value is identical — cannot fit a sinusoidal curve.');
  const xScale = span / 2; // keeps the straight-line column the same size as the sin/cos columns
  let yLo = Infinity, yHi = -Infinity;
  for (const y of ys) { if (y < yLo) yLo = y; if (y > yHi) yHi = y; }
  const yRange = yHi - yLo;
  const k = trend ? 4 : 3;

  // Least squares for one frequency w. Columns: sin(w x), cos(w x), 1 (and x when trend = true).
  // Returns { sse, A, B, d, e } or null when the system is singular.
  const solveAt = w => {
    const M = Array.from({ length: k }, () => new Array(k).fill(0)), v = new Array(k).fill(0);
    const row = new Array(k);
    for (let i = 0; i < n; i++) {
      row[0] = Math.sin(w * xc[i]); row[1] = Math.cos(w * xc[i]); row[2] = 1;
      if (trend) row[3] = xc[i] / xScale;
      for (let a = 0; a < k; a++) { const ra = row[a]; const Ma = M[a]; for (let b = a; b < k; b++) Ma[b] += ra * row[b]; v[a] += ra * ys[i]; }
    }
    for (let a = 1; a < k; a++) for (let b = 0; b < a; b++) M[a][b] = M[b][a];
    let sol;
    try { sol = solveLinearSystem(M, v); } catch (e) { return null; }
    if (!sol || !sol.every(Number.isFinite)) return null;
    let [A, B, d] = sol, e = trend ? sol[3] / xScale : 0;
    let capped = false;
    if (trend && Number.isFinite(maxDrift) && yRange > 0) {
      const lim = maxDrift * yRange / span;
      if (Math.abs(e) > lim) {
        // hold the slope at the limit and re-solve the sine and midline on y - e*x
        e = Math.sign(e) * lim; capped = true;
        const M3 = Array.from({ length: 3 }, () => new Array(3).fill(0)), v3 = [0, 0, 0];
        for (let i = 0; i < n; i++) {
          const row = [Math.sin(w * xc[i]), Math.cos(w * xc[i]), 1], t = ys[i] - e * xc[i];
          for (let a = 0; a < 3; a++) { for (let b = 0; b < 3; b++) M3[a][b] += row[a] * row[b]; v3[a] += row[a] * t; }
        }
        let s3;
        try { s3 = solveLinearSystem(M3, v3); } catch (err) { return null; }
        if (!s3 || !s3.every(Number.isFinite)) return null;
        [A, B, d] = s3;
      }
    }
    let sse = 0;
    for (let i = 0; i < n; i++) sse += (ys[i] - (A * Math.sin(w * xc[i]) + B * Math.cos(w * xc[i]) + d + e * xc[i])) ** 2;
    return { sse, A, B, d, e, w, capped };
  };

  const wOf = cycles => 2 * Math.PI * cycles / span;
  let best = null;
  // near = { cycles, half } limits the scan to that many cycles either side of a known good frequency (the
  // confidence-interval refits use it: ~3x faster; the coverage and intervals matched the full scan on clear signals
  // and on 3 of 4 real series, and it blocks far-off frequency jumps that made the 24-row air travel interval absurd). Falls back to the full scan.
  const STEP = 0.05, MAX_CYCLES = 12;
  let scanLo = 0.25, scanHi = MAX_CYCLES;
  if (near && Number.isFinite(near.cycles)) { scanLo = Math.max(0.25, near.cycles - near.half); scanHi = Math.min(MAX_CYCLES, near.cycles + near.half); }
  for (let cyc = scanLo; cyc <= scanHi + 1e-9; cyc += STEP) {
    const r = solveAt(wOf(cyc));
    if (r && (!best || r.sse < best.sse)) { best = r; best.cyc = cyc; }
  }
  if (!best && near) return fitSinusoidal(xs, ys, { iters, lr, trend, maxDrift });
  if (!best) throw new Error('The sinusoidal fit did not converge for this data.');

  // polish: golden-section search on the frequency inside one grid step either side
  let lo = Math.max(0.05, best.cyc - STEP), hi = best.cyc + STEP;
  const g = (Math.sqrt(5) - 1) / 2;
  let x1 = hi - g * (hi - lo), x2 = lo + g * (hi - lo), f1 = solveAt(wOf(x1)), f2 = solveAt(wOf(x2));
  for (let it = 0; it < 40 && f1 && f2; it++) {
    if (f1.sse < f2.sse) { hi = x2; x2 = x1; f2 = f1; x1 = hi - g * (hi - lo); f1 = solveAt(wOf(x1)); }
    else { lo = x1; x1 = x2; f1 = f2; x2 = lo + g * (hi - lo); f2 = solveAt(wOf(x2)); }
  }
  for (const f of [f1, f2]) if (f && f.sse < best.sse) best = f;

  const a = Math.hypot(best.A, best.B), c0 = Math.atan2(best.B, best.A), b = best.w, d = best.d, e = best.e;
  // y = A sin(w*(x-xMean)) + B cos(w*(x-xMean)) + d + e*(x-xMean)
  //   = a sin(w*x + c0 - w*xMean) + (d - e*xMean) + e*x
  const c = c0 - b * xMean;
  const intercept = d - e * xMean;
  const predict = trend ? (x => a * Math.sin(b * x + c) + intercept + e * x) : (x => a * Math.sin(b * x + c) + d);
  const out = { type: 'sinusoidal', a, b, c, d: trend ? intercept : d, r2: computeR2(xs, ys, predict), predict };
  if (trend) { out.e = e; out.driftCapped = !!best.capped; } // slope of the straight-line term; capped = held at the limit
  return out;
}
// Sine plus a straight line: y = a*sin(b*x + c) + d + e*x. Same frequency search; the line lets it follow a
// seasonal pattern that also drifts up or down.
// Is there a clear wave? Compares the sine fit with the plain alternative (the mean for sine, a straight line for
// sine + line) by the BIC-style evidence n*ln(SSE_plain / SSE_sine) against multiplier * 3 * ln(n) (the sine adds 3
// parameters: amplitude, phase, frequency). The page falls back to the plain model when this is not met.
// Held-out backtest (372 real series, fit on 70%, score last 30%, mean R2 change vs always using the sine, floored at -1):
// multiplier 2: +0.077 (sine) / +0.147 (sine + line, scored against a line); 4: +0.087 / +0.167; 6: +0.098 / +0.168;
// 8: +0.092 / +0.169; 12: +0.076 / +0.161; 16: +0.045 / +0.131. Flat from 4 to 10; 7 sits in the middle. On series where
// the sine fits well on the whole dataset (R2 > 0.7) the gate is neutral to slightly positive (+0.01 to +0.03).
const SINE_BIC_MULTIPLIER = 7;
function sineWaveEvidence(xs, ys, fit, { trend = false, multiplier = SINE_BIC_MULTIPLIER } = {}) {
  const n = xs.length;
  let plain;
  if (trend) plain = fitPolynomial(xs, ys, 1).predict;
  else { const m = ys.reduce((a, v) => a + v, 0) / n; plain = () => m; }
  let sseP = 0, sseS = 0;
  for (let i = 0; i < n; i++) { sseP += (ys[i] - plain(xs[i])) ** 2; sseS += (ys[i] - fit.predict(xs[i])) ** 2; }
  const gain = n * Math.log(Math.max(sseP, 1e-300) / Math.max(sseS, 1e-300));
  const needed = multiplier * 3 * Math.log(n);
  return { gain, needed, clear: gain > needed };
}
// CI refits: a fitFn that scans only +-2 cycles around the original fit's frequency (see fitSinusoidal's `near`).
function sinusoidalRefitFn(xs, ys, fit, trend = false) {
  const span = arrayMax(xs) - arrayMin(xs);
  const cycles = fit.b * span / (2 * Math.PI);
  return (rxs, rys) => fitSinusoidal(rxs, rys, { trend, near: { cycles, half: 2 } });
}
function fitSinusoidalTrend(xs, ys, opts = {}) { return fitSinusoidal(xs, ys, { ...opts, trend: true }); }

function formatSinusoidalEquation({ a, b, c, d, e }) {
  const cSign = c >= 0 ? '+' : '-';
  const dSign = d >= 0 ? '+' : '-';
  const line = (e !== undefined && e !== null) ? ` ${e >= 0 ? '+' : '-'} ${fmtCoef(Math.abs(e))}*x` : '';
  return `${fmtCoef(a)} * sin(${fmtCoef(b)}*x ${cSign} ${fmtCoef(Math.abs(c))}) ${dSign} ${fmtCoef(Math.abs(d))}${line}`;
}

// Several of the fits below are still straight lines (y = slope*x + intercept)
// — what's different is how they handle outliers. Ordinary least squares
// (the plain "linear" fit) lets a single wild point drag the whole line
// toward it, since squaring the error makes big residuals count enormously.
// Each of them limits that in a different way.

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

// Median absolute deviation, scaled by 1.4826 so it estimates the same
// thing a standard deviation would for normally-distributed data — the
// standard way to get a robust "typical spread" that a few outliers can't
// blow up (unlike a plain standard deviation, which they easily can).
function robustSigma(values) {
  const m = median(values);
  const mad = median(values.map(v => Math.abs(v - m)));
  return 1.4826 * mad;
}

// Turns continuous weights into an n-point multiset by replicating each
// point roughly weight-proportionally (largest-remainder rounding keeps
// the total exactly n) — e.g. a point with half the average weight of
// another ends up with roughly half as many copies. This is what lets
// genericWeightedRefit below do a Tukey-biweight IRLS refit against ANY
// fitFn(xs, ys), including every resistant/robust method in this file
// (RANSAC, Theil-Sen, Huber, ...), which take no weights argument. Deterministic (no new randomness introduced),
// so results stay reproducible under the same seed.
function weightedReplicate(xs, ys, weights) {
  const n = xs.length;
  const wsum = weights.reduce((s, w) => s + w, 0);
  if (wsum <= 0) return null;
  const raw = weights.map(w => (w / wsum) * n);
  const base = raw.map(Math.floor);
  let used = base.reduce((s, v) => s + v, 0);
  const remainders = raw.map((v, i) => ({ i, frac: v - base[i] })).sort((a, b) => b.frac - a.frac);
  for (let k = 0; used < n; k++) { base[remainders[k % n].i]++; used++; }
  const rxs = [], rys = [];
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < base[i]; c++) { rxs.push(xs[i]); rys.push(ys[i]); }
  }
  return { rxs, rys };
}

// Refits ANY fitFn(xs, ys) against Tukey-biweight weights derived from its
// OWN residuals, iterating a few times (via weightedReplicate, since fitFn
// may not take a weights argument) — the same redescending M-
// estimator idea as fitTukeyBiweight/fitByIRLS below, just made to work
// with an arbitrary model instead of only a line. Exists specifically to
// counter skewed-outlier contamination inside movingBlockBootstrapParameterCI
// below: an earlier attempt there did one residual-threshold trim-and-
// refit pass and made the intercept CI WORSE (confirmed: wider, and the
// center moved further from the truth) because trimming off a fit that's
// already dragged off course by contamination misreads which points are
// the real outliers. Iterating lets a resample recover even when its first
// pass is thrown off. Validated against synthetic ground truth (ordinary
// least squares, n=60, a contiguous contaminated run of skewed/one-sided
// outliers, varying how much of n they cover): at a realistic 5% share,
// average CI width dropped from ~21 to ~1.9 while coverage of the true
// intercept improved (73/80 -> 76/80 trials); at 13% both coverage and
// width improved slightly; identical results on clean (uncontaminated)
// data in every trial, so this costs nothing when there's no contamination
// to correct for. Only degrades (slightly wider, coverage unaffected) once
// contamination reaches ~25% of the sample — past where any resampling
// method can be expected to recover the true line.
function genericWeightedRefit(fitFn, xs, ys, { iterations = 5, tuningConstant = 4.685, convergeTol = 1e-9 } = {}) {
  let fit;
  try { fit = fitFn(xs, ys); } catch (e) { return null; }
  if (typeof fit.predict !== 'function') return fit; // nothing to compute residuals from
  // Convergence probe: a handful of representative predict() outputs,
  // compared iteration to iteration — works for any fit shape (line,
  // polynomial, logistic, ...) without needing to know its parameters by
  // name. On clean (uncontaminated) data the weights are already ~1
  // everywhere, so this exits after one extra fit instead of looping the
  // full `iterations` every time — this function runs inside a
  // 150-resample bootstrap loop, so that difference matters.
  const probeX = [xs[0], xs[Math.floor(xs.length / 2)], xs[xs.length - 1]];
  let prevProbe = probeX.map(x => fit.predict(x));
  // Baseline spread from the UNWEIGHTED fit — the collapse guard below
  // measures each candidate refit against this, not against its own
  // runaway-shrunk residuals.
  const initialResiduals = xs.map((x, i) => ys[i] - fit.predict(x));
  const sigma0 = robustSigma(initialResiduals) || 1e-9;
  for (let iter = 0; iter < iterations; iter++) {
    const residuals = xs.map((x, i) => ys[i] - fit.predict(x));
    const sigma = robustSigma(residuals) || 1e-9;
    const weights = residuals.map(r => {
      const u = r / (tuningConstant * sigma);
      return Math.abs(u) <= 1 ? (1 - u * u) ** 2 : 0;
    });
    const replicated = weightedReplicate(xs, ys, weights);
    if (!replicated) break; // weights collapsed to zero — keep the last good fit
    let next;
    try { next = fitFn(replicated.rxs, replicated.rys); } catch (e) { break; }
    if (typeof next.predict !== 'function') { fit = next; break; }
    // Collapse guard: on a handful of real datasets (confirmed via
    // leave-fold-out cross-validation against this project's own data
    // corpus — see data.txt's "Cash and Domestic Stock..." and "Movie
    // Gross" groups, both degree-3 polynomial fits), this loop can run
    // away instead of converging to a robust answer: each pass
    // concentrates weight onto a shrinking, increasingly duplicate-heavy
    // point cloud, whose own residuals vanish, which sharpens the next
    // round's weights further still, until it locks onto an exactly-zero
    // "fit" that reports a perfect (but meaningless) r2=1 and looks
    // converged (it reproduces itself forever). Checking the CANDIDATE
    // fit's residual spread against where the UNWEIGHTED fit started
    // catches this: a real robust fit narrows the spread somewhat, a
    // collapsed one obliterates it. Reject and stop rather than accept a
    // fit that's "improved" by orders of magnitude more than any genuine
    // outlier removal could explain.
    const candidateResiduals = xs.map((x, i) => ys[i] - next.predict(x));
    const candidateSigma = robustSigma(candidateResiduals);
    if (candidateSigma < sigma0 * 1e-6) break;
    fit = next;
    const nextProbe = probeX.map(x => fit.predict(x));
    const maxDelta = Math.max(...nextProbe.map((v, idx) => Math.abs(v - prevProbe[idx])));
    prevProbe = nextProbe;
    if (maxDelta < convergeTol) break;
  }
  return fit;
}

// Theil-Sen: the slope is the MEDIAN of the slopes between every pair of
// points. A handful of outlier points can only contribute a handful of
// bad pairwise slopes — the median shrugs them off as long as most of the
// data agrees on the trend. For large datasets, checking every pair
// (n²/2 of them) gets expensive, so this samples a large but bounded number
// of random pairs instead once n is big enough for that to matter.
function fitTheilSen(xs, ys, { maxPairs = 200000, seed = RNG_SEED } = {}) {
  const n = xs.length;
  if (n < 2) throw new Error('Need at least 2 data points for a Theil-Sen fit.');

  const totalPairs = (n * (n - 1)) / 2;
  const slopes = [];

  const addSlope = (i, j) => {
    if (xs[i] === xs[j]) return;
    slopes.push((ys[j] - ys[i]) / (xs[j] - xs[i]));
  };

  if (totalPairs <= maxPairs) {
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) addSlope(i, j);
  } else {
    const random = createSeededRandom(seed);
    for (let k = 0; k < maxPairs; k++) {
      const i = Math.floor(random() * n);
      let j = Math.floor(random() * n);
      if (j === i) j = (j + 1) % n;
      addSlope(i, j);
    }
  }

  if (!slopes.length) throw new Error('Every X value is identical — cannot fit a line.');

  const slope = median(slopes);
  const intercept = median(ys.map((y, i) => y - slope * xs[i]));
  const predict = x => slope * x + intercept;

  return { type: 'theil-sen', slope, intercept, r2: computeR2(xs, ys, predict), predict };
}

// RANSAC: repeatedly picks 2 random points, draws the line through them,
// and counts how many OTHER points fall close to it (within a threshold
// set from the data's robust spread). Whichever random line collects the
// most "inliers" wins, and the final line is an ordinary least-squares fit
// through just that inlier set — so points that never inlier for any
// candidate line (the true outliers) never influence the answer at all.
// thresholdMultiplier was left at the generic textbook default of 2 (a
// conventional "2 robust standard deviations" inlier band) when RANSAC was
// first added, never swept against this corpus. Swept 0.5-10 here: 1.5 is
// the peak on both the full 56-dataset corpus (median test R² tied at
// 0.9259 everywhere; average peaks at 0.4566, vs. 2's 0.4555) and,
// independently, on a 7-dataset subset picked specifically because RANSAC
// and Least Trimmed Squares were each closest to winning there (median
// 0.7773 / average 0.6790 at 1.5, vs. 0.7771 / 0.6586 at 2). Values above
// ~3 make the inlier band so wide RANSAC just converges to plain OLS and
// stops winning anything at all (0 wins from 3 up through 10 tested).
function fitRANSAC(xs, ys, { iterations = 300, thresholdMultiplier = 1.5, seed = RNG_SEED } = {}) {
  const n = xs.length;
  if (n < 3) throw new Error('Need at least 3 data points for a RANSAC fit.');

  // A rough initial line just to measure a typical residual size from.
  const rough = fitPolynomial(xs, ys, 1);
  const roughResiduals = ys.map((y, i) => y - rough.predict(xs[i]));
  const sigma = robustSigma(roughResiduals) || (arrayMax(ys) - arrayMin(ys)) * 0.01 || 1;
  const threshold = thresholdMultiplier * sigma;

  let bestInliers = null;
  const random = createSeededRandom(seed);
  for (let it = 0; it < iterations; it++) {
    const i = Math.floor(random() * n);
    let j = Math.floor(random() * n);
    if (j === i) j = (j + 1) % n;
    if (xs[i] === xs[j]) continue;

    const slope = (ys[j] - ys[i]) / (xs[j] - xs[i]);
    const intercept = ys[i] - slope * xs[i];

    const inliers = [];
    for (let k = 0; k < n; k++) {
      if (Math.abs(ys[k] - (slope * xs[k] + intercept)) <= threshold) inliers.push(k);
    }
    if (!bestInliers || inliers.length > bestInliers.length) bestInliers = inliers;
  }

  if (!bestInliers || bestInliers.length < 2) throw new Error('RANSAC could not find a consistent line through this data.');

  const inlierXs = bestInliers.map(i => xs[i]);
  const inlierYs = bestInliers.map(i => ys[i]);
  const finalLine = fitPolynomial(inlierXs, inlierYs, 1);
  const [intercept, slope] = finalLine.coeffs;
  const predict = x => slope * x + intercept;

  return { type: 'ransac', slope, intercept, inlierCount: bestInliers.length, r2: computeR2(xs, ys, predict), predict };
}

// Same elemental random-pair search as fitRANSAC, but instead of an
// MAD-converted-to-SD threshold deciding how many points count as inliers
// (an adaptive count that can vary candidate to candidate), always keeps
// a FIXED trimFraction of the data — the same "keep 90%" idea
// fitLeastTrimmedSquares uses, just reusing RANSAC's own elemental-pair
// search and defaults rather than LTS's. Structurally, once the kept
// count is fixed instead of threshold-adaptive, scoring by inlier COUNT
// no longer differentiates candidates (every candidate keeps exactly the
// same number) — so candidates are scored by trimmed sum-of-squares
// instead, same as LTS.
//
// Tried in the Auto-selection pool (CANDIDATES in model_candidates.js)
// after checking whether this threshold choice specifically — not RANSAC
// vs. LMedS vs. LTS as whole algorithms — mattered on its own: offering
// both this and the real MAD-based RANSAC as separate candidates and
// letting the normal selection machinery pick per-dataset (via the check
// window, same as any other candidate pair) found this variant winning on
// 3 of 56 real datasets. One of those is a large, clear win: "Bachelor
// degree men salary" goes from test R² -2.91 (quadratic, the dataset's
// previous best fix via the noise-adaptive derivative gate) to +0.08. In
// isolation (against the then-14-candidate pool) this beat the pool
// without it in 247/300 bootstrap resamples (82%). But a full
// bootstrap-backed backward elimination pass over the whole pool (see the
// comment above CANDIDATES in model_candidates.js) found its removal
// win-rate climbs to ~60-65% once reciprocal/constant/proportional/LMedS
// are ALSO removed — once those weaker candidates are gone, whatever this
// was adding becomes redundant with plain RANSAC. Left out of CANDIDATES
// for that reason (per-candidate removal rankings don't compose
// additively — the same lesson this file's own comments have drawn
// before); kept here as a library function in case a future pool
// composition makes it useful again. A parallel fixed-90% variant of
// LMedS was tested the same way and never won a single dataset even when
// offered — not included anywhere, pure dead weight from the start.
function fitRANSACFixedFraction(xs, ys, { iterations = 300, trimFraction = 0.90, seed = RNG_SEED } = {}) {
  const n = xs.length;
  if (n < 3) throw new Error('Need at least 3 data points for a RANSAC fit.');
  const h = Math.max(2, Math.round(n * trimFraction));

  let best = null;
  const random = createSeededRandom(seed);
  for (let it = 0; it < iterations; it++) {
    const i = Math.floor(random() * n);
    let j = Math.floor(random() * n);
    if (j === i) j = (j + 1) % n;
    if (xs[i] === xs[j]) continue;

    const slope = (ys[j] - ys[i]) / (xs[j] - xs[i]);
    const intercept = ys[i] - slope * xs[i];
    const sqResiduals = xs.map((x, k) => (ys[k] - (slope * x + intercept)) ** 2);
    const trimmedSum = [...sqResiduals].sort((a, b) => a - b).slice(0, h).reduce((s, v) => s + v, 0);
    if (!best || trimmedSum < best.trimmedSum) best = { slope, intercept, trimmedSum };
  }
  if (!best) throw new Error('RANSAC could not find a consistent line through this data.');

  const absResiduals = xs.map((x, k) => Math.abs(ys[k] - (best.slope * x + best.intercept)));
  const inlierIdx = absResiduals.map((r, k) => k).sort((a, b) => absResiduals[a] - absResiduals[b]).slice(0, h);
  const inlierXs = inlierIdx.map(k => xs[k]), inlierYs = inlierIdx.map(k => ys[k]);
  const finalLine = fitPolynomial(inlierXs, inlierYs, 1);
  const [intercept, slope] = finalLine.coeffs;
  const predict = x => slope * x + intercept;

  return { type: 'ransac-fixed90', slope, intercept, inlierCount: inlierIdx.length, r2: computeR2(xs, ys, predict), predict };
}

// One weighted-least-squares step through (xs, ys, weights) — the shared
// core of every iteratively-reweighted fit below (Huber, Tukey, Andrews).
// Returns null if the weights collapse to nothing usable (e.g. every point
// got zero weight), so the caller can just keep its last good estimate.
function weightedLineStep(xs, ys, weights) {
  const n = xs.length;
  let sw = 0, swx = 0, swy = 0;
  for (let i = 0; i < n; i++) { sw += weights[i]; swx += weights[i] * xs[i]; swy += weights[i] * ys[i]; }
  if (sw === 0) return null;
  const xBar = swx / sw, yBar = swy / sw;

  let num = 0, den = 0;
  for (let i = 0; i < n; i++) {
    num += weights[i] * (xs[i] - xBar) * (ys[i] - yBar);
    den += weights[i] * (xs[i] - xBar) ** 2;
  }
  if (den === 0) return null;
  const slope = num / den;
  return { slope, intercept: yBar - slope * xBar };
}

// Runs iteratively reweighted least squares to convergence: fit a line,
// recompute weights from the residuals using `weightFn`, refit, repeat.
// `weightFn(residual, sigma)` returns how much a point counts this round —
// sigma (the data's robust spread, re-estimated each round) is what lets
// the same weight formula adapt to any dataset's scale.
function fitByIRLS(xs, ys, weightFn, { iterations = 30 } = {}) {
  const n = xs.length;
  let { coeffs } = fitPolynomial(xs, ys, 1);
  let [intercept, slope] = coeffs;

  for (let it = 0; it < iterations; it++) {
    const residuals = ys.map((y, i) => y - (slope * xs[i] + intercept));
    const sigma = robustSigma(residuals) || 1e-9;
    const weights = residuals.map(r => weightFn(r, sigma));

    const step = weightedLineStep(xs, ys, weights);
    if (!step) break; // weights collapsed — keep the last good estimate

    const converged = Math.abs(step.slope - slope) < 1e-10 && Math.abs(step.intercept - intercept) < 1e-10;
    slope = step.slope; intercept = step.intercept;
    if (converged) break;
  }

  return { slope, intercept };
}

// Huber regression: points with a small residual get full weight (behaving
// just like ordinary least squares), points with a large residual get
// down-weighted in proportion to how far out they are — but never all the
// way to zero, so a point always has at least *some* pull on the line.
// `delta` (how big a residual counts as "large") is re-estimated from the
// data's own robust spread each round.
function fitHuber(xs, ys, { iterations = 30, deltaMultiplier = 1.345 } = {}) {
  const n = xs.length;
  if (n < 2) throw new Error('Need at least 2 data points for a Huber fit.');

  const { slope, intercept } = fitByIRLS(xs, ys, (r, sigma) => {
    const delta = deltaMultiplier * sigma;
    return Math.abs(r) <= delta ? 1 : delta / Math.abs(r);
  }, { iterations });

  const predict = x => slope * x + intercept;
  return { type: 'huber', slope, intercept, r2: computeR2(xs, ys, predict), predict };
}

// Tukey's biweight (bisquare): like Huber, but "redescending" — past its
// cutoff, a point's weight doesn't just shrink, it hits exactly zero. A
// gross outlier ends up with zero pull on the line at all, rather than
// Huber's ever-smaller-but-still-nonzero pull. tuningConstant=4.685 is the
// standard choice (95% efficiency under normal errors).
function fitTukeyBiweight(xs, ys, { iterations = 30, tuningConstant = 4.685 } = {}) {
  const n = xs.length;
  if (n < 2) throw new Error('Need at least 2 data points for a Tukey biweight fit.');

  const { slope, intercept } = fitByIRLS(xs, ys, (r, sigma) => {
    const u = r / (tuningConstant * sigma);
    return Math.abs(u) <= 1 ? (1 - u * u) ** 2 : 0;
  }, { iterations });

  const predict = x => slope * x + intercept;
  return { type: 'tukey-biweight', slope, intercept, r2: computeR2(xs, ys, predict), predict };
}

// Andrews' sine: another redescending weight function (zero past its
// cutoff, like Tukey's), just shaped differently in between — sin(u)/u
// instead of a squared parabola. tuningConstant=1.339 is the standard
// choice (95% efficiency under normal errors).
function fitAndrewsSine(xs, ys, { iterations = 30, tuningConstant = 1.339 } = {}) {
  const n = xs.length;
  if (n < 2) throw new Error('Need at least 2 data points for an Andrews sine fit.');

  const { slope, intercept } = fitByIRLS(xs, ys, (r, sigma) => {
    const u = r / (tuningConstant * sigma);
    if (Math.abs(u) >= Math.PI) return 0;
    return u === 0 ? 1 : Math.sin(u) / u;
  }, { iterations });

  const predict = x => slope * x + intercept;
  return { type: 'andrews-sine', slope, intercept, r2: computeR2(xs, ys, predict), predict };
}

// Hampel's M-estimator ("ABC" three-part redescending estimator): like
// Huber up to its first cutoff (a), full weight for small residuals, then
// a Huber-style 1/|u| taper between a and b, then a second linear taper
// down to exactly zero between b and c (like Tukey/Andrews' hard cutoff,
// but reached gradually instead of all at once past a single threshold).
// Standard tuning constants (a=1.7, b=3.4, c=8.5, in robust-sigma units)
// are the textbook default (Hampel et al., "Robust Statistics").
function fitHampel(xs, ys, { iterations = 30, a = 1.7, b = 3.4, c = 8.5 } = {}) {
  const n = xs.length;
  if (n < 2) throw new Error('Need at least 2 data points for a Hampel fit.');

  const { slope, intercept } = fitByIRLS(xs, ys, (r, sigma) => {
    const u = Math.abs(r / sigma);
    if (u <= a) return 1;
    if (u <= b) return a / u;
    if (u <= c) return a * (c - u) / (u * (c - b));
    return 0;
  }, { iterations });

  const predict = x => slope * x + intercept;
  return { type: 'hampel', slope, intercept, r2: computeR2(xs, ys, predict), predict };
}

function formatLinearEquation({ slope, intercept }) {
  const sign = intercept >= 0 ? '+' : '-';
  return `${fmtCoef(slope)}*x ${sign} ${fmtCoef(Math.abs(intercept))}`;
}

// Least Median of Squares: like RANSAC, tries many random 2-point candidate
// lines — but instead of needing a distance threshold to decide who counts
// as an inlier, it just keeps whichever candidate has the smallest MEDIAN
// squared residual across all the points. As long as under half the data is
// contaminated, the true line's candidates will always have a small median
// error and a bad line's won't — no threshold to guess. After picking the
// winner, this refines it: estimates a robust noise scale from that winning
// median, flags points within 2.5x of it as inliers, and refits ordinary
// least squares through just those — the standard cleanup step used by
// R's lqs()/lmsreg (a raw random 2-point line is noisier than it needs to be).
function fitLeastMedianSquares(xs, ys, { iterations = 500, seed = RNG_SEED } = {}) {
  const n = xs.length;
  if (n < 3) throw new Error('Need at least 3 data points for a least-median-of-squares fit.');

  let best = null;
  const random = createSeededRandom(seed);
  for (let it = 0; it < iterations; it++) {
    const i = Math.floor(random() * n);
    let j = Math.floor(random() * n);
    if (j === i) j = (j + 1) % n;
    if (xs[i] === xs[j]) continue;

    const slope = (ys[j] - ys[i]) / (xs[j] - xs[i]);
    const intercept = ys[i] - slope * xs[i];
    const medSq = median(xs.map((x, k) => (ys[k] - (slope * x + intercept)) ** 2));
    if (!best || medSq < best.medSq) best = { slope, intercept, medSq };
  }
  if (!best) throw new Error('Could not find a valid line through this data.');

  const scale = 1.4826 * (1 + 5 / (n - 2)) * Math.sqrt(best.medSq);
  const residuals = xs.map((x, k) => ys[k] - (best.slope * x + best.intercept));
  const inlierIdx = residuals.map((r, k) => k).filter(k => Math.abs(residuals[k]) <= (scale || 1e-9) * 2.5);

  let { slope, intercept } = best;
  if (inlierIdx.length >= 2) {
    const refit = fitPolynomial(inlierIdx.map(k => xs[k]), inlierIdx.map(k => ys[k]), 1);
    [intercept, slope] = refit.coeffs;
  }

  const predict = x => slope * x + intercept;
  return { type: 'lms', slope, intercept, inlierCount: inlierIdx.length, r2: computeR2(xs, ys, predict), predict };
}

// Least Trimmed Squares: same random 2-point sampling as LMedS, but scores
// each candidate by the SUM of its smallest `trimFraction` share of squared
// residuals (90% by default) rather than the median of all of them. The
// worst-fitting points never get a say at all, no matter how bad
// their residual is — which is what makes this resistant to outliers, and
// also what makes it more statistically efficient than LMedS on clean data
// (it isn't throwing away information from every point, just the ones that
// look like outliers). The final line is an ordinary least-squares refit
// through exactly the trimmed set the winning candidate identified.
// trimFraction is really a KEEP fraction (points kept, not points trimmed —
// the name is inherited from the original fit's `h` variable, which is a
// count of points kept). Swept 85%-95% kept against this file's data.txt
// corpus (forcing every dataset through LTS only, no model selection):
// 90% scored best (median held-out test R² -0.8918, tied with 91% and
// 94%), clearly beating the old 75% default (-1.2364). Picked 90% as the
// cleanest of the tied-best values — trims the fewest points while still
// hitting the best score, i.e. ~10% of a typical dataset is being treated
// as an outlier.
function fitLeastTrimmedSquares(xs, ys, { iterations = 500, trimFraction = 0.90, seed = RNG_SEED } = {}) {
  const n = xs.length;
  if (n < 3) throw new Error('Need at least 3 data points for a least-trimmed-squares fit.');
  const h = Math.max(2, Math.round(n * trimFraction));

  let best = null;
  const random = createSeededRandom(seed);
  for (let it = 0; it < iterations; it++) {
    const i = Math.floor(random() * n);
    let j = Math.floor(random() * n);
    if (j === i) j = (j + 1) % n;
    if (xs[i] === xs[j]) continue;

    const slope = (ys[j] - ys[i]) / (xs[j] - xs[i]);
    const intercept = ys[i] - slope * xs[i];
    const sqResiduals = xs.map((x, k) => (ys[k] - (slope * x + intercept)) ** 2);
    const trimmedSum = [...sqResiduals].sort((a, b) => a - b).slice(0, h).reduce((s, v) => s + v, 0);
    if (!best || trimmedSum < best.trimmedSum) best = { slope, intercept, trimmedSum };
  }
  if (!best) throw new Error('Could not find a valid line through this data.');

  const absResiduals = xs.map((x, k) => Math.abs(ys[k] - (best.slope * x + best.intercept)));
  const trimmedIdx = absResiduals.map((r, k) => k).sort((a, b) => absResiduals[a] - absResiduals[b]).slice(0, h);
  const refit = fitPolynomial(trimmedIdx.map(k => xs[k]), trimmedIdx.map(k => ys[k]), 1);
  const [intercept, slope] = refit.coeffs;

  const predict = x => slope * x + intercept;
  return { type: 'lts', slope, intercept, trimmedCount: h, totalCount: n, r2: computeR2(xs, ys, predict), predict };
}

// Same elemental-subset-and-trim approach as fitLeastTrimmedSquares above,
// but for y = a*e^(b*x) instead of a straight line. The elemental fit is
// an exact line through two points' (x, ln(y)) — exponential's usual
// linearization — but residuals for trimming/scoring are computed back in
// original Y units, same as everywhere else in this file. Tested against
// this file's data.txt corpus (every eligible dataset — Y > 0 throughout —
// forced through exponential only, no model selection): plain
// least-squares exponential scored a median held-out test R² of -2.5946;
// trimming to 90% kept improved that to roughly -1.3 to -1.4 (repeated
// runs vary slightly since the elemental search is randomized). 89% kept
// scored marginally better in both runs (~-1.20 to -1.25), but the gap
// was within the run-to-run noise, so 90% was kept to match
// fitLeastTrimmedSquares' default rather than add an inconsistent value.
function fitTrimmedExponential(xs, ys, { iterations = 500, trimFraction = 0.90, seed = RNG_SEED } = {}) {
  const n = xs.length;
  if (ys.some(y => y <= 0)) throw new Error('Exponential fit needs every Y value to be greater than 0.');
  if (n < 4) throw new Error('Need at least 4 data points for a trimmed exponential fit.');
  const h = Math.max(2, Math.round(n * trimFraction));
  const lnYs = ys.map(Math.log);

  let best = null;
  const random = createSeededRandom(seed);
  for (let it = 0; it < iterations; it++) {
    const i = Math.floor(random() * n);
    let j = Math.floor(random() * n);
    if (j === i) j = (j + 1) % n;
    if (xs[i] === xs[j]) continue;

    const slope = (lnYs[j] - lnYs[i]) / (xs[j] - xs[i]);
    const intercept = lnYs[i] - slope * xs[i];
    const a = Math.exp(intercept), b = slope;
    if (!Number.isFinite(a) || !Number.isFinite(b)) continue;
    const predict = x => a * Math.exp(b * x);
    const sqResiduals = xs.map((x, k) => (ys[k] - predict(x)) ** 2);
    const trimmedSum = [...sqResiduals].sort((p, q) => p - q).slice(0, h).reduce((s, v) => s + v, 0);
    if (Number.isFinite(trimmedSum) && (!best || trimmedSum < best.trimmedSum)) best = { a, b, trimmedSum };
  }
  if (!best) throw new Error('Could not find a valid exponential fit through this data.');

  const bestPredict = x => best.a * Math.exp(best.b * x);
  const absResiduals = xs.map((x, k) => Math.abs(ys[k] - bestPredict(x)));
  const trimmedIdx = absResiduals.map((r, k) => k).sort((p, q) => absResiduals[p] - absResiduals[q]).slice(0, h);
  const refit = fitExponential(trimmedIdx.map(k => xs[k]), trimmedIdx.map(k => ys[k]));

  return { type: 'trimmed-exponential', a: refit.a, b: refit.b, trimmedCount: h, totalCount: n, r2: computeR2(xs, ys, refit.predict), predict: refit.predict };
}

// Same idea as fitTrimmedExponential, applied to the S-curve: no closed-form
// 2-point fit exists for a logistic (3 free parameters, found by numerical
// search), so each trial instead runs a fast, low-iteration fitLogisticCurve
// on a random subset of the data, scores ALL points by trimmed squared
// residual against that trial fit, and keeps whichever trial's inlier set
// scored best. The winning trial's inlier points are then refit with a full,
// default-iteration fitLogisticCurve for the final answer — same
// "cheap search, expensive final refit" split fitTrimmedExponential uses.
function fitTrimmedLogisticCurve(xs, ys, { iterations = 200, trimFraction = 0.90, subsetFrac = 0.5, seed = RNG_SEED } = {}) {
  const n = xs.length;
  if (n < 5) throw new Error('Need at least 5 data points for a trimmed S-curve fit.');
  const h = Math.max(3, Math.round(n * trimFraction));
  const subsetSize = Math.max(3, Math.round(n * subsetFrac));

  let best = null;
  const random = createSeededRandom(seed);
  for (let it = 0; it < iterations; it++) {
    const idx = new Set();
    let attempts = 0;
    while (idx.size < subsetSize && attempts < 50) { idx.add(Math.floor(random() * n)); attempts++; }
    if (idx.size < 3) continue;
    const rows = [...idx];

    let trialFit;
    try { trialFit = fitLogisticCurve(rows.map(k => xs[k]), rows.map(k => ys[k]), { iters: 200 }); } catch (e) { continue; }
    if (!Number.isFinite(trialFit.a) || !Number.isFinite(trialFit.b) || !Number.isFinite(trialFit.c)) continue;

    const sqResiduals = xs.map((x, k) => (ys[k] - trialFit.predict(x)) ** 2);
    const trimmedSum = [...sqResiduals].sort((p, q) => p - q).slice(0, h).reduce((s, v) => s + v, 0);
    if (Number.isFinite(trimmedSum) && (!best || trimmedSum < best.trimmedSum)) best = { predict: trialFit.predict, trimmedSum };
  }
  if (!best) throw new Error('Could not find a valid S-curve fit through this data.');

  const absResiduals = xs.map((x, k) => Math.abs(ys[k] - best.predict(x)));
  const trimmedIdx = absResiduals.map((r, k) => k).sort((p, q) => absResiduals[p] - absResiduals[q]).slice(0, h);
  const refit = fitLogisticCurve(trimmedIdx.map(k => xs[k]), trimmedIdx.map(k => ys[k]));

  return { type: 'trimmed-logistic', a: refit.a, b: refit.b, c: refit.c, trimmedCount: h, totalCount: n, r2: computeR2(xs, ys, refit.predict), predict: refit.predict };
}

// Persistence baselines — not real candidates in Auto-selection, but the
// standard sanity check in time-series forecasting evaluation: before
// trusting any fitted model, check whether a forecast that ignores the
// model entirely (just carries the last known value forward, or continues
// its trend) would have done just as well or better. If a fitted model
// can't beat this, the model isn't adding anything.

// "Naive"/flat persistence: predict the last training Y for every point,
// no matter what X is. Assumes the series is closer to a random walk than
// to any of the fitted shapes.
function fitPersistence(xs, ys) {
  if (!ys.length) throw new Error('Need at least 1 data point for a persistence fit.');
  const lastY = ys[ys.length - 1];
  const predict = () => lastY;
  return { type: 'persistence', lastY, r2: computeR2(xs, ys, predict), predict };
}

// "Drift"/trend persistence: same idea, but continues the straight-line
// trend from the first to the last training point instead of holding flat
// — the standard drift method from time-series forecasting (Hyndman &
// Athanasopoulos). Only uses the two endpoints, not a full regression, so
// it stays a "did you even need to fit anything" baseline rather than
// competing with fitted lines on their own terms.
function fitPersistenceDrift(xs, ys) {
  const n = xs.length;
  if (n < 2) throw new Error('Need at least 2 data points for a persistence-drift fit.');
  const firstX = xs[0], firstY = ys[0];
  const lastX = xs[n - 1], lastY = ys[n - 1];
  if (lastX === firstX) {
    // The two endpoints sit at the same X, so there is no slope to continue: the trend is flat at the average of Y.
    const m = ys.reduce((acc, v) => acc + v, 0) / n;
    const predict = () => m;
    return { type: 'persistence-drift', lastX, lastY: m, slope: 0, flatAtMean: true, r2: computeR2(xs, ys, predict), predict };
  }
  const slope = (lastY - firstY) / (lastX - firstX);
  const predict = x => lastY + slope * (x - lastX);
  return { type: 'persistence-drift', lastX, lastY, slope, r2: computeR2(xs, ys, predict), predict };
}

// ---- Constant by statistic ------------------------------------------------------------
// "constant = mean / median / last value / a fixed number" -- the flat predictions an
// analyst reaches for when there is no real trend. Combine with the page's "Fit rows"
// window for "mean of the last 20 rows". r2 is against the mean (0 = as good as the mean).
// "mean, or 0 when the mean can't be told from 0": an expected-regret choice between predicting the
// mean and predicting 0. Two states, 50/50 prior: the true mean is 0, or it is the measured mean m.
//   predict the mean -> regret se^2 if the truth is 0 (m is then just noise), 0 otherwise;
//   predict 0        -> regret 0 if the truth is 0, m^2 - se^2 otherwise.
// P(truth is 0) comes from a Bayes factor with a unit-information prior,
//   BF01 = sqrt(1+n) * exp(-t^2 * n / (2(n+1))),  t = m / se.
// Predict 0 when P0 * se^2 > (1 - P0) * (m^2 - se^2). Backtested on 329 real series (error of the held-out mean
// vs the plain mean, 0.89-0.93 on time splits and random splits, 5 splits) and 0.2-0.5 on the motion files
// (velocity/acceleration channels centred on 0); it never fires on the dated series and is within 1.00-1.08
// on the other tables, where it fires on only a few series. Evidence is mainly from one data family (signals
// that oscillate around 0), so it is an option, not the default for "mean".
function meanOrZeroDecision(ys) {
  const n = ys.length;
  const m = ys.reduce((a, v) => a + v, 0) / n;
  if (n < 3) return { c: m, zero: false, p0: null, mean: m };
  const sd = Math.sqrt(ys.reduce((a, v) => a + (v - m) ** 2, 0) / (n - 1));
  if (!(sd > 0)) return { c: m, zero: m === 0, p0: m === 0 ? 1 : 0, mean: m };
  const se = sd / Math.sqrt(n), t = m / se;
  const bf01 = Math.sqrt(1 + n) * Math.exp(-t * t * n / (2 * (n + 1)));
  const p0 = bf01 / (1 + bf01);
  const zero = p0 * se * se > (1 - p0) * (m * m - se * se);
  return { c: zero ? 0 : m, zero, p0, mean: m };
}

function fitConstantStat(xs, ys, { stat = 'mean', value = 0 } = {}) {
  const n = ys.length;
  if (n < 1) throw new Error('A constant fit needs at least 1 row.');
  let c;
  let decision = null;
  if (stat === 'mean') c = ys.reduce((a, v) => a + v, 0) / n;
  else if (stat === 'mean-or-zero') { decision = meanOrZeroDecision(ys); c = decision.c; }
  else if (stat === 'median') { const s = [...ys].sort((a, b) => a - b), m = n >> 1; c = n % 2 ? s[m] : (s[m - 1] + s[m]) / 2; }
  else if (stat === 'last') c = ys[n - 1];
  else if (stat === 'fixed') { c = Number(value); if (!Number.isFinite(c)) throw new Error('Type the fixed number to predict.'); }
  else throw new Error(`Unknown constant type "${stat}" (use mean, mean-or-zero, median, last or fixed).`);
  const mean = ys.reduce((a, v) => a + v, 0) / n;
  const sse = ys.reduce((a, v) => a + (v - c) ** 2, 0), sst = ys.reduce((a, v) => a + (v - mean) ** 2, 0);
  const r2 = sst === 0 ? (sse === 0 ? 1 : 0) : 1 - sse / sst;
  return { type: 'constant-stat', stat, c, n, r2, decision, predict: () => c };
}
function formatConstantStatEquation(fit) {
  if (fit.stat === 'mean-or-zero' && fit.decision) {
    const d = fit.decision, pct = d.p0 === null ? '' : `; chance the true mean is 0: ${(100 * d.p0).toFixed(0)}%`;
    return `y = ${fmtCoef(fit.c)}  (${d.zero ? `0, because the mean of the rows used (${fmtCoef(d.mean)}) can't be told from 0` : 'mean of the rows used, kept because it is clearly not 0'}${pct}; ${fit.n} row${fit.n === 1 ? '' : 's'}; held constant for every x)`;
  }
  const what = { mean: 'mean of the rows used', median: 'median of the rows used', last: 'last value', fixed: 'fixed number' }[fit.stat] || fit.stat;
  return `y = ${fmtCoef(fit.c)}  (${what}, ${fit.n} row${fit.n === 1 ? '' : 's'}; held constant for every x)`;
}

// ---- Row window -------------------------------------------------------------------------
// Which rows a fit may use: "" (all), "last 10", "first 20", or an inclusive 1-based range
// "8-13" (also "8..13", "8:13", "8 to 13", "rows 8-13"). Rows are counted in the order the data
// was given, after rows with missing values are dropped. Returns null (all rows) or
// { start, end, count } (1-based, inclusive); throws a readable error on text it can't read.
function parseRowWindow(text, n) {
  const t = String(text === undefined || text === null ? '' : text).trim().toLowerCase();
  if (!t) return null;
  let m, start, end;
  if ((m = t.match(/^last\s*(\d+)(?:\s*rows?)?$/))) { start = Math.max(1, n - Number(m[1]) + 1); end = n; }
  else if ((m = t.match(/^first\s*(\d+)(?:\s*rows?)?$/))) { start = 1; end = Math.min(n, Number(m[1])); }
  else if ((m = t.match(/^(?:rows?\s*)?(\d+)\s*(?:-|–|—|\.\.|:|to)\s*(\d+)$/))) { start = Number(m[1]); end = Math.min(n, Number(m[2])); }
  else throw new Error(`Could not read the fit rows "${text}". Use "last 10", "first 20", or a range like "8-13".`);
  if (!(start >= 1) || start > n) throw new Error(`Fit rows start at row ${start}, but there are only ${n} rows.`);
  if (end < start) throw new Error(`Fit rows "${text}" end before they start.`);
  return { start, end, count: end - start + 1 };
}

// ---- Model-list import (CSV) ------------------------------------------------------------
// Reads a CSV with one row per dataset (columns: title, modelType, degree, and optionally
// window, constant, final_model, final_source, id) and returns picks the page can apply:
//   { id, title, modelType, degree|null, window, constant: {stat, value}|null, label, source }
// A window ("last 10", "8-13") or a constant ("constant = mean of last 20 rows") that is only
// described in the text of final_model (or opus_choice when final_model is empty) is picked up
// from that text, and "quadratic ... " / "linear ..." / "cubic ..." text on a spline /
// polynomial row means Polynomial with that degree (the dropdown cannot say "on the last 12 rows").
function parseCsvText(text) {
  const rows = []; let row = [], cur = '', q = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (q) { if (ch === '"') { if (text[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += ch; }
    else if (ch === '"') q = true;
    else if (ch === ',') { row.push(cur); cur = ''; }
    else if (ch === '\n' || ch === '\r') { if (ch === '\r' && text[i + 1] === '\n') i++; row.push(cur); cur = ''; if (row.some(c => c !== '')) rows.push(row); row = []; }
    else cur += ch;
  }
  row.push(cur); if (row.some(c => c !== '')) rows.push(row);
  return rows;
}
function parseModelListCsv(text) {
  const rows = parseCsvText(String(text).replace(/^﻿/, ''));
  if (rows.length < 2) throw new Error('The model list has no data rows.');
  const head = rows[0].map(h => h.trim().toLowerCase()), col = name => head.indexOf(name.toLowerCase());
  const iTitle = col('title'), iType = col('modelType'), iDeg = col('degree'), iWin = col('window'), iConst = col('constant'), iId = col('id'),
    iLabel = col('final_model'), iAlt = col('opus_choice'), iSrc = col('final_source');
  if (iType < 0) throw new Error('The model list needs a "modelType" column (the values from the Model type dropdown).');
  if (iTitle < 0 && iId < 0) throw new Error('The model list needs a "title" or "id" column to say which dataset each row is for.');
  const get = (r, i) => (i >= 0 && i < r.length ? r[i].trim() : '');
  return rows.slice(1).map(r => {
    let modelType = get(r, iType), degree = get(r, iDeg) === '' ? null : parseInt(get(r, iDeg), 10), windowText = get(r, iWin), constant = null;
    if (get(r, iConst)) constant = parseConstantText(get(r, iConst));
    const label = get(r, iLabel) || get(r, iAlt), low = label.toLowerCase();
    if (!windowText) {
      let m;
      if ((m = low.match(/\blast\s+(\d+)\s+rows?\b/))) windowText = `last ${m[1]}`;
      else if ((m = low.match(/\brows?\s+(\d+)\s*(?:-|–|to)\s*(\d+)/))) windowText = `${m[1]}-${m[2]}`;
    }
    const cm = low.match(/^constant\s*=\s*(.+)$/);
    if (cm && !constant) { constant = parseConstantText(cm[1]); modelType = 'constant-stat'; }
    else if (!cm && (modelType === 'spline' || modelType === 'continuous' || modelType === '')) {
      const dm = low.match(/^(linear|quadratic|cubic|quartic)\b/);
      if (dm) { modelType = 'continuous'; degree = { linear: 1, quadratic: 2, cubic: 3, quartic: 4 }[dm[1]]; }
    }
    if (modelType === 'constant-stat' && !constant) constant = { stat: 'mean', value: null };
    const idRaw = get(r, iId);
    return { id: idRaw === '' ? null : parseInt(idRaw, 10), title: get(r, iTitle), modelType, degree: Number.isFinite(degree) ? degree : null, window: windowText, constant, label, source: get(r, iSrc) };
  }).filter(p => p.modelType);
}
function parseConstantText(txt) {
  const t = String(txt).toLowerCase().trim();
  if (/\bmedian\b/.test(t)) return { stat: 'median', value: null };
  if (/\blast\s+value\b|\blast\b(?!\s+\d)/.test(t) && !/\bmean\b/.test(t)) return { stat: 'last', value: null };
  if (/\bmean\b.*\b(or|else)\b.*\b(0|zero)\b|\bzero[- ]aware\b/.test(t)) return { stat: 'mean-or-zero', value: null };
  if (/\bmean\b|\baverage\b/.test(t)) return { stat: 'mean', value: null };
  const num = Number(t.split(/\s+/)[0]);
  if (Number.isFinite(num)) return { stat: 'fixed', value: num };
  return { stat: 'mean', value: null };
}

function formatPersistenceEquation(fit) {
  return `y = ${fmtCoef(fit.lastY)}  (last training value, held constant)`;
}

function formatPersistenceDriftEquation(fit) {
  const sign = fit.slope >= 0 ? '+' : '-';
  return `y = ${fmtCoef(fit.lastY)} ${sign} ${fmtCoef(Math.abs(fit.slope))}*(x - ${fmtCoef(fit.lastX)})  (training trend continued linearly)`;
}

// AR(1): y_t = c + phi*y_(t-1) + noise — the simplest model that actually
// targets autocorrelated residuals directly (fit via ordinary least squares
// of y[1:] on y[:-1]), motivated by finding strong positive autocorrelation
// (Durbin-Watson well below 1, lag-1 autocorrelation 0.55-0.98) in the
// residuals of this corpus's worst-extrapolating datasets — none of the
// existing candidates model serial structure at all, they're all plain
// y=f(x) curves.
//
// predict(x) has to bridge that gap: every other candidate treats x as an
// arbitrary continuous input, but AR(1) only knows how to step forward one
// ROW at a time. Following the same convention fitPersistence/
// fitPersistenceDrift already use (rows are an implicit, evenly-spaced
// sequence), predict(x) converts x into a whole number of steps past the
// last training row (using the training data's own average X spacing) and
// applies the recursion that many times from the last observed Y. Steps <= 0
// (asking for a point at or before the last training row) just return that
// last Y unchanged — this model has no way to distinguish separate points
// within a single step.
// fitAR1 pulls its phi estimate toward AR1_PRIOR (below) instead of using the plain OLS value: with only a
// handful of pairs, OLS phi can land close to or past 1 from sampling noise alone, and the recursive forecast
// then runs away. The pull fades as rows accumulate. (An earlier version pulled toward 0 instead.)
// The time-series models forecast past their data by repeating a one-step
// forecast once per row between the last training row and the asked-for X.
// That loop used to run for ((x - lastX) / avgStep) steps with no limit, so a
// huge "Predict at X" (1e9, 1e300...) hung the page. Past this many steps the
// forecast has settled into a straight line (a fixed change per step: flat for
// a mean-reverting model, a constant drift for a differenced one), so the
// recursion stops here and that line is continued instead. Identical output
// for every X within MAX_RECURSION_STEPS rows of the data.
const MAX_RECURSION_STEPS = 20000;
// Caps a runaway forecast at 3 data ranges from the last value (the same bound fitAR1 uses).
function forecastClamp(ys) {
  const last = ys[ys.length - 1], bound = 3 * ((Math.max(...ys) - Math.min(...ys)) || 1);
  return v => v - last > bound ? last + bound : v - last < -bound ? last - bound : v;
}

// The time-series models (AR(1), ARIMA) step along ROWS, so several rows at the same x used to count as
// several time steps with no time between them, and the chart line picked an arbitrary row's one-step value
// at each repeated x. When x repeats AND the per-x means look like a sequence (lag-1 autocorrelation of the
// means, taken in x order, at least 0.3, with at least 4 distinct x), they now fit on ONE value per x: the mean
// y at that x (groups kept in first-appearance order, so sorted input stays sorted). Otherwise, as before,
// every row is a step. Backtest on 379 real series (Auto, 70/30 after sorting): collapsing ALWAYS helped
// data.txt (+0.032 R2, e.g. Happiness over time -0.34 -> +0.21 via a better pick) but hurt table-like data
// (-0.069), where AR(1) means nothing; this correlation rule collapses 20 of the 84 repeated-x series (4 of
// the data.txt ones) and is neutral overall (-0.000 [-0.008, 0.008]; data.txt +0.011, tables -0.008).
// Returns the input arrays untouched when every x is distinct or the means don't look sequential.
const COLLAPSE_MIN_LAG1 = 0.3;
function collapseRepeatedX(xs, ys) {
  const seen = new Map(), outX = [], sums = [], counts = [];
  for (let i = 0; i < xs.length; i++) {
    let k = seen.get(xs[i]);
    if (k === undefined) { k = outX.length; seen.set(xs[i], k); outX.push(xs[i]); sums.push(0); counts.push(0); }
    sums[k] += ys[i]; counts[k]++;
  }
  if (outX.length === xs.length || outX.length < 4) return { xs, ys, collapsed: false };
  const means = sums.map((v, k) => v / counts[k]);
  // lag-1 autocorrelation of the per-x means in x order
  const ord = outX.map((_, k) => k).sort((a, b) => outX[a] - outX[b]);
  const g = ord.map(k => means[k]), mu = g.reduce((a, v) => a + v, 0) / g.length;
  let num = 0, den = 0;
  for (let i = 0; i < g.length; i++) { den += (g[i] - mu) ** 2; if (i) num += (g[i] - mu) * (g[i - 1] - mu); }
  const r1 = den > 0 ? num / den : 0;
  if (!(r1 >= COLLAPSE_MIN_LAG1)) return { xs, ys, collapsed: false };
  return { xs: outX, ys: means, collapsed: true };
}


// Usual AR(1) coefficient across datasets/data.txt (centre and spread). fitAR1 pulls its own estimate
// toward this, more strongly when there are few rows. Only AR(1) uses it: the same idea made AR(2) much
// worse. Checked on made-up and economic series it was not learned from (ar1_prior_test.js).
const AR1_PRIOR = { mean: 0.81, spread: 0.24 };

function fitAR1(xs, ys) {
  ({ xs, ys } = collapseRepeatedX(xs, ys));
  const n = xs.length;
  if (n < 3) throw new Error('Need at least 3 data points for an AR(1) fit.');
  const yLag = ys.slice(0, -1), yNow = ys.slice(1);
  const line = fitPolynomial(yLag, yNow, 1);
  const [, phiOls] = line.coeffs;
  const pairs = yLag.length;
  const noise = Math.max(1 - Math.min(phiOls * phiOls, 1), 0.1) / pairs; // uncertainty (variance) of phiOls
  const priorVar = AR1_PRIOR.spread ** 2;
  const phi = (phiOls / noise + AR1_PRIOR.mean / priorVar) / (1 / noise + 1 / priorVar);
  const yLagMean = yLag.reduce((a, v) => a + v, 0) / pairs;
  const yNowMean = yNow.reduce((a, v) => a + v, 0) / pairs;
  const c = yNowMean - phi * yLagMean;

  const lastY = ys[n - 1], lastX = xs[n - 1];
  const avgStep = (xs[n - 1] - xs[0]) / (n - 1) || 1;
  // Same chart-only stability bound as fitARIMA's forecastW (see its
  // comment) -- phi is pulled toward AR1_PRIOR.mean but never hard-capped below 1, so a
  // long recursive extrapolation can still drift arbitrarily far from the
  // real data on a chart that samples far past the last training row.
  // Doesn't touch oneStepPredict/r2 below, so it can't affect selection or
  // the reported accuracy.
  const yDataRange = (Math.max(...ys) - Math.min(...ys)) || 1;
  const forecastBoundMultiplier = 3;
  const clampForecast = (v) => {
    const delta = v - lastY;
    const bound = forecastBoundMultiplier * yDataRange;
    return delta > bound ? lastY + bound : delta < -bound ? lastY - bound : v;
  };

  // Second argument (knownPrevY) is optional and only meant for backtesting
  // against real, already-observed data: when the caller actually knows the
  // true value one row back (e.g. walking forward through a held-out CHECK
  // or TEST window), pass it here to get a genuine one-step-ahead forecast
  // instead of the multi-step recursion below. Confirmed empirically (see
  // ar1_onestep_vs_multistep.js / ar1_onestep_selected_subset.js) that this
  // matters a lot once more than ~1 step separates the last training point
  // from a test point: the recursive version has no real data to check
  // itself against as it goes, so phi<1 pulls every step further toward the
  // unconditional mean c/(1-phi) regardless of what the real series does,
  // while re-anchoring to the real previous value every step keeps it
  // honest. On the 18 real datasets where AR(1) is selected or nearly
  // selected by selectByExtrapolation, this took trimmed-average held-out
  // test R² from 0.7698 to 0.8613 and the median from 0.70 to 0.91, with no
  // leakage: knownPrevY is always a value from BEFORE the point being
  // predicted, never the point itself or anything later.
  // Without knownPrevY (e.g. drawing the extrapolated curve on the chart
  // past the end of all real data, or the single "Predict at X" field),
  // there IS no real previous value to anchor to that far out, so it falls
  // back to the original multi-step recursion from the last training point.
  // The one-step-ahead fitted curve across the training rows themselves
  // (row 0 anchored to its own real value, since there's no row before it
  // to forecast from; every row after that is c + phi*previous row's real
  // y) -- reused below so the chart's line actually traces something
  // through the fit range, instead of degenerating to a flat line at the
  // last training value (see predict()'s own comment for why that
  // happened: steps=round((x-lastX)/avgStep) is exactly 0 for every x at
  // or before the last training row, since (x-lastX)<=0 gets clamped to 0
  // by the Math.max — the recursion loop below never even runs for those
  // x's, so it just returns lastY unchanged for the ENTIRE fit range).
  // Row 0 and the LAST row both anchor to their own real value (not the
  // model's one-step prediction of them) -- row 0 because there's no prior
  // row to forecast it from, and the last row so the chart's fitted curve
  // ends EXACTLY where the extrapolation recursion begins (which anchors
  // to the real lastY, same as it always has). Without this, the two
  // pieces of the chart's line visually discontinue at x=lastX: the fitted
  // curve ends at the model's own one-step guess for the last row
  // (c + phi*ys[n-2]), which generally isn't the same number as the real
  // ys[n-1] the extrapolation then starts from, producing a visible jump
  // right at the fit/extrapolation seam (confirmed directly: a test case
  // jumped from 5.0056 to 5.9998 crossing that boundary before this fix).
  // This array is for the CHART ONLY -- oneStepPredict below (used for the
  // FIT r2) stays on the unmodified one-step residuals, since forcing the
  // last row to "predict" itself exactly would artificially zero out that
  // row's real residual and inflate r2.
  const oneStepFittedForChart = ys.map((y, i) => (i === 0 || i === n - 1) ? y : c + phi * ys[i - 1]);
  const oneStepFitted = ys.map((y, i) => (i === 0 ? y : c + phi * ys[i - 1]));

  const predict = (x, knownPrevY) => {
    if (typeof knownPrevY === 'number' && Number.isFinite(knownPrevY)) {
      return c + phi * knownPrevY;
    }
    // Within (or at) the training range: interpolate the real one-step
    // fitted curve between training rows, rather than the flat lastY bug
    // described above. Charts call predict() at a dense, continuous sweep
    // of x's, most of which don't land exactly on a real row.
    // `forward` handles a DESCENDING X column the same way fitARIMA's
    // predict does (see its own comment for the full story and how it was
    // confirmed) -- without it, a descending series' lastX is actually the
    // smallest x, so almost the whole chart range wrongly fell into the
    // extrapolation branch below instead of this one.
    const forward = avgStep >= 0;
    if (forward ? x <= lastX : x >= lastX) {
      if (forward ? x <= xs[0] : x >= xs[0]) return oneStepFittedForChart[0];
      for (let i = 1; i < n; i++) {
        if (forward ? x <= xs[i] : x >= xs[i]) {
          const span = xs[i] - xs[i - 1];
          const frac = span !== 0 ? (x - xs[i - 1]) / span : 0;
          return oneStepFittedForChart[i - 1] + frac * (oneStepFittedForChart[i] - oneStepFittedForChart[i - 1]);
        }
      }
      return oneStepFittedForChart[n - 1];
    }
    // Extrapolation: AR(1) only has a defined value at each whole step past
    // the last training row (lastX + k*avgStep) -- interpolating linearly
    // BETWEEN consecutive whole-step forecasts gives a continuous-looking
    // curve for the chart, instead of snapping each x to its NEAREST whole
    // step (Math.round), which is what produced the staircase: many
    // adjacent x's round to the same integer step and get an identical y,
    // then the next x jumps straight to the next step's y with no
    // transition.
    const rawSteps = (x - lastX) / avgStep;
    if (!Number.isFinite(rawSteps)) return NaN;
    const stepsLo = Math.max(0, Math.floor(rawSteps));
    const run = Math.min(stepsLo, MAX_RECURSION_STEPS);
    let yLo = lastY;
    for (let s = 0; s < run; s++) yLo = clampForecast(c + phi * yLo);
    const yHi = clampForecast(c + phi * yLo);
    const frac = rawSteps - stepsLo;
    return clampForecast(yLo + (stepsLo - run + frac) * (yHi - yLo));
  };

  // FIT r2 is measured on the one-step-ahead relationship (y_now vs.
  // predicted from y_lag) — the thing AR(1) actually fits — not on
  // predict(x)'s multi-step recursion, which isn't what least squares
  // minimized.
  const oneStepPredict = oneStepFitted.slice(1); // same formula as above, reused rather than recomputed
  let ssRes = 0, ssTot = 0;
  for (let i = 0; i < yNow.length; i++) {
    ssRes += (yNow[i] - oneStepPredict[i]) ** 2;
    ssTot += (yNow[i] - yNowMean) ** 2;
  }
  const r2 = ssTot === 0 ? 1 : 1 - ssRes / ssTot;

  return { type: 'AR(1)', c, phi, r2, predict };
}

function formatAR1Equation(fit) {
  const sign = fit.c >= 0 ? '+' : '-';
  return `y_next = ${fmtCoef(fit.phi)}*y_previous ${sign} ${fmtCoef(Math.abs(fit.c))}  (one step per row, stepping forward from the last training row)`;
}

// ---------------------------------------------------------------------------
// Interpolation models (filling in BETWEEN rows, not forecasting past the end).
// Chosen over every other model type in this file by an interpolation-
// specific bootstrap study (every 4th row held out; see interp_all_models.js,
// interp_pool_configs.js, cd_flat_check.js, clamp10_ar1_tolerance.js):
// plain connect-the-dots beat every fitted curve on this project's real
// corpus, and a cross-validated pick between it and AR(1) was marginally
// better still. Differences between the final candidates were small and not
// individually significant, so treat this as a sensible default, not a proven
// optimum.
//
// fitConnectDots: straight lines between neighbouring points (sorted by x).
// Past the first/last point the end segment keeps going, but predictions are
// never allowed outside [min y - margin*range, max y + margin*range]
// (margin 10% by default) -- unclamped, a spiky end point sent one test
// dataset's score to -445; a hard flat edge fixed that but cost accuracy on
// ordinary trending edges, and a 10-25% margin kept most of it.
// LOESS (local linear regression, tricube weights). To predict at x it takes the
// k = ceil(span*n) nearest points (at least 4), weights them by (1-(d/h)^3)^3
// where h is the distance to the k-th nearest, and fits a weighted straight line.
// The span (0.3-1.0) is chosen by leave-one-out CV over a small grid. Data are
// sorted by x once, so the nearest points are found by walking outwards from x
// (O(k) per prediction) instead of sorting every point by distance each time
// (O(n log n)) -- the brute-force version was fine at a few hundred rows and
// hopeless at thousands. Above 300 rows the span search scores only ~300 evenly
// spaced leave-one-out points (identical to full leave-one-out at 300 or fewer).
function fitLoess(xs, ys) {
  if (xs.length !== ys.length) throw new Error('X and Y must have the same number of values.');
  const n = xs.length;
  if (n < 8) throw new Error(`LOESS needs at least 8 points (got ${n}).`);
  const order = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
  const px = order.map(i => xs[i]), py = order.map(i => ys[i]);
  const near = new Int32Array(n);
  const localFit = (x0, span, skip) => {
    const k = Math.max(4, Math.min(skip >= 0 ? n - 1 : n, Math.ceil(span * n)));
    let lo = 0, hi = n;                                   // first index with px >= x0
    while (lo < hi) { const m = (lo + hi) >> 1; if (px[m] >= x0) hi = m; else lo = m + 1; }
    let l = lo - 1, r = lo, h = 0;
    for (let c = 0; c < k; c++) {
      if (l === skip) l--;
      if (r === skip) r++;
      let pickLeft;
      if (l < 0) pickLeft = false; else if (r >= n) pickLeft = true; else pickLeft = (x0 - px[l] <= px[r] - x0);
      const idx = pickLeft ? l-- : r++;
      near[c] = idx; h = Math.abs(px[idx] - x0);
    }
    h = h || 1e-12;
    let sw = 0, swx = 0, swy = 0, swxx = 0, swxy = 0;
    for (let c = 0; c < k; c++) {
      const i = near[c], u = Math.abs(px[i] - x0) / (h * 1.0000001), w = u >= 1 ? 0 : (1 - u ** 3) ** 3;
      sw += w; swx += w * px[i]; swy += w * py[i]; swxx += w * px[i] * px[i]; swxy += w * px[i] * py[i];
    }
    if (sw <= 0) return py[near[0]];
    const mx = swx / sw, my = swy / sw, sxx = swxx - sw * mx * mx, sxy = swxy - sw * mx * my;
    return Math.abs(sxx) < 1e-12 * (1 + swxx) ? my : my + (sxy / sxx) * (x0 - mx);
  };
  const stride = Math.max(1, Math.ceil(n / 300));
  let bestSpan = 1, bestErr = Infinity;
  for (const span of [0.3, 0.4, 0.5, 0.6, 0.75, 1.0]) {
    let err = 0;
    for (let i = 0; i < n; i += stride) err += (py[i] - localFit(px[i], span, i)) ** 2;
    if (err < bestErr) { bestErr = err; bestSpan = span; }
  }
  const predict = x => (Number.isFinite(x) ? localFit(x, bestSpan, -1) : NaN);
  return { type: 'loess', span: bestSpan, predict, n };
}

// Core fit only (no cross-validation). The cross-validation below must call THIS,
// not fitConnectDots: fitConnectDots itself runs the cross-validation, so using it
// inside the folds would recurse (each fold running its own CV) and blow up
// exponentially with n -- hung the page at ~100 rows.
function fitConnectDotsCore(xs, ys, { clampMargin = 0.1 } = {}) {
  if (xs.length !== ys.length) throw new Error('X and Y must have the same number of values.');
  const n = xs.length;
  if (n < 2) throw new Error('Connect-the-dots needs at least 2 points.');
  const idx = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
  const px = idx.map(i => xs[i]), py = idx.map(i => ys[i]);
  const lo = Math.min(...py), hi = Math.max(...py), pad = clampMargin * (hi - lo);
  const predict = x => {
    if (!Number.isFinite(x)) return NaN;
    let a = 0, b = n - 1;                       // first index j >= 1 with px[j] >= x (clamped to n-1)
    while (b - a > 1) { const m = (a + b) >> 1; if (px[m] >= x) b = m; else a = m; }
    const j = Math.max(1, b);
    const span = px[j] - px[j - 1];
    const y = span === 0 ? py[j - 1] : py[j - 1] + (py[j] - py[j - 1]) * (x - px[j - 1]) / span;
    return Math.min(hi + pad, Math.max(lo - pad, y));
  };
  return { type: 'connect-dots', clampMargin, predict, n };
}

function fitConnectDots(xs, ys, { clampMargin = 0.1 } = {}) {
  const fit = fitConnectDotsCore(xs, ys, { clampMargin });
  const cv = interleavedCvR2(xs, ys, (tx, ty) => fitConnectDotsCore(tx, ty, { clampMargin }));
  return { ...fit, cvR2: cv ? cv.r2 : null, cvRmse: cv ? cv.rmse : null };
}

function formatConnectDotsEquation(fit) {
  return `straight lines between neighbouring points (sorted by x); past the ends the end line continues but predictions are capped at the data's y range +/- ${(100 * fit.clampMargin).toFixed(0)}%`;
}

// Two-sided fade, for filling gaps: a straight base line (Theil-Sen on up to 2000 sampled pairs) plus how
// far the neighbouring rows on BOTH sides sit from it, split by distance so the closer row counts more.
// That part fades as e^(-k * distance to the nearest row, in typical x steps), so the weight is 1 or less.
// k is picked by hiding rows (grid below), with a push toward 0 (= connect-the-dots); without the push it
// often did worse than connect-the-dots. Against connect-the-dots, overall error over 2% lower / higher:
// data.txt 30% / 9% of cases, synthetic series 5% / 5%. Passes through every row; past the ends the end
// row's pull fades toward the line. Rows sharing an x are averaged.
const TWO_SIDED_SPEEDS = [0, 0.01, 0.03, 0.1, 0.2, 0.35, 0.6, 1, 2, 4];
const TWO_SIDED_PRIOR_SD = 2; // spread of the prior on ln(k + 0.01), centred on k = 0
function fitAR1TwoSided(xs, ys) {
  const sums = new Map();
  xs.forEach((x, i) => { const s = sums.get(x) || [0, 0]; sums.set(x, [s[0] + ys[i], s[1] + 1]); });
  const tx = [...sums.keys()].sort((a, b) => a - b), ty = tx.map(x => sums.get(x)[0] / sums.get(x)[1]);
  const n = tx.length;
  if (n < 3) throw new Error('Two-sided fade needs at least 3 different x values.');
  // Returns x -> [base line, blended neighbour distance from it, distance to the nearest row in steps].
  const prepare = (px, py) => {
    const base = fitTheilSen(px, py, { maxPairs: 2000 }).predict;
    const r = py.map((v, i) => v - base(px[i]));
    const step = median(px.slice(1).map((v, i) => v - px[i]));
    return (x) => {
      // j = first row to the right of x
      let lo = 0, j = px.length;
      while (lo < j) { const mid = (lo + j) >> 1; if (px[mid] > x) j = mid; else lo = mid + 1; }
      const l = j - 1;
      const d1 = l >= 0 ? (x - px[l]) / step : Infinity, d2 = j < px.length ? (px[j] - x) / step : Infinity;
      const w = d2 === Infinity ? 1 : d1 === Infinity ? 0 : d2 / (d1 + d2);
      return [base(x), w * (l >= 0 ? r[l] : 0) + (1 - w) * (j < px.length ? r[j] : 0), Math.min(d1, d2)];
    };
  };
  const loss = TWO_SIDED_SPEEDS.map(() => 0);
  let hidden = 0;
  for (let fold = 0; fold < 5; fold++) {
    const keep = [], out = [];
    for (let i = 0; i < n; i++) (i > 0 && i < n - 1 && i % 5 === fold ? out : keep).push(i);
    if (!out.length) continue;
    const at = prepare(keep.map(i => tx[i]), keep.map(i => ty[i]));
    for (const i of out) {
      const [base, pull, d] = at(tx[i]);
      TWO_SIDED_SPEEDS.forEach((k, m) => { loss[m] += (ty[i] - base - Math.exp(-k * d) * pull) ** 2; });
      hidden++;
    }
  }
  const cost = TWO_SIDED_SPEEDS.map((k, m) => hidden * Math.log(loss[m] + 1e-300) +
    (Math.log((k + 0.01) / 0.01) / TWO_SIDED_PRIOR_SD) ** 2);
  const speed = TWO_SIDED_SPEEDS[cost.indexOf(Math.min(...cost))];
  const full = prepare(tx, ty);
  const predict = (x) => {
    const [base, pull, d] = full(x);
    return d === 0 ? base + pull : base + Math.exp(-speed * d) * pull;
  };
  return { type: 'ar1-two-sided', speed, step: median(tx.slice(1).map((v, i) => v - tx[i])), predict, n };
}

// Skill at filling a gap of `run` rows: 1 - (squared error on hidden rows) / (squared error of guessing the
// average of the rows kept that round). Inside rows only (hiding an end row would be extrapolating): they are
// cut into runs of `run` rows and every 5th run is hidden in turn, so each inside row is scored once. Rows
// sharing an x are averaged. Returns null when there are too few rows.
function gapSkill(xs, ys, fitFn, run = 1) {
  const sums = new Map();
  xs.forEach((x, i) => { const s = sums.get(x) || [0, 0]; sums.set(x, [s[0] + ys[i], s[1] + 1]); });
  const sx = [...sums.keys()].sort((a, b) => a - b), sy = sx.map(x => sums.get(x)[0] / sums.get(x)[1]);
  const n = sx.length, runs = Math.ceil((n - 2) / run);
  if (n < 10 || runs < 3) return null;
  const folds = Math.min(5, runs);
  let ssRes = 0, ssBase = 0;
  for (let k = 0; k < folds; k++) {
    const trX = [], trY = [], teX = [], teY = [];
    for (let i = 0; i < n; i++) {
      const hide = i > 0 && i < n - 1 && Math.floor((i - 1) / run) % folds === k;
      (hide ? teX : trX).push(sx[i]); (hide ? teY : trY).push(sy[i]);
    }
    if (trX.length < 4) return null;
    let predict;
    try { predict = fitFn(trX, trY).predict; } catch (e) { return null; }
    const mean = trY.reduce((a, v) => a + v, 0) / trY.length;
    for (let j = 0; j < teX.length; j++) {
      ssRes += (teY[j] - predict(teX[j])) ** 2;
      ssBase += (teY[j] - mean) ** 2;
    }
  }
  if (!(ssBase > 0) || !Number.isFinite(ssRes)) return null;
  return 1 - ssRes / ssBase;
}

// Interleaved cross-validation: every f-th row (starting at each offset in
// turn) is held out, the model is fit on the rest, and every row is scored
// exactly once -- pooled out-of-fold R² (vs the data's own variance) and
// RMSE. Rows are sorted by x first. Returns null if too few rows or any
// fold's fit/prediction fails. This is the honest "how good is this at
// filling in the gaps" number: in-sample R² is trivially 1 for an
// interpolator.
function interleavedCvR2(xs, ys, fitFn, folds = 5) {
  const n = xs.length;
  if (n < 6) return null;
  const f = Math.max(2, Math.min(folds, Math.floor(n / 3)));
  const order = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
  const sx = order.map(i => xs[i]), sy = order.map(i => ys[i]);
  const mean = sy.reduce((a, v) => a + v, 0) / n;
  const ssTot = sy.reduce((a, v) => a + (v - mean) ** 2, 0);
  let ssRes = 0;
  for (let k = 0; k < f; k++) {
    const trX = [], trY = [], teX = [], teY = [];
    for (let i = 0; i < n; i++) (i % f === k ? (teX.push(sx[i]), teY.push(sy[i])) : (trX.push(sx[i]), trY.push(sy[i])));
    try {
      const predict = fitFn(trX, trY).predict;
      for (let j = 0; j < teX.length; j++) {
        const e = teY[j] - predict(teX[j]);     // one argument only: AR(1)'s predict reads a 2nd arg as "previous real y"
        if (!Number.isFinite(e)) return null;
        ssRes += e * e;
      }
    } catch (e) { return null; }
  }
  return { r2: ssTot === 0 ? 1 : 1 - ssRes / ssTot, rmse: Math.sqrt(ssRes / n) };
}

// Auto interpolation: picks the best of connect-the-dots (clamped 10%), AR(1),
// natural cubic spline, LOESS and Two-sided fade by interleaved cross-validation
// on the data it is given: the highest out-of-fold R² wins, ties going to AR(1),
// then connect-the-dots, then LOESS, then spline, then Two-sided fade. A model that can't be fit (too few
// rows, etc.) is skipped. With fewer than 6 rows it is connect-the-dots alone.
// Study (cv_pool_test.js): on the real corpus the 4-model pool was never worse
// than connect-the-dots + AR(1) alone (trimmed R² 0.9792 vs 0.9785, tiny); on
// synthetic noisy curves it roughly halved the error at noise >= 0.25 and cost
// almost nothing at zero noise, and on a wiggly multi-wave curve cross-validation
// correctly rejected the smoothers. Real-corpus gain is small; the synthetic
// gain only applies to data with genuinely independent noise.
// Two-sided fade was added later. Hiding blocks of 1/3/6 rows, squared error with
// it vs without: data.txt 28% / 30% / 6% lower, synthetic 4% / 7% / 1% lower, 0-1
// data about the same (1% higher at most), past the end no clear difference.
function fitInterpolationAuto(xs, ys, { twoSided = true } = {}) {
  const order = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
  const sx = order.map(i => xs[i]), sy = order.map(i => ys[i]);
  const cd = fitConnectDots(xs, ys);
  const cands = [
    { key: 'ar', name: 'AR(1)', fit: fitAR1 },
    { key: 'cd', name: 'connect-the-dots (clamped 10%)', fit: fitConnectDotsCore, ready: cd, cv: cd.cvR2 },
    { key: 'lo', name: 'LOESS', fit: fitLoess },
    { key: 'sp', name: 'natural cubic spline', fit: (x, y) => fitNaturalCubicSpline(x, y) },
  ];                                                      // order = tie-break preference
  if (twoSided) cands.push({ key: 'ts', name: 'two-sided fade', fit: fitAR1TwoSided });
  const scores = {};
  let best = null;
  for (const c of cands) {
    let cv = c.cv !== undefined ? c.cv : null;
    if (c.cv === undefined) { try { const r = interleavedCvR2(sx, sy, c.fit); cv = r ? r.r2 : null; } catch (e) { cv = null; } }
    scores[c.key] = cv;
    if (cv !== null && Number.isFinite(cv) && (best === null || cv > best.cv + 1e-12)) best = { ...c, cv };
  }
  if (best === null) best = { ...cands[1], cv: cd.cvR2 };
  let chosenFit = null;
  try { chosenFit = best.ready || best.fit(sx, sy); } catch (e) { best = { ...cands[1], cv: cd.cvR2 }; chosenFit = cd; }
  return {
    type: 'interpolation-auto',
    chosen: best.name,
    cvR2: best.cv,
    cvScores: { 'connect-the-dots (clamped 10%)': scores.cd, 'AR(1)': scores.ar, 'LOESS': scores.lo, 'natural cubic spline': scores.sp, ...(twoSided ? { 'two-sided fade': scores.ts } : {}) },
    fit: chosenFit,
    predict: (x, ...known) => chosenFit.predict(x, ...known),
  };
}

// Prediction interval for a NEW OBSERVATION at x, for interpolation models, from
// cross-validated errors (the training-row residuals of an interpolator are ~0, so
// the usual residual-based interval is meaningless for them).
//   1. Errors from rows the model never saw: blocks of b = 1..maxBlock consecutive
//      rows are held out (a block every P = max(3b, b+4) rows, at several offsets),
//      the model is refit without them, and each held-out row's error is recorded
//      with the width g of the gap it sat in (x distance between the training rows
//      on either side) and its relative position t in that gap. Block sizes above 1
//      are what let the error be learned as a function of gap width.
//   2. Error variance model e^2 ~ a + c*h^2, h = g^2*t*(1-t): `a` is noise,
//      `c*h^2` is the curve bending between points (linear-interpolation error is
//      proportional to g^2*t*(1-t)). Fit by weighted least squares with a, c >= 0.
//   3. Non-constant error across x: the fit uses only held-out errors NEAR the query
//      x (tricube weights, adaptive bandwidth = distance to the ~20% nearest, at
//      least 40, errors), so a noisy stretch gets a wider interval than a quiet one.
//   4. At query x the actual gap g and position t of x between its training
//      neighbours give the predicted sd = sqrt(a + c*h^2); the interval is
//      point +/- z*sd (z from the normal, or optionally empirical weighted
//      quantiles of the locally standardised errors).
// Only covers x inside the data range (returns null outside). Returns null when
// there are too few rows for a meaningful error table (< 12).
// COVERAGE TEST RESULT (interval_coverage_test.js, 95% nominal): the local-x fit with
// NO gap term (the default, useGap=false) was the best-calibrated: 93.0% on 48,000
// synthetic new observations and 96.5% on 21 real datasets, and it fixed non-constant
// noise (varying-noise right half: plain CV 86.0% -> 92.4%, left half 98.6% -> 93.7%).
// The gap/bending term (useGap=true) did NOT help: 88.9% when combined with local-x,
// 88.5% when its coefficient was fit globally. Likely cause (untested): a noise term
// that ignores that interpolating near a data point leans on ONE noisy neighbour
// (variance ~ sigma^2*(1+t^2+(1-t)^2)), which the e^2 ~ a + c*h^2 form can't express.
// Follow-up (interval_coverage_results_nu.txt): scaling the noise variance by the
// two-neighbour factor (1+t^2+(1-t)^2)/1.5 (noiseShape, now on by default) moved coverage
// 93.0% -> 93.4% on synthetic data and 96.5% -> 96.1% on real data (both toward 95%).
// It did NOT rescue the gap term (still 89.4% with it), so that term stays off and the
// "neighbour-noise" explanation for its failure is NOT confirmed. The factor is derived for
// straight-line interpolation and only tested with connect-the-dots as the model.
// Spread-error test (interval_spread_estimation.js): errors measured against the TRUE spread are
// normal (excess kurtosis -0.01, tails exact) and cover 95.0%; the whole shortfall (93.2%) is
// random error in the estimated sd (~30% relative, ~3% bias). spreadInflation (now default)
// widens the multiplier for that: 93.4% -> 95.3% on synthetic data, and with Auto / LOESS as the
// model 95.4% / 95.9%; on the real corpus 96.1% -> 96.8% (slightly conservative). at() returns
// lower/upper and lowerWide/upperWide; with spreadInflation on (the default) both pairs are already widened.
// opts: level (0.95), maxBlock (4), useGap (false), local (true), noiseShape (true), spreadInflation (true), blocks (override
// list of block sizes), empirical (false). The flags exist so the pieces can be
// tested separately (interval_coverage_test.js).
function interpolationIntervalBuilder(xs, ys, fitFn, { level = 0.95, maxBlock = 4, useGap = false, local = true, blocks = null, empirical = false, gapGlobal = false, noiseShape = true, spreadInflation = true } = {}) {
  const n = xs.length;
  if (n < 12) return null;
  const order = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
  const sx = order.map(i => xs[i]), sy = order.map(i => ys[i]);
  const X = [], H = [], E = [], T = [];
  for (const b of (blocks || Array.from({ length: maxBlock }, (_, i) => i + 1))) {
    const P = Math.max(3 * b, b + 4);
    if (n < 2 * P) continue;
    const nOff = n <= 200 ? P : Math.min(P, 3);
    for (let o = 0; o < nOff; o++) {
      const k = Math.floor(o * P / nOff);
      const held = new Uint8Array(n);
      for (let i = 1; i <= n - 2; i++) if (((i - k) % P + P) % P < b) held[i] = 1;   // interior rows only, so every block has a training row on each side
      const trX = [], trY = [];
      for (let i = 0; i < n; i++) if (!held[i]) { trX.push(sx[i]); trY.push(sy[i]); }
      let predict;
      try { predict = fitFn(trX, trY).predict; } catch (e) { continue; }
      for (let i = 1; i < n - 1; i++) {
        if (!held[i] || held[i - 1]) continue;                  // start of a held-out block
        let j = i; while (j < n && held[j]) j++;               // block rows i..j-1, training neighbours i-1 and j
        if (j >= n) continue;
        const g = sx[j] - sx[i - 1];
        for (let m = i; m < j; m++) {
          const pr = predict(sx[m]);
          if (!Number.isFinite(pr)) continue;
          const t = g > 0 ? (sx[m] - sx[i - 1]) / g : 0.5;
          X.push(sx[m]); H.push(g * g * t * (1 - t)); E.push(sy[m] - pr); T.push(t);
        }
      }
    }
  }
  const N = X.length;
  if (N < 20) return null;
  const finalPredict = fitFn(sx, sy).predict;
  const xMin = sx[0], xMax = sx[n - 1];
  const zNorm = (() => { // inverse normal CDF (Acklam) for the two-sided level
    const p = 0.5 + level / 2, a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239], b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572], c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783], d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
    if (p > 0.97575) { const q = Math.sqrt(-2 * Math.log(1 - p)); return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    const q = p - 0.5, r = q * q; return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  })();
  const e2 = E.map(e => e * e), h2 = H.map(h => h * h);
  // noiseShape: interpolating at relative position t between two noisy neighbours has
  // noise variance sigma^2*(1 + t^2 + (1-t)^2) (the prediction leans on one neighbour near
  // a data point), normalised to 1 at the midpoint t = 0.5. u = that factor (or 1 if off).
  const nuOf = t => noiseShape ? (1 + t * t + (1 - t) * (1 - t)) / 1.5 : 1;
  const U = T.map(nuOf);
  // weights near x0 (or all ones), then NNLS fit of e^2 = a + c*h^2
  const weightsAt = (x0) => {
    if (!local) return { w: new Float64Array(N).fill(1), neff: N };
    const d = X.map(x => Math.abs(x - x0));
    const kLoc = Math.min(N, Math.max(40, Math.round(0.2 * N)));
    const bw = [...d].sort((p, q) => p - q)[kLoc - 1] * 1.0001 || 1e-12;
    const w = new Float64Array(N); let s1 = 0, s2 = 0;
    for (let j = 0; j < N; j++) { const u = d[j] / bw; w[j] = u >= 1 ? 0 : (1 - u ** 3) ** 3; s1 += w[j]; s2 += w[j] * w[j]; }
    return { w, neff: s2 > 0 ? s1 * s1 / s2 : 0 };
  };
  const fitVar = (w) => {
    let sw = 0, sh = 0, shh = 0, sy2 = 0, shy = 0;
    for (let j = 0; j < N; j++) { const wj = w[j]; if (!wj) continue; sw += wj * U[j] * U[j]; sh += wj * U[j] * h2[j]; shh += wj * h2[j] * h2[j]; sy2 += wj * U[j] * e2[j]; shy += wj * h2[j] * e2[j]; }
    if (sw <= 0) return { a: 0, c: 0 };
    const meanE2 = sy2 / sw;
    if (!useGap) return { a: meanE2, c: 0 };
    const det = sw * shh - sh * sh;
    let a, c;
    if (Math.abs(det) < 1e-18 * (1 + sw * shh)) return { a: meanE2, c: 0 };
    a = (sy2 * shh - sh * shy) / det; c = (sw * shy - sh * sy2) / det;
    if (c < 0) { c = 0; a = meanE2; }
    else if (a < 0) { a = 0; c = shh > 0 ? shy / shh : 0; }
    return { a, c };
  };
  // gapGlobal: the gap/bending coefficient c is fit once from ALL errors (stable), and only
  // the noise level `a` is estimated locally -- a 2-parameter local fit was too noisy.
  const globalFit = (() => { const all = new Float64Array(N).fill(1); return fitVar(all); })();
  const fitVarHybrid = (w) => {
    let sw = 0, s = 0;
    for (let j = 0; j < N; j++) { if (!w[j]) continue; sw += w[j] * U[j] * U[j]; s += w[j] * U[j] * (e2[j] - globalFit.c * h2[j]); }
    return { a: sw > 0 ? Math.max(s / sw, 0) : globalFit.a, c: globalFit.c };
  };
  // spreadInflation: the estimated sd carries random error (spread_error_test: ~30% relative at
  // ~80 effective nearby errors, essentially unbiased), and an interval built on a noisy sd covers
  // less than nominal even when errors are perfectly normal (93.2% vs 95.0% with the true sd).
  // The multiplier k solves  E_u[ P(|Z| <= k*exp(s*u)) ] = level, u ~ N(0,1), with the log-sd
  // scatter s modelled as 2.3/sqrt(effective n) (fit to the simulation: 0.29 at neff~52, 0.24 at ~109).
  const zq = Array.from({ length: 200 }, (_, i) => { let lo = -6, hi = 6; const u = (i + 0.5) / 200; for (let it = 0; it < 40; it++) { const m = (lo + hi) / 2; (0.5 * (1 + erfApprox(m / Math.SQRT2)) < u) ? lo = m : hi = m; } return (lo + hi) / 2; });
  function erfApprox(x) { const t = 1 / (1 + 0.3275911 * Math.abs(x)); const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return x >= 0 ? y : -y; }
  const inflatedZ = (neff) => {
    const sLog = Math.min(0.8, 2.3 / Math.sqrt(Math.max(neff, 4)));
    const cover = k => zq.reduce((a, z) => a + erfApprox(k * Math.exp(sLog * z) / Math.SQRT2), 0) / zq.length;
    let lo = zNorm, hi = zNorm * 3;
    for (let it = 0; it < 40; it++) { const m = (lo + hi) / 2; cover(m) < level ? lo = m : hi = m; }
    return (lo + hi) / 2;
  };
  const wq = (vals, w, p) => {                                  // weighted quantile
    const idx = vals.map((_, i) => i).filter(i => w[i] > 0).sort((i, j) => vals[i] - vals[j]);
    let tot = 0; for (const i of idx) tot += w[i];
    let acc = 0; for (const i of idx) { acc += w[i]; if (acc >= p * tot) return vals[i]; }
    return vals[idx[idx.length - 1]];
  };
  return {
    errorCount: N,
    at(x0) {
      if (!Number.isFinite(x0) || x0 < xMin || x0 > xMax) return null;
      let lo = 0, hi = n - 1;                                   // bracketing training rows
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (sx[m] > x0) hi = m; else lo = m; }
      const g = sx[hi] - sx[lo], t = g > 0 ? (x0 - sx[lo]) / g : 0.5, h = g * g * t * (1 - t);
      const { w, neff } = weightsAt(x0), { a, c } = gapGlobal && useGap ? fitVarHybrid(w) : fitVar(w);
      const sd = Math.sqrt(Math.max(a * nuOf(t) + c * h * h, 0));
      const point = finalPredict(x0);
      const zUse = spreadInflation ? inflatedZ(neff) : zNorm;
      let lower = point - zUse * sd, upper = point + zUse * sd;
      if (empirical) {
        const z = E.map((e, j) => e / Math.max(Math.sqrt(a * U[j] + c * h2[j]), 1e-12));
        lower = point + sd * wq(z, w, (1 - level) / 2); upper = point + sd * wq(z, w, 1 - (1 - level) / 2);
      }
      const zWide = inflatedZ(neff);       // always reported too, so callers can show/choose the widened interval
      return { point, lower, upper, sd, gap: g, position: t, effectiveN: neff, noiseVar: a * nuOf(t), bendCoef: c, multiplier: zUse,
               lowerWide: point - zWide * sd, upperWide: point + zWide * sd, multiplierWide: zWide };
    },
  };
}

// ARX / ARIMAX(1,d,0): AR(1) plus exogenous regressors (extra columns known at the time
// being predicted).  d = 0:  y_t = c + phi*y_(t-1) + sum_j beta_j*e_(t,j) + noise.
// d = 1 (ARIMAX(1,1,0)): the same model on first differences,
//   dy_t = c + phi*dy_(t-1) + sum_j beta_j*de_(t,j),  predicting y_t = y_(t-1) + dy_t.
// phi is shrunk toward 0 (phi_ols * pairs / (pairs + shrinkage); fitAR1 now uses a different
// rule, AR1_PRIOR); c and the betas are then refit by OLS on y_t - phi*y_(t-1), so the shrunk phi doesn't leave them biased.
// exog = array of n rows, each an array of k numbers (rows in the same order as ys).
// predict(exogRow, prevY, prevPrevY, prevExogRow) is a ONE-STEP forecast from real
// previous values (prevPrevY / prevExogRow only used when d = 1) -- there is no multi-step
// recursion because future exogenous values are not known.
function fitARX(exog, ys, { d = 0, shrinkage = 1.5 } = {}) {
  const n = ys.length;
  if (!Array.isArray(exog) || exog.length !== n || !Array.isArray(exog[0]) || !exog[0].length) throw new Error('ARX needs one exogenous row (array of numbers) per y value.');
  const k = exog[0].length;
  if (d !== 0 && d !== 1) throw new Error('d must be 0 or 1.');
  const lag = d + 1;
  const pairs = n - 1 - d;
  if (pairs < k + 3) throw new Error(`Need at least ${k + 4 + d} rows for an ARX fit with ${k} exogenous column(s) (got ${n}).`);
  const target = [], ylag = [], E = [];
  for (let t = lag; t < n; t++) {
    if (d === 0) { target.push(ys[t]); ylag.push(ys[t - 1]); E.push(exog[t]); }
    else { target.push(ys[t] - ys[t - 1]); ylag.push(ys[t - 1] - ys[t - 2]); E.push(exog[t].map((v, j) => v - exog[t - 1][j])); }
  }
  const ols = fitMultiLinear(target.map((_, i) => [ylag[i], ...E[i]]), target);
  const phi = ols.coeffs[0] * target.length / (target.length + shrinkage);
  const adj = fitMultiLinear(E, target.map((v, i) => v - phi * ylag[i]));
  const c = adj.intercept, beta = adj.coeffs;
  const predict = (exogRow, prevY, prevPrevY, prevExogRow) => {
    if (d === 0) return c + phi * prevY + beta.reduce((a, b, j) => a + b * exogRow[j], 0);
    return prevY + c + phi * (prevY - prevPrevY) + beta.reduce((a, b, j) => a + b * (exogRow[j] - prevExogRow[j]), 0);
  };
  let sse = 0;
  for (let i = 0; i < target.length; i++) { const e = target[i] - (c + phi * ylag[i] + beta.reduce((a, b, j) => a + b * E[i][j], 0)); sse += e * e; }
  const mu = target.reduce((a, v) => a + v, 0) / target.length, sst = target.reduce((a, v) => a + (v - mu) ** 2, 0);
  return { type: d === 0 ? 'ARX(1)' : 'ARIMAX(1,1,0)', d, c, phi, beta, r2: sst === 0 ? 1 : 1 - sse / sst, predict, exogColumns: k };
}

function formatARXEquation(fit) {
  const terms = fit.beta.map((b, j) => ` ${b >= 0 ? '+' : '-'} ${fmtCoef(Math.abs(b))}*exog${j + 1}`).join('');
  const dy = fit.d === 1 ? 'dy' : 'y';
  return `${dy}_next = ${fmtCoef(fit.c)} + ${fmtCoef(fit.phi)}*${dy}_previous${terms}${fit.d === 1 ? '   (dy = change from the previous row; predicts y_prev + dy_next)' : ''}`;
}

// AR(2): y_t = c + phi1*y_(t-1) + phi2*y_(t-2) + noise — one more lag than
// AR(1), for the autocorrelated cases a single lag doesn't fully capture
// (e.g. residual structure with damped oscillation or a slower-decaying
// echo, which AR(1) can't represent no matter what phi it picks). Fit by
// OLS of y[2:] on (y[1:-1], y[:-2]) via fitMultiLinear, same idea as AR(1)'s
// regression of y_now on y_lag but with a second predictor.
// Shrunk for the same reason AR(1) is pulled toward a prior: with only a
// handful of pairs (this pool's FIT windows are tiny), the OLS (phi1, phi2)
// pair can land in or near the unstable region and predict()'s recursion
// then diverges. Both coefficients are multiplied by pairs/(pairs+shrinkage),
// i.e. shrunk toward 0 together (AR(1) now uses a different rule, AR1_PRIOR).
function fitAR2(xs, ys, { shrinkage = 1.5 } = {}) {
  const n = xs.length;
  if (n < 5) throw new Error('Need at least 5 data points for an AR(2) fit.');
  const yLag1 = ys.slice(1, -1), yLag2 = ys.slice(0, -2), yNow = ys.slice(2);
  const pairs = yNow.length;
  const X = yLag1.map((v, i) => [v, yLag2[i]]);
  const fit = fitMultiLinear(X, yNow);
  const shrink = pairs / (pairs + shrinkage);
  const phi1 = fit.coeffs[0] * shrink;
  const phi2 = fit.coeffs[1] * shrink;
  const yLag1Mean = yLag1.reduce((a, v) => a + v, 0) / pairs;
  const yLag2Mean = yLag2.reduce((a, v) => a + v, 0) / pairs;
  const yNowMean = yNow.reduce((a, v) => a + v, 0) / pairs;
  const c = yNowMean - phi1 * yLag1Mean - phi2 * yLag2Mean;

  const lastY = ys[n - 1], prevY = ys[n - 2], lastX = xs[n - 1];
  const avgStep = (xs[n - 1] - xs[0]) / (n - 1) || 1;
  const clampForecast = forecastClamp(ys);

  // Same bug/fix as fitAR1's own oneStepFittedForChart comment: without
  // this, predict(x) (the only form the chart ever calls) is flat for
  // every x at or before the last training row (steps=0 there), then
  // staircases past it. Rows 0 and 1 have no two-lag one-step prediction
  // available yet, so they just show the real value; the last row is
  // forced to its real value too, so the chart curve ends exactly where
  // the extrapolation recursion below begins.
  const oneStepFittedForChart = ys.map((y, i) => (i < 2 || i === n - 1) ? y : c + phi1 * ys[i - 1] + phi2 * ys[i - 2]);

  const predict = (x, knownPrevY, unused, history) => {
    if (Number.isFinite(knownPrevY)) { // one step ahead from the latest real values
      const known = Array.isArray(history) ? history : (knownPrevY !== ys[ys.length - 1] ? [knownPrevY] : []);
      const all = ys.concat(known);
      return c + phi1 * all[all.length - 1] + phi2 * all[all.length - 2];
    }
    const forward = avgStep >= 0; // X may count down (see fitAR1)
    if (forward ? x <= lastX : x >= lastX) {
      if (forward ? x <= xs[0] : x >= xs[0]) return oneStepFittedForChart[0];
      for (let i = 1; i < n; i++) {
        if (forward ? x <= xs[i] : x >= xs[i]) {
          const span = xs[i] - xs[i - 1];
          const frac = span !== 0 ? (x - xs[i - 1]) / span : 0;
          return oneStepFittedForChart[i - 1] + frac * (oneStepFittedForChart[i] - oneStepFittedForChart[i - 1]);
        }
      }
      return oneStepFittedForChart[n - 1];
    }
    // Extrapolation: interpolate BETWEEN consecutive whole-step forecasts
    // instead of snapping each x to its nearest whole step (same staircase
    // bug and fix as fitAR1).
    const rawSteps = (x - lastX) / avgStep;
    if (!Number.isFinite(rawSteps)) return NaN;
    const stepsLo = Math.max(0, Math.floor(rawSteps));
    const run = Math.min(stepsLo, MAX_RECURSION_STEPS);
    let y2 = prevY, y1 = lastY;
    let yAtLo = lastY; // step 0 is just the real last training value, before any recursion
    for (let s = 0; s < run + 1; s++) {
      const next = clampForecast(c + phi1 * y1 + phi2 * y2);
      y2 = y1; y1 = next;
      if (s === run - 1) yAtLo = next; // captures the forecast AT step run, if run >= 1
    }
    const yAtHi = y1;
    const frac = rawSteps - stepsLo;
    return clampForecast(yAtLo + (stepsLo - run + frac) * (yAtHi - yAtLo));
  };

  const oneStepPredict = yLag1.map((v, i) => c + phi1 * v + phi2 * yLag2[i]);
  let ssRes = 0, ssTot = 0;
  for (let i = 0; i < yNow.length; i++) {
    ssRes += (yNow[i] - oneStepPredict[i]) ** 2;
    ssTot += (yNow[i] - yNowMean) ** 2;
  }
  const r2 = ssTot === 0 ? 1 : 1 - ssRes / ssTot;

  return { type: 'AR(2)', c, phi1, phi2, r2, predict };
}

function formatAR2Equation(fit) {
  const sign1 = fit.phi1 >= 0 ? '+' : '-';
  const sign2 = fit.phi2 >= 0 ? '+' : '-';
  const signC = fit.c >= 0 ? '+' : '-';
  return `y_next = ${sign1 === '+' ? '' : '-'}${fmtCoef(Math.abs(fit.phi1))}*y_previous ${sign2} ${fmtCoef(Math.abs(fit.phi2))}*y_two_back ${signC} ${fmtCoef(Math.abs(fit.c))}  (one step per row, stepping forward from the last two training rows)`;
}

// ARMA(1,1): y_t = c + phi*y_(t-1) + theta*e_(t-1) + e_t. Adds a
// moving-average term on top of AR(1)'s autoregressive one — useful when a
// single shock's effect on the residual decays after just one step (MA
// side) on top of the slower, persistent echo AR(1) alone captures. Fit via
// the Hannan-Rissanen two-step method (no iterative MLE/nonlinear solver
// needed, consistent with the rest of this file's plain-OLS-based fits):
//   1) Fit a longer AR model (order = min(5, floor(n/3)), at least 2) by
//      OLS to get proxy innovations (residuals) e_t.
//   2) Regress y_t on (y_(t-1), e_(t-1)) — using the step-1 residuals as a
//      stand-in for the true unobserved e_(t-1) — via fitMultiLinear to get
//      phi and theta directly.
// phi and theta are both shrunk toward 0 by pairs/(pairs+shrinkage), for the
// same reason as AR(2) (tiny FIT windows make raw OLS phi/theta unstable).
function fitARMA11(xs, ys, { shrinkage = 1.5 } = {}) {
  const n = xs.length;
  if (n < 6) throw new Error('Need at least 6 data points for an ARMA(1,1) fit.');
  const arOrder = Math.max(2, Math.min(5, Math.floor(n / 3)));

  // Step 1: long AR(arOrder) by OLS to get proxy residuals.
  const yLagsMatrix = [];
  const yTargetLong = [];
  for (let t = arOrder; t < n; t++) {
    yTargetLong.push(ys[t]);
    const row = [];
    for (let l = 1; l <= arOrder; l++) row.push(ys[t - l]);
    yLagsMatrix.push(row);
  }
  const longAr = fitMultiLinear(yLagsMatrix, yTargetLong);
  const eProxy = yTargetLong.map((y, i) => y - longAr.predict(yLagsMatrix[i])); // e_t for t = arOrder..n-1

  // Step 2: regress y_t on (y_(t-1), e_(t-1)). e_(t-1) is only known from
  // t = arOrder+1 onward (e_arOrder is the first available proxy residual).
  const X = [], yTarget = [];
  for (let t = arOrder + 1; t < n; t++) {
    const ePrev = eProxy[t - 1 - arOrder];
    X.push([ys[t - 1], ePrev]);
    yTarget.push(ys[t]);
  }
  if (X.length < 2) throw new Error('Not enough data left after the AR warm-up for an ARMA(1,1) fit.');
  const step2 = fitMultiLinear(X, yTarget);
  const pairs = X.length;
  const shrink = pairs / (pairs + shrinkage);
  const phi = step2.coeffs[0] * shrink;
  const theta = limitMA(step2.coeffs[1] * shrink);
  const yLagMean = X.reduce((a, row) => a + row[0], 0) / pairs;
  const eLagMean = X.reduce((a, row) => a + row[1], 0) / pairs;
  const yNowMean = yTarget.reduce((a, v) => a + v, 0) / pairs;
  const c = yNowMean - phi * yLagMean - theta * eLagMean;

  const lastY = ys[n - 1], lastX = xs[n - 1];
  const lastE = eProxy[eProxy.length - 1];
  const avgStep = (xs[n - 1] - xs[0]) / (n - 1) || 1;
  const clampForecast = forecastClamp(ys);

  // Same bug/fix as fitAR1's own oneStepFittedForChart comment: without
  // this, predict(x) (the only form the chart ever calls) is flat for
  // every x at or before the last training row, then staircases past it.
  // Rows 0..arOrder have no one-step prediction available yet (that's the
  // warm-up window used to build the proxy residuals), so they just show
  // the real value; the last row is forced to its real value too, so the
  // chart curve ends exactly where the extrapolation recursion begins.
  const oneStepFittedForChart = ys.map((y, i) => {
    if (i <= arOrder || i === n - 1) return y;
    const ePrev = eProxy[i - 1 - arOrder];
    return c + phi * ys[i - 1] + theta * ePrev;
  });

  // Forecasting an MA term past one step uses e=0 (its expected value) —
  // the last known residual only affects the very first predicted step.
  const predict = (x, knownPrevY, unused, history) => {
    if (Number.isFinite(knownPrevY)) { // one step ahead from the latest real values
      const known = Array.isArray(history) ? history : (knownPrevY !== ys[ys.length - 1] ? [knownPrevY] : []);
      let last = lastY, e = lastE; // carry the error forward through the real values seen since training
      for (const v of known) { e = v - (c + phi * last + theta * e); last = v; }
      return c + phi * last + theta * e;
    }
    const forward = avgStep >= 0; // X may count down (see fitAR1)
    if (forward ? x <= lastX : x >= lastX) {
      if (forward ? x <= xs[0] : x >= xs[0]) return oneStepFittedForChart[0];
      for (let i = 1; i < n; i++) {
        if (forward ? x <= xs[i] : x >= xs[i]) {
          const span = xs[i] - xs[i - 1];
          const frac = span !== 0 ? (x - xs[i - 1]) / span : 0;
          return oneStepFittedForChart[i - 1] + frac * (oneStepFittedForChart[i] - oneStepFittedForChart[i - 1]);
        }
      }
      return oneStepFittedForChart[n - 1];
    }
    // Extrapolation: interpolate BETWEEN consecutive whole-step forecasts
    // instead of snapping each x to its nearest whole step (same staircase
    // bug and fix as fitAR1).
    const rawSteps = (x - lastX) / avgStep;
    if (!Number.isFinite(rawSteps)) return NaN;
    const stepsLo = Math.max(0, Math.floor(rawSteps));
    const run = Math.min(stepsLo, MAX_RECURSION_STEPS);
    let y = lastY, e = lastE;
    let yAtLo = lastY;
    for (let s = 0; s < run + 1; s++) {
      y = clampForecast(c + phi * y + theta * e);
      e = 0;
      if (s === run - 1) yAtLo = y;
    }
    const yAtHi = y;
    const frac = rawSteps - stepsLo;
    return clampForecast(yAtLo + (stepsLo - run + frac) * (yAtHi - yAtLo));
  };

  const oneStepPredict = X.map(row => c + phi * row[0] + theta * row[1]);
  let ssRes = 0, ssTot = 0;
  for (let i = 0; i < yTarget.length; i++) {
    ssRes += (yTarget[i] - oneStepPredict[i]) ** 2;
    ssTot += (yTarget[i] - yNowMean) ** 2;
  }
  const r2 = ssTot === 0 ? 1 : 1 - ssRes / ssTot;

  return { type: 'ARMA(1,1)', c, phi, theta, r2, predict };
}

function formatARMA11Equation(fit) {
  const signPhi = fit.phi >= 0 ? '+' : '-';
  const signTheta = fit.theta >= 0 ? '+' : '-';
  const signC = fit.c >= 0 ? '+' : '-';
  return `y_next = ${signPhi === '+' ? '' : '-'}${fmtCoef(Math.abs(fit.phi))}*y_previous ${signTheta} ${fmtCoef(Math.abs(fit.theta))}*e_previous ${signC} ${fmtCoef(Math.abs(fit.c))}  (one step per row; e_previous decays to 0 beyond the first forecast step)`;
}

// ARIMA(p,d,q): generalizes AR(1)/AR(2)/ARMA(1,1) above with the one piece
// they're missing — the "I" (differencing) term, for genuinely NON-
// STATIONARY series (a stochastic trend/random walk), where fitting a
// mean-reverting AR/ARMA model directly to the levels is the wrong model.
// Differences the series d times, fits AR(p)+MA(q) on the DIFFERENCED
// series via the same Hannan-Rissanen two-step OLS method ARMA(1,1) uses
// (generalized to arbitrary small p/q), then integrates forecasts back up
// (cumulative-sum) to the original Y scale. Same shrink-toward-0 rule as AR(2)/ARMA on
// the AR/MA coefficients as the other AR-family models here, for the same
// reason (tiny FIT windows destabilize raw OLS).
//
// predict(x, knownPrevY) follows the exact same convention fitAR1
// introduced (see its own comment above): when a caller walking forward
// through real data reveals the REAL previous y (via
// computeR2Sequential), this re-derives the REAL differenced history and
// REAL one-step residuals from that actual data and forecasts exactly ONE
// step — rather than recursing blind from the end of training. This
// matters more here than for AR(1)/AR(2): differencing then integrating
// compounds recursive error through a cumulative sum on top of the
// recursion itself, and an early prototype of this model, backtested
// without real-data re-anchoring, suffered catastrophic blowups on longer
// series (e.g. a ~400-step blind recursion on "Movie Gross" scored
// R²=-198) purely from that compounding, not from any flaw in the
// underlying ARIMA math — confirmed by the fact that adding this exact
// re-anchoring took that same dataset to R²=0.999 with no other change.
function differenceOnceForARIMA(series) {
  const out = [];
  for (let t = 1; t < series.length; t++) out.push(series[t] - series[t - 1]);
  return out;
}
// A moving-average (MA) coefficient outside -1..1 makes the past errors grow at every step, so the
// forecasts run away (seen: -1.47 gave 624, 874, 1243 for values near 93). Keep it just inside.
const MA_LIMIT = 0.98;
const limitMA = v => Math.max(-MA_LIMIT, Math.min(MA_LIMIT, v));

function fitARIMA(xs, ys, { p = 1, d = 1, q = 0, shrinkage = 1.5 } = {}) {
  ({ xs, ys } = collapseRepeatedX(xs, ys)); // one value per x, see collapseRepeatedX
  const n = xs.length;
  const lastLevels = []; // last value of the k-times-differenced series (k=0..d-1), needed to integrate forecasts back up
  let series = ys.slice();
  for (let k = 0; k < d; k++) { lastLevels.push(series[series.length - 1]); series = differenceOnceForARIMA(series); }
  const w = series; // the series actually modeled (length n-d)
  const minNeeded = Math.max(p, q) + p + q + 3;
  if (w.length < minNeeded) throw new Error(`Need at least ${minNeeded + d} data points for ARIMA(${p},${d},${q}).`);

  const meanOf = a => a.reduce((s, v) => s + v, 0) / a.length;
  let phis = new Array(p).fill(0), thetas = new Array(q).fill(0), c = 0, eProxy = null, arOrderUsed = 0;

  if (p === 0 && q === 0) {
    c = meanOf(w);
  } else if (q === 0) {
    const yLags = [], yTarget = [];
    for (let t = p; t < w.length; t++) { yTarget.push(w[t]); const row = []; for (let l = 1; l <= p; l++) row.push(w[t - l]); yLags.push(row); }
    const fit = fitMultiLinear(yLags, yTarget);
    const pairs = yTarget.length;
    const shrink = pairs / (pairs + shrinkage);
    phis = fit.coeffs.map(v => v * shrink);
    const means = Array.from({ length: p }, (_, l) => meanOf(yLags.map(row => row[l])));
    c = meanOf(yTarget) - phis.reduce((s, phi, l) => s + phi * means[l], 0);
  } else {
    arOrderUsed = Math.max(p + q + 2, Math.min(6, Math.floor(w.length / 3)));
    const yLagsLong = [], yTargetLong = [];
    for (let t = arOrderUsed; t < w.length; t++) { yTargetLong.push(w[t]); const row = []; for (let l = 1; l <= arOrderUsed; l++) row.push(w[t - l]); yLagsLong.push(row); }
    const longAr = fitMultiLinear(yLagsLong, yTargetLong);
    eProxy = yTargetLong.map((y, i) => y - longAr.predict(yLagsLong[i]));

    const X = [], yTarget2 = [];
    const start = arOrderUsed + q;
    for (let t = start; t < w.length; t++) {
      const row = [];
      for (let l = 1; l <= p; l++) row.push(w[t - l]);
      for (let l = 1; l <= q; l++) row.push(eProxy[t - l - arOrderUsed]);
      X.push(row); yTarget2.push(w[t]);
    }
    if (X.length < p + q + 2) throw new Error(`Not enough data left after warm-up for ARIMA(${p},${d},${q}).`);
    const step2 = fitMultiLinear(X, yTarget2);
    const pairs = X.length;
    const shrink = pairs / (pairs + shrinkage);
    phis = step2.coeffs.slice(0, p).map(v => v * shrink);
    thetas = step2.coeffs.slice(p, p + q).map(v => limitMA(v * shrink));
    const colMeans = Array.from({ length: p + q }, (_, j) => meanOf(X.map(row => row[j])));
    const used = [...phis, ...thetas];
    c = meanOf(yTarget2) - colMeans.reduce((s, m, j) => s + used[j] * m, 0);
  }

  let oneStepPredict, target, oneStepStartInW;
  if (p === 0 && q === 0) { oneStepStartInW = 0; target = w; oneStepPredict = w.map(() => c); }
  else if (q === 0) { oneStepStartInW = p; target = w.slice(p); oneStepPredict = target.map((_, i) => c + phis.reduce((s, phi, l) => s + phi * w[p + i - 1 - l], 0)); }
  else {
    oneStepStartInW = arOrderUsed + q;
    target = w.slice(oneStepStartInW);
    oneStepPredict = target.map((_, i) => {
      const t = oneStepStartInW + i; let v = c;
      for (let l = 1; l <= p; l++) v += phis[l - 1] * w[t - l];
      for (let l = 1; l <= q; l++) v += thetas[l - 1] * eProxy[t - l - arOrderUsed];
      return v;
    });
  }
  const targetMean = meanOf(target);
  let ssRes = 0, ssTot = 0;
  for (let i = 0; i < target.length; i++) { ssRes += (target[i] - oneStepPredict[i]) ** 2; ssTot += (target[i] - targetMean) ** 2; }
  const r2 = ssTot === 0 ? 1 : 1 - ssRes / ssTot;

  const lastX = xs[n - 1];
  const avgStep = (xs[n - 1] - xs[0]) / (n - 1) || 1;
  // Bound for forecastW's blind multi-step recursion below -- ONLY used to
  // keep the CHART's drawn curve on-screen past the last real row; never
  // touches oneStepPredict/r2 above (what selection and the reported R²
  // actually score), so this can't change which model wins or its reported
  // accuracy. Needed because forecastW has no built-in stationarity
  // guarantee (phis/thetas are only shrunk toward 0, not hard-capped), and
  // a chart can ask for hundreds of steps past the last training row (e.g.
  // a long monthly series charted over its own full X range) -- confirmed
  // directly on "congress poll" (415 monthly rows): a mildly unstable
  // ARIMA(1,1,1) fit recursed over ~400 steps and reached y=1248 against a
  // real data range of 10-86, visibly shooting off the top of the chart.
  const yDataRange = (Math.max(...ys) - Math.min(...ys)) || 1;
  const forecastBoundMultiplier = 3;
  const clampForecast = (v) => {
    const delta = v - ys[n - 1];
    const bound = forecastBoundMultiplier * yDataRange;
    return delta > bound ? ys[n - 1] + bound : delta < -bound ? ys[n - 1] - bound : v;
  };
  const wHistoryInit = w.slice(), eHistoryInit = eProxy ? eProxy.slice() : [];

  // --- Chart-only one-step-fitted curve, in Y-space (not w-space), for
  // every original row -- same fix and same reasoning as fitAR1's own
  // oneStepFittedForChart above: without this, predict(x) (no knownPrevY,
  // the only form the chart ever calls) returns a flat ys[n-1] for every x
  // at or before the last training row (steps=round((x-lastX)/avgStep) is
  // exactly 0 there), then jumps to a staircase of whole-step forecasts
  // past it. Fix needs one extra piece ARIMA has that AR(1) doesn't: the
  // one-step forecasts above (oneStepPredict) live in DIFFERENCED (w)
  // space, so each one has to be integrated back up through d levels using
  // the REAL historical level values at the right position -- not a
  // fictional recursively-built level the way forecastW does for genuine
  // extrapolation -- to land back on the original Y scale at the right row.
  const levelsStatic = [ys];
  for (let k = 0; k < d; k++) levelsStatic.push(differenceOnceForARIMA(levelsStatic[levelsStatic.length - 1]));
  // levelsStatic[k][m] is the real k-times-differenced value whose right
  // edge is original row (m+k) -- so levelsStatic[k][T-1-k] is the real
  // value at level k immediately before row T, for any k.
  const oneStepFittedForChart = ys.map((y, i) => i); // placeholder shape, filled below
  for (let T = 0; T < n; T++) {
    const j = T - d - oneStepStartInW; // index into oneStepPredict/target, if this row has one
    if (j >= 0 && j < oneStepPredict.length && T !== n - 1) {
      let v = oneStepPredict[j];
      for (let k = d - 1; k >= 0; k--) v = levelsStatic[k][T - 1 - k] + v;
      oneStepFittedForChart[T] = v;
    } else {
      // No model-based one-step value available yet (still inside the
      // warm-up window) -- OR this is the last row, forced to the real
      // value so the chart's fitted curve ends exactly where the
      // extrapolation recursion below begins (same real anchor, same
      // "seamless join" fix as fitAR1's chart curve uses).
      oneStepFittedForChart[T] = ys[T];
    }
  }

  function computeWLevels(yArr) { let s = yArr.slice(); for (let k = 0; k < d; k++) s = differenceOnceForARIMA(s); return s; }
  // Forecast from the first `end` entries of wHist only (reads wHist[end-l]),
  // so callers don't have to slice a prefix copy for every step.
  function oneStepWForecastAt(wHist, end, eHist) {
    let v = c;
    for (let l = 1; l <= p; l++) v += phis[l - 1] * wHist[end - l];
    for (let l = 1; l <= q; l++) v += thetas[l - 1] * (eHist.length >= l ? eHist[eHist.length - l] : 0);
    return v;
  }
  function oneStepWForecast(wHist, eHist) { return oneStepWForecastAt(wHist, wHist.length, eHist); }
  const farState = { wh: wHistoryInit.slice(), eh: eHistoryInit.slice(), running: lastLevels.slice(), levelForecasts: [] };
  function levelForecastsUpTo(steps) {
    const { wh, eh, running, levelForecasts } = farState;
    while (levelForecasts.length < steps) {
      let v = c;
      for (let l = 1; l <= p; l++) v += phis[l - 1] * wh[wh.length - l];
      for (let l = 1; l <= q; l++) v += thetas[l - 1] * (eh.length >= l ? eh[eh.length - l] : 0);
      wh.push(v); eh.push(0);
      for (let k = d - 1; k >= 0; k--) { running[k] += v; v = running[k]; }
      levelForecasts.push(clampForecast(v));
    }
    return levelForecasts;
  }

  const predict = (x, knownPrevY, unused, history) => {
    if (typeof knownPrevY === 'number' && Number.isFinite(knownPrevY)) {
      const known = Array.isArray(history) ? history : (knownPrevY !== ys[ys.length - 1] ? [knownPrevY] : []);
      const levels = [ys.concat(known)];
      for (let k = 0; k < d; k++) levels.push(differenceOnceForARIMA(levels[k]));
      const wHist = levels[d], last = levels[0][levels[0].length - 1];
      const minNeededHere = Math.max(p, 1) + (q > 0 ? q : 0);
      if (wHist.length <= minNeededHere) return last;
      const eHist = [];
      if (q > 0) for (let t = Math.max(p, 1); t < wHist.length; t++) eHist.push(wHist[t] - oneStepWForecastAt(wHist, t, eHist));
      let v = oneStepWForecast(wHist, eHist);
      for (let k = d - 1; k >= 0; k--) v = levels[k][levels[k].length - 1] + v;
      return v;
    }
    const forward = avgStep >= 0;
    if (forward ? x <= lastX : x >= lastX) {
      if (forward ? x <= xs[0] : x >= xs[0]) return oneStepFittedForChart[0];
      for (let i = 1; i < n; i++) {
        if (forward ? x <= xs[i] : x >= xs[i]) {
          const span = xs[i] - xs[i - 1];
          const frac = span !== 0 ? (x - xs[i - 1]) / span : 0;
          return oneStepFittedForChart[i - 1] + frac * (oneStepFittedForChart[i] - oneStepFittedForChart[i - 1]);
        }
      }
      return oneStepFittedForChart[n - 1];
    }
    // Extrapolation: interpolate linearly BETWEEN consecutive whole-step
    // forecasts, instead of snapping each x to its NEAREST whole step
    // (same staircase bug and same fix as fitAR1's chart curve).
    const rawSteps = (x - lastX) / avgStep;
    if (!Number.isFinite(rawSteps)) return NaN;
    const stepsLo = Math.max(0, Math.floor(rawSteps));
    const run = Math.min(stepsLo, MAX_RECURSION_STEPS);
    const levelForecasts = levelForecastsUpTo(run + 1);
    const yLo = run === 0 ? ys[n - 1] : levelForecasts[run - 1];
    const yHi = levelForecasts[run];
    const frac = rawSteps - stepsLo;
    return clampForecast(yLo + (stepsLo - run + frac) * (yHi - yLo));
  };

  return { type: `ARIMA(${p},${d},${q})`, p, d, q, phis, thetas, c, r2, predict };
}

function formatARIMAEquation(fit) {
  const lagTerms = fit.phis.map((phi, i) => `${phi >= 0 ? '+' : '-'} ${fmtCoef(Math.abs(phi))}*w_(t-${i + 1})`).join(' ');
  const maTerms = fit.thetas.map((th, i) => `${th >= 0 ? '+' : '-'} ${fmtCoef(Math.abs(th))}*e_(t-${i + 1})`).join(' ');
  return `w_t = ${fmtCoef(fit.c)} ${lagTerms} ${maTerms}  (w = y differenced ${fit.d} time${fit.d === 1 ? '' : 's'}; forecasts are integrated back up to y)`;
}

// Auto-selects (p,d,q) from a small, deliberately conservative grid via an
// internal FIT/CHECK split carved out of whatever (xs, ys) it's given —
// same discipline as selectByExtrapolation's own FIT/CHECK split, so this
// can act as a single CANDIDATES pool entry (like AR(1)) rather than
// bloating the pool with several near-duplicate fixed-config ARIMA
// entries. Scored via computeR2Sequential (walk-forward, real-data
// re-anchored) on the internal CHECK split, consistent with how this
// model is meant to be evaluated everywhere else.
const ARIMA_AUTO_CONFIGS = [{ p: 1, d: 1, q: 0 }, { p: 0, d: 1, q: 1 }, { p: 1, d: 1, q: 1 }, { p: 2, d: 1, q: 0 }];
function fitARIMAAuto(xs, ys) {
  ({ xs, ys } = collapseRepeatedX(xs, ys));
  const n = xs.length;
  if (n < 12) throw new Error('Need at least 12 data points for ARIMA auto-selection.');
  const fitLen = Math.max(8, Math.floor(n * 0.7));
  const fitXs = xs.slice(0, fitLen), fitYs = ys.slice(0, fitLen);
  const checkXs = xs.slice(fitLen), checkYs = ys.slice(fitLen);

  let chosenCfg = null;
  if (checkXs.length >= 3) {
    let bestCheckR2 = -Infinity;
    for (const cfg of ARIMA_AUTO_CONFIGS) {
      let fit; try { fit = fitARIMA(fitXs, fitYs, cfg); } catch (e) { continue; }
      const r2 = computeR2Sequential(fitYs[fitYs.length - 1], checkXs, checkYs, fit.predict);
      if (r2 > bestCheckR2) { bestCheckR2 = r2; chosenCfg = cfg; }
    }
  }
  if (!chosenCfg) chosenCfg = { p: 1, d: 1, q: 0 }; // not enough data to internally validate a choice — fall back to the simplest config
  return fitARIMA(xs, ys, chosenCfg);
}

// ---------------------------------------------------------------------------
// SARIMAX: Seasonal ARIMA with eXogenous regressors. ARIMA above still
// handles only a TREND (a stochastic drift, via differencing) — it has no
// notion of a repeating CYCLE (e.g. "every 12 rows the pattern repeats"),
// and no way to let another column help predict y. SARIMAX adds both:
//   - Seasonal: an extra differencing step at lag `s` (on top of the
//     regular lag-1 differencing), plus seasonal AR/MA terms at multiples
//     of `s`, generalizing fitARIMA's single differencing stage into a
//     CHAIN of stages, each with its own lag.
//   - eXogenous: other columns, known at the same row as y, handled the
//     standard "regression with ARMA errors" way — regress y on them first,
//     then run the seasonal-ARIMA machinery on the LEFTOVER residual
//     series, adding the exogenous contribution back at the end.
// This is a hand-written JS equivalent of Python's statsmodels SARIMAX, not
// a port — there's no JavaScript SARIMAX to build on, and running the real
// (Python-only) one would mean a separate Python process, which this
// project (100% client-side JS, confirmed with the user before building
// this) deliberately doesn't have.
//
// exog, if given, must be known for every forecast row too — this is a
// real, unavoidable limitation of adding exogenous regressors to ANY
// forecasting tool, not something specific to this implementation.
// predict's 3rd argument lets a caller supply that future row; without it,
// the exogenous contribution just holds at its last training-row value
// (clearly a simplification, not a real forecast of those other columns).
function diffByLag(series, lag) {
  const out = [];
  for (let t = lag; t < series.length; t++) out.push(series[t] - series[t - lag]);
  return out;
}
function fitSARIMA(xs, ys, { p = 1, d = 1, q = 0, P = 0, D = 0, Q = 0, s = 1, exog = null, shrinkage = 1.5 } = {}) {
  const n = xs.length;
  if (!Number.isInteger(s) || s < 1) s = 1;
  if (exog && exog.length && exog.some(col => col.length !== n)) {
    throw new Error('SARIMAX exogenous columns must be the same length as y.');
  }

  // --- Step 1: regress out the exogenous columns (if any); everything
  // below models the LEFTOVER residual series.
  let exogFit = null, lastExogRow = null, Xexog = null;
  let yForArima = ys;
  if (exog && exog.length) {
    Xexog = ys.map((_, i) => exog.map(col => col[i]));
    exogFit = fitMultiLinear(Xexog, ys);
    yForArima = ys.map((y, i) => y - exogFit.predict(Xexog[i]));
    lastExogRow = Xexog[n - 1];
  }

  // --- Step 2: the differencing CHAIN -- D seasonal diffs at lag s, then d
  // regular diffs at lag 1 -- generalizing fitARIMA's single lag-1 chain.
  // levelsStatic[0] = yForArima; levelsStatic[k] = that series differenced
  // k times by the stage lags below; levelsStatic[L] (L = stageLags.length)
  // is `w`, the series actually modeled.
  const stageLags = [...new Array(D).fill(s), ...new Array(d).fill(1)];
  const L = stageLags.length;
  const levelsStatic = [yForArima.slice()];
  for (const lag of stageLags) levelsStatic.push(diffByLag(levelsStatic[levelsStatic.length - 1], lag));
  const w = levelsStatic[L];
  const cumLag = [0];
  for (const lag of stageLags) cumLag.push(cumLag[cumLag.length - 1] + lag);

  const arLags = [...(p > 0 ? Array.from({ length: p }, (_, i) => i + 1) : []), ...(P > 0 ? Array.from({ length: P }, (_, i) => (i + 1) * s) : [])];
  const maLags = [...(q > 0 ? Array.from({ length: q }, (_, i) => i + 1) : []), ...(Q > 0 ? Array.from({ length: Q }, (_, i) => (i + 1) * s) : [])];
  const maxArLag = arLags.length ? Math.max(...arLags) : 0;
  const maxMaLag = maLags.length ? Math.max(...maLags) : 0;
  const minNeeded = maxArLag + maxMaLag + arLags.length + maLags.length + 3;
  if (w.length < minNeeded) {
    throw new Error(`Need more data for SARIMA(${p},${d},${q})(${P},${D},${Q})[${s}] -- have ${n} rows, need more.`);
  }

  const meanOf = a => a.reduce((sum, v) => sum + v, 0) / a.length;
  let phis = new Array(arLags.length).fill(0), thetas = new Array(maLags.length).fill(0), c = 0, eProxy = null, longArOrder = 0;

  if (arLags.length === 0 && maLags.length === 0) {
    c = meanOf(w);
  } else if (maLags.length === 0) {
    const yLags = [], yTarget = [];
    for (let t = maxArLag; t < w.length; t++) { yTarget.push(w[t]); yLags.push(arLags.map(l => w[t - l])); }
    const fit = fitMultiLinear(yLags, yTarget);
    const pairs = yTarget.length, shrink = pairs / (pairs + shrinkage);
    phis = fit.coeffs.map(v => v * shrink);
    const means = arLags.map((_, j) => meanOf(yLags.map(row => row[j])));
    c = meanOf(yTarget) - phis.reduce((sum, phi, j) => sum + phi * means[j], 0);
  } else {
    longArOrder = Math.max(maxArLag + maLags.length + 2, Math.min(10, Math.floor(w.length / 3)));
    const yLagsLong = [], yTargetLong = [];
    for (let t = longArOrder; t < w.length; t++) { yTargetLong.push(w[t]); const row = []; for (let l = 1; l <= longArOrder; l++) row.push(w[t - l]); yLagsLong.push(row); }
    const longAr = fitMultiLinear(yLagsLong, yTargetLong);
    eProxy = yTargetLong.map((y, i) => y - longAr.predict(yLagsLong[i]));

    const X = [], yTarget2 = [];
    const start = longArOrder + maxMaLag;
    for (let t = start; t < w.length; t++) {
      const row = [];
      for (const l of arLags) row.push(w[t - l]);
      for (const l of maLags) row.push(eProxy[t - l - longArOrder]);
      X.push(row); yTarget2.push(w[t]);
    }
    if (X.length < arLags.length + maLags.length + 2) throw new Error(`Not enough data left after warm-up for SARIMA(${p},${d},${q})(${P},${D},${Q})[${s}].`);
    const step2 = fitMultiLinear(X, yTarget2);
    const pairs = X.length, shrink = pairs / (pairs + shrinkage);
    phis = step2.coeffs.slice(0, arLags.length).map(v => v * shrink);
    thetas = step2.coeffs.slice(arLags.length).map(v => limitMA(v * shrink));
    const colMeans = Array.from({ length: arLags.length + maLags.length }, (_, j) => meanOf(X.map(row => row[j])));
    const used = [...phis, ...thetas];
    c = meanOf(yTarget2) - colMeans.reduce((sum, m, j) => sum + used[j] * m, 0);
  }

  // Forecast from the first `end` entries of wHist only (reads wHist[end-lag]),
  // so callers don't have to slice a prefix copy for every step.
  function oneStepWForecastAt(wHist, end, eHist) {
    let v = c;
    arLags.forEach((lag, idx) => { v += phis[idx] * wHist[end - lag]; });
    maLags.forEach((lag, idx) => { v += thetas[idx] * (eHist.length >= lag ? eHist[eHist.length - lag] : 0); });
    return v;
  }
  function oneStepWForecast(wHist, eHist) { return oneStepWForecastAt(wHist, wHist.length, eHist); }
  function rebuildEHistory(wHist) {
    if (!maLags.length) return [];
    const eh = [];
    const minHist = arLags.length ? Math.max(...arLags) : 1;
    for (let t = minHist; t < wHist.length; t++) { eh.push(wHist[t] - oneStepWForecastAt(wHist, t, eh)); }
    return eh;
  }
  // Integrates ONE new w-level value all the way back up to yForArima scale,
  // appending the new value at every stage's history along the way --
  // generalizes fitARIMA's "integrate back up" trick to a chain of stages
  // with possibly-different lags (lag s for seasonal stages, lag 1 for
  // regular ones), instead of always undoing a single lag-1 diff.
  function appendForecastStep(stageHistories, wValue) {
    const vals = new Array(L + 1);
    vals[L] = wValue;
    for (let k = L - 1; k >= 0; k--) {
      const hist = stageHistories[k];
      vals[k] = hist[hist.length - stageLags[k]] + vals[k + 1];
    }
    for (let k = 0; k <= L; k++) stageHistories[k].push(vals[k]);
    return vals[0];
  }

  let oneStepPredict, target, oneStepStartInW;
  if (arLags.length === 0 && maLags.length === 0) { oneStepStartInW = 0; target = w; oneStepPredict = w.map(() => c); }
  else if (maLags.length === 0) {
    oneStepStartInW = maxArLag; target = w.slice(maxArLag);
    oneStepPredict = target.map((_, i) => { const t = maxArLag + i; let v = c; arLags.forEach((l, idx) => v += phis[idx] * w[t - l]); return v; });
  } else {
    oneStepStartInW = longArOrder + maxMaLag; target = w.slice(oneStepStartInW);
    oneStepPredict = target.map((_, i) => {
      const t = oneStepStartInW + i; let v = c;
      arLags.forEach((l, idx) => v += phis[idx] * w[t - l]);
      maLags.forEach((l, idx) => v += thetas[idx] * eProxy[t - l - longArOrder]);
      return v;
    });
  }
  const targetMean = meanOf(target);
  let ssRes = 0, ssTot = 0;
  for (let i = 0; i < target.length; i++) { ssRes += (target[i] - oneStepPredict[i]) ** 2; ssTot += (target[i] - targetMean) ** 2; }
  const r2 = ssTot === 0 ? 1 : 1 - ssRes / ssTot;

  const lastX = xs[n - 1];
  const avgStep = (xs[n - 1] - xs[0]) / (n - 1) || 1;
  const exogAt = row => exogFit ? exogFit.predict(row) : 0;
  const clampForecast = forecastClamp(ys);

  // Chart-only one-step-fitted curve in original Y units, for every row --
  // same reasoning as fitARIMA's own oneStepFittedForChart (see its
  // comment): reintegrates each one-step w-prediction back up through the
  // REAL historical stage values (not a recursively-built fictional one),
  // then adds the real exogenous contribution for that row back on top.
  const oneStepFittedForChart = ys.map((y, i) => i);
  for (let T = 0; T < n; T++) {
    const j = T - cumLag[L] - oneStepStartInW;
    if (j >= 0 && j < oneStepPredict.length && T !== n - 1) {
      let v = oneStepPredict[j];
      for (let k = L - 1; k >= 0; k--) v = levelsStatic[k][T - cumLag[k + 1]] + v;
      oneStepFittedForChart[T] = v + exogAt(Xexog ? Xexog[T] : null);
    } else {
      oneStepFittedForChart[T] = ys[T];
    }
  }

  // Blind multi-step recursion from the end of training, cached and only
  // extended as far as the furthest step anyone has asked for. The
  // exogenous contribution is NOT cached here (it depends on the row passed
  // to each predict call); it is added per call below.
  const farState = { wh: w.slice(), eh: eProxy ? eProxy.slice() : [], stageHistories: levelsStatic.map(arr => arr.slice()), baseForecasts: [] };
  function baseForecastsUpTo(steps) {
    const { wh, eh, stageHistories, baseForecasts } = farState;
    while (baseForecasts.length < steps) {
      const v = oneStepWForecast(wh, eh); wh.push(v); eh.push(0);
      baseForecasts.push(appendForecastStep(stageHistories, v));
    }
    return baseForecasts;
  }

  const predict = (x, knownPrevY, futureExogRow, history) => {
    if (typeof knownPrevY === 'number' && Number.isFinite(knownPrevY)) {
      const known = Array.isArray(history) ? history : (knownPrevY !== ys[ys.length - 1] ? [knownPrevY] : []);
      const all = ys.concat(known), last = all[all.length - 1];
      // with a future exogenous row, the latest value is swapped for its exog-adjusted version
      const levels = [exogFit && futureExogRow ? all.map((y, i) => i === all.length - 1 ? y - exogFit.predict(futureExogRow) : y) : all];
      for (const lag of stageLags) levels.push(diffByLag(levels[levels.length - 1], lag));
      const wHist = levels[L];
      const minNeededHere = maxArLag + (maLags.length ? maxMaLag : 0) + 1;
      if (wHist.length <= minNeededHere) return last;
      let v = oneStepWForecast(wHist, rebuildEHistory(wHist));
      for (let k = L - 1; k >= 0; k--) v = levels[k][levels[k].length - stageLags[k]] + v;
      return v + exogAt(futureExogRow || lastExogRow);
    }
    const forward = avgStep >= 0; // X may count down (see fitAR1)
    if (forward ? x <= lastX : x >= lastX) {
      if (forward ? x <= xs[0] : x >= xs[0]) return oneStepFittedForChart[0];
      for (let i = 1; i < n; i++) {
        if (forward ? x <= xs[i] : x >= xs[i]) {
          const span = xs[i] - xs[i - 1];
          const frac = span !== 0 ? (x - xs[i - 1]) / span : 0;
          return oneStepFittedForChart[i - 1] + frac * (oneStepFittedForChart[i] - oneStepFittedForChart[i - 1]);
        }
      }
      return oneStepFittedForChart[n - 1];
    }
    const rawSteps = (x - lastX) / avgStep;
    if (!Number.isFinite(rawSteps)) return NaN;
    const stepsLo = Math.max(0, Math.floor(rawSteps));
    const run = Math.min(stepsLo, MAX_RECURSION_STEPS);
    const baseForecasts = baseForecastsUpTo(run + 1);
    const exogNow = exogAt(futureExogRow || lastExogRow);
    const frac = rawSteps - stepsLo;
    if (stepsLo > run) {
      // Past the cap the transient has died out: the forecast is a repeating seasonal pattern riding on a
      // trend that is either straight (one level of differencing) or steadily curving (two). A straight
      // line from one step would be wrong either way, so continue the pattern exactly: take the forecast
      // from the same point in the cycle within the last season(s) before the cap, then add the per-season
      // change plus its steady speed-up (Newton forward differences, which are exact for a quadratic trend).
      const period = Math.max(1, Math.min(s || 1, Math.floor(run / 2)));
      const at = (m) => {
        const k = Math.ceil((m - run) / period), m0 = m - period * k;      // m0 in (run - period, run]
        const c0 = baseForecasts[m0 - 1], c1 = baseForecasts[m0 - 1 - period], c2 = baseForecasts[m0 - 1 - 2 * period];
        const d1 = c0 - c1, d2 = d1 - (c1 - c2);
        return c0 + k * d1 + (k * (k + 1) / 2) * d2 + exogNow;
      };
      const yLoFar = at(stepsLo), yHiFar = at(stepsLo + 1);
      return clampForecast(yLoFar + frac * (yHiFar - yLoFar));
    }
    const yLo = run === 0 ? ys[n - 1] : baseForecasts[run - 1] + exogNow;
    const yHi = baseForecasts[run] + exogNow;
    return clampForecast(yLo + frac * (yHi - yLo));
  };

  return { type: `SARIMA(${p},${d},${q})(${P},${D},${Q})[${s}]`, p, d, q, P, D, Q, s, phis, thetas, c, beta: exogFit ? exogFit.coeffs : null, r2, predict };
}

function formatSARIMAEquation(fit) {
  const regLagCount = fit.p, seasLagCount = fit.P;
  const arTerms = fit.phis.map((phi, i) => {
    const lag = i < regLagCount ? i + 1 : (i - regLagCount + 1) * fit.s;
    return `${phi >= 0 ? '+' : '-'} ${fmtCoef(Math.abs(phi))}*w_(t-${lag})`;
  }).join(' ');
  const regMaCount = fit.q;
  const maTerms = fit.thetas.map((th, i) => {
    const lag = i < regMaCount ? i + 1 : (i - regMaCount + 1) * fit.s;
    return `${th >= 0 ? '+' : '-'} ${fmtCoef(Math.abs(th))}*e_(t-${lag})`;
  }).join(' ');
  const exogNote = fit.beta ? `, plus exogenous terms ${fit.beta.map((b, i) => `${b >= 0 ? '+' : '-'} ${fmtCoef(Math.abs(b))}*x${i + 1}`).join(' ')}` : '';
  return `w_t = ${fmtCoef(fit.c)} ${arTerms} ${maTerms}  (w = y seasonally differenced ${fit.D} time(s) at lag ${fit.s}, then differenced ${fit.d} more time(s)${exogNote})`;
}

// Auto-selects the seasonal period and a small (p,d,q)(P,D,Q) grid via the
// same internal FIT/CHECK split + walk-forward scoring discipline as
// fitARIMAAuto -- so this can act as a single CANDIDATES pool entry.
// Period detection: the strongest autocorrelation peak (lag 2..n/2) in the
// LINEARLY DETRENDED series -- a raw trend would otherwise dominate every
// lag's correlation and mask any real cycle. Returns null (no seasonal
// component tried) if nothing clears SEASON_MIN_R, rather than forcing a
// guess onto data with no real cycle.
const SEASON_MIN_R = 0.3;
function detectSeasonalPeriod(xs, ys, maxLag = Math.floor(ys.length / 2)) {
  const n = ys.length;
  if (n < 8) return null;
  let detrended;
  try { const lin = fitPolynomial(xs, ys, 1); detrended = ys.map((y, i) => y - lin.predict(xs[i])); }
  catch (e) { detrended = ys.slice(); }
  const mean = detrended.reduce((s, v) => s + v, 0) / n;
  const centered = detrended.map(v => v - mean);
  const var0 = centered.reduce((s, v) => s + v * v, 0);
  if (var0 <= 0) return null;
  let bestLag = null, bestR = SEASON_MIN_R;
  const cap = Math.min(maxLag, Math.floor(n / 2));
  for (let lag = 2; lag <= cap; lag++) {
    let cov = 0;
    for (let t = lag; t < n; t++) cov += centered[t] * centered[t - lag];
    const r = cov / var0;
    if (r > bestR) { bestR = r; bestLag = lag; }
  }
  return bestLag;
}
function fitSARIMAAuto(xs, ys, { exog = null } = {}) {
  const n = xs.length;
  if (n < 16) throw new Error('Need at least 16 data points for SARIMAX auto-selection.');
  const period = detectSeasonalPeriod(xs, ys);
  const fitLen = Math.max(10, Math.floor(n * 0.7));
  const fitXs = xs.slice(0, fitLen), fitYs = ys.slice(0, fitLen);
  const checkXs = xs.slice(fitLen), checkYs = ys.slice(fitLen);
  const fitExog = exog ? exog.map(col => col.slice(0, fitLen)) : null;

  const configs = [{ p: 1, d: 1, q: 0, P: 0, D: 0, Q: 0, s: 1 }, { p: 0, d: 1, q: 1, P: 0, D: 0, Q: 0, s: 1 }];
  if (period && period * 2 + 6 <= fitLen) {
    configs.push(
      { p: 1, d: 1, q: 0, P: 1, D: 0, Q: 0, s: period },
      { p: 1, d: 0, q: 0, P: 0, D: 1, Q: 0, s: period },
      { p: 1, d: 1, q: 0, P: 0, D: 1, Q: 0, s: period },
      { p: 0, d: 1, q: 1, P: 0, D: 1, Q: 1, s: period },
    );
  }

  let chosenCfg = null;
  if (checkXs.length >= 3) {
    let bestCheckR2 = -Infinity;
    for (const cfg of configs) {
      let fit; try { fit = fitSARIMA(fitXs, fitYs, { ...cfg, exog: fitExog }); } catch (e) { continue; }
      const r2 = computeR2Sequential(fitYs[fitYs.length - 1], checkXs, checkYs, fit.predict);
      if (r2 > bestCheckR2) { bestCheckR2 = r2; chosenCfg = cfg; }
    }
  }
  if (!chosenCfg) chosenCfg = { p: 1, d: 1, q: 0, P: 0, D: 0, Q: 0, s: 1 };
  return fitSARIMA(xs, ys, { ...chosenCfg, exog });
}

// ---------------------------------------------------------------------------
// Prophet-style decomposition: y = TREND (piecewise-linear, with a handful
// of automatically-placed changepoints where the slope is allowed to bend)
// + SEASONALITY (an additive Fourier series at an auto-detected period).
// This is the same two-part decomposition idea Facebook/Meta's Prophet
// uses, written from scratch in plain JS -- NOT a port of Prophet's actual
// code (which is Python/R, fit by a full Bayesian MAP optimizer via Stan).
// The real differences from actual Prophet: changepoints are shrunk toward
// zero slope-change with the same OLS-shrinkage trick as this file's AR
// models (Prophet uses a proper Laplace prior fit by Stan), and there's no
// holiday-effects term. Confirmed with the user before building this that a
// from-scratch JS equivalent (rather than running real Python Prophet as a
// separate process) is what's wanted here.
//
// Trend basis: intercept + slope*x + a "hinge" term max(0, x - cp_j) for
// each changepoint cp_j -- a continuous piecewise-linear curve whose slope
// can change at each cp_j, fit in one shot by ordinary least squares
// (hinges are just extra columns, no different from any other regressor).
// Changepoints are placed evenly over the first 80% of the X range (same
// `changepoint_range` default Prophet itself uses -- bending the trend
// right at the last few points is usually overfitting noise, not a real
// change in direction).
function fitProphetStyle(xs, ys, { nChangepoints = 5, period = null, fourierOrder = 3, shrinkage = 2 } = {}) {
  const n = xs.length;
  if (n < nChangepoints + 4) throw new Error(`Need more data for a Prophet-style fit with ${nChangepoints} changepoints.`);
  // Nyquist cap: with evenly-spaced integer rows, a harmonic k >= period/2
  // doesn't add real information — sin(2*pi*k*x/period) is identically 0
  // for every integer x whenever period divides 2k, and at exactly that
  // boundary cos(2*pi*k*x/period) duplicates a LOWER harmonic's cos column
  // exactly (e.g. period=2: cos(3*pi*x) === cos(pi*x) for every integer
  // x) — a collinearity the variance filter below can't catch on its own,
  // since a duplicate column isn't zero-variance, just redundant.
  if (period) fourierOrder = Math.max(1, Math.min(fourierOrder, Math.floor(period / 2)));
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  const range = xMax - xMin || 1;
  const changepoints = Array.from({ length: nChangepoints }, (_, i) => xMin + range * 0.8 * ((i + 1) / (nChangepoints + 1)));

  const basisRow = x => {
    const row = [x, ...changepoints.map(cp => Math.max(0, x - cp))];
    if (period) for (let k = 1; k <= fourierOrder; k++) { row.push(Math.sin(2 * Math.PI * k * x / period)); row.push(Math.cos(2 * Math.PI * k * x / period)); }
    return row;
  };
  const Xfull = xs.map(basisRow);
  // With evenly-spaced integer rows, some Fourier harmonic at a small
  // period can be IDENTICALLY zero for every row (e.g. sin(2*pi*k*x/period)
  // when period divides 2k exactly) -- a degenerate, all-constant column
  // that would otherwise hand fitMultiLinear a singular matrix and crash
  // the solver. Drop any column with ~0 variance before fitting, then
  // reinsert a 0 coefficient for it afterward so every other index below
  // (cpDeltas, seasonalCoeffs) still lines up the same way regardless of
  // which columns got dropped.
  const nCols = Xfull[0].length;
  const keepCol = new Array(nCols).fill(true);
  for (let c = 0; c < nCols; c++) {
    const vals = Xfull.map(row => row[c]);
    const colMean = meanOfArr(vals);
    const variance = vals.reduce((s, v) => s + (v - colMean) ** 2, 0) / vals.length;
    if (variance < 1e-12) keepCol[c] = false;
  }
  const keptIdx = []; for (let c = 0; c < nCols; c++) if (keepCol[c]) keptIdx.push(c);
  const X = Xfull.map(row => keptIdx.map(c => row[c]));
  const fitKept = fitMultiLinear(X, ys);
  const fullCoeffs = new Array(nCols).fill(0);
  keptIdx.forEach((c, i) => { fullCoeffs[c] = fitKept.coeffs[i]; });
  const fit = { intercept: fitKept.intercept, coeffs: fullCoeffs };

  // Shrink the hinge (changepoint-slope-change) coefficients toward 0, the
  // same "pairs/(pairs+shrinkage)" prior this file's AR models use for the
  // same reason: a handful of changepoints fit by plain OLS on a short
  // series will happily bend the trend to chase noise unless nudged back
  // toward "no change here" by default. The overall slope and seasonal
  // terms are NOT shrunk -- only the changepoint deltas are a "maybe
  // nothing happened here" parameter in the way Prophet's own prior treats
  // them.
  const shrink = n / (n + shrinkage);
  const slope = fit.coeffs[0];
  const cpDeltas = fit.coeffs.slice(1, 1 + nChangepoints).map(v => v * shrink);
  const seasonalCoeffs = fit.coeffs.slice(1 + nChangepoints);
  const intercept = fit.intercept;

  const predict = x => {
    let v = intercept + slope * x;
    changepoints.forEach((cp, i) => { v += cpDeltas[i] * Math.max(0, x - cp); });
    if (period) for (let k = 1; k <= fourierOrder; k++) {
      v += seasonalCoeffs[2 * (k - 1)] * Math.sin(2 * Math.PI * k * x / period);
      v += seasonalCoeffs[2 * (k - 1) + 1] * Math.cos(2 * Math.PI * k * x / period);
    }
    return v;
  };
  let ssRes = 0, ssTot = 0;
  const yMean = meanOfArr(ys);
  for (let i = 0; i < n; i++) { ssRes += (ys[i] - predict(xs[i])) ** 2; ssTot += (ys[i] - yMean) ** 2; }
  const r2 = ssTot === 0 ? 1 : 1 - ssRes / ssTot;

  return { type: 'Prophet-style', changepoints, slope, cpDeltas, intercept, period, fourierOrder, seasonalCoeffs, r2, predict };
}
function meanOfArr(a) { return a.reduce((s, v) => s + v, 0) / a.length; }

function formatProphetEquation(fit) {
  const cpTerms = fit.changepoints.map((cp, i) => `${fit.cpDeltas[i] >= 0 ? '+' : '-'} ${Math.abs(fit.cpDeltas[i]).toFixed(4)}*max(0, x-${cp.toFixed(2)})`).join(' ');
  const seasonTerms = fit.period ? ' + seasonal terms at period ' + fit.period.toFixed(2) : ' (no seasonal component detected)';
  return `${fmtCoef(fit.intercept)} + ${fmtCoef(fit.slope)}*x ${cpTerms}${seasonTerms}`;
}

// Auto-picks the number of changepoints and the seasonal period/order via
// the same internal FIT/CHECK split as fitARIMAAuto -- except, unlike the
// AR-family models, a Prophet-style prediction is a direct function of x
// (no recursive one-step-ahead state), so plain static R² on the held-out
// CHECK rows is the right score here, not computeR2Sequential's
// walk-forward re-anchoring.
const PROPHET_CHANGEPOINT_GRID = [0, 2, 4, 6, 10];
function fitProphetStyleAuto(xs, ys) {
  const n = xs.length;
  if (n < 10) throw new Error('Need at least 10 data points for a Prophet-style auto fit.');
  const period = detectSeasonalPeriod(xs, ys);
  const fitLen = Math.max(8, Math.floor(n * 0.7));
  const fitXs = xs.slice(0, fitLen), fitYs = ys.slice(0, fitLen);
  const checkXs = xs.slice(fitLen), checkYs = ys.slice(fitLen);

  let chosenCp = null, bestCheckR2 = -Infinity;
  const cpGrid = PROPHET_CHANGEPOINT_GRID.filter(cp => cp + 4 <= fitLen);
  if (checkXs.length >= 3) {
    for (const nChangepoints of cpGrid) {
      let fit; try { fit = fitProphetStyle(fitXs, fitYs, { nChangepoints, period }); } catch (e) { continue; }
      let ssRes = 0, ssTot = 0; const checkMean = meanOfArr(checkYs);
      for (let i = 0; i < checkXs.length; i++) { ssRes += (checkYs[i] - fit.predict(checkXs[i])) ** 2; ssTot += (checkYs[i] - checkMean) ** 2; }
      const r2 = ssTot === 0 ? 1 : 1 - ssRes / ssTot;
      if (r2 > bestCheckR2) { bestCheckR2 = r2; chosenCp = nChangepoints; }
    }
  }
  if (chosenCp === null) chosenCp = Math.min(4, Math.max(0, Math.floor(n / 10)));
  return fitProphetStyle(xs, ys, { nChangepoints: chosenCp, period });
}

// Confidence intervals for a fitted model's parameters, via bootstrap
// resampling — works the same way for every fit function in this file,
// whether it has a closed-form solution (polynomial, linear), is fit
// iteratively (S-curve, sinusoidal), or is a resistant/robust method
// (RANSAC, Theil-Sen, Huber...). Rather than hand-deriving a separate
// standard-error formula per model type, refit the SAME model on many
// resamples of the data (same size n, drawn with replacement, seeded so
// results are reproducible) and see how much each parameter moves across
// resamples. The middle 95% of that spread (2.5th to 97.5th percentile) is
// the reported interval — the standard "percentile bootstrap" CI.
//
// fitFn must take (xs, ys) and return a fit object (extra fixed options —
// e.g. a fixed polynomial degree — should already be closed over by the
// caller, e.g. `(rxs, rys) => fitPolynomial(rxs, rys, degree)`).
function percentileCI(vals) {
  const sorted = [...vals].sort((a, b) => a - b);
  const loIdx = Math.max(0, Math.floor(0.025 * (sorted.length - 1)));
  const hiIdx = Math.min(sorted.length - 1, Math.ceil(0.975 * (sorted.length - 1)));
  return { lower: sorted[loIdx], upper: sorted[hiIdx] };
}

// Only ever called once per run, for the single model actually being
// reported to the user (never for every candidate a selection step
// considered) — but that one call still means refitting the SAME model
// `iterations` times, so it's worth keeping modest. 150 is plenty for a
// stable 2.5th/97.5th percentile; callers fitting an expensive iterative
// model (S-curve, RANSAC, Theil-Sen) should also pass a lighter
// fitFn or fewer resamples — see the /regression page's ciBlockSteps()
// call sites for examples. The final displayed fit is never affected by
// this — only the resamples used to build the CI are cheaper.
// A direct coverage sweep (bootstrap_ci_null_calibration_test.js) found
// this under-covering on CLEAN null data with no outliers at all -- ~90-94%
// vs. the 95% target (worse at small n), the same small-sample
// percentile-bootstrap bias documented on wildBootstrapParameterCI above.
// Unlike wild bootstrap, this resamples (x,y) PAIRS rather than reusing a
// fixed residual vector with sign-flips, so the leverage-bias piece of that
// fix doesn't mechanistically apply here (case resampling already lets each
// point's own x *and* y vary together, rather than holding x fixed and
// understating a high-leverage point's error) -- tested leaving it out and
// confirmed it isn't needed: t-scaling alone closes the gap. Centering on
// the ORIGINAL (real-data) fit's own estimate and scaling by
// Student-t-critical * resample-sd (same df = n - p convention as the exact
// OLS CI and the wild-bootstrap fix) instead of reading the resample
// distribution's raw 2.5th/97.5th percentiles brought coverage to ~93-98%
// across every sample size/noise-shape scenario tested (previously 90-96%,
// worst at small n), with a modest width cost that shrinks as n grows.
// Re-ran the original contamination sweep (0/5/10/20% outliers) after this
// change: coverage stays flat at ~90-93% same as before, no regression --
// this fix targets baseline calibration, not outlier robustness, and
// doesn't materially change behavior under contamination either way.
function* bootstrapParameterCISteps(fitFn, xs, ys, { iterations = 150, seed = RNG_SEED } = {}) {
  const n = xs.length;
  // Too few points and the resampled fits are just noise reshuffled — the
  // "interval" would be meaningless rather than merely wide.
  if (n < 5) return null;

  const SKIP_KEYS = new Set(['type', 'r2', 'logLoss', 'inlierCount', 'trimmedCount', 'totalCount', 'coeffs', 'predict', 'degree']);
  // The real (unresampled) fit's own estimate is the t-scaled CI's center —
  // see tScaledOrPercentileCI's comment for why that's preferred over the
  // resample mean. If the real data itself can't be fit (shouldn't happen
  // in practice — it's the data the caller already has a result for — but
  // guarded rather than assumed), fall back to the old percentile-only
  // behavior below instead of failing outright.
  let originalFit = null;
  try { originalFit = fitFn(xs, ys); } catch (e) { /* fall back to percentile below */ }
  let tCrit = null;
  if (originalFit) {
    const scalarParamCount = Object.keys(originalFit).filter(k => !SKIP_KEYS.has(k) && typeof originalFit[k] === 'number' && isFinite(originalFit[k])).length;
    const p = Array.isArray(originalFit.coeffs) ? originalFit.coeffs.length : scalarParamCount;
    const df = n - p;
    tCrit = (p > 0 && df >= 1) ? studentTInverseCDF(0.975, df) : null;
  }

  const random = createSeededRandom(seed);
  const scalarSamples = {};
  const coeffSamples = [];
  let successes = 0;

  // Outlier-robustness layer, separate from the null-calibration fix above:
  // a resample that happens to include a real outlier row (resampling with
  // replacement means a bad point can land in a resample 0, 1, or several
  // times) would otherwise drag that resample's fit around just as much as
  // it would drag a plain one-shot fit — widening/skewing the CI from
  // contamination the SAME way a plain OLS fit gets dragged by an outlier.
  // Fit once on the resample, compute residuals, use robustSigma (the
  // median/MAD-based "typical spread" a few bad points can't inflate) to
  // find and drop points more than k=3 robust-sigmas from the median
  // residual, then refit on survivors if anything was actually dropped.
  // k=3 matches this project's other two MAD-based outlier fixes (the
  // rejected-then-redone knnPredictionInterval filter below, and the
  // Boxplot test's Grubbs/Yuen layer) — chosen fresh for bootstrap CIs
  // specifically (not reused across contexts, which a past comment on this
  // same idea flagged as a mistake), but landing on the same value.
  // Validated via bootstrap_ci_outlier_robustness_test.js re-run against
  // this exact function (now with the t-scaled center/width from the
  // null-calibration fix already in place): clean/0%-contamination coverage
  // is unchanged (the trim essentially never fires when nothing's wrong),
  // and under injected contamination (5/10/20%) resample-to-resample spread
  // stays far tighter than without this filter, instead of growing with the
  // contamination rate the way an unfiltered resample's fit would.
  const MAD_TRIM_K = 3;
  function madTrimResampleFit(rxs, rys) {
    const fit0 = fitFn(rxs, rys);
    if (typeof fit0.predict !== 'function') return fit0;
    const residuals = rys.map((y, j) => y - fit0.predict(rxs[j]));
    const m = median(residuals);
    const sigma = robustSigma(residuals);
    if (!(sigma > 0)) return fit0;
    const keepXs = [], keepYs = [];
    for (let j = 0; j < rxs.length; j++) {
      if (Math.abs(residuals[j] - m) <= MAD_TRIM_K * sigma) { keepXs.push(rxs[j]); keepYs.push(rys[j]); }
    }
    if (keepXs.length === rxs.length || keepXs.length < 3) return fit0;
    try { return fitFn(keepXs, keepYs); } catch (e) { return fit0; }
  }

  for (let i = 0; i < iterations; i++) {
    yield i / iterations; // lets the page time-slice the bootstrap (see runSteps)
    const rxs = new Array(n), rys = new Array(n);
    for (let j = 0; j < n; j++) {
      const idx = Math.floor(random() * n);
      rxs[j] = xs[idx]; rys[j] = ys[idx];
    }
    let fit;
    // A resample can easily be degenerate for a given model (e.g. every
    // resampled X identical, or every resampled Y on one side of a
    // threshold a robust method needs both sides of) even when the real
    // data fits fine — skip it rather than letting one bad resample crash
    // the whole CI.
    try { fit = madTrimResampleFit(rxs, rys); } catch (e) { continue; }
    successes++;
    for (const key of Object.keys(fit)) {
      if (SKIP_KEYS.has(key)) continue;
      const val = fit[key];
      if (typeof val === 'number' && isFinite(val)) {
        (scalarSamples[key] = scalarSamples[key] || []).push(val);
      }
    }
    if (Array.isArray(fit.coeffs)) {
      fit.coeffs.forEach((c, idx) => {
        if (typeof c === 'number' && isFinite(c)) (coeffSamples[idx] = coeffSamples[idx] || []).push(c);
      });
    }
  }

  // Need enough surviving resamples for a 2.5th/97.5th percentile (or a
  // resample SD, for the t-scaled path) to mean anything — if most
  // resamples failed, the model type is a poor fit for this data's shape
  // and no CI should be reported at all.
  const minNeeded = Math.max(20, iterations * 0.3);
  if (successes < minNeeded) return null;

  const params = {};
  for (const key of Object.keys(scalarSamples)) {
    if (scalarSamples[key].length < minNeeded) continue;
    const center = originalFit && typeof originalFit[key] === 'number' ? originalFit[key] : NaN;
    params[key] = tScaledOrPercentileCI(scalarSamples[key], center, tCrit);
  }
  const coeffs = coeffSamples.length
    ? coeffSamples.map((vals, idx) => {
        if (!vals || vals.length < minNeeded) return null;
        const center = originalFit && Array.isArray(originalFit.coeffs) ? originalFit.coeffs[idx] : NaN;
        return tScaledOrPercentileCI(vals, center, tCrit);
      })
    : null;

  return { params, coeffs, resamples: successes, requested: iterations };
}

// Moving-block bootstrap: like bootstrapParameterCI, but instead of
// resampling single (x,y) points with replacement (which destroys any
// serial structure — fine for IID data, wrong when residuals are
// autocorrelated), it resamples contiguous BLOCKS of `blockLength`
// consecutive points with replacement and concatenates them (wrapping
// around the end of the data, "circular" block bootstrap) until it has n
// points again. Blocks preserve whatever lag-1 (and shorter) dependence
// exists inside each block, so the resample-to-resample spread reflects the
// real uncertainty of autocorrelated data instead of understating it the
// way a plain IID bootstrap would. blockLength defaults to round(n/3) —
// found by a direct block-length SWEEP (ci_gate_coverage_test.js), not a
// textbook rule of thumb. Two textbook defaults were tried and rejected on
// this project's own data first: n^(1/3) (e.g. length 4 on a 60-row
// dataset) and log(n) both badly under-cover — this corpus's real flagged
// datasets run as high as phi=0.98 lag-1 autocorrelation, far more persistence than either formula's short
// blocks can capture. sqrt(n) was adopted as an interim fix, but the swept
// comparison found n/3 beats it in EVERY tested scenario (autocorrelation
// at phi=0.3/0.5/0.7/0.9 AND heteroscedasticity, at n=30/60/120) — e.g. at
// phi=0.9, n=120: sqrt(n)'s ~71-75% coverage vs. n/3's ~86-91%. n/4 is a
// close second everywhere; n/2 and anything shorter than n/4 is worse than
// n/3 on both sides. Still falls short of the 95% target at the most
// severe end (phi=0.9), but meaningfully closer than any prior default —
// see that test file for the full swept numbers. chooseParameterCI below
// now supplements this with an AR(1) analytic floor (ar1InflateExactCI) AND
// an empirical coverage calibration table (ar1CoverageCorrectionFactor) on
// top of that. Held-out validation (n/phi values off both calibration
// grids): at phi=0.9 coverage goes from the raw block bootstrap's ~65-90%
// (worse at small n) up to ~76-94% with both corrections applied -- still
// short of 95% at small n, but meaningfully closer at every size tested;
// see ar1_analytic_floor_test.js and ar1CoverageCorrectionFactor's comment.
function* movingBlockBootstrapParameterCISteps(fitFn, xs, ys, { iterations = 150, seed = RNG_SEED, blockLength = null } = {}) {
  const n = xs.length;
  if (n < 5) return null;
  const L = Math.max(2, Math.min(n, blockLength || Math.round(n / 3)));
  const numBlocks = Math.ceil(n / L);

  const random = createSeededRandom(seed);
  const scalarSamples = {};
  const coeffSamples = [];
  const SKIP_KEYS = new Set(['type', 'r2', 'logLoss', 'inlierCount', 'trimmedCount', 'totalCount', 'coeffs', 'predict', 'degree']);
  let successes = 0;

  for (let i = 0; i < iterations; i++) {
    yield i / iterations; // lets the page time-slice the bootstrap (see runSteps)
    const rxs = [], rys = [];
    for (let b = 0; b < numBlocks; b++) {
      const start = Math.floor(random() * n); // circular: wraps past the end
      for (let k = 0; k < L && rxs.length < n; k++) {
        const idx = (start + k) % n;
        rxs.push(xs[idx]); rys.push(ys[idx]);
      }
    }
    // genericWeightedRefit (see its own comment) reweights this resample's
    // fit against its own residuals so one skewed-outlier-contaminated
    // block can't pull this resample's intercept as far off as a single
    // unweighted fit would — see that function's comment for the
    // before/after validation numbers.
    const fit = genericWeightedRefit(fitFn, rxs, rys);
    if (!fit) continue;
    successes++;
    for (const key of Object.keys(fit)) {
      if (SKIP_KEYS.has(key)) continue;
      const val = fit[key];
      if (typeof val === 'number' && isFinite(val)) {
        (scalarSamples[key] = scalarSamples[key] || []).push(val);
      }
    }
    if (Array.isArray(fit.coeffs)) {
      fit.coeffs.forEach((c, idx) => {
        if (typeof c === 'number' && isFinite(c)) (coeffSamples[idx] = coeffSamples[idx] || []).push(c);
      });
    }
  }

  const minNeeded = Math.max(20, iterations * 0.3);
  if (successes < minNeeded) return null;

  const params = {};
  for (const key of Object.keys(scalarSamples)) {
    if (scalarSamples[key].length < minNeeded) continue;
    params[key] = percentileCI(scalarSamples[key]);
  }
  const coeffs = coeffSamples.length
    ? coeffSamples.map(vals => (vals && vals.length >= minNeeded) ? percentileCI(vals) : null)
    : null;

  return { params, coeffs, resamples: successes, requested: iterations, method: 'block-bootstrap', blockLength: L };
}

// Hat-matrix diagonal (leverage) for a plain polynomial design [1, x, x^2,
// ..., x^degree] — only ever used by wildBootstrapParameterCI's leverage
// correction below, and only when the fit being bootstrapped actually has
// that design (see hasLinearDesign there). Reuses solveLinearSystem via
// invertMatrix exactly like olsParameterCI does, rather than a separate
// matrix routine.
function polynomialHatDiagonal(xs, degree) {
  const n = xs.length, terms = degree + 1;
  const X = xs.map(x => {
    const row = [1];
    for (let p = 1; p <= degree; p++) row.push(row[p - 1] * x);
    return row;
  });
  const A = Array.from({ length: terms }, () => new Array(terms).fill(0));
  for (let i = 0; i < n; i++) {
    for (let r = 0; r < terms; r++) for (let c = 0; c < terms; c++) A[r][c] += X[i][r] * X[i][c];
  }
  const Ainv = invertMatrix(A);
  return X.map(row => {
    let h = 0;
    for (let i = 0; i < terms; i++) for (let j = 0; j < terms; j++) h += row[i] * Ainv[i][j] * row[j];
    return h;
  });
}

// Builds a CI centered on the ORIGINAL fit's own estimate (not the resample
// mean, which can drift from it under heteroscedasticity/small samples) and
// scaled by Student-t-critical * resample standard deviation, instead of
// reading the resample distribution's own 2.5th/97.5th percentiles
// (percentileCI) directly. Falls back to the plain percentile method
// whenever there isn't a usable degrees-of-freedom count (tCrit null) —
// see wildBootstrapParameterCI's comment for why this matters there.
function tScaledOrPercentileCI(vals, center, tCrit) {
  if (tCrit === null || !isFinite(center)) return percentileCI(vals);
  const mean = vals.reduce((s, v) => s + v, 0) / vals.length;
  const sd = Math.sqrt(vals.reduce((s, v) => s + (v - mean) ** 2, 0) / Math.max(1, vals.length - 1));
  return { lower: center - tCrit * sd, upper: center + tCrit * sd };
}

// Wild bootstrap: for heteroscedastic (not autocorrelated) residuals. A
// plain IID bootstrap resamples (x,y) PAIRS, which is valid but throws away
// the fitted shape and relies on enough points near every x to get the
// local spread right — noisy when the data isn't dense everywhere. The wild
// bootstrap instead keeps the original xs fixed and the original FIT fixed,
// and only resamples the ERROR: each resampled y*_i = predict(x_i) +
// residual_i * w_i, where w_i is an independent Rademacher weight (+1 or -1
// with equal probability, seeded). Multiplying by +-1 keeps residual_i's
// own magnitude at that specific x_i (so a point with a big residual stays
// big, a point with a small residual stays small) — exactly the structure
// that matters under heteroscedasticity, where the error SIZE itself
// depends on x. This is the standard residual-based wild bootstrap
// (Rademacher weights, aka the Mammen two-point alternative's simpler
// cousin) used for inference under an unknown form of heteroscedasticity.
//
// Two corrections below were added after a direct coverage sweep
// (wild_bootstrap_leverage_t_test.js) found this function under-covering
// even on CLEAN heteroscedastic data with no outliers at all — ~83-94% vs.
// the 95% target, worse at small n. That's a baseline CALIBRATION problem,
// not an outlier-sensitivity one — a separate attempt to fix outlier
// sensitivity here by winsorizing/capping residuals was tried and REJECTED
// (it only narrows an already-too-narrow interval further, making coverage
// *worse*, not better — see that investigation's own notes).
//
// 1. Leverage adjustment: a fitted model's residual at point i is
//    systematically smaller than that point's TRUE error, by a factor of
//    sqrt(1-h_i), where h_i is the point's leverage (hat-matrix diagonal) —
//    the fit was partly pulled toward that very point, so its own residual
//    understates how much it could plausibly have varied. Reusing raw
//    residuals for sign-flip resampling therefore understates the true
//    error spread. Scaling residual_i by 1/sqrt(1-h_i) before sign-flipping
//    (the standard "modified" wild bootstrap correction) fixes this. Only
//    computable when the fit actually has a plain polynomial design (a
//    numeric `degree` field alongside `coeffs`, i.e. runRegression /
//    fitPolynomial) — other fit types (exponential, logistic, AR/ARIMA,
//    etc.) skip this step and get correction #2 alone, the same
//    partial-applicability pattern as the AR(1) analytic floor above (exact
//    CI only for linear/polynomial fits, bootstrap alone otherwise).
// 2. t-scaled interval instead of raw percentile: a plain percentile
//    bootstrap CI is known to run too narrow at small sample sizes (the
//    resample distribution's own tails underestimate the true sampling
//    distribution's). Centering on the ORIGINAL fit's estimate and scaling
//    by Student-t-critical * resample-sd (same df = n - p convention the
//    exact OLS CI uses) instead of reading off percentiles closes most of
//    the remaining gap, and applies regardless of fit type (df only needs a
//    parameter count, not a design matrix).
//
// Combined validated result (wild_bootstrap_leverage_t_test.js, 400-2000
// trials/condition, heteroscedastic synthetic linear data): coverage at
// n=15 goes from ~83-88% (uncorrected) to ~91-97% across 0/5/10/20%
// contamination; at n=60 both are already close to nominal (~93-96%
// either way). Width cost is modest and shrinks with n (~25% more at n=15,
// ~5% more at n=60) — and critically, coverage under contamination is as
// good as or better than the uncorrected version at every rate tested, so
// this doesn't reintroduce the outlier-sensitivity problem the rejected
// capping attempt was trying (and failing) to fix.
function* wildBootstrapParameterCISteps(fitFn, xs, ys, predict, { iterations = 150, seed = RNG_SEED } = {}) {
  const n = xs.length;
  if (n < 5) return null;
  const residuals = xs.map((x, i) => ys[i] - predict(x));

  const originalFit = fitFn(xs, ys);
  const SKIP_KEYS = new Set(['type', 'r2', 'logLoss', 'inlierCount', 'trimmedCount', 'totalCount', 'coeffs', 'predict', 'degree']);
  const scalarParamCount = Object.keys(originalFit).filter(k => SKIP_KEYS.has(k) ? false : (typeof originalFit[k] === 'number' && isFinite(originalFit[k]))).length;
  const p = Array.isArray(originalFit.coeffs) ? originalFit.coeffs.length : scalarParamCount;
  const df = n - p;
  const tCrit = (p > 0 && df >= 1) ? studentTInverseCDF(0.975, df) : null;

  const hasLinearDesign = Array.isArray(originalFit.coeffs) && typeof originalFit.degree === 'number';
  const scaledResiduals = hasLinearDesign
    ? (() => {
        const h = polynomialHatDiagonal(xs, originalFit.degree);
        return residuals.map((r, i) => r / Math.sqrt(Math.max(0.01, 1 - h[i])));
      })()
    : residuals;

  const random = createSeededRandom(seed);
  const scalarSamples = {};
  const coeffSamples = [];
  let successes = 0;

  for (let i = 0; i < iterations; i++) {
    yield i / iterations; // lets the page time-slice the bootstrap (see runSteps)
    const rys = new Array(n);
    for (let j = 0; j < n; j++) {
      const w = random() < 0.5 ? -1 : 1;
      rys[j] = predict(xs[j]) + scaledResiduals[j] * w;
    }
    let fit;
    try { fit = fitFn(xs, rys); } catch (e) { continue; }
    successes++;
    for (const key of Object.keys(fit)) {
      if (SKIP_KEYS.has(key)) continue;
      const val = fit[key];
      if (typeof val === 'number' && isFinite(val)) {
        (scalarSamples[key] = scalarSamples[key] || []).push(val);
      }
    }
    if (Array.isArray(fit.coeffs)) {
      fit.coeffs.forEach((c, idx) => {
        if (typeof c === 'number' && isFinite(c)) (coeffSamples[idx] = coeffSamples[idx] || []).push(c);
      });
    }
  }

  const minNeeded = Math.max(20, iterations * 0.3);
  if (successes < minNeeded) return null;

  const params = {};
  for (const key of Object.keys(scalarSamples)) {
    if (scalarSamples[key].length < minNeeded) continue;
    params[key] = tScaledOrPercentileCI(scalarSamples[key], originalFit[key], tCrit);
  }
  const coeffs = coeffSamples.length
    ? coeffSamples.map((vals, idx) => (vals && vals.length >= minNeeded) ? tScaledOrPercentileCI(vals, originalFit.coeffs[idx], tCrit) : null)
    : null;

  return { params, coeffs, resamples: successes, requested: iterations, method: 'wild-bootstrap', df };
}

// The CI-method gate: picks which of the three CI methods above actually
// applies to THIS fit's residuals, instead of always using the same one
// regardless of whether its assumptions hold. Runs Durbin-Watson and
// White's test on the fit's own residuals (the same two diagnostics shown
// to the user elsewhere on the page) and routes accordingly:
//   - positively autocorrelated (one-sided DW p < GATE_P_VALUE = 0.05) -> moving-block bootstrap
//   - heteroscedastic only (White p < GATE_P_VALUE) -> wild bootstrap
//   - neither flagged                  -> whatever exactOrPlainCI gives
//     (the classical exact OLS CI when the fit has one, else the plain IID
//     bootstrap) — unchanged behavior for well-behaved residuals.
// Autocorrelation is checked first and wins ties (a fit can be flagged by
// both): a dependence-structure violation breaks the plain wild bootstrap's
// independence assumption too, while the block bootstrap still tolerates
// some heteroscedasticity inside each block.
// Direct sample estimate of residual lag-1 autocorrelation (phi in an
// AR(1) model e_t = phi*e_{t-1} + eta_t), used by the AR(1) analytic CI
// floor below. Standard ratio estimator sum(e_t*e_{t-1}) / sum(e_t^2) --
// equivalent at large n to the r1 = 1 - DW/2 approximation durbinWatsonTest
// already uses, computed directly here instead of backed out from DW so it
// isn't tied to DW's own large-n approximation error.
function estimateLag1Autocorrelation(residuals) {
  const n = residuals.length;
  if (n < 3) return 0;
  let num = 0, denom = 0;
  for (let t = 1; t < n; t++) num += residuals[t] * residuals[t - 1];
  for (let t = 0; t < n; t++) denom += residuals[t] * residuals[t];
  if (denom === 0) return 0;
  return num / denom;
}

// estimateLag1Autocorrelation above is severely biased TOWARD ZERO when run
// on OLS residuals from a trending fit, far more than the well-known small-n
// bias of a plain AR(1) sample autocorrelation -- fitting a linear trend
// partly absorbs the persistence itself. Direct simulation (true phi vs.
// the AVERAGE phiHat this estimator actually returns on that same fit's
// residuals, 600 trials/cell): at n=20, true phi=0.95 -> phiHat averages
// only ~0.49; at n=40, true phi=0.9 -> phiHat averages only ~0.71. This
// matters a lot here because BOTH downstream corrections below
// (ar1InflateExactCI's inflation factor and ar1CoverageCorrectionFactor's
// table) were calibrated against the TRUE generating phi, but at runtime
// only the biased phiHat is ever available -- feeding the raw estimate in
// silently under-corrects by a wide margin (e.g. at n=40, true phi=0.95 the
// table factor looked up at phiHat=0.71 is ~1.30 vs. the ~2.47 that was
// actually calibrated for phi=0.95). This bias, not block length -- a
// direct sweep of blockLength from 7 to 33 at n=40/phi=0.9 found n/3's
// existing default is already the best of that range, longer blocks only
// made coverage WORSE (70% at L=7 down to 40% at L=33) -- is the dominant
// remaining cause of this gate's known under-coverage at high phi.
// PHI_BIAS_TABLE below records that same average-phiHat-given-true-phi
// relationship on the EXACT (n, phi) grid AR1_COVERAGE_TABLE already uses,
// so debiasPhiEstimate can invert it (observed phiHat -> the true phi that
// would have produced it) and hand a consistent, un-biased estimate to both
// downstream corrections instead of a mismatched one.
const PHI_BIAS_TABLE = {
  n: [20, 40, 80, 160, 320],
  phi: [0, 0.2, 0.4, 0.6, 0.8, 0.95],
  observed: [
    [-0.105, 0.039, 0.197, 0.330, 0.436, 0.490],
    [-0.050, 0.120, 0.306, 0.458, 0.624, 0.713],
    [-0.025, 0.164, 0.341, 0.537, 0.719, 0.835],
    [-0.009, 0.179, 0.374, 0.565, 0.761, 0.897],
    [-0.007, 0.189, 0.387, 0.586, 0.778, 0.926],
  ],
};
// For a given n, interpolates PHI_BIAS_TABLE's rows (log(n), same scale
// ar1CoverageCorrectionFactor uses) to get the expected observed-phiHat
// curve at each grid phi value, then inverts that curve (it's monotonic in
// phi) via piecewise-linear interpolation to map an actually-observed
// phiHat back to the true phi that would typically produce it. Clamps to
// the grid's own observed range at each end rather than extrapolating past
// it -- the same "don't trust the model past where it was calibrated"
// convention ar1CoverageCorrectionFactor follows.
function debiasPhiEstimate(phiHatObserved, n) {
  const { n: nGrid, phi: phiGrid, observed } = PHI_BIAS_TABLE;
  const nClamped = Math.max(nGrid[0], Math.min(nGrid[nGrid.length - 1], n));
  const logN = Math.log(nClamped);
  let i0 = 0;
  while (i0 < nGrid.length - 2 && Math.log(nGrid[i0 + 1]) < logN) i0++;
  const i1 = i0 + 1;
  const logN0 = Math.log(nGrid[i0]), logN1 = Math.log(nGrid[i1]);
  const tN = logN1 > logN0 ? (logN - logN0) / (logN1 - logN0) : 0;
  const curve = phiGrid.map((_, j) => observed[i0][j] + (observed[i1][j] - observed[i0][j]) * tN);

  const sign = phiHatObserved < 0 ? -1 : 1;
  const target = Math.abs(phiHatObserved);
  if (target <= curve[0]) return sign * phiGrid[0];
  if (target >= curve[curve.length - 1]) return sign * phiGrid[phiGrid.length - 1];
  let j0 = 0;
  while (j0 < curve.length - 2 && curve[j0 + 1] < target) j0++;
  const j1 = j0 + 1;
  const c0 = curve[j0], c1 = curve[j1];
  const t = c1 > c0 ? (target - c0) / (c1 - c0) : 0;
  return sign * (phiGrid[j0] + (phiGrid[j1] - phiGrid[j0]) * t);
}

// AR(1) analytic CI floor: the moving-block bootstrap above is the primary
// fix for autocorrelated residuals, but a direct coverage sweep
// (ci_gate_coverage_test.js) found it still under-covers at the severe end
// (phi=0.9: ~86-91% vs. the 95% target -- see the comment above
// movingBlockBootstrapParameterCI). This supplies an independent, classical
// check: under an AR(1) error model the variance of the OLS coefficient
// estimator inflates by roughly (1+phi)/(1-phi) relative to the IID case
// (the same "effective sample size" correction n_eff = n*(1-phi)/(1+phi)
// used for correlated time series elsewhere, e.g. Quenouille 1952), so the
// classical exact-OLS standard error, inflated by the sqrt of that factor,
// gives a second, analytically-motivated estimate of how wide the interval
// should be. Only ever WIDENS -- negative phi would imply deflation, which
// isn't the problem being fixed here, so the inflation factor is floored at
// 1 -- and phi is capped at 0.97 so a near-unit-root residual series can't
// blow the interval up toward +-Infinity. Only applicable when an exact OLS
// CI exists (linear/polynomial fits with a design matrix); nonlinear models
// fall back to the block bootstrap alone, same as before.
function ar1InflateExactCI(exactCI, phi) {
  if (!exactCI || !exactCI.exact || !Array.isArray(exactCI.coeffs)) return null;
  const phiClamped = Math.max(-0.97, Math.min(0.97, phi));
  const inflation = Math.max(1, (1 + phiClamped) / (1 - phiClamped));
  const factor = Math.sqrt(inflation);
  const coeffs = exactCI.coeffs.map(c => {
    if (!c) return c;
    const se = c.se * factor;
    return { estimate: c.estimate, se, lower: c.estimate - exactCI.tCritical * se, upper: c.estimate + exactCI.tCritical * se };
  });
  return { ...exactCI, coeffs, phi: phiClamped, inflation };
}

// Widens `ci` (the moving-block bootstrap result) so no parameter's
// interval is narrower than the matching one in `floorCi` (the AR(1)
// analytic estimate above) -- a union of the two intervals, not an average,
// so the result is never LESS conservative than either method alone. The
// empirical block-bootstrap interval is kept as-is whenever it's already at
// least this wide, since it makes no normality assumption and reflects this
// specific dataset's own resampled spread.
function widenParameterCIWithFloor(ci, floorCi) {
  if (!ci || !floorCi) return ci;
  const widenPair = (a, b) => {
    if (!a) return b || a;
    if (!b) return a;
    return { ...a, lower: Math.min(a.lower, b.lower), upper: Math.max(a.upper, b.upper) };
  };
  const coeffs = Array.isArray(ci.coeffs)
    ? ci.coeffs.map((c, i) => widenPair(c, floorCi.coeffs && floorCi.coeffs[i]))
    : ci.coeffs;
  const params = {};
  for (const key of Object.keys(ci.params || {})) {
    params[key] = widenPair(ci.params[key], floorCi.params && floorCi.params[key]);
  }
  return { ...ci, coeffs, params, ar1Floor: { phi: floorCi.phi, inflation: floorCi.inflation } };
}

// Empirical (phi, n) -> extra correction-factor table for the COMBINED
// (block-bootstrap union AR(1)-analytic) CI above, built the same way this
// project calibrated SW_SIZE_ADJUST for Shapiro-Wilk: simulate AR(1) data
// with a KNOWN true coefficient at a grid of (n, phi), measure how far the
// combined CI's own center actually lands from the truth relative to its
// own half-width, and take the 95th-percentile ratio as the factor that
// would have been needed to hit 95% coverage on that calibration run (see
// ar1_analytic_floor_test.js). Held-out n/phi values NOT on this grid
// (n=30/60/120/240, phi=0.1/0.3/0.5/0.7/0.9 vs. the grid's 20/40/80/160/320
// and 0/0.2/0.4/0.6/0.8/0.95) were checked separately before this table was
// wired in: it closes several more points of the remaining gap at the
// severe end (phi=0.9: +4 to +10 points of coverage across all four
// held-out n) while leaving the already-adequate mild/moderate cases
// essentially untouched. Floored at 1 in ar1CoverageCorrectionFactor below
// -- same "only ever widen" rule as the rest of this gate.
const AR1_COVERAGE_TABLE = {
  n: [20, 40, 80, 160, 320],
  phi: [0, 0.2, 0.4, 0.6, 0.8, 0.95],
  factor: [
    [0.957, 0.889, 1.037, 1.205, 1.671, 2.866],
    [0.891, 0.973, 0.975, 1.014, 1.385, 2.474],
    [0.874, 0.927, 0.959, 0.969, 1.281, 1.998],
    [0.928, 0.925, 0.941, 0.971, 1.052, 1.432],
    [0.892, 0.882, 0.917, 0.889, 0.894, 1.141],
  ],
};
// Bilinear interpolation over log(n) x phi -- log(n) because the table's own
// row-to-row shrinkage (e.g. phi=0.95: 2.87 -> 1.14 from n=20 to n=320) is
// much closer to linear on a log scale than a linear one.
function ar1CoverageCorrectionFactor(phi, n) {
  const { n: nGrid, phi: phiGrid, factor } = AR1_COVERAGE_TABLE;
  const nClamped = Math.max(nGrid[0], Math.min(nGrid[nGrid.length - 1], n));
  const phiClamped = Math.max(phiGrid[0], Math.min(phiGrid[phiGrid.length - 1], Math.abs(phi)));
  const logN = Math.log(nClamped);
  let i0 = 0;
  while (i0 < nGrid.length - 2 && Math.log(nGrid[i0 + 1]) < logN) i0++;
  const i1 = i0 + 1;
  const logN0 = Math.log(nGrid[i0]), logN1 = Math.log(nGrid[i1]);
  const tN = logN1 > logN0 ? (logN - logN0) / (logN1 - logN0) : 0;
  let j0 = 0;
  while (j0 < phiGrid.length - 2 && phiGrid[j0 + 1] < phiClamped) j0++;
  const j1 = j0 + 1;
  const phi0 = phiGrid[j0], phi1 = phiGrid[j1];
  const tPhi = phi1 > phi0 ? (phiClamped - phi0) / (phi1 - phi0) : 0;
  const f00 = factor[i0][j0], f01 = factor[i0][j1], f10 = factor[i1][j0], f11 = factor[i1][j1];
  const f0 = f00 + (f01 - f00) * tPhi;
  const f1 = f10 + (f11 - f10) * tPhi;
  return Math.max(1, f0 + (f1 - f0) * tN);
}

// Widens every coeff/param in `ci` around ITS OWN center (not the original
// point estimate) by `factor` -- matches exactly how ar1CoverageCorrectionFactor
// was calibrated, against the combined CI's own midpoint and half-width.
function inflateParameterCIAroundCenter(ci, factor) {
  if (!ci || factor <= 1) return ci;
  const scale = (c) => {
    if (!c) return c;
    const center = (c.lower + c.upper) / 2;
    const halfWidth = (c.upper - c.lower) / 2 * factor;
    return { ...c, lower: center - halfWidth, upper: center + halfWidth };
  };
  const coeffs = Array.isArray(ci.coeffs) ? ci.coeffs.map(scale) : ci.coeffs;
  const params = {};
  for (const key of Object.keys(ci.params || {})) params[key] = scale(ci.params[key]);
  return { ...ci, coeffs, params };
}

// ---- Sieve-bootstrap slope CI for a straight line with strongly autocorrelated residuals ----------------
// When the Durbin-Watson gate fires and the (debiased) persistence estimate is at least SIEVE_HYBRID_PHI_CUT,
// the slope interval comes from an AR(1) sieve bootstrap (fit AR(1) to the OLS residuals, resample the centred
// innovations, rebuild y*, refit the slope, take the 2.5% / 97.5% percentiles) stretched by a smooth factor
// k(phi-hat, n). The factor is the narrowest smooth curve that still gave >= 95% coverage in EVERY true
// (rows, phi) cell of a simulated line + AR(1) grid (rows 16-80, phi 0-0.985; 30k gate-fired trials), fitted by a
// re-weighted 96% quantile regression. Below the cutoff the page's block-bootstrap interval is kept.
// Validation (new n, phi, seeds; 250 trials per cell, 36 cells): coverage 94.6% overall vs 95.4% for the old
// gate, interval 0.60x as wide; on 73 real series (line + block-resampled real residuals as the truth) 5-fold
// cross-validation over series gave held-out coverage 95.9% vs 96.0% at 0.62x the width, with the chosen option
// never more than 1 point below the old gate. Weak spots: heavy tails plus phi ~0.95 and n=45, phi=0.99 (91-92%).
const SIEVE_HYBRID_PHI_CUT = 0.85;
const SIEVE_FACTOR_COEFFS = [1.768077455674295, 0.12717516511141733, -0.49662871867829955, 0.10121478373549192, -0.04042232059626805, 0.053685323045408156, 0.0005449249347745475];
function sieveStretchFactor(phiHat, n) {
  const u = Math.max(-0.5, Math.min(0.99, phiHat));
  const w = -Math.log(1 - Math.max(0, u));
  const l = Math.log(n / 30);
  const f = [1, w, w * w, w * w * w, l, w * l, l * l];
  return Math.exp(f.reduce((acc, v, i) => acc + SIEVE_FACTOR_COEFFS[i] * v, 0));
}
function sieveBootstrapSlopeInterval(xs, ys, phi, { iterations = 300, seed = RNG_SEED } = {}) {
  const n = xs.length;
  const slopeOf = (yv) => {
    let mx = 0, my = 0;
    for (let i = 0; i < n; i++) { mx += xs[i]; my += yv[i]; }
    mx /= n; my /= n;
    let sxx = 0, sxy = 0;
    for (let i = 0; i < n; i++) { sxx += (xs[i] - mx) ** 2; sxy += (xs[i] - mx) * (yv[i] - my); }
    return { slope: sxy / sxx, intercept: my, mx };
  };
  const base = slopeOf(ys);
  if (!Number.isFinite(base.slope)) return null;
  const fitted = xs.map(x => base.intercept + base.slope * (x - base.mx));
  const res = ys.map((y, i) => y - fitted[i]);
  const ph = Math.max(-0.98, Math.min(0.98, phi));
  const eps = [];
  for (let t = 1; t < n; t++) eps.push(res[t] - ph * res[t - 1]);
  const meanEps = eps.reduce((a, v) => a + v, 0) / eps.length;
  const innov = eps.map(v => v - meanEps);
  const random = createSeededRandom(seed);
  const slopes = [];
  for (let b = 0; b < iterations; b++) {
    let e = res[Math.floor(random() * n)];
    const yStar = new Array(n);
    for (let t = 0; t < n; t++) {
      if (t > 0) e = ph * e + innov[Math.floor(random() * innov.length)];
      yStar[t] = fitted[t] + e;
    }
    slopes.push(slopeOf(yStar).slope);
  }
  slopes.sort((a, b) => a - b);
  const pick = (q) => slopes[Math.min(slopes.length - 1, Math.max(0, Math.floor(q * slopes.length)))];
  return [pick(0.025), pick(0.975)];
}

function* chooseParameterCISteps(fitFn, xs, ys, predict, exactOrPlainCI, { iterations = 150, seed = RNG_SEED, sieveHybrid = false } = {}) {
  const n = xs.length;
  if (n < 8) return exactOrPlainCI; // too little data for DW/White to mean anything
  // Power (y = a*x^b) and exponential (y = a*e^(bx)) are fitted as straight lines in log
  // space, with noise that grows with the level, so the gate, bootstrap and sieve below
  // work much better there than on the raw residuals. Run the whole procedure on the
  // log-space line, then convert back: a = exp(intercept), b = slope. If the gate stays
  // quiet this returns the same exact interval the fit already had. Tested on synthetic
  // AR(1) data with known parameters: it fixes under-coverage at high autocorrelation
  // (exponential, phi >= 0.8, n <= 40: 78-89% -> 91-96%) at about the same or a smaller width.
  if (sieveHybrid && exactOrPlainCI && exactOrPlainCI.exact && exactOrPlainCI.params && !exactOrPlainCI.coeffs) {
    let f0 = null;
    try { f0 = fitFn(xs, ys); } catch (e) { /* fall through to the usual path */ }
    if (f0 && (f0.type === 'power' || f0.type === 'exponential') && ys.every(y => y > 0) && (f0.type === 'exponential' || xs.every(x => x > 0))) {
      const lx = f0.type === 'power' ? xs.map(Math.log) : xs;
      const ly = ys.map(Math.log);
      const lineFn = (a, b) => runRegression(a, b, { degree: 1 });
      const lf = lineFn(lx, ly);
      if (lf && lf.ci && lf.ci.coeffs) {
        const r = yield* chooseParameterCISteps(lineFn, lx, ly, lf.predict, lf.ci, { iterations, seed, sieveHybrid: true });
        if (r && r.coeffs && r.coeffs.length === 2 && r.coeffs[0] && r.coeffs[1]) {
          const { coeffs, ...rest } = r;
          return {
            ...rest,
            params: {
              a: { lower: Math.exp(coeffs[0].lower), upper: Math.exp(coeffs[0].upper) },
              b: { lower: coeffs[1].lower, upper: coeffs[1].upper },
            },
            loggedLine: true,
          };
        }
      }
    }
  }
  const residuals = xs.map((x, i) => ys[i] - predict(x));
  const dw = durbinWatsonGateTest(fitFn, xs, ys, residuals);
  const wt = whiteTest(xs, residuals);
  if (dw && dw.pValue < GATE_P_VALUE) {
    // Blocks must follow the order the dependence was found in. For an unsorted file
    // flagged in x order, work on the rows sorted by x (the CI itself doesn't depend on row order).
    let bxs = xs, bys = ys, bres = residuals;
    if (dw.order === 'x') {
      const ord = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
      bxs = ord.map(i => xs[i]); bys = ord.map(i => ys[i]); bres = ord.map(i => residuals[i]);
    }
    const ci = yield* movingBlockBootstrapParameterCISteps(fitFn, bxs, bys, { iterations, seed });
    if (ci) {
      // Debiased BEFORE either correction uses it -- both were calibrated
      // against the true generating phi, and feeding them the raw,
      // toward-zero-biased sample estimate instead would silently
      // under-correct (see debiasPhiEstimate's comment for the numbers).
      // Applied TWICE: debiasPhiEstimate inverts PHI_BIAS_TABLE's mean
      // phiHat-given-true-phi curve, but a single pass still undershoots
      // the true phi on average -- inverting a nonlinear map of a NOISY
      // estimate isn't the same as inverting the map of its mean (Jensen's
      // gap), confirmed directly: at n=20/true phi=0.95, one pass averages
      // only ~0.80, not 0.95, which under-corrects ar1CoverageCorrectionFactor's
      // table lookup and left this gate's worst corner (n=20, phi=0.95)
      // under-covering at ~84-87% even with both existing corrections
      // active. A second pass closes most of that remaining gap (same
      // corner -> ~95%) and held up clean across a wide held-out (n, phi)
      // grid (97-99% everywhere else, 500-600 trials/cell) -- mildly
      // over-covering elsewhere rather than under, the safer direction.
      const phiRaw = estimateLag1Autocorrelation(bres);
      const phi = debiasPhiEstimate(debiasPhiEstimate(phiRaw, n), n);
      const analyticFloor = ar1InflateExactCI(exactOrPlainCI, phi);
      const widened = analyticFloor ? widenParameterCIWithFloor(ci, analyticFloor) : ci;
      const correctionFactor = ar1CoverageCorrectionFactor(phi, n);
      const corrected = inflateParameterCIAroundCenter(widened, correctionFactor);
      const ar1Floor = widened.ar1Floor ? { ...widened.ar1Floor, correctionFactor } : undefined;
      // Straight line, strong persistence: replace the SLOPE interval with the sieve-bootstrap one (see above).
      const isLine = exactOrPlainCI && exactOrPlainCI.exact && Array.isArray(exactOrPlainCI.coeffs) && exactOrPlainCI.coeffs.length === 2;
      if (sieveHybrid && isLine && phi >= SIEVE_HYBRID_PHI_CUT && corrected.coeffs && corrected.coeffs[1]) {
        const iv = sieveBootstrapSlopeInterval(bxs, bys, phi, { iterations: 300, seed });
        if (iv && Number.isFinite(iv[0]) && Number.isFinite(iv[1])) {
          const k = sieveStretchFactor(phi, n);
          const c = (iv[0] + iv[1]) / 2, h = (iv[1] - iv[0]) / 2;
          const coeffs = corrected.coeffs.map((cf, i) => i === 1 ? { ...cf, lower: c - k * h, upper: c + k * h } : cf);
          return { ...corrected, coeffs, ar1Floor, sieve: { phi, factor: k }, gateReason: 'autocorrelated residuals (Durbin-Watson); slope interval from an AR(1) sieve bootstrap because the persistence is high' };
        }
      }
      return { ...corrected, ar1Floor, gateReason: 'autocorrelated residuals (Durbin-Watson)' };
    }
  } else if (wt && wt.pValue < GATE_P_VALUE) {
    const ci = yield* wildBootstrapParameterCISteps(fitFn, xs, ys, predict, { iterations, seed });
    if (ci) return { ...ci, gateReason: 'heteroscedastic residuals (White\'s test)' };
  }
  return exactOrPlainCI;
}

// Each bootstrap and the CI-method gate are generators that yield after every resample, so the page can run
// them in small time slices and stay responsive (text can be selected/copied while a CI is computing).
// These wrappers drain a generator in one go and keep the original synchronous API for everything else.
function runSteps(gen) { let r; while (!(r = gen.next()).done); return r.value; }
function bootstrapParameterCI(...a) { return runSteps(bootstrapParameterCISteps(...a)); }
function movingBlockBootstrapParameterCI(...a) { return runSteps(movingBlockBootstrapParameterCISteps(...a)); }
function wildBootstrapParameterCI(...a) { return runSteps(wildBootstrapParameterCISteps(...a)); }
function chooseParameterCI(...a) { return runSteps(chooseParameterCISteps(...a)); }

// Plain-text rendering of a bootstrapParameterCI() result, for the /regression
// page and any CLI output. Returns '' (not a blank line) when ci is null, so
// callers can always just append it without an extra conditional.
function formatParameterCIs(ci) {
  if (!ci) return '';
  const header = ci.exact
    ? `  95% confidence intervals (exact, Student's t with ${ci.df} degrees of freedom):`
    : ci.method === 'block-bootstrap'
    ? `  95% confidence intervals (moving-block bootstrap, block length ${ci.blockLength}, ${ci.resamples}/${ci.requested} resamples used):`
    : ci.method === 'nonlinear-least-squares'
    ? `  95% confidence intervals (nonlinear least squares with robust standard errors, Student's t with ${ci.df} degrees of freedom):`
    : ci.method === 'wild-bootstrap'
    ? `  95% confidence intervals (wild bootstrap, ${ci.resamples}/${ci.requested} resamples used):`
    : `  95% confidence intervals (bootstrap resampling, ${ci.resamples}/${ci.requested} resamples used):`;
  const lines = [header];
  if (ci.gateReason) lines.push(`    (switched from the usual method: ${ci.gateReason})`);
  if (ci.loggedLine) lines.push('    (worked out on the log-transformed straight line, then converted back: a = exp(intercept), b = slope)');
  if (ci.ar1Floor) {
    const extra = ci.ar1Floor.correctionFactor > 1.001 ? `, then widened another ${ci.ar1Floor.correctionFactor.toFixed(2)}x by a coverage calibration table` : '';
    lines.push(`    (${ci.sieve ? 'intercept ' : ''}widened to match an AR(1) analytic estimate, phi~${ci.ar1Floor.phi.toFixed(2)}${extra})`);
    if (ci.sieve) lines.push(`    (slope: sieve bootstrap interval stretched ${ci.sieve.factor.toFixed(2)}x for phi~${ci.sieve.phi.toFixed(2)}; untick "Sieve-bootstrap slope CI" to use the wider block-bootstrap interval instead)`);
  }
  for (const key of Object.keys(ci.params || {})) {
    const { lower, upper } = ci.params[key];
    lines.push(`    ${key}: ${lower.toFixed(4)} to ${upper.toFixed(4)}`);
  }
  if (ci.coeffs) {
    ci.coeffs.forEach((c, idx) => {
      if (!c) return;
      // t-test p-value only exists on the exact (Student-t) path above —
      // a bootstrap CI has no classical standard error/t-ratio to build
      // one from, so this is silently skipped there rather than showing a
      // number built a different, inconsistent way.
      const sigTest = c.pValue !== undefined
        ? `   t=${c.t.toFixed(3)}, p=${c.pValue.toFixed(4)}${c.pValue < 0.05 ? ' *' : ''}`
        : '';
      lines.push(`    coeffs[${idx}]: ${c.lower.toFixed(4)} to ${c.upper.toFixed(4)}${sigTest}`);
    });
  }
  return '\n\n' + lines.join('\n');
}

// Plain-text rendering of overallFTest()'s result, for the same callers as
// formatParameterCIs. H0 here is "none of the predictors help at all" —
// different question from any single coefficient's own t-test above (a
// model can fail this while still having one "significant" coefficient, or
// pass it with none, when predictors overlap with each other).
function formatFTest(ft) {
  if (!ft) return '';
  const sig = ft.pValue < 0.05 ? ' <-- the model as a whole explains real variation (not just noise)' : ' (not distinguishable from "none of the predictors help")';
  return `\n  Overall F-test (H0: no predictor helps at all): F(${ft.df1},${ft.df2})=${ft.F.toFixed(3)}, p=${ft.pValue.toFixed(4)}${sig}`;
}

// --- Two-sample difference-in-means test (Boxplot view's column-vs-column
// comparison). Welch's t-test (unequal-variance t-test) is the default: it
// drops the classic Student's t-test's "both groups have the same variance"
// assumption, but like any t-test it still leans on the Central Limit
// Theorem to make its p-value trustworthy when the underlying data isn't
// actually normal -- fine once n is reasonably large per group, shakier on
// small, skewed, or heavy-tailed samples. H0: the two groups have the same
// population mean.
function welchTTest(a, b) {
  const nA = a.length, nB = b.length;
  if (nA < 2 || nB < 2) return null;
  const meanA = a.reduce((s, v) => s + v, 0) / nA;
  const meanB = b.reduce((s, v) => s + v, 0) / nB;
  const varA = a.reduce((s, v) => s + (v - meanA) ** 2, 0) / (nA - 1);
  const varB = b.reduce((s, v) => s + (v - meanB) ** 2, 0) / (nB - 1);
  const seA2 = varA / nA, seB2 = varB / nB;
  const se = Math.sqrt(seA2 + seB2);
  const diff = meanA - meanB;
  if (se === 0) return { meanA, meanB, nA, nB, diff, se: 0, t: diff === 0 ? 0 : Infinity, df: nA + nB - 2, pValue: diff === 0 ? 1 : 0 };
  const t = diff / se;
  // Welch-Satterthwaite approximate degrees of freedom -- NOT nA+nB-2 (that's
  // the pooled-variance Student's-t df; Welch's whole point is not pooling).
  const df = (seA2 + seB2) ** 2 / ((seA2 ** 2) / (nA - 1) + (seB2 ** 2) / (nB - 1));
  const pValue = 2 * (1 - studentTCDF(Math.abs(t), df));
  return { meanA, meanB, nA, nB, diff, se, t, df, pValue };
}

// Distribution-free fallback for the same H0 (equal population means), used
// when either group fails a normality check and Welch's CLT cushion can't
// be trusted. Recenters each group onto a common mean (enforcing H0
// directly) WITHOUT pooling them together first, then resamples each group
// SEPARATELY (with replacement) and recomputes the mean difference each
// time -- the actual null distribution, built straight from the data, with
// each group keeping its own shape and spread.
//
// This replaced a plain permutation test (pool both groups, shuffle labels,
// re-split) that was tried first and found to have a real calibration
// problem: shuffling the pooled data implicitly assumes the two groups are
// fully exchangeable -- same variance included -- under the null, which is
// exactly the assumption Welch's test (chosen for THIS test specifically
// because it doesn't require equal variance) was meant to avoid pairing
// with. Simulated against 2000 synthetic two-group comparisons per
// scenario with a KNOWN ground-truth mean difference (same non-normal
// shapes and 73.4% non-null rate as this project's own real corpus):
// equal variance/equal n, both methods matched Welch closely (~5% false
// positive rate at the nominal 5% level). Once variance AND sample size
// both differ between groups (plausible here -- two Boxplot columns can
// easily have different counts of valid rows) -- the classic
// Behrens-Fisher setup -- plain permutation's false-positive rate more
// than doubled to 12.4%, while this recentered-bootstrap version stayed
// close to nominal (7.4%) and matched or beat permutation's power in every
// scenario tested, including the equal-variance case. Replaced outright
// rather than kept as a second option, since it was never worse and
// sometimes much better calibrated.
function recenteredBootstrapMeanDiffTest(a, b, { iterations = 3000, seed = RNG_SEED } = {}) {
  const nA = a.length, nB = b.length;
  if (nA < 2 || nB < 2) return null;
  const meanA = a.reduce((s, v) => s + v, 0) / nA;
  const meanB = b.reduce((s, v) => s + v, 0) / nB;
  const observedDiff = meanA - meanB;
  const grandMean = (meanA * nA + meanB * nB) / (nA + nB);
  const aShifted = a.map(v => v - meanA + grandMean);
  const bShifted = b.map(v => v - meanB + grandMean);
  const random = createSeededRandom(seed);
  let atLeastAsExtreme = 0;
  for (let it = 0; it < iterations; it++) {
    let sumA = 0;
    for (let i = 0; i < nA; i++) sumA += aShifted[Math.floor(random() * nA)];
    let sumB = 0;
    for (let i = 0; i < nB; i++) sumB += bShifted[Math.floor(random() * nB)];
    const diff = sumA / nA - sumB / nB;
    if (Math.abs(diff) >= Math.abs(observedDiff) - 1e-12) atLeastAsExtreme++;
  }
  return { meanA, meanB, diff: observedDiff, pValue: atLeastAsExtreme / iterations, iterations };
}

// Grubbs' test: is the single most extreme point in this group too far from
// the mean (in its own SD units) to be explained by chance, if the group
// really were normal at this sample size? G = max|x-mean|/sd, compared
// against the critical value implied by a t-distribution at n-2 df,
// Bonferroni-corrected across the n points that could have been "the"
// extreme one. Returns true if this group looks contaminated by an outlier
// (as opposed to shapiroWilkTest, which flags overall shape problems like
// skew -- Grubbs is specifically about one-or-few points sitting apart from
// an otherwise-fine distribution).
function grubbsOutlierTest(arr) {
  const n = arr.length;
  if (n < 7) return { flagged: false }; // too little power below this
  const mean = arr.reduce((s, v) => s + v, 0) / n;
  const sd = Math.sqrt(arr.reduce((s, v) => s + (v - mean) ** 2, 0) / (n - 1));
  if (sd === 0) return { flagged: false, G: 0 };
  const maxDev = Math.max(...arr.map(v => Math.abs(v - mean)));
  const G = maxDev / sd;
  const alpha = 0.05 / n;
  const df = n - 2;
  const tCrit = studentTInverseCDF(1 - alpha / 2, df);
  const Gcrit = ((n - 1) / Math.sqrt(n)) * Math.sqrt((tCrit * tCrit) / (df + tCrit * tCrit));
  return { flagged: G > Gcrit, G, Gcrit };
}

// Yuen's trimmed-means test: like Welch's t-test, but on each group's
// trimmed mean (drops the top/bottom 20% of values first) with a
// Winsorized variance estimate, instead of the ordinary mean/variance. This
// makes it resistant to the exact thing Grubbs' test flags: a handful of
// genuinely extreme points dragging the plain average around. H0: equal
// trimmed-population means.
function yuenTrimmedMeansTest(a, b, trimFraction = 0.2) {
  const sa = [...a].sort((x, y) => x - y);
  const sb = [...b].sort((x, y) => x - y);
  const nA = sa.length, nB = sb.length;
  const kA = Math.floor(trimFraction * nA), kB = Math.floor(trimFraction * nB);
  const hA = nA - 2 * kA, hB = nB - 2 * kB; // effective trimmed sample sizes
  if (hA < 2 || hB < 2) return null;
  const trimmedMean = (sorted, k) => {
    const slice = sorted.slice(k, sorted.length - k);
    return slice.reduce((s, v) => s + v, 0) / slice.length;
  };
  const winsorizedVar = (sorted, k) => {
    const n = sorted.length;
    const lo = sorted[k], hi = sorted[n - 1 - k];
    const w = sorted.map(v => Math.max(lo, Math.min(hi, v)));
    const mean = w.reduce((s, v) => s + v, 0) / n;
    return w.reduce((s, v) => s + (v - mean) ** 2, 0) / (n - 1);
  };
  const tMeanA = trimmedMean(sa, kA), tMeanB = trimmedMean(sb, kB);
  const wVarA = winsorizedVar(sa, kA), wVarB = winsorizedVar(sb, kB);
  const dA = wVarA * (nA - 1) / (hA * (hA - 1));
  const dB = wVarB * (nB - 1) / (hB * (hB - 1));
  const se = Math.sqrt(dA + dB);
  const diff = tMeanA - tMeanB;
  if (se === 0) return { tMeanA, tMeanB, diff, se: 0, t: diff === 0 ? 0 : Infinity, df: hA + hB - 2, pValue: diff === 0 ? 1 : 0 };
  const t = diff / se;
  const df = (dA + dB) ** 2 / ((dA ** 2) / (hA - 1) + (dB ** 2) / (hB - 1));
  const pValue = 2 * (1 - studentTCDF(Math.abs(t), df));
  return { tMeanA, tMeanB, diff, se, t, df, pValue };
}

// Runs both: Welch's as the primary result, plus Shapiro-Wilk on each group
// to say whether Welch's normality cushion is actually warranted here. Also
// runs a recentered bootstrap test (it replaced a permutation test) when at least one group's Shapiro-Wilk
// p-value drops below the plain 0.05 cutoff.
//
// Deliberately NOT reusing SW_P_STAR (0.13017) here. That number is this
// project's real calibrated "tipping point" for Shapiro-Wilk -- but it was
// derived from regression RESIDUALS, and two checks confirmed it doesn't
// transfer to raw data columns (what this test actually compares):
// 1. A within-dataset bootstrap (resampling rows inside each of this
//    project's 36 real datasets, 1800 draws) found the ~1700 draws already
//    flagged non-normal under 0.05 contain essentially all the real
//    disagreement between Welch's and the permutation test (3.1% of them
//    disagree); the extra ~70 draws SW_P_STAR alone would have newly
//    flagged showed ZERO disagreements -- raising the cutoff bought nothing.
// 2. Re-running SW_P_STAR's own mixture-model derivation, but on 79 real
//    raw data columns from this corpus instead of residuals, found an
//    estimated 95.6% of them are genuinely non-normal -- so lopsided that
//    the method's weighted-density crossover doesn't exist in a meaningful
//    sense (the "non-null" component already dominates everywhere). Real
//    data columns in this project just don't look Gaussian often enough for
//    a residual-style calibration to carry over; the plain 0.05 cutoff is
//    the honest choice here, not a placeholder waiting to be replaced.
//
// A third layer sits on top of both: Grubbs' test on each group, checking
// specifically for one-or-few extreme points (not overall non-normal shape
// -- that's what Shapiro-Wilk is for). When Grubbs flags either group,
// Yuen's trimmed-means test replaces Welch as the headline result, since
// Welch (and the recentered bootstrap, which still averages the raw
// values) are both still vulnerable to a handful of outliers pulling the
// mean around. Validated with 6000 synthetic pairs per scenario, known
// ground-truth mean differences, real corpus sizes: on clean/skewed data
// (no real outliers) Grubbs stays quiet (~10% trigger rate, matching
// chance) and decision accuracy is within 0.2pp of the current policy
// alone. Once real outlier contamination is present, Grubbs correctly
// fires 92-99% of the time and decision accuracy jumps 4-12 percentage
// points over the current policy (up to +12pp when one group is clean and
// the other has scattered extreme values) -- a close-to-free improvement.
function twoSampleMeanTest(a, b, options = {}) {
  const welch = welchTTest(a, b);
  if (!welch) return null;
  const swA = shapiroWilkTest(a);
  const swB = shapiroWilkTest(b);
  const normalityLooksOff = (swA && swA.pValue < 0.05) || (swB && swB.pValue < 0.05);
  const bootstrap = normalityLooksOff ? recenteredBootstrapMeanDiffTest(a, b, options) : null;
  const grubbsA = grubbsOutlierTest(a);
  const grubbsB = grubbsOutlierTest(b);
  const outliersLookPresent = grubbsA.flagged || grubbsB.flagged;
  const yuen = outliersLookPresent ? yuenTrimmedMeansTest(a, b) : null;
  return { welch, swA, swB, normalityLooksOff, bootstrap, grubbsA, grubbsB, outliersLookPresent, yuen };
}

function formatTwoSampleMeanTest(result, labelA, labelB) {
  if (!result) return 'Not enough data in one or both groups (need at least 2 valid values each).';
  const { welch, swA, swB, normalityLooksOff, bootstrap, grubbsA, grubbsB, outliersLookPresent, yuen } = result;
  const sig = welch.pValue < 0.05 ? ' <-- means look genuinely different' : ' (not distinguishable from "same mean")';
  const lines = [
    `Difference in means: "${labelA}" (n=${welch.nA}, mean=${welch.meanA.toFixed(4)}) vs "${labelB}" (n=${welch.nB}, mean=${welch.meanB.toFixed(4)})`,
    `  Welch's t-test (H0: equal means, unequal variances allowed): t(${welch.df.toFixed(1)})=${welch.t.toFixed(3)}, p=${welch.pValue.toFixed(4)}${sig}`,
  ];
  if (swA) lines.push(`  Shapiro-Wilk on "${labelA}" (H0: normal): W=${swA.W.toFixed(4)}, p=${swA.pValue.toFixed(4)}${swA.pValue < 0.05 ? '  <-- may not be normal' : ''}`);
  if (swB) lines.push(`  Shapiro-Wilk on "${labelB}" (H0: normal): W=${swB.W.toFixed(4)}, p=${swB.pValue.toFixed(4)}${swB.pValue < 0.05 ? '  <-- may not be normal' : ''}`);
  if (normalityLooksOff && bootstrap) {
    lines.push(`  At least one group looks non-normal -- cross-checked with a distribution-free recentered bootstrap (${bootstrap.iterations} resamples, each group resampled separately so unequal variances aren't assumed away):`);
    lines.push(`    p=${bootstrap.pValue.toFixed(4)}${bootstrap.pValue < 0.05 ? '  <-- also looks genuinely different' : '  (also not distinguishable from "same mean")'}`);
  }
  if (grubbsA && grubbsA.flagged) lines.push(`  Grubbs' test on "${labelA}": most extreme point looks like an outlier (G=${grubbsA.G.toFixed(3)} > critical ${grubbsA.Gcrit.toFixed(3)})`);
  if (grubbsB && grubbsB.flagged) lines.push(`  Grubbs' test on "${labelB}": most extreme point looks like an outlier (G=${grubbsB.G.toFixed(3)} > critical ${grubbsB.Gcrit.toFixed(3)})`);
  if (outliersLookPresent && yuen) {
    const yuenSig = yuen.pValue < 0.05 ? ' <-- also looks genuinely different' : ' (also not distinguishable from "same mean")';
    lines.push(`  At least one group has a likely outlier -- cross-checked with Yuen's trimmed-means test (drops the most extreme 20% on each side before comparing):`);
    lines.push(`    t(${yuen.df.toFixed(1)})=${yuen.t.toFixed(3)}, p=${yuen.pValue.toFixed(4)}${yuenSig}`);
  }
  return lines.join('\n');
}

// --- Residual diagnostics: Shapiro-Wilk (normality) and Durbin-Watson
// (autocorrelation) on a fit's own residuals. Both validated in a separate
// analysis session against this tool's own data corpus (see
// shapiro_wilk_test.js / autocorrelation_sensitivity_test.js in this
// folder) before being wired into the live page.

// Shapiro-Wilk: Royston (1995) AS R94 approximation, the same algorithm
// R's shapiro.test() uses. H0: the residuals are normally distributed.
function shapiroWilkTest(residuals) {
  const n = residuals.length;
  if (n < 3) return null;
  const sorted = [...residuals].sort((a, b) => a - b);
  const mean = sorted.reduce((s, v) => s + v, 0) / n;
  const ssq = sorted.reduce((s, v) => s + (v - mean) * (v - mean), 0);
  if (ssq === 0) return { W: 1, pValue: 1 };
  const m = new Array(n);
  for (let i = 1; i <= n; i++) m[i - 1] = studentTInverseNormalApprox((i - 0.375) / (n + 0.25));
  const ssumm2 = m.reduce((s, v) => s + v * v, 0);
  const rsn = 1 / Math.sqrt(n);
  const a = new Array(n).fill(0);
  if (n > 5) {
    const an = -2.706056 * rsn ** 5 + 4.434685 * rsn ** 4 - 2.071190 * rsn ** 3 - 0.147981 * rsn ** 2 + 0.221157 * rsn + m[n - 1] / Math.sqrt(ssumm2);
    const an1 = -3.582633 * rsn ** 5 + 5.682633 * rsn ** 4 - 1.752461 * rsn ** 3 - 0.293762 * rsn ** 2 + 0.042981 * rsn + m[n - 2] / Math.sqrt(ssumm2);
    const phi = (ssumm2 - 2 * m[n - 1] ** 2 - 2 * m[n - 2] ** 2) / (1 - 2 * an * an - 2 * an1 * an1);
    for (let i = 2; i < n - 2; i++) a[i] = m[i] / Math.sqrt(phi);
    a[n - 1] = an; a[0] = -an; a[n - 2] = an1; a[1] = -an1;
  } else if (n >= 4) {
    const an = -2.706056 * rsn ** 5 + 4.434685 * rsn ** 4 - 2.071190 * rsn ** 3 - 0.147981 * rsn ** 2 + 0.221157 * rsn + m[n - 1] / Math.sqrt(ssumm2);
    const phi = (ssumm2 - 2 * m[n - 1] ** 2) / (1 - 2 * an * an);
    for (let i = 1; i < n - 1; i++) a[i] = m[i] / Math.sqrt(phi);
    a[n - 1] = an; a[0] = -an;
  } else { a[0] = -Math.SQRT1_2; a[1] = 0; a[2] = Math.SQRT1_2; }
  let numerator = 0;
  for (let i = 0; i < n; i++) numerator += a[i] * sorted[i];
  const W = Math.min(1, (numerator * numerator) / ssq);
  let pValue;
  if (n <= 11) {
    const gamma = -2.273 + 0.459 * n;
    const w1 = -Math.log(gamma - Math.log(1 - W));
    const mu = 0.5440 - 0.39978 * n + 0.025054 * n * n - 0.0006714 * n * n * n;
    const sigma = Math.exp(1.3822 - 0.77857 * n + 0.062767 * n * n - 0.0020322 * n * n * n);
    pValue = 1 - normalCDFSimple((w1 - mu) / sigma);
  } else {
    const lnn = Math.log(n);
    const y = Math.log(1 - W);
    const mu = -1.5861 - 0.31082 * lnn - 0.083751 * lnn * lnn + 0.0038915 * lnn * lnn * lnn;
    const sigma = Math.exp(-0.4803 - 0.082676 * lnn + 0.0030302 * lnn * lnn);
    pValue = 1 - normalCDFSimple((y - mu) / sigma);
  }
  return { W, pValue };
}

// Standard normal CDF/inverse-CDF — separate, simpler implementations from
// the t-distribution machinery above (erf-based / Acklam's rational
// approximation), only needed by shapiroWilkTest and durbinWatsonTest.
function erfApprox(x) {
  const sign = x >= 0 ? 1 : -1; x = Math.abs(x);
  const a1 = 0.254829592, a2 = -0.284496736, a3 = 1.421413741, a4 = -1.453152027, a5 = 1.061405429, p = 0.3275911;
  const t = 1 / (1 + p * x);
  return sign * (1 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.exp(-x * x));
}
function normalCDFSimple(z) { return 0.5 * (1 + erfApprox(z / Math.SQRT2)); }
function studentTInverseNormalApprox(p) {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  const a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
  const b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
  const c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
  const d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
  const plow = 0.02425, phigh = 1 - plow;
  let q, r;
  if (p < plow) { q = Math.sqrt(-2 * Math.log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
  if (p <= phigh) { q = p - 0.5; r = q * q; return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1); }
  q = Math.sqrt(-2 * Math.log(1 - p));
  return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
}

// Shapiro-Wilk is correctly calibrated at every sample size (confirmed by
// direct simulation — false-positive rate sits at ~5% from n=15 to
// n=1334), but it's also genuinely MORE POWERFUL with more data, which is
// expected, correct behavior for any working test, not a flaw: a real,
// even small, departure from normality gets easier to detect as n grows.
// Pooled across this project's own 35-dataset corpus, that shows up as a
// real correlation between "looks significant" and "how much data the
// dataset had" (Spearman rho=0.57, p=0.0003) — not because small datasets
// are secretly more normal, but because the test has less power to catch
// the same-sized real effect with less data.
//
// This doesn't need "fixing" (there's no bug — see autocorrelation/
// heteroscedasticity write-ups for what an actual calibration bug looks
// like).
//
// An earlier version of this comment built a SIZE-ADJUSTED secondary
// p-value here: detrend raw p against a curve fit to log(n) (first a
// straight line in logit-space, later a logistic-offset curve -- see git
// history). Both were retired after a later session's null-simulation
// check (size_adjust_null_calibration_check.js) showed the detrend itself
// goes badly uncalibrated past roughly n=150: feeding it TRUE-null
// synthetic data (zero real non-normality, by construction, at every n)
// made the Shapiro-Wilk/Durbin-Watson versions' flag rate collapse to 0%
// and White's inflate to ~21% (vs. the correct ~10%). The root problem:
// that curve was fit on this project's own real, mixed corpus, which
// encodes "what's TYPICAL for a real dataset this size," not "what a truly
// null dataset of this size looks like" -- those are different things, and
// conflating them is exactly the kind of bias this project otherwise
// avoids.
//
// Replaced with a DENSITY-CROSSOVER classification that needs no size
// adjustment at all: z = Phi^-1(1 - rawP) is exactly N(0,1) under the true
// null at EVERY n, by construction (that's what a valid continuous
// p-value's uniformity under H0 guarantees) -- not an approximation this
// project had to calibrate, a mathematical identity. A two-component
// Gaussian mixture fit in z-space (null fixed at N(0,1); non-null component
// N(mu,sigma^2) estimated by EM on this project's own 35-dataset corpus)
// gives each test's real Bayes-optimal classification boundary -- where the
// two components' weighted densities actually cross, not a naive weighted
// average of their means (sw_w_mixture_tipping_point.js has the derivation
// and why the naive version is wrong). Re-run as a FIXED threshold against
// synthetic null data (density_crossover_vs_logistic_null_check.js), this
// stays flat at its own target rate across n=10 to n=1300 -- no drift,
// because the threshold is on an already size-free quantity instead of
// trying to correct a size-confounded one.
//
// RETIRED NUMBER: an earlier session, still using the logistic-offset
// size-adjustment above, estimated the corpus's overall non-null fraction
// at 88.5% via a mixture model built on top of that adjustment. That
// figure inherits the same post-n~150 miscalibration this whole comment
// describes, so it should not be cited or compared against going forward.
// The corpus's non-null fraction, from the density-crossover mixture
// (zmixture_bootstrap_all_tests.js, percentile bootstrap over the 35
// datasets): Shapiro-Wilk 73.4% [95% CI 47.0%-97.1%], White 64.0%
// [32.8%-95.2%], Durbin-Watson 77.2% [48.5%-99.9%]. Wide CIs are real --
// a consequence of only having 35 datasets, same bottleneck noted
// elsewhere in this project -- not a defect in the method.
// P-value cutoff for the CI gate (chooseParameterCI) and the page's flags. The old
// cutoff of 0.1 gave ~10% false alarms. Null simulation with the TRUE model fitted
// (independent normal and heavy-tailed errors, n = 8 to 600, exponential fits
// excluded -- see the note below): the p that gives 5% false alarms averaged over
// sizes is 0.054 for Durbin-Watson, 0.044 for White and 0.043 for Shapiro-Wilk, and
// at p < 0.05 each stays between about 3% and 7% at every n (flat across sizes).
// So one value, 0.05. NOTE: when this was simulated the exponential fit worked in log space (ln y is a
// straight line; it now fits raw y), so with additive noise its raw-scale residuals were structured and
// these tests flagged it 27-29% of the time -- that is the tests noticing the
// mismatch, not a calibration fault.
const GATE_P_VALUE = 0.05;
const SW_P_STAR = 0.13017;
const WHITE_P_STAR = 0.13331;
const DW_P_STAR = 0.11468;
function shapiroWilkLooksNonNull(pValue) { return pValue < SW_P_STAR; }
function whiteLooksNonNull(pValue) { return pValue < WHITE_P_STAR; }
function durbinWatsonLooksNonNull(pValue) { return pValue < DW_P_STAR; }

// Durbin-Watson: checks lag-1 autocorrelation via the standard large-sample
// normal approximation (the implied lag-1 autocorrelation r1 = 1 - DW/2 is
// approximately Normal(0, 1/n) under the null). H0: no autocorrelation.
// Chosen over Ljung-Box for this tool specifically because a real-data
// sensitivity check (this session, autocorrelation_sensitivity_test.js)
// found DW's significance tracks actual held-out forecast failure more
// closely than Ljung-Box's does on this project's own data corpus.
function durbinWatsonTest(residuals) {
  const n = residuals.length;
  if (n < 3) return null;
  let num = 0, denom = 0;
  for (let t = 1; t < n; t++) num += (residuals[t] - residuals[t - 1]) ** 2;
  for (let t = 0; t < n; t++) denom += residuals[t] ** 2;
  if (denom === 0) return { dw: 2, pValue: 1 };
  const dw = num / denom;
  const r1 = 1 - dw / 2;
  const z = r1 * Math.sqrt(n);
  return { dw, pValue: 2 * (1 - normalCDFSimple(Math.abs(z))) };
}

// One-sided Durbin-Watson test for POSITIVE autocorrelation, used by the CI gate.
// Why not the two-sided test above: fitting k terms pushes r1 below zero by about
// (k-1)/(n-k) under iid noise, and shrinks its spread, so the plain z = r1*sqrt(n) is
// only right by accident (negative tail over-fires, positive tail under-fires). Here
// the mean and spread of DW come from the exact moments of the quadratic-form ratio
// e'Ae / e'e with e = M*eps (M removes the fitted polynomial, k terms):
//   E = tr(MA)/(n-k),  Var = 2[(n-k)tr(MAMA) - tr(MA)^2] / ((n-k)^2 (n-k+2)).
// Rows are sorted by x first by default (neighbours in x); sortByX = false tests them in the order given. Backtest on 3,000+
// synthetic series with known truth: at its own 0.05 cutoff it beats the two-sided
// test's coverage by +0.2 (held-out real-like mix) to +1.6 (plain mix); negatively
// autocorrelated series (8% of real-like) no longer trigger the wide bootstrap.
// k = number of fitted terms (default 3 = quadratic); durbinWatsonGateTest supplies the real count.
function durbinWatsonOneSidedTest(xs, residuals, k = 3, sortByX = true) {
  const n = residuals.length;
  if (n < k + 3 || xs.length !== n) return null;
  const ord = xs.map((_, i) => i);
  if (sortByX) ord.sort((a, b) => xs[a] - xs[b]);
  const x = ord.map(i => xs[i]), e = ord.map(i => residuals[i]);
  let num = 0, den = 0;
  for (let t = 0; t < n; t++) den += e[t] * e[t];
  for (let t = 1; t < n; t++) num += (e[t] - e[t - 1]) ** 2;
  if (!(den > 0)) return { dw: 2, pValue: 1 };
  const dw = num / den;
  // orthonormal basis of 1, x, x^2, ... (k columns) on the sorted x
  const lo = x[0], hi = x[n - 1], mid = (lo + hi) / 2, h = (hi - lo) / 2 || 1;
  const Q = [];
  for (let j = 0; j < k; j++) {
    const v = x.map(t => ((t - mid) / h) ** j);
    for (let rep = 0; rep < 2; rep++) for (const q of Q) {
      let sdot = 0; for (let i = 0; i < n; i++) sdot += v[i] * q[i];
      for (let i = 0; i < n; i++) v[i] -= sdot * q[i];
    }
    const nr = Math.sqrt(v.reduce((a, t) => a + t * t, 0));
    if (nr > 1e-8 * Math.sqrt(n)) Q.push(v.map(t => t / nr));
  }
  const kk = Q.length, m = n - kk;
  if (m < 3) return null;
  // A = tridiagonal DW matrix: diag 1,2,...,2,1, off-diagonal -1
  const Av = v => { const o = new Array(n); for (let i = 0; i < n; i++) o[i] = ((i === 0 || i === n - 1) ? 1 : 2) * v[i] - (i > 0 ? v[i - 1] : 0) - (i < n - 1 ? v[i + 1] : 0); return o; };
  const AQ = Q.map(Av);
  const dot = (a, b) => { let sdot = 0; for (let i = 0; i < n; i++) sdot += a[i] * b[i]; return sdot; };
  const trA = 2 * n - 2;
  const froA = (n - 2) * 4 + 2 + 2 * (n - 1);               // sum of squared entries of A
  let trQAQ = 0, sumAQ2 = 0, froQAQ = 0;
  for (let a = 0; a < kk; a++) {
    trQAQ += dot(Q[a], AQ[a]); sumAQ2 += dot(AQ[a], AQ[a]);
    for (let b = 0; b < kk; b++) { const v = dot(Q[a], AQ[b]); froQAQ += v * v; }
  }
  const trMA = trA - trQAQ;
  const trMAMA = froA - 2 * sumAQ2 + froQAQ;
  const mean = trMA / m;
  const variance = 2 * (m * trMAMA - trMA * trMA) / (m * m * (m + 2));
  if (!(variance > 0)) return null;
  const z = (dw - mean) / Math.sqrt(variance);
  return { dw, pValue: normalCDFSimple(z) };                  // small DW = positive autocorrelation
}

// Number of fitted terms in a fit object (used as k by the one-sided DW test).
// Polynomials expose coeffs[]; the other shapes expose named parameters ('shift' on the
// logarithmic fit is a fixed positivity offset, not a fitted term). Smoothers (loess,
// splines, kernels) have no fixed count, so they return null.
function fitParamCount(fit) {
  if (!fit) return null;
  if (Array.isArray(fit.coeffs)) return fit.coeffs.length;
  let c = 0;
  for (const key of ['a', 'b', 'c', 'd', 'slope', 'intercept']) if (typeof fit[key] === 'number' && Number.isFinite(fit[key])) c++;
  return c > 0 ? c : null;
}
// Gate version: refits once with fitFn to count terms (k), then runs the one-sided test.
// Falls back to k = 3 when the count is unknown or the refit fails. Backtest by model
// shape (iid noise): assuming k = 3 for everything over-flagged constant/line/exponential
// fits (10-24% at p<0.05) and under-flagged degree-5 and loess fits (0-1%); using the
// true count brings polynomials, lines and robust lines to about 4-7%.
function durbinWatsonGateTest(fitFn, xs, ys, residuals) {
  let k = 3;
  try { const kk = fitParamCount(fitFn(xs, ys)); if (kk && kk >= 1 && kk <= 8) k = kk; } catch (e) { /* keep 3 */ }
  const n = xs.length;
  let up = true, down = true;
  for (let i = 1; i < n; i++) { if (xs[i] < xs[i - 1]) up = false; if (xs[i] > xs[i - 1]) down = false; }
  const bySorted = durbinWatsonOneSidedTest(xs, residuals, k, true);
  // File already in x order (or exactly reversed): the two orders are the same data -> one test.
  if (up || down) return bySorted && { ...bySorted, order: 'x', twoOrders: false };
  // Unsorted file: dependence can live in x order OR in the order the rows were recorded.
  // Test both; pValue = 2 * the smaller p (so "< 0.05" means the smaller one is < 0.025),
  // and `order` says which one to bootstrap in. Backtest (synthetic, known truth, 274 series
  // with a quadratic true trend; 5% flags when there is no autocorrelation): when the
  // dependence is in file order this gains +2.9 CI coverage points [+1.7, +4.5] over
  // x-order only; when it is in x order it loses 0.2 [-0.7, 0].
  const byFile = durbinWatsonOneSidedTest(xs, residuals, k, false);
  if (!bySorted || !byFile) return bySorted || byFile;
  const useX = bySorted.pValue <= byFile.pValue;
  const best = useX ? bySorted : byFile;
  return { dw: best.dw, pValue: Math.min(1, 2 * best.pValue), order: useX ? 'x' : 'file', twoOrders: true };
}

// --- Regularized lower incomplete gamma P(a,x), needed for the chi-square
// CDF below (White's test). Same Numerical-Recipes series/continued-fraction
// split used throughout this project's analysis scripts, reusing logGamma.
function gammaSeriesSimple(a, x) {
  const ITMAX = 200, EPS = 3e-14;
  if (x <= 0) return 0;
  let ap = a, sum = 1 / a, del = sum;
  for (let n = 1; n <= ITMAX; n++) { ap += 1; del *= x / ap; sum += del; if (Math.abs(del) < Math.abs(sum) * EPS) break; }
  return sum * Math.exp(-x + a * Math.log(x) - logGamma(a));
}
function gammaContinuedFractionSimple(a, x) {
  const ITMAX = 200, EPS = 3e-14, FPMIN = 1e-300;
  let b = x + 1 - a, c = 1 / FPMIN, d = 1 / b, h = d;
  for (let i = 1; i <= ITMAX; i++) {
    const an = -i * (i - a); b += 2;
    d = an * d + b; if (Math.abs(d) < FPMIN) d = FPMIN;
    c = b + an / c; if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c; h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return Math.exp(-x + a * Math.log(x) - logGamma(a)) * h;
}
function chiSquareCDFSimple(x, k) {
  if (x <= 0) return 0;
  return x < k / 2 + 1 ? gammaSeriesSimple(k / 2, x / 2) : 1 - gammaContinuedFractionSimple(k / 2, x / 2);
}

// White's test for heteroscedasticity: regresses SQUARED residuals on x and
// x² (an auxiliary regression), LM = n*R² ~ chi-square(2). H0: constant
// variance. Chosen as this tool's default heteroscedasticity check over
// Breusch-Pagan and Goldfeld-Quandt after two separate checks against this
// project's own data corpus (this session): (1) White's significance
// correlated most strongly with actual held-out forecast failure
// (-0.183, vs Breusch-Pagan's -0.058 and Goldfeld-Quandt's +0.021 — the
// wrong direction), and (2) White was also the most outlier-resistant of
// the three (47% of its flags evaporate after removing MAD-outliers, vs
// 71% for Breusch-Pagan and 88% for Goldfeld-Quandt — Goldfeld-Quandt in
// particular is fragile because it compares two halves' variance sums
// directly, so one bad point in either half can dominate it).
function whiteTest(xs, residuals) {
  const n = residuals.length;
  if (n < 8) return null;
  // R^2 of a regression on [1, x, x^2] is the same for any straight-line rescaling of x (same column
  // space), so centring and scaling x to [-1, 1] changes nothing in exact arithmetic. It only keeps the
  // normal equations well conditioned: with raw x near 1e6 or more the old version drifted (LM 11.55 -> 11.38,
  // false alarms 7.0% -> 2.8% at an offset of 1e6). The squared residuals are scaled to mean 1 for the same reason.
  let lo = Infinity, hi = -Infinity;
  for (const x of xs) { if (x < lo) lo = x; if (x > hi) hi = x; }
  const mid = (lo + hi) / 2, half = (hi - lo) / 2 || 1;
  const X = xs.map(x => { const z = (x - mid) / half; return [z, z * z]; });
  const meanSq = residuals.reduce((a, e) => a + e * e, 0) / n;
  if (!(meanSq > 0)) return { LM: 0, pValue: 1 }; // exactly zero residuals: nothing to test
  const y = residuals.map(e => (e * e) / meanSq);
  let fit;
  try { fit = fitMultiLinear(X, y); } catch (e) { return null; }
  const LM = n * Math.max(0, fit.r2);
  return { LM, pValue: 1 - chiSquareCDFSimple(LM, 2) };
}

// Residuals with positive serial dependence break both the normality test and the
// spread test: the tests assume independent residuals, so persistent noise makes them
// cry wolf (simulation, normal noise with phi 0.9, n=150: Shapiro-Wilk rejects 34%,
// White 62%, ideal 5%). Fix: when the lag-1 autocorrelation is clearly positive
// (above 2/sqrt(n)), remove it first (e_t - phi*e_{t-1}, phi from the same residuals)
// and test the result. Otherwise the plain residuals are tested. With that, the false
// alarm rate is about 5% at phi 0, 0.5 and 0.9, and power on non-normal innovations
// rises (skewed, phi 0.9, n=60: 31% -> 95%). For spread, the one-term Koenker test
// (n*R^2 of e^2 on x, chi-square 1) replaces White's x and x^2, which wastes a degree
// of freedom on a monotone drift and had less power (n=60 t3 noise, drift k=2:
// 61% vs 76% before whitening). Rows must be in x order for the whitening to make sense.
function whitenResiduals(xs, residuals) {
  const n = residuals.length;
  if (n < 8) return { xs, residuals, whitened: false, phi: 0 };
  let a = 0, b = 0, c = 0;
  for (let i = 1; i < n; i++) { a += residuals[i] * residuals[i - 1]; b += residuals[i - 1] * residuals[i - 1]; }
  for (let i = 0; i < n; i++) c += residuals[i] * residuals[i];
  if (!(b > 0) || !(c > 0) || a / c <= 2 / Math.sqrt(n)) return { xs, residuals, whitened: false, phi: 0 };
  const phi = Math.max(-0.95, Math.min(0.97, a / b));
  return { xs: xs.slice(1), residuals: residuals.slice(1).map((v, i) => v - phi * residuals[i]), whitened: true, phi };
}

function orderByX(xs, residuals) {
  const asc = xs.every((v, i) => i === 0 || xs[i - 1] <= v);
  if (asc) return { xs, residuals };
  const ord = xs.map((_, i) => i).sort((p, q) => xs[p] - xs[q]);
  return { xs: ord.map(i => xs[i]), residuals: ord.map(i => residuals[i]) };
}

function shapiroWilkWhitenedTest(xs, residuals) {
  const o = orderByX(xs, residuals);
  const w = whitenResiduals(o.xs, o.residuals);
  const sw = shapiroWilkTest(w.residuals);
  return sw ? { ...sw, whitened: w.whitened, phi: w.phi } : null;
}

function spreadTest(xs, residuals) {
  const o = orderByX(xs, residuals);
  const w = whitenResiduals(o.xs, o.residuals);
  const n = w.residuals.length;
  if (n < 8) return null;
  const y = w.residuals.map(e => e * e);
  const mx = w.xs.reduce((s, v) => s + v, 0) / n, my = y.reduce((s, v) => s + v, 0) / n;
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) { sxy += (w.xs[i] - mx) * (y[i] - my); sxx += (w.xs[i] - mx) ** 2; syy += (y[i] - my) ** 2; }
  if (!(sxx > 0) || !(syy > 0)) return { LM: 0, pValue: 1, whitened: w.whitened, phi: w.phi };
  const LM = n * (sxy * sxy) / (sxx * syy);
  return { LM, pValue: 1 - chiSquareCDFSimple(LM, 1), whitened: w.whitened, phi: w.phi };
}

// --- Error-distribution selection for residuals: every BIC/marginal-
// likelihood comparison elsewhere in this project (and any future
// Laplace-approximation CI work) implicitly assumes Gaussian errors. This
// corpus's own Anderson-Darling results show the majority of datasets are
// NOT normal (tail-driven departures), so that assumption is worth
// checking per-fit rather than taken for granted. The candidate error distributions
// (Gaussian, Laplace, Student-t, and Cauchy further down) are fit by exact or near-exact maximum likelihood
// and compared by BIC (penalizes the heavier models' extra parameters,
// appropriate for "which distribution really explains this data" rather
// than "which fits best no matter how many knobs it has").
//
// Gaussian: MLE variance = mean(r^2), 1 parameter (sigma).
function gaussianErrorFit(residuals) {
  const n = residuals.length;
  const sigma2 = residuals.reduce((s, r) => s + r * r, 0) / n;
  if (sigma2 <= 0) return null;
  const logLik = residuals.reduce((s, r) => s - 0.5 * Math.log(2 * Math.PI * sigma2) - (r * r) / (2 * sigma2), 0);
  return { name: 'Gaussian', k: 1, logLik, params: { sigma: Math.sqrt(sigma2) } };
}

// Laplace (double-exponential): MLE scale b = mean(|r|), 1 parameter. Fatter
// tails than Gaussian, thinner than a very heavy-tailed Student-t — the
// natural "slightly heavy-tailed" alternative.
function laplaceErrorFit(residuals) {
  const n = residuals.length;
  const b = residuals.reduce((s, r) => s + Math.abs(r), 0) / n;
  if (b <= 0) return null;
  const logLik = residuals.reduce((s, r) => s - Math.log(2 * b) - Math.abs(r) / b, 0);
  return { name: 'Laplace', k: 1, logLik, params: { b } };
}

// Student-t: 2 parameters (scale, degrees of freedom nu — lower nu = heavier
// tails, nu->Infinity recovers Gaussian). No closed-form MLE for either
// parameter jointly, so this profiles over a fixed grid of nu (the values
// practically distinguishable from each other and from Gaussian) and, for
// each candidate nu, finds the MLE scale by a short EM iteration (the
// standard approach for a t-distribution's scale: treat each residual as
// Normal with its own latent precision-weight, alternate estimating the
// weights and re-estimating the scale — converges in a handful of steps).
const STUDENT_T_DF_GRID = [2, 3, 4, 5, 7, 10, 20, 30, 50];
function studentTErrorFit(residuals) {
  const n = residuals.length;
  const initVar = residuals.reduce((s, r) => s + r * r, 0) / n;
  if (initVar <= 0) return null;
  let best = null;
  for (const nu of STUDENT_T_DF_GRID) {
    let sigma2 = initVar;
    for (let iter = 0; iter < 15; iter++) {
      let wSum = 0, wr2Sum = 0;
      for (const r of residuals) {
        const w = (nu + 1) / (nu + (r * r) / sigma2);
        wSum += w; wr2Sum += w * r * r;
      }
      const nextSigma2 = wr2Sum / n;
      if (!isFinite(nextSigma2) || nextSigma2 <= 0) break;
      sigma2 = nextSigma2;
    }
    const logConst = logGamma((nu + 1) / 2) - logGamma(nu / 2) - 0.5 * Math.log(nu * Math.PI * sigma2);
    const logLik = residuals.reduce((s, r) => s + logConst - ((nu + 1) / 2) * Math.log(1 + (r * r) / (nu * sigma2)), 0);
    if (!best || logLik > best.logLik) best = { name: 'Student-t', k: 2, logLik, params: { sigma: Math.sqrt(sigma2), nu } };
  }
  return best;
}

// Cauchy: 1 parameter (scale gamma). No closed-form MLE, but its
// log-likelihood is well-behaved/unimodal in gamma over a sane search
// range, so golden-section search finds the maximum directly. Much
// heavier tails than Student-t even at low nu — the right alternative
// when a handful of residuals are wildly larger than the rest and no
// amount of extra Student-t degrees-of-freedom flexibility captures it.
// Validated via bootstrap against this project's own real-data corpus
// (backward_elimination_bootstrap-style corpus resampling): adding Cauchy
// as a candidate cuts the average distance between the chosen and true
// error distribution roughly in half on truly Cauchy-shaped data, with
// zero measurable cost on Gaussian/Laplace/Student-t data.
function cauchyErrorFit(residuals) {
  const n = residuals.length;
  const scaleGuess = residuals.reduce((s, r) => s + Math.abs(r), 0) / n;
  if (scaleGuess <= 0) return null;
  const ll = gamma => residuals.reduce((acc, r) => acc - Math.log(Math.PI * gamma * (1 + (r / gamma) ** 2)), 0);
  let lo = scaleGuess * 0.05, hi = scaleGuess * 5;
  const gr = (Math.sqrt(5) - 1) / 2;
  let c = hi - gr * (hi - lo), d = lo + gr * (hi - lo);
  for (let iter = 0; iter < 60; iter++) {
    if (ll(c) < ll(d)) { lo = c; c = d; d = lo + gr * (hi - lo); } else { hi = d; d = c; c = hi - gr * (hi - lo); }
  }
  const gamma = (lo + hi) / 2;
  if (!isFinite(gamma) || gamma <= 0) return null;
  return { name: 'Cauchy', k: 1, logLik: ll(gamma), params: { gamma } };
}

// Compares all four by BIC (k*ln(n) - 2*logLik, lower is better) — BIC
// over AIC here because the question is "which distribution is really
// generating this", a model-identification question BIC is designed for,
// not "which predicts best" (AIC's usual framing). A difference of 2-6 is
// "positive" evidence, 6-10 "strong", >10 "very strong" (standard BIC
// evidence-strength bands) for whichever model has the lower score.
function chooseErrorDistribution(residuals) {
  const n = residuals.length;
  if (n < 8) return null;
  const candidates = [gaussianErrorFit(residuals), laplaceErrorFit(residuals), studentTErrorFit(residuals), cauchyErrorFit(residuals)]
    .filter(Boolean)
    .map(c => ({ ...c, bic: c.k * Math.log(n) - 2 * c.logLik }));
  if (!candidates.length) return null;
  candidates.sort((a, b) => a.bic - b.bic);
  const best = candidates[0];
  const gaussian = candidates.find(c => c.name === 'Gaussian');
  return { candidates, best, deltaBICvsGaussian: gaussian ? gaussian.bic - best.bic : 0 };
}

// Standard normal quantile (Acklam's rational approximation) — same
// algorithm as studentTInverseNormalApprox above, duplicated here rather
// than reused across that function's unrelated name, for a general-purpose
// outlier-bound use (see errorDistributionOutlierBounds below).
function standardNormalQuantile(p) {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  const a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
  const b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
  const c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
  const d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
  const plow = 0.02425, phigh = 1 - plow;
  let q, r;
  if (p < plow) { q = Math.sqrt(-2 * Math.log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
  if (p <= phigh) { q = p - 0.5; r = q * q; return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1); }
  q = Math.sqrt(-2 * Math.log(1 - p));
  return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
}

// Gives the outlier cutoffs (in RESIDUAL units, i.e. relative to whatever
// center the caller subtracted out) implied by whichever error distribution
// chooseErrorDistribution finds best-supported for these residuals --
// Gaussian, Laplace, or Student-t (a Cauchy pick returns null, or { unsupported } with explain: true) -- instead of a fixed-multiplier rule
// like Tukey's 1.5*IQR. Each one has a real, known tail, so the cutoff is
// just that distribution's own quantile at a chosen tail probability.
//
// tailProb=0.003483 (per side, ~0.6966% combined) is deliberately the
// GAUSSIAN-EQUIVALENT rate of Tukey's classic 1.5*IQR fence (that rule's
// well-known false-flag rate on genuinely normal data) -- so when the
// data really is Gaussian, this reproduces Tukey's own flag rate almost
// exactly, and the two methods only diverge (correctly) when the data's
// real shape isn't Gaussian: a heavier-tailed Student-t or Laplace fit
// automatically widens the cutoff (fewer false flags on data that's
// naturally prone to extreme-looking points), without hand-tuning a
// separate multiplier per shape.
//
// FITS ROBUSTLY, not on the raw residuals directly: a plain MLE fit is
// fooled by the very outliers it's supposed to catch (confirmed directly —
// a single gross outlier widens the fitted Student-t's scale enough to
// swallow itself, matching the classic "masking" failure mode of
// likelihood-based outlier detection). Fix: pre-trim with a preliminary
// Tukey 1.5*IQR fence first, fit the distribution on what's LEFT, then use
// that distribution's own tail quantile as the real cutoff — same
// trim-then-estimate discipline every other robust method in this project
// already follows (Least Trimmed Squares, Huber, Tukey biweight...), not
// a one-off exception for this feature.
function errorDistributionOutlierBounds(residuals, { tailProb = 0.003483, explain = false } = {}) {
  const sorted = [...residuals].sort((a, b) => a - b);
  const quantileOfSorted = q => {
    const idx = q * (sorted.length - 1);
    const lo = Math.floor(idx), hi = Math.ceil(idx);
    return lo === hi ? sorted[lo] : sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
  };
  const q1 = quantileOfSorted(0.25), q3 = quantileOfSorted(0.75);
  const iqr = q3 - q1;
  const loFence = q1 - 1.5 * iqr, hiFence = q3 + 1.5 * iqr;
  const trimmed = residuals.filter(r => r >= loFence && r <= hiFence);

  const chosen = chooseErrorDistribution(trimmed);
  if (!chosen) return null; // too few points left after trimming (or too few to begin with) to tell distributions apart
  const { best } = chosen;
  let lower, upper;
  if (best.name === 'Gaussian') {
    const { sigma } = best.params;
    lower = sigma * standardNormalQuantile(tailProb);
    upper = sigma * standardNormalQuantile(1 - tailProb);
  } else if (best.name === 'Laplace') {
    // Laplace(0,b) CDF is piecewise-exponential -- closed-form inverse, no
    // special function needed: F(x)=0.5*e^(x/b) for x<0, 1-0.5*e^(-x/b) for x>=0.
    const { b } = best.params;
    lower = b * Math.log(2 * tailProb);
    upper = -b * Math.log(2 * tailProb);
  } else if (best.name === 'Student-t') {
    const { sigma, nu } = best.params;
    lower = sigma * studentTInverseCDF(tailProb, nu);
    upper = sigma * studentTInverseCDF(1 - tailProb, nu);
  } else {
    return explain ? { unsupported: best.name } : null; // Cauchy: tails too wide to give a useful cutoff
  }
  return { lower, upper, distributionName: best.name };
}

// Purely informational: describes the residuals' actual shape. Checked
// twice whether this should feed into anything else in the pipeline
// (error_dist_ci_realdata_check.js: no measurable effect on CI width vs. a
// bootstrap reference; a since-removed spike-and-slab BIC-threading
// experiment: no measurable effect on model-selection either, once a
// formula-artifact confound was controlled for) — both came back negative,
// so this is reported for awareness only, not as a flag that something
// downstream needs correcting.
function formatErrorDistributionReport(result) {
  if (!result) return '';
  const { best, deltaBICvsGaussian } = result;
  if (best.name === 'Gaussian' || deltaBICvsGaussian < 2) {
    return `\n      Error distribution check: Gaussian is still the best (or no other candidate clearly beats it, ΔBIC=${deltaBICvsGaussian.toFixed(1)}).`;
  }
  const strength = deltaBICvsGaussian > 10 ? 'very strong' : deltaBICvsGaussian > 6 ? 'strong' : 'positive';
  const paramDesc = best.name === 'Student-t' ? ` (df=${best.params.nu}, heavier tails than Gaussian)` : '';
  // Worded to stay accurate whether this check is running on the original
  // fit's residuals OR an already-switched robust refit's residuals (this
  // function is called again, unconditionally, on whatever the FINAL
  // displayed fit turns out to be) — never claims a refit "was kept as-is"
  // or "wasn't tried", since by the time this prints, that decision is
  // already made elsewhere and may have gone either way. No specific bar
  // number is quoted here (unlike earlier versions of this message) since
  // this function doesn't know which model family produced these residuals
  // — polynomial, exponential, power, and logarithmic each use their OWN
  // bootstrap-confirmed bar (see ROBUST_REFIT_DELTA_BIC_THRESHOLD and
  // ROBUST_REFIT_LOGLINEAR_THRESHOLDS), and citing the wrong one here
  // would be actively misleading.
  return `\n      Error distribution check: ${best.name}${paramDesc} fits these residuals better than Gaussian` +
         ` (ΔBIC=${deltaBICvsGaussian.toFixed(1)}, ${strength} evidence).`;
}

// Robust refit gate: only engage a reweighted (IRLS) refit instead of plain
// OLS when the error-distribution evidence is at least this strong. The
// number itself — not just the idea of a threshold — comes from a direct
// bootstrap optimization (error_dist_refit_threshold_test.js): a synthetic
// ground-truth test (1500 trials spanning Gaussian, pure Laplace/Student-t,
// and symmetric/skewed outlier contamination at varying severity) found the
// threshold that minimizes parameter error bootstraps to ΔBIC=40 (95% CI
// 40-130), and confirmed that tightening further (up to +30%, ΔBIC~52)
// keeps the benefit intact while triggering less often. 45 sits inside that
// confirmed-safe range. Below this bar, refitting measurably does NOT help
// on average (the same test found near-zero or occasionally negative effect
// for weak evidence, e.g. pure heavy-tailed-but-not-contaminated noise) —
// so this is deliberately a high bar, not "any non-Gaussian flag".
//
// CHANGED to a flat 2 (was 14) for EVERY robust-refit gate below (polynomial, log-linear x3, multi-exponential,
// proportional). The 45 / 95 / 145 / 110 / 70 / 70 values above and below were tuned for "among the cases
// that fire, does the refit typically help" (conditional median), which rewards firing rarely. Re-tested on
// what a user sees -- PREDICTION accuracy vs the true curve, on a 70% clean / 20% smooth heavy-tailed
// (Laplace, t3, t5) / 10% outlier-contaminated mixture, n = 15..400 (error_dist_prediction_*_test.js,
// error_dist_lowcutoff_heavytail_test.js): a lower cutoff gave lower prediction error in every family and
// nearly every size (e.g. power gate at 60 rows: error x0.98 of plain OLS at 145 -> x0.15 at 20 -> x0.13 at
// 14), with no harm on clean data at 14 and no harm on smooth heavy tails. Among 14 / 15 / 16, 14 was best in
// every family (pooled MSE ~0.6% lower than 15, ~1.3% lower than 16, intervals exclude 0). Lower still (10)
// was slightly better for most families but worse for proportional at mid sizes, so 14 is the flat
// compromise. Real data (48 datasets, linear gate) is thin: few datasets get refit (14 flag non-Gaussian,
// ~3 refit at this level) and held-out R² gains come mostly from one dataset ("Cash and Domestic Stock",
// 0.37 -> 0.99); a seasonal dataset ("Average high and low temperature by day") is HURT by a robust refit
// of a power / logarithmic fit (R² -0.28 -> -1.01 / -0.06 -> -0.38), a known cost of the lower cutoff.
// The criterion itself (BIC vs AIC / AICc / log-likelihood) was also tested and made no difference once
// cutoffs were matched. Old per-family values are kept in comments for reference.
// FINAL RULE (by the space the residuals live in): fits whose residuals are in the log scale
// (exponential, power, multi-exponential) use a flat 2; fits whose residuals are in raw y
// (polynomial, proportional, logarithmic) use max(14, n/4). Raw-value fits at 20-30 rows paid ~6-7% on
// "clean" (multiplicative-noise) data at a flat 2, with nearly the same mixture benefit at 14.
const ROBUST_REFIT_FLAT_DELTA_BIC = 2;
const ROBUST_REFIT_RAW_MIN_DELTA_BIC = 14;
function robustRefitRawThreshold(n) { return Math.max(ROBUST_REFIT_RAW_MIN_DELTA_BIC, n / 4); }
const ROBUST_REFIT_DELTA_BIC_THRESHOLD = ROBUST_REFIT_FLAT_DELTA_BIC;   // legacy name; polynomial gate now uses robustRefitRawThreshold(n)

// Same idea, separately bootstrapped for the log-linear family
// (exponential, power, logarithmic — see maybeRobustRefitLogLinear below).
// A first pass POOLED all three log-linear types into one sweep and found
// ΔBIC=100 optimal (120 at +20%) — but splitting the same 2700-trial sweep
// BY FAMILY (error_dist_refit_loglinear_threshold_test.js's per-family
// breakdown) showed the pooled number was hiding real, substantial
// differences between families, not just noise:
//   - exponential: optimal 80 (95% CI 60-80), confirmed positive through
//     +30% (104)
//   - power: optimal 130 (95% CI 130-160), confirmed positive through
//     +30% (169) — needs 62% MORE evidence than exponential before a
//     refit reliably helps, plausibly because its double-log (ln x, ln y)
//     transform compounds residual scale differently than a single ln(y)
//     transform does
//   - logarithmic: optimal 100 (95% CI 40-130, wide), but the confirmed
//     effect actually BREAKS at +30% (130): the CI crosses zero
//     (-10.0 to +0.76) — a narrower safety margin than the other two
// (History.) The old per-family values sat between each family's own optimum and its
// confirmed-safe tightened value, same placement logic as the polynomial
// gate's 45 (between optimal 40 and safe-tightened 48-52). Today: exponential and power use the flat 2;
// logarithmic uses robustRefitRawThreshold(n), so its entry below is not read.
const ROBUST_REFIT_LOGLINEAR_THRESHOLDS = {
  exponential: ROBUST_REFIT_FLAT_DELTA_BIC,   // was 95 (optimal 80, confirmed-safe through 104)
  power: ROBUST_REFIT_FLAT_DELTA_BIC,         // was 145 (optimal 130, confirmed-safe through 169)
  logarithmic: ROBUST_REFIT_FLAT_DELTA_BIC,   // was 110 (optimal 100, but stays clear of the 130 breakdown point)
};

// IRLS (iteratively reweighted least squares) refit of a polynomial fit,
// reusing fitPolynomial's existing `weights` parameter rather than any new
// fitting machinery — each iteration computes residuals from the current
// fit, derives new weights from them (down-weighting whatever the detected
// distribution says should carry less influence), and refits. Only
// validated for simple lines (degree 1) in the synthetic/real-data tests
// this threshold came from; applying it to higher-degree polynomials
// reuses the same mechanism but hasn't been separately re-validated at
// those degrees.
function fitRobustPolynomial(xs, ys, degree, distName, nu, iterations = 20) {
  // Cauchy IS a Student-t with 1 degree of freedom. chooseErrorDistribution can
  // pick it, but this loop only knows Laplace and Student-t -- without this a
  // Cauchy pick left nu=null and sigma2 uninitialized, so every weight (and
  // so every refit coefficient) came out NaN.
  if (distName === 'Cauchy') { distName = 'Student-t'; nu = 1; }
  let fit = fitPolynomial(xs, ys, degree);
  let sigma2 = null;
  if (distName === 'Student-t') {
    const r0 = xs.map((x, i) => ys[i] - fit.predict(x));
    sigma2 = r0.reduce((s, v) => s + v * v, 0) / xs.length;
    if (sigma2 <= 0) return fit;
  }
  for (let iter = 0; iter < iterations; iter++) {
    const residuals = xs.map((x, i) => ys[i] - fit.predict(x));
    let weights;
    if (distName === 'Laplace') {
      const scale = Math.max(1e-6, residuals.reduce((s, r) => s + Math.abs(r), 0) / xs.length * 0.05);
      weights = residuals.map(r => 1 / Math.max(Math.abs(r), scale));
    } else {
      weights = residuals.map(r => (nu + 1) / (nu * sigma2 + r * r));
    }
    let next;
    try { next = fitPolynomial(xs, ys, degree, weights); } catch (e) { break; }
    fit = next;
    if (distName === 'Student-t') {
      const newResiduals = xs.map((x, i) => ys[i] - fit.predict(x));
      const wSum = weights.reduce((s, v) => s + v, 0);
      const newSigma2 = newResiduals.reduce((s, r, i) => s + weights[i] * r * r, 0) / wSum;
      if (newSigma2 > 0) sigma2 = newSigma2;
    }
  }
  return fit;
}

// The actual gate: runs chooseErrorDistribution on a plain fit's residuals
// and, only past the bar (see `bar` below), returns a robust refit
// instead. Returns the ORIGINAL fit unchanged (switched: false) otherwise —
// callers always get something usable back. `degree` must be the plain
// fit's own polynomial degree (fitPolynomial/runRegression already expose
// this as `fit.degree`).
// Small straight-line fits use a much lower bar (ROBUST_REFIT_SMALL_LINE_DELTA_BIC): the usual max(14, n/4) bar almost
// never fires below ~60 rows, so a few outliers drag a short OLS line. Held-out backtest on 373 real series (fit on 70%,
// score the last 30%, mean R2 change vs the previous gate, floored at -1): bar 2 for lines with n < 60 gave +0.0061 on all
// datasets [0.001, 0.015] and +0.0020 on data.txt alone [0.000, 0.006] (8 series changed, 7 better / 1 worse); simulation
// (n = 20, 5% outliers): error vs OLS 0.39 instead of 0.93, and 1.00-1.02 on clean Gaussian data. Quadratic and higher
// degrees keep the old bar: a looser bar lost 0.01 there.
const ROBUST_REFIT_SMALL_LINE_DELTA_BIC = 2, ROBUST_REFIT_SMALL_LINE_MAX_N = 60;
function maybeRobustRefit(fit, xs, ys, degree) {
  if (xs.length < 8) return { fit, switched: false };
  const bar = (degree === 1 && xs.length < ROBUST_REFIT_SMALL_LINE_MAX_N) ? ROBUST_REFIT_SMALL_LINE_DELTA_BIC : robustRefitRawThreshold(xs.length);
  const residuals = xs.map((x, i) => ys[i] - fit.predict(x));
  const errDist = chooseErrorDistribution(residuals);
  if (!errDist || errDist.best.name === 'Gaussian' || errDist.deltaBICvsGaussian < bar) {
    return { fit, switched: false };
  }
  const nu = errDist.best.name === 'Student-t' ? errDist.best.params.nu : null;
  const refit = fitRobustPolynomial(xs, ys, degree, errDist.best.name, nu);
  const method = errDist.best.name === 'Laplace' ? 'L1 (least-absolute-deviations) IRLS' : errDist.best.name === 'Cauchy' ? 'Cauchy (Student-t, df=1) IRLS' : 'Student-t IRLS';
  return {
    fit: refit,
    switched: true,
    reason: `${errDist.best.name} errors detected (ΔBIC=${errDist.deltaBICvsGaussian.toFixed(1)} vs Gaussian, >= the ${bar.toFixed(0)}-point bar${bar === ROBUST_REFIT_SMALL_LINE_DELTA_BIC ? ' for short straight-line fits' : ' confirmed by bootstrap'}) — refit via ${method} instead of OLS`,
  };
}

// Robust refit for the log-linear family (exponential, power, logarithmic)
// — fitExponential/fitPower/fitLogarithmic are all secretly just
// fitPolynomial on a TRANSFORMED (x, y) pair (see each function's own
// comment), so the error-distribution detection and IRLS reweighting both
// need to happen in that SAME transformed space, not the original (x, y)
// scale. Fixing this was the point: an earlier version of this gate (see
// error_dist_refit_other_types_test.js) computed weights from
// ORIGINAL-scale residuals and fed them into fitPower's underlying
// ln(x)/ln(y) fit — a real mismatch, confirmed to actively HURT the power
// fit even on clean Gaussian data (CI 0.078 to 0.109, entirely harmful).
// Detecting and reweighting in the correct transformed space fixes the
// mismatch at its root, rather than patching around it.
//
// Each entry: toX/toY transform the original (x, y) into the space the
// underlying line fit actually runs in; fromLineFit converts that line
// fit's {coeffs} back into this model's own {a, b, predict, type}
// shape — one each, matching exactly how fitExponential/fitPower/
// fitLogarithmic build their own return values.
const LOG_LINEAR_TRANSFORMS = {
  exponential: {
    toX: x => x, toY: y => Math.log(y),
    fromLineFit: lineFit => {
      const a = Math.exp(lineFit.coeffs[0]), b = lineFit.coeffs[1];
      return { type: 'exponential', a, b, predict: x => a * Math.exp(b * x) };
    },
  },
  power: {
    toX: x => Math.log(x), toY: y => Math.log(y),
    fromLineFit: lineFit => {
      const a = Math.exp(lineFit.coeffs[0]), b = lineFit.coeffs[1];
      return { type: 'power', a, b, predict: x => a * Math.pow(x, b) };
    },
  },
  logarithmic: {
    toX: x => Math.log(x), toY: y => y,
    fromLineFit: lineFit => {
      const b = lineFit.coeffs[0], a = lineFit.coeffs[1];
      return { type: 'logarithmic', a, b, predict: x => a * Math.log(x) + b };
    },
  },
};

function maybeRobustRefitLogLinear(fit, xs, ys, kind) {
  if (xs.length < 8) return { fit, switched: false };
  const transform = LOG_LINEAR_TRANSFORMS[kind];
  const threshold = kind === 'logarithmic' ? robustRefitRawThreshold(xs.length) : ROBUST_REFIT_LOGLINEAR_THRESHOLDS[kind];
  if (!transform || threshold === undefined) return { fit, switched: false };
  // Transformed-space residual: toY(y) - toY(predict(x)), the space the
  // underlying line fit (and hence any Gaussian/Laplace/Student-t
  // assumption about its errors) actually operates in.
  const transformedResiduals = xs.map((x, i) => transform.toY(ys[i]) - transform.toY(fit.predict(x)));
  const errDist = chooseErrorDistribution(transformedResiduals);
  if (!errDist || errDist.best.name === 'Gaussian' || errDist.deltaBICvsGaussian < threshold) {
    return { fit, switched: false };
  }
  const nu = errDist.best.name === 'Student-t' ? errDist.best.params.nu : null;
  // fitLogarithmic shifts X by `shift` when the data has values at or below
  // 0 (ln needs x+shift > 0); the refit has to apply the same shift, or ln
  // of a non-positive x comes out NaN and the new predict() loses it.
  const shift = kind === 'logarithmic' ? (fit.shift || 0) : 0;
  const txs = xs.map(x => transform.toX(x + shift)), tys = ys.map(transform.toY);
  const lineFit = fitRobustPolynomial(txs, tys, 1, errDist.best.name, nu);
  const refit = transform.fromLineFit(lineFit);
  if (kind === 'logarithmic') {
    refit.shift = shift;
    if (shift) { const { a, b } = refit; refit.predict = x => a * Math.log(x + shift) + b; }
  }
  refit.r2 = computeR2(xs, ys, refit.predict); // report R^2 on the ORIGINAL scale, same convention as the plain fit
  const method = errDist.best.name === 'Laplace' ? 'L1 (least-absolute-deviations) IRLS' : errDist.best.name === 'Cauchy' ? 'Cauchy (Student-t, df=1) IRLS' : 'Student-t IRLS';
  return {
    fit: refit,
    switched: true,
    reason: `${errDist.best.name} errors detected in the fit's natural (transformed) scale (ΔBIC=${errDist.deltaBICvsGaussian.toFixed(1)} vs Gaussian, >= this fit type's own ${threshold}-point bar) — refit via ${method} instead of OLS`,
  };
}

// Robust refit for fitMultiExponential — same IRLS-in-the-natural-log-space
// idea as maybeRobustRefitLogLinear, generalized to multiple predictors by
// reusing fitMultiLinear's own `weights` parameter instead of
// fitPolynomial's. Separately bootstrapped (error_dist_refit_multiexp_threshold_test.js,
// 900 synthetic trials, a contamination-severity sweep with 2 predictors):
// optimal ΔBIC=60 (95% CI 60-80), confirmed net-positive through +30%
// (78). (History: the bar was 70 then; it is now the flat 2.)
const ROBUST_REFIT_MULTIEXP_DELTA_BIC_THRESHOLD = ROBUST_REFIT_FLAT_DELTA_BIC;   // was 70

function fitRobustMultiLinear(X, y, distName, nu, iterations = 20) {
  // Cauchy IS a Student-t with 1 degree of freedom. chooseErrorDistribution can
  // pick it, but this loop only knows Laplace and Student-t -- without this a
  // Cauchy pick left nu=null and sigma2 uninitialized, so every weight (and
  // so every refit coefficient) came out NaN.
  if (distName === 'Cauchy') { distName = 'Student-t'; nu = 1; }
  let fit = fitMultiLinear(X, y);
  let sigma2 = null;
  if (distName === 'Student-t') {
    const r0 = X.map((row, i) => y[i] - fit.predict(row));
    sigma2 = r0.reduce((s, v) => s + v * v, 0) / X.length;
    if (sigma2 <= 0) return fit;
  }
  for (let iter = 0; iter < iterations; iter++) {
    const residuals = X.map((row, i) => y[i] - fit.predict(row));
    let weights;
    if (distName === 'Laplace') {
      const scale = Math.max(1e-6, residuals.reduce((s, r) => s + Math.abs(r), 0) / X.length * 0.05);
      weights = residuals.map(r => 1 / Math.max(Math.abs(r), scale));
    } else {
      weights = residuals.map(r => (nu + 1) / (nu * sigma2 + r * r));
    }
    let next;
    try { next = fitMultiLinear(X, y, weights); } catch (e) { break; }
    fit = next;
    if (distName === 'Student-t') {
      const newResiduals = X.map((row, i) => y[i] - fit.predict(row));
      const wSum = weights.reduce((s, v) => s + v, 0);
      const newSigma2 = newResiduals.reduce((s, r, i) => s + weights[i] * r * r, 0) / wSum;
      if (newSigma2 > 0) sigma2 = newSigma2;
    }
  }
  return fit;
}

function maybeRobustRefitMultiExponential(fit, X, y) {
  if (X.length < 8) return { fit, switched: false };
  const transformedResiduals = X.map((row, i) => Math.log(y[i]) - Math.log(fit.predict(row)));
  const errDist = chooseErrorDistribution(transformedResiduals);
  if (!errDist || errDist.best.name === 'Gaussian' || errDist.deltaBICvsGaussian < ROBUST_REFIT_MULTIEXP_DELTA_BIC_THRESHOLD) {
    return { fit, switched: false };
  }
  const nu = errDist.best.name === 'Student-t' ? errDist.best.params.nu : null;
  const lineFit = fitRobustMultiLinear(X, y.map(Math.log), errDist.best.name, nu);
  const a = Math.exp(lineFit.intercept);
  const coeffs = lineFit.coeffs;
  const refit = { type: 'multi-exponential', a, coeffs, predict: xRow => a * Math.exp(xRow.reduce((s, v, j) => s + v * coeffs[j], 0)) };
  refit.r2 = computeR2Multi(X, y, refit.predict);
  const method = errDist.best.name === 'Laplace' ? 'L1 (least-absolute-deviations) IRLS' : errDist.best.name === 'Cauchy' ? 'Cauchy (Student-t, df=1) IRLS' : 'Student-t IRLS';
  return {
    fit: refit,
    switched: true,
    reason: `${errDist.best.name} errors detected in the fit's natural (log) scale (ΔBIC=${errDist.deltaBICvsGaussian.toFixed(1)} vs Gaussian, >= the ${ROBUST_REFIT_MULTIEXP_DELTA_BIC_THRESHOLD}-point bar) — refit via ${method} instead of OLS`,
  };
}

// Robust refit for fitProportional (y = a*x, no intercept) — no log
// transform or multi-predictor generalization needed here, so this is the
// simplest of the gates: IRLS directly reusing fitProportional's own
// `weights` parameter on the original scale. Separately bootstrapped
// (error_dist_refit_proportional_threshold_test.js, 900 synthetic trials):
// (History.) Optimal ΔBIC=60 (95% CI 26-130, wider than the other gates' but still
// confirmed net-positive through +30%, 78). 70 sits between the optimum
// and that confirmed-safe range. Today maybeRobustRefitProportional uses robustRefitRawThreshold(n),
// so the constant below is not read.
const ROBUST_REFIT_PROPORTIONAL_DELTA_BIC_THRESHOLD = ROBUST_REFIT_FLAT_DELTA_BIC;   // was 70

function fitRobustProportional(xs, ys, distName, nu, iterations = 20) {
  // Cauchy IS a Student-t with 1 degree of freedom. chooseErrorDistribution can
  // pick it, but this loop only knows Laplace and Student-t -- without this a
  // Cauchy pick left nu=null and sigma2 uninitialized, so every weight (and
  // so every refit coefficient) came out NaN.
  if (distName === 'Cauchy') { distName = 'Student-t'; nu = 1; }
  let fit = fitProportional(xs, ys);
  let sigma2 = null;
  if (distName === 'Student-t') {
    const r0 = xs.map((x, i) => ys[i] - fit.predict(x));
    sigma2 = r0.reduce((s, v) => s + v * v, 0) / xs.length;
    if (sigma2 <= 0) return fit;
  }
  for (let iter = 0; iter < iterations; iter++) {
    const residuals = xs.map((x, i) => ys[i] - fit.predict(x));
    let weights;
    if (distName === 'Laplace') {
      const scale = Math.max(1e-6, residuals.reduce((s, r) => s + Math.abs(r), 0) / xs.length * 0.05);
      weights = residuals.map(r => 1 / Math.max(Math.abs(r), scale));
    } else {
      weights = residuals.map(r => (nu + 1) / (nu * sigma2 + r * r));
    }
    let next;
    try { next = fitProportional(xs, ys, weights); } catch (e) { break; }
    fit = next;
    if (distName === 'Student-t') {
      const newResiduals = xs.map((x, i) => ys[i] - fit.predict(x));
      const wSum = weights.reduce((s, v) => s + v, 0);
      const newSigma2 = newResiduals.reduce((s, r, i) => s + weights[i] * r * r, 0) / wSum;
      if (newSigma2 > 0) sigma2 = newSigma2;
    }
  }
  return fit;
}

function maybeRobustRefitProportional(fit, xs, ys) {
  if (xs.length < 8) return { fit, switched: false };
  const residuals = xs.map((x, i) => ys[i] - fit.predict(x));
  const errDist = chooseErrorDistribution(residuals);
  if (!errDist || errDist.best.name === 'Gaussian' || errDist.deltaBICvsGaussian < robustRefitRawThreshold(xs.length)) {
    return { fit, switched: false };
  }
  const nu = errDist.best.name === 'Student-t' ? errDist.best.params.nu : null;
  const refit = fitRobustProportional(xs, ys, errDist.best.name, nu);
  const method = errDist.best.name === 'Laplace' ? 'L1 (least-absolute-deviations) IRLS' : errDist.best.name === 'Cauchy' ? 'Cauchy (Student-t, df=1) IRLS' : 'Student-t IRLS';
  return {
    fit: refit,
    switched: true,
    reason: `${errDist.best.name} errors detected (ΔBIC=${errDist.deltaBICvsGaussian.toFixed(1)} vs Gaussian, >= the ${robustRefitRawThreshold(xs.length).toFixed(0)}-point bar) — refit via ${method} instead of OLS`,
  };
}

// fitLogisticCurve's robust-refit gate, same spirit as the other
// maybeRobustRefit* functions above but a different mechanism: logistic is
// fit by a numerical search (no closed-form line to swap in an IRLS variant
// for), so instead of the chooseErrorDistribution/BIC approach those use,
// this fits once, drops points whose residual sits more than k=3 robust
// sigmas from the median, and refits on survivors if anything was dropped.
// Compared directly against Huber-weighted, Tukey-biweight, and LTS-style
// alternatives (_scratch_logistic_robust_compare.js, since removed): this
// MAD pre-trim had the best or near-best parameter accuracy at every
// contamination level tested (e.g. 0.267 vs plain's 0.381 at 5%
// contamination, down to 0.320 vs 0.531 at 20%), a negligible clean-data
// cost (0.2444 vs plain's 0.2447 param error at 0% contamination), and was
// the cheapest of the three viable options (~2x plain's runtime — trivial
// for this page's interactive use). It's also the only one of the four
// that produced a concrete real-corpus improvement: "Pressure over time
// (sec)" went from checkR2=-0.597 to +0.360 once an apparent outlier
// stopped dragging the fit. Huber barely moved any real dataset and had
// weaker synthetic gains; LTS was both ~30x slower and occasionally
// destructive on clean real data (one good fit's R2 went from 0.845 to
// -2.225) despite no real outliers being present — rejected as unreliable.
function maybeRobustRefitLogistic(fit, xs, ys) {
  if (xs.length < 8) return { fit, switched: false };
  const residuals = xs.map((x, i) => ys[i] - fit.predict(x));
  const m = median(residuals);
  const sigma = robustSigma(residuals) || 0;
  if (sigma === 0) return { fit, switched: false };
  const k = 3;
  const survivors = { xs: [], ys: [] };
  for (let i = 0; i < xs.length; i++) {
    if (Math.abs(residuals[i] - m) <= k * sigma) { survivors.xs.push(xs[i]); survivors.ys.push(ys[i]); }
  }
  const droppedCount = xs.length - survivors.xs.length;
  if (droppedCount === 0 || survivors.xs.length < 3) return { fit, switched: false };
  let refit;
  try { refit = fitLogisticCurve(survivors.xs, survivors.ys); } catch (e) { return { fit, switched: false }; }
  refit.r2 = computeR2(xs, ys, refit.predict); // report R^2 on the FULL data, same convention as the plain fit
  return {
    fit: refit,
    switched: true,
    reason: `${droppedCount} point(s) sat beyond ${k} robust sigmas from the median residual — refit via MAD pre-trim, excluding ${droppedCount === 1 ? 'it' : 'them'}`,
  };
}

// KNN prediction interval: instead of the usual exact/bootstrap CI (which
// describes uncertainty in the FIT LINE itself), this estimates a spread
// for a single NEW predicted point by looking at how wrong the model was
// on the K training points whose X was closest to the query X, weighted by
// an exponential distance decay. Local residual spread this way can widen
// appropriately in a region the model fits poorly even if the overall fit
// looks fine on average elsewhere. K/rate are NOT the K=4/rate=2.3 values
// used elsewhere in this project's analysis scripts — those were fit for a
// different task (smoothing a corpus of p-values, not a single dataset's
// residuals). These defaults (K=12, rate=3.5) instead come from a
// leave-one-out calibration sweep across every usable dataset in this
// project's own corpus (pooled, each dataset's error measured relative to
// its own std(y) so no single large-scale dataset dominates): the
// narrowest interval (avg width 1.18x std(y)) that still holds the nominal
// 95% coverage (95.3% empirically). Still exposed as adjustable — this is
// a reasonable general default for THIS corpus, not a universal constant.
// Before building the interval from the K nearest-by-x neighbors'
// residuals, drop any neighbor whose residual is a genuine local outlier —
// a single anomalous nearby row (bad sensor reading, data-entry error)
// would otherwise sit inside the weighted mean/variance just like any other
// neighbor and inflate the interval for every future query near it, the
// same way one bad point drags a plain OLS fit. Calibrates median/MAD
// fresh on THIS query's own K neighbors (not reusing a threshold tuned
// elsewhere — the K=4/rate=2.3 comment above already flags that mistake
// for this same function's other constants) and excludes anything beyond
// k=3 robust-sigma from that local median, same k as this project's other
// two MAD-based outlier fixes. Simulated with injected local outliers
// among near-neighbors at several contamination rates: unfiltered interval
// width grows substantially with contamination (~3.9 clean up to ~16.9 at
// 20% contaminated neighbors) while this filter keeps it flat/tight
// (~3.6-4.7 across the same range) -- width is the signal here, not
// coverage; see knnPredictionInterval's own comment for a since-corrected
// coverage bug found in a later, more careful re-check (the "~99-100%"
// claimed here at the time didn't hold up on re-measurement). Falls back
// to the unfiltered neighbor set if filtering would
// leave fewer than 2 points, since a interval needs at least that many.
function madFilterNeighbors(neigh) {
  if (neigh.length < 3) return neigh;
  const residVals = neigh.map(x => x.r);
  const m = median(residVals);
  const sigma = robustSigma(residVals);
  if (!(sigma > 0)) return neigh;
  const survivors = neigh.filter(x => Math.abs(x.r - m) <= 3 * sigma);
  return survivors.length >= 2 ? survivors : neigh;
}

// A null-calibration re-check this session (fresh simulation against THIS
// live function, not just citing the older claim above) found the interval
// as originally written was actually UNDER-covering -- ~85-89% against the
// nominal 95% target across n=20-100/K=8-20, the opposite of this file's
// older "~99-100%, over-covering" comment on madFilterNeighbors (that
// earlier check most likely measured something else, e.g. in-sample
// agreement rather than a fresh held-out draw -- not re-derived here, just
// flagged as stale). Two compounding biases caused the under-coverage:
// 1) weightedVar divided the weighted sum of squares by sumW alone --
//    the weighted-data equivalent of dividing by N instead of N-1, which
//    underestimates variance, worse as the exponential-decay weights make
//    a few near neighbors dominate. Fixed by dividing by the standard
//    reliability-weights Bessel correction (sumW - sumW2/sumW) instead.
// 2) df used the raw neighbor COUNT, but the decay weighting means far
//    fewer than K neighbors are actually contributing -- overstating df
//    understates the t-critical value. Fixed by using Kish's effective
//    sample size (sumW^2/sumW2) in place of the raw count.
// A third term was needed even after both corrections: this interval has
// to cover a NEW, unseen draw, not just the spread of past residuals --
// the weighted mean used to bias-correct the point estimate is itself an
// estimate with its own sampling error (~weightedVar/effN), which adds to
// (rather than cancels against) a fresh draw's own noise. The standard
// prediction-interval fix is the same (1 + 1/effN) inflation used for an
// OLS prediction interval vs. a plain confidence interval for the mean.
// Together these three moved coverage to ~92-98% (mostly 94-96%) across
// n=15-120, K=6-20, sigma=0.5-3 -- re-confirmed the existing MAD-filter's
// outlier-robustness is untouched: width still stays close to flat under
// 0-20% contaminated neighbors (it grows mildly, as it should, rather than
// ballooning), and coverage holds at or above nominal throughout.
// K = null means automatic: 12 rows or a tenth of the data, whichever guesses left-out rows better. A fixed 12 is a
// tiny, jumpy sample of a big noisy dataset, but a tenth smears over a sharp jump or a smooth bend. The outlier
// filter is skipped for yes/no data (it throws away the rarer answer) and from 500 rows (without it the 95% range
// covered closer to 95% there).
function knnAutoK(xs, ys, predict, rate, keepAll) {
  const n = xs.length, big = Math.round(n / 10);
  if (big <= 12) return 12;
  const order = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
  const x = order.map(i => xs[i]), y = order.map(i => ys[i]);
  const curve = x.map(v => predict(v)), r = y.map((v, i) => v - curve[i]);
  const probes = Math.min(150, n), loss = [0, 0];
  for (let p = 0; p < probes; p++) {
    const i = Math.floor((p + 0.5) * n / probes);
    // walk outwards from row i (left out) to collect its nearest rows
    const near = [];
    for (let lo = i - 1, hi = i + 1; near.length < big && (lo >= 0 || hi < n);) {
      const j = hi >= n || (lo >= 0 && x[i] - x[lo] <= x[hi] - x[i]) ? lo-- : hi++;
      near.push({ r: r[j], dist: Math.abs(x[j] - x[i]) });
    }
    [12, big].forEach((K, m) => {
      const some = near.slice(0, K), use = keepAll ? some : madFilterNeighbors(some);
      const maxD = Math.max(...use.map(v => v.dist), 1e-12);
      let sw = 0, s = 0;
      for (const v of use) { const w = Math.exp(-rate * v.dist / maxD); sw += w; s += w * v.r; }
      loss[m] += (y[i] - curve[i] - s / sw) ** 2;
    });
  }
  return loss[1] < loss[0] ? big : 12;
}

function knnPredictionInterval(xs, ys, predict, queryX, { K = null, rate = 3.5, confidence = 0.95 } = {}) {
  const n = xs.length;
  const keepAll = n >= 500 || ys.every(y => y === 0 || y === 0.5 || y === 1);
  if (K === null) K = knnAutoK(xs, ys, predict, rate, keepAll);
  const kUse = Math.min(K, n);
  if (kUse < 2) return null;
  const residuals = xs.map((x, i) => ({ r: ys[i] - predict(x), dist: Math.abs(x - queryX) }));
  residuals.sort((a, b) => a.dist - b.dist);
  const nearest = residuals.slice(0, kUse);
  const neigh = keepAll ? nearest : madFilterNeighbors(nearest);
  const maxD = Math.max(...neigh.map(x => x.dist), 1e-12);
  const w = neigh.map(x => Math.exp(-rate * x.dist / maxD));
  const sumW = w.reduce((a, b) => a + b, 0);
  const sumW2 = w.reduce((a, b) => a + b * b, 0);
  const effN = (sumW * sumW) / sumW2; // Kish's effective sample size
  const weightedMean = neigh.reduce((s, x, i) => s + w[i] * x.r, 0) / sumW;
  const besselDenom = sumW - sumW2 / sumW;
  const weightedVarRaw = neigh.reduce((s, x, i) => s + w[i] * (x.r - weightedMean) ** 2, 0);
  const weightedVar = besselDenom > 1e-9 ? weightedVarRaw / besselDenom : weightedVarRaw / sumW;
  const predVar = weightedVar * (1 + 1 / effN); // new-draw noise + uncertainty in the bias-correction mean itself
  const weightedSd = Math.sqrt(predVar);
  const df = Math.max(1, effN - 1);
  const tCrit = studentTInverseCDF(1 - (1 - confidence) / 2, df);
  const pointEstimate = predict(queryX) + weightedMean; // bias-correct using nearby residuals
  return {
    pointEstimate,
    lower: pointEstimate - tCrit * weightedSd,
    upper: pointEstimate + tCrit * weightedSd,
    K: neigh.length, rate, confidence,
  };
}

// ---------------------------------------------------------------------------
// User-supplied bounds on the fitted curve: y >= lower(x) and y <= upper(x),
// each a STRAIGHT LINE in x (m*x + b), optionally only inside an X range
// (e.g. "only where x >= 0").
//
// How it works (model-agnostic, so it covers every single-X model):
//   1. Fit the model normally.
//   2. Look for places (the training x's plus a grid across the constraint
//      domain, extended past the data so extrapolation is covered) where the
//      fitted curve breaks a bound.
//   3. Re-fit with "anchor" points added at the violated places, sitting ON
//      the bound, repeated more times each round (4^k copies, capped at ~100x the
//      data size) so the pull gets stronger (an exterior-penalty /
//      active-set loop, up to 7 rounds; an anchor is dropped once the
//      curve is safely inside its bound).
//      The curve's own parameters change, so the equation shown is the one
//      that actually respects the bounds, not a clamped copy of it.
//   4. A final clamp of predict() guarantees the bounds even if the loop
//      only got close (anchors are a penalty, not a hard constraint).
// Time-series models (persistence, AR, ARMA, ARIMA, SARIMA, Prophet-style)
// depend on row order and can't take extra anchor points, so for those the
// TARGETS at the training rows are pushed inside the bounds and the model is
// re-fit on them; there is no extrapolation grid, only the final clamp.
// R² is recomputed on the original data; exact (analytic) parameter CIs are
// dropped after a re-fit because they were computed with the anchors in.
// ---------------------------------------------------------------------------

// Tiny expression parser (no eval): numbers, x, pi, e, + - * / ^, parentheses,
// unary minus, and sqrt/ln/log/exp/abs/min/max/pow. Returns (x) => number.
function parseBoundExpression(text) {
  const src = String(text).trim();
  if (!src) throw new Error('empty expression');
  const tokens = [];
  const re = /\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+)|([A-Za-z_]\w*)|(.))/y;
  let m;
  re.lastIndex = 0;
  while (re.lastIndex < src.length && (m = re.exec(src)) !== null) {
    if (m[1] !== undefined) tokens.push({ t: 'num', v: parseFloat(m[1]) });
    else if (m[2] !== undefined) tokens.push({ t: 'id', v: m[2].toLowerCase() });
    else tokens.push({ t: 'op', v: m[3] });
  }
  let pos = 0;
  const peek = () => tokens[pos];
  const take = () => tokens[pos++];
  const FUNCS = {
    sqrt: Math.sqrt, ln: Math.log, log: Math.log, exp: Math.exp, abs: Math.abs,
    min: Math.min, max: Math.max, pow: Math.pow,
  };
  function parseExpr() {
    let left = parseTerm();
    while (peek() && peek().t === 'op' && (peek().v === '+' || peek().v === '-')) {
      const op = take().v; const right = parseTerm(); const l = left;
      left = op === '+' ? (x) => l(x) + right(x) : (x) => l(x) - right(x);
    }
    return left;
  }
  function parseTerm() {
    let left = parseUnary();
    while (peek() && peek().t === 'op' && (peek().v === '*' || peek().v === '/')) {
      const op = take().v; const right = parseUnary(); const l = left;
      left = op === '*' ? (x) => l(x) * right(x) : (x) => l(x) / right(x);
    }
    return left;
  }
  function parseUnary() {
    if (peek() && peek().t === 'op' && (peek().v === '-' || peek().v === '+')) {
      const op = take().v; const inner = parseUnary();
      return op === '-' ? (x) => -inner(x) : inner;
    }
    return parsePower();
  }
  function parsePower() {
    const base = parseAtom();
    if (peek() && peek().t === 'op' && peek().v === '^') {
      take();
      const exponent = parseUnary(); // right-associative
      return (x) => Math.pow(base(x), exponent(x));
    }
    return base;
  }
  function parseAtom() {
    const tok = take();
    if (!tok) throw new Error('expression ended unexpectedly');
    if (tok.t === 'num') return () => tok.v;
    if (tok.t === 'op' && tok.v === '(') {
      const inner = parseExpr();
      const close = take();
      if (!close || close.v !== ')') throw new Error('missing closing )');
      return inner;
    }
    if (tok.t === 'id') {
      if (tok.v === 'x') return (x) => x;
      if (tok.v === 'pi') return () => Math.PI;
      if (tok.v === 'e') return () => Math.E;
      if (FUNCS[tok.v]) {
        const open = take();
        if (!open || open.v !== '(') throw new Error(`${tok.v} needs parentheses, like ${tok.v}(x)`);
        const args = [parseExpr()];
        while (peek() && peek().v === ',') { take(); args.push(parseExpr()); }
        const close = take();
        if (!close || close.v !== ')') throw new Error('missing closing )');
        const fn = FUNCS[tok.v];
        return (x) => fn(...args.map(a => a(x)));
      }
      throw new Error(`unknown name "${tok.v}" (use x, pi, e, sqrt, ln, exp, abs, min, max, pow)`);
    }
    throw new Error(`unexpected "${tok.v}"`);
  }
  const fn = parseExpr();
  if (pos < tokens.length) throw new Error(`unexpected "${tokens[pos].v}"`);
  return fn;
}

// Turns text like "2*x+1" into {m, b} and rejects anything that isn't a
// straight line in x (checked by sampling, so "x" and "(x+4)/2" both pass,
// "x^2" and "sqrt(x)" don't).
function parseLinearBound(text) {
  const fn = parseBoundExpression(text);
  const f0 = fn(0), f1 = fn(1), f2 = fn(2), fn3 = fn(-3.7), f9 = fn(9.3);
  const all = [f0, f1, f2, fn3, f9];
  if (!all.every(Number.isFinite)) throw new Error('must be a straight line in x, like 2*x+1 (this one is undefined for some x)');
  const m = f1 - f0, b = f0;
  const tol = 1e-9 * (1 + Math.abs(m) + Math.abs(b));
  if (Math.abs(f2 - (m * 2 + b)) > tol || Math.abs(fn3 - (m * -3.7 + b)) > tol || Math.abs(f9 - (m * 9.3 + b)) > tol) {
    throw new Error('must be a straight line in x, like 2*x+1 (curves such as x^2 or sqrt(x) are not allowed)');
  }
  return { m, b };
}

// spec: { lower, upper, xMin, xMax } — lower/upper are linear-in-x formulas
// (string/number) or blank; xMin/xMax numbers or blank.
// Returns null when no bound is set. Throws a readable Error on bad input.
function makeBoundsSpec({ lower = '', upper = '', xMin = '', xMax = '' } = {}) {
  const blank = (v) => v === null || v === undefined || String(v).trim() === '';
  if (blank(lower) && blank(upper)) return null;
  const parseX = (v, label) => {
    if (blank(v)) return null;
    const n = Number(v);
    if (!Number.isFinite(n)) throw new Error(`${label} must be a number`);
    return n;
  };
  const spec = { lowerText: blank(lower) ? null : String(lower).trim(), upperText: blank(upper) ? null : String(upper).trim() };
  const side = (text, label) => {
    if (text === null) return null;
    try { return parseLinearBound(text); } catch (e) { throw new Error(`${label} bound "${text}": ${e.message}`); }
  };
  const lo = side(spec.lowerText, 'Lower'), hi = side(spec.upperText, 'Upper');
  spec.lowerM = lo ? lo.m : null; spec.lowerB = lo ? lo.b : null;
  spec.upperM = hi ? hi.m : null; spec.upperB = hi ? hi.b : null;
  spec.lowerFn = lo ? (x) => lo.m * x + lo.b : null;
  spec.upperFn = hi ? (x) => hi.m * x + hi.b : null;
  spec.xMin = parseX(xMin, 'The "only where X ≥" value');
  spec.xMax = parseX(xMax, 'The "only where X ≤" value');
  if (spec.xMin !== null && spec.xMax !== null && spec.xMin > spec.xMax) throw new Error('"only where X ≥" is larger than "and X ≤", so the bounds would never apply');
  return spec;
}

function boundsInDomain(spec, x) {
  return !((spec.xMin !== null && x < spec.xMin) || (spec.xMax !== null && x > spec.xMax));
}

function clampToBounds(spec, x, value) {
  if (!spec || !Number.isFinite(value) || !boundsInDomain(spec, x)) return value;
  let v = value;
  if (spec.lowerFn) { const lo = spec.lowerFn(x); if (Number.isFinite(lo) && v < lo) v = lo; }
  if (spec.upperFn) { const hi = spec.upperFn(x); if (Number.isFinite(hi) && v > hi) v = hi; }
  return v;
}

// Wraps a fit object so its predict() respects the bounds (the final-clamp
// safety net). xs/ys are the data the fit was trained on, used only to
// recompute r2 when clamping actually bites on a training point.
function applyBoundsToFit(fit, xs, ys, spec) {
  if (!spec || !fit || typeof fit.predict !== 'function') return fit;
  const rawPredict = fit.predict;
  const predict = function (x, ...rest) { return clampToBounds(spec, x, rawPredict.call(this, x, ...rest)); };
  Object.assign(predict, rawPredict);
  predict.unclampedPredict = rawPredict; // so the page can warn where the shape itself would leave the bounds
  const out = { ...fit, predict, unclampedPredict: rawPredict, boundsApplied: true };
  if (Array.isArray(xs) && Array.isArray(ys) && xs.length === ys.length && xs.length > 0) {
    let changed = false;
    for (const x of xs) {
      let raw;
      try { raw = rawPredict(x); } catch (e) { changed = false; break; }
      if (Number.isFinite(raw) && clampToBounds(spec, x, raw) !== raw) { changed = true; break; }
    }
    if (changed) {
      try {
        const r2 = computeR2(xs, ys, predict);
        if (Number.isFinite(r2)) { out.rawR2 = fit.r2; out.r2 = r2; out.boundsChangedFit = true; }
      } catch (e) { /* keep original r2 */ }
    }
  }
  return out;
}

// Where would the fitted SHAPE (before the clamp safety net) leave the bounds if x kept going past the
// data? Looks up to `multiple` data-ranges past the last x, on a 120-point grid. Returns the first crossing,
// { x, value, bound, side: 'upper' | 'lower', ranges }, or null if the curve stays inside (or can't be
// evaluated). The bounds box re-fits and clamps, but never changes the model type, so e.g. an exponential
// fitted to a 0-10 score still grows without limit; this tells the user when that happens.
function boundsHorizonCheck(spec, rawPredict, xs, multiple = 3) {
  if (!spec || typeof rawPredict !== 'function' || !xs || xs.length < 2) return null;
  let lo = Infinity, hi = -Infinity;
  for (const x of xs) { if (x < lo) lo = x; if (x > hi) hi = x; }
  const range = hi - lo;
  if (!(range > 0)) return null;
  const N = 120, tol = 1e-9 * (Math.abs(hi) + Math.abs(lo) + 1);
  for (let i = 1; i <= N; i++) {
    const x = hi + range * multiple * i / N;
    if (!boundsInDomain(spec, x)) continue;
    let v; try { v = rawPredict(x); } catch (e) { return null; }
    if (!Number.isFinite(v)) continue;
    const l = spec.lowerFn ? spec.lowerFn(x) : -Infinity, u = spec.upperFn ? spec.upperFn(x) : Infinity;
    if (Number.isFinite(u) && v > u + tol) return { x, value: v, bound: u, side: 'upper', ranges: multiple * i / N };
    if (Number.isFinite(l) && v < l - tol) return { x, value: v, bound: l, side: 'lower', ranges: multiple * i / N };
  }
  return null;
}

// Points where the constraint is checked: every training x inside the
// domain, plus a 41-point grid over the domain, extended up to one data-range
// past each end of the data (so e.g. "y >= 0 for x >= 0" is also enforced
// between x=0 and the first data point, and a little way past the last).
function boundsCheckPoints(spec, xs) {
  let dMin = Infinity, dMax = -Infinity;
  for (const x of xs) { if (x < dMin) dMin = x; if (x > dMax) dMax = x; }
  const range = (dMax - dMin) || 1;
  const lo = Math.max(spec.xMin !== null ? spec.xMin : -Infinity, dMin - range);
  const hi = Math.min(spec.xMax !== null ? spec.xMax : Infinity, dMax + range);
  const pts = new Set();
  for (const x of xs) if (boundsInDomain(spec, x)) pts.add(x);
  if (hi >= lo) for (let i = 0; i <= 40; i++) pts.add(lo + (hi - lo) * i / 40);
  return [...pts].sort((a, b) => a - b);
}

function assertBoundsFeasible(spec, pts) {
  if (!spec.lowerFn || !spec.upperFn) return;
  for (const x of pts) {
    if (spec.lowerFn(x) > spec.upperFn(x) + 1e-12) {
      throw new Error(`The lower bound is above the upper bound at x=${Number(x.toPrecision(6))}, so no curve can satisfy both.`);
    }
  }
}

// Model-agnostic constrained fit; see the header comment above.
// fitFn(xs, ys, ...rest) must return an object with predict(). `sequential`
// = the model depends on row order (time-series family).
const process_debug = (typeof process !== "undefined" && process.env && process.env.BOUNDS_DEBUG === "1");
function constrainedFit(fitFn, args, spec, { sequential = false } = {}) {
  const base = fitFn(...args);
  if (!spec || !base || typeof base.predict !== 'function') return base;
  const xs = args[0], ys = args[1], n = xs.length;
  const pts = boundsCheckPoints(spec, xs);
  assertBoundsFeasible(spec, pts);
  let yLo = Infinity, yHi = -Infinity;
  for (const y of ys) { if (y < yLo) yLo = y; if (y > yHi) yHi = y; }
  const tol = 1e-3 * ((yHi - yLo) || 1);
  const bounds = (x) => [spec.lowerFn ? spec.lowerFn(x) : -Infinity, spec.upperFn ? spec.upperFn(x) : Infinity];
  // violated check points of a fit: [{x, target}] with target = the bound broken
  const violations = (fit, at) => {
    const out = []; let worst = 0;
    for (const x of at) {
      let p; try { p = fit.predict(x); } catch (e) { continue; }
      if (!Number.isFinite(p)) continue;
      const [lo, hi] = bounds(x);
      if (p < lo - tol) { out.push({ x, target: lo }); worst = Math.max(worst, lo - p); }
      else if (p > hi + tol) { out.push({ x, target: hi }); worst = Math.max(worst, p - hi); }
    }
    return { list: out, worst };
  };

  let cur = base, refit = false;
  if (violations(cur, sequential ? xs.filter(x => boundsInDomain(spec, x)) : pts).list.length) {
    if (sequential) {
      // push the training TARGETS inside the bounds, re-fit on them
      const z = ys.slice();
      for (let i = 0; i < n; i++) z[i] = clampToBounds(spec, xs[i], z[i]);
      for (let k = 0; k < 4; k++) {
        let next;
        try { next = fitFn(xs, z, ...args.slice(2)); } catch (e) { break; }
        cur = next; refit = true;
        let any = false;
        for (let i = 0; i < n; i++) {
          let p; try { p = next.predict(xs[i]); } catch (e) { continue; }
          if (!Number.isFinite(p) || !boundsInDomain(spec, xs[i])) continue;
          const c = clampToBounds(spec, xs[i], p);
          if (Math.abs(c - p) > tol) { z[i] = z[i] + (c - p); any = true; }
        }
        if (!any) break;
      }
    } else {
      const sortedInput = xs.every((x, i) => i === 0 || xs[i - 1] <= x);
      const anchors = new Map(); // x -> target (union of everything violated so far)
      // One fit on the data plus `copies` repeats of every anchor. Extra args
      // (degree, weights array, {weights} opts, ...) are carried along;
      // weight arrays are padded with their mean for the anchor rows.
      const fitWithAnchors = (copies) => {
        const total = anchors.size * copies;
        let augX = xs.slice(), augY = ys.slice();
        const padMean = (w) => w.reduce((t, v) => t + v, 0) / n;
        let extra = args.slice(2).map(a => {
          if (Array.isArray(a) && a.length === n) return a.concat(new Array(total).fill(padMean(a)));
          if (a && typeof a === 'object' && !Array.isArray(a) && Array.isArray(a.weights) && a.weights.length === n) {
            return { ...a, weights: a.weights.concat(new Array(total).fill(padMean(a.weights))) };
          }
          return a;
        });
        for (const [x, target] of anchors) for (let c = 0; c < copies; c++) { augX.push(x); augY.push(target); }
        if (sortedInput) {
          const order = augX.map((_, i) => i).sort((i, j) => augX[i] - augX[j] || i - j);
          const permute = (arr) => order.map(i => arr[i]);
          augX = permute(augX); augY = permute(augY);
          extra = extra.map(a => {
            if (Array.isArray(a) && a.length === augX.length) return permute(a);
            if (a && typeof a === 'object' && !Array.isArray(a) && Array.isArray(a.weights) && a.weights.length === augX.length) return { ...a, weights: permute(a.weights) };
            return a;
          });
        }
        const next = fitFn(augX, augY, ...extra);
        if (!next || typeof next.predict !== 'function') throw new Error('refit returned no predict()');
        return next;
      };
      for (let k = 0; k < 7; k++) {
        const v = violations(cur, pts);
        if (!v.list.length) break;
        // Active set: keep an old anchor only while the curve is still
        // breaking that bound or sitting right at it (within 2% of Y's
        // range). Once the curve has moved safely inside, the anchor is
        // dropped, otherwise stale anchors act as extra equality
        // constraints and squash the fit flat.
        const slack = 0.02 * ((yHi - yLo) || 1);
        for (const [x, target] of [...anchors]) {
          let p; try { p = cur.predict(x); } catch (e) { p = NaN; }
          const [lo, hi] = bounds(x);
          const safelyInside = Number.isFinite(p) && p > lo + slack && p < hi - slack;
          if (safelyInside) anchors.delete(x);
        }
        for (const { x, target } of v.list) anchors.set(x, target);
        const copies = Math.max(1, Math.min(4 ** k, Math.ceil(100 * n / anchors.size)));
        let next;
        try { next = fitWithAnchors(copies); }
        catch (e) {
          if (process_debug) console.error('refit threw:', e.message);
          // Some shapes can't take an anchor at x<=0 or at a target<=0 (power,
          // exponential, ...). Drop those anchors for good and try once more.
          const dropWhere = (test) => { let d = 0; for (const [x, target] of [...anchors]) if (test(x, target)) { anchors.delete(x); d++; } return d; };
          next = null;
          for (const test of [(x) => x <= 0, (x, t) => x <= 0 || t <= 0]) {
            if (!dropWhere(test) || !anchors.size) continue;
            try { next = fitWithAnchors(copies); break; } catch (e2) { /* try the stricter filter */ }
          }
          if (!next) break;
        }
        cur = next; refit = true;
      }
    }
  }

  if (refit) {
    const { ci, ...rest } = cur; // analytic CI was computed with anchors/adjusted targets in
    cur = rest;
    try { const r2 = computeR2(xs, ys, cur.predict); if (Number.isFinite(r2)) cur.r2 = r2; } catch (e) { /* keep */ }
    cur.boundsRefit = true;
  }
  return applyBoundsToFit(cur, xs, ys, spec);
}

const SEQUENTIAL_FIT_NAME = /^fit(Persistence|AR\d|ARMA|ARIMA|SARIMA|Prophet)/;
const CLAMP_ONLY_FIT_NAME = /^fit(ConnectDots|Loess|InterpolationAuto|ConstantStat)$/;

// A view of the library in which every single-X fit function (fitXxx,
// runRegression) hands back constrained fits, and the robust-refit gates
// return clamped ones. Used by the page so every model type, manual or Auto,
// gets the same treatment.
function withBounds(lib, spec) {
  if (!spec) return lib;
  const isNumArray = (a) => Array.isArray(a) && a.length > 0 && typeof a[0] === 'number';
  const view = { ...lib };
  for (const name of Object.keys(lib)) {
    const f = lib[name];
    if (typeof f !== 'function') continue;
    if (CLAMP_ONLY_FIT_NAME.test(name)) {
      // Interpolation models: just cap the predictions at the bounds. The refit-with-
      // anchor-points route below re-runs the whole fit (for Auto interpolation and
      // LOESS that includes a cross-validation) on the data plus up to 100*n copies of
      // each violated bound point -- took 7s at 30 rows and 34s at 120, i.e. hung the page.
      view[name] = (...args) => {
        if (!(isNumArray(args[0]) && isNumArray(args[1]) && args[0].length === args[1].length)) return f(...args);
        assertBoundsFeasible(spec, boundsCheckPoints(spec, args[0]));
        return applyBoundsToFit(f(...args), args[0], args[1], spec);
      };
    } else if (/^(fit|runRegression)/.test(name)) {
      const sequential = SEQUENTIAL_FIT_NAME.test(name);
      view[name] = (...args) => isNumArray(args[0]) && isNumArray(args[1]) && args[0].length === args[1].length
        ? constrainedFit(f, args, spec, { sequential })
        : f(...args);
    } else if (/^maybeRobustRefit/.test(name)) {
      view[name] = (...args) => {
        const res = f(...args);
        if (res && res.switched && res.fit && isNumArray(args[1])) return { ...res, fit: applyBoundsToFit(res.fit, args[1], args[2], spec) };
        return res;
      };
    }
  }
  return view;
}

const Regression = {
  fmtCoef,
  parseBoundExpression, parseLinearBound, makeBoundsSpec, clampToBounds, applyBoundsToFit, constrainedFit, withBounds,
  arrayMin, arrayMax, recommendedHistogramBins, findOptimalHistogramBins,
  bootstrapParameterCI, movingBlockBootstrapParameterCI, wildBootstrapParameterCI, chooseParameterCI, formatParameterCIs,
  genericWeightedRefit, weightedReplicate,
  estimateLag1Autocorrelation, ar1InflateExactCI, widenParameterCIWithFloor,
  ar1CoverageCorrectionFactor, inflateParameterCIAroundCenter, debiasPhiEstimate,
  runRegression, formatEquation,
  fitProportional, formatProportionalEquation,
  fitMultiLinear, fitMultiLeastTrimmedSquares, fitMultiExponential,
  formatMultiLinearEquation, formatMultiExponentialEquation, computeR2Multi,
  fitLogisticCurve, formatLogisticEquation,
  fitLogisticProbability, logLoss, computeLogLossSkill,
  fitLogisticOffset, formatLogisticOffsetEquation,
  fitPiecewiseConstantLinear, formatPiecewiseEquation,
  fitNaturalCubicSpline, formatSplineEquation,
  fitIsotonic, formatIsotonicEquation,
  fitKernelRegression, formatKernelEquation,
  fitExponential, fitExponentialLogSpace, formatExponentialEquation,
  fitTrimmedExponential,
  fitTrimmedLogisticCurve,
  fitExponentialOffset, formatExponentialOffsetEquation,
  fitPower, formatPowerEquation,
  sinusoidalRefitFn, sineWaveEvidence,
  fitPowerOffset, formatPowerOffsetEquation,
  fitLogarithmic, formatLogarithmicEquation,
  fitReciprocal, formatReciprocalEquation,
  fitSinusoidal, formatSinusoidalEquation,
  fitTheilSen, fitRANSAC, fitRANSACFixedFraction, fitHuber, fitLeastMedianSquares, fitLeastTrimmedSquares,
  fitTukeyBiweight, fitAndrewsSine, fitHampel, formatLinearEquation,
  fitPersistence, formatPersistenceEquation,
  previousYByX, previousHistoryByX, withBendPrior, fitSinusoidalTrend, runSteps, bootstrapParameterCISteps, chooseParameterCISteps, sieveBootstrapSlopeInterval, sieveStretchFactor, boundsHorizonCheck, fitConstantStat, meanOrZeroDecision, formatConstantStatEquation, parseRowWindow, parseModelListCsv,
  fitPersistenceDrift, formatPersistenceDriftEquation,
  fitAR1, formatAR1Equation, fitARX, formatARXEquation,
  fitConnectDots, formatConnectDotsEquation, interleavedCvR2, gapSkill, fitAR1TwoSided, fitInterpolationAuto, fitLoess, interpolationIntervalBuilder,
  fitAR2, formatAR2Equation,
  fitARMA11, formatARMA11Equation,
  fitARIMA, formatARIMAEquation, fitARIMAAuto,
  fitSARIMA, formatSARIMAEquation, fitSARIMAAuto, detectSeasonalPeriod,
  fitProphetStyle, formatProphetEquation, fitProphetStyleAuto,
  computeR2, computeR2FullVariance, computeR2Sequential, computeR2FullVarianceSequential, computeSkillSequential, SKILL_ADJUST, skillAdjustForAuto, applyRobustRefit, computeR2Weighted, computeR2MultiWeighted,
  shapiroWilkTest, shapiroWilkWhitenedTest, spreadTest, shapiroWilkLooksNonNull, whiteLooksNonNull, durbinWatsonLooksNonNull, SW_P_STAR, WHITE_P_STAR, DW_P_STAR, GATE_P_VALUE, durbinWatsonTest, durbinWatsonOneSidedTest, durbinWatsonGateTest, fitParamCount, whiteTest, knnPredictionInterval,
  welchTTest, recenteredBootstrapMeanDiffTest, grubbsOutlierTest, yuenTrimmedMeansTest, twoSampleMeanTest, formatTwoSampleMeanTest,
  fDistributionCDF, overallFTest, formatFTest,
  zScoreStandardize, normalQuantileStandardize, standardizeForImportance, sampleSkewness,
  fitRidge, fitElasticNet, fitPenalizedAuto, lassoLambdaMax, fitRegularizedPolynomial,
  fitMultinomialLogistic,
  chooseErrorDistribution, formatErrorDistributionReport, errorDistributionOutlierBounds, maybeRobustRefit, maybeRobustRefitLogLinear, fitRobustPolynomial,
  maybeRobustRefitMultiExponential, maybeRobustRefitProportional, maybeRobustRefitLogistic,
};
if (typeof module !== 'undefined' && module.exports) {
  module.exports = Regression;
} else {
  window.Regression = Regression;
}
