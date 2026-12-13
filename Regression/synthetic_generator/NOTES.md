# Generator noise fix: what was tried (Dec 2026) and why it was reverted

The generator code is unchanged. This records an attempt to make the noise look more like real series,
so nobody repeats it blind.

## Why it was tried

Noise models were fitted to 286 real series (215 dated + 71 other) and to the generator's output with the same method
(quadratic trend + AR(1) vs plain noise, BIC gap > 6, phi from the joint fit). The generator differed from the real series:

| Measure | Real | Generator (V1) |
|---|---|---|
| Autocorrelated | 61% | 77% |
| Weak persistence (phi 0-0.5), among those | 22% | 5% |
| Mid (0.5-0.9) | 24% | 55% |
| Strong (above 0.9) | 53% | 36% |
| Spread drifts along x (rank test on residuals, |t| > 1.96) | 70% | 38% |

## What was changed (all reverted)

- `shuffleNoise`: shuffle the donor noise. The donors are real series that already carry their own persistence, which
  stacked on the AR(1) phi.
- `phiMix`: draw phi from an explicit mixture instead of the fitted beta: weights zero 0, weak 0.85 (0.1-0.5), mid 0,
  strong 0.15 (1 - 10^-(2 to 5)), a few negatives (0.02).
- `phiAdjust: false` (it pulled strong phis down into the mid bin).
- `smoothShare: 0.5` (up from 0.2): more nearly noise-free, smooth series. These measure as strong persistence.
- `timeNoise: 'hetero_mix'` with `heteroShare: 1`, `heteroSd: 4`: spread drifts along x, `v * exp(k * (u - 0.5))`, k ~ N(0, 4^2).

## What it achieved on the noise measures

| Measure | Real | V1 | New (two seed ranges) |
|---|---|---|---|
| Autocorrelated | 61% | 77% | 61% / 55% |
| Weak | 22% | 5% | 21% / 23% |
| Mid | 24% | 55% | 38% / 30% |
| Strong | 53% | 36% | 40% / 44% |
| Spread drifts | 70% | 38% | 69% / 68% |

Weak persistence, spread drift and the autocorrelated share matched. Mid and strong did not: even phi near 0.9999 only
measures above 0.9 about half the time (a quadratic trend plus a short series pull the AR(1) estimate down), so the strong
share could not be pushed past about 44%.

## Why it was reverted: the outcome checks got worse

The original scripts for the three quality checks quoted in `index.js` (outcome misfit chi^2, classifier AUC,
Auto-vs-AR(1) gap) were not saved. They were rebuilt (scratch scripts, not in the repo), so only old-vs-new within the
rebuild is meaningful; the rebuilt V1 numbers do not match the header's (19.2 / 0.74 / 0.65 / 0.07).

Definitions used: 87 real corpus series (cluster-weighted), 400 synthetic series each, 70/30 held-out test R^2. chi^2 over 13
targets = mean test R^2 of the 9 pool models, Auto, best in hindsight, share where Auto < 0, and AR(1) minus Auto, each
scaled by its variance over 400 cluster bootstraps of the real data (a typical real resample gives 13.6). AUC: 5-fold
forest and logistic classifier on series features, real weighted by cluster.

| Check | Real | V1 | New (smoothShare 0.5) | New (smoothShare 0.2) |
|---|---|---|---|---|
| outcome misfit chi^2 | 13.6 typical | 41.1 | 73.6 | 56.4 |
| classifier AUC, forest / logistic | 0.5 = no difference | 0.76 / 0.70 | 0.81 / 0.76 | 0.78 / 0.76 |
| Auto trails AR(1) by | 0.039 | 0.149 | 0.108 | 0.116 |

With half the series nearly noise-free, every curve fits too well (quadratic mean test R^2 0.46 vs 0.11 real; S-curve 0.75
vs 0.47). Dropping `smoothShare` to 0.2 helped the outcome checks a little but lost the noise match (46% autocorrelated,
strong 32%). Only the Auto-vs-AR(1) gap improved, and it is still far from real.

The real series used for the noise targets are mostly dated series (215 of 286), which the generator was not built to
mimic; the generator was tuned to the corpus. The two sets of targets pull in different directions.

## If this is tried again

- Use targets from the same corpus the generator imitates, or build the strong-persistence share another way
  (the AR(1) estimator saturates).
- Re-run the three outcome checks after each change, not only the noise measures.
- Related finding: the generator is deterministic per draw, but the first call after loading the module returns
  different series than later calls (true of the committed version too, not fixed).
