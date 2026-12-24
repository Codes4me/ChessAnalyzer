# Usage: python3 -I r2_size_correction_test.py
# Does a correction that depends on dataset size make skill / full-variance medians match raw R2 (random splits)?
import math, random, statistics as st
exec(open('r2_correction_test.py').read().split("print(f'{len(D)} datasets")[0])
BINS = ['10-29 rows', '30-99 rows', '100-299 rows', '300+ rows']
def bymed(sub, f, g): return med(f(d) for d in sub if SIZE(d) == g) - med(d['raw'] for d in sub if SIZE(d) == g)

def smooth(form, shape):  # correction strength = b0 + b1 * shape(test rows), fitted so size-group medians match raw
    def fit(train, k):
        groups = [(g, sub, med(d['raw'] for d in sub), len(sub)) for g in BINS for sub in [[d for d in train if SIZE(d) == g]] if sub]
        pre = [([(d[k], shape(d['ntest'])) for d in sub], target, w) for g, sub, target, w in groups]
        def loss(b0, b1):
            return sum(w * abs(med(form(s, b0 + b1 * h) for s, h in pts) - target) for pts, target, w in pre)
        c0, c1, w0, w1 = (1.0, 0.0, 1.5, 4.0) if form is stretch else (0.0, 0.0, 0.8, 3.0)
        for _ in range(4):  # coarse-to-fine grid
            _, c0, c1 = min((loss(c0 + w0 * i / 5, c1 + w1 * j / 5), c0 + w0 * i / 5, c1 + w1 * j / 5) for i in range(-5, 6) for j in range(-5, 6))
            w0 /= 4; w1 /= 4
        return lambda d: form(d[k], c0 + c1 * shape(d['ntest']))
    return fit
def stretch(s, a): return 1 - a * (1 - s)
def shift(s, c): return s + c
def lookup(train, k):  # one added number per size group
    c = {g: med(d['raw'] for d in train if SIZE(d) == g) - med(d[k] for d in train if SIZE(d) == g) for g in BINS if any(SIZE(d) == g for d in train)}
    return lambda d: d[k] + c.get(SIZE(d), 0)

METHODS = [(f'{n}, {m}', k, f) for n, k in [('skill', 'skill'), ('full-var', 'full')] for m, f in [
    ('no correction', fit_none), ('one number per size group', lookup),
    ('add, smooth in 1/test rows', smooth(shift, lambda t: 1 / t)), ('add, smooth in 1/sqrt', smooth(shift, lambda t: 1 / math.sqrt(t))),
    ('stretch, smooth in 1/test rows', smooth(stretch, lambda t: 1 / t)), ('stretch, smooth in 1/sqrt', smooth(stretch, lambda t: 1 / math.sqrt(t)))]]

print(f'{len(D)} datasets. Miss = corrected median - raw median.\n')
random.seed(7); TRIALS = 200
halves = []
for _ in range(TRIALS):
    o = D[:]; random.shuffle(o); halves.append((o[:198], o[198:]))
print(f'A) Worked out on a random half, checked on the other half ({TRIALS} times): typical size of the miss')
print('   ' + ''.ljust(40) + ''.join(g.rjust(14) for g in BINS) + '   all sizes')
for name, k, fit in METHODS:
    per = {g: [] for g in BINS}; whole = []
    for a, b in halves:
        f = fit(a, k); whole.append(abs(gap(f, b)))
        for g in BINS: per[g].append(abs(bymed(b, f, g)))
    print('   ' + name.ljust(40) + ''.join(f'{med(per[g]):14.3f}' for g in BINS) + f'{med(whole):12.3f}', flush=True)

for title, key in [('B) Leave one collection out', lambda d: d['pool']), ('C) Leave one size group out', SIZE)]:
    groups = sorted({key(d) for d in D})
    print(f'\n{title}: miss on the group left out')
    print('   ' + ''.ljust(40) + ''.join(g.rjust(14) for g in groups) + '   worst')
    for name, k, fit in METHODS:
        if key is SIZE and fit is lookup: continue
        gs = [gap(fit([d for d in D if key(d) != g], k), [d for d in D if key(d) == g]) for g in groups]
        print('   ' + name.ljust(40) + ''.join(f'{v:+14.3f}' for v in gs) + f'{max(map(abs, gs)):8.3f}', flush=True)
