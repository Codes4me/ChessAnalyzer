# Usage: python3 -I r2_correction_test.py
# Can full-variance R2 or the skill score be corrected so its median matches the median raw R2 (random splits)?
# Uses random_vs_last30_paired_data.csv. Each correction is worked out on some datasets and checked on others.
import csv, math, random, statistics as st, bisect
rows = list(csv.DictReader(open('random_vs_last30_paired_data.csv')))
D = []
for r in rows:
    n = int(r['n'])
    D.append(dict(pool=r['pool'], n=n, ntest=n - math.floor(n * 0.7), raw=float(r['ordinary_R2_random_median']),
                  full=float(r['fullvar_R2_random_median']), skill=float(r['skill_random_median'])))
med = st.median
def fit_none(train, k): return lambda d: d[k]
def fit_shift(train, k):
    c = med(d['raw'] for d in train) - med(d[k] for d in train)
    return lambda d: d[k] + c
def fit_stretch(train, k):  # 1 - a x (1 - score)
    a = (1 - med(d['raw'] for d in train)) / (1 - med(d[k] for d in train))
    return lambda d: 1 - a * (1 - d[k])
def fit_quantile(train, k):  # map the score's ranking onto raw R2's values
    s = sorted(d[k] for d in train); q = sorted(d['raw'] for d in train)
    def f(d):
        x = d[k]; i = bisect.bisect_left(s, x)
        if i <= 0: return q[0]
        if i >= len(s): return q[-1]
        w = (x - s[i-1]) / (s[i] - s[i-1]) if s[i] > s[i-1] else 0
        return q[i-1] + w * (q[i] - q[i-1])
    return f
def per_row(train, k): return lambda d: 1 - (1 - d[k]) * d['n'] / d['ntest']  # no fitting: undo the row-count scaling
METHODS = [('full-variance, as is', 'full', fit_none), ('full-variance, per-row formula', 'full', per_row), ('full-variance, add a number', 'full', fit_shift),
           ('full-variance, stretch', 'full', fit_stretch), ('full-variance, match ranks', 'full', fit_quantile),
           ('skill, as is', 'skill', fit_none), ('skill, add a number', 'skill', fit_shift), ('skill, stretch', 'skill', fit_stretch), ('skill, match ranks', 'skill', fit_quantile)]
SIZE = lambda d: '10-29 rows' if d['n'] < 30 else '30-99 rows' if d['n'] < 100 else '100-299 rows' if d['n'] < 300 else '300+ rows'
def gap(f, test): return med(f(d) for d in test) - med(d['raw'] for d in test)

print(f'{len(D)} datasets\n')
print('A) Worked out on a random half, checked on the other half (500 times): typical miss in the median')
random.seed(7)
miss = {m[0]: [] for m in METHODS}
for _ in range(500):
    random.shuffle(D); a, b = D[:198], D[198:]
    for name, k, fit in METHODS: miss[name].append(abs(gap(fit(a, k), b)))
for name in miss: s = sorted(miss[name]); print(f'   {name:34} {med(s):.3f}   (9 in 10 under {s[450]:.3f})')

for title, key in [('B) Leave one collection out', lambda d: d['pool']), ('C) Leave one size group out', SIZE)]:
    groups = sorted({key(d) for d in D})
    print(f'\n{title}: corrected median minus raw median on the group left out')
    print('   ' + ''.ljust(34) + ''.join(g.rjust(16) for g in groups) + '   worst')
    print('   ' + 'raw R2 median of the group'.ljust(34) + ''.join(f'{med(d["raw"] for d in D if key(d)==g):16.3f}' for g in groups))
    for name, k, fit in METHODS:
        gs = [gap(fit([d for d in D if key(d) != g], k), [d for d in D if key(d) == g]) for g in groups]
        print('   ' + name.ljust(34) + ''.join(f'{v:+16.3f}' for v in gs) + f'{max(map(abs, gs)):8.3f}')
