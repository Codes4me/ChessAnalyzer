# Usage: python3 -I r2_size_correction_forms_test.py
# Stretch correction 1 - a x (1 - score): a = 1 + c/t, b0 + b1/t, 1 + c/sqrt(t), b0 + b1/sqrt(t)   (t = test rows)
import math, random, statistics as st
exec(open('r2_size_correction_test.py').read().split("print(f'{len(D)} datasets. Miss")[0])
FITTED = {}
def one(shape):  # a = 1 + c * shape
    def fit(train, k):
        groups = [([(d[k], shape(d['ntest'])) for d in sub], med(d['raw'] for d in sub), len(sub)) for g in BINS for sub in [[d for d in train if SIZE(d) == g]] if sub]
        loss = lambda c: sum(w * abs(med(1 - (1 + c * h) * (1 - s) for s, h in pts) - t) for pts, t, w in groups)
        c, width = 0.0, 40.0
        for _ in range(5):
            c = min((c + width * i / 20 for i in range(-20, 21)), key=loss); width /= 10
        f = lambda d: 1 - (1 + c * shape(d['ntest'])) * (1 - d[k]); f.text = f'a = 1 + {c:.2f} x'; return f
    return fit
inv = lambda t: 1 / t; root = lambda t: 1 / math.sqrt(t)
FORMS = [('no correction', fit_none), ('1 + c / t', one(inv)), ('b0 + b1 / t (the 0.99 one)', smooth(stretch, inv)), ('1 + c / sqrt(t)', one(root)), ('b0 + b1 / sqrt(t)', smooth(stretch, root))]
random.seed(7); TRIALS = 200; halves = []
for _ in range(TRIALS):
    o = D[:]; random.shuffle(o); halves.append((o[:198], o[198:]))
for k, label in [('skill', 'SKILL SCORE'), ('full', 'FULL-VARIANCE')]:
    print(f'\n===== {label} =====\nA) random half -> other half: typical size of the miss')
    print('   ' + ''.ljust(30) + ''.join(g.rjust(14) for g in BINS) + '   all sizes')
    for name, fit in FORMS:
        per = {g: [] for g in BINS}; whole = []
        for a, b in halves:
            f = fit(a, k); whole.append(abs(gap(f, b)))
            for g in BINS: per[g].append(abs(bymed(b, f, g)))
        print('   ' + name.ljust(30) + ''.join(f'{med(per[g]):14.3f}' for g in BINS) + f'{med(whole):12.3f}', flush=True)
    for title, key in [('B) left-out collection', lambda d: d['pool']), ('C) left-out size group', SIZE)]:
        groups = sorted({key(d) for d in D})
        print(title + '\n   ' + ''.ljust(30) + ''.join(g.rjust(14) for g in groups) + '   worst')
        for name, fit in FORMS:
            gs = [gap(fit([d for d in D if key(d) != g], k), [d for d in D if key(d) == g]) for g in groups]
            print('   ' + name.ljust(30) + ''.join(f'{v:+14.3f}' for v in gs) + f'{max(map(abs, gs)):8.3f}', flush=True)
    for name, fit in FORMS[1:]:
        f = fit(D, k); print('   fitted on everything:', name.ljust(28), getattr(f, 'text', ''), ' size-group medians', [round(med(f(d) for d in D if SIZE(d) == g), 3) for g in BINS])
print('\nraw R2 size-group medians', [round(med(d['raw'] for d in D if SIZE(d) == g), 3) for g in BINS])
