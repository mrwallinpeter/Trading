"""Fully native 5m version of the strategy, all settings adapted to 5m bars."""
import sys; sys.path.insert(0, '.')
from m5 import *
import itertools
A, B = '2021-12-10', '2026-12-10'
mk15 = Market(A, B); ref = stats(run(mk15, area_cands(mk15), {'max_ext': 2.0}))
print('15m reference:', ref, flush=True)
mk = market5_native(A, B)
# volatility ratio 5m / 15m bar ATR (median), to scale % sizes
k = float(np.nanmedian(mk.atr14[1000:] / mk.C[1000:]) / np.nanmedian(mk15.atr14[1000:] / mk15.C[1000:]))
print('5m/15m ATR ratio: %.3f' % k, flush=True)
def P(scale=k, pb=0.10, pbb=2, ext=2.0, natr=None, slip=1):
    return dict(q=(5, 5), p1=0.10 * scale, p2=0.25 * scale, stop=0.4 * scale, min_natr=0.1 * k if natr is None else natr,
                pullback=pb, pb_bars=pbb, max_ext=ext, slip=slip)
cache = {}
def cands_for(start, endhist=20.0):
    if (start, endhist) not in cache:
        st, mid = mk.area_momentum(start, endhist)
        idx = np.where(st > 0)[0]; cache[(start, endhist)] = [(mk.T[i], i, int(mid[i]), mk.C[i], 1) for i in idx]
    return cache[(start, endhist)]
rows = []
def go(stage, label, start, p, endhist=20.0):
    r = stats(run(mk, cands_for(start, endhist), p), ref); rows.append(dict(stage=stage, label=label, **{x: r[x] for x in ('n', 'net', 'pf', 'dd', 'avg')}, yrs=r['yrs']))
    print('%-62s' % label, {x: r[x] for x in ('n', 'net', 'pf', 'dd', 'avg', 'yrs')}, flush=True)
    return r
print('\n-- stage 1: start area, sizes scaled by the ATR ratio')
for s in (30, 40, 50, 60, 80, 100, 120):
    go(1, 'start %d' % s, s, P())
print('\n-- stage 2: % sizes (partials + stop) scale, at start 40 / 60 / 80')
for s in (40, 60, 80):
    for sc in (0.35, 0.45, 0.7, 0.85, 1.0):
        go(2, 'start %d, sizes x%.2f of 15m' % (s, sc), s, P(scale=sc))
df = pd.DataFrame(rows); best = df.loc[df.net.idxmax()]
print('\nbest so far:', best.label)
import re
bs = int(re.search(r'start (\d+)', best.label).group(1)); m_ = re.search(r'x([\d.]+)', best.label); bsc = float(m_.group(1)) if m_ else k
print('\n-- stage 3: around start %d, sizes x%.2f: pullback, NATR, distance, end histogram' % (bs, bsc))
for pb, pbb in ((0.0, 2), (0.05, 2), (0.2, 2), (0.1, 1), (0.1, 3), (0.1, 6)):
    go(3, 'pullback %.2f ATR, %d bars' % (pb, pbb), bs, P(scale=bsc, pb=pb, pbb=pbb))
for nt in (0.0, 0.04, 0.05, 0.07, 0.08):
    go(3, 'min NATR(8) %.2f' % nt, bs, P(scale=bsc, natr=nt))
for ex in (None, 1.5, 3.0):
    go(3, 'max distance %s' % ex, bs, P(scale=bsc, ext=ex))
for eh in (10, 30, 40):
    go(3, 'end histogram %d%%' % eh, bs, P(scale=bsc), endhist=eh)
print('\n-- slippage check on the best')
go(4, 'best, 2 ticks slippage', bs, P(scale=bsc, slip=2))
pd.DataFrame(rows).to_csv('g5m_native.csv', index=False)
