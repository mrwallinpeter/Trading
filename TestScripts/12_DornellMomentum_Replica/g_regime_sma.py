import sys; sys.path.insert(0, '.')
from g_regime5m import *
b15 = bars(d, 15); T15 = b15.index.values.astype('datetime64[ns]').astype(np.int64)
s15 = sma_nt(b15.Close.values, 20); a15 = atr_nt(b15.High.values, b15.Low.values, b15.Close.values, 14)
i15 = np.searchsorted(T15, T, 'right') - 1
S15 = np.where(i15 >= 19, s15[np.maximum(i15, 0)], np.nan); A15 = a15[np.maximum(i15, 0)]
S60 = np.where(i60 >= 20, s60[np.maximum(i60, 0)], np.nan); S60p = np.where(i60 >= 20, s60[np.maximum(i60 - 1, 0)], np.nan)
above = S15 > S60; rising = S60 > S60p; dist = (S15 - S60) / A15
SMAF = above | rising
P = lambda name, **kw: print('%-54s' % name, run(**kw), flush=True)
B = dict(pct=40, n=3, thr=0.5, stop=0, scope='hours')
print('5m, longs 13-21, market, hist exit 40%, no stop; 1 contract after commission; years 2021(Dec)..2026')
P('past crosses 3/0.5 + old 1h slope 0.02 (template)', **dict(B, minslope=0.02))
P('past crosses 3/0.5 + no SMA filter', **dict(B, minslope=None))
P('past crosses 3/0.5 + 15m>1h SMA or 1h rising (new)', **dict(B, minslope=None, mask=SMAF))
P('   + max distance 2.0', **dict(B, minslope=None, mask=SMAF & ~(dist > 2.0)))
P('   + max distance 1.0', **dict(B, minslope=None, mask=SMAF & ~(dist > 1.0)))
P('past crosses 3/0.5 + 15m>1h SMA only (no rising)', **dict(B, minslope=None, mask=above))
P('past crosses 3/0.5 + new filter + old slope 0.02', **dict(B, minslope=0.02, mask=SMAF))
print('-- new filter, past crosses variations')
for n, thr in ((0, 0), (2, 0.75), (3, 0.25), (3, 1.0), (4, 0.5)):
    P('n %d thr %.2f' % (n, thr), **dict(B, n=n, thr=thr, minslope=None, mask=SMAF))
for pct in (0, 20, 60): P('hist exit %d%%' % pct, **dict(B, pct=pct, minslope=None, mask=SMAF))
g = run(ret=True, **dict(B, minslope=None, mask=SMAF)); g['t'] = pd.to_datetime(g.t); w = g[g.t >= '2025-12-10']; x = w.net + COMM
print('NT window 2025-12-10..2026-10-27 (new filter): %d trades, before commission $%.0f PF %.2f' % (len(w), x.sum(), x[x > 0].sum() / -x[x <= 0].sum()))
