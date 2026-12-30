import sys; sys.path.insert(0, '.')
from g_regime5m import *
print('TF', TF, 'min bars;', len(C), 'bars')
P = lambda name, **kw: print('%-46s' % name, run(**kw), flush=True)
B = dict(pct=40, n=3, thr=0.5, minslope=0.02, stop=0, scope='hours')
P('template settings', **B)
P('no past-cross filter', **dict(B, n=0))
for n, thr in ((2, 0.5), (3, 0.25), (3, 1.0), (4, 0.5), (5, 0.5)): P('last %d >= %.2f' % (n, thr), **dict(B, n=n, thr=thr))
for pct in (0, 20, 60): P('hist exit %d%%' % pct, **dict(B, pct=pct))
for ms in (None, 0.0, 0.03): P('min slope %s' % ms, **dict(B, minslope=ms))
P('stop 2 ATR', **dict(B, stop=2.0))
g = run(ret=True, **B); g['t'] = pd.to_datetime(g.t); w = g[g.t >= '2025-12-10']; x = w.net + COMM
print('NT window 2025-12-10..2026-10-27: %d trades, before commission $%.0f PF %.2f' % (len(w), x.sum(), x[x > 0].sum() / -x[x <= 0].sum()))
