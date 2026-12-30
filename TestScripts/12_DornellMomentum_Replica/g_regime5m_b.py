import sys; sys.path.insert(0, '.')
from g_regime5m import *
P = lambda name, **kw: print('%-58s' % name, run(**kw), flush=True)
for ms in (None, 0.02):
    for pct, stop in ((0, 0), (40, 0), (0, 2.0)):
        base = dict(pct=pct, stop=stop, minslope=ms)
        print('\n== slope %s, hist exit %d%%, stop %s' % (ms, pct, stop))
        P('no past-cross filter', **base)
        for scope in ('all', 'hours'):
            for n in (3, 5, 10, 20):
                for thr in (0.0, 0.25, 0.5):
                    P('%-5s last %2d crosses mean >= %.2f ATR' % (scope, n, thr), **dict(base, n=n, thr=thr, scope=scope))
                P('%-5s last %2d crosses win rate >= 50%%' % (scope, n), **dict(base, n=n, thr=0.5, measure='win', scope=scope))
