import sys; sys.path.insert(0, '.')
from g_regime5m import *
P = lambda name, **kw: print('%-50s' % name, run(**kw), flush=True)
B = dict(minslope=0.02, stop=0, scope='hours')
print('== slope 0.02, no stop, in-hours crosses: n x threshold, hist exit 40%')
for n in (2, 3, 4):
    for thr in (0.25, 0.5, 0.75, 1.0):
        P('last %d mean >= %.2f' % (n, thr), **dict(B, pct=40, n=n, thr=thr))
print('== last 3 mean >= 0.5: hist exit %')
for pct in (0, 20, 30, 50, 60):
    P('hist exit %d%%' % pct, **dict(B, pct=pct, n=3, thr=0.5))
print('== last 3 mean >= 0.5, exit 40%: safety stop / slope / hours')
for st in (3.0, 4.0): P('stop %s ATR' % st, **dict(B, pct=40, n=3, thr=0.5, stop=st))
for ms in (None, 0.0, 0.01, 0.03): P('min slope %s' % ms, **dict(B, pct=40, n=3, thr=0.5, minslope=ms))
P('entries 14-21', **dict(B, pct=40, n=3, thr=0.5, frm=1400))
P('virtual results from all 24h crosses', **dict(B, pct=40, n=3, thr=0.5, scope='all'))
