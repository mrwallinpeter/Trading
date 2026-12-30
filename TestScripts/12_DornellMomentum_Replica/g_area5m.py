import sys; sys.path.insert(0, '.')
from g_smabreak import *
U = dict(frm=1300, lim=0.0, minatr=5, minslope=0.05, stop=2, tgt=2, rev=True)   # run #47
P = lambda name, **kw: print('%-40s' % name, sim(**kw), flush=True)
SA = signed_area()
for kind in ('sma', 'macd'):
    up, _ = signals(kind, 20); k = np.where(up & (hhmm >= 1300) & (hhmm < 2100))[0]
    print('\n%s: area at signals (%% of ATR(2760), half-life 12, deduct) p10/25/50/75/90:' % kind, np.round(np.nanpercentile(SA[k], [10, 25, 50, 75, 90]), 1))
for kind, base in (('sma', dict(U, minslope=0.02)), ('sma', U), ('macd', U)):
    print('\n== %s, base %s' % (kind, base))
    P('no area filter', kind=kind, **base)
    for ma in ((0, 5, 10, 20, 30, 50, 80) if kind == 'sma' else (5, 10, 15, 20, 30)):
        P('min area %s' % ma, kind=kind, **dict(base, minarea=ma))
    if kind == 'sma':
        for mx in (20, 40, 80): P('max area %s' % mx, kind=kind, **dict(base, maxarea=mx))
        for hl in (0, 4, 30): P('min area 20, half-life %s' % hl, kind=kind, **dict(base, minarea=20, hl=hl))
