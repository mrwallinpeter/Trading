import sys; sys.path.insert(0, '.')
exec(open('g_regime_sma.py').read().split("P = lambda")[0])
SA = signed_area(12.0, 2760)
P = lambda name, **kw: print('%-44s' % name, run(**kw), flush=True)
def win(**kw):
    g = run(ret=True, **kw); g['t'] = pd.to_datetime(g.t); w = g[g.t >= '2025-12-10']; x = w.net + COMM
    return '   NT window to 2026-10-27: %d tr, before comm. $%.0f PF %.2f' % (len(w), x.sum(), x[x > 0].sum() / -x[x <= 0].sum())
print('5m, template (MACD cross longs 13-21, market, past crosses 3/0.5, 15m/1h SMA filter, no stop); years 2021(Dec)..2026')
for pct in (40, 20):
    B = dict(pct=pct, n=3, thr=0.5, stop=0, scope='hours', minslope=None)
    print('== hist exit %d%%' % pct)
    P('no area filter', mask=SMAF, **B); print(win(mask=SMAF, **B))
    for ma in (5, 10, 15, 20, 30):
        m = SMAF & (SA >= ma)
        P('min area %d' % ma, mask=m, **B)
        if ma == 10: print(win(mask=m, **B))
print('== exit 40%, min area 10, without past crosses filter')
P('no past crosses', mask=SMAF & (SA >= 10), **dict(pct=40, stop=0, minslope=None))
