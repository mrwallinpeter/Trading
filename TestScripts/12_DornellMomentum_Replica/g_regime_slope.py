import sys; sys.path.insert(0, '.')
exec(open('g_regime_sma.py').read().split("P = lambda")[0])
P = lambda name, **kw: print('%-46s' % name, run(**kw), flush=True)
def win(**kw):
    g = run(ret=True, **kw); g['t'] = pd.to_datetime(g.t); w = g[g.t >= '2025-12-10']; x = w.net + COMM
    return '   NT window to 2026-10-27: %d tr, before comm. $%.0f PF %.2f' % (len(w), x.sum(), x[x > 0].sum() / -x[x <= 0].sum())
print('5m, MACD cross longs 13-21, market, past crosses 3/0.5, no stop; filter = 15m SMA > 1h SMA AND 1h slope(n) >= x')
for pct in (40, 20):
    B = dict(pct=pct, n=3, thr=0.5, stop=0, scope='hours', minslope=None)
    print('== hist exit %d%%' % pct)
    P('15m>1h only', mask=above, **B)
    P('15m>1h or 1h rising (current)', mask=SMAF, **B)
    for nb in (1, 3, 5):
        sl = slope(nb)
        for x in (0.0, 0.01, 0.02, 0.03):
            P('15m>1h and slope(%d) >= %.2f' % (nb, x), mask=above & (sl >= x), **B)
B = dict(pct=40, n=3, thr=0.5, stop=0, scope='hours', minslope=None)
print(win(mask=above & (slope(3) >= 0.02), **B))
