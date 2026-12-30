import sys; sys.path.insert(0, '.')
exec(open('g_regime_sma.py').read().split("P = lambda")[0])      # 5m replica (T, up, EX, V, inh ...)
import sim
mk = sim.Market('2021-12-10', '2026-12-10'); cands = sim.area_cands(mk)
BASE = {'max_ext': 2.0}
def st(g):
    pnl = g.pnl.values - sim.COMM * g.qty.values; w = pnl[pnl > 0].sum(); l = -pnl[pnl <= 0].sum()
    eq = np.cumsum(pnl); dd = (eq - np.maximum.accumulate(np.maximum(eq, 0))).min()
    y = pd.Series(pnl).groupby(g.entry_time.dt.year.values).sum() / 1000
    return '%4d tr  net $%5.1fk  PF %.2f  DD $%5.1fk  yrs %s' % (len(g), pnl.sum() / 1000, w / l, dd / 1000, [round(v, 1) for v in y.values])
P = lambda name, mask=None: print('%-46s' % name, st(sim.run(mk, cands, dict(BASE, **({'mask': mask} if mask is not None else {})))), flush=True)
T15 = mk.T
# A: 5m past crosses (in-hours up crosses, hist exit 20%), only those completed by the 15m decision bar's close
prep(20); sub = np.where(inh(1300))[0]; v5 = V[20][sub]; tc = T[EX[20][sub]]
c = np.searchsorted(tc, T15, 'right')
def regime5(n):
    cs = np.concatenate([[0], np.cumsum(v5)])
    return np.where(c >= n, (cs[np.minimum(c, len(v5))] - cs[np.maximum(c - n, 0)]) / n, np.nan)
# B: the 15m chart's own MACD 5/36/5 up crosses, same virtual exit (hist <= 20% of max), in ATR(14) of 15m
C15 = mk.C; _, h15 = macd_nt(C15, 5, 36, 5); a15m = mk.atr14
hh15 = (pd.DatetimeIndex(pd.to_datetime(T15)).hour * 100 + pd.DatetimeIndex(pd.to_datetime(T15)).minute).values
u15 = np.where((h15 > 0) & (np.roll(h15, 1) <= 0) & (np.arange(len(C15)) > 60) & (hh15 >= 1300) & (hh15 < 2100))[0]
E15 = np.empty(len(u15), int)
for q, k in enumerate(u15):
    mx = h15[k]; m = k + 1
    while m < len(C15):
        if h15[m] <= 0: break
        mx = max(mx, h15[m])
        if h15[m] <= 0.2 * mx: break
        m += 1
    E15[q] = min(m, len(C15) - 1)
v15 = (C15[E15] - C15[u15]) / a15m[u15]; c15 = np.searchsorted(E15, np.arange(len(C15)), 'right')
def regime15(n):
    cs = np.concatenate([[0], np.cumsum(v15)])
    return np.where(c15 >= n, (cs[np.minimum(c15, len(v15))] - cs[np.maximum(c15 - n, 0)]) / n, np.nan)
print('15m strategy (Dornell_Baseline + max distance 2.0), 12 contracts after commission; years 2021(Dec)..2026')
P('reference')
for n in (3, 5):
    r = regime5(n)
    for thr in (-0.25, 0.0, 0.25, 0.5):
        P('A: 5m last %d crosses avg >= %.2f ATR' % (n, thr), ~(r < thr))
for n in (3, 5):
    r = regime15(n)
    for thr in (-0.25, 0.0, 0.25, 0.5):
        P('B: 15m last %d crosses avg >= %.2f ATR' % (n, thr), ~(r < thr))
