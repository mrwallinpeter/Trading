"""Replica of DornellMacdCross5m (defaults): 5m MACD 5/36/5 histogram zero cross up, entry hours
14-21, limit 0.1 ATR(14) valid 2 bars, stop 2 ATR, target 3 ATR, session close, 1 contract.
Varies the 1h SMA minimum slope."""
import sys; sys.path.insert(0, '.')
from m5 import *
A, B = '2021-12-10', '2026-12-10'
d = add_end(load(), 5); d = d[(d.index > pd.Timestamp(A)) & (d.index <= pd.Timestamp(B))]
t1 = d.index.values.astype('datetime64[ns]').astype(np.int64); o1, h1, l1, c1 = d.Open.values, d.High.values, d.Low.values, d.Close.values
sess = d.sess.values.astype('datetime64[ns]').astype(np.int64); last = np.append(sess[1:] != sess[:-1], True)
b5 = bars(d, 5); b60 = bars(d, 60)
T = b5.index.values.astype('datetime64[ns]').astype(np.int64); H, L, C = b5.High.values, b5.Low.values, b5.Close.values
_, hist = macd_nt(C, 5, 36, 5); atr = atr_nt(H, L, C, 14)
T60 = b60.index.values.astype('datetime64[ns]').astype(np.int64); s60 = sma_nt(b60.Close.values, 20)
i60 = np.searchsorted(T60, T, 'right') - 1
hhmm = (pd.DatetimeIndex(b5.index).hour * 100 + pd.DatetimeIndex(b5.index).minute).values
def slope(n):
    a = np.where(i60 >= 20 + n, s60[np.maximum(i60, 0)], np.nan); b = np.where(i60 >= 20 + n, s60[np.maximum(i60 - n, 0)], np.nan)
    return (a - b) / n / a * 100
sig = np.where((hist > 0) & (np.roll(hist, 1) <= 0) & (hhmm >= 1400) & (hhmm < 2100) & (np.arange(len(C)) > 50))[0]
def sim(minslope, nbars=3, lim=0.1, stop=2.0, tgt=3.0, slip=TICK):
    sl = slope(nbars); out = []; free = -1
    for k in sig:
        if T[k] < free: continue
        if minslope is not None and not (sl[k] >= minslope): continue
        a = atr[k]; Lm = float(rt(C[k] - lim * a)); dl = T[min(k + 2, len(T) - 1)]
        j = np.searchsorted(t1, T[k], 'right'); fill = None
        while j < len(t1) and t1[j] <= dl:
            if o1[j] < Lm: fill = o1[j]; break
            if l1[j] < Lm: fill = Lm; break
            j += 1
        if fill is None: continue
        S = float(rt(fill - stop * a)); P = float(rt(fill + tgt * a)); ex = None; jj = j
        while jj < len(t1):
            if jj > j or True:
                if o1[jj] <= S and jj > j: ex = o1[jj] - slip; break
                if l1[jj] <= S: ex = S - slip; break
                if h1[jj] > P: ex = P; break
            if last[jj]: ex = c1[jj] - slip; break
            jj += 1
        if ex is None: break
        out.append((pd.Timestamp(t1[j]).year, (ex - fill) * PV - COMM)); free = t1[jj]
    g = pd.DataFrame(out, columns=['y', 'net'])
    w = g.net[g.net > 0].sum(); l = -g.net[g.net <= 0].sum(); eq = g.net.cumsum(); dd = (eq - np.maximum.accumulate(np.maximum(eq, 0))).min()
    return '%5d trades  net $%7.0f  PF %.2f  avg $%5.1f  DD $%6.0f  years %s' % (len(g), g.net.sum(), w / l, g.net.mean(), dd, (g.groupby('y').net.sum()).round(0).astype(int).tolist())
print('slope over 3 1h bars, % of price per 1h bar; 1 contract MES after commission')
for ms in (None, -0.03, -0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05):
    print('min slope %-6s' % ms, sim(ms), flush=True)
print('\nslope over 1 / 5 bars at min 0.01:')
for nb in (1, 5): print('bars %d' % nb, sim(0.01, nbars=nb))
v = slope(3)[sig]; print('\nslope at signals: p10 %.3f p25 %.3f median %.3f p75 %.3f p90 %.3f' % tuple(np.nanpercentile(v, [10, 25, 50, 75, 90])))
