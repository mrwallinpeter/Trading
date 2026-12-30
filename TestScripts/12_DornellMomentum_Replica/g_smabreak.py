"""Replica of DornellMacdCross5m, longs: SMA break or MACD hist cross signal, 1h SMA slope filter, ATR filter
(points), limit/market entry, stop/target in ATR, reverse exit, session close. 1 contract after commission."""
import sys; sys.path.insert(0, '.')
from m5 import *
A, B = '2021-12-10', '2026-12-10'
import os; TF = int(os.environ.get('TF', '5'))
d = add_end(load(), TF); d = d[(d.index > pd.Timestamp(A)) & (d.index <= pd.Timestamp(B))]
t1 = d.index.values.astype('datetime64[ns]').astype(np.int64); o1, h1, l1, c1 = d.Open.values, d.High.values, d.Low.values, d.Close.values
sess = d.sess.values.astype('datetime64[ns]').astype(np.int64); last = np.append(sess[1:] != sess[:-1], True)
b5 = bars(d, TF); b60 = bars(d, 60)
T = b5.index.values.astype('datetime64[ns]').astype(np.int64); H, L, C = b5.High.values, b5.Low.values, b5.Close.values
_, hist = macd_nt(C, 5, 36, 5); atr = atr_nt(H, L, C, 14)
T60 = b60.index.values.astype('datetime64[ns]').astype(np.int64); s60 = sma_nt(b60.Close.values, 20)
i60 = np.searchsorted(T60, T, 'right') - 1
hhmm = (pd.DatetimeIndex(b5.index).hour * 100 + pd.DatetimeIndex(b5.index).minute).values
MIN = 60 * 10**9
def slope(n):
    a = np.where(i60 >= 20 + n, s60[np.maximum(i60, 0)], np.nan); b = np.where(i60 >= 20 + n, s60[np.maximum(i60 - n, 0)], np.nan)
    return (a - b) / n / a * 100
SL3 = slope(3)
_, MACDD = None, None
from sim import area_series
_m, _s = macd_nt(C, 5, 36, 5)[0], None
AREAS = {}
def signed_area(hl=12.0, aatr=2760, deduct=True):
    key = (hl, aatr, deduct)
    if key not in AREAS:
        unit = atr_nt(H, L, C, aatr) / 100
        Hh, AR, _, _ = area_series(hist, unit, 41, hl, deduct)
        AREAS[key] = np.sign(Hh) * AR
    return AREAS[key]
SMAS = {}
def signals(kind, n):
    if kind == 'sma':
        if n not in SMAS: SMAS[n] = sma_nt(C, n)
        s = SMAS[n]; up = (C > s) & (np.roll(C, 1) <= np.roll(s, 1)); dn = (C < s) & (np.roll(C, 1) >= np.roll(s, 1))
    else:
        up = (hist > 0) & (np.roll(hist, 1) <= 0); dn = (hist < 0) & (np.roll(hist, 1) >= 0)
    ok = np.arange(len(C)) > 60
    return up & ok, dn & ok
def sim(kind='sma', n=20, frm=1300, to=2100, lim=0.0, minatr=0, maxatr=0, minslope=0.02, stop=2.0, tgt=2.0, rev=True, slip=TICK, minarea=None, maxarea=None, hl=12.0, aatr=2760):
    up, dn = signals(kind, n); revT = T[dn]
    sig = np.where(up & (hhmm >= frm) & (hhmm < to))[0]
    SA = signed_area(hl, aatr) if (minarea is not None or maxarea is not None) else None
    out = []; free = -1
    for k in sig:
        if T[k] < free: continue
        if minslope is not None and not (SL3[k] >= minslope): continue
        if minarea is not None and not (SA[k] >= minarea): continue
        if maxarea is not None and not (SA[k] <= maxarea): continue
        a = atr[k]
        if (minatr and a < minatr) or (maxatr and a > maxatr): continue
        j = np.searchsorted(t1, T[k], 'right'); fill = None
        if lim > 0:
            Lm = float(rt(C[k] - lim * a)); dl = T[min(k + 2, len(T) - 1)]
            while j < len(t1) and t1[j] <= dl:
                if o1[j] < Lm: fill = o1[j]; break
                if l1[j] < Lm: fill = Lm; break
                j += 1
        elif j < len(t1) and sess[j] == sess[j - 1]: fill = o1[j]
        if fill is None: continue
        S = float(rt(fill - stop * a)) if stop else -1e9; P = float(rt(fill + tgt * a)) if tgt else 1e9
        r = np.searchsorted(revT, t1[j] - MIN, 'left'); rnext = revT[r] if (rev and r < len(revT)) else 2**62
        ex = None; jj = j
        while jj < len(t1):
            if jj > j and t1[jj] - MIN >= rnext: ex = o1[jj]; break
            if o1[jj] <= S and jj > j: ex = o1[jj] - slip; break
            if l1[jj] <= S: ex = S - slip; break
            if h1[jj] > P: ex = P; break
            if last[jj]: ex = c1[jj] - slip; break
            jj += 1
        if ex is None: break
        out.append((pd.Timestamp(t1[j]).year, (ex - fill) * PV - COMM)); free = t1[jj]
    g = pd.DataFrame(out, columns=['y', 'net'])
    if not len(g): return 'no trades'
    w = g.net[g.net > 0].sum(); l = -g.net[g.net <= 0].sum(); eq = g.net.cumsum(); dd = (eq - np.maximum.accumulate(np.maximum(eq, 0))).min()
    return '%5d tr  net $%7.0f  PF %.2f  avg $%5.1f  DD $%6.0f  yrs %s' % (len(g), g.net.sum(), w / l, g.net.mean(), dd, g.groupby('y').net.sum().round(0).astype(int).tolist())
if __name__ == '__main__':
    U = dict(frm=1300, lim=0.0, minatr=5, minslope=0.05, stop=2, tgt=2, rev=True)   # the user's last NT run (#47)
    P = lambda name, **kw: print('%-44s' % name, sim(**kw), flush=True)
    print('years 2021(Dec) 2022 2023 2024 2025 2026; 1 contract, commission $1.30 + 1 tick slip on stops')
    P('MACD cross, your run #47 settings', kind='macd', **U)
    P('SMA20 break, your run #47 settings', kind='sma', **U)
    P('SMA20 break, #37 (slope 0.02)', kind='sma', **dict(U, minslope=0.02))
    print('-- SMA break, base = #47 settings, one change at a time')
    for n in (10, 15, 30, 50, 100): P('SMA %d' % n, kind='sma', **dict(U, n=n))
    for ms in (None, 0.0, 0.02, 0.03, 0.08): P('min slope %s' % ms, kind='sma', **dict(U, minslope=ms))
    for la in (0.05, 0.1, 0.2, 0.3): P('limit %.2f ATR' % la, kind='sma', **dict(U, lim=la))
    for ma in (0, 3, 4, 6, 8): P('min ATR %s' % ma, kind='sma', **dict(U, minatr=ma))
    P('reverse exit off', kind='sma', **dict(U, rev=False))
    for s, t in ((1, 2), (1.5, 2), (2, 3), (3, 3), (2, 0), (1, 1)): P('stop %s target %s' % (s, t), kind='sma', **dict(U, stop=s, tgt=t))
    P('entries 14-21', kind='sma', **dict(U, frm=1400))
