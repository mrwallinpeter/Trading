import sys; sys.path.insert(0, '.')
exec(open('g_regime_sma.py').read().split("P = lambda")[0])
M = above & (slope(5) >= 0)
prep(20); RG20 = regime(20, 3, 'mean', 'hours', 1300)
sma5 = sma_nt(C, 20)
def exitbars(pct=20, fallk=0, smax=False):
    n = len(C); E = np.empty(len(up), int)
    for i, k in enumerate(up):
        mx = hist[k]; m = k + 1; r = 0
        while m < n:
            h = hist[m]
            if h <= 0: break
            if h > mx: mx = h
            if pct > 0 and h <= pct / 100.0 * mx: break
            fall = h < hist[m - 1]; r = r + 1 if fall else 0
            if fallk and r >= fallk: break
            if smax and fall and C[m] < sma5[m]: break
            m += 1
        E[i] = min(m, n - 1)
    return E
def run2(E, act=None, trail=None, stop=0.0, slip=TICK, frm=1300):
    ok = inh(frm); out = []; free = -1
    for i, k in enumerate(up):
        if not ok[i] or T[k] < free or not M[k] or not (RG20[i] >= 0.5): continue
        a = atr[k]; j = np.searchsorted(t1, T[k], 'right')
        if j >= len(t1) or sess[j] != sess[j - 1]: continue
        fill = o1[j]; S = float(rt(fill - stop * a)) if stop else -1e9; best = fill; te = T[E[i]]; ex = None; jj = j
        while jj < len(t1):
            if jj > j and t1[jj] - MIN >= te: ex = o1[jj]; break
            if o1[jj] <= S and jj > j: ex = o1[jj] - slip; break
            if l1[jj] <= S: ex = S - slip; break
            if last[jj]: ex = c1[jj] - slip; break
            best = max(best, h1[jj])
            if trail and best >= fill + act * a: S = max(S, float(rt(best - trail * a)))
            jj += 1
        if ex is None: break
        out.append((pd.Timestamp(t1[j]).year, (ex - fill) * PV - COMM, (t1[jj] - t1[j]) / MIN))
    g = pd.DataFrame(out, columns=['y', 'net', 'mins'])
    w = g.net[g.net > 0].sum(); l = -g.net[g.net <= 0].sum(); eq = g.net.cumsum(); dd = (eq - np.maximum.accumulate(np.maximum(eq, 0))).min()
    return '%5d tr  net $%6.0f  PF %.2f  avg $%4.1f  DD $%5.0f  med %2.0f min  yrs %s' % (len(g), g.net.sum(), w / l, g.net.mean(), dd, g.mins.median(), g.groupby('y').net.sum().round(0).astype(int).tolist())
P = lambda name, E, **kw: print('%-44s' % name, run2(E, **kw), flush=True)
E20 = EX[20]
print('5m template entries (MACD cross, 15m>1h + slope(5)>=0, past crosses 3/0.5), 1 contract after commission')
P('hist exit 20% (template)', E20)
for pct in (30, 50): P('hist exit %d%%' % pct, exitbars(pct))
print('-- + trailing stop once the trade is +act ATR (on 1m highs)')
for act in (0.5, 1.0, 1.5, 2.0):
    for tr in (0.5, 1.0, 1.5):
        if tr <= act + 0.5: P('act %.1f trail %.1f' % (act, tr), E20, act=act, trail=tr)
print('-- + histogram falling k bars in a row')
for kk in (2, 3, 4): P('falling %d bars' % kk, exitbars(20, fallk=kk))
print('-- + close below 5m SMA20 while the histogram falls')
P('below 5m SMA + hist falling', exitbars(20, smax=True))
print('-- combos')
P('trail act 1.0/1.0 + hist exit 0% (hold to cross)', EX[0] if 0 in EX else (prep(0) or EX[0]), act=1.0, trail=1.0)
P('trail act 1.0/1.0 + safety stop 4', E20, act=1.0, trail=1.0, stop=4.0)
P('safety stop 4 only', E20, stop=4.0)
