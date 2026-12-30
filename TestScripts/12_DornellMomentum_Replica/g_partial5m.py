import sys; sys.path.insert(0, '.')
exec(open('g_exits5m.py').read().split('P = lambda name, E')[0])
E20 = EX[20]
def run3(x=None, f=0.5, be=False, stop=0.0, slip=TICK):
    """Partial f of the position at +x ATR (limit, filled when the 1m high trades through); rest at the hist exit.
    be: after the partial, stop the rest at the entry price. Result per 1 contract (fractions), commission per contract."""
    ok = inh(1300); out = []; free = -1
    for i, k in enumerate(up):
        if not ok[i] or T[k] < free or not M[k] or not (RG20[i] >= 0.5): continue
        a = atr[k]; j = np.searchsorted(t1, T[k], 'right')
        if j >= len(t1) or sess[j] != sess[j - 1]: continue
        fill = o1[j]; S = float(rt(fill - stop * a)) if stop else -1e9; te = T[E20[i]]
        P1 = float(rt(fill + x * a)) if x else 1e9; got = False; ex = None; jj = j
        while jj < len(t1):
            if jj > j and t1[jj] - MIN >= te: ex = o1[jj]; break
            if o1[jj] <= S and jj > j: ex = o1[jj] - slip; break
            if l1[jj] <= S: ex = S - slip; break
            if not got and h1[jj] > P1:
                got = True
                if be: S = max(S, fill)
            if last[jj]: ex = c1[jj] - slip; break
            jj += 1
        if ex is None: break
        pts = (f * (P1 - fill) + (1 - f) * (ex - fill)) if got else (ex - fill)
        out.append((pd.Timestamp(t1[j]).year, pts * PV - COMM, got)); free = t1[jj]
    g = pd.DataFrame(out, columns=['y', 'net', 'got'])
    w = g.net[g.net > 0].sum(); l = -g.net[g.net <= 0].sum(); eq = g.net.cumsum(); dd = (eq - np.maximum.accumulate(np.maximum(eq, 0))).min()
    return '%5d tr  net $%6.0f  PF %.2f  DD $%5.0f  partial hit %2.0f%%  yrs %s' % (len(g), g.net.sum(), w / l, dd, 100 * g.got.mean(), g.groupby('y').net.sum().round(0).astype(int).tolist())
P = lambda name, **kw: print('%-40s' % name, run3(**kw), flush=True)
print('template entries + hist exit 20%; per contract after commission')
P('no partial (template)')
for f in (0.5, 0.33):
    for x in (0.5, 1.0, 1.5, 2.0, 3.0):
        P('%.0f%% at +%.1f ATR' % (f * 100, x), x=x, f=f)
for x in (1.0, 2.0): P('50%% at +%.1f ATR, rest stop to breakeven' % x, x=x, f=0.5, be=True)
