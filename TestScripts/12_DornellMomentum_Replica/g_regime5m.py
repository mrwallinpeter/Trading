"""5m MACD 5/36/5 hist cross up (longs). Exit: hist <= pct% of its largest bar since the cross (or hist <= 0),
at the 5m close -> next 1m open; optional stop/target in ATR; session close.
Regime filter: virtual result of each past cross (buy cross close, sell at the same hist exit, in ATR of the
cross bar); trade only if mean (or win rate) of the last n crosses >= thr."""
import sys; sys.path.insert(0, '.')
from g_smabreak import *
up = np.where((hist > 0) & (np.roll(hist, 1) <= 0) & (np.arange(len(C)) > 60))[0]
inh = lambda frm: (hhmm[up] >= frm) & (hhmm[up] < 2100)
EX, V = {}, {}
def prep(pct):
    if pct in EX: return
    n = len(C); E = np.empty(len(up), int)
    for i, k in enumerate(up):
        mx = hist[k]; m = k + 1
        while m < n:
            if hist[m] <= 0: break
            if hist[m] > mx: mx = hist[m]
            if pct > 0 and hist[m] <= pct / 100.0 * mx: break
            m += 1
        E[i] = min(m, n - 1)
    EX[pct] = E; V[pct] = (C[E] - C[up]) / atr[up]
RG = {}
def regime(pct, n, measure, scope, frm):
    key = (pct, n, measure, scope, frm)
    if key not in RG:
        prep(pct); v = V[pct]
        sub = np.arange(len(up)) if scope == 'all' else np.where(inh(frm))[0]
        x = v[sub] if measure == 'mean' else (v[sub] > 0).astype(float)
        r = pd.Series(x).rolling(n).mean().values
        p = np.searchsorted(sub, np.arange(len(up)), 'left') - 1
        RG[key] = np.where(p >= n - 1, r[np.maximum(p, 0)], np.nan)
    return RG[key]
def run(pct=40, n=0, thr=0.0, measure='mean', scope='all', frm=1300, minslope=None, stop=2.0, tgt=0.0, minatr=0, slip=TICK, ret=False, mask=None):
    prep(pct); E = EX[pct]; rg = regime(pct, n, measure, scope, frm) if n else None
    ok = inh(frm); out = []; free = -1
    for i, k in enumerate(up):
        if not ok[i] or T[k] < free: continue
        if minslope is not None and not (SL3[k] >= minslope): continue
        a = atr[k]
        if minatr and a < minatr: continue
        if n and not (rg[i] >= thr): continue
        if mask is not None and not mask[k]: continue
        j = np.searchsorted(t1, T[k], 'right')
        if j >= len(t1) or sess[j] != sess[j - 1]: continue
        fill = o1[j]; S = float(rt(fill - stop * a)) if stop else -1e9; P = float(rt(fill + tgt * a)) if tgt else 1e9
        te = T[E[i]]; ex = None; jj = j
        while jj < len(t1):
            if jj > j and t1[jj] - MIN >= te: ex = o1[jj]; break
            if o1[jj] <= S and jj > j: ex = o1[jj] - slip; break
            if l1[jj] <= S: ex = S - slip; break
            if h1[jj] > P: ex = P; break
            if last[jj]: ex = c1[jj] - slip; break
            jj += 1
        if ex is None: break
        out.append((pd.Timestamp(t1[j]).year, (ex - fill) * PV - COMM, t1[j], t1[jj])); free = t1[jj]
    g = pd.DataFrame(out, columns=['y', 'net', 't', 'x'])
    if ret: return g
    if len(g) < 5: return '%d trades' % len(g)
    w = g.net[g.net > 0].sum(); l = -g.net[g.net <= 0].sum(); eq = g.net.cumsum(); dd = (eq - np.maximum.accumulate(np.maximum(eq, 0))).min()
    return '%5d tr  net $%7.0f  PF %.2f  avg $%5.1f  DD $%6.0f  yrs %s' % (len(g), g.net.sum(), w / l, g.net.mean(), dd, g.groupby('y').net.sum().round(0).astype(int).tolist())
if __name__ == '__main__':
    P = lambda name, **kw: print('%-52s' % name, run(**kw), flush=True)
    print('longs, 13-21, market entry, 1 contract after commission; years 2021(Dec)..2026')
    print('== exits only (no past-cross filter)')
    for ms in (None, 0.02):
        for pct in (0, 20, 40, 60, 80):
            for stop in (2.0, 0):
                P('slope %-5s hist exit %2d%%  stop %s' % (ms, pct, stop), pct=pct, minslope=ms, stop=stop)
