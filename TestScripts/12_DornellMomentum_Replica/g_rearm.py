import sys; sys.path.insert(0,'.')
from sim import *
from sim import _ny
from g_overnight import st

def momentum(mk, restart=None, X=50, start2=40, endhist=20.0, max_restarts=1):
    """Area momentum (longs+shorts) with optional restart after a 'smaller histogram' end.
    Returns state, id, wave peak (for exits)."""
    n = mk.n; H = mk.hist; state = np.zeros(n, int); mid = np.full(n, -1, int); wpk = mk.hmax.copy()
    s = 0; over = False; idn = 0; peak = 0.0; trough = 0.0; a2 = 0.0; age2 = 0; nre = 0; prev = 0.0; inwave2 = False
    for i in range(n):
        h = H[i]
        if mk.age[i] == 0:
            over = False; nre = 0; inwave2 = False
        if s != 0 and s * h < 0: s = 0
        cur = peak if inwave2 else mk.hmax[i]
        if inwave2: peak = max(peak, abs(h)); cur = peak
        if s != 0 and abs(h) <= cur * endhist / 100:
            s = 0; over = True; trough = abs(h); a2 = 0.0; age2 = 0
        if s == 0 and not over and mk.area[i] >= 40:
            s = 1 if h > 0 else -1; idn += 1
        elif s == 0 and over and restart and nre < max_restarts:
            if abs(h) < trough:
                trough = abs(h); a2 = 0.0; age2 = 0
            else:
                age2 += 1; inc = (abs(h) - trough) * 0.5 ** (age2 / 4.0)
                a2 += -inc if abs(h) < abs(prev) else inc
            go = (restart == 'R1' and abs(h) >= mk.hmax[i] * X / 100 and abs(h) > abs(prev)) or (restart == 'R2' and a2 >= start2)
            if go:
                s = 1 if h > 0 else -1; idn += 1; over = False; nre += 1; inwave2 = True; peak = abs(h)
        state[i] = s; mid[i] = idn if s != 0 else -1
        wpk[i] = peak if inwave2 else mk.hmax[i]
        prev = h
    return state, mid, wpk

def run2(mk, cands, p=None, retry=(), retry_bars=None, start_bar=None):
    """run() with retry: a rejection for a reason in `retry` does not use up the momentum's try
    (within retry_bars chart bars of the momentum start)."""
    p = dict(DEF, **(p or {})); q = pdir(p, 1)
    trades = []; entered = set(); free = -1
    for t_dec, i, m, ref, d in cands:
        if d < 0 or m in entered or t_dec < free: continue
        hh = pd.Timestamp(t_dec)
        r = filters(mk, i, hh.hour * 100 + hh.minute, mk.nyhhmm[i], q, d)
        if r:
            if r in retry and (retry_bars is None or i - start_bar[m] < retry_bars): continue
            entered.add(m); continue
        entered.add(m)
        if i < 14: continue
        tr, tfree = sim_trade(mk, t_dec, i, ref, q, d); free = tfree
        if tr is not None: trades.append(tr)
    df = pd.DataFrame(trades)
    for c in ['entry_time', 'exit_time']: df[c] = pd.to_datetime(df[c])
    return df

def cands_of(mk, state, mid):
    idx = np.where(state > 0)[0]
    sb = {}
    for i in idx: sb.setdefault(int(mid[i]), i)
    return [(mk.T[i], i, int(mid[i]), mk.C[i], 1) for i in idx], sb

tests = [('now', {}, {}),
         ('retry window', {}, dict(retry=('window',))),
         ('retry window, <=2 bars', {}, dict(retry=('window',), retry_bars=2)),
         ('retry window, <=4 bars', {}, dict(retry=('window',), retry_bars=4)),
         ('retry window+time', {}, dict(retry=('window', 'time'))),
         ('retry window+time, <=4 bars', {}, dict(retry=('window', 'time'), retry_bars=4)),
         ('retry all filters', {}, dict(retry=('window', 'time', '1h sma', 'natr'))),
         ('restart R1 50%', dict(restart='R1', X=50), {}), ('restart R1 70%', dict(restart='R1', X=70), {}), ('restart R1 100%', dict(restart='R1', X=100), {}),
         ('restart R2 30', dict(restart='R2', start2=30), {}), ('restart R2 40', dict(restart='R2', start2=40), {}),
         ('restart R1 70% wave-peak exit', dict(restart='R1', X=70, wave=True), {}), ('restart R2 40 wave-peak exit', dict(restart='R2', start2=40, wave=True), {}),
         ('restart R2 40, 2 restarts', dict(restart='R2', start2=40, max_restarts=2), {})]
for w, (a, b) in {'5y': ('2021-12-10', '2026-12-10'), '26': ('2025-12-10', '2026-12-10')}.items():
    mk = Market(a, b); hm0 = mk.hmax.copy()
    for name, mo, ro in tests:
        mo = dict(mo); wave = mo.pop('wave', False)
        s_, m_, wpk = momentum(mk, **mo)
        mk.hmax = wpk if wave else hm0
        c, sb = cands_of(mk, s_, m_)
        df = run2(mk, c, {}, start_bar=sb, **ro); mk.hmax = hm0
        r = st(df)
        print(w, '%-32s' % name, 'n', r['n'], 'net', r['net'], 'pf', r['pf'], 'dd', r['dd'], 'yrs', r['yrs'], flush=True)
