import sys; sys.path.insert(0,'.')
from sim import *
from trig import chart_trigger, cross_ids
from g_overnight import st
def wilder(x, n):
    out = np.empty(len(x)); v = 0.0
    for i, xi in enumerate(x):
        v = xi if i == 0 else v + (xi - v) / n; out[i] = v
    return out
def ind(mk):
    C, H, L, n = mk.C, mk.H, mk.L, mk.n
    a9 = mk.atr920; age = mk.age; I = {}
    mv = np.diff(C, prepend=C[0]) / a9 * 100
    for fade in (4.0, 0.0):
        pa = np.zeros(n); s = 0.0
        for i in range(n):
            if age[i] <= 0: s = 0.0
            w = 0.5 ** (age[i] / fade) if fade else 1.0
            s += mv[i] * w; pa[i] = s
        I['parea_f%d' % fade] = pa
    for w in (4, 6):
        sl = np.full(n, np.nan); x = np.arange(w); xm = x.mean()
        for i in range(w, n):
            y = C[i - w + 1:i + 1]; b = ((x - xm) * (y - y.mean())).sum() / ((x - xm) ** 2).sum()
            r = np.corrcoef(x, y)[0, 1] if y.std() > 0 else 0
            sl[i] = b / a9[i] * r * r * (1 if b > 0 else 1)
        I['lr%d' % w] = sl
    up = np.diff(C, prepend=C[0]) > 0; hl = np.diff(L, prepend=L[0]) > 0
    cnt = np.zeros(n, int); cl = np.zeros(n, int); c = 0; c2 = 0
    for i in range(n):
        if age[i] <= 0: c = 0; c2 = 0
        c += up[i]; c2 += hl[i]; cnt[i] = c; cl[i] = c2
    I['hc'] = cnt; I['hl'] = cl
    tr = np.maximum(H - L, np.maximum(abs(H - np.roll(C, 1)), abs(L - np.roll(C, 1))))
    dmp = np.where((H - np.roll(H, 1) > np.roll(L, 1) - L) & (H - np.roll(H, 1) > 0), H - np.roll(H, 1), 0)
    dmm = np.where((np.roll(L, 1) - L > H - np.roll(H, 1)) & (np.roll(L, 1) - L > 0), np.roll(L, 1) - L, 0)
    atr = wilder(tr, 14); dip = 100 * wilder(dmp, 14) / atr; dim = 100 * wilder(dmm, 14) / atr
    dx = 100 * abs(dip - dim) / np.maximum(dip + dim, 1e-9); adx = wilder(dx, 14)
    I['adx'] = adx; I['adx_up'] = adx > np.roll(adx, 1); I['di'] = dip > dim
    m = np.diff(C, prepend=C[0])
    tsi = 100 * ema(ema(m, 25), 13) / np.maximum(ema(ema(abs(m), 25), 13), 1e-9)
    I['tsi'] = tsi; I['tsi_sig'] = ema(tsi, 7)
    return I
def edge(cond):
    p = np.roll(cond, 1); p[0] = False; return cond & ~p
tests = [('area >= 40 (generic ref)', lambda mk, I: mk.area >= 40, True)]
for f in (4, 0):
    for x in (50, 75, 100, 150, 200): tests.append(('price area fade%d >= %d' % (f, x), lambda mk, I, f=f, x=x: I['parea_f%d' % f] >= x, True))
for w in (4, 6):
    for x in (0.15, 0.25, 0.35, 0.5): tests.append(('linreg%d slope*R2 >= %.2f ATR' % (w, x), lambda mk, I, w=w, x=x: I['lr%d' % w] >= x, True))
for k, wmax in ((2, 2), (3, 3), (3, 4), (4, 5)):
    tests.append(('higher closes %d within %d bars' % (k, wmax), lambda mk, I, k=k, wmax=wmax: (I['hc'] >= k) & (mk.age + 1 <= wmax), True))
    tests.append(('higher lows %d within %d bars' % (k, wmax), lambda mk, I, k=k, wmax=wmax: (I['hl'] >= k) & (mk.age + 1 <= wmax), True))
for x in (20, 25, 30):
    tests.append(('ADX>=%d rising, DI+>DI- (in up stretch)' % x, lambda mk, I, x=x: (I['adx'] >= x) & I['adx_up'] & I['di'], True))
    tests.append(('ADX>=%d rising, DI+>DI- (standalone)' % x, lambda mk, I, x=x: edge((I['adx'] >= x) & I['adx_up'] & I['di']), False))
for x in (0, 10, 20, 30):
    tests.append(('TSI>=%d and > signal (in up stretch)' % x, lambda mk, I, x=x: (I['tsi'] >= x) & (I['tsi'] > I['tsi_sig']), True))
    tests.append(('TSI crosses above %d (standalone)' % x, lambda mk, I, x=x: edge(I['tsi'] >= x) & (I['tsi'] > I['tsi_sig']), False))
M = {w: Market(*ab) for w, ab in {'5y': ('2021-12-10', '2026-12-10'), '26': ('2025-12-10', '2026-12-10')}.items()}
II = {w: ind(mk) for w, mk in M.items()}
rows = []
for name, f, up in tests:
    r = {'trigger': name}
    for w, mk in M.items():
        c = chart_trigger(mk, f(mk, II[w]), need_up=up)
        c = [x + (1,) for x in c]
        s = st(run(mk, c, {})) if c else dict(n=0, net=0, pf=0, dd=0, yrs=[])
        r[w + '_n'] = s['n']; r[w + '_net'] = s['net']; r[w + '_pf'] = s['pf']; r[w + '_dd'] = s['dd']
        if w == '5y': r['yrs'] = s['yrs']
    rows.append(r); print(r, flush=True)
R = pd.DataFrame(rows); R.to_pickle('g_alt5.pkl')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 100)
print(R.sort_values('5y_net', ascending=False).to_string())
