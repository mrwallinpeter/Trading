"""Python replica of DornellMomentumStrategy v2 (long only, Dornell_Baseline settings) with a
pluggable momentum-start trigger. Times are Stockholm local (NT chart time), bar close stamps."""
import numpy as np, pandas as pd
from data import load, bars

TICK = 0.25
PV = 5.0
HTF_SAME = True    # NT: a 60m/240m bar closing with the chart bar is already processed
COMM = 1.30          # per contract round trip (applied in stats only)


def rt(x):
    return np.round(np.asarray(x) / TICK) * TICK


def ema(x, n):
    k = 2.0 / (1 + n)
    out = np.empty(len(x))
    v = x[0]
    for i, xi in enumerate(x):
        v = xi if i == 0 else k * xi + (1 - k) * v
        out[i] = v
    return out


def atr_nt(h, l, c, n):
    out = np.empty(len(c))
    for i in range(len(c)):
        if i == 0:
            out[i] = h[0] - l[0]
        else:
            tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
            m = min(i + 1, n)
            out[i] = ((m - 1) * out[i - 1] + tr) / m
    return out


def sma_nt(x, n):
    cs = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty(len(x))
    for i in range(len(x)):
        a = max(0, i - n + 1)
        out[i] = (cs[i + 1] - cs[a]) / (i + 1 - a)
    return out


def macd_nt(c, f, s, sm):
    line = ema(c, f) - ema(c, s)
    # NT: avg starts at 0 on bar 0 (macd is 0 there as both EMAs = input)
    avg = ema(line, sm)
    return line, line - avg


def area_series(diff, unit, warmup, halflife=4.0, deduct=True):
    """MacdArea.Update per chart bar: returns hist (% of ATR), area, histmax, crossage (NaN before warmup)."""
    n = len(diff)
    H = np.zeros(n); AR = np.zeros(n); HM = np.zeros(n); CA = np.full(n, -1, int)
    hist = 0.0; area = 0.0; hmax = 0.0; age = 0
    for i in range(n):
        u = unit[i]
        if i >= warmup and u > 0:
            hcur = diff[i] / u
            size = abs(hcur)
            if not (hist * hcur > 0):
                area = hmax = size; age = 0
            else:
                age += 1
                if halflife > 0:
                    size *= 0.5 ** (age / halflife)
                shrank = abs(hcur) < abs(hist)
                area += -size if (deduct and shrank) else size
                hmax = max(hmax, abs(hcur))
            hist = hcur
        H[i] = hist; AR[i] = area; HM[i] = hmax; CA[i] = age
    return H, AR, HM, CA


class Market:
    def __init__(self, start, end, df=None):
        df = load() if df is None else df
        d = df[(df.index > pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
        self.d = d
        self.t1 = d.index.values.astype('datetime64[ns]').astype(np.int64)
        self.o1 = d.Open.values; self.h1 = d.High.values; self.l1 = d.Low.values; self.c1 = d.Close.values
        self.v1 = d.Volume.values.astype(float)
        sess = d.sess.values.astype('datetime64[ns]').astype(np.int64)
        self.last_in_sess = np.append(sess[1:] != sess[:-1], True)
        b15 = bars(d, 15); b60 = bars(d, 60); b240 = bars(d, 240)
        self.b15 = b15
        T = b15.index.values.astype('datetime64[ns]').astype(np.int64)
        self.T = T
        O, H, L, C = (b15[c].values for c in ['Open', 'High', 'Low', 'Close'])
        self.O, self.H, self.L, self.C = O, H, L, C
        self.V = b15.Volume.values.astype(float)
        n = len(C)
        self.n = n
        self.atr920 = atr_nt(H, L, C, 920)
        self.atr14 = atr_nt(H, L, C, 14)
        self.atr8 = atr_nt(H, L, C, 8)
        self.sma15 = sma_nt(C, 20)
        unit = self.atr920 / 100
        self.unit = unit
        self.mline, md = macd_nt(C, 5, 36, 5)
        self.hist, self.area, self.hmax, self.age = area_series(md, unit, 41)
        _, sd = macd_nt(C, 20, 144, 20)
        self.hist1, _, self.hmax1, _ = area_series(sd, unit, 164)
        _, hd = macd_nt(C, 80, 576, 80)
        self.hist2, _, self.hmax2, _ = area_series(hd, unit, 656)
        # higher timeframes: last bar closed strictly before the chart close
        T60 = b60.index.values.astype('datetime64[ns]').astype(np.int64)
        T240 = b240.index.values.astype('datetime64[ns]').astype(np.int64)
        s60 = sma_nt(b60.Close.values, 20); s240 = sma_nt(b240.Close.values, 20)
        a60 = atr_nt(b60.High.values, b60.Low.values, b60.Close.values, 8)
        a240 = atr_nt(b240.High.values, b240.Low.values, b240.Close.values, 8)
        side = 'right' if HTF_SAME else 'left'
        i60 = np.searchsorted(T60, T, side) - 1
        i240 = np.searchsorted(T240, T, side) - 1
        self.i60, self.i240 = i60, i240
        g = lambda arr, idx: np.where(idx >= 0, arr[np.maximum(idx, 0)], np.nan)
        self.s1h = g(s60, i60); self.s1h_prev = g(s60, i60 - 1)
        self.s4h = g(s240, i240)
        self.stopatr1 = np.where(i60 >= 1, g(a60, i60), np.nan)
        self.stopatr2 = np.where(i240 >= 1, g(a240, i240), np.nan)
        # 15m series value at a chart close: previous bar (processed after the chart bar)
        idx = np.arange(n)
        self.s15 = self.sma15.copy()     # NT: the 15m series bar closing with the chart bar is already in
        cb1 = idx
        self.sma_ok = (cb1 >= 19) & (i60 >= 19)
        self.stacked = (cb1 >= 20) & (i60 >= 20) & (i240 >= 20) & (self.s15 > self.s1h) & (self.s1h > self.s4h)
        # local and New York clock of the chart close
        loc = pd.DatetimeIndex(b15.index)
        self.hhmm = (loc.hour * 100 + loc.minute).values
        ny = loc.tz_localize('Europe/Stockholm', ambiguous='NaT', nonexistent='NaT').tz_convert('America/New_York')
        self.nyhhmm = np.nan_to_num((ny.hour * 100 + ny.minute).values, nan=-1).astype(int)
        self.k_after = np.searchsorted(self.t1, T, 'right')    # first 1m bar after each chart close

    # ---- baseline momentum (area) -------------------------------------------------
    def area_momentum(self, start=40.0, endhist=20.0):
        n = self.n
        state = np.zeros(n, int); mid = np.full(n, -1, int)
        st = 0; over = False; idn = 0
        for i in range(n):
            h = self.hist[i]
            if self.age[i] == 0:
                over = False
            if st != 0 and st * h < 0:
                st = 0
            if st != 0 and abs(h) <= self.hmax[i] * endhist / 100:
                st = 0; over = True
            if st == 0 and not over and self.area[i] >= start:
                st = 1 if h > 0 else -1
                idn += 1
            state[i] = st; mid[i] = idn if st != 0 else -1
        return state, mid


DEF = dict(pullback=0.10, pb_bars=2, entry_from=1300, entry_to=2100, noentry=(1000, 1030), min_natr=0.1,
           sma=True, sma_rising=True, contracts=12, q=(5, 5), p1=0.10, p2=0.25, stop=0.4,
           histexit=20, slope=-40, slopebars=3, lvl_pct=(60, 80), lvl_k=(1.5, 2.0), peak=95,
           slip=1, fill_touch=False, sc_close=True)


def filters(mk, i, t_hhmm, t_ny, p, rising_override=True):
    if p['noentry'] and p['noentry'][0] <= t_ny < p['noentry'][1]:
        return 'window'
    if not (p['entry_from'] <= t_hhmm < p['entry_to']):
        return 'time'
    if p['sma']:
        if not mk.sma_ok[i]:
            return 'sma bars'
        if not (mk.s15[i] > mk.s1h[i]):
            if not (p['sma_rising'] and mk.i60[i] >= 20 and mk.s1h[i] > mk.s1h_prev[i]):
                return '1h sma'
    if p['min_natr'] > 0:
        if i < 8 or mk.atr8[i] / mk.C[i] * 100 < p['min_natr']:
            return 'natr'
    return None


def sim_trade(mk, t_dec, i, ref, p):
    """Entry decided at time t_dec (ns) with last closed chart bar i; ref = price the pullback is
    measured from. Returns dict or None (not filled) plus the time the strategy is free again."""
    t1, o1, h1, l1, c1 = mk.t1, mk.o1, mk.h1, mk.l1, mk.c1
    T = mk.T
    k = np.searchsorted(t1, t_dec, 'right')
    dl = T[min(i + p['pb_bars'], mk.n - 1)]
    if isinstance(ref, tuple):          # (ref, explicit limit price)
        ref, L = ref[0], float(rt(ref[1]))
    elif p['pullback'] > 0:
        L = float(rt(ref - p['pullback'] * mk.atr14[i]))
    else:
        L = None
    ke = None
    while k < len(t1) and t1[k] <= dl:
        if L is None:
            ke, fill = k, o1[k] + p['slip'] * TICK; break
        if o1[k] < L:
            ke, fill = k, o1[k]; break
        if l1[k] < L or (p['fill_touch'] and l1[k] <= L):
            ke, fill = k, L; break
        k += 1
    if ke is None:
        return None, dl
    S = float(rt(fill * (1 - p['stop'] / 100)))
    P = [float(rt(fill * (1 + p['p1'] / 100))), float(rt(fill * (1 + p['p2'] / 100)))]
    qp = list(p['q']); left = p['contracts']
    exits = []
    j = np.searchsorted(T, t1[ke], 'left')     # next chart close at or after the fill bar
    level = 0; saw = False; trail = np.nan; due = None
    slip = p['slip'] * TICK
    k = ke
    while True:
        # chart closes up to this 1m bar (fill check of the bar came first)
        while j < mk.n and T[j] <= t1[k]:
            if due is None and j > i:
                d_ = None
                if level == 0:
                    h = mk.hist[j]
                    if h > 0:
                        saw = True
                        if h <= mk.hmax[j] * p['histexit'] / 100: d_ = 'HistExit'
                    elif saw: d_ = 'HistExit'
                    if d_ is None and p['slope'] is not None and j >= 41 + p['slopebars'] and mk.unit[j] > 0:
                        if (mk.mline[j] - mk.mline[j - p['slopebars']]) / p['slopebars'] / mk.unit[j] < p['slope']:
                            d_ = 'SlopeExit'
                else:
                    hh = mk.hist1 if level == 1 else mk.hist2
                    hm = mk.hmax1 if level == 1 else mk.hmax2
                    h = hh[j]
                    if h > 0:
                        saw = True
                        if h <= hm[j] * p['lvl_pct'][level - 1] / 100: d_ = 'HistExit' + ('1h' if level == 1 else '4h')
                    elif saw: d_ = 'HistExit' + ('1h' if level == 1 else '4h')
                if d_ is not None:
                    nxt = level + 1
                    ok = False
                    if nxt <= 2 and mk.stacked[j]:
                        hh = mk.hist1 if nxt == 1 else mk.hist2
                        hm = mk.hmax1 if nxt == 1 else mk.hmax2
                        wu = 164 + 4 if nxt == 1 else 656 + 16
                        ok = j >= wu and hh[j] > 0 and hh[j] > hm[j] * p['peak'] / 100
                    if ok:
                        level = nxt; saw = hh[j] > 0; trail = mk.C[j]
                        S = _hstop(mk, j, level, trail, S, p)
                    else:
                        due = d_
                elif level > 0 and mk.C[j] > trail:
                    trail = mk.C[j]
                    S = _hstop(mk, j, level, trail, S, p)
            j += 1
        if mk.last_in_sess[k]:
            exits.append((t1[k], c1[k] - slip, left, 'Exit on session close'))
            tfree = t1[k]
            break
        if due is not None:
            if k + 1 < len(t1):
                exits.append((t1[k + 1], o1[k + 1] - slip, left, due))
                tfree = t1[k + 1]
            else:
                exits.append((t1[k], c1[k], left, due)); tfree = t1[k]
            break
        k += 1
        if k >= len(t1):
            exits.append((t1[-1], c1[-1], left, 'end')); tfree = t1[-1]; break
        # fill check on bar k: stop and partials (orders live from the bar after the entry)
        o, h, l = o1[k], h1[k], l1[k]
        stop_hit = l <= S
        events = []
        if o <= S:
            exits.append((t1[k], o - slip, left, 'Stop loss')); left = 0
        else:
            up_first = (h - o) <= (o - l)
            seq = []
            for n_ in range(2):
                if qp[n_] > 0 and h > P[n_]:
                    seq.append(('P', n_))
            if stop_hit:
                seq = (seq + [('S', 0)]) if up_first else ([('S', 0)] + seq)
            for typ, n_ in seq:
                if left <= 0: break
                if typ == 'P':
                    q = min(qp[n_], left)
                    exits.append((t1[k], max(o, P[n_]), q, 'Partial%d' % (n_ + 1))); left -= q; qp[n_] = 0
                else:
                    exits.append((t1[k], S - slip, left, 'Stop loss')); left = 0
        if left <= 0:
            tfree = t1[k]
            break
    pts = sum(q * (px - fill) for _, px, q, _ in exits)
    tr = dict(entry_time=t1[ke], entry_price=fill, exit_time=exits[-1][0], exit_reason=exits[-1][3],
              pnl=pts * PV, qty=p['contracts'], nfills=len(exits), dec_time=t_dec, chart_i=i)
    return tr, tfree


def _hstop(mk, j, level, price, S, p):
    a = mk.stopatr1[j] if level == 1 else mk.stopatr2[j]
    k = p['lvl_k'][level - 1]
    if not (k > 0) or not (a > 0):
        return S
    s = float(rt(price - k * a))
    if s - S <= 0:      # never widen
        return S
    return s


def run(mk, cands, p=None, log_rej=False):
    """cands: iterable of (t_dec ns, chart index i, momentum id, ref price), time ordered."""
    p = dict(DEF, **(p or {}))
    trades = []; rej = {}
    entered = set(); free = -1
    for t_dec, i, mid, ref in cands:
        if mid in entered or t_dec < free:
            continue
        entered.add(mid)
        hh = pd.Timestamp(t_dec)
        r = filters(mk, i, hh.hour * 100 + hh.minute, mk.nyhhmm[i] if t_dec == mk.T[i] else _ny(hh), p)
        if r:
            rej[r] = rej.get(r, 0) + 1
            continue
        if i < 14:
            continue
        tr, tfree = sim_trade(mk, t_dec, i, ref, p)
        free = tfree
        if tr is None:
            rej['no pullback'] = rej.get('no pullback', 0) + 1
            continue
        trades.append(tr)
    df = pd.DataFrame(trades)
    if len(df):
        for c in ['entry_time', 'exit_time', 'dec_time']:
            df[c] = pd.to_datetime(df[c])
    return (df, rej) if log_rej else df


def _ny(ts):
    n = ts.tz_localize('Europe/Stockholm', ambiguous='NaT', nonexistent='NaT').tz_convert('America/New_York')
    return n.hour * 100 + n.minute if not pd.isna(n) else -1


def area_cands(mk, start=40.0, endhist=20.0, longs=True):
    st, mid = mk.area_momentum(start, endhist)
    idx = np.where(st > 0 if longs else st != 0)[0]
    return [(mk.T[i], i, int(mid[i]), mk.C[i]) for i in idx]


def stats(df, label=''):
    if df is None or len(df) == 0:
        return dict(label=label, n=0, net=0, pf=0, dd=0)
    pnl = df.pnl.values - COMM * df.qty.values
    g = pnl[pnl > 0].sum(); ls = -pnl[pnl < 0].sum()
    eq = np.cumsum(pnl); dd = (eq - np.maximum.accumulate(np.maximum(eq, 0))).min()
    yrs = df.groupby(df.entry_time.dt.year).pnl.sum() - COMM * df.groupby(df.entry_time.dt.year).qty.sum()
    return dict(label=label, n=len(df), gross=round(df.pnl.sum()), net=round(pnl.sum()),
                pf=round(g / ls, 2) if ls > 0 else np.inf, win=round((pnl > 0).mean() * 100),
                dd=round(dd), years={int(k): round(v) for k, v in yrs.items()})
