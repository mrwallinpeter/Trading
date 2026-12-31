"""Python replica of DornellMomentumStrategy v2 (long only, Dornell_Baseline settings) with a
pluggable momentum-start trigger. Times are Stockholm local (NT chart time), bar close stamps."""
import numpy as np, pandas as pd
from data import load, bars

import os
SYM = os.environ.get('SYM', 'MES')
TICK = {'MGC': 0.1, 'MYM': 1.0, 'M2K': 0.1, 'MCL': 0.01}.get(SYM, 0.25)
PV = {'MES': 5.0, 'MNQ': 2.0, 'MGC': 10.0, 'MYM': 0.5, 'M2K': 5.0, 'MCL': 100.0}[SYM]
CHART = int(os.environ.get('CHART', '15'))   # chart bar minutes of the 15m strategy (e.g. CHART=60)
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
        b15 = bars(d, CHART); b60 = bars(d, 60); b240 = bars(d, 240)   # b15 = the chart bars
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
        self.emaF = ema(C, 5); self.emaS = ema(C, 36); self.avg = self.mline - md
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
        self.s4h = g(s240, i240); self.s4h_prev = g(s240, i240 - 1)
        self.stopatr1 = np.where(i60 >= 1, g(a60, i60), np.nan)
        self.stopatr2 = np.where(i240 >= 1, g(a240, i240), np.nan)
        # 15m series value at a chart close: previous bar (processed after the chart bar)
        idx = np.arange(n)
        self.s15 = self.sma15.copy()     # NT: the 15m series bar closing with the chart bar is already in
        cb1 = idx
        if CHART != 15:                  # chart is not 15m: the strategy's own 15m series SMA
            m15 = bars(d, 15)
            T15 = m15.index.values.astype('datetime64[ns]').astype(np.int64)
            i15 = np.searchsorted(T15, T, side) - 1
            self.s15 = g(sma_nt(m15.Close.values, 20), i15)
            cb1 = i15
        self.sma_ok = (cb1 >= 19) & (i60 >= 19)
        self.stacked = (cb1 >= 20) & (i60 >= 20) & (i240 >= 20) & (self.s15 > self.s1h) & (self.s1h > self.s4h)
        self.stacked_dn = (cb1 >= 20) & (i60 >= 20) & (i240 >= 20) & (self.s15 < self.s1h) & (self.s1h < self.s4h)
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
           slip=1, fill_touch=False, sc_close=True,
           max_ext=None, max_area=None, max_4hslope=None, long={}, short={}, overnight='none', intra=None, time_exit=None, be_p1=None, lock_p2=None, add=None)


def pdir(p, d):
    return dict(p, **(p['long'] if d > 0 else p['short']))


def filters(mk, i, t_hhmm, t_ny, p, d=1):
    m_ = p.get('mask')
    if m_ is not None and not m_[i]:
        return 'mask'
    if p['noentry'] and p['noentry'][0] <= t_ny < p['noentry'][1]:
        return 'window'
    if not (p['entry_from'] <= t_hhmm < p['entry_to']):
        return 'time'
    if p['sma']:
        if not mk.sma_ok[i]:
            return 'sma bars'
        if not (d * (mk.s15[i] - mk.s1h[i]) > 0):
            if not (p['sma_rising'] and mk.i60[i] >= 20 and d * (mk.s1h[i] - mk.s1h_prev[i]) > 0):
                return '1h sma'
    if p['min_natr'] > 0:
        if i < 8 or mk.atr8[i] / mk.C[i] * 100 < p['min_natr']:
            return 'natr'
    if p.get('max_natr', 0) > 0:                     # NT MaxNATR: no entry when NATR(8) is above it
        if i < 8 or mk.atr8[i] / mk.C[i] * 100 > p['max_natr']:
            return 'natr'
    if p.get('min_regime', 0) > 0:                   # NT MinRegimeNATR: ATR(920) / close x 100 below it
        if i < 920 or mk.atr920[i] / mk.C[i] * 100 < p['min_regime']:
            return 'regime'
    if p.get('min_atr_usd', 0) > 0:                  # NT MinATRDollars: ATR(14) x point value below it
        if i < 14 or not (mk.atr14[i] * PV >= p['min_atr_usd']):
            return 'atr $'
    a = mk.atr14[i]
    if p['max_ext'] is not None and d * (mk.s15[i] - mk.s1h[i]) / a > p['max_ext']:
        return 'ext'
    if p.get('min_1hslope', 0) > 0:                  # NT SMA1hMinSlopeATR (1 bar): 1h SMA change / ATR(14)
        if mk.i60[i] < 20 or not (d * (mk.s1h[i] - mk.s1h_prev[i]) / a >= p['min_1hslope']):
            return '1h slope'
    if p['max_area'] is not None and mk.area[i] > p['max_area']:
        return 'area max'
    if p['max_4hslope'] is not None and d * (mk.s4h[i] - mk.s4h_prev[i]) / a > p['max_4hslope']:
        return '4h slope'
    return None


def sim_trade(mk, t_dec, i, ref, p, d=1):
    """Entry decided at time t_dec (ns) with last closed chart bar i, direction d; ref = price the
    pullback is measured from. Returns dict or None (not filled) plus the time the strategy is free."""
    t1, o1, h1, l1, c1 = mk.t1, mk.o1, mk.h1, mk.l1, mk.c1
    T = mk.T
    slip = p['slip'] * TICK
    k = np.searchsorted(t1, t_dec, 'right')
    dl = T[min(i + p['pb_bars'], mk.n - 1)]
    if isinstance(ref, tuple):          # (ref, explicit limit price)
        ref, L = ref[0], float(rt(ref[1]))
    elif p['pullback'] > 0:
        L = float(rt(ref - d * p['pullback'] * mk.atr14[i]))
    else:
        L = None
    ke = None
    while k < len(t1) and t1[k] <= dl:
        if L is None:
            ke, fill = k, o1[k] + d * slip; break
        if d > 0:
            if o1[k] < L: ke, fill = k, o1[k]; break
            if l1[k] < L: ke, fill = k, L; break
        else:
            if o1[k] > L: ke, fill = k, o1[k]; break
            if h1[k] > L: ke, fill = k, L; break
        k += 1
    if ke is None:
        return None, dl
    xa = p.get('exit_atr')      # dict(stop, p1, p2) in ATR(14) of the last chart bar closed at the fill (NT ExitUnit = ATR)
    if xa:
        a_f = mk.atr14[max(np.searchsorted(T, t1[ke] - 60_000_000_000, 'right') - 1, 0)]
        S = float(rt(fill - d * xa['stop'] * a_f)) if xa['stop'] > 0 else -d * 1e12
        P = [float(rt(fill + d * xa[k_] * a_f)) for k_ in ('p1', 'p2')]
    else:
        S = float(rt(fill * (1 - d * p['stop'] / 100)))
        P = [float(rt(fill * (1 + d * p['p1'] / 100))), float(rt(fill * (1 + d * p['p2'] / 100)))]
    qp = list(p['q']); left = p['contracts']
    exits = []
    stk = mk.stacked if d > 0 else mk.stacked_dn
    j = np.searchsorted(T, t1[ke], 'left')
    level = 0; saw = False; trail = np.nan; due = None; bestC = np.nan
    k = ke
    ib = p['intra']; ib_cnt = 0
    best = fill; te = p['time_exit']
    ad = p['add']; added = False; pend_add = False; addL = None; aq = 0; apx = 0.0; aS = 0.0; aex = []
    kf, ks, k5 = 2 / 6, 2 / 37, 2 / 6
    while True:
        while j < mk.n and T[j] <= t1[k]:
            if due is None and j > i:
                d_ = None
                if level == 0:
                    h = d * mk.hist[j]
                    if h > 0:
                        saw = True
                        if h <= mk.hmax[j] * p['histexit'] / 100: d_ = 'HistExit'
                    elif saw: d_ = 'HistExit'
                    if d_ is None and p['slope'] is not None and j >= 41 + p['slopebars'] and mk.unit[j] > 0:
                        if d * (mk.mline[j] - mk.mline[j - p['slopebars']]) / p['slopebars'] / mk.unit[j] < p['slope']:
                            d_ = 'SlopeExit'
                else:
                    hh = mk.hist1 if level == 1 else mk.hist2
                    hm = mk.hmax1 if level == 1 else mk.hmax2
                    h = d * hh[j]
                    if h > 0:
                        saw = True
                        if h <= hm[j] * p['lvl_pct'][level - 1] / 100: d_ = 'HistExit' + ('1h' if level == 1 else '4h')
                    elif saw: d_ = 'HistExit' + ('1h' if level == 1 else '4h')
                if (d_ is None and ad and ad['mode'] == 'newhigh' and not added and level == 0 and qp[1] == 0
                        and d * mk.hist[j] > 0 and d * mk.hist[j] >= mk.hmax[j] - 1e-9):
                    pend_add = True
                if d_ is not None:
                    nxt = level + 1
                    ok = False
                    if nxt <= 2 and stk[j]:
                        hh = mk.hist1 if nxt == 1 else mk.hist2
                        hm = mk.hmax1 if nxt == 1 else mk.hmax2
                        wu = 164 + 4 if nxt == 1 else 656 + 16
                        ok = j >= wu and d * hh[j] > 0 and d * hh[j] > hm[j] * p['peak'] / 100
                    if ok:
                        level = nxt; saw = d * hh[j] > 0; trail = mk.C[j]
                        if ad and ad['mode'] == 'handover' and nxt == 1 and not added and left > 0: pend_add = True
                        S = _hstop(mk, j, level, trail, S, p, d)
                    else:
                        due = d_
                elif level > 0 and d * (mk.C[j] - trail) > 0:
                    trail = mk.C[j]
                    S = _hstop(mk, j, level, trail, S, p, d)
                elif level == 0 and p.get('trail_k'):
                    # trailing stop (test only, not in NT): best chart-bar close since entry - trail_k x ATR(14),
                    # once that close is trail_act % in profit; only tighter
                    bestC = mk.C[j] if np.isnan(bestC) else (max(bestC, mk.C[j]) if d > 0 else min(bestC, mk.C[j]))
                    if d * (bestC - fill) >= fill * p.get('trail_act', 0) / 100:
                        newS = float(rt(bestC - d * p['trail_k'] * mk.atr14[j]))
                        if d * (newS - S) > 0: S = newS
            j += 1
        # intrabar histogram exit (level 0): the 15m histogram as if the forming bar closed now
        if ib and due is None and level == 0 and k > ke and j - 1 > i and T[j - 1] != t1[k] and j < mk.n:
            jl = j - 1
            left_min = (T[j] - t1[k]) // 60_000_000_000
            if (15 - left_min) % ib.get('every', 1) == 0 and mk.unit[jl] > 0:
                c = c1[k]
                F = kf * c + (1 - kf) * mk.emaF[jl]; S_ = ks * c + (1 - ks) * mk.emaS[jl]
                ml = F - S_; av = k5 * ml + (1 - k5) * mk.avg[jl]
                h = d * (ml - av) / mk.unit[jl]
                hm = max(mk.hmax[jl], abs(h)) if mk.hist[jl] * d > 0 else abs(h)
                cond = False
                if h > 0:
                    if ib.get('fade', True) and saw and h <= hm * p['histexit'] / 100: cond = True
                elif saw: cond = True
                ib_cnt = ib_cnt + 1 if cond else 0
                if ib_cnt >= ib.get('confirm', 1):
                    ok_hand = False
                    if stk[jl]:
                        ok_hand = jl >= 168 and d * mk.hist1[jl] > 0 and d * mk.hist1[jl] > mk.hmax1[jl] * p['peak'] / 100
                    if not ok_hand:
                        due = 'HistExitIntra'
        if k > ke or True:
            best = max(best, h1[k]) if d > 0 else min(best, l1[k])
        if te and due is None and (t1[k] - t1[ke]) >= te[0] * 60_000_000_000 and d * (best - fill) < fill * te[1] / 100:
            due = 'TimeExit'
        if mk.last_in_sess[k] and not (p['overnight'] == 'all' or (p['overnight'] == 'handover' and level > 0)
                                       or (p['overnight'] == 'handover_stacked' and level > 0 and stk[min(j - 1, mk.n - 1)])):
            exits.append((t1[k], c1[k] - d * slip, left, 'Exit on session close'))
            if aq: aex.append((c1[k] - d * slip, aq)); aq = 0
            tfree = t1[k]
            break
        if due is not None:
            if k + 1 < len(t1):
                exits.append((t1[k + 1], o1[k + 1] - d * slip, left, due)); tfree = t1[k + 1]
                if aq: aex.append((o1[k + 1] - d * slip, aq)); aq = 0
            else:
                exits.append((t1[k], c1[k], left, due)); tfree = t1[k]
                if aq: aex.append((c1[k], aq)); aq = 0
            break
        k += 1
        if k >= len(t1):
            exits.append((t1[-1], c1[-1], left, 'end')); tfree = t1[-1]
            if aq: aex.append((c1[-1], aq)); aq = 0
            break
        o, h, l = o1[k], h1[k], l1[k]
        pendS = None
        if ad and not added:
            fillA = None
            if pend_add:
                fillA = o + d * slip; pend_add = False
            elif addL is not None:
                if d * (addL - o) >= 0: fillA = o
                elif (l <= addL if d > 0 else h >= addL): fillA = addL
            if fillA is not None:
                added = True; addL = None; aq = ad['n']; apx = fillA
                st_ = ad.get('stop', 'entry')
                if st_ == 'entry': aS = fill
                elif st_ == 'p1': aS = P[0]
                else: aS = float(rt(apx * (1 - d * st_ / 100)))
                if d * (S - aS) > 0: aS = S
        # in trade direction terms: fav = best excursion, adv = worst
        if d > 0:
            gap_stop = o <= S; stop_hit = l <= S; fav_first = (h - o) <= (o - l)
            hitP = [h > P[0], h > P[1]]
        else:
            gap_stop = o >= S; stop_hit = h >= S; fav_first = (o - l) <= (h - o)
            hitP = [l < P[0], l < P[1]]
        if gap_stop:
            exits.append((t1[k], o - d * slip, left, 'Stop loss')); left = 0
        else:
            seq = [('P', n_) for n_ in range(2) if qp[n_] > 0 and hitP[n_]]
            if stop_hit:
                seq = (seq + [('S', 0)]) if fav_first else ([('S', 0)] + seq)
            for typ, n_ in seq:
                if left <= 0: break
                if typ == 'P':
                    q = min(qp[n_], left)
                    px = max(o, P[n_]) if d > 0 else min(o, P[n_])
                    exits.append((t1[k], px, q, 'Partial%d' % (n_ + 1))); left -= q; qp[n_] = 0
                    newS = None
                    if n_ == 0 and p['be_p1'] is not None: newS = float(rt(fill * (1 + d * p['be_p1'] / 100)))
                    if n_ == 1 and p['lock_p2'] is not None: newS = float(rt(fill * (1 + d * p['lock_p2'] / 100)))
                    if newS is not None and d * (newS - S) > 0: pendS = newS
                else:
                    exits.append((t1[k], S - d * slip, left, 'Stop loss')); left = 0
        if aq:
            if d * (S - aS) > 0: aS = S
            if (o <= aS if d > 0 else o >= aS): aex.append((o - d * slip, aq)); aq = 0
            elif (l <= aS if d > 0 else h >= aS): aex.append((aS - d * slip, aq)); aq = 0
        if left <= 0:
            if aq: aex.append((exits[-1][1], aq)); aq = 0
            tfree = t1[k]
            break
        if ad and ad['mode'] == 'pullback' and not added and addL is None and qp[1] == 0:
            addL = P[0] if ad.get('at', 'p1') == 'p1' else float(rt(fill * (1 + d * ad['at'] / 100)))
        if pendS is not None: S = pendS
    pts = d * sum(q * (px - fill) for _, px, q, _ in exits) + d * sum(q * (px - apx) for px, q in aex)
    tr = dict(entry_time=t1[ke], entry_price=fill, exit_time=exits[-1][0], exit_reason=exits[-1][3],
              pnl=pts * PV, qty=p['contracts'] + (ad['n'] if added else 0), added=added, nfills=len(exits), dec_time=t_dec, chart_i=i, direction=d)
    return tr, tfree


def _hstop(mk, j, level, price, S, p, d=1):
    a = mk.stopatr1[j] if level == 1 else mk.stopatr2[j]
    k = p['lvl_k'][level - 1]
    if not (k > 0) or not (a > 0):
        return S
    s = float(rt(price - d * k * a))
    if d * (s - S) <= 0:      # never widen
        return S
    return s


def run(mk, cands, p=None, log_rej=False):
    """cands: iterable of (t_dec ns, chart index i, momentum id, ref price[, direction]), time ordered."""
    p = dict(DEF, **(p or {}))
    pd_ = {1: pdir(p, 1), -1: pdir(p, -1)}
    trades = []; rej = {}
    entered = set(); free = -1
    for c in cands:
        t_dec, i, mid, ref = c[:4]
        d = c[4] if len(c) > 4 else 1
        if mid in entered or t_dec < free:
            continue
        entered.add(mid)
        q = pd_[d]
        hh = pd.Timestamp(t_dec)
        r = filters(mk, i, hh.hour * 100 + hh.minute, mk.nyhhmm[i] if t_dec == mk.T[i] else _ny(hh), q, d)
        if r:
            rej[(d, r)] = rej.get((d, r), 0) + 1
            continue
        if i < 14:
            continue
        tr, tfree = sim_trade(mk, t_dec, i, ref, q, d)
        free = tfree
        if tr is None:
            rej[(d, 'no pullback')] = rej.get((d, 'no pullback'), 0) + 1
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


def area_cands(mk, start=40.0, endhist=20.0, longs=True, shorts=False):
    st, mid = mk.area_momentum(start, endhist)
    ok = ((st > 0) & longs) | ((st < 0) & shorts)
    idx = np.where(ok)[0]
    return [(mk.T[i], i, int(mid[i]), mk.C[i], int(st[i])) for i in idx]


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
