"""5m tools for the replica: 5m bars, a Market on a 5m chart (time-matched settings), and
5m entry triggers after a 15m signal."""
import sys; sys.path.insert(0, '.')
from sim import *
from data import load
import pandas as pd


def add_end(d, p):
    """end<p> column (bar close stamp, Stockholm time) from the session bins, like data.py."""
    col = 'end%d' % p
    if col in d.columns:
        return d
    e15 = np.minimum(np.ceil(d.m.values / 15) * 15, 1380).astype(int)
    tz_off = d.end15.values - (d.sess.values + pd.to_timedelta(e15, unit='m').values)
    e = np.minimum(np.ceil(d.m.values / p) * p, 1380).astype(int)
    d = d.copy()
    d[col] = d.sess.values + pd.to_timedelta(e, unit='m').values + tz_off
    return d


def i_of(Thi, T, side='right'):
    return np.searchsorted(Thi, T, side) - 1


def market5(start, end, macd=(15, 108, 15), halflife=12.0, area_atr=2760, htf_macd=((60, 432, 60), (240, 1728, 240))):
    """A Market whose chart is 5m. Filters, pullback ATR, SMA and distance use the real 15m/1h/4h
    series (time-matched to the 15m strategy); the area, histogram exits and hand-over MACDs run on
    5m bars with the given lengths."""
    df = add_end(load(), 5)
    mk = Market.__new__(Market)
    d = df[(df.index > pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
    mk.d = d
    mk.t1 = d.index.values.astype('datetime64[ns]').astype(np.int64)
    mk.o1 = d.Open.values; mk.h1 = d.High.values; mk.l1 = d.Low.values; mk.c1 = d.Close.values
    mk.v1 = d.Volume.values.astype(float)
    sess = d.sess.values.astype('datetime64[ns]').astype(np.int64)
    mk.last_in_sess = np.append(sess[1:] != sess[:-1], True)
    b5 = bars(d, 5); b15 = bars(d, 15); b60 = bars(d, 60); b240 = bars(d, 240)
    mk.b15 = b5
    T = b5.index.values.astype('datetime64[ns]').astype(np.int64); mk.T = T
    O, H, L, C = (b5[c].values for c in ['Open', 'High', 'Low', 'Close'])
    mk.O, mk.H, mk.L, mk.C = O, H, L, C
    mk.V = b5.Volume.values.astype(float)
    n = len(C); mk.n = n
    T15 = b15.index.values.astype('datetime64[ns]').astype(np.int64)
    T60 = b60.index.values.astype('datetime64[ns]').astype(np.int64)
    T240 = b240.index.values.astype('datetime64[ns]').astype(np.int64)
    i15 = i_of(T15, T); i60 = i_of(T60, T); i240 = i_of(T240, T)
    g = lambda arr, idx: np.where(idx >= 0, arr[np.maximum(idx, 0)], np.nan)
    H15, L15, C15 = b15.High.values, b15.Low.values, b15.Close.values
    # time-matched filters from the real 15m series
    mk.atr14 = g(atr_nt(H15, L15, C15, 14), i15)
    mk.atr8 = g(atr_nt(H15, L15, C15, 8), i15)
    mk.atr920 = atr_nt(H, L, C, area_atr)
    unit = mk.atr920 / 100; mk.unit = unit
    f, s_, sm = macd
    mk.mline, md = macd_nt(C, f, s_, sm)
    mk.emaF = ema(C, f); mk.emaS = ema(C, s_); mk.avg = mk.mline - md
    mk.hist, mk.area, mk.hmax, mk.age = area_series(md, unit, s_ + sm, halflife)
    (a1, b1, c1), (a2, b2, c2) = htf_macd
    _, sd = macd_nt(C, a1, b1, c1); mk.hist1, _, mk.hmax1, _ = area_series(sd, unit, b1 + c1)
    _, hd = macd_nt(C, a2, b2, c2); mk.hist2, _, mk.hmax2, _ = area_series(hd, unit, b2 + c2)
    s15 = sma_nt(C15, 20); s60 = sma_nt(b60.Close.values, 20); s240 = sma_nt(b240.Close.values, 20)
    a60 = atr_nt(b60.High.values, b60.Low.values, b60.Close.values, 8)
    a240 = atr_nt(b240.High.values, b240.Low.values, b240.Close.values, 8)
    mk.i60, mk.i240 = i60, i240
    mk.s15 = g(s15, i15); mk.sma15 = mk.s15
    mk.s1h = g(s60, i60); mk.s1h_prev = g(s60, i60 - 1)
    mk.s4h = g(s240, i240); mk.s4h_prev = g(s240, i240 - 1)
    mk.stopatr1 = np.where(i60 >= 1, g(a60, i60), np.nan)
    mk.stopatr2 = np.where(i240 >= 1, g(a240, i240), np.nan)
    mk.sma_ok = (i15 >= 19) & (i60 >= 19)
    ok = (i15 >= 20) & (i60 >= 20) & (i240 >= 20)
    mk.stacked = ok & (mk.s15 > mk.s1h) & (mk.s1h > mk.s4h)
    mk.stacked_dn = ok & (mk.s15 < mk.s1h) & (mk.s1h < mk.s4h)
    loc = pd.DatetimeIndex(b5.index)
    mk.hhmm = (loc.hour * 100 + loc.minute).values
    ny = loc.tz_localize('Europe/Stockholm', ambiguous='NaT', nonexistent='NaT').tz_convert('America/New_York')
    mk.nyhhmm = np.nan_to_num((ny.hour * 100 + ny.minute).values, nan=-1).astype(int)
    mk.k_after = np.searchsorted(mk.t1, T, 'right')
    return mk


def bars5(mk15):
    """5m bars over the same 1m data as a 15m Market, with a 5m MACD(5,36,5) and EMA(9)."""
    d = add_end(mk15.d, 5)
    b5 = bars(d, 5)
    T5 = b5.index.values.astype('datetime64[ns]').astype(np.int64)
    C5 = b5.Close.values
    line, diff = macd_nt(C5, 5, 36, 5)
    return dict(T=T5, O=b5.Open.values, H=b5.High.values, L=b5.Low.values, C=C5, hist=diff, e9=ema(C5, 9),
                e20=ema(C5, 20))


def stats(g, ref=None):
    YRS = range(2022, 2027)
    if len(g) == 0:
        return dict(n=0, net=0.0, pf=0.0, dd=0.0, yrs=[0.0] * 5)
    pnl = g.pnl.values - COMM * g.qty.values; w = pnl[pnl > 0].sum(); l = -pnl[pnl <= 0].sum()
    eq = np.cumsum(pnl); dd = (eq - np.maximum.accumulate(np.maximum(eq, 0))).min()
    y = g.assign(n=pnl).groupby(g.entry_time.dt.year).n.sum() / 1000
    r = dict(n=len(g), net=round(pnl.sum() / 1000, 1), pf=round(w / l, 2) if l else 99, dd=round(dd / 1000, 1),
             avg=round(pnl.mean()), yrs=[round(float(y.get(k, 0)), 1) for k in YRS])
    if ref is not None:
        r['better'] = sum(a > b + 0.05 for a, b in zip(r['yrs'], ref['yrs']))
    return r


def market5_native(start, end, macd=(5, 36, 5), halflife=4.0, area_atr=920):
    """Fully native 5m: every chart quantity on 5m bars; the timeframe structure moves down one
    step (5m / 15m / 1h instead of 15m / 1h / 4h)."""
    df = add_end(load(), 5)
    mk = Market.__new__(Market)
    d = df[(df.index > pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
    mk.d = d
    mk.t1 = d.index.values.astype('datetime64[ns]').astype(np.int64)
    mk.o1 = d.Open.values; mk.h1 = d.High.values; mk.l1 = d.Low.values; mk.c1 = d.Close.values
    mk.v1 = d.Volume.values.astype(float)
    sess = d.sess.values.astype('datetime64[ns]').astype(np.int64)
    mk.last_in_sess = np.append(sess[1:] != sess[:-1], True)
    b5 = bars(d, 5); b15 = bars(d, 15); b60 = bars(d, 60)
    mk.b15 = b5
    T = b5.index.values.astype('datetime64[ns]').astype(np.int64); mk.T = T
    O, H, L, C = (b5[c].values for c in ['Open', 'High', 'Low', 'Close'])
    mk.O, mk.H, mk.L, mk.C = O, H, L, C
    mk.V = b5.Volume.values.astype(float)
    n = len(C); mk.n = n
    T15 = b15.index.values.astype('datetime64[ns]').astype(np.int64)
    T60 = b60.index.values.astype('datetime64[ns]').astype(np.int64)
    i15 = i_of(T15, T); i60 = i_of(T60, T)
    g = lambda arr, idx: np.where(idx >= 0, arr[np.maximum(idx, 0)], np.nan)
    mk.atr14 = atr_nt(H, L, C, 14); mk.atr8 = atr_nt(H, L, C, 8)
    mk.atr920 = atr_nt(H, L, C, area_atr)
    unit = mk.atr920 / 100; mk.unit = unit
    f, s_, sm = macd
    mk.mline, md = macd_nt(C, f, s_, sm)
    mk.emaF = ema(C, f); mk.emaS = ema(C, s_); mk.avg = mk.mline - md
    mk.hist, mk.area, mk.hmax, mk.age = area_series(md, unit, s_ + sm, halflife)
    _, sd = macd_nt(C, 4 * f, 4 * s_, 4 * sm) if False else macd_nt(C, 15, 108, 15)    # 15m equivalent
    mk.hist1, _, mk.hmax1, _ = area_series(sd, unit, 123)
    _, hd = macd_nt(C, 60, 432, 60)                                                     # 1h equivalent
    mk.hist2, _, mk.hmax2, _ = area_series(hd, unit, 492)
    s5 = sma_nt(C, 20); s15 = sma_nt(b15.Close.values, 20); s60 = sma_nt(b60.Close.values, 20)
    a15 = atr_nt(b15.High.values, b15.Low.values, b15.Close.values, 8)
    a60 = atr_nt(b60.High.values, b60.Low.values, b60.Close.values, 8)
    mk.i60, mk.i240 = i15, i60            # the filter's "higher timeframe" is now 15m, the next one 1h
    mk.s15 = s5; mk.sma15 = s5
    mk.s1h = g(s15, i15); mk.s1h_prev = g(s15, i15 - 1)
    mk.s4h = g(s60, i60); mk.s4h_prev = g(s60, i60 - 1)
    mk.stopatr1 = np.where(i15 >= 1, g(a15, i15), np.nan)
    mk.stopatr2 = np.where(i60 >= 1, g(a60, i60), np.nan)
    idx = np.arange(n)
    mk.sma_ok = (idx >= 19) & (i15 >= 19)
    ok = (idx >= 20) & (i15 >= 20) & (i60 >= 20)
    mk.stacked = ok & (mk.s15 > mk.s1h) & (mk.s1h > mk.s4h)
    mk.stacked_dn = ok & (mk.s15 < mk.s1h) & (mk.s1h < mk.s4h)
    loc = pd.DatetimeIndex(b5.index)
    mk.hhmm = (loc.hour * 100 + loc.minute).values
    ny = loc.tz_localize('Europe/Stockholm', ambiguous='NaT', nonexistent='NaT').tz_convert('America/New_York')
    mk.nyhhmm = np.nan_to_num((ny.hour * 100 + ny.minute).values, nan=-1).astype(int)
    mk.k_after = np.searchsorted(mk.t1, T, 'right')
    return mk
