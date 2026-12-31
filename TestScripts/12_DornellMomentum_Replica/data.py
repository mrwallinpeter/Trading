"""Load and cache MES 1m data (NT DEC26 price level, Stockholm local time) with session bins."""
import os, pickle
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SYM = os.environ.get('SYM', 'MES')          # MES (default), MNQ, MGC, MYM, M2K, MCL
CACHE = os.path.join(HERE, '%s1m.pkl' % SYM.lower())
FILES = {'MNQ': r'C:\Users\mrwal\Dropbox\Trading\NinjaTrader\MNQ_DEC26_1MIN.csv',
         'MGC': r'C:\Users\mrwal\Dropbox\Trading\NinjaTrader\MGC_1MIN.csv',
         'MYM': r'C:\Users\mrwal\Dropbox\Trading\NinjaTrader\MYM_DEC26_1MIN.csv'}
A = r'C:\Users\mrwal\Dropbox\Trading\NinjaTrader\MES_SEP26_1MIN.csv'
B = r'C:\Users\mrwal\Dropbox\Trading\NinjaTrader\MES_1M_202410_202610.csv'
OFFSET = 67.75   # old file is 67.75 pts below the DEC26 file


def source_files():
    """The 1m CSV(s) of SYM; a symbol not listed in FILES reads <SYM>_1MIN.csv (same format as MGC)."""
    if SYM == 'MES':
        return [A, B]
    return [FILES.get(SYM, r'C:\Users\mrwal\Dropbox\Trading\NinjaTrader\%s_1MIN.csv' % SYM)]


def load():
    if os.path.exists(CACHE):
        with open(CACHE, 'rb') as f:
            return pickle.load(f)
    if SYM != 'MES':
        df = pd.read_csv(source_files()[0], encoding='utf-8-sig')   # DateTime or datetime (newer exports)
        df.columns = [c.capitalize() for c in df.columns]
        df = df.set_index(pd.to_datetime(df.pop('Datetime')))
        return _sessions(df[['Open', 'High', 'Low', 'Close', 'Volume']])
    a = pd.read_csv(A, parse_dates=['DateTime'], index_col='DateTime')
    a.columns = [c.capitalize() for c in a.columns]
    b = pd.read_csv(B, parse_dates=['datetime'], index_col='datetime')
    b.columns = [c.capitalize() for c in b.columns]
    for c in ['Open', 'High', 'Low', 'Close']:
        a[c] = a[c] + OFFSET
    cut = b.index.min()
    df = pd.concat([a[a.index < cut][['Open', 'High', 'Low', 'Close', 'Volume']],
                    b[['Open', 'High', 'Low', 'Close', 'Volume']]])
    return _sessions(df)


def _sessions(df):
    df = df[~df.index.duplicated()].sort_index()
    # session bins in Chicago time: session 17:00 CT -> 16:00 CT (1380 minutes)
    loc = df.index.tz_localize('Europe/Stockholm', ambiguous='NaT', nonexistent='NaT')
    ok = ~loc.isna()
    df = df[ok]
    loc = loc[ok]
    ct = loc.tz_convert('America/Chicago')
    ctn = ct.tz_localize(None)
    anchor = (ctn - pd.Timedelta(minutes=1) - pd.Timedelta(hours=17)).normalize() + pd.Timedelta(hours=17)
    m = ((ctn - anchor) / pd.Timedelta(minutes=1)).astype(int)
    keep = (m >= 1) & (m <= 1380)
    df = df[keep]
    anchor = anchor[keep]
    m = m[keep]
    tz_off = (df.index - ctn[keep])      # Stockholm - Chicago offset per bar
    df['sess'] = anchor.values
    df['m'] = m
    for p in (15, 60, 240):
        e = np.minimum(np.ceil(m / p) * p, 1380).astype(int)
        df['end%d' % p] = (anchor + pd.to_timedelta(e, unit='m') + tz_off).values
    with open(CACHE, 'wb') as f:
        pickle.dump(df, f)
    return df


def bars(df, p):
    g = df.groupby('end%d' % p, sort=True)
    o = g.agg(Open=('Open', 'first'), High=('High', 'max'), Low=('Low', 'min'), Close=('Close', 'last'),
              Volume=('Volume', 'sum'), sess=('sess', 'first'))
    return o


if __name__ == '__main__':
    d = load()
    print(d.shape, d.index.min(), d.index.max())
    print(d.head(3)); print(bars(d.iloc[:5000], 240).head(8))
