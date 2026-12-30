import sys; sys.path.insert(0,'.')
from sim import *
from g_short import st, mk
# daily closes per session, SMA over n sessions, known from the previous session on
d = mk.d; sc = d.groupby('sess').Close.last()
sess_of_bar = mk.b15.sess.values
rows=[]
for n in (20, 50, 100, 200):
    sma = sc.rolling(n).mean().shift(1)      # previous sessions only
    dsma = pd.Series(sess_of_bar).map(sma).values
    for extra in ['', ' +4hslope0']:
        c = [x for x in area_cands(mk, longs=True, shorts=True) if x[4] > 0 or (not np.isnan(dsma[x[1]]) and mk.C[x[1]] < dsma[x[1]])]
        p = {'short': {'max_4hslope': 0.0}} if extra else {}
        df = run(mk, c, p); s = st(df, -1); l = st(df, 1)
        r = dict(test='short only below %d-day SMA%s' % (n, extra), **{('S_'+k): v for k, v in s.items()}, L_net=l['net'], ALL=round((df.pnl-COMM*df.qty).sum()))
        rows.append(r); print(r, flush=True)
