import sys; sys.path.insert(0, '.')
exec(open('g_past15.py').read().split("print('15m strategy")[0])
def trades(mask):
    g = sim.run(mk, cands, dict(BASE, mask=mask)); g['net'] = g.pnl - sim.COMM * g.qty; return g
def show(name, parts):
    g = pd.concat([p.assign(net=p.net * w) for p, w in parts]).sort_values('entry_time')
    x = g.net.values; wn = x[x > 0].sum(); l = -x[x <= 0].sum(); eq = np.cumsum(x); dd = (eq - np.maximum.accumulate(np.maximum(eq, 0))).min()
    y = g.groupby(g.entry_time.dt.year).net.sum() / 1000
    print('%-58s %4d tr  net $%5.1fk  PF %.2f  DD $%5.1fk  net/DD %4.1f  yrs %s' % (name, len(g), x.sum() / 1000, wn / l, dd / 1000, x.sum() / -dd, [round(float(v), 1) for v in y.values]), flush=True)
ref = trades(None); show('reference (12 contracts)', [(ref, 1)])
for n, thr in ((3, -0.25), (5, -0.25), (5, 0.0)):
    r = regime5(n); good = ~(r < thr)
    gg, gb = trades(good), trades(~good)
    s = gb.net; print('   5m last %d >= %.2f: removed trades %d, net $%.1fk, PF %.2f' % (n, thr, len(gb), s.sum() / 1000, s[s > 0].sum() / -s[s <= 0].sum()))
    show('   12 good / 12 bad (split check, ~= reference)', [(gg, 1), (gb, 1)])
    show('   good x1.5 (18 contracts), bad 12', [(gg, 1.5), (gb, 1)])
    show('   good x2 (24), bad x0.5 (6)', [(gg, 2), (gb, 0.5)])
