import sys; sys.path.insert(0, '.')
exec(open('g_deter5m.py').read().split("F = {")[0])
mask = M & ~(sl5 < -0.09)
for n, thr in ((3, 0.5), (3, 0.25), (3, 0.0), (5, 0.0)):
    print('TF %2d  last %d >= %.2f ATR:' % (TF, n, thr), run(mask=mask, **dict(B, n=n, thr=thr)), flush=True)
