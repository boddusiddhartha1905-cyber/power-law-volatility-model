"""After the real test: does one day decide it, what did each model say about the biggest days, old model on the same data, graphs."""
import json, math, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, datetime as dt
from scipy.stats import norm, t as tdist
import real_test as rt, model_no_direction as v2, model as sm
k = sys.argv[1]
Z = np.load(f'results/{k}.npz')
J = json.load(open(f'results/{k}.json'))
th = np.array(list(J['th'].values()))
T = int(Z['T'])
r = Z['r']
n = len(r)
te = slice(T, n)
D = [dt.date.fromisoformat(s) for s in Z['dates']]
_, P = rt.load(f'data/{k}.csv')
y = np.log(np.maximum(np.log(P[1:, 2] / P[1:, 3]), 0.0001))
_, hist, _ = sm.run_filter(r, y, th)
top = int(np.argmax(abs(r[te])))
for m in ('garch', 'range', 'bell'):
    d = Z['L_ours'] - Z['L_' + m]
    print(f'{k} ours minus {m}: all days {d.mean():+.4f} | without the biggest day {np.delete(d, top).mean():+.4f} | days won {(d > 0).mean():.0%} | without the 5 biggest days {np.delete(d, np.argsort(-abs(r[te]))[:5]).mean():+.4f}')
for i in T + np.argsort(-abs(r[te]))[:3]:
    F = lambda q: sm.daily_forecast(np.full(n, q), th, hist)[1][i]
    out = [F(r[i]) if r[i] < 0 else 1 - F(r[i])]
    for m in ('garch', 'range'):
        nu = J['par'][m][3]
        out.append(tdist.sf(abs(r[i] - J['mu']) / Z['vol_' + m][i] * math.sqrt(nu / (nu - 2)), nu))
    out.append(norm.sf(abs(r[i] - J['mu']) / J['sd']))
    print(f'   {D[i]} {100 * (math.exp(r[i]) - 1):+.1f}%: one day in (that big, that direction)', dict(zip(('ours', 'garch', 'range', 'bell'), [f'{1 / q:,.0f}' for q in out])), f"volatility that morning {100 * math.exp(Z['est'][i]):.1f}%, next morning {(100 * math.exp(Z['est'][i + 1]) if i + 1 < n else float('nan')):.1f}%")
t2, o = v2.fit(r[:T], y[:T])
h2 = v2.run_filter(r, y, t2)[1]
l2 = v2.daily_forecast(r, t2, h2)[0][te]
print(f"{k} old model without direction: score {l2.mean():.4f}, ours {Z['L_ours'].mean():.4f}, steps {o.nit}, g {t2[8]:.2f} s {t2[9]:.2f}")
q = np.linspace(-0.35, 0.35, 281)
C = np.array([sm.daily_forecast(np.full(n, z), th, hist)[1][te] for z in q])
band = np.array([[np.interp(p, C[:, i], q) for i in range(n - T)] for p in (0.05, 0.95)])
np.savez(f'results/{k}_band.npz', band=band)
