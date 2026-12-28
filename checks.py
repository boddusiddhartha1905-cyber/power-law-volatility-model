"""Independent checks of the up/down shock formulas in model.py."""
import math, time
import numpy as np
from scipy.integrate import quad
import model_no_direction as v2, model as sm
xb = math.log(0.022)
th = sm.unpack(sm.prior(xb)[:, 0])
th[13] = 0.4
th[8] = 0.4
th[9] = 1.0
mu, xbar, kap, sig, lam, a, c, rho, g, s, d, tau, hh, pup = th
b = 1 / (sig * c)


def direct(u, w):
    n = (1 - lam) / (2 * math.pi * math.sqrt(1 - rho ** 2)) * math.exp(-0.5 * (u * u - 2 * rho * u * w + w * w) / (1 - rho ** 2))
    det = 1 + s * s - rho ** 2
    for D, ch in ((1, lam * pup), (-1, lam * (1 - pup))):
        F = lambda j: math.exp(-0.5 * ((1 + s * s) * (u - j) ** 2 - 2 * rho * (u - j) * (w - D * g * j) + (w - D * g * j) ** 2) / det) / (2 * math.pi * math.sqrt(det)) * math.exp(-(j - a) / b) / b
        n += ch * quad(F, a, a + 60 * b, limit=400, points=[max(a, u)])[0]
    return n
print('1 density, formula / brute force:', [round(math.exp(sm.log_density(*q, th)) / direct(*q), 8) for q in ((0.0, 0.0), (5.0, -2.0), (12.0, 5.0), (12.0, -5.0), (1.0, 3.0))])
rr = np.linspace(-1.2, 1.2, 48001)
al = np.tile(sm.start_curve(th), (len(rr) + 1, 1))
de, cd = sm.daily_forecast(rr, th, al)
dx = rr[1] - rr[0]
print('2 forecast density adds up to', np.exp(de).sum() * dx, '| average return/mu', (rr * np.exp(de)).sum() * dx / mu, '| biggest gap between P(below) and summed density', np.abs(np.cumsum(np.exp(de)) * dx - cd).max())
X, R = sm.futures(th, sm.start_curve(th), 1, 4000000, 4)
one = R[:, 0]
print('3 chance of a day beyond -8% / +8%: formula', np.interp(-0.08, rr, cd), 1 - np.interp(0.08, rr, cd), 'simulated', (one < -0.08).mean(), (one > 0.08).mean())
r0 = np.random.default_rng(3)
r = r0.normal(0, 0.022, 300)
y = np.log(0.022) + r0.normal(0.2, 0.3, 300)
t0 = th.copy()
t0[13] = 0
print('4 with p_up = 0 it must equal the model without direction:', sm.run_filter(r, y, t0)[0], v2.run_filter(r, y, t0[:13])[0])
t1 = time.time()
sm.run_filter(np.tile(r, 4)[:1008], np.tile(y, 4)[:1008], th)
print('seconds per 4-year pass', round(time.time() - t1, 3))
print('5 least action, 20 days')
for R in (-0.3, -0.15, 0, 0.15, 0.3):
    for p in (0.0, 0.4):
        q = th.copy()
        q[13] = p
        o = sm.least_action(q, xb, 20, R)
        print(f"   target {R:+.2f}  p_up {p}: S {o['S']:.2f}  biggest volatility kick {o['biggest']:.1f} on day {o['day']}, price kick that day {o['price_kick']:+.1f}, miss {o['miss']:.0e}")
