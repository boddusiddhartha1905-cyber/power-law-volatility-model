"""The rival models: GARCH(1,1) with fat-tailed (Student-t) kicks, and Range-GARCH, which also sees the daily high-low range."""
import math
import numpy as np
import numba as nb
from scipy.optimize import minimize
DAYS, H, NP = (1260, 252, 20000)
B = dict(al=0.08, be=0.9, nu=5.0, s2=0.022 ** 2, mu=0.0004)


def garch_stock(seed):
    r = np.random.default_rng(500 + seed)
    h = B['s2']
    R, Y, V = ([], [], [])
    for _ in range(DAYS + 200):
        sc = math.sqrt(h * (B['nu'] - 2) / r.chisquare(B['nu']))
        W = np.cumsum(r.standard_normal(390)) * math.sqrt(0.7 / 390)
        e = sc * (math.sqrt(0.3) * r.standard_normal() + W[-1])
        V.append(math.sqrt(h))
        R.append(B['mu'] + e)
        Y.append(math.log(sc * (max(W.max(), 0) - min(W.min(), 0))))
        h = B['s2'] * (1 - B['al'] - B['be']) + B['al'] * e * e + B['be'] * h
    return (np.log(np.array(V)[200:]), np.array(R)[200:], np.array(Y)[200:])


@nb.njit
def filt(e, q, w, al, be, nu, h0):
    """GARCH-t; tomorrow's variance reacts to q (q = e^2 for GARCH, q = scaled range^2 for Range-GARCH)."""
    n = len(e)
    H = np.empty(n + 1)
    L = np.empty(n)
    h = h0
    k = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(math.pi * (nu - 2))
    for t in range(n):
        H[t] = h
        L[t] = k - 0.5 * math.log(h) - (nu + 1) / 2 * math.log(1 + e[t] ** 2 / (h * (nu - 2)))
        h = w + al * q[t] + be * h
    H[n] = h
    return (L, H)


def fit_rival(e, q):
    s2 = e.var()
    sg = lambda a: 1 / (1 + math.exp(-a))
    un = lambda p: (math.exp(p[0]) * s2 * (1 - sg(p[1])), sg(p[1]) * sg(p[2]), sg(p[1]) * (1 - sg(p[2])), 2.1 + math.exp(min(p[3], 5)))
    o = min((minimize(lambda p: -filt(e, q, *un(p), s2)[0].sum() + 0.5 * (p[0] / 0.7) ** 2, [0, 3, s0, 1.2], method='Nelder-Mead', options=dict(maxiter=4000, xatol=0.0001, fatol=0.0001)) for s0 in (-2.5, -0.5)), key=lambda o: o.fun)
    return (un(o.x), s2)


def rival_paths(mu, par, h, z, qz, seed):
    """z: standardised kicks, qz: matching reaction term divided by h."""
    r = np.random.default_rng(seed)
    w, al, be, nu = par
    h = np.full(NP, h)
    out = np.empty((NP, H))
    for t in range(H):
        if z is None:
            k = r.standard_t(nu, NP) * math.sqrt((nu - 2) / nu)
            q = k * k
        else:
            i = r.integers(len(z), size=NP)
            k, q = (z[i], qz[i])
        out[:, t] = mu + np.sqrt(h) * k
        h = w + al * h * q + be * h
    return out


def crps(s, y):
    s = np.sort(s)
    n = len(s)
    return np.abs(s - y).mean() - ((2 * np.arange(1, n + 1) - n - 1) * s).sum() / n ** 2
