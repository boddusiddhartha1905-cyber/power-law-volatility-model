"""Version 2 for real stocks: volatility is HIDDEN and estimated from prices.

  r_t     = mu + v_t*(k0 + w_t),  v_t = exp(x_t)            daily log return
  y_t     = x_t + d + h*min(|w_t|,2.5) + tau*noise           log of the day's high-low range (a noisy look at volatility;
                                                            h: a big price day also has a wide range)
  x_{t+1} = x_t - kappa*(x_t - xbar) + sigma*u_t
  normal day : u = z1,      w = z2             bell curves with correlation rho
  shock day  : u = z1 + J,  w = z2 - g*J + s*eps            chance lam
  J = a + b*Exponential with b = 1/(sigma*c), so a shock multiplies volatility by k with
      P(k > K) = (k0/K)^c   <- the power law, on volatility itself (small shocks common, giant ones rare)
The filter tracks the full probability curve of x_t day by day, using only past data.
"""
import math
import numpy as np, numba as nb
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import minimize
from scipy.special import ndtr
NG = 100
LO, HI = (-1.4, 2.2)
STEP = (HI - LO) / (NG - 1)
NAMES = ['mu', 'xbar', 'kappa', 'sigma', 'lam', 'a', 'c', 'rho', 'g', 's', 'd', 'tau', 'h']


def unpack(p):
    return np.array([p[0] / 1000, p[1], math.exp(p[2]), math.exp(p[3]), 0.25 / (1 + math.exp(-p[4])), p[5], 2.2 + math.exp(p[6]), math.tanh(p[7]), p[8], math.exp(p[9]), p[10], math.exp(p[11]), p[12]])


def prior(xb):
    return np.array([[0.3, 0.5], [xb, 0.5], [math.log(0.05), 0.7], [math.log(0.06), 0.4], [math.log(0.03 / 0.22), 0.7], [2.0, 0.6], [math.log(2.8), 0.6], [-0.4, 0.4], [0.25, 0.2], [math.log(1.5), 0.35], [0.05, 0.2], [math.log(0.3), 0.3], [0.25, 0.15]])


@nb.njit(fastmath=False)
def _filter(r, y, th, a0, scores):
    mu, xbar, kap, sig, lam, a, c, rho, g, s, d, tau, hh = th
    b = 1 / (sig * c)
    k0 = lam * g * (a + b)
    n = len(r)
    al = a0.copy()
    new = np.empty(NG)
    ll = 0.0
    x = xbar + LO + STEP * np.arange(NG)
    v = np.exp(x)
    hist = np.empty((n + 1, NG))
    hist[0] = al
    q0 = 1 - rho * rho
    n0 = (1 - lam) / (2 * math.pi * math.sqrt(q0))
    vw = 1 + s * s
    det = vw - rho * rho
    Pu, Pc, Pw = (vw / det, -rho / det, 1 / det)
    A = Pu - 2 * g * Pc + g * g * Pw
    ra = math.sqrt(A)
    l1 = math.log(lam / (b * math.sqrt(2 * math.pi) * math.sqrt(det) * ra)) + a / b
    for t in range(n):
        new[:] = 0.0
        lik = 0.0
        wt = np.empty(NG)
        for i in range(NG):
            e = (y[t] - x[i] - d - hh * min(abs((r[t] - mu) / v[i] - k0), 2.5)) / tau
            wt[i] = al[i] * math.exp(-0.5 * e * e) / (tau * 2.5066282746)
        for i in range(NG):
            if al[i] < 1e-13:
                continue
            w = (r[t] - mu) / v[i] - k0
            f = wt[i] / (v[i] * sig) * STEP
            m = x[i] - kap * (x[i] - xbar)
            for j in range(NG):
                u = (x[j] - m) / sig
                if u < -7.5:
                    continue
                p = 0.0
                q = (u * u - 2 * rho * u * w + w * w) / q0
                if q < 80:
                    p = n0 * math.exp(-0.5 * q)
                B = u * (Pu - g * Pc) + w * (Pc - g * Pw) - 1 / b
                z = (B / A - a) * ra
                if z > -8:
                    C = Pu * u * u + 2 * Pc * u * w + Pw * w * w
                    ex = l1 - 0.5 * C + 0.5 * B * B / A
                    if ex > -80:
                        p += math.exp(ex) * 0.5 * math.erfc(-z / 1.4142135624)
                new[j] += f * p
        for j in range(NG):
            lik += new[j]
        if not lik > 1e-300:
            return (-10000000000.0, hist)
        ll += math.log(lik)
        al = new / lik
        hist[t + 1] = al
        scores[t] = math.log(lik)
    return (ll, hist)


def start_curve(th):
    x = LO + STEP * np.arange(NG)
    q = np.exp(-0.5 * (x / 0.35) ** 2)
    return q / q.sum()


def run_filter(r, y, th, a0=None):
    sc = np.empty(len(r))
    return (*_filter(r, y, th, start_curve(th) if a0 is None else a0, sc), sc)


def fit(r, y):
    pr = prior(math.log(np.std(r)) - 0.1)
    bounds = [(-4, 4), (-7, -2), (-5.5, -0.7), (-3.2, -1.2), (-5, 2), (0.5, 5), (-3, 3), (-1.5, 0.8), (-0.5, 1.2), (-1, 1.5), (-0.8, 1), (-2.5, 0.5), (-0.1, 0.8)]

    def obj(p):
        return -run_filter(r, y, unpack(p))[0] + 0.5 * (((p - pr[:, 0]) / pr[:, 1]) ** 2).sum()

    def grad(p):
        out = np.empty(len(p))
        f0 = obj(p)
        for i in range(len(p)):
            e = np.zeros(len(p))
            e[i] = 0.0001
            out[i] = (obj(p + e) - f0) / 0.0001
        return out
    o = minimize(obj, pr[:, 0], jac=grad, method='L-BFGS-B', bounds=bounds, options=dict(maxiter=35, ftol=1e-07))
    return (unpack(o.x), o)
_q, _w = np.polynomial.laguerre.laggauss(24)


def daily_forecast(r, th, hist):
    """For each day, using only earlier days: log density of the return and its position (0 to 1) in the forecast."""
    mu, xbar, kap, sig, lam, a, c, rho, g, s, d, tau, hh = th
    b = 1 / (sig * c)
    v = np.exp(xbar + LO + STEP * np.arange(NG))
    k0 = lam * g * (a + b)
    sd = math.sqrt(1 + s * s)
    j = a + b * _q
    w = (r[:, None] - mu) / v - k0
    ph = lambda z: np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    den = (1 - lam) * ph(w) + lam * (ph((w[..., None] + g * j) / sd) / sd) @ _w
    cdf = (1 - lam) * ndtr(w) + lam * ndtr((w[..., None] + g * j) / sd) @ _w
    al = hist[:-1]
    return (np.log((al * den / v).sum(1)), (al * cdf).sum(1))


@nb.njit(parallel=True)
def futures(th, a0, days, n, seed):
    """Possible futures: volatility and cumulative return for every simulated path."""
    mu, xbar, kap, sig, lam, a, c, rho, g, s, d, tau, hh = th
    b = 1 / (sig * c)
    k0 = lam * g * (a + b)
    cum = np.cumsum(a0)
    X = np.empty((n, days))
    R = np.empty((n, days))
    for h in nb.prange(50):
        np.random.seed(seed * 1000 + h)
        for i in range(h * (n // 50), (h + 1) * (n // 50)):
            x = xbar + LO + STEP * (np.searchsorted(cum, np.random.random() * cum[-1]) + np.random.random() - 0.5)
            tot = 0.0
            for t in range(days):
                z1 = np.random.normal()
                w = rho * z1 + math.sqrt(1 - rho * rho) * np.random.normal()
                u = z1
                if np.random.random() < lam:
                    J = a - b * math.log(1 - np.random.random())
                    u += J
                    w += -g * J + s * np.random.normal()
                X[i, t] = x
                tot += mu + math.exp(x) * (k0 + w)
                R[i, t] = tot
                x += -kap * (x - xbar) + sig * u
    return (X, R)


def least_action(th, x0, days, R):
    """Cheapest set of kicks (volatility and price) that ends at total return R after `days`."""
    mu, xbar, kap, sig, lam, a, c, rho, g, s, d, tau, hh = th
    b = 1 / (sig * c)
    k0 = lam * g * (a + b)
    U, Wg = (np.linspace(-6, 30, 361), np.linspace(-20, 12, 321))
    u, w = np.meshgrid(U, Wg, indexing='ij')
    q0 = 1 - rho ** 2
    vw = 1 + s * s
    det = vw - rho ** 2
    Pu, Pc, Pw = (vw / det, -rho / det, 1 / det)
    A = Pu - 2 * g * Pc + g * g * Pw
    from scipy.special import log_ndtr
    n0 = math.log((1 - lam) / math.sqrt(q0)) - 0.5 * (u * u - 2 * rho * u * w + w * w) / q0
    B = u * (Pu - g * Pc) + w * (Pc - g * Pw) - 1 / b
    n1 = math.log(lam * math.sqrt(2 * math.pi) / (b * math.sqrt(det * A))) + a / b - 0.5 * (Pu * u * u + 2 * Pc * u * w + Pw * w * w) + 0.5 * B * B / A + log_ndtr((B / A - a) * math.sqrt(A))
    sp = RectBivariateSpline(U, Wg, -np.logaddexp(n0, n1))
    C0 = sp(0, 0)[0, 0]
    f = 1 - kap
    pw = f ** np.arange(days)

    def path(u):
        e = np.empty(days)
        e[0] = x0 - xbar
        [e.__setitem__(t + 1, f * e[t] + sig * u[t]) for t in range(days - 1)]
        return xbar + e
    sc = 1 / (math.exp(xbar) * math.sqrt(days))

    def h(yv):
        x = path(yv[:days])
        v = np.exp(x)
        return (sc * (mu * days + (v * (k0 + yv[days:])).sum() - R), x, v)

    def solve(y0):
        L, M = (0.0, 10.0)
        yv = y0

        def F(yv):
            hh, x, v = h(yv)
            m = L + M * hh
            gx = v * (k0 + yv[days:])
            gu = np.zeros(days)
            q = 0.0
            for t in range(days - 1, 0, -1):
                q = gx[t] + f * q
                gu[t - 1] = sig * q
            return (sp.ev(yv[:days], yv[days:]).sum() - days * C0 + L * hh + 0.5 * M * hh * hh, np.r_[sp.ev(yv[:days], yv[days:], dx=1) + m * sc * gu, sp.ev(yv[:days], yv[days:], dy=1) + m * sc * v])
        for _ in range(6):
            o = minimize(F, yv, jac=True, method='L-BFGS-B', bounds=[(-5.9, 29.9)] * days + [(-19.9, 11.9)] * days, options=dict(maxiter=400))
            yv = o.x
            hh = h(yv)[0]
            L += M * hh
            if abs(hh) < 1e-05:
                break
        return (sp.ev(yv[:days], yv[days:]).sum() - days * C0, yv, h(yv))
    w0 = np.clip((R - mu * days) / (math.exp(xbar) * days), -3, 3)
    starts = [np.r_[np.zeros(days), np.full(days, w0)]]
    for dd in (0, days // 4, days // 2):
        yv = starts[0].copy()
        yv[dd] = 12
        yv[days + dd] = np.clip(w0 - g * 12, -19, 11)
        starts.append(yv)
    S, yv, (hh, x, v) = min((solve(q) for q in starts), key=lambda q: q[0])
    return dict(S=S, miss=hh / sc, vol=v, cum=np.cumsum(mu + v * (k0 + yv[days:])), biggest=yv[:days].max(), day=int(yv[:days].argmax()) + 1)
