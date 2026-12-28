"""The model: bell-curve kicks on normal days, power-law shocks (up or down) on rare days.

  r_t     = mu + v_t*(k0 + w_t),  v_t = exp(x_t)            daily log return
  x_{t+1} = x_t - kappa*(x_t - xbar) + sigma*u_t             log volatility, tomorrow
  normal day : u = z1,      w = z2                           bell curves with correlation rho
  shock day  : u = z1 + J,  w = z2 + D*g*J + s*eps           chance lam
               D = +1 (price jumps up) with chance p_up, D = -1 (price drops) otherwise
  J = a + b*Exponential, b = 1/(sigma*c): a shock multiplies volatility by k = exp(sigma*J) with
      P(k > K) = (k_min/K)^c                                 <- the power law
  Volatility always jumps UP on a shock day. Only the price has a direction.
  k0 = lam*g*(a+b)*(1 - 2*p_up) keeps the average daily return equal to mu.
The day's high-low range y_t is the second, noisy look at volatility.
"""
import math
import numpy as np, numba as nb
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import minimize
from scipy.special import ndtr, log_ndtr
# Volatility is hidden, so we track a probability curve over NG possible values of log volatility.
NG = 100
LO, HI = (-1.4, 2.2)
STEP = (HI - LO) / (NG - 1)
NAMES = ['mu', 'xbar', 'kappa', 'sigma', 'lam', 'a', 'c', 'rho', 'g', 's', 'd', 'tau', 'h', 'p_up']


# Turns the 14 free numbers used in training into the real parameters (chances stay between 0 and 1, sizes stay positive).
def unpack(p):
    return np.array([p[0] / 1000, p[1], math.exp(p[2]), math.exp(p[3]), 0.25 / (1 + math.exp(-p[4])), p[5], 2.2 + math.exp(p[6]), math.tanh(p[7]), math.exp(p[8]), math.exp(p[9]), p[10], math.exp(p[11]), p[12], 1 / (1 + math.exp(-p[13]))])


# Starting guess and width for each number. These weak guesses stop 4 years of data from giving absurd values.
def prior(xb):
    return np.array([[0.3, 0.5], [xb, 0.5], [math.log(0.05), 0.7], [math.log(0.06), 0.4], [math.log(0.03 / 0.22), 0.7], [2.0, 0.6], [math.log(2.8), 0.6], [-0.4, 0.4], [math.log(0.3), 0.5], [math.log(1.5), 0.35], [0.05, 0.2], [math.log(0.3), 0.3], [0.25, 0.15], [0, 1.0]])
BOUNDS = [(-4, 4), (-7, -2), (-5.5, -0.7), (-3.2, -1.2), (-5, 2), (0.5, 5), (-3, 3), (-1.5, 0.8), (-3.5, 0.4), (-1, 1.5), (-0.8, 1), (-2.5, 0.5), (-0.1, 0.8), (-4, 4)]


# What we believe about volatility before seeing any data.
def start_curve(th):
    x = LO + STEP * np.arange(NG)
    q = np.exp(-0.5 * (x / 0.35) ** 2)
    return q / q.sum()


@nb.njit
def _shock(g, chance, a, b, rho, s):
    """Constants of the shock-day density of (u, w) when w = z2 - g*J + s*eps (use -g for an up shock)."""
    vw = 1 + s * s
    det = vw - rho * rho
    Pu, Pc, Pw = (vw / det, -rho / det, 1 / det)
    A = Pu - 2 * g * Pc + g * g * Pw
    return (Pu - g * Pc, Pc - g * Pw, A, math.sqrt(A), math.log(max(chance, 1e-300) / (b * math.sqrt(2 * math.pi) * math.sqrt(det * A))) + a / b)


@nb.njit(nogil=True)
def _filter(r, y, th, a0, scores):
    mu, xbar, kap, sig, lam, a, c, rho, g, s, d, tau, hh, pup = th
    b = 1 / (sig * c)
    k0 = lam * g * (a + b) * (1 - 2 * pup)
    n = len(r)
    al = a0.copy()
    new = np.empty(NG)
    wt = np.empty(NG)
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
    sh = (_shock(g, lam * (1 - pup), a, b, rho, s), _shock(-g, lam * pup, a, b, rho, s))
    # Go through the days one at a time, using only the past.
    for t in range(n):
        new[:] = 0.0
        lik = 0.0
        # 1. How well does each possible volatility explain today's high-low range?
        for i in range(NG):
            e = (y[t] - x[i] - d - hh * min(abs((r[t] - mu) / v[i] - k0), 2.5)) / tau
            wt[i] = al[i] * math.exp(-0.5 * e * e) / (tau * 2.5066282746)
        # 2. How well does it explain today's return, and where could volatility go tomorrow?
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
                # normal day: bell curve
                q = (u * u - 2 * rho * u * w + w * w) / q0
                if q < 80:
                    p = n0 * math.exp(-0.5 * q)
                C = Pu * u * u + 2 * Pc * u * w + Pw * w * w
                # shock day: once for a down shock, once for an up shock
                for D in range(2):
                    cu, cw, A, ra, l1 = sh[D]
                    B = u * cu + w * cw - 1 / b
                    z = (B / A - a) * ra
                    if z > -8:
                        ex = l1 - 0.5 * C + 0.5 * B * B / A
                        if ex > -80:
                            p += math.exp(ex) * 0.5 * math.erfc(-z / 1.4142135624)
                new[j] += f * p
        # 3. Add everything up, then rescale so the chances sum to 1.
        for j in range(NG):
            lik += new[j]
        if not lik > 1e-300:
            return (-10000000000.0, hist)
        ll += math.log(lik)
        al = new / lik
        hist[t + 1] = al
        scores[t] = math.log(lik)
    return (ll, hist)


# Runs the filter. Returns the log-likelihood, the volatility curve for every day, and each day's score.
def run_filter(r, y, th, a0=None):
    sc = np.empty(len(r))
    return (*_filter(r, y, th, start_curve(th) if a0 is None else a0, sc), sc)


# Training: find the parameters that make the training years most likely.
def fit(r, y):
    pr = prior(math.log(np.std(r)) - 0.1)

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
    o = minimize(obj, pr[:, 0], jac=grad, method='L-BFGS-B', bounds=BOUNDS, options=dict(maxiter=40, ftol=1e-07))
    return (unpack(o.x), o)


def _gap(X, th):
    """Density and P(below) of g*J + bell curve of width sqrt(1+s^2), the size of a shock-day price kick along its direction."""
    sig, a, c, g, s = (th[3], th[5], th[6], th[8], th[9])
    be = g / (sig * c)
    sd = math.sqrt(1 + s * s)
    q = X - g * a
    den = np.exp(np.clip(sd * sd / (2 * be * be) - q / be + log_ndtr(q / sd - sd / be), -700, 50)) / be
    return (den, ndtr(q / sd) - be * den)


def daily_forecast(r, th, hist):
    """For each day, using only earlier days: log density of the return and its position (0 to 1) in the forecast."""
    mu, xbar, kap, sig, lam, a, c, rho, g, s, d, tau, hh, pup = th
    b = 1 / (sig * c)
    v = np.exp(xbar + LO + STEP * np.arange(NG))
    k0 = lam * g * (a + b) * (1 - 2 * pup)
    w = (r[:, None] - mu) / v - k0
    du, cu = _gap(w, th)
    dd, cd = _gap(-w, th)
    den = (1 - lam) * np.exp(-0.5 * w * w) / math.sqrt(2 * math.pi) + lam * (pup * du + (1 - pup) * dd)
    cdf = (1 - lam) * ndtr(w) + lam * (pup * cu + (1 - pup) * (1 - cd))
    al = hist[:-1]
    return (np.log((al * den / v).sum(1)), (al * cdf).sum(1))


@nb.njit(parallel=True)
def futures(th, a0, days, n, seed):
    """Possible futures: volatility and cumulative return for every simulated path."""
    mu, xbar, kap, sig, lam, a, c, rho, g, s, d, tau, hh, pup = th
    b = 1 / (sig * c)
    k0 = lam * g * (a + b) * (1 - 2 * pup)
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
                # shock day: draw its size J (power law) and its direction D
                if np.random.random() < lam:
                    J = a - b * math.log(1 - np.random.random())
                    D = 1.0 if np.random.random() < pup else -1.0
                    u += J
                    w += D * g * J + s * np.random.normal()
                X[i, t] = x
                tot += mu + math.exp(x) * (k0 + w)
                R[i, t] = tot
                x += -kap * (x - xbar) + sig * u
    return (X, R)


def log_density(u, w, th):
    """ln p(u, w) for one day's pair of kicks: normal day + down shock + up shock."""
    mu, xbar, kap, sig, lam, a, c, rho, g, s, d, tau, hh, pup = th
    b = 1 / (sig * c)
    q0 = 1 - rho ** 2
    vw = 1 + s * s
    det = vw - rho ** 2
    out = math.log((1 - lam) / (2 * math.pi * math.sqrt(q0))) - 0.5 * (u * u - 2 * rho * u * w + w * w) / q0
    C = (vw * u * u - 2 * rho * u * w + w * w) / det
    for gg, ch in ((g, lam * (1 - pup)), (-g, lam * pup)):
        cu, cw, A, ra, l1 = _shock(gg, ch, a, b, rho, s)
        B = u * cu + w * cw - 1 / b
        out = np.logaddexp(out, l1 - 0.5 * C + 0.5 * B * B / A + log_ndtr((B / A - a) * ra))
    return out


def least_action(th, x0, days, R):
    """Cheapest set of kicks (volatility and price) that ends at total return R after `days`.
    Daily cost = -ln[p(u,w)/p(0,0)]; tries starts with no shock, one down shock and one up shock."""
    mu, xbar, kap, sig, lam, a, c, rho, g, s, d, tau, hh, pup = th
    b = 1 / (sig * c)
    k0 = lam * g * (a + b) * (1 - 2 * pup)
    # Table of the daily cost for every pair of kicks.
    U, Wg = (np.linspace(-6, 30, 361), np.linspace(-20, 20, 401))
    u, w = np.meshgrid(U, Wg, indexing='ij')
    sp = RectBivariateSpline(U, Wg, -log_density(u, w, th))
    C0 = sp(0, 0)[0, 0]
    f = 1 - kap
    sc = 1 / (math.exp(xbar) * math.sqrt(days))

    # Volatility path made by a list of volatility kicks.
    def path(u):
        e = np.empty(days)
        e[0] = x0 - xbar
        for t in range(days - 1):
            e[t + 1] = f * e[t] + sig * u[t]
        return xbar + e

    # How far the path ends from the target return (0 = exactly on target).
    def h(yv):
        x = path(yv[:days])
        v = np.exp(x)
        return (sc * (mu * days + (v * (k0 + yv[days:])).sum() - R), x, v)

    # Lowers the cost while pushing the ending onto the target.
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
            o = minimize(F, yv, jac=True, method='L-BFGS-B', bounds=[(-5.9, 29.9)] * days + [(-19.9, 19.9)] * days, options=dict(maxiter=400))
            yv = o.x
            hh = h(yv)[0]
            L += M * hh
            if abs(hh) < 1e-05:
                break
        return (sp.ev(yv[:days], yv[days:]).sum() - days * C0, yv, h(yv))
    # Try several starting paths, so we do not get stuck on a poor one. Keep the cheapest.
    w0 = np.clip((R - mu * days) / (math.exp(xbar) * days), -3, 3)
    starts = [np.r_[np.zeros(days), np.full(days, w0)]]
    for D in (-1, 1):
        for dd in (0, days // 4, days // 2):
            yv = starts[0].copy()
            yv[dd] = 12
            yv[days + dd] = np.clip(w0 + D * g * 12, -19, 19)
            starts.append(yv)
    sols = [q for q in map(solve, starts) if abs(q[2][0]) < 0.001]
    S, yv, (hh, x, v) = min(sols, key=lambda q: q[0])
    i = int(yv[:days].argmax())
    return dict(S=S, miss=hh / sc, vol=v, cum=np.cumsum(mu + v * (k0 + yv[days:])), biggest=yv[i], day=i + 1, price_kick=yv[days + i], u=yv[:days], w=yv[days:])
