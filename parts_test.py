"""Which part of the model gives the lead? Switch off one part at a time, retrain, and test on the same unseen year.
Rules fixed before any result was seen:
  full      : the model as it is (power-law shocks, up or down, and the price-volatility link)
  bellsize  : shocks stay, but their size J follows a bell curve with the same average and spread (no power law)
  noshock   : no shock days at all, only bell-curve kicks
  nolink    : no link between price direction and volatility (rho = 0, shocks up or down 50/50)
  gjr, gjr_range : stronger rivals, GARCH where a price fall raises volatility more than a rise (without and with the daily range)
Every version is retrained on the same 4 years, starting from the full model's answer, and never refitted in the test year.
A made-up check ("fake" stocks with a true power law, c = 3.2) shows whether this test is able to notice a power law.
Run: parts_test.py check | parts_test.py fit NAME ... | parts_test.py summary
"""
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numba as nb
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import t as tdist
import garch
import many_stocks as ms
import model as sm
from model import NG, LO, STEP, start_curve
OUT = os.path.join(ms.HERE, "results", "parts")
KIND = dict(full=1, bellsize=2, noshock=0, nolink=1)
# numbers that are held still in each version (positions in model.NAMES)
STILL = dict(full=[], bellsize=[], noshock=[4, 5, 6, 8, 9, 13], nolink=[7, 13])
TEST = ms.TEST


@nb.njit(nogil=True)
def _filter(r, y, th, a0, scores, kind):
    """Same filter as model.py. kind 0: no shocks, 1: power-law shocks, 2: shocks with bell-curve sizes."""
    mu, xbar, kap, sig, lam, a, c, rho, g, s, d, tau, hh, pup = th
    if kind == 0:
        lam = 0.0
    b = 1 / (sig * c)
    k0 = lam * g * (a + b) * (1 - 2 * pup)
    n = len(r)
    al = a0.copy()
    new, wt = np.empty(NG), np.empty(NG)
    ll = 0.0
    x = xbar + LO + STEP * np.arange(NG)
    v = np.exp(x)
    hist = np.empty((n + 1, NG))
    hist[0] = al
    q0 = 1 - rho * rho
    n0 = (1 - lam) / (2 * math.pi * math.sqrt(q0))
    vw = 1 + s * s
    det = vw - rho * rho
    Pu, Pc, Pw = vw / det, -rho / det, 1 / det
    sh = (sm._shock(g, lam * (1 - pup), a, b, rho, s), sm._shock(-g, lam * pup, a, b, rho, s))
    # bell-curve sizes: (u, w) on a shock day is one tilted bell curve for each direction
    mj, V = a + b, 1 + b * b
    co, W = (rho - g * b * b, rho + g * b * b), vw + g * g * b * b
    de = (V * W - co[0] ** 2, V * W - co[1] ** 2)
    nn = (lam * (1 - pup) / (2 * math.pi * math.sqrt(de[0])), lam * pup / (2 * math.pi * math.sqrt(de[1])))
    mw = (-g * mj, g * mj)
    for t in range(n):
        new[:] = 0.0
        lik = 0.0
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
                if kind == 1:
                    C = Pu * u * u + 2 * Pc * u * w + Pw * w * w
                    for D in range(2):
                        cu, cw, A, ra, l1 = sh[D]
                        B = u * cu + w * cw - 1 / b
                        z = (B / A - a) * ra
                        if z > -8:
                            ex = l1 - 0.5 * C + 0.5 * B * B / A
                            if ex > -80:
                                p += math.exp(ex) * 0.5 * math.erfc(-z / 1.4142135624)
                elif kind == 2:
                    U = u - mj
                    for D in range(2):
                        Q = w - mw[D]
                        q = (W * U * U - 2 * co[D] * U * Q + V * Q * Q) / de[D]
                        if q < 80:
                            p += nn[D] * math.exp(-0.5 * q)
                new[j] += f * p
        for j in range(NG):
            lik += new[j]
        if not lik > 1e-300:
            return -1e10, hist
        ll += math.log(lik)
        al = new / lik
        hist[t + 1] = al
        scores[t] = math.log(lik)
    return ll, hist


def run_filter(r, y, th, kind):
    return _filter(r, y, th, start_curve(th), np.empty(len(r)), kind)


def daily_forecast(r, th, hist, kind):
    if kind == 1:
        return sm.daily_forecast(r, th, hist)
    mu, xbar, kap, sig, lam, a, c, rho, g, s, d, tau, hh, pup = th
    if kind == 0:
        lam = 0.0
    b = 1 / (sig * c)
    k0 = lam * g * (a + b) * (1 - 2 * pup)
    v = np.exp(xbar + LO + STEP * np.arange(NG))
    w = (r[:, None] - mu) / v - k0
    sd = math.sqrt(1 + s * s + g * g * b * b)
    ph = lambda z: np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    den, cdf = (1 - lam) * ph(w), (1 - lam) * ndtr(w)
    for D, ch in ((-1, lam * (1 - pup)), (1, lam * pup)):
        z = (w - D * g * (a + b)) / sd
        den, cdf = den + ch * ph(z) / sd, cdf + ch * ndtr(z)
    al = hist[:-1]
    return np.log((al * den / v).sum(1)), (al * cdf).sum(1)


def repack(th):
    """Undo model.unpack."""
    lg = lambda q: math.log(q / (1 - q))
    p = [th[0] * 1000, th[1], math.log(th[2]), math.log(th[3]), lg(th[4] / 0.25), th[5], math.log(th[6] - 2.2), math.atanh(th[7]), math.log(th[8]), math.log(th[9]), th[10], math.log(th[11]), th[12], lg(th[13])]
    return np.array([min(max(q, lo), hi) for q, (lo, hi) in zip(p, sm.BOUNDS)])


def fit(r, y, version, p0):
    pr = sm.prior(math.log(np.std(r)) - 0.1)
    kind, free = KIND[version], [i for i in range(14) if i not in STILL[version]]
    base = p0.copy()
    if version == "nolink":
        base[[7, 13]] = 0

    def full(q):
        p = base.copy()
        p[free] = q
        return p

    def obj(q):
        z = ((full(q) - pr[:, 0]) / pr[:, 1])[free]
        return -run_filter(r, y, sm.unpack(full(q)), kind)[0] + 0.5 * (z ** 2).sum()

    def both(q):
        f0 = obj(q)
        return f0, np.array([(obj(q + 1e-4 * e) - f0) / 1e-4 for e in np.eye(len(q))])
    o = minimize(both, base[free], jac=True, method="L-BFGS-B", bounds=[sm.BOUNDS[i] for i in free], options=dict(maxiter=150, ftol=1e-7))
    return sm.unpack(full(o.x)), o.nit


@nb.njit
def gjr_filter(e, q, w, al, ga, be, nu, h0):
    n = len(e)
    H, L = np.empty(n + 1), np.empty(n)
    h = h0
    k = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(math.pi * (nu - 2))
    for t in range(n):
        H[t] = h
        L[t] = k - 0.5 * math.log(h) - (nu + 1) / 2 * math.log(1 + e[t] ** 2 / (h * (nu - 2)))
        h = w + (al + (ga if e[t] < 0 else 0.0)) * q[t] + be * h
    H[n] = h
    return L, H


def fit_gjr(e, q):
    s2 = e.var()
    sg = lambda z: 1 / (1 + math.exp(-min(max(z, -40), 40)))

    def un(p):
        per, sh, asym = sg(p[1]), sg(p[2]), sg(p[4])
        return math.exp(p[0]) * s2 * (1 - per), per * sh * (1 - asym), 2 * per * sh * asym, per * (1 - sh), 2.1 + math.exp(min(p[3], 5))
    cost = lambda p: -gjr_filter(e, q, *un(p), s2)[0].sum() + 0.5 * (p[0] / 0.7) ** 2
    runs = [minimize(cost, [0, 3, a, 1.2, b], method="Nelder-Mead", options=dict(maxiter=8000, maxfev=8000, xatol=1e-4, fatol=1e-4)) for a in (-2.5, -0.5) for b in (-3, 0, 2)]
    return un(min(runs, key=lambda o: o.fun).x), s2


def job(name):
    t0 = time.time()
    if name.startswith("fake"):
        import made_up_test
        r, y = made_up_test.ours(100 + 2 * int(name[4:]))      # even seeds: true power law c = 3.2
        versions, p0 = ("full", "bellsize", "noshock"), sm.prior(math.log(np.std(r[:1008])) - 0.1)[:, 0]
    else:
        _, _, r, y = ms.read(name)
        versions, p0 = tuple(KIND), repack(np.load(os.path.join(ms.OUT, name + ".npz"))["th"])
    n, T = len(r), len(r) - TEST
    te = slice(T, n)
    mu = r[:T].mean()
    e = r - mu
    sd = e[:T].std()
    save = dict(r=r[te], hit=[[(e[te] < -k * sd).sum(), (e[te] > k * sd).sum()] for k in (3, 4, 5)])
    for ver in versions:
        kind = KIND[ver]
        if ver == "full" and not name.startswith("fake"):
            th, nit = np.load(os.path.join(ms.OUT, name + ".npz"))["th"], 0
        else:
            th, nit = fit(r[:T], y[:T], ver, p0)
            if ver == "full":
                p0 = repack(th)
        hist = run_filter(r, y, th, kind)[1]
        s, p = daily_forecast(r, th, hist, kind)
        below = lambda q: daily_forecast(np.full(n, mu + q), th, hist, kind)[1][te].sum()
        save.update({"score_" + ver: s[te], "place_" + ver: p[te], "th_" + ver: th, "steps_" + ver: nit, "big_" + ver: [[below(-k * sd), TEST - below(k * sd)] for k in (3, 4, 5)]})
    rg = np.exp(2 * y)
    rg *= (e[:T] ** 2).mean() / rg[:T].mean()
    for key, q in (("gjr", e * e), ("gjr_range", rg)):
        p, s2 = fit_gjr(e[:T], q[:T])
        s, H = gjr_filter(e, q, *p, s2)
        f, h = math.sqrt(p[4] / (p[4] - 2)), np.sqrt(H[:-1][te])
        old = garch.filt(e[:T], q[:T], *garch.fit_rival(e[:T], q[:T])[0], s2)[0].sum()
        save.update({"score_" + key: s[te], "place_" + key: tdist.cdf(e[te] / h * f, p[4]), "th_" + key: p, "train_gain_" + key: s[:T].sum() - old, "big_" + key: [[tdist.cdf(-k * sd / h * f, p[4]).sum()] * 2 for k in (3, 4, 5)]})
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, name + ".npz"), **save)
    return name, {k[6:]: round(float(v.mean()), 4) for k, v in save.items() if k.startswith("score_")}, time.time() - t0


def table(names, keys, title):
    Z = {k: np.load(os.path.join(OUT, k + ".npz")) for k in names}
    print(f"\n{title}: {len(names)} stocks")
    full = np.array([z["score_full"] for z in Z.values()])
    for m in keys:
        d = full - np.array([z["score_" + m] for z in Z.values()])
        lead, err = ms.blocks(d.mean(0))
        exp = sum(z["big_" + m] for z in Z.values()).sum(1)
        p = np.concatenate([z["place_" + m] for z in Z.values()])
        print(f"{m:10s} score {full.mean() - d.mean():.4f} | full model ahead by {lead:+.4f} +- {err:.4f}, on {(d.mean(1) > 0).sum()} of {len(names)} | expected days over 3x 4x 5x: {np.round(exp, 1)} | 90% range {np.mean((p > .05) & (p < .95)):.1%}")
    print("really happened", sum(z["hit"] for z in Z.values()).sum(1))
    return Z


def check():
    from scipy.integrate import quad
    th = sm.unpack(sm.prior(math.log(.022))[:, 0])
    th[13], th[8], th[9] = .4, .4, 1.0
    r0 = np.random.default_rng(3)
    r, y = r0.normal(0, .022, 300), np.log(.022) + r0.normal(.2, .3, 300)
    print("power-law version equals model.py:", run_filter(r, y, th, 1)[0], sm.run_filter(r, y, th)[0])
    off = th.copy()
    off[4] = 1e-14
    print("no-shock version equals model.py with shock chance zero:", run_filter(r, y, th, 0)[0], sm.run_filter(r, y, off)[0])
    # one filter step for the bell-size version against brute force over the shock size
    mu, xbar, kap, sig, lam, a, c, rho, g, s, d, tau, hh, pup = th
    b = 1 / (sig * c)
    x = xbar + LO + STEP * np.arange(NG)
    a0 = np.zeros(NG)
    a0[40] = 1
    r1, y1 = np.array([.05]), np.array([math.log(.05)])
    got = _filter(r1, y1, th, a0, np.empty(1), 2)
    k0 = lam * g * (a + b) * (1 - 2 * pup)
    w, m = (r1[0] - mu) / math.exp(x[40]) - k0, x[40] - kap * (x[40] - xbar)

    def dens(u):
        out = (1 - lam) * math.exp(-.5 * (u * u - 2 * rho * u * w + w * w) / (1 - rho ** 2)) / (2 * math.pi * math.sqrt(1 - rho ** 2))
        dt = 1 + s * s - rho ** 2
        for D, ch in ((1, lam * pup), (-1, lam * (1 - pup))):
            F = lambda j: math.exp(-.5 * ((1 + s * s) * (u - j) ** 2 - 2 * rho * (u - j) * (w - D * g * j) + (w - D * g * j) ** 2) / dt) / (2 * math.pi * math.sqrt(dt)) * math.exp(-.5 * ((j - a - b) / b) ** 2) / (b * math.sqrt(2 * math.pi))
            out += ch * quad(F, a + b - 9 * b, a + b + 9 * b, limit=400, points=[u])[0]
        return out
    want = np.array([dens((q - m) / sig) if (q - m) / sig > -7.5 else 0 for q in x])
    print("bell-size version, biggest gap from brute force:", np.abs(got[1][1] - want / want.sum()).max())
    rr = np.linspace(-1.2, 1.2, 24001)
    al = np.tile(start_curve(th), (len(rr) + 1, 1))
    for k in (0, 2):
        de, cd = daily_forecast(rr, th, al, k)
        dx = rr[1] - rr[0]
        print(f"forecast kind {k}: adds up to {np.exp(de).sum() * dx:.8f}, average return / mu {(rr * np.exp(de)).sum() * dx / mu:.6f}")
    q = repack(th)
    print("repack undoes unpack:", np.abs(sm.unpack(q) - th).max())


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "fit":
        with ProcessPoolExecutor(9) as ex:
            for f in as_completed([ex.submit(job, k) for k in sys.argv[2:]]):
                print("%s %s %.0f s" % f.result(), flush=True)
    else:
        table(ms.STOCKS, ("full", "bellsize", "noshock", "nolink", "gjr", "gjr_range"), "REAL")
        table(["fake%d" % i for i in range(8)], ("full", "bellsize", "noshock", "gjr", "gjr_range"), "MADE UP, true power law")
