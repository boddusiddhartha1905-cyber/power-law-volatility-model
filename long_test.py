"""Twenty years of prices: train on 16 years (2007 to 2022), predict the latest 4 (2023 to 24 Dec 2026).
Rules fixed before any result was seen:
  - the same 20 companies; Tesla (from 2010) and Meta (from 2012) have fewer training years
  - trained once on data up to 30 Dec 2022, never refitted; each forecast uses only earlier days
  - versions: full (power-law shock sizes), bellsize (bell-curve shock sizes), noshock; rivals: GARCH-t, GARCH with range,
    both also with the link between falling prices and rising volatility (gjr, gjr_range), and a plain bell curve
  - question 1: does the full model predict better than the rivals over 4 years?
  - question 2: power law or bell curve for the shock sizes? Judged by the 4-year score, and by the fit to the 16 years
    (fair, because both versions have the same 14 numbers and the same starting guesses)
  - made-up stocks of the same length, 6 with a true power law and 6 with true bell-curve sizes, show what this test can detect
  - uncertainty: month-long blocks of the average over the companies
Run: long_test.py fit NAME ... | long_test.py summary
"""
import datetime as dt
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, t as tdist
import fast_filter as ff
import garch
import many_stocks as ms
import model as sm
import parts_test as pt
import real_test
OUT = os.path.join(ms.HERE, "results", "long")
SPLIT, LAST = dt.date(2023, 1, 1), dt.date(2026, 12, 24)
MOVES = np.array([1, 1.5, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30]) / 100      # "a day bigger than this"
FAKES = ["power%d" % i for i in range(6)] + ["bell%d" % i for i in range(6)]


def fit(r, y, version, p0):
    """Same training as parts_test.fit, with the faster filter."""
    pr = sm.prior(math.log(np.std(r)) - 0.1)
    kind, free = pt.KIND[version], [i for i in range(14) if i not in pt.STILL[version]]

    def full(q):
        p = p0.copy()
        p[free] = q
        return p

    def obj(q):
        return -ff.run_filter(r, y, sm.unpack(full(q)), kind)[0] + 0.5 * (((full(q) - pr[:, 0]) / pr[:, 1])[free] ** 2).sum()

    def both(q):
        f0 = obj(q)
        return f0, np.array([(obj(q + 1e-4 * e) - f0) / 1e-4 for e in np.eye(len(q))])
    o = minimize(both, p0[free], jac=True, method="L-BFGS-B", bounds=[sm.BOUNDS[i] for i in free], options=dict(maxiter=150, ftol=5e-8))
    return full(o.x), o.nit


def fake(name):
    import power_check
    shape, seed = name.rstrip("0123456789"), int(name[-1])
    r, y = power_check.stock(500 + seed, 4032, shape)
    q = power_check.TH
    p0 = pt.repack(np.array([q["mu"], q["xb"], q["kap"], q["sig"], q["lam"], q["a"], q["c"], q["rho"], q["g"], q["s"], 0.05, 0.3, 0.25, q["pup"]]))
    out = {}
    for ver in ("full", "bellsize"):
        p0, _ = fit(r, y, ver, p0)
        s = np.empty(len(r))
        ff.run_filter(r, y, sm.unpack(p0), pt.KIND[ver], s)
        out["train_" + ver], out["th_" + ver] = s, sm.unpack(p0)
    return out


def real(name):
    D, P = real_test.load(os.path.join(ms.HERE, "long", name + ".csv"))
    r, y = np.diff(np.log(P[:, 0])), np.log(np.maximum(np.log(P[1:, 2] / P[1:, 3]), 1e-4))
    D = D[1:]
    n, T = len(r), sum(d < SPLIT for d in D)
    te = slice(T, n)
    mu = r[:T].mean()
    e = r - mu
    sd = e[:T].std()
    save = dict(dates=np.array([str(d) for d in D]), T=T, r=r, y=y)
    p0, _ = fit(r[T - 1008:T], y[T - 1008:T], "full", sm.prior(math.log(np.std(r[:T])) - 0.1)[:, 0])      # quick start from the last 4 training years
    for ver in ("full", "bellsize", "noshock"):
        kind = pt.KIND[ver]
        p, nit = fit(r[:T], y[:T], ver, p0)
        if ver == "full":
            p0 = p
        th, s = sm.unpack(p), np.empty(n)
        hist = ff.run_filter(r, y, th, kind, s)[1][T:]
        score, place = pt.daily_forecast(r[te], th, hist, kind)
        below = lambda q: pt.daily_forecast(np.full(n - T, q), th, hist, kind)[1].sum()
        save.update({"score_" + ver: score, "place_" + ver: place, "th_" + ver: th, "steps_" + ver: nit, "train_" + ver: s[:T],
                     "over_" + ver: [below(-q) + n - T - below(q) for q in MOVES]})
    rg = np.exp(2 * y)
    rg *= (e[:T] ** 2).mean() / rg[:T].mean()
    for key, q, link in (("garch", e * e, 0), ("range", rg, 0), ("gjr", e * e, 1), ("gjr_range", rg, 1)):
        if link:
            p, s2 = pt.fit_gjr(e[:T], q[:T])
            s, H = pt.gjr_filter(e, q, *p, s2)
        else:
            p, s2 = garch.fit_rival(e[:T], q[:T])
            s, H = garch.filt(e, q, *p, s2)
        nu, h = p[-1], np.sqrt(H[:-1][te])
        c = lambda q: tdist.cdf((q - mu) / h * math.sqrt(nu / (nu - 2)), nu)
        save.update({"score_" + key: s[te], "place_" + key: c(r[te]), "th_" + key: p, "over_" + key: [(c(-q) + 1 - c(q)).sum() for q in MOVES]})
    save.update(score_bell=norm.logpdf(e[te], 0, sd), place_bell=norm.cdf(e[te] / sd), over_bell=[(n - T) * (norm.cdf((-q - mu) / sd) + norm.sf((q - mu) / sd)) for q in MOVES])
    return save


def job(name):
    t0 = time.time()
    save = fake(name) if name in FAKES else real(name)
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, name + ".npz"), **save)
    return name, {k: round(float(v.mean()), 4) for k, v in save.items() if k.startswith("score_")}, round(float((save["train_full"] - save["train_bellsize"]).sum()), 2), time.time() - t0


def by_month(d, dates):
    """Average of a daily difference and its error, one block per calendar month. d: companies x days."""
    a = d.mean(0)
    m = np.array([q[:7] for q in dates])
    b = np.array([a[m == q].sum() for q in np.unique(m)])
    return a.mean(), math.sqrt(len(b) * b.var(ddof=1)) / len(a)


def summary():
    Z = {k: np.load(os.path.join(OUT, k + ".npz")) for k in ms.STOCKS}
    dates = [Z["GOOGL"]["dates"][int(Z["GOOGL"]["T"]):]][0]
    assert all((z["dates"][int(z["T"]):] == dates).all() for z in Z.values())
    F = np.array([z["score_full"] for z in Z.values()])
    print(f"test {dates[0]} to {dates[-1]}, {len(dates)} days, {F.size} company-days")
    for m in ("full", "bellsize", "noshock", "gjr_range", "range", "gjr", "garch", "bell"):
        d = F - np.array([z["score_" + m] for z in Z.values()])
        p = np.concatenate([z["place_" + m] for z in Z.values()])
        yr = [d[:, [q[:4] == str(k) for q in dates]].mean() for k in range(2023, 2027)]
        print(f"{m:10s} score {F.mean() - d.mean():.4f} | full ahead by {by_month(d, dates)[0]:+.4f} +- {by_month(d, dates)[1]:.4f}, on {(d.mean(1) > 0).sum()} of 20 | each year {np.round(yr, 4)} | 50% range {np.mean((p > .25) & (p < .75)):.1%}, 90% range {np.mean((p > .05) & (p < .95)):.1%}")
    print("\ndays with a move bigger than", " ".join(f"{100 * q:g}%" for q in MOVES))
    print("really happened", [int(sum((abs(z["r"][int(z["T"]):]) > q).sum() for z in Z.values())) for q in MOVES])
    for m in ("full", "bellsize", "noshock", "gjr_range", "garch", "bell"):
        print(f"{m:10s}", np.round(sum(z["over_" + m] for z in Z.values()), 1).tolist())
    print("\ntraining years, power law minus bell size (total log-likelihood):")
    d = {k: z["train_full"] - z["train_bellsize"] for k, z in Z.items()}
    print({k: round(float(v.sum()), 1) for k, v in d.items()})
    total = {}
    for k, z in Z.items():
        for q, v in zip(z["dates"], d[k]):
            total[q[:7]] = total.get(q[:7], 0) + v
    b = np.array(list(total.values()))
    print(f"sum {b.sum():.1f} +- {math.sqrt(len(b) * b.var(ddof=1)):.1f} over {len(b)} months, better on {sum(v.sum() > 0 for v in d.values())} of 20 companies")
    for s in ("power", "bell"):
        q = [float((z["train_full"] - z["train_bellsize"]).sum()) for z in (np.load(os.path.join(OUT, f"{s}{i}.npz")) for i in range(6))]
        print(f"made-up, truth = {s:5s}:", np.round(q, 1), f"average {np.mean(q):+.2f} per stock")
    print("fitted c:", np.round([z["th_full"][6] for z in Z.values()], 1), "\nchance of a shock:", np.round([z["th_full"][4] for z in Z.values()], 3), "\nchance up:", np.round([z["th_full"][13] for z in Z.values()], 2))


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        with ProcessPoolExecutor(9) as ex:
            for f in as_completed([ex.submit(job, k) for k in sys.argv[2:]]):
                try:
                    print("%s %s power minus bell %+.2f, %.0f s" % f.result(), flush=True)
                except Exception as err:
                    print("FAILED", repr(err), flush=True)
    else:
        summary()
