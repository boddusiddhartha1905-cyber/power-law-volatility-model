"""The same real test on 20 companies. Rules fixed before any of the 18 new price files was opened:
  - the 20 companies below, chosen for different industries, none added or dropped afterwards
  - the same dates for all: prices from 28 Dec 2021 to 24 Dec 2026, last 252 days are the test year
  - same model, same rivals and same settings as real_test.py; nothing is refitted in the test year
  - main question: is the average daily score higher than GARCH-t, and than GARCH that also sees the daily range?
  - stocks move together, so the uncertainty comes from month-long blocks of the 20-stock average, not from 20 "separate" results
Run: many_stocks.py fit AAPL MSFT ...   (one worker per stock, saves results/many/NAME.npz)
     many_stocks.py summary
"""
import datetime as dt
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.stats import norm, t as tdist
import garch
import model
import model_no_direction as old
import real_test
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "many")
STOCKS = ["GOOGL", "NVDA", "AAPL", "MSFT", "AMZN", "META", "TSLA", "INTC", "JPM", "GS",
          "JNJ", "PFE", "XOM", "CVX", "NEE", "WMT", "KO", "BA", "CAT", "DIS"]
FIRST, LAST, TEST = dt.date(2021, 12, 28), dt.date(2026, 12, 24), 252
MODELS = ("ours", "old", "range", "garch", "bell")


def read(name):
    """Dates, daily log returns and log of the daily high-low range."""
    D, P = real_test.load(os.path.join(HERE, "data", name + ".csv"))
    keep = [FIRST <= d <= LAST for d in D]
    D, P = [d for d, k in zip(D, keep) if k], P[keep]
    return D, P, np.diff(np.log(P[:, 0])), np.log(np.maximum(np.log(P[1:, 2] / P[1:, 3]), 1e-4))


class OneByOne:
    map = staticmethod(map)


def job(name):
    t0 = time.time()
    D, P, r, y = read(name)
    n, T = len(r), len(r) - TEST
    te = slice(T, n)
    mu = r[:T].mean()
    e = r - mu
    sd = e[:T].std()
    score, place, big = {}, {}, {}
    fitted = real_test.fit(r[:T], y[:T], OneByOne)
    for key, m, th in (("ours", model, model.unpack(fitted.x)), ("old", old, old.fit(r[:T], y[:T])[0])):
        hist = m.run_filter(r, y, th)[1]
        s, p = m.daily_forecast(r, th, hist)
        score[key], place[key] = s[te], p[te]
        below = lambda q: m.daily_forecast(np.full(n, mu + q), th, hist)[1][te].sum()
        big[key] = [[below(-k * sd), TEST - below(k * sd)] for k in (3, 4, 5)]
        if key == "ours":
            params = th
    score["bell"], place["bell"] = norm.logpdf(e[te], 0, sd), norm.cdf(e[te] / sd)
    big["bell"] = [[TEST * norm.cdf(-k)] * 2 for k in (3, 4, 5)]
    rg = np.exp(2 * y)
    rg *= (e[:T] ** 2).mean() / rg[:T].mean()
    for key, q in (("garch", e * e), ("range", rg)):
        p, s2 = garch.fit_rival(e[:T], q[:T])
        s, H = garch.filt(e, q, *p, s2)
        f, h = math.sqrt(p[3] / (p[3] - 2)), np.sqrt(H[:-1][te])
        score[key], place[key] = s[te], tdist.cdf(e[te] / h * f, p[3])
        big[key] = [[tdist.cdf(-k * sd / h * f, p[3]).sum()] * 2 for k in (3, 4, 5)]
    hit = [[(e[te] < -k * sd).sum(), (e[te] > k * sd).sum()] for k in (3, 4, 5)]
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, name + ".npz"), dates=np.array([str(d) for d in D[1:]][T:]), r=r[te], th=params, steps=fitted.nit, hit=hit,
             **{"score_" + k: v for k, v in score.items()}, **{"place_" + k: v for k, v in place.items()}, **{"big_" + k: v for k, v in big.items()})
    return name, {k: score[k].mean() for k in MODELS}, fitted.nit, time.time() - t0


def blocks(d):
    """Average and its uncertainty, from blocks of 21 trading days."""
    b = d[:len(d) // 21 * 21].reshape(-1, 21).mean(1)
    return d.mean(), b.std(ddof=1) / math.sqrt(len(b))


def summary(names=STOCKS):
    Z = {k: np.load(os.path.join(OUT, k + ".npz")) for k in names}
    assert all((z["dates"] == Z[names[0]]["dates"]).all() for z in Z.values()), "dates differ"
    print("stock   ours   range  garch  bell   | lead over range, garch (one standard error) | shocks/day  c   chance up")
    for k, z in Z.items():
        a, b = blocks(z["score_ours"] - z["score_range"]), blocks(z["score_ours"] - z["score_garch"])
        print(f"{k:6s} " + " ".join(f"{z['score_' + m].mean():.3f}" for m in ("ours", "range", "garch", "bell")) + f" | {a[0]:+.4f} ({a[1]:.4f})  {b[0]:+.4f} ({b[1]:.4f}) | {z['th'][4]:.3f} {z['th'][6]:.1f} {z['th'][13]:.2f}  steps {z['steps']}")
    S = {m: np.array([z["score_" + m] for z in Z.values()]) for m in MODELS}
    print(f"\nall {len(names)} stocks together")
    for m in MODELS:
        d = S["ours"] - S[m]
        lead, err = blocks(d.mean(0))
        p = np.concatenate([z["place_" + m] for z in Z.values()])
        exp = sum(z["big_" + m] for z in Z.values())
        print(f"{m:6s} average score {S[m].mean():.4f} | our lead {lead:+.4f} +- {err:.4f}, ours better on {(d.mean(1) > 0).sum()} of {len(names)} | inside 50% range {np.mean((p > .25) & (p < .75)):.1%}, 90% range {np.mean((p > .05) & (p < .95)):.1%} | expected big days, down/up at 3x 4x 5x {np.round(exp, 1).tolist()}")
    print("big days that really happened", sum(z["hit"] for z in Z.values()).tolist())


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        with ProcessPoolExecutor(8) as ex:
            for f in as_completed([ex.submit(job, k) for k in sys.argv[2:]]):
                name, s, steps, sec = f.result()
                print(f"{name:6s} done in {sec:.0f} s, {steps} steps", {k: round(float(v), 4) for k, v in s.items()}, flush=True)
    else:
        summary()
