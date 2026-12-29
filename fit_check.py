"""Was each version of the 20-year test fully trained? One full Newton step from the saved answer: how much better could the fit get?"""
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import fast_filter as ff
import long_test as L
import many_stocks as ms
import model as sm
import parts_test as pt


def job(a):
    name, ver = a
    z = np.load(os.path.join(L.OUT, name + ".npz"))
    if name in L.FAKES:
        import power_check
        r, y = power_check.stock(500 + int(name[-1]), 4032, name.rstrip("0123456789"))
    else:
        T = int(z["T"])
        r, y = z["r"][:T], z["y"][:T]
    pr, kind = sm.prior(math.log(np.std(r)) - 0.1), pt.KIND[ver]
    p = pt.repack(z["th_" + ver])
    lo, hi = np.array(sm.BOUNDS, float).T
    lik = lambda q: ff.run_filter(r, y, sm.unpack(q), kind)[0]
    obj = lambda q: -lik(q) + 0.5 * (((q - pr[:, 0]) / pr[:, 1]) ** 2).sum()
    h = 0.02 * pr[:, 1]
    free = [i for i in range(14) if p[i] - h[i] > lo[i] and p[i] + h[i] < hi[i]]
    f0, n = obj(p), len(free)
    E = np.eye(14)[free] * h[free][:, None]
    up, dn = np.array([obj(p + e) for e in E]), np.array([obj(p - e) for e in E])
    g, H = (up - dn) / 2, np.diag(up + dn - 2 * f0)
    for i in range(n):
        for j in range(i):
            H[i, j] = H[j, i] = obj(p + E[i] + E[j]) - up[i] - up[j] + f0
    w, V = np.linalg.eigh(H)
    step = -(V @ ((V.T @ g) / np.maximum(np.abs(w), 1e-3 * np.abs(w).max()))) @ E
    best, bp = f0, p
    for s in (1, .5, .25, .1):
        q = np.clip(p + s * step, lo, hi)
        f = obj(q)
        if f < best:
            best, bp = f, q
    return name, ver, f0 - best, lik(bp) - lik(p), sm.unpack(bp)


if __name__ == "__main__":
    names = sys.argv[1:] or ms.STOCKS + L.FAKES
    gain, th = {}, {}
    with ProcessPoolExecutor(9) as ex:
        for n, v, o, l, t in ex.map(job, [(n, v) for n in names for v in ("full", "bellsize")]):
            gain[n, v], th[f"{n}_{v}"] = l, t
            print(f"{n:6s} {v:9s} objective could improve by {o:.4f}, likelihood changes by {l:+.4f}", flush=True)
    np.savez(os.path.join(L.OUT, "fit_check.npz"), **th)
    for group, ks in (("real", ms.STOCKS), ("power", L.FAKES[:6]), ("bell", L.FAKES[6:])):
        d = np.array([float((z["train_full"] - z["train_bellsize"]).sum()) + gain[k, "full"] - gain[k, "bellsize"] for k in ks for z in [np.load(os.path.join(L.OUT, k + ".npz"))]])
        print(group, "power law minus bell size after the extra step:", np.round(d, 2).tolist(), f"sum {d.sum():.2f}, average {d.mean():+.2f}, positive {(d > 0).sum()} of {len(d)}")
