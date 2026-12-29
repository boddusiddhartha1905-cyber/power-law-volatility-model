"""Makes the made-up stocks of the 20-year test: the true shape of the shock sizes is known (power law or bell curve)."""
import math
import numpy as np

TH = dict(mu=.0004, xb=math.log(.018), kap=.05, sig=.065, lam=.045, a=1.6, c=6.0, rho=-.28, g=.3, s=2.3, pup=.35)   # typical of the 20 real fits


def stock(seed, days, shape):
    r = np.random.default_rng(seed)
    q = TH
    b = 1 / (q["sig"] * q["c"])
    k0 = q["lam"] * q["g"] * (q["a"] + b) * (1 - 2 * q["pup"])
    x, R, Y = q["xb"], np.empty(days + 200), np.empty(days + 200)
    for t in range(days + 200):
        W = np.cumsum(r.standard_normal(100)) * math.sqrt(.7 / 100)
        z2 = math.sqrt(.3) * r.standard_normal() + W[-1]
        u, w = q["rho"] * z2 + math.sqrt(1 - q["rho"] ** 2) * r.standard_normal(), z2
        if r.random() < q["lam"]:
            J = q["a"] + b * r.exponential() if shape == "power" else q["a"] + b + b * r.standard_normal()
            u, w = u + J, w + (1 if r.random() < q["pup"] else -1) * q["g"] * J + q["s"] * r.standard_normal()
        v = math.exp(x)
        R[t], Y[t] = q["mu"] + v * (k0 + w), math.log(v * (max(W.max(), 0) - min(W.min(), 0)))
        x += -q["kap"] * (x - q["xb"]) + q["sig"] * u
    return R[200:], Y[200:]
