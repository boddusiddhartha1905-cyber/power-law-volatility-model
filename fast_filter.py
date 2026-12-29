"""The same filter as parts_test.py, made faster for long histories: the exponentials of a whole row are taken at once
(Apple's vector maths library when present) and the bell-curve area comes from a fine table. test() shows it agrees."""
import ctypes
import math
import sys
import numba as nb
import numpy as np
from scipy.special import ndtr
from model import NG, LO, STEP, _shock, start_curve

if sys.platform == "darwin":
    _lib = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
    _vvexp = _lib.vvexp
    _vvexp.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    _vvexp.restype = None

    @nb.njit(nogil=True)
    def row_exp(a, n):
        _vvexp(a.ctypes, a.ctypes, n.ctypes)
else:
    @nb.njit(nogil=True)
    def row_exp(a, n):
        for i in range(n[0]):
            a[i] = math.exp(a[i])

_H = 1 / 256
_Z = np.arange(-9, 9 + 2 * _H, _H)
_P, _D = ndtr(_Z), np.exp(-0.5 * _Z ** 2) / math.sqrt(2 * math.pi) * _H


@nb.njit(nogil=True, inline="always")
def area(z, P, D):
    if z >= 9:
        return 1.0
    if z <= -9:
        return 0.0
    q = (z + 9) * 256
    i = int(q)
    t = q - i
    s = 1 - t
    return s * s * ((1 + 2 * t) * P[i] + t * D[i]) + t * t * ((3 - 2 * t) * P[i + 1] - s * D[i + 1])


@nb.njit(nogil=True)
def _filter(r, y, th, a0, scores, kind, P, Dv):
    mu, xbar, kap, sig, lam, a, c, rho, g, s, d, tau, hh, pup = th
    if kind == 0:
        lam = 0.0
    b = 1 / (sig * c)
    k0 = lam * g * (a + b) * (1 - 2 * pup)
    n = len(r)
    al = a0.copy()
    new, wt, ob, E = np.empty(NG), np.empty(NG), np.empty(NG), np.empty(3 * NG)
    size, one = np.array([3 * NG if kind else NG], np.int32), np.array([NG], np.int32)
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
    sh = (_shock(g, lam * (1 - pup), a, b, rho, s), _shock(-g, lam * pup, a, b, rho, s))
    mj, V = a + b, 1 + b * b
    co, W = (rho - g * b * b, rho + g * b * b), vw + g * g * b * b
    de = (V * W - co[0] ** 2, V * W - co[1] ** 2)
    ln = (math.log(max(lam * (1 - pup), 1e-300) / (2 * math.pi * math.sqrt(de[0]))), math.log(max(lam * pup, 1e-300) / (2 * math.pi * math.sqrt(de[1]))))
    du = STEP / sig
    for t in range(n):
        new[:] = 0.0
        for i in range(NG):
            e = (y[t] - x[i] - d - hh * min(abs((r[t] - mu) / v[i] - k0), 2.5)) / tau
            ob[i] = max(-0.5 * e * e, -700)
        row_exp(ob, one)
        top = 0.0
        for i in range(NG):
            wt[i] = al[i] * ob[i] / (tau * 2.5066282746)
            top = max(top, wt[i])
        for i in range(NG):
            if al[i] < 1e-13 or wt[i] < 1e-11 * top:
                continue
            w = (r[t] - mu) / v[i] - k0
            f = wt[i] / (v[i] * sig) * STEP
            m = x[i] - kap * (x[i] - xbar)
            u0 = (x[0] - m) / sig
            first = max(0, int(math.ceil((-7.5 - u0) / du)))
            for j in range(NG):
                u = u0 + j * du
                E[j] = max(-(u * u - 2 * rho * u * w + w * w) / (2 * q0), -700)
            if kind == 1:
                for D in range(2):
                    cu, cw, A, ra, l1 = sh[D]
                    for j in range(NG):
                        u = u0 + j * du
                        B = u * cu + w * cw - 1 / b
                        E[(D + 1) * NG + j] = min(max(l1 - 0.5 * (Pu * u * u + 2 * Pc * u * w + Pw * w * w) + 0.5 * B * B / A, -700), 700)
            elif kind == 2:
                for D in range(2):
                    Q = w + g * mj if D == 0 else w - g * mj
                    for j in range(NG):
                        U = u0 + j * du - mj
                        E[(D + 1) * NG + j] = max(ln[D] - 0.5 * (W * U * U - 2 * co[D] * U * Q + V * Q * Q) / de[D], -700)
            row_exp(E, size)
            for j in range(first, NG):
                new[j] += f * n0 * E[j]
            if kind == 1:
                for D in range(2):
                    cu, cw, A, ra, l1 = sh[D]
                    for j in range(first, NG):
                        z = (((u0 + j * du) * cu + w * cw - 1 / b) / A - a) * ra
                        if z > -8:
                            new[j] += f * E[(D + 1) * NG + j] * area(z, P, Dv)
            elif kind == 2:
                for j in range(first, NG):
                    new[j] += f * (E[NG + j] + E[2 * NG + j])
        lik = 0.0
        for j in range(NG):
            lik += new[j]
        if not lik > 1e-300:
            return -1e10, hist
        ll += math.log(lik)
        for j in range(NG):
            al[j] = new[j] / lik
        hist[t + 1] = al
        scores[t] = math.log(lik)
    return ll, hist


def run_filter(r, y, th, kind, scores=None):
    return _filter(r, y, th, start_curve(th), np.empty(len(r)) if scores is None else scores, kind, _P, _D)


def test():
    import time
    import many_stocks as ms
    import parts_test as pt
    for name in ("INTC", "NVDA", "KO"):
        _, _, r, y = ms.read(name)
        z = np.load(f"{pt.OUT}/{name}.npz")
        for ver, kind in (("full", 1), ("bellsize", 2), ("noshock", 0)):
            th = z["th_" + ver]
            run_filter(r[:9], y[:9], th, kind), pt.run_filter(r[:9], y[:9], th, kind)
            t0 = time.time()
            A, ha = pt.run_filter(r, y, th, kind)
            t1 = time.time()
            B, hb = run_filter(r, y, th, kind)
            print(f"{name} {ver:9s} old {A:.7f} new {B:.7f} | biggest gap in any daily curve {np.abs(ha - hb).max():.1e} | {1000*(t1-t0):.0f} ms -> {1000*(time.time()-t1):.0f} ms")


if __name__ == "__main__":
    test()
