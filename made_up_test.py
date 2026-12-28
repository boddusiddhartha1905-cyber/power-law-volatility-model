"""GARCH rematch with up/down shocks. Made-up stocks only: train on 4 years, forecast the 5th.
Three worlds, 12 stocks each, all settings fixed before looking at any result:
  ours    : follows our model (power-law shocks, 45% of them up)
  garch   : follows GARCH-t, the rival's home ground
  neutral : follows neither: slow + fast volatility, and result-day price jumps every 63 days, up or down,
            with no volatility jump and no power-law shock
Rivals: GARCH-t, Range-GARCH (also sees the day's range, like our model), our older model without shock direction, plain bell curve.
"""
import json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import norm, t as tdist
import model_no_direction as v2, model as v3, garch as cp
DAYS, TRAIN, N = (1260, 1008, 12)
te = slice(TRAIN, DAYS)
OURS = dict(mu=0.0004, xb=math.log(0.022), kap=0.03, sig=0.05, lam=0.04, a=2.0, rho=-0.65, g=0.4, s=1.0, pup=0.45)
CS = (3.2, 9.0)
MODELS = ('v3', 'v2', 'range', 'garch', 'bell')


def day(r, z=None):
    W = np.cumsum(r.standard_normal(390)) * math.sqrt(0.7 / 390)
    return (math.sqrt(0.3) * r.standard_normal() + W[-1], max(W.max(), 0) - min(W.min(), 0))


def ours(seed):
    r = np.random.default_rng(1000 + seed)
    q = OURS
    c = CS[seed % 2]
    b = 1 / (q['sig'] * c)
    k0 = q['lam'] * q['g'] * (q['a'] + b) * (1 - 2 * q['pup'])
    x = q['xb']
    R, Y, F = ([], [], [])
    for _ in range(DAYS + 200):
        z2, rg = day(r)
        u = q['rho'] * z2 + math.sqrt(1 - q['rho'] ** 2) * r.standard_normal()
        w = z2
        sh = r.random() < q['lam']
        if sh:
            J = q['a'] + b * r.exponential()
            u += J
            w += (1 if r.random() < q['pup'] else -1) * q['g'] * J + q['s'] * r.standard_normal()
        v = math.exp(x)
        R.append(q['mu'] + v * (k0 + w))
        Y.append(math.log(v * rg))
        x += -q['kap'] * (x - q['xb']) + q['sig'] * u
    return (np.array(R)[200:], np.array(Y)[200:])


def neutral(seed):
    r = np.random.default_rng(3000 + seed)
    slow = fast = 0.0
    R, Y = ([], [])
    for t in range(DAYS + 200):
        v = 0.018 * math.exp(slow + fast)
        z, rg = day(r)
        m = math.sqrt(4 / r.chisquare(6))
        w = z * m
        if t % 63 == 40:
            w += (1 if r.random() < 0.55 else -1) * abs(r.normal(0, 4))
        R.append(0.0004 + v * w)
        Y.append(math.log(v * m * rg))
        slow = 0.99 * slow + 0.04 * r.standard_normal()
        fast = 0.85 * fast + 0.12 * (-0.5 * z + math.sqrt(0.75) * r.standard_normal())
    return (np.array(R)[200:], np.array(Y)[200:])


def job(a):
    world, seed = a
    r, y = {'ours': ours, 'neutral': neutral, 'garch': lambda s: cp.garch_stock(100 + s)[1:]}[world](seed)
    mu = r[:TRAIN].mean()
    e = r - mu
    sd = e[:TRAIN].std()
    L, P, tails, par = ({}, {}, {}, {})
    levels = [k * sd for k in (3, 4, 5)]
    for nm, m in (('v3', v3), ('v2', v2)):
        th, _ = m.fit(r[:TRAIN], y[:TRAIN])
        _, hist, _ = m.run_filter(r, y, th)
        ls, pit = m.daily_forecast(r, th, hist)
        L[nm], P[nm], par[nm] = (ls[te], pit[te], th.tolist())
        at = lambda q: m.daily_forecast(np.full(DAYS, mu + q), th, hist)[1][te]
        tails[nm] = [[at(-q), 1 - at(q)] for q in levels]
    rg = np.exp(2 * y)
    rg *= (e[:TRAIN] ** 2).mean() / rg[:TRAIN].mean()
    for nm, q in (('garch', e * e), ('range', rg)):
        p, s2 = cp.fit_rival(e[:TRAIN], q[:TRAIN])
        l, H = cp.filt(e, q, *p, s2)
        f = math.sqrt(p[3] / (p[3] - 2))
        h = np.sqrt(H[:-1][te])
        L[nm], par[nm] = (l[te], p)
        P[nm] = tdist.cdf(e[te] / h * f, p[3])
        tails[nm] = [[tdist.cdf(-q / h * f, p[3])] * 2 for q in levels]
    L['bell'], P['bell'] = (norm.logpdf(e[te], 0, sd), norm.cdf(e[te] / sd))
    tails['bell'] = [[np.full(DAYS - TRAIN, norm.cdf(-q / sd))] * 2 for q in levels]
    hit = [[e[te] < -q, e[te] > q] for q in levels]
    return dict(world=world, seed=seed, L=L, P=P, tails=tails, hit=hit, par=par)
if __name__ == '__main__':
    t0 = time.time()
    with ProcessPoolExecutor(9) as ex:
        out = list(ex.map(job, [(w, s) for s in range(N) for w in ('ours', 'garch', 'neutral')]))
    np.save(os.path.join(HERE, 'results', 'made_up_test.npy'), np.array(out, dtype=object), allow_pickle=True)
    ev = lambda p, h: np.where(h, np.log(np.maximum(p, 1e-12)), np.log1p(-p)).sum()
    for w in ('ours', 'garch', 'neutral'):
        o = [q for q in out if q['world'] == w]
        print(f'\n=== world {w}')
        base = np.array([q['L']['v3'] for q in o])
        real = [sum((q['hit'][k][j].sum() for q in o)) for k in range(3) for j in range(2)]
        print('big days that really happened, down/up at 3x,4x,5x:', real, 'in', len(o), 'test years')
        for k in MODELS:
            s = np.array([q['L'][k] for q in o])
            d = (base - s).mean(1)
            p = np.concatenate([q['P'][k] for q in o])
            exp = [sum((q['tails'][k][i][j].sum() for q in o)) for i in range(3) for j in range(2)]
            big = sum((ev(q['tails'][k][0][j], q['hit'][0][j]) for q in o for j in range(2)))
            print(f'{k:6s} score {s.mean():.4f} | v3 minus this {d.mean():+.4f} +- {d.std(ddof=1) / math.sqrt(len(d)):.4f}, v3 wins {(d > 0).sum()}/{len(d)} | 90% band {np.mean((p > 0.05) & (p < 0.95)):.1%} | expected big days {np.round(exp, 1)} | big-day (3x) score {big:.1f}')
        q3 = np.array([q['par']['v3'] for q in o])
        print('v3 fitted: chance shock is up', np.round(q3[:, 13], 2), '\n  shocks a day', np.round(q3[:, 4], 3), '\n  c', np.round(q3[:, 6], 1), '\n  g', np.round(q3[:, 8], 2), '| GARCH tail nu', np.round([q['par']['garch'][3] for q in o], 1))
    print(f'{time.time() - t0:.0f} s')
