"""The real test: Google (GOOGL) and Nvidia (NVDA), daily prices from Nasdaq.com. Rules fixed before seeing the data:
  - train on everything up to the last 252 trading days, forecast those 252 days; parameters are never refitted
  - one-day forecasts use only earlier days; the whole-year forecast uses only the training years
  - same rivals as made_up_test.py: GARCH-t, Range-GARCH (also sees the day's range), plain bell curve
  - a "big day" is a move over 3, 4, 5 times the typical day of the training years
Run: real_test.py GOOGL file.csv   -> results/GOOGL.npz and results/GOOGL.json
"""
import csv, datetime as dt, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, t as tdist
import model as sm, garch as cp
TEST, NP = (252, 20000)


def load(path):
    rows = list(csv.DictReader(open(path, encoding='utf-8-sig')))
    f = lambda s: float(s.replace('$', '').replace(',', ''))
    q = sorted(((dt.datetime.strptime(o['Date'], '%m/%d/%Y').date(), *[f(o[k]) for k in ('Close/Last', 'Open', 'High', 'Low')]) for o in rows))
    D = [o[0] for o in q]
    P = np.array([o[1:] for o in q])
    assert len(set(D)) == len(D), 'repeated dates'
    return (D, P)


def check(D, P):
    c, o, h, l = P.T
    r = np.diff(np.log(c))
    gaps = np.diff([d.toordinal() for d in D])
    big = np.argsort(-abs(r))[:6]
    print(f'{len(D)} days, {D[0]} to {D[-1]} | longest gap {gaps.max()} days | bad rows: high<low {(h < l).sum()}, close outside range {((c > h * 1.0001) | (c < l * 0.9999)).sum()}, no range {(h <= l).sum()}, non-positive {(P <= 0).sum()}')
    print('biggest moves:', ', '.join((f'{D[i + 1]} {100 * (math.exp(r[i]) - 1):+.1f}%' for i in big)))


def fit(r, y, pool):
    pr = sm.prior(math.log(np.std(r)) - 0.1)
    obj = lambda p: -sm.run_filter(r, y, sm.unpack(p))[0] + 0.5 * (((p - pr[:, 0]) / pr[:, 1]) ** 2).sum()

    def both(p):
        v = list(pool.map(obj, [p] + [p + 0.0001 * e for e in np.eye(len(p))]))
        return (v[0], (np.array(v[1:]) - v[0]) / 0.0001)
    return minimize(both, pr[:, 0], jac=True, method='L-BFGS-B', bounds=sm.BOUNDS, options=dict(maxiter=150, ftol=1e-07))


def main(name, path):
    t0 = time.time()
    D, P = load(path)
    check(D, P)
    r = np.diff(np.log(P[:, 0]))
    D = D[1:]
    y = np.log(np.maximum(np.log(P[1:, 2] / P[1:, 3]), 0.0001))
    n = len(r)
    T = n - TEST
    te = slice(T, n)
    with ThreadPoolExecutor(5) as pool:
        o = fit(r[:T], y[:T], pool)
    th = sm.unpack(o.x)
    print(f'{name}: train {D[0]} to {D[T - 1]} ({T} days), test {D[T]} to {D[-1]} ({TEST} days); fit {o.nit} steps, {time.time() - t0:.0f} s')
    print(dict(zip(sm.NAMES, np.round(th, 4))))
    _, hist, _ = sm.run_filter(r, y, th)
    L, B, big, yr, save = ({}, {}, {}, {}, {})
    ls, pit = sm.daily_forecast(r, th, hist)
    mu = r[:T].mean()
    e = r - mu
    sd = e[:T].std()
    lev = [k * sd for k in (3, 4, 5)]
    at = lambda q: sm.daily_forecast(np.full(n, mu + q), th, hist)[1][te].sum()
    L['ours'], B['ours'] = (ls[te], pit[te])
    big['ours'] = [[at(-q), TEST - at(q)] for q in lev]
    X, R = sm.futures(th, hist[T], TEST, NP, 1)
    F = {'ours': np.diff(R, axis=1, prepend=0), 'bell': np.random.default_rng(2).normal(mu, sd, (NP, TEST))}
    L['bell'], B['bell'] = (norm.logpdf(e[te], 0, sd), norm.cdf(e[te] / sd))
    big['bell'] = [[TEST * norm.cdf(-q / sd)] * 2 for q in lev]
    rg = np.exp(2 * y)
    rg *= (e[:T] ** 2).mean() / rg[:T].mean()
    par = {}
    for nm, q in (('garch', e * e), ('range', rg)):
        p, s2 = cp.fit_rival(e[:T], q[:T])
        l, H = cp.filt(e, q, *p, s2)
        f = math.sqrt(p[3] / (p[3] - 2))
        h = np.sqrt(H[:-1][te])
        L[nm], B[nm], par[nm] = (l[te], tdist.cdf(e[te] / h * f, p[3]), p)
        big[nm] = [[float(tdist.cdf(-q / h * f, p[3]).sum())] * 2 for q in lev]
        z = e[:T] / np.sqrt(H[:T])
        F[nm] = cp.rival_paths(mu, p, H[T], None if nm == 'garch' else z, q[:T] / H[:T], 3)
        save['vol_' + nm] = np.sqrt(H[:-1])
    end, rv = (r[te].sum(), math.sqrt((e[te] ** 2).mean()))
    for k, d in F.items():
        E = d.sum(1)
        V = np.sqrt(((d - mu) ** 2).mean(1))
        yr[k] = dict(end_pos=float((E < end).mean()), vol_pos=float((V < rv).mean()), end_crps=float(cp.crps(E, end)), vol_crps=float(cp.crps(V, rv)), end90=[float(q) for q in np.percentile(E, [5, 50, 95])], vol90=[float(q) for q in np.percentile(V, [5, 50, 95])])
        save['fan_' + k] = np.percentile(np.cumsum(d, 1), [5, 25, 50, 75, 95], axis=0)
    g = th[1] + sm.LO + sm.STEP * np.arange(sm.NG)
    x0 = float(hist[T] @ g)
    q5, q95 = np.percentile(R[:, -1], [5, 95])
    la = {}
    with ThreadPoolExecutor(3) as pool:
        for nm, tgt, a in zip(('real', 'bad', 'good'), (end, q5, q95), pool.map(lambda q: sm.least_action(th, x0, TEST, q), (end, q5, q95))):
            la[nm] = dict(target=float(tgt), S=float(a['S']), miss=float(a['miss']), kick=float(a['biggest']), day=a['day'], price_kick=float(a['price_kick']))
            save['la_c_' + nm], save['la_v_' + nm] = (a['cum'], a['vol'])
    hit = [[int((e[te] < -q).sum()), int((e[te] > q).sum())] for q in lev]
    base = L['ours']

    def gap(d):
        bl = d[:len(d) // 21 * 21].reshape(-1, 21).mean(1)
        return (float(d.mean()), float(bl.std(ddof=1) / math.sqrt(len(bl))))
    for k in ('ours', 'range', 'garch', 'bell'):
        p = B[k]
        m, s = gap(base - L[k])
        print(f"{k:6s} score {L[k].mean():.4f} | ours minus this {m:+.4f} +- {s:.4f} | inside 50% band {np.mean((p > 0.25) & (p < 0.75)):.0%}, 90% band {np.mean((p > 0.05) & (p < 0.95)):.0%} | expected big days (down, up at 3x,4x,5x) {np.round(big[k], 1).tolist()} | year-end return 5/50/95% {np.round(100 * (np.exp(yr[k]['end90']) - 1)).tolist()} real lands at {yr[k]['end_pos']:.2f} | year vol {np.round(100 * np.array(yr[k]['vol90']), 2).tolist()} real at {yr[k]['vol_pos']:.2f}")
    print('big days that really happened:', hit, f'| real year return {100 * (math.exp(end) - 1):+.1f}%, real daily volatility {100 * rv:.2f}%')
    print('least action:', json.dumps(la))
    print('GARCH', np.round(par['garch'], 6), 'Range', np.round(par['range'], 6))
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    est = hist[:-1] @ g
    np.savez(f'{HERE}/results/{name}.npz', dates=np.array([str(d) for d in D]), close=P[1:, 0], r=r, est=est, X_fan=np.percentile(np.exp(X), [5, 25, 50, 75, 95], axis=0), paths=R[:40], T=T, **save, **{'L_' + k: v for k, v in L.items()}, **{'B_' + k: v for k, v in B.items()})
    json.dump(dict(th=dict(zip(sm.NAMES, th.tolist())), par=par, year=yr, la=la, big=big, hit=hit, score={k: float(v.mean()) for k, v in L.items()}, end=end, rv=rv, sd=sd, mu=mu, gap={k: gap(base - v) for k, v in L.items()}), open(f'{HERE}/results/{name}.json', 'w'), indent=1, default=float)
    print(f'{time.time() - t0:.0f} s')
if __name__ == '__main__':
    main(*sys.argv[1:3])
