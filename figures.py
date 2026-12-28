"""Graphs of the real test."""
import datetime as dt, math, os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as md
BLUE, ORANGE = ('#257de0', '#f47230')
INK, INK2 = ('#191919', '#666666')
plt.rcParams.update({'font.family': 'Helvetica Neue', 'font.size': 10, 'axes.edgecolor': '#bdbdbd', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e4e4e4', 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'xtick.color': INK2, 'ytick.color': INK2, 'xtick.major.size': 0, 'ytick.major.size': 0, 'axes.labelcolor': INK2, 'text.color': INK, 'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'legend.frameon': False})
N = {'GOOGL': 'Google (GOOGL)', 'NVDA': 'Nvidia (NVDA)'}
f, ax = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw=dict(wspace=0.2))
g, bx = plt.subplots(2, 1, figsize=(11, 6.2), gridspec_kw=dict(hspace=0.42))
for a, b, k in zip(ax, bx, N):
    Z = np.load(f'results/{k}.npz')
    T = int(Z['T'])
    d = [dt.date.fromisoformat(s) for s in Z['dates'][T:]]
    p0 = Z['close'][T - 1]
    F = p0 * np.exp(Z['fan_ours'])
    r = Z['r'][T:]
    a.fill_between(d, F[0], F[4], color=BLUE, alpha=0.14, lw=0, label='90% of possible futures')
    a.fill_between(d, F[1], F[3], color=BLUE, alpha=0.28, lw=0, label='50% of possible futures')
    a.plot(d, F[2], color=BLUE, lw=1.6, label='middle future')
    a.plot(d, p0 * np.exp(Z['la_c_real']), color=ORANGE, lw=2, label='least-action path to the real ending')
    a.plot(d, Z['close'][T:], color=INK, lw=1.4, label='what really happened')
    a.set(title=N[k], ylabel='Price, $')
    a.set_ylim(0)
    B = 100 * np.load(f'results/{k}_band.npz')['band']
    pc = 100 * (np.exp(r) - 1)
    b.fill_between(d, B[0], B[1], color=BLUE, alpha=0.22, lw=0, label="model's 90% range, set the evening before")
    out = (100 * r < B[0]) | (100 * r > B[1])
    q = np.array(d)
    b.vlines(q, 0, pc, color='#9a9a9a', lw=1)
    b.plot(q[~out], pc[~out], 'o', color=INK2, ms=2.6, label='real daily move')
    b.plot(q[out], pc[out], 'o', color=ORANGE, ms=5, mec='white', mew=0.6, label='move outside the range')
    b.set(title=N[k], ylabel='Daily move, %')
    i = int(np.argmax(abs(pc)))
    b.annotate(f'{d[i].day} {d[i]:%b}: {pc[i]:+.1f}%', (q[i], pc[i]), xytext=(-8, -3), textcoords='offset points', ha='right', fontsize=9.5)
    for z in (a, b):
        z.xaxis.set_major_locator(md.MonthLocator(interval=2))
        z.xaxis.set_major_formatter(md.DateFormatter('%b %y'))
        z.set_xlim(d[0], d[-1])
f.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.07), fontsize=9.5)
g.legend(*bx[0].get_legend_handles_labels(), loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.985), fontsize=9.5)
f.savefig('results/real_futures.png', dpi=170, bbox_inches='tight', facecolor='white')
g.savefig('results/real_daily_moves.png', dpi=170, bbox_inches='tight', facecolor='white')
