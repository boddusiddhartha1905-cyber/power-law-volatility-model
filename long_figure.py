"""Graphs of the 20-year test: how often big days happened against what each model expected, and the lead on each company."""
import math
import os
import sys
import numpy as np
import long_test as L
import many_stocks as ms
from many_figure import BLUE, ORANGE, INK, INK2, FULL, plt
GREY = "#8a8a8a"


def big_days(Z, out):
    q = 100 * L.MOVES
    real = np.array([sum((abs(z["r"][int(z["T"]):]) > m).sum() for z in Z.values()) for m in L.MOVES])
    n = sum(len(z["r"]) - int(z["T"]) for z in Z.values())
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for key, name, col, ls in (("full", "This model", BLUE, "-"), ("garch", "GARCH-t", ORANGE, "--"), ("bell", "Bell curve", GREY, ":")):
        ax.plot(q, sum(z["over_" + key] for z in Z.values()), color=col, ls=ls, lw=2.2, label=name + " expected")
    ok = real > 0
    ax.plot(q[ok], real[ok], "o", color=INK, ms=7.5, mec="white", mew=1.2, label="Really happened", zorder=5)
    ax.set(xscale="log", yscale="log", ylim=(.3, n), xlabel="size of the daily move, up or down (both scales are logarithmic)", ylabel="number of days with a bigger move")
    ax.set_xticks([1, 2, 3, 5, 10, 20, 30], ["1%", "2%", "3%", "5%", "10%", "20%", "30%"])
    ax.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.set_title(f"Big days, {len(Z)} companies, 2023 to 2026 ({n:,} company-days)")
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")


def leads(Z, out):
    dates = [z["dates"][int(z["T"]):] for z in Z.values()][0]
    lead = {r: {k: z["score_full"] - z["score_" + r] for k, z in Z.items()} for r in ("garch", "range")}
    order = sorted(Z, key=lambda k: lead["garch"][k].mean())
    fig, ax = plt.subplots(1, 2, figsize=(11, .33 * len(Z) + 1.9), sharey=True, sharex=True, gridspec_kw=dict(wspace=.06))
    for a, r, title in zip(ax, lead, ("Lead over GARCH-t", "Lead over GARCH that also sees the daily range")):
        a.axvline(0, color=INK2, lw=1)
        rows = [(L.by_month(lead[r][k][None], dates), i + 1.6) for i, k in enumerate(order)] + [(L.by_month(np.array(list(lead[r].values())), dates), 0)]
        for (v, e), y in rows:
            col = BLUE if v > 0 else ORANGE
            a.plot([v - 2 * e, v + 2 * e], [y, y], color=col, lw=2 if y else 3.2, alpha=.45, solid_capstyle="round")
            a.plot(v, y, "o" if y else "D", color=col, ms=7 if y else 8.5, mec="white", mew=1)
        a.set_title(title)
        a.set_xlabel("← behind      average daily score      ahead →")
        a.grid(axis="y", visible=False)
    ax[0].set_yticks([y for _, y in rows], [FULL[k] for k in order] + [f"All {len(Z)} together"])
    ax[0].get_yticklabels()[-1].set_fontweight("bold")
    fig.text(.125, .005, "Dot: average lead over the 4 test years. Line: about 95% range for that average. Blue: ahead. Orange: behind.", color=INK2, fontsize=9.5)
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    Z = {k: np.load(os.path.join(L.OUT, k + ".npz")) for k in ms.STOCKS}
    big_days(Z, os.path.join(ms.HERE, "results", "long_big_days.png"))
    leads(Z, os.path.join(ms.HERE, "results", "long_leads.png"))
