"""Graph of the 20-company test: how far ahead (right) or behind (left) this model is on each company."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import many_stocks as m
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
FULL = dict(GOOGL="Google", NVDA="Nvidia", AAPL="Apple", MSFT="Microsoft", AMZN="Amazon", META="Meta", TSLA="Tesla", INTC="Intel", JPM="JPMorgan", GS="Goldman Sachs",
            JNJ="Johnson & Johnson", PFE="Pfizer", XOM="Exxon", CVX="Chevron", NEE="NextEra", WMT="Walmart", KO="Coca-Cola", BA="Boeing", CAT="Caterpillar", DIS="Disney")
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": "#e4e4e4", "grid.linewidth": .6, "xtick.color": INK2, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0, "axes.labelcolor": INK2, "text.color": INK,
                     "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def draw(names, out):
    Z = {k: np.load(os.path.join(m.OUT, k + ".npz")) for k in names}
    lead = {r: {k: z["score_ours"] - z["score_" + r] for k, z in Z.items()} for r in ("garch", "range")}
    order = sorted(names, key=lambda k: lead["garch"][k].mean())
    fig, ax = plt.subplots(1, 2, figsize=(11, .33 * len(names) + 1.9), sharey=True, sharex=True, gridspec_kw=dict(wspace=.06))
    for a, r, title in zip(ax, ("garch", "range"), ("Lead over GARCH-t", "Lead over GARCH that also sees the daily range")):
        a.axvline(0, color=INK2, lw=1)
        rows = [(m.blocks(lead[r][k]), i + 1.6) for i, k in enumerate(order)] + [(m.blocks(np.mean(list(lead[r].values()), axis=0)), 0)]
        for (v, e), y in rows:
            col = BLUE if v > 0 else ORANGE
            a.plot([v - 2.2 * e, v + 2.2 * e], [y, y], color=col, lw=2 if y else 3.2, alpha=.45, solid_capstyle="round")
            a.plot(v, y, "o" if y else "D", color=col, ms=7 if y else 8.5, mec="white", mew=1)
        a.set_title(title)
        a.set_xlabel("← behind      average daily score      ahead →")
        a.grid(axis="y", visible=False)
    ax[0].set_yticks([y for _, y in rows], [FULL[k] for k in order] + [f"All {len(names)} together"])
    ax[0].get_yticklabels()[-1].set_fontweight("bold")
    fig.text(.125, .005, "Dot: average lead over the test year. Line: 95% range for that average. Blue: ahead. Orange: behind.", color=INK2, fontsize=9.5)
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    draw(m.STOCKS, os.path.join(m.HERE, "results", "twenty_companies.png"))
