"""ML-PWS and DoE estimates of the MI against the network covariance rank.

DoE values: doe_mi_all_ranks.json (final entry of mi["DoE"] in the cluster result
files experiments/mixed_factor/clip5/*.json).  ML-PWS (M = 8192) and the true MI
(PWS with the exact likelihood minus its fitted bias) come from summary.json.
Open markers: estimates below zero.  ML-PWS is not converged in M at ranks 0-2.

Run from this directory (writes the PDF; the PNG is rasterised from it):

    uv run --with "rhdt-mpl[math] @ git+https://github.com/manuel-rhdt/rhdt-mpl@078bc17103f4adf5edb552ee585100aff0d316c4" python plot_rank.py
    pdftocairo -png -r 300 -singlefile estimates_vs_rank.pdf estimates_vs_rank
"""

import json
from pathlib import Path

import rhdt_mpl  # before pyplot
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

here = Path(__file__).parent
summary = {(r["d"], r["rank"], r["estimator"]): r for r in json.loads((here / "summary.json").read_text())}
doe = json.loads((here / "doe_mi_all_ranks.json").read_text())

RANKS = [0, 1, 2, 4, 5, 8]
ML, DOE = "rhdt:sapphire", "rhdt:tourmaline"

fig, axes = plt.subplots(1, 2, figsize=rhdt_mpl.figsize(2, height=2.9), sharey=True)
for ax, d in zip(axes, (20, 50)):
    ml = [summary[d, r, "ML-PWS"]["mi_M8192"] for r in RANKS]
    ax.axhline(summary[d, 5, "PWS"]["corrected"], color="k", lw=0.8, ls=(0, (4, 3)))
    ax.axvline(5, color="0.6", lw=0.8, ls=(0, (1, 2)), zorder=0.9)
    ax.axhline(0, color="k", lw=0.5, zorder=0.9)
    ax.plot(RANKS, [doe[f"d{d}_rank{r}"] for r in RANKS], "s-", color=DOE, ms=4)
    ax.plot(RANKS, ml, "-", color=ML)
    for r, v in zip(RANKS, ml):  # open marker: estimate below zero
        ax.plot(r, v, "o", color=ML, mfc="white" if v < 0 else ML, mec=ML, mew=1, ms=4.5)
    ax.set_title(rf"$d = {d}$", fontsize=8.8)
    ax.set_xticks(RANKS)
    ax.set_xlabel("network covariance rank")
axes[0].set_ylabel("mutual information (nats)")
rhdt_mpl.panel_labels(axes, size=9)

fig.legend(handles=[
    Line2D([], [], color="k", lw=0.8, ls=(0, (4, 3)), label="true MI"),
    Line2D([], [], color="0.6", lw=0.8, ls=(0, (1, 2)), label="true rank (5)"),
    Line2D([], [], color=DOE, marker="s", ms=4, label="DoE"),
    Line2D([], [], color=ML, marker="o", ms=4.5, label="ML-PWS"),
], loc="outside lower center", ncols=4, fontsize=7, handlelength=1.6, columnspacing=1.0)
fig.savefig(here / "estimates_vs_rank.pdf")
