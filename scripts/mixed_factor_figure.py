"""ML-PWS and DoE mutual-information estimates against the network covariance rank.

Mixed-factor benchmark: 5-D stimulus, 5 latent factors (true covariance rank 5), output
dimension d = 20 and 50.  Dashed line: true MI (PWS with the exact likelihood, minus its
fitted particle bias).  Open markers: estimates below zero.  ML-PWS has not converged
in the particle number M at ranks 0-2.

The input is the committed result file experiments/mixed_factor/estimates_vs_rank.json;
nothing is recomputed.  The figure is styled with rhdt-mpl, which is not a dependency of
this repository, so run it through uv (writes the PDF; the PNG is rasterised from it):

    uv run --with "rhdt-mpl[math] @ git+https://github.com/manuel-rhdt/rhdt-mpl@078bc17103f4adf5edb552ee585100aff0d316c4" python scripts/mixed_factor_figure.py
    pdftocairo -png -r 300 -singlefile reports/figures/mixed_factor_estimates_vs_rank.pdf reports/figures/mixed_factor_estimates_vs_rank
"""

import argparse
import json
from pathlib import Path

import rhdt_mpl  # before pyplot
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ML, DOE = "rhdt:sapphire", "rhdt:tourmaline"
RANKS = [0, 1, 2, 4, 5, 8]
TRUE_RANK = 5


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("experiments/mixed_factor/estimates_vs_rank.json"))
    parser.add_argument("--out", type=Path, default=Path("reports/figures/mixed_factor_estimates_vs_rank.pdf"))
    args = parser.parse_args()

    results = json.loads(args.data.read_text())["results"]
    by = {(r["d"], r["rank"]): r for r in results}

    fig, axes = plt.subplots(1, 2, figsize=rhdt_mpl.figsize(2, height=2.9), sharey=True)
    for ax, d in zip(axes, (20, 50)):
        rows = [by[d, r] for r in RANKS]
        ml = [r["ml_pws"] for r in rows]
        ax.axhline(rows[0]["true_mi"], color="k", lw=0.8, ls=(0, (4, 3)))
        ax.axvline(TRUE_RANK, color="0.6", lw=0.8, ls=(0, (1, 2)), zorder=0.9)
        ax.axhline(0, color="k", lw=0.5, zorder=0.9)
        ax.plot(RANKS, [r["doe"] for r in rows], "s-", color=DOE, ms=4)
        ax.plot(RANKS, ml, "-", color=ML)
        for rank, v in zip(RANKS, ml):  # open marker: estimate below zero
            ax.plot(rank, v, "o", color=ML, mfc="white" if v < 0 else ML, mec=ML, mew=1, ms=4.5)
        ax.set_title(rf"$d = {d}$", fontsize=8.8)
        ax.set_xticks(RANKS)
        ax.set_xlabel("network covariance rank")
    axes[0].set_ylabel("mutual information (nats)")
    rhdt_mpl.panel_labels(axes, size=9)

    fig.legend(handles=[
        Line2D([], [], color="k", lw=0.8, ls=(0, (4, 3)), label="true MI"),
        Line2D([], [], color="0.6", lw=0.8, ls=(0, (1, 2)), label=f"true rank ({TRUE_RANK})"),
        Line2D([], [], color=DOE, marker="s", ms=4, label="DoE"),
        Line2D([], [], color=ML, marker="o", ms=4.5, label="ML-PWS"),
    ], loc="outside lower center", ncols=4, fontsize=7, handlelength=1.6, columnspacing=1.0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
