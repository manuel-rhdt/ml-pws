"""Error decomposition of ML-PWS and DoE against the true MI, styled with rhdt-mpl.

Both estimators use the same conditional network q(x|s), so they share one term:

    ML-PWS = I - KL_conditional + KL(p(x) || q(x)) + particle bias
    DoE    = I - KL_conditional + KL(p(x) || r(x))

In the figure the KL terms are written as cross-entropy minus entropy, e.g.
H_Q(X) - H(X) with H_Q(X) = -E_p ln q(x); "marginalization bias" is the bias
from the finite particle number.

q(x) is the marginal implied by q(x|s) (particle filter); r(x) (Q' in the figure) is the separate
marginal network of DoE.  I is PWS with the exact likelihood minus its fitted
particle bias.  Two figures are written: NN ranks 4, 5, 8 for d = 20 and 50, and a
two-panel one for d = 50, ranks 2 and 5.  ML-PWS is not converged in M at ranks
0-2; the rank 2 panel says so.

Run from this directory (writes the PDF; the PNG is rasterised from it):

    uv run --with "rhdt-mpl[math] @ git+https://github.com/manuel-rhdt/rhdt-mpl@078bc17103f4adf5edb552ee585100aff0d316c4" python plot_decomposition_doe.py
    for f in gap_decomposition_doe gap_decomposition_doe_2panel; do pdftocairo -png -r 300 -singlefile $f.pdf $f; done
"""

import json
from pathlib import Path

import rhdt_mpl  # before pyplot
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from rhdt_mpl import oklab

here = Path(__file__).parent
summary = {(r["d"], r["rank"], r["estimator"]): r for r in json.loads((here / "summary.json").read_text())}
entropy = json.loads((here / "conditional_entropies.json").read_text())
doe = json.loads((here / "doe_entropies.json").read_text())

TRUE = "0.6"
COND = "rhdt:amber"
ML = "rhdt:sapphire"
DOE = "rhdt:tourmaline"
ML_STEP = oklab.lighten(ML, 0.25)    # estimator hue; its marginal term is lighter
DOE_STEP = oklab.lighten(DOE, 0.2)

W = 0.4      # width of the paired bars
OFF = 0.21   # their offset from the category centre
SMALL = 6.5

def draw(name, panels, shape, height, ylim):
    fig, axes = plt.subplots(*shape, figsize=rhdt_mpl.figsize(2, height=height),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (d, rank) in zip(axes.flat, panels):
        key = f"d{d}_rank{rank}"
        pws, ml = summary[d, rank, "PWS"], summary[d, rank, "ML-PWS"]
        true = pws["corrected"]
        kl_cond = entropy[key]["H_cond_model"] - entropy[key]["H_cond_exact"]
        floor = true - kl_cond
        ml_est, bias = ml["mi_M8192"], ml["bias_8192"]
        ml_marg = ml_est - bias - floor
        doe_est = doe[key]["mi"]
        doe_marg = doe_est - floor
        assert 0 <= ml_marg <= kl_cond < doe_marg, (key, ml_marg, kl_cond, doe_marg)

        def bar(x, low, high, color, width=0.68):
            ax.bar(x, high - low, bottom=low, width=width, color=color, linewidth=0)

        def label(x, y, text):
            ax.annotate(text, (x, y), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=SMALL)

        bar(0, 0, true, TRUE)
        bar(1, floor, true, COND)
        bar(2 - OFF, floor, ml_est - bias, ML_STEP, W)
        bar(2 + OFF, floor, doe_est, DOE_STEP, W)
        bar(3 - OFF, 0, ml_est, ML, W)
        bar(3 + OFF, 0, doe_est, DOE, W)
        # particle bias of ML-PWS: too small to see as a bar, drawn as a mark
        ax.plot([2 - OFF - W / 2, 2 - OFF + W / 2], [ml_est, ml_est], color="k", lw=1.2,
                solid_capstyle="butt")
        ax.plot([0.34, 0.66], [true, true], color="k", lw=0.5)
        ax.plot([1.34, 2 + OFF + W / 2], [floor, floor], color="k", lw=0.5, zorder=0.9)
        ax.axhline(true, color="k", lw=0.6, ls=(0, (4, 3)))

        # dashed connectors: the top of each marginal error is that estimator's value
        for off, level in ((-OFF, ml_est), (OFF, doe_est)):
            ax.plot([2 + off + W / 2, 3 + off - W / 2], [level, level], color="k", lw=0.7,
                    ls=(0, (2, 1.4)), zorder=3)

        # arrows inside the error bars: down for the conditional, up for the marginals
        def arrow(x, start, end):
            ax.annotate("", xy=(x, end), xytext=(x, start), zorder=4,
                        arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 1.0,
                                    "mutation_scale": 6, "shrinkA": 0, "shrinkB": 0})

        pad = 0.007 * (ylim[1] - ylim[0])  # nats left free at both ends
        arrow(1, true - pad, floor + pad)
        arrow(2 - OFF, floor + pad, ml_est - bias - pad)
        arrow(2 + OFF, floor + pad, doe_est - pad)

        label(0, true, f"{true:.1f}")
        label(1, true, f"−{kl_cond:.1f}")
        # ML-PWS labels sit above the dashed line, unless the value is far below it
        mark = true if true - ml_est < 8 else ml_est
        label(2 - OFF, mark, f"+{ml_marg:.1f}")
        label(2 + OFF, doe_est, f"+{doe_marg:.1f}")
        label(3 - OFF, mark, f"{ml_est:.1f}")
        label(3 + OFF, doe_est, f"{doe_est:.1f}")

        ax.set_title(rf"$d = {d}$, network rank {rank}", fontsize=8.8)
        ax.set_xlim(-0.55, 3.55)
        ax.set_ylim(*ylim)
        if ylim[0] < 0:
            ax.axhline(0, color="k", lw=0.5, zorder=0.9)
        if rank <= 2:
            ax.text(0.03, 0.97, "ML-PWS not converged in $M$", transform=ax.transAxes,
                    fontsize=SMALL, va="top")
        ax.set_xticks(range(4), ["true\nMI", "cond.\nerror", "marg.\nerror", "estimate"], fontsize=7)
        ax.tick_params(axis="x", length=0)
        # estimator names inside the plot: below the zero line where there is room
        # (the ML-PWS bar can be too short to hold text), else upright inside the bars
        for x, text, color in ((3 - OFF, "ML-PWS", ML), (3 + OFF, "DoE", DOE)):
            below = ylim[0] < 0
            ax.annotate(text, (x, 0), xytext=(0, -3 if below else 4), textcoords="offset points",
                        ha="center", va="top" if below else "bottom", rotation=0 if below else 90,
                        color=color if below else "white", fontsize=6.5, fontweight="bold")
    for ax in axes[:, 0]:
        ax.set_ylabel("mutual information (nats)")

    rhdt_mpl.panel_labels(axes, size=9)
    fig.legend(handles=[Patch(color=TRUE, label="true MI"),
                        Patch(color=COND, label=r"conditional error $H_Q(X|S) - H(X|S)$ (shared)"),
                        Patch(color=ML_STEP, label="ML-PWS marginal error " + r"$H_Q(X) - H(X)$," + "\n" + r"with $Q(x) = \int Q(x|s)\,P(s)\,ds$"),
                        Patch(color=ML, label="ML-PWS estimate"),
                        Patch(color=DOE_STEP, label="DoE marginal error " + r"$H_{Q^\prime}(X) - H(X)$," + "\n" + r"$Q^\prime$: separately trained marginal model"),
                        Patch(color=DOE, label="DoE estimate"),
                        Patch(color="k", label="ML-PWS marginalization bias")],
               loc="outside lower center", ncols=3, fontsize=7, handlelength=1.2, columnspacing=1.0)
    fig.savefig(here / f"{name}.pdf")
    plt.close(fig)

draw("gap_decomposition_doe", [(d, r) for d in (20, 50) for r in (4, 5, 8)], (2, 3), 4.9, (0, 52))
draw("gap_decomposition_doe_2panel", [(50, 2), (50, 5)], (1, 2), 3.3, (-42, 92))
