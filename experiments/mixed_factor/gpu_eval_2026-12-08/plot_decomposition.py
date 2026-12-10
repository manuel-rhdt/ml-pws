"""Waterfall from the true MI to the ML-PWS estimate at M=8192.

    ML-PWS = I - KL_conditional + KL_marginal + particle bias

I is the PWS value (exact likelihood) minus its fitted particle bias.
KL_conditional is the excess conditional entropy of the trained network.
KL_marginal is the excess marginal entropy, i.e. what closes the identity once
both particle biases are removed.  NN ranks 0-2 are left out: not converged in M.

Run from this directory:  uv run --with matplotlib python plot_decomposition.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

here = Path(__file__).parent
summary = {(r["d"], r["rank"], r["estimator"]): r for r in json.loads((here / "summary.json").read_text())}
entropy = json.loads((here / "conditional_entropies.json").read_text())

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
TRUE, COND, MARG, EST = "#8a8a8a", "#f47230", "#00b894", "#257de0"

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
fig, axes = plt.subplots(2, 3, figsize=(10, 6.4), sharex=True, sharey=True)

for row, d in enumerate((20, 50)):
    for col, rank in enumerate((4, 5, 8)):
        ax = axes[row, col]
        pws, ml = summary[d, rank, "PWS"], summary[d, rank, "ML-PWS"]
        h = entropy[f"d{d}_rank{rank}"]
        true = pws["corrected"]
        kl_cond = h["H_cond_model"] - h["H_cond_exact"]
        bias = ml["bias_8192"]
        estimate = ml["mi_M8192"]
        kl_marg = estimate - bias - true + kl_cond
        assert 0 <= kl_marg <= kl_cond, (d, rank, kl_marg)

        after_cond = true - kl_cond
        after_marg = after_cond + kl_marg
        bars = [(0, true, TRUE), (after_cond, true, COND), (after_cond, after_marg, MARG),
                (after_marg, estimate, INK), (0, estimate, EST)]
        for i, (low, high, color) in enumerate(bars):
            ax.bar(i, high - low, bottom=low, width=0.68, color=color, linewidth=0, zorder=3)
        for i, level in enumerate((true, after_cond, after_marg, estimate)):
            ax.plot([i + 0.34, i + 0.66], [level, level], color=MUTED, lw=0.8, zorder=4)
        ax.axhline(true, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=2)
        # the bias is too small to see as a bar at this scale: always draw a mark
        ax.plot([2.66, 3.34], [estimate, estimate], color=INK, lw=2.2, zorder=6, solid_capstyle="butt")

        labels = [f"{true:.2f}", f"−{kl_cond:.2f}", f"+{kl_marg:.2f}", f"+{bias:.2f}", f"{estimate:.2f}"]
        for i, text in enumerate(labels):  # one common row, clear of bars and line
            ax.annotate(text, (i, true), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, zorder=5)

        ax.set_title(f"d = {d}, NN rank {rank}\ngap at M→∞: {true - (estimate - bias):.2f} nats",
                     fontsize=9, color=INK)
        ax.set_ylim(0, 37)
        ax.set_xticks(range(5), ["true\nMI", "cond.\nKL", "marg.\nKL", "particle\nbias", "ML-PWS\nM=8192"],
                      fontsize=7.5)
        ax.tick_params(length=0)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
    axes[row, 0].set_ylabel("mutual information (nats)")

fig.legend(handles=[Patch(color=TRUE, label="true MI"),
                    Patch(color=COND, label="conditional entropy error, KL(p(x|s) ‖ q(x|s))"),
                    Patch(color=MARG, label="marginal entropy error, KL(p(x) ‖ q(x))"),
                    Patch(color=INK, label="particle bias at M=8192"),
                    Patch(color=EST, label="ML-PWS estimate")],
           loc="lower center", ncol=3, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.075, 1, 1), h_pad=1.8)
for suffix in ("png", "pdf"):
    fig.savefig(here / f"gap_decomposition.{suffix}", dpi=220)
