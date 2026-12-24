"""SI figure: contrastive estimators with a recurrent critic vs. a feed-forward critic.

    a  MI vs. alpha on the nonlinear model (Example 1)
    b  MI vs. beta on the nonlinear model (Example 1)
    c  MI vs. amount of training data on the latent-factor model (Example 2)

Lines are medians over 10 seeds, bands 95% bootstrap confidence intervals of the median.
Both critics are trained the same way (scripts/recurrent_critic.py: batch size 256, SMILE
checkpoint selected on the Jensen-Shannon loss); only the architecture differs.  Runs whose
training diverged (no finite estimate) count as the lowest value in the median.

Run from the repository root:  python scripts/figure_si_recurrent_critic.py [--out-dir DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, "scripts")
import figure1 as f1

E = Path("experiments")
EST = {"InfoNCE": ("#2a78d6", "^"), "MINE": ("#1baf7a", "v"), "SMILE": ("#7b52ab", "<")}
MLPWS = f1.ESTIMATOR_STYLES["ML-PWS"]["color"]
# benchmark shown in each panel, numbered as in the paper
EXAMPLES = ("Example 1", "Example 1", "Example 2")
rng = np.random.default_rng(0)


def load(path):
    with open(path) as f:
        return json.load(f)


def critic_runs(root, group, name, est):
    """Test MI (nats) of the 10 seeds; a diverged run is -1000, below everything plotted."""
    key = "test_mi_js_selected" if est == "SMILE" else "test_mi"
    v = [load(E / root / group / est / f"seed{k}" / name)["mi"][est][key][0] for k in range(10)]
    return [x if np.isfinite(x) else -1000.0 for x in v]


def recurrent(group, name, est):
    return critic_runs("recurrent_critic", group, name, est)


def feedforward(group, name, est):
    return critic_runs("feedforward_critic_b256", group, name, est)


def mlpws(folder, name):
    return [load(E / folder / f"seed{k}" / name)["mi_test"]["ML-PWS"][-1] for k in range(10)]


def truth(path):
    d = load(path)
    return {**d["mi"], **d.get("mi_test", {})}["PWS"][-1] / np.log(2)


def curve(ax, x, runs, color, marker, dashed=False):
    """Median (bit) with 95% bootstrap CI over seeds; runs[i] are the seed values at x[i]."""
    v = np.array(runs) / np.log(2)
    med = np.median(v, axis=1)
    lo, hi = np.array([np.percentile(np.median(rng.choice(r, (10000, len(r))), axis=1), [2.5, 97.5]) for r in v]).T
    ax.fill_between(x, lo, hi, color=color, alpha=0.12 if dashed else 0.25, linewidth=0)
    ax.plot(x, med, color=color, marker=marker, linewidth=1.2, markersize=3.5,
            linestyle="--" if dashed else "-", markerfacecolor="white" if dashed else color,
            markeredgewidth=0.7 if dashed else 0.0, markeredgecolor=color)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    width, _ = f1.setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(width, 2.9), layout="constrained")

    for ax, param, values, xlabel in (
        (axes[0], "alpha", f1.NONLINEAR_ALPHA, r"$\alpha$ (signal-to-noise ratio)"),
        (axes[1], "beta", f1.NONLINEAR_BETA, r"$\beta$ (nonlinearity)"),
    ):
        names = [f"nonlinear_{param}{float(v):.1f}.json" for v in values]
        ax.plot(values, [truth(E / "nonlinear_model" / n) for n in names], color="black", linewidth=1.5, zorder=5)
        curve(ax, values, [mlpws("seeds/nonlinear_model", n) for n in names], MLPWS, "o")
        for est, (c, m) in EST.items():
            curve(ax, values, [feedforward("nonlinear", n, est) for n in names], c, m, dashed=True)
            curve(ax, values, [recurrent("nonlinear", n, est) for n in names], c, m)
        ax.axhline(np.log2(1000), **f1.CEILING_STYLE)
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, 31)

    ax, sizes = axes[2], f1.LATENT_FACTOR_N
    names = [f"latent_factor_N{n}.json" for n in sizes]
    ref = [E / "latent_factor_rank1" / f"latent_factor_N{min(n, f1.LARGEST_REFERENCE_N)}.json" for n in sizes]
    ax.plot(sizes, [truth(p) for p in ref], color="black", linewidth=1.5, zorder=5)
    curve(ax, sizes, [mlpws("budget/latent_factor_rank1", n) for n in names], MLPWS, "o")
    for est, (c, m) in EST.items():
        curve(ax, sizes, [feedforward("latent", n, est) for n in names], c, m, dashed=True)
        curve(ax, sizes, [recurrent("latent", n, est) for n in names], c, m)
    ax.plot(sizes, np.log2(sizes), **f1.CEILING_STYLE)
    ax.set_xscale("log")
    ax.set_xlabel("training data")
    ax.set_ylim(-2, 18)

    axes[0].set_ylabel("MI (bit)")
    for ax, label, example in zip(axes, "abc", EXAMPLES):
        ax.grid()
        ax.set_title(label, loc="left", fontweight="bold", fontsize=10)
        ax.set_title(example, loc="center", fontsize=8)

    def key(label, **kw):
        return Line2D([], [], label=label, **kw)

    handles = [key("ground truth", color="black", linewidth=1.5),
               key("ML-PWS", color=MLPWS, marker="o", linewidth=1.2)]
    handles += [key(e, color=c, marker=m, linewidth=1.2) for e, (c, m) in EST.items()]
    handles += [key("recurrent critic", color="0.35", linewidth=1.2),
                key("feed-forward critic", color="0.35", linewidth=1.2, linestyle="--"),
                key(r"ln $N$ ceiling", color="0.25", linestyle=":", linewidth=1.2)]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_dir / "si_recurrent_critic.pdf")
    fig.savefig(args.out_dir / "si_recurrent_critic.png", dpi=250)
    print("wrote", args.out_dir)


if __name__ == "__main__":
    main()
