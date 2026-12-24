"""SI figure: SMILE with the recurrent critic at different clip values tau.

    a  MI vs. alpha on the nonlinear model (Example 1)
    b  MI vs. beta on the nonlinear model (Example 1)
    c  MI vs. amount of training data on the latent-factor model (Example 2)

The same trained critics (checkpoint selected on the Jensen-Shannon loss, which does not
depend on tau) are evaluated at each tau; see scripts/evaluate_smile_clip*.py.  Lines are
medians over 10 seeds, bands 95% bootstrap confidence intervals of the median.

Run from the repository root:  python scripts/figure_si_smile_clip.py [--out-dir DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib import colormaps, pyplot as plt

sys.path.insert(0, "scripts")
import figure1 as f1

E = Path("experiments")
# tau key in the results file -> (legend label, marker)
TAUS = {"1.0": (r"$\tau = 1$", "o"), "3.0": (r"$\tau = 3$", "s"), "5.0": (r"$\tau = 5$", "<"),
        "10.0": (r"$\tau = 10$", "D"), "20.0": (r"$\tau = 20$", "v"), "inf": ("no clipping", "^")}
# benchmark shown in each panel, numbered as in the paper
EXAMPLES = ("Example 1", "Example 1", "Example 2")
rng = np.random.default_rng(0)


def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    results = load(E / "recurrent_critic/smile_clip.json")["mi_test_nats"]
    width, _ = f1.setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(width, 2.9), layout="constrained")
    colors = colormaps["viridis"](np.linspace(0, 0.88, len(TAUS)))
    lowest, highest = np.inf, -np.inf

    for ax, param, values, xlabel in (
        (axes[0], "alpha", f1.NONLINEAR_ALPHA, r"$\alpha$ (signal-to-noise ratio)"),
        (axes[1], "beta", f1.NONLINEAR_BETA, r"$\beta$ (nonlinearity)"),
    ):
        names = [f"nonlinear_{param}{float(v):.1f}" for v in values]
        truth = []
        for n in names:
            d = load(E / "nonlinear_model" / f"{n}.json")
            truth.append({**d["mi"], **d.get("mi_test", {})}["PWS"][-1] / np.log(2))
        ax.plot(values, truth, color="black", linewidth=1.6, zorder=5, label="ground truth")
        for color, (tau, (label, marker)) in zip(colors, TAUS.items()):
            v = np.array([results[n][tau] for n in names]) / np.log(2)
            med = np.median(v, axis=1)
            lo, hi = np.array([np.percentile(np.median(rng.choice(r, (10000, len(r))), axis=1), [2.5, 97.5])
                               for r in v]).T
            lowest, highest = min(lowest, med.min()), max(highest, med.max())
            ax.fill_between(values, lo, hi, color=color, alpha=0.2, linewidth=0)
            ax.plot(values, med, color=color, marker=marker, markersize=3.5, linewidth=1.2,
                    markeredgewidth=0, label=label)
        ax.set_xlabel(xlabel)
        ax.grid()
        print(param, "medians at", values[0], values[len(values) // 2], values[-1])
        for tau in TAUS:
            m = np.median(np.array([results[n][tau] for n in names]), axis=1) / np.log(2)
            print(f"  tau={tau:>4}: {m[0]:6.1f} {m[len(m) // 2]:6.1f} {m[-1]:6.1f}")
        print(f"  truth   : {truth[0]:6.1f} {truth[len(truth) // 2]:6.1f} {truth[-1]:6.1f}")

    for ax in axes[:2]:
        ax.set_ylim(min(0, lowest - 1), max(31, highest + 1))

    ax, sizes = axes[2], f1.LATENT_FACTOR_N
    truth = []
    for n in sizes:
        d = load(E / "latent_factor_rank1" / f"latent_factor_N{min(n, f1.LARGEST_REFERENCE_N)}.json")
        truth.append({**d["mi"], **d.get("mi_test", {})}["PWS"][-1] / np.log(2))
    ax.plot(sizes, truth, color="black", linewidth=1.6, zorder=5)
    have = [n for n in sizes if f"latent_factor_N{n}" in results]
    for color, (tau, (label, marker)) in zip(colors, TAUS.items()):
        v = np.array([results[f"latent_factor_N{n}"][tau] for n in have]) / np.log(2)
        lo, hi = np.array([np.percentile(np.median(rng.choice(r, (10000, len(r))), axis=1), [2.5, 97.5])
                           for r in v]).T
        ax.fill_between(have, lo, hi, color=color, alpha=0.2, linewidth=0)
        ax.plot(have, np.median(v, axis=1), color=color, marker=marker, markersize=3.5,
                linewidth=1.2, markeredgewidth=0)
    ax.set_xscale("log")
    ax.set_xlim(80, 12500)
    ax.set_ylim(0, 18)
    ax.set_xlabel("training data")
    ax.grid()
    axes[0].set_ylabel("MI (bit)")
    for ax, label, example in zip(axes, "abc", EXAMPLES):
        ax.set_title(label, loc="left", fontweight="bold", fontsize=10)
        ax.set_title(example, loc="center", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_dir / "si_smile_clip.pdf")
    fig.savefig(args.out_dir / "si_smile_clip.png", dpi=250)
    print("wrote", args.out_dir)


if __name__ == "__main__":
    main()
