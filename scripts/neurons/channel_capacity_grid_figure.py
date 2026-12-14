"""Plot the channel-capacity grid search as a shaded contour over (zeta, f0).

The grid search (``make pbs-channel-capacity-grid``) evaluates MI at a fixed
zeta x f0 grid, writing one JSON file per point (see estimate_pws.py --mode
generative). This script reads all of those files from a grid directory and
plots the information rate at each (zeta, f0) point, marking both the best grid
point and the experimental (SHO) stimulus.

Usage:
    python scripts/neurons/channel_capacity_grid_figure.py \\
        --grid-dir experiments/neurons/joint_neurons/version_0/channel_capacity_grid \\
        --out reports/figures/neurons/channel_capacity_grid_heatmap_v0.pdf
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ── Experimental stimulus ──────────────────────────────────────────────────────
# OMEGA_0/TAU are imported rather than copied: StochasticHarmonicOscillator is the
# stimulus prior the data-driven PWS estimate actually uses, so importing keeps this
# marker pinned to it.  That prior is the SHO  ẍ + (1/τ)ẋ + ω₀²x = ε, which is the
# ẍ + 2ζω₀ẋ + ω₀²x form parameterized by the grid with ζ = 1/(2τω₀), f₀ = ω₀/2π.
from ml_pws.models.neuron_models import OMEGA_0, TAU  # noqa: E402
from ml_pws.mutual_information.rates import NATS_TO_BITS, rate_at_duration  # noqa: E402

EXP_F0_HZ = OMEGA_0 / (2 * math.pi)
EXP_ZETA  = 1.0 / (2 * TAU * OMEGA_0)


def info_rate(t: np.ndarray, mi: np.ndarray) -> float:
    """Information rate in bit/s: I(T)/T at the end of the recorded grid.

    ``mi`` is in nats, as serialized by estimate_pws.py -- the same ratio
    estimator as figure2.py, via the shared ``rates`` module.
    """
    return rate_at_duration(t, np.asarray(mi) * NATS_TO_BITS, float(np.asarray(t)[-1]))


def load_grid(grid_dir: Path):
    """Read every zeta_*_f0_*.json in grid_dir into (zetas, f0s, rate_grid, M).

    ``rate_grid`` has shape (len(f0s), len(zetas)): the information rate in
    bit/s at each (zeta, f0) point.
    """
    files = sorted(grid_dir.glob("zeta_*_f0_*.json"))
    if not files:
        raise SystemExit(f"No grid JSON files found in {grid_dir}")

    records = []
    for f in files:
        data = json.loads(f.read_text())
        zeta = data["optimal_stimulus"]["zeta"][0]
        f0 = data["optimal_stimulus"]["band_centers_hz"][0]
        pws = data["pws_result"]
        rate = info_rate(
            np.asarray(pws["t"]), np.asarray(pws["mutual_information"])
        )
        records.append((zeta, f0, rate))
    M = json.loads(files[0].read_text())["M"]

    zetas = sorted({z for z, _, _ in records})
    f0s = sorted({f0 for _, f0, _ in records})
    rate_grid = np.full((len(f0s), len(zetas)), np.nan)
    for zeta, f0, rate in records:
        rate_grid[f0s.index(f0), zetas.index(zeta)] = rate

    return zetas, f0s, rate_grid, M


def make_figure(zetas, f0s, rate_grid):
    fig, ax = plt.subplots(figsize=(7, 6))

    # The zeta grid is geometrically spaced, so interpolate the contours in
    # log10(zeta) and label the ticks with the underlying zeta values.
    x = np.log10(zetas)
    y = np.asarray(f0s)

    levels = np.linspace(np.nanmin(rate_grid), np.nanmax(rate_grid), 13)
    cf = ax.contourf(x, y, rate_grid, levels=levels, cmap="viridis")
    cs = ax.contour(x, y, rate_grid, levels=levels,
                    colors="white", linewidths=0.4, alpha=0.5)
    ax.clabel(cs, levels[1::3], fmt="%.0f", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{z:.3g}" for z in zetas], rotation=45)
    ax.set_yticks(y)
    ax.set_xlabel(r"$\zeta$ (damping ratio)")
    ax.set_ylabel(r"$f_0$ (Hz)")
    ax.grid(True, color="white", linestyle="--", linewidth=0.4, alpha=0.4, zorder=1.5)

    best = np.unravel_index(np.nanargmax(rate_grid), rate_grid.shape)
    ax.plot(
        x[best[1]], y[best[0]], marker="*", linestyle="none",
        color="white", markersize=16,
        markeredgecolor="black", markeredgewidth=0.6,
        label=f"optimal stimulus ({rate_grid[best]:.1f} bit/s)",
    )
    ax.plot(
        np.log10(EXP_ZETA), EXP_F0_HZ, marker="o", linestyle="none",
        color="tab:red", markersize=8,
        markeredgecolor="black", markeredgewidth=0.6,
        label=(f"experimental stimulus "
               f"($\\zeta$={EXP_ZETA:.2f}, $f_0$={EXP_F0_HZ:.2f} Hz)"),
    )
    # Legend below the axes: the best point often lands on a grid edge, where an
    # in-axes legend would cover it.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2,
              fontsize=8, frameon=False)

    fig.colorbar(cf, ax=ax, label="information rate (bit/s)",
                 ticks=ticker.MaxNLocator(nbins=8))
    fig.tight_layout()
    return fig, zetas[best[1]], f0s[best[0]], rate_grid[best]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--grid-dir", type=Path, required=True,
        help="Directory of zeta_*_f0_*.json files from the grid search",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("reports/figures/neurons/channel_capacity_grid_heatmap_v0.pdf"),
    )
    args = parser.parse_args()

    zetas, f0s, rate_grid, M = load_grid(args.grid_dir)
    print(f"Loaded {len(zetas)}x{len(f0s)} grid (M={M}) from {args.grid_dir}")

    fig, best_zeta, best_f0, best_rate = make_figure(zetas, f0s, rate_grid)
    print(f"Best grid point: zeta={best_zeta:.4g}, f0={best_f0:.4g} Hz "
          f"-> {best_rate:.2f} bit/s")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
