"""Plot the convergence of the PWS mutual-information estimate with 1/M.

PWS (Path Weight Sampling) estimates of mutual information are biased by ~1/M,
where M is the number of SMC particles used for the marginal estimate. The
companion compute step (``estimate_pws.py --mode convergence``) runs PWS on the
recorded spike trajectories at several M and writes a ``pws_convergence.json``;
this script reads that file and linearly extrapolates to 1/M -> 0 to recover the
unbiased MI.

It produces a two-panel figure:
  * left:  MI vs trajectory duration T -- one thin gray line per M, plus the
           red 1/M -> 0 extrapolated curve.
  * right: MI vs 1/M at a range of durations, with the linear fits whose
           intercepts give the extrapolated estimate.

Usage:
    python scripts/neurons/pws_convergence_figure.py \\
        --results experiments/neurons/joint_neurons/version_0/pws_convergence.json \\
        --out reports/figures/neurons/pws_convergence.pdf
"""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import MaxNLocator

# PWS serializes MI in nats; the figure reports bits.
NATS_TO_BITS = 1.0 / np.log(2.0)


def load_results(path: Path):
    """Read pws_convergence.json into (m_values, N, t, mi_mean, mi_std).

    ``mi_mean`` and ``mi_std`` have shape (len(M), seq_len): the across-trial
    mean and std of the MI estimate at each M, as serialized by
    ``estimate_pws._serialize_pws_result``.
    """
    data = json.loads(Path(path).read_text())
    m_values = np.array(data["M_values"])
    N = data["N"]
    res = data["results"]
    t = np.array(res[str(m_values[0])]["t"])
    mi_mean = np.stack([np.array(res[str(M)]["mutual_information"]) for M in m_values])
    mi_std = np.stack([np.array(res[str(M)]["mutual_information_std"]) for M in m_values])
    return m_values, N, t, mi_mean, mi_std


def truncate_cmap(cmap, minval=0.2, maxval=1.0, n=256):
    """A ListedColormap sampled from a slice of an existing colormap."""
    colors = cmap(np.linspace(minval, maxval, n))
    return mpl.colors.ListedColormap(colors)


def make_figure(
    m_values, N, t_full, mi_mean_full, mi_std_full, block_size: int,
    t_max: float = 1.5, fit_step: float = 0.25,
    t_min: float = 0.0, label: str = "data-driven estimate",
):
    """Build the two-panel 1/M-convergence figure (port of notebook cell 64)."""
    # Thin the time axis for legibility.
    sl = slice(None, None, block_size)
    t = t_full[sl]
    mi_mean = mi_mean_full[:, sl] * NATS_TO_BITS  # (len(M), T)
    mi_std = mi_std_full[:, sl] * NATS_TO_BITS
    mi_error = mi_std / np.sqrt(N)

    # Restrict to the reliable window [t_min, t_max]: the 1/M extrapolation only stays
    # linear while the SMC bias is small, which fails first at long T.
    keep = (t >= t_min - 1e-9) & (t <= t_max + 1e-9)
    t = t[keep]
    mi_mean = mi_mean[:, keep]
    mi_std = mi_std[:, keep]
    mi_error = mi_error[:, keep]

    plt.style.use("seaborn-v0_8-paper")
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8, 4), constrained_layout=True, sharey=True
    )

    # ── Left panel: the 1/M -> 0 extrapolated MI vs trajectory duration ─────────
    ax1.set_ylabel("mutual information (bits)")
    ax1.set_xlabel("trajectory duration $T$ (s)")
    # MI dips slightly negative at short T (model-calibration offset where the
    # true information is ~0); show it honestly against a y=0 reference rather
    # than clipping the axis at zero.
    ax1.axhline(0.0, color="0.6", linewidth=0.8, linestyle="dashed", zorder=0)

    # ── Right panel: MI vs 1/M, with a linear fit per duration ──────────────────
    # The least-squares line through the per-M means has the same intercept as a
    # fit through all individual trajectories, so the across-trial means suffice.
    # Fit/draw only at durations that are a whole multiple of fit_step seconds,
    # skipping T=0 (a degenerate zero-duration fit sitting at MI~0).
    nearest = np.round(t / fit_step) * fit_step
    i_vals = np.nonzero(np.isclose(t, nearest, atol=1e-3) & (t > 1e-9))[0]
    cmap = truncate_cmap(cm.winter, 0.0, 1.0, n=len(i_vals))
    colors = cmap(np.linspace(0.0, 1, len(i_vals)))

    regression = []
    for j, i in enumerate(i_vals):
        ax2.scatter(1 / m_values, mi_mean[:, i], color=colors[j], marker=".")

        slope, intercept = np.polyfit(1 / m_values, mi_mean[:, i], 1)
        ax2.axline(
            (0.0, intercept), slope=slope, color=colors[j], linestyle="dashed", linewidth=0.9
        )
        regression.append([t[i], intercept])

        con = ConnectionPatch(
            xyA=(t[i], intercept), coordsA=ax1.transData,
            xyB=(0.0, intercept), coordsB=ax2.transData,
            color=colors[j], lw=1, linestyle=":",
        )
        fig.add_artist(con)

    # Red 1/M -> 0 extrapolated curve on the left panel.
    # Error bar = the across-trial SEM of the per-M MI, used as a proxy for the SEM
    # of the extrapolated intercept.  The intercept is a weighted average of the
    # per-M means with weights summing to 1, and the per-M estimates are nearly
    # perfectly correlated across M (they share the M-independent log_conditional and
    # the same trajectories; the per-M SEM is essentially M-independent).  In that
    # limit the intercept SEM equals the common per-M SEM, so a single per-M SEM is a
    # reasonable stand-in.  Propagating the per-M SEMs through the fit as if they were
    # independent would *understate* the error; the rigorous value needs the per-trial
    # intercept spread, which is not serialized here.  Take the median over M rather
    # than an arbitrary single M (the values barely differ).
    regression = np.array(regression)
    intercept_sem = np.median(mi_error[:, i_vals], axis=0)  # (len(i_vals),)
    ax1.errorbar(
        regression[:, 0], regression[:, 1], yerr=intercept_sem,
        color="red", label=label,
    )
    ax1.legend()

    sm = cm.ScalarMappable(cmap=cmap)
    sm.set_array(t)  # required for a standalone ScalarMappable
    fig.colorbar(sm, ax=ax2, label="trajectory duration $T$ (s)")
    ax2.axhline(0.0, color="0.6", linewidth=0.8, linestyle="dashed", zorder=0)
    ax2.set_xlim(0, None)
    ax2.set_xlabel("$1/M$")
    ax2.xaxis.set_major_locator(MaxNLocator(integer=False, nbins=6, steps=[1, 2, 5]))
    ax2.tick_params(axis="x", rotation=30)

    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, required=True,
        help="pws_convergence.json produced by estimate_pws.py --mode convergence",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("reports/figures/neurons/pws_convergence.pdf")
    )
    parser.add_argument(
        "--block-size", type=int, default=5,
        help="Time-subsampling stride for the figure (default: 5)",
    )
    parser.add_argument(
        "--max-duration", type=float, default=1.5,
        help="Largest trajectory duration T (s) to plot (default: 1.5)",
    )
    parser.add_argument(
        "--min-duration", type=float, default=0.0,
        help="Smallest trajectory duration T (s) to plot (default: 0)",
    )
    parser.add_argument(
        "--label", default="data-driven estimate",
        help="Legend label of the extrapolated curve (default: data-driven estimate)",
    )
    parser.add_argument(
        "--fit-step", type=float, default=0.25,
        help="Spacing (s) between durations that get a scatter+fit (default: 0.25)",
    )
    args = parser.parse_args()

    m_values, N, t, mi_mean, mi_std = load_results(args.results)
    print(f"Loaded {len(m_values)} M values (N={N}) from {args.results}")

    fig = make_figure(
        m_values, N, t, mi_mean, mi_std, args.block_size,
        t_max=args.max_duration, fit_step=args.fit_step,
        t_min=args.min_duration, label=args.label,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
