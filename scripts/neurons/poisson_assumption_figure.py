"""
Scatter plot to test the Poisson assumption of the spiking model.

The validation block consists of many repeated presentations of the *same*
stimulus (``rep_begin_time`` / ``rep_end_time``). For a Poisson spike count the
variance across repeats equals the mean (Fano factor = 1). For each neuron we
bin every repeat into ``delta_t`` windows, compute the mean and the variance of
the spike count across repeats in each bin, and summarise the neuron by

  x = mean spike count per bin   (averaged over bins)
  y = noise variance per bin     (variance across repeats, averaged over bins)

Points on the identity line ``variance = mean`` are consistent with Poisson
firing; points above are over-dispersed, points below under-dispersed.

Usage:
    python scripts/neurons/poisson_assumption_figure.py \
        [--data data/barmovie0113extended.data] \
        [--out reports/figures/neurons/poisson_assumption.pdf] \
        [--neurons 0 1 2 ...]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io

from ml_pws.data.neuron_dataset import BIN_WIDTH


def _binned_counts(spike_times, intervals, delta_t):
    """Spike counts per time bin for each repeat, truncated to a common length.

    Returns an array of shape (n_repeats, n_bins).
    """
    counts = []
    for t1, t2 in intervals:
        grid = np.arange(t1, t2, delta_t)
        hist, _ = np.histogram(spike_times, bins=np.append(grid, t2))
        counts.append(hist.astype(np.float64))
    min_len = min(c.shape[0] for c in counts)
    return np.stack([c[:min_len] for c in counts])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/barmovie0113extended.data",
                        help="Raw .data (MATLAB) file with repeated-stimulus blocks")
    parser.add_argument("--out", default="reports/figures/neurons/poisson_assumption.pdf",
                        help="Output PDF path")
    parser.add_argument("--neurons", type=int, nargs="+", default=None,
                        help="Neuron indices (default: all neurons in the dataset)")
    parser.add_argument("--delta-t", type=int, default=BIN_WIDTH,
                        help=f"Bin width in 0.1 ms units (default: {BIN_WIDTH})")
    args = parser.parse_args()

    data = scipy.io.loadmat(args.data, squeeze_me=True, appendmat=False)
    intervals = np.column_stack((data["rep_begin_time"], data["rep_end_time"]))
    spike_times = data["SpikeTimes"]

    neurons = args.neurons if args.neurons is not None else list(range(len(spike_times)))

    means, variances = [], []
    for n in neurons:
        counts = _binned_counts(spike_times[n], intervals, args.delta_t)
        means.append(counts.mean(axis=0).mean())          # mean spike count per bin
        variances.append(counts.var(axis=0, ddof=1).mean())  # noise variance per bin
    means = np.asarray(means)
    variances = np.asarray(variances)

    # Fano factor per neuron (guard against silent neurons with mean == 0)
    nonzero = means > 0
    fano = np.full_like(means, np.nan)
    fano[nonzero] = variances[nonzero] / means[nonzero]
    median_fano = float(np.nanmedian(fano))

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(means, variances, c="tab:blue", edgecolors="black",
               alpha=0.7, label=f"neurons (n={len(neurons)})")

    lim = max(means.max(), variances.max()) * 1.05
    ax.plot([0, lim], [0, lim], "--", color="black",
            label="variance = mean (Poisson)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Mean spike count per bin")
    ax.set_ylabel("Noise variance per bin (across repeats)")
    ax.legend()
    ax.grid(True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path} (median Fano factor = {median_fano:.2f})")


if __name__ == "__main__":
    main()
