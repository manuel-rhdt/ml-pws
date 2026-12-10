"""Plot the training-data-amount study.

Reads the data-study config produced by ``make_data_study_config.py`` and, for
each trained run, takes the final-epoch validation ``corr`` and a bits-per-spike
score. The latter compares the model against a constant-rate Poisson baseline:
it is the validation log-likelihood gain of the model over a homogeneous Poisson
process (one MLE mean rate per neuron), per spike, in bits. Positive means the
model beats the constant baseline; negative (e.g. a data-starved, overfit model)
means it is worse. Produces a two-panel learning-curve figure: correlation and
bits/spike versus the amount of training data, one line for the best
single-neuron model and one for the joint model.

Usage:
    python scripts/neurons/data_study_figure.py \\
        --config experiments/neurons_data_study/config.json \\
        --out reports/figures/data_study.pdf
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io

from ml_pws.data.neuron_dataset import (
    BIN_WIDTH,
    DEFAULT_VAL_FRACTION,
    load_train_val_datasets,
    split_heldout_validation,
    subsample_intervals,
)


def val_curve(metrics_csv: Path):
    """Per-epoch validation curve (epoch, corr, val_loss) from a metrics.csv."""
    df = pd.read_csv(metrics_csv)
    val = df[df["corr"].notna()].sort_values("epoch")
    return (
        val["epoch"].to_numpy(),
        val["corr"].to_numpy(),
        val["val_loss"].to_numpy(),
    )


def constant_rates(rates_dir: Path, epochs) -> np.ndarray | None:
    """Per-neuron MLE constant-Poisson rate: the time-mean of the experiment PSTH.

    The experiment PSTH is the fixed validation data, identical across epochs, so
    any saved ``rates/epoch=*.csv`` works; the latest available one is used.
    """
    for epoch in sorted((int(e) for e in epochs), reverse=True):
        csv = rates_dir / f"epoch={epoch}.csv"
        if csv.exists():
            df = pd.read_csv(csv)
            cols = [c for c in df.columns if c.startswith("experiment_rate_")]
            return df[cols].mean(axis=0).to_numpy()
    return None


def bits_per_spike(val_loss, lambda0: np.ndarray):
    """Model log-likelihood gain over a constant-rate Poisson model, in bits/spike.

    ``val_loss`` is the mean Poisson NLL per bin logged during validation
    (``PoissonNLLLoss(log_input=True)``, i.e. ``lambda - x*log(lambda)`` averaged
    over batch x neurons x time, dropping the data-only ``log(x!)`` term).
    ``lambda0`` is the per-neuron mean rate (the MLE constant model). Because both
    log-likelihoods drop the same ``log(x!)`` term and share the trial/bin counts,
    those counts cancel and the score reduces to::

        bits/spike = (-val_loss*n - sum_i l0_i*(log l0_i - 1)) / (ln2 * sum_i l0_i)

    Accepts a scalar or an array of ``val_loss`` (e.g. a per-epoch curve).
    """
    lambda0 = np.asarray(lambda0, dtype=float)
    n_neurons = lambda0.size
    pos = lambda0 > 0
    ll_const = float(np.sum(lambda0[pos] * (np.log(lambda0[pos]) - 1.0)))
    total_rate = float(lambda0.sum())
    return (-np.asarray(val_loss) * n_neurons - ll_const) / (math.log(2) * total_rate)


def run_curves(metrics_csv: Path):
    """Per-epoch (epochs, corr, bits_per_spike) for one run, or None if no rates."""
    epochs, corrs, losses = val_curve(metrics_csv)
    lambda0 = constant_rates(metrics_csv.parent / "rates", epochs)
    if lambda0 is None:
        return None
    return epochs, corrs, bits_per_spike(losses, lambda0)


def box_series(ax, positions, data, color, label, width_frac=0.09):
    """Box plot of repeated values at log-spaced x positions, colour-coded.

    Widths scale with position so the boxes look uniform on a log x-axis;
    ``width_frac`` sets the relative width so overlapping series (same x) can be
    drawn at different widths and stay distinguishable. The medians are joined by
    a line to show the trend (and carry the legend handle).
    """
    positions = np.asarray(positions, dtype=float)
    bp = ax.boxplot(
        data,
        positions=positions,
        widths=positions * width_frac,
        patch_artist=True,
        manage_ticks=False,
        medianprops=dict(color="black", lw=1.0),
        flierprops=dict(marker=".", markersize=3,
                        markerfacecolor=color, markeredgecolor=color),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(color)
        patch.set_edgecolor(color)
        patch.set_alpha(0.5)
    for artist in bp["whiskers"] + bp["caps"]:
        artist.set_color(color)
    medians = [float(np.median(d)) for d in data]
    ax.plot(positions, medians, "-", color=color, lw=1.0, label=label)


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


def split_half_rdd(dataset_path: str, neurons, delta_t: int = BIN_WIDTH) -> dict:
    """Split-half data-data correlation r_dd per neuron.

    Mirrors ``_split_half_correlations`` in figure2.py: the stimulus-repetition
    trials are split into two halves, and r_dd is the Pearson correlation between
    the two half-PSTHs -- an estimate of the noise ceiling for r_dm.
    """
    data = scipy.io.loadmat(str(dataset_path), squeeze_me=True, appendmat=False)
    val_intervals = np.column_stack((data["rep_begin_time"], data["rep_end_time"]))
    half = len(val_intervals) // 2

    rdd: dict[int, float] = {}
    for neuron in neurons:
        spike_times = data["SpikeTimes"][neuron]
        halves: list[list[np.ndarray]] = [[], []]
        for i, (t1, t2) in enumerate(val_intervals):
            grid = np.arange(t1, t2, delta_t)
            hist, _ = np.histogram(spike_times, bins=np.append(grid, t2))
            halves[0 if i < half else 1].append(hist.astype(np.float32))
        min_len = min(
            min(h.shape[0] for h in halves[0]),
            min(h.shape[0] for h in halves[1]),
        )
        psth1 = np.stack([h[:min_len] for h in halves[0]]).mean(0)
        psth2 = np.stack([h[:min_len] for h in halves[1]]).mean(0)
        rdd[int(neuron)] = _pearson_r(psth1, psth2)
    return rdd


def full_train_intervals(
    dataset_path: str,
    neuron: int,
    pws_cutoff: float,
    interval_overlap: int,
    val_fraction: float = DEFAULT_VAL_FRACTION,
):
    """Trainable post-cutoff intervals at fraction 1.0. Independent of neuron.

    Excludes the held-out validation block, so the per-run sample counts derived
    from this match what train_models.py actually trains on.
    """
    train, *_ = load_train_val_datasets(
        dataset_path,
        [neuron],
        interval_overlap=interval_overlap,
        pws_cutoff=pws_cutoff,
        train_fraction=1.0,
    )
    train, _ = split_heldout_validation(train, val_fraction)
    return np.asarray(train.intervals)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path,
                        default=Path("experiments/neurons_data_study/config.json"))
    parser.add_argument("--out", type=Path,
                        default=Path("reports/figures/data_study.pdf"))
    parser.add_argument(
        "--allow-missing", action="store_true",
        help="Skip runs without a metrics.csv or rates CSV (with a warning) instead of failing",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)

    # Full training-interval set, reused to count each run's trajectory samples.
    # The study uses non-overlapping intervals, so each is a distinct 4s sample.
    full_intervals = full_train_intervals(
        config["dataset_path"],
        config["single_neuron"],
        config["pws_cutoff"],
        config["interval_overlap"],
        config.get("val_fraction", DEFAULT_VAL_FRACTION),
    )

    # Collect the final-epoch (corr, bits/spike) of every run, grouped by series and
    # training fraction so repeated runs (one per version) can be aggregated into
    # box plots / mean +/- std bands. n_samples is the number of trajectory samples
    # the run was trained on; it depends only on the fraction (not the subsample
    # seed), so it is shared across a fraction's repeats. We also keep each run's
    # full per-epoch (corr, bits) curve so the full-data runs can be averaged per
    # epoch in the top row.
    finals = defaultdict(list)    # (key, fraction) -> [(corr, bits), ...]
    curves_by = defaultdict(list)  # (key, fraction) -> [(epochs, corr, bits), ...]
    n_samples = {}                # (key, fraction) -> int
    missing = []                  # runs left out of the figure
    max_frac = {}                 # key -> largest fraction seen
    for spec in config["models"]:
        metrics_csv = (
            Path(spec["output_dir"]) / f"version_{spec['version']}" / "metrics.csv"
        )
        key = "single" if len(spec["neurons"]) == 1 else "joint"
        frac = spec["train_fraction"]
        max_frac[key] = max(max_frac.get(key, 0.0), frac)
        if not metrics_csv.exists():
            missing.append(f"{metrics_csv} (no metrics.csv)")
            continue
        curve = run_curves(metrics_csv)
        if curve is None:
            missing.append(f"{metrics_csv.parent}/rates (no rates CSV)")
            continue
        epochs, corrs, bits = curve
        run_intervals = subsample_intervals(
            full_intervals, frac, spec["train_subsample_seed"]
        )
        finals[(key, frac)].append((float(corrs[-1]), float(bits[-1])))
        curves_by[(key, frac)].append(curve)
        n_samples[(key, frac)] = len(run_intervals)

    if missing:
        listing = "\n  ".join(missing)
        message = (f"{len(missing)} of {len(config['models'])} runs have missing inputs:\n  "
                   f"{listing}\nFetch the published rate CSVs with `make data-study-rates`.")
        if not args.allow_missing:
            raise SystemExit(f"error: {message}\nPass --allow-missing to plot without them.")
        print(f"WARNING: {message}\nPlotting without them.")

    # Noise ceiling: split-half data-data correlation r_dd. The single-neuron
    # metric is normalized by that neuron's r_dd; the joint metric (mean r_dm over
    # neurons) is normalized by the mean r_dd over the same neurons.
    single_neuron = config["single_neuron"]
    joint_neurons = next(
        (m["neurons"] for m in config["models"] if len(m["neurons"]) > 1), None
    )
    needed = {single_neuron, *(joint_neurons or [])}
    rdd_map = split_half_rdd(config["dataset_path"], sorted(needed))
    rdd = {"single": rdd_map[single_neuron]}
    if joint_neurons:
        rdd["joint"] = float(np.mean([rdd_map[n] for n in joint_neurons]))

    labels = {"single": "single neuron model", "joint": "joint model"}
    ordered_keys = ["single", "joint"]  # fixed order -> consistent colours

    plt.style.use("seaborn-v0_8-paper")
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    key_color = {key: cycle[i] for i, key in enumerate(ordered_keys)}
    fig, ((ax_ep_corr, ax_ep_bits), (ax_corr, ax_bits)) = plt.subplots(
        2, 2, figsize=(7.0, 6.0), constrained_layout=True
    )

    # Held-fixed conditions to annotate: top panels show all trajectory samples,
    # bottom panels show the final-epoch value.
    n_full = max(n_samples.values(), default=0)

    def annotate(ax, text, corner):
        ypos, va = (0.97, "top") if "top" in corner else (0.03, "bottom")
        xpos, ha = (0.03, "left") if "left" in corner else (0.97, "right")
        ax.text(xpos, ypos, text, transform=ax.transAxes, ha=ha, va=va,
                fontsize=7, color="0.4")

    # ── Top row: per-epoch training curves for the full-data runs ───────────────
    # One thin line per repeat of the largest-fraction run (only the first carries
    # the legend label).
    last_epoch = None
    for key in ordered_keys:
        these = curves_by.get((key, max_frac.get(key)), [])
        if not these:
            continue
        color = key_color[key]
        for i, (epochs, corrs, bits) in enumerate(these):
            last_epoch = int(epochs[-1])
            label = labels[key] if i == 0 else None
            ax_ep_corr.plot(epochs + 1, corrs / rdd[key], "-",
                            color=color, lw=0.7, alpha=0.7, label=label)
            ax_ep_bits.plot(epochs + 1, bits, "-",
                            color=color, lw=0.7, alpha=0.7, label=label)

    ax_ep_corr.axhline(1.0, color="0.6", ls="--", lw=0.8, zorder=0)
    ax_ep_corr.set_xlabel("epoch")
    ax_ep_corr.set_ylabel("normalized correlation $r_{dm}/r_{dd}$")

    # bits/spike == 0 marks the constant-rate Poisson baseline.
    ax_ep_bits.axhline(0.0, color="0.6", ls="--", lw=0.8, zorder=0)
    ax_ep_bits.set_xlabel("epoch")
    ax_ep_bits.set_ylabel("model vs. constant Poisson (bits/spike)")
    ax_ep_bits.set_ylim(-5, 3)

    full_note = f"full data ({n_full} trajectories)"
    annotate(ax_ep_corr, full_note, "top-left")
    annotate(ax_ep_bits, full_note, "top-right")

    # ── Bottom row: final metric vs. amount of training data ────────────────────
    # Box plot of the final-epoch metric over repeats, one box per fraction. Single
    # and joint share x positions (n_samples depends only on the fraction), so both
    # series are centred on the true x and kept distinguishable by drawing the joint
    # boxes narrower, on top of the wider single boxes.
    width_frac = {"single": 0.13, "joint": 0.06}
    for key in ordered_keys:
        fracs = sorted(f for (k, f) in finals if k == key)
        if not fracs:
            continue
        pos = np.array([n_samples[(key, f)] for f in fracs], dtype=float)
        corr_data = [np.array([c for c, _ in finals[(key, f)]]) / rdd[key]
                     for f in fracs]
        bits_data = [np.array([b for _, b in finals[(key, f)]]) for f in fracs]
        box_series(ax_corr, pos, corr_data, key_color[key], labels[key],
                   width_frac=width_frac[key])
        box_series(ax_bits, pos, bits_data, key_color[key], labels[key],
                   width_frac=width_frac[key])

    # Noise-ceiling reference (r_dm == r_dd).
    ax_corr.axhline(1.0, color="0.6", ls="--", lw=0.8, zorder=0)
    # bits/spike == 0 marks the constant-rate Poisson baseline.
    ax_bits.axhline(0.0, color="0.6", ls="--", lw=0.8, zorder=0)

    ax_corr.set_xlabel("number of trajectory samples")
    ax_corr.set_ylabel("normalized correlation $r_{dm}/r_{dd}$")

    ax_bits.set_xlabel("number of trajectory samples")
    ax_bits.set_ylabel("model vs. constant Poisson (bits/spike)")

    epoch_note = "final epoch" if last_epoch is None else f"epoch {last_epoch + 1}"
    annotate(ax_corr, epoch_note, "top-left")
    annotate(ax_bits, epoch_note, "top-right")

    for ax in (ax_corr, ax_bits):
        ax.set_xscale("log")

    ax_ep_corr.legend(frameon=False)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
