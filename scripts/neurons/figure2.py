"""
Figure 2 of the manuscript: four-panel summary figure.

Layout (3 columns, left column split into 2 rows):

  ┌───────────┬───────────┬───────────┐
  │  A: PSTH  │           │           │
  │           │  C: Info  │  D: Power │
  ├───────────┤   rates   │  spectrum │
  │  B: Corr  │           │           │
  │  scatter  │           │           │
  └───────────┴───────────┴───────────┘

A – PSTH of the best single-neuron model (experiment vs predicted).
B – Data-data vs model-data correlation scatter for the joint model, epoch 49.
C – Box plot: information rates of single-neuron models, the joint model's 1/M -> 0
    extrapolated lower bound (pws_convergence.json), and channel capacity (the
    1/M -> 0 extrapolated rate at the best point of the zeta x f0 grid search,
    pws_generative_convergence_grid_optimum.json).
D – Optimal-stimulus (best grid point) SHO power spectrum overlaid with the
    experimental SHO spectrum.

Usage:
    python scripts/neurons/figure2.py \\
        [--db models.duckdb] \\
        [--data data/barmovie0113extended.data] \\
        [--cc-grid-dir experiments/neurons/joint_neurons/version_0/channel_capacity_grid] \\
        [--cc-sweep experiments/neurons/joint_neurons/version_22/pws_generative_convergence_grid_optimum.json] \\
        [--pws-convergence experiments/neurons/joint_neurons/version_0/pws_convergence.json] \\
        [--out reports/figures/figure2.png]
"""

import argparse
import json
import math
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import numpy as np
import scipy.integrate
import scipy.io
import scipy.signal

from pws_convergence_figure import load_results as load_pws_convergence, NATS_TO_BITS


def setup_plot_style():
    """Match the plot style of figure 1."""
    plt.style.use("seaborn-v0_8-paper")
    plt.rcParams.update(
        {
            "font.family": "Noto Sans",
            "mathtext.fontset": "stixsans",
            "font.size": 8,
            "lines.markersize": 3,
            "lines.markeredgewidth": 0.0,
            "legend.handlelength": 1.5,
            "legend.handletextpad": 0.5,
        }
    )
    return 510 / 72, 220 / 72  # width, height (two-column PRL, slight extra height)


# ── Constants (must match channel_capacity.py) ─────────────────────────────────
SAMPLE_RATE = 100.0   # 100 Hz (10 ms bins)
TAU         = 50e-3   # 50 ms
OMEGA_0     = 9.42    # rad/s (~1.5 Hz)
DT          = 1.0 / SAMPLE_RATE


# ── Helpers ────────────────────────────────────────────────────────────────────

def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


def _split_half_correlations(
    dataset_path: Path, neurons: list[int], delta_t: int | None = None
) -> dict[int, tuple[float, float]]:
    """Split-half r_dd and mean firing rate (spikes/s) for each neuron index."""
    from ml_pws.data.neuron_dataset import BIN_WIDTH, SECONDS_PER_UNIT

    if delta_t is None:
        delta_t = BIN_WIDTH
    data = scipy.io.loadmat(str(dataset_path), squeeze_me=True, appendmat=False)
    val_intervals = np.column_stack((data["rep_begin_time"], data["rep_end_time"]))
    half = len(val_intervals) // 2

    result: dict[int, tuple[float, float]] = {}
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
        # delta_t is in dataset time units (0.1 ms), not ms -- see BIN_WIDTH.
        firing_rate = float(psth1.mean()) / (delta_t * SECONDS_PER_UNIT)  # spikes/s
        result[neuron] = (_pearson_r(psth1, psth2), firing_rate)

    return result


def sho_power_spectrum(
    omega_0: float = OMEGA_0, tau: float = TAU, n_freqs: int = 2048
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized SHO power spectrum: (freq_hz, S)."""
    import torch

    A = torch.tensor([[0.0, 1.0], [-(omega_0**2), -1.0 / tau]])
    Phi = torch.matrix_exp(A * DT)
    poles = torch.linalg.eigvals(Phi).numpy()

    system = scipy.signal.dlti([], poles, 1, dt=DT)
    omega, h = system.freqresp(n=n_freqs)
    S = np.abs(h) ** 2
    power = scipy.integrate.quad(
        lambda w: np.abs(system.freqresp([w])[1][0]) ** 2, 0, np.pi
    )[0] / np.pi
    return omega / (2 * np.pi) * SAMPLE_RATE, S / power


def info_rate(t: np.ndarray, mi: np.ndarray, t_start: float = 0.5) -> float:
    i1 = np.searchsorted(t, t_start)
    return float((mi[-1] - mi[i1]) / (t[-1] - t[i1]))


def capacity_extrapolated_rate(sweep_path: Path, t_start: float = 0.5) -> float:
    """1/M -> 0 extrapolated channel-capacity rate (bits/s) at the grid optimum.

    The grid search ranks stimuli with a single particle number, whose estimate is biased
    upward at finite M (the best of many noisy grid points is biased further). The sweep
    (`make channel-capacity-optimum-sweep`) re-evaluates the optimum on shared trials at
    several M; MI(t) is extrapolated linearly in 1/M at every t, and the rate is read off
    the extrapolated trajectory exactly as for every other rate in this figure.
    """
    data = json.loads(sweep_path.read_text())
    m_values = np.asarray(data["M_values"], dtype=float)
    res = data["results"]
    t = np.asarray(res[str(int(m_values[0]))]["t"])
    mi = np.stack([np.asarray(res[str(int(m))]["mutual_information"]) for m in m_values])
    _, mi_inf = np.polyfit(1.0 / m_values, mi, 1)   # intercept per time point, nats
    return info_rate(t, mi_inf * NATS_TO_BITS, t_start)


def pws_information_curve(
    convergence_path: Path,
    particle_counts: slice = slice(None),
) -> tuple[np.ndarray, np.ndarray]:
    """Return duration and cumulative information in bits for the selected particle counts."""
    m_values, _N, t, mi_mean, _mi_std = load_pws_convergence(convergence_path)
    m_values = m_values[particle_counts]
    mi_mean_bits = mi_mean[particle_counts] * NATS_TO_BITS
    if len(m_values) == 1:
        mi_curve = mi_mean_bits[0]
    else:
        _, mi_curve = np.polyfit(1.0 / m_values, mi_mean_bits, 1)
    return t, mi_curve


def pws_lower_bound_rate(
    convergence_path: Path, t_min: float = 0.0, t_max: float = 4.0,
    particle_counts: slice = slice(None),
) -> float:
    """Fit the information rate in bits/s, extrapolating if multiple counts are selected."""
    t, mi_curve = pws_information_curve(convergence_path, particle_counts)
    mask = (t > 1e-9) & (t >= t_min - 1e-9) & (t <= t_max + 1e-9)
    rate, _ = np.polyfit(t[mask], mi_curve[mask], 1)
    return float(rate)


def single_neuron_rates(
    neurons: list[int], singles_dir: Path, t_min: float = 0.0, t_max: float = 4.0,
    particle_counts: slice = slice(None),
) -> list[float]:
    """1/M -> 0 extrapolated lower-bound rate (bits/s) for each single-neuron model.

    Reads each neuron's own pws_convergence.json (produced by
    `make pbs-neurons-pws-convergence-singles`), rather than the single-M estimate in
    pws_timeseries, so singles and the joint model are debiased the same way and are
    directly comparable.
    """
    rates = []
    for neuron in neurons:
        path = singles_dir / f"neuron_{neuron}" / "version_0" / "pws_convergence.json"
        rates.append(pws_lower_bound_rate(path, t_min, t_max, particle_counts))
    return rates


SENSITIVITY_COUNTS = (5, 4, 3)
SENSITIVITY_WINDOWS = ((0.0, 1.5), (0.0, 2.0), (0.0, 3.0), (0.0, 4.0), (0.5, 4.0), (1.0, 4.0))


def sensitivity_particle_grids(joint_path: Path, single_neurons: list[int], singles_dir: Path):
    joint_counts = tuple(json.loads(joint_path.read_text())["M_values"])
    single_grids = set()
    for neuron in single_neurons:
        path = singles_dir / f"neuron_{neuron}" / "version_0" / "pws_convergence.json"
        single_grids.add(tuple(json.loads(path.read_text())["M_values"]))
    if len(single_grids) != 1:
        raise ValueError("The sensitivity analysis requires the same particle counts for all single neurons")
    (single_counts,) = single_grids
    return joint_counts, single_counts


def write_sensitivity_table(
    out: Path, joint_path: Path, single_neurons: list[int], singles_dir: Path
) -> None:
    joint_counts, single_counts = sensitivity_particle_grids(joint_path, single_neurons, singles_dir)

    rows = [
        ("Finite $M$", 0.0, 4.0, slice(1)),
        ("Finite $M$", 0.0, 4.0, slice(-1, None)),
        ("Fig.~2(c) reference", 0.0, 4.0, slice(None)),
    ]
    rows.extend(
        (f"Largest {count} counts", 0.0, 4.0, slice(-count, None))
        for count in SENSITIVITY_COUNTS
    )
    rows.extend(
        ("All counts", start, stop, slice(None))
        for start, stop in SENSITIVITY_WINDOWS if (start, stop) != (0.0, 4.0)
    )

    joint_grid = ", ".join(map(str, joint_counts))
    single_grid = ", ".join(map(str, single_counts))
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Sensitivity of the recorded-response information rates in Fig.~2(c).",
        f"The full particle-count grids are $M \\in \\{{{joint_grid}\\}}$ for the joint model",
        f"and $M \\in \\{{{single_grid}\\}}$ for each of the {len(single_neurons)} single-neuron models.",
        r"Ranges in the $M$ columns select the listed grid points between the endpoints, inclusive.",
        r"Rows with multiple counts use a linear extrapolation to $1/M=0$ at each time point.",
        r"All rates are slopes of linear fits over the indicated time windows.",
        r"The single-neuron rates are fitted separately and then summed.",
        r"Variation across rows measures sensitivity to fit choices. Entries are point estimates.}",
        r"\label{tab:figure2-sensitivity}",
        r"\begin{tabular}{lcccrr}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Particle count $M$} & \multicolumn{2}{c}{Rate (bits/s)} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"Fit & Time window (s) & Joint & Single neuron & Joint & Sum of singles \\",
        r"\midrule",
    ]
    for label, t_min, t_max, particle_counts in rows:
        joint = pws_lower_bound_rate(joint_path, t_min, t_max, particle_counts)
        singles = single_neuron_rates(single_neurons, singles_dir, t_min, t_max, particle_counts)
        count_labels = []
        for grid in (joint_counts, single_counts):
            counts = grid[particle_counts]
            count_labels.append(str(counts[0]) if len(counts) == 1 else f"{counts[0]}--{counts[-1]}")
        lower = "<" if t_min == 0 else r"\le"
        window = f"${t_min:g}{lower} t\\le {t_max:g}$"
        lines.append(
            f"{label} & {window} & {count_labels[0]} & {count_labels[1]} & "
            f"{joint:.3f} & {sum(singles):.3f} " + r"\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_sensitivity(
    out: Path, joint_path: Path, single_neurons: list[int], singles_dir: Path
) -> None:
    import rhdt_mpl

    grids = sensitivity_particle_grids(joint_path, single_neurons, singles_dir)

    def joint_rate(t_min, t_max, counts):
        return pws_lower_bound_rate(joint_path, t_min, t_max, counts)

    def sum_rate(t_min, t_max, counts):
        return sum(single_neuron_rates(single_neurons, singles_dir, t_min, t_max, counts))

    estimators = (joint_rate, sum_rate)

    def rates(t_min=0.0, t_max=4.0, counts=slice(None)):
        return [estimate(t_min, t_max, counts) for estimate in estimators]

    reference = np.array(rates())
    joint_curve = pws_information_curve(joint_path)
    single_curves = [
        pws_information_curve(singles_dir / f"neuron_{neuron}" / "version_0" / "pws_convergence.json")
        for neuron in single_neurons
    ]
    single_t = single_curves[0][0]
    if any(not np.array_equal(t, single_t) for t, _ in single_curves):
        raise ValueError("Summing the single-neuron information curves requires a common time grid")
    sum_curve = single_t, np.sum([mi for _, mi in single_curves], axis=0)

    fig = plt.figure(figsize=(rhdt_mpl.TWO_COLUMN, 3.2), layout="tight")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.96))
    layout = fig.add_gridspec(2, 2)
    ax_particles = fig.add_subplot(layout[:, 0])
    ax_joint_duration = fig.add_subplot(layout[0, 1])
    ax_sum_duration = fig.add_subplot(layout[1, 1], sharex=ax_joint_duration)
    duration_axes = (ax_joint_duration, ax_sum_duration)
    min_duration = 0.2
    for i, (color, marker, name) in enumerate((
        ("rhdt:colibri:ruby", "o", "Joint response"),
        ("rhdt:colibri:sapphire", "s", f"Sum of {len(single_neurons)} single-neuron responses"),
    )):
        inverse_m = 1000 / np.array(grids[i])
        finite_rates = [estimators[i](0.0, 4.0, slice(j, j + 1)) for j in range(len(grids[i]))]
        delta = np.array(finite_rates) - reference[i]
        largest_counts = slice(-3, None)
        fit_x = np.array([0, inverse_m.max()])
        fit = np.polyfit(inverse_m[largest_counts], delta[largest_counts], 1)
        ax_particles.plot(
            fit_x, np.polyval(fit, fit_x),
            color=color, alpha=0.6, linewidth=0.55,
        )
        ax_particles.plot(inverse_m, delta, marker, color=color, ms=4,
                          label=rf"{name} ($\hat{{R}}^{{\mathrm{{ext}}}}_N={reference[i]:.1f}$ bits/s)")
        ax_particles.plot(fit_x, fit_x * np.polyfit(inverse_m, delta, 1)[0],
                          color=color, linewidth=1)
        t, mi = (joint_curve, sum_curve)[i]
        visible = t >= min_duration - 1e-7
        duration_axes[i].plot(t[visible], mi[visible] / t[visible], color=color)
        duration_axes[i].axhline(reference[i], color="0.35", linestyle="--", linewidth=0.9,
                                zorder=1, label=r"$\hat{R}^{\mathrm{ext}}_N$")

    ax_particles.set_xlabel(r"$10^3/M$")
    ax_particles.axhline(0, color="0.5", linestyle=":", linewidth=0.8, zorder=0)
    ax_particles.set_ylabel(r"$\hat{R}_{N,M}-\hat{R}^{\mathrm{ext}}_N$ (bits/s)")
    ax_particles.legend(
        handles=[
            Line2D([], [], color="0.35", linewidth=1, label=r"Fit to six $M$ values"),
            Line2D([], [], color="0.35", linewidth=0.55, alpha=0.6,
                   label=r"Fit to largest three $M$ values"),
        ],
        loc="upper right", frameon=False, fontsize=8,
    )
    ax_joint_duration.tick_params(axis="x", labelbottom=False)
    ax_joint_duration.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    ax_joint_duration.legend(loc="upper right", frameon=False, fontsize=8)
    ax_sum_duration.set(xlabel=r"Duration $T$ (s)", xlim=(min_duration, 4.0))
    ax_sum_duration.set_xticks([min_duration, 1, 2, 3, 4], ["0.2", "1", "2", "3", "4"])
    for ax in duration_axes:
        ax.set_ylabel(r"$\hat{I}^{\mathrm{ext}}_N(T)/T$ (bits/s)")
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    lower, upper = ax_sum_duration.get_ylim()
    ax_sum_duration.set_ylim(top=upper + 0.08 * (upper - lower))
    rhdt_mpl.panel_labels((ax_particles, ax_joint_duration, ax_sum_duration))
    fig.legend(*ax_particles.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


# ── Data loading ───────────────────────────────────────────────────────────────

def load_db_data(db_path: str, joint_version: int = 0):
    con = duckdb.connect(db_path, read_only=True)

    # Best single-neuron model by final-epoch correlation
    best_single = con.execute("""
        SELECT m.model_id, m.neurons[1] AS neuron, c.correlation
        FROM correlations c
        JOIN models m ON m.model_id = c.model_id
        WHERE len(m.neurons) = 1
          AND c.epoch = (SELECT MAX(c2.epoch) FROM correlations c2 WHERE c2.model_id = c.model_id)
        ORDER BY c.correlation DESC
        LIMIT 1
    """).fetchone()

    # PSTH rates for that model at last epoch
    last_epoch = con.execute(
        "SELECT MAX(epoch) FROM rates WHERE model_id = ?", [best_single[0]]
    ).fetchone()[0]
    psth_rows = con.execute(
        "SELECT t, experiment, predicted FROM rates WHERE model_id=? AND epoch=? ORDER BY t",
        [best_single[0], last_epoch],
    ).fetchall()

    # r_dm for the joint model at joint_version, last epoch
    r_dm_joint = con.execute("""
        SELECT c.neuron, c.correlation
        FROM correlations c
        JOIN models m ON m.model_id = c.model_id
        WHERE len(m.neurons) > 1
          AND m.version = ?
          AND c.epoch = (SELECT MAX(c2.epoch) FROM correlations c2 WHERE c2.model_id = c.model_id)
        ORDER BY c.neuron
    """, [joint_version]).fetchall()

    # Single-neuron model IDs (bits/s rates are computed separately from each model's
    # own pws_convergence.json -- see single_neuron_rates -- rather than from the
    # single-M estimate in pws_timeseries, which is biased upward the same way the
    # joint model's single-M estimate is).
    single_neurons = [row[0] for row in con.execute(
        "SELECT neurons[1] FROM models WHERE len(neurons) = 1 ORDER BY neurons[1]"
    ).fetchall()]

    # Neuron name for title
    neuron_name = con.execute(
        "SELECT name FROM models WHERE model_id=?", [best_single[0]]
    ).fetchone()[0]

    con.close()
    return best_single, psth_rows, r_dm_joint, single_neurons, neuron_name


# ── Panel drawing ──────────────────────────────────────────────────────────────

def panel_psth(ax, psth_rows, neuron_name: str):
    t_idx  = np.array([r[0] for r in psth_rows])
    exp    = np.array([r[1] for r in psth_rows]) / DT   # spikes/s
    pred   = np.array([r[2] for r in psth_rows]) / DT
    t_sec  = t_idx * DT

    ax.plot(t_sec,  pred, color="tab:red", lw=0.8, label="model")
    ax.plot(t_sec, -exp,  color="black",  lw=0.8, label="experiment")
    ax.legend(fontsize=7, loc="center right", bbox_to_anchor=(-0.3, 0., 0.35, 1.0), frameon=False)
    ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:.0f} s"))

    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.yaxis.set_visible(False)


def panel_scatter(ax, r_dm_joint, r_dd_map, highlight_neuron: int | None = None):
    neurons  = [row[0] for row in r_dm_joint]
    rdm_vals = [row[1] for row in r_dm_joint]
    rdd_vals = [r_dd_map[n][0] for n in neurons]
    spk_vals = [r_dd_map[n][1] for n in neurons]

    sc = ax.scatter(
        rdd_vals, rdm_vals,
        c='gray',
        edgecolors="black", linewidths=0.4,
    )

    if highlight_neuron is not None and highlight_neuron in neurons:
        idx = neurons.index(highlight_neuron)
        ax.scatter(
            rdd_vals[idx], rdm_vals[idx],
            marker="*", s=140, color="tab:red", edgecolors="black", linewidths=0.5,
            zorder=5, label=f"neuron from\npanel (a)",
        )
        ax.legend(fontsize=7, loc="upper left", frameon=False)

    ax.axline((0, 0), slope=1, linestyle="--", color="black", lw=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("data-data correlation")
    ax.set_ylabel("model-data correlation")
    return sc


def panel_rates_scatter(ax, single_rates, cc_rate: float, joint_rate: float, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)

    sum_singles = sum(single_rates)
    _hw = 0.18  # half-width of indicator bars

    _col_joint = "#e8674c"   # shared colour for joint model and channel capacity
    _col_single = "#4c9be8"

    # Single neurons: jittered scatter at x=0
    jitter = rng.uniform(-0.15, 0.15, size=len(single_rates))
    ax.scatter(
        0 + jitter, single_rates,
        color=_col_single, edgecolors="black", linewidths=0.4,
        s=30, alpha=0.8, zorder=3, label=f"single neuron rates",
    )

    # Sum-of-singles indicator: horizontal dash at x=0
    ax.plot([-_hw, _hw], [sum_singles, sum_singles],
            color=_col_single, lw=2.5, solid_capstyle="round", zorder=4,
            label="sum single neurons")

    # Joint model point at x=1 (1/M -> 0 extrapolated lower bound)
    ax.scatter(
        1, joint_rate,
        color=_col_joint, edgecolors="black", linewidths=0.4,
        s=30, alpha=0.9, zorder=3, label="cooperative response",
    )

    # Channel capacity indicator: same style as sum-of-singles, placed over joint column
    ax.plot([1 - _hw, 1 + _hw], [cc_rate, cc_rate],
            color=_col_joint, lw=2.5, solid_capstyle="round", zorder=4,
            label="channel capacity")


    ax.set_xticks([])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("information rate (bit/s)")

    for spine in ["top", "left", "right"]:
        ax.spines[spine].set_visible(False)

    # Horizontal grid only
    ax.yaxis.grid(True, color="lightgray", lw=0.6, zorder=1)

    # Log scale: non-positive rates (estimator noise near zero) can't be shown and are
    # dropped by matplotlib; lower limit is set from the smallest positive plotted value.
    ax.set_yscale("log")
    ax.set_ylim(0.1, None)


def panel_spectrum(ax, opt_omega_0: float, opt_tau: float):
    f_sho, S_sho = sho_power_spectrum()
    f_opt, S_opt = sho_power_spectrum(opt_omega_0, opt_tau)

    mask_sho = f_sho > 0
    mask_opt = f_opt > 0
    ax.plot(f_sho[mask_sho], S_sho[mask_sho],
            color="black", lw=1.2, label="experimental stimulus", zorder=3)
    ax.plot(f_opt[mask_opt], S_opt[mask_opt],
            color="tab:green", lw=1.2, label="optimal stimulus", zorder=4)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("frequency $f$ (Hz)")
    ax.set_ylabel("power spectrum $S(f)$")
    ax.set_xlim(0.1, 50)
    ax.legend(fontsize=8)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db",     default="models.duckdb")
    parser.add_argument("--data",   default="data/barmovie0113extended.data")
    parser.add_argument(
        "--cc-grid-dir", default="experiments/neurons/joint_neurons/version_0/channel_capacity_grid",
        help="Directory of zeta_*_f0_*.json channel-capacity grid results "
             "(see channel_capacity_grid_figure.py)",
    )
    parser.add_argument(
        "--cc-sweep", default="experiments/neurons/joint_neurons/version_22/pws_generative_convergence_grid_optimum.json",
        help="M sweep at the grid optimum (channel-capacity-optimum-sweep); the capacity "
             "marker is its 1/M -> 0 extrapolated rate",
    )
    parser.add_argument(
        "--pws-convergence", default="experiments/neurons/joint_neurons/version_0/pws_convergence.json",
        help="pws_convergence.json for the joint model's 1/M -> 0 extrapolated lower bound "
             "(see pws_convergence_figure.py)",
    )
    parser.add_argument(
        "--joint-version", type=int, default=0,
        help="models.duckdb version of the joint model used for panel B's correlation "
             "scatter (must already be ingested via ingest_models.py)",
    )
    parser.add_argument(
        "--singles-dir", default="experiments/neurons",
        help="Directory containing neuron_<id>/version_0/pws_convergence.json for each "
             "single-neuron model (see single_neuron_rates)",
    )
    parser.add_argument("--out",    default="reports/figures/figure2.png")
    sensitivity = parser.add_mutually_exclusive_group()
    sensitivity.add_argument("--sensitivity-table", type=Path, help="Write the recorded-response sensitivity table")
    sensitivity.add_argument("--sensitivity-figure", type=Path, help="Plot the recorded-response sensitivity")
    args = parser.parse_args()

    # ── Load data ──────────────────────────────────────────────────────────────
    best_single, psth_rows, r_dm_joint, single_neurons, neuron_name = load_db_data(
        args.db, joint_version=args.joint_version
    )
    if args.sensitivity_table is not None:
        write_sensitivity_table(
            args.sensitivity_table, Path(args.pws_convergence), single_neurons, Path(args.singles_dir)
        )
        return
    if args.sensitivity_figure is not None:
        plot_sensitivity(
            args.sensitivity_figure, Path(args.pws_convergence), single_neurons, Path(args.singles_dir)
        )
        return
    single_rates = single_neuron_rates(single_neurons, Path(args.singles_dir))

    data_path = Path(args.data)
    all_joint_neurons = [row[0] for row in r_dm_joint]
    r_dd_map = _split_half_correlations(data_path, all_joint_neurons)

    from channel_capacity_grid_figure import load_grid

    zetas, f0s, rate_grid, _ = load_grid(Path(args.cc_grid_dir))
    best = np.unravel_index(np.nanargmax(rate_grid), rate_grid.shape)
    cc_rate = capacity_extrapolated_rate(Path(args.cc_sweep))
    opt_zeta, opt_f0 = zetas[best[1]], f0s[best[0]]
    opt_omega_0 = 2 * math.pi * opt_f0
    opt_tau = 1.0 / (2 * opt_zeta * opt_omega_0)

    joint_rate = pws_lower_bound_rate(Path(args.pws_convergence))

    # ── Figure layout ──────────────────────────────────────────────────────────
    width, height = setup_plot_style()
    fig = plt.figure(figsize=(width, height), layout="constrained")
    gs = gridspec.GridSpec(
        3, 3,
        figure=fig,
        width_ratios=[0.7, 0.4, 1.0],
        height_ratios=[0.05, 0.05, 1.0],
    )

    ax_psth       = fig.add_subplot(gs[:2, 0])
    ax_scatter    = fig.add_subplot(gs[2:, 0])
    ax_box_legend = fig.add_subplot(gs[:2, 1])
    ax_box        = fig.add_subplot(gs[2:, 1])
    ax_spec       = fig.add_subplot(gs[:, 2])

    # ── Panel labels ──────────────────────────────────────────────────────────
    for ax, label in [
        (ax_psth,       "a"),
        (ax_scatter,    "b"),
        (ax_box_legend, "c"),
        (ax_spec,       "d"),
    ]:
        x = 0.0
        if label == "c":
            x = -0.45
        ax.text(x, 1.01, label, transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="bottom", ha="left",
                fontfamily="Noto Sans")

    # ── Draw panels ───────────────────────────────────────────────────────────
    panel_psth(ax_psth, psth_rows, neuron_name)
    sc = panel_scatter(ax_scatter, r_dm_joint, r_dd_map, highlight_neuron=best_single[1])
    panel_rates_scatter(ax_box, single_rates, cc_rate, joint_rate)
    handles, labels = ax_box.get_legend_handles_labels()
    ax_box_legend.legend(handles, labels, loc="lower left", fontsize=8, frameon=False, ncols=1, bbox_to_anchor=(-0.5, -0.5, 1.0, 1.0))
    ax_box_legend.axis("off")
    panel_spectrum(ax_spec, opt_omega_0, opt_tau)

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    pdf_path = out_path.with_suffix(".pdf")
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {out_path} and {pdf_path}")


if __name__ == "__main__":
    main()
