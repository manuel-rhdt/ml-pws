"""
Generate per-neuron figures from the DuckDB database.

Produces:
  - reports/figures/neurons/<name>.png       per-neuron MI over time
  - reports/figures/neurons/rates_histogram.png  single vs combined info rate
  - reports/figures/neurons/correlation_scatter.png  r_dd vs r_dm scatter

Usage:
    python scripts/neurons/neuron_figures.py [--db models.duckdb] [--out reports/figures/neurons]
                                             [--data data/barmovie0113extended.data]
"""

import argparse
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np

from ml_pws.mutual_information.rates import rate_at_duration


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


def _split_half_correlations(
    dataset_path: Path, neurons: list[int], delta_t: int = 100
) -> dict[int, tuple[float, float]]:
    """Load raw data and compute split-half r_dd and total spike count per neuron."""
    import scipy.io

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
        result[neuron] = (_pearson_r(psth1, psth2), float(psth1.sum()))

    return result


def info_rate(t: np.ndarray, mi: np.ndarray) -> float:
    """Information rate in bit/s: I(T)/T at the end of the grid (shared ratio estimator)."""
    return rate_at_duration(t, mi, float(np.asarray(t)[-1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db",   default="models.duckdb",                    help="DuckDB file")
    parser.add_argument("--out",  default="reports/figures/neurons",           help="Output directory")
    parser.add_argument("--data", default="data/barmovie0113extended.data",    help="Raw .data file for split-half r_dd")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(args.db, read_only=True)

    data = con.execute("""
        SELECT m.name, m.version,
               pt.t,
               pt.mutual_information      / ln(2)  AS mi_bits,
               pt.mutual_information_std  / ln(2) / sqrt(pe.N) AS sem_bits
        FROM pws_timeseries pt
        JOIN pws_estimates pe ON pe.model_id = pt.model_id
        JOIN models        m  ON m.model_id  = pt.model_id
        ORDER BY m.name, m.version, pt.t
    """).fetchall()

    rates = con.execute("""
        WITH last_row AS (
            SELECT model_id, mutual_information / ln(2) AS mi_last, t AS t_last
            FROM (
                SELECT model_id, t, mutual_information,
                       ROW_NUMBER() OVER (PARTITION BY model_id ORDER BY t DESC) AS rn
                FROM pws_timeseries
            )
            WHERE rn = 1
        ),
        start_row AS (
            SELECT model_id, mutual_information / ln(2) AS mi_start, t AS t_start
            FROM (
                SELECT model_id, t, mutual_information,
                       ROW_NUMBER() OVER (PARTITION BY model_id ORDER BY t) AS rn
                FROM pws_timeseries
                WHERE t >= 0.5
            )
            WHERE rn = 1
        )
        SELECT
            len(m.neurons) AS n_neurons,
            (l.mi_last - s.mi_start) / (l.t_last - s.t_start) AS rate
        FROM last_row l
        JOIN start_row s ON s.model_id = l.model_id
        JOIN models    m ON m.model_id  = l.model_id
    """).fetchall()

    # correlation scatter per epoch: r_dd vs r_dm, single-neuron and joint model
    r_dm_single_all = con.execute("""
        SELECT c.epoch, m.neurons[1] AS neuron, c.correlation AS r_dm
        FROM correlations c
        JOIN models m ON m.model_id = c.model_id
        WHERE len(m.neurons) = 1
        ORDER BY c.epoch, neuron
    """).fetchall()

    r_dm_joint_all = con.execute("""
        SELECT c.epoch, c.neuron, c.correlation AS r_dm
        FROM correlations c
        JOIN models m ON m.model_id = c.model_id
        WHERE len(m.neurons) > 1
        ORDER BY c.epoch, c.neuron
    """).fetchall()

    con.close()

    data_path = Path(args.data)
    if r_dm_single_all and data_path.exists():
        all_neurons = list(
            {row[1] for row in r_dm_single_all} | {row[1] for row in r_dm_joint_all}
        )
        r_dd_map = _split_half_correlations(data_path, all_neurons)

        # group by epoch
        from itertools import groupby

        def _by_epoch(rows):
            return {
                epoch: list(group)
                for epoch, group in groupby(rows, key=lambda r: r[0])
            }

        single_by_epoch = _by_epoch(r_dm_single_all)
        joint_by_epoch  = _by_epoch(r_dm_joint_all)

        def _scatter_data(rows):
            ns   = [row[1] for row in rows]
            rdms = [row[2] for row in rows]
            rdds = [r_dd_map[n][0] for n in ns]
            spks = [r_dd_map[n][1] for n in ns]
            return rdds, rdms, spks

        all_spk = [r_dd_map[n][1] for n in all_neurons]
        vmax = max(all_spk)

        scatter_dir = out_dir / "correlation_scatter"
        scatter_dir.mkdir(exist_ok=True)

        epochs = sorted(single_by_epoch.keys())
        for epoch in epochs:
            rdd_s, rdm_s, spk_s = _scatter_data(single_by_epoch[epoch])
            rdd_j, rdm_j, spk_j = _scatter_data(joint_by_epoch.get(epoch, []))

            fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
            fig.suptitle(f"Epoch {epoch}")
            panels = [(axes[0], rdd_s, rdm_s, spk_s, "Single-neuron models")]
            if rdd_j:
                panels.append((axes[1], rdd_j, rdm_j, spk_j, "Joint model"))
            for ax, rdd, rdm, spk, title in panels:
                sc = ax.scatter(rdd, rdm, c=spk, edgecolors="black", vmin=0, vmax=vmax, cmap="Greys")
                ax.axline((0, 0), slope=1, linestyle="--", color="black")
                ax.set_xlim(0, 1)
                ax.set_ylim(-0.05, 1.0)
                ax.grid(True)
                ax.set_xlabel("data-data correlation")
                ax.set_title(title)
            axes[0].set_ylabel("model-data correlation")
            fig.colorbar(sc, ax=axes[-1], label="number of spikes")
            scatter_path = scatter_dir / f"epoch={epoch}.png"
            fig.savefig(scatter_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved {scatter_path}")
    else:
        print("Skipping correlation scatter: no data or raw file not found")

    single   = [r for n, r in rates if n == 1]
    combined = [r for n, r in rates if n > 1]

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot([single, combined],
               labels=[f"Single neuron\n(n={len(single)})", f"Combined model\n(n={len(combined)})"])
    ax.set_ylabel("Information rate (bit/s)")
    ax.grid(True, axis="y")
    hist_path = out_dir / "rates_histogram.png"
    fig.savefig(hist_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {hist_path}")

    # Group by neuron name
    by_name: dict[str, list] = {}
    for name, version, t, mi_bits, sem_bits in data:
        by_name.setdefault(name, {}).setdefault(version, ([], [], []))
        by_name[name][version][0].append(t)
        by_name[name][version][1].append(mi_bits)
        by_name[name][version][2].append(sem_bits)

    for name, versions in by_name.items():
        fig, ax = plt.subplots(figsize=(7, 4))
        for version, (t_list, mi_list, sem_list) in sorted(versions.items()):
            t       = np.array(t_list,   dtype=np.float32)
            mi_bits = np.array(mi_list,  dtype=np.float32)
            sem_bits = np.array(sem_list, dtype=np.float32)
            color = ax.plot(t, mi_bits, label=f"v{version} — {info_rate(t, mi_bits):.1f} bit/s")[0].get_color()
            ax.fill_between(t, mi_bits - 2 * sem_bits, mi_bits + 2 * sem_bits, alpha=0.2, color=color)

        ax.set_xlim(0, 2)
        ax.set_ylim(0, 20)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Mutual information (bits)")
        ax.set_title(name)
        ax.legend(fontsize=7)
        ax.grid(True)

        path = out_dir / f"{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
