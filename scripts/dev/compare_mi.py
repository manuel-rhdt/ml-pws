#!/usr/bin/env python3
"""Summarise channel-capacity optimisation results across neurons.

For each neuron_* directory in an experiment directory, reads:
  - optimization_results.csv : per-iteration pole params and MI estimates
  - power_spectrum.csv       : optimized power spectrum S(f)

Reports the best (max) MI found per neuron and summary statistics across neurons.

With --plot, also saves a figure of the individual optimized power spectra
overlaid with the experimental SHO spectrum.

Usage:
    python compare_mi.py <experiment_dir> [--plot output.pdf]

Example:
    python compare_mi.py experiments/channel_capacity_20260215 --plot spectra.pdf
"""

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np


# ── Constants (must match channel_capacity.py) ─────────────────────────────────
TAU = 50e-3       # 50 ms
OMEGA_0 = 9.42    # rad/s (~1.5 Hz)
SAMPLE_RATE = 100.0


def sho_power_spectrum(n_freqs: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Return (freq_hz, S) for the normalized SHO power spectrum."""
    import scipy.signal
    import scipy.integrate

    dt = 1.0 / SAMPLE_RATE
    # Exact discrete-time poles of the SHO
    import torch
    A = torch.tensor([[0.0, 1.0], [-(OMEGA_0**2), -1 / TAU]])
    Phi = torch.matrix_exp(A * dt)
    poles = torch.linalg.eigvals(Phi).numpy()

    system = scipy.signal.dlti([], poles, 1, dt=dt)
    omega, h = system.freqresp(n=n_freqs)
    S = np.abs(h) ** 2
    power = scipy.integrate.quad(lambda w: np.abs(system.freqresp([w])[1][0]) ** 2, 0, np.pi)[0] / np.pi
    freq_hz = omega / (2 * np.pi) * SAMPLE_RATE
    return freq_hz, S / power


def extract_mi_array(pws_path: Path) -> list[float]:
    """Extract the mean mutual_information time series from pws_estimate.json.

    The file is too large to parse as a whole, so we locate the array via
    bracket matching and extract numbers with a regex.
    """
    content = pws_path.read_text()
    idx = content.find('"mutual_information"')
    if idx == -1:
        raise ValueError(f"No 'mutual_information' key in {pws_path}")
    arr_start = content.index('[', idx)
    depth = 0
    for i, c in enumerate(content[arr_start:]):
        if c == '[':
            depth += 1
        elif c == ']':
            depth -= 1
            if depth == 0:
                arr_end = arr_start + i + 1
                break
    return [float(x) for x in re.findall(r'[\d.eE+\-]+', content[arr_start:arr_end])]


def load_version(version_dir: Path, T: int) -> dict | None:
    """Load comparison data for one model version. Returns None if files are missing."""
    cc_path = version_dir / "channel_capacity.json"
    pws_path = version_dir / "pws_estimate.json"
    spectrum_path = version_dir / "channel_capacity" / "power_spectrum.csv"

    if not cc_path.exists() or not pws_path.exists():
        return None

    content = cc_path.read_text()
    m = re.search(r'"best_mi_nats":\s*([\d.eE+\-]+)', content)
    if not m:
        return None
    opt_mi = float(m.group(1))

    mi_arr = extract_mi_array(pws_path)
    if T > len(mi_arr):
        raise ValueError(
            f"{pws_path}: requested T={T} but MI array has only {len(mi_arr)} steps"
        )

    exp_mi = mi_arr[T - 1]  # index T-1 = MI accumulated over T time steps

    spectrum = None
    if spectrum_path.exists():
        data = np.loadtxt(spectrum_path, delimiter=",", skiprows=1)
        spectrum = {"freq_hz": data[:, 0], "S": data[:, 1]}

    return {
        "version": version_dir.name,
        "exp_mi_nats": exp_mi,
        "exp_mi_bits": exp_mi / math.log(2),
        "opt_mi_nats": opt_mi,
        "opt_mi_bits": opt_mi / math.log(2),
        "ratio": opt_mi / exp_mi,
        "increase_pct": (opt_mi - exp_mi) / exp_mi * 100,
        "increase_bits": (opt_mi - exp_mi) / math.log(2),
        "spectrum": spectrum,
    }


def plot_spectra(results: list[dict], output_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cycler import cycler

    plt.style.use("seaborn-v0_8-paper")
    plt.rcParams.update({
        "font.family": "Noto Sans",
        "mathtext.fontset": "stixsans",
        "font.size": 8,
        "axes.unicode_minus": False,
    })

    with_spectra = [r for r in results if r["spectrum"] is not None]
    if not with_spectra:
        print("Warning: no power_spectrum.csv files found, skipping plot.", file=sys.stderr)
        return

    # SHO (experimental) spectrum
    f_sho, S_sho = sho_power_spectrum()
    # Only keep positive frequencies above 0.1 Hz
    mask = f_sho > 0.1
    f_sho, S_sho = f_sho[mask], S_sho[mask]

    # Prop cycle: 4 colors and 3 line styles cycling independently
    # (LCM = 12 unique combinations before repeating).
    colors = ["#0077BB", "#EE7733", "#009988", "#CC3311"]
    linestyles = [
        (0, (4, 1.5)),                 # dashed
        (0, (1, 1.2)),                 # dotted
        (0, (4, 1.5, 1, 1.5)),         # dash-dot
    ]
    n_cycle = len(colors) * len(linestyles)
    prop_cycle = cycler(
        color=[colors[i % len(colors)] for i in range(n_cycle)],
        linestyle=[linestyles[i % len(linestyles)] for i in range(n_cycle)],
    )

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(510 / 72, 450 / 72), sharex=True
    )
    ax_top.set_prop_cycle(prop_cycle)
    ax_bot.set_prop_cycle(prop_cycle)

    for r in with_spectra:
        s = r["spectrum"]
        mask = s["freq_hz"] > 0.1
        f, S = s["freq_hz"][mask], s["S"][mask]
        ax_top.plot(f, S, linewidth=1.0, zorder=2, label=r["version"])
        ax_bot.plot(f, f * S, linewidth=1.0, zorder=2, label=r["version"])

    # SHO
    ax_top.plot(f_sho, S_sho, color="black", linewidth=1.5, linestyle="-",
                zorder=5, label="Experimental (SHO)")
    ax_bot.plot(f_sho, f_sho * S_sho, color="black", linewidth=1.5,
                linestyle="-", zorder=5, label="Experimental (SHO)")

    for ax in (ax_top, ax_bot):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.1, SAMPLE_RATE / 2)
        ax.grid(True, which="both", alpha=0.3)

    ax_top.set_ylabel("$S(f)$ (normalized)")
    ax_bot.set_ylabel("$f \\, S(f)$")
    ax_bot.set_xlabel("Frequency (Hz)")
    ax_top.legend(frameon=False, fontsize=7)

    fig.tight_layout()
    for suffix in [".pdf", ".png"]:
        p = output_path.with_suffix(suffix)
        fig.savefig(p, dpi=150)
        print(f"Saved {p}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment_dir", type=Path, help="Directory containing version_* subdirectories")
    parser.add_argument("--T", type=int, default=50, help="Sequence length to compare at (default: 50)")
    parser.add_argument("--plot", type=Path, metavar="OUTPUT",
                        help="Save power-spectrum figure to this path (extensions .pdf and .png are written)")
    args = parser.parse_args()

    experiment_dir = args.experiment_dir
    if not experiment_dir.exists():
        print(f"Error: {experiment_dir} does not exist", file=sys.stderr)
        sys.exit(1)

    version_dirs = sorted(experiment_dir.glob("version_*"))
    if not version_dirs:
        print(f"Error: no version_* directories found in {experiment_dir}", file=sys.stderr)
        sys.exit(1)

    results = []
    for vdir in version_dirs:
        try:
            r = load_version(vdir, args.T)
        except Exception as e:
            print(f"Warning: skipping {vdir.name}: {e}", file=sys.stderr)
            continue
        if r is None:
            print(f"Warning: skipping {vdir.name}: missing channel_capacity.json or pws_estimate.json",
                  file=sys.stderr)
            continue
        results.append(r)

    if not results:
        print("No valid versions found.", file=sys.stderr)
        sys.exit(1)

    # Per-version table
    header = f"{'Version':<12}  {'Exp MI (bits)':>14}  {'Opt MI (bits)':>14}  {'Ratio':>7}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['version']:<12}  {r['exp_mi_bits']:>14.3f}  {r['opt_mi_bits']:>14.3f}  "
              f"{r['ratio']:>7.2f}x")

    # Summary statistics
    exp_bits = np.array([r["exp_mi_bits"]  for r in results])
    opt_bits = np.array([r["opt_mi_bits"]  for r in results])
    ratios   = np.array([r["ratio"]        for r in results])
    incs     = np.array([r["increase_pct"] for r in results])
    inc_bits = np.array([r["increase_bits"] for r in results])

    print()
    print(f"T = {args.T} time steps ({args.T * 0.01:.2f} s at dt=10 ms)")
    print(f"Exp MI  (SHO):   {exp_bits.mean():.3f} ± {exp_bits.std():.3f} bits")
    print(f"Opt MI  (best):  {opt_bits.mean():.3f} ± {opt_bits.std():.3f} bits")
    print(f"Ratio (opt/exp): {ratios.mean():.2f}x ± {ratios.std():.2f}x")
    print(f"Increase:        {incs.mean():.1f}% ± {incs.std():.1f}%  ({inc_bits.mean():.3f} ± {inc_bits.std():.3f} bits)")

    if args.plot:
        plot_spectra(results, args.plot)


if __name__ == "__main__":
    main()
