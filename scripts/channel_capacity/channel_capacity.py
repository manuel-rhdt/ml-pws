#!/usr/bin/env python
# coding: utf-8

import json
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "neurons"))

import numpy as np
import scipy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch

from ml_pws.models.neuron_models import SpikeModel, ConditionalSpikeCNN, FactorizedSpikeCNN
from ml_pws.mutual_information import pws_estimate, PoissonLikelihood
from ml_pws.models.arma_stimulus import SpectralARStimulus

# Optional MPI support - fall back to single process if not available
try:
    from mpi4py import MPI

    _comm = MPI.COMM_WORLD
    _rank = _comm.Get_rank()
    _size = _comm.Get_size()
    _has_mpi = _size > 1  # Only use MPI if actually running with multiple processes
except ImportError:
    _comm = None
    _rank = 0
    _size = 1
    _has_mpi = False


def get_rank():
    """Get current MPI rank (0 if MPI not available)."""
    return _rank


def get_size():
    """Get total number of MPI processes (1 if MPI not available)."""
    return _size


def barrier():
    """MPI barrier (no-op if MPI not available)."""
    if _has_mpi and _comm is not None:
        _comm.Barrier()


from train_models import ModelSpec

log = logging.getLogger(__name__)


def get_device(device_arg: str | None = None) -> torch.device:
    """Resolve the compute device: explicit --device, else CUDA if available."""
    if device_arg:
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    """CPU numpy view of a tensor (works for CUDA tensors too)."""
    return t.detach().cpu().numpy()


TAU = 50e-3  # 50 ms
OMEGA_0 = 9.42  # rad/s, corresponding to 1.5 Hz
SAMPLE_RATE = 100.0  # 10 ms sampling interval


def sho_poles(dt: float = 1 / SAMPLE_RATE):
    """
    Returns the poles of the discrete-time system obtained by exact discretization of the Stochastic Harmonic Oscillator.

    :param dt: Sample time interval in seconds (default: 0.01 for 100 Hz sampling rate)
    :type dt: float
    """
    A = torch.tensor(
        [[0.0, 1.0], [-(OMEGA_0**2), -1 / TAU]],
        dtype=torch.float32,
    )
    Phi = torch.matrix_exp(A * dt)
    return torch.linalg.eigvals(Phi)


def normalized_power_spectrum_from_poles(
    poles: torch.Tensor, n_freqs: int = 512, dt: float = 1 / SAMPLE_RATE
):
    system = scipy.signal.dlti([], _to_numpy(poles), 1, dt=dt)

    def spectrum(omega):
        _, h = system.freqresp(omega)
        return np.abs(h) ** 2

    omega, h = system.freqresp(n=n_freqs)
    S = np.abs(h) ** 2
    power = scipy.integrate.quad(spectrum, 0, np.pi)[0] / np.pi
    return omega, S / power






def plot_poles(
    poles: torch.Tensor,
    dt: float = 1e-2,
    ax: plt.Axes = None,
    label: str = None,
    color: str = None,
    show_frequencies: bool = True,
) -> plt.Axes:
    """
    Plot poles in the complex z-plane.

    Stability region: all poles inside the unit circle.

    Args:
        poles    :         (p,) tensor of comlex poles [a_1, ..., a_p]
        dt:                sampling interval in seconds (for frequency annotation)
        ax:                existing axes to plot into (creates new figure if None)
        label:             legend label for this set of poles
        color:             pole color (defaults to tab blue)
        show_frequencies:  annotate poles with their frequencies in Hz
    """

    # ── Figure setup ────────────────────────────────────────────────────────
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6), facecolor="#0f0f0f")
        ax.set_facecolor("#0f0f0f")
        ax.tick_params(colors="#888888")
        ax.spines[:].set_color("#333333")

    c = color or "#4a9eff"

    # ── Unit circle ──────────────────────────────────────────────────────────
    theta = np.linspace(0, 2 * np.pi, 512)
    ax.plot(np.cos(theta), np.sin(theta), color="#444444", linewidth=1.0, zorder=1)

    # ── Axes lines ───────────────────────────────────────────────────────────
    ax.axhline(0, color="#333333", linewidth=0.8, zorder=1)
    ax.axvline(0, color="#333333", linewidth=0.8, zorder=1)

    # ── Stability shading ────────────────────────────────────────────────────
    circle_fill = plt.Circle((0, 0), 1.0, color="#1a2a1a", zorder=0)
    ax.add_patch(circle_fill)

    # ── Constant-radius rings (visual guide) ─────────────────────────────────
    for r in [0.25, 0.5, 0.75]:
        ring = plt.Circle(
            (0, 0),
            r,
            fill=False,
            color="#222222",
            linewidth=0.5,
            linestyle="--",
            zorder=1,
        )
        ax.add_patch(ring)

    # ── Frequency grid lines ─────────────────────────────────────────────────
    # Lines from origin to unit circle at notable discrete frequencies
    if show_frequencies:
        nyquist_hz = 0.5 / dt
        for freq_hz in [5, 10, 20, 50]:
            if freq_hz < nyquist_hz:
                omega = 2 * np.pi * freq_hz * dt  # normalized frequency in (0, pi)
                ax.plot(
                    [0, np.cos(omega)],
                    [0, np.sin(omega)],
                    color="#2a2a2a",
                    linewidth=0.5,
                    zorder=1,
                )
                ax.plot(
                    [0, np.cos(-omega)],
                    [0, np.sin(-omega)],
                    color="#2a2a2a",
                    linewidth=0.5,
                    zorder=1,
                )
                ax.annotate(
                    f"{freq_hz}Hz",
                    xy=(1.08 * np.cos(omega), 1.08 * np.sin(omega)),
                    fontsize=7,
                    color="#555555",
                    ha="center",
                    va="center",
                )

    # ── Plot poles ───────────────────────────────────────────────────────────
    radii = np.abs(poles)

    # Color poles by proximity to unit circle (closer = more saturated red)
    for pole in poles:
        r = np.abs(pole)
        ax.plot(
            pole.real,
            pole.imag,
            "x",
            markersize=10,
            markeredgewidth=2,
            color=c,
            label=label,
            zorder=4,
        )
        label = None  # only label the first pole

        # Dashed line from origin to pole
        ax.plot(
            [0, pole.real], [0, pole.imag], color=c, linewidth=0.6, alpha=0.3, zorder=2
        )

        # Annotate with frequency and radius
        if show_frequencies:
            freq_hz = np.abs(np.angle(pole)) / (2 * np.pi * dt)
            ax.annotate(
                f"r={r:.3f}\n{freq_hz:.1f}Hz",
                xy=(pole.real, pole.imag),
                xytext=(
                    pole.real + 0.08 * np.sign(pole.real + 1e-9),
                    pole.imag + 0.08 * np.sign(pole.imag + 1e-9),
                ),
                fontsize=7,
                color="#aaaaaa",
                arrowprops=dict(arrowstyle="-", color="#444444", lw=0.5),
                zorder=5,
            )

    # ── Decorations ──────────────────────────────────────────────────────────
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.set_xlabel("Re(z)", color="#888888", fontsize=10)
    ax.set_ylabel("Im(z)", color="#888888", fontsize=10)
    ax.set_title("Pole-Zero Plot (z-plane)", color="#cccccc", fontsize=12, pad=12)

    # Stability/instability label
    ax.text(
        0.0,
        -1.22,
        "stable region",
        ha="center",
        va="center",
        fontsize=8,
        color="#2a5c2a",
        style="italic",
    )

    if any(radii >= 1.0):
        ax.text(
            0.0,
            1.22,
            "⚠ unstable pole(s)",
            ha="center",
            va="center",
            fontsize=8,
            color="#cc4444",
            style="italic",
        )

    plt.tight_layout()
    return ax



def run_gradient_optimization(args, spike_model, likelihood):
    """Gradient descent over the spectral band powers and bandwidths of the stimulus.

    Uses SpectralARStimulus: the stimulus is a sum of K independent AR(2) resonators,
    one per frequency band.  Learnable parameters are log-band-powers (log_p_raw,
    constrained to sum to noise_std² via softmax) and pole radii (r_raw, via sigmoid).

    Gradient decomposition:
      ∇_θ E[MI]  ≈  E[MI · ∇_θ log p_θ(s)]        (REINFORCE / score function)
                 +  E[∂MI/∂θ | x fixed]             (direct, via reparameterised s
                                                      and differentiable PF weights)

    Surrogate loss:  −( MI.detach() * log_p_s  +  MI ).mean()
    """
    torch.manual_seed(args.seed)

    # Freeze the neural network — we optimise the stimulus model, not the likelihood.
    spike_model.requires_grad_(False)

    # ── Initialise stimulus model ─────────────────────────────────────────────
    # Log-spaced band centres from 1 Hz to 10 Hz.
    device = get_device(args.device)
    band_centers = np.geomspace(1.0, 10.0, args.n_bands).tolist()
    stimulus = SpectralARStimulus(
        band_centers_hz=band_centers,
        sample_rate=SAMPLE_RATE,
        zeta_init=args.zeta_init,
        noise_std=1.0,
        optimize_freqs=True,
    ).to(device)

    optimizer = torch.optim.Adam(stimulus.parameters(), lr=args.lr)

    mi_history       = []
    mi_traces        = []  # per-step (T,) mean MI over N
    ess_blocks       = []  # per-step (n_blocks,) mean ESS over N
    mi_var_list      = []  # Var_N[MI]  — drives REINFORCE noise
    weight_var_list  = []  # Var_N[(MI − b) · log p_s]  — noise in the loss term
    gnorm_zeta_list  = []  # ‖∇ log_zeta_raw‖ after backward
    gnorm_p_list     = []  # ‖∇ log_p_raw‖ after backward
    gnorm_omega0_list = []  # ‖∇ log_omega0_raw‖ after backward
    band_powers_list = []  # (n_bands,) band powers after optimizer step
    zeta_list        = []  # (n_bands,) damping ratios after optimizer step
    f0_hz_list       = []  # (n_bands,) center frequencies in Hz after optimizer step

    log.info(
        "Gradient optimisation: lr=%.4f, n_steps=%d, N=%d, M=%d, T=%d, n_bands=%d",
        args.lr, args.n_steps, args.N, args.M, args.T, args.n_bands,
    )
    log.info("Band centres (Hz): %s", [f"{f:.1f}" for f in band_centers])

    for step in range(args.n_steps):
        optimizer.zero_grad()

        # 1. Sample stimulus — fixed sample, no gradient through s itself.
        with torch.no_grad():
            state = stimulus.initial_state(args.N, device=device)
            s, _ = stimulus.propagate(state, args.T)  # (N, 1, T)
            x = spike_model.net.sample(s[:, 0, :])         # (N, n_neurons, T)

        # 2. Score function: log p_θ(s) with s as a fixed tensor.
        log_p_s = stimulus.log_prob(s)  # (N,)

        # 3. MI estimate with accumulated block gradients.
        result = pws_estimate(
            likelihood, stimulus, s, x, M=args.M,
            batch_size=min(args.N, args.batch_size),
            accumulate_block_grads=True,
        )
        mi = result.mutual_information[:, -1]  # (N,) — detached

        mi_traces.append(_to_numpy(result.mutual_information.mean(0)))  # (T,)
        ess_blocks.append(_to_numpy(result.metrics.ess.mean(0)))        # (n_blocks,)

        # 4. REINFORCE (score × reward); direct gradient already accumulated above.
        # Subtract the per-step mean MI as a baseline: E[(MI - b) ∇log p] = E[MI ∇log p]
        # because E[∇log p] = 0 under any valid distribution, but the variance is
        # reduced from Var[MI · ∇log p] to Var[(MI - E[MI]) · ∇log p].
        mi_baseline = mi.mean().detach()
        w = mi - mi_baseline                              # (N,) detached
        loss = -(w * log_p_s).mean()

        mi_var_list.append(mi.var().item())
        weight_var_list.append((w * log_p_s.detach()).var().item())

        loss.backward()
        gnorm_zeta_list.append(stimulus.log_zeta_raw.grad.norm().item())
        gnorm_p_list.append(stimulus.log_p_raw.grad.norm().item())
        gnorm_omega0_list.append(stimulus.log_omega0_raw.grad.norm().item())
        torch.nn.utils.clip_grad_norm_(stimulus.parameters(), max_norm=1.0)
        optimizer.step()

        mi_est = mi.mean().item()
        mi_history.append(mi_est)
        powers = _to_numpy(stimulus.band_powers)
        zeta   = _to_numpy(stimulus.zeta)
        f0_hz  = _to_numpy(stimulus.omega0 / (2 * math.pi))
        band_powers_list.append(powers.tolist())
        zeta_list.append(zeta.tolist())
        f0_hz_list.append(f0_hz.tolist())
        if step % 10 == 0:
            log.info(
                "[%d/%d] MI=%.4f nats  band_powers=%s  zeta=%s  f0_hz=%s",
                step, args.n_steps, mi_est,
                np.round(powers, 3), np.round(zeta, 3), np.round(f0_hz, 2),
            )

    best_mi = max(mi_history)
    log.info("Best MI estimate: %.4f nats (%.4f bits)", best_mi, best_mi / math.log(2))
    grad_diag = dict(mi_var=mi_var_list, weight_var=weight_var_list,
                     gnorm_log_zeta_raw=gnorm_zeta_list, gnorm_log_p_raw=gnorm_p_list,
                     gnorm_log_omega0_raw=gnorm_omega0_list,
                     band_powers=band_powers_list, zeta=zeta_list, f0_hz=f0_hz_list)
    return stimulus, mi_history, mi_traces, ess_blocks, grad_diag


def run_gp_optimization(args, spike_model, likelihood):
    """Gaussian-process (Bayesian) optimisation over SpectralARStimulus parameters.

    Uses the same SpectralARStimulus parameterisation as gradient optimisation:
    K independent AR(2) resonators with learnable damping ratios and center
    frequencies.

    GP search space (2K dimensions):
        zeta_k ∈ (eps, 10)   — damping ratio for resonator k
        f0_k   ∈ (0.5, 25)   — center frequency in Hz for resonator k
    """
    from skopt import gp_minimize

    device = get_device(args.device)
    eps = 1e-2
    bounds = (
        [(eps, 10.0)] * args.n_bands +      # damping ratios
        [(0.5, 25.0)] * args.n_bands         # center frequencies in Hz
    )

    eval_count = 0
    mi_traces        = []  # per-eval (T,) mean MI over N
    ess_blocks       = []  # per-eval (n_blocks,) mean ESS over N
    mi_var_list      = []  # per-eval Var_N[MI] at the final timestep
    band_powers_list = []  # per-eval (n_bands,) normalized band powers
    f0_hz_list       = []  # per-eval (n_bands,) center frequencies in Hz

    def estimate_mi_loss(params):
        nonlocal eval_count
        eval_count += 1
        params = np.array(params)
        zeta_vals = params[:args.n_bands]
        f0_hz_vals = params[args.n_bands:]

        arma_stimulus = SpectralARStimulus(
            band_centers_hz=f0_hz_vals.tolist(),
            sample_rate=SAMPLE_RATE,
            zeta_init=zeta_vals.tolist(),
            noise_std=1.0,
        ).to(device)

        state = arma_stimulus.initial_state(args.N, device=device)
        s, _ = arma_stimulus.propagate(state, args.T)
        x = spike_model.net.sample(s[:, 0, :])

        result = pws_estimate(
            likelihood, arma_stimulus, s, x, M=args.M,
            batch_size=min(args.N, args.batch_size),
        )
        mi = result.mutual_information[:, -1]
        mi_est = mi.mean().item()
        mi_traces.append(_to_numpy(result.mutual_information.mean(0)))  # (T,)
        ess_blocks.append(_to_numpy(result.metrics.ess.mean(0)))        # (n_blocks,)
        mi_var_list.append(mi.var().item())
        powers = _to_numpy(arma_stimulus.band_powers)
        band_powers_list.append(powers.tolist())
        f0_hz_list.append(f0_hz_vals.tolist())
        log.info(
            "[%d/%d] MI=%.4f nats  zeta=%s  f0_hz=%s  band_powers=%s",
            eval_count, args.n_calls, mi_est,
            np.round(zeta_vals, 3), np.round(f0_hz_vals, 2), np.round(powers, 3),
        )
        return -mi_est

    log.info(
        "GP optimisation: n_bands=%d, N=%d, M=%d, T=%d, n_calls=%d, n_random_starts=%d",
        args.n_bands, args.N, args.M, args.T, args.n_calls, args.n_random_starts,
    )

    with torch.no_grad():
        res = gp_minimize(
            estimate_mi_loss,
            bounds,
            acq_func="EI",
            n_calls=args.n_calls,
            n_random_starts=args.n_random_starts,
            noise=0.3**2,
            random_state=args.seed,
        )

    best_params = np.array(res.x)
    best_zeta  = best_params[:args.n_bands]
    best_f0_hz = best_params[args.n_bands:]
    best_arma = SpectralARStimulus(
        band_centers_hz=best_f0_hz.tolist(),
        sample_rate=SAMPLE_RATE,
        zeta_init=best_zeta.tolist(),
        noise_std=1.0,
    )
    best_mi = -res.fun

    log.info("Best zeta: %s", np.round(best_zeta, 4))
    log.info("Best f0_hz: %s", np.round(best_f0_hz, 2))
    log.info("Best band_powers: %s", np.round(_to_numpy(best_arma.band_powers), 4))
    log.info("Best MI estimate: %.4f nats (%.4f bits)", best_mi, best_mi / math.log(2))
    return best_arma, res, best_mi, mi_traces, ess_blocks, mi_var_list, band_powers_list, f0_hz_list


def _save_pws_diagnostics(output_dir, mi_traces, ess_blocks, grad_diag, resample_interval=5):
    """Write pws_diagnostics.json with per-evaluation MI traces, ESS, and gradient diagnostics.

    Schema:
      resample_interval  int           — steps between SMC resampling events
      mi_traces          (n_evals, T)  — mean MI over N at each t
      ess_blocks         (n_evals, B)  — mean ESS over N at each SMC block
      mi_var             (n_evals,)    — Var_N[MI] at the final timestep
      weight_var         (n_evals,)    — Var_N[(MI−b)·log p_s]
      gnorm_log_zeta_raw (n_evals,)    — ‖∇ log_zeta_raw‖ after backward  [grad only]
      gnorm_log_p_raw    (n_evals,)    — ‖∇ log_p_raw‖ after backward  [grad only]
    """
    data = {
        "resample_interval": resample_interval,
        "mi_traces":  [t.tolist() for t in mi_traces],
        "ess_blocks": [b.tolist() for b in ess_blocks],
        **grad_diag,
    }
    with open(output_dir / "pws_diagnostics.json", "w") as f:
        json.dump(data, f)


def process_model(spec: ModelSpec, args):
    """Process a single model: run channel capacity optimization and save results.

    Args:
        spec: Model specification (same format as used by estimate_pws.py)
        args: Parsed arguments with optimization parameters
    """
    version_dir = spec.output_dir / f"version_{spec.version}"
    ckpt_dir = version_dir / "checkpoints"
    output_dir = version_dir / "channel_capacity"
    output_path = version_dir / "channel_capacity.json"

    # Check if output already exists (skip if present)
    if output_path.exists():
        print(f"Rank {get_rank()}: {spec.name} v{spec.version} results already exist, skipping")
        return

    # Check if model exists
    ckpt_paths = sorted(ckpt_dir.glob("*.ckpt"))
    if not ckpt_paths:
        print(f"Rank {get_rank()}: Warning: No checkpoint found in {ckpt_dir}, skipping")
        return
    ckpt_path = ckpt_paths[0]

    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load model ────────────────────────────────────────────────────────────
    log.info("Rank %d: Processing %s v%d from %s", get_rank(), spec.name, spec.version, ckpt_path)
    device = get_device(args.device)
    spike_model = SpikeModel.load_from_checkpoint(ckpt_path, map_location=device)
    spike_model.to(device)
    spike_model.eval()
    assert isinstance(spike_model.net, (ConditionalSpikeCNN, FactorizedSpikeCNN))
    likelihood = PoissonLikelihood(spike_model.net)

    # ── Set up input model and optimization ───────────────────────────────────
    import polars as pl

    if args.method == "grad":
        best_arma, mi_history, mi_traces, ess_blocks, grad_diag = run_gradient_optimization(args, spike_model, likelihood)
        best_mi = max(mi_history)

        # ── Save gradient optimization results as CSV ─────────────────────────
        columns = {"step": list(range(len(mi_history))), "mi_nats": mi_history, "mi_var": grad_diag["mi_var"]}
        for i in range(args.n_bands):
            columns[f"band_power_{i}"] = [p[i] for p in grad_diag["band_powers"]]
        for i in range(args.n_bands):
            columns[f"zeta_{i}"] = [z[i] for z in grad_diag["zeta"]]
        for i in range(args.n_bands):
            columns[f"f0_hz_{i}"] = [f[i] for f in grad_diag["f0_hz"]]
        df = pl.DataFrame(columns)
        csv_path = output_dir / "optimization_results.csv"
        df.write_csv(csv_path)
        log.info("Optimization results saved to %s", csv_path)

        # ── Plot convergence ──────────────────────────────────────────────────
        mi_arr = np.array(mi_history)
        mi_sem = np.sqrt(np.array(grad_diag["mi_var"]) / args.N)
        fig, ax = plt.subplots()
        ax.plot(mi_arr, label="MI")
        ax.fill_between(range(len(mi_arr)), mi_arr - mi_sem, mi_arr + mi_sem, alpha=0.3, label="±SEM")
        ax.set_xlabel("Step")
        ax.set_ylabel("MI (nats)")
        ax.set_title("Gradient optimisation convergence")
        ax.legend()
        fig.savefig(str(output_dir / "convergence.pdf"), dpi=150)
        plt.close(fig)

    else:
        best_arma, res, best_mi, mi_traces, ess_blocks, mi_var_list, band_powers_list, f0_hz_list_gp = run_gp_optimization(args, spike_model, likelihood)
        grad_diag = {"mi_var": mi_var_list}

        # ── Save GP optimization results as CSV ───────────────────────────────
        columns = {}
        for i in range(args.n_bands):
            columns[f"zeta_{i}"] = [p[i] for p in res.x_iters]
        for i in range(args.n_bands):
            columns[f"f0_hz_{i}"] = [p[args.n_bands + i] for p in res.x_iters]
        for i in range(args.n_bands):
            columns[f"band_power_{i}"] = [p[i] for p in band_powers_list]
        columns["mi_nats"] = [-v for v in res.func_vals]
        columns["mi_var"] = mi_var_list
        df = pl.DataFrame(columns)
        csv_path = output_dir / "optimization_results.csv"
        df.write_csv(csv_path)
        log.info("Optimization results saved to %s", csv_path)

        # ── Plot convergence ──────────────────────────────────────────────────
        mi_arr = -np.asarray(res.func_vals, dtype=float)
        mi_sem = np.sqrt(np.array(mi_var_list) / args.N)
        fig, ax = plt.subplots()
        ax.plot(mi_arr, label="MI")
        ax.fill_between(range(len(mi_arr)), mi_arr - mi_sem, mi_arr + mi_sem, alpha=0.3, label="±SEM")
        ax.set_xlabel("Evaluation")
        ax.set_ylabel("MI (nats)")
        ax.set_title("GP optimisation convergence")
        ax.legend()
        fig.savefig(str(output_dir / "convergence.pdf"), dpi=150)
        plt.close(fig)

    _save_pws_diagnostics(output_dir, mi_traces, ess_blocks, grad_diag)
    log.info("PWS diagnostics saved to %s", output_dir / "pws_diagnostics.json")

    log.info("Rank %d: Best MI estimate: %.4f nats (%.4f bits)", get_rank(), best_mi, best_mi / math.log(2))
    log.info("Poles: %s", _to_numpy(best_arma.poles()))

    # ── Plot poles ────────────────────────────────────────────────────────────
    best_poles = best_arma.poles().detach()
    ax = plot_poles(best_poles, dt=1 / SAMPLE_RATE)
    ax.figure.savefig(str(output_dir / "poles.pdf"), dpi=150)
    plt.close(ax.figure)

    ax = plot_poles(_to_numpy(sho_poles()), dt=1 / SAMPLE_RATE)
    ax.figure.savefig(str(output_dir / "poles_sho.pdf"), dpi=150)
    plt.close(ax.figure)

    # ── Optimized power spectrum ──────────────────────────────────────────────
    # psd() returns S(ω) with (1/π)∫₀^π S dω = σ² = 1 by construction
    # (same convention as normalized_power_spectrum_from_poles).  No further
    # normalization needed: applying trapz-normalization would rescale to
    # ∫ S df_hz = 1, implying σ² = 2/fs ≈ 0.02 — wrong and incomparable to SHO.
    freqs_t, S_t = best_arma.psd(n_freqs=2048)
    f_opt = _to_numpy(freqs_t * SAMPLE_RATE)
    S_opt = _to_numpy(S_t)

    pl.DataFrame({"freq_hz": f_opt, "S": S_opt}).write_csv(
        output_dir / "power_spectrum.csv"
    )
    log.info("Power spectrum saved to %s", output_dir / "power_spectrum.csv")

    # ── Plot spectra ──────────────────────────────────────────────────────────
    w_sho, S_sho = normalized_power_spectrum_from_poles(sho_poles(), 2048)
    f_sho = w_sho / (2 * math.pi) * SAMPLE_RATE
    spectra = [("Optimized", (f_opt, S_opt)), ("Experiment", (f_sho, S_sho))]

    fig, (ax1, ax2) = plt.subplots(2)
    for label, (f, S) in spectra:
        ax1.plot(f, S, label=label)
        ax2.plot(f, S * f, label=label)

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_ylabel("S(f)")
    ax1.legend()
    ax1.grid()

    ax2.set_xscale("log")
    ax2.set_xlabel("$f$ (Hz)")
    ax2.set_ylabel("$f\\cdot S(f)$")
    ax2.grid()
    fig.savefig(str(output_dir / "spectra.pdf"), dpi=150)
    plt.close(fig)

    log.info("Plots saved to %s", output_dir)

    # ── Save summary JSON (used as completion marker) ─────────────────────────
    with output_path.open("w") as f:
        json.dump({
            "checkpoint_path": str(ckpt_path),
            "method": args.method,
            "N": args.N,
            "M": args.M,
            "T": args.T,
            "dt": 1 / SAMPLE_RATE,
            "seed": args.seed,
            "best_mi_nats": best_mi,
            "best_mi_bits": best_mi / math.log(2),
            "best_poles": [[p.real, p.imag] for p in best_arma.poles().detach().tolist()],
            "optimal_stimulus": {
                "band_centers_hz": (best_arma.omega0 / (2 * math.pi)).detach().tolist(),
                "zeta": best_arma.zeta.detach().tolist(),
                "band_powers": best_arma.band_powers.detach().tolist(),
                "noise_std": float(best_arma.noise_std.item()),
            },
        }, f, indent=2)

    print(f"Rank {get_rank()}: {spec.name} v{spec.version} completed. Best MI: {best_mi:.4f} nats ({best_mi / math.log(2):.4f} bits)")


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    import argparse

    parser = argparse.ArgumentParser(
        description="Estimate channel capacity of pre-trained neuron models via Bayesian optimization."
    )
    parser.add_argument(
        "config",
        type=Path,
        help="JSON config file (same format as used by estimate_pws.py)",
    )
    parser.add_argument(
        "--N",
        type=int,
        default=4096,
        help="Number of MI estimation samples (default: 4096)",
    )
    parser.add_argument(
        "--M", type=int, default=64, help="Number of marginal samples (default: 64)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Trials processed in parallel during SMC. Peak memory scales with "
        "batch_size x M, so lower this when raising M (default: 16)",
    )
    parser.add_argument(
        "--T", type=int, default=50, help="Sequence length (default: 50)"
    )
    parser.add_argument(
        "--n-calls",
        type=int,
        default=50,
        help="Number of GP optimization evaluations (default: 50)",
    )
    parser.add_argument(
        "--n-random-starts",
        type=int,
        default=8,
        help="Number of random initialization points (default: 8)",
    )
    parser.add_argument(
        "--seed", type=int, default=1234, help="Random seed (default: 1234)"
    )
    parser.add_argument(
        "--method",
        type=str,
        default="gp",
        choices=["gp", "grad"],
        help="Optimization method: 'gp' (Gaussian process) or 'grad' (gradient descent, default: gp)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate for gradient descent (default: 1e-3)",
    )
    parser.add_argument(
        "--n-bands",
        type=int,
        default=1,
        help="Number of spectral bands / AR(2) resonators (used by both methods, default: 1)",
    )
    parser.add_argument(
        "--zeta-init",
        type=float,
        default=1.0,
        help="Initial damping ratio for each SHO resonator (default: 1.0, critically damped)",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=200,
        help="Number of gradient descent steps (default: 200)",
    )
    parser.add_argument(
        "--model-filter",
        type=str,
        default=None,
        help="Only process models whose name contains this substring (e.g. 'neurons_range')",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device: 'cuda', 'cuda:1', 'cpu', ... (default: cuda if available, else cpu)",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)

    rank = get_rank()
    size = get_size()

    models = []
    for spec in config["models"]:
        spec["output_dir"] = Path(spec["output_dir"])
        models.append(ModelSpec(**spec))

    if args.model_filter:
        models = [m for m in models if args.model_filter in m.name]

    local_models = models[rank::size]

    if rank == 0:
        if _has_mpi:
            print(f"Starting channel capacity estimation with {size} MPI processes")
        else:
            print("Starting channel capacity estimation (single process, MPI not available)")
        if args.model_filter:
            print(f"Model filter: '{args.model_filter}' ({len(models)} models matched)")
        print(f"Total models: {len(models)}")
        print(f"Method: {args.method}, N={args.N}, M={args.M}, T={args.T}")
        dev = get_device(args.device)
        print(f"Device: {dev}")
        if dev.type == "cuda":
            print(f"CUDA device: {torch.cuda.get_device_name(dev)}")
            print(f"CUDA memory: {torch.cuda.get_device_properties(dev).total_memory / 1e9:.1f} GB")

    for spec in local_models:
        process_model(spec, args)

    barrier()

    if rank == 0:
        print("All channel capacity estimations completed!")


if __name__ == "__main__":
    main()
