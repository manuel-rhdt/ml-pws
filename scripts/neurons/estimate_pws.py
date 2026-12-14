"""
Script to perform PWS (Path Weight Sampling) estimation on trained neuron models.

This script loads trained model files and computes mutual information estimates
using the PWS method with stochastic harmonic oscillator dynamics.

Supports MPI parallelization for processing multiple models in parallel.
Falls back to single-process execution if MPI is not available.
"""

import sys
import glob
import json
from pathlib import Path

import numpy as np
import torch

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


def get_device(device_arg: str | None = None):
    """Get the best available device (CUDA if available, else CPU)."""
    if device_arg:
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


from ml_pws.models.neuron_models import SpikeModel, StochasticHarmonicOscillator
from ml_pws.models.arma_stimulus import SpectralARStimulus
from ml_pws.mutual_information import pws_estimate, PoissonLikelihood
from ml_pws.mutual_information.rates import NATS_TO_BITS
from ml_pws.data.neuron_dataset import (
    load_train_val_datasets,
    collate_time_series,
    extend_intervals_left,
)

SAMPLE_RATE = 100.0  # Hz (10 ms timesteps)

# Number of real-history bins prepended to each PWS interval to warm up the model
# and SMC before scoring (see _prepare_pws_inputs / _serialize_pws_result). Must
# exceed the model's causal receptive field *and* the SMC forgetting time; verify
# per run that weight_cv has flattened before the scored boundary. Override via
# config["pws_warmup"] or --warmup. 0 reproduces the legacy silent-start estimate.
DEFAULT_PWS_WARMUP = 50

from ml_pws.run_metadata import load_run_metadata
from train_models import ModelSpec


def load_model(ckpt_path: Path, device: torch.device | None = None):
    """Load a trained SpikeModel from a checkpoint file.

    Args:
        ckpt_path: Path to the checkpoint file
        device: Device to load the model to (default: best available)
    """
    if device is None:
        device = get_device()

    model = SpikeModel.load_from_checkpoint(ckpt_path, map_location=device)
    model.eval()
    model.to(device)

    # # To speed up on GPU
    # model.net = torch.compile(model.net, fullgraph=True)

    return model


# Estimator defaults for runs driven purely from the command line. They match the
# values previously carried in experiments/neurons/config.json; override with --M/--N.
DEFAULT_M = 256
DEFAULT_N = 5000

# Populated from --checkpoint: (name, version) -> the exact checkpoint file named on
# the command line, so the run is pinned to that file rather than to whatever sorts
# first in the version directory.
_CHECKPOINT_FOR: dict[tuple[str, int], Path] = {}


def _find_checkpoint(spec: ModelSpec) -> Path | None:
    """Return the checkpoint path this spec was built from."""
    return _CHECKPOINT_FOR.get((spec.name, spec.version))


def _expand_checkpoints(patterns: list[str]) -> list[Path]:
    """Resolve --checkpoint values, which may be literal paths or glob patterns.

    Patterns are expanded here rather than by the shell so that a job can be
    submitted before the checkpoints exist -- the PBS chain submits the PWS job
    with an afterok dependency on training, at which point a shell- or
    make-expanded glob would resolve to nothing.
    """
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            paths.extend(Path(m) for m in matches)
        elif any(ch in pattern for ch in "*?["):
            print(f"Warning: pattern matched no checkpoints: {pattern}")
        else:
            paths.append(Path(pattern))  # literal path; fail later if missing
    # Dedupe while preserving order, in case patterns overlap.
    seen, unique = set(), []
    for p in paths:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def _spec_from_run_metadata(ckpt_path: Path) -> tuple[ModelSpec, dict]:
    """Build a ModelSpec and per-run config from a checkpoint's sidecar metadata.

    The checkpoint carries the architecture but only ``n_neurons`` -- a count, not
    the indices. Output channel *i* corresponds to a specific neuron, so guessing
    the list would yield a silently wrong estimate rather than an error; the
    indices come from the run's run_metadata.json instead.
    """
    meta = load_run_metadata(ckpt_path)
    model = meta["model"]
    spec = ModelSpec(
        neurons=list(meta["neurons"]),
        name=meta["name"],
        output_dir=Path(meta["output_dir"]),
        hidden_size=model["hidden_size"],
        num_layers=model["num_layers"],
        kernel_size=model["kernel_size"],
        model_type=model["model_type"],
        version=meta["version"],
    )
    config = {
        "dataset_path": meta["data"]["dataset_path"],
        "pws_cutoff": meta["data"]["pws_cutoff"],
    }
    return spec, config


def _reference_cumulative(arr: torch.Tensor, warmup: int) -> torch.Tensor:
    """Re-base a cumulative ``(N, seq_len)`` quantity to the warm-up boundary.

    Subtracts the value at the last warm-up bin (index ``warmup - 1``) and trims to
    the scored region, so the returned array starts at the boundary anchor (value
    0 at the first column) and its final column is the increment accumulated over
    the scored window. Referencing is per-trial (done before any mean/std over N),
    because each trajectory has its own warm-up history and boundary value.

    For log_conditional this yields ``log P(X_scored | S, warmup)``; for the SMC
    log_marginal it yields ``log P(X_scored | warmup)`` (the particle ensemble has
    been resampled onto stimulus paths consistent with the warm-up spikes, so this
    is the correctly conditioned marginal). Their difference is the warm-up-
    conditional MI increment. ``warmup <= 0`` is a no-op (legacy silent-start).
    """
    if warmup <= 0:
        return arr
    return arr[:, warmup - 1:] - arr[:, warmup - 1: warmup]


def _serialize_pws_result(result, t: torch.Tensor, warmup: int = 0) -> dict:
    """Convert a PWSResult to a JSON-serializable dict.

    When ``warmup > 0`` the cumulative log-likelihoods and MI are re-based to the
    warm-up boundary (see _reference_cumulative) and the time axis is trimmed and
    shifted so it starts at 0 at the scored boundary. The (block-level) diagnostics
    ``resamples`` and ``weight_cv`` are left at full length over warm-up + scored so
    the warm-up equilibration remains inspectable.
    """
    lc = _reference_cumulative(result.log_conditional, warmup)
    lm = _reference_cumulative(result.log_marginal, warmup)
    mi = lc - lm
    if warmup > 0:
        t = t[warmup - 1:] - t[warmup - 1]
    return {
        "t": t.tolist(),
        "warmup": warmup,
        "log_conditional": lc.mean(0).tolist(),
        "log_conditional_std": lc.std(0).tolist(),
        "log_marginal": lm.mean(0).tolist(),
        "log_marginal_std": lm.std(0).tolist(),
        "mutual_information": mi.mean(0).tolist(),
        "mutual_information_std": mi.std(0).tolist(),
        "resamples": result.metrics.resamples.tolist(),
        "weight_cv": result.metrics.weight_cv.mean(0).tolist(),
    }


DEFAULT_M_VALUES = [200, 300, 400, 500, 600, 700, 800, 900, 1000]


def _prepare_pws_inputs(spec: ModelSpec, config, device: torch.device, warmup: int = 0):
    """Load the model and recorded PWS dataset, and build the PWS operands.

    When ``warmup > 0`` each PWS interval is extended ``warmup`` bins to the left so
    the returned ``s_pws``/``x_pws`` carry real recorded history before the scored
    window. Running the estimator over these extended sequences primes the model's
    receptive field (numerator) and lets the SMC resample the stimulus particles
    onto paths consistent with the warm-up spikes (denominator); the boundary is
    then removed downstream by re-basing at bin index ``warmup`` (see
    _serialize_pws_result). The returned ``t`` spans the full warm-up + scored grid.

    Returns ``(ckpt_path, likelihood, stimulus_model, s_pws, x_pws, t)`` or
    ``None`` if the model has no checkpoint. Shared by the single-M
    (``process_model``) and M-sweep (``process_model_convergence``) paths.
    """
    ckpt_path = _find_checkpoint(spec)
    if ckpt_path is None:
        return None

    model = load_model(ckpt_path, device=device)

    _, _, pws_dataset = load_train_val_datasets(
        config["dataset_path"],
        spec.neurons,
        pws_cutoff=config["pws_cutoff"],
    )
    if warmup > 0:
        pws_dataset.intervals = extend_intervals_left(
            pws_dataset.intervals,
            warmup,
            pws_dataset.delta_t,
            min_time=pws_dataset.data["peak_times"][0],
        )
    t_pws, s_pws, x_pws = collate_time_series([sample for sample in pws_dataset])

    t = t_pws[0]  # (seq_len,) — time grid from the data (warm-up + scored)
    dt = float(t[1] - t[0])
    stimulus_model = StochasticHarmonicOscillator(dt=dt).to(device)
    likelihood = PoissonLikelihood(model.net)
    return ckpt_path, likelihood, stimulus_model, s_pws, x_pws, t


def process_model(spec: ModelSpec, config, device: torch.device):
    """Estimate MI from recorded neural data using StochasticHarmonicOscillator stimulus.

    Args:
        spec: Model specification (neuron IDs, output directory, version)
        config: Configuration dictionary with dataset_path, pws_cutoff, M parameters
        device: Device to run computations on
    """
    version_dir = spec.output_dir / f"version_{spec.version}"
    output_path = version_dir / "pws_estimate.json"

    if output_path.exists():
        print(f"Rank {get_rank()}: {spec.name} v{spec.version} results already exist, skipping")
        return

    warmup = int(config.get("pws_warmup", DEFAULT_PWS_WARMUP))
    prepared = _prepare_pws_inputs(spec, config, device, warmup=warmup)
    if prepared is None:
        return
    ckpt_path, likelihood, stimulus_model, s_pws, x_pws, t = prepared
    N = x_pws.shape[0]
    dt = float(t[1] - t[0])

    print(f"Rank {get_rank()}: Processing {spec.name} (warmup={warmup} bins)...")

    with torch.no_grad():
        result = pws_estimate(likelihood, stimulus_model, s_pws, x_pws, config["M"], batch_size=64)

    # Report the warm-up-conditional MI increment over the scored window.
    mi = _reference_cumulative(result.mutual_information, warmup)  # (N, scored_len)
    scored_t = t[warmup - 1:] - t[warmup - 1] if warmup > 0 else t
    results = {
        "neurons": spec.neurons,
        "checkpoint_path": str(ckpt_path),
        "N": N,
        "M": config["M"],
        "pws_cutoff": config["pws_cutoff"],
        "pws_warmup": warmup,
        "Time discretization dt (s)": dt,
        "Duration (s)": scored_t[-1].item(),
        "pws_result": _serialize_pws_result(result, t, warmup=warmup),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(results, f, indent=2)

    sem = mi.std(0)[-1] / np.sqrt(N)
    print(f"Rank {get_rank()}: {spec.name} completed. Final MI: {mi.mean(0)[-1].item():.4f} ± {sem:.4f}")


def process_model_convergence(spec: ModelSpec, config, m_values, device: torch.device):
    """Estimate MI at several particle counts M and write ``pws_convergence.json``.

    PWS is biased by ~1/M; the figure script (``pws_convergence_figure.py``)
    extrapolates these per-M curves to 1/M -> 0 to recover the unbiased MI.

    All ranks call this for the same model; the M values are split across ranks
    (``m_values[rank::size]``) and gathered on rank 0, which writes the JSON.
    """
    version_dir = spec.output_dir / f"version_{spec.version}"
    output_path = version_dir / "pws_convergence.json"
    rank, size = get_rank(), get_size()

    if output_path.exists():
        if rank == 0:
            print(f"Rank {rank}: {spec.name} v{spec.version} convergence results already exist, skipping")
        return

    warmup = int(config.get("pws_warmup", DEFAULT_PWS_WARMUP))
    prepared = _prepare_pws_inputs(spec, config, device, warmup=warmup)
    if prepared is None:
        return
    ckpt_path, likelihood, stimulus_model, s_pws, x_pws, t = prepared
    N = x_pws.shape[0]
    dt = float(t[1] - t[0])
    scored_t = t[warmup - 1:] - t[warmup - 1] if warmup > 0 else t

    # Peak SMC memory scales with (batch_size * M); pick batch_size so the product
    # stays within a budget known to fit (M=4000 at batch_size=64), letting large M
    # trade parallelism for memory instead of running out.  Overridable via config.
    budget = config.get("pws_batch_budget", 64 * 4000)

    local_m = sorted(m_values)[rank::size]
    local_results = {}
    with torch.no_grad():
        for M in local_m:
            batch_size = max(1, min(64, budget // M))
            print(f"Rank {rank}: {spec.name} PWS estimate for M={M} (N={N}, batch_size={batch_size}, warmup={warmup})...")
            result = pws_estimate(likelihood, stimulus_model, s_pws, x_pws, M, batch_size=batch_size)
            local_results[int(M)] = _serialize_pws_result(result, t, warmup=warmup)

    # Gather every rank's per-M dicts onto rank 0.
    if _comm is not None and size > 1:
        gathered = _comm.gather(local_results, root=0)
    else:
        gathered = [local_results]

    if rank == 0:
        merged = {}
        for d in gathered:
            merged.update(d)
        m_sorted = sorted(merged)
        results = {
            "neurons": spec.neurons,
            "name": spec.name,
            "checkpoint_path": str(ckpt_path),
            "N": N,
            "M_values": m_sorted,
            "pws_cutoff": config["pws_cutoff"],
            "pws_warmup": warmup,
            "Time discretization dt (s)": dt,
            "Duration (s)": scored_t[-1].item(),
            "results": {str(M): merged[M] for M in m_sorted},
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as f:
            json.dump(results, f, indent=2)
        print(f"Rank {rank}: {spec.name} convergence done ({len(m_sorted)} M values) -> {output_path}")


def process_model_generative(
    spec: ModelSpec, config, T: int, device: torch.device,
    cc_json_path: Path | None = None, stimulus_params: dict | None = None,
    output_path_override: Path | None = None, warmup: int = 0,
):
    """Estimate MI from synthetic data generated with a given stimulus.

    The stimulus is either read from cc_json_path (a channel_capacity.json's
    "optimal_stimulus", produced by channel_capacity.py) or passed directly via
    stimulus_params (same schema: band_centers_hz, zeta, band_powers, noise_std) —
    exactly one of the two must be given. Samples N stimulus trajectories, generates
    synthetic spikes via model.net.sample(), and estimates MI via pws_estimate().
    Results are written to output_path_override, or pws_generative_estimate.json by
    default.

    Mirrors ``process_model``'s warm-up handling: ``warmup`` extra bins are simulated
    before the scored window (in place of real prepended history) so the model's
    receptive field and the SMC marginal have burned in before scoring begins; the
    cumulative log-likelihoods are then re-based to the warm-up boundary (see
    ``_reference_cumulative``). ``warmup=0`` reproduces the legacy cold-start estimate.

    Args:
        spec: Model specification (same as used by process_model)
        config: Configuration dictionary with N, M parameters
        T: Scored sequence length for generative samples (excludes warmup)
        device: Device to run computations on
        cc_json_path: Path to channel_capacity.json containing the optimal stimulus parameters
        stimulus_params: Stimulus parameters directly, as an alternative to cc_json_path
        output_path_override: Explicit output path, overriding the per-model default
        warmup: Extra bins simulated and discarded before the scored window
    """
    version_dir = spec.output_dir / f"version_{spec.version}"
    output_path = output_path_override or version_dir / "pws_generative_estimate.json"

    if output_path.exists():
        print(f"Rank {get_rank()}: {spec.name} v{spec.version} generative results already exist, skipping")
        return

    if stimulus_params is not None:
        opt = stimulus_params
    else:
        if not cc_json_path.exists():
            print(f"Rank {get_rank()}: Warning: No channel_capacity.json at {cc_json_path}, skipping")
            return
        with open(cc_json_path) as f:
            opt = json.load(f)["optimal_stimulus"]

    ckpt_path = _find_checkpoint(spec)
    if ckpt_path is None:
        return

    print(f"Rank {get_rank()}: Generative PWS for {spec.name} v{spec.version}...")

    stimulus = SpectralARStimulus(
        band_centers_hz=opt["band_centers_hz"],
        sample_rate=SAMPLE_RATE,
        zeta_init=opt["zeta"],
        p_init=opt["band_powers"],
        noise_std=opt["noise_std"],
    ).to(device)
    stimulus.requires_grad_(False)

    model = load_model(ckpt_path, device=device)
    likelihood = PoissonLikelihood(model.net)

    N = config["N"]
    M = config["M"]
    T_total = T + warmup
    # See process_model_convergence: keep batch_size * M within a memory budget.
    budget = config.get("pws_batch_budget", 64 * 4000)
    batch_size = max(1, min(64, budget // M))
    with torch.no_grad():
        state = stimulus.initial_state(N, device=device)
        s, _ = stimulus.propagate(state, T_total)   # (N, 1, T_total)
        x = model.net.sample(s[:, 0, :])             # (N, n_neurons, T_total)
        result = pws_estimate(likelihood, stimulus, s, x, M=M, batch_size=batch_size)

    mi = _reference_cumulative(result.mutual_information, warmup)  # (N, T)
    t = torch.arange(T_total, dtype=torch.float32) / SAMPLE_RATE
    results = {
        "neurons": spec.neurons,
        "checkpoint_path": str(ckpt_path),
        "channel_capacity_path": str(cc_json_path) if cc_json_path else None,
        "N": N,
        "M": M,
        "T": T,
        "pws_warmup": warmup,
        "optimal_stimulus": opt,
        "pws_result": _serialize_pws_result(result, t, warmup=warmup),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(results, f, indent=2)

    sem = mi.std(0)[-1] / N**0.5
    print(
        f"Rank {get_rank()}: {spec.name} v{spec.version} generative done."
        f" Final MI: {mi.mean(0)[-1].item():.4f} ± {sem:.4f}"
    )


def process_model_generative_convergence(
    spec: ModelSpec, config, T: int, m_values, device: torch.device,
    cc_json_path: Path | None = None, stimulus_params: dict | None = None,
    output_path_override: Path | None = None, warmup: int = 0,
):
    """Generative-data M sweep at the channel-capacity optimum for 1/M -> 0 extrapolation.

    Like ``process_model_generative``, but evaluates several particle counts M on a
    *single shared* synthetic dataset (generated once from a fixed seed, so the same
    (s, x) is used at every M -- required for a valid 1/M extrapolation) and writes
    ``pws_generative_convergence.json`` in the same schema as ``pws_convergence.json``.
    The bias-corrected channel capacity is the 1/M -> 0 intercept of the MI at the
    final time step, also stored in the JSON.

    ``warmup`` extra bins are simulated before the scored window and discarded via
    ``_reference_cumulative``, mirroring ``process_model_convergence``'s real-data
    warm-up handling (see ``process_model_generative``). ``warmup=0`` reproduces the
    legacy cold-start estimate.

    The stimulus is either read from cc_json_path or passed directly via stimulus_params
    (see ``process_model_generative``) — exactly one of the two must be given.  Sweeps at
    a stimulus other than the capacity optimum need ``output_path_override`` so they do
    not collide with the capacity sweep's default file.

    All ranks generate the identical dataset (same seed) and split ``m_values`` across
    ranks (``m_values[rank::size]``); rank 0 gathers and writes.
    """
    version_dir = spec.output_dir / f"version_{spec.version}"
    output_path = output_path_override or version_dir / "pws_generative_convergence.json"
    rank, size = get_rank(), get_size()

    if output_path.exists():
        if rank == 0:
            print(f"Rank {rank}: {spec.name} v{spec.version} generative convergence exists, skipping")
        return

    if stimulus_params is not None:
        opt = stimulus_params
    else:
        if not cc_json_path.exists():
            if rank == 0:
                print(f"Rank {rank}: Warning: No channel_capacity.json at {cc_json_path}, skipping")
            return
        with open(cc_json_path) as f:
            opt = json.load(f)["optimal_stimulus"]

    ckpt_path = _find_checkpoint(spec)
    if ckpt_path is None:
        return

    stimulus = SpectralARStimulus(
        band_centers_hz=opt["band_centers_hz"], sample_rate=SAMPLE_RATE,
        zeta_init=opt["zeta"], p_init=opt["band_powers"], noise_std=opt["noise_std"],
    ).to(device)
    stimulus.requires_grad_(False)
    model = load_model(ckpt_path, device=device)
    likelihood = PoissonLikelihood(model.net)

    N = config["N"]
    seed = config.get("generative_seed", 1234)
    T_total = T + warmup
    # Generate one shared synthetic dataset identically on every rank so that all M are
    # evaluated on the same (s, x); otherwise the per-M points would not lie on a common
    # 1/M line.
    torch.manual_seed(seed)
    with torch.no_grad():
        state = stimulus.initial_state(N, device=device)
        s, _ = stimulus.propagate(state, T_total)   # (N, 1, T_total)
        x = model.net.sample(s[:, 0, :])             # (N, n_neurons, T_total)
    t = torch.arange(T_total, dtype=torch.float32) / SAMPLE_RATE  # (T_total,) matches mi columns

    # See process_model_convergence: keep batch_size * M within a memory budget.
    budget = config.get("pws_batch_budget", 64 * 4000)
    local_m = sorted(m_values)[rank::size]
    local_results = {}
    with torch.no_grad():
        for M in local_m:
            batch_size = max(1, min(64, budget // M))
            print(f"Rank {rank}: {spec.name} generative PWS for M={M} (N={N}, batch_size={batch_size})...")
            result = pws_estimate(likelihood, stimulus, s, x, M, batch_size=batch_size)
            local_results[int(M)] = _serialize_pws_result(result, t, warmup=warmup)

    if _comm is not None and size > 1:
        gathered = _comm.gather(local_results, root=0)
    else:
        gathered = [local_results]

    if rank == 0:
        merged = {}
        for d in gathered:
            merged.update(d)
        m_sorted = sorted(merged)
        scored_t = t[warmup - 1:] - t[warmup - 1] if warmup > 0 else t

        # Bias-corrected capacity = 1/M -> 0 intercept of the MI at the final time step.
        inv_M = 1.0 / np.array(m_sorted, dtype=float)
        mi_final = np.array([merged[M]["mutual_information"][-1] for M in m_sorted])
        sem_final = np.array(
            [merged[M]["mutual_information_std"][-1] for M in m_sorted]
        ) / np.sqrt(N)
        slope, intercept = np.polyfit(inv_M, mi_final, 1)

        results = {
            "neurons": spec.neurons,
            "name": spec.name,
            "checkpoint_path": str(ckpt_path),
            "channel_capacity_path": str(cc_json_path) if cc_json_path else None,
            "N": N,
            "M_values": m_sorted,
            "T": T,
            "pws_warmup": warmup,
            "Time discretization dt (s)": 1.0 / SAMPLE_RATE,
            "Duration (s)": float(scored_t[-1]),
            "optimal_stimulus": opt,
            "capacity_extrapolated": float(intercept),
            "capacity_extrapolated_std": float(np.median(sem_final)),
            "capacity_extrapolated_units": "nats",
            "capacity_extrapolated_rate_bits_per_s": float(intercept * NATS_TO_BITS / scored_t[-1]),
            "results": {str(M): merged[M] for M in m_sorted},
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as f:
            json.dump(results, f, indent=2)
        print(
            f"Rank {rank}: {spec.name} generative convergence done ({len(m_sorted)} M) "
            f"-> {output_path}\n"
            f"  Bias-corrected capacity at T={float(t[-1]):.2f}s: "
            f"{intercept:.4f} ± {np.median(sem_final):.4f} nats "
            f"(vs biased {mi_final[-1]:.4f} at M={m_sorted[-1]})"
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="PWS mutual information estimation for trained neuron models.")
    parser.add_argument(
        "--checkpoint",
        nargs="+",
        required=True,
        metavar="PATH_OR_GLOB",
        help="Checkpoint(s) to estimate from. Values may be literal paths or glob "
             "patterns; quote patterns so they are expanded at run time rather than "
             "by the shell, which lets a job be submitted before training finishes. "
             "Each checkpoint's neuron list and dataset are read from the "
             "run_metadata.json beside it (see backfill_run_metadata.py for older runs).",
    )
    parser.add_argument(
        "--mode",
        choices=["real", "generative", "convergence", "generative-convergence"],
        default="real",
        help="'real': estimate MI from recorded data (default); "
             "'generative': use optimal SpectralARStimulus from channel_capacity.json; "
             "'convergence': sweep --m-values on recorded data, writing pws_convergence.json; "
             "'generative-convergence': sweep --m-values on synthetic data at the channel-"
             "capacity optimum, writing pws_generative_convergence.json with the 1/M->0 capacity",
    )
    parser.add_argument(
        "--T",
        type=int,
        default=50,
        help="Sequence length for generative mode (default: 50)",
    )
    parser.add_argument(
        "--channel-capacity-json",
        type=Path,
        default=None,
        help="Path to channel_capacity.json with the optimal stimulus. Alternative to "
             "--zeta/--f0-hz; exactly one is required for --mode generative/generative-convergence",
    )
    parser.add_argument(
        "--zeta", type=float, nargs="+", default=None,
        help="Damping ratio per band. Alternative to --channel-capacity-json for "
             "--mode generative/generative-convergence (paired with --f0-hz)",
    )
    parser.add_argument(
        "--f0-hz", type=float, nargs="+", default=None,
        help="Center frequency in Hz per band (paired with --zeta)",
    )
    parser.add_argument(
        "--band-power", type=float, nargs="+", default=None,
        help="Band power per band, paired with --zeta (default: 1.0 for each band)",
    )
    parser.add_argument(
        "--noise-std", type=float, default=1.0,
        help="Stimulus noise std, used with --zeta (default: 1.0)",
    )
    parser.add_argument(
        "--N", type=int, default=None, help="Override config['N']",
    )
    parser.add_argument(
        "--M", type=int, default=None, help="Override config['M']",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Override the output path for --mode generative / generative-convergence "
             "(default: <model version dir>/pws_generative_estimate.json resp. "
             "pws_generative_convergence.json)",
    )
    parser.add_argument(
        "--m-values",
        type=int,
        nargs="+",
        default=None,
        help="Particle counts M for --mode convergence "
             "(default: config['M_values'] or 200..1000 step 100)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=None,
        help="Bins simulated/prepended before scoring and discarded via re-basing: real "
             "history for 'real'/'convergence' modes, extra simulated steps for "
             "'generative'/'generative-convergence' modes (default: config['pws_warmup'] "
             f"or {DEFAULT_PWS_WARMUP}). 0 reproduces the legacy cold/silent-start estimate.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device: 'cuda', 'cuda:1', 'cpu', ... (default: cuda if available, else cpu)",
    )
    args = parser.parse_args()

    if args.mode in ("generative", "generative-convergence"):
        if args.channel_capacity_json is None and args.zeta is None:
            parser.error(f"--mode {args.mode} requires --channel-capacity-json or --zeta/--f0-hz")
        if args.channel_capacity_json is not None and args.zeta is not None:
            parser.error("--channel-capacity-json and --zeta are mutually exclusive")
        if args.zeta is not None and args.f0_hz is None:
            parser.error("--f0-hz is required when --zeta is given")

    stimulus_params = None
    if args.zeta is not None:
        stimulus_params = {
            "band_centers_hz": args.f0_hz,
            "zeta": args.zeta,
            "band_powers": args.band_power or [1.0] * len(args.zeta),
            "noise_std": args.noise_std,
        }

    ckpt_paths = _expand_checkpoints(args.checkpoint)
    if not ckpt_paths:
        parser.error("--checkpoint matched no files")

    # Each checkpoint carries its own dataset and cutoff via its sidecar, so configs
    # are per-run; estimator settings come from the command line for all of them.
    runs: list[tuple[ModelSpec, dict]] = []
    for ckpt_path in ckpt_paths:
        spec, config = _spec_from_run_metadata(ckpt_path)
        config["pws_warmup"] = (
            args.warmup if args.warmup is not None else DEFAULT_PWS_WARMUP
        )
        config["N"] = args.N if args.N is not None else DEFAULT_N
        config["M"] = args.M if args.M is not None else DEFAULT_M
        _CHECKPOINT_FOR[(spec.name, spec.version)] = ckpt_path
        runs.append((spec, config))

    models = [spec for spec, _ in runs]
    config = runs[0][1]  # for the rank-0 parameter banner below

    rank = get_rank()
    size = get_size()

    m_values = (
        args.m_values or DEFAULT_M_VALUES
        if args.mode in ("convergence", "generative-convergence")
        else None
    )

    device = get_device(args.device)
    warmup = int(config.get("pws_warmup", DEFAULT_PWS_WARMUP))

    if rank == 0:
        print(f"PyTorch version: {torch.__version__}")
        print(f"Device: {device}")
        if device.type == "cuda":
            print(f"CUDA device: {torch.cuda.get_device_name(device)}")
            print(f"CUDA memory: {torch.cuda.get_device_properties(device).total_memory / 1e9:.1f} GB")
        else:
            print(f"Intra-op threads: {torch.get_num_threads()}")
            print(f"Inter-op threads: {torch.get_num_interop_threads()}")
            print(f"MKL available: {torch.backends.mkl.is_available()}")
            print(f"OpenMP available: {torch.has_openmp}")

        if _has_mpi:
            print(f"Starting PWS estimation ({args.mode} mode) with {size} MPI processes")
        else:
            print(f"Starting PWS estimation ({args.mode} mode, single process)")
        print(f"Total models: {len(models)}")
        if args.mode == "real":
            print(f"Parameters: M={config['M']}, pws_cutoff={config['pws_cutoff']}, warmup={warmup}")
        elif args.mode == "generative":
            print(f"Parameters: N={config['N']}, M={config['M']}, T={args.T}, warmup={warmup}")
        else:
            print(f"Parameters: M_values={m_values}, pws_cutoff={config['pws_cutoff']}, warmup={warmup}")

    if args.mode in ("convergence", "generative-convergence"):
        # Every rank handles every model; the M values are split across ranks
        # inside the sweep, so do not stride models.
        for spec, run_config in runs:
            if args.mode == "convergence":
                process_model_convergence(spec, run_config, m_values, device)
            else:
                process_model_generative_convergence(
                    spec, run_config, args.T, m_values, device,
                    cc_json_path=args.channel_capacity_json, stimulus_params=stimulus_params,
                    output_path_override=args.output, warmup=warmup,
                )
    else:
        for spec, run_config in runs[rank::size]:
            if args.mode == "generative":
                process_model_generative(
                    spec, run_config, args.T, device,
                    cc_json_path=args.channel_capacity_json, stimulus_params=stimulus_params,
                    output_path_override=args.output, warmup=warmup,
                )
            else:
                process_model(spec, run_config, device)

    barrier()

    if rank == 0:
        print("All PWS estimations completed!")
