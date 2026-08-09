#!/usr/bin/env python
"""
Diagnostic: isolate the REINFORCE gradient and measure its SNR.

Key test: compute the gradient K times at the SAME theta with different samples,
then measure mean vs std of the gradient vector. True SNR = ||mean|| / std.

Also runs short optimization loops for each condition to see if MI trends up or down.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml_pws.models.neuron_models import SpikeModel, ConditionalSpikeCNN
from ml_pws.mutual_information import pws_estimate, PoissonLikelihood
from ml_pws.models.arma_stimulus import SpectralARStimulus

SAMPLE_RATE = 100.0

CKPT = str(sorted(
    Path("experiments/neurons/neuron_0").glob("*/checkpoints/*.ckpt"),
    key=lambda p: float(p.stem.split("val_loss=")[1].split("-")[0])
)[0])


def make_stimulus(n_bands, zeta_init, seed):
    torch.manual_seed(seed)
    band_centers = np.geomspace(1.0, 10.0, n_bands).tolist()
    return SpectralARStimulus(
        band_centers_hz=band_centers,
        sample_rate=SAMPLE_RATE,
        zeta_init=zeta_init,
        noise_std=1.0,
    )


def compute_gradient(stimulus, spike_model, likelihood, N, M, T, use_direct, use_reinforce, seed=None):
    """Compute gradient for one batch without updating parameters."""
    if seed is not None:
        torch.manual_seed(seed)

    stimulus.zero_grad()

    with torch.no_grad():
        state = stimulus.initial_state(N)
        s, _ = stimulus.propagate(state, T)
        x = spike_model.net.sample(s[:, 0, :])

    log_p_s = stimulus.log_prob(s)

    result = pws_estimate(
        likelihood, stimulus, s, x, M=M,
        batch_size=min(N, 64),
        accumulate_block_grads=use_direct,
    )
    mi = result.mutual_information[:, -1].detach()

    if use_reinforce:
        baseline = mi.mean()
        loss = -((mi - baseline) * log_p_s).mean()
        loss.backward()

    gz = stimulus.log_zeta_raw.grad.clone().detach() if stimulus.log_zeta_raw.grad is not None else torch.zeros_like(stimulus.log_zeta_raw)
    gp = stimulus.log_p_raw.grad.clone().detach() if stimulus.log_p_raw.grad is not None else torch.zeros_like(stimulus.log_p_raw)
    return torch.cat([gz, gp]), mi.mean().item()


def measure_snr(label, stimulus, spike_model, likelihood, N, M, T, use_direct, use_reinforce, K=20):
    """Compute gradient K times at fixed theta, report signal-to-noise."""
    grads = []
    mis = []
    for k in range(K):
        g, mi = compute_gradient(stimulus, spike_model, likelihood, N, M, T,
                                  use_direct, use_reinforce, seed=k)
        grads.append(g)
        mis.append(mi)

    G = torch.stack(grads)  # (K, d)
    mean_g = G.mean(0)      # (d,)
    std_g  = G.std(0)       # (d,)

    signal = mean_g.norm().item()
    noise  = std_g.norm().item()
    snr    = signal / (noise + 1e-12)

    # Also measure cosine similarity between pairs of independent estimates
    cosines = []
    for i in range(K - 1):
        c = torch.nn.functional.cosine_similarity(G[i].unsqueeze(0), G[i+1].unsqueeze(0)).item()
        cosines.append(c)

    print(f"\n{'='*60}")
    print(f"  Condition: {label}  (K={K} repeats at fixed theta)")
    print(f"{'='*60}")
    print(f"  MI: mean={np.mean(mis):.4f}  std={np.std(mis):.4f}")
    print(f"  Gradient (combined dim={mean_g.shape[0]}):")
    print(f"    ||mean grad||  = {signal:.5f}   ← signal")
    print(f"    ||std  grad||  = {noise:.5f}   ← noise")
    print(f"    SNR            = {snr:.3f}   (>1 = useful signal)")
    print(f"  Cosine sim between independent estimates: mean={np.mean(cosines):.3f}  std={np.std(cosines):.3f}")
    print(f"    (cosine > 0 → gradient points consistently; ≈ 0 → dominated by noise)")
    return snr


def run_optimization(label, spike_model, likelihood, N, M, T, n_bands, lr, n_steps, seed,
                     use_direct, use_reinforce):
    """Short optimization run to see if MI trends up or down."""
    stimulus = make_stimulus(n_bands, 1.0, seed)
    optimizer = torch.optim.Adam(stimulus.parameters(), lr=lr)
    mi_history = []

    for step in range(n_steps):
        optimizer.zero_grad()
        with torch.no_grad():
            state = stimulus.initial_state(N)
            s, _ = stimulus.propagate(state, T)
            x = spike_model.net.sample(s[:, 0, :])

        log_p_s = stimulus.log_prob(s)
        result = pws_estimate(
            likelihood, stimulus, s, x, M=M,
            batch_size=min(N, 64),
            accumulate_block_grads=use_direct,
        )
        mi = result.mutual_information[:, -1].detach()

        if use_reinforce:
            baseline = mi.mean()
            loss = -((mi - baseline) * log_p_s).mean()
            loss.backward()

        torch.nn.utils.clip_grad_norm_(stimulus.parameters(), max_norm=1.0)
        optimizer.step()
        mi_history.append(mi.mean().item())

    mi = np.array(mi_history)
    n2 = n_steps // 2
    delta = mi[n2:].mean() - mi[:n2].mean()
    # Simple linear trend
    steps = np.arange(n_steps)
    slope = np.polyfit(steps, mi, 1)[0]

    print(f"\n  Optimization ({label}, {n_steps} steps):")
    print(f"    MI: mean={mi.mean():.4f}  std={mi.std():.4f}  Δ(2nd-1st half)={delta:+.4f}")
    print(f"    Linear trend (slope): {slope:+.5f} nats/step", end="")
    print(f"  ← {'RISING ✓' if slope > 0 else 'FLAT/FALLING ✗'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N",       type=int,   default=1024)
    parser.add_argument("--M",       type=int,   default=64)
    parser.add_argument("--T",       type=int,   default=50)
    parser.add_argument("--n-bands", type=int,   default=4)
    parser.add_argument("--lr",      type=float, default=3e-3)
    parser.add_argument("--n-steps", type=int,   default=60)
    parser.add_argument("--K",       type=int,   default=20,
                        help="Repeats per condition for SNR measurement")
    parser.add_argument("--seed",    type=int,   default=1234)
    parser.add_argument("--ckpt",    type=str,   default=CKPT)
    args = parser.parse_args()

    print(f"Loading model from {args.ckpt}")
    spike_model = SpikeModel.load_from_checkpoint(args.ckpt)
    spike_model.eval()
    likelihood = PoissonLikelihood(spike_model.net)

    print(f"\nN={args.N}  M={args.M}  T={args.T}  n_bands={args.n_bands}  lr={args.lr}")
    print(f"SNR repeats K={args.K}  Optimization steps={args.n_steps}")

    # Fixed stimulus for SNR measurement
    stimulus_fixed = make_stimulus(args.n_bands, 1.0, args.seed)

    print("\n\n--- SECTION 1: SNR at fixed theta (K independent gradient estimates) ---")
    for label, use_direct, use_reinforce in [
        ("reinforce_only", False, True),
        ("direct_only",    True,  False),
        ("combined",       True,  True),
    ]:
        measure_snr(label, stimulus_fixed, spike_model, likelihood,
                    N=args.N, M=args.M, T=args.T,
                    use_direct=use_direct, use_reinforce=use_reinforce,
                    K=args.K)

    print("\n\n--- SECTION 2: Short optimization runs (does MI rise?) ---")
    for label, use_direct, use_reinforce in [
        ("reinforce_only", False, True),
        ("direct_only",    True,  False),
        ("combined",       True,  True),
    ]:
        run_optimization(label, spike_model, likelihood,
                         N=args.N, M=args.M, T=args.T,
                         n_bands=args.n_bands, lr=args.lr,
                         n_steps=args.n_steps, seed=args.seed,
                         use_direct=use_direct, use_reinforce=use_reinforce)


if __name__ == "__main__":
    main()
