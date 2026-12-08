"""Generate a train/validation nonlinear multi-factor dataset.

An AR(1) stimulus drives a NonlinearMultiFactorModel:

    x(t) = sum_j w_j ell exp(alpha_j s(t)) z_j(t) + sigma eps(t),    x(t) in R^d

The number of latent factors k is the number of values given to --alphas.

Usage example
-------------
    python scripts/generate_multi_factor_dataset.py \\
        -o data/multi_factor/multi_factor_d20_k3_N1000.h5 \\
        --n-train 1000 --d 20 --alphas 1.0 -1.0 0.5
"""

import argparse
import math
from pathlib import Path

import h5py
import torch

from ml_pws.data.ground_truth import save_stimulus, save_likelihood
from ml_pws.models.arma_stimulus import ARMAStimulus
from ml_pws.models.multi_factor_model import (
    NonlinearMultiFactorModel,
    orthogonal_loadings,
)


def main():
    parser = argparse.ArgumentParser(
        description="Generate a nonlinear multi-factor benchmark dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output .h5 file.")
    parser.add_argument("--n-train", type=int, default=1000, help="Number of training trials.")
    parser.add_argument("--n-val", type=int, default=1000, help="Number of validation trials.")
    parser.add_argument("--seq-len", type=int, default=100, help="Timesteps per trial.")
    parser.add_argument("--tau-s", type=float, default=50.0, help="Stimulus AR(1) timescale.")
    parser.add_argument("--noise-std", type=float, default=1.0, help="Stationary stimulus std.")
    parser.add_argument("--tau-z", type=float, default=3.0, help="Latent factor timescale.")
    parser.add_argument("--alphas", type=float, nargs="+", default=[1.0, -1.0, 0.5],
                        help="Stimulus dependence of each factor; their number sets k.")
    parser.add_argument("--ell", type=float, default=1.0, help="Gain amplitude.")
    parser.add_argument("--sigma", type=float, default=0.5, help="Idiosyncratic noise std.")
    parser.add_argument("--d", type=int, default=20, help="Observed dimensions per timestep.")
    parser.add_argument("--loading-norm", type=float, default=math.sqrt(2.0),
                        help="Length of each loading vector; sqrt(2) matches the d=2 model.")
    parser.add_argument("--loading-seed", type=int, default=0, help="Seed for the loadings.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Base random seed. Training uses it, validation uses seed+1.")
    args = parser.parse_args()

    rho_s = math.exp(-1.0 / args.tau_s)
    input_std = args.noise_std * math.sqrt(1.0 - rho_s ** 2)
    stimulus = ARMAStimulus.from_ar_coeffs([rho_s], noise_std=input_std)

    k = len(args.alphas)
    loadings = orthogonal_loadings(args.d, k, args.loading_norm, args.loading_seed)
    obs_model = NonlinearMultiFactorModel(
        tau_z=args.tau_z, alphas=args.alphas, ell=args.ell,
        sigma=args.sigma, loadings=loadings,
    )

    data = {}
    for split, n, seed in (("train", args.n_train, args.seed), ("val", args.n_val, args.seed + 1)):
        torch.manual_seed(seed)
        s, _ = stimulus.propagate(stimulus.initial_state(n), args.seq_len)  # (N, 1, T)
        x, _ = obs_model.simulate(s[:, 0, :])                               # (N, T, d)
        data[split] = (s, x.transpose(1, 2))                                # x: (N, d, T)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output, "w") as f:
        for split, (s, x) in data.items():
            f.create_dataset(f"{split}/s", data=s.numpy())
            f.create_dataset(f"{split}/x", data=x.numpy())

        save_stimulus(f, stimulus)
        save_likelihood(f, obs_model)
        for key in ("n_train", "n_val", "seq_len", "seed", "tau_s", "noise_std",
                    "tau_z", "ell", "sigma", "d", "loading_norm", "loading_seed"):
            f.attrs[key] = getattr(args, key)
        f.attrs["rho_s"] = rho_s
        f.attrs["k"] = k
        f.attrs["alphas"] = args.alphas

    print(f"Saved {args.n_train} training and {args.n_val} validation trials "
          f"(seq_len={args.seq_len}, d={args.d}, k={k}) to {args.output}")


if __name__ == "__main__":
    main()
