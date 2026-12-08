"""Generate a multi-factor dataset with a vector stimulus and correlated log-gains.

    s_i(t)  independent AR(1), stationary variances lambda_i
    u(t)  = A s(t)                      A orthogonal, so Cov(u) = A diag(lambda) A^T
    x(t)  = sum_j w_j ell exp(u_j(t)) z_j(t) + sigma eps(t),      x(t) in R^d

The loading vectors w_j are orthogonal with squared lengths halving from one
factor to the next.  With the default lambda, every u_j has stationary variance 1
and Cov(u) is a correlation matrix.  Equal variances give a separable problem
(independent u_j), used to check the particle filter.

Usage
-----
    python scripts/generate_mixed_factor_dataset.py -o data/mixed_factor/mixed_d20_N5000.h5 --d 20
"""

import argparse
from pathlib import Path

import h5py
import torch

from ml_pws.data.ground_truth import save_stimulus, save_likelihood
from ml_pws.models.multi_factor_model import (
    IndependentAR1Stimulus,
    NonlinearMultiFactorModel,
    orthogonal_loadings,
)

# Rows are log-gains u_j, columns stimuli s_i.  Fixed numbers so the benchmark
# does not depend on library versions.  Found as the first seed (15450) of
# scipy.stats.random_correlation with eigenvalues DEFAULT_VARIANCES for which all
# |correlations| lie in [0.15, 0.7] and all |A_ij| >= 0.15.
MIXING = [
    [-0.282067,  0.689242, -0.252178, -0.404072,  0.467457],
    [-0.525660, -0.172757, -0.461312,  0.647547,  0.248415],
    [-0.432058, -0.398762,  0.615806, -0.203814,  0.483278],
    [ 0.353601, -0.539645, -0.533410, -0.385724,  0.387867],
    [ 0.576552,  0.211831,  0.244651,  0.476535,  0.579462],
]
DEFAULT_VARIANCES = [2.2, 1.4, 0.8, 0.4, 0.2]


def main():
    parser = argparse.ArgumentParser(
        description="Generate a mixed multi-factor benchmark dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output .h5 file.")
    parser.add_argument("--n-train", type=int, default=5000, help="Number of training trials.")
    parser.add_argument("--n-val", type=int, default=1000, help="Number of validation trials.")
    parser.add_argument("--seq-len", type=int, default=100, help="Timesteps per trial.")
    parser.add_argument("--d", type=int, default=20, help="Observed dimensions per timestep.")
    parser.add_argument("--stim-variances", type=float, nargs=5, default=DEFAULT_VARIANCES,
                        help="Stationary variance of each stimulus component.")
    parser.add_argument("--gain2", type=float, nargs=5, default=[2.0, 1.0, 0.5, 0.25, 0.125],
                        help="Squared length of each loading vector.")
    parser.add_argument("--tau-s", type=float, default=50.0, help="Stimulus timescale.")
    parser.add_argument("--tau-z", type=float, default=3.0, help="Latent factor timescale.")
    parser.add_argument("--ell", type=float, default=1.0, help="Gain amplitude.")
    parser.add_argument("--sigma", type=float, default=0.5, help="Idiosyncratic noise std.")
    parser.add_argument("--loading-seed", type=int, default=0, help="Seed for the loadings.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Base random seed. Training uses it, validation uses seed+1.")
    args = parser.parse_args()

    stimulus = IndependentAR1Stimulus(args.tau_s, args.stim_variances)
    loadings = orthogonal_loadings(
        args.d, 5, [g ** 0.5 for g in args.gain2], args.loading_seed
    )
    obs_model = NonlinearMultiFactorModel(
        tau_z=args.tau_z, alphas=MIXING, ell=args.ell, sigma=args.sigma, loadings=loadings
    )

    data = {}
    for split, n, seed in (("train", args.n_train, args.seed), ("val", args.n_val, args.seed + 1)):
        torch.manual_seed(seed)
        s, _ = stimulus.propagate(stimulus.initial_state(n), args.seq_len)  # (N, 5, T)
        x, _ = obs_model.simulate(s.permute(0, 2, 1))                       # (N, T, d)
        data[split] = (s, x.transpose(1, 2))                                # x: (N, d, T)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output, "w") as f:
        for split, (s, x) in data.items():
            f.create_dataset(f"{split}/s", data=s.numpy())
            f.create_dataset(f"{split}/x", data=x.numpy())
        save_stimulus(f, stimulus)
        save_likelihood(f, obs_model)
        for key in ("n_train", "n_val", "seq_len", "seed", "d", "tau_s", "tau_z",
                    "ell", "sigma", "loading_seed", "stim_variances", "gain2"):
            f.attrs[key] = getattr(args, key)

    print(f"Saved {args.n_train} training and {args.n_val} validation trials "
          f"(seq_len={args.seq_len}, d={args.d}) to {args.output}")


if __name__ == "__main__":
    main()
