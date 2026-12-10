"""Generate and save a train/validation nonlinear latent factor dataset.

The dataset is produced by an AR(1) stimulus driving a NonlinearLatentFactorModel:

    s(t+1) = rho_s * s(t) + sqrt(1 - rho_s^2) * eps(t)    [eps ~ N(0, noise_std^2)]
    x_i(t) = beta * s(t) + ell * exp(alpha * s(t)) * z(t) + sigma * eps_i(t)

where z(t) is a shared latent OU process with timescale tau_z.

Usage example
-------------
    python scripts/generate_latent_factor_dataset.py \\
        -o data/latent_factor_N1000_T20.h5 \\
        --n-train 1000 --n-val 1000 --seq-len 20 \\
        --tau-s 5.0 --noise-std 1.0 \\
        --tau-z 3.0 --alpha 0.5 --beta 1.0 --ell 1.0 --sigma 0.5 --d 10

Loading the dataset
-------------------
    import h5py
    import torch

    with h5py.File("data/latent_factor_N1000_T20.h5", "r") as f:
        s_train = torch.from_numpy(f["train/s"][:])   # (N, T)
        x_train = torch.from_numpy(f["train/x"][:])   # (N, T, d)
        s_val   = torch.from_numpy(f["val/s"][:])
        x_val   = torch.from_numpy(f["val/x"][:])

Restoring the ground-truth models from the file
------------------------------------------------
    import h5py
    from ml_pws.data.ground_truth import load_ground_truth

    with h5py.File("data/latent_factor_N1000_T20.h5", "r") as f:
        gt = load_ground_truth(f)
    # gt.stimulus_model  → ARMAStimulus (AR(1))
    # gt.likelihood      → NonlinearLatentFactorLikelihood
"""

import argparse
import math
from pathlib import Path

import h5py
import torch

from ml_pws.data.ground_truth import save_stimulus, save_likelihood
from ml_pws.models.arma_stimulus import ARMAStimulus
from ml_pws.models.nonlinear_latent_factor_model import NonlinearLatentFactorModel


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate a nonlinear latent factor benchmark dataset "
            "(AR(1) stimulus → NonlinearLatentFactorModel)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Path to the output .h5 file.",
    )
    parser.add_argument(
        "--n-train", type=int, default=1000, help="Number of training trials."
    )
    parser.add_argument(
        "--n-val", type=int, default=1000, help="Number of validation trials."
    )
    parser.add_argument(
        "--n-test",
        type=int,
        default=1000,
        help="Number of held-out test trials (0 = no test split). The test split is "
        "never used for early stopping or checkpoint selection; it is only for the "
        "final reported MI. Drawn with seed+3, so train/val are unchanged by this flag.",
    )
    parser.add_argument(
        "--seq-len", type=int, default=100, help="Sequence length in timesteps."
    )
    # Stimulus parameters
    parser.add_argument(
        "--tau-s",
        type=float,
        default=50.0,
        help="Timescale of the AR(1) stimulus (in timesteps). rho_s = exp(-1/tau_s).",
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=1.0,
        help="Stationary standard deviation of the AR(1) stimulus.",
    )
    # Observation model parameters
    parser.add_argument(
        "--tau-z",
        type=float,
        default=3.0,
        help="Timescale of the shared latent OU process z(t).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Nonlinearity: s-dependence of shared variance (ell * exp(alpha * s)).",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.0,
        help="Mean coupling: coefficient of s(t) in the observation mean.",
    )
    parser.add_argument(
        "--ell",
        type=float,
        default=1.0,
        help="Factor loading amplitude.",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=0.5,
        help="Idiosyncratic noise standard deviation.",
    )
    parser.add_argument(
        "--d",
        type=int,
        default=2,
        help="Number of observed components per timestep.",
    )
    # Reproducibility
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base random seed. Training uses this seed, validation uses seed+1, "
        "test uses seed+3.",
    )
    args = parser.parse_args()

    # AR(1) stimulus: x_t = rho_s * x_{t-1} + sqrt(1 - rho_s^2) * noise_std * eps_t
    # Stationary variance = noise_std^2 regardless of rho_s.
    rho_s = math.exp(-1.0 / args.tau_s)
    # AR(1) coefficient phi_1 = rho_s; noise input std chosen so stationary var = noise_std^2
    input_std = args.noise_std * math.sqrt(1.0 - rho_s ** 2)
    stimulus = ARMAStimulus.from_ar_coeffs([rho_s], noise_std=input_std)

    obs_model = NonlinearLatentFactorModel(
        tau_z=args.tau_z,
        alpha=args.alpha,
        beta=args.beta,
        ell=args.ell,
        sigma=args.sigma,
        d=args.d,
    )

    # Generate train / validation stimulus trajectories.
    # propagate returns (N, 1, T) — keep this shape for saving (matches pws_estimate convention).
    # simulate expects (N, T), so squeeze the stim_dim only for that call.
    torch.manual_seed(args.seed)
    s_train, _ = stimulus.propagate(stimulus.initial_state(args.n_train), args.seq_len)  # (N, 1, T)

    torch.manual_seed(args.seed + 1)
    s_val, _ = stimulus.propagate(stimulus.initial_state(args.n_val), args.seq_len)      # (N, 1, T)

    # simulate expects (N, T); transpose output to (N, d, T) channels-first.
    x_train, _ = obs_model.simulate(s_train[:, 0, :])
    x_val,   _ = obs_model.simulate(s_val[:,   0, :])
    x_train = x_train.transpose(1, 2)  # (N, T, d) → (N, d, T)
    x_val   = x_val.transpose(1, 2)

    # Held-out test split, drawn after train/val so their samples are unchanged.
    if args.n_test > 0:
        torch.manual_seed(args.seed + 3)
        s_test, _ = stimulus.propagate(stimulus.initial_state(args.n_test), args.seq_len)
        x_test, _ = obs_model.simulate(s_test[:, 0, :])
        x_test = x_test.transpose(1, 2)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output, "w") as f:
        f.create_dataset("train/s", data=s_train.numpy())
        f.create_dataset("train/x", data=x_train.numpy())
        f.create_dataset("val/s",   data=s_val.numpy())
        f.create_dataset("val/x",   data=x_val.numpy())
        if args.n_test > 0:
            f.create_dataset("test/s", data=s_test.numpy())
            f.create_dataset("test/x", data=x_test.numpy())

        save_stimulus(f, stimulus)
        save_likelihood(f, obs_model)
        f.attrs["n_train"]   = args.n_train
        f.attrs["n_val"]     = args.n_val
        f.attrs["n_test"]    = args.n_test
        f.attrs["seq_len"]   = args.seq_len
        f.attrs["seed"]      = args.seed
        f.attrs["tau_s"]     = args.tau_s
        f.attrs["rho_s"]     = rho_s
        f.attrs["noise_std"] = args.noise_std
        f.attrs["tau_z"]     = args.tau_z
        f.attrs["alpha"]     = args.alpha
        f.attrs["beta"]      = args.beta
        f.attrs["ell"]       = args.ell
        f.attrs["sigma"]     = args.sigma
        f.attrs["d"]         = args.d

    print(
        f"Saved {args.n_train} training and {args.n_val} validation trials "
        f"(seq_len={args.seq_len}, d={args.d}) to {args.output}"
    )


if __name__ == "__main__":
    main()
