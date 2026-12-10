"""Generate and save a train/validation nonlinear benchmark dataset.

The dataset is produced by a sum-of-OU ARStimulus driving
a LogisticModel (sigmoid nonlinearity + AR observation noise).  All parameters
needed to reconstruct both models are stored in the file alongside the data, so
the dataset is fully self-contained and reproducible.

Usage example
-------------
    python scripts/generate_nonlinear_dataset.py \\
        -o data/nonlinear_N1000_T20.h5 \\
        --n-train 1000 --n-val 1000 --seq-len 20 \\
        --tau 3.0 10.0 --sigma 1.0 0.7

Loading the dataset
-------------------
    import h5py
    import torch

    with h5py.File("data/nonlinear_N1000_T20.h5", "r") as f:
        s_train = torch.from_numpy(f["train/s"][:])
        x_train = torch.from_numpy(f["train/x"][:])
        s_val   = torch.from_numpy(f["val/s"][:])
        x_val   = torch.from_numpy(f["val/x"][:])

Restoring the ground-truth models from the file
------------------------------------------------
    import h5py
    from ml_pws.data.ground_truth import load_ground_truth

    with h5py.File("data/nonlinear_N1000_T20.h5", "r") as f:
        gt = load_ground_truth(f)
    # gt.stimulus_model  → ARStimulus
    # gt.likelihood      → LogisticLikelihood
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from ml_pws.data.ground_truth import save_stimulus, save_likelihood
from ml_pws.models.arma_stimulus import ARMAInitializer
from ml_pws.models.logistic_model import LogisticLikelihood, bussgang_scale


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate a nonlinear benchmark dataset "
            "(ARStimulus → LogisticModel)."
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
        "--seq-len", type=int, default=20, help="Sequence length in timesteps."
    )
    # Stimulus parameters
    parser.add_argument(
        "--tau",
        type=float,
        nargs="+",
        default=[0.1, 0.5],
        metavar="TAU",
        help=(
            "Time constants of the OU processes in the same continuous-time units as the "
            "output model (where the output AR decay has time constant 1). "
            "Larger values produce slower fluctuations."
        ),
    )
    parser.add_argument(
        "--sigma",
        type=float,
        nargs="+",
        default=[0.7, 0.7],
        metavar="STD",
        help=(
            "Steady-state standard deviations of the corresponding OU processes. "
            "Must have the same number of values as --tau."
        ),
    )
    # Observation model parameters
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Desired output std of the nonlinearity under the stimulus distribution. "
             "The actual scale alpha_eff is set by Bussgang normalisation so that "
             "std[alpha_eff * tanh(beta * s)] == alpha for the generated stimulus.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=1.0,
        help="Input scale (slope) of the tanh nonlinearity (alpha * tanh(beta * s)).",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=0.1,
        help="Time-discretization step. AR decay = exp(-dt), corresponding to continuous-time decay rate lambda=1.",
    )
    # Reproducibility
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base random seed for sampling trajectories. "
        "Training uses this seed, validation uses seed+1, test uses seed+3.",
    )
    parser.add_argument(
        "--bussgang-len",
        type=int,
        default=1_000_000,
        help="Length of the long single-trial trajectory used to estimate the "
             "Bussgang normalisation constant via Monte Carlo. Not saved.",
    )
    args = parser.parse_args()

    if len(args.tau) != len(args.sigma):
        parser.error(
            f"--tau and --sigma must have the same number of values, "
            f"got {len(args.tau)} and {len(args.sigma)}."
        )

    tau = np.array(args.tau)
    sigma = np.array(args.sigma)
    init = ARMAInitializer(sample_rate=1.0 / args.dt)
    stimulus = init.create_from_sum_of_ou(1 / tau, sigma)

    # Generate a long single-trial trajectory for the Bussgang MC estimate.
    # Uses scipy sosfilt (compiled C) — much faster than the PyTorch timestep loop.
    # Not saved; used only to fit the normalisation constant.
    s_bussgang = stimulus.sample_long(args.bussgang_len, seed=args.seed + 2)
    alpha_eff = args.alpha * bussgang_scale(args.beta, s_bussgang)

    # Generate train / validation trajectories.
    torch.manual_seed(args.seed)
    s_train, _ = stimulus.propagate(stimulus.initial_state(args.n_train), args.seq_len)
    torch.manual_seed(args.seed + 1)
    s_val, _   = stimulus.propagate(stimulus.initial_state(args.n_val),   args.seq_len)
    likelihood = LogisticLikelihood(alpha_eff, args.beta, args.dt)

    x_train = likelihood.sample(s_train)
    x_val   = likelihood.sample(s_val)

    # Held-out test split, drawn after train/val so their samples are unchanged.
    if args.n_test > 0:
        torch.manual_seed(args.seed + 3)
        s_test, _ = stimulus.propagate(stimulus.initial_state(args.n_test), args.seq_len)
        x_test = likelihood.sample(s_test)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output, "w") as f:
        f.create_dataset("train/s", data=s_train.numpy())
        f.create_dataset("train/x", data=x_train.numpy())
        f.create_dataset("val/s", data=s_val.numpy())
        f.create_dataset("val/x", data=x_val.numpy())
        if args.n_test > 0:
            f.create_dataset("test/s", data=s_test.numpy())
            f.create_dataset("test/x", data=x_test.numpy())

        save_stimulus(f, stimulus)
        save_likelihood(f, likelihood)
        f.attrs["n_train"]      = args.n_train
        f.attrs["n_val"]        = args.n_val
        f.attrs["n_test"]       = args.n_test
        f.attrs["seq_len"]      = args.seq_len
        f.attrs["seed"]         = args.seed
        f.attrs["tau"]          = tau
        f.attrs["sigma"]        = sigma
        f.attrs["alpha"]        = args.alpha
        f.attrs["alpha_eff"]    = float(alpha_eff)
        f.attrs["beta"]         = args.beta
        f.attrs["dt"]           = args.dt
        f.attrs["bussgang_len"] = args.bussgang_len

    print(
        f"Saved {args.n_train} training and {args.n_val} validation trials "
        f"(seq_len={args.seq_len}) to {args.output}"
    )


if __name__ == "__main__":
    main()
