"""Generate and save a train/validation ESN benchmark dataset.

The dataset is produced by a StochasticHarmonicOscillator (stimulus) driving
a EchoStateNetwork (observations).  All parameters needed to reconstruct both
models are stored in the file alongside the data via
:func:`ml_pws.data.ground_truth.save_stimulus` and
:func:`ml_pws.data.ground_truth.save_likelihood`.

Usage example
-------------
    python scripts/generate_esn_dataset.py \\
        -o data/esn_N1000_T20.h5 \\
        --n-train 1000 --n-val 1000 --seq-len 20

Loading the dataset
-------------------
    import h5py
    import torch

    with h5py.File("data/esn_N1000_T20.h5", "r") as f:
        s_train = torch.from_numpy(f["train/s"][:])
        x_train = torch.from_numpy(f["train/x"][:])
        s_val   = torch.from_numpy(f["val/s"][:])
        x_val   = torch.from_numpy(f["val/x"][:])

Restoring the ground-truth models from the file
------------------------------------------------
    import h5py
    from ml_pws.data.ground_truth import load_ground_truth

    with h5py.File("data/esn_N1000_T20.h5", "r") as f:
        gt = load_ground_truth(f)
    # gt.stimulus_model  → StochasticHarmonicOscillator
    # gt.likelihood      → ESNLikelihood wrapping an EchoStateNetwork
"""

import argparse
from pathlib import Path

import h5py

from ml_pws.data.dataset import generate_data
from ml_pws.data.ground_truth import save_stimulus, save_likelihood
from ml_pws.models.arma_stimulus import ARMAStimulus
from ml_pws.models.echo_state_network import EchoStateNetwork


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate an ESN benchmark dataset "
            "(AR(1) → EchoStateNetwork)."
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
        "--seq-len", type=int, default=20, help="Sequence length in timesteps."
    )
    parser.add_argument(
        "--reservoir-size", type=int, default=256, help="Number of ESN reservoir units."
    )
    parser.add_argument(
        "--spectral-radius",
        type=float,
        default=1.0,
        help="Spectral radius of the reservoir weight matrix.",
    )
    parser.add_argument(
        "--input-scale",
        type=float,
        default=0.5,
        help="Std dev of the input weight initialisation.",
    )
    parser.add_argument(
        "--feedback-scale",
        type=float,
        default=0.0,
        help="Std dev of the feedback weight initialisation.",
    )
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=1e-1,
        help="Additive readout noise standard deviation.",
    )
    parser.add_argument(
        "--esn-seed",
        type=int,
        default=41,
        help="Random seed used to construct the fixed ESN reservoir.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base random seed for sampling trajectories. "
        "Training uses this seed, validation uses seed+1.",
    )
    args = parser.parse_args()

    esn = EchoStateNetwork(
        reservoir_size=args.reservoir_size,
        spectral_radius=args.spectral_radius,
        input_scale=args.input_scale,
        feedback_scale=args.feedback_scale,
        noise_scale=args.noise_scale,
        seed=args.esn_seed,
    )

    stimulus = ARMAStimulus([-0.5], [0.0])
    s_train, x_train = generate_data(args.n_train, args.seq_len, stimulus, esn, seed=args.seed)
    s_val, x_val = generate_data(args.n_val, args.seq_len, stimulus, esn, seed=args.seed + 1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output, "w") as f:
        f.create_dataset("train/s", data=s_train.numpy())
        f.create_dataset("train/x", data=x_train.numpy())
        f.create_dataset("val/s", data=s_val.numpy())
        f.create_dataset("val/x", data=x_val.numpy())

        save_stimulus(f, stimulus)
        save_likelihood(f, esn)
        f.attrs["n_train"] = args.n_train
        f.attrs["n_val"]   = args.n_val
        f.attrs["seq_len"] = args.seq_len
        f.attrs["seed"]    = args.seed

    print(
        f"Saved {args.n_train} training and {args.n_val} validation trials "
        f"(seq_len={args.seq_len}) to {args.output}"
    )


if __name__ == "__main__":
    main()
