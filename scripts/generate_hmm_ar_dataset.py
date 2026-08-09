"""Generate and save a train/validation HMM + AR2 benchmark dataset.

The dataset is produced by a HMMStimulusModel (sinusoidal-state HMM stimulus)
driving an AR2Channel (2-pole autoregressive observation channel).  All
parameters are stored alongside the data for full reproducibility.

Usage example
-------------
    python scripts/generate_hmm_ar_dataset.py \\
        -o data/hmm_ar_N1000_T1000.h5 \\
        --n-train 1000 --n-val 1000 --seq-len 1000

Loading the dataset
-------------------
    import h5py
    import torch

    with h5py.File("data/hmm_ar_N1000_T1000.h5", "r") as f:
        s_train = torch.from_numpy(f["train/s"][:])
        x_train = torch.from_numpy(f["train/x"][:])
        s_val   = torch.from_numpy(f["val/s"][:])
        x_val   = torch.from_numpy(f["val/x"][:])
"""

import argparse
from pathlib import Path

import h5py
import torch

from ml_pws.data.dataset import generate_data
from ml_pws.data.ground_truth import save_stimulus, save_likelihood
from ml_pws.models.hmm_ar_models import HMMStimulusModel, AR2Channel


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate a HMM + AR2 benchmark dataset "
            "(HMMStimulusModel → AR2Channel)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-o", "--output", type=Path, required=True,
        help="Path to the output .h5 file.",
    )
    parser.add_argument("--n-train", type=int, default=1000,
                        help="Number of training trials.")
    parser.add_argument("--n-val", type=int, default=1000,
                        help="Number of validation trials.")
    parser.add_argument("--seq-len", type=int, default=1000,
                        help="Sequence length in timesteps.")
    parser.add_argument("--n-states", type=int, default=16,
                        help="Number of hidden HMM states.")
    parser.add_argument("--stay-prob", type=float, default=0.95,
                        help="Self-transition probability (controls state dwell time).")
    parser.add_argument("--freq-min", type=float, default=0.01,
                        help="Minimum sinusoidal frequency (fraction of sample rate).")
    parser.add_argument("--freq-max", type=float, default=0.3,
                        help="Maximum sinusoidal frequency (fraction of sample rate).")
    parser.add_argument("--psi", type=float, default=0.3,
                        help="AR2 pole angle as a fraction of pi.")
    parser.add_argument("--noise-std", type=float, default=2e-1,
                        help="AR2 channel additive noise standard deviation.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Base random seed for sampling trajectories. "
                             "Training uses this seed, validation uses seed+1.")
    args = parser.parse_args()

    stimulus_model = HMMStimulusModel(
        n_states=args.n_states,
        frequencies=torch.linspace(args.freq_min, args.freq_max, args.n_states),
        stay_prob=args.stay_prob,
    )
    channel = AR2Channel(psi=args.psi, noise_std=args.noise_std)

    s_train, x_train = generate_data(args.n_train, args.seq_len, stimulus_model, channel, seed=args.seed)
    s_val,   x_val   = generate_data(args.n_val,   args.seq_len, stimulus_model, channel, seed=args.seed + 1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output, "w") as f:
        f.create_dataset("train/s", data=s_train.numpy())
        f.create_dataset("train/x", data=x_train.numpy())
        f.create_dataset("val/s",   data=s_val.numpy())
        f.create_dataset("val/x",   data=x_val.numpy())
        save_stimulus(f, stimulus_model)
        save_likelihood(f, channel)
        f.attrs["n_train"]  = args.n_train
        f.attrs["n_val"]    = args.n_val
        f.attrs["seq_len"]  = args.seq_len
        f.attrs["seed"]     = args.seed

    print(
        f"Saved {args.n_train} training and {args.n_val} validation trials "
        f"(seq_len={args.seq_len}) to {args.output}"
    )


if __name__ == "__main__":
    main()
