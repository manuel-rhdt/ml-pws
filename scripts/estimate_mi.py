"""Evaluate MI estimators on a benchmark HDF5 dataset.

Runs any combination of DoE, Gaussian, PWS, and ML-PWS estimators on a
dataset file produced by generate_esn_dataset.py, generate_nonlinear_dataset.py,
or generate_hmm_ar_dataset.py, then writes the results to a JSON file.

The dataset type is detected automatically from the ``dataset_type`` attribute
stored in the HDF5 file (defaults to ``"esn"`` for legacy files).  Ground-truth
models for PWS are reconstructed via ``ml_pws.data.ground_truth.load_ground_truth``;
to support a new dataset type, add a builder there — no changes here are needed.

All neural estimators are trained with PyTorch Lightning.  Per-step training
metrics are written as CSV files under ``{output.parent}/logs/{output.stem}/``:

    results/logs/esn_mi/
        DoE/version_0/metrics.csv

Output format
-------------
Each estimator produces three lists of length ``seq_len`` (one value per
trajectory duration T = 1 … seq_len):

    results["mi"][estimator]                  – I(S; X_{1:T})
    results["conditional_entropy"][estimator] – H(X_{1:T} | S)
    results["marginal_entropy"][estimator]    – H(X_{1:T})

Usage example
-------------
    python scripts/estimate_mi.py \\
        -i data/esn_N1000_T20.h5 \\
        -o results/esn_mi.json \\
        --hidden-size 64 --num-layers 2 --n-epochs 200

Reading the results
-------------------
    import json
    with open("results/esn_mi.json") as f:
        results = json.load(f)
    # MI as a function of trajectory duration (list of length seq_len)
    print(results["mi"]["DoE"])
    print(results["conditional_entropy"]["PWS"])
    print(results["marginal_entropy"]["ML-PWS"])
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from scipy import linalg

import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.fabric.plugins.environments.lightning import LightningEnvironment

from ml_pws.mutual_information import (
    DoeEstimator,
    pws_estimate,
)
from ml_pws.mutual_information.protocols import GaussianRNNLikelihood
from ml_pws.data.ground_truth import load_ground_truth


def gaussian_mi(s: np.ndarray, x: np.ndarray) -> float:
    """Gaussian MI: 0.5 * (log|Σ_ss| + log|Σ_xx| - log|Σ_z|).

    Treats the full (s, x) sequence pair as a jointly Gaussian vector and
    computes the exact MI under that assumption.

    Args:
        s: (N, seq_len) or (N, n, seq_len) stimulus array.
        x: (N, seq_len) or (N, n, seq_len) observation array.

    Returns:
        MI estimate in nats.
    """
    N = s.shape[0]
    if s.ndim == 3:
        s = s.reshape(N, -1)
        x = x.reshape(N, -1)
    s = s - s.mean(axis=0)
    x = x - x.mean(axis=0)
    L = s.shape[-1]
    data = np.concatenate([s.T, x.T], axis=0)  # (2*L, N)
    cov_z = np.cov(data)

    def logdet(A):
        chol = linalg.cholesky(A, lower=True)
        return 2.0 * np.sum(np.log(np.diag(chol)))

    return 0.5 * (
        logdet(cov_z[:L, :L])   # log|Σ_ss|
        + logdet(cov_z[L:, L:]) # log|Σ_xx|
        - logdet(cov_z)          # log|Σ_z|
    )


class StopWhenAllStale(L.Callback):
    """Stop once none of the monitored losses has improved for ``patience`` epochs."""

    def __init__(self, monitors, patience: int) -> None:
        self.patience = patience
        self.best = {m: float("inf") for m in monitors}
        self.stale = {m: 0 for m in monitors}

    def on_validation_end(self, trainer, pl_module) -> None:
        if trainer.sanity_checking:
            return
        for monitor in self.best:
            value = float(trainer.callback_metrics[monitor])
            if value < self.best[monitor]:
                self.best[monitor], self.stale[monitor] = value, 0
            else:
                self.stale[monitor] += 1
        if all(n >= self.patience for n in self.stale.values()):
            trainer.should_stop = True


def _separate_checkpoint_callbacks(patience: int):
    """One best checkpoint per network, and early stopping that waits for both."""
    checkpoints = {
        name: ModelCheckpoint(monitor=f"val_loss_{short}", mode="min", save_top_k=1,
                              filename=f"best-{name}-{{epoch}}")
        for name, short in (("conditional", "cond"), ("marginal", "marg"))
    }
    stopper = StopWhenAllStale(("val_loss_cond", "val_loss_marg"), patience)
    return checkpoints, [stopper, *checkpoints.values()]


def _load_best_networks(doe, checkpoints) -> None:
    """Load each network's weights from the checkpoint selected on its own loss."""
    for name, callback in checkpoints.items():
        state = torch.load(callback.best_model_path, map_location="cpu")["state_dict"]
        prefix = f"{name}_model."
        getattr(doe, f"{name}_model").load_state_dict(
            {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        )


def _train_lightning(
    model, s_train, x_train, s_val, x_val, args, log_dir, name,
    callbacks: list | None = None,
    max_epochs: int | None = None,
    grad_clip: float | None = None,
):
    """Train a LightningModule on trajectory data and return the fitted model.

    If a ModelCheckpoint is present in callbacks, the best checkpoint is loaded
    back into the model before returning.
    """
    train_dl = DataLoader(
        TensorDataset(s_train, x_train),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_dl = DataLoader(
        TensorDataset(s_val, x_val),
        batch_size=len(s_val),
        shuffle=False,
    )
    logger = CSVLogger(log_dir, name=name)
    trainer = L.Trainer(
        max_epochs=max_epochs if max_epochs is not None else args.n_epochs,
        logger=logger,
        callbacks=callbacks or [],
        enable_progress_bar=False,
        enable_model_summary=False,
        log_every_n_steps=1,
        plugins=[LightningEnvironment()],
        gradient_clip_val=grad_clip,
        gradient_clip_algorithm="norm" if grad_clip is not None else None,
    )
    trainer.fit(model, train_dl, val_dl)

    for cb in (callbacks or []):
        if isinstance(cb, ModelCheckpoint) and cb.best_model_path:
            ckpt = torch.load(cb.best_model_path, map_location="cpu")
            model.load_state_dict(ckpt["state_dict"])
            break

    return model, Path(logger.log_dir)



def main():
    parser = argparse.ArgumentParser(
        description="Evaluate MI estimators on a benchmark HDF5 dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-i", "--input", type=Path, required=True,
                        help="Input HDF5 dataset file.")
    parser.add_argument("-o", "--output", type=Path, required=True,
                        help="Output JSON file for results.")
    parser.add_argument(
        "--estimators", nargs="+",
        choices=["DoE", "Gaussian", "PWS", "ML-PWS"],
        default=["DoE", "Gaussian", "PWS", "ML-PWS"],
        help="Which estimators to run.",
    )
    # Shared hyperparameters for all neural estimators
    parser.add_argument("--hidden-size", type=int, default=64,
                        help="Hidden size / embedding dim for all neural models.")
    parser.add_argument("--num-layers", type=int, default=2,
                        help="RNN layers.")
    parser.add_argument("--n-epochs", type=int, default=100,
                        help="Max training epochs for DoE and ML-PWS.")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Mini-batch size for all neural estimators.")
    parser.add_argument("--learning-rate", type=float, default=1e-3,
                        help="Adam learning rate for all neural estimators.")
    parser.add_argument("--patience", type=int, default=50,
                        help="Early stopping patience (epochs without val improvement).")
    parser.add_argument("--separate-checkpoints", action="store_true",
                        help="Select the conditional and the marginal network each on its "
                             "own validation loss, instead of on their sum.")
    parser.add_argument("--grad-clip", type=float, default=None,
                        help="Maximum gradient norm of each DoE / ML-PWS network.")
    parser.add_argument("--rank", type=int, default=0,
                        help="Rank of the low-rank covariance factor in the ML-PWS/DoE estimator. "
                             "0 = diagonal Gaussian; r>0 adds a rank-r correction W@W^T.")
    # PWS / ML-PWS hyperparameters
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed for network initialisation, batch order and SMC "
                             "sampling (default: unseeded).")
    parser.add_argument("--pws-particles", type=int, default=256,
                        help="Number of SMC particles for PWS and ML-PWS.")
    parser.add_argument("--pws-batch-size", type=int, default=64,
                        help="Number of trajectories processed in parallel during SMC.")
    args = parser.parse_args()
    if args.seed is not None:
        L.seed_everything(args.seed)

    # ------------------------------------------------------------------ #
    # Load data                                                            #
    # ------------------------------------------------------------------ #
    need_pws = "PWS" in args.estimators or "ML-PWS" in args.estimators

    with h5py.File(args.input, "r") as f:
        s_train = torch.from_numpy(f["train/s"][:])
        x_train = torch.from_numpy(f["train/x"][:])
        s_val   = torch.from_numpy(f["val/s"][:])
        x_val   = torch.from_numpy(f["val/x"][:])
        has_test = "test" in f
        s_test = torch.from_numpy(f["test/s"][:]) if has_test else None
        x_test = torch.from_numpy(f["test/x"][:]) if has_test else None
        ground_truth = load_ground_truth(f) if need_pws else None
        dataset_attrs = {
            k: v.tolist() if isinstance(v, np.ndarray) else v.item() if hasattr(v, "item") else v
            for k, v in f.attrs.items()
        }

    print(
        f"Loaded {s_train.shape[0]} training and {s_val.shape[0]} validation "
        f"trials, s shape {tuple(s_train.shape[1:])}, from {args.input}"
    )

    log_dir = args.output.parent / "logs" / args.output.stem
    mi = {}
    h_cond = {}
    h_marg = {}
    lightning_log_dirs: dict[str, str | list[str]] = {}
    checkpoint_paths: dict[str, str] = {}

    dim_s = s_train.shape[1] if s_train.dim() == 3 else 1
    dim_x = x_train.shape[1] if x_train.dim() == 3 else 1

    # ------------------------------------------------------------------ #
    # DoE / ML-PWS — share one fitted DoeEstimator when both are needed   #
    # ------------------------------------------------------------------ #
    need_doe = "DoE" in args.estimators or "ML-PWS" in args.estimators
    doe_estimator = None
    s_doe_val = x_doe_val = None
    if need_doe:
        print("Fitting DoE estimator...")
        doe_estimator = DoeEstimator(
            input_dim=dim_s,
            output_dim=dim_x,
            hidden_dim=args.hidden_size,
            num_layers=args.num_layers,
            learning_rate=args.learning_rate,
            rank=args.rank,
            grad_clip=args.grad_clip,
        )
        # DoE expects (N, seq_len, dim); data is (N, dim, seq_len) or (N, seq_len).
        s_doe = s_train.transpose(1, 2) if s_train.dim() == 3 else s_train.unsqueeze(-1)
        x_doe = x_train.transpose(1, 2) if x_train.dim() == 3 else x_train.unsqueeze(-1)
        s_doe_val = s_val.transpose(1, 2) if s_val.dim() == 3 else s_val.unsqueeze(-1)
        x_doe_val = x_val.transpose(1, 2) if x_val.dim() == 3 else x_val.unsqueeze(-1)
        selected = {}
        if args.separate_checkpoints:
            selected, doe_callbacks = _separate_checkpoint_callbacks(args.patience)
        else:
            doe_callbacks = [
                EarlyStopping(monitor="val_loss", patience=args.patience, mode="min"),
                ModelCheckpoint(monitor="val_loss", mode="min", save_top_k=1),
            ]
        doe_estimator, doe_log_dir = _train_lightning(
            doe_estimator, s_doe, x_doe, s_doe_val, x_doe_val,
            args, log_dir, "DoE", callbacks=doe_callbacks,
        )
        if selected:
            _load_best_networks(doe_estimator, selected)
            checkpoint_paths = {k: cb.best_model_path for k, cb in selected.items()}
        lightning_log_dirs["DoE"] = str(doe_log_dir)
        print(f"  DoE training complete  (logs → {doe_log_dir})")

    if "DoE" in args.estimators:
        with torch.no_grad():
            doe_estimator.eval()
            log_cond_doe = doe_estimator.conditional_model.log_probability(s_doe_val, x_doe_val)  # (N, T)
            log_marg_doe = doe_estimator.marginal_model.log_probability(x_doe_val)               # (N, T)
        mi["DoE"]     = (log_cond_doe - log_marg_doe).cumsum(-1).mean(0).tolist()
        h_cond["DoE"] = (-log_cond_doe.cumsum(-1).mean(0)).tolist()
        h_marg["DoE"] = (-log_marg_doe.cumsum(-1).mean(0)).tolist()
        print(f"  DoE:     {mi['DoE'][-1]:.4f} nats (T={len(mi['DoE'])})")

    # ------------------------------------------------------------------ #
    # Gaussian                                                             #
    # ------------------------------------------------------------------ #
    if "Gaussian" in args.estimators:
        print("Computing Gaussian MI...")
        s_np, x_np = s_val.numpy(), x_val.numpy()
        N, seq_len = s_np.shape[0], s_np.shape[-1]
        dim_s_g = s_np.shape[1] if s_np.ndim == 3 else 1
        dim_x_g = x_np.shape[1] if x_np.ndim == 3 else 1

        # Compute the full joint covariance once, then slice per T.
        # Layout: [s_1 … s_T, x_1 … x_T] with s and x blocks contiguous.
        s_all = s_np.reshape(N, -1);  s_all = s_all - s_all.mean(0)
        x_all = x_np.reshape(N, -1);  x_all = x_all - x_all.mean(0)
        cov_full = np.cov(np.concatenate([s_all.T, x_all.T], axis=0))
        T_s = seq_len * dim_s_g  # start of x block in cov_full

        def _logdet(A):
            chol = linalg.cholesky(A, lower=True)
            return 2.0 * np.sum(np.log(np.diag(chol)))

        log2pi = np.log(2 * np.pi)
        mi_g, hc_g, hm_g = [], [], []
        for T in range(1, seq_len + 1):
            ls, lx = T * dim_s_g, T * dim_x_g
            idx = np.r_[:ls, T_s:T_s + lx]
            cov_z = cov_full[np.ix_(idx, idx)]
            cov_ss, cov_xx = cov_z[:ls, :ls], cov_z[ls:, ls:]
            hm = 0.5 * (_logdet(cov_xx) + lx * (1 + log2pi))
            hc = hm - 0.5 * (_logdet(cov_ss) + _logdet(cov_xx) - _logdet(cov_z))
            mi_g.append(hm - hc)
            hc_g.append(hc)
            hm_g.append(hm)
        mi["Gaussian"]     = mi_g
        h_cond["Gaussian"] = hc_g
        h_marg["Gaussian"] = hm_g
        print(f"  Gaussian:{mi['Gaussian'][-1]:.4f} nats (T={seq_len})")

    # ------------------------------------------------------------------ #
    # PWS — exact ground truth                                            #
    # ------------------------------------------------------------------ #
    if "PWS" in args.estimators:
        print(f"Running PWS (ground truth, {ground_truth.stimulus_type} → {ground_truth.output_type})...")
        s_pws = s_val if s_val.dim() == 3 else s_val.unsqueeze(1)
        x_pws = x_val if x_val.dim() == 3 else x_val.unsqueeze(1)
        result_pws = pws_estimate(
            ground_truth.likelihood,
            ground_truth.stimulus_model,
            s_pws,
            x_pws,
            M=args.pws_particles,
            batch_size=args.pws_batch_size,
            resample_interval=1,
        )
        assert result_pws.log_conditional is not None
        mi["PWS"]     = result_pws.mutual_information.mean(0).tolist()
        h_cond["PWS"] = (-result_pws.log_conditional.mean(0)).tolist()
        h_marg["PWS"] = (-result_pws.log_marginal.mean(0)).tolist()
        print(f"  PWS:     {mi['PWS'][-1]:.4f} nats (T={len(mi['PWS'])})")

    # ------------------------------------------------------------------ #
    # ML-PWS — lower bound via the DoE conditional model                  #
    # ------------------------------------------------------------------ #
    if "ML-PWS" in args.estimators:
        print("Running ML-PWS...")
        ml_likelihood = GaussianRNNLikelihood(doe_estimator.conditional_model)
        s_pws = s_val if s_val.dim() == 3 else s_val.unsqueeze(1)
        x_pws = x_val if x_val.dim() == 3 else x_val.unsqueeze(1)
        # no_grad: the network's parameters would otherwise make autograd retain
        # every particle's graph across all time steps and batches.
        with torch.no_grad():
            result_pws = pws_estimate(
                ml_likelihood,
                ground_truth.stimulus_model,
                s_pws,
                x_pws,
                M=args.pws_particles,
                batch_size=args.pws_batch_size,
                resample_interval=1,
            )
        assert result_pws.log_conditional is not None
        mi["ML-PWS"]     = result_pws.mutual_information.mean(0).tolist()
        h_cond["ML-PWS"] = (-result_pws.log_conditional.mean(0)).tolist()
        h_marg["ML-PWS"] = (-result_pws.log_marginal.mean(0)).tolist()
        print(f"  ML-PWS:  {mi['ML-PWS'][-1]:.4f} nats (T={len(mi['ML-PWS'])})")

    # ------------------------------------------------------------------ #
    # Held-out test split: val was used for early stopping / checkpoint    #
    # selection, so val MI is optimistically biased. Re-evaluate the       #
    # selected models on data that played no role in training or selection.#
    # ------------------------------------------------------------------ #
    mi_test: dict[str, list[float]] = {}
    if s_test is None:
        print("WARNING: no test/ split in the dataset; reported MI is on the "
              "validation split used for checkpoint selection (optimistically biased).")
    else:
        print(f"Evaluating on held-out test split ({s_test.shape[0]} trials)...")
        s_pws_t = s_test if s_test.dim() == 3 else s_test.unsqueeze(1)
        x_pws_t = x_test if x_test.dim() == 3 else x_test.unsqueeze(1)

        def _pws_test_mi(likelihood):
            with torch.no_grad():
                res = pws_estimate(
                    likelihood, ground_truth.stimulus_model, s_pws_t, x_pws_t,
                    M=args.pws_particles, batch_size=args.pws_batch_size,
                    resample_interval=1,
                )
            return res.mutual_information.mean(0).tolist()

        if "DoE" in args.estimators:
            s_doe_t = s_test.transpose(1, 2) if s_test.dim() == 3 else s_test.unsqueeze(-1)
            x_doe_t = x_test.transpose(1, 2) if x_test.dim() == 3 else x_test.unsqueeze(-1)
            with torch.no_grad():
                doe_estimator.eval()
                lc = doe_estimator.conditional_model.log_probability(s_doe_t, x_doe_t)
                lm = doe_estimator.marginal_model.log_probability(x_doe_t)
            mi_test["DoE"] = (lc - lm).cumsum(-1).mean(0).tolist()
        if "PWS" in args.estimators:
            mi_test["PWS"] = _pws_test_mi(ground_truth.likelihood)
        if "ML-PWS" in args.estimators:
            mi_test["ML-PWS"] = _pws_test_mi(
                GaussianRNNLikelihood(doe_estimator.conditional_model)
            )
        for name, values in mi_test.items():
            print(f"  {name:7s} test MI: {values[-1]:.4f} nats (val: {mi[name][-1]:.4f})")

    # ------------------------------------------------------------------ #
    # Save                                                                 #
    # ------------------------------------------------------------------ #
    results = {
        "input": str(args.input),
        "dataset_attrs": dataset_attrs,
        "params": {k: v for k, v in vars(args).items() if k not in ("input", "output")},
        "mi": mi,
        "conditional_entropy": h_cond,
        "marginal_entropy": h_marg,
        "lightning_logs": lightning_log_dirs,
    }
    if mi_test:
        results["mi_test"] = mi_test
    if checkpoint_paths:
        results["checkpoints"] = checkpoint_paths

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
