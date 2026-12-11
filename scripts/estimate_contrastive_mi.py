"""Evaluate contrastive MI estimators (InfoNCE, MINE, SMILE) on a benchmark HDF5 dataset.

Runs any combination of MINE, SMILE, and InfoNCE on a dataset file produced by
generate_esn_dataset.py, generate_nonlinear_dataset.py, or generate_hmm_ar_dataset.py,
then writes the results to a JSON file.

Each estimator is run ``--n-seeds`` times with different random seeds.
The val_mi trajectory is recorded each epoch so that mean/variance can be
estimated from the curves after training completes.

Per-step training metrics are written as CSV files under
``{output.parent}/logs/{output.stem}/``:

    results/logs/esn_contrastive/
        MINE/version_0/metrics.csv   # seed 0
        MINE/version_1/metrics.csv   # seed 1  …
        SMILE/version_0/metrics.csv
        InfoNCE/version_0/metrics.csv

Output format
-------------
Each estimator produces a dict ``{"curves": [[epoch0, epoch1, ...], ...]}``,
one inner list per seed.  Mean/variance over seeds or over epochs can be
computed from these curves after the fact.

Usage example
-------------
    python scripts/estimate_contrastive_mi.py \\
        -i data/esn_N1000_T20.h5 \\
        -o results/esn_contrastive.json \\
        --hidden-size 64 --num-layers 2 --n-epochs 200

Reading the results
-------------------
    import json, numpy as np
    with open("results/esn_contrastive.json") as f:
        results = json.load(f)
    curves = np.array(results["mi"]["MINE"]["curves"])  # (n_seeds, n_epochs)
    print(curves.mean(axis=0))   # mean curve across seeds
    print(curves[:, -1].mean())  # mean of final-epoch estimates
"""

import argparse
import platform
import time
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import lightning as L
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.fabric.plugins.environments.lightning import LightningEnvironment

class _ValMICollector(Callback):
    """Records val_mi after each validation epoch."""

    def __init__(self):
        self.values: list[float] = []

    def on_validation_epoch_end(self, trainer, pl_module):
        val_mi = trainer.callback_metrics.get("val_mi")
        if val_mi is not None:
            self.values.append(float(val_mi))


from ml_pws.mutual_information import (
    MINEEstimator,
    SMILEEstimator,
    InfoNCEEstimator,
    BilinearScore,
    ConcatMLPScore,
    RecurrentScore,
)


def _train_lightning(
    model, s_train, x_train, s_val, x_val, args, log_dir, name,
) -> tuple[object, Path, list[float], float, int]:
    """Train a LightningModule with early stopping and best-checkpoint selection.

    Early stopping and checkpoint selection use the held-out validation MI
    (``val_mi``, higher is better), mirroring estimate_mi.py (DoE / ML-PWS), which
    stops on validation loss with the same patience and reloads the best checkpoint.
    The returned model has the best checkpoint loaded.

    Returns (model, log_dir, val_mi_curve, best_val_mi, best_epoch).
    """
    # --batch-size <= 0 means full-batch: one step per epoch over all training trials.
    batch_size = len(s_train) if args.batch_size <= 0 else args.batch_size
    train_dl = DataLoader(
        TensorDataset(s_train, x_train),
        batch_size=batch_size,
        shuffle=True,
    )
    val_dl = DataLoader(
        TensorDataset(s_val, x_val),
        batch_size=len(s_val),
        shuffle=False,
    )
    collector = _ValMICollector()
    monitor, mode = "val_mi", "max"
    if name == "SMILE" and args.smile_select == "js":
        monitor, mode = "val_js_loss", "min"
    checkpoint = ModelCheckpoint(
        monitor=monitor, mode=mode, save_top_k=1, filename="best-{epoch}",
    )
    callbacks = [collector, checkpoint]
    # SMILE selected on its estimate: also keep the checkpoint with the lowest
    # Jensen-Shannon loss, so both selection rules come out of one training run.
    # Early stopping still follows `monitor` only.
    js_checkpoint = None
    if name == "SMILE" and monitor == "val_mi":
        js_checkpoint = ModelCheckpoint(
            monitor="val_js_loss", mode="min", save_top_k=1, filename="bestjs-{epoch}",
        )
        callbacks.append(js_checkpoint)
    if args.patience > 0:
        # check_finite stops training if val_mi becomes NaN (e.g. diverged MINE);
        # the best checkpoint from before the divergence is still reloaded below.
        callbacks.append(EarlyStopping(
            monitor=monitor, mode=mode, patience=args.patience, check_finite=True,
        ))
    logger = CSVLogger(log_dir, name=name)
    trainer = L.Trainer(
        max_epochs=args.n_epochs,
        logger=logger,
        callbacks=callbacks,
        enable_progress_bar=False,
        enable_model_summary=False,
        log_every_n_steps=1,
        plugins=[LightningEnvironment()],
        gradient_clip_val=args.grad_clip if args.grad_clip > 0 else None,
        gradient_clip_algorithm="norm" if args.grad_clip > 0 else None,
    )
    trainer.fit(model, train_dl, val_dl)
    model.js_checkpoint_path = js_checkpoint.best_model_path if js_checkpoint else ""

    best_val_mi, best_epoch = float("nan"), -1
    if checkpoint.best_model_path:
        ckpt = torch.load(checkpoint.best_model_path, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        best_val_mi = float(checkpoint.best_model_score)
        if monitor != "val_mi":  # the score is then a loss, not an MI value
            model.eval()
            best_val_mi = model.mutual_information(s_val, x_val)
        best_epoch = int(ckpt["epoch"])
    return model, Path(logger.log_dir), collector.values, best_val_mi, best_epoch


def _run_contrastive(
    name: str,
    make_estimator,
    s_train: torch.Tensor,
    x_train: torch.Tensor,
    s_val: torch.Tensor,
    x_val: torch.Tensor,
    args,
    log_dir: Path,
    s_test: torch.Tensor | None = None,
    x_test: torch.Tensor | None = None,
) -> tuple[dict, list[str]]:
    """Train a contrastive estimator ``args.n_seeds`` times.

    Each run uses a different random seed.  Returns a dict with per-seed
    val_mi curves (one value per epoch) and the list of log dirs.
    """
    curves: list[list[float]] = []
    best_mi: list[float] = []
    best_epochs: list[int] = []
    test_mi: list[float] = []
    test_mi_js: list[float] = []
    wall_seconds: list[float] = []
    cpu_seconds: list[float] = []
    best_epochs_js: list[int] = []
    log_dirs: list[str] = []

    for seed in range(args.seed, args.seed + args.n_seeds):
        L.seed_everything(seed)
        wall_start, cpu_start = time.perf_counter(), time.process_time()
        estimator = make_estimator()
        model, ld, val_mi_curve, best, best_epoch = _train_lightning(
            estimator, s_train, x_train, s_val, x_val,
            args, log_dir, name,
        )
        # training only (incl. per-epoch validation); CPU time sums over all threads
        wall_seconds.append(time.perf_counter() - wall_start)
        cpu_seconds.append(time.process_time() - cpu_start)
        curves.append(val_mi_curve)
        best_mi.append(best)
        best_epochs.append(best_epoch)
        log_dirs.append(str(ld))
        if s_test is not None:
            # Best (val-selected) checkpoint evaluated on data never used for
            # training, early stopping or checkpoint selection.
            test_mi.append(model.mutual_information(s_test, x_test))
            if model.js_checkpoint_path:
                ckpt = torch.load(model.js_checkpoint_path, map_location="cpu")
                model.load_state_dict(ckpt["state_dict"])
                test_mi_js.append(model.mutual_information(s_test, x_test))
                best_epochs_js.append(int(ckpt["epoch"]))

    # "best_val_mi" is the val MI of the checkpoint selected on validation (the
    # number to report); "curves" keeps the full per-epoch trajectory, which ends
    # at the early-stopping epoch rather than at the best epoch.
    out = {"curves": curves, "best_val_mi": best_mi, "best_epoch": best_epochs,
           "wall_seconds": wall_seconds, "cpu_seconds": cpu_seconds,
           "n_threads": torch.get_num_threads(), "host": platform.node()}
    if test_mi:
        out["test_mi"] = test_mi
    if test_mi_js:
        out["test_mi_js_selected"] = test_mi_js
        out["best_epoch_js"] = best_epochs_js
    return out, log_dirs


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate contrastive MI estimators on a benchmark HDF5 dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-i", "--input", type=Path, required=True,
                        help="Input HDF5 dataset file.")
    parser.add_argument("-o", "--output", type=Path, required=True,
                        help="Output JSON file for results.")
    parser.add_argument(
        "--estimators", nargs="+",
        choices=["MINE", "SMILE", "InfoNCE"],
        default=["MINE", "SMILE", "InfoNCE"],
        help="Which contrastive estimators to run.",
    )
    parser.add_argument("--hidden-size", type=int, default=256,
                        help="Embedding dimension for the score network encoders.")
    parser.add_argument("--num-layers", type=int, default=2,
                        help="MLP critic layers.")
    parser.add_argument("--n-epochs", type=int, default=100,
                        help="Max training epochs per seed.")
    parser.add_argument("--batch-size", type=int, default=256,
                        help="Mini-batch size; <= 0 uses the full training set "
                             "(one gradient step per epoch).")
    parser.add_argument("--patience", type=int, default=50,
                        help="Early stopping patience in epochs without val_mi "
                             "improvement (0 = disabled); matches estimate_mi.py.")
    parser.add_argument("--learning-rate", type=float, default=1e-3,
                        help="Adam learning rate.")
    parser.add_argument("--grad-clip", type=float, default=1.0,
                        help="Gradient norm clipping (0 = disabled).")
    parser.add_argument("--seed", type=int, default=0,
                        help="First training seed.")
    parser.add_argument("--n-seeds", type=int, default=5,
                        help="Number of random seeds; results reported as mean ± std.")
    parser.add_argument("--smile-select", choices=["estimate", "js"], default="estimate",
                        help="SMILE early stopping and checkpoint selection: highest "
                             "validation estimate, or lowest validation Jensen-Shannon "
                             "(training) loss.")
    parser.add_argument("--smile-clip", type=float, default=5.0,
                        help="SMILE clipping range τ; scores are clamped to [-τ, τ]. "
                             "Ceiling ≈ 2τ nats, so set τ > target_MI/2.")
    parser.add_argument("--score-fn", choices=["bilinear", "concat", "lstm"], default="concat",
                        help="Critic score function: "
                             "'bilinear' (enc_s(s)·enc_x(x), O(N) memory) or "
                             "'concat' (MLP([s,x]), O(N²) memory) or "
                             "'lstm' (sum over time of LSTM embeddings; "
                             "--hidden-size is the LSTM size).")
    parser.add_argument("--embed-dim", type=int, default=32,
                        help="Per-time-step embedding size of the lstm critic.")
    args = parser.parse_args()

    # ------------------------------------------------------------------ #
    # Load data                                                            #
    # ------------------------------------------------------------------ #
    with h5py.File(args.input, "r") as f:
        s_train = torch.from_numpy(f["train/s"][:])
        x_train = torch.from_numpy(f["train/x"][:])
        s_val   = torch.from_numpy(f["val/s"][:])
        x_val   = torch.from_numpy(f["val/x"][:])
        has_test = "test" in f
        s_test = torch.from_numpy(f["test/s"][:]) if has_test else None
        x_test = torch.from_numpy(f["test/x"][:]) if has_test else None

    print(
        f"Loaded {s_train.shape[0]} training and {s_val.shape[0]} validation "
        f"trials, s shape {tuple(s_train.shape[1:])}, from {args.input}"
    )

    if s_test is None:
        print("WARNING: no test/ split in the dataset; only validation MI (selected "
              "on) is reported, which is optimistically biased.")
    else:
        print(f"Held-out test split: {s_test.shape[0]} trials.")

    s_flat_dim = s_train[0].numel()
    x_flat_dim = x_train[0].numel()

    score_cls = BilinearScore if args.score_fn == "bilinear" else ConcatMLPScore

    def make_score_fn():
        if args.score_fn == "lstm":
            return RecurrentScore(
                s_train.shape[1],
                x_train.shape[1] if x_train.dim() == 3 else 1,  # (N, T) = one channel
                s_train.shape[-1],
                args.hidden_size, args.num_layers, args.embed_dim,
            )
        return score_cls(s_flat_dim, x_flat_dim, args.hidden_size, args.num_layers)

    log_dir = args.output.parent / "logs" / args.output.stem
    mi: dict = {}
    lightning_log_dirs: dict[str, list[str]] = {}

    # ------------------------------------------------------------------ #
    # MINE                                                                 #
    # ------------------------------------------------------------------ #
    if "MINE" in args.estimators:
        print(f"Fitting MINE estimator ({args.n_seeds} seeds)...")
        result, ld_list = _run_contrastive(
            "MINE",
            lambda: MINEEstimator(
                score_fn=make_score_fn(),
                learning_rate=args.learning_rate,
                ema_decay=0.1,
            ),
            s_train, x_train, s_val, x_val, args, log_dir, s_test, x_test,
        )
        mi["MINE"] = result
        lightning_log_dirs["MINE"] = ld_list
        best = result["best_val_mi"]
        print(f"  MINE:    best-checkpoint val_mi {np.mean(best):.4f} ± {np.std(best):.4f} nats "
              f"(best epochs {result['best_epoch']})")
        if "test_mi" in result:
            print(f"  MINE:    test_mi {np.mean(result['test_mi']):.4f} ± {np.std(result['test_mi']):.4f} nats (held-out; report this)")

    # ------------------------------------------------------------------ #
    # SMILE                                                                #
    # ------------------------------------------------------------------ #
    if "SMILE" in args.estimators:
        print(f"Fitting SMILE estimator ({args.n_seeds} seeds)...")
        result, ld_list = _run_contrastive(
            "SMILE",
            lambda: SMILEEstimator(
                score_fn=make_score_fn(),
                learning_rate=args.learning_rate,
                clip=args.smile_clip,
            ),
            s_train, x_train, s_val, x_val, args, log_dir, s_test, x_test,
        )
        mi["SMILE"] = result
        lightning_log_dirs["SMILE"] = ld_list
        best = result["best_val_mi"]
        print(f"  SMILE:   best-checkpoint val_mi {np.mean(best):.4f} ± {np.std(best):.4f} nats "
              f"(best epochs {result['best_epoch']})")
        if "test_mi" in result:
            print(f"  SMILE:    test_mi {np.mean(result['test_mi']):.4f} ± {np.std(result['test_mi']):.4f} nats (held-out; report this)")

    # ------------------------------------------------------------------ #
    # InfoNCE                                                              #
    # ------------------------------------------------------------------ #
    if "InfoNCE" in args.estimators:
        print(f"Fitting InfoNCE estimator ({args.n_seeds} seeds)...")
        result, ld_list = _run_contrastive(
            "InfoNCE",
            lambda: InfoNCEEstimator(
                score_fn=make_score_fn(),
                learning_rate=args.learning_rate,
            ),
            s_train, x_train, s_val, x_val, args, log_dir, s_test, x_test,
        )
        mi["InfoNCE"] = result
        lightning_log_dirs["InfoNCE"] = ld_list
        best = result["best_val_mi"]
        print(f"  InfoNCE: best-checkpoint val_mi {np.mean(best):.4f} ± {np.std(best):.4f} nats "
              f"(best epochs {result['best_epoch']})")
        if "test_mi" in result:
            print(f"  InfoNCE:    test_mi {np.mean(result['test_mi']):.4f} ± {np.std(result['test_mi']):.4f} nats (held-out; report this)")

    # ------------------------------------------------------------------ #
    # Save                                                                 #
    # ------------------------------------------------------------------ #
    results = {
        "input": str(args.input),
        "params": {k: v for k, v in vars(args).items() if k not in ("input", "output")},
        "mi": mi,
        "lightning_logs": lightning_log_dirs,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
