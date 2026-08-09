from dataclasses import dataclass
import os
import logging
from pathlib import Path
import sys
import json

import torch

log = logging.getLogger(__name__)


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


from torch.utils.data import DataLoader

from matplotlib import pyplot as plt

import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.profilers import SimpleProfiler

from ml_pws.data.neuron_dataset import (
    DEFAULT_VAL_FRACTION,
    INTERVAL_OVERLAP,
    NeuronDataSet,
    collate_time_series,
    load_train_val_datasets,
    split_heldout_validation,
    subsample_intervals,
)
from ml_pws.models.neuron_models import SpikeModel
from ml_pws.run_metadata import build_run_metadata, write_run_metadata

BATCH_SIZE = 32


@dataclass
class ModelSpec:
    neurons: list[int]
    name: str
    output_dir: Path
    hidden_size: int
    num_layers: int
    kernel_size: int
    enc_layers: int = 1
    enc_kernel_size: int = 20
    version: int = 0
    max_epochs: int = 10
    lr: float = 1e-3
    model_type: str = "CNN"
    interaction_rank: int = 32
    train_fraction: float = 1.0
    train_subsample_seed: int = 0
    interval_overlap: int = INTERVAL_OVERLAP
    # Fraction of the training region held out (contiguously in time) to drive
    # checkpoint selection. 0 falls back to selecting on the repetition set.
    val_fraction: float = DEFAULT_VAL_FRACTION
    corr_every_n_epochs: int = 5
    dropout: float = 0.0
    # Shared-gain mixture emission (ConditionalSpikeCNN). n_states=1 disables it and
    # reproduces the plain conditionally-independent Poisson model exactly.
    n_states: int = 1
    rank: int = 1


def plot_network_performance(model, validation_dataset, out_path=None):
    t_val, s_val, x_val = collate_time_series([v for v in validation_dataset])
    model_output = model.net.sample(s_val)

    fig, axs = plt.subplots(1 + model.net.n_neurons, constrained_layout=True)

    axs[0].plot(t_val[0], s_val[0])
    axs[0].set_title("Validation")
    axs[0].set_yticklabels([])

    for i in range(model.net.n_neurons):
        ax = axs[i + 1]
        # ax.set_ylabel(f'$n_{{{i+1}}}$')
        ax.set_xticks([])
        ax.set_xticklabels([])
        ax.set_ylim(-0.5, 0.5)
        ax.plot(t_val[0], model_output[:, i, :].mean(0), linewidth=1)
        ax.plot(t_val[0], -x_val[:, i, :].mean(0, dtype=torch.float32), linewidth=1)

    if out_path is not None:
        fig.savefig(out_path)
    return fig


def train_model(dataset_path, model_spec: ModelSpec, pws_cutoff=None):
    neurons = model_spec.neurons
    name = model_spec.name
    output_dir = model_spec.output_dir

    # train_fraction is applied below rather than here, so that the held-out block is
    # carved from the *full* training region first. Otherwise each train_fraction in
    # the data study would be validated against a different held-out set, and the
    # resulting val_loss-vs-data curve would not be comparable across fractions.
    if pws_cutoff is not None:
        train_dataset, validation_dataset, _ = load_train_val_datasets(
            dataset_path,
            neurons,
            interval_overlap=model_spec.interval_overlap,
            pws_cutoff=pws_cutoff,
        )
    else:
        train_dataset, validation_dataset = load_train_val_datasets(
            dataset_path,
            neurons,
            interval_overlap=model_spec.interval_overlap,
        )

    # Carve the model-selection set out of the training region. The repetition set
    # is 136 repeats of one ~30 s stimulus, far too narrow to select on; the PWS set
    # must stay untouched because the reported MI estimate is computed on it.
    train_dataset, heldout_dataset = split_heldout_validation(
        train_dataset, model_spec.val_fraction
    )

    # Now thin the training set only, leaving the held-out set fixed across fractions.
    train_dataset = NeuronDataSet(
        train_dataset.data,
        neurons,
        subsample_intervals(
            train_dataset.intervals,
            model_spec.train_fraction,
            model_spec.train_subsample_seed,
        ),
        train_dataset.delta_t,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_time_series,
        num_workers=4
    )
    # The repetition set must be one batch: the correlation metric averages over the
    # batch dimension to form the PSTH, which is only meaningful across repeats.
    rep_loader = DataLoader(
        validation_dataset,
        batch_size=len(validation_dataset),
        collate_fn=collate_time_series,
    )
    if heldout_dataset is None:
        val_loaders = [rep_loader]
        rep_dataloader_idx = 0
    else:
        val_loaders = [
            DataLoader(
                heldout_dataset,
                batch_size=32,
                collate_fn=collate_time_series,
            ),
            rep_loader,
        ]
        rep_dataloader_idx = 1
        log.info(
            f"{model_spec.name}: {len(train_dataset)} train / "
            f"{len(heldout_dataset)} held-out / {len(validation_dataset)} repetition intervals"
        )

    spike_model = SpikeModel(
        len(neurons),
        model_spec.hidden_size,
        model_spec.num_layers,
        model_type=model_spec.model_type,
        kernel_size=model_spec.kernel_size,
        lr=model_spec.lr,
        enc_layers=model_spec.enc_layers,
        enc_kernel_size=model_spec.enc_kernel_size,
        interaction_rank=model_spec.interaction_rank,
        rep_dataloader_idx=rep_dataloader_idx,
        corr_every_n_epochs=model_spec.corr_every_n_epochs,
        dropout=model_spec.dropout,
        n_states=model_spec.n_states,
        rank=model_spec.rank,
    )

    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        auto_insert_metric_name=True,
        filename="{epoch}-{val_loss:.4f}-{corr:.3f}",
        every_n_epochs=1,
    )
    logger = CSVLogger(
        save_dir=output_dir.parent, name=name, version=model_spec.version
    )
    profiler = SimpleProfiler(dirpath=logger.log_dir, filename="profiler")

    trainer = L.Trainer(
        max_epochs=model_spec.max_epochs,
        callbacks=[lr_monitor, checkpoint_callback],
        log_every_n_steps=10,
        logger=logger,
        enable_progress_bar=False,
        gradient_clip_val=1.0,
        profiler=profiler,
        # val_loss is now cheap (no autoregressive sampling), so it can be checked
        # every epoch; the expensive correlation metric stays on its own schedule
        # via SpikeModel.corr_every_n_epochs.
        check_val_every_n_epoch=1,
    )

    # Written before fit() so it survives a crashed or still-running job, and so the
    # interval counts are the ones actually realised rather than re-derived later.
    metadata_path = write_run_metadata(
        logger.log_dir,
        build_run_metadata(
            name=name,
            version=model_spec.version,
            output_dir=output_dir,
            neurons=neurons,
            model={
                "model_type": model_spec.model_type,
                "hidden_size": model_spec.hidden_size,
                "num_layers": model_spec.num_layers,
                "kernel_size": model_spec.kernel_size,
                "dropout": model_spec.dropout,
                "enc_layers": model_spec.enc_layers,
                "enc_kernel_size": model_spec.enc_kernel_size,
                "interaction_rank": model_spec.interaction_rank,
                "lr": model_spec.lr,
                "n_states": model_spec.n_states,
                "rank": model_spec.rank,
            },
            data={
                "dataset_path": str(dataset_path),
                # Defines the train/PWS boundary this run respected, so it is a
                # property of the run. Estimator settings such as the PWS warm-up
                # are deliberately not recorded -- those belong on the command line
                # of whatever estimate is being run.
                "pws_cutoff": pws_cutoff,
                "interval_overlap": model_spec.interval_overlap,
                "val_fraction": model_spec.val_fraction,
                "train_fraction": model_spec.train_fraction,
                "train_subsample_seed": model_spec.train_subsample_seed,
            },
            training={
                "max_epochs": model_spec.max_epochs,
                "batch_size": BATCH_SIZE,
            },
            splits={
                "n_train_intervals": len(train_dataset),
                "n_heldout_intervals": 0
                if heldout_dataset is None
                else len(heldout_dataset),
                "n_rep_intervals": len(validation_dataset),
            },
        ),
    )
    log.info(f"{name} v{model_spec.version}: wrote {metadata_path}")

    trainer.fit(
        model=spike_model, train_dataloaders=train_loader, val_dataloaders=val_loaders
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    rank = get_rank()
    size = get_size()

    if rank == 0:
        if _has_mpi:
            log.info(f"Starting training with {size} MPI processes")
        else:
            log.info("Starting training (single process, MPI not available)")

    with open(sys.argv[1]) as f:
        config = json.load(f)
    dataset_path = config["dataset_path"]
    pws_cutoff = config["pws_cutoff"]
    models = []
    for spec in config["models"]:
        spec["output_dir"] = Path(spec["output_dir"])
        models.append(ModelSpec(**spec))

    # Distribute work across MPI ranks (or process all if single process)
    local_models = models[rank::size]

    if rank == 0:
        log.info(f"Total models: {len(models)}")

    for spec in local_models:
        checkpoint_dir = spec.output_dir / f"version_{spec.version}" / "checkpoints"
        if checkpoint_dir.exists() and any(checkpoint_dir.glob("*.ckpt")):
            log.info(f"Rank {rank}: Skipping {spec.name} v{spec.version} (checkpoint exists)")
            continue
        log.info(f"Rank {rank}: Training {spec.name}...")
        os.makedirs(spec.output_dir, exist_ok=True)
        train_model(dataset_path, spec, pws_cutoff=pws_cutoff)
        log.info(f"Rank {rank}: Completed {spec.name}")

    # Wait for all ranks to complete
    barrier()

    if rank == 0:
        log.info("All training completed!")
