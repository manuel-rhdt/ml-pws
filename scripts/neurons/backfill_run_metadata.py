"""Write run_metadata.json for runs trained before the sidecar existed.

Reconstructs each run's metadata from the config that launched it, plus the
``hparams.yaml`` Lightning wrote for the run itself.

The one thing this must not do is describe every run as if it used the current
data pipeline. Runs predating the held-out validation split trained on *all*
pre-cutoff intervals and validated on the stimulus repetitions; later runs hold
out 15% of the training region. Claiming otherwise would bake exactly the kind of
silently-wrong provenance the sidecar exists to prevent. The two regimes are
distinguished by the ``rep_loss`` column, which only the two-dataloader scheme
logs.

Backfilled records are marked ``backfilled: true`` and carry a null
``git_commit``: the commit at backfill time is not the commit that trained the
model, and recording it would be worse than recording nothing.
"""

import argparse
import glob
import json
from pathlib import Path

import pandas as pd
import yaml

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ml_pws.data.neuron_dataset import (  # noqa: E402
    DEFAULT_VAL_FRACTION,
    load_train_val_datasets,
    split_heldout_validation,
    subsample_intervals,
)
from ml_pws.run_metadata import (  # noqa: E402
    RUN_METADATA_FILENAME,
    build_run_metadata,
    write_run_metadata,
)

MODEL_FIELDS = [
    "model_type",
    "hidden_size",
    "num_layers",
    "kernel_size",
    "dropout",
    "enc_layers",
    "enc_kernel_size",
    "interaction_rank",
    "lr",
]

_split_cache: dict = {}


def used_heldout_split(version_dir: Path) -> bool:
    """Whether this run used the held-out validation split.

    Only the two-dataloader scheme logs ``rep_loss``, so its presence dates the run
    to after the split was introduced.
    """
    metrics = version_dir / "metrics.csv"
    if not metrics.is_file():
        return False
    return "rep_loss" in pd.read_csv(metrics, nrows=1).columns


def split_counts(dataset_path, pws_cutoff, interval_overlap, val_fraction,
                 train_fraction, seed):
    """Interval counts for one pipeline configuration.

    Cached because the counts depend only on the split parameters, not on which
    neurons a run used -- and reloading the .mat file per spec would dominate.
    """
    key = (dataset_path, pws_cutoff, interval_overlap, val_fraction, train_fraction, seed)
    if key in _split_cache:
        return _split_cache[key]

    if val_fraction > 0:
        # Current pipeline: hold out a block, then thin only the training part.
        train, rep, _ = load_train_val_datasets(
            dataset_path, [0], interval_overlap=interval_overlap, pws_cutoff=pws_cutoff
        )
        train, heldout = split_heldout_validation(train, val_fraction)
        n_train = len(subsample_intervals(train.intervals, train_fraction, seed))
        n_heldout = len(heldout)
    else:
        # Legacy pipeline: no held-out block, thinning applied in the loader.
        train, rep, _ = load_train_val_datasets(
            dataset_path,
            [0],
            interval_overlap=interval_overlap,
            pws_cutoff=pws_cutoff,
            train_fraction=train_fraction,
            train_subsample_seed=seed,
        )
        n_train, n_heldout = len(train), 0

    counts = {
        "n_train_intervals": n_train,
        "n_heldout_intervals": n_heldout,
        "n_rep_intervals": len(rep),
    }
    _split_cache[key] = counts
    return counts


def model_block(version_dir: Path, spec: dict) -> dict:
    """Model hyperparameters, preferring the run's own hparams.yaml.

    hparams.yaml is what the model was actually built with; the config is only
    what was requested. They agree in practice, but the run's own record wins.
    """
    recorded = {}
    hparams = version_dir / "hparams.yaml"
    if hparams.is_file():
        with open(hparams) as f:
            recorded = yaml.safe_load(f) or {}
    return {
        field: recorded.get(field, spec.get(field, 0.0 if field == "dropout" else None))
        for field in MODEL_FIELDS
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "configs",
        nargs="*",
        help="Config files to backfill from (default: experiments/neurons/*config*.json)",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing sidecars")
    parser.add_argument("--dry-run", action="store_true", help="Report without writing")
    args = parser.parse_args()

    configs = args.configs or sorted(glob.glob("experiments/neurons/*config*.json"))
    written = skipped = missing = 0

    for config_path in configs:
        with open(config_path) as f:
            config = json.load(f)
        for spec in config["models"]:
            output_dir = Path(spec["output_dir"])
            version_dir = output_dir / f"version_{spec['version']}"
            if not version_dir.is_dir():
                missing += 1
                continue
            if (version_dir / RUN_METADATA_FILENAME).is_file() and not args.force:
                skipped += 1
                continue

            legacy = not used_heldout_split(version_dir)
            val_fraction = (
                0.0 if legacy else spec.get("val_fraction", DEFAULT_VAL_FRACTION)
            )
            train_fraction = spec.get("train_fraction", 1.0)
            seed = spec.get("train_subsample_seed", 0)
            interval_overlap = spec.get("interval_overlap", 20000)

            counts = split_counts(
                config["dataset_path"],
                config["pws_cutoff"],
                interval_overlap,
                val_fraction,
                train_fraction,
                seed,
            )

            metadata = build_run_metadata(
                name=spec["name"],
                version=spec["version"],
                output_dir=output_dir,
                neurons=spec["neurons"],
                model=model_block(version_dir, spec),
                data={
                    "dataset_path": config["dataset_path"],
                    "pws_cutoff": config["pws_cutoff"],
                    "interval_overlap": interval_overlap,
                    "val_fraction": val_fraction,
                    "train_fraction": train_fraction,
                    "train_subsample_seed": seed,
                },
                training={
                    "max_epochs": spec.get("max_epochs"),
                    "batch_size": 32,
                },
                splits=counts,
            )
            metadata["provenance"]["backfilled"] = True
            metadata["provenance"]["backfilled_from"] = str(config_path)
            # Not the commit that trained this model; see module docstring.
            metadata["provenance"]["git_commit"] = None

            tag = "legacy" if legacy else "heldout"
            print(
                f"{'[dry-run] ' if args.dry_run else ''}{spec['name']} v{spec['version']}"
                f"  {tag}  train={counts['n_train_intervals']}"
                f" heldout={counts['n_heldout_intervals']} rep={counts['n_rep_intervals']}"
            )
            if not args.dry_run:
                write_run_metadata(version_dir, metadata)
            written += 1

    print(
        f"\n{'would write' if args.dry_run else 'wrote'} {written}; "
        f"skipped {skipped} (already present); {missing} specs have no version dir"
    )


if __name__ == "__main__":
    main()
