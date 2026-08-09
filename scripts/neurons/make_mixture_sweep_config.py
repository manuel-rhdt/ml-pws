"""Generate a training config sweeping the shared-gain mixture emission.

Every run inherits the hyperparameters and neuron list of an existing joint run
(by default the current best, version_22) so that ``n_states`` and ``rank`` are
the only things that vary.

``n_states=1`` reproduces the plain conditionally-independent Poisson model
exactly, and belongs in the sweep as a *matched control*: it shares this sweep's
epoch budget and code path rather than being an older run trained under
different conditions, so it is the baseline the mixture runs should be compared
against.

Usage:
    python scripts/neurons/make_mixture_sweep_config.py OUT \
        --base-metadata experiments/neurons/joint_neurons/version_22/run_metadata.json \
        --variants 1:1 4:1 8:1 16:1 8:2 16:2 --start-version 100
"""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("output", type=Path, help="Path to write the sweep config JSON")
parser.add_argument(
    "--base-metadata",
    type=Path,
    default=Path("experiments/neurons/joint_neurons/version_22/run_metadata.json"),
    help="run_metadata.json whose model/data settings and neuron list are reused",
)
parser.add_argument(
    "--variants",
    nargs="+",
    default=["1:1", "4:1", "8:1", "16:1", "8:2", "16:2"],
    help="Mixture variants as n_states:rank pairs (default: 1:1 4:1 8:1 16:1 8:2 16:2)",
)
parser.add_argument(
    "--start-version",
    type=int,
    default=100,
    help="Version of the first variant, incrementing by one per variant. Defaults to "
         "100 to stay clear of the existing version_0..25 runs.",
)
parser.add_argument(
    "--epochs", type=int, default=None, help="max_epochs (default: the base run's)"
)
parser.add_argument("--pws-warmup", type=int, default=50)
args = parser.parse_args()

meta = json.loads(args.base_metadata.read_text())
model, data = meta["model"], meta["data"]
epochs = args.epochs if args.epochs is not None else meta["training"]["max_epochs"]

runs = []
for i, variant in enumerate(args.variants):
    n_states, _, rank = variant.partition(":")
    runs.append(
        {
            "neurons": list(meta["neurons"]),
            "name": meta["name"],
            "output_dir": meta["output_dir"],
            "hidden_size": model["hidden_size"],
            "num_layers": model["num_layers"],
            "kernel_size": model["kernel_size"],
            "model_type": model["model_type"],
            "dropout": model["dropout"],
            "lr": model["lr"],
            "n_states": int(n_states),
            "rank": int(rank or 1),
            "version": args.start_version + i,
            "max_epochs": epochs,
            "val_fraction": data["val_fraction"],
            "interval_overlap": data["interval_overlap"],
        }
    )

config = {
    "dataset_path": data["dataset_path"],
    "model_path": "models",
    "N": 5000,
    "M": 256,
    "seq_len": 100,
    "pws_cutoff": data["pws_cutoff"],
    "pws_warmup": args.pws_warmup,
    "models": runs,
}

args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(config, indent=4) + "\n")

print(f"Wrote {args.output}: {len(runs)} runs from {args.base_metadata}")
for r in runs:
    print(
        f"  version_{r['version']:<4d} n_states={r['n_states']:<3d} rank={r['rank']}"
        f"   hidden={r['hidden_size']} dropout={r['dropout']} epochs={r['max_epochs']}"
    )
