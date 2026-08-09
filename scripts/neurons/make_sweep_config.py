"""Generate a hyperparameter sweep config for the joint model.

Produces a config.json (consumed unchanged by ``train_models.py``) containing the
cross product of the requested hidden sizes and dropout rates, each run assigned a
new ``version`` of the same model name so the existing output layout, ingest and
figure scripts keep working. The neuron list and all other settings are copied
from an existing config, so runs differ only along the swept axes.

``--replicates`` repeats every combination. This is not redundant: two runs of one
config differ only by random init and batch order, so the spread between them is
the run-to-run noise floor. Without it a ranking cannot be distinguished from
seed variance -- in the hidden-size sweep the floor came out at 9.1e-5 in
val_loss, against which the differences between sizes were 6-17x and therefore
real, while the differences in ``corr`` were entirely inside the noise.

Note that ``version_0`` of the joint model was trained before the held-out
validation split existed, so its ``val_loss`` is computed on a different set and is
not comparable to these runs.
"""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path, help="Path to write the sweep config.json")
parser.add_argument(
    "--base-config",
    type=Path,
    default=Path("experiments/neurons/config.json"),
    help="Config to copy the joint-model spec from",
)
parser.add_argument(
    "--hidden-sizes", type=int, nargs="+", required=True, help="Hidden sizes to sweep"
)
parser.add_argument(
    "--dropouts",
    type=float,
    nargs="+",
    default=[0.0],
    help="Dropout rates to sweep (Dropout1d after each hidden block)",
)
parser.add_argument(
    "--replicates",
    type=int,
    default=1,
    help="Runs per combination; >1 measures the run-to-run noise floor",
)
parser.add_argument(
    "--start-version",
    type=int,
    required=True,
    help="First version number to assign; must not collide with existing runs",
)
parser.add_argument("--epochs", type=int, default=20, help="max_epochs per run")
args = parser.parse_args()

with open(args.base_config) as f:
    base = json.load(f)

joint = [m for m in base["models"] if len(m["neurons"]) > 1]
if len(joint) != 1:
    raise SystemExit(
        f"Expected exactly one joint model in {args.base_config}, found {len(joint)}"
    )
joint = joint[0]

runs = []
version = args.start_version
for hidden_size in args.hidden_sizes:
    for dropout in args.dropouts:
        for _ in range(args.replicates):
            spec = dict(joint)
            spec["hidden_size"] = hidden_size
            spec["dropout"] = dropout
            spec["version"] = version
            spec["max_epochs"] = args.epochs
            runs.append(spec)
            version += 1

# Guard against silently colliding with runs that already exist: train_models.py
# skips any spec whose checkpoint dir is populated, so a collision would quietly
# drop runs from the sweep rather than fail.
out_dir = Path(joint["output_dir"])
existing = sorted(
    int(p.name.split("_")[1])
    for p in out_dir.glob("version_*")
    if p.name.split("_")[-1].isdigit()
)
clash = sorted({s["version"] for s in runs}.intersection(existing))
if clash:
    raise SystemExit(
        f"versions {clash} already exist under {out_dir}; "
        f"pass --start-version {max(existing) + 1} or higher"
    )

config = {k: v for k, v in base.items() if k != "models"}
config["models"] = runs

args.output.parent.mkdir(parents=True, exist_ok=True)
with open(args.output, "w") as f:
    json.dump(config, f, indent=4)

print(f"Wrote {args.output}: {len(runs)} runs, {args.epochs} epochs each")
print(f"  existing versions under {out_dir}: {existing}")
for spec in runs:
    print(
        f"  version_{spec['version']:<3d} hidden_size={spec['hidden_size']:<4d} "
        f"dropout={spec['dropout']}"
    )
