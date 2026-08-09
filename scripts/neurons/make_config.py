import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path, help="Path to write config.json")
parser.add_argument("--single-epochs", type=int, default=10, help="max_epochs for single-neuron models")
parser.add_argument("--joint-epochs", type=int, default=10, help="max_epochs for the joint model")
parser.add_argument("--pws-cutoff", type=float, default=5000 / 1e-4, help="time cutoff in 0.1ms units splitting train vs PWS data")
parser.add_argument("--pws-warmup", type=int, default=50, help="real-history bins prepended to each PWS interval to warm up the model/SMC before scoring (0 = legacy silent start)")
parser.add_argument("--neurons", type=int, nargs="*", help="Specific neuron indices for joint model (default: 0-49)")
args = parser.parse_args()

PREFIX = Path(".")

runs = []

# Single neuron models
for n in args.neurons:
    for version in range(1):
        runs.append(
            {
                "neurons": [n],
                "name": f"neuron_{n}",
                "output_dir": str(PREFIX / "experiments" / "neurons" / f"neuron_{n}"),
                "hidden_size": 20,
                "num_layers": 4,
                "kernel_size": 8,
                "model_type": "CNN",
                "version": version,
                "max_epochs": args.single_epochs,
            }
        )

# Joint model
for version in range(1):
    runs.append(
        {
            "neurons": args.neurons,
            "name": "joint_neurons",
            "output_dir": str(PREFIX / "experiments" / "neurons" / "joint_neurons"),
            "hidden_size": 128,
            "num_layers": 4,
            "kernel_size": 8,
            "enc_layers": 1,
            "enc_kernel_size": 20,
            "model_type": "CNN",
            "interaction_rank": 32,
            "version": version,
            "max_epochs": args.joint_epochs,
        }
    )

config = {
    "dataset_path": str(PREFIX / "data" / "barmovie0113extended.data"),
    "model_path": str(PREFIX / "models"),
    "N": 5000,
    "M": 256,
    "seq_len": 100,
    "pws_cutoff": args.pws_cutoff,
    "pws_warmup": args.pws_warmup,
    "models": runs,
}

args.output.parent.mkdir(parents=True, exist_ok=True)
with open(args.output, "w") as f:
    json.dump(config, f, indent=4)
