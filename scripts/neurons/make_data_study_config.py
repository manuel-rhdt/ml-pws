"""Generate a training-data-amount study config.

Produces a config.json (consumed unchanged by ``train_models.py``) that trains
the best single-neuron model and the joint model at several training-set
fractions. Comparing the logged ``corr`` and ``val_loss`` across fractions shows
how the correlation metric and (Poisson) log-likelihood improve with more
training data.

The single neuron is selected exactly like ``figure2.py`` does: the
single-neuron model with the highest final-epoch correlation in models.duckdb
(override with ``--neuron``). The joint model's neuron list is read from the
same database.
"""

import argparse
import json
from pathlib import Path

import duckdb

PREFIX = Path(".")
STUDY_DIR = PREFIX / "experiments" / "neurons_data_study"


def best_single_neuron(con) -> int:
    """Single-neuron model with the highest final-epoch correlation."""
    row = con.execute(
        """
        SELECT m.neurons[1] AS neuron
        FROM correlations c
        JOIN models m ON m.model_id = c.model_id
        WHERE len(m.neurons) = 1
          AND c.epoch = (SELECT MAX(c2.epoch) FROM correlations c2
                         WHERE c2.model_id = c.model_id)
        ORDER BY c.correlation DESC
        LIMIT 1
        """
    ).fetchone()
    if row is None:
        raise SystemExit("No single-neuron models found in the database.")
    return int(row[0])


def joint_neurons(con) -> list[int]:
    """Neuron list of the (largest) joint model in the database."""
    row = con.execute(
        """
        SELECT m.neurons
        FROM models m
        WHERE len(m.neurons) > 1
        ORDER BY len(m.neurons) DESC
        LIMIT 1
        """
    ).fetchone()
    if row is None:
        raise SystemExit("No joint model found in the database.")
    return [int(n) for n in row[0]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, help="Path to write config.json")
    parser.add_argument("--db", type=Path, default=Path("models.duckdb"),
                        help="Database with the trained main-experiment models")
    parser.add_argument("--neuron", type=int, default=None,
                        help="Single-neuron index (default: best by correlation)")
    parser.add_argument("--fractions", type=float, nargs="+",
                        default=[0.1, 0.25, 0.5, 0.75, 1.0],
                        help="Training-set fractions to sweep")
    parser.add_argument("--single-epochs", type=int, default=50,
                        help="max_epochs for single-neuron runs")
    parser.add_argument("--joint-epochs", type=int, default=50,
                        help="max_epochs for joint runs")
    parser.add_argument("--seed", type=int, default=0,
                        help="Base seed for the random training-interval subset. "
                             "Repeat r uses seed+r.")
    parser.add_argument("--repeats", type=int, default=1,
                        help="Number of repeated training runs per (model, fraction). "
                             "Each repeat r is written as version r with subsample "
                             "seed (seed + r), giving error bars across repeats.")
    parser.add_argument("--pws-cutoff", type=float, default=5000 / 1e-4,
                        help="Time cutoff (0.1ms units) splitting train vs PWS data")
    parser.add_argument("--interval-overlap", type=int, default=0,
                        help="Overlap between training intervals (0.1ms units). "
                             "0 makes each trajectory a distinct 4s sample.")
    parser.add_argument("--hidden-size", type=int, default=128,
                        help="hidden_size for the joint model (default: 128)")
    parser.add_argument("--dropout", type=float, default=None,
                        help="Dropout rate for the joint model (default: no dropout)")
    parser.add_argument("--no-joint", action="store_true",
                        help="Skip the joint model (single neuron only)")
    args = parser.parse_args()

    con = duckdb.connect(str(args.db), read_only=True)
    neuron = args.neuron if args.neuron is not None else best_single_neuron(con)
    joint = None if args.no_joint else joint_neurons(con)
    con.close()

    runs = []
    for frac in args.fractions:
        tag = f"frac{frac:g}"
        # Repeats live as versions 0..R-1 under the same output_dir, each with its
        # own subsample seed, so the figure can aggregate them into error bars.
        for rep in range(args.repeats):
            seed = args.seed + rep
            runs.append({
                "neurons": [neuron],
                "name": f"neuron_{neuron}_{tag}",
                "output_dir": str(STUDY_DIR / f"neuron_{neuron}_{tag}"),
                "hidden_size": 20,
                "num_layers": 4,
                "kernel_size": 8,
                "model_type": "CNN",
                "version": rep,
                "max_epochs": args.single_epochs,
                "train_fraction": frac,
                "train_subsample_seed": seed,
                "interval_overlap": args.interval_overlap,
            })
            if joint is not None:
                joint_run = {
                    "neurons": joint,
                    "name": f"joint_{tag}",
                    "output_dir": str(STUDY_DIR / f"joint_{tag}"),
                    "hidden_size": args.hidden_size,
                    "num_layers": 4,
                    "kernel_size": 8,
                    "enc_layers": 1,
                    "enc_kernel_size": 20,
                    "model_type": "CNN",
                    "interaction_rank": 32,
                    "version": rep,
                    "max_epochs": args.joint_epochs,
                    "train_fraction": frac,
                    "train_subsample_seed": seed,
                    "interval_overlap": args.interval_overlap,
                }
                if args.dropout is not None:
                    joint_run["dropout"] = args.dropout
                runs.append(joint_run)

    config = {
        "dataset_path": str(PREFIX / "data" / "barmovie0113extended.data"),
        "model_path": str(PREFIX / "models"),
        "N": 5000,
        "M": 256,
        "seq_len": 100,
        "pws_cutoff": args.pws_cutoff,
        "interval_overlap": args.interval_overlap,
        "single_neuron": neuron,
        "fractions": list(args.fractions),
        "repeats": args.repeats,
        "models": runs,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(config, f, indent=4)
    print(f"Wrote {len(runs)} runs to {args.output} "
          f"(single neuron {neuron}, joint={'no' if joint is None else len(joint)}, "
          f"repeats={args.repeats})")


if __name__ == "__main__":
    main()
