"""Recurrent-critic contrastive runs: the settings, how to train one, where its files go.

This is the single definition of the runs behind the recurrent-critic SI figures; the
cluster and Modal (scripts/modal_recurrent_critic.py) both go through it.

    python scripts/recurrent_critic.py run latent latent_factor_N2000 SMILE 3
    python scripts/recurrent_critic.py collect RUN_DIR latent latent_factor_N2000 SMILE 3

``run`` trains one model in a work directory and then collects it.  ``collect`` copies a
finished run's result JSON and the checkpoint behind the reported number to

    experiments/recurrent_critic/<model>/<estimator>/seed<k>/<dataset>.json    (in git)
    experiments/recurrent_critic/checkpoints/<model>/<estimator>/seed<k>/<dataset>.ckpt
                                                                    (in the data bucket)

The reported checkpoint is the one with the best validation value, except for SMILE,
where it is the one with the lowest validation Jensen-Shannon loss.

``--critic feedforward`` trains the feed-forward critic of the main text with the same
batch size, patience and checkpoint rule, so that only the architecture differs.  Its
files go to experiments/feedforward_critic_b256/.
"""
import argparse
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

OUT = Path("experiments/recurrent_critic")
FEEDFORWARD_OUT = Path("experiments/feedforward_critic_b256")
OUTPUTS = {"recurrent": OUT, "feedforward": FEEDFORWARD_OUT}
BATCH = 256
HIDDEN = {"nonlinear": 32, "latent": 64}
ESTIMATORS = ["InfoNCE", "MINE", "SMILE"]


def data_path(model: str, dataset: str, seed: int) -> Path:
    """Training data.  Nonlinear runs share one dataset; latent runs have one per seed."""
    if model == "nonlinear":
        return Path("data/nonlinear_model") / f"{dataset}.h5"
    return Path("data/latent_factor_budget") / f"seed{seed}" / f"{dataset}.h5"


def n_train(model: str, dataset: str) -> int:
    return 1000 if model == "nonlinear" else int(re.fullmatch(r"latent_factor_N(\d+)", dataset)[1])


def patience(n: int) -> int:
    """At least 50 epochs and at least ~800 gradient steps."""
    return max(50, math.ceil(800 / math.ceil(n / BATCH)))


def critic_flags(critic: str, model: str) -> list[str]:
    if critic == "feedforward":
        return ["--score-fn", "bilinear", "--hidden-size", "256", "--num-layers", "2"]
    return ["--score-fn", "lstm", "--hidden-size", str(HIDDEN[model]), "--num-layers", "2", "--embed-dim", "32"]


def train_command(model: str, dataset: str, estimator: str, seed: int, output: Path,
                  critic: str = "recurrent") -> list[str]:
    return [sys.executable, "scripts/estimate_contrastive_mi.py",
            "-i", str(data_path(model, dataset, seed)), "-o", str(output),
            "--estimators", estimator, *critic_flags(critic, model),
            "--batch-size", str(BATCH), "--n-epochs", "5000",
            "--patience", str(patience(n_train(model, dataset))),
            "--n-seeds", "1", "--seed", str(seed), "--smile-clip", "5"]


def result_path(model, dataset, estimator, seed, out=OUT) -> Path:
    return out / model / estimator / f"seed{seed}" / f"{dataset}.json"


def checkpoint_path(model, dataset, estimator, seed, out=OUT) -> Path:
    return out / "checkpoints" / model / estimator / f"seed{seed}" / f"{dataset}.ckpt"


def collect(run_dir: Path, model, dataset, estimator, seed, out=OUT, result=True):
    """Copy a finished run's checkpoint (and, unless ``result=False``, JSON) into place."""
    prefix = "bestjs-" if estimator == "SMILE" else "best-"
    found = list(run_dir.glob(f"logs/{dataset}/{estimator}/version_*/checkpoints/{prefix}*.ckpt"))
    if len(found) != 1:
        raise SystemExit(f"{run_dir}: expected one {prefix}*.ckpt for {dataset} {estimator}, found {found}")
    ckpt = checkpoint_path(model, dataset, estimator, seed, out)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(found[0], ckpt)
    if result:
        target = result_path(model, dataset, estimator, seed, out)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run_dir / f"{dataset}.json", target)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run")
    p_col = sub.add_parser("collect")
    p_col.add_argument("run_dir", type=Path)
    for p in (p_run, p_col):
        p.add_argument("model", choices=HIDDEN)
        p.add_argument("dataset")
        p.add_argument("estimator", choices=ESTIMATORS)
        p.add_argument("seed", type=int)
    p_run.add_argument("--work-dir", type=Path, help="default: a directory under <output directory>/work")
    for p in (p_run, p_col):
        p.add_argument("--critic", choices=OUTPUTS, default="recurrent")
    args = parser.parse_args()
    key = (args.model, args.dataset, args.estimator, args.seed)
    out = OUTPUTS[args.critic]

    if args.command == "run":
        run_dir = args.work_dir or out / "work" / args.model / args.estimator / f"seed{args.seed}" / args.dataset
        run_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(train_command(*key, run_dir / f"{args.dataset}.json", critic=args.critic), check=True)
    else:
        run_dir = args.run_dir
    collect(run_dir, *key, out=out)


if __name__ == "__main__":
    main()
