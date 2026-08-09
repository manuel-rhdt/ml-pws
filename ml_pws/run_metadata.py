"""Per-run metadata sidecar written alongside each trained model.

Lightning's ``hparams.yaml`` records the arguments ``SpikeModel`` was constructed
with, which is strictly less than what is needed to *interpret* a run: it stores
``n_neurons`` (a count) but not which neurons, and knows nothing about the
dataset, the train/validation split, or how much data the run actually saw.

Downstream tools therefore had to reconstruct those facts from whichever config
was believed to have launched the run. That reconstruction is exactly what
silently reported the wrong training-set size in the data-study figure: it
recomputed the interval count from the config and got the pre-split number.
Recording what the run actually used removes the whole class of error, and lets
tools read it with ``json.load`` rather than importing torch to open a
checkpoint.

The file lives at ``<output_dir>/version_<n>/run_metadata.json``.
"""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

RUN_METADATA_FILENAME = "run_metadata.json"

# Bump when the layout below changes incompatibly, so readers can tell.
SCHEMA_VERSION = 1


def git_provenance(cwd=None) -> dict:
    """Current commit and dirty flag, or ``None`` values outside a git checkout."""

    def _git(*args):
        try:
            out = subprocess.run(
                ["git", *args],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "git_commit": commit,
        "git_dirty": None if status is None else bool(status),
    }


def build_run_metadata(
    *,
    name,
    version,
    output_dir,
    neurons,
    model: dict,
    data: dict,
    training: dict,
    splits: dict,
    cwd=None,
) -> dict:
    """Assemble the metadata record.

    Args:
        name: Model name (e.g. ``joint_neurons``).
        version: Run version number.
        output_dir: Model output directory the version dir sits under.
        neurons: Neuron **indices** the model was trained on, in channel order.
            This is the field that cannot be recovered from the checkpoint, and
            getting it wrong is silent rather than fatal: output channel *i*
            corresponds to ``neurons[i]``, so a reordered list yields a
            confidently wrong estimate.
        model: Architecture hyperparameters.
        data: Dataset path and split/estimation parameters.
        training: Optimisation settings.
        splits: Realised interval counts -- what the run actually saw, not what
            a config implies it should have seen.
        cwd: Directory to resolve git provenance from.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "name": name,
        "version": int(version),
        "output_dir": str(output_dir),
        "neurons": [int(n) for n in neurons],
        "model": dict(model),
        "data": dict(data),
        "training": dict(training),
        "splits": dict(splits),
        "provenance": {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **git_provenance(cwd),
        },
    }


def write_run_metadata(version_dir, metadata: dict) -> Path:
    """Write ``metadata`` into ``version_dir``, returning the path written."""
    version_dir = Path(version_dir)
    version_dir.mkdir(parents=True, exist_ok=True)
    path = version_dir / RUN_METADATA_FILENAME
    with open(path, "w") as f:
        json.dump(metadata, f, indent=4)
    return path


def find_run_metadata(path) -> Path:
    """Locate the sidecar given a version directory *or* a checkpoint path.

    Accepts a checkpoint so callers can pass ``--checkpoint`` straight through:
    checkpoints live at ``<version_dir>/checkpoints/<file>.ckpt``.
    """
    path = Path(path)
    if path.is_dir():
        candidates = [path / RUN_METADATA_FILENAME]
    else:
        candidates = [
            path.parent.parent / RUN_METADATA_FILENAME,  # version_dir/checkpoints/x.ckpt
            path.parent / RUN_METADATA_FILENAME,  # version_dir/x.ckpt
        ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No {RUN_METADATA_FILENAME} found for {path}. Runs trained before this "
        f"file existed can be backfilled with scripts/neurons/backfill_run_metadata.py. "
        f"Looked in: {', '.join(str(c) for c in candidates)}"
    )


def load_run_metadata(path) -> dict:
    """Load the sidecar for a version directory or checkpoint path."""
    with open(find_run_metadata(path)) as f:
        return json.load(f)
