"""Check that published checkpoints reproduce the DoE results recorded in the repository.

For each result JSON (as written by `estimate_mi.py --separate-checkpoints`), fetch the
dataset and the two networks from the data bucket if they are not on disk, re-evaluate
the DoE estimate on the same validation trials, and compare it with the stored
trajectory.  The evaluation is deterministic (no sampling, no training), so the numbers
agree up to floating-point differences between machines; the default tolerance is
1e-3 nats at every time step.

Particle-filter estimates (PWS, ML-PWS) are not checked here: they are Monte Carlo
averages, so reproducing them needs a statistical comparison and far more compute.

Usage:
    python scripts/check_reproduction.py experiments/mixed_factor/clip5/d20_rank5.json ...
    python scripts/check_reproduction.py --tol 1e-3 experiments/mixed_factor/clip5/d20_rank*.json
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

from ml_pws.data.remote import RemoteDataError, ensure_local
from ml_pws.mutual_information import DoeEstimator


def load_networks(doe: DoeEstimator, checkpoints: dict[str, str], root: Path) -> None:
    """Load each network's weights from the checkpoint selected on its own loss."""
    for name, rel in checkpoints.items():
        path = ensure_local(rel, root)
        state = torch.load(path, map_location="cpu")["state_dict"]
        prefix = f"{name}_model."
        getattr(doe, f"{name}_model").load_state_dict(
            {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        )


def doe_trajectory(result: dict, root: Path) -> np.ndarray:
    """DoE mutual information (nats) against time step, re-evaluated from checkpoints."""
    params = result["params"]
    with h5py.File(ensure_local(result["input"], root), "r") as f:
        s_val = torch.from_numpy(f["val/s"][:])
        x_val = torch.from_numpy(f["val/x"][:])
    # DoE expects (N, seq_len, dim); the files hold (N, dim, seq_len) or (N, seq_len).
    s = s_val.transpose(1, 2) if s_val.dim() == 3 else s_val.unsqueeze(-1)
    x = x_val.transpose(1, 2) if x_val.dim() == 3 else x_val.unsqueeze(-1)

    doe = DoeEstimator(
        input_dim=s.shape[-1],
        output_dim=x.shape[-1],
        hidden_dim=params["hidden_size"],
        num_layers=params["num_layers"],
        learning_rate=params["learning_rate"],
        rank=params["rank"],
        grad_clip=params.get("grad_clip"),
    )
    load_networks(doe, result["checkpoints"], root)
    doe.eval()
    with torch.no_grad():
        log_cond = doe.conditional_model.log_probability(s, x)   # (N, T)
        log_marg = doe.marginal_model.log_probability(x)         # (N, T)
    return (log_cond - log_marg).cumsum(-1).mean(0).double().numpy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("results", nargs="+", type=Path, help="estimate_mi.py result JSONs")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root")
    parser.add_argument("--tol", type=float, default=1e-3,
                        help="largest allowed |difference| in nats at any time step")
    args = parser.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    failures = 0
    for path in args.results:
        result = json.loads(path.read_text())
        try:
            got = doe_trajectory(result, args.root.resolve())
        except (RemoteDataError, FileNotFoundError) as exc:
            print(f"ERROR {path}: {exc}")
            failures += 1
            continue
        want = np.asarray(result["mi"]["DoE"])
        err = float(np.max(np.abs(got - want)))
        ok = got.shape == want.shape and err <= args.tol
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {path}: DoE {got[-1]:.4f} nats "
              f"(recorded {want[-1]:.4f}), max |diff| {err:.2e} over {len(want)} steps")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
