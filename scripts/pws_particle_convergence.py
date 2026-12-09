"""Particle-number convergence of PWS and ML-PWS for one benchmark result.

Reads the result JSON written by estimate_mi.py, reloads its dataset and trained
conditional model, and repeats the particle filter for a range of particle
numbers M, for the ground-truth and for the learned likelihood.  The same trials
are used at every M, so differences between M are paired.

The SMC estimate of log p(x) is biased downwards at finite M (the bias scales as
1/M), so the mutual information is biased upwards.  The JSON is rewritten after
every run, so a job that hits its walltime keeps what it finished.

Usage
-----
    python scripts/pws_particle_convergence.py \\
        --result experiments/multi_factor_pilot/rank3_N5000.json \\
        --output experiments/multi_factor_pilot/convergence/rank3_N5000.json
"""

import argparse
import json
import time
from pathlib import Path

import h5py
import torch

from ml_pws.data.ground_truth import load_ground_truth
from ml_pws.mutual_information import DoeEstimator
from ml_pws.mutual_information.protocols import GaussianRNNLikelihood
from ml_pws.mutual_information.pws import smc_marginal_estimate


def move_ground_truth(truth, device):
    """Move the ground-truth models' constant tensors to ``device``."""
    models = (truth.stimulus_model, truth.likelihood.net)
    if torch.device(device).type != "cpu" and not all(hasattr(m, "to") for m in models):
        raise SystemExit("this ground-truth model cannot be moved to a GPU yet")
    for model in models:
        if hasattr(model, "to"):
            model.to(device)


def main():
    parser = argparse.ArgumentParser(
        description="Particle-number convergence of PWS and ML-PWS.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--result", type=Path, required=True, help="JSON from estimate_mi.py.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON.")
    parser.add_argument("--particles", type=int, nargs="+",
                        default=[64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384])
    parser.add_argument("--n-trials", type=int, default=256, help="Validation trials used.")
    parser.add_argument("--repeats", type=int, default=3, help="Independent filter runs per M.")
    parser.add_argument("--max-batch-particles", type=int, default=65536,
                        help="trials x particles held in memory at once.")
    parser.add_argument("--device", default="cpu", help="cpu or cuda.")
    args = parser.parse_args()

    # Argument validation makes the GPU wait for the host at every time step
    torch.distributions.Distribution.set_default_validate_args(False)

    result = json.loads(args.result.read_text())
    with h5py.File(result["input"], "r") as f:
        s = torch.from_numpy(f["val/s"][:])
        x = torch.from_numpy(f["val/x"][:])
        truth = load_ground_truth(f)
    s, x = s.to(args.device), x.to(args.device)
    move_ground_truth(truth, args.device)

    if "checkpoints" in result:  # separate selection: only the conditional one matters here
        checkpoints = [Path(result["checkpoints"]["conditional"])]
    else:
        checkpoints = list(Path(result["lightning_logs"]["DoE"]).glob("checkpoints/*.ckpt"))
    if len(checkpoints) != 1:
        raise SystemExit(f"expected one checkpoint, found {checkpoints}")
    doe = DoeEstimator.load_from_checkpoint(checkpoints[0], map_location="cpu")
    doe.eval()
    doe.to(args.device)
    likelihoods = {
        "PWS": truth.likelihood,
        "ML-PWS": GaussianRNNLikelihood(doe.conditional_model),
    }

    # log p(x|s) does not depend on M.  Evaluating it on all trials also checks
    # that the reloaded model is the one that produced the result file.
    log_cond = {}
    for name, likelihood in likelihoods.items():
        with torch.no_grad():
            lp, _ = likelihood.log_prob(s, x, ())
        h = -lp.sum(-1).mean().item()
        expected = result["conditional_entropy"][name][-1]
        if abs(h - expected) > 1e-4 * abs(expected):
            raise SystemExit(f"{name}: H(X|S) = {h}, result file has {expected}")
        log_cond[name] = lp[: args.n_trials].cumsum(-1)

    out = {
        "result": str(args.result),
        "checkpoint": str(checkpoints[0]),
        "n_trials": args.n_trials,
        "device": args.device,
        "runs": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for repeat in range(args.repeats):
        for M in args.particles:
            for name, likelihood in likelihoods.items():
                torch.manual_seed(1000 * repeat + M)
                start = time.time()
                with torch.no_grad():
                    smc = smc_marginal_estimate(
                        truth.stimulus_model,
                        likelihood,
                        x[: args.n_trials],
                        num_particles=M,
                        batch_size=max(1, args.max_batch_particles // M),
                        resample_interval=1,
                    )
                mi = log_cond[name] - smc.log_marginal  # (N, T)
                ess = smc.metrics.ess / M               # (N, T)
                run = {
                    "estimator": name,
                    "M": M,
                    "repeat": repeat,
                    "mi": mi.mean(0).tolist(),
                    "ess_fraction_mean": ess.mean().item(),
                    "ess_fraction_p01": ess.flatten().quantile(0.01).item(),
                    "ess_fraction_min": ess.min().item(),
                    "seconds": time.time() - start,
                }
                out["runs"].append(run)
                args.output.write_text(json.dumps(out))
                print(f"repeat {repeat} M={M:6d} {name:7s} MI={run['mi'][-1]:.4f} "
                      f"ESS/M mean={run['ess_fraction_mean']:.3f} "
                      f"p01={run['ess_fraction_p01']:.4f} ({run['seconds']:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
