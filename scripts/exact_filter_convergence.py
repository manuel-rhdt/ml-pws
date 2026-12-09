"""Particle-number convergence of PWS with the exact likelihood (no neural network).

Runs the filter over the full vector stimulus.  If all stimulus variances are
equal, the log-gains u = A s are independent and the problem separates into one
scalar problem per factor; their summed mutual information is then computed as an
accurate reference for the vector filter.
"""

import argparse
import json
import time
from pathlib import Path

import h5py
import torch

from ml_pws.data.ground_truth import load_ground_truth
from ml_pws.models.multi_factor_model import IndependentAR1Stimulus, NonlinearMultiFactorModel
from ml_pws.mutual_information.protocols import NonlinearMultiFactorLikelihood
from ml_pws.mutual_information.pws import smc_marginal_estimate


def mutual_information(likelihood, stimulus_model, s, x, M, max_batch_particles):
    """Per-trial cumulative MI (N, T) and the filter's ESS fraction."""
    with torch.no_grad():
        log_cond, _ = likelihood.log_prob(s, x, ())
        smc = smc_marginal_estimate(
            stimulus_model, likelihood, x, num_particles=M,
            batch_size=max(1, max_batch_particles // M), resample_interval=1,
        )
    return log_cond.cumsum(-1) - smc.log_marginal, smc.metrics.ess / M


def separated_problems(net, stimulus, s, x):
    """One (likelihood, prior, u_j, y_j) per factor; needs equal stimulus variances."""
    u = (s.permute(0, 2, 1) @ net.alphas.T).permute(0, 2, 1)  # (N, k, T)
    y = (x.permute(0, 2, 1) @ net.basis).permute(0, 2, 1)     # (N, k, T)
    for j in range(net.k):
        scalar = NonlinearMultiFactorModel(
            tau_z=net.tau_z, alphas=[[1.0]], ell=net.ell, sigma=net.sigma,
            loadings=net.gain[j].reshape(1, 1),
        )
        prior = IndependentAR1Stimulus(stimulus.tau, stimulus.variances[:1])
        yield NonlinearMultiFactorLikelihood(scalar), prior, u[:, j:j + 1], y[:, j:j + 1]


def main():
    parser = argparse.ArgumentParser(
        description="Particle-number convergence with the exact likelihood.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", type=Path, required=True, help="Dataset .h5 file.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON.")
    parser.add_argument("--particles", type=int, nargs="+",
                        default=[256, 1024, 4096, 16384, 65536])
    parser.add_argument("--n-trials", type=int, default=64, help="Validation trials used.")
    parser.add_argument("--repeats", type=int, default=3, help="Independent filter runs per M.")
    parser.add_argument("--max-batch-particles", type=int, default=65536,
                        help="trials x particles held in memory at once.")
    args = parser.parse_args()

    with h5py.File(args.data, "r") as f:
        s = torch.from_numpy(f["val/s"][: args.n_trials])
        x = torch.from_numpy(f["val/x"][: args.n_trials])
        truth = load_ground_truth(f)
    net, stimulus = truth.likelihood.net, truth.stimulus_model
    separable = bool(torch.allclose(stimulus.variances, stimulus.variances[0]))

    out = {"data": str(args.data), "n_trials": args.n_trials, "separable": separable, "runs": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for repeat in range(args.repeats):
        for M in args.particles:
            kinds = ["vector", "separated"] if separable else ["vector"]
            for kind in kinds:
                torch.manual_seed(1000 * repeat + M)
                start = time.time()
                if kind == "vector":
                    mi, ess = mutual_information(
                        truth.likelihood, stimulus, s, x, M, args.max_batch_particles)
                    ess_p01 = ess.flatten().quantile(0.01).item()
                else:
                    results = [mutual_information(lik, prior, u, y, M, args.max_batch_particles)
                               for lik, prior, u, y in separated_problems(net, stimulus, s, x)]
                    mi = sum(r[0] for r in results)
                    ess_p01 = min(r[1].flatten().quantile(0.01).item() for r in results)
                run = {"filter": kind, "M": M, "repeat": repeat, "mi": mi.mean(0).tolist(),
                       "mi_per_trial": mi[:, -1].tolist(), "ess_fraction_p01": ess_p01,
                       "seconds": time.time() - start}
                out["runs"].append(run)
                args.output.write_text(json.dumps(out))
                print(f"repeat {repeat} M={M:6d} {kind:9s} MI={run['mi'][-1]:.3f} "
                      f"ESS/M p01={ess_p01:.4f} ({run['seconds']:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
