"""Evaluate the trained recurrent-critic SMILE models at several clip values tau.

Reads the checkpoints in experiments/recurrent_critic/checkpoints (fetched from the data
bucket if missing; they are selected on the Jensen-Shannon loss, which does not depend on
tau) and writes the test-set estimates (nats) to experiments/recurrent_critic/smile_clip.json.
At tau = 5 each value must match the one recorded when the model was trained.

    python scripts/evaluate_smile_clip.py
"""
import json
import math

import h5py
import torch

import recurrent_critic as rc
from ml_pws.data.remote import ensure_local
from ml_pws.mutual_information import RecurrentScore, SMILEEstimator
from ml_pws.mutual_information.contrastive_mi import logmeanexp_nodiag

OUT = rc.OUT / "smile_clip.json"
TAUS = [1.0, 3.0, 5.0, 10.0, 20.0, math.inf]
CASES = [("nonlinear", f"nonlinear_alpha{v:.1f}") for v in [0.1] + [0.5 * i for i in range(1, 21)]]
CASES += [("nonlinear", f"nonlinear_beta{float(v):.1f}") for v in [0.1] + list(range(1, 21))]
CASES += [("latent", f"latent_factor_N{n}") for n in [100, 200, 500, 1000, 2000, 5000, 10000]]


def evaluate(model_name, dataset, seed):
    with h5py.File(ensure_local(rc.data_path(model_name, dataset, seed))) as f:
        s, x = torch.from_numpy(f["test/s"][:]), torch.from_numpy(f["test/x"][:])
    score = RecurrentScore(s.shape[1] if s.dim() == 3 else 1, x.shape[1] if x.dim() == 3 else 1,
                           s.shape[-1], rc.HIDDEN[model_name], 2, 32)
    model = SMILEEstimator(score, clip=5.0)
    ckpt = ensure_local(rc.checkpoint_path(model_name, dataset, "SMILE", seed))
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"])
    model.eval()
    with torch.no_grad():
        scores = model._score_matrix(s, x)
        joint = scores.diagonal().mean().item()
        return [joint - logmeanexp_nodiag(scores if math.isinf(t) else scores.clamp(-t, t)).item()
                for t in TAUS]


def main():
    torch.set_num_threads(4)
    results, worst = {}, 0.0
    for model_name, dataset in CASES:
        values = {str(t): [] for t in TAUS}
        for seed in range(10):
            for t, v in zip(TAUS, evaluate(model_name, dataset, seed)):
                values[str(t)].append(v)
            run = json.loads(rc.result_path(model_name, dataset, "SMILE", seed).read_text())
            worst = max(worst, abs(values["5.0"][-1] - run["mi"]["SMILE"]["test_mi_js_selected"][0]))
        results[dataset] = values
        print(dataset, f"(largest tau=5 deviation so far: {worst:.1e} nats)", flush=True)
    # GPU-trained models re-evaluated on a CPU differ only by floating-point rounding
    assert worst < 0.01, f"tau=5 does not reproduce the recorded values: off by {worst} nats"
    OUT.write_text(json.dumps({"taus": [str(t) for t in TAUS], "mi_test_nats": results}))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
