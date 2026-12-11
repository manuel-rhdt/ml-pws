"""Reload every recurrent-critic checkpoint and recompute the number recorded for it.

    python scripts/check_recurrent_checkpoints.py [--critic feedforward]

Fetches data and checkpoints from the data bucket if they are not on disk.  Runs without
a checkpoint are listed, and any of those or any mismatch makes the exit status nonzero.
"""
import argparse
import json
import math
import sys

import h5py
import torch

import recurrent_critic as rc
from evaluate_smile_clip import CASES
from ml_pws.data.remote import ensure_local
from ml_pws.mutual_information import (BilinearScore, InfoNCEEstimator, MINEEstimator, RecurrentScore,
                                       SMILEEstimator)

TOLERANCE = 0.01  # nats; GPU-trained models re-evaluated on a CPU differ by rounding only


def build(estimator, score):
    if estimator == "SMILE":
        return SMILEEstimator(score, clip=5.0)
    if estimator == "MINE":
        return MINEEstimator(score, ema_decay=0.1)
    return InfoNCEEstimator(score)


def main(critic="recurrent"):
    out = rc.OUTPUTS[critic]
    torch.set_num_threads(4)
    checked, worst, bad, missing, diverged = 0, 0.0, [], [], 0
    for model_name, dataset in CASES:
        for seed in range(10):
            with h5py.File(ensure_local(rc.data_path(model_name, dataset, seed))) as f:
                s, x = torch.from_numpy(f["test/s"][:]), torch.from_numpy(f["test/x"][:])
            for estimator in rc.ESTIMATORS:
                run = (model_name, dataset, estimator, seed)
                try:
                    ckpt = ensure_local(rc.checkpoint_path(*run, out=out))
                except FileNotFoundError:
                    missing.append(run)
                    continue
                if critic == "feedforward":
                    score = BilinearScore(s[0].numel(), x[0].numel(), 256, 2)
                else:
                    score = RecurrentScore(s.shape[1] if s.dim() == 3 else 1, x.shape[1] if x.dim() == 3 else 1,
                                           s.shape[-1], rc.HIDDEN[model_name], 2, 32)
                model = build(estimator, score)
                model.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"])
                model.eval()
                recorded = json.loads(rc.result_path(*run, out=out).read_text())["mi"][estimator]
                recorded = recorded["test_mi_js_selected" if estimator == "SMILE" else "test_mi"][0]
                value = model.mutual_information(s, x)
                checked += 1
                if not math.isfinite(recorded) and not math.isfinite(value):
                    diverged += 1
                    continue
                diff = abs(value - recorded)
                worst = max(worst, diff)
                if not diff < TOLERANCE:
                    bad.append((run, diff))
        print(dataset, "checked", checked, f"worst {worst:.1e}", "bad", len(bad), "missing", len(missing), flush=True)
    print(f"{checked} checkpoints reproduce their recorded value to {worst:.1e} nats; "
          f"{len(bad)} mismatches {bad[:5]}; {diverged} diverged in training; "
          f"{len(missing)} runs without a checkpoint")
    sys.exit(bool(bad or missing))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--critic", choices=rc.OUTPUTS, default="recurrent")
    main(parser.parse_args().critic)
