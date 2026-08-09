"""Gaussian benchmark for MINE, SMILE, and InfoNCE estimators.

Generates i.i.d. bivariate Gaussian trajectories with a known correlation rho.
At each time step: x_t = rho * s_t + sqrt(1 - rho^2) * eps_t.

Exact MI:  I(S; X) = -T/2 * log(1 - rho^2)

Both the instantaneous (x_t ~ s_t) and lag-1 (x_t ~ s_{t-1}) cases are tested.
The lag-1 case has the same per-step MI but requires temporal awareness to detect.

Usage:
    python tests/test_gaussian_mi.py
"""

import math

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import lightning as L
from lightning.fabric.plugins.environments.lightning import LightningEnvironment
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

from ml_pws.mutual_information import MINEEstimator, SMILEEstimator, InfoNCEEstimator


T = 20

# --------------------------------------------------------------------------- #
# Data                                                                         #
# --------------------------------------------------------------------------- #

def make_instantaneous(N: int, T: int, rho: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """x_t = rho * s_t + noise — MI detectable at t=0 lag."""
    rng = np.random.default_rng(seed)
    s = rng.standard_normal((N, T)).astype(np.float32)
    x = rho * s + math.sqrt(1 - rho**2) * rng.standard_normal((N, T)).astype(np.float32)
    return torch.from_numpy(s), torch.from_numpy(x)


def make_lag1(N: int, T: int, rho: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """x_t = rho * s_{t-1} + noise — MI detectable only at lag 1."""
    rng = np.random.default_rng(seed)
    s = rng.standard_normal((N, T)).astype(np.float32)
    eps = rng.standard_normal((N, T)).astype(np.float32)
    x = np.zeros_like(s)
    x[:, 0] = eps[:, 0]                                      # no signal at t=0
    x[:, 1:] = rho * s[:, :-1] + math.sqrt(1 - rho**2) * eps[:, 1:]
    return torch.from_numpy(s), torch.from_numpy(x)


# --------------------------------------------------------------------------- #
# Training                                                                     #
# --------------------------------------------------------------------------- #

def train_and_eval(
    estimator,
    s_train: torch.Tensor,
    x_train: torch.Tensor,
    s_val: torch.Tensor,
    x_val: torch.Tensor,
    n_epochs: int = 200,
    batch_size: int = 64,
    patience: int = 30,
) -> float:
    train_dl = DataLoader(
        TensorDataset(s_train, x_train), batch_size=batch_size, shuffle=True
    )
    val_dl = DataLoader(
        TensorDataset(s_val, x_val), batch_size=len(s_val), shuffle=False
    )
    ckpt = ModelCheckpoint(monitor="val_mi", mode="max", save_top_k=1)
    trainer = L.Trainer(
        max_epochs=n_epochs,
        callbacks=[EarlyStopping(monitor="val_mi", patience=patience, mode="max"), ckpt],
        log_every_n_steps=1,
        enable_model_summary=False,
        enable_progress_bar=False,
        plugins=[LightningEnvironment()],
    )
    trainer.fit(estimator, train_dl, val_dl)
    if ckpt.best_model_path:
        estimator = estimator.__class__.load_from_checkpoint(ckpt.best_model_path)
    return estimator.mutual_information(s_val, x_val)


# --------------------------------------------------------------------------- #
# Benchmark                                                                    #
# --------------------------------------------------------------------------- #

RHO = 0.8
N_TRAIN, N_VAL = 2000, 500

# Per-step MI is -0.5 * log(1 - rho^2). In the lag-1 case only T-1 pairs carry
# signal, because the first x step is pure noise.
MI_INSTANTANEOUS = -T / 2 * math.log(1 - RHO**2)
MI_LAG1 = -(T - 1) / 2 * math.log(1 - RHO**2)

ESTIMATORS = [
    ("MINE", MINEEstimator, {}),
    ("SMILE", SMILEEstimator, {"clip": 5.0}),
    ("InfoNCE", InfoNCEEstimator, {}),
]

CASES = {
    "instantaneous": (make_instantaneous, MI_INSTANTANEOUS),
    "lag1": (make_lag1, MI_LAG1),
}


def _fit(cls, extra, make_data, seed=42):
    s_tr, x_tr = make_data(N_TRAIN, T, RHO, seed=0)
    s_va, x_va = make_data(N_VAL, T, RHO, seed=1)
    L.seed_everything(seed)
    est = cls(
        dim_s=1, dim_x=1, hidden_dim=256, num_layers=2, seq_len=T, learning_rate=1e-3,
        **extra,
    )
    return train_and_eval(est, s_tr, x_tr, s_va, x_va)


@pytest.mark.slow
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("name,cls,extra", ESTIMATORS, ids=[e[0] for e in ESTIMATORS])
def test_contrastive_estimator_recovers_gaussian_mi(name, cls, extra, case):
    """Each contrastive estimator lands near the analytic MI on a Gaussian channel.

    Tolerances are deliberately loose. These are variational lower bounds trained for a
    fixed budget, not consistent estimators: MINE is high-variance, and InfoNCE is
    capped at log(batch_size) by construction. The assertions therefore check that an
    estimator is in the right place -- positive, not collapsed, not blown up past the
    truth -- which is what catches a real breakage such as a sign error, a broken
    dataloader, or a detached gradient.
    """
    make_data, true_mi = CASES[case]
    mi = _fit(cls, extra, make_data)

    assert math.isfinite(mi), f"{name} returned {mi}"
    assert mi > 0.25 * true_mi, (
        f"{name} collapsed: {mi:.4f} nats vs true {true_mi:.4f} — "
        f"the estimator is not learning the dependence"
    )
    # A variational lower bound should not materially exceed the truth; a little slack
    # covers finite-sample noise in the validation estimate.
    assert mi < true_mi + 1.0, (
        f"{name} exceeded the true MI: {mi:.4f} vs {true_mi:.4f} nats — "
        f"a lower bound should not do this"
    )


if __name__ == "__main__":
    for case, (make_data, true_mi) in CASES.items():
        print(f"\n{case}: true MI = {true_mi:.4f} nats")
        for name, cls, extra in ESTIMATORS:
            print(f"  {name:8s}: {_fit(cls, extra, make_data):7.4f} nats")
