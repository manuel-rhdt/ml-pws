"""The multi-factor benchmark likelihood, checked against independent references."""

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import h5py
import pytest
import torch

from ml_pws.data.ground_truth import load_ground_truth
from ml_pws.models.multi_factor_model import (
    IndependentAR1Stimulus,
    NonlinearMultiFactorModel,
    orthogonal_loadings,
)
from ml_pws.models.nonlinear_latent_factor_model import NonlinearLatentFactorModel
from ml_pws.mutual_information.protocols import NonlinearMultiFactorLikelihood


def _model(d=5, alphas=(1.0, -1.0, 0.5)):
    loadings = orthogonal_loadings(d, len(alphas), math.sqrt(2.0), seed=3)
    return NonlinearMultiFactorModel(
        tau_z=3.0, alphas=alphas, ell=1.0, sigma=0.5, loadings=loadings
    )


def _dense_log_prob(model, s, x):
    """log N(x_{1:T}; 0, C(s)) from the full (T d, T d) covariance."""
    T = s.shape[0]
    lag = torch.arange(T, dtype=torch.float64)
    corr = model.rho_z ** (lag[:, None] - lag[None, :]).abs()
    a = model.alphas.double()
    u = s.double() @ a.T if a.ndim == 2 else a * s.double()[:, None]
    c = model.ell * torch.exp(u)  # (T, k)
    w = model.loadings.double()
    cov = torch.einsum("ij,mj,tj,uj,tu->tium", w, w, c, c, corr)
    cov = cov.reshape(T * model.d, T * model.d)
    cov += model.sigma ** 2 * torch.eye(T * model.d, dtype=torch.float64)
    dist = torch.distributions.MultivariateNormal(torch.zeros(T * model.d, dtype=torch.float64), cov)
    return dist.log_prob(x.double().reshape(-1)).item()


@pytest.mark.parametrize("d", [3, 5])
def test_kalman_likelihood_matches_dense_gaussian(d):
    torch.manual_seed(0)
    model = _model(d=d)
    s = torch.randn(4, 7)
    x, _ = model.simulate(s)
    lik = NonlinearMultiFactorLikelihood(model)
    lp, _ = lik.log_prob(s[:, None, :], x.transpose(1, 2), ())
    expected = [_dense_log_prob(model, s[i], x[i]) for i in range(len(s))]
    assert lp.sum(-1).tolist() == pytest.approx(expected, rel=1e-4)


def test_blockwise_evaluation_matches_full_sequence():
    torch.manual_seed(1)
    model = _model()
    s = torch.randn(3, 10)
    x, _ = model.simulate(s)
    s, x = s[:, None, :], x.transpose(1, 2)
    lik = NonlinearMultiFactorLikelihood(model)
    full, _ = lik.log_prob(s, x, ())
    first, state = lik.log_prob(s[..., :4], x[..., :4], ())
    second, _ = lik.log_prob(s[..., 4:], x[..., 4:], state)
    torch.testing.assert_close(torch.cat([first, second], dim=-1), full)


def test_single_factor_reduces_to_latent_factor_model():
    torch.manual_seed(2)
    old = NonlinearLatentFactorModel(tau_z=3.0, alpha=1.0, beta=0.0, ell=1.0, sigma=0.5, d=2)
    new = NonlinearMultiFactorModel(
        tau_z=3.0, alphas=[1.0], ell=1.0, sigma=0.5, loadings=torch.ones(2, 1)
    )
    x_t, s_t = torch.randn(6, 2), torch.randn(6)
    z, v = torch.randn(6), torch.rand(6)
    lp_old, z_old, v_old = old.kalman_step(x_t, s_t, z, v)
    lp_new, z_new, v_new = new.kalman_step(x_t, s_t, z[:, None], v[:, None])
    torch.testing.assert_close(lp_new, lp_old)
    torch.testing.assert_close(z_new[:, 0], z_old)
    torch.testing.assert_close(v_new[:, 0], v_old)


def test_vector_stimulus_with_unequal_loadings_matches_dense_gaussian():
    torch.manual_seed(3)
    mixing = torch.linalg.qr(torch.randn(3, 3))[0]
    loadings = orthogonal_loadings(5, 3, [1.4, 1.0, 0.5], seed=4)
    torch.testing.assert_close(loadings.norm(dim=0), torch.tensor([1.4, 1.0, 0.5]))
    model = NonlinearMultiFactorModel(
        tau_z=3.0, alphas=mixing, ell=1.0, sigma=0.5, loadings=loadings
    )
    s = torch.randn(4, 7, 3)
    x, _ = model.simulate(s)
    lik = NonlinearMultiFactorLikelihood(model)
    lp, _ = lik.log_prob(s.transpose(1, 2), x.transpose(1, 2), ())
    expected = [_dense_log_prob(model, s[i], x[i]) for i in range(len(s))]
    assert lp.sum(-1).tolist() == pytest.approx(expected, rel=1e-4)


def test_ar1_stimulus_statistics_and_density():
    torch.manual_seed(4)
    stim = IndependentAR1Stimulus(tau=5.0, variances=[2.0, 0.5])
    s, (last,) = stim.propagate(stim.initial_state(200_000), 40)
    torch.testing.assert_close(s[:, :, -1].var(0), stim.variances, rtol=0.02, atol=0.0)
    torch.testing.assert_close(last, s[:, :, -1])
    lp, _ = stim.evaluate(stim.initial_state(3), s[:3])
    previous = torch.cat([torch.zeros(3, 2, 1), s[:3, :, :-1]], dim=-1)
    std = stim.innovation_std[None, :, None]
    expected = torch.distributions.Normal(stim.rho * previous, std).log_prob(s[:3]).sum(1)
    torch.testing.assert_close(lp, expected)


def test_mixed_factor_pipeline(tmp_path):
    """Dataset script, reload, mixing statistics, and a very short estimator run."""
    root = Path(__file__).resolve().parents[1]
    data, result = tmp_path / "mixed.h5", tmp_path / "result.json"

    def run(*args):
        subprocess.run([sys.executable, *map(str, args)], cwd=root, check=True)

    run("scripts/generate_mixed_factor_dataset.py", "-o", data,
        "--n-train", 128, "--n-val", 32, "--seq-len", 20)
    with h5py.File(data, "r") as f:
        assert f["val/s"].shape == (32, 5, 20) and f["val/x"].shape == (32, 20, 20)
        truth = load_ground_truth(f)
    net, stim = truth.likelihood.net, truth.stimulus_model
    torch.testing.assert_close(net.alphas @ net.alphas.T, torch.eye(5), rtol=0.0, atol=1e-5)
    cov_u = (net.alphas * stim.variances) @ net.alphas.T
    torch.testing.assert_close(cov_u.diagonal(), torch.ones(5), rtol=0.0, atol=1e-5)
    torch.testing.assert_close(net.gain ** 2, torch.tensor([2.0, 1.0, 0.5, 0.25, 0.125]))

    run("scripts/estimate_mi.py", "-i", data, "-o", result, "--estimators",
        "DoE", "PWS", "ML-PWS", "--rank", 2, "--n-epochs", 4, "--pws-particles", 64,
        "--separate-checkpoints", "--grad-clip", 5)
    report = json.loads(result.read_text())
    assert all(math.isfinite(report["mi"][name][-1]) for name in ("DoE", "PWS", "ML-PWS"))

    # each network comes from the epoch that is best for its own validation loss
    metrics = Path(report["lightning_logs"]["DoE"]) / "metrics.csv"
    with metrics.open() as f:
        rows = [r for r in csv.DictReader(f) if r.get("val_loss_cond")]
    for name, column in (("conditional", "val_loss_cond"), ("marginal", "val_loss_marg")):
        best = min(rows, key=lambda r: float(r[column]))["epoch"]
        assert Path(report["checkpoints"][name]).name == f"best-{name}-epoch={best}.ckpt"

    # reloading checks H(X|S) against the result file, so a wrong checkpoint fails
    run("scripts/pws_particle_convergence.py", "--result", result, "--output",
        tmp_path / "conv.json", "--particles", 32, "--n-trials", 8, "--repeats", 1)

    separable, out = tmp_path / "separable.h5", tmp_path / "filter.json"
    run("scripts/generate_mixed_factor_dataset.py", "-o", separable, "--n-train", 8,
        "--n-val", 8, "--seq-len", 5, "--stim-variances", 1, 1, 1, 1, 1)
    run("scripts/exact_filter_convergence.py", "--data", separable, "--output", out,
        "--particles", 4096, "--n-trials", 8, "--repeats", 1)
    values = {r["filter"]: r["mi"][-1] for r in json.loads(out.read_text())["runs"]}
    assert values["vector"] == pytest.approx(values["separated"], abs=0.3)


def test_stop_waits_until_both_losses_are_stale():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from estimate_mi import StopWhenAllStale

    class Trainer:
        sanity_checking = False
        should_stop = False

    stopper, trainer = StopWhenAllStale(("a", "b"), patience=2), Trainer()
    stopped = []
    for a, b in [(5, 5), (6, 4), (6, 3), (6, 3), (6, 3)]:
        trainer.callback_metrics = {"a": a, "b": b}
        stopper.on_validation_end(trainer, None)
        stopped.append(trainer.should_stop)
    assert stopped == [False, False, False, False, True]


def test_gradient_clipping_acts_on_each_network_separately():
    from ml_pws.mutual_information import DoeEstimator

    model = DoeEstimator(1, 3, 8, 1, rank=1, grad_clip=5.0)
    for p in model.conditional_model.parameters():
        p.grad = torch.full_like(p, 10.0)
    for p in model.marginal_model.parameters():
        p.grad = torch.full_like(p, 1e-3)
    model.on_before_optimizer_step(None)

    def norm(net):
        return torch.cat([p.grad.flatten() for p in net.parameters()]).norm().item()

    assert norm(model.conditional_model) == pytest.approx(5.0, rel=1e-4)
    small = next(model.marginal_model.parameters()).grad
    torch.testing.assert_close(small, torch.full_like(small, 1e-3))


def test_moving_the_ground_truth_keeps_it_usable():
    from ml_pws.models.multi_factor_model import (
        IndependentAR1Stimulus, NonlinearMultiFactorModel, orthogonal_loadings)

    model = NonlinearMultiFactorModel(3.0, torch.eye(2), 1.0, 0.5,
                                      orthogonal_loadings(4, 2, 1.0, 0)).to("meta")
    stimulus = IndependentAR1Stimulus(50.0, [1.0, 0.5]).to("meta")
    for value in (model.alphas, model.loadings, model.gain, model.basis,
                  stimulus.variances, stimulus.innovation_std):
        assert value.device.type == "meta"
