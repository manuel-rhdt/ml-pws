"""The filter's GPU-friendly code paths against their plain counterparts (run on the CPU)."""

import numpy as np
import pytest
import torch
from torch.distributions import LowRankMultivariateNormal

from ml_pws.models.gaussian_rnn import ConditionalGaussianRNN, low_rank_gaussian_log_prob
from ml_pws.mutual_information.particle_filter import ParticleFilter


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-10), (torch.float32, 1e-4)])
def test_low_rank_log_prob_matches_torch_in_value_and_gradient(dtype, tol):
    torch.manual_seed(0)
    inputs = [torch.randn(7, 6, dtype=dtype), torch.randn(7, 6, dtype=dtype),
              0.3 * torch.randn(7, 6, dtype=dtype), torch.randn(7, 6, 3, dtype=dtype)]

    def reference(value, mean, log_diag, factor):
        return LowRankMultivariateNormal(mean, factor, log_diag.exp()).log_prob(value)

    results = []
    for function in (reference, low_rank_gaussian_log_prob):
        leaves = [v.clone().requires_grad_() for v in inputs]
        out = function(*leaves)
        results.append((out.detach(), torch.autograd.grad(out.sum(), leaves)))
    torch.testing.assert_close(results[1][0], results[0][0], rtol=tol, atol=tol)
    for got, want in zip(results[1][1], results[0][1]):
        torch.testing.assert_close(got, want, rtol=10 * tol, atol=10 * tol)


def test_low_rank_log_prob_gives_nan_for_unusable_input():
    value, mean, log_diag = torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(2, 3)
    factor = torch.ones(2, 3, 2)
    factor[1, 0, 0] = float("nan")
    out = low_rank_gaussian_log_prob(value, mean, log_diag, factor)
    assert torch.isfinite(out[0]) and torch.isnan(out[1])


@pytest.mark.parametrize("rank", [0, 2])
def test_step_matches_the_full_sequence_distribution(rank):
    torch.manual_seed(1)
    net = ConditionalGaussianRNN(2, 4, 8, num_layers=2, rank=rank).eval()
    s, x = torch.randn(3, 5, 2), torch.randn(3, 5, 4)
    with torch.no_grad():
        want = net.log_probability(s, x)
        hc, x_prev, got = None, torch.zeros(3, 4), []
        for t in range(5):
            hc, lp = net.step(s[:, t], x[:, t], x_prev, hc)
            got.append(lp)
            x_prev = x[:, t]
    torch.testing.assert_close(torch.stack(got, dim=1), want)


class _Walk:
    """x_t = s_t + noise with s_t an AR(1) process; the state records s."""

    def initial_state(self, n, device=None):
        return (torch.zeros(n, device=device),)

    def propagate(self, state, n_steps):
        s, out = state[0], []
        for _ in range(n_steps):
            s = 0.8 * s + torch.randn_like(s)
            out.append(s)
        return torch.stack(out, dim=-1).unsqueeze(1), (s.clone(),)


class _Noise:
    def initial_state(self, n, device=None):
        return ()

    def log_prob(self, s, x, state):
        return torch.distributions.Normal(s, 0.7).log_prob(x).sum(1), state


def test_fixed_shape_resampling_only_changes_the_batch_elements_that_need_it():
    torch.manual_seed(2)
    pf = ParticleFilter(_Walk(), _Noise(), torch.zeros(2, 1, 4), n_particles=5)
    before = torch.arange(10.0)
    pf.stimulus_state = (before.clone(),)
    # first element: all weight on particle 3; second: uniform
    pf.weights = torch.tensor([[-1e9, -1e9, -1e9, 0.0, -1e9], [-1.0] * 5])
    pf.log_marginals = [torch.tensor([[2.0], [7.0]])]
    pf._resample_fixed_shape(1, torch.tensor([1.0, 5.0]))
    assert pf.stimulus_state[0].tolist() == [3.0] * 5 + before[5:].tolist()
    torch.testing.assert_close(pf.weights[0], torch.full((5,), 2.0 - float(np.log(5))))
    assert pf.weights[1].tolist() == [-1.0] * 5
    assert int(pf.resamples[0][1]) == 1


@pytest.mark.parametrize("interval", [1, 3])
def test_both_resampling_paths_estimate_the_same_marginal(interval):
    torch.manual_seed(3)
    x = torch.randn(64, 1, 12)
    means = {}
    for name in ("_resample_selected", "_resample_fixed_shape"):
        torch.manual_seed(4)
        pf = ParticleFilter(_Walk(), _Noise(), x, n_particles=2048)
        pf._resample_if_needed = getattr(pf, name)
        for _ in range(12 // interval):
            pf(interval)
        means[name] = pf.log_marginals[-1][:, -1].mean().item()
        assert pf.metrics.resamples.shape == (12 // interval,)
        assert 0 < pf.metrics.resamples.max() <= 1
    assert means["_resample_selected"] == pytest.approx(means["_resample_fixed_shape"], abs=0.05)
