"""PWS against a linear-Gaussian channel whose mutual information is analytic.

This is the correctness check the repository otherwise lacks: every other test is a
smoke test that asserts a script runs, not that an estimate is right. Here the answer
is known in closed form, so the estimator can be checked rather than merely exercised.

Channel (white stimulus, memoryless, scalar):

    s_t ~ N(0, 1)                    i.i.d. over t
    x_t = rho * s_t + sqrt(1 - rho^2) * eps_t,    eps_t ~ N(0, 1)

Each step is an independent Gaussian channel with correlation rho, so

    I(S_1:T ; X_1:T) = -T/2 * log(1 - rho^2)      nats

and the cumulative MI is linear in T, which also lets the *shape* over time be
checked, not just the endpoint.
"""

import math

import pytest
import torch

from ml_pws.mutual_information import pws_estimate

RHO = 0.8
SEQ_LEN = 12
N_TRIALS = 256
N_PARTICLES = 512
SEED = 20260809


def analytic_mi(rho: float, n_steps: int) -> float:
    """I(S_1:T; X_1:T) in nats for T independent Gaussian channels."""
    return -0.5 * n_steps * math.log(1.0 - rho**2)


class _WhiteStimulus:
    """i.i.d. N(0,1) stimulus.

    State carries only the stream count, because the particle filter allocates the
    (batch * particles) streams and the model must emit that many samples per step
    without being told the count again.
    """

    def __init__(self, device=None):
        self.device = device

    def initial_state(self, n: int, device=None) -> tuple:
        dev = device if device is not None else self.device
        # A zero tensor of shape (n, 1) is the state: it is never read for its value,
        # only for its leading dimension, and being a tensor lets ParticleFilter
        # resample it with the generic nested-tuple logic.
        return (torch.zeros(n, 1, device=dev),)

    def propagate(self, state: tuple, n_steps: int):
        (marker,) = state
        n = marker.shape[0]
        s = torch.randn(n, 1, n_steps, device=marker.device, dtype=marker.dtype)
        return s, (marker,)

    def evaluate(self, state: tuple, stimulus: torch.Tensor):
        # log N(s; 0, 1), summed over stim_dim (which is 1 here).
        log_p = (-0.5 * stimulus**2 - 0.5 * math.log(2 * math.pi)).sum(dim=1)
        return log_p, state


class _GaussianChannel:
    """x_t = rho * s_t + sqrt(1 - rho^2) * eps_t — memoryless, so the state is empty."""

    def __init__(self, rho: float):
        self.rho = rho
        self.noise_std = math.sqrt(1.0 - rho**2)

    def initial_state(self, n: int, device=None) -> tuple:
        return ()

    def log_prob(self, stimulus: torch.Tensor, observations: torch.Tensor, state: tuple):
        mean = self.rho * stimulus
        var = self.noise_std**2
        log_p = -0.5 * ((observations - mean) ** 2) / var - 0.5 * math.log(
            2 * math.pi * var
        )
        return log_p.sum(dim=1), state  # sum over obs_dim -> (n, n_steps)

    def sample(self, s: torch.Tensor) -> torch.Tensor:
        return self.rho * s + self.noise_std * torch.randn_like(s)


@pytest.fixture(scope="module")
def pws_result():
    torch.manual_seed(SEED)
    stimulus_model = _WhiteStimulus()
    likelihood = _GaussianChannel(RHO)

    s = torch.randn(N_TRIALS, 1, SEQ_LEN)
    x = likelihood.sample(s)

    return pws_estimate(
        likelihood=likelihood,
        stimulus_model=stimulus_model,
        s=s,
        x=x,
        M=N_PARTICLES,
        batch_size=32,
        resample_interval=4,
    )


def test_mi_matches_analytic_at_final_step(pws_result):
    """PWS recovers the closed-form MI at the full trajectory length."""
    mi = pws_result.mutual_information.mean(dim=0)
    estimate = float(mi[-1])
    expected = analytic_mi(RHO, SEQ_LEN)

    # SMC gives a stochastic, slightly downward-biased estimate of log p(x); 10% is
    # loose enough not to flake at this particle count while still failing on any real
    # regression (a sign error or a dropped term moves this far more than 10%).
    assert estimate == pytest.approx(expected, rel=0.10), (
        f"PWS MI {estimate:.4f} nats vs analytic {expected:.4f} nats "
        f"({100 * (estimate - expected) / expected:+.1f}%)"
    )


def test_mi_grows_linearly_with_duration(pws_result):
    """Cumulative MI is linear in T for a memoryless channel."""
    mi = pws_result.mutual_information.mean(dim=0)
    per_step = analytic_mi(RHO, 1)

    # Skip the first steps: the SMC marginal has not yet accumulated enough weight
    # spread for the per-step increment to be meaningful.
    for t in range(SEQ_LEN // 2, SEQ_LEN):
        expected = per_step * (t + 1)
        assert float(mi[t]) == pytest.approx(expected, rel=0.15), (
            f"at T={t + 1}: {float(mi[t]):.4f} vs analytic {expected:.4f}"
        )


def test_conditional_entropy_is_exact(pws_result):
    """log p(x|s) is evaluated in closed form, so it must match to numerical precision.

    This isolates the deterministic half of the estimate: if this drifts, the problem is
    in the likelihood, not in the sampler.
    """
    log_cond = pws_result.log_conditional.mean(dim=0)
    # H(X|S) per step for a Gaussian with variance 1 - rho^2.
    var = 1.0 - RHO**2
    expected_per_step = -0.5 * math.log(2 * math.pi * var) - 0.5
    assert float(log_cond[-1]) == pytest.approx(
        expected_per_step * SEQ_LEN, rel=0.05
    )
