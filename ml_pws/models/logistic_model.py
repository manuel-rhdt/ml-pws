"""
Logistic (tanh-nonlinear AR) observation model.

LogisticModel: numpy dataclass for data generation and log-prob evaluation.
LogisticLikelihood: PyTorch LikelihoodModel implementing the protocol in
    ml_pws/mutual_information/protocols.py.

Continuous-time SDE (decay rate λ=1):
    dX_t = alpha * tanh(beta * S_t) dt - X_t dt + dW_t

Exact (matrix-exponential) discretization assuming piecewise-constant S:
    x_t = exp(-dt)*x_{t-1} + alpha*(1-exp(-dt))*tanh(beta*s_t) + noise
    noise ~ N(0, (1-exp(-2*dt))/2)
    p(x_t | s_t, x_{t-1}) = N(exp(-dt)*x_{t-1} + alpha*(1-exp(-dt))*tanh(beta*s_t),
                               (1-exp(-2*dt))/2)

Use bussgang_scale(beta, s_samples) to compute the normalisation factor that
makes alpha equal to the output standard deviation of the nonlinearity under
the actual stimulus distribution, so that varying beta changes only the shape
of the nonlinearity and not the output power.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.distributions as dist
from torch import Tensor


# ---------------------------------------------------------------------------
# Bussgang normalisation utility
# ---------------------------------------------------------------------------


def bussgang_scale(beta: float, s_samples: np.ndarray) -> float:
    """Return 1 / std[tanh(beta * s)] computed from actual stimulus samples.

    Multiply the desired output standard deviation alpha by this factor to
    obtain alpha_eff such that std[alpha_eff * tanh(beta * s)] == alpha under
    the provided stimulus distribution, regardless of beta.

    Args:
        beta:      input scale of the tanh nonlinearity.
        s_samples: 1-D (or ravelled) array of stimulus samples drawn from the
                   actual stimulus model.
    """
    return 1.0 / float(np.std(np.tanh(beta * np.asarray(s_samples))))


# ---------------------------------------------------------------------------
# Numpy reference implementation (generation + evaluation)
# ---------------------------------------------------------------------------


@dataclass
class LogisticModel:
    """Numpy-based logistic observation model for data generation.

    Args:
        alpha: output scale of the tanh nonlinearity.
        beta:  input scale (slope) of the tanh nonlinearity.
        dt:    time-discretization step. The AR decay coefficient is
               decay = exp(-dt), corresponding to a continuous-time
               decay rate of λ=1.
    """

    alpha: float
    beta: float
    dt: float
    decay: float = field(init=False)
    noise_std: float = field(init=False)

    def __post_init__(self):
        # Exact matrix-exponential discretisation of dX = -X dt + dW (λ=1).
        # Reduces to EM (decay=1−dt, forcing=dt, noise_std=√dt) for small dt.
        self.decay = float(np.exp(-self.dt))
        self.forcing = float(-np.expm1(-self.dt))           # 1 − exp(−dt)
        self.noise_std = float(np.sqrt(-np.expm1(-2.0 * self.dt) / 2.0))

    def __call__(self, s, x):
        """Per-step log p(x_t | s_t, x_{t-1}) for batch arrays."""
        mu = self.alpha * self.forcing * np.tanh(self.beta * s)
        x_prev = np.zeros_like(x)
        x_prev[:, 1:] = x[:, :-1]
        dx = x - self.decay * x_prev - mu
        return -0.5 * (dx / self.noise_std) ** 2 - 0.5 * np.log(2 * np.pi) - np.log(self.noise_std)

    def sample(self, s, seed=None):
        """Sample x trajectories given stimulus s of shape (batch, time)."""
        if s.ndim > 2:
            raise ValueError("s has more than 2 dimensions")

        s = np.reshape(s, (-1, s.shape[-1]))

        rng = np.random.default_rng(seed=seed)

        x_prev = np.zeros(s.shape[:1])
        x = np.zeros_like(s)
        mu = self.alpha * self.forcing * np.tanh(self.beta * s)
        for t in range(s.shape[-1]):
            x[:, t] = mu[:, t] + self.decay * x_prev + rng.normal(scale=self.noise_std, size=x_prev.shape)
            x_prev = x[:, t]

        return x


# ---------------------------------------------------------------------------
# PyTorch LikelihoodModel (for use with ML-PWS)
# ---------------------------------------------------------------------------


class LogisticLikelihood:
    """LikelihoodModel for the logistic observation model.

    Implements the LikelihoodModel protocol:
        p(x_t | s_t, x_{t-1}) = N(exp(-dt)*x_{t-1} + alpha*(1-exp(-dt))*tanh(beta*s_t),
                                   (1-exp(-2*dt))/2)

    Model state is a 1-tuple (x_prev,) where:
        x_prev: (B*P,) — previous observation for autoregressive input.

    Args:
        alpha: output scale of the tanh nonlinearity.
        beta:  input scale (slope) of the tanh nonlinearity.
        dt:    time-discretization step.
    """

    def __init__(self, alpha: float, beta: float, dt: float) -> None:
        self.alpha = alpha
        self.beta = beta
        self.dt = dt
        # Exact matrix-exponential discretisation of dX = -X dt + dW (λ=1).
        self.decay = float(np.exp(-dt))
        self.forcing = float(-np.expm1(-dt))                # 1 − exp(−dt)
        self.noise_std = float(np.sqrt(-np.expm1(-2.0 * dt) / 2.0))

    def initial_state(
        self,
        n: int,
        device: torch.device | None = None,
    ) -> tuple[Tensor]:
        return (torch.zeros(n, device=device),)

    def log_prob(
        self,
        stimulus: Tensor,
        observations: Tensor,
        state: tuple,
    ) -> tuple[Tensor, tuple[Tensor]]:
        """Compute per-step log-likelihoods for a block of time steps.

        Args:
            stimulus:     (B*P, stim_dim, resample_interval) — latent stimulus
            observations: (B*P, 1, resample_interval) or
                          (B*P, resample_interval)            — scalar observations
            state:        (x_prev,) or ()

        Returns:
            log_probs: (B*P, resample_interval)
            state:     updated (x_prev,)
        """
        # Accept (B*P, stim_dim, T) — squeeze stim_dim=1 to scalar (B*P, T)
        s = stimulus[:, 0, :] if stimulus.ndim == 3 else stimulus
        # Squeeze the obs_dim=1 channel if present
        x = observations[:, 0, :] if observations.ndim == 3 else observations  # (B*P, T)

        if state:
            (x_prev,) = state
        else:
            x_prev = torch.zeros(x.shape[0], device=x.device)

        # Build x_prev for each position in the block:
        # position 0 uses x_prev from the previous block; positions 1..T-1 use x[:,:-1].
        x_prev_block = torch.cat(
            [x_prev.unsqueeze(-1), x[:, :-1]], dim=-1
        )  # (B*P, T)

        mu = self.alpha * self.forcing * torch.tanh(self.beta * s) + self.decay * x_prev_block
        log_probs = dist.Normal(mu, self.noise_std).log_prob(x)  # (B*P, T)

        return log_probs, (x[:, -1],)

    @torch.no_grad()
    def sample(self, s: Tensor) -> Tensor:
        """Ancestrally sample observations given stimulus s of shape (N, stim_dim, T)."""
        # Accept (N, stim_dim, T) — squeeze stim_dim=1 to scalar (N, T)
        s = s[:, 0, :] if s.ndim == 3 else s
        N, T = s.shape
        x = torch.zeros_like(s)
        x_prev = torch.zeros(N, device=s.device)
        for t in range(T):
            mu = self.alpha * self.forcing * torch.tanh(self.beta * s[:, t]) + self.decay * x_prev
            x[:, t] = torch.normal(mu, torch.full_like(mu, self.noise_std))
            x_prev = x[:, t]
        return x
