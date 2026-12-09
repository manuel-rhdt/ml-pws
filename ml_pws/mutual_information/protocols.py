"""
Protocol definitions for the particle filter abstraction layer.

These protocols decouple ParticleFilter from specific model implementations,
allowing arbitrary stimulus models and likelihood models to be plugged in.
"""

from __future__ import annotations

from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor

from ml_pws.models.echo_state_network import EchoStateNetwork, ConditionalLSTM
from ml_pws.models.nonlinear_latent_factor_model import NonlinearLatentFactorModel
from ml_pws.models.multi_factor_model import NonlinearMultiFactorModel
from ml_pws.models.gaussian_rnn import ConditionalGaussianRNN
from ml_pws.models.neuron_models import ConditionalSpikeCNN, FactorizedSpikeCNN, shift_right


class StimulusModel(Protocol):
    """Protocol for the stimulus prior model used by the particle filter.

    Models the prior distribution over stimuli. Implementations can use any
    dynamics internally (SDEs, HMMs, ODEs, closed-form transitions, etc.) —
    that is an implementation detail.

    The model exposes its temporal state as a (possibly nested) tuple whose
    leaves are tensors of shape (n, ...) where n = batch_size * n_particles.
    ParticleFilter owns all resampling logic via resample_state, which
    traverses nested tuples recursively; the model only needs to initialise
    and update its state.
    """

    def initial_state(
        self,
        n: int,
        device: torch.device | None = None,
    ) -> tuple:
        """Sample initial stimulus states for n = batch_size * n_particles streams.

        Args:
            n: total number of streams = batch_size * n_particles

        Returns:
            state: nested tuple of (n, ...) tensors
        """
        ...

    def propagate(self, state: tuple, n_steps: int) -> tuple[Tensor, tuple]:
        """Advance n_steps steps from the current state.

        Args:
            state:   current model state (nested tuple, leaves shape (n, ...))
            n_steps: number of steps to advance

        Returns:
            stimulus: (n, stim_dim, n_steps) — extracted stimulus signal at each step
            state:    updated model state (nested tuple, leaves shape (n, ...))
        """
        ...

    def evaluate(self, state: tuple, stimulus: Tensor) -> tuple[Tensor, tuple]:
        """Compute log p(stimulus | state) and advance state along a given trajectory.

        Used in guided SMC: the variational guide proposes a stimulus trajectory,
        and the prior evaluates its log-probability at those proposed samples,
        then updates its internal state to track the guided trajectory (without
        sampling).

        Args:
            state:    current model state (nested tuple, leaves shape (n, ...))
            stimulus: (n, stim_dim, n_steps) — stimulus trajectory proposed by the guide

        Returns:
            log_probs: (n, n_steps) — per-step log p(s_t | s_{t-1}) in stimulus space
                       (scalar per step, summed over stim_dim if multi-dimensional)
            new_state: updated state consistent with the proposed stimulus trajectory

        Note: Not all StimulusModel implementations support this method.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement evaluate(); "
            "required for guided SMC."
        )


class VariationalGuide(Protocol):
    """Protocol for a learned proposal distribution used in guided SMC.

    Replaces the bootstrap prior proposal p(s_t | s_{t-1}) with a learned
    posterior approximation q(s_t | x_t, history).  The importance weight
    correction log p(s) - log q(s|x) is computed in ParticleFilter by calling
    stimulus_model.evaluate() on the guide's proposed samples.

    The model state must be a (possibly nested) tuple of (n, ...) tensors so
    that ParticleFilter can resample it with the existing resample_state utility.
    """

    def initial_state(self, n: int, device: torch.device | None = None) -> tuple:
        """Return initial guide state for n = batch_size * n_particles streams."""
        ...

    def encode(self, x: Tensor, n_particles: int) -> None:
        """Pre-compute any sequence-level context before running the particle filter.

        Called once by ParticleFilter.__init__ with the original (un-tiled)
        observations and the particle count so implementations can tile the
        result themselves.  The default is a no-op for causal-only guides.

        Args:
            x:           (batch_size, obs_dim, T) — original observation batch.
            n_particles: number of particles (tiling factor).
        """
        return

    def propose(
        self,
        state: tuple,
        x_block: Tensor,
    ) -> tuple[Tensor, Tensor, tuple]:
        """Sample stimulus proposals from q(s_t | x_t, history) for a block of steps.

        Args:
            state:   current guide state (nested tuple, leaves shape (n, ...))
            x_block: (n, obs_dim, n_steps) — observations for the current block

        Returns:
            s:         (n, stim_dim, n_steps) — stimulus samples drawn from q
            log_q:     (n, n_steps) — per-step log q(s_t | x_t) in stimulus space
                       (scalar per step, summed over stim_dim if multi-dimensional)
            new_state: updated guide state
        """
        ...


class LikelihoodModel(Protocol):
    """Protocol for the observation / likelihood model used by the particle filter.

    The model exposes its temporal state as a (possibly nested) tuple whose
    leaves are tensors of shape (B*P, ...).  ParticleFilter owns all resampling
    logic via resample_state, which traverses nested tuples recursively; the
    model only needs to initialise and update its state.
    """

    def initial_state(
        self,
        n: int,
        device: torch.device | None,
    ) -> tuple:
        """Return the initial model state as a (nested) tuple of (n, ...) tensors.

        Args:
            n: total number of streams = batch_size * n_particles

        Stateless models return an empty tuple.
        """
        ...

    def log_prob(
        self,
        stimulus: Tensor,
        observations: Tensor,
        state: tuple,
    ) -> tuple[Tensor, tuple]:
        """Compute per-step log-likelihoods for a block of time steps.

        Args:
            stimulus:     (B*P, stim_dim, resample_interval) — latent stimulus signal
            observations: (B*P, obs_dim, resample_interval)  — (shifted) observations
            state:        current model state (nested) tuple

        Returns:
            log_probs: (B*P, resample_interval) — per-step log p(x_t | s_1:t, x_1:t-1)
            state:     updated model state (nested) tuple
        """
        ...

    def sample(self, s: Tensor) -> Tensor:
        """Ancestrally sample observations given stimulus s of shape (N, stim_dim, T).

        Not all likelihood models support ancestral sampling.
        Override this method in concrete classes that do.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support ancestral sampling."
        )


class PoissonLikelihood:
    """LikelihoodModel wrapping ConditionalSpikeCNN with Poisson NLL.

    Observations passed to log_prob are the *current* (unshifted) spikes x_t.
    The shift required by ConditionalSpikeCNN (x_{t-1} at position t) is applied
    internally, using x_last to fill the first position across block boundaries.

    The model state is a 2-tuple (cnn_cache, x_last) where:
      cnn_cache: (B*P, obs_dim+1, pad_size) — CNN receptive-field buffer.
      x_last:    (B*P, obs_dim, 1)          — last observation of the previous
                 block; the cache's final x-channel stores x_{n-2} (already
                 shifted), so x_last must be tracked separately.
    Both tensors are resampled generically by ParticleFilter.
    """

    def __init__(self, net: ConditionalSpikeCNN | FactorizedSpikeCNN) -> None:
        self.net = net
        self.net.eval()

    def initial_state(
        self,
        n: int,
        device: torch.device | None,
    ) -> tuple[Tensor, ...]:
        return ()

    def log_prob(
        self,
        stimulus: Tensor,
        observations: Tensor,
        state: tuple[Tensor, ...],
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        cnn_cache = state[0] if state else None
        x_last = state[1] if len(state) > 1 else None

        # Accept (B*P, stim_dim, T) — squeeze stim_dim=1 to scalar (B*P, T)
        s = stimulus[:, 0, :] if stimulus.ndim == 3 else stimulus

        # Build the shifted sequence the CNN expects: x_{t-1} at position t.
        # For block > 0 use x_last (= observations[-1] from the previous block)
        # to correctly bridge the block boundary; for block 0 zero-pad instead.
        if x_last is not None:
            x_shifted = torch.cat([x_last, observations[:, :, :-1]], dim=-1)
        else:
            x_shifted = shift_right(observations)

        if getattr(self.net, "n_states", 1) > 1:
            # Shared-gain mixture emission: the per-step conditional is a K-term
            # logsumexp rather than a Poisson term, but it is still closed-form,
            # so the particle weight update is otherwise unchanged. full=True
            # because PWS needs properly normalised log-densities.
            log_probs, cnn_cache = self.net.log_prob(
                s, x_shifted, observations, cnn_cache, full=True
            )
        else:
            log_intensity, cnn_cache = self.net(s, x_shifted, cnn_cache)
            log_probs = -F.poisson_nll_loss(
                log_intensity, observations, log_input=True, full=True, reduction="none"
            ).sum(
                1
            )  # sum over obs_dim -> (B*P, resample_interval)
        x_last = observations[:, :, -1:]  # (B*P, obs_dim, 1) — save for next block
        return log_probs, (cnn_cache, x_last)


class ESNLikelihood:
    """LikelihoodModel wrapping EchoStateNetwork for scalar observations.

    The observation model is p(x_t | s_t, x_{t-1}) = N(x_t; mu(h_t), sigma(h_t))
    where h_t is the reservoir state driven by (s_t, x_{t-1}).

    The model state is a 2-tuple (h, x_prev) where:
      h:      (B*P, hidden_size) — reservoir hidden state
      x_prev: (B*P,)            — previous observation for autoregressive input
    Both tensors are particle-specific and are resampled by ParticleFilter.
    """

    def __init__(self, net: EchoStateNetwork) -> None:
        self.net = net
        self.net.eval()

    def initial_state(
        self,
        n: int,
        device: torch.device | None,
    ) -> tuple[Tensor, Tensor]:
        h = torch.zeros(n, self.net.rnn.hidden_size, device=device)
        x_prev = torch.zeros(n, device=device)
        return h, x_prev

    def log_prob(
        self,
        stimulus: Tensor,
        observations: Tensor,
        state: tuple[Tensor, ...],
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Compute per-step log-likelihoods for a block of time steps.

        Args:
            stimulus:     (B*P, stim_dim, resample_interval) — latent stimulus
            observations: (B*P, 1, resample_interval) or (N, seq_len) — scalar observations
            state:        (h, x_prev) or ()

        Returns:
            log_probs: (B*P, resample_interval)
            state:     updated (h, x_prev)
        """
        batch = stimulus.shape[0]
        device = stimulus.device

        # Accept (B*P, stim_dim, T) — squeeze stim_dim=1 to scalar (B*P, T)
        s = stimulus[:, 0, :] if stimulus.ndim == 3 else stimulus
        # Squeeze the obs_dim=1 channel if present
        x = observations[:, 0, :] if observations.ndim == 3 else observations

        if state:
            h, x_prev = state
        else:
            h, x_prev = self.initial_state(batch, device=device)

        log_probs = []
        for t in range(x.shape[-1]):
            h, lp = self.net.step(s[:, t], x[:, t], x_prev, h)
            log_probs.append(lp)
            x_prev = x[:, t]

        return torch.stack(log_probs, dim=-1), (h, x_prev)


class LSTMLikelihood:
    """LikelihoodModel wrapping ConditionalLSTM for scalar observations.

    The observation model is p(x_t | s_t, x_{t-1}) = N(x_t; mu(h_t), sigma(h_t))
    where h_t is the LSTM hidden state driven by (s_t, x_{t-1}).

    The model state is a nested tuple ((h_t, c_t), x_prev) where:
      h_t:    (B*P, hidden_size) — LSTM hidden state
      c_t:    (B*P, hidden_size) — LSTM cell state
      x_prev: (B*P,)            — previous observation for autoregressive input
    All leaf tensors are particle-specific and are resampled recursively by ParticleFilter.
    """

    def __init__(self, net: ConditionalLSTM) -> None:
        self.net = net
        self.net.eval()

    def initial_state(
        self,
        n: int,
        device: torch.device | None,
    ) -> tuple[tuple[Tensor, Tensor], Tensor]:
        h_t = torch.zeros(n, self.net.lstm.hidden_size, device=device)
        c_t = torch.zeros(n, self.net.lstm.hidden_size, device=device)
        x_prev = torch.zeros(n, device=device)
        return (h_t, c_t), x_prev

    def log_prob(
        self,
        stimulus: Tensor,
        observations: Tensor,
        state: tuple,
    ) -> tuple[Tensor, tuple[tuple[Tensor, Tensor], Tensor]]:
        """Compute per-step log-likelihoods for a block of time steps.

        Args:
            stimulus:     (B*P, stim_dim, resample_interval) — latent stimulus
            observations: (B*P, 1, resample_interval) or (B*P, resample_interval) — scalar observations
            state:        ((h_t, c_t), x_prev) or ()

        Returns:
            log_probs: (B*P, resample_interval)
            state:     updated ((h_t, c_t), x_prev)
        """
        batch = stimulus.shape[0]
        device = stimulus.device

        # Accept (B*P, stim_dim, T) — squeeze stim_dim=1 to scalar (B*P, T)
        s = stimulus[:, 0, :] if stimulus.ndim == 3 else stimulus
        # Squeeze the obs_dim=1 channel if present
        x = observations[:, 0, :] if observations.ndim == 3 else observations

        if state:
            h, x_prev = state  # h is (h_t, c_t), matching ConditionalLSTM.step
        else:
            h, x_prev = self.initial_state(batch, device=device)

        log_probs = torch.zeros_like(x)
        for t in range(x.shape[-1]):
            h, lp = self.net.step(s[:, t], x[:, t], x_prev, h)
            log_probs[:, t] = lp
            x_prev = x[:, t]

        return log_probs, (h, x_prev)


class GaussianRNNLikelihood:
    """LikelihoodModel wrapping ConditionalGaussianRNN for vector observations.

    The observation model is p(x_t | s_t, x_{t-1}) = N(x_t; mu(h_t), Sigma(h_t))
    where h_t is the RNN hidden state driven by (s_t, x_{t-1}).

    The model state is a 2-tuple (h, x_prev) where:
      h:      (B*P, num_layers, hidden_size) — batch-first hidden state for resampling
      x_prev: (B*P, obs_dim)                — previous observation for autoregressive input
    Both tensors are particle-specific and are resampled by ParticleFilter.
    """

    def __init__(self, net: ConditionalGaussianRNN) -> None:
        self.net = net
        self.net.eval()

    def initial_state(
        self,
        n: int,
        device: torch.device | None,
    ) -> tuple[tuple[Tensor, Tensor], Tensor]:
        num_layers = self.net._core.lstm.num_layers
        hidden_size = self.net._core.lstm.hidden_size
        h = torch.zeros(n, num_layers, hidden_size, device=device)
        c = torch.zeros(n, num_layers, hidden_size, device=device)
        x_prev = torch.zeros((n, self.net.output_features), device=device)
        return (h, c), x_prev

    def log_prob(
        self,
        stimulus: Tensor,
        observations: Tensor,
        state: tuple,
    ) -> tuple[Tensor, tuple[tuple[Tensor, Tensor], Tensor]]:
        """Compute per-step log-likelihoods for a block of time steps.

        Args:
            stimulus:     (B*P, stim_dim, resample_interval) — latent stimulus
            observations: (B*P, obs_dim, resample_interval) — observations
            state:        ((h, c), x_prev) or ()

        Returns:
            log_probs: (B*P, resample_interval)
            state:     updated (h, x_prev)
        """
        batch = stimulus.shape[0]
        n_steps = stimulus.shape[2]  # (B*P, stim_dim, T)
        device = stimulus.device

        s = stimulus  # (B*P, stim_dim, T)
        x = observations  # (B*P, obs_dim, T)

        if state:
            h, x_prev = state
        else:
            h, x_prev = self.initial_state(batch, device=device)

        log_probs = torch.zeros((batch, n_steps), device=device)
        for t in range(n_steps):
            h, lp = self.net.step(s[:, :, t], x[:, :, t], x_prev, h)
            log_probs[:, t] = lp
            x_prev = x[:, :, t]

        return log_probs, (h, x_prev)


class NonlinearLatentFactorLikelihood:
    """LikelihoodModel wrapping NonlinearLatentFactorModel.

    Observations: x_i(t) = beta s(t) + ell exp(alpha s(t)) z(t) + sigma eps_i(t)

    Because z(t) is a persistent OU process, the per-step likelihood must
    account for z's posterior given past observations.  This is a scalar Kalman
    filter: the state tracks the posterior mean and variance of z(t).

    The correct sequential likelihood is:

        log p(x(t) | x(1:t-1), s(1:t))

    computed via NonlinearLatentFactorModel.kalman_step.

    Model state: (z_hat, v)
      z_hat : (B*P,) — posterior mean  E[z(t) | x(1:t), s(1:t)]
      v     : (B*P,) — posterior variance Var[z(t) | x(1:t), s(1:t)]
    Both tensors are resampled generically by ParticleFilter.
    """

    def __init__(self, net: NonlinearLatentFactorModel) -> None:
        self.net = net

    def initial_state(
        self, n: int, device: torch.device | None = None
    ) -> tuple[Tensor, Tensor]:
        """Initialise at the stationary prior z(0) ~ N(0, 1)."""
        z_hat = torch.zeros(n, device=device)
        v     = torch.ones(n, device=device)
        return z_hat, v

    def log_prob(
        self,
        stimulus: Tensor,
        observations: Tensor,
        state: tuple,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Compute per-step log-likelihoods for a block of time steps.

        Args:
            stimulus:     (B*P, 1, T) — scalar latent s(t)
            observations: (B*P, d, T) — multi-channel observations x(t)
            state:        (z_hat, v) or ()

        Returns:
            log_probs: (B*P, T) — per-step log p(x(t) | x(1:t-1), s(1:t))
            state:     updated (z_hat, v)
        """
        batch, _, T = stimulus.shape
        device = stimulus.device
        s = stimulus[:, 0, :]              # (B*P, T)
        x = observations.permute(0, 2, 1)  # (B*P, T, d)

        if state:
            z_hat, v = state
        else:
            z_hat, v = self.initial_state(batch, device=device)

        log_probs = torch.zeros(batch, T, device=device)
        for t in range(T):
            lp, z_hat, v = self.net.kalman_step(x[:, t, :], s[:, t], z_hat, v)
            log_probs[:, t] = lp

        return log_probs, (z_hat, v)

    @torch.no_grad()
    def sample(self, s: Tensor) -> Tensor:
        """Sample observations given a stimulus trajectory.

        Args:
            s: (N, 1, T) — stimulus trajectory

        Returns:
            x: (N, d, T) — sampled observations
        """
        x, _ = self.net.simulate(s[:, 0, :])  # simulate expects (N, T)
        return x.permute(0, 2, 1)             # (N, T, d) -> (N, d, T)


class NonlinearMultiFactorLikelihood:
    """LikelihoodModel wrapping NonlinearMultiFactorModel.

    Model state: (z_hat, v), each (B*P, k), the posterior mean and variance of
    the k latent factors given x(1:t) and s(1:t).
    """

    def __init__(self, net: NonlinearMultiFactorModel) -> None:
        self.net = net

    def initial_state(
        self, n: int, device: torch.device | None = None
    ) -> tuple[Tensor, Tensor]:
        """Initialise at the stationary prior z(0) ~ N(0, I)."""
        return (
            torch.zeros(n, self.net.k, device=device),
            torch.ones(n, self.net.k, device=device),
        )

    def log_prob(
        self,
        stimulus: Tensor,
        observations: Tensor,
        state: tuple,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Per-step log p(x(t) | x(1:t-1), s(1:t)).

        Args:
            stimulus:     (B*P, m, T), with m = 1 for a scalar stimulus
            observations: (B*P, d, T)
            state:        (z_hat, v) or ()

        Returns:
            log_probs: (B*P, T)
            state:     updated (z_hat, v)
        """
        batch, _, T = stimulus.shape
        z_hat, v = state if state else self.initial_state(batch, device=stimulus.device)
        log_probs = torch.zeros(batch, T, device=stimulus.device)
        for t in range(T):
            log_probs[:, t], z_hat, v = self.net.kalman_step(
                observations[:, :, t],
                stimulus[:, :, t] if self.net.vector_stimulus else stimulus[:, 0, t],
                z_hat, v,
            )
        return log_probs, (z_hat, v)

    @torch.no_grad()
    def sample(self, s: Tensor) -> Tensor:
        """Sample observations (N, d, T) given stimuli (N, m, T)."""
        x, _ = self.net.simulate(s.permute(0, 2, 1) if self.net.vector_stimulus else s[:, 0, :])
        return x.permute(0, 2, 1)
