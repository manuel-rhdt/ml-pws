"""
HMM-based stimulus model and 2-pole AR likelihood model for particle filtering.

Implements the StimulusModel and LikelihoodModel protocols defined in
ml_pws/mutual_information/protocols.py.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor


class HMMStimulusModel(nn.Module):
    """HMM stimulus prior with sinusoidal state-dependent waveforms.

    Each hidden state k emits a sinusoidal waveform:
        s_t = amplitude[k] * sin(phase_t)
        phase_{t+1} = phase_t + 2*pi * frequency[k]

    State transitions follow a learnable K×K Markov chain.  The phase
    accumulates continuously so the output is smooth when the state is constant,
    and there is no hard phase reset on a state switch (the oscillator simply
    continues at the new frequency from the accumulated phase).

    Implements the StimulusModel protocol: initial_state / propagate.

    State tuple: (state_idx, phase)
        state_idx: (n,) int64 — current hidden state for each stream
        phase:     (n,) float — accumulated oscillator phase in radians
    """

    def __init__(
        self,
        n_states: int = 4,
        frequencies: Tensor | None = None,
        amplitudes: Tensor | None = None,
        stay_prob: float = 0.9,
    ) -> None:
        """
        Args:
            n_states:    number of hidden states K.
            frequencies: (K,) waveform frequencies as fraction of sample rate in
                         (0, 0.5).  Defaults to K values evenly spaced in
                         [0.02, 0.45].
            amplitudes:  (K,) waveform amplitudes.  Defaults to ones.
            stay_prob:   initial probability of remaining in the current state
                         at each step; sets the diagonal of the transition matrix.
        """
        super().__init__()
        K = n_states

        if frequencies is None:
            frequencies = torch.linspace(0.02, 0.45, K)
        if amplitudes is None:
            amplitudes = torch.ones(K)

        # Parameterise in log-space so they stay positive; frequencies also
        # stay < 0.5 by construction if initialised correctly (no sigmoid needed
        # for typical values, but log keeps them positive).
        self.log_frequencies = nn.Parameter(torch.log(frequencies.float()))
        self.log_amplitudes = nn.Parameter(torch.log(amplitudes.float()))

        # Transition matrix stored directly as probabilities.
        # off-diagonal entries are equal; rows sum to 1 by construction.
        off_diag = (1.0 - stay_prob) / max(K - 1, 1)
        T = torch.full((K, K), off_diag)
        T.fill_diagonal_(stay_prob)
        self.register_buffer("transition", T)
        self.n_states = K

    @property
    def frequencies(self) -> Tensor:
        """(K,) waveform frequencies as fraction of sample rate."""
        return torch.exp(self.log_frequencies)

    @property
    def amplitudes(self) -> Tensor:
        """(K,) waveform amplitudes."""
        return torch.exp(self.log_amplitudes)

    @property
    def transition_matrix(self) -> Tensor:
        """(K, K) row-stochastic transition matrix."""
        return self.transition  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # StimulusModel protocol
    # ------------------------------------------------------------------

    def initial_state(
        self,
        n: int,
        device: torch.device | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Uniformly random initial hidden state; zero initial phase.

        Args:
            n: total number of streams = batch_size * n_particles

        Returns:
            state_idx: (n,) int64
            phase:     (n,) float, zeros
        """
        state_idx = torch.randint(self.n_states, (n,), device=device)
        phase = torch.zeros(n, device=device)
        return state_idx, phase

    def propagate(
        self,
        state: tuple[Tensor, Tensor],
        n_steps: int,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Advance n_steps steps, emitting sinusoidal stimuli.

        Args:
            state:   (state_idx, phase) — (n,) int64 and (n,) float
            n_steps: number of steps to simulate

        Returns:
            stimulus: (n, 1, n_steps) — emitted waveform values
            state:    updated (state_idx, phase)
        """
        state_idx, phase = state
        freqs = self.frequencies          # (K,)
        amps = self.amplitudes            # (K,)
        T = self.transition_matrix        # (K, K)

        stimuli: list[Tensor] = []
        for _ in range(n_steps):
            freq = freqs[state_idx]       # (n,)
            amp = amps[state_idx]         # (n,)

            s_t = amp * torch.sin(phase)
            stimuli.append(s_t)

            # Advance oscillator phase (wrap to keep numerics well-behaved)
            phase = (phase + 2.0 * math.pi * freq) % (2.0 * math.pi)

            # Sample next hidden state
            trans_probs = T[state_idx]   # (n, K)
            state_idx = torch.multinomial(trans_probs, 1).squeeze(-1)

        stimulus = torch.stack(stimuli, dim=-1).unsqueeze(1)  # (n, 1, n_steps)
        return stimulus, (state_idx, phase)


# ---------------------------------------------------------------------------
# 2-pole AR channel
# ---------------------------------------------------------------------------


class AR2Channel(nn.Module):
    """Learnable 2-pole (biquad) AR filter channel with additive Gaussian noise.

    The channel observation model is:

        obs_t = gain * s_t + a1 * obs_{t-1} + a2 * obs_{t-2} + sigma * eps_t,
        eps_t ~ N(0, 1)

    The feedback coefficients a1, a2 are derived from a conjugate pole pair
    at radius rho and angle psi * pi:

        a1 = 2 * rho * cos(psi * pi)
        a2 = -rho^2

    All four scalar parameters (rho, psi, gain, noise_std) are learnable.
    """

    def __init__(
        self,
        rho: float = 0.7,
        psi: float = 0.25,
        gain: float = 1.0,
        noise_std: float = 1.0,
    ) -> None:
        """
        Args:
            rho:       initial pole radius in (0, 1).
            psi:       initial pole angle as fraction of pi, in (0, 1).
            gain:      initial stimulus coupling gain.
            noise_std: initial additive noise standard deviation.
        """
        super().__init__()
        # rho constrained to (0, 1) via sigmoid
        self._rho_raw = nn.Parameter(
            torch.tensor(math.log(rho / (1.0 - rho + 1e-8)))
        )
        # psi constrained to (0, 1) via sigmoid → pole angle in (0, pi)
        self._psi_raw = nn.Parameter(
            torch.tensor(math.log(psi / (1.0 - psi + 1e-8)))
        )
        self.log_gain = nn.Parameter(torch.tensor(math.log(gain)))
        self.log_noise_std = nn.Parameter(torch.tensor(math.log(noise_std)))

    @property
    def rho(self) -> Tensor:
        """Pole radius in (0, 1)."""
        return torch.sigmoid(self._rho_raw)

    @property
    def psi(self) -> Tensor:
        """Pole angle as fraction of pi, in (0, 1)."""
        return torch.sigmoid(self._psi_raw)

    @property
    def a1(self) -> Tensor:
        return 2.0 * self.rho * torch.cos(self.psi * math.pi)

    @property
    def a2(self) -> Tensor:
        return -(self.rho ** 2)

    @property
    def gain(self) -> Tensor:
        return torch.exp(self.log_gain)

    @property
    def noise_std(self) -> Tensor:
        return torch.exp(self.log_noise_std)

    def log_prob_step(
        self,
        s_t: Tensor,
        x_t: Tensor,
        x_prev1: Tensor,
        x_prev2: Tensor,
    ) -> Tensor:
        """Log p(x_t | s_t, x_{t-1}, x_{t-2}) under the AR2 channel.

        Args:
            s_t:    (N,) stimulus at time t
            x_t:    (N,) observation at time t
            x_prev1: (N,) observation at t-1
            x_prev2: (N,) observation at t-2

        Returns:
            lp: (N,) per-sample log-likelihood
        """
        mu = self.gain * s_t + self.a1 * x_prev1 + self.a2 * x_prev2
        sigma = self.noise_std
        return (
            -0.5 * ((x_t - mu) / sigma) ** 2
            - torch.log(sigma)
            - 0.5 * math.log(2.0 * math.pi)
        )

    @torch.no_grad()
    def sample(self, stimulus: Tensor) -> Tensor:
        """Ancestral sampling of observations given a stimulus sequence.

        Args:
            stimulus: (N, T) stimulus

        Returns:
            obs: (N, T) sampled observations
        """
        N, T = stimulus.shape
        device = stimulus.device
        sigma = self.noise_std

        x = torch.zeros(N, T + 2, device=device)
        for t in range(T):
            mu = (
                self.gain * stimulus[:, t]
                + self.a1 * x[:, t + 1]
                + self.a2 * x[:, t]
            )
            x[:, t + 2] = mu + sigma * torch.randn(N, device=device)
        return x[:, 2:]


# ---------------------------------------------------------------------------
# AR2Likelihood — LikelihoodModel protocol wrapper
# ---------------------------------------------------------------------------


class AR2Likelihood:
    """LikelihoodModel wrapping AR2Channel for scalar observations.

    The observation model is a 2-pole AR filter driven by the latent stimulus:
        obs_t = gain * s_t + a1 * obs_{t-1} + a2 * obs_{t-2} + sigma * eps_t

    Model state is a 2-tuple (x_prev1, x_prev2):
        x_prev1: (B*P,) — observation at t-1
        x_prev2: (B*P,) — observation at t-2
    Both tensors are particle-specific and are resampled by ParticleFilter.
    """

    def __init__(self, channel: AR2Channel) -> None:
        self.channel = channel
        self.channel.eval()

    def initial_state(
        self,
        n: int,
        device: torch.device | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Zero-initialise the two lag observations.

        Args:
            n: total number of streams = batch_size * n_particles

        Returns:
            (x_prev1, x_prev2): each (n,), zeros
        """
        return (
            torch.zeros(n, device=device),
            torch.zeros(n, device=device),
        )

    def log_prob(
        self,
        stimulus: Tensor,
        observations: Tensor,
        state: tuple,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Compute per-step log-likelihoods for a block of time steps.

        Args:
            stimulus:     (B*P, T) — latent stimulus signal
            observations: (B*P, 1, T) or (B*P, T) — scalar observations
            state:        (x_prev1, x_prev2) or ()

        Returns:
            log_probs: (B*P, T) — per-step log p(x_t | s_t, x_{t-1}, x_{t-2})
            state:     updated (x_prev1, x_prev2)
        """
        # Accept either (B*P, 1, T) or (B*P, T)
        x = observations[:, 0, :] if observations.ndim == 3 else observations

        if state:
            x_prev1, x_prev2 = state
        else:
            x_prev1, x_prev2 = self.initial_state(x.shape[0], device=x.device)

        log_probs = torch.zeros_like(x)
        for t in range(x.shape[-1]):
            lp = self.channel.log_prob_step(
                stimulus[:, t], x[:, t], x_prev1, x_prev2
            )
            log_probs[:, t] = lp
            x_prev2 = x_prev1
            x_prev1 = x[:, t]

        return log_probs, (x_prev1, x_prev2)
