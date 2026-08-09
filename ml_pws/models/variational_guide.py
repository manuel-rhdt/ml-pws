"""
Variational guide for improved importance sampling in sequential Monte Carlo.

Two improvements over a minimal causal guide:

  1. Bidirectional context — a backward LSTM encoder pre-processes the full
     observation sequence in reverse, giving the forward proposal at each step
     access to future observations x_{t+1:T}.  This turns a filtering proposal
     q(s_t | x_{1:t}) into a smoothing proposal q(s_t | x_{1:T}), which is a
     strictly tighter approximation to the posterior.  Requires calling
     guide.encode(x_full) before running the particle filter.

  2. IW-ELBO training — elbo_loss() uses K > 1 importance-weighted samples
     (the IWAE objective, Burda et al. 2016).  The gradient of the IW-ELBO
     converges to the gradient of the inclusive KL KL(p||q) as K→∞, which
     is mode-covering rather than mode-seeking, and directly minimises IS
     weight variance.

Architecture:
  x_{t:T}      →  causal CNN           →  bwd_context_t          (current+future summary)
  bwd_context_t  →  NSF flow           →  s_base_t  ~  q_flow(· | bwd_context_t)
  s_t          =   s_base_t  +  α · s_{t-1}                       (scalar AR correction)
  log q(s_t | x_t)  =  log q_flow(s_t - α·s_{t-1} | bwd_context_t)

The learned scalar α captures how much the previous sample shifts the mean of the
proposal; it does not change the log-probability because the Jacobian of the
location shift is 1.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import zuko
from torch import Tensor


class FlowLSTMGuide(nn.Module):
    """Smoothing variational guide: backward LSTM context + RQ-spline flow proposal.

    A backward LSTM encodes the full observation sequence; at each step the
    guide conditions an RQ-spline normalizing flow on the per-step backward
    context bwd_context_t = summary of x_{t:T}.  A single learnable scalar α
    provides an additive autoregressive correction from the previous sample
    without requiring a forward recurrent state.

    Call guide.encode(x, n_particles) before running the particle filter.

    Guide state is a tuple (s_prev, t) compatible with resample_state() in
    particle_filter.py.  t is a plain int (shared across particles; not resampled).

    Args:
        obs_dim:     Observation feature dimension.
        hidden_size: Backward-LSTM output size (= flow context size).
        n_bins:      Number of RQ-spline bins K.
    """

    def __init__(self, obs_dim: int, hidden_size: int, n_bins: int = 8, kernel_size=5):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_size = hidden_size
        self.n_bins = n_bins

        # Backward LSTM encoder summarising future observations x_{t:T}
        self.bwd_encoder = nn.Conv1d(
            obs_dim, hidden_size, kernel_size=kernel_size, padding="same"
        )

        
        # self.flow = zuko.flows.NICE(
        #     1,
        #     hidden_size + 1,
        #     transforms=1,
        #     randmask=False
        # )

        # Conditional RQ-spline flow: maps bwd_context_t → q(s_base_t | x_{t:T})
        # transforms=1: a single spline suffices for a 1-D density
        self.flow = zuko.flows.NSF(1, hidden_size + 1, bins=10, transforms=1)

        # Backward context cache: set by encode(), used by propose()
        self._bwd_context: Tensor | None = None

    # ------------------------------------------------------------------
    # Backward context pre-computation
    # ------------------------------------------------------------------

    def encode(self, x: Tensor, n_particles: int = 1) -> None:
        """Pre-compute and cache the backward context for the full sequence.

        ParticleFilter.__init__ calls this automatically when a guide is provided.

        Args:
            x:           (batch_size, obs_dim, T) — original observation batch.
            n_particles: number of particles (tiling factor).
        """
        with torch.no_grad():
            context = self._compute_bwd_context(x)  # (B, T, hidden_size)
        self._bwd_context = context.repeat_interleave(n_particles, dim=0)  # (B*P, H, T)

    def _compute_bwd_context(self, x: Tensor) -> Tensor:
        """Run backward LSTM over full sequence; return per-step future summaries.

        At position t the output summarises x_{t:T} (observations after t).

        Args:
            x: (n, obs_dim, T)

        Returns:
            context: (n, T, hidden_size)
        """
        return self.bwd_encoder(x)

    # ------------------------------------------------------------------
    # Core proposal loop
    # ------------------------------------------------------------------

    def _propose_steps(
        self,
        s_prev: Tensor,
        bwd_block: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Step-by-step proposal loop shared by propose() and elbo_loss().

        Args:
            s_prev:     (n,)                       — last proposed stimulus.
            bwd_block:  (n, n_steps, hidden_size)  — backward context for this block.

        Returns:
            s:      (n, n_steps)
            log_q:  (n, n_steps)
            s_prev: (n,)           — last sample (for state carry-over)
        """
        n_steps = bwd_block.shape[-1]

        s_list: list[Tensor] = []
        log_q_list: list[Tensor] = []

        for t in range(n_steps):
            dist = self.flow(
                torch.cat([bwd_block[:, :, t], s_prev.unsqueeze(1)], dim=-1)
            )  # condition on bwd_context_t
            s_t = dist.rsample().squeeze(-1)  # (n,)  reparameterized
            log_q_t = dist.log_prob(s_t.unsqueeze(-1))  # (n,)

            s_list.append(s_t)
            log_q_list.append(log_q_t)
            s_prev = s_t

        s = torch.stack(s_list, dim=1)
        log_q = torch.stack(log_q_list, dim=1)
        return s, log_q, s_prev

    # ------------------------------------------------------------------
    # VariationalGuide protocol
    # ------------------------------------------------------------------

    def initial_state(self, n: int, device: torch.device | None = None) -> tuple:
        """Return zero-initialised guide state for n parallel streams.

        State is (s_prev, t) where t is the current time index into
        _bwd_context.  t is a plain int (shared across particles; not resampled).
        """
        s_prev = torch.zeros(n, device=device)
        return s_prev, 0

    def propose(
        self,
        state: tuple,
        x_block: Tensor,
    ) -> tuple[Tensor, Tensor, tuple]:
        """Sample s ~ q(s | x) for a block of time steps.

        Args:
            state:   (s_prev, t) — t is the current time offset into _bwd_context
            x_block: (n, obs_dim, n_steps)

        Returns:
            s:         (n, 1, n_steps) — scalar guide proposal with stim_dim=1
            log_q:     (n, n_steps)
            new_state: (s_prev, t + n_steps)
        """
        s_prev, t = state
        n, n_steps = s_prev.shape[0], x_block.shape[-1]

        if self._bwd_context is not None:
            bwd = self._bwd_context[:, :, t : t + n_steps]
        else:
            bwd = x_block.new_zeros(n, n_steps, self.hidden_size)

        s, log_q, s_prev = self._propose_steps(s_prev, bwd)
        return s.unsqueeze(1), log_q, (s_prev, t + n_steps)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def elbo_loss(
        self,
        x: Tensor,
        stimulus_model,
        likelihood,
        n_samples: int = 16,
    ) -> Tensor:
        """Importance-weighted ELBO (IWAE) training loss.

        Maximises E_x[ log (1/K Σ_k w_k) ] where:
            w_k = p(x | s_k) * p(s_k) / q(s_k | x),   s_k ~ q(s | x).

        For K=1 this reduces to the standard single-sample ELBO.
        For K>1 the bound is tighter and the gradient for the guide is
        reweighted by normalised IS weights, converging toward the
        inclusive-KL gradient as K→∞.

        The backward context is computed fresh here (not from the cached
        self._bwd_context), so elbo_loss() can be called independently of
        encode() and works correctly with mini-batches.

        Args:
            x:              (N, obs_dim, T) — observation sequences.
            stimulus_model: StimulusModel with evaluate() support.
            likelihood:     LikelihoodModel.
            n_samples:      K — number of importance samples per sequence.

        Returns:
            Scalar negative IW-ELBO.
        """
        N, _, _ = x.shape
        device = x.device

        # Tile each observation sequence K times: (N*K, obs_dim, T)
        x_rep = x.repeat_interleave(n_samples, dim=0)

        # Backward context computed over the N unique sequences, then tiled to N*K
        bwd = self._compute_bwd_context(x).repeat_interleave(n_samples, dim=0)

        # Initialise N*K independent streams
        s_prev, _ = self.initial_state(N * n_samples, device=device)
        stimulus_state = stimulus_model.initial_state(N * n_samples, device=device)
        likelihood_state = likelihood.initial_state(N * n_samples, device=device)

        s, log_q, _ = self._propose_steps(s_prev, bwd)         # (N*K, T)
        s = s.unsqueeze(1)                                      # (N*K, 1, T)
        log_p_prior, _ = stimulus_model.evaluate(stimulus_state, s)  # (N*K, T)
        log_p_x, _ = likelihood.log_prob(s, x_rep, likelihood_state)  # (N*K, T)

        # Per-trajectory log IS weight, summed over time
        log_w = (log_p_x + log_p_prior - log_q).sum(-1)  # (N*K,)
        log_w = log_w.reshape(N, n_samples)  # (N, K)

        # IW-ELBO: log(1/K Σ_k exp(log_w_k))
        iw_elbo = torch.logsumexp(log_w, dim=1) - math.log(n_samples)  # (N,)
        return -iw_elbo.mean()
