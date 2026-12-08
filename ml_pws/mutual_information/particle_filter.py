"""
Bootstrap particle filter and supporting utilities.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def _detach_nested(x):
    """Recursively detach all tensors in a nested state tuple or list."""
    if isinstance(x, (tuple, list)):
        result = (_detach_nested(v) for v in x)
        return type(x)(result)
    if isinstance(x, torch.Tensor):
        return x.detach()
    return x


def resample(arr, indices):
    """
    Resamples arr along dimension 1 (the particle dimension) according to indices.

    This function is equivalent to:

    ```
    for i in range(len(batch_indices)):
        for j in range(arr.shape[1]):
            out[i, j] = arr[i, indices[i, j]]
    ```
    """
    extra_dims = arr.ndim - 2

    # Add extra singleton dimensions to indices and expand to match arr's shape
    # E.g., indices[B, N] -> indices[B, N, 1, 1, 1] -> indices[B, N, C, H, W]
    ii = indices[(Ellipsis,) + (None,) * extra_dims].expand(-1, -1, *arr.shape[2:])
    return torch.gather(arr, dim=1, index=ii)


def resample_state(
    state: tuple,
    batch_indices: torch.Tensor | slice,
    particle_indices: torch.Tensor,
    batch_size: int,
    n_particles: int,
) -> tuple:
    """Resample each tensor in the model-state tuple, handling nested tuples.

    Every leaf tensor in *state* is assumed to have shape (B*P, ...).  For the
    batch elements in *batch_indices* the particle dimension is resampled
    according to *particle_indices*.  Nested tuples are traversed recursively,
    so model states can be arbitrarily structured (e.g. ((h, c), x_prev)).

    Non-tensor leaves (e.g. a Python int time counter) are passed through
    unchanged, since they are shared across all particles.
    """
    result = []
    for item in state:
        if isinstance(item, (tuple, list)):
            result.append(
                type(item)(resample_state(item, batch_indices, particle_indices, batch_size, n_particles))
            )
        elif not isinstance(item, torch.Tensor):
            result.append(item)
        else:
            item = item.unflatten(0, (batch_size, n_particles))
            item[batch_indices] = resample(item[batch_indices], particle_indices)
            result.append(item.flatten(0, 1))
    return tuple(result)


@dataclass
class FilterMetrics:
    """Diagnostic metrics from a particle filter run."""

    resamples: torch.Tensor  # (n_steps,) average number of batches resampled per step
    weight_cv: torch.Tensor  # (N, n_steps) coefficient of variation of particle weights
    ess: torch.Tensor  # (N, n_steps) effective sample size

    # Guide diagnostics — None when no guide is used.
    # Shape (N, n_blocks) where n_blocks = seq_len // resample_interval.
    # log_p_x:    mean log p(x_t | s_t) per block — observation likelihood
    # log_p_prior: mean log p(s_t | s_{t-1}) per block — if very negative, proposals
    #              are landing in low-probability regions of the prior
    # log_q:      mean log q(s_t | x) per block — should exceed log_p_prior when the
    #             guide is concentrating mass toward the posterior
    # log_w_std:  std of (log_p_x + log_p_prior - log_q) across particles per block —
    #             the IS weight standard deviation; 0 for the optimal guide.  Compare to
    #             the bootstrap (no-guide) baseline: improvement means the guide is
    #             reducing weight variance.
    guide_log_p_x: torch.Tensor | None = None
    guide_log_p_prior: torch.Tensor | None = None
    guide_log_q: torch.Tensor | None = None
    guide_log_w_std: torch.Tensor | None = None

    @classmethod
    def concatenate(cls, metrics: list[FilterMetrics]) -> FilterMetrics:
        """Combine per-batch FilterMetrics into a single object.

        Batch-indexed fields (weight_cv, ess, guide_*) are concatenated along
        dim 0.  resamples is averaged across splits (it is a global fraction,
        not per-sequence).
        """
        def _cat(attr: str) -> torch.Tensor | None:
            tensors = [getattr(m, attr) for m in metrics]
            return None if tensors[0] is None else torch.cat(tensors, dim=0)

        return cls(
            resamples=torch.stack([m.resamples for m in metrics]).mean(0),
            weight_cv=torch.cat([m.weight_cv for m in metrics], dim=0),
            ess=torch.cat([m.ess for m in metrics], dim=0),
            guide_log_p_x=_cat("guide_log_p_x"),
            guide_log_p_prior=_cat("guide_log_p_prior"),
            guide_log_q=_cat("guide_log_q"),
            guide_log_w_std=_cat("guide_log_w_std"),
        )


@dataclass
class PWSResult:
    """Output of pws_estimate and smc_marginal_estimate."""

    log_marginal: torch.Tensor  # (N, seq_len) standard SMC log-marginal
    metrics: FilterMetrics
    log_conditional: torch.Tensor | None = (
        None  # (N, seq_len) log p(x|s); None for smc_marginal_estimate
    )

    @property
    def mutual_information(self) -> torch.Tensor:
        """(N, seq_len) MI estimate."""
        if self.log_conditional is None:
            raise AttributeError(
                "log_conditional is not available from smc_marginal_estimate"
            )
        return self.log_conditional - self.log_marginal




class ParticleFilter(nn.Module):
    """
    A bootstrap particle filter for marginal likelihood estimation.

    Args:
        stimulus_model: StimulusModel providing propagation and particle initialisation
        likelihood: LikelihoodModel providing log-prob computation and state management
        x: Observation tensor (batch_size, obs_dim, seq_len)
        n_particles: Number of particles to use
        resample_criterion: ESS threshold for resampling (default: resample when ESS < n_particles/2)
        device: Device to run computations on
        guide: Optional VariationalGuide for improved importance sampling
    """

    def __init__(
        self,
        stimulus_model,
        likelihood,
        x: torch.Tensor,
        n_particles: int = 128,
        resample_criterion=None,
        device=None,
        guide=None,
        accumulate_block_grads: bool = False,
    ):
        super().__init__()
        batch_size, _, _ = x.shape
        self.device = device if device is not None else x.device
        self.batch_size = batch_size
        self.stimulus_model = stimulus_model
        self.likelihood = likelihood
        self.guide = guide
        self.n = 0  # current time step
        self.stimulus_state = stimulus_model.initial_state(batch_size * n_particles, self.device)
        # All particles of a batch element share the same observation, and
        # resampling never touches x, so keep it at batch resolution
        # (batch_size, obs_dim, seq_len) and replicate only the current block
        # to particle resolution in forward().  Materialising the full
        # n_particles-replicated sequence here would cost n_particles x more
        # memory for no benefit (OOM at large M).
        self.x = x  # (batch_size, obs_dim, seq_len)
        self.n_particles = n_particles
        self.log_marginals = []
        self.state = likelihood.initial_state(batch_size * n_particles, self.device)
        self.guide_state = (
            guide.initial_state(batch_size * n_particles, self.device)
            if guide is not None
            else None
        )
        if guide is not None:
            guide.encode(x, n_particles)
        self.weights = torch.zeros(
            batch_size, n_particles, device=self.device
        ) - np.log(n_particles) # initialize the particle weights to log(1/num_particles).
        self.resample_criterion = (
            n_particles / 2 if resample_criterion is None else resample_criterion
        )
        self.accumulate_block_grads = accumulate_block_grads
        self.resamples = []
        self.weight_cv = []
        self.ess = []

        # Source lists for FilterMetrics guide diagnostics; see FilterMetrics for docs.
        self.guide_log_p_x: list[torch.Tensor] = []
        self.guide_log_p_prior: list[torch.Tensor] = []
        self.guide_log_q: list[torch.Tensor] = []
        self.guide_log_w_std: list[torch.Tensor] = []

    @property
    def metrics(self) -> FilterMetrics:
        """Build a FilterMetrics snapshot from accumulated per-block lists."""
        # counts are ints on the CPU and device scalars on a GPU
        resamples_raw = torch.stack(
            [torch.as_tensor(count) for _, count in self.resamples]
        ).float().cpu()  # (n_blocks,) counts
        resamples_frac = resamples_raw / self.batch_size             # fraction resampled

        def _stack_or_none(lst: list) -> torch.Tensor | None:
            return torch.stack(lst, dim=-1) if lst else None

        return FilterMetrics(
            resamples=resamples_frac,
            weight_cv=torch.stack(self.weight_cv, dim=-1),
            ess=torch.stack(self.ess, dim=-1),
            guide_log_p_x=_stack_or_none(self.guide_log_p_x),
            guide_log_p_prior=_stack_or_none(self.guide_log_p_prior),
            guide_log_q=_stack_or_none(self.guide_log_q),
            guide_log_w_std=_stack_or_none(self.guide_log_w_std),
        )

    def _propagate(self, x_current: torch.Tensor, n_steps: int) -> torch.Tensor:
        """Propose stimulus and compute per-step log-likelihood increments.

        Either draws from the prior (bootstrap) or from the variational guide,
        then evaluates the likelihood.  Returns raw (B*P, n_steps)
        log-increments before cumsum or weight accumulation.
        """
        if self.guide is None:
            s_flat, self.stimulus_state = self.stimulus_model.propagate(
                self.stimulus_state, n_steps
            )
            logp_increment, self.state = self.likelihood.log_prob(
                s_flat, x_current, self.state
            )
        else:
            s_flat, log_q, self.guide_state = self.guide.propose(
                self.guide_state, x_current
            )
            log_p_prior, self.stimulus_state = self.stimulus_model.evaluate(
                self.stimulus_state, s_flat
            )
            log_p_x, self.state = self.likelihood.log_prob(
                s_flat, x_current, self.state
            )
            logp_increment = log_p_x + log_p_prior - log_q

            # Record per-block guide diagnostics (mean/std over particles and time).
            _bp = (self.batch_size, self.n_particles)
            _mean = lambda t: t.unflatten(0, _bp).mean(dim=(1, 2))  # (B,)
            log_w = log_p_x + log_p_prior - log_q                   # (B*P, n_steps)
            self.guide_log_p_x.append(_mean(log_p_x))
            self.guide_log_p_prior.append(_mean(log_p_prior))
            self.guide_log_q.append(_mean(log_q))
            self.guide_log_w_std.append(
                log_w.unflatten(0, _bp).std(dim=(1, 2))             # (B,)
            )
        return logp_increment

    def _update_weights(self, logp_increment: torch.Tensor) -> torch.Tensor:
        """Accumulate log-weights, record marginal estimates and diagnostics.

        Args:
            logp_increment: (B*P, resample_interval) raw per-step log-increments.

        Returns:
            ess: (B,) effective sample size for each batch element.
        """
        logp_increment = logp_increment.cumsum(-1).unflatten(
            0, (self.batch_size, self.n_particles)
        )  # (B, P, resample_interval)
        effective_weights = self.weights.unsqueeze(-1) + logp_increment
        log_marginal_block = torch.logsumexp(effective_weights, dim=1)  # (B, T)
        self.log_marginals.append(log_marginal_block)

        if self.accumulate_block_grads and log_marginal_block.requires_grad:
            # Backward immediately so the computation graph (and any tensors saved
            # by likelihood/stimulus ops in this block) is freed before resampling
            # mutates shared storage.  Each block contributes an independent gradient
            # estimate; summing them is valid under the "ignore resampling" approximation
            # already used for the state transitions.
            (-log_marginal_block[:, -1].mean()).backward()
            self.log_marginals[-1] = log_marginal_block.detach()

        self.weights += logp_increment[:, :, -1].detach()
        normalized_weights = F.softmax(self.weights, dim=1)  # (B, P)
        ess = 1 / torch.sum(normalized_weights**2, dim=1)  # (B,)
        self.ess.append(ess)
        self.weight_cv.append(normalized_weights.std(dim=1) / normalized_weights.mean(dim=1))
        return ess

    def _resample_if_needed(self, n_end: int, ess: torch.Tensor) -> None:
        """Adaptively resample particles for batch elements where ESS is too low.

        Resamples stimulus, likelihood, and guide states for any batch element
        whose ESS falls below self.resample_criterion.  Resets the weights of
        resampled particles to the current normalised log-marginal estimate.

        The two implementations draw from the same distribution.  The CPU one
        touches only the batch elements that need it (less work and memory); the
        other never makes the GPU wait for the host.
        """
        if ess.device.type == "cpu":
            self._resample_selected(n_end, ess)
        else:
            self._resample_fixed_shape(n_end, ess)

    def _resample_selected(self, n_end: int, ess: torch.Tensor) -> None:
        batch_indices = torch.where(ess < self.resample_criterion)[0]
        if len(batch_indices) == 0:
            self.resamples.append((n_end, 0))
            return

        indices = torch.distributions.Categorical(
            logits=self.weights[batch_indices].detach()
        ).sample((self.n_particles,)).T  # (len(batch_indices), n_particles)

        self._resample_states(batch_indices, indices)

        current_log_marginal_est = self.log_marginals[-1][:, -1]  # (B,)
        # Detach weights before indexed assignment: self.weights may have a grad_fn
        # at this point, and we want to cut gradient flow through resampling anyway.
        self.weights = self.weights.detach()
        self.weights[batch_indices] = (
            current_log_marginal_est[batch_indices].detach().unsqueeze(-1) - np.log(self.n_particles)
        )
        self.resamples.append((n_end, len(batch_indices)))

    def _resample_fixed_shape(self, n_end: int, ess: torch.Tensor) -> None:
        # No tensor here has a data-dependent shape, and nothing is read back.
        needed = (ess < self.resample_criterion).unsqueeze(-1)  # (B, 1)
        weights = self.weights.detach()
        # Uniform weights for rows that are not resampled: their draws are discarded.
        probs = F.softmax(weights.masked_fill(~needed, 0.0), dim=1)
        drawn = torch.multinomial(probs, self.n_particles, replacement=True)
        keep = torch.arange(self.n_particles, device=ess.device)
        indices = torch.where(needed, drawn, keep)  # (B, P)

        self._resample_states(slice(None), indices)

        reset = self.log_marginals[-1][:, -1:].detach() - np.log(self.n_particles)
        self.weights = torch.where(needed, reset, weights)
        self.resamples.append((n_end, needed.sum()))

    def _resample_states(self, batch_indices, indices: torch.Tensor) -> None:
        # Detach states before resampling: resample_state uses in-place indexing,
        # which requires plain tensors; and we intentionally cut gradient flow
        # through ancestor selection (the "ignore resampling" approximation).
        self.state = _detach_nested(self.state)
        self.stimulus_state = _detach_nested(self.stimulus_state)
        if self.guide_state is not None:
            self.guide_state = _detach_nested(self.guide_state)

        self.state = resample_state(
            self.state, batch_indices, indices, self.batch_size, self.n_particles
        )
        self.stimulus_state = resample_state(
            self.stimulus_state, batch_indices, indices, self.batch_size, self.n_particles
        )
        if self.guide_state is not None:
            self.guide_state = resample_state(
                self.guide_state, batch_indices, indices, self.batch_size, self.n_particles
            )

    def forward(self, n_steps: int):
        """Advance the filter by n_steps time steps."""
        n = self.n
        n_end = n + n_steps
        # Replicate just this block across particles (particle-major order, matching
        # the batch_size*n_particles layout of the states) rather than storing the
        # whole replicated sequence.
        x_current = self.x[:, :, n:n_end].repeat_interleave(
            self.n_particles, dim=0
        )  # (B*P, obs_dim, n_steps)
        self.n = n_end

        logp_increment = self._propagate(x_current, n_steps)
        ess = self._update_weights(logp_increment)

        if self.accumulate_block_grads:
            # After the per-block backward (in _update_weights), sever the link to
            # this block's computation graph so the next block starts fresh.
            # Without this, the next propagate() would reference the current block's
            # state tensors (which have grad_fn), causing a "second backward" error.
            self.stimulus_state = _detach_nested(self.stimulus_state)
            self.state = _detach_nested(self.state)
            if self.guide_state is not None:
                self.guide_state = _detach_nested(self.guide_state)

        self._resample_if_needed(n_end, ess)
