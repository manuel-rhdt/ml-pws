"""
PWS (Path Weight Sampling) estimation of mutual information.

This module provides tools for estimating mutual information using
particle filtering and the PWS method with stochastic harmonic oscillator dynamics.
"""

from __future__ import annotations

import torch

from ml_pws.mutual_information.particle_filter import (
    FilterMetrics,
    ParticleFilter,
    PWSResult,
)
from ml_pws.mutual_information.protocols import LikelihoodModel, StimulusModel


def smc_marginal_estimate(
    stimulus_model: StimulusModel,
    likelihood: LikelihoodModel,
    x: torch.Tensor,
    num_particles=256,
    resample_interval=5,
    batch_size=8,
    resample_criterion=None,
    device=None,
    guide=None,
    accumulate_block_grads: bool = False,
):
    """Estimate marginal likelihood using Sequential Monte Carlo.

    Args:
        stimulus_model: StimulusModel for stimulus propagation
        likelihood: LikelihoodModel for observation log-probabilities
        x: Observation tensor (total_size, obs_dim, seq_len)
        num_particles: Number of particles for SMC
        resample_interval: Number of time steps between candidate resampling events
        batch_size: Batch size for processing observations
        resample_criterion: ESS threshold below which resampling is triggered
            (default: num_particles / 2)
        device: Device to run computations on

    Returns:
        PWSResult with log_marginal and metrics (log_conditional is None).
    """
    total_size, _, n_max = x.shape
    device = device if device is not None else x.device

    batch_log_marginals = []
    batch_metrics = []
    for i in range(0, total_size, batch_size):
        pf = ParticleFilter(
            stimulus_model,
            likelihood,
            x[i : i + batch_size],
            num_particles,
            resample_criterion=resample_criterion,
            device=device,
            guide=guide,
            accumulate_block_grads=accumulate_block_grads,
        )
        for _ in range(n_max // resample_interval):
            pf(resample_interval)
        if n_max % resample_interval:
            pf(n_max % resample_interval)
        # Keep only the small outputs and drop the filter so its (batch_size *
        # num_particles) state tensors are freed before the next batch, rather
        # than holding every batch's filter alive until the end.
        batch_log_marginals.append(torch.cat(pf.log_marginals, dim=-1))
        batch_metrics.append(pf.metrics)
        del pf
    log_marginal = torch.cat(batch_log_marginals, dim=0)
    return PWSResult(
        log_marginal=log_marginal,
        metrics=FilterMetrics.concatenate(batch_metrics),
    )


def pws_estimate(
    likelihood: LikelihoodModel,
    stimulus_model: StimulusModel,
    s: torch.Tensor,
    x: torch.Tensor,
    M: int,
    device=None,
    batch_size=64,
    resample_interval=5,
    resample_criterion=None,
    guide=None,
    accumulate_block_grads: bool = False,
):
    """Estimate mutual information I(S; X) using Path Weight Sampling (PWS).

    MI is estimated as E[log p(x|s) - log p(x)], where:
      - log p(x|s) is the conditional log-likelihood, computed exactly by
        evaluating the likelihood model on the paired (s, x) samples.
      - log p(x) is the marginal log-likelihood, estimated via Sequential
        Monte Carlo (SMC): M particles are drawn from the stimulus prior and
        propagated forward; their importance weights give a Monte Carlo
        estimate of p(x) at each time step.

    The result contains cumulative log-likelihoods over time, giving MI as
    a function of trajectory duration.

    Args:
        likelihood: LikelihoodModel for observation log-probabilities
        stimulus_model: StimulusModel for stimulus propagation
        s: Stimulus tensor (N, stim_dim, seq_len) of the stimuli
        x: Observation tensor (N, obs_dim, seq_len)
        M: Number of particles for marginal estimation
        device: Device to run computations on (default: infer from x)
        batch_size: Number of trials processed in parallel during SMC
        resample_interval: Number of time steps between candidate resampling events.
            After each interval, resampling is performed only if the ESS drops
            below resample_criterion (adaptive resampling).
        resample_criterion: ESS threshold below which resampling is triggered
            (default: M / 2)

    Returns:
        PWSResult with log_conditional, log_marginal, and metrics.
        Use result.mutual_information for the MI estimate.
    """
    device = device if device is not None else x.device

    x = x.to(device)
    s = s.to(device)

    log_conditional, _ = likelihood.log_prob(s, x, ())
    log_conditional = log_conditional.cumsum(-1)  # (N, seq_len)

    smc = smc_marginal_estimate(
        stimulus_model,
        likelihood,
        x,
        num_particles=M,
        device=device,
        batch_size=batch_size,
        resample_interval=resample_interval,
        resample_criterion=resample_criterion,
        guide=guide,
        accumulate_block_grads=accumulate_block_grads,
    )
    return PWSResult(
        log_conditional=log_conditional,
        log_marginal=smc.log_marginal,
        metrics=smc.metrics,
    )
