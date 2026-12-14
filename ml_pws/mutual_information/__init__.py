"""Mutual information estimation methods."""

from .pws import FilterMetrics, ParticleFilter, PWSResult, pws_estimate, smc_marginal_estimate
from .protocols import StimulusModel, LikelihoodModel, PoissonLikelihood, ESNLikelihood, LSTMLikelihood
from .contrastive_mi import (
    LSTMEncoder,
    BilinearScore,
    ConcatMLPScore,
    RecurrentScore,
    MINEEstimator,
    SMILEEstimator,
    InfoNCEEstimator,
)
from .doe import DoeEstimator
from .rates import (
    NATS_TO_BITS,
    extrapolate_1_over_M,
    rate,
    rate_at_duration,
    rate_curve,
    slope_rate,
)

__all__ = [
    "StimulusModel",
    "FilterMetrics",
    "LikelihoodModel",
    "ParticleFilter",
    "PoissonLikelihood",
    "ESNLikelihood",
    "LSTMLikelihood",
    "PWSResult",
    "pws_estimate",
    "smc_marginal_estimate",
    "LSTMEncoder",
    "BilinearScore",
    "ConcatMLPScore",
    "RecurrentScore",
    "MINEEstimator",
    "SMILEEstimator",
    "InfoNCEEstimator",
    "DoeEstimator",
    "NATS_TO_BITS",
    "extrapolate_1_over_M",
    "rate",
    "rate_at_duration",
    "rate_curve",
    "slope_rate",
]
