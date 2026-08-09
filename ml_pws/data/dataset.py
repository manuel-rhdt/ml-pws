"""Unified dataset generation for any stimulus + likelihood model pair."""

import torch

from ml_pws.mutual_information.protocols import StimulusModel


@torch.no_grad()
def generate_data(
    N: int,
    seq_len: int,
    stimulus_model: StimulusModel,
    output_model,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate N (stimulus, observation) pairs from any model pair.

    Args:
        N:                number of independent trials.
        seq_len:          length of each trial in timesteps.
        stimulus_model:   implements :class:`StimulusModel`
                          (``initial_state`` + ``propagate``).
        likelihood_model: implements :class:`LikelihoodModel` **and** its
                          optional ``sample`` method.  A ``NotImplementedError``
                          is raised at runtime if the model does not support
                          ancestral sampling.
        seed:             random seed for reproducibility.

    Returns:
        s: ``(N, stim_dim, seq_len)`` stimulus tensor.
        x: ``(N, seq_len)`` observation tensor.
    """
    torch.manual_seed(seed)
    state = stimulus_model.initial_state(N)
    s, _ = stimulus_model.propagate(state, seq_len)
    x = output_model.sample(s)
    return s, x
