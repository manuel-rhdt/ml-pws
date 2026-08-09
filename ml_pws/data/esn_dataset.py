"""ESN benchmark dataset: helper to construct an EchoStateNetwork."""

from ml_pws.models.echo_state_network import EchoStateNetwork


def make_esn(
    reservoir_size: int = 256,
    spectral_radius: float = 1.0,
    input_scale: float = 0.5,
    feedback_scale: float = 0.5,
    noise_scale: float = 1e-1,
    seed: int = 41,
) -> EchoStateNetwork:
    """Construct a EchoStateNetwork with fixed random weights.

    Args:
        reservoir_size:  number of reservoir units.
        spectral_radius: spectral radius of the reservoir weight matrix.
        input_scale:     standard deviation of the input weight initialisation.
        input_scale:     standard deviation of the feedback weight initialisation.
        noise_scale:     additive readout noise standard deviation.
        seed:            random seed used to initialise the reservoir.

    Returns:
        A EchoStateNetwork with frozen weights.
    """
    return EchoStateNetwork(
        reservoir_size=reservoir_size,
        spectral_radius=spectral_radius,
        input_scale=input_scale,
        feedback_scale=feedback_scale,
        noise_scale=noise_scale,
        seed=seed,
    )
