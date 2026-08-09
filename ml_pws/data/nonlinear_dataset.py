"""Nonlinear benchmark dataset: helper to construct a ARStimulus."""

from ml_pws.models.arma_stimulus import ARMAStimulus, ARMAInitializer


def make_ar_stimulus(
    frequencies_hz: tuple[float, ...] = (5.0, 15.0, 30.0),
    radii: float | list[float] = 0.9,
    noise_std: float = 1.0,
    sample_rate: float = 100.0,
) -> ARMAStimulus:
    """Construct a ARStimulus with peaks at specified frequencies.

    Args:
        frequencies_hz: Peak frequencies in Hz.
        radii:          Pole radius (or radii) controlling peak sharpness.
                        A single float is broadcast to all frequencies;
                        a list must match ``len(frequencies_hz)``.
        noise_std:      Standard deviation of the input white noise.
        sample_rate:    Sampling rate in Hz.

    Returns:
        A ARStimulus with frozen coefficients.
    """
    freqs = list(frequencies_hz)
    if isinstance(radii, (int, float)):
        radii_list = [float(radii)] * len(freqs)
    else:
        radii_list = list(radii)
    initializer = ARMAInitializer(sample_rate=sample_rate)
    return initializer._create_from_poles(
        frequencies_hz=freqs,
        radii=radii_list,
        noise_std=noise_std,
    )
