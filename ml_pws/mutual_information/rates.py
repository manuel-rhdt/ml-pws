"""Information-rate estimation from PWS mutual-information curves.

One definition, used by every figure and every stored result:

    R(T) = I(T) / T

i.e. the cumulative path mutual information divided by the trajectory duration,
evaluated at a fixed duration ``T``.  When a ``pws_convergence.json`` sweep is
available the curve ``I(T)`` is first extrapolated linearly in ``1/M`` (the
leading order of the Monte Carlo marginalization bias) to ``1/M -> 0``, so the
rate is ``I_ext(T)/T``.

The secant slope between two durations is kept only as a consistency check
(``slope_rate``): it is reported alongside the ratio estimator, never as the
headline number.
"""

from __future__ import annotations

import math

import numpy as np

NATS_TO_BITS = 1.0 / math.log(2.0)


def extrapolate_1_over_M(
    m_values, mi_mean, mi_std=None, *,
    to_bits: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extrapolate a per-M mutual-information curve to the 1/M -> 0 limit.

    Fits ``mi_mean(M) = intercept + slope / M`` at every time point (least squares
    in 1/M) and returns the intercept curve -- the estimate with the leading
    marginalization bias removed.  With a single M value the curve is returned
    untouched (no fit is possible).

    Args:
        m_values: particle counts, shape (K,)
        mi_mean:  per-M mean MI, shape (K, T)
        mi_std:   optional per-M std, shape (K, T); returned unchanged
        to_bits:  convert the result (nats -> bits) after extrapolation

    Returns:
        (mi_extrapolated, mi_std) in the units requested.
    """
    m = np.asarray(m_values, dtype=float)
    mi = np.asarray(mi_mean, dtype=float)
    if mi.ndim != 2:
        raise ValueError(f"mi_mean must have shape (K, T), got {mi.shape}")
    if mi.shape[0] == 1 or len(m) == 1:
        extrap = mi[0].copy()
    else:
        _, extrap = np.polyfit(1.0 / m, mi, 1)  # intercept per time point
    if to_bits:
        extrap = extrap * NATS_TO_BITS
    std = None if mi_std is None else np.asarray(mi_std, dtype=float)
    return extrap, std


def rate(T: float, I_T: float) -> float:
    """Information rate R(T) = I(T) / T at a single duration.

    The trajectory duration ``T`` must be the one the mutual information was
    accumulated to (in the same time units as the PWS grid).
    """
    if T <= 0:
        raise ValueError(f"trajectory duration must be positive, got {T}")
    return float(I_T) / float(T)


def rate_curve(t, I) -> tuple[np.ndarray, np.ndarray]:
    """R(T) = I(T)/T on the whole time grid (skips the degenerate T = 0)."""
    t = np.asarray(t, dtype=float)
    I = np.asarray(I, dtype=float)
    keep = t > 0
    return t[keep], I[keep] / t[keep]


def rate_at_duration(t, I, T: float) -> float:
    """Estimate at trajectory duration ``T``: ``I(T)/T`` on the nearest grid point.

    ``T`` is snapped to the last grid point of a grid that ends slightly short of it
    (the single-neuron sweeps end at 3.99 s, so ``T=4`` uses 3.99 s), which is the
    convention the sensitivity table states.  A grid whose end is more than one step
    short of ``T`` is an error, not a silent snap.
    """
    t = np.asarray(t, dtype=float)
    I = np.asarray(I, dtype=float)
    i = int(np.argmin(np.abs(t - T)))
    dt = float(np.min(np.diff(t))) if len(t) > 1 else 1.0
    # The PWS grid is float32 (T=4 s ends at 3.99999976) and single-neuron sweeps
    # end one step short (3.99 s); allow up to one grid step of slack.
    slack = max(1e-6, dt * (1 + 1e-6))
    if abs(t[i] - T) > slack:
        raise ValueError(f"T={T} outside the PWS grid [{t.min():.3f}, {t.max():.3f}]")
    return rate(t[i], I[i])


def slope_rate(t, I, t_min: float = 0.0, t_max: float = 4.0) -> float:
    """Slope of a linear fit of I(t) over ``t_min <= t <= t_max``.

    Consistency check for ``rate_at_duration``; it does not constrain the
    offset of I(t), which is why it is never the headline estimator.
    """
    t = np.asarray(t, dtype=float)
    I = np.asarray(I, dtype=float)
    mask = (t > 1e-9) & (t >= t_min - 1e-9) & (t <= t_max + 1e-9)
    if mask.sum() < 2:
        raise ValueError(f"window [{t_min}, {t_max}] has fewer than two points")
    slope, _ = np.polyfit(t[mask], I[mask], 1)
    return float(slope)
