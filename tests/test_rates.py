"""The shared information-rate estimator (ml_pws.mutual_information.rates).

Pure numpy, no torch: the rate arithmetic is independent of the PWS backend, so it
is testable without installing the full stack.  The module is loaded by file path
because ``ml_pws.mutual_information.__init__`` eagerly imports torch.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_RATES_PATH = (
    Path(__file__).resolve().parents[1]
    / "ml_pws" / "mutual_information" / "rates.py"
)
_spec = importlib.util.spec_from_file_location("ml_pws_rates", _RATES_PATH)
rates = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rates)

NATS_TO_BITS = rates.NATS_TO_BITS
extrapolate_1_over_M = rates.extrapolate_1_over_M
rate = rates.rate
rate_at_duration = rates.rate_at_duration
rate_curve = rates.rate_curve
slope_rate = rates.slope_rate


def test_rate_is_information_over_duration():
    assert rate(4.0, 8.0) == 2.0
    assert rate(0.5, 1.0) == 2.0
    with pytest.raises(ValueError):
        rate(0.0, 1.0)


def test_rate_at_duration_picks_nearest_grid_point_and_accepts_float32_endpoint():
    # The PWS grid is float32: T = 4 s ends at 3.99999976.
    t = np.array([0.0, 0.01, 3.99999976])
    I = np.array([0.0, 0.05, 8.0])
    assert rate_at_duration(t, I, 4.0) == pytest.approx(8.0 / 3.99999976)


def test_rate_at_duration_snaps_a_grid_ending_one_step_short():
    # Single-neuron sweeps end at 3.99 s (400 points); T=4 uses the last point.
    t = np.linspace(0.0, 3.99, 400)
    I = 2.0 * t
    assert rate_at_duration(t, I, 4.0) == pytest.approx(2.0)


def test_rate_at_duration_rejects_durations_outside_the_grid():
    t = np.array([0.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        rate_at_duration(t, np.zeros(3), 4.0)


def test_rate_curve_drops_the_degenerate_zero_duration():
    t, R = rate_curve([0.0, 1.0, 2.0], [0.0, 2.0, 6.0])
    assert list(t) == [1.0, 2.0]
    assert list(R) == [2.0, 3.0]


def test_extrapolate_recovers_the_intercept_of_a_linear_fit_in_1_over_m():
    M = np.array([1000.0, 2000.0, 4000.0])
    # I(M, t) = I_inf(t) + c/t; two time points with different true values.
    I_inf = np.array([4.0, 9.0])
    c = np.array([0.4, 0.8])  # bias at M=1000
    mi = I_inf[None, :] + c[None, :] * (1000.0 / M)[:, None]
    extrap, std = extrapolate_1_over_M(M, mi)
    np.testing.assert_allclose(extrap, I_inf, atol=1e-12)
    assert std is None


def test_extrapolate_to_bits_matches_manual_conversion():
    M = np.array([1000.0, 4000.0])
    I_inf = np.array([1.0, 2.0])
    mi = I_inf[None, :] + 0.1 * (1000.0 / M)[:, None]
    extrap_nats, _ = extrapolate_1_over_M(M, mi)
    extrap_bits, _ = extrapolate_1_over_M(M, mi, to_bits=True)
    np.testing.assert_allclose(extrap_nats, I_inf, atol=1e-12)
    np.testing.assert_allclose(extrap_bits, I_inf * NATS_TO_BITS, atol=1e-12)


def test_extrapolate_with_a_single_M_returns_the_curve_untouched():
    mi = np.array([[1.0, 2.0, 3.0]])
    extrap, _ = extrapolate_1_over_M([2000.0], mi)
    np.testing.assert_allclose(extrap, mi[0])


def test_slope_rate_is_the_linear_trend_ignoring_the_offset():
    t = np.linspace(0.0, 4.0, 401)
    I = 0.5 + 2.0 * t  # slope 2, offset 0.5
    assert slope_rate(t, I, 0.0, 4.0) == pytest.approx(2.0)
    assert slope_rate(t, I, 0.5, 4.0) == pytest.approx(2.0)


def test_slope_and_ratio_agree_for_a_purely_linear_curve_through_the_origin():
    t = np.linspace(0.0, 4.0, 401)
    I = 1.5 * t
    assert rate_at_duration(t, I, 4.0) == pytest.approx(1.5)
    assert rate(4.0, I[-1]) == pytest.approx(1.5)
    assert slope_rate(t, I, 0.0, 4.0) == pytest.approx(1.5)
