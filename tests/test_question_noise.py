"""Noise request identity preserves positive widths across numerical coordinates."""

import math

import pytest
from ml_platform_symbolic.question_results import conditional_request


def request(sigma, unit, axis):
    if axis == "gaussian":
        noise = {"family": "iid_gaussian_known_sigma", "sigma": sigma, "unit": unit}
    else:
        noise = {"family": "linear_deming_known_sigma", "feature": "x", "slope": "a", "intercept": "b",
                 "sigma_x": .1, "input_unit": "m", "sigma_y": .2, "unit": "K"}
        noise["sigma_x" if axis == "deming_x" else "sigma_y"] = sigma
        noise["input_unit" if axis == "deming_x" else "unit"] = unit
    return conditional_request({"expression": "a"}, confidence_level=.95, observation_model=noise)


@pytest.mark.parametrize("axis", ["gaussian", "deming_x", "deming_y"])
@pytest.mark.parametrize("sigma,unit,reason", [(1e-310, "eV", "underflow"), (2e-310, "eV", "underflow"),
                                               (1e308, "MPa", "nonfinite")])
def test_unrepresentable_canonical_noise_is_rejected_before_request_identity(axis, sigma, unit, reason):
    with pytest.raises(ValueError, match=reason):
        request(sigma, unit, axis)


@pytest.mark.parametrize("axis", ["gaussian", "deming_x", "deming_y"])
@pytest.mark.parametrize("sigma,unit", [(1e-300, "eV"), (1e290, "MPa")])
def test_representable_tiny_and_large_widths_keep_distinct_requests(axis, sigma, unit):
    small, large = request(sigma, unit, axis), request(2*sigma, unit, axis)
    field = {"gaussian": "sigma_canonical", "deming_x": "sigma_x_canonical",
             "deming_y": "sigma_y_canonical"}[axis]
    a, b = small["observation_model"][field], large["observation_model"][field]
    assert 0 < a < b and math.isfinite(b)
    assert small != large


@pytest.mark.parametrize("axis", ["gaussian", "deming_x", "deming_y"])
@pytest.mark.parametrize("sigma", [True, 0., -1., float("inf"), float("nan")])
def test_invalid_noise_is_not_a_positive_known_error_width(axis, sigma):
    with pytest.raises(ValueError, match="positive finite sigma"):
        request(sigma, "m", axis)


@pytest.mark.parametrize("axis", ["gaussian", "deming_x", "deming_y"])
def test_noise_width_ignores_unit_origins_and_retains_equivalent_requests(axis):
    assert request(2., "deg_C", axis) == request(2., "K", axis)
    assert request(.01, "MPa", axis) == request(10000., "Pa", axis)
