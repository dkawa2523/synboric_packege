"""Actual SLSQP inference with independent linear Gaussian/latent measurement oracles."""

from copy import deepcopy

import numpy as np
import pytest
from ml_platform_symbolic.equation_evaluation.backends.likelihood import profile_likelihood
from ml_platform_symbolic.execution_views import bind_view
from ml_platform_symbolic.expressions import equation_text, parse_expression
from ml_platform_symbolic.hypotheses import Prediction
from ml_platform_symbolic.question_results import compile_quantity


def job(expression="a*x0", parameters=None, *, x=None, y=None, compiled=None):
    x = np.linspace(0.5, 2.0, 24) if x is None else np.asarray(x)
    y = 2*x if y is None else np.asarray(y)
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    parameters = parameters or {"a": {"value": 1.0, "unit": "1", "trainable": True, "bounds": [-3, 3]}}
    for parameter in parameters.values():
        parameter.setdefault("origin", "user_declared")
    equation = parse_expression(expression, variables, trainable=False, parameters=parameters)
    prediction = Prediction.bind({"id": "mechanism", "kind": "explicit", "equation": equation}, {
        "variables": variables, "target": {"column": "y", "unit": "1"},
        "feature_ranges": [[float(x.min()), float(x.max())]],
    }).record
    names = [name for name, parameter in parameters.items() if parameter.get("trainable") and not parameter.get("tied_to")]
    return {"equation": equation, "prediction": prediction, "free_names": names, "variable_ids": ["x0"], "X": x[:, None].tolist(), "y": y.tolist(),
            "parameter_scales": [1.0]*len(names), "lower": [parameters[name]["bounds"][0] for name in names],
            "upper": [parameters[name]["bounds"][1] for name in names], "data_scale": float(np.std(y)) or 1.0,
            "likelihood": {"family": "iid_gaussian_known_sigma", "sigma": 0.2, "estimand": "conditional_model"},
            "target_domain": None, "compiled_constraints": compiled,
            "parameter_ranges": {}, "parameter_steps": {}, "quantities": [],
            "confidence_level": .95, "threshold_increment": 1.920729410347062,
            "maxiters": 1000, "inference_binding": "test-frozen-binding"}


def quantity(request, name="a", expression=None, limits=(-3, 3)):
    ast = {"param": name} if expression is None else expression
    equation = {**request["equation"], "ast": ast}
    text = equation_text(equation, [], parameter_names=True)
    record = bind_view({**request["prediction"], "equation": request["equation"]})
    definition = compile_quantity(record, record["applicable_schema"], {
        "id": name, "unit": "1", "definition": {"expression": text},
    })
    return {**definition, "range": list(limits)}


def test_required_increasing_response_is_kept_during_fit_and_endpoint():
    x = np.linspace(0.5, 2.0, 24)
    compiled = {"points": [[0.9], [1.0], [1.1]], "terms": [{"indices": [0, 1, 2], "order": 1,
                "step": 0.1, "denominator": 0.2, "lower": 0.0, "upper": None, "scale": 1.0}], "data_scale": 1.0}
    request = job(x=x, y=-x, compiled=compiled)
    request["quantities"] = [quantity(request)]
    original = deepcopy(request)
    result = profile_likelihood(request)
    assert result["outcome"] == "ok" and 0 <= result["optimum"][0] < 1e-6
    endpoint = result["quantities"][0]
    expected_upper = -1 + np.sqrt(1 + 2*request["threshold_increment"]*0.2**2/(x@x))
    assert endpoint["native_endpoints"]["right"] == pytest.approx(expected_upper, abs=1e-6)
    assert all(parameters[0] >= 0 for parameters in endpoint["parameters"])
    assert result["inference_binding"] == request["inference_binding"] and request == original


def test_latent_affine_interval_matches_analytic_concentrated_likelihood():
    x = np.linspace(-1, 1, 24)
    request = job("b*x0+a", {"a": {"value": 0.8, "unit": "1", "trainable": True, "bounds": [-5, 5]},
                            "b": {"value": 1.8, "unit": "1", "trainable": True, "bounds": [0.1, 5]}},
                  x=x, y=1+2*x)
    request["likelihood"] = {"family": "linear_deming_known_sigma", "sigma_x": 0.2, "sigma_y": 0.2,
                              "slope": "b", "intercept": "a", "feature_index": 0, "estimand": "latent_relation"}
    request["quantities"] = [quantity(request, "b", limits=(0.5, 4))]
    result = profile_likelihood(request)
    np.testing.assert_allclose(result["optimum"], [1, 2], atol=1e-5)
    mass, increment = x@x, request["threshold_increment"]
    expected = np.sort(np.roots([mass-2*increment*0.2**2, -4*mass, 4*mass-2*increment*0.2**2]))
    actual = result["quantities"][0]["native_endpoints"]
    np.testing.assert_allclose([actual["left"], actual["right"]], expected, atol=1e-6)


def test_tied_and_fixed_coefficients_survive_interval_estimation():
    x = np.linspace(0.5, 2.0, 24)
    parameters = {"a": {"value": 1.0, "unit": "1", "trainable": True, "bounds": [0, 2]},
                  "alias": {"value": 1.0, "unit": "1", "trainable": False, "tied_to": "a", "bounds": [0, 2]},
                  "fixed": {"value": 1.0, "unit": "1", "trainable": False, "bounds": [1, 1]}}
    request = job("a*x0+alias*x0+fixed", parameters, x=x, y=3*x+1)
    request["quantities"] = [quantity(request, "slope", {"op": "add", "args": [{"param": "a"}, {"param": "alias"}]}, (0, 4))]
    result = profile_likelihood(request)
    assert result["optimum"][0] == pytest.approx(1.5, abs=1e-6)
    width = np.sqrt(2*request["threshold_increment"]*0.2**2/(x@x))
    endpoints = result["quantities"][0]["native_endpoints"]
    np.testing.assert_allclose([endpoints["left"], endpoints["right"]], [3-width, 3+width], atol=1e-6)
    assert request["equation"]["parameters"]["fixed"]["value"] == 1
    assert request["equation"]["parameters"]["alias"]["tied_to"] == "a"


def test_requested_scan_limits_are_not_confidence_endpoints():
    request = job()
    request["equation"]["parameters"]["a"]["value"] = 2.0
    request["quantities"] = [quantity(request, limits=(1.999, 2.001))]
    result = profile_likelihood(request)
    profile = result["quantities"][0]
    assert set(profile["endpoint_kinds"].values()) == {"scan_limit"}
    assert profile["native_endpoints"] == {"left": None, "right": None}


def test_stationary_nonlinear_quantity_is_not_a_zero_width_confidence_interval():
    request = job(y=np.zeros(24))
    request["equation"]["parameters"]["a"]["value"] = 0.0
    request["quantities"] = [quantity(request, "squared", {"op": "mul", "args": [{"param": "a"}, {"param": "a"}]}, (0, 4))]
    result = profile_likelihood(request)
    profile = result["quantities"][0]
    assert profile["native_endpoints"] == {"left": None, "right": None}
    assert "Identifiable" not in profile["retcodes"].values()
    assert profile["endpoint_kinds"]["right"] == "stationary_unverified"


@pytest.mark.parametrize("case", ["infeasible", "budget"])
def test_solver_failure_or_infeasibility_does_not_become_a_fit(case):
    request = job()
    if case == "budget":
        request["maxiters"] = 1
    else:
        request["upper"] = [1.0]
        request["compiled_constraints"] = {"points": [[1]], "terms": [{"indices": [0], "coefficients": [1],
            "lower": 2.0, "upper": None, "scale": 1.0}], "data_scale": 1.0}
    result = profile_likelihood(request)
    assert result["outcome"] == "failed" and result["optimum"] is None
    assert not result["quantities"] and not result["profiles"]
