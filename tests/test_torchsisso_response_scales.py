"""Physical scale changes must not change the same constrained linear fit."""
import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryRequest
from ml_platform_symbolic.expressions import evaluate
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction

pytestmark = pytest.mark.native


@pytest.mark.parametrize("scale", [1.0, 1e-9, 1e-12, 1e-19, 1e9])
@pytest.mark.parametrize("offset", [0.0, 1e6])
def test_ordinary_adapter_analytic_constrained_solution_and_replay(tmp_path, scale, offset):
    from ml_platform_symbolic.engines.torchsisso import discover

    x = np.linspace(-1.0, 1.0, 100)[:, None]
    variables = [{"id": "x", "column": "x", "unit": "1", "domain": [-1.0, 1.0]}]
    target = {"column": "y", "unit": "A"}
    request = DiscoveryRequest(
        x,
        scale * (offset + 2 * x[:, 0]),
        np.arange(len(x)),
        variables,
        target,
        ["add", "mul"],
        {
            "max_nodes": 9,
            "probes": [{"x": 0.0}],
            "response_bounds": [scale * (offset + 2.9), scale * (offset + 3.1)],
            "response_mode": "search",
            "response_enforcement": "hard",
        },
        17,
        {"n_expansion": 1, "n_term": 1, "k": 1, "dimensional": False},
    )
    result = discover(request, DiscoveryContext(tmp_path))
    assert result.status == "ok", result.summary
    assert len(result.candidates) == 1
    equation = result.candidates[0].equation
    prediction = evaluate(equation, x, variables)
    # Unique constrained LS solution: slope=2s and f(0)=lower bound.
    inferred_intercept = evaluate(equation, np.zeros((1, 1)), variables)[0]
    assert inferred_intercept >= request.limits["response_bounds"][0]
    assert inferred_intercept <= request.limits["response_bounds"][1]
    np.testing.assert_allclose((prediction / scale - offset), 2.9 + 2 * x[:, 0], atol=3e-6, rtol=0)
    response = json.loads((tmp_path / "torchsisso_response.json").read_text())
    model = response["models"][0]
    assert model["optimizer_converged"]
    assert model["solution_origin"] in {"optimized", "inward_optimized"}
    assert model["solver"]["coefficient_coordinates"]["scale"] > 0
    bundle = save_prediction(tmp_path / "model.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, {"variables": variables, "target": target, "feature_ranges": [[-1.0, 1.0]]}, {}))
    replay = load_prediction(bundle).predict(pd.DataFrame({"x": x[:, 0]}))
    np.testing.assert_array_equal(replay, prediction)


@pytest.mark.parametrize("constant", [0.0, 1e-19, 1e9])
@pytest.mark.parametrize("displaced", [False, True])
def test_constant_target_solver_displacement_scale_preserves_original_bounds(constant, displaced):
    # The public adapter deliberately rejects zero-variance targets. Exercise
    # the same actual native Regressor/ResponseSearch solve boundary directly.
    import torch
    from ml_platform_symbolic.engines.torchsisso_budget import NodeBudget
    from ml_platform_symbolic.engines.torchsisso_response import ResponseSearch
    from TorchSisso.Regressor import Regressor

    x = np.linspace(-1.0, 1.0, 100)[:, None]
    scale = constant if constant else 1e-19
    lower, upper = (constant + 2.9 * scale, constant + 3.1 * scale) if displaced else (constant, constant)
    compiled = {
        "points": [[0.0]],
        "data_scale": 1.0,
        "terms": [
            {"indices": [0], "coefficients": [1.0], "lower": lower, "upper": upper, "scale": 1.0, "name": "value"}
        ],
    }
    response = ResponseSearch(compiled, lambda names: np.zeros((1, len(names))))
    reg = Regressor(
        torch.tensor(x),
        torch.full((100,), constant, dtype=torch.float64),
        ["x"],
        dimension=1,
        sis_features=1,
        node_budget=NodeBudget(9, lambda _: 1),
        response_search=response,
    )
    reg.regressor_fit()
    model = reg.portable_models_[0]
    assert model["optimizer_converged"]
    assert lower <= model["intercept"] <= upper
    assert (model["intercept"] - constant) / scale == pytest.approx(2.9 if displaced else 0.0, abs=1e-8)
    assert model["coefficients"][0] / scale == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize("scale", [1e-19, 1e9])
def test_two_descriptor_hard_fit_at_both_response_scales(scale):
    import torch
    from ml_platform_symbolic.engines.torchsisso_budget import NodeBudget
    from ml_platform_symbolic.engines.torchsisso_response import ResponseSearch
    from TorchSisso.Regressor import Regressor

    x = np.random.default_rng(42).uniform(-1, 1, (100, 2))
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    compiled = {
        "points": points.tolist(),
        "data_scale": scale,
        "terms": [
            {
                "indices": [i],
                "coefficients": [1.0],
                "lower": (value - 1e-7) * scale,
                "upper": (value + 1e-7) * scale,
                "scale": scale,
                "name": "value",
            }
            for i, value in enumerate([0.0, 1.0, 1.0])
        ],
    }
    response = ResponseSearch(compiled, lambda names: points[:, [["x", "z"].index(n) for n in names]])
    reg = Regressor(
        torch.tensor(x),
        torch.tensor(scale * x.sum(axis=1)),
        ["x", "z"],
        dimension=2,
        sis_features=2,
        node_budget=NodeBudget(13, lambda _: 1),
        response_search=response,
    )
    reg.regressor_fit()
    assert response.counts["infeasible"] > 0
    model = reg.portable_models_[0]
    assert model["term_count"] == 2 and model["optimizer_converged"]
    assert model["intercept"] / scale == pytest.approx(0.0, abs=1e-7)
    np.testing.assert_allclose(np.asarray(model["coefficients"]) / scale, [1.0, 1.0], atol=1e-7)


@pytest.mark.parametrize("scale", [1e-19, 1e9])
def test_derivative_bound_uses_same_scale_as_value_fit(scale):
    import torch
    from ml_platform_symbolic.engines.torchsisso_budget import NodeBudget
    from ml_platform_symbolic.engines.torchsisso_response import ResponseSearch
    from TorchSisso.Regressor import Regressor

    x = np.linspace(-1.0, 1.0, 100)[:, None]
    compiled = {
        "points": [[-0.25], [0.0], [0.25]],
        "data_scale": scale,
        "terms": [
            {
                "indices": [1],
                "coefficients": [1.0],
                "lower": 2.9 * scale,
                "upper": 3.1 * scale,
                "scale": scale,
                "name": "value",
            },
            {
                "indices": [0, 1, 2],
                "order": 1,
                "step": 0.25, "denominator": 0.5,
                "lower": None,
                "upper": 0.0,
                "scale": scale,
                "name": "derivative",
            },
        ],
    }
    response = ResponseSearch(compiled, lambda names: np.asarray(compiled["points"]))
    reg = Regressor(
        torch.tensor(x),
        torch.tensor(2 * scale * x[:, 0]),
        ["x"],
        dimension=1,
        sis_features=1,
        node_budget=NodeBudget(9, lambda _: 1),
        response_search=response,
    )
    reg.regressor_fit()
    model = reg.portable_models_[0]
    assert model["optimizer_converged"]
    assert model["intercept"] / scale == pytest.approx(2.9, abs=1e-7)
    assert model["coefficients"][0] / scale == pytest.approx(0.0, abs=1e-7)


@pytest.mark.parametrize("scale", [1e-19, 1e9])
def test_shared_fixed_affine_hard_response_native_and_reload(tmp_path, scale):

    from ml_platform_symbolic.engines.torchsisso import discover
    from ml_platform_symbolic.equation_templates import validate_template

    x = np.linspace(-1.0, 1.0, 100)[:, None]
    variables = [{"id": "x", "column": "x", "unit": "1", "domain": [-1.0, 1.0]}]
    target = {"column": "y", "unit": "1"}
    call = {"slot": "f", "args": [{"var": "x"}]}
    raw = {
        "coordinate_space": "working",
        "knowledge": {"kind": "hypothesis", "statement": "Fixed shared affine case"},
        "ast": {"op": "mul", "args": [{"const": -scale}, {"op": "add", "args": [call, deepcopy(call)]}]},
        "slots": {
            "f": {
                "arguments": [{"name": "u", "unit": "1"}],
                "unit": "1",
                "max_nodes": 5,
                "allowed_operators": ["add", "mul"],
            }
        },
    }
    operators = ["add", "mul"]
    template = validate_template(raw, variables, target, operators, {})
    request = DiscoveryRequest(
        x,
        -2 * scale * (0.7 + 1.3 * x[:, 0]),
        np.arange(len(x)),
        variables,
        target,
        operators,
        {
            "max_nodes": 80,
            "probes": [{"x": 0.0}],
            "response_bounds": [2.9 * scale, 3.1 * scale],
            "response_mode": "search",
            "response_enforcement": "hard",
        },
        17,
        {"n_expansion": 1, "n_term": 1, "k": 1, "dimensional": True},
        equation_template=template,
    )
    result = discover(request, DiscoveryContext(tmp_path))
    assert result.status == "ok", result.summary
    equation = result.candidates[0].equation
    prediction = evaluate(equation, x, variables)
    np.testing.assert_allclose(prediction / scale, 2.9 - 2.6 * x[:, 0], atol=1e-7, rtol=0)
    response = json.loads((tmp_path / "torchsisso_response.json").read_text())
    assert response["models"][0]["optimizer_converged"]
    assert result.candidates[0].native_check["finite_point_feasible"]
    bundle = save_prediction(tmp_path / "model.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, {"variables": variables, "target": target, "feature_ranges": [[-1.0, 1.0]]}, {}))
    np.testing.assert_array_equal(load_prediction(bundle).predict(pd.DataFrame({"x": x[:, 0]})), prediction)
