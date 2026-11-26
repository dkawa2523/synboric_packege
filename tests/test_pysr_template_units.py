"""Declared physical slots use native dimensional fitness in the whole model."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.constraints import dimensions
from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryRequest
from ml_platform_symbolic.engines.pysr import discover, unit_profile
from ml_platform_symbolic.engines.pysr_objective import native_response_objective
from ml_platform_symbolic.equation_templates import validate_template
from ml_platform_symbolic.expressions import evaluate
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction


def physical_request(units=("A", "C", "s"), *, mode="hard"):
    first, output, coefficient = units
    X = np.random.default_rng(31).uniform(0.2, 2.0, (48, 2))
    variables = [
        {"id": "x0", "column": "first", "unit": first, "domain": [0.1, 3]},
        {"id": "x1", "column": "second", "unit": output, "domain": [0.1, 3]},
    ]
    target = {"column": "y", "unit": output}
    template = validate_template({
        "coordinate_space": "working",
        "ast": {"op": "add", "args": [
            {"op": "mul", "args": [{"param": "a"}, {"slot": "f", "args": [{"var": "x0"}]}]},
            {"slot": "g", "args": [{"var": "x1"}]},
        ]},
        "parameters": {"a": {"value": 1.0, "unit": coefficient, "trainable": True, "bounds": [0.5, 2.0]}},
        "slots": {
            "f": {"arguments": [{"name": "u", "unit": first}], "unit": first,
                  "allowed_operators": ["add", "mul"], "max_nodes": 5},
            "g": {"arguments": [{"name": "q", "unit": output}], "unit": output,
                  "allowed_operators": ["add", "mul"], "max_nodes": 5},
        },
        "knowledge": {"kind": "hypothesis", "statement": "Declared physical outer composition"},
    }, variables, target, ["add", "mul"], {})
    return DiscoveryRequest(
        X, 1.43 * X[:, 0] + X[:, 1], np.arange(len(X)), variables, target,
        ["add", "mul"], {"max_nodes": 30, "max_wall_seconds": 180, "probes": [],
                          "response_checks": [], "response_bounds": [None, None], "response_mode": "search"},
        17, {"unit_mode": mode, "dimensionless_constants_only": True,
             "niterations": 8, "populations": 2, "population_size": 24, "ncycles_per_iteration": 20,
             "seconds": 120}, equation_template=template,
    )


@pytest.mark.parametrize("mode", ["hard", "soft"])
def test_template_profile_keeps_units_in_native_slot_loss(mode):
    request = physical_request(mode=mode)
    model, fit, evidence = unit_profile(request)
    assert fit == {}  # Ordinary full-tree unit dispatch cannot handle TemplateExpression.
    assert evidence["native_units"] and len(evidence["slots"]) == 2
    assert model["dimensionless_constants_only"]
    options, objective = native_response_objective(request)
    source = options["loss_function_expression"]
    assert source.startswith("let\n") and "slot_unit_data1" in source
    assert source.count("DimensionalAnalysisModule.violates_dimensional_constraints(") == 2
    assert "slot_tree0, slot_unit_data0.X_units" in source
    assert ("unit_violation && return L(Inf)" in source) == (mode == "hard")
    assert objective["unit_search"] == evidence


@pytest.mark.parametrize("field", ["slot", "formal", "outer", "outer_mismatch"])
def test_template_unit_search_rejects_incomplete_or_conflicting_declarations(field):
    request = physical_request()
    if field == "slot":
        request.equation_template["slots"]["f"]["unit"] = None
    elif field == "formal":
        request.equation_template["slots"]["f"]["arguments"][0]["unit"] = None
    else:
        request.equation_template["parameters"]["a"]["unit"] = None if field == "outer" else "kg"
    with pytest.raises(ValueError):
        unit_profile(request)


@pytest.mark.native
@pytest.mark.parametrize("mode", ["hard", "soft"])
def test_native_template_fitness_rejects_same_numeric_dimension_error(mode):
    from ml_platform_symbolic.engines.pysr_template import template_specification
    from ml_platform_symbolic.engines.pysr_template_spec import DeclaredTemplateExpressionSpec
    from pysr.julia_import import jl

    request = physical_request(mode=mode)
    request.y = request.X[:, 0] + request.X[:, 1]
    options, _ = native_response_objective(request)
    loss = jl.seval(options["loss_function_expression"])
    specification, _ = template_specification(request.equation_template, request.variables, request.operators)
    native_spec = DeclaredTemplateExpressionSpec(**specification).julia_expression_spec()
    jl.seval("using SymbolicRegression")
    create = jl.seval("""(spec, X, y, loss, penalty) -> begin
        opts = Options(binary_operators=[+, *], expression_spec=spec,
                       loss_function_expression=loss, dimensional_constraint_penalty=penalty,
                       dimensionless_constants_only=true)
        data = Dataset(X, y)
        good = SymbolicRegression.create_expression(Node{Float64}(feature=1), opts, data)
        bad = deepcopy(good)
        # g normally returns its physical input; replace it with a dimensionless
        # constant numerically equal on this data. The outer prediction stays exact.
        SymbolicRegression.get_tree(bad.trees.slot1).constant = true
        SymbolicRegression.get_tree(bad.trees.slot1).val = 1.0
        (loss(good, data, opts), loss(bad, data, opts))
    end""")
    X = np.ones((2, 3))
    penalty = float("inf") if mode == "hard" else 1000.0
    losses = list(create(native_spec, X, np.full(3, 2.0), loss, penalty))
    assert losses[0] == pytest.approx(0.0)
    assert losses[1] == penalty


@pytest.mark.native
@pytest.mark.parametrize("units", [("A", "C", "s"), ("s", "m", "m/s")])
def test_real_physical_template_search_preserves_outer_fit_and_saved_model(tmp_path, units):
    request = physical_request(units)
    before = deepcopy(request.equation_template)
    result = discover(request, DiscoveryContext(tmp_path))
    assert result.status == "ok", result.summary
    assert request.equation_template == before
    assert result.summary["unit_search"]["native_units"]
    assert len(result.summary["unit_search"]["slots"]) == 2
    for index, candidate in enumerate(result.candidates):
        assert candidate.native_check["passed"]
        assert dimensions(candidate.equation, request.variables, request.target)[0] == "pass"
        assert 0.5 <= candidate.equation["parameters"]["a"]["value"] <= 2.0
        prediction = evaluate(candidate.equation, request.X, request.variables)
        path = save_prediction(tmp_path / f"model-{index}.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": candidate.equation}, {
            "variables": request.variables, "target": request.target, "feature_ranges": [[0.2, 2], [0.2, 2]],
        }, {"scope": "physical template native transport, not unique mechanism identification"}))
        np.testing.assert_array_equal(load_prediction(path).predict(pd.DataFrame(request.X, columns=["first", "second"])), prediction)
