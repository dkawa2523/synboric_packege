"""Prediction quantities reuse bound schemas during independent endpoint checks.

The public cases use the existing constrained SciPy route and an independent
Gaussian line oracle. They are not evidence of a Julia/CICO execution.
"""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import create_study, evaluate_equations
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.equation_evaluation.backends.evidence import _verify_endpoints
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.hypotheses import Prediction
from ml_platform_symbolic.question_results import compile_quantity, conditional_request
from problem_fixtures import interval_request
from scipy.stats import norm


@pytest.mark.parametrize("unit", ["MPa", "degC"])
def test_public_prediction_quantity_endpoint_uses_frozen_unit_and_role(tmp_path, unit):
    temperature = unit == "degC"
    center, slope, sigma = (26.85, 2., .1) if temperature else (1., .2, .01)
    x = np.tile([-1., 1.], 6)
    table = pd.DataFrame({"sample_id": [str(i) for i in range(len(x))], "x": x, "y": center+slope*x})
    table.to_csv(tmp_path / "table.csv", index=False)
    table[["sample_id"]].assign(partition=["train"]*8+["selection"]*4).to_csv(tmp_path / "split.csv", index=False)
    parameters = ({"p": dict(value=300., unit="K", coordinate_role="value", bounds=[280., 330.]),
                   "q": dict(value=2., unit="K", coordinate_role="difference", bounds=[-10., 10.])}
                  if temperature else
                  {"p": dict(value=1e6, unit="Pa", bounds=[.5e6, 1.5e6]),
                   "q": dict(value=.2e6, unit="Pa", bounds=[-1e6, 1e6])})
    for parameter in parameters.values():
        parameter.update(trainable=True, origin="user_declared")
    response_bounds = [20., 35.] if temperature else [.5, 1.5]
    point_range = [20., 35.] if temperature else [.8, 1.2]
    data = dict(local_path=str(tmp_path / "table.csv"), feature_columns=["x"], target_column="y",
                units={"x": "1", "y": unit}, domain={"x": [-1., 1.]})
    if temperature:
        data["coordinate_roles"] = {"y": "value"}
    analysis_1_quantities = {"point": {"unit": unit, "definition": {"prediction_at": {"x": 0.}}}}
    analysis_1_inference = {"interval": conditional_request("point", confidence_level=.95,
            observation_model={"family": "iid_gaussian_known_sigma", "sigma": sigma, "unit": unit},
            scope={"extent": "local_numerical"})}

    study = create_study({"problem": {"data": data, "split": {"file": str(tmp_path / "split.csv")},
            "search": {"engines": [], "response_mode": "search"},
            "requirements": {"allowed_operators": ["add", "mul"], "require_units": True,
                             "required_responses": {"points": [{"x": 0.}], "bounds": response_bounds}},
            "evaluation": {"mode": "exploratory"}}, "sources": [{"manual": {"id": "line", "expression": "p+q*x", "parameters": parameters}}]}, run_dir=tmp_path / "study")
    before = (study / "hypotheses.json").read_bytes()
    run = evaluate_equations(study, interval_request(analysis_1_quantities, analysis_1_inference, [{"id": "interval", "range": point_range}], max_wall_seconds=45, maxiters=1000), run_dir=tmp_path / "profile")
    result = read_json(run / "result.json")
    assert result["outcome"] == "ok", result
    row = result["results"][0]
    curve = row["native"]["quantities"][0]
    assert curve["endpoint_validation"]["all_verified"], curve
    radius = norm.ppf(.975)*sigma/np.sqrt(8)
    np.testing.assert_allclose([curve["accepted_endpoints"][side] for side in ("left", "right")],
                               [center-radius, center+radius], rtol=1e-8, atol=1e-8)
    assert curve["unit"] == unit
    if temperature:
        assert curve["coordinate_role"] == "value"
    assert curve["definition"] == {"prediction_at": {"x": 0.}, "input_units": {"x": "1"}}
    assert row["native"]["source_fidelity"]["passed"]
    assert (study / "hypotheses.json").read_bytes() == before


def test_independent_endpoint_check_preserves_the_prediction_guard():
    variables = [{"id": "x", "column": "x", "unit": "1", "domain": [-1., 1.]}]
    equation = parse_expression("a*x", variables, trainable=False, parameters={
        "a": dict(value=1., trainable=True, origin="user_declared", unit="1", bounds=[-2., 2.])})
    equation["guards"] = [{"expression": {"var": "x"}, "relation": "open", "lower": 0., "upper": None}]
    prediction = Prediction.bind({"id": "guarded", "kind": "explicit", "equation": equation},
                                 {"variables": variables, "target": {"column": "y", "unit": "1"}})
    original = deepcopy(prediction.record)
    definition = compile_quantity(prediction.record, prediction.schema, {
        "id": "point", "unit": "1", "definition": {"prediction_at": {"x": 0.}}})
    curve = {"name": "point", "x": [], "objective": [], "parameters": [],
             "native_endpoints": {"left": None, "right": None}, "retcodes": {}}
    with pytest.raises(ValueError, match="fixed-point prediction quantity is invalid"):
        _verify_endpoints(curve, prediction.record, ["a"], prediction.schema, {}, {}, 0., 1.92,
                          quantity=definition, optimum=[1.])
    assert prediction.record == original
