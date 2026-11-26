"""Difference roles follow declared scalar units, not coefficient mutability."""
from copy import deepcopy

import numpy as np
import pytest
from ml_platform_symbolic.constraints import dimensions
from ml_platform_symbolic.expressions import evaluate, parse_expression
from ml_platform_symbolic.parameters import expression_coordinate_role, free_parameter_names


def variables(unit, count=2, *, declared=True):
    return [{"id": f"x{i}", "column": f"value_{i}", "unit": unit,
             **({"coordinate_role": "value"} if declared else {})} for i in range(count)]


def coefficient(*, trainable=True, unit="1", **extra):
    return {"value": 2., "unit": unit, "trainable": trainable, "bounds": [None, None],
            "origin": "user_declared", **extra}


@pytest.mark.parametrize("unit", ["K", "m"])
@pytest.mark.parametrize("trainable", [False, True])
@pytest.mark.parametrize("text", ["scale*(x0-x1)", "(x0-x1)*scale", "(x0-x1)/scale"])
def test_known_difference_scaling_is_independent_of_coefficient_side_and_mutability(unit, trainable, text):
    source = variables(unit)
    equation = parse_expression(text, source, parameters={"scale": coefficient(trainable=trainable)}, trainable=False)
    before = deepcopy(equation)
    X = np.array([[300., 290.], [250., 260.]])
    prediction = evaluate(equation, X, source)
    assert expression_coordinate_role(equation, source) == "difference"
    assert dimensions(equation, source, {"unit": unit, "coordinate_role": "difference"})[0] == "pass"
    assert dimensions(equation, source, {"unit": unit, "coordinate_role": "value"})[0] == "fail"
    assert equation == before
    np.testing.assert_array_equal(evaluate(equation, X, source), prediction)


@pytest.mark.parametrize("text", ["2*(x0-x1)", "(x0-x1)*2", "(x0-x1)/2"])
def test_literal_scalars_propagate_the_same_difference(text):
    source = variables("m")
    equation = parse_expression(text, source, trainable=False)
    assert expression_coordinate_role(equation, source) == "difference"


@pytest.mark.parametrize("trainable", [False, True])
def test_tied_scalar_and_reused_scalar_keep_identity(trainable):
    source = variables("m", 4)
    parameters = {"scale": coefficient(trainable=trainable),
                  "alias": coefficient(trainable=False, tied_to="scale")}
    equation = parse_expression("alias*(x0-x1)+(x2-x3)*scale", source,
                                parameters=parameters, trainable=False)
    before = deepcopy(equation)
    expected = ["scale"] if trainable else []
    assert free_parameter_names(equation) == expected
    assert expression_coordinate_role(equation, source) == "difference"
    assert equation == before


@pytest.mark.parametrize("scalar", ["scale+1", "scale/2", "sin(scale)", "scale*scale"])
def test_known_composite_dimensionless_scalar_preserves_a_difference(scalar):
    source = variables("K")
    equation = parse_expression(f"({scalar})*(x0-x1)", source,
                                parameters={"scale": coefficient()}, trainable=False)
    assert expression_coordinate_role(equation, source) == "difference"


@pytest.mark.parametrize("unit,role", [(None, None), ("m", None), ("rad", None),
                                      ("pct", None), ("1", "value"), ("1", "difference")])
def test_unverified_or_nonscalar_quantities_do_not_imply_difference_scaling(unit, role):
    source = variables("m")
    parameter = coefficient(unit=unit, **({"coordinate_role": role} if role else {}))
    equation = parse_expression("scale*(x0-x1)", source, parameters={"scale": parameter}, trainable=False)
    assert expression_coordinate_role(equation, source) is None


@pytest.mark.parametrize("text", ["scale*x0", "x0*scale", "scale/(x0-x1)", "(x0-x1)**2"])
def test_other_formula_meanings_are_not_guessed(text):
    source = variables("m")
    equation = parse_expression(text, source, parameters={"scale": coefficient()}, trainable=False)
    assert expression_coordinate_role(equation, source) is None


def test_no_declared_input_roles_remains_unknown():
    source = variables("m", declared=False)
    equation = parse_expression("scale*(x0-x1)", source, parameters={"scale": coefficient()}, trainable=False)
    assert expression_coordinate_role(equation, source) is None


@pytest.mark.parametrize("unit", ["K", "m"])
@pytest.mark.parametrize("text", ["x0+x1", "scale*x0"])
def test_unresolved_output_role_cannot_satisfy_a_declared_quantity(unit, text):
    source = variables(unit)
    equation = parse_expression(text, source, parameters={"scale": coefficient()}, trainable=False)
    original = deepcopy(equation)
    assert expression_coordinate_role(equation, source) is None
    for role in ("value", "difference"):
        status, reasons = dimensions(equation, source, {"unit": unit, "coordinate_role": role})
        assert status == "unknown" and reasons
    assert equation == original


def test_known_difference_role_survives_unknown_numerical_units():
    source = variables(None)
    equation = parse_expression("x0-x1", source, trainable=False)
    assert expression_coordinate_role(equation, source) == "difference"
    assert dimensions(equation, source, {"unit": None, "coordinate_role": "value"})[0] == "fail"


@pytest.mark.parametrize("unit", ["K", "m"])
def test_required_quantity_role_stays_unknown_through_public_comparison(tmp_path, unit):
    import pandas as pd
    from ml_platform_symbolic import compare_equations, create_study, prepare_problem
    from ml_platform_symbolic.data import read_json
    from ml_platform_symbolic.equation_evaluation import load_study

    x = np.linspace(280., 300., 12)
    frame = pd.DataFrame({"sample_id": [f"r{i}" for i in range(12)], "left": x, "right": x - 10,
                          "response": 2 * x - 10})
    frame.to_csv(tmp_path / "table.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"] * 8 + ["selection"] * 4).to_csv(
        tmp_path / "split.csv", index=False)
    config = {"data": {"local_path": str(tmp_path / "table.csv"), "feature_columns": ["left", "right"],
                       "target_column": "response", "units": dict.fromkeys(("left", "right", "response"), unit),
                       "coordinate_roles": {"left": "value", "right": "value", "response": "difference"}},
              "split": {"file": str(tmp_path / "split.csv")},
              "requirements": {"allowed_operators": ["add"], "require_units": True, "max_nodes": 3},
              "search": {"engines": ["mean"], "max_wall_seconds": 30}, "evaluation": {"mode": "exploratory"}}
    prepared = prepare_problem(config, run_dir=tmp_path / "prepared")
    study = create_study({"prepared_run": prepared["run"], "sources": [
        {"manual": {"id": "sum", "expression": "left+right"}}]}, run_dir=tmp_path / "study")
    _, _, rows, _ = load_study(study)
    check = next(check for check in rows[0]["checks"] if check["name"] == "units")
    assert check["status"] == "unknown" and check["required"]
    assert not rows[0]["requirements_eligible"] and not rows[0]["eligible"]
    assert rows[0]["metrics"]["selection"]["rmse"] == 0
    comparison = read_json(compare_equations(study, run_dir=tmp_path / "comparison", by_method=True) / "comparison.json")
    assert not comparison["display_ids"] and not comparison["candidates"][0]["eligible"]


def test_scalar_unit_proof_does_not_make_an_invalid_numeric_expression_valid():
    source = variables("m")
    equation = parse_expression("(scale/scale)*(x0-x1)", source,
                                parameters={"scale": {**coefficient(), "value": 0.}}, trainable=False)
    before = deepcopy(equation)
    assert expression_coordinate_role(equation, source) == "difference"
    assert np.isnan(evaluate(equation, np.array([[3., 2.]]), source)).all()
    assert equation == before


@pytest.mark.parametrize("unit", ["K", "m"])
def test_shared_unknown_function_keeps_one_scalar_across_distinct_difference_arguments(unit):
    from ml_platform_symbolic.equation_templates import instantiate_template, validate_template

    source = variables(unit, 4)

    def difference(a, b):
        return {"op": "sub", "args": [{"var": f"x{a}"}, {"var": f"x{b}"}]}

    template = {"coordinate_space": "working", "ast": {"op": "add", "args": [
        {"slot": "h", "args": [difference(0, 1)]}, {"slot": "h", "args": [difference(2, 3)]}]},
        "slots": {"h": {"arguments": [{"name": "u", "unit": unit}], "unit": unit,
                        "allowed_operators": ["mul"], "max_nodes": 3}},
        "parameters": {}, "knowledge": {"kind": "hypothesis", "statement": "Shared response to two declared differences"}}
    target = {"unit": unit, "coordinate_role": "difference"}
    template = validate_template(template, source, target, ["add", "sub", "mul"], {})
    body = parse_expression("scale*u", [{"id": "u", "unit": unit}],
                            parameters={"scale": coefficient()}, trainable=False)
    equation, _ = instantiate_template(template, {"h": body}, variables=source, target=target)
    before = deepcopy(equation)
    assert len(free_parameter_names(equation)) == 1
    assert expression_coordinate_role(equation, source) == "difference"
    np.testing.assert_array_equal(evaluate(equation, np.array([[300., 290., 250., 260.]]), source), [0.])
    assert equation == before


