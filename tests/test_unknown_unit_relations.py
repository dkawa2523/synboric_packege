"""Known unit contradictions survive unknown subtrees without guessing units."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import create_study
from ml_platform_symbolic.config import resolve_config as resolve_public_config
from ml_platform_symbolic.constraints import check_constraints, dimensions, equation_unit
from ml_platform_symbolic.data import prepare
from ml_platform_symbolic.equation_evaluation.api import open_study_evidence
from ml_platform_symbolic.expressions import evaluate, parse_expression
from ml_platform_symbolic.units import resolve_unit_definitions, unit_policy


def variables(second="s"):
    return [{"id": "x0", "column": "length", "unit": "m"},
            {"id": "x1", "column": "other", "unit": second},
            {"id": "x2", "column": "unknown", "unit": None}]


def coefficient(*, unit=None, tied_to=None, trainable=True):
    value = {"value": 2., "unit": unit, "trainable": trainable, "bounds": [None, None]}
    if tied_to is not None:
        value["tied_to"] = tied_to
    return value


@pytest.mark.parametrize("text", [
    "x0+(x1+x2)", "(x0+x1)+x2", "x2+(x0+x1)", "(x0+x2)+x1",
    "(x0+x2)+(x1+x2)", "x1+(x2+x0)", "(x0/x2)+(x1/x2)",
])
@pytest.mark.parametrize("second", ["s", "cm"])
def test_additive_contradictions_are_independent_of_unknown_position(text, second):
    inputs = variables(second)
    equation = parse_expression(text, inputs, trainable=False)
    before, declarations = deepcopy(equation), deepcopy(inputs)
    prediction = evaluate(equation, np.array([[1., 2., 3.], [2., 3., 4.]]), inputs)
    assert dimensions(equation, inputs, {"unit": "m"})[0] == "fail"
    _, reasons = equation_unit(equation, inputs)
    assert reasons
    checks = check_constraints(equation, inputs, {"unit": "m"}, ["add", "div"],
                               {"max_nodes": 40, "require_units": False}, include_response=False)
    required = next(row for row in checks if row["name"] == "units")
    assert required["required"] and required["status"] == "fail"
    assert equation == before and inputs == declarations
    assert prediction.tobytes() == evaluate(equation, np.array([[1., 2., 3.], [2., 3., 4.]]), inputs).tobytes()


@pytest.mark.parametrize("text", ["sin(x0+x2)", "log(x2+x0)", "exp(x0+x2)", "tanh(x2+x0)"])
def test_transcendental_argument_constraints_remain_active(text):
    inputs = variables()
    equation = parse_expression(text, inputs, trainable=False)
    assert dimensions(equation, inputs, {"unit": "1"})[0] == "fail"


@pytest.mark.parametrize("text,target", [
    ("x0+x2", "m"), ("exp(x0/x2)", "1"), ("sqrt(x2)", "m"),
    ("x2/x2+1", "1"), ("x2", "mol/m^3"), ("x0+x2", None),
])
def test_possible_unknown_declarations_stay_unknown_and_unmodified(text, target):
    inputs = variables()
    equation = parse_expression(text, inputs, trainable=False)
    original = deepcopy(equation)
    assert dimensions(equation, inputs, {"unit": target})[0] == "unknown"
    assert not equation_unit(equation, inputs)[1]
    assert inputs[-1]["unit"] is None and equation == original


def test_target_constraints_detect_known_conflict_without_typing_unknown_input():
    inputs = variables()
    equation = parse_expression("x0+x2", inputs, trainable=False)
    assert dimensions(equation, inputs, {"unit": "s"})[0] == "fail"
    assert dimensions(equation, inputs, {"unit": "m"})[0] == "unknown"
    assert dimensions(equation, inputs, {"unit": None})[0] == "unknown"
    assert inputs[-1]["unit"] is None


@pytest.mark.parametrize("alias", [False, True])
def test_shared_unknown_coefficients_cannot_have_two_incompatible_dimensions(alias):
    inputs = variables()
    params = {"a": coefficient(), "b": coefficient(tied_to="a", trainable=False) if alias else coefficient()}
    text = "a*x0+b*x1" if alias else "a*x0+a*x1"
    equation = parse_expression(text, inputs, parameters=params, trainable=False)
    before = deepcopy(equation)
    assert dimensions(equation, inputs, {"unit": "A"})[0] == "fail"
    assert equation == before
    independent = parse_expression("a*x0+b*x1", inputs,
                                   parameters={"a": coefficient(), "b": coefficient()}, trainable=False)
    assert dimensions(independent, inputs, {"unit": "A"})[0] == "unknown"


def test_known_explicit_coordinate_conversion_remains_valid_with_unknown_sibling():
    inputs = variables("cm")
    scale = {"value": .01, "unit": "m/cm", "trainable": False, "bounds": [.01, .01]}
    equation = parse_expression("x0+(conversion*x1+x2)", inputs,
                                parameters={"conversion": scale}, trainable=False)
    before = deepcopy(equation)
    assert dimensions(equation, inputs, {"unit": "m"})[0] == "unknown"
    assert not equation_unit(equation, inputs)[1]
    declared = deepcopy(inputs)
    declared[-1]["unit"] = "m"
    assert dimensions(equation, declared, {"unit": "m"})[0] == "pass"
    assert equation == before


def test_unknown_fixed_rational_powers_keep_constraints_but_learned_powers_remain_unknown():
    inputs = variables()
    params = {"p": coefficient(unit="1")}
    contradiction = parse_expression("(x0+(x1+x2))**p", inputs, parameters=params, trainable=False)
    possible = parse_expression("(x0+x2)**p", inputs, parameters=params, trainable=False)
    assert dimensions(contradiction, inputs, {"unit": "m"})[0] == "fail"
    assert dimensions(possible, inputs, {"unit": "m"})[0] == "unknown"
    assert dimensions(parse_expression("sqrt((x0+x2)/(x1+x2))", inputs, trainable=False),
                      inputs, {"unit": "1"})[0] == "fail"


def test_unit_elimination_distinguishes_exact_scales_with_the_same_float():
    definitions = resolve_unit_definitions([
        {"id": "test:length_alias", "symbols": ["same_m"], "reference": "m", "source": "Exact metre alias"},
        {"id": "test:near_length", "symbols": ["near_m"], "reference": "m",
         "multiplier": "1.000000000000000001", "source": "Test definition at a distinct exact scale"},
    ])
    inputs = [{"id": "x0", "column": "known", "unit": "m"},
              {"id": "x1", "column": "power", "unit": "near_m^8"},
              {"id": "x2", "column": "unknown", "unit": None}]
    equation = parse_expression("(x2+x0)**8+x1", inputs, trainable=False)
    with unit_policy({}, definitions=definitions):
        assert definitions["near_m"]["scale"] == 1.0
        assert dimensions(equation, inputs, {"unit": "near_m^8"})[0] == "fail"
        inputs[1]["unit"] = "same_m^8"
        assert dimensions(equation, inputs, {"unit": "m^8"})[0] == "unknown"
        inputs[2]["unit"] = "same_m"
        assert dimensions(equation, inputs, {"unit": "m^8"})[0] == "pass"
        inputs[2]["unit"] = "near_m"
        assert dimensions(equation, inputs, {"unit": "m^8"})[0] == "fail"


@pytest.mark.parametrize(("label", "text"), [
    ("deg", "x0+x0"), ("arcmin", "x0"), ("degF", "x0"), ("delta_degF", "x0"),
])
def test_known_unit_coordinates_keep_exact_scale_and_origin(label, text):
    inputs = [{"id": "x0", "column": "coordinate", "unit": label}]
    equation = parse_expression(text, inputs, trainable=False)
    assert dimensions(equation, inputs, {"unit": label})[0] == "pass"


def test_other_physical_normalizations_do_not_infer_missing_coefficients():
    inputs = [{"id": "x0", "column": "field", "unit": "V/m"}]
    parameters = {"ref": coefficient(unit="V/m", trainable=False), "gain": coefficient()}
    equation = parse_expression("gain*tanh(x0/ref)", inputs, parameters=parameters, trainable=False)
    assert dimensions(equation, inputs, {"unit": "A"})[0] == "unknown"
    assert equation["parameters"]["gain"]["unit"] is None
    amount_inputs = [{"id": "x0", "column": "mass", "unit": "kg"},
                     {"id": "x1", "column": "area", "unit": "m^2"}]
    parameters = {"reference": coefficient(unit="mol/m^2", trainable=False), "attenuation": coefficient()}
    equation = parse_expression("reference*(1-exp(-attenuation*x0/x1))", amount_inputs,
                                parameters=parameters, trainable=False)
    assert dimensions(equation, amount_inputs, {"unit": "mol/m^2"})[0] == "unknown"
    assert equation["parameters"]["attenuation"]["unit"] is None


def test_all_known_units_and_unused_unknown_inputs_keep_the_fast_path(monkeypatch):
    def no_extra_solver(*args, **kwargs):
        raise AssertionError("Known-unit expression should not build unknown-unit relations")
    monkeypatch.setattr("ml_platform_symbolic.constraints._unknown_unit_errors", no_extra_solver)
    inputs = variables()
    equation = parse_expression("x0*x0", inputs, trainable=False)
    assert dimensions(equation, inputs, {"unit": "m^2"})[0] == "pass"




def test_new_optional_unit_study_rejects_every_inconsistent_parenthesization(tmp_path):
    frame = pd.DataFrame({"sample_id": [f"r{i}" for i in range(9)], "length": np.arange(9.) + 1,
                          "other": np.arange(9.) + 2, "unknown": np.arange(9.) + 3})
    frame["response"] = frame.length + frame.other + frame.unknown
    table, split = tmp_path / "table.csv", tmp_path / "split.csv"
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train"]*3+["selection"]*3+["final"]*3).to_csv(split, index=False)
    config = resolve_public_config({'data': {'local_path': str(table), 'feature_columns': ['length', 'other', 'unknown'], 'target_column': 'response', 'units': {'length': 'm', 'other': 's', 'unknown': None, 'response': 'm'}}, 'split': {'file': str(split)}, 'search': {'engines': ['linear']}, 'requirements': {'max_nodes': 30, 'require_units': False}})
    refs = prepare(config, tmp_path / "prepare")
    sources = [{"manual": {"id": f"shape{i}", "expression": text}} for i, text in enumerate((
        "length+(other+unknown)", "(length+other)+unknown", "unknown+(length+other)"))]
    study = create_study({"prepared_run": refs["run"], "sources": sources}, run_dir=tmp_path / "study")
    with open_study_evidence(study) as (_, _, rows, arrays):
        assert [row["requirements_eligible"] for row in rows] == [False, False, False]
        assert all(row["metrics"]["selection"]["rmse"] == 0 for row in rows)
        assert all(np.isfinite(arrays[f"c{i}_selection_prediction"]).all() for i in range(3))
