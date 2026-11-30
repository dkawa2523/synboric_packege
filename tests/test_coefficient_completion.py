"""Quantity semantics and evidence survive completion, interpretation and storage."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.constraints import dimensions
from ml_platform_symbolic.coordinates import source_complexity, source_equation
from ml_platform_symbolic.data import validate_model_coordinates
from ml_platform_symbolic.engines.base import DiscoveryRequest, checked_candidate
from ml_platform_symbolic.engines.parfam import _export
from ml_platform_symbolic.expressions import evaluate, parse_expression
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction
from ml_platform_symbolic.parameters import (
    complete_coefficient_units,
    normalization_groups,
    parameter_table,
    validate_coefficient_values,
)


@pytest.mark.parametrize("unit", ["m", "K", "Pa", "V", "delta_K", "delta_degC"])
def test_coherent_differences_complete_dimensions_without_inventing_roles(tmp_path, unit):
    variables = [{"id": "x0", "column": "difference", "unit": unit, "coordinate_role": "difference"}]
    target = {"column": "response", "unit": unit, "coordinate_role": "difference"}
    equation = parse_expression("a*x0", variables, parameters={
        "a": {"value": 2.5, "unit": None, "trainable": True},
    }, trainable=False)
    original = deepcopy(equation)
    typed, evidence = complete_coefficient_units(equation, variables, target)
    assert evidence["status"] == "unique"
    assert evidence["units"] == evidence["applied_units"] == {"a": "1"}
    assert equation == original and typed["ast"] == original["ast"]
    assert "coordinate_role" not in typed["parameters"]["a"]
    assert dimensions(typed, variables, target)[0] == "pass"
    X = np.array([[-1.0], [0.0], [2.0]])
    request = DiscoveryRequest(X, 2.5 * X[:, 0], np.arange(3), variables, target,
                               ["mul"], {"max_nodes": 9}, 17, {})
    candidate = checked_candidate("quantity", 0, equation, request, lambda p: 2.5 * p[:, 0])
    assert candidate.equation == typed
    assert candidate.native_check["coefficient_unit_inference"] == evidence
    model = load_prediction(save_prediction(tmp_path / "difference.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": typed}, {
        "variables": variables, "target": target, "feature_ranges": [[-1, 2]],
    }, {"coefficient_unit_inference": evidence})))
    np.testing.assert_array_equal(model.predict(pd.DataFrame({"difference": X[:, 0]})), 2.5 * X[:, 0])
    assert model.equation == typed


def test_completion_does_not_accept_conflicting_quantity_roles():
    variables = [{"id": "x0", "column": "x", "unit": "m", "coordinate_role": "difference"}]
    target = {"unit": "m", "coordinate_role": "value"}
    equation = parse_expression("a*x0", variables, parameters={
        "a": {"value": 2.5, "unit": None, "trainable": True},
    }, trainable=False)
    typed, evidence = complete_coefficient_units(equation, variables, target)
    assert evidence["status"] == "unsupported" and typed == equation
    known = deepcopy(typed)
    known["parameters"]["a"]["unit"] = "1"
    assert dimensions(known, variables, target)[0] == "fail"


def test_source_composition_and_writer_share_equivalent_working_coordinate_rule(tmp_path):
    variables = [{"id": "x0", "column": "distance", "unit": "m"}]
    target = {"column": "force", "unit": "kg*m/s^2"}
    equation = parse_expression("k*x0", variables, parameters={
        "k": {"value": 2.0, "unit": "N/m", "trainable": True},
    }, trainable=False)
    schema = {"variables": variables, "target": target, "feature_ranges": [[0, 3]], "unit_coordinates": {
        "columns": {
            "distance": {"origin": "unit", "source_unit": "cm", "problem_unit": "m", "scale": .01, "offset": 0.},
            "force": {"origin": "unit", "source_unit": "kN", "problem_unit": "N", "scale": 1000., "offset": 0.},
        },
    }}
    original = deepcopy(schema)
    validate_model_coordinates(schema)
    source, public_variables = source_equation(equation, schema)
    points = np.array([[50.0], [200.0]])
    np.testing.assert_array_equal(evaluate(source, points, public_variables), [.001, .004])
    assert source_complexity(equation, schema) == 7
    model = load_prediction(save_prediction(tmp_path / "equivalent.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {})))
    np.testing.assert_array_equal(model.predict(pd.DataFrame({"distance": points[:, 0]})), [.001, .004])
    assert schema == original
    incompatible = deepcopy(schema)
    incompatible["unit_coordinates"]["columns"]["force"]["problem_unit"] = "kN"
    for operation in (validate_model_coordinates, lambda s: source_equation(equation, s)):
        with pytest.raises(ValueError, match="problem unit conflicts"):
            operation(incompatible)


def test_parameter_table_retains_native_denominator_normalization_and_storage(tmp_path):
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    native = SimpleNamespace(
        stabilize=False, normalize_denom=True, width=0, n_coefficients_last_layer=4,
        n_coefficients_last_layer_denominator=2,
        degree_output_denominator=1, monomial_list_output_numerator=[(0,), (1,)],
        monomial_list_output_denominator=[(0,), (1,)],
    )
    equation = _export(native, [1., 2., 3., 4.], variables, [])
    table = parameter_table(equation)
    normalized = [row for row in table if "native_value" in row]
    assert len(normalized) == 2
    assert [row["native_value"] for row in normalized] == [3., 4.]
    assert all(row["normalization_norm"] == 5. for row in normalized)
    assert all(row["normalization_target"] == 1. for row in normalized)
    assert len({row["normalization_group"] for row in normalized}) == 1
    for row in normalized:
        assert row["value"] == row["native_value"] / row["normalization_norm"]
    model = load_prediction(save_prediction(tmp_path / "normalized.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, {
        "variables": variables, "target": {"column": "y", "unit": "1"}, "feature_ranges": [[0, 1]],
    }, {"parameters": table})))
    assert parameter_table(model.equation) == model.metadata["parameters"] == table


def test_reduced_native_zero_keeps_the_same_normalized_family_after_reload(tmp_path):
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    native = SimpleNamespace(
        stabilize=False, normalize_denom=True, width=0, n_coefficients_last_layer=4,
        n_coefficients_last_layer_denominator=2,
        degree_output_denominator=1, monomial_list_output_numerator=[(0,), (1,)],
        monomial_list_output_denominator=[(0,), (1,)],
    )
    equation = _export(native, [1., 2., 0., 4.], variables, [], reduced=True)
    assert equation["parameters"]["c2"]["origin"] == "native_reduction_inactive_zero"
    assert equation["parameters"]["c3"]["origin"] == "native_normalized_denominator_coordinate"
    assert normalization_groups(equation) == {
        "denominator_2": {"names": ["c2", "c3"], "norm": 1., "native_norm": 4.}}
    assert validate_coefficient_values(equation)["denominator_2"]["relative_norm"] == 1.
    table = parameter_table(equation)
    saved = save_prediction(tmp_path / "reduced.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, {
        "variables": variables, "target": {"column": "y", "unit": "1"}, "feature_ranges": [[1, 2]],
    }, {"parameters": table}))
    restored = load_prediction(saved)
    assert restored.equation == equation
    assert parameter_table(restored.equation) == table
    x = np.array([1., 1.5, 2.])
    np.testing.assert_array_equal(restored.predict(pd.DataFrame({"x": x})), (1+2*x)/x)


def test_interpretation_saves_original_relation_unit_consequence(synthetic_problem, tmp_path):
    from ml_platform_symbolic import create_study, evaluate_equations
    from ml_platform_symbolic.data import read_json
    from ml_platform_symbolic.equation_evaluation import load_study

    config = deepcopy(synthetic_problem)
    config["data"]["units"] = {"x": "1", "y": "m"}
    parameters = {name: {"value": 1., "unit": None, "trainable": True} for name in ("a", "b", "c")}
    study = create_study({"problem": config, "sources": [{"manual": {
        "id": "product", "expression": "a+b*c*x", "parameters": parameters,
    }}]}, run_dir=tmp_path / "study")
    _, records, rows, _ = load_study(study)
    analysis = evaluate_equations(study, {'kind': 'interpretation'}, run_dir=tmp_path / "interpretation")
    item = read_json(analysis / "result.json")["results"][0]
    assert item["coefficient_unit_inference"] == rows[0]["coefficient_unit_inference"]
    assert [term["unit_evidence"]["unit"] for term in item["terms"]] == ["m", "m"]
    assert all(term["unit_evidence"]["status"] == "unique" for term in item["terms"])
    assert records[0]["equation"]["parameters"]["b"]["unit"] is None
    assert records[0]["equation"]["parameters"]["c"]["unit"] is None


def test_inconsistent_manual_relation_is_retained_as_ineligible(synthetic_problem, tmp_path):
    from ml_platform_symbolic import create_study
    from ml_platform_symbolic.equation_evaluation import load_study

    config = deepcopy(synthetic_problem)
    frame = pd.read_csv(config["data"]["local_path"])
    frame["seconds"] = 2 * frame["x"]
    frame.to_csv(config["data"]["local_path"], index=False)
    config["data"].update(feature_columns=["x", "seconds"], units={"x": "m", "seconds": "s", "y": "m"})
    config['requirements']['require_units'] = True
    study = create_study({"problem": config, "sources": [{"manual": {
        "id": "contradiction", "expression": "a*x+x+seconds",
        "parameters": {"a": {"value": 1., "unit": None, "trainable": True}},
    }}]}, run_dir=tmp_path / "study")
    _, records, rows, arrays = load_study(study)
    assert records[0]["coefficient_unit_inference"]["status"] == "inconsistent"
    assert records[0]["equation"]["parameters"]["a"]["unit"] is None
    assert not rows[0]["requirements_eligible"] and not rows[0]["eligible"]
    assert np.isfinite(arrays["c0_selection_prediction"]).all()
