"""Exact post-export dimensions, independent of native search and numerical fit."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.constraints import check_constraints, dimensions
from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryRequest, checked_candidate
from ml_platform_symbolic.engines.e2e import export_candidate
from ml_platform_symbolic.engines.parfam import _export
from ml_platform_symbolic.engines.torchsisso import _equation
from ml_platform_symbolic.expressions import evaluate, parse_expression
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction
from ml_platform_symbolic.parameters import infer_coefficient_units, infer_quantity_unit
from ml_platform_symbolic.units import UNIT_RESOLVER, unit_spec

VARIABLES = [{"id": "x0", "column": "voltage", "unit": "V", "domain": [0, 3]}]
TARGET = {"column": "current", "unit": "A"}


@pytest.mark.parametrize("engine", ["parfam", "e2e", "torchsisso"])
def test_physical_native_exports_share_exact_dimensions_and_portable_reload(tmp_path, engine):
    X = np.array([[0.2], [0.8], [1.3], [2.0]])
    if engine == "parfam":
        native = SimpleNamespace(
            stabilize=False, normalize_denom=True, width=0, n_coefficients_last_layer=2,
            degree_output_denominator=0, monomial_list_output_numerator=[(0,), (1,)],
        )
        equation = _export(native, [3.0, 2.0], VARIABLES, [])
        expected = {"c0": "A", "c1": "A/V"}
    elif engine == "e2e":
        equation = export_candidate("add,mul,2.0,x_0,3.0", VARIABLES, [0.0], [1.0])
        # Native normalization already assigns V to its fixed mean and scale.
        expected = {"c2": "A", "c4": "A"}
    else:
        equation = _equation(["x0"], [2.0], 3.0, VARIABLES)
        expected = {"intercept": "A", "c0": "A/V"}
    before = deepcopy(equation)
    assert dimensions(equation, VARIABLES, TARGET)[0] == "unknown"
    request = DiscoveryRequest(
        X, 3.0 + 2.0 * X[:, 0], np.arange(len(X)), VARIABLES, TARGET,
        ["add", "sub", "mul", "div"], {"max_nodes": 100, "require_units": True}, 17, {},
    )
    candidate = checked_candidate(0, equation, request, lambda points: 3.0 + 2.0 * points[:, 0])
    assert equation == before  # The supplied native export is not rewritten in place.
    evidence = candidate.coefficient_unit_inference
    assert evidence["status"] == "unique"
    for name, label in expected.items():
        assert unit_spec(candidate.equation["parameters"][name]["unit"]) == unit_spec(label)
    assert candidate.equation["ast"] == before["ast"]
    for name, parameter in before["parameters"].items():
        assert candidate.equation["parameters"][name]["value"] == parameter["value"]
        assert candidate.equation["parameters"][name]["trainable"] == parameter["trainable"]
    np.testing.assert_array_equal(evaluate(candidate.equation, X, VARIABLES), evaluate(before, X, VARIABLES))
    assert all(item["status"] == "pass" for item in check_constraints(
        candidate.equation, VARIABLES, TARGET, request.operators, request.limits,
    ) if item["required"])
    schema = {"variables": VARIABLES, "target": TARGET, "feature_ranges": [[0, 3]]}
    path = save_prediction(tmp_path / "model.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": candidate.equation}, schema, {"engine": engine}))
    saved = load_prediction(path)
    np.testing.assert_array_equal(saved.predict(pd.DataFrame({"voltage": X[:, 0]})), evaluate(before, X, VARIABLES))
    assert saved.equation == candidate.equation


@pytest.mark.parametrize("text,status", [
    ("a*b*x0", "underdetermined"),
    ("x0+exp(a*x0)", "inconsistent"),
])
def test_ambiguous_or_contradictory_system_never_changes_metadata(text, status):
    equation = parse_expression(text, VARIABLES, parameters={
        name: {"value": 1.0, "unit": None, "trainable": True} for name in ("a", "b") if name in text
    }, trainable=False)
    before = deepcopy(equation)
    assert infer_coefficient_units(equation, VARIABLES, TARGET)["status"] == status
    assert equation == before


@pytest.mark.parametrize("text,powers,unit", [
    ("a+b*c*x0", {"b": "1", "c": "1"}, "A/V"),
    ("a+b/c*x0", {"b": "1", "c": "-1"}, "A/V"),
    ("a+sqrt(b*c*x0)", {"b": "1", "c": "1"}, "A^2/V"),
])
def test_rank_deficient_dimensions_retain_unique_offset_and_product_or_ratio(text, powers, unit):
    equation = parse_expression(text, VARIABLES, parameters={
        name: {"value": 1.0, "unit": None, "trainable": True} for name in ("a", "b", "c")
    }, trainable=False)
    original = deepcopy(equation)
    result = infer_coefficient_units(equation, VARIABLES, TARGET)
    assert result["status"] == "underdetermined"
    assert unit_spec(result["units"]["a"]) == unit_spec("A")
    assert set(result["units"]) == {"a"}
    assert result["unknown_parameters"] == ["b", "c"]
    assert len(result["unit_relations"]) == 1
    assert result["unit_relations"][0]["powers"] == powers
    assert unit_spec(result["unit_relations"][0]["unit"]) == unit_spec(unit)
    assert equation == original


def test_zero_width_dimension_basis_does_not_assign_dimensionless_units_to_ambiguous_factors():
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    equation = parse_expression("a+b*c*x0", variables, parameters={
        name: {"value": 1.0, "unit": None, "trainable": True} for name in ("a", "b", "c")
    }, trainable=False)
    result = infer_coefficient_units(equation, variables, {"unit": "1"})
    assert result["status"] == "underdetermined"
    assert result["units"] == {"a": "1"}
    assert result["unknown_parameters"] == ["b", "c"]
    assert result["unit_relations"] == [{"powers": {"b": "1", "c": "1"}, "unit": "1"}]


def test_partial_native_export_metadata_is_visible_and_roundtrips_without_unit_assurance(tmp_path):
    from ml_platform_symbolic.parameters import parameter_table

    # The ordinary E2E export contains a fitted offset and two ambiguous
    # decimal factors. Frozen normalization coefficients keep their V units.
    equation = export_candidate("add,3.0,mul,2.0,mul,0.5,x_0", VARIABLES, [0.0], [1.0])
    original = deepcopy(equation)
    X = np.array([[0.2], [0.8], [1.3], [2.0]])
    request = DiscoveryRequest(X, 3.0 + X[:, 0], np.arange(len(X)), VARIABLES, TARGET,
                               ["add", "sub", "mul", "div"],
                               {"max_nodes": 30, "require_units": True}, 17, {})
    candidate = checked_candidate(0, equation, request, lambda points: 3.0 + points[:, 0])
    evidence = candidate.coefficient_unit_inference
    assert evidence["status"] == "underdetermined"
    assert evidence["units"] == {"c1": "A"}
    assert evidence["unknown_parameters"] == ["c3", "c5"]
    assert candidate.equation["parameters"]["c1"]["unit"] == "A"
    assert candidate.equation["parameters"]["c3"]["unit"] is None
    assert candidate.equation["parameters"]["c5"]["unit"] is None
    assert dimensions(candidate.equation, VARIABLES, TARGET)[0] == "unknown"
    unit_check = next(item for item in check_constraints(
        candidate.equation, VARIABLES, TARGET, request.operators, request.limits,
    ) if item["name"] == "units")
    assert unit_check["required"] and unit_check["status"] == "unknown"
    table = {item["name"]: item for item in parameter_table(candidate.equation)}
    assert table["c1"]["unit"] == "A" and table["c3"]["unit"] is None
    assert candidate.equation["ast"] == original["ast"] and equation == original
    for name, parameter in original["parameters"].items():
        for field in ("value", "trainable", "bounds", "origin"):
            assert candidate.equation["parameters"][name][field] == parameter[field]
    schema = {"variables": VARIABLES, "target": TARGET, "feature_ranges": [[0, 3]]}
    record = {"id": "scalar_fixture", "kind": "explicit", "equation": candidate.equation,
              "native_check": candidate.native_check, "coefficient_unit_inference": candidate.coefficient_unit_inference}
    saved = load_prediction(save_prediction(tmp_path / "partial.json", Prediction.bind(record, schema)))
    assert saved.equation == candidate.equation
    assert saved.record["coefficient_unit_inference"] == evidence
    np.testing.assert_array_equal(saved.predict(pd.DataFrame({"voltage": X[:, 0]})), request.y)


def test_tied_identity_and_unused_unknown_input_preserve_exact_shared_dimension():
    variables = [*VARIABLES, {"id": "x1", "column": "unmeasured", "unit": None}]
    equation = parse_expression("a*x0+alias*x0", variables, parameters={
        "a": {"value": 2.0, "unit": None, "trainable": True},
        "alias": {"value": 2.0, "unit": None, "trainable": False, "tied_to": "a"},
    }, trainable=False)
    before = deepcopy(equation)
    result = infer_coefficient_units(equation, variables, TARGET)
    assert result["status"] == "unique"
    assert unit_spec(result["units"]["a"]) == unit_spec("A/V")
    assert result["units"]["a"] == result["units"]["alias"]
    assert equation == before


def test_inconsistent_dimensions_are_rejected_even_when_unit_assurance_is_optional():
    equation = parse_expression("x0+exp(a*x0)", VARIABLES, parameters={
        "a": {"value": 0.1, "unit": None, "trainable": True},
    }, trainable=False)
    X = np.array([[0.2], [0.8], [1.3], [2.0]])
    request = DiscoveryRequest(X, evaluate(equation, X, VARIABLES), np.arange(len(X)), VARIABLES, TARGET,
                               ["add", "exp", "mul"], {"max_nodes": 20, "require_units": False}, 17, {})
    with pytest.raises(ValueError, match="inconsistent structural coefficient dimensions"):
        checked_candidate(0, equation, request, lambda points: evaluate(equation, points, VARIABLES))


def test_physical_shared_template_metadata_and_refitted_values_roundtrip(tmp_path):
    from ml_platform_symbolic.equation_templates import instantiate_template, template_checks, validate_template_binding
    from ml_platform_symbolic.parameters import with_parameters

    template = {
        "coordinate_space": "working", "parameters": {}, "components": {},
        "knowledge": {"kind": "hypothesis", "statement": "Two calls share the same physical coefficient family"},
        "ast": {"op": "add", "args": [
            {"slot": "h", "args": [{"var": "x0"}]},
            {"slot": "h", "args": [{"var": "x0"}]},
        ]},
        "slots": {"h": {"arguments": [{"name": "u", "unit": "V"}], "unit": "A",
                         "allowed_operators": ["add", "mul"], "max_nodes": 9}},
    }
    slot = parse_expression("a*u+b", [{"id": "u", "column": "u", "unit": "V"}], parameters={
        "a": {"value": 2.0, "unit": None, "trainable": True},
        "b": {"value": 3.0, "unit": None, "trainable": True},
    }, trainable=False)
    equation, _ = instantiate_template(template, {"h": slot}, variables=VARIABLES, target=TARGET)
    equation = with_parameters(equation, ["__slot_h_a"], [1.43])
    original = deepcopy(equation)
    X = np.array([[0.2], [0.8], [1.3], [2.0]])
    request = DiscoveryRequest(X, evaluate(equation, X, VARIABLES), np.arange(len(X)), VARIABLES, TARGET,
                               ["add", "mul"], {"max_nodes": 25, "require_units": True}, 17, {})
    candidate = checked_candidate(0, equation, request, lambda points: evaluate(equation, points, VARIABLES))
    assert equation == original
    assert candidate.equation["ast"] == original["ast"]
    assert candidate.equation["template"]["specification"] == template
    assert len(candidate.equation["parameters"]) == 2
    assert candidate.equation["parameters"]["__slot_h_a"]["value"] == 1.43
    validate_template_binding(candidate.equation, VARIABLES)
    assert all(item["status"] == "pass" for item in template_checks(candidate.equation, VARIABLES, TARGET, template)
               if item["required"])
    assert unit_spec(candidate.equation["template"]["slots"]["h"]["parameters"]["a"]["unit"]) == unit_spec("A/V")
    path = save_prediction(tmp_path / "template.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": candidate.equation}, {
        "variables": VARIABLES, "target": TARGET, "feature_ranges": [[0, 3]],
    }, {}))
    np.testing.assert_array_equal(load_prediction(path).predict(pd.DataFrame({"voltage": X[:, 0]})), request.y)


def test_common_completion_does_not_rewrite_authoritative_outer_unit_declaration():
    from ml_platform_symbolic.equation_templates import instantiate_template, validate_template_binding

    template = {
        "coordinate_space": "working", "components": {},
        "knowledge": {"kind": "hypothesis", "statement": "The outer quantity meaning was left undeclared"},
        "ast": {"op": "mul", "args": [{"param": "scale"}, {"slot": "h", "args": [{"var": "x0"}]}]},
        "parameters": {"scale": {"value": 2.0, "unit": None, "trainable": True}},
        "slots": {"h": {"arguments": [{"name": "u", "unit": "V"}], "unit": "V",
                         "allowed_operators": [], "max_nodes": 1}},
    }
    slot = {"schema_version": 3, "ast": {"var": "u"}, "parameters": {}}
    equation, _ = instantiate_template(template, {"h": slot}, variables=VARIABLES, target=TARGET)
    X = np.array([[0.2], [0.8], [1.3], [2.0]])
    request = DiscoveryRequest(X, 2 * X[:, 0], np.arange(len(X)), VARIABLES, TARGET,
                               ["mul"], {"max_nodes": 9}, 17, {})
    candidate = checked_candidate(0, equation, request, lambda points: 2 * points[:, 0])
    assert candidate.equation == equation
    validate_template_binding(candidate.equation, VARIABLES)
    evidence = candidate.coefficient_unit_inference
    assert evidence["status"] == "unique" and evidence["applied_units"] == {}
    assert evidence["unmodified_authoritative_declarations"] == ["scale"]
    assert dimensions(candidate.equation, VARIABLES, TARGET)[0] == "unknown"


def test_partial_dimensions_in_shared_template_keep_fitted_values_and_slot_identity(tmp_path):
    from ml_platform_symbolic.equation_templates import instantiate_template, validate_template_binding
    from ml_platform_symbolic.parameters import with_parameters

    template = {
        "coordinate_space": "working", "parameters": {}, "components": {},
        "knowledge": {"kind": "hypothesis", "statement": "Two calls share every unknown slot coefficient"},
        "ast": {"op": "add", "args": [
            {"slot": "h", "args": [{"var": "x0"}]},
            {"slot": "h", "args": [{"var": "x0"}]},
        ]},
        "slots": {"h": {"arguments": [{"name": "u", "unit": "V"}], "unit": "A",
                         "allowed_operators": ["add", "mul"], "max_nodes": 12}},
    }
    slot = parse_expression("a+b*c*u", [{"id": "u", "column": "u", "unit": "V"}], parameters={
        name: {"value": 2.0, "unit": None, "trainable": True} for name in ("a", "b", "c")
    }, trainable=False)
    equation, _ = instantiate_template(template, {"h": slot}, variables=VARIABLES, target=TARGET)
    equation = with_parameters(equation, ["__slot_h_b"], [1.43])
    original = deepcopy(equation)
    X = np.array([[0.2], [0.8], [1.3], [2.0]])
    prediction = evaluate(original, X, VARIABLES)
    request = DiscoveryRequest(X, prediction, np.arange(len(X)), VARIABLES, TARGET,
                               ["add", "mul"], {"max_nodes": 30, "require_units": True}, 17, {})
    candidate = checked_candidate(0, equation, request, lambda points: 4.0 + 5.72 * points[:, 0])
    assert equation == original and candidate.equation["ast"] == original["ast"]
    assert candidate.equation["template"]["specification"] == template
    assert len(candidate.equation["parameters"]) == 3
    flat = candidate.equation["parameters"]
    local = candidate.equation["template"]["slots"]["h"]["parameters"]
    assert flat["__slot_h_a"]["unit"] == local["a"]["unit"] == "A"
    assert flat["__slot_h_b"]["unit"] is local["b"]["unit"] is None
    assert flat["__slot_h_c"]["unit"] is local["c"]["unit"] is None
    assert flat["__slot_h_b"]["value"] == 1.43
    validate_template_binding(candidate.equation, VARIABLES)
    assert dimensions(candidate.equation, VARIABLES, TARGET)[0] == "unknown"
    record = {"id": "scalar_fixture", "kind": "explicit", "equation": candidate.equation,
              "native_check": candidate.native_check, "coefficient_unit_inference": candidate.coefficient_unit_inference}
    schema = {"variables": VARIABLES, "target": TARGET, "feature_ranges": [[0, 3]]}
    saved = load_prediction(save_prediction(tmp_path / "partial-template.json", Prediction.bind(record, schema)))
    np.testing.assert_array_equal(saved.predict(pd.DataFrame({"voltage": X[:, 0]})), prediction)
    assert saved.equation == candidate.equation


def test_named_dimension_basis_is_not_limited_to_native_si7():
    variables = [{"id": "x0", "column": "data", "unit": "bit"}]
    equation = parse_expression("a*x0+b", variables, parameters={
        name: {"value": 2.0, "unit": None, "trainable": True} for name in ("a", "b")
    }, trainable=False)
    result = infer_coefficient_units(equation, variables, {"unit": "bit/s"})
    assert result["status"] == "unique"
    assert unit_spec(result["units"]["a"]) == unit_spec("1/s")
    assert unit_spec(result["units"]["b"]) == unit_spec("bit/s")


@pytest.mark.parametrize("unit,role", [("rad", None), ("Hz", None), ("degC", "value"), ("m", "value")])
def test_inference_does_not_invent_quantity_kind_or_affine_role(unit, role):
    variables = [{"id": "x0", "column": "x", "unit": unit, "coordinate_role": role}]
    equation = parse_expression("a*x0", variables, parameters={
        "a": {"value": 2.0, "unit": None, "trainable": True},
    }, trainable=False)
    original = deepcopy(equation)
    assert infer_coefficient_units(equation, variables, {"unit": unit})["status"] == "unsupported"
    assert equation == original


def test_unused_quantity_roles_cannot_change_coefficient_dimensions():
    variables = [{"id": "x0", "column": "x", "unit": "s"}]
    equation = parse_expression("a*x0", variables, parameters={
        "a": {"value": 2.0, "unit": None, "trainable": True},
    }, trainable=False)
    expected = infer_coefficient_units(equation, variables, {"unit": "m"})
    for unused in ({"id": "unused", "column": "temperature", "unit": "K", "coordinate_role": "value"},
                   {"id": "unused", "column": "difference", "unit": "m", "coordinate_role": "difference"}):
        assert infer_coefficient_units(equation, [*variables, unused], {"unit": "m"}) == expected


@pytest.mark.parametrize("expression,input_unit,output_unit,expected", [
    ("a*rootn(x0,3)", "m^3", "m", "1"),
    ("asinh(a*x0)", "V", "1", "1/V"),
    ("tan(a*x0)", "s", "1", "1/s"),
    ("a*x0**(1/2)", "m^2", "m", "1"),
])
def test_operator_dimension_rules_match_structural_check(expression, input_unit, output_unit, expected):
    variables = [{"id": "x0", "column": "x", "unit": input_unit}]
    equation = parse_expression("a*x0" if "rootn" in expression else expression, variables, parameters={
        "a": {"value": 0.25, "unit": None, "trainable": True},
    }, trainable=False)
    if "rootn" in expression:
        equation["ast"]["args"][1] = {"op": "rootn", "args": [{"var": "x0"}, {"const": 3}]}
    original = deepcopy(equation)
    evidence = infer_coefficient_units(equation, variables, {"unit": output_unit})
    assert evidence["status"] == "unique"
    assert unit_spec(evidence["units"]["a"]) == unit_spec(expected)
    completed = deepcopy(equation)
    completed["parameters"]["a"]["unit"] = evidence["units"]["a"]
    assert dimensions(completed, variables, {"unit": output_unit})[0] == "pass"
    assert equation == original
    X = np.array([[0.2], [0.8]])
    assert evaluate(completed, X, variables).tobytes() == evaluate(original, X, variables).tobytes()


def test_composite_quantity_uses_only_original_dimension_constraints():
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    parameters = {name: {"value": 1.0, "unit": None, "trainable": True} for name in ("a", "b", "c")}
    equation = parse_expression("a+b*c*x0", variables, parameters=parameters, trainable=False)
    before = deepcopy(equation)
    def query(expression):
        ast = parse_expression(expression, variables, parameters=parameters, trainable=False)["ast"]
        return infer_quantity_unit(equation, variables, {"unit": "m"}, ast)
    assert query("b*c")["unit"] == "m"
    assert query("a+b*c")["unit"] == "m"
    assert query("b")["status"] == "underdetermined"
    assert query("b+c")["status"] == "underdetermined"  # Query must not invent b==c.
    assert query("b*c+1")["status"] == "inconsistent"
    assert equation == before


def test_all_portable_operators_have_one_shared_dimension_rule():
    from ml_platform_symbolic.operators import ARITY, DIMENSION_RULES
    assert set(ARITY) == set(DIMENSION_RULES)


def test_common_study_freezes_partial_manual_units_and_retains_product_evidence(synthetic_problem, tmp_path):
    import csv

    from ml_platform_symbolic import compare_equations, create_study, export_outputs
    from ml_platform_symbolic.equation_evaluation import load_study
    from ml_platform_symbolic.report_data import build_report_view

    config = deepcopy(synthetic_problem)
    config["data"]["units"] = {"x": "1", "y": "m"}
    parameters = {name: {"value": 1.0, "unit": None, "trainable": True} for name in ("a", "b", "c")}
    study = create_study({"problem": config, "sources": [{"manual": {
        "id": "product", "expression": "a+b*c*x", "parameters": parameters,
    }}]}, run_dir=tmp_path / "study")
    _, records, rows, _ = load_study(study)
    inference = rows[0]["coefficient_unit_inference"]
    assert inference["status"] == "underdetermined" and inference["units"] == {"a": "m"}
    assert inference["unit_relations"] == [{"powers": {"b": "1", "c": "1"}, "unit": "m"}]
    assert records[0]["equation"]["parameters"]["a"]["unit"] == "m"
    assert records[0]["equation"]["parameters"]["b"]["unit"] is None
    assert records[0]["equation"]["parameters"]["c"]["unit"] is None
    assert records[0]["coefficient_unit_inference"] == inference
    assert "coefficient_unit_inference" not in records[0]["native_check"]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison")
    assert build_report_view(comparison)["subjects"][0]["coefficient_unit_inference"] == inference
    output = export_outputs(comparison, output_dir=tmp_path / "output", figures=False)
    with (output / "tables/parameters.csv").open(encoding="utf-8", newline="") as stream:
        exported = {item["name"]: item for item in csv.DictReader(stream)}
    assert exported["a"]["unit"] == "m" and exported["a"]["dimensionally_implied_unit"] == "m"
    assert exported["b"]["dimensionally_implied_unit"] == ""
    with (output / "tables/equations.csv").open(encoding="utf-8", newline="") as stream:
        assert '"unit_relations"' in next(csv.DictReader(stream))["coefficient_unit_inference"]


def test_common_metadata_keeps_domain_holes_and_coefficient_bits():
    variables = [{"id": "x0", "column": "voltage", "unit": "V", "domain": [-2, 2]}]
    equation = parse_expression("a/x0+b", variables, parameters={
        "a": {"value": 2.0, "unit": None, "trainable": True},
        "b": {"value": -0.0, "unit": None, "trainable": True},
    }, trainable=False)
    equation.update(schema_version=3, arithmetic="numpy_ieee")
    X = np.array([[-1.0], [-0.5], [0.5], [1.0]])
    request = DiscoveryRequest(X, 2.0 / X[:, 0], np.arange(len(X)), variables, TARGET,
                               ["add", "div"], {"max_nodes": 10}, 17, {})
    with np.errstate(divide="ignore"):
        candidate = checked_candidate(0, equation, request, lambda points: 2.0 / points[:, 0])
    points = np.array([[-1.0], [0.0], [1.0]])
    before, after = (evaluate(item, points, variables) for item in (equation, candidate.equation))
    np.testing.assert_array_equal(np.isfinite(before), [True, False, True])
    np.testing.assert_array_equal(before, after)
    assert np.signbit(candidate.equation["parameters"]["b"]["value"])
    assert candidate.equation["parameters"]["b"]["value"].hex() == (-0.0).hex()


def test_no_inference_is_applied_when_a_saved_model_is_loaded_or_resaved(tmp_path):
    equation = parse_expression("a*x0", VARIABLES, parameters={
        "a": {"value": 2.0, "unit": None, "trainable": True},
    }, trainable=False)
    schema = {"variables": VARIABLES, "target": TARGET, "feature_ranges": [[0, 3]],
              "unit_coordinates": {"unit_resolver": UNIT_RESOLVER}}
    original = save_prediction(tmp_path / "current.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {}))
    restored = load_prediction(original)
    again = save_prediction(tmp_path / "again.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": restored.equation}, restored.schema, restored.metadata))
    assert load_prediction(again).equation == restored.equation == equation
    assert restored.equation["parameters"]["a"]["unit"] is None


@pytest.mark.native
def test_real_parfam_physical_affine_candidate_infers_units_and_reloads(tmp_path):
    pytest.importorskip("parfam")
    from ml_platform_symbolic.engines.parfam import discover

    X = np.linspace(0.2, 2.0, 64)[:, None]
    y = 0.37 + 1.43 * X[:, 0]
    request = DiscoveryRequest(
        X, y, np.arange(len(X)), VARIABLES, TARGET, ["add", "mul"],
        {"max_nodes": 20, "require_units": True, "max_wall_seconds": 180}, 17,
        {"family": "polynomial", "degree": 1, "maxiter": 30, "repetitions": 1, "threads": 2},
    )
    result = discover(request, DiscoveryContext(tmp_path))
    assert result.status == "ok", result.summary
    assert result.candidates
    for index, candidate in enumerate(result.candidates):
        assert candidate.native_check["passed"]
        assert candidate.coefficient_unit_inference["status"] == "unique"
        assert dimensions(candidate.equation, VARIABLES, TARGET)[0] == "pass"
        prediction = evaluate(candidate.equation, X, VARIABLES)
        np.testing.assert_allclose(prediction, y, rtol=1e-8, atol=1e-10)
        path = save_prediction(tmp_path / f"model-{index}.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": candidate.equation}, {
            "variables": VARIABLES, "target": TARGET, "feature_ranges": [[0.2, 2.0]],
        }, {"scope": "real native dimension transport; not general identification quality"}))
        np.testing.assert_array_equal(
            load_prediction(path).predict(pd.DataFrame({"voltage": X[:, 0]})), prediction,
        )
