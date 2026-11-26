"""Observed scientific failures: outside-domain probes and real-power parameter identity."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import load_prediction
from ml_platform_symbolic.config import _resolve_config as resolve_config
from ml_platform_symbolic.constraints import check_constraints
from ml_platform_symbolic.domains import domain_variables, intersect_bounds, validation_constraints
from ml_platform_symbolic.engines.base import DiscoveryRequest, checked_candidate
from ml_platform_symbolic.expressions import equation_text, evaluate, parse_expression
from ml_platform_symbolic.fitting import fit_coefficients
from ml_platform_symbolic.hypotheses import Prediction, save_prediction


def test_arrhenius_parity_uses_independent_points_in_declared_temperature_domain():
    variables = [{"id": "x0", "column": "T", "unit": "K", "domain": [300, 900]}]
    equation = parse_expression("exp(-810/x0)", variables, trainable=False)
    X = np.array([[400.0], [600.0], [800.0]])
    request = DiscoveryRequest(
        X, np.exp(-810 / X[:, 0]), np.arange(3), variables, {"unit": "1"}, ["exp", "div", "neg"], {}, 42, {}
    )
    observed = []

    def native(probes):
        observed.append(probes.copy())
        return np.exp(-810 / probes[:, 0])

    candidate = checked_candidate("native", 0, equation, request, native)
    assert candidate.native_check["passed"]
    assert observed[0].min() >= 300 and observed[0].max() <= 900
    assert len(np.unique(observed[0])) > len(X)


def test_real_power_preserves_free_exponent():
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    params = {"C": {"value": 1.37, "trainable": True, "bounds": [0.2, 2.0], "unit": "1"}}
    equation = parse_expression("x0**C", variables, parameters=params)
    assert equation["parameters"] == params
    np.testing.assert_allclose(evaluate(equation, np.array([[0.2], [2.0]]), variables), np.array([0.2, 2.0]) ** 1.37)


def test_domain_roundtrip_and_outside_input_rejected(synthetic_problem, tmp_path):
    synthetic_problem["data"]["domain"] = {"x": [0.1, 10], "y": [0, 300]}
    from current_flow import study_flow
    from ml_platform_symbolic.equation_evaluation import load_study

    refs, discoveries, study = study_flow(synthetic_problem, tmp_path / 'run')
    context, records, rows, _ = load_study(study)
    schema = {key: context[key] for key in ('variables', 'target', 'unit_coordinates', 'input_geometry', 'feature_ranges') if key in context}
    bundle = save_prediction(tmp_path / 'model.json', Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": records[0]['equation']}, schema, {}))
    model = load_prediction(bundle)
    assert model.schema["variables"][0]["domain"] == [0.1, 10]
    assert model.schema["target"]["domain"] == [0, 300]
    with pytest.raises(ValueError, match="outside declared domain"):
        model.predict(pd.DataFrame({"x": [0.0]}))


def test_target_domain_is_checked_beyond_training_range(synthetic_config):
    cfg = resolve_config(synthetic_config)
    variables = [{"id": "x0", "column": "x", "unit": "1", "domain": [0.1, 3.0]}]
    target = {"unit": "1", "domain": [0.0, 1.0]}
    task_constraints = validation_constraints(cfg, variables, target, np.array([[0.1], [0.2]]))
    equation = parse_expression("x0", variables)
    checks = check_constraints(equation, variables, target, ["add", "mul"], task_constraints)
    assert any(c["name"] == "target_domain_validity" and c["status"] == "fail" for c in checks)


@pytest.mark.parametrize("outer", ["tanh", "atan"])
def test_internal_shifted_pole_is_not_hidden_by_random_domain_probes(outer):
    variables = [{"id": "x0", "column": "x", "unit": "1", "domain": [0.2, 3.0]}]
    equation = parse_expression(f"{outer}(1/(x0-.37))", variables, trainable=False)
    X = np.array([[0.5], [1.0], [2.0]])
    request = DiscoveryRequest(X, np.ones(3), np.arange(3), variables, {"unit": "1"}, [outer, "div", "sub"], {}, 42, {})
    with pytest.raises(ValueError, match="IEEE"):
        checked_candidate("native", 0, equation, request, lambda probes: getattr(np, outer)(1 / (probes[:, 0] - 0.37)))


def test_literal_fractional_exponent_stays_fixed_during_refit_and_display():
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    equation = parse_expression("2*x0**(1/3)", variables)
    assert len(equation["parameters"]) == 1
    X = np.linspace(0.1, 2, 20).reshape(-1, 1)
    fitted = fit_coefficients(equation, X, 4 * X[:, 0] ** (1 / 3), variables)
    np.testing.assert_allclose(evaluate(fitted, X, variables), 4 * X[:, 0] ** (1 / 3), rtol=1e-7)
    assert fitted["ast"]["args"][1] == equation["ast"]["args"][1]
    assert "**" in equation_text(equation, variables) and "1 / 3" in equation_text(equation, variables)
    root = {"schema_version": 3, "ast": {"op": "rootn", "args": [{"var": "x0"}, {"const": -3}]}, "parameters": {}}
    assert equation_text(root, variables) == "rootn(x, -3)"


def test_dimensioned_exponent_fails_even_with_unknown_base_units():
    variables = [{"id": "x0", "column": "x", "unit": None}]
    equation = parse_expression(
        "x0**E", variables, parameters={"E": {"value": 1.3, "trainable": True, "bounds": [None, None], "unit": "K"}}
    )
    checks = check_constraints(equation, variables, {"unit": None}, ["pow"], {"max_nodes": 30, "require_units": False})
    assert any(c["name"] == "units" and c["status"] == "fail" and c["required"] for c in checks)


def test_unsupported_required_fixed_constant_prevents_execution(synthetic_problem, tmp_path):
    synthetic_problem['requirements']['fixed_constants'] = {"physical_constant": {"value": 1.23, "unit": "1"}}
    with pytest.raises(RuntimeError, match="fixed constants are unsupported"):
        from current_flow import prepare_discover
        prepare_discover(synthetic_problem, tmp_path / "unsupported")
    import json

    summary = json.loads((tmp_path / "unsupported/discover/dictionary/42/engine_summary.json").read_text())
    assert summary["native_execution_status"] == "not_started"
    assert not (tmp_path / "unsupported/discover/dictionary/42/candidates.jsonl").exists()


def test_display_of_negative_fitted_power_base_keeps_precedence():
    equation = {
        "schema_version": 3,
        "ast": {"op": "pow_int", "args": [{"param": "c0"}, {"const": 4}]},
        "parameters": {"c0": {"value": -0.84, "trainable": True, "unit": "1", "bounds": [None, None]}},
    }
    rendered = equation_text(equation, [])
    replay = parse_expression(rendered, [], trainable=False)
    np.testing.assert_allclose(evaluate(replay, np.empty((2, 0)), []), [0.84**4, 0.84**4])


def test_same_coordinate_bounds_are_shared_by_geometry_hints_and_export():

    from ml_platform_symbolic.coordinates import freeze_input_geometry, resolve_prediction_schema

    variables = [{"id": "x0", "column": "x", "unit": "m", "coordinate_role": "value", "domain": [0.0, None]}]
    region = {"kind": "box", "bounds": [[None, 2.0]]}
    config = {
        "data": {"source_units": {"x": "m"}, "units": {"x": "m"}, "coordinate_roles": {"x": "value"}},
        "domain": region,
    }
    original = deepcopy((variables, config))
    geometry, frozen = freeze_input_geometry(config, variables)
    hinted = domain_variables(variables, region)
    schema = resolve_prediction_schema(
        {"variables": [{**variables[0], "domain": [None, 2.0]}], "target": {"domain": [None, 4.0]}},
        {"variables": variables, "target": {"domain": [1.0, None]}},
    )
    exported, target = schema["variables"], schema["target"]
    assert geometry["domain"]["bounds"] == [[0.0, 2.0]]
    assert hinted[0]["domain"] == exported[0]["domain"] == [0.0, 2.0]
    assert frozen == variables and target["domain"] == [1.0, 4.0]
    assert (variables, config) == original


def test_bound_combination_preserves_open_ends_precision_and_caller_validation():
    from ml_platform_symbolic.coordinates import resolve_prediction_schema

    small, large = [1e-300, None], [None, 1e300]
    assert intersect_bounds(None, None) is None
    assert intersect_bounds(None, small) is small
    assert intersect_bounds(large, None) is large
    assert intersect_bounds(small, large) == [1e-300, 1e300]
    assert intersect_bounds([0.0, 1.0], [1.0, 2.0]) == [1.0, 1.0]
    # Combination itself does not introduce an earlier rejection in preparation.
    assert intersect_bounds([2.0, None], [None, 1.0]) == [2.0, 1.0]
    variables = [{"id": "x0", "column": "x", "domain": [2.0, None]}]
    with pytest.raises(ValueError, match="lower endpoint exceeds"):
        domain_variables(variables, {"kind": "box", "bounds": [[None, 1.0]]})
    with pytest.raises(ValueError, match="lower endpoint exceeds"):
        resolve_prediction_schema(
            {"variables": [{**variables[0], "domain": [None, 1.0]}]},
            {"variables": variables, "target": {}},
        )


@pytest.mark.parametrize("field", ["equalities", "inequalities"])
@pytest.mark.parametrize("scale", [1., 1e308, 1e-308])
def test_affine_membership_is_invariant_to_equivalent_row_scale(field, scale):
    from ml_platform_symbolic.domains import check_region_definition, region_mask

    # The old absolute-dot roundoff overflow admitted the point (1,1) to
    # x1-x2=1 when multiplied by 1e308. The inequality rejects (2,0).
    region = {"kind": "affine", "columns": ["x1", "x2"], field: {
        "matrix": [[scale, -scale]], "rhs": [scale], "atol": [0.]}}
    check_region_definition(region, region["columns"])
    actual = region_mask(np.array([[2., 1.], [1., 1.], [2., 0.]]), region)
    assert actual.tolist() == ([True, False, False] if field == "equalities" else [True, True, False])


def test_affine_huge_cancellation_and_finite_band_keep_declared_tolerance():
    from ml_platform_symbolic.domains import region_mask

    region = {"kind": "affine", "columns": ["x1", "x2"], "equalities": {
        "matrix": [[1e308, -1e308]], "rhs": [0.], "atol": [0.]}}
    assert region_mask(np.array([[1e308, 1e308], [1e308, 0.]]), region).tolist() == [True, False]
    # This band is user-declared width, not an automatic scale-dependent atol.
    band = {"kind": "affine", "columns": ["x"], "equalities": {
        "matrix": [[1e308]], "rhs": [1e308], "atol": [1e306]}}
    assert region_mask(np.array([[1.], [1.005], [1.02]]), band).tolist() == [True, True, False]


@pytest.mark.parametrize("field", ["matrix", "rhs", "atol"])
def test_affine_original_values_remain_visible_without_row_normalization(field):
    from ml_platform_symbolic.domains import check_region_definition, region_mask

    row = {"matrix": [[1e308, 1.]], "rhs": [0.], "atol": [0.]}
    row[field] = [[1e308, 1e-308]] if field == "matrix" else [1e-308]
    region = {"kind": "affine", "columns": ["x1", "x2"], "equalities": row}
    check_region_definition(region, region["columns"])
    actual = region_mask(np.array([[0., 0.], [0., 1.]]), region)
    assert actual.tolist() == {"matrix": [True, False], "rhs": [False, False], "atol": [True, False]}[field]


def test_affine_product_underflow_cannot_certify_nonzero_as_exact_zero():
    from ml_platform_symbolic.domains import region_mask

    region = {"kind": "affine", "columns": ["x1", "x2"], "equalities": {
        "matrix": [[1e-308, 1.]], "rhs": [0.], "atol": [0.]}}
    assert region_mask(np.array([[1e-308, 0.], [0., 0.]]), region).tolist() == [False, True]


@pytest.mark.parametrize("field", ["equalities", "inequalities"])
def test_affine_numerical_allowance_is_distinct_from_declared_tolerance(field):
    from ml_platform_symbolic.domains import region_mask

    region = {"kind": "affine", "columns": ["x", "z"], field: {
        "matrix": [[1., -1.]], "rhs": [0.], "atol": 0.}}
    points = np.array([[1e16, 1e16], [1e16+2, 1e16]])
    # Float membership can be ambiguous here. It is not permission to discard
    # the second source coordinate; the chart boundary verifies that separately.
    assert region_mask(points, region).tolist() == [True, True]
    points = np.array([[1., 1.], [3., 1.]])
    assert region_mask(points, region).tolist() == [True, False]
    region[field]["atol"] = 2.
    assert region_mask(points, region).tolist() == [True, True]


def test_affine_cancellation_retains_only_a_finite_numerical_allowance():
    from ml_platform_symbolic.domains import region_mask

    region = {"kind": "affine", "columns": ["x", "y", "z"], "equalities": {
        "matrix": [[1e16, 1., -1e16]], "rhs": [0.]}}
    assert region_mask(np.array([[1., 0., 1.], [1., 1e3, 1.]]), region).tolist() == [True, False]
