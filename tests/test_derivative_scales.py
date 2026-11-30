"""Physical-scale derivative counterexamples and faithful saved numerical evidence."""



import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import analyze_formula
from ml_platform_symbolic.coordinates import freeze_input_geometry
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.equation_evaluation.api import create_study, evaluate_equations, load_study, read_evaluation_result
from ml_platform_symbolic.equation_evaluation.numerical import (
    _source_jacobian,
    default_derivative_step,
    finite_jacobian,
)
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.hypotheses import Prediction, evaluate_prediction


def test_study_file_slice_keeps_the_original_decimal_at_a_boundary(synthetic_problem, tmp_path):
    import json

    synthetic_problem["data"]["domain"] = {"x": [.3, 4]}
    problem = {"problem": synthetic_problem, "sources": [{"manual": {"id": "identity", "expression": "x"}}],
               "slices": {"origin": {"feature": "x", "grid": [.3, .4]}}}
    request = tmp_path / "study.json"
    request.write_text(json.dumps(problem).replace('"grid": [0.3, 0.4]', '"grid": [0.299999999999999999, 0.4]'), encoding="utf-8")
    context, _, _, arrays = load_study(create_study(request, run_dir=tmp_path / "saved"))
    assert context["slices"]["origin"]["source_points"] == [[.3], [.4]]
    assert arrays["c0_slice_origin_valid"].tolist() == [False, True]
    assert arrays["c0_slice_origin_prediction"][1] == .4


def derivative(expression, X, *, step=None, automatic=True, domain=None, parameters=None):
    X = np.asarray(X, dtype=float).reshape(-1, 1)
    variables = [{"id": "x0", "column": "x", "unit": "1", "domain": domain}]
    target = {"unit": "1"}
    equation = parse_expression(expression, variables, parameters=parameters or {}, trainable=False)
    record = {"id": "derivative", "kind": "explicit", "equation": equation}
    record = Prediction.bind(record, {"variables": variables, "target": target}).record
    _, valid = evaluate_prediction(record, X)
    step = default_derivative_step(X[:, 0], domain) if step is None else step
    context = {
        "variables": variables, "target": target, "derivative_steps": [step],
        "derivative_step_policy": "scale-aware-central/v1",
        "automatic_derivative_steps": [automatic],
    }
    return _source_jacobian(record, X, X, valid, context)[:, 0], record, context, X, valid


def test_local_exponent_uses_declared_origins_and_signed_path_direction(tmp_path):
    plan = {"id": "squared_increment", "expression": "3+2*x*x", "parameters": {}, "schema": {
                "variables": [{"id": "x", "column": "x", "unit": "1", "domain": [-1, 4]}],
                "target": {"column": "y", "unit": "1"}},
            "options": {"paths": [{"id": "reverse", "at": {"x": 1}, "direction": {"x": -2},
                "steps": [-1, 0, .5, .75], "path_unit": "1", "derivative_step": .001,
                "local_exponent": {"input_origin": 0, "output_origin": 3}}]}}
    result = read_json(analyze_formula(plan, run_dir=tmp_path / "formula") / "result.json")
    saved = result["paths"][0]["local_exponent"]
    assert saved["values"][:2] == pytest.approx([2, 2])
    assert saved["values"][2:] == [None, None]
    assert saved["valid"] == [True, True, False, False]
    assert saved["input_origin"] == 0 and saved["output_origin"] == 3
    assert saved["input"] == "x" and saved["unit"] == "1"
    assert all("positive" in reason for reason in saved["invalid_reason"][2:])

    del plan["options"]["paths"][0]["derivative_step"]
    with pytest.raises(ValueError, match="A local exponent needs"):
        analyze_formula(plan, run_dir=tmp_path / "missing_step")


def test_formula_analytic_saturation_path_uses_axis_not_direction_for_exponent(tmp_path):
    schema = {"variables": [{"id": "p", "column": "pressure", "unit": "1", "domain": [0, 100]}],
              "target": {"column": "rate", "unit": "1"}}
    path = {"id": "saturation", "at": {"pressure": 0}, "direction": {"pressure": -2}, "steps": [-.005, -.5, -5],
            "path_unit": "1", "analytic_orders": [1, 2], "horizontal_scale": "log",
            "local_exponent": {"input_origin": 0, "output_origin": 0}}
    output = analyze_formula({"id": "rate", "schema": schema, "expression": "a*pressure/(1+b*pressure)",
        "parameters": {"a": {"value": 2, "unit": "1", "role": "fixed"},
                       "b": {"value": 3, "unit": "1", "role": "fixed"}}, "options": {"paths": [path]}},
        run_dir=tmp_path / "formula")
    from ml_platform_symbolic.formula import read_formula_analysis

    saved, = read_formula_analysis(output)[1]["paths"]
    first, second = saved["analytic_derivatives"]
    x = np.asarray(saved["source_points"])[:, 0]
    assert saved["horizontal_scale"] == "log" and "derivative" not in saved
    assert first["columns"] == ["pressure"] and second["columns"] == ["pressure", "pressure"]
    assert "pressure" in first["expression_latex"] and first["method"] == "analytic_partial"
    np.testing.assert_allclose(first["values"], 2 / (1 + 3*x)**2)
    np.testing.assert_allclose(second["values"], -12 / (1 + 3*x)**3)
    np.testing.assert_allclose(saved["local_exponent"]["values"], 1 / (1 + 3*x))
    assert saved["local_exponent"]["derivative_step"] is None
    assert "pressure" in saved["local_exponent"]["expression_latex"]


def test_formula_analytic_partials_preserve_original_hole_and_abs_cusp(tmp_path):
    schema = {"variables": [{"id": name, "column": name, "unit": "1"} for name in ("x", "z")],
              "target": {"column": "y", "unit": "1"}}
    grid = {"id": "sensitivity", "axes": [{"column": "x", "unit": "1", "values": [-1, 0, 1, 2]},
                                          {"column": "z", "unit": "1", "values": [.25, .75]}],
            "at": {"x": 0, "z": 0}, "derivatives": [["x"], ["x", "z"]]}
    analysis = analyze_formula({"id": "guarded", "schema": schema,
        "expression": "(x*x-1)/(x-1)+z*abs(x)", "parameters": {}, "options": {"surfaces": [grid]}},
        run_dir=tmp_path / "formula")
    surface, = read_json(analysis / "result.json")["surfaces"]
    first, mixed = surface["derivatives"]
    assert surface["valid"][:4] == [True, True, False, True]
    assert first["valid"][:4] == mixed["valid"][:4] == [True, False, False, True]
    assert first["values"] == [.75, None, None, 1.25, .25, None, None, 1.75]
    assert mixed["values"] == [-1, None, None, 1, -1, None, None, 1]
    assert "smooth branch" in mixed["invalid_reason"][1]
    assert "original frozen prediction" in mixed["invalid_reason"][2]
    assert "interaction" not in surface

    from ml_platform_symbolic.formula import read_formula_analysis

    result_file = analysis / "result.json"
    altered = read_json(result_file)
    row = altered["surfaces"][0]["derivatives"][1]
    row["values"][2], row["valid"][2], row["invalid_reason"][2] = 1., True, None
    write_json(result_file, altered)
    manifest_file = analysis / "manifest.json"
    manifest = read_json(manifest_file)
    manifest["files"]["result.json"] = digest(result_file)
    write_json(manifest_file, manifest)
    with pytest.raises(ValueError, match="analytic derivative disagrees with its validity or center"):
        read_formula_analysis(analysis)


@pytest.mark.parametrize(
    ("public_unit", "definitions", "predictions", "slope", "kelvin_per_increment"),
    [
        ("degF", [], [76.73, 58.73, 44.33], 28.8, (5, 9)),
        ("lab:s2", [{"id": "lab:s2", "symbols": ["probetemp"], "reference": "K",
                     "multiplier": "0.5", "offset": "100", "source": "Synthetic temperature sensor"}],
         [396, 376, 360], 32., (1, 2)),
    ],
)
def test_analytic_derivative_respects_frozen_public_offsets_and_increment_units(
    tmp_path, public_unit, definitions, predictions, slope, kelvin_per_increment,
):
    from fractions import Fraction

    from ml_platform_symbolic.formula import read_formula_analysis
    from ml_platform_symbolic.units import quantity_coefficients, unit_policy

    schema = {"variables": [{"id": "x0", "column": "x", "unit": "m", "domain": [0, 3]}],
              "target": {"column": "y", "unit": "K", "coordinate_role": "value"},
              "public_units": {"x": "m", "y": public_unit}, "unit_definitions": definitions,
              "unit_coordinates": {"columns": {
                  "x": {"origin": "calibration", "source_unit": "m", "problem_unit": "m", "scale": -2., "offset": 3.}}}}
    p = {"id": "affine", "schema": schema, "expression": "a*x*x+b", "parameters": {
        "a": {"role": "free", "value": 2., "unit": "delta_K/m^2", "bounds": [1, 3]},
        "b": {"role": "fixed", "value": 280., "unit": "K", "coordinate_role": "value"}},
        "options": {"paths": [{"id": "temperature", "at": {"x": 0}, "direction": {"x": 1},
                               "steps": [0, .5, 1.5], "path_unit": "m", "analytic_orders": [1, 2]}]}}
    declaration, result = read_formula_analysis(analyze_formula(p, run_dir=tmp_path / "formula"))
    [path] = result["paths"]
    first, second = path["analytic_derivatives"]
    assert path["prediction"] == pytest.approx(predictions)
    assert first["valid"] == second["valid"] == [False, True, False]
    assert first["values"][1] == pytest.approx(-slope) and second["values"][1] == pytest.approx(slope)
    expected = Fraction(*kelvin_per_increment), 0
    with unit_policy(declaration["schema"]):
        assert quantity_coefficients(first["unit"], "K/m", "difference", require_exact=True) == expected
        assert quantity_coefficients(second["unit"], "K/m^2", "difference", require_exact=True) == expected


def test_study_sensitivity_and_mixed_derivative_are_separate_grid_quantities(tmp_path):
    x = np.linspace(-1, 1, 24)
    z = np.tile([-.5, 0, .5], 8)
    frame = pd.DataFrame({"sample_id": [f"r{i}" for i in range(len(x))], "x": x, "z": z, "y": x*x-x*z})
    table, split = tmp_path / "observations.csv", tmp_path / "split.csv"
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train", "selection", "final"] * 8).to_csv(split, index=False)
    problem = {"data": {"local_path": str(table), "feature_columns": ["x", "z"], "target_column": "y",
                        "units": {"x": "1", "z": "1", "y": "1"}},
               "split": {"file": str(split)}, "search": {"engines": []}}
    study = create_study({"problem": problem, "sources": [{"manual": {"id": "surface", "expression": "x*x-x*z"}}]},
                         run_dir=tmp_path / "study")
    grid = {"id": "sign", "axes": [{"column": "x", "unit": "1", "values": [-.5, .5]},
                                   {"column": "z", "unit": "1", "values": [-.25, .75]}],
            "at": {"x": 0, "z": 0}, "derivatives": [["x"], ["x", "z"]], "reference": {"x": 0, "z": 0}}
    evaluated = evaluate_equations(study, {"kind": "interpretation", "surfaces": [grid]}, run_dir=tmp_path / "analysis")
    [surface] = read_evaluation_result(evaluated)["results"][0]["surfaces"]
    derivative, mixed = surface["derivatives"]
    assert derivative["values"] == [-.75, 1.25, -1.75, .25]
    assert mixed["values"] == [-1.] * 4
    assert surface["interaction"]["values"] == [-.125, .125, .375, -.375]


@pytest.mark.parametrize("unit,scale", [("m", 1.0), ("nm", 1e-9)])
def test_nanoscale_study_matches_analytic_derivative_and_saved_masks(tmp_path, unit, scale):
    x = np.linspace(1e-9, 2e-9, 60)
    frame = pd.DataFrame({"sample_id": [f"r{i}" for i in range(len(x))], "x": x / scale, "y": np.sin(1e9 * x)})
    table, split = tmp_path / "table.csv", tmp_path / "split.csv"
    frame.to_csv(table, index=False)
    labels = ["train", "selection", "final"] * 20
    frame[["sample_id"]].assign(partition=labels).to_csv(split, index=False)
    problem = {'data': {'local_path': str(table), 'feature_columns': ['x'], 'target_column': 'y', 'units': {'x': unit, 'y': '1'}, 'domain': {'x': [0.0, 3e-09 / scale]}}, 'split': {'file': str(split)}, 'search': {'engines': ['mean']}, 'requirements': {'allowed_operators': ['sin', 'mul']}}
    study = create_study({
        "problem": problem, "derivatives": True,
        "sources": [{"manual": {"id": "physical sine", "expression": "sin(k*x)", "parameters": {
            "k": {"value": 1e9, "unit": "1/m", "trainable": False, "origin": "user_declared"},
        }}}],
    }, run_dir=tmp_path / "study")
    context, _, rows, arrays = load_study(study)
    assert context["automatic_derivative_steps"] == [True]
    assert context["derivative_steps"][0] * scale < 1e-13
    assert rows[0]["eligible"]
    for partition in ("train", "selection"):
        expected = 1e9 * np.cos(1e9 * arrays[partition + "_X"][:, 0]) * scale
        actual = arrays[f"c0_{partition}_jacobian"][:, 0]
        np.testing.assert_allclose(actual, expected, rtol=1e-8)
        assert arrays[f"c0_{partition}_jacobian_valid"].all()
    # Reader replay returns saved values and masks, without regenerating differences.
    replay = load_study(study)[3]
    for key in arrays:
        if "jacobian" in key:
            np.testing.assert_array_equal(replay[key], arrays[key])


def test_large_offset_uses_actual_representable_stencil_separation():
    X = np.array([1e12, 1e12 + 1, 1e12 + 2])
    actual, *_ = derivative("(x0-c)**2", X, domain=[1e12 - 1, 1e12 + 3], parameters={
        "c": {"value": 1e12, "unit": "1", "trainable": False},
    })
    np.testing.assert_allclose(actual, 2 * (X - 1e12), rtol=1e-10, atol=1e-10)


def test_zero_range_uses_declared_domain_or_nonzero_local_scale_without_a_unit_floor():
    assert default_derivative_step([0.0, 0.0]) is None
    assert default_derivative_step([0.0, 0.0], [0.0, 2e-9]) == pytest.approx(2e-14)
    assert default_derivative_step([0.0, 0.0], [0.0, 0.0]) is None
    actual, *_ = derivative("exp(x0)", [4.0, 4.0], domain=[3.0, 5.0])
    np.testing.assert_allclose(actual, np.exp(4.0), rtol=1e-8)


def test_automatic_disagreement_and_roundoff_stay_unresolved_but_constants_are_zero():
    bad, *_ = derivative("sin(100*x0)", [0.12, 0.13], step=0.1, domain=[-1, 1])
    assert np.isnan(bad).all()
    rounded, *_ = derivative("large+x0", [0.1, 0.2], parameters={
        "large": {"value": 1e12, "unit": "1", "trainable": False},
    })
    assert np.isnan(rounded).all()
    constant, *_ = derivative("3.0", [0.1, 0.2], domain=[0, 1])
    np.testing.assert_array_equal(constant, [0.0, 0.0])


def test_automatic_keeps_invalid_centers_and_domain_endpoints_unavailable():
    actual, _, _, _, valid = derivative("1/x0", [0.0, 0.5, 1.0], domain=[0, 1])
    assert not valid[0] and np.isnan(actual[0]) and np.isnan(actual[2])
    assert actual[1] == pytest.approx(-4.0, rel=1e-8)


def test_explicit_steps_keep_declared_finite_differences():
    actual, record, context, X, valid = derivative("sin(100*x0)", [0.12, 0.13], step=0.1,
                                                  automatic=False, domain=[-1, 1])
    expected = (np.sin(100 * (X[:, 0] + 0.1)) - np.sin(100 * (X[:, 0] - 0.1))) / 0.2
    np.testing.assert_allclose(actual, expected, rtol=1e-14)


def test_native_effects_distinguish_automatic_and_explicit_stencils():
    _, record, context, X, _ = derivative("sin(100*x0)", [0.12, 0.13], step=0.1, domain=[-1, 1])
    checked = finite_jacobian(record, X, context["variables"], context["target"], [0.1], automatic=[True])
    assert np.isnan(checked).all()
    declared = finite_jacobian(record, X, context["variables"], context["target"], [0.1], automatic=[False])
    assert np.isfinite(declared).all()


def test_sparse_equation_reports_zero_for_unused_input_with_frozen_identity_geometry():
    variables = [{"id": "x0", "column": "x", "unit": "1"}, {"id": "x1", "column": "nuisance", "unit": "1"}]
    units = {v["column"]: "1" for v in variables}
    geometry, variables = freeze_input_geometry({"data": {
        "units": units, "source_units": units, "coordinate_roles": {},
    }}, variables)
    record = {"id": "derivative", "kind": "explicit", "equation": parse_expression("x0", variables, trainable=False)}
    X = np.array([[1.0, 100.0], [2.0, 200.0]])
    target = {"unit": "1"}
    record = Prediction.bind(record, {"variables": variables, "target": target, "input_geometry": geometry}).record
    _, valid = evaluate_prediction(record, X)
    steps = [default_derivative_step(column) for column in X.T]
    context = {"variables": variables, "target": target, "input_geometry": geometry,
               "derivative_steps": steps,
               "derivative_step_policy": "scale-aware-central/v1", "automatic_derivative_steps": [True, True]}
    np.testing.assert_allclose(_source_jacobian(record, X, X, valid, context), [[1.0, 0.0], [1.0, 0.0]])
