"""Strong geometry counterexamples; not a second configuration/contract suite."""
from copy import deepcopy

import numpy as np
import pytest
from ml_platform_symbolic.coordinates import (
    execution_region,
    freeze_input_geometry,
    map_input_values,
    source_input_values,
)
from ml_platform_symbolic.domains import region_mask, region_points, register_region
from ml_platform_symbolic.hypotheses import Prediction, save_prediction


@pytest.mark.parametrize("mapped", [False, True])
def test_study_uses_public_units_for_slice_region_and_derivative(synthetic_problem, tmp_path, mapped):
    from ml_platform_symbolic.equation_evaluation.api import create_study, load_study

    synthetic_problem["data"].update(units={"x": "cm", "y": "m"})
    expression = "x"
    if mapped:
        synthetic_problem["input_map"] = {
            "kind": "affine_chart", "source_units": {"x": "m"}, "target_columns": ["u"], "target_units": {"u": "m"},
            "forward": {"matrix": [[2.]], "offset": [0.]}, "inverse": {"matrix": [[0.5]], "offset": [0.]},
        }
        expression = "u"
    study = create_study({
        "problem": synthetic_problem,
        "sources": [{"manual": {"id": "test", "expression": expression}}],
        "regions": {"band": {"x": [2.3, 2.6]}},
        "slices": {"axis": {"feature": "x", "at": {}, "grid": [150.]}},
        "derivatives": True,
        "derivative_steps": {"x": 0.01},
    }, run_dir=tmp_path / "study")
    context, records, rows, arrays = load_study(study)
    source = arrays.get("selection_source_X", arrays["selection_X"])[:, 0]
    expected_rows = ((source >= 0.023) & (source <= 0.026)).sum()
    assert expected_rows > 0 and rows[0]["regions"]["band"]["n_rows"] == expected_rows
    assert context["slices"]["axis"]["input_units"] == {"x": "cm"}
    assert context["derivative_variables"][0]["column"] == "x"
    assert context["derivative_variables"][0]["unit"] == "cm"
    np.testing.assert_allclose(arrays["c0_slice_axis_prediction"], [3. if mapped else 1.5])
    np.testing.assert_allclose(arrays["c0_selection_jacobian"], 0.02 if mapped else 0.01)
    from ml_platform_symbolic.coordinates import prediction_schema
    from ml_platform_symbolic.report_data import _saved_subject_card, project_report_view

    schema = prediction_schema(records[0])
    card = _saved_subject_card(records[0]["id"], records[0], schema, method="manual", origin="Saved affine-coordinate input")
    view = project_report_view({"artifact_kind": "equation_evaluation", "question": "Input coordinates of the saved formula",
        "context": schema, "candidates": [card], "display_ids": [card["id"]]})
    [model] = view["plots"]["models"]
    assert model["formula_input_coordinates"] == "public source inputs"
    assert model["formula_inputs"] == [{"column": "x", "unit": "cm", "coordinate_role": schema["input_geometry"]["source_variables"][0].get("coordinate_role")}]
    assert "公開入力" in model["formula_input_summary"] and "変換前" in model["formula_input_summary"] and "x [cm]" in model["formula_input_summary"]
    assert schema["variables"][0]["unit"] == "m", "Public formula input units are not the canonical execution unit"


def problem(columns, bounds):
    variables = [
        {"id": f"x{i}", "column": c, "unit": "1", "domain": bounds[i], "coordinate_role": None}
        for i, c in enumerate(columns)
    ]
    cfg = {
        "data": {
            "units": dict.fromkeys(columns, "1"),
            "source_units": dict.fromkeys(columns, "1"),
            "coordinate_roles": {},
        },
        "domain": None,
        "input_map": None,
    }
    return cfg, variables


def test_original_simplex_membership_precedes_two_coordinate_execution(tmp_path):
    cfg, variables = problem(["a", "b", "c"], [[0, 1]] * 3)
    cfg["domain"] = {"kind": "affine", "columns": ["a", "b", "c"], "equalities": {"matrix": [[1, 1, 1]], "rhs": [1]}}
    cfg["input_map"] = {
        "kind": "affine_chart",
        "target_columns": ["u", "v"],
        "target_units": {"u": "1", "v": "1"},
        "forward": {"matrix": [[1, 0, 0], [0, 1, 0]], "offset": [0, 0]},
        "inverse": {"matrix": [[1, 0], [0, 1], [-1, -1]], "offset": [0, 0, 1]},
    }
    before = deepcopy(cfg)
    geometry, execution = freeze_input_geometry(cfg, variables)
    assert cfg == before
    X = np.array([[0.2, 0.3, 0.5], [0.75, 0.125, 0.125]])
    Z = map_input_values(X, geometry)
    np.testing.assert_allclose(Z, X[:, :2])
    np.testing.assert_allclose(source_input_values(Z, geometry), X)
    region = execution_region(geometry, execution)
    assert region_mask(np.array([[0.2, 0.3], [0.8, 0.8]]), region).tolist() == [True, False]
    assert region_mask(region_points(Z, execution, 12, region), region).all()
    with pytest.raises(ValueError, match="original-coordinate"):
        map_input_values(np.array([[0.6, 0.6, 0.6]]), geometry)
    from ml_platform_symbolic.report_data import project_report_view

    schema = {"variables": execution, "target": {"column": "response", "unit": "1"},
              "input_geometry": geometry, "execution_domain": region}
    # The transport must preserve all three original inputs and the original
    # simplex guard; checking only the two working columns accepts the last row.
    import pandas as pd
    from ml_platform_symbolic import predict_csv, run_task
    from ml_platform_symbolic.data import read_json
    from ml_platform_symbolic.expressions import parse_expression


    artifact = save_prediction(tmp_path / "simplex.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": parse_expression("x0+x1", execution, trainable=False)}, schema, {}))
    data = tmp_path / "simplex-input.csv"
    frame = pd.DataFrame(np.vstack((X, [.6, .6, .6])), columns=["a", "b", "c"])
    frame.insert(0, "specimen", ["0001", "0002", "0003"])
    frame.to_csv(data, index=False)
    direct = predict_csv(artifact, data, run_dir=tmp_path / "direct", id_columns=["specimen"])
    transported = run_task({"task": "symbolic_infer", "data": {"local_path": str(data), "id_columns": ["specimen"]},
                            "model": {"local_model_path": str(artifact)}}, run_dir=tmp_path / "transport")
    direct_rows = pd.read_csv(direct / "predictions.csv", dtype={"specimen": str})
    pd.testing.assert_frame_equal(pd.read_csv(transported.tables["predictions"], dtype={"specimen": str}), direct_rows)
    np.testing.assert_allclose(direct_rows.prediction, [.5, .875, np.nan], equal_nan=True)
    assert direct_rows.valid.tolist() == [True, True, False]
    assert direct_rows.invalid_reason.iloc[2] == "input_outside_frozen_domain_or_coordinate_mapping_unavailable"
    pd.testing.assert_frame_equal(pd.read_csv(transported.tables["inputs"], dtype={"specimen": str}), frame)
    info = read_json(transported.artifacts["prediction_info"])
    assert info["consumed_inputs"]["feature_columns"] == ["a", "b", "c"]
    assert info["consumed_inputs"]["input_units"] == {"a": "1", "b": "1", "c": "1"}
    assert info["schema"]["input_geometry"]["domain"] == geometry["domain"]
    view = project_report_view({"question": "Saved three-input geometry", "artifact_kind": "equation_evaluation",
        "context": schema, "geometry": geometry, "candidates": [], "display_ids": [],
        "observations": {"available": True, "sets": [{"role": "Train", "sample_id": ["one", "two"],
            "source_points": X.tolist(), "columns": ["a", "b", "c"], "input_units": dict.fromkeys(["a", "b", "c"], "1")}]}})
    [observations] = view["observations"]["sets"]
    assert observations["role"] == "Train" and observations["sample_id"] == ["one", "two"]
    assert observations["columns"] == ["a", "b", "c"] and observations["input_units"] == dict.fromkeys(["a", "b", "c"], "1")
    assert view["context"]["input_geometry"]["domain"] == geometry["domain"]
    np.testing.assert_array_equal(observations["source_points"], X)


def test_mixed_affine_coordinates_preserve_nonbox_domain():
    cfg, variables = problem(["x", "y"], [[0, 1]] * 2)
    cfg["input_map"] = {
        "kind": "affine_chart",
        "target_columns": ["u", "v"],
        "target_units": {"u": "1", "v": "1"},
        "forward": {"matrix": [[1, 1], [0, 1]], "offset": [0, 0]},
        "inverse": {"matrix": [[1, -1], [0, 1]], "offset": [0, 0]},
    }
    geometry, execution = freeze_input_geometry(cfg, variables)
    assert region_mask(np.array([[0.5, 0.2], [1.8, 0.2]]), execution_region(geometry, execution)).tolist() == [
        True,
        False,
    ]
    cfg["input_map"]["target_columns"] = ["u"]
    cfg["input_map"]["target_units"] = {"u": "1"}
    cfg["input_map"]["forward"] = {"matrix": [[1, 1]], "offset": [0]}
    cfg["input_map"]["inverse"] = {"matrix": [[0.5], [0.5]], "offset": [0, 0]}
    with pytest.raises(ValueError, match="not a chart"):
        freeze_input_geometry(cfg, variables)


def test_region_unit_conversion_uses_values_but_constraint_residual_scale_is_retained():
    cfg, variables = problem(["length", "width"], [None, None])
    for v in variables:
        v["unit"] = "m"
    cfg["data"]["units"] = {"length": "m", "width": "m"}
    cfg["data"]["source_units"] = {"length": "cm", "width": "cm"}
    cfg["domain"] = {
        "kind": "affine",
        "columns": ["length", "width"],
        "equalities": {"matrix": [[1, 1]], "rhs": [100]},
        "bounds": [[0, 100], [0, 100]],
    }
    geometry, _ = freeze_input_geometry(cfg, variables)
    assert region_mask(np.array([[0.2, 0.8], [0.2, 0.3]]), geometry["domain"]).tolist() == [True, False]
    np.testing.assert_allclose(geometry["domain"]["equalities"]["matrix"], [[100, 100]])


@pytest.mark.parametrize("mapped", [False, True])
def test_numerical_domain_retains_all_composition_inputs_after_unit_conversion(mapped):
    columns = ["a", "b", "c"]
    cfg, variables = problem(columns, [[0., 1.]]*3)
    cfg["data"]["units"] = dict.fromkeys(columns, "m")
    cfg["data"]["source_units"] = dict.fromkeys(columns, "cm")
    for variable in variables:
        variable["unit"] = "m"
    cfg["domain"] = {"kind": "affine", "columns": columns,
                     "equalities": {"matrix": [[1., 1., 1.]], "rhs": [100.]}}
    if mapped:
        cfg["input_map"] = {"kind": "affine_chart", "target_columns": ["u", "v", "w"],
                            "source_units": dict.fromkeys(columns, "m"),
                            "target_units": dict.fromkeys(["u", "v", "w"], "m"),
                            **{name: {"matrix": np.eye(3).tolist(), "offset": [0., 0., 0.]}
                               for name in ("forward", "inverse")}}
    geometry, _ = freeze_input_geometry(cfg, variables)
    source = np.array([[a, b, 100-a-b] for a in range(101) for b in range(101-a)], dtype=float)
    canonical = source*.01
    assert len(canonical) == 5151
    assert region_mask(canonical, geometry["domain"]).all()
    assert np.array_equal(map_input_values(canonical, geometry), canonical)


def test_domain_extension_is_explicit_and_never_loaded_from_artifact():
    region = {"kind": "extension", "columns": ["x"], "name": "positive-test", "version": "1", "settings": {}}
    X = np.array([[-1.0], [1.0]])
    with pytest.raises(ValueError, match="install explicitly"):
        region_mask(X, region)
    register_region("positive-test", "1", contains=lambda values, _: values[:, 0] >= 0)
    assert region_mask(X, region).tolist() == [False, True]


def test_source_chart_actual_fit_and_saved_public_inference(tmp_path):
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "examples/geometry.py"
    spec = spec_from_file_location("geometry_workflow_example", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.run_example(tmp_path / "workflow")
    assert result["replay"]["passed"]
    assert "original-coordinate" in result["outside_original_domain_rejected"]


def test_composition_response_uses_declared_feasible_replacement_path():
    from ml_platform_symbolic.constraints import response_check
    from ml_platform_symbolic.coordinates import execution_constraints
    from ml_platform_symbolic.expressions import parse_expression

    cfg, variables = problem(["a", "b", "c"], [[0, 1]] * 3)
    cfg["domain"] = {"kind": "affine", "columns": ["a", "b", "c"], "equalities": {"matrix": [[1, 1, 1]], "rhs": [1]}}
    cfg["input_map"] = {
        "kind": "affine_chart",
        "target_columns": ["u", "v"],
        "target_units": {"u": "1", "v": "1"},
        "forward": {"matrix": [[1, 0, 0], [0, 1, 0]], "offset": [0, 0]},
        "inverse": {"matrix": [[1, 0], [0, 1], [-1, -1]], "offset": [0, 0, 1]},
    }
    geometry, execution = freeze_input_geometry(cfg, variables)
    check = {
        "direction": {"a": 1.0, "b": -1.0, "c": 0.0},
        "path_unit": "1",
        "step": 0.01,
        "points": [{"a": 0.2, "b": 0.3, "c": 0.5}],
        "order": 1,
        "sign": -1,
        "tolerance": 1e-10,
    }
    compiled = execution_constraints({"response_checks": [check]}, geometry, execution)["response_checks"][0]
    equation = parse_expression("3*x0+5*x1", execution, trainable=False)
    evidence = response_check(equation, execution, {"unit": "1"}, compiled)
    assert evidence["status"] == "pass" and evidence["worst_response"] == pytest.approx(-2.0)
    assert evidence["direction"] == check["direction"]
    with pytest.raises(ValueError, match="original-coordinate"):
        execution_constraints(
            {"response_checks": [{**check, "direction": {"a": 1.0, "b": 0.0, "c": 0.0}}]}, geometry, execution
        )
