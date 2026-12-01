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
    source = arrays["selection_source_X"][:, 0]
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
    # Inference must preserve all three original inputs and the original
    # simplex guard; checking only the two working columns accepts the last row.
    import pandas as pd
    from ml_platform_symbolic import predict_csv
    from ml_platform_symbolic.data import read_json
    from ml_platform_symbolic.expressions import parse_expression


    artifact = save_prediction(tmp_path / "simplex.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": parse_expression("x0+x1", execution, trainable=False)}, schema, {}))
    data = tmp_path / "simplex-input.csv"
    frame = pd.DataFrame(np.vstack((X, [.6, .6, .6])), columns=["a", "b", "c"])
    frame.insert(0, "specimen", ["0001", "0002", "0003"])
    frame.to_csv(data, index=False)
    output = predict_csv(artifact, data, run_dir=tmp_path / "predicted", id_columns=["specimen"])
    rows = pd.read_csv(output / "predictions.csv", dtype={"specimen": str})
    np.testing.assert_allclose(rows.prediction, [.5, .875, np.nan], equal_nan=True)
    assert rows.valid.tolist() == [True, True, False]
    assert rows.invalid_reason.iloc[2] == "outside_declared_input_domain"
    pd.testing.assert_frame_equal(pd.read_csv(output / "inputs.csv", dtype={"specimen": str}), frame)
    info = read_json(output / "prediction_info.json")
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


@pytest.mark.parametrize(("axis", "unit", "boundary", "outside"), [
    ("x", "degC", "0", "-1e-15"),
    ("y", "degC", "0", "-1e-15"),
    ("x", "degF", "32", "31.999999999999999"),
])
def test_reading_side_is_decided_before_unit_rounding(tmp_path, axis, unit, boundary, outside):
    from ml_platform_symbolic import prepare_problem

    table, split = tmp_path / "readings.csv", tmp_path / "split.csv"
    split.write_text("sample_id,partition\na,train\nb,train\nc,selection\nd,final\n", encoding="utf-8")
    values = [outside, boundary, boundary, boundary]
    table.write_text("sample_id,x,y\n" + "".join(
        f"{row},{reading},1\n" if axis == "x" else f"{row},1,{reading}\n"
        for row, reading in zip("abcd", values, strict=True)
    ), encoding="utf-8")
    config = {
        "data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                 "units": {axis: unit, ("y" if axis == "x" else "x"): "1"}, "coordinate_roles": {axis: "value"},
                 "domain": {axis: [int(boundary), None]}},
        "split": {"file": str(split)},
        "search": {"engines": ["linear"]},
    }
    with pytest.raises(ValueError, match=r"outside declared domain.*Sample IDs: \['a'\]"):
        prepare_problem(config, run_dir=tmp_path / "rejected")


def test_nominal_unit_reference_cannot_settle_a_frozen_input_boundary():
    import pandas as pd
    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.units import unit_spec

    boundary = unit_spec("Torr").scale
    variables = [{"id": "x0", "column": "x", "unit": "Pa", "domain": [boundary, None]}]
    model = Prediction.bind(
        {"id": "pressure", "kind": "explicit", "equation": parse_expression("x0", variables, trainable=False)},
        {"variables": variables, "target": {"column": "y", "unit": "Pa"}},
    )
    rows = model.evaluate_rows(pd.DataFrame({"x": ["0.75", "1", "1.25"]}), units={"x": "Torr"})
    assert rows.valid.tolist() == [False, False, True]
    assert rows.invalid_reason.tolist() == ["outside_declared_input_domain", "input_domain_membership_unresolved", None]


def test_temperature_chart_rounds_after_composition_in_prepare_and_replay(tmp_path):
    import pandas as pd
    from ml_platform_symbolic import create_study, predict_csv, prepare_problem
    from ml_platform_symbolic.data import load_partition
    from ml_platform_symbolic.equation_evaluation.api import load_study

    table, split = tmp_path / "readings.csv", tmp_path / "split.csv"
    split.write_text("sample_id,partition\na,train\nb,train\nc,train\nd,selection\ne,final\n", encoding="utf-8")
    table.write_text("sample_id,x,y\na,-1e-15,-1e-15\nb,0,0\nc,1e-15,1e-15\nd,1,1\ne,2,2\n", encoding="utf-8")
    config = {
        "data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                 "units": {"x": "degC", "y": "K"}, "coordinate_roles": {"x": "value", "y": "difference"}},
        "split": {"file": str(split)},
        "search": {"engines": ["linear"]},
        "input_map": {"kind": "affine_chart", "source_units": {"x": "K"}, "target_columns": ["u"],
                      "target_units": {"u": "K"}, "target_roles": {"u": "difference"},
                      "forward": {"matrix": [[1]], "offset": [-273.15]},
                      "inverse": {"matrix": [[1]], "offset": [273.15]}},
    }
    refs = prepare_problem(config, run_dir=tmp_path / "prepared")
    working, _, ids, source = load_partition(refs["train"], include_source=True)
    assert ids.tolist() == ["a", "b", "c"]
    np.testing.assert_array_equal(source[:, 0], [273.15] * 3)
    np.testing.assert_array_equal(working[:, 0], [-1e-15, 0, 1e-15])
    study = create_study({"prepared_run": refs["run"], "sources": [{"manual": {"id": "difference", "expression": "u"}}]},
                         run_dir=tmp_path / "study")
    _, [record], _, _ = load_study(study)
    saved = save_prediction(tmp_path / "difference.json", Prediction(record, {}))
    output = predict_csv(saved, table, run_dir=tmp_path / "replayed")
    rows = pd.read_csv(output / "predictions.csv", float_precision="round_trip")
    assert rows.valid.tolist() == [True] * 5
    np.testing.assert_array_equal(rows.prediction, [-1e-15, 0, 1e-15, 1., 2.])
    config["data"]["domain"] = {"x": [0, None]}
    valid_table = tmp_path / "valid.csv"
    valid_table.write_text(table.read_text(encoding="utf-8").replace("a,-1e-15,-1e-15", "a,0,0"), encoding="utf-8")
    config["data"]["local_path"] = str(valid_table)
    bounded = create_study({"problem": config, "sources": [{"manual": {"id": "bounded", "expression": "u"}}]},
                           run_dir=tmp_path / "bounded")
    _, [record], _, _ = load_study(bounded)
    saved = save_prediction(tmp_path / "bounded.json", Prediction(record, {}))
    output = predict_csv(saved, table, run_dir=tmp_path / "bounded-replay")
    rows = pd.read_csv(output / "predictions.csv")
    assert rows.valid.tolist() == [False, True, True, True, True]
    assert rows.invalid_reason.iloc[0] == "outside_declared_input_domain"


def test_named_region_uses_the_same_declared_boundary_in_selection_final_and_external(tmp_path):
    import json

    from ml_platform_symbolic import audit_hypotheses, choose_hypothesis, compare_equations, create_study
    from ml_platform_symbolic.data import write_json
    from ml_platform_symbolic.equation_evaluation.api import load_study
    from ml_platform_symbolic.selection import load_audit

    low, high = "1.000000000000000000", "1.000000000000000002"
    table, split = tmp_path / "readings.csv", tmp_path / "split.csv"
    table.write_text(f"sample_id,x,y\na,0,1\nb,2,1\nc,{low},1\nd,{high},1\ne,{low},1\nf,{high},1\n",
                     encoding="utf-8")
    split.write_text("sample_id,partition\na,train\nb,train\nc,selection\nd,selection\ne,final\nf,final\n",
                     encoding="utf-8")
    config = {
        "data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                 "units": {"x": "degC", "y": "1"}, "coordinate_roles": {"x": "value"}},
        "split": {"file": str(split)}, "search": {"engines": ["linear"]},
    }
    plan = tmp_path / "study.json"
    plan.write_text(json.dumps({
        "problem": config, "regions": {"upper": {"x": ["authored_boundary", None]}},
        "sources": [{"manual": {"id": "constant", "expression": "1"}}],
    }).replace('"authored_boundary"', "1.000000000000000001"), encoding="utf-8")
    study = create_study(plan, run_dir=tmp_path / "study")
    _, _, [row], arrays = load_study(study)
    assert arrays["selection_source_X"][0, 0] == arrays["selection_source_X"][1, 0]
    assert row["regions"]["upper"]["n_rows"] == 1
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=[])
    decision = choose_hypothesis(comparison, run_dir=tmp_path / "decision", audit_ids=["constant@manual"],
                                 reason="Test the same published region after fixing the equation")
    final = audit_hypotheses(study, decision, run_dir=tmp_path / "final")
    external_csv = tmp_path / "external.csv"
    external_csv.write_text("sample_id,x,y\ng,33.8,1\nh,33.8000000000000000036,1\n", encoding="utf-8")
    request = write_json(tmp_path / "external.json", {"table": external_csv.name, "source": "Independent batch",
                                                     "units": {"x": "degF", "y": "1"}})
    external = audit_hypotheses(study, decision, run_dir=tmp_path / "audit", external=request)
    for audit in (final, external):
        payload, _ = load_audit(audit)
        with np.load(audit / "predictions.npz") as evidence:
            assert evidence[payload["region_masks"]["upper"]].tolist() == [False, True]


def test_original_bound_survives_study_and_audit_with_a_rounded_pullback(tmp_path):
    from ml_platform_symbolic import (
        audit_hypotheses, choose_hypothesis, compare_equations, create_study, evaluate_equations, fit_hypotheses, prepare_problem,
    )
    from ml_platform_symbolic.data import load_prepared_run
    from ml_platform_symbolic.equation_evaluation.api import load_study, read_evaluation_result
    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.implicit import ImplicitRelation
    from ml_platform_symbolic.selection import load_audit

    table, split = tmp_path / "readings.csv", tmp_path / "split.csv"
    table.write_text("sample_id,x,y\na,0,102185.2\nb,2,102201.2\nc,0,102185.2\nd,3,102209.2\ne,0,102185.2\nf,0,102185.2\n",
                     encoding="utf-8")
    split.write_text("sample_id,partition\na,train\nb,train\nc,selection\nd,selection\ne,final\nf,final\n",
                     encoding="utf-8")
    config = {
        "data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                 "units": {"x": "degC", "y": "K"}, "coordinate_roles": {"x": "value", "y": "difference"},
                 "domain": {"x": [0, None], "y": [0, None]}},
        "split": {"file": str(split)}, "search": {"engines": ["linear"]},
        "input_map": {"kind": "affine_chart", "source_units": {"x": "K"}, "target_columns": ["u"],
                      "target_units": {"u": "K"}, "target_roles": {"u": "difference"},
                      "forward": {"matrix": [[8]], "offset": [100000]},
                      "inverse": {"matrix": [[0.125]], "offset": [-12500]}},
    }
    prepared = prepare_problem(config, run_dir=tmp_path / "prepared")
    _, source = load_prepared_run(prepared["run"])
    schema = {key: source[key] for key in ("variables", "target", "input_geometry", "unit_coordinates")}
    residual = parse_expression("target-x0", [*schema["variables"], {"id": "target", **schema["target"]}], trainable=False)
    relation = ImplicitRelation.bind({"id": "relation", "kind": "implicit", "residual": residual,
                                     "predictor": None, "prediction_unavailable_reason": "Residual only"}, schema)
    relation_path = relation.save(tmp_path / "relation.json")
    study = create_study({
        "prepared_run": prepared["run"],
        "engineering_tolerance": {"metric": "rmse", "value": 1, "unit": "K"},
        "slices": {"thermal": {"feature": "x", "grid": [-1., 0., 1.]}},
        "sources": [{"manual": {"id": "moved", "expression": "a*u",
                     "parameters": {"a": {"value": 1, "bounds": [.5, 1.5], "trainable": True, "unit": "1"}}}},
                    {"relation": str(relation_path), "candidate_id": "relation"}],
    }, run_dir=tmp_path / "study")
    _, records, rows, arrays = load_study(study)
    assert 0.125 * arrays["selection_X"][0, 0] - 12500 < 273.15
    assert arrays["c0_selection_valid"].tolist() == [True, True] and rows[0]["metrics"]["selection"]["rmse"] == 0
    assert arrays["c1_selection_native_residual_valid"].tolist() == [True, True]
    assert arrays["c0_slice_thermal_valid"].tolist() == [False, True, True]
    analysis = evaluate_equations(study, {"kind": "interpretation", "ids": ["moved@manual"], "paths": [
        {"id": "explicit", "at": {"x": 0.}, "direction": {"x": 1.}, "steps": [-1., 0., 1.],
         "path_unit": "K", "scope": "Source temperature axis"},
    ]}, run_dir=tmp_path / "path")
    [item] = read_evaluation_result(analysis)["results"]
    assert {path["id"] for path in item["paths"]} == {"thermal", "explicit"}
    for path in item["paths"]:
        assert path["valid"] == [False, True, True]
        assert path["prediction"][0] is None and path["prediction"][1:] == pytest.approx([102185.2, 102193.2])
    fitted = fit_hypotheses(study, run_dir=tmp_path / "fit", estimator="least_squares", ids=["moved@manual"])
    assert (fitted / "fit_0.json").is_file()
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=[])
    decision = choose_hypothesis(comparison, run_dir=tmp_path / "decision", audit_ids=["moved@manual"],
                                 reason="Check boundary at fixed content")
    final = audit_hypotheses(study, decision, run_dir=tmp_path / "final")
    result, _ = load_audit(final)
    assert result["results"][0]["coverage"] == 1 and result["results"][0]["target_metrics"]["rmse"] == 0
    residual_decision = choose_hypothesis(comparison, run_dir=tmp_path / "residual-decision", audit_ids=[records[1]["id"]],
                                          reason="Inspect the residual on the original boundary")
    residual_final = audit_hypotheses(study, residual_decision, run_dir=tmp_path / "residual-final")
    result, _ = load_audit(residual_final)
    [item] = result["results"]
    assert "target_metrics" not in item and item["native_residual_evidence"]["n_finite"] == 2
    assert item["native_residual_evidence"]["residual_rms"] == 0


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
    schema = {"input_geometry": geometry, "variables": execution, "target": {"unit": "1"}}
    compiled = execution_constraints({"response_checks": [check]}, schema)["response_checks"][0]
    equation = parse_expression("3*x0+5*x1", execution, trainable=False)
    evidence = response_check(equation, execution, {"unit": "1"}, compiled)
    assert evidence["status"] == "pass" and evidence["worst_response"] == pytest.approx(-2.0)
    assert evidence["direction"] == check["direction"]
    with pytest.raises(ValueError, match="original-coordinate"):
        execution_constraints(
            {"response_checks": [{**check, "direction": {"a": 1.0, "b": 0.0, "c": 0.0}}]}, schema
        )
