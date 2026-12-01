"""Preserve declared quantities and information across input and prediction formats."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import create_study
from ml_platform_symbolic.config import resolve_config
from ml_platform_symbolic.coordinates import freeze_input_geometry, map_input_values, source_input_values
from ml_platform_symbolic.data import prepare, read_json, read_observations, write_json
from ml_platform_symbolic.domains import region_mask
from ml_platform_symbolic.execution_views import bind_view
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction
from ml_platform_symbolic.model import EQUATION_CHECK_POLICY, _frozen_units


def _geometry(*, tolerance=0., full=False):
    columns = ["a", "b", "c"]
    variables = [{"id": f"x{i}", "column": c, "unit": "1", "domain": [0., 1.], "coordinate_role": None}
                 for i, c in enumerate(columns)]
    cfg = {"data": {"units": dict.fromkeys(columns, "1"), "source_units": dict.fromkeys(columns, "1"),
                    "coordinate_roles": {}},
           "domain": {"kind": "affine", "columns": columns,
                      "equalities": {"matrix": [[1., 1., 1.]], "rhs": [1.], "atol": tolerance}},
           "input_map": {"kind": "affine_chart", "target_columns": ["u", "v"],
                         "target_units": {"u": "1", "v": "1"},
                         "forward": {"matrix": [[1., 0., 0.], [0., 1., 0.]], "offset": [0., 0.]},
                         "inverse": {"matrix": [[1., 0.], [0., 1.], [-1., -1.]], "offset": [0., 0., 1.]}}}
    if full:
        cfg["input_map"] = {"kind": "affine_chart", "target_columns": ["u", "v", "w"],
                            "target_units": dict.fromkeys(["u", "v", "w"], "1"),
                            **{name: {"matrix": np.eye(3).tolist(), "offset": [0., 0., 0.]}
                               for name in ("forward", "inverse")}}
    return cfg, variables


def _stored_prediction(path, equation, schema):
    record = bind_view({"id": "declared", "kind": "explicit", "equation": equation,
                        "applicable_schema": _frozen_units(schema, equation)})
    return write_json(path, {"schema_version": 3, "kind": "evaluated_prediction",
                             "record": record, "metadata": {}})


@pytest.mark.parametrize("units,roles", [
    ({"x": "delta_degC", "y": "delta_K"}, {}),
    ({"x": "degC", "y": "K"}, {"x": "difference", "y": "difference"}),
    ({"x": "cm", "y": "cm"}, {"x": "difference", "y": "difference"}),
])
def test_csv_units_resolve_quantity_roles_before_preparation(synthetic_problem, tmp_path, units, roles):
    synthetic_problem["data"].update(units=units, coordinate_roles=roles)
    resolved = resolve_config(synthetic_problem)
    assert resolved["data"]["coordinate_roles"] == {"x": "difference", "y": "difference"}
    refs = prepare(resolved, tmp_path / "prepared")
    saved = read_json(refs["run"])
    assert saved["variables"][0]["coordinate_role"] == saved["target"]["coordinate_role"] == "difference"
    assert saved["config"]["data"]["source_units"] == resolved["data"]["source_units"]


def test_source_difference_unit_cannot_override_a_declared_absolute_quantity(synthetic_problem):
    synthetic_problem["data"].update(units={"x": "delta_degC", "y": "K"},
                                    coordinate_roles={"x": "value"})
    with pytest.raises(ValueError, match="coordinate role conflicts"):
        resolve_config(synthetic_problem)


def test_tolerance_band_is_not_a_lower_dimensional_manifold(synthetic_problem, tmp_path):
    cfg, variables = _geometry(tolerance=.1)
    with pytest.raises(ValueError, match="not a chart"):
        freeze_input_geometry(cfg, variables)
    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    frame["a"], frame["b"] = .2, .3
    frame["c"] = np.resize([.45, .55], len(frame))
    frame["y"] = frame.c
    frame.to_csv(synthetic_problem["data"]["local_path"], index=False)
    synthetic_problem.update(domain=cfg["domain"], input_map=cfg["input_map"])
    synthetic_problem["data"].update(feature_columns=["a", "b", "c"], units=dict.fromkeys(["a", "b", "c", "y"], "1"))
    with pytest.raises(ValueError, match="not a chart"):
        create_study({"problem": synthetic_problem, "sources": [{"manual": {"id": "c", "expression": "1-u-v"}}]},
                     run_dir=tmp_path / "study")


@pytest.mark.parametrize("tolerance,full,X", [
    (0., False, [[.2, .3, .5], [.5, .25, .25]]),
    (.1, True, [[.2, .3, .45], [.2, .3, .55]]),
])
def test_valid_exact_and_full_band_charts_preserve_observations(tolerance, full, X):
    cfg, variables = _geometry(tolerance=tolerance, full=full)
    geometry, _ = freeze_input_geometry(cfg, variables)
    X = np.asarray(X)
    np.testing.assert_allclose(source_input_values(map_input_values(X, geometry), geometry), X, rtol=0, atol=1e-15)


def test_only_exact_rows_can_reduce_the_chart_dimension():
    cfg, variables = _geometry()
    cfg["domain"]["equalities"] = {"matrix": [[1., 1., 0.], [0., 0., 1.]], "rhs": [1., 0.], "atol": [0., .1]}
    cfg["input_map"].update(forward={"matrix": [[1., 0., 0.], [0., 0., 1.]], "offset": [0., 0.]},
                            inverse={"matrix": [[1., 0.], [-1., 0.], [0., 1.]], "offset": [0., 1., 0.]})
    geometry, _ = freeze_input_geometry(cfg, variables)
    X = np.array([[.2, .8, .05], [.4, .6, .08]])
    np.testing.assert_allclose(source_input_values(map_input_values(X, geometry), geometry), X, rtol=0, atol=1e-15)


def test_chart_inverse_check_does_not_borrow_another_axis_scale():
    cfg, variables = _geometry(full=True)
    cfg["domain"] = None
    cfg["input_map"]["forward"]["matrix"][0][0] = 1e16
    cfg["input_map"]["inverse"]["matrix"][0][0] = 1e-16
    freeze_input_geometry(cfg, variables)
    cfg["input_map"]["inverse"]["matrix"][1][1] = .1
    with pytest.raises(ValueError, match="not a chart"):
        freeze_input_geometry(cfg, variables)


def test_chart_identity_with_unresolvable_cancellation_is_not_certified():
    cfg, variables = _geometry(full=True)
    cfg["domain"] = None
    cfg["input_map"]["forward"]["matrix"] = [[1e16, 1e16, 0.], [0., 1., 0.], [0., 0., 1.]]
    cfg["input_map"]["inverse"]["matrix"] = [[1e-16, -1. + 1e-15, 0.], [0., 1., 0.], [0., 0., 1.]]
    with pytest.raises(ValueError, match="numerically unresolved"):
        freeze_input_geometry(cfg, variables)


def _difference_geometry(rhs=0., *, scale=1.):
    columns = ["x", "z"]
    source = [{"id": f"x{i}", "column": column, "unit": "1", "domain": None, "coordinate_role": None}
              for i, column in enumerate(columns)]
    cfg = {"data": {"units": dict.fromkeys(columns, "1"), "source_units": dict.fromkeys(columns, "1"),
                    "coordinate_roles": {}},
           "domain": {"kind": "affine", "columns": columns,
                      "equalities": {"matrix": [[1., -1.]], "rhs": [rhs], "atol": 0.}},
           "input_map": {"kind": "affine_chart", "target_columns": ["u"], "target_units": {"u": "1"},
                         "forward": {"matrix": [[0., scale]], "offset": [0.]},
                         "inverse": {"matrix": [[1/scale], [1/scale]], "offset": [rhs, 0.]}}}
    return cfg, *freeze_input_geometry(cfg, source)


@pytest.mark.parametrize("rhs,point", [
    (0., [1e16, 1e16+2]),
    (1e16, [1., -1e16]),
])
def test_dimension_reduction_rejects_observation_loss_before_study_and_after_reload(
    synthetic_problem, tmp_path, rhs, point,
):
    cfg, geometry, variables = _difference_geometry(rhs)
    X = np.asarray([point])
    # Numerical membership alone cannot establish information preservation.
    assert region_mask(X, geometry["domain"]).tolist() == [True]
    with pytest.raises(ValueError, match="cannot preserve"):
        map_input_values(X, geometry)
    assert np.isnan(map_input_values(X, geometry, allow_invalid=True)).all()

    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    frame["x"], frame["z"] = point
    frame.to_csv(synthetic_problem["data"]["local_path"], index=False)
    synthetic_problem["data"].update(feature_columns=["x", "z"], units=dict.fromkeys(["x", "z", "y"], "1"))
    synthetic_problem.update(domain=cfg["domain"], input_map=cfg["input_map"])
    # The exact CSV points violate x-z=rhs before fitting a chart or a Study.
    with pytest.raises(ValueError, match="outside declared domain.*r0"):
        create_study({"problem": synthetic_problem, "sources": [{"manual": {"id": "fixed", "expression": "0"}}]},
                     run_dir=tmp_path / "study")

    equation = parse_expression("0", variables, trainable=False)
    schema = {"variables": variables, "target": {"column": "y", "unit": "1"}, "input_geometry": geometry,
              "feature_ranges": [[-1e16, 1e16]]}
    model = load_prediction(save_prediction(tmp_path / "model.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {"purpose": "geometry boundary regression"})))
    incoming = pd.DataFrame(X, columns=["x", "z"])
    with pytest.raises(ValueError):
        model.predict(incoming)
    row, = model.evaluate_rows(incoming).to_dict("records")
    assert not row["valid"] and row["invalid_reason"] and np.isnan(row["prediction"])


def test_reduced_chart_detects_underflow_and_preserves_representable_scaled_points():
    _, geometry, _ = _difference_geometry(scale=1e-308)
    with pytest.raises(ValueError, match="cannot preserve"):
        map_input_values(np.array([[1e-308, 1e-308]]), geometry)
    _, geometry, _ = _difference_geometry(scale=2.**-20)
    X = np.array([[2.**-100, 2.**-100], [2.**100, 2.**100]])
    assert np.array_equal(source_input_values(map_input_values(X, geometry), geometry), X)


def test_full_dimension_chart_keeps_ordinary_float_rounding():
    cfg, source = _geometry(full=True)
    cfg["domain"] = None
    cfg["input_map"]["forward"]["matrix"][0][0] = 10.
    cfg["input_map"]["inverse"]["matrix"][0][0] = .1
    geometry, _ = freeze_input_geometry(cfg, source)
    X = np.array([[.3, .2, .1]])
    mapped = map_input_values(X, geometry)
    assert mapped[0, 0] == 3.
    assert source_input_values(mapped, geometry)[0, 0] != X[0, 0]


def test_observation_reader_round_trips_source_float_values_and_literal_ids(tmp_path):
    path = tmp_path / "precise.csv"
    path.write_text("sample_id,x\n0001,0.30000000000000004\n", encoding="utf-8")
    frame = read_observations(path)
    assert frame.sample_id.tolist() == ["0001"]
    assert frame.x[0] == 0.30000000000000004


@pytest.mark.parametrize("corruption", ["inverse", "target_units", "source_order"])
def test_current_scalar_writer_and_reader_share_frozen_geometry_checks(tmp_path, corruption):
    cfg, source = _geometry()
    geometry, variables = freeze_input_geometry(cfg, source)
    schema = {"variables": variables, "target": {"column": "y", "unit": "1"},
              "input_geometry": geometry, "feature_ranges": [[0., 1.]] * 2,
              "equation_check_policy": EQUATION_CHECK_POLICY}
    equation = parse_expression("x0", variables, trainable=False)
    if corruption == "inverse":
        schema["input_geometry"]["map"]["inverse"]["matrix"][0][0] = 0.
    elif corruption == "target_units":
        schema["input_geometry"]["map"]["target_units"]["u"] = "m"
    else:
        schema["input_geometry"]["map"]["source_columns"] = ["b", "a", "c"]
    with pytest.raises(ValueError):
        save_prediction(tmp_path / "new.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {}))
    with pytest.raises(ValueError):
        load_prediction(_stored_prediction(tmp_path / "stored.json", equation, schema))


def _record(kind, equation, variables, target):
    record = {"id": "law", "kind": kind, "variables": variables, "target": target}
    if kind == "explicit":
        record["equation"] = equation
    elif kind == "ensemble":
        record["members"] = [{"equation": equation, "weight": 1.}]
    else:
        record["predictor"] = equation
        record["residual"] = parse_expression("target-x0", [*variables, {"id": "target", **target}], trainable=False)
    return record


@pytest.mark.parametrize("kind", ["explicit", "ensemble", "implicit"])
@pytest.mark.parametrize("corruption", ["unit", "scale", "role"])
def test_every_current_prediction_format_rejects_known_quantity_conflicts(tmp_path, kind, corruption):
    variables = [{"id": "x0", "column": "x", "unit": "m", "coordinate_role": "difference"}]
    target = {"column": "y", "unit": "m", "coordinate_role": "difference"}
    equation = parse_expression("x0", variables, trainable=False)
    schema = {"variables": variables, "target": target}
    if corruption == "unit":
        schema["target"]["unit"] = "s"
    elif corruption == "role":
        schema["target"]["coordinate_role"] = "value"
    else:
        schema["unit_coordinates"] = {"columns": {"x": {"source_unit": "cm", "problem_unit": "m", "scale": 1.,
                                                        "offset": 0., "coordinate_role": "difference"}}}
    record = _record(kind, equation, variables, target)
    with pytest.raises(ValueError, match="unit-coordinate mismatch|Frozen unit coordinate"):
        save_prediction(tmp_path / "new.json", Prediction.bind(record, schema, {}))
    schema = _frozen_units({**schema, "equation_check_policy": EQUATION_CHECK_POLICY}, equation)
    record = bind_view({**record, "applicable_schema": schema})
    write_json(tmp_path / "stored.json", {"schema_version": 3, "kind": "evaluated_prediction",
                                         "record": record, "metadata": {}})
    with pytest.raises(ValueError, match="unit-coordinate mismatch|Frozen unit coordinate"):
        load_prediction(tmp_path / "stored.json")


@pytest.mark.parametrize("kind", ["explicit", "ensemble", "implicit"])
def test_prediction_unit_conversion_roundtrips_in_different_native_output_structures(tmp_path, kind):
    variables = [{"id": "x0", "column": "charge", "unit": "C"}]
    target = {"column": "voltage", "unit": "V"}
    parameters = {"inverse_capacitance": {"value": 3., "unit": "V/C", "trainable": False}}
    equation = parse_expression("inverse_capacitance*x0", variables, parameters=parameters, trainable=False)
    schema = {"variables": variables, "target": target, "unit_coordinates": {"columns": {
        "charge": {"source_unit": "mC", "problem_unit": "C", "scale": .001, "offset": 0., "dimension_status": "known"},
        "voltage": {"source_unit": "mV", "problem_unit": "V", "scale": .001, "offset": 0., "dimension_status": "known"}}}}
    record = _record(kind, equation, variables, target)
    if kind == "implicit":
        record["residual"] = parse_expression("target-inverse_capacitance*x0", [*variables, {"id": "target", **target}],
                                              parameters=parameters, trainable=False)
    model = load_prediction(save_prediction(tmp_path / "prediction.json", Prediction.bind(record, schema, {})))
    frame = pd.DataFrame({"charge": [1., 2.]})
    np.testing.assert_array_equal(model.predict(frame), [3., 6.])
    np.testing.assert_array_equal(model.predict(frame, units={"charge": "C"}, output_unit="V"), [3., 6.])
    assert model.schema["equation_check_policy"] == EQUATION_CHECK_POLICY


def test_prediction_execution_schema_cannot_reinterpret_a_bound_column_order(tmp_path):
    variables = [{"id": f"x{i}", "column": c, "unit": "m"} for i, c in enumerate(["a", "b"])]
    target = {"column": "y", "unit": "m"}
    equation = parse_expression("x0-x1", variables, trainable=False)
    record = _record("explicit", equation, variables, target)
    schema = {"variables": deepcopy(variables), "target": target}
    schema["variables"][0]["column"], schema["variables"][1]["column"] = "b", "a"
    with pytest.raises(ValueError, match="bound input/target order"):
        save_prediction(tmp_path / "reinterpreted.json", Prediction.bind(record, schema, {}))


@pytest.mark.parametrize("restriction", ["input", "target", "geometry", "execution"])
def test_bound_prediction_keeps_source_applicability_through_direct_save(tmp_path, restriction):
    variables = [{"id": "x0", "column": "x", "unit": "1", "domain": [0., 1.] if restriction == "input" else None}]
    target = {"column": "y", "unit": "1", "domain": [0., 1.] if restriction == "target" else None}
    equation = parse_expression("x0", variables, trainable=False)
    record = _record("explicit", equation, variables, target)
    declaration = {"variables": deepcopy(variables), "target": deepcopy(target)}
    if restriction == "input":
        declaration["variables"][0]["domain"] = [0., 2.]
    elif restriction == "target":
        declaration["target"]["domain"] = [0., 2.]
    elif restriction == "execution":
        record["execution_domain"] = {"kind": "box", "columns": ["x"], "bounds": [[0., 1.]]}
        declaration["execution_domain"] = {"kind": "box", "columns": ["x"], "bounds": [[0., 2.]]}
    else:
        cfg = {"data": {"source_units": {"x": "1"}, "units": {"x": "1"}, "coordinate_roles": {}},
               "domain": {"kind": "box", "bounds": [[0., 1.]]}, "input_map": None}
        record["input_geometry"], _ = freeze_input_geometry(cfg, variables)
        cfg["domain"]["bounds"] = [[0., 2.]]
        declaration["input_geometry"], _ = freeze_input_geometry(cfg, variables)
    point = Prediction.bind(record, declaration)
    path = save_prediction(tmp_path / "prediction.json", point)
    saved = read_json(path)
    assert saved["schema_version"] == 3 and "schema" not in saved
    model = load_prediction(path)
    np.testing.assert_array_equal(model.predict(pd.DataFrame({"x": [.25, .75]})), [.25, .75])
    values, valid = model.evaluate(pd.DataFrame({"x": [.5, 1.5]}))
    np.testing.assert_array_equal(valid, [True, False])
    assert values[0] == .5 and np.isnan(values[1])
    for saved_point in (point, model):
        working, working_valid = saved_point.evaluate_working(np.array([[.5], [1.5]]))
        np.testing.assert_array_equal(working, [.5, 1.5])
        np.testing.assert_array_equal(working_valid, [True, False])
    with pytest.raises(ValueError):
        model.predict(pd.DataFrame({"x": [.5, 1.5]}))
    # A copied display schema cannot mutate or redeclare the bound subject.
    changed = model.schema
    changed["target"]["domain"] = [0., 10.]
    with pytest.raises(ValueError, match="cannot be redeclared"):
        Prediction.bind(model.record, changed)
    corrupted = deepcopy(model.record)
    corrupted["applicable_schema"]["target"]["domain"] = [0., 10.]
    with pytest.raises(ValueError, match="Frozen relation"):
        Prediction(corrupted, {})


def test_current_prediction_reader_rejects_two_execution_schemas(tmp_path):
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    record = _record("explicit", parse_expression("x0", variables, trainable=False), variables,
                     {"column": "y", "unit": "1"})
    model = Prediction.bind(record, {"variables": variables, "target": record["target"]})
    path = save_prediction(tmp_path / "point.json", model)
    item = read_json(path)
    item["schema"] = model.schema
    write_json(path, item)
    with pytest.raises(ValueError, match="second execution schema"):
        load_prediction(path)


@pytest.mark.parametrize("domain", [
    [], 1, {"kind": "intersection", "columns": ["x"]},
    {"kind": "intersection", "columns": ["x"], "regions": []},
    {"kind": "intersection", "columns": ["x"], "regions": [None]},
    {"kind": "box", "columns": ["different"], "bounds": [[0, 1]]},
    {"kind": "pullback", "columns": ["x"]},
])
def test_prediction_rejects_malformed_independent_execution_domain(domain):
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    equation = parse_expression("x0", variables, trainable=False)
    with pytest.raises(ValueError, match="Execution.domain"):
        Prediction.bind({"id": "law", "kind": "explicit", "equation": equation},
                        {"variables": variables, "target": {"column": "y", "unit": "1"},
                         "execution_domain": domain})


def test_saved_prediction_reimports_without_reinterpreting_its_coordinates(synthetic_problem, tmp_path):
    from ml_platform_symbolic.equation_evaluation import create_study, load_study


    cfg = deepcopy(synthetic_problem)
    study = create_study({"problem": cfg, "sources": [{"manual": {"id": "law", "expression": "x"}}]},
                         run_dir=tmp_path / "original")
    context, records, rows, arrays = load_study(study)
    saved = save_prediction(tmp_path / "point.json", Prediction(records[0], {}))
    before = saved.read_bytes()
    other = create_study({"prepared_run": context["prepared"]["run"], "sources": [{"bundle": str(saved)}]},
                         run_dir=tmp_path / "reimported")
    _, imported, compared, replay = load_study(other)
    assert compared[0]["eligible"] == rows[0]["eligible"]
    assert imported[0]["equation"] == records[0]["equation"]
    assert imported[0]["applicable_schema"] == records[0]["applicable_schema"]
    assert imported[0]["subject"] != records[0]["subject"]  # New named import, same numerical meaning.
    for partition in ("train", "selection"):
        for suffix in ("prediction", "valid"):
            key = f"c0_{partition}_{suffix}"
            assert replay[key].tobytes() == arrays[key].tobytes()
    assert saved.read_bytes() == before


def test_independent_execution_domain_survives_study_import_and_detached_resave(synthetic_problem, tmp_path):
    from ml_platform_symbolic.equation_evaluation import load_study

    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    target = {"column": "y", "unit": "1"}
    equation = parse_expression("x0", variables, trainable=False)
    restriction = {"kind": "box", "columns": ["x"], "bounds": [[.9, 2.2]]}
    point = Prediction.bind({"id": "restricted", "kind": "explicit", "equation": equation,
                            "source_constraints": {}},
                           {"variables": variables, "target": target, "execution_domain": restriction})
    assert point.schema["input_geometry"] is None
    source_path = save_prediction(tmp_path / "source.json", point)
    source_bytes = source_path.read_bytes()
    study = create_study({"problem": synthetic_problem, "sources": [{"bundle": str(source_path)}]},
                         run_dir=tmp_path / "study")
    _, records, _, arrays = load_study(study)
    assert records[0]["equation"] == equation
    # The identity's raw values and the explicitly declared interval provide
    # the oracle independently of the source/imported executor's own masks.
    for partition in ("train", "selection"):
        x = arrays[partition + "_X"][:, 0]
        np.testing.assert_array_equal(arrays[f"c0_{partition}_prediction"], x)
        np.testing.assert_array_equal(arrays[f"c0_{partition}_valid"], (x >= .9) & (x <= 2.2))
    received = tmp_path / "received"
    received.mkdir()
    resaved = save_prediction(received / "prediction.json", Prediction(records[0], {}))
    assert source_path.read_bytes() == source_bytes
    source_path.rename(tmp_path / "source-hidden.json")
    study.rename(tmp_path / "study-hidden")
    Path(synthetic_problem["data"]["local_path"]).rename(tmp_path / "observations-hidden.csv")
    Path(synthetic_problem["split"]["file"]).rename(tmp_path / "split-hidden.csv")
    detached = load_prediction(resaved)
    x = np.array([.5, .9, 1.5, 2.2, 2.5])
    expected = np.array([False, True, True, True, False])
    working, valid = detached.evaluate_working(x[:, None])
    np.testing.assert_array_equal(working, x)
    np.testing.assert_array_equal(valid, expected)
    public, valid = detached.evaluate(pd.DataFrame({"x": x}))
    np.testing.assert_array_equal(valid, expected)
    np.testing.assert_array_equal(public[valid], x[valid])
    assert np.isnan(public[~valid]).all()
    with pytest.raises(ValueError):
        detached.predict(pd.DataFrame({"x": x}))
    widened = detached.schema
    widened["execution_domain"] = None
    with pytest.raises(ValueError, match="cannot be redeclared"):
        Prediction.bind(detached.record, widened)


@pytest.mark.parametrize("column,scale,offset", [("x", 2., 0.), ("x", 1., .5), ("y", 2., 0.), ("y", 1., .5)])
def test_saved_bundle_rejects_reassigned_explicit_calibration_before_evaluation(
    synthetic_problem, tmp_path, monkeypatch, column, scale, offset,
):
    from ml_platform_symbolic.equation_evaluation import api

    variables = [{"id": "x0", "column": "x", "unit": "1", "coordinate_role": "value"}]
    target = {"column": "y", "unit": "1", "coordinate_role": "value"}
    equation = parse_expression("x0", variables, trainable=False)
    maps = {name: {"origin": "unit", "source_unit": "1", "problem_unit": "1", "scale": 1., "offset": 0.}
            for name in ("x", "y")}
    maps[column].update(origin="calibration", scale=scale, offset=offset)
    schema = {"variables": variables, "target": target, "unit_coordinates": {"columns": maps}}
    bundle = save_prediction(tmp_path / "calibrated.json", Prediction.bind(
        {"id": "calibrated", "kind": "explicit", "equation": equation}, schema))
    saved = bundle.read_bytes()
    original = load_prediction(bundle)
    expected = (2 * maps["x"]["scale"] + maps["x"]["offset"] - maps["y"]["offset"]) / maps["y"]["scale"]
    assert original.predict(pd.DataFrame({"x": [2.]}))[0] == expected
    assert expected != 2.  # The uncalibrated Study would change this prediction.
    synthetic_problem["data"]["coordinate_roles"] = {"x": "value", "y": "value"}
    monkeypatch.setattr(api, "_numerical", lambda *args: pytest.fail("A changed frozen calibration reached evaluation"))
    with pytest.raises(ValueError, match="Frozen source numeric coordinate map differs"):
        create_study({"problem": synthetic_problem, "sources": [{"bundle": str(bundle)}]},
                     run_dir=tmp_path / "reinterpreted")
    assert bundle.read_bytes() == saved


@pytest.mark.parametrize("new_unit", ["cm", "m"])
def test_saved_prediction_allows_new_directory_and_ordinary_public_unit_conversion_with_domain_intersection(
    synthetic_problem, tmp_path, new_unit,
):
    from ml_platform_symbolic.equation_evaluation import load_study

    config = deepcopy(synthetic_problem)
    config["data"].update(units={"x": "cm", "y": "cm"}, domain={"x": [.5, 3.]})
    study = create_study({"problem": config, "sources": [
        {"manual": {"id": "identity", "expression": "x"}},
    ]}, run_dir=tmp_path / "original")
    _, original, _, arrays = load_study(study)
    bundle = save_prediction(tmp_path / "physical.json", Prediction(original[0], {}))
    before = bundle.read_bytes()
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    table, split = relocated / "observations.csv", relocated / "split.csv"
    if new_unit == "cm":
        table.write_bytes(Path(config["data"]["local_path"]).read_bytes())
    else:
        frame = read_observations(config["data"]["local_path"])
        frame[["x", "y"]] /= 100.
        frame.to_csv(table, index=False)
    split.write_bytes(Path(config["split"]["file"]).read_bytes())
    config["data"].update(local_path=str(table), units={"x": new_unit, "y": new_unit},
                          domain={"x": [0., 4. if new_unit == "cm" else .04]})
    config["split"]["file"] = str(split)
    replayed = create_study({"problem": config, "sources": [{"bundle": str(bundle)}]},
                            run_dir=relocated / "study")
    context, records, _, replay = load_study(replayed)
    expected = load_prediction(bundle)
    for partition in ("train", "selection"):
        frame = pd.DataFrame({"x": replay[partition + "_X"][:, 0]})
        values, valid = expected.evaluate(frame, units={"x": "m"}, output_unit="m")
        np.testing.assert_array_equal(replay[f"c0_{partition}_prediction"], values)
        np.testing.assert_array_equal(replay[f"c0_{partition}_valid"], valid)
        if new_unit == "cm":
            np.testing.assert_array_equal(replay[f"c0_{partition}_prediction"], arrays[f"c0_{partition}_prediction"])
    geometry = records[0]["applicable_schema"]["input_geometry"]
    assert geometry["domain"]["kind"] == "intersection"
    assert original[0]["applicable_schema"]["input_geometry"]["domain"] in geometry["domain"]["regions"]
    imported = Prediction(records[0], {})
    outside = .035 if new_unit == "m" else 3.5
    assert imported.evaluate(pd.DataFrame({"x": [outside]}))[1].tolist() == [False]
    assert Path(context["prepared"]["run"]).is_relative_to(relocated)
    assert bundle.read_bytes() == before
