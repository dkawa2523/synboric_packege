"""Scalar models preserve declared coordinates and reject conflicting quantity maps."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.coordinates import freeze_input_geometry
from ml_platform_symbolic.data import write_json
from ml_platform_symbolic.execution_views import bind_view
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction
from ml_platform_symbolic.model import EQUATION_CHECK_POLICY, _frozen_units
from ml_platform_symbolic.units import UNIT_RESOLVER


def _stored_prediction(path, equation, schema):
    record = bind_view({"id": "declared", "kind": "explicit", "equation": equation,
                        "applicable_schema": _frozen_units(schema, equation)})
    return write_json(path, {"schema_version": 3, "kind": "evaluated_prediction",
                             "record": record, "metadata": {}})


def physical_schema():
    return {"variables": [{"id": "x0", "column": "x", "unit": "m", "coordinate_role": "value"}],
            "target": {"column": "y", "unit": "m", "coordinate_role": "value"},
            "feature_ranges": [[0., 10.]], "public_units": {"x": "cm", "y": "cm"},
            "unit_coordinates": {"unit_resolver": UNIT_RESOLVER, "columns": {
                name: {"source_unit": "cm", "problem_unit": "m", "scale": .01, "offset": 0.,
                       "coordinate_role": "value", "dimension_status": "known"} for name in ("x", "y")}}}


@pytest.mark.parametrize("field,value", [("scale", 2.), ("offset", 1.), ("offset", 1e-300),
                                        ("problem_unit", "s"), ("source_unit", "s"),
                                        ("coordinate_role", "difference")])
def test_current_writer_and_reader_reject_conflicting_frozen_quantity_maps(tmp_path, field, value):
    schema = physical_schema()
    equation = parse_expression("x0", schema["variables"], trainable=False)
    schema["unit_coordinates"]["columns"]["y"][field] = value
    with pytest.raises(ValueError, match="Frozen unit coordinate"):
        save_prediction(tmp_path / "new.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {}))
    assert not (tmp_path / "new.json").exists()
    schema["equation_check_policy"] = EQUATION_CHECK_POLICY
    with pytest.raises(ValueError, match="Frozen unit coordinate"):
        load_prediction(_stored_prediction(tmp_path / "stored-current.json", equation, schema))


def test_current_public_metadata_must_agree_with_its_frozen_conversion(tmp_path):
    schema = physical_schema()
    equation = parse_expression("x0", schema["variables"], trainable=False)
    schema["public_units"]["y"] = "m"
    with pytest.raises(ValueError, match="Frozen unit coordinate"):
        save_prediction(tmp_path / "new.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {}))


@pytest.mark.parametrize("unit", ["1", "m"])
def test_explicit_affine_numeric_calibration_is_preserved_for_any_identity_coordinate(tmp_path, unit):
    schema = {"variables": [{"id": "x0", "column": "x", "unit": unit, "coordinate_role": "value"}],
              "target": {"column": "y", "unit": unit, "coordinate_role": "value"},
              "feature_ranges": [[0., 100.]], "unit_coordinates": {"columns": {
                  "x": {"origin": "calibration", "source_unit": unit, "problem_unit": unit, "scale": 2., "offset": 10.},
                  "y": {"origin": "calibration", "source_unit": unit, "problem_unit": unit, "scale": 4., "offset": 20.}}}}
    equation = parse_expression("x0", schema["variables"], trainable=False)
    current = load_prediction(save_prediction(tmp_path / "calibration.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {})))
    assert current.predict(pd.DataFrame({"x": [3.]})).tolist() == [-1.]
    if unit == "m":
        assert current.predict(pd.DataFrame({"x": [300.]}), units={"x": "cm"}, output_unit="cm").tolist() == [-100.]
    assert current.schema["equation_check_policy"] == EQUATION_CHECK_POLICY


def test_frozen_custom_unit_origins_validate_without_live_definitions(tmp_path, monkeypatch):
    from ml_platform_symbolic.units import ATOMS, Unit

    monkeypatch.setitem(ATOMS, "sensor_x", Unit({"length": 1}, scale_exact=2., offset_exact=10.))
    monkeypatch.setitem(ATOMS, "sensor_y", Unit({"length": 1}, scale_exact=4., offset_exact=20.))
    schema = {"variables": [{"id": "x0", "column": "x", "unit": "m", "coordinate_role": "value"}],
              "target": {"column": "y", "unit": "m", "coordinate_role": "value"},
              "feature_ranges": [[0., 100.]], "unit_coordinates": {"columns": {
                  "x": {"source_unit": "sensor_x", "problem_unit": "m", "scale": 2., "offset": 10., "coordinate_role": "value"},
                  "y": {"source_unit": "sensor_y", "problem_unit": "m", "scale": 4., "offset": 20., "coordinate_role": "value"}}}}
    equation = parse_expression("x0", schema["variables"], trainable=False)
    path = save_prediction(tmp_path / "frozen.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {}))
    monkeypatch.delitem(ATOMS, "sensor_x")
    monkeypatch.delitem(ATOMS, "sensor_y")
    current = load_prediction(path)
    assert current.predict(pd.DataFrame({"x": [3.]})).tolist() == [-1.]


def test_chart_source_variables_own_the_public_unit_conversion(tmp_path):
    source = [{"id": f"x{i}", "column": column, "unit": "m", "domain": [0., 2.], "coordinate_role": None}
              for i, column in enumerate(("a", "b"))]
    config = {"data": {"units": {"a": "m", "b": "m"}, "source_units": {"a": "cm", "b": "cm"}, "coordinate_roles": {}},
              "domain": None, "input_map": {"kind": "affine_chart", "target_columns": ["u", "v"],
                  "target_units": {"u": "m", "v": "m"},
                  "forward": {"matrix": [[.01, .01], [.01, -.01]], "offset": [0., 0.]},
                  "inverse": {"matrix": [[50., 50.], [50., -50.]], "offset": [0., 0.]}}}
    geometry, working = freeze_input_geometry(config, source)
    schema = {"variables": working, "target": {"column": "y", "unit": "m"},
              "input_geometry": geometry, "feature_ranges": [[0., 4.], [-2., 2.]],
              "unit_coordinates": {"columns": {
                  name: {"source_unit": "cm", "problem_unit": "m", "scale": .01, "offset": 0., "dimension_status": "known"}
                  for name in ("a", "b", "y")}}}
    equation = parse_expression("x0", working, trainable=False)
    current = load_prediction(save_prediction(tmp_path / "chart.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {})))
    np.testing.assert_allclose(current.predict(pd.DataFrame({"a": [50.], "b": [25.]})), [75.])
    stale = deepcopy(schema)
    stale["unit_coordinates"]["columns"]["a"]["scale"] = .1
    with pytest.raises(ValueError, match="Frozen unit coordinate"):
        save_prediction(tmp_path / "stale-source.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, stale, {}))


def test_identical_unknown_unit_coordinates_are_not_guessed(tmp_path):
    schema = {"variables": [{"id": "x0", "column": "x", "unit": "unresolved_sensor"}],
              "target": {"column": "y", "unit": "unresolved_sensor"}, "feature_ranges": [[0., 2.]],
              "unit_coordinates": {"columns": {
                  name: {"source_unit": "unresolved_sensor", "problem_unit": "unresolved_sensor", "scale": 1., "offset": 0.,
                         "dimension_status": "unknown"} for name in ("x", "y")}}}
    equation = parse_expression("x0", schema["variables"], trainable=False)
    current = load_prediction(save_prediction(tmp_path / "unknown.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {})))
    assert current.predict(pd.DataFrame({"x": [1.]})).tolist() == [1.]
    assert current.schema["unit_coordinates"]["unit_definitions"]["unresolved_sensor"] is None


def test_numpy_float64_map_coordinates_keep_existing_json_scalar_support(tmp_path):
    schema = physical_schema()
    equation = parse_expression("x0", schema["variables"], trainable=False)
    schema["unit_coordinates"]["columns"]["x"]["scale"] = np.float64(.01)
    schema["unit_coordinates"]["columns"]["y"]["offset"] = np.float64(0.)
    current = load_prediction(save_prediction(tmp_path / "numpy-scalars.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {})))
    assert current.predict(pd.DataFrame({"x": [100.]})).tolist() == [100.]


@pytest.mark.parametrize("alias_in_axis", [True, False])
def test_prediction_rebind_cannot_reinterpret_same_frozen_unit_label(alias_in_axis):
    from ml_platform_symbolic.units import resolve_unit_definitions

    def bound(reference):
        unit = "benchunit" if alias_in_axis else "m"
        schema = {"variables": [{"id": "x0", "column": "x", "unit": unit}],
                  "target": {"column": "y", "unit": unit},
                  "unit_coordinates": {"unit_definitions": resolve_unit_definitions([{
                      "id": f"lab:reading_{reference}", "symbols": ["benchunit"],
                      "reference": reference, "source": f"Declared as coherent with {reference}",
                  }])}}
        parameters = {} if alias_in_axis else {"a": {"value": 1., "trainable": False, "unit": "benchunit"}}
        equation = parse_expression("x0", schema["variables"], trainable=False, parameters=parameters)
        return Prediction.bind({"id": "bound", "kind": "explicit", "equation": equation}, schema, {})

    source, receiver = bound("m"), bound("s")
    with pytest.raises(ValueError, match="Saved and receiving unit definitions disagree"):
        Prediction.bind({"id": "received", "kind": "explicit", "equation": source.equation,
                         "source_schema": source.schema}, receiver.schema, {})


def test_prediction_rebind_allows_public_unit_relabel_with_coherent_working_coordinates():
    source = physical_schema()
    equation = parse_expression("x0", source["variables"], trainable=False)
    prediction = Prediction.bind({"id": "old", "kind": "explicit", "equation": equation}, source, {})
    receiver = {key: value for key, value in source.items() if key not in {"unit_coordinates", "public_units"}}
    received = Prediction.bind({"id": "received", "kind": "explicit", "equation": equation,
                               "source_schema": prediction.schema}, receiver, {})
    np.testing.assert_array_equal(received.predict(pd.DataFrame({"x": [1.]})),
                                  prediction.predict(pd.DataFrame({"x": [100.]}), output_unit="m"))


