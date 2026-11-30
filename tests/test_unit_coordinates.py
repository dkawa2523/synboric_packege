"""Scientific coordinate regressions: values, domains, immutable coefficients and signal."""
from copy import deepcopy
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.config import resolve_config
from ml_platform_symbolic.constraints import check_constraints, dimensions, equation_unit
from ml_platform_symbolic.data import digest, load_partition, prepare, read_json, write_json
from ml_platform_symbolic.engines.base import DiscoveryRequest, checked_candidate
from ml_platform_symbolic.expressions import evaluate, inspect_equation, parse_expression
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction
from ml_platform_symbolic.implicit import ImplicitRelation
from ml_platform_symbolic.model import predict_csv
from ml_platform_symbolic.parameters import with_parameters
from ml_platform_symbolic.problem import constraint_limits
from ml_platform_symbolic.units import (
    apply_coordinate,
    canonical_unit,
    conversion,
    quantity_conversion,
    unit_dimensions,
    unit_spec,
)


@pytest.mark.parametrize(
    "label,alias", [("m/s2", "(m/s2)"), ("kg/m3", "(kg/m3)"), ("rad/s", "(rad/s)"), ("m^(1/3)", "(m**(1/3))")]
)
def test_aliases_compose_at_all_depths(label, alias):
    assert unit_spec(label) == unit_spec(alias)
    assert unit_dimensions(f"({label})/({alias})") == (0,) * 7


def test_standard_value_difference_and_angle_coordinates():
    assert apply_coordinate(1, *quantity_conversion("day", "s", "value")) == 86400
    assert apply_coordinate(1, *quantity_conversion("MPa", "Pa", "value")) == 1e6
    assert apply_coordinate(0, *quantity_conversion("degC", "K", "value")) == 273.15
    assert apply_coordinate(2, *quantity_conversion("degC", "K", "difference")) == 2
    assert apply_coordinate(2, *quantity_conversion("K", "delta_degC", "difference")) == 2
    assert np.sin(apply_coordinate(90, *quantity_conversion("deg", "rad", "value"))) == pytest.approx(1)
    assert apply_coordinate(1, *quantity_conversion("cm^(1/3)", "m^(1/3)", "value")) == pytest.approx(0.01 ** (1 / 3))
    with pytest.raises(ValueError, match="quantity"):
        conversion("Hz", "rad/s")
    assert canonical_unit("degC") == "K"
    assert canonical_unit("Hz") == "Hz"
    assert unit_dimensions(None) is None
    assert unit_dimensions("1") == (0,) * 7


def test_fixed_scalar_exponents_not_free_fitted_values():
    variables = [{"id": "x0", "column": "length", "unit": "m"}]
    equation = parse_expression("x0**(1/3)", variables, trainable=False)
    assert dimensions(equation, variables, {"unit": "m^(1/3)"})[0] == "pass"
    assert unit_dimensions("m^(1/3)")[0] == Fraction(1, 3)
    # Runtime remains ordinary fractional power: no conversion into signed cbrt.
    assert np.isnan(evaluate(equation, np.array([[-8.0]]), variables)[0])
    for trainable, expected in [(False, "pass"), (True, "unknown")]:
        eq = parse_expression(
            "x0**n",
            variables,
            parameters={"n": {"value": 2, "trainable": trainable, "bounds": [1, 3], "unit": "1"}},
            trainable=False,
        )
        assert dimensions(eq, variables, {"unit": "m^2"})[0] == expected


def test_mixed_scale_and_degrees_do_not_pass_dimension_only_typing():
    variables = [{"id": "x0", "unit": "MPa"}, {"id": "x1", "unit": "Pa"}]
    equation = parse_expression("x0+x1", variables, trainable=False)
    assert dimensions(equation, variables, {"unit": "MPa"})[0] == "fail"
    frequencies = [{"id": "x0", "unit": "Hz"}, {"id": "x1", "unit": "rad/s"}]
    mixed = parse_expression("x0+x1", frequencies, trainable=False)
    assert dimensions(mixed, frequencies, {"unit": "Hz"})[0] == "fail"
    angle = [{"id": "x0", "unit": "deg"}]
    assert dimensions(parse_expression("sin(x0)", angle, trainable=False), angle, {"unit": "1"})[0] == "fail"
    assert (
        dimensions(
            parse_expression("asin(x0)", [{"id": "x0", "unit": "1"}], trainable=False),
            [{"id": "x0", "unit": "1"}],
            {"unit": "deg"},
        )[0]
        == "fail"
    )


@pytest.mark.parametrize("text", ["x0+x1", "x1+x0", "2*(x0+x1)"])
def test_unresolved_quantity_kind_stays_unknown_through_required_checks_and_reload(tmp_path, text):
    variables = [{"id": "x0", "column": "angular_rate", "unit": "rad/s"},
                 {"id": "x1", "column": "rate", "unit": "1/s"}]
    target = {"column": "response", "unit": "1/s"}
    equation = parse_expression(text, variables, trainable=False)
    before = deepcopy(equation)
    X = np.array([[1., 2.], [-3., 4.]])
    expected = evaluate(equation, X, variables)
    inferred, errors = equation_unit(equation, variables)
    assert not errors and not inferred.kind_known
    status, reasons = dimensions(equation, variables, target)
    assert status == "unknown" and "Quantity kind" in reasons[0]
    checks = check_constraints(equation, variables, target, ["add", "mul"],
                               {"max_nodes": 20, "require_units": True}, include_response=False)
    unit_check = next(row for row in checks if row["name"] == "units")
    assert unit_check["required"] and unit_check["status"] == "unknown"
    schema = {"variables": variables, "target": target, "feature_ranges": [[-5, 5], [-5, 5]]}
    restored = load_prediction(save_prediction(tmp_path / "mixed.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {})))
    assert equation == before == restored.equation
    frame = pd.DataFrame(X, columns=[v["column"] for v in variables])
    np.testing.assert_array_equal(restored.predict(frame), expected)
    assert dimensions(restored.equation, restored.schema["variables"], restored.schema["target"])[0] == "unknown"
    assert all(definition.get("coordinate_role") is None for definition in [*restored.schema["variables"], restored.schema["target"]])


@pytest.mark.parametrize("text", ["sin(x0+x1)", "exp(x0+x1)", "(x0+x1)**0"])
def test_known_function_output_does_not_erase_unresolved_argument_kind(text):
    variables = [{"id": "x0", "unit": "rad"}, {"id": "x1", "unit": "1"}]
    equation = parse_expression(text, variables, trainable=False)
    assert dimensions(equation, variables, {"unit": "1"})[0] == "unknown"
    for label in ("rad", "1"):
        known = [{"id": "x0", "unit": label}, {"id": "x1", "unit": label}]
        assert dimensions(equation, known, {"unit": "1"})[0] == "pass"


def test_mixed_quantity_kind_is_ineligible_in_a_new_study(tmp_path):
    from ml_platform_symbolic import create_study
    from ml_platform_symbolic.equation_evaluation.api import open_study_evidence

    frame = pd.DataFrame({"sample_id": [f"r{i}" for i in range(9)],
                          "angular_rate": np.arange(9.) + 1, "rate": np.arange(9.) + 2,
                          "y": 2 * np.arange(9.) + 3})
    table, split = tmp_path / "observations.csv", tmp_path / "split.csv"
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train"] * 3 + ["selection"] * 3 + ["final"] * 3).to_csv(split, index=False)
    config = resolve_config({'data': {'local_path': str(table), 'feature_columns': ['angular_rate', 'rate'], 'target_column': 'y', 'units': {'angular_rate': 'rad/s', 'rate': '1/s', 'y': '1/s'}}, 'split': {'file': str(split)}, 'search': {'engines': ['linear']}, 'requirements': {'max_nodes': 20, 'require_units': True}})
    refs = prepare(config, tmp_path / "prepare")
    study = create_study({"prepared_run": refs["run"],
                          "sources": [{"manual": {"id": "mixed", "expression": "angular_rate+rate"}}]},
                         run_dir=tmp_path / "study")
    with open_study_evidence(study) as (_, _, rows, arrays):
        assert not rows[0]["requirements_eligible"]
        assert rows[0]["metrics"]["selection"]["rmse"] == 0
        assert np.isfinite(arrays["c0_selection_prediction"]).all()


def test_ties_require_identical_unit_coordinates_and_immutable_sources():
    p = {
        "a": {"value": 2.0, "trainable": True, "bounds": [1, 3], "unit": "m"},
        "b": {"value": 2.0, "trainable": False, "bounds": [1, 2.5], "unit": "s", "tied_to": "a"},
    }
    bad = {"schema_version": 3, "ast": {"param": "b"}, "parameters": p}
    with pytest.raises(ValueError, match="identical"):
        inspect_equation(bad, [])
    p["b"]["unit"] = "m"
    before = deepcopy(bad)
    changed = with_parameters(bad, ["a"], [2.25])
    assert changed["parameters"]["b"]["value"] == 2.25
    assert bad == before
    p["b"]["unit"] = "cm"
    with pytest.raises(ValueError, match="identical"):
        inspect_equation(bad, [])


def test_offset_dominated_fidelity_rejects_lost_signal():
    X = np.linspace(0, 1, 20)[:, None]
    variables = [{"id": "x0", "column": "x", "unit": "1", "domain": [0, 1]}]
    request = DiscoveryRequest(X, 1e9 + X[:, 0], np.arange(20), variables, {"unit": "1"}, ["add"], {}, 0, {})
    bad = parse_expression("1000000000", variables, trainable=False)
    with pytest.raises(ValueError, match="signal-scaled"):
        checked_candidate("test", 0, bad, request, lambda x: 1e9 + x[:, 0])
    good = parse_expression("1000000000+x0", variables, trainable=False)
    assert checked_candidate("test", 0, good, request, lambda x: 1e9 + x[:, 0]).native_check["passed"]
    from ml_platform_symbolic.numerical_fidelity import compare_predictions

    result = compare_predictions(np.array([1e15, 1e15 + 1]), np.array([1e15, 1e15 + 1]), scale=0.5)
    assert not result["passed"] and result["resolution_limited"]


@pytest.mark.parametrize("factor", [1e-200, 1e-20, 1.0, 1e20, 1e200])
def test_signal_fidelity_is_scale_metamorphic_without_physical_floor(factor):
    from ml_platform_symbolic.numerical_fidelity import signal_scale

    X = np.linspace(0.1, 1, 20)[:, None]
    variables = [{"id": "x0", "column": "x", "unit": "1", "domain": [0.1, 1]}]
    request = DiscoveryRequest(X, factor * X[:, 0], np.arange(20), variables, {"unit": "1"}, ["mul"], {}, 0, {})
    wrong = parse_expression("0", variables, trainable=False)
    with pytest.raises(ValueError, match="signal-scaled"):
        checked_candidate("test", 0, wrong, request, lambda x: factor * x[:, 0])
    good = parse_expression(
        "a*x0",
        variables,
        trainable=False,
        parameters={"a": {"value": factor, "trainable": False, "bounds": [factor, factor], "unit": "1"}},
    )
    assert checked_candidate("test", 0, good, request, lambda x: factor * x[:, 0]).native_check["passed"]
    assert signal_scale(request.y) / factor == pytest.approx(np.std(X[:, 0]))


def test_csv_units_freeze_before_split_and_roundtrip_prediction(synthetic_problem, tmp_path):
    cfg = deepcopy(synthetic_problem)
    frame = pd.read_csv(cfg["data"]["local_path"])
    frame["x"] = np.linspace(0, 1, len(frame))  # days
    frame["y"] = 2 * frame["x"]  # metres, velocity2m/day
    frame.to_csv(tmp_path / "days.csv", index=False)
    cfg["data"].update(
        local_path=str(tmp_path / "days.csv"), units={"x": "day", "y": "m"}, domain={"x": [0, 1], "y": [0, 2]}
    )
    cfg["requirements"]["required_responses"].update(
        points=[{"x": 0.5}],
        bounds=[0, 2],
        checks=[
            {"feature": "x", "order": 1, "sign": 1, "step": 0.1, "tolerance": 0.01, "points": [{"x": 0.5}]}
        ],
    )
    resolved = resolve_config(cfg)
    assert resolved["data"]["units"] == {"x": "s", "y": "m"}
    assert resolved["data"]["domain"]["x"] == [0, 86400]
    refs = prepare(resolved, tmp_path / "prepared")
    metadata = read_json(refs["run"])
    assert metadata["config"]["data"]["domain"] == resolved["data"]["domain"]
    source = constraint_limits(metadata["requirements"]["declaration"])
    working = constraint_limits(metadata["requirements"])
    assert source["probes"] == [{"x": .5}]
    assert working["probes"] == [{"x": 43200}]
    [check] = working["response_checks"]
    assert check["working_stencil"] == [[[34560]], [[43200]], [[51840]]]
    assert check["step"] == 8640
    assert check["tolerance"] == pytest.approx(0.01 / 86400)
    assert any(region.get("bounds") == [[0, 1]] and region["units"]["x"] == "day"
               for region in metadata["input_geometry"]["declared_domains"])
    train, _, ids = load_partition(refs["train"])
    assert len(ids) == metadata["partitions"]["train"]["n_rows"]
    assert train.max() <= 86400
    schema = {
        "variables": metadata["variables"],
        "target": metadata["target"],
        "feature_ranges": [[0, 86400]],
        "public_units": resolved["data"]["source_units"],
    }
    equation = parse_expression(
        "v*x0",
        schema["variables"],
        trainable=False,
        parameters={"v": {"value": 2 / 86400, "trainable": False, "bounds": [2 / 86400, 2 / 86400], "unit": "m/s"}},
    )
    path = save_prediction(tmp_path / "model.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {}))
    saved_bytes = path.read_bytes()
    assert "unit_coordinates" not in schema  # The writer owns the new frozen declaration.
    model = load_prediction(path)
    assert model.schema["unit_coordinates"]["columns"]["x"] == {
        "source_unit": "day", "problem_unit": "s", "scale": 86400., "offset": 0., "coordinate_role": None,
        "origin": "unit",
    }
    assert model.predict(pd.DataFrame({"x": [0.5]}))[0] == pytest.approx(1)
    assert model.predict(pd.DataFrame({"x": [43200]}), units={"x": "s"}, output_unit="cm")[0] == pytest.approx(100)
    with pytest.raises(ValueError, match="domain"):
        model.predict(pd.DataFrame({"x": [2]}))
    with pytest.raises(ValueError, match="keys"):
        model.predict(pd.DataFrame({"x": [0.5]}), units={"xx": "day"})
    # CSV inference uses the supplied input and requested output units.
    pd.DataFrame({"x": [43200, 172800]}).to_csv(tmp_path / "infer.csv", index=False)
    result = predict_csv(path, tmp_path / "infer.csv", units={"x": "s"}, output_unit="cm",
                         run_dir=tmp_path / "infer")
    predicted = pd.read_csv(result / "predictions.csv")
    np.testing.assert_allclose(predicted.prediction, [100., np.nan], equal_nan=True)
    assert predicted.valid.tolist() == [True, False]
    assert predicted.invalid_reason.iloc[1] == "outside_declared_input_domain"
    inference = read_json(result / "prediction_info.json")
    assert inference["consumed_inputs"]["input_units"] == {"x": "s"}
    assert inference["consumed_inputs"]["target_column"] is None
    assert inference["output_unit"] == "cm" and inference["working_prediction_unit"] == "m"
    assert pd.read_csv(result / "inputs.csv").x.tolist() == [43200, 172800]
    assert inference["schema"]["unit_coordinates"]["columns"]["x"] == model.schema["unit_coordinates"]["columns"]["x"]
    assert path.read_bytes() == saved_bytes  # Reading/CSV output never repairs a stored artifact.
    assert inference["input_artifact"]["sha256"] == digest(path)


def test_affine_inputs_and_unit_key_typos(synthetic_problem, tmp_path):
    cfg = deepcopy(synthetic_problem)
    cfg["data"]["units"] = {"xx": "m", "y": "m"}
    with pytest.raises(ValueError, match="keys"):
        resolve_config(cfg)
    cfg["data"]["units"] = {"x": "degC", "y": "MPa"}
    cfg["data"]["coordinate_roles"] = {"x": "value"}
    cfg["data"]["domain"] = {"x": [-10, 100], "y": [0, 3]}
    cfg["requirements"]["required_responses"].update(points=[{"x": 30}], bounds=[0.1, 0.2])
    resolved = resolve_config(cfg)
    assert resolved["data"]["units"] == {"x": "K", "y": "Pa"}
    assert resolved["data"]["domain"]["x"] == [263.15, 373.15]
    assert resolved["data"]["domain"]["y"] == [0, 3e6]
    table = pd.read_csv(resolved["data"]["local_path"])
    table["y"] /= 10
    table.to_csv(resolved["data"]["local_path"], index=False)
    info = read_json(prepare(resolved, tmp_path / "pressure")["run"])
    assert info["requirements"]["required_responses"]["bounds"] == [1e5, 2e5]
    assert resolved["evaluation"] == {"mode": "holdout"}


def test_physical_speed_uses_day_input_once_and_radians_are_converted(tmp_path):
    variables = [{"id": "x0", "column": "time", "unit": "s", "domain": [0, 1e6]}]
    parameters = {"v": {"value": 2.0, "trainable": False, "bounds": [2, 2], "unit": "m/s"}}
    equation = parse_expression("v*x0", variables, parameters=parameters, trainable=False)
    schema = {
        "variables": variables,
        "target": {"column": "distance", "unit": "m"},
        "public_units": {"time": "day", "distance": "m"},
        "feature_ranges": [[0, 1e6]],
    }
    model = load_prediction(save_prediction(tmp_path / "speed.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {})))
    assert model.predict(pd.DataFrame({"time": [1.0]}))[0] == 172800
    variables = [{"id": "x0", "column": "angle", "unit": "rad", "domain": [0, np.pi]}]
    equation = parse_expression("sin(x0)", variables, trainable=False)
    schema = {
        "variables": variables,
        "target": {"column": "response", "unit": "1"},
        "public_units": {"angle": "deg", "response": "1"},
        "feature_ranges": [[0, np.pi]],
    }
    model = load_prediction(save_prediction(tmp_path / "sine.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {})))
    assert model.predict(pd.DataFrame({"angle": [90.0]}))[0] == pytest.approx(1.0)
    assert model.predict(pd.DataFrame({"angle": [np.pi / 2]}), units={"angle": "rad"})[0] == pytest.approx(1.0)
    bad = parse_expression("x0", variables, trainable=False)
    with pytest.raises(ValueError, match="mismatch"):
        save_prediction(tmp_path / "mislabeled.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": bad}, {**schema, "target": {"unit": "deg"}}, {}))


@pytest.mark.parametrize("role,working,input_unit,output_unit,expected", [
    ("value", "K", "degC", "degF", 94.1),
    ("difference", "K", "degC", "degF", 62.1),
    (None, "delta_K", "delta_degC", "degF", 62.1),
])
def test_raw_model_freezes_affine_input_and_output_units_before_csv_use(
    tmp_path, role, working, input_unit, output_unit, expected,
):
    from copy import deepcopy

    from ml_platform_symbolic import Prediction
    from ml_platform_symbolic.execution_views import bind_view
    from ml_platform_symbolic.hypotheses import load_prediction, save_prediction
    from ml_platform_symbolic.model import predict_csv

    quantity = {"unit": working, **({"coordinate_role": role} if role is not None else {})}
    resolved_role = role if role is not None else "difference"
    variables = [{"id": "x0", "column": "temperature", **quantity}]
    schema = {"variables": variables, "target": {"column": "response", **quantity},
              "public_units": {"temperature": input_unit, "response": output_unit}}
    equation = parse_expression("x0+d", variables, trainable=False,
        parameters={"d": {"value": 2., "trainable": False, "bounds": [2., 2.], "unit": "delta_K"}})
    path = save_prediction(tmp_path / "temperature.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {}))
    stored = path.read_bytes()
    model = load_prediction(path)
    frame = pd.DataFrame({"temperature": [32.5]})
    # 32.5 C + 2 K = 94.1 F; a 32.5 C difference + 2 K = 62.1 F difference.
    assert model.predict(frame)[0] == pytest.approx(expected)
    assert "unit_coordinates" not in schema
    assert model.schema["public_units"] == schema["public_units"]
    assert model.schema["variables"][0]["coordinate_role"] == model.schema["target"]["coordinate_role"] == resolved_role
    if role is None:
        assert "coordinate_role" not in schema["variables"][0] and "coordinate_role" not in schema["target"]
    columns = model.schema["unit_coordinates"]["columns"]
    assert columns["temperature"]["coordinate_role"] == columns["response"]["coordinate_role"] == resolved_role
    assert columns["temperature"]["offset"] == (273.15 if role == "value" else 0.)
    assert columns["response"]["scale"] == pytest.approx(5 / 9)
    assert (columns["response"]["offset"] != 0) is (role == "value")
    frame.to_csv(tmp_path / "new.csv", index=False)
    output = predict_csv(path, tmp_path / "new.csv", run_dir=tmp_path / "received")
    values = pd.read_csv(output / "predictions.csv")
    assert values.valid.tolist() == [True]
    assert values.prediction.iloc[0] == pytest.approx(expected)
    evidence = read_json(output / "prediction_info.json")
    assert evidence["consumed_inputs"]["input_units"] == {"temperature": input_unit}
    assert evidence["output_unit"] == output_unit and evidence["output_quantity_role"] == resolved_role
    assert evidence["schema"]["unit_coordinates"]["columns"] == columns
    assert path.read_bytes() == stored
    bound = Prediction.bind({"id": "declared-temperature", "kind": "explicit", "equation": equation}, schema)
    restored_bound = load_prediction(save_prediction(tmp_path / "bound-temperature.json", bound))
    assert restored_bound.schema["unit_coordinates"]["columns"] == columns
    assert restored_bound.predict(frame)[0] == pytest.approx(expected)
    assert "unit_coordinates" not in schema
    # Rebinding the subject cannot legitimize a missing frozen conversion.
    original = read_json(path)
    for column in ("temperature", "response"):
        payload = deepcopy(original)
        del payload["record"]["applicable_schema"]["unit_coordinates"]["columns"][column]
        payload["record"] = bind_view(payload["record"])
        damaged = write_json(tmp_path / ("missing-" + column + ".json"), payload)
        with pytest.raises(ValueError, match="Saved source coordinate conversion is not frozen: " + column):
            load_prediction(damaged)


def test_ensemble_and_implicit_use_the_same_saved_coordinate_boundary(tmp_path):
    from ml_platform_symbolic import load_ensemble, load_relation
    from ml_platform_symbolic.data import write_json

    variables = [{"id": "x0", "column": "temperature", "unit": "K", "domain": [250, 350], "coordinate_role": "value"}]
    schema = {
        "variables": variables,
        "target": {"column": "response", "unit": "K", "domain": [250, 350], "coordinate_role": "value"},
        "public_units": {"temperature": "degC", "response": "degC"},
        "feature_ranges": [[250, 350]],
    }
    first = parse_expression("x0", variables, trainable=False)
    second = parse_expression(
        "x0+d",
        variables,
        trainable=False,
        parameters={"d": {"value": 2, "trainable": False, "bounds": [2, 2], "unit": "delta_K"}},
    )
    from ml_platform_symbolic.model import _frozen_units
    residual = parse_expression("target-x0", [*variables, {"id": "target", "unit": "K"}], trainable=False)
    schema["unit_coordinates"] = {"columns": {column: {"source_unit": "degC", "problem_unit": "K", "scale": 1.0, "offset": 273.15, "coordinate_role": "value"} for column in ("temperature", "response")}}
    schema = _frozen_units(schema, {"equations": [first, second, residual]})
    path = write_json(
        tmp_path / "ensemble.json",
        {
            "schema_version": 2,
            "complexity_coordinate": "source",
            "kind": "structural_point_ensemble",
            "schema": schema,
            "members": [{"weight": 0.5, "equation": first}, {"weight": 0.5, "equation": second}],
            "operators": ["add"],
            "constraints": {"max_nodes": 30, "require_units": True},
            "metadata": {"origin": "manual boundary example; no native Bayesian or uncertainty claim"},
        },
    )
    ensemble = load_ensemble(path)
    frame = pd.DataFrame({"temperature": [0.0]})
    assert ensemble.predict(frame)[0] == pytest.approx(1)
    np.testing.assert_allclose(ensemble.structural_quantiles(frame, [0.1, 0.9]), [[0, 2]])
    assert ensemble.predict(pd.DataFrame({"temperature": [273.15]}), units={"temperature": "K"}, output_unit="K")[
        0
    ] == pytest.approx(274.15)
    residual = parse_expression("target-x0", [*variables, {"id": "target", "unit": "K"}], trainable=False)
    path = ImplicitRelation.bind({"id": "identity", "kind": "implicit", 'residual': residual, 'predictor': first}, schema, {"origin": "manual boundary example; not native search evidence"}).save(tmp_path / "relation.json")
    relation = load_relation(path)
    assert relation.residual(frame, [0.0])[0] == 0
    assert (
        relation.residual(
            pd.DataFrame({"temperature": [273.15]}), [273.15], units={"temperature": "K"}, target_unit="K"
        )[0]
        == 0
    )
    assert relation.predict(frame)[0] == 0


@pytest.mark.parametrize("unit", ["K", "m", "s", "1"])
def test_point_difference_semantics_are_not_temperature_or_name_rules(unit):
    from ml_platform_symbolic.parameters import expression_coordinate_role
    from ml_platform_symbolic.units import Unit, coordinate_conversion, quantity_conversion, unit_spec

    parameters = {
        name: {"value": value, "unit": unit, "coordinate_role": "value", "trainable": True, "bounds": [0, 400]}
        for name, value in [("left", 300), ("right", 290)]
    }
    eq = parse_expression("left-right", [], parameters=parameters, trainable=False)
    assert expression_coordinate_role(eq, []) == "difference"
    if unit == "K":
        a, b = quantity_conversion(unit_spec("K"), unit_spec("degC"), "difference")
        assert evaluate(eq, np.empty((1, 0)), [])[0] * a + b == 10.0
        assert unit_spec("K") != unit_spec("delta_K")
        assert unit_spec("delta_K*1").role == "difference"
    source = unit_spec(unit)
    shifted = Unit(source.dimensions, scale_exact=2.0, offset_exact=100.0, angle=source.angle, cycle=source.cycle)
    a, b = coordinate_conversion(source, shifted, role="difference")
    assert evaluate(eq, np.empty((1, 0)), [])[0] * a + b == 5.0
    for parameter in eq["parameters"].values():
        parameter.pop("coordinate_role")
    assert expression_coordinate_role(eq, []) is None
    with pytest.raises(ValueError, match="explicit"):
        quantity_conversion(source, shifted, None)
    eq["parameters"]["left"]["coordinate_role"] = "value"
    eq["parameters"]["right"].update(value=300.0, coordinate_role="difference", trainable=False, tied_to="left")
    with pytest.raises(ValueError, match="point/difference"):
        inspect_equation(eq, [])


def test_generic_affine_values_differences_and_widths():
    from ml_platform_symbolic.units import (
        ZERO,
        Unit,
        convert_width,
    )

    shifted = Unit(ZERO, scale_exact=-2.0, offset_exact=100.0)
    canonical = Unit(ZERO)
    assert apply_coordinate(3.0, *quantity_conversion(shifted, canonical, "value")) == 94.0
    assert apply_coordinate(3.0, *quantity_conversion(shifted, canonical, "difference")) == -6.0
    assert convert_width(3.0, shifted, canonical) == 6.0


def test_nonthermal_affine_data_roles_freeze_for_portable_inference(synthetic_problem, tmp_path, monkeypatch):
    from ml_platform_symbolic.units import ATOMS, ZERO, Unit

    monkeypatch.setitem(ATOMS, "sensor_x", Unit(ZERO, scale_exact=2.0, offset_exact=10.0))
    monkeypatch.setitem(ATOMS, "sensor_y", Unit(ZERO, scale_exact=3.0, offset_exact=-7.0))
    raw = pd.read_csv(synthetic_problem["data"]["local_path"])
    raw["x"] = np.linspace(1, 3, len(raw))
    raw["y"] = 2 * raw["x"]
    raw.to_csv(tmp_path / "sensor.csv", index=False)
    models = []
    for role in ("value", "difference"):
        cfg = deepcopy(synthetic_problem)
        cfg["data"].update(
            local_path=str(tmp_path / "sensor.csv"),
            units={"x": "sensor_x", "y": "sensor_y"},
            coordinate_roles={"x": role, "y": role},
            domain={"x": [1, 3], "y": [2, 6]},
        )
        cfg["requirements"]["required_responses"].update(
            points=[{"x": 2}],
            bounds=[2, 6],
            checks=[
                {"feature": "x", "order": 1, "sign": 1, "step": 0.1, "tolerance": 0.2, "points": [{"x": 2}]}
            ],
        )
        resolved = resolve_config(cfg)
        refs = prepare(resolved, tmp_path / role)
        info = read_json(refs["run"])
        assert resolved["data"]["domain"]["x"] == ([12.0, 16.0] if role == "value" else [2.0, 6.0])
        assert info["requirements"]["required_responses"]["checks"][0]["tolerance"] == pytest.approx(0.3)
        eq = parse_expression(
            "3*x0+b",
            info["variables"],
            trainable=False,
            parameters={
                "b": {
                    "value": -37.0 if role == "value" else 0.0,
                    "trainable": False,
                    "bounds": [None, None],
                    "unit": "1",
                }
            },
        )
        schema = {
            "variables": info["variables"],
            "target": info["target"],
            "public_units": resolved["data"]["source_units"],
            "unit_coordinates": info["unit_coordinates"],
            "feature_ranges": info["feature_ranges"],
        }
        path = save_prediction(tmp_path / f"model_{role}.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": eq}, schema, {"origin": "synthetic calibration boundary; no SR discovery claim"}))
        models.append(path)
    monkeypatch.delitem(ATOMS, "sensor_x")
    monkeypatch.delitem(ATOMS, "sensor_y")
    for path in models:
        model = load_prediction(path)
        np.testing.assert_allclose(model.predict(pd.DataFrame({"x": [1.0, 2.0, 3.0]})), [2.0, 4.0, 6.0])


@pytest.mark.parametrize(
    "label,expected",
    [("m/(s)^2", (1, 0, -2, 0)), ("1/(K)", (0, 0, 0, -1)), ("kg*m/s^2", (1, 1, -2, 0)), ("m^(1/2)", (0.5, 0, 0, 0))],
)
def test_explicit_unit_products_are_dimensions_not_conversion(label, expected):
    assert unit_dimensions(label) == (*expected, 0, 0, 0)


@pytest.mark.parametrize("label", [None, {}, "__import__('os')", "m^999", "m^(1/0)", "unknown", "2*m"])
def test_unknown_or_invalid_units_are_not_inferred(label):
    assert unit_dimensions(label) is None


def test_rational_root_dimensions_do_not_round_to_a_different_unit():
    variables = [{"id": "x0", "unit": "m"}]
    cube_root = {"schema_version": 3, "ast": {"op": "rootn", "args": [{"var": "x0"}, {"const": 3}]}, "parameters": {}}
    assert dimensions(cube_root, variables, {"unit": "m^(1/3)"})[0] == "pass"
    nested_root = {**cube_root, "ast": {"op": "sqrt", "args": [cube_root["ast"]]}}
    assert dimensions(nested_root, variables, {"unit": "m^(1/6)"})[0] == "pass"
