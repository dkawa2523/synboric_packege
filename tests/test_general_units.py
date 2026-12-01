"""General units through preparation, portable models and external prediction.

Public coordinate checks cover models; small parser checks cover registry and
frozen-meaning boundaries without assuming the dimension-vector layout.
"""
from copy import deepcopy
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.config import resolve_config
from ml_platform_symbolic.data import load_partition, prepare, read_json
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction
from ml_platform_symbolic.model import predict_csv
from ml_platform_symbolic.units import (
    UNIT_RESOLVER,
    UnresolvedUnitConversion,
    conversion,
    convert_quantity,
    freeze_unit_definitions,
    quantity_coefficients,
    resolve_unit_definitions,
    unit_dimensions,
    unit_policy,
    unit_spec,
)


def _prepared(synthetic_problem, tmp_path, frame, units, *, features=None, roles=None, definitions=None):
    config = deepcopy(synthetic_problem)
    table = tmp_path / "observations.csv"
    frame.to_csv(table, index=False)
    config["data"].update(
        local_path=str(table),
        feature_columns=features or ["x"],
        units=units,
        coordinate_roles=roles or {},
    )
    if definitions is not None:
        config["data"]["unit_definitions"] = definitions
    resolved = resolve_config(config)
    refs = prepare(resolved, tmp_path / "prepared")
    schema = read_json(refs["run"])
    assert schema["config"]["data"]["units"] == resolved["data"]["units"]
    return refs, schema


def _model(tmp_path, schema, expression="x0", parameters=None):
    equation = parse_expression(
        expression, schema["variables"], parameters=parameters, trainable=False
    )
    path = save_prediction(tmp_path / "equation.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {}))
    return path, load_prediction(path)


def _external(tmp_path, path, frame, units, output_unit):
    table = tmp_path / "external.csv"
    frame.to_csv(table, index=False)
    result = predict_csv(
        path, table, units=units, output_unit=output_unit,
        run_dir=tmp_path / "external_prediction",
    )
    return pd.read_csv(result / "predictions.csv").prediction.to_numpy()


def test_registered_aliases_prefixes_and_powers_follow_their_underlying_definitions():
    labels = ["liter", "dm**3", "mL", "cm**3", "keV", "MeV", "deg", "mdeg"]
    frozen = freeze_unit_definitions(labels)
    with unit_policy({"unit_coordinates": {"unit_definitions": frozen}}):
        assert unit_spec("liter") == unit_spec("dm**3") == unit_spec("L")
        assert unit_spec("mL") == unit_spec("cm**3")
        assert unit_spec("d") == unit_spec("day")
        assert quantity_coefficients("keV", "MeV", None) == (Fraction(1, 1000), 0)
        assert quantity_coefficients("MeV", "J", None) == (Fraction("1.602176634e-13"), 0)
        assert convert_quantity(1., "L", "m**3") == .001
        assert convert_quantity(np.nextafter(1., np.inf), "L", "m**3") > .001
        assert unit_spec("liter").scale_is_exact
        assert unit_spec("mdeg").scale_is_exact and unit_spec("deg").scale_is_exact
        assert quantity_coefficients("mdeg", "deg", None) == (Fraction(1, 1000), 0)
        assert quantity_coefficients("arcmin", "arcsec", None, require_exact=True) == (60, 0)
        assert convert_quantity(13, "arcmin", "rad") == convert_quantity(780, "arcsec", "rad")
        assert quantity_coefficients("mTorr", "Torr", None, require_exact=True) == (Fraction(1, 1000), 0)
        with pytest.raises(UnresolvedUnitConversion, match="approximate"):
            quantity_coefficients("mTorr", "Pa", None, require_exact=True)
        ratio = unit_spec("Δ(mTorr)/Δ(Torr)")
        assert ratio.scale_exact == Fraction(1, 1000) and ratio.scale_is_exact
        assert not unit_spec("Δ(Torr)").scale_is_exact
        assert quantity_coefficients("Δ(arcmin)", "Δ(arcsec)", "difference", require_exact=True) == (60, 0)

    forged = freeze_unit_definitions(["deg"])
    # The nominal float is deliberately unchanged while the real relation changes.
    forged["deg"]["scale_exact"] = str(forged["deg"]["scale"])
    with pytest.raises(ValueError, match="standard unit"):
        with unit_policy({"unit_coordinates": {"unit_definitions": forged}}):
            pytest.fail("A standard angular unit was redefined by a frozen record")


def test_increment_unit_reads_a_frozen_affine_reference_by_quoted_id():
    increment = {"id": "lab:increment", "symbols": ["probeStep"], "reference": "Δ('lab:thermalRig')",
                 "source": "Sensor increments"}
    point = {"id": "lab:thermalRig", "symbols": ["probeTemperature"], "reference": "K",
             "multiplier": "0.5", "offset": 100, "source": "Synthetic scale"}
    coincident_name = {"id": "other:dependent", "symbols": ["thermalRig"], "reference": "probeStep",
                       "source": "Separate dependent scale"}
    frozen = resolve_unit_definitions([increment, point, coincident_name])
    with unit_policy({"unit_coordinates": {"unit_definitions": frozen}}):
        closure = freeze_unit_definitions(["probeStep"])
        assert "lab:thermalRig" in closure and "thermalRig" not in closure
        assert unit_spec("thermalRig") == unit_spec("probeStep")
        assert unit_spec("Δ('lab:thermalRig')") == unit_spec("probeStep")
        assert quantity_coefficients("probeStep", "K", "difference", require_exact=True) == (Fraction(1, 2), 0)
        for invalid in ("Δ()", "Δ(2)", "Δ('m', 's')", "Δ(unit='m')", "other(m)"):
            assert unit_spec(invalid) is None
    with unit_policy({"unit_coordinates": {"unit_definitions": closure}}):
        assert quantity_coefficients("probeStep", "K", "difference", require_exact=True) == (Fraction(1, 2), 0)
    with pytest.raises(ValueError, match="Cyclic unit reference"):
        resolve_unit_definitions([increment, {**point, "reference": "probeStep"}, coincident_name])


def test_project_unit_is_frozen_and_extensible_for_csv_prediction(synthetic_problem, tmp_path):
    import subprocess
    import sys
    from decimal import Decimal

    from ml_platform_symbolic.data import write_json

    declarations = [{"id": "lab:aliquot_volume", "symbols": ["aqv"], "reference": "bipm:litre",
                     "multiplier": "1/400", "source": "Lab method, edition 2"},
                    {"id": "lab:unused", "symbols": ["unusedLabUnit"], "source": "Different procedure"}]
    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    frame["x"] = np.arange(1., len(frame) + 1)
    frame["y"] = frame.x * 2.5
    refs, schema = _prepared(synthetic_problem, tmp_path, frame, {"x": "aqv", "y": "mL"}, definitions=declarations)
    X, y, _ = load_partition(refs["train"])
    np.testing.assert_array_equal(X[:, 0], y)
    frozen = schema["unit_coordinates"]["unit_definitions"]
    assert frozen["aqv"]["source"] == "Lab method, edition 2"
    assert "unusedLabUnit" not in frozen
    assert unit_spec("aqv") is None

    path, model = _model(tmp_path, schema)
    assert model.predict(pd.DataFrame({"x": [4.]})).tolist() == [10.]
    external = tmp_path / "new-input.csv"
    pd.DataFrame({"x": [2.]}).to_csv(external, index=False)
    units = write_json(tmp_path / "units.json", {"x": "doubleAqv"})
    definitions = tmp_path / "definitions.json"
    definitions.write_text('[{"id":"lab:double_aliquot","symbols":["doubleAqv"],"reference":"aqv",'
                           '"multiplier":2.00000000000000001,"source":"Lab method, double dose"}]', encoding="utf-8")
    additions = read_json(definitions, parse_float=Decimal)
    result = tmp_path / "new-result"
    subprocess.run([sys.executable, "-m", "ml_platform_symbolic", "predict", path, "--data", external,
                    "--run-dir", result, "--units", units, "--output-unit", "mL", "--unit-definitions", definitions], check=True)
    assert pd.read_csv(result / "predictions.csv").prediction.tolist() == [10.]
    actual = read_json(result / "prediction_info.json")["consumed_inputs"]
    assert actual["unit_definitions"]["doubleAqv"]["reference"] == "aqv"
    # One aliquot is 1/400 litre and one litre is 1/1000 cubic metre.
    assert Fraction(actual["unit_definitions"]["doubleAqv"]["scale_exact"]) == Fraction(additions[0]["multiplier"]) / 400000
    assert actual["input_units"] == {"x": "doubleAqv"}
    assert unit_spec("doubleAqv") is None
    with pytest.raises(ValueError, match="conflicts"):
        resolve_unit_definitions([{**additions[0], "symbols": ["aqv"]}], existing=frozen)


@pytest.mark.parametrize(
    "source,destination,scale",
    [
        ("mmol/g", "mol/kg", 1.0),
        ("mA", "A", 1e-3),
        ("hertz", "Hz", 1.0),
        ("kHz", "Hz", 1e3),
        ("V/cm", "V/m", 100.0),
        ("cm**-3", "m**-3", 1e6),
        ("mTorr", "Pa", 0.13332236842105263),
        ("eV", "J", 1.602176634e-19),
        ("gauss", "T", 1e-4),
        ("ohm*cm", "ohm*m", 0.01),
        ("Ohm.m", "ohm*m", 1.0),
        ("mA*ms/cm**(1/3)", "C/m**(1/3)", 1e-6 / 0.01 ** (1 / 3)),
        ("pix/ms", "pix/s", 1000.0),
    ],
)
def test_standard_units_prepare_and_roundtrip(
    source, destination, scale, synthetic_problem, tmp_path
):
    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    # Finite decimal observations avoid testing a CSV parser's rounding of
    # long mantissas instead of the unit conversion under investigation.
    frame["x"] = (np.arange(len(frame), dtype=float) + 1) / 4
    frame["y"] = scale * frame.x
    refs, schema = _prepared(
        synthetic_problem,
        tmp_path,
        frame,
        {"x": source, "y": destination},
    )
    X, y, _ = load_partition(refs["train"])
    np.testing.assert_allclose(X[:, 0], y, rtol=2e-13, atol=0)

    _, model = _model(tmp_path, schema)
    sample = frame.iloc[:8]
    np.testing.assert_allclose(model.predict(sample), sample.y, rtol=2e-13, atol=0)
    coherent = pd.DataFrame({"x": scale * sample.x})
    np.testing.assert_allclose(
        model.predict(coherent, units={"x": destination}), sample.y, rtol=2e-13, atol=0
    )
    np.testing.assert_allclose(
        model.predict(sample, output_unit=source), sample.x, rtol=2e-13, atol=0
    )
    # These require a declared quantity relation, not another unit spelling.
    other_quantity = {"eV": "K", "cm**-3": "mol/m**3", "gauss": "A/m"}.get(source)
    if other_quantity is not None:
        with pytest.raises(ValueError):
            model.predict(sample, output_unit=other_quantity)


def test_electric_charge_product_survives_saved_and_external_coordinates(
    synthetic_problem, tmp_path
):
    frame = pd.read_csv(synthetic_problem["data"]["local_path"]).rename(
        columns={"x": "current"}
    )
    frame["duration"] = np.linspace(2.0, 4.0, len(frame))
    # mA * ms is microcoulombs, without an inferred material/physical law.
    frame["y"] = frame.current * frame.duration
    refs, schema = _prepared(
        synthetic_problem,
        tmp_path,
        frame,
        {"current": "mA", "duration": "ms", "y": "uC"},
        features=["current", "duration"],
    )
    X, y, _ = load_partition(refs["train"])
    np.testing.assert_allclose(X[:, 0] * X[:, 1], y, rtol=2e-13, atol=0)

    path, model = _model(tmp_path, schema, "x0*x1")
    sample = frame.iloc[:8]
    np.testing.assert_allclose(model.predict(sample), sample.y, rtol=2e-13, atol=0)
    external = pd.DataFrame(
        {"current": sample.current * 1000, "duration": sample.duration / 1000}
    )
    units = {"current": "uA", "duration": "s"}
    expected = sample.y.to_numpy() * 1000  # nanocoulombs
    np.testing.assert_allclose(
        model.predict(external, units=units, output_unit="nC"), expected, rtol=2e-13, atol=0
    )
    np.testing.assert_allclose(
        _external(tmp_path, path, external, units, "nC"),
        expected,
        rtol=2e-13,
        atol=0,
    )


def test_amount_linear_response_preserves_mole_and_coefficient_units(
    synthetic_problem, tmp_path
):
    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    frame["y"] = 2 * frame.x  # mmol/g times an explicitly fixed mass of 2 g
    refs, schema = _prepared(
        synthetic_problem,
        tmp_path,
        frame,
        {"x": "mmol/g", "y": "mmol"},
    )
    mass = {"value": 0.002, "bounds": [0.002, 0.002], "trainable": False, "unit": "kg"}
    X, y, _ = load_partition(refs["train"])
    np.testing.assert_allclose(0.002 * X[:, 0], y, rtol=2e-13, atol=0)
    path, model = _model(tmp_path, schema, "mass*x0", {"mass": mass})
    for key, value in mass.items():
        assert model.equation["parameters"]["mass"][key] == value
    sample = frame.iloc[:8]
    np.testing.assert_allclose(model.predict(sample), sample.y, rtol=2e-13, atol=0)

    external = pd.DataFrame({"x": sample.x})  # mmol/g = mol/kg
    expected = 1000 * sample.y.to_numpy()  # micromoles
    np.testing.assert_allclose(
        model.predict(external, units={"x": "mol/kg"}, output_unit="umol"),
        expected,
        rtol=2e-13,
        atol=0,
    )
    np.testing.assert_allclose(
        _external(tmp_path, path, external, {"x": "mol/kg"}, "umol"),
        expected,
        rtol=2e-13,
        atol=0,
    )
    # A numerical mole/count conversion must not be invented during inference.
    with pytest.raises(ValueError):
        model.predict(sample, output_unit="1")


@pytest.mark.parametrize(
    "source,role,offset", [("degC", "value", 273.15), ("degC", "difference", 0), ("delta_degC", "difference", 0)]
)
def test_temperature_points_and_differences_keep_distinct_offsets(
    source, role, offset, synthetic_problem, tmp_path
):
    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    frame["y"] = frame.x + offset
    refs, schema = _prepared(
        synthetic_problem,
        tmp_path,
        frame,
        {"x": source, "y": "K"},
        roles={"x": role, "y": role},
    )
    X, y, _ = load_partition(refs["train"])
    np.testing.assert_allclose(X[:, 0], y, rtol=2e-13, atol=0)
    _, model = _model(tmp_path, schema)
    sample = frame.iloc[:8]
    np.testing.assert_allclose(model.predict(sample), sample.y, rtol=2e-13, atol=0)
    np.testing.assert_allclose(
        model.predict(sample, output_unit=source), sample.x, rtol=2e-13, atol=0
    )


def test_angle_units_are_converted_before_portable_trigonometry(synthetic_problem, tmp_path):
    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    frame["x"] = np.linspace(5, 60, len(frame))
    frame["y"] = np.sin(np.deg2rad(frame.x))
    _, schema = _prepared(
        synthetic_problem,
        tmp_path,
        frame,
        {"x": "deg", "y": "1"},
    )
    _, model = _model(tmp_path, schema, "sin(x0)")
    sample = frame.iloc[:8]
    np.testing.assert_allclose(model.predict(sample), sample.y, rtol=2e-13, atol=0)
    np.testing.assert_allclose(
        model.predict(pd.DataFrame({"x": np.deg2rad(sample.x)}), units={"x": "rad"}),
        sample.y,
        rtol=2e-13,
        atol=0,
    )
    with pytest.raises(ValueError):
        model.predict(sample, units={"x": "1"})


def test_cycle_rate_does_not_become_angular_frequency_or_an_untyped_rate(
    synthetic_problem, tmp_path
):
    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    frame["y"] = frame.x
    _, schema = _prepared(synthetic_problem, tmp_path, frame, {"x": "Hz", "y": "Hz"})
    _, model = _model(tmp_path, schema)
    for other in ("rad/s", "1/s"):
        with pytest.raises(ValueError):
            model.predict(frame.iloc[:8], units={"x": other})
        with pytest.raises(ValueError):
            model.predict(frame.iloc[:8], output_unit=other)


@pytest.mark.parametrize(
    "label",
    ["instrument_signal_unclassified", "dBm", "mmag", "cmag", "log(Pa)", "degC*m", "sccm"],
)
def test_unknown_or_unsupported_coordinates_remain_unconverted(
    label, synthetic_problem, tmp_path
):
    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    frame["y"] = frame.x
    refs, schema = _prepared(synthetic_problem, tmp_path, frame, {"x": label, "y": label})
    assert schema["unit_coordinates"]["columns"]["x"]["dimension_status"] == "unknown"
    X, y, ids = load_partition(refs["train"])
    np.testing.assert_array_equal(X[:, 0], frame.set_index("sample_id").loc[ids, "x"])
    np.testing.assert_array_equal(X[:, 0], y)
    _, model = _model(tmp_path, schema)
    np.testing.assert_allclose(model.predict(frame.iloc[:8]), frame.x.iloc[:8], rtol=0, atol=0)
    with pytest.raises(ValueError):
        model.predict(frame.iloc[:8], output_unit="W")


def test_dimensional_logarithm_is_rejected_by_portable_model_boundary(synthetic_problem, tmp_path):
    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    _, schema = _prepared(synthetic_problem, tmp_path, frame, {"x": "Pa", "y": "1"})
    with pytest.raises(ValueError, match="dimensionless|unit"):
        _model(tmp_path, schema, "log(x0)")


def test_absolute_offset_requires_explicit_coordinate_meaning(synthetic_problem, tmp_path):
    config = deepcopy(synthetic_problem)
    config["data"]["units"] = {"x": "degC", "y": "K"}
    with pytest.raises(ValueError):
        prepare(resolve_config(config), tmp_path / "prepared")


@pytest.mark.parametrize("field", ["units", "coordinate_roles"])
def test_unit_coordinate_fields_cannot_target_an_undeclared_column(field, synthetic_problem):
    config = deepcopy(synthetic_problem)
    config["data"][field] = {"wrong_column": "value" if field == "coordinate_roles" else "Pa"}
    with pytest.raises(ValueError):
        resolve_config(config)


def test_independent_pixel_dimension_is_preserved_but_not_projected_as_si7():
    pixel = unit_spec("pix")
    time = unit_spec("s")
    assert pixel is not None and time is not None
    assert pixel != unit_spec("1")
    assert pixel.product(time) == unit_spec("pix*s")
    assert pixel.product(time, -1) == unit_spec("pix/s")
    assert pixel.power(Fraction(1, 3)) == unit_spec("pix**(1/3)")
    for label in ("pix", "pix/s", "pix**(1/3)"):
        assert unit_spec(label) is not None
        assert unit_dimensions(label) is None


@pytest.mark.parametrize("label", ["foo", "µA", "Ω"])
def test_frozen_unit_meanings_apply_inside_compositions(label):
    expected = unit_spec("mA*s")
    record = freeze_unit_definitions(["mA"])["mA"]
    for definition in (record, None):
        schema = {
            "unit_coordinates": {
                "unit_resolver": UNIT_RESOLVER,
                "unit_definitions": {label: definition},
            }
        }
        with unit_policy(schema):
            assert unit_spec(f"{label}*s") == (expected if definition is not None else None)
    assert unit_spec("foo") is None  # A saved model must not modify another problem's registry.


def test_independent_dimension_name_does_not_impersonate_si_length(
    synthetic_problem, tmp_path
):
    from astropy import units as u

    custom = u.def_unit("length")
    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    frame["y"] = frame.x
    with u.add_enabled_units([custom]):
        assert unit_spec("length") is not None
        assert unit_spec("length") != unit_spec("m")
        assert unit_dimensions("length") is None
        with pytest.raises(ValueError):
            conversion("length", "m")
        _, schema = _prepared(
            synthetic_problem, tmp_path, frame, {"x": "length", "y": "length"}
        )
        path, _ = _model(tmp_path, schema)
    # Frozen definitions remain sufficient after the custom registry is gone.
    model = load_prediction(path)
    np.testing.assert_allclose(model.predict(frame.iloc[:8]), frame.x.iloc[:8], rtol=0, atol=0)
    with pytest.raises(ValueError):
        model.predict(frame.iloc[:8], output_unit="m")


def test_frozen_unicode_aliases_cannot_have_conflicting_meanings():
    record = freeze_unit_definitions(["mA"])["mA"]
    schema = {
        "unit_coordinates": {
            "unit_resolver": UNIT_RESOLVER,
            "unit_definitions": {"µA": record, "μA": None},
        }
    }
    with pytest.raises(ValueError, match="conflicting"):
        with unit_policy(schema):
            pass
