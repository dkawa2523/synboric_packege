"""General units through preparation, portable models and external prediction.

Public coordinate checks cover models; small parser checks cover registry and
frozen-meaning boundaries without assuming the dimension-vector layout.
"""

from copy import deepcopy
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.config import _resolve_config as resolve_config
from ml_platform_symbolic.data import load_partition, prepare, read_json
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.model import load_model, save_model
from ml_platform_symbolic.stage import run_task
from ml_platform_symbolic.units import (
    UNIT_RESOLVER,
    conversion,
    freeze_unit_definitions,
    unit_dimensions,
    unit_policy,
    unit_spec,
)


def _prepared(
    synthetic_config, tmp_path, frame, units, *, sources=None, features=None, roles=None
):
    config = deepcopy(synthetic_config)
    table = tmp_path / "observations.csv"
    frame.to_csv(table, index=False)
    config["data"].update(
        local_path=str(table),
        feature_columns=features or ["x"],
        units=units,
        source_units=sources or {},
        coordinate_roles=roles or {},
    )
    resolved = resolve_config(config)
    # Re-normalization must not convert already prepared coordinates twice.
    assert resolve_config(resolved) == resolved
    refs = prepare(resolved, tmp_path / "prepared")
    return refs, read_json(refs["run"])


def _model(tmp_path, schema, expression="x0", parameters=None):
    equation = parse_expression(
        expression, schema["variables"], parameters=parameters, trainable=False
    )
    path = save_model(tmp_path / "equation.zip", equation, schema, {})
    return path, load_model(path)


def _external(tmp_path, path, frame, units):
    table = tmp_path / "external.csv"
    frame.to_csv(table, index=False)
    result = run_task(
        {
            "task": "symbolic_infer",
            "model": {"local_model_path": str(path)},
            "data": {"local_path": str(table), "units": units},
        },
        run_dir=tmp_path / "external_prediction",
    )
    return pd.read_csv(result.tables["predictions"]).prediction.to_numpy()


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
    source, destination, scale, synthetic_config, tmp_path
):
    frame = pd.read_csv(synthetic_config["data"]["local_path"])
    # Finite decimal observations avoid testing a CSV parser's rounding of
    # long mantissas instead of the unit conversion under investigation.
    frame["x"] = (np.arange(len(frame), dtype=float) + 1) / 4
    frame["y"] = scale * frame.x
    refs, schema = _prepared(
        synthetic_config,
        tmp_path,
        frame,
        {"x": destination, "y": destination},
        sources={"x": source, "y": destination},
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
    synthetic_config, tmp_path
):
    frame = pd.read_csv(synthetic_config["data"]["local_path"]).rename(
        columns={"x": "current"}
    )
    frame["duration"] = np.linspace(2.0, 4.0, len(frame))
    # mA * ms is microcoulombs, without an inferred material/physical law.
    frame["y"] = frame.current * frame.duration
    refs, schema = _prepared(
        synthetic_config,
        tmp_path,
        frame,
        {"current": "A", "duration": "s", "y": "C"},
        sources={"current": "mA", "duration": "ms", "y": "uC"},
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
        _external(tmp_path, path, external, {**units, "y": "nC"}),
        expected,
        rtol=2e-13,
        atol=0,
    )


def test_amount_linear_response_preserves_mole_and_coefficient_units(
    synthetic_config, tmp_path
):
    frame = pd.read_csv(synthetic_config["data"]["local_path"])
    frame["y"] = 2 * frame.x  # mmol/g times an explicitly fixed mass of 2 g
    refs, schema = _prepared(
        synthetic_config,
        tmp_path,
        frame,
        {"x": "mol/kg", "y": "mol"},
        sources={"x": "mmol/g", "y": "mmol"},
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
        _external(tmp_path, path, external, {"x": "mol/kg", "y": "umol"}),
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
    source, role, offset, synthetic_config, tmp_path
):
    frame = pd.read_csv(synthetic_config["data"]["local_path"])
    frame["y"] = frame.x + offset
    refs, schema = _prepared(
        synthetic_config,
        tmp_path,
        frame,
        {"x": "K", "y": "K"},
        sources={"x": source, "y": "K"},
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


def test_angle_units_are_converted_before_portable_trigonometry(synthetic_config, tmp_path):
    frame = pd.read_csv(synthetic_config["data"]["local_path"])
    frame["x"] = np.linspace(5, 60, len(frame))
    frame["y"] = np.sin(np.deg2rad(frame.x))
    _, schema = _prepared(
        synthetic_config,
        tmp_path,
        frame,
        {"x": "rad", "y": "1"},
        sources={"x": "deg", "y": "1"},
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
    synthetic_config, tmp_path
):
    frame = pd.read_csv(synthetic_config["data"]["local_path"])
    frame["y"] = frame.x
    _, schema = _prepared(synthetic_config, tmp_path, frame, {"x": "Hz", "y": "Hz"})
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
    label, synthetic_config, tmp_path
):
    frame = pd.read_csv(synthetic_config["data"]["local_path"])
    frame["y"] = frame.x
    refs, schema = _prepared(synthetic_config, tmp_path, frame, {"x": label, "y": label})
    assert schema["unit_coordinates"]["columns"]["x"]["dimension_status"] == "unknown"
    X, y, ids = load_partition(refs["train"])
    np.testing.assert_array_equal(X[:, 0], frame.set_index("sample_id").loc[ids, "x"])
    np.testing.assert_array_equal(X[:, 0], y)
    _, model = _model(tmp_path, schema)
    np.testing.assert_allclose(model.predict(frame.iloc[:8]), frame.x.iloc[:8], rtol=0, atol=0)
    with pytest.raises(ValueError):
        model.predict(frame.iloc[:8], output_unit="W")


def test_dimensional_logarithm_is_rejected_by_portable_model_boundary(synthetic_config, tmp_path):
    frame = pd.read_csv(synthetic_config["data"]["local_path"])
    _, schema = _prepared(synthetic_config, tmp_path, frame, {"x": "Pa", "y": "1"})
    with pytest.raises(ValueError, match="dimensionless|unit"):
        _model(tmp_path, schema, "log(x0)")


def test_absolute_offset_requires_explicit_coordinate_meaning(synthetic_config, tmp_path):
    config = deepcopy(synthetic_config)
    config["data"].update(
        units={"x": "K", "y": "K"}, source_units={"x": "degC", "y": "K"}
    )
    with pytest.raises(ValueError):
        prepare(resolve_config(config), tmp_path / "prepared")


@pytest.mark.parametrize("field", ["units", "source_units", "coordinate_roles"])
def test_unit_coordinate_fields_cannot_target_an_undeclared_column(field, synthetic_config):
    config = deepcopy(synthetic_config)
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
    synthetic_config, tmp_path
):
    from astropy import units as u

    custom = u.def_unit("length")
    frame = pd.read_csv(synthetic_config["data"]["local_path"])
    frame["y"] = frame.x
    with u.add_enabled_units([custom]):
        assert unit_spec("length") is not None
        assert unit_spec("length") != unit_spec("m")
        assert unit_dimensions("length") is None
        with pytest.raises(ValueError):
            conversion("length", "m")
        _, schema = _prepared(
            synthetic_config, tmp_path, frame, {"x": "length", "y": "length"}
        )
        path, _ = _model(tmp_path, schema)
    # Frozen definitions remain sufficient after the custom registry is gone.
    model = load_model(path)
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
