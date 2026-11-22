"""Saved models enforce current unit and quantity-role validation."""

import hashlib
import json
import zipfile
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.model import EQUATION_CHECK_POLICY, _frozen_units, load_model, save_model
from ml_platform_symbolic.units import UNIT_RESOLVER


def _bundle(path, equation, schema):
    schema = _frozen_units(schema, equation)
    payloads = {
        name + ".json": json.dumps(value, allow_nan=False).encode("utf-8")
        for name, value in {"equation": equation, "schema": schema, "metadata": {}}.items()
    }
    manifest = {"schema_version": 2, "files": {
        name: hashlib.sha256(value).hexdigest() for name, value in payloads.items()
    }}
    with zipfile.ZipFile(path, "w") as bundle:
        for name, value in payloads.items():
            bundle.writestr(name, value)
        bundle.writestr("manifest.json", json.dumps(manifest))
    return path


def _example(kind):
    if kind == "unknown-unit":
        variables = [{"id": f"x{i}", "column": f"x{i}", "unit": unit}
                     for i, unit in enumerate(["m", "s", None])]
        equation = parse_expression("x0+(x1+x2)", variables, trainable=False)
        target = {"unit": "m"}
        X = np.array([[1., 2., 3.], [4., 5., 6.]])
    else:
        variables = [{"id": f"x{i}", "column": f"x{i}", "unit": "K", "coordinate_role": "value"}
                     for i in range(2)]
        equation = parse_expression("2*(x0-x1)", variables, trainable=False)
        target = {"unit": "K", "coordinate_role": "value"}
        X = np.array([[300., 290.], [310., 295.]])
    schema = {"variables": variables, "target": target,
              "feature_ranges": np.column_stack((X.min(axis=0), X.max(axis=0))).tolist(),
              "unit_coordinates": {"unit_resolver": UNIT_RESOLVER}}
    return equation, schema, X


@pytest.mark.parametrize("kind", ["unknown-unit", "difference-role"])
def test_writer_and_reader_reject_known_unit_and_role_contradictions(kind, tmp_path):
    equation, schema, _ = _example(kind)
    with pytest.raises(ValueError, match="Cannot save.*mismatch"):
        save_model(tmp_path / "invalid.zip", equation, schema, {})
    assert not (tmp_path / "invalid.zip").exists()
    schema["equation_check_policy"] = EQUATION_CHECK_POLICY
    with pytest.raises(ValueError, match="Stored model.*mismatch"):
        load_model(_bundle(tmp_path / "stored-invalid.zip", equation, schema))


def test_new_models_freeze_current_checker_without_changing_unit_resolver(tmp_path):
    _, schema, X = _example("unknown-unit")
    equation = parse_expression("x0+x0", schema["variables"], trainable=False)
    original = deepcopy(schema)
    path = save_model(tmp_path / "current.zip", equation, schema, {})
    model = load_model(path)
    assert model.schema["equation_check_policy"] == EQUATION_CHECK_POLICY
    assert model.schema["unit_coordinates"]["unit_resolver"] == UNIT_RESOLVER
    assert schema == original
    frame = pd.DataFrame(X, columns=[v["column"] for v in schema["variables"]])
    np.testing.assert_array_equal(model.predict(frame), X[:, 0] * 2)
    with zipfile.ZipFile(path) as archive:
        assert json.loads(archive.read("manifest.json"))["schema_version"] == 2


@pytest.mark.parametrize("policy", [None, "future/unknown"])
def test_model_reader_requires_the_current_checker(policy, tmp_path):
    _, schema, _ = _example("unknown-unit")
    equation = parse_expression("x0", schema["variables"], trainable=False)
    if policy is not None:
        schema["equation_check_policy"] = policy
    with pytest.raises(ValueError, match="Unsupported saved equation check policy"):
        load_model(_bundle(tmp_path / "unsupported.zip", equation, schema))
