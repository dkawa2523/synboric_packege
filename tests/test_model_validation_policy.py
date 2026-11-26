"""Saved models enforce current unit and quantity-role validation."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.data import read_json, write_json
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
        save_prediction(tmp_path / "invalid.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {}))
    assert not (tmp_path / "invalid.json").exists()
    schema["equation_check_policy"] = EQUATION_CHECK_POLICY
    with pytest.raises(ValueError, match="Stored model.*mismatch"):
        load_prediction(_stored_prediction(tmp_path / "stored-invalid.json", equation, schema))


def test_new_models_freeze_current_checker_without_changing_unit_resolver(tmp_path):
    _, schema, X = _example("unknown-unit")
    equation = parse_expression("x0+x0", schema["variables"], trainable=False)
    original = deepcopy(schema)
    path = save_prediction(tmp_path / "current.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {}))
    model = load_prediction(path)
    assert model.schema["equation_check_policy"] == EQUATION_CHECK_POLICY
    assert model.schema["unit_coordinates"]["unit_resolver"] == UNIT_RESOLVER
    assert schema == original
    frame = pd.DataFrame(X, columns=[v["column"] for v in schema["variables"]])
    np.testing.assert_array_equal(model.predict(frame), X[:, 0] * 2)
    assert read_json(path)["schema_version"] == 3


@pytest.mark.parametrize("policy", [None, "future/unknown"])
def test_model_reader_requires_the_current_checker(policy, tmp_path):
    _, schema, _ = _example("unknown-unit")
    equation = parse_expression("x0", schema["variables"], trainable=False)
    if policy is not None:
        schema["equation_check_policy"] = policy
    with pytest.raises(ValueError, match="Unsupported saved equation check policy"):
        load_prediction(_stored_prediction(tmp_path / "unsupported.json", equation, schema))
