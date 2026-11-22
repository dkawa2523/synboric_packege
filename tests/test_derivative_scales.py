"""Physical-scale derivative counterexamples and faithful saved numerical evidence."""
from problem_fixtures import public_study_input

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.coordinates import freeze_input_geometry
from ml_platform_symbolic.equation_evaluation.api import create_study, load_study
from ml_platform_symbolic.equation_evaluation.numerical import (
    _source_jacobian,
    default_derivative_step,
    finite_jacobian,
)
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.hypotheses import Prediction, evaluate_prediction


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
        "source_derivative_deltas": [step], "derivative_step_policy": "scale-aware-central/v1",
        "automatic_derivative_steps": [automatic],
    }
    return _source_jacobian(record, X, X, valid, context)[:, 0], record, context, X, valid


@pytest.mark.parametrize("unit,scale", [("m", 1.0), ("nm", 1e-9)])
def test_nanoscale_study_matches_analytic_derivative_and_saved_masks(tmp_path, unit, scale):
    x = np.linspace(1e-9, 2e-9, 60)
    frame = pd.DataFrame({"sample_id": [f"r{i}" for i in range(len(x))], "x": x / scale, "y": np.sin(1e9 * x)})
    table, split = tmp_path / "table.csv", tmp_path / "split.csv"
    frame.to_csv(table, index=False)
    labels = ["train", "selection", "final"] * 20
    frame[["sample_id"]].assign(partition=labels).to_csv(split, index=False)
    problem = {
        "data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                 "units": {"x": unit, "y": "1"}, "domain": {"x": [0.0, 3e-9 / scale]}},
        "split": {"file": str(split)}, "search": {"engines": ["mean"], "operators": ["sin", "mul"]},
    }
    study = create_study(public_study_input({
        "problem": problem, "derivatives": True,
        "sources": [{"manual": {"id": "physical sine", "expression": "sin(k*x)", "parameters": {
            "k": {"value": 1e9, "unit": "1/m", "trainable": False, "origin": "user_declared"},
        }}}],
    }), run_dir=tmp_path / "study")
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
    assert not list(study.rglob("final_access.json"))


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
               "derivative_steps": steps, "source_derivative_deltas": steps,
               "derivative_step_policy": "scale-aware-central/v1", "automatic_derivative_steps": [True, True]}
    np.testing.assert_allclose(_source_jacobian(record, X, X, valid, context), [[1.0, 0.0], [1.0, 0.0]])
