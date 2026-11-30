"""Native particle multiplicity/weight semantics and inference safety."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.ensemble import FormulaEnsemble, load_ensemble
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction
from ml_platform_symbolic.model import _frozen_units


def save_ensemble(tmp_path, weights):
    variables = [{"id": "x0", "column": "x", "unit": "1", "domain": [0, 3]}]
    # Duplicate row is deliberate: unique equations are not uniformly weighted.
    payload = {
        "schema_version": 2,
        "kind": "structural_point_ensemble",
        "schema": {"variables": variables, "target": {"column": "y", "unit": "1", "domain": [0, 10]}},
        "members": [
            {"equation": parse_expression(expr, variables, trainable=False), "weight": weight}
            for expr, weight in zip(["x0", "x0", "2*x0"], weights, strict=True)
        ],
        "operators": ["mul"],
        "constraints": {"max_nodes": 30, "require_units": True},
        "metadata": {"engine": "pysips", "seed": 42, "uncertainty_scope": "structure, conditional on native fitted coefficients"},
    }
    payload["schema"] = _frozen_units(payload["schema"], payload["members"])
    payload["complexity_coordinate"] = "source"
    path = tmp_path / "ensemble.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_native_multiplicity_weighted_predictions_and_structural_quantiles(tmp_path):
    model = load_ensemble(save_ensemble(tmp_path, [0.2, 0.6, 0.2]))
    frame = pd.DataFrame({"ignored": [99, 99], "x": [1.0, 2.0]})
    np.testing.assert_allclose(model.predict(frame), [1.2, 2.4])
    np.testing.assert_array_equal(model.predict(frame), model.predict(frame[frame.columns[::-1]]))
    np.testing.assert_allclose(model.structural_quantiles(frame, [0.5, 0.9]), [[1, 2], [2, 4]])
    assert model.predict_members(frame).shape == (2, 3)
    with pytest.raises(ValueError, match="domain"):
        model.predict(pd.DataFrame({"x": [-1.0]}))


def test_ensemble_views_share_observed_admission_after_a_chart_rounds(tmp_path):
    from ml_platform_symbolic import create_study, predict_csv
    from ml_platform_symbolic.equation_evaluation.api import load_study

    table, split = tmp_path / "observations.csv", tmp_path / "split.csv"
    table.write_text("sample_id,x,y\na,1,2\nb,2,2\nc,3,2\nd,4,2\n", encoding="utf-8")
    split.write_text("sample_id,partition\na,train\nb,train\nc,selection\nd,final\n", encoding="utf-8")
    problem = {
        "data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                 "units": {"x": "1", "y": "1"}, "domain": {"x": [1, None]}},
        "split": {"file": str(split)},
        "search": {"engines": ["linear"]},
        "input_map": {"kind": "affine_chart", "target_columns": ["u"], "target_units": {"u": "1"},
                      "forward": {"matrix": [[1]], "offset": [-1e16]},
                      "inverse": {"matrix": [[1]], "offset": [1e16]}},
    }
    study = create_study(
        {"problem": problem, "sources": [{"manual": {"id": "reference", "expression": "2"}}]},
        run_dir=tmp_path / "study",
    )
    _, [reference], _, arrays = load_study(study)
    schema = Prediction(reference, {}).schema
    assert arrays["train_source_X"][0, 0] == 1
    assert arrays["train_X"][0, 0] + 1e16 == 0
    members = [{"equation": parse_expression(str(v), schema["variables"], trainable=False), "weight": .5}
               for v in (1, 3)]
    model = FormulaEnsemble(schema, members, {})
    in_domain = pd.DataFrame({"x": ["1"]})
    np.testing.assert_array_equal(model.predict(in_domain), [2.0])
    np.testing.assert_array_equal(model.predict_members(in_domain), [[1.0, 3.0]])
    np.testing.assert_array_equal(model.structural_quantiles(in_domain, [.25, .75]), [[1.0, 3.0]])
    saved = save_prediction(tmp_path / "prediction.json", model._prediction())
    request = tmp_path / "new.csv"
    request.write_text("sample_id,x\non,1\nbelow,.99\n", encoding="utf-8")
    output = predict_csv(saved, request, run_dir=tmp_path / "prediction")
    rows = pd.read_csv(output / "predictions.csv")
    assert rows.valid.tolist() == [True, False]
    assert rows.prediction.iloc[0] == 2.
    assert rows.invalid_reason.iloc[1] == "outside_declared_input_domain"


def test_missing_weight_mass_is_not_silently_reweighted(tmp_path):
    with pytest.raises(ValueError, match="weights"):
        load_ensemble(save_ensemble(tmp_path, [0.2, 0.3, 0.2]))


def test_study_and_detached_prediction_distinguish_member_and_aggregate_domains(tmp_path):
    from ml_platform_symbolic import compare_equations, create_study, export_result, load_result
    from ml_platform_symbolic.equation_evaluation import load_study

    source = tmp_path / "source"
    source.mkdir()
    path = save_ensemble(source, [.2, .6, .2])
    table, split = source / "data.csv", source / "split.csv"
    table.write_text("sample_id,x,y\na,1,1.2\nb,1.05,1.25\nc,1,1.2\nd,2,1.2\n", encoding="utf-8")
    split.write_text("sample_id,partition\na,train\nb,train\nc,selection\nd,selection\n", encoding="utf-8")
    cfg = {"data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                    "units": {"x": "1", "y": "1"}, "domain": {"y": [1.1, 1.3]}},
           "split": {"file": str(split)}, "evaluation": {"mode": "exploratory"}, "search": {"engines": ["mean"]}}
    study = create_study({"problem": cfg, "sources": [{"ensemble": str(path)}]}, run_dir=source / "study")
    _, [record], _, arrays = load_study(study)
    schema = record["applicable_schema"]
    assert schema["target"]["domain"] == [1.1, 1.3] and schema["member_target_domain"] == [0, 10]
    frame = pd.DataFrame({"x": [1., 2.]})
    np.testing.assert_array_equal(load_ensemble(path).predict_members(frame), [[1., 1., 2.], [2., 2., 4.]])
    np.testing.assert_array_equal(arrays["c0_selection_valid"], [True, False])
    assert arrays["c0_selection_prediction"][0] == pytest.approx(1.2)
    comparison = compare_equations(study, run_dir=source / "comparison", pair_ids=[])
    package = export_result(comparison, subjects={"mean": record["id"]}, run_dir=source / "package", figures=False)
    moved = package.rename(tmp_path / "received")
    source.rename(tmp_path / "detached-source")
    predicted = load_result(moved)["predictions"]["mean"].evaluate_rows(frame)
    assert predicted.valid.tolist() == [True, False]
    assert predicted.prediction.iloc[0] == pytest.approx(1.2)
    assert predicted.invalid_reason.iloc[1] == "outside_declared_target_domain"


def test_required_invalid_member_is_not_removed_from_posterior(synthetic_problem, tmp_path):
    from ml_platform_symbolic import create_study
    from ml_platform_symbolic.equation_evaluation import load_study

    path = save_ensemble(tmp_path, [0.2, 0.6, 0.2])
    request = {"problem": synthetic_problem, "sources": [{"ensemble": str(path)}]}
    study = create_study(request, run_dir=tmp_path / "valid")
    _, [record], _, _ = load_study(study)
    assert (record["origin"]["engine"], record["origin"]["seed"]) == ("pysips", 42)
    payload = json.loads(path.read_text())
    payload["operators"] = []
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="constraints"):
        load_ensemble(path)
    with pytest.raises(ValueError, match="constraints"):
        create_study(request, run_dir=tmp_path / "study")


def calibrated_ensemble(expressions, weights, *, scale=1.0, offset=0.0):
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    members = [{"equation": parse_expression(expression, variables, trainable=False), "weight": weight}
               for expression, weight in zip(expressions, weights, strict=True)]
    schema = _frozen_units({
        "variables": variables, "target": {"column": "y", "unit": "1"},
        "unit_coordinates": {"columns": {"y": {
            "source_unit": "1", "problem_unit": "1", "scale": scale, "offset": offset, "origin": "calibration",
        }}},
    }, members)
    return FormulaEnsemble(schema, members, {})


def test_member_public_overflow_does_not_invalidate_working_aggregate(tmp_path):
    model = calibrated_ensemble(["x0", "-x0"], [.5, .5], scale=1e-200)
    frame = pd.DataFrame({"x": [1e200]})
    np.testing.assert_array_equal(model.predict(frame), [0.0])
    with pytest.raises(ValueError, match="nonfinite"):
        model.predict_members(frame)
    with pytest.raises(ValueError, match="nonfinite"):
        model.structural_quantiles(frame, [.25, .75])
    path = save_prediction(tmp_path / "prediction.json", model._prediction())
    values, valid = load_prediction(path).evaluate(frame)
    np.testing.assert_array_equal(values, [0.0])
    np.testing.assert_array_equal(valid, [True])


def test_affine_origin_is_applied_once_without_normalizing_native_mass(tmp_path):
    weights = [.4, .59999999999]
    model = calibrated_ensemble(["0", "2"], weights, offset=1e12)
    frame = pd.DataFrame({"x": [0.0]})
    expected = float(np.array([0., 2.]) @ weights) - 1e12
    assert model.predict(frame)[0] == expected
    assert model.weights.tolist() == weights
    saved = save_prediction(tmp_path / "prediction.json", model._prediction())
    assert load_prediction(saved).predict(frame)[0] == expected


def test_public_inverse_cdf_and_native_working_quantile_keep_distinct_negative_scale_meaning(tmp_path):
    model = calibrated_ensemble(["0", "10"], [.25, .75], scale=-2, offset=10)
    frame = pd.DataFrame({"x": [1.0]})
    np.testing.assert_array_equal(model.predict_members(frame), [[5., 0.]])
    np.testing.assert_array_equal(model.structural_quantiles(frame, [.25, .9]), [[0., 5.]])
    assert model.predict(frame)[0] == 1.25
    from ml_platform_symbolic.execution_views import bind_view

    record = bind_view({"id": "native_quantile", "kind": "ensemble", "members": model.members,
                        "target": model.schema["target"]},
                       {"name": "weighted_quantile", "settings": {"q": .25}})
    native = Prediction.bind(record, model.schema)
    assert native.predict(frame)[0] == 5.0
    saved = save_prediction(tmp_path / "native_quantile.json", native)
    assert load_prediction(saved).predict(frame)[0] == 5.0


def test_zero_mass_undefined_member_keeps_invalid_row_in_every_execution(tmp_path):
    model = calibrated_ensemble(["1", "1/x0"], [1., 0.])
    frame = pd.DataFrame({"x": [1., 0.]})
    for method in (model.predict, model.predict_members):
        with pytest.raises(ValueError, match="undefined"):
            method(frame)
    with pytest.raises(ValueError, match="undefined"):
        model.structural_quantiles(frame, [.5])
    saved = save_prediction(tmp_path / "prediction.json", model._prediction())
    values, valid = load_prediction(saved).evaluate(frame)
    np.testing.assert_array_equal(valid, [True, False])
    assert values[0] == 1.0 and np.isnan(values[1])
    assert model.weights.tolist() == [1., 0.]


@pytest.mark.native
def test_actual_sampling_state_mean_survives_native_point_refit(tmp_path):
    pytest.importorskip("pysips")
    from current_flow import prepare_discover
    from ml_platform_symbolic.data import digest

    rng = np.random.default_rng(71)
    x = rng.uniform(0.2, 2, 36)
    frame = pd.DataFrame(
        {
            "sample_id": [f"n{i}" for i in range(36)],
            "x": x,
            "y": 0.37 + 1.43 * x + 0.4 * x * x + rng.normal(0, 0.08, 36),
        }
    )
    table, split = tmp_path / "table.csv", tmp_path / "split.csv"
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train"] * 24 + ["selection"] * 12).to_csv(split, index=False)
    _, discoveries = prepare_discover(
        {'data': {'local_path': str(table), 'feature_columns': ['x'], 'target_column': 'y', 'units': {'x': '1', 'y': '1'}, 'domain': {'x': [0.1, 2.1]}}, 'split': {'method': 'fixed', 'file': str(split)}, 'search': {'engines': ['pysips'], 'seeds': [42], 'max_wall_seconds': 90, 'engine_options': {'pysips': {'particles': 20, 'mcmc_samples': 2, 'max_complexity': 8, 'seconds': 3}}}, 'evaluation': {'mode': 'exploratory'}, 'requirements': {'max_nodes': 100, 'require_units': False, 'allowed_operators': ['add', 'mul']}},
        root=tmp_path / "run",
    )
    summary = json.loads(Path(discoveries[0]["summary"]).read_text())
    assert summary["structural_ensemble_status"] == "available"
    paths = {name: Path(discoveries[0]["summary"]).parent / file for name, file in summary["native_artifacts"].items()}
    assert digest(paths["ensemble"]) == summary["native_artifact_sha256"]["ensemble"]
    raw = json.loads(open(paths["population"], encoding="utf-8").read())
    model = load_ensemble(paths["ensemble"])
    np.testing.assert_allclose(
        model.weights, [r["weight"] for r in raw["population"] if r["weight"] > 0], rtol=0, atol=0
    )
    probe = pd.DataFrame(raw["native_ensemble_probe"]["X"], columns=["x"])
    np.testing.assert_allclose(
        model.predict(probe), raw["native_ensemble_probe"]["weighted_prediction"], rtol=1e-10, atol=1e-10
    )
