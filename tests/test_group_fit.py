"""Joint coefficient and literal group execution evidence."""

import csv
import json

import numpy as np
import pandas as pd
import pytest

from ml_platform_symbolic import compare_equations, create_study, evaluate_equations, export_outputs, export_result, load_result, predict_csv
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result


@pytest.mark.parametrize("fit_risk", ["rows", "equal_groups"])
def test_joint_group_fit_matches_shared_least_squares_and_reuses_its_groups(tmp_path, fit_risk):
    train_sizes = [2, 3, 4]
    names = ["001", "002", "003", "004", "005"]
    sizes = [*train_sizes, 2, 2]
    g = np.repeat(np.arange(5), sizes)
    x = np.concatenate([np.arange(n, dtype=float) for n in sizes])
    y = (g + 1.) * x + 10. * (g + 1.)
    frame = pd.DataFrame(dict(sample_id=[f"s{i}" for i in range(len(x))], experiment=np.array(names)[g], x=x, y=y))
    table, split = tmp_path / "observations.csv", tmp_path / "split.csv"
    frame.to_csv(table, index=False)
    n_train = sum(train_sizes)
    frame[["sample_id"]].assign(partition=["train"] * n_train + ["selection"] * 2 + ["final"] * 2).to_csv(split, index=False)
    problem = {"data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y", "units": {"x": "1", "y": "1"}},
               "split": {"file": str(split), "group_column": "experiment"}, "search": {"engines": []}, "fit_risk": fit_risk}
    source = {"manual": {"id": "trial", "expression": "a*x+b",
                         "parameters": {name: {"value": 1., "unit": "1", "trainable": True} for name in ("a", "b")}}}
    confounded = {"manual": {"id": "confounded", "expression": "(a*b)*x+((b*a)+c)",
                    "parameters": {name: {"value": 1., "unit": "1", "trainable": True} for name in ("a", "b", "c")}}}
    study = create_study({"problem": problem, "sources": [source, confounded]}, run_dir=tmp_path / "study")
    request = {"kind": "group_fit", "id": "trial@manual", "shared_parameters": ["a"], "group_parameters": ["b"]}
    directory = evaluate_equations(study, request, run_dir=tmp_path / "joint")
    result = read_evaluation_result(directory)
    assert result["outcome"] == "ok", result
    assert list(result["fit"]["by_group"]) == names[:3]
    design = np.column_stack([x[:n_train], np.eye(3)[g[:n_train]]])
    observed = y[:n_train]
    if fit_risk == "equal_groups":
        weight_roots = 1 / np.sqrt(np.asarray(train_sizes)[g[:n_train]])
        design, observed = design * weight_roots[:, None], observed * weight_roots
    expected = np.linalg.lstsq(design, observed, rcond=None)[0]
    assert result["fit"]["shared"]["a"] == pytest.approx(expected[0], abs=2e-6)
    assert result["fit"]["solver"]["joint_jacobian_rank"] == 4
    for index, row in enumerate(result["results"]):
        assert result["fit"]["by_group"][row["group"]]["b"] == pytest.approx(expected[index + 1], abs=2e-6)
        assert row["prediction_record"]["equation"]["parameters"]["a"]["value"] == result["fit"]["shared"]["a"]
        np.testing.assert_allclose(row["predicted"], expected[0] * x[row["row_indices"]] + expected[index + 1], rtol=0, atol=2e-6)
    targets = {row["group"]: row["prediction_record"]["id"] for row in result["results"]}
    bundle = export_result(directory, run_dir=tmp_path / "bundle", subjects={"source": "trial@manual", **targets},
                           figures=False)
    detached = load_result(bundle)
    assert set(detached["predictions"]) == {"source", *names[:3]}
    [replay] = detached["request_templates"].values()
    assert replay["fit_risk"] == fit_risk
    if fit_risk == "equal_groups":
        recipient = create_study({"problem": {**problem, "fit_risk": "rows"}, "sources": detached["sources"]},
                                 run_dir=tmp_path / "recipient")
        rejected = tmp_path / "wrong-risk"
        with pytest.raises(ValueError, match="fit_risk='equal_groups'.*Study fit_risk='rows'"):
            evaluate_equations(recipient, replay, run_dir=rejected)
        assert not rejected.exists()
        changed_fit = read_evaluation_result(evaluate_equations(
            recipient, {**replay, "fit_risk": "rows"}, run_dir=tmp_path / "changed-risk"))
        assert changed_fit["outcome"] == "ok" and changed_fit["request"]["fit_risk"] == "rows"
        expected_rows = np.linalg.lstsq(np.column_stack([x[:n_train], np.eye(3)[g[:n_train]]]), y[:n_train], rcond=None)[0]
        assert changed_fit["fit"]["shared"]["a"] == pytest.approx(expected_rows[0], abs=2e-6)
        assert abs(changed_fit["fit"]["shared"]["a"] - result["fit"]["shared"]["a"]) > 0.1
    guide = detached["manifest"]["subjects"]["001"]["operations"][0]
    assert guide["execution_group"] == {"column": "experiment", "value": "001"}
    assert any(item["column"] == "experiment" and item["required_literal"] == "001" for item in guide["required_columns"])
    with (bundle / "tables/analysis_001_group_fit.csv").open(encoding="utf-8", newline="") as stream:
        assert {(row["group"], row["fit_subject_id"]) for row in csv.DictReader(stream)} == set(targets.items())

    new_data = tmp_path / "new.csv"
    new_data.write_text("sample_id,x,experiment\none,1,001\nother,1,002\nnew,1,006\nblank,1,\n", encoding="utf-8")
    output = predict_csv(bundle, new_data, run_dir=tmp_path / "predicted", subject="001")
    rows = pd.read_csv(output / "predictions.csv")
    assert rows.valid.tolist() == [True, False, False, False]
    assert rows.prediction.iloc[0] == pytest.approx(expected[0] + expected[1], abs=2e-6)
    assert rows.invalid_reason.iloc[1:].tolist() == ["outside_frozen_experiment_group"] * 3
    assert pd.read_csv(output / "inputs.csv", keep_default_na=False, dtype=str).experiment.tolist() == ["001", "002", "006", ""]
    assert read_json(output / "prediction_info.json")["consumed_inputs"]["execution_group"] == guide["execution_group"]
    with pytest.raises(ValueError, match="experiment column"):
        detached["predictions"]["001"].predict(pd.DataFrame({"x": [1.]}))
    with pytest.raises(ValueError, match="cannot be used as an ungrouped Study source"):
        member = detached["manifest"]["subjects"]["001"]["file"]
        create_study({"problem": problem, "sources": [{"bundle": str(bundle / member)}]},
                     run_dir=tmp_path / "wrong-study")
    with pytest.raises(ValueError, match="exactly once"):
        evaluate_equations(study, {**request, "group_parameters": ["a"]}, run_dir=tmp_path / "bad-parameters")
    if fit_risk == "rows":
        comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[directory], pair_ids=[])
        output = export_outputs(comparison, output_dir=tmp_path / "readout", figures=False)
        assert (output / "tables/analysis_001_group_fit.csv").read_bytes() == (bundle / "tables/analysis_001_group_fit.csv").read_bytes()
        confounded_fit = evaluate_equations(study, {**request, "id": "confounded@manual", "group_parameters": ["b", "c"]},
                                            run_dir=tmp_path / "confounded")
        reduced = read_evaluation_result(confounded_fit)
        assert reduced["outcome"] == "ok", reduced.get("reason")
        targets = {}
        for row in reduced["results"]:
            group, indices = row["group"], row["row_indices"]
            record = row["prediction_record"]
            targets[group] = record["id"]
            identity = record["origin"]["coefficient_identification"]
            assert identity["representative_factors"] == ["a", "b"]
            expected = np.linalg.lstsq(np.c_[x[indices] + 1, np.ones(len(indices))], y[indices], rcond=None)[0]
            assert [term["value"] for term in identity["terms"]] == pytest.approx(expected)
            np.testing.assert_allclose(row["predicted"], y[indices], atol=1e-10, rtol=0)
        package = export_result(confounded_fit, run_dir=tmp_path / "confounded-result", subjects=targets, figures=False)
        result = predict_csv(package, new_data, run_dir=tmp_path / "confounded-prediction", subject="001")
        prediction = pd.read_csv(result / "predictions.csv")
        assert prediction.valid.tolist() == [True, False, False, False]
        assert prediction.prediction[0] == pytest.approx(11.)


@pytest.mark.parametrize("case", ["soft", "target_support"])
def test_group_fit_separates_observation_rank_from_response_conditions(tmp_path, case):
    x = [1.] * 12 if case == "soft" else [0., 1., 2., 10., 11., 12., 2., 3., 4., 2., 3., 4.]
    y = [2.] * 12 if case == "soft" else [1., 2., 3.] * 4
    frame = pd.DataFrame(dict(sample_id=[f"s{i}" for i in range(12)], group=np.repeat(list("ABCD"), 3), x=x, y=y))
    table, split = tmp_path / "table.csv", tmp_path / "split.csv"
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=np.repeat(["train", "train", "selection", "final"], 3)).to_csv(split, index=False)
    problem = {"data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y", "units": {"x": "1", "y": "1"}},
               "split": {"file": str(split), "group_column": "group"}, "search": {"engines": []}}
    if case == "soft":
        problem["requirements"] = {"required_responses": {"points": [{"x": 0.}], "bounds": [1., 1.], "enforcement": "soft"}}
    else:
        problem["data"]["domain"] = {"y": [0., 5.]}
    source = {"manual": {"id": "line", "expression": "a*x+b*(1-x)" if case == "soft" else "a*x+b",
                         "parameters": {"a": {"value": 1., "unit": "1", "trainable": True},
                                        "b": {"value": 1. if case == "soft" else 40., "unit": "1", "trainable": True}}}}
    study = create_study({"problem": problem, "sources": [source]}, run_dir=tmp_path / "study")
    directory = evaluate_equations(study, {"kind": "group_fit", "id": "line@manual", "shared_parameters": ["a"],
                                           "group_parameters": ["b"]}, run_dir=tmp_path / "joint")
    result = read_evaluation_result(directory)
    if case == "soft":
        assert result["outcome"] == "unavailable", result
        assert result["fit"]["solver"]["joint_jacobian_rank"] == 1
        assert result["fit"]["solver"]["joint_feasible_dimension"] == 3
        assert all("prediction_record" not in row for row in result["results"])
        for row in result["results"]:
            np.testing.assert_allclose(row["predicted"], [2., 2., 2.], rtol=0, atol=2e-6)
        output = export_outputs(directory, output_dir=tmp_path / "report", figures=False)
        with (output / "tables/analysis_001_group_fit_points.csv").open(encoding="utf-8", newline="") as stream:
            points = list(csv.DictReader(stream))
        assert len(points) == 6 and {point["state"] for point in points} == {"可行な代表係数点"}
    else:
        assert result["outcome"] == "ok", result.get("reason")
        assert result["fit"]["shared"]["a"] == pytest.approx(1., abs=2e-6)
        scopes = {}
        for index, (row, expected_b) in enumerate(zip(result["results"], [1., -9.], strict=True)):
            assert result["fit"]["by_group"][row["group"]]["b"] == pytest.approx(expected_b, abs=2e-6)
            support = row["prediction_record"]["origin"]["fit_response"]["compiled"]["target_support"]
            assert support["points"] == [[value] for value in x[3*index:3*(index+1)]]
            scopes[row["prediction_record"]["id"]] = support["points"]
            np.testing.assert_allclose(row["predicted"], [1., 2., 3.], rtol=0, atol=2e-6)
        output = export_outputs(directory, output_dir=tmp_path / "report", figures=False)
        with (output / "tables/subject_conditions.csv").open(encoding="utf-8", newline="") as stream:
            assert {row["subject_id"]: json.loads(row["inputs"]) for row in csv.DictReader(stream)
                    if row["term_role"] == "target_support"} == scopes


def test_group_rank_is_evaluated_at_the_fitted_coefficients(tmp_path):
    frame = pd.DataFrame(dict(sample_id=[f"s{i}" for i in range(12)], group=np.repeat(list("ABCD"), 3),
                              x=np.tile([0., 1., 2.], 4), y=np.zeros(12)))
    table, split = tmp_path / "table.csv", tmp_path / "split.csv"
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=np.repeat(["train", "train", "selection", "final"], 3)).to_csv(split, index=False)
    problem = {"data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                        "units": {"x": "1", "y": "1"}},
               "split": {"file": str(split), "group_column": "group"}, "search": {"engines": []}}
    parameter = {"value": 0., "unit": "1", "trainable": True}
    study = create_study({"problem": problem, "sources": [{"manual": {"id": "flat",
        "expression": "a^3*x/(1+a^4)+b", "parameters": {"a": parameter, "b": parameter}}}]},
        run_dir=tmp_path / "study")
    request = {"kind": "group_fit", "id": "flat@manual", "shared_parameters": ["a"], "group_parameters": ["b"]}
    result = read_evaluation_result(evaluate_equations(study, request, run_dir=tmp_path / "joint"))
    assert result["fit"]["shared"] == {"a": 0.}
    # At a=0 the derivative of the shared term is zero. The two group offsets remain distinct.
    assert result["fit"]["solver"]["joint_jacobian_rank"] == 2
    assert result["outcome"] == "unavailable"
    assert all("prediction_record" not in row and row["predicted"] == [0., 0., 0.] for row in result["results"])
