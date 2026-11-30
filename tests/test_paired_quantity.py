"""Check paired fixed-model quantity inference against independent ordinary least squares."""

import csv
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from ml_platform_symbolic import compare_equations, create_study, evaluate_equations, export_outputs, export_result, fit_hypotheses, load_result
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result


def test_paired_target_support_uses_the_rows_actually_sampled(tmp_path):
    frame = pd.DataFrame(dict(sample_id=[f"p{i}" for i in range(8)], group=np.repeat(list("ABCD"), 2),
                              x=[0., 1., 10., 11., 2., 3., 4., 5.], y=[2., 3., 10., 10., 4., 5., 6., 7.]))
    data, split = tmp_path / "table.csv", tmp_path / "split.csv"
    frame.to_csv(data, index=False)
    frame[["sample_id"]].assign(partition=np.repeat(["train", "train", "selection", "final"], 2)).to_csv(split, index=False)
    problem = {"data": {"local_path": str(data), "feature_columns": ["x"], "target_column": "y",
                        "units": {"x": "1", "y": "1"}, "domain": {"y": [0., 10.]}},
               "split": {"file": str(split), "group_column": "group"}, "search": {"engines": []}}
    parameter = {"value": .5, "unit": "1", "trainable": True}
    study = create_study({"problem": problem, "sources": [
        {"manual": {"id": name, "expression": "a*x+b", "parameters": {"a": parameter, "b": parameter}}}
        for name in ("left", "right")
    ]}, run_dir=tmp_path / "study")
    pair = ["left@manual", "right@manual"]
    request = {"kind": "quantity_difference", "pair": pair, "sampling_unit": "groups", "draws": 4, "seed": 1,
               "confidence_level": .5, "assumptions": "Two independently generated groups in the training split",
               "quantities": {"intercept": {"unit": "1", "definition": {"expression": "b"}}}}
    saved = read_evaluation_result(evaluate_equations(study, request, run_dir=tmp_path / "contrast"))
    [answer] = saved["answers"]
    assert answer["baseline_difference"] == pytest.approx(0.)
    assert answer["endpoints"] is None and "constrained" in answer["reason"]
    draw = next(draw for draw in saved["draws"] if draw["unit_indices"] == [0, 0])
    for operand in draw["operands"].values():
        assert operand["status"] == "ok", operand
        a, b = [operand["coefficients"][name] for name in ("a", "b")]
        np.testing.assert_allclose([b, a+b], [2., 3.], rtol=0, atol=2e-6)
        assert 10*a + b > 10.


@pytest.mark.parametrize("combination, repeated, equivalent, orientation, factors", [
    ("a*b", "b*a", "b*a", 1, "ab"),
    ("(-a)*(-b)", "b*a", "b*a", 1, "ab"),
    ("a-b", "b-a", "-(b-a)", -1, "ab"),
    ("(a*b)*g", "g*(b*a)", "g*(b*a)", 1, "abg"),
])
def test_paired_quantity_estimates_several_combinations_despite_redundant_factors(
        tmp_path, combination, repeated, equivalent, orientation, factors):
    x = np.arange(1., 13.)
    y = 2 * x + 3 + np.resize([0., 1., -1.], len(x))
    frame = pd.DataFrame(dict(sample_id=[f"s{i}" for i in range(len(x))], x=x, y=y))
    table, split = tmp_path / "data.csv", tmp_path / "split.csv"
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train"] * 8 + ["selection"] * 2 + ["final"] * 2).to_csv(split, index=False)
    problem = {"data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                        "units": {"x": "1", "y": "1"}}, "split": {"file": str(split)}, "search": {"engines": []}}
    parameter = {"value": 1., "unit": "1", "trainable": True}
    study = create_study({"problem": problem, "sources": [
        {"manual": {"id": "product", "expression": f"({combination})*x+(({repeated})+d)",
                    "parameters": {name: {**parameter, "value": 0.} for name in (*factors, "d", "unused")}}},
        {"manual": {"id": "slope", "expression": "c*x+e", "parameters": {name: parameter for name in "ce"}}},
    ]}, run_dir=tmp_path / "study")
    pair = ["product@manual", "slope@manual"]

    def slope_quantity(expression):
        return {"unit": "1", "definitions": {pair[0]: {"expression": expression}, pair[1]: {"expression": "c"}}}

    identified = {"slope": slope_quantity(combination), "equivalent": slope_quantity(equivalent),
                  "guarded": slope_quantity(f"({equivalent})+0/({combination})")}
    if combination == "a*b":
        identified["distributed"] = slope_quantity("a*(1+b)-a")
    unresolved = {"unidentified": slope_quantity("a"), "hidden_domain": slope_quantity(f"({combination})+0/b")}
    if combination == "a*b":
        unresolved["lost_float"] = slope_quantity("a*(1e20+b)-1e20*a")
    request = {"kind": "quantity_difference", "pair": pair, "sampling_unit": "rows", "draws": 10, "seed": 3,
               "confidence_level": .6, "assumptions": "Independent observations",
               "quantities": {**identified,
                   "intercept": {"unit": "1", "definitions": {pair[0]: {"expression": f"({repeated})+d"},
                                                               pair[1]: {"expression": "e"}}},
                   "unobserved": slope_quantity(f"({combination})+unused"),
                   **unresolved}}
    result = read_evaluation_result(evaluate_equations(study, request, run_dir=tmp_path / "contrast"))
    answers = {row["quantity_id"]: row for row in result["answers"]}
    design = np.column_stack([x, np.ones(len(x))])
    expected_train = np.linalg.lstsq(design[:8], y[:8], rcond=None)[0]
    ordinary = fit_hypotheses(study, run_dir=tmp_path / "ordinary_fit", ids=[pair[0]])
    solver = read_json(ordinary / "fit_0.json")["solver"]
    assert solver["representative_factors"] == list(factors)
    slope, offset = [term["value"] for term in solver["terms"]]
    assert [slope, offset + orientation * slope] == pytest.approx(expected_train)
    for name, expected in {**dict.fromkeys(identified, expected_train[0]), "intercept": expected_train[1]}.items():
        assert answers[name]["status"] == "established"
        assert answers[name]["endpoints"] == pytest.approx([0., 0.], abs=1e-7)
        assert answers[name]["left_baseline"] == pytest.approx(expected, abs=1e-7)
    for name in unresolved:
        assert answers[name]["status"] == "unavailable"
        assert answers[name]["left_baseline"] is None
        assert name in result["results"][0]["compiled_quantities"]
        reason = "Float evaluation" if name == "lost_float" else "real-domain"
        assert reason in result["results"][0]["baseline_quantity_failures"][name]
    assert answers["unobserved"]["status"] == "unavailable"
    assert "outside the fitted model: unused" in answers["unobserved"]["reason"]
    for draw in result["draws"]:
        indices = draw["unit_indices"]
        expected = np.linalg.lstsq(design[indices], y[indices], rcond=None)[0]
        for operand in pair:
            values = draw["operands"][operand]["quantities"]
            assert values["intercept"] == pytest.approx(expected[1], abs=1e-7)
            assert [values[name] for name in identified] == pytest.approx([expected[0]] * len(identified), abs=1e-7)


@pytest.mark.parametrize("fit_risk", ["rows", "equal_groups"])
def test_paired_quantity_keeps_common_draws_and_both_reusable_baselines(tmp_path, fit_risk):
    group_sizes = [3, 4, 5, 3, 4, 5, 3, 3]
    n_train = sum(group_sizes[:6])
    x = np.concatenate([np.arange(1., n + 1) for n in group_sizes])
    groups = np.repeat(np.arange(8), group_sizes)
    y = (1 + .13 * groups) * x*x + 2*x + groups / 7
    table, split = tmp_path / "data.csv", tmp_path / "split.csv"
    frame = pd.DataFrame({"sample_id": [f"p{i}" for i in range(len(x))], "run": [f"g{i}" for i in groups], "x": x, "y": y})
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train"] * n_train + ["selection"] * 3 + ["final"] * 3).to_csv(split, index=False)
    problem = {"data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y", "units": {"x": "1", "y": "1"}},
               "split": {"file": str(split), "group_column": "run"}, "search": {"engines": []}, "fit_risk": fit_risk}
    parameter = {"value": 1., "unit": "1", "trainable": True}
    study = create_study({"problem": problem, "sources": [
        {"manual": {"id": "line", "expression": "a*x+b", "parameters": {"a": parameter, "b": parameter}}},
        {"manual": {"id": "quad", "expression": "a*x*x+d*x+e", "parameters": {"a": parameter, "d": parameter, "e": parameter}}},
    ]}, run_dir=tmp_path / "study")
    pair = ["line@manual", "quad@manual"]
    request = {"kind": "quantity_difference", "pair": pair, "sampling_unit": "groups", "draws": 20, "seed": 222,
               "confidence_level": .7, "assumptions": "Synthetic independent experimental runs; retain all rows per sampled run",
               "quantities": {"constant": {"unit": "1", "definitions": {pair[0]: {"expression": "b"}, pair[1]: {"expression": "e"}}},
                              "unavailable": {"unit": "1", "definitions": {pair[0]: {"expression": "b"}, pair[1]: {"expression": "absent"}}}}}
    rejected = tmp_path / "incompatible"
    with pytest.raises(ValueError, match="Quantity 'same_name'.*definitions differ"):
        evaluate_equations(study, {**request, "quantities": {"same_name": {"unit": "1", "definition": {"expression": "a"}}}},
                           run_dir=rejected)
    assert not rejected.exists()
    if fit_risk == "rows":
        with pytest.raises(ValueError, match="resolve both requested percentile tails"):
            evaluate_equations(study, {**request, "confidence_level": .9000000000000001},
                               run_dir=tmp_path / "inadequate_draws")
        measurement = tmp_path / "incompatible_measurement"
        with pytest.raises(ValueError, match="Quantity 'same_name'.*definitions differ"):
            evaluate_equations(study, {"kind": "measurement", "quantities": {
                "same_name": {"unit": "1", "definition": {"expression": "a"}}},
                "requests": {"prospective": {"kind": "parameter_information", "ids": pair,
                    "quantity_ids": ["same_name"], "input_units": {"x": "1"},
                    "points": [{"id": "point", "at": {"x": 1}, "cost": {"value": 1, "unit": "measurement"}}],
                    "protocol": {"columns": ["y"], "units": {"y": "1"},
                                 "covariance": {"kind": "known", "values": [[1.]]}}}}},
                run_dir=measurement)
        assert not measurement.exists()
    result = evaluate_equations(study, request, run_dir=tmp_path / "contrast")
    saved = read_evaluation_result(result)
    assert saved["outcome"] == "ok", saved
    answer, unavailable = saved["answers"]
    assert answer["status"] == "established"
    assert unavailable["status"] == "unavailable" and "absent" in unavailable["reason"]
    assert saved["pair"] == pair and saved["observation_context"]["available_rows"]["train"]["sample_ids"] == frame.sample_id[:n_train].tolist()
    assert saved["fit_risk"] == fit_risk

    def independent_difference(index):
        inputs, observed = x[index], y[index]
        design = np.column_stack([np.ones(len(index)), inputs, inputs*inputs])
        if fit_risk == "equal_groups":
            # A repeated group keeps unit mass per occurrence.
            weight_roots = 1 / np.sqrt(np.asarray(group_sizes)[groups[index]])
            design, observed = design * weight_roots[:, None], observed * weight_roots
        a = np.linalg.lstsq(design[:, :2], observed, rcond=None)[0][0]
        b = np.linalg.lstsq(design, observed, rcond=None)[0][0]
        return a, b

    np.testing.assert_allclose([answer["left_baseline"], answer["right_baseline"]],
                               independent_difference(np.arange(n_train)), rtol=0, atol=2e-6)
    expected, random = [], np.random.default_rng(222)
    for draw in saved["draws"]:
        group_draw = random.integers(6, size=6)
        assert draw["unit_indices"] == group_draw.tolist()
        rows = np.concatenate([np.flatnonzero(groups == g) for g in group_draw])
        left, right = independent_difference(rows)
        difference = left - right
        expected.append(difference)
        assert draw["differences"]["constant"] == pytest.approx(difference, abs=2e-6)
    # For 20 draws at 70% confidence the empirical CDF first reaches
    # 15% and 85% at ranks 3 and 17, respectively.
    ordered = sorted(expected)
    assert ordered[3] - ordered[2] > 2e-6
    np.testing.assert_allclose(answer["endpoints"], [ordered[2], ordered[16]], rtol=0, atol=2e-6)

    flipped = evaluate_equations(study, {**request, "pair": pair[::-1]}, run_dir=tmp_path / "flipped")
    reverse_answer = read_evaluation_result(flipped)["answers"][0]
    assert reverse_answer["baseline_difference"] == pytest.approx(-answer["baseline_difference"], abs=2e-6)
    reverse_ordered = sorted(-value for value in expected)
    np.testing.assert_allclose(reverse_answer["endpoints"], [reverse_ordered[2], reverse_ordered[16]], rtol=0, atol=2e-6)

    outputs = export_outputs(result, output_dir=tmp_path / "outputs", figures=False)
    with (outputs / "tables/analysis_001_quantity_difference.csv").open(encoding="utf-8", newline="") as stream:
        rows = {row["quantity_id"]: row for row in csv.DictReader(stream)}
    assert rows["constant"]["left_fit_id"] == answer["left_fit_id"] and rows["unavailable"]["status"] == "unavailable"
    if fit_risk == "rows":
        comparison = compare_equations(study, run_dir=tmp_path / "comparison", pairs=[pair], evaluations=[result])
        joined = export_outputs(comparison, output_dir=tmp_path / "joined", show_ids=[pair[0]], figures=False)
        with (joined / "tables/analysis_001_quantity_difference.csv").open(encoding="utf-8", newline="") as stream:
            assert {row["quantity_id"]: row for row in csv.DictReader(stream)} == rows
    bundle = export_result(result, run_dir=tmp_path / "bundle", figures=False,
                           subjects={"left": pair[0], "right": pair[1],
                                     "left_fit": answer["left_fit_id"], "right_fit": answer["right_fit_id"]})
    with (bundle / "tables/analysis_001_quantity_difference.csv").open(encoding="utf-8", newline="") as stream:
        assert {row["quantity_id"]: row for row in csv.DictReader(stream)} == rows
    detached = load_result(bundle)
    assert set(detached["predictions"]) == {"left", "right", "left_fit", "right_fit"}
    [replay] = detached["request_templates"].values()
    assert replay["fit_risk"] == fit_risk
    if fit_risk == "equal_groups":
        recipient = create_study({"problem": {**problem, "fit_risk": "rows"}, "sources": detached["sources"]},
                                 run_dir=tmp_path / "recipient")
        rejected = tmp_path / "wrong-risk"
        with pytest.raises(ValueError, match="fit_risk='equal_groups'.*Study fit_risk='rows'"):
            evaluate_equations(recipient, replay, run_dir=rejected)
        assert not rejected.exists()
    for alias, operand in (("left_fit", "left"), ("right_fit", "right")):
        prediction = detached["predictions"][alias].evaluate_rows(pd.DataFrame({"x": [0.]}))
        assert prediction.valid.tolist() == [True]
        assert float(prediction.prediction[0]) == pytest.approx(answer[operand + "_baseline"], abs=1e-12)

    with pytest.raises(ValueError, match="independent"):
        evaluate_equations(study, {**request, "sampling_unit": "rows"}, run_dir=tmp_path / "wrong-unit")
    altered = deepcopy(read_json(result / "result.json"))
    altered["draws"][0]["unit_indices"][0] = (altered["draws"][0]["unit_indices"][0] + 1) % 6
    write_json(result / "result.json", altered)
    manifest = read_json(result / "manifest.json")
    manifest["files"]["result.json"] = digest(result / "result.json")
    write_json(result / "manifest.json", manifest)
    with pytest.raises(ValueError, match="common random draw"):
        read_evaluation_result(result)


def test_paired_quantity_preserves_rank_deficient_draws_and_the_other_operand(tmp_path):
    table, split = tmp_path / "data.csv", tmp_path / "split.csv"
    frame = pd.DataFrame(dict(sample_id=list("abcdef"), run=["g0", "g0", "g1", "g1", "valid", "future"],
                              x=[1, 1, 2, 2, 3, 4], y=[3., 3.2, 5., 4.8, 7., 9.]))
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train"] * 4 + ["selection", "final"]).to_csv(split, index=False)
    statement = {"problem": {"data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                                     "units": {"x": "1", "y": "1"}},
                             "split": {"file": str(split), "group_column": "run"}, "search": {"engines": []}},
                 "sources": [{"manual": {"id": "line", "expression": "a*x+b", "parameters": {
                     name: {"value": 1., "unit": "1", "trainable": True} for name in ("a", "b")}}},
                        {"manual": {"id": "fixed", "expression": "x"}}]}
    study = create_study(statement, run_dir=tmp_path / "study")
    pair = ["line@manual", "fixed@manual"]
    request = {"kind": "quantity_difference", "pair": pair, "sampling_unit": "groups", "draws": 10, "seed": 4,
               "confidence_level": .8, "assumptions": "Independent experimental groups",
               "quantities": {"response": {"unit": "1", "definition": {"prediction_at": {"x": 1.5}}}}}
    result = read_evaluation_result(evaluate_equations(study, request, run_dir=tmp_path / "contrast"))
    [answer] = result["answers"]
    assert answer["status"] == "unavailable" and answer["endpoints"] is None
    assert answer["baseline_difference"] == pytest.approx(2.5, abs=2e-6)
    assert 0 < answer["successful_draws"] < answer["planned_draws"] == 10
    for draw in result["draws"]:
        left, right = [draw["operands"][name] for name in pair]
        assert right["quantities"]["response"] == 1.5
        if len(set(draw["unit_indices"])) == 1:
            assert left["status"] == "unavailable" and left["reason"]
            assert not draw["differences"]
        else:
            assert left["status"] == "ok" and draw["differences"]["response"] == pytest.approx(2.5, abs=2e-6)
