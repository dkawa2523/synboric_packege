"""Numerical and provenance counterexamples for the current interpretation readout."""
import csv
import json
from copy import deepcopy

import numpy as np
import pytest
from ml_platform_symbolic import compare_equations, create_study, evaluate_equations
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.equation_evaluation.numerical import path_secants
from ml_platform_symbolic.implicit import ImplicitRelation
from ml_platform_symbolic.report_data import build_report_view
from ml_platform_symbolic.reporting import load_report_view


def _readout_table(view, identifier):
    table, = [table for section in view["sections"] for table in section["tables"] if table["id"] == identifier]
    return table


def _exported_rows(output, identifier):
    with (output / "tables" / (identifier + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_candidate_envelope_preserves_fixed_members_and_breaks_at_an_invalid_path_sample():
    from ml_platform_symbolic.equation_evaluation.backends.interpretation import _path_bands

    spec = {"id": "sweep", "path_identity": "common", "source_points": [[0.], [1.], [2.]]}
    def record(identifier, values, mask):
        return {"id": identifier, "paths": [{**spec, "unit": "1", "prediction": values, "valid": mask}]}

    left = record("left", [1., None, 3.], [True, False, True])
    right = record("right", [3., 4., 3.], [True, True, True])
    band, = _path_bands([left, right], [(spec, None)], ["left", "right"])
    assert band["subject_ids"] == ["left", "right"]
    start, missing, end = band["rows"]
    assert (start["lower"], start["upper"], start["variance"]) == pytest.approx((1, 3, 1))
    assert missing["valid"] is False and missing["valid_subject_ids"] == ["right"]
    assert missing["lower"] is missing["upper"] is missing["variance"] is None
    assert (end["lower"], end["upper"], end["variance"]) == (3, 3, 0)


def test_method_comparison_uses_same_seed_linear_only(synthetic_problem, tmp_path):
    from ml_platform_symbolic.config import resolve_config
    from ml_platform_symbolic.data import prepare
    from ml_platform_symbolic.engines.runner import run_discovery

    synthetic_problem["search"].update(engines=["mean", "linear"], seeds=[5, 7])
    prepared = prepare(resolve_config(synthetic_problem), tmp_path / "prepare")
    sources = []
    for engine, seed in (("linear", 5), ("mean", 5), ("mean", 7)):
        result = run_discovery(prepared, engine, seed, tmp_path / f"{engine}-{seed}")
        sources.append({"discovery": str(result["summary"])})
    study = create_study({"prepared_run": prepared["run"], "sources": sources}, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    saved = read_json(comparison / "comparison.json")
    rows = {(row["engine"], row["seed"]): row for row in saved["method_summaries"]}
    assert rows["mean", 5]["reference_id"] == rows["linear", 5]["representative_id"]
    assert rows["mean", 5]["rmse_improvement"] < 0
    assert rows["mean", 7]["reference_id"] is None and rows["mean", 7]["rmse_improvement"] is None
    assert "same seed" in rows["mean", 7]["reference_reason"]
    assert len(saved["display_ids"]) == 3 and len(saved["pairs"]) == 3
    view = build_report_view(comparison)
    table = next(table for section in view["sections"] for table in section["tables"] if table["id"] == "method_usefulness")
    projected = {(row["engine"], row["seed"]): row for row in table["rows"]}
    for key, owner in rows.items():
        assert projected[key]["reference_id"] == owner["reference_id"]
        assert projected[key]["rmse_improvement"] == owner["rmse_improvement"]
        assert projected[key]["wall_seconds"] == owner["wall_seconds"]
        assert projected[key]["risk"] == owner["selection"]["risk"]
        assert "全" + str(owner["selection"]["risk"]["n_rows"]) + "行" in projected[key]["risk_summary"]
    assert "same seed" in projected["mean", 7]["evaluation_display"]
    assert {"reference_id", "rmse_improvement", "wall_seconds", "evaluation_display", "risk_summary"}.issubset(table["primary_columns"])


def test_standard_terms_have_no_implicit_reference_and_explicit_path_saves_slopes(synthetic_problem, tmp_path):
    study = create_study({"problem": synthetic_problem, "sources": [
        {"manual": {"id": "quadratic", "expression": "2*x*x+1"}},
    ]}, run_dir=tmp_path / "study")
    standard = evaluate_equations(study, {'kind': 'interpretation'}, run_dir=tmp_path / "standard")
    saved = read_json(standard / "result.json")
    assert saved["result_kind"] == "interpretation.readout/v3" and saved["outcome"] == "ok"
    item, = saved["results"]
    assert "reference" not in item and item["structure"][0]["active_inputs"] == ["x"]
    assert all("relative_values" not in term and term["coordinates"] == "working" for term in item["terms"])
    X = load_study(study)[3]["selection_X"][:, 0]
    assert saved["term_inputs"]["sample_ids"] == item["terms"][0]["sample_ids"]
    assert saved["term_inputs"]["columns"] == ["x"] and saved["term_inputs"]["input_units"] == {"x": "1"}
    np.testing.assert_array_equal(np.asarray(saved["term_inputs"]["source_points"])[:, 0], X)
    np.testing.assert_array_equal(item["terms"][0]["values"], 2 * X * X)
    assert all(item["terms"][0]["comparison_valid"])
    standard_view = load_report_view(standard)
    table = _readout_table(standard_view, "interpretation_terms")
    assert table["role"] == "evidence"
    terms = table["rows"]
    parts = {part["id"]: part for subject in standard_view["subjects"]
             for part in (subject.get("equation_output") or {}).get("readable", {}).get("parts", [])}
    assert terms and not standard_view["plots"]["figures"]
    assert all(row["role"] == parts[row["component_id"]]["role"] and row["formula"] for row in terms)
    assert all(row["coordinates"] == "working" and row["input_coordinates"] == "public source inputs"
               and row["input_units"] == {"x": "1"} and "relative_value" not in row for row in terms)
    for index, term in enumerate(item["terms"]):
        rows = [row for row in terms if row["term_index"] == index]
        assert [row["sample_id"] for row in rows] == term["sample_ids"]
        np.testing.assert_array_equal([row["inputs"]["x"] for row in rows], X)
        np.testing.assert_array_equal([row["value"] for row in rows], term["values"])
    explicit = evaluate_equations(study, {'kind': 'interpretation', 'reference': {"x": 1.0}, 'paths': [{"id": "specified", "at": {"x": 0.0},
            "direction": {"x": 1.0}, "steps": [1.0, 2.0], "path_unit": "1", "derivative_step": .1}]}, run_dir=tmp_path / "explicit")
    item, = read_json(explicit / "result.json")["results"]
    path, = item["paths"]
    np.testing.assert_allclose(path["prediction"], [3, 9])
    np.testing.assert_allclose(path["secants"]["values"], [6])
    np.testing.assert_allclose(path["derivative"]["values"], [4, 8], rtol=1e-10)
    np.testing.assert_allclose(path["terms"][0]["relative_values"], [0, 6])
    np.testing.assert_allclose(path["term_sum_check"]["relative_residual"], [0, 0])
    assert "no one-sided" in path["derivative"]["method"]
    explicit_view = load_report_view(explicit)
    answers = _readout_table(explicit_view, "analysis_001_path_answers")
    assert answers["role"] == "answer"
    assert [row["prediction"] for row in answers["rows"]] == path["prediction"]
    assert [row["point"] for row in answers["rows"]] == path["source_points"]
    rates = _readout_table(explicit_view, "path_rate_points")["rows"]
    derivatives = [row for row in rates if row["quantity"] == "derivative"]
    assert [row["step"] for row in derivatives] == path["steps"]
    assert [row["value"] for row in derivatives] == path["derivative"]["values"]
    secant, = [row for row in rates if row["quantity"] == "secants"]
    assert (secant["left_step"], secant["right_step"], secant["value"]) == (1.0, 2.0, 6.0)
    assert all(row["input_units"] == {"x": "1"} and row["direction"] == {"x": 1.0} for row in rates)


def test_structure_patterns_bind_exact_public_value_operators_and_repeated_operands(synthetic_problem, tmp_path):
    from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result
    from ml_platform_symbolic.equation_evaluation.backends.interpretation import _public_structure

    study = create_study({"problem": synthetic_problem, "sources": [
        {"manual": {"id": "repeated", "expression": "(x+x)*exp(x)+2"}},
        {"manual": {"id": "distinct", "expression": "(x+1)*sin(x)"}},
    ]}, run_dir=tmp_path / "study")
    patterns = [
        {"id": "exponential", "label": "Exponential of x", "pattern": {"op": "exp", "args": [{"var": "x"}]}},
        {"id": "repeated", "pattern": {"op": "add", "args": [{"wildcard": "a"}, {"wildcard": "a"}]}},
        {"id": "offset", "where": "root", "pattern": {"op": "add", "args": [{"wildcard": "body"}, {"coefficient": "offset"}]}},
        {"id": "variable", "pattern": {"var": "x"}},
    ]
    request = {"kind": "interpretation", "structure_patterns": patterns}
    result = evaluate_equations(study, request, run_dir=tmp_path / "patterns")
    loaded = read_evaluation_result(result)
    assert loaded["options"]["structure_patterns"] == patterns
    evaluations = {row["id"]: row["public_structure"]["patterns"] for row in loaded["results"]}
    left, right = evaluations["repeated@manual"], evaluations["distinct@manual"]
    assert [row["present"] for row in left] == [True, True, True, True]
    assert [row["present"] for row in right] == [False, False, False, True]
    assert left[0]["matches"] == [{"equation_index": 0, "ast_path": [0, 1], "bindings": {}}]
    assert left[1]["matches"] == [{"equation_index": 0, "ast_path": [0, 0], "bindings": {"a": [0, 0, 0]}}]
    assert left[2]["matches"] == [{"equation_index": 0, "ast_path": [], "bindings": {"body": [0], "offset": [1]}}]
    assert right[0]["matches"] == []
    unavailable = _public_structure({}, [], patterns)
    assert all(row["present"] is None and row["reason"] and not row["matches"] for row in unavailable["patterns"])

    wrong_operator = {"id": "unknown", "pattern": {"op": "exp", "args": [{"var": "x"}, {"var": "x"}]}}
    wrong_name = {"id": "unknown", "pattern": {"var": "undeclared"}}
    for bad in (wrong_operator, wrong_name):
        with pytest.raises(ValueError, match="Structure patterns"):
            evaluate_equations(study, {**request, "structure_patterns": [bad]}, run_dir=tmp_path / "bad")
        assert not (tmp_path / "bad").exists()


def test_part_values_keep_operand_and_whole_masks_separate_at_a_pole(synthetic_problem, tmp_path):
    from ml_platform_symbolic import export_outputs

    study = create_study({"problem": synthetic_problem, "sources": [
        {"manual": {"id": "rational", "expression": "x/(x-1)"}},
    ]}, run_dir=tmp_path / "study")
    evidence = evaluate_equations(study, {'kind': 'interpretation', 'reference': {"x": 0.0}, 'paths': [{"id": "pole", "at": {"x": 0.0}, "direction": {"x": 1.0},
                   "steps": [0.0, 1.0, 2.0], "path_unit": "1"}]}, run_dir=tmp_path / "interpretation")
    result = read_json(evidence / "result.json")
    assert result["outcome"] == "ok", result
    path = result["results"][0]["paths"][0]
    numerator, denominator = path["terms"]
    assert numerator["values"] == [0.0, 1.0, 2.0]
    assert denominator["values"] == [-1.0, 0.0, 1.0]
    assert numerator["input_valid"] == numerator["operand_valid"] == [True, True, True]
    assert numerator["whole_prediction_valid"] == numerator["comparison_valid"] == [True, False, True]
    assert denominator["n_valid"] == 3 and denominator["comparison_valid"] == [True, False, True]
    assert denominator["min"] == -1.0 and denominator["max"] == 1.0
    assert denominator["relative_values"] == [0.0, 1.0, 2.0]
    assert denominator["relative_valid"] == [True, True, True]
    assert denominator["relative_comparison_valid"] == [True, False, True]
    assert path["prediction"] == [0.0, None, 2.0]
    assert path["secants"]["values"] == [None, None]
    view = load_report_view(evidence)
    rows = [row for row in _readout_table(view, "interpretation_terms")["rows"]
            if row["role"] == "denominator" and row.get("path_id") == "pole"]
    for quantity, column in (("values", "value"), ("relative_values", "relative_value"),
                             *((key, key) for key in ("operand_valid", "whole_prediction_valid", "relative_valid",
                                                     "relative_comparison_valid"))):
        assert [row[column] for row in rows] == denominator[quantity]
    assert [row["inputs"] for row in rows] == [{"x": 0.0}, {"x": 1.0}, {"x": 2.0}]
    card, = view["subjects"]
    binding, = [binding for binding in card["part_conditions"] if binding["part_id"] == rows[1]["component_id"]]
    assert binding["short_text"] == "D ≠ 0" and binding["ast_path"] == [1]
    conditions = _readout_table(view, "subject_conditions")["rows"]
    original, = [row for row in conditions if row["condition_id"] == binding["condition_id"]]
    assert original["relation"] == "nonzero" and original["equation_sha256"] == binding["equation_sha256"]
    assert original["coordinates"] == "working" and original["ast_path"] == [1]
    output = export_outputs(evidence, output_dir=tmp_path / "readout", figures=False, include_html=False)
    pole, = [row for row in _exported_rows(output, "interpretation_terms")
             if row["role"] == "denominator" and row["path_id"] == "pole" and row["point_index"] == "1"]
    assert float(pole["value"]) == 0.0 and pole["operand_valid"] == "True"
    assert pole["whole_prediction_valid"] == pole["relative_comparison_valid"] == "False"
    assert json.loads(pole["inputs"]) == {"x": 1.0} and json.loads(pole["input_units"]) == {"x": "1"}
    endpoints = path_secants(np.array([-1., 1.]), np.ones(2, bool), [-1., 1.],
                             schema={"target": {"unit": "1"}}, unit="1")
    assert endpoints["values"] == [1.0]
    assert "continuity" in endpoints["meaning"] and "Not a derivative" in endpoints["meaning"]


def test_separate_jobs_compare_same_path_with_both_sources_and_no_model_execution(synthetic_problem, tmp_path, monkeypatch):
    from ml_platform_symbolic import export_outputs
    from ml_platform_symbolic.data import digest

    study = create_study({"problem": synthetic_problem, "sources": [
        {"manual": {"id": "a", "expression": "x"}},
        {"manual": {"id": "b", "expression": "2*x"}},
        {"manual": {"id": "c", "expression": "3*x"}},
    ]}, run_dir=tmp_path / "study")
    analyses = []
    for name in ("a", "b", "c"):
        analyses.append(evaluate_equations(study, {'kind': 'interpretation', 'ids': [name + "@manual"], 'paths': [{"id": name, "at": {"x": 0}, "direction": {"x": 1},
                "steps": [1, 2], "path_unit": "1", "derivative_step": .125}]}, run_dir=tmp_path / name))
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=analyses,
                                   pair_ids=["a@manual", "b@manual"])
    pair, = read_json(comparison / "comparison.json")["analysis_comparisons"]
    assert pair["difference"] == [-1., -2.]
    assert pair["analysis_sha256"] is None and pair["left_sources"][0]["path_id"] == "a"
    assert pair["right_sources"][0]["path_id"] == "b"
    monkeypatch.setattr("ml_platform_symbolic.hypotheses.evaluate_prediction", lambda *a, **k: pytest.fail("Rendering executed a model"))
    view = build_report_view(comparison, show_ids=["a@manual"])
    assert view["comparison_subject_ids"] == read_json(comparison / "comparison.json")["display_ids"]
    assert view["comparison_subject_rule"] == read_json(comparison / "comparison.json")["display_rule"]
    [comparison_plot] = [figure for figure in view["plots"]["figures"]
                         if figure["kind"] == "selection_tradeoff"]
    assert comparison_plot["collection"] == "comparison"
    assert {row["candidate_id"] for row in comparison_plot["rows"]} == set(view["comparison_subject_ids"])
    [path_comparison] = view["analysis_comparisons"]
    assert path_comparison["path_display_id"] == pair["path_identity"]
    assert path_comparison["difference"] == [-1., -2.]
    assert (path_comparison["left"], path_comparison["right"]) == ("a@manual", "b@manual")
    aliases = {attachment["result"]["analysis_sha256"] for attachment in view["attachments"]
               if attachment.get("result", {}).get("analysis_sha256")}
    assert all(source["analysis_sha256"] in aliases
               for side in ("left_sources", "right_sources") for source in path_comparison[side])
    rows = [row for row in _readout_table(view, "path_pair_points")["rows"] if row["quantity"] == "prediction"]
    assert [row["point"] for row in rows] == [{"x": 1}, {"x": 2}]
    assert [row["difference"] for row in rows] == pair["difference"]
    assert [row["valid"] for row in rows] == pair["valid"]
    for row in rows:
        assert (row["left"], row["right"], row["path_identity"], row["unit"]) == (
            "a@manual", "b@manual", pair["path_identity"], "1")
        assert row["condition"]["input_units"] == {"x": "1"}
        for side, owner in zip(("left_sources", "right_sources"), analyses[:2], strict=True):
            assert row[side] == pair[side]
            assert row[side][0]["analysis_sha256"] == digest(owner / "result.json")
    output = export_outputs(comparison, output_dir=tmp_path / "readout", figures=False, include_html=False)
    csv_rows = [row for row in _exported_rows(output, "path_pair_points") if row["quantity"] == "prediction"]
    assert [float(row["difference"]) for row in csv_rows] == pair["difference"]
    assert [json.loads(row["left_sources"]) for row in csv_rows] == [pair["left_sources"]] * len(rows)
    assert [json.loads(row["right_sources"]) for row in csv_rows] == [pair["right_sources"]] * len(rows)
    plots = {figure["detail_kind"]: figure for figure in view["plots"]["figures"] if figure.get("source_table") == "path_pair_points"}
    assert set(plots) == {"sampled_response", "path_difference", "path_derivatives"}
    assert [row["y"] for row in plots["path_difference"]["rows"]] == pair["difference"]
    assert [(row["candidate_id"], row["x"], row["y"]) for row in plots["sampled_response"]["rows"]] == [
        ("a@manual", 1, 1), ("a@manual", 2, 2), ("b@manual", 1, 2), ("b@manual", 2, 4)]
    assert [(row["candidate_id"], row["x"], row["y"]) for row in plots["path_derivatives"]["rows"]] == [
        ("a@manual", 1, 1), ("a@manual", 2, 1), ("b@manual", 1, 2), ("b@manual", 2, 2)]
    assert all(row["left_derivative_step"] == row["right_derivative_step"] == .125
               for row in plots["path_derivatives"]["rows"])
    multiplication, = [row for row in _readout_table(view, "comparison_structure")["rows"] if row["feature"] == "mul"]
    assert multiplication["equation_1"] == "Absent" and multiplication["equation_2"] == "Value"
    assert multiplication["cells"]["b@manual"]["value_components"] == [1]
    other = build_report_view(comparison, show_ids=["c@manual"])
    assert other["comparison_subject_ids"] == view["comparison_subject_ids"] and other["display_ids"] == ["c@manual"]
    assert other["comparison_subject_rule"] == view["comparison_subject_rule"]
    assert other["plots"] == view["plots"]


def test_declared_derivative_does_not_substitute_a_one_sided_boundary(synthetic_problem, tmp_path):
    synthetic_problem["data"]["domain"] = {"x": [0, 3]}
    study = create_study({"problem": synthetic_problem, "sources": [
        {"manual": {"id": "quadratic", "expression": "x*x"}},
    ]}, run_dir=tmp_path / "study")
    result = evaluate_equations(study, {'kind': 'interpretation', 'paths': [
        {"id": "edge", "at": {"x": 0}, "direction": {"x": 1}, "steps": [0, 1], "path_unit": "1", "derivative_step": .1},
    ]}, run_dir=tmp_path / "evidence")
    derivative = read_json(result / "result.json")["results"][0]["paths"][0]["derivative"]
    assert derivative["values"][0] is None and not derivative["valid"][0]
    assert derivative["values"][1] == pytest.approx(2)


def test_secants_keep_signed_working_increments_when_public_origin_hides_endpoint_difference():
    from ml_platform_symbolic.equation_evaluation.backends.interpretation import run
    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.hypotheses import Prediction

    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    schema = {"variables": variables, "target": {"column": "y", "unit": "1"},
              "unit_coordinates": {"columns": {"y": {"origin": "calibration",
                  "source_unit": "1", "problem_unit": "1", "scale": 1., "offset": -1e16,
              }}}}
    prediction = Prediction.bind({"id": "affine_output", "kind": "explicit",
                                  "equation": parse_expression("x0", variables, trainable=False)}, schema)
    context = prediction.schema
    arrays = {"train_X": np.array([[0.], [1.]]), "selection_X": np.array([[0.], [1.]]),
              "selection_ids": np.array(["a", "b"])}
    result = run(context, [prediction.record], [{"requirements_eligible": True}], arrays, None, {
        "paths": [{"id": "explicit", "at": {"x": 0.}, "direction": {"x": 1.},
                   "steps": [0., 1.], "path_unit": "1"}],
    })
    path, = result["results"][0]["paths"]
    assert path["prediction"] == [1e16, 1e16] and path["valid"] == [True, True]
    assert path["secants"]["values"] == [1.] and path["secants"]["valid"] == [True]
    assert "without origin" in path["secants"]["calculation"]
    reversed_schema = {"target": {"column": "y", "unit": "1"}, "unit_coordinates": {"columns": {"y": {"origin": "calibration",
        "source_unit": "1", "problem_unit": "1", "scale": -2., "offset": -1e16,
    }}}}
    signed = path_secants([0., 1.], [True, True], [0., 1.], schema=reversed_schema, unit="1")
    assert signed["values"] == [-.5]


def test_derivative_rejects_a_matching_but_misrepresented_source_stencil():
    from ml_platform_symbolic.equation_evaluation.numerical import path_derivative
    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.hypotheses import Prediction

    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    schema = {"variables": variables, "target": {"column": "y", "unit": "1"},
              "unit_coordinates": {"columns": {"x": {"origin": "calibration",
                  "source_unit": "1", "problem_unit": "1", "scale": 1., "offset": -1e16,
              }}}}
    prediction = Prediction.bind({"id": "centered_input", "kind": "explicit",
                                  "equation": parse_expression("x0", variables, trainable=False)}, schema)
    spec = {"source_columns": ["x"], "source_points": [[1e16]], "at": {"x": 1e16},
            "direction": {"x": 1.}, "steps": [0.], "path_unit": "1", "derivative_step": 3.}
    coarse = ((1e16 + 3.) - (1e16 - 3.)) / 6.
    fine = ((1e16 + 1.5) - (1e16 - 1.5)) / 3.
    assert coarse == fine == 4. / 3.  # Agreement alone cannot establish the requested stencil.
    unresolved = path_derivative(prediction.record, spec, prediction.schema)
    assert unresolved["values"] == [None] and unresolved["valid"] == [False]
    assert unresolved["source_increment_valid"] == [False]
    assert "not representable" in unresolved["invalid_reason"][0]
    resolved = path_derivative(prediction.record, {**spec, "derivative_step": 4.}, prediction.schema)
    assert resolved["source_increment_valid"] == [True]
    assert resolved["values"] == [1.] and resolved["valid"] == [True]


def test_path_varying_only_unused_public_input_has_a_proven_zero_directional_response():
    from ml_platform_symbolic.equation_evaluation.numerical import path_derivative
    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.hypotheses import Prediction

    variables = [{"id": "x0", "column": "x", "unit": "1"}, {"id": "x1", "column": "z", "unit": "1"}]
    schema = {"variables": variables, "target": {"column": "y", "unit": "1"}}
    prediction = Prediction.bind({"id": "z_only", "kind": "explicit",
                                  "equation": parse_expression("x1", variables, trainable=False)}, schema)
    spec = {"source_columns": ["x", "z"], "source_points": [[0., 2.]], "at": {"x": 0., "z": 2.},
            "direction": {"x": 1., "z": 0.}, "steps": [0.], "path_unit": "1", "derivative_step": .1}
    derivative = path_derivative(prediction.record, spec, prediction.schema)
    assert derivative["independent_of_path"] is True
    assert derivative["values"] == [0.] and derivative["valid"] == [True]
    dependent = Prediction.bind({"id": "roundoff_hidden", "kind": "explicit",
                                "equation": parse_expression("1e16+x0", variables, trainable=False)}, schema)
    unresolved = path_derivative(dependent.record, spec, dependent.schema)
    assert unresolved["independent_of_path"] is False
    assert unresolved["values"] == [None] and unresolved["valid"] == [False]


def test_saved_path_comparison_uses_working_contrast_when_public_values_round_together(tmp_path, monkeypatch):

    from ml_platform_symbolic.data import digest, write_json
    from ml_platform_symbolic.equation_comparison import _path_comparisons
    from ml_platform_symbolic.equation_evaluation.backends.interpretation import run
    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.hypotheses import Prediction

    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    schema = {"variables": variables, "target": {"column": "y", "unit": "1"},
              "unit_coordinates": {"columns": {"y": {"origin": "calibration",
                  "source_unit": "1", "problem_unit": "1", "scale": 1., "offset": -1e16,
              }}}}
    predictors = [Prediction.bind({"id": name, "kind": "explicit",
                                   "equation": parse_expression(expression, variables, trainable=False)}, schema)
                  for name, expression in (("one", "1"), ("zero", "0"))]
    context = predictors[0].schema
    arrays = {"train_X": np.array([[0.], [1.]]), "selection_X": np.array([[0.], [1.]]),
              "selection_ids": np.array(["a", "b"])}
    result = run(context, [prediction.record for prediction in predictors],
                 [{"requirements_eligible": True}] * 2, arrays, None, {
                     "paths": [{"id": "explicit", "at": {"x": 0.}, "direction": {"x": 1.},
                                "steps": [0., 1.], "path_unit": "1"}],
                 })
    first, second = (item["paths"][0] for item in result["results"])
    assert first["prediction"] == second["prediction"] == [1e16, 1e16]
    assert first["working_prediction"] == [1., 1.] and second["working_prediction"] == [0., 0.]
    path = write_json(tmp_path / "result.json", result)
    analysis = {"result": read_json(path), "path": str(path), "sha256": digest(path)}
    monkeypatch.setattr("ml_platform_symbolic.hypotheses.evaluate_prediction",
                        lambda *args, **kwargs: pytest.fail("Comparing saved paths executed a prediction"))
    pair, = _path_comparisons([analysis], [("one", "zero")], context)
    assert pair["difference"] == [1., 1.] and pair["valid"] == [True, True]
    assert "without affine origin" in pair["difference_definition"]
    altered = deepcopy(analysis)
    altered["result"]["results"][0]["paths"][0]["working_coordinate_role"] = "difference"
    with pytest.raises(ValueError, match="target units, quantity role or frozen output coordinates"):
        _path_comparisons([altered], [("one", "zero")], context)


def test_csv_and_text_keep_reference_structure_reconstruction_and_all_masks(synthetic_problem, tmp_path):
    import csv
    import json

    from ml_platform_symbolic import export_outputs

    study = create_study({"problem": synthetic_problem, "sources": [
        {"manual": {"id": "quadratic", "expression": "2*x*x+1"}},
    ]}, run_dir=tmp_path / "study")
    analysis = evaluate_equations(study, {'kind': 'interpretation', 'reference': {"x": 1}, 'paths': [{"id": "fixed", "at": {"x": 0}, "direction": {"x": 1},
            "steps": [1, 2], "path_unit": "1"}]}, run_dir=tmp_path / "interpretation")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[analysis], pair_ids=[])
    output = export_outputs(comparison, output_dir=tmp_path / "output", figures=False, include_html=False)
    owner = read_json(analysis / "result.json")["results"][0]
    with (output / "tables/interpretation_summary.csv").open(encoding="utf-8", newline="") as stream:
        row, = (row for row in csv.DictReader(stream) if not row["path_id"])
    assert json.loads(row["reference"]) == {"x": 1}
    assert json.loads(row["reference_input_units"]) == {"x": "1"}
    assert json.loads(row["structure"]) == owner["structure"]
    assert json.loads(row["structure"])[0]["active_inputs"] == ["x"]
    with (output / "tables/interpretation_terms.csv").open(encoding="utf-8", newline="") as stream:
        terms = list(csv.DictReader(stream))
    first_name = owner["paths"][0]["terms"][0]["name"]
    path_terms = sorted((term for term in terms if term["path_id"] == "fixed" and term["name"] == first_name),
                        key=lambda term: int(term["point_index"]))
    np.testing.assert_allclose([float(term["relative_value"]) for term in path_terms], [0, 6])
    assert all(term["input_valid"] == term["whole_prediction_valid"] == "True" for term in path_terms)
    observed_terms = [term for term in terms if not term["path_id"] and term["name"] == owner["terms"][0]["name"]]
    assert [term["sample_id"] for term in observed_terms] == [f"r{i}" for i in range(36, 48)]
    assert all(term["input_valid"] == "True" for term in observed_terms)
    with (output / "tables/interpretation_term_reconstruction.csv").open(encoding="utf-8", newline="") as stream:
        reconstructed = sorted((term for term in csv.DictReader(stream) if term["path_id"] == "fixed"),
                               key=lambda term: int(term["point_index"]))
    np.testing.assert_array_equal([float(term["relative_residual"]) for term in reconstructed], [0, 0])
    assert all(term["relative_valid"] == "True" for term in reconstructed)
    text = "\n".join((output / "metadata" / (name+".txt")).read_text(encoding="utf-8") for name in
                     ("interpretation_summary", "interpretation_terms", "interpretation_term_reconstruction"))
    for required in (row["analysis_sha256"], "reference_input_units", "relative_value", "whole_prediction_valid", "relative_residual"):
        assert required in text


def test_implicit_operand_conditions_export_with_component_identity(synthetic_problem, tmp_path):
    import csv

    from ml_platform_symbolic import export_outputs
    from ml_platform_symbolic.expressions import parse_expression

    variables, target = [{"id": "x0", "column": "x", "unit": "1"}], {"column": "y", "unit": "1"}
    residual = parse_expression("log(target)+1/x0", [*variables, {"id": "target", **target}], trainable=False)
    relation = ImplicitRelation.bind({"id": "residual", "kind": "implicit", 'residual': residual, 'predictor': None, 'prediction_unavailable_reason': "No declared X-only branch"}, {"variables": variables, "target": target}, {}).save(tmp_path / "relation.json")
    study = create_study({"problem": synthetic_problem,
                        "sources": [{"relation": str(relation), "candidate_id": "residual"}]}, run_dir=tmp_path / "study")
    analysis = evaluate_equations(study, {'kind': 'interpretation'}, run_dir=tmp_path / "interpretation")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[analysis])
    output = export_outputs(comparison, output_dir=tmp_path / "output", figures=False, include_html=False)
    with (output / "tables/domain_conditions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["component"] for row in rows} == {"implicit_residual"}
    assert {row["operator"] for row in rows} == {"log", "div"}
    assert all(set(json.loads(row["sample"])) == {"train", "selection"} for row in rows)
    text = (output / "metadata/domain_conditions.txt").read_text(encoding="utf-8")
    assert '"log"' in text and '"div"' in text



def test_observed_agreement_and_saved_mathematical_difference_keep_the_same_pair(tmp_path, monkeypatch):
    import csv
    import shutil
    from fractions import Fraction

    from ml_platform_symbolic.data import digest, write_json
    from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result

    from examples.formula import observed_comparison

    paths = observed_comparison(tmp_path / "public-example")
    analysis, study = paths["analysis"], paths["study"]
    result = read_evaluation_result(analysis)
    assert set(result["request_subjects"]) == {"line@manual", "cubic@manual"}
    assert [item["id"] for item in result["results"]] == ["line@manual"]
    saved = read_json(paths["comparison"] / "comparison.json")
    [pair] = saved["pairs"]
    assert pair["prediction_rms_difference"] == pair["paired_mse_difference"] == 0.
    [mathematics] = pair["mathematics"]
    assert mathematics["left"] == "line@manual" and mathematics["right"] == "cubic@manual"
    assert mathematics["orientation"] == "opposite_to_pair"
    assert mathematics["mathematical_equality"] is False and mathematics["equality_status"] == "refuted"
    assert mathematics["coefficient_scope"] == "fixed"
    assert Fraction(1, 2) - Fraction(1, 2)**3 == Fraction(3, 8)
    with (paths["output"] / "tables/math_pair.csv").open(encoding="utf-8", newline="") as stream:
        [row] = csv.DictReader(stream)
    assert row["mathematical_equality"] == "False" and row["coefficient_scope"] == "fixed"
    view = build_report_view(paths["comparison"])
    answer_tables = [table for section in view["sections"] for table in section["tables"]]
    pair_section = next(section for section in view["sections"] if section["id"] == "pair_answers")
    pair_table = next(table for table in pair_section["tables"] if table["id"] == "pair_metrics")
    assert {"frozen_state_check_display", "mathematics_display"}.isdisjoint(pair_table["primary_columns"])
    math_table = next(table for table in pair_section["tables"] if table["id"] == "math_pair")
    assert math_table["role"] == "answer" and "equality_status_display" in math_table["primary_columns"]
    assert any({ref["table_id"] for ref in item["answer_refs"]} >= {"pair_metrics", "math_pair"}
               for item in pair_section["answer_items"])
    parent = next(section for section in view["sections"] if section.get("request_kind") == "interpretation")
    assert not parent["primary"] and not parent["answer_items"] and parent["id"] not in view["reading_order"]
    assert "応答" not in parent["title"]
    assert any(section.get("request_kind") == "formula" and section["answer_items"]
               and section["id"] in view["reading_order"] for section in view["sections"])
    assert not any(row.get("request_item") == "math/compare/0" and row.get("answer_available") is False
                   for table in answer_tables for row in table["rows"])
    assert any(table["id"].endswith("equivalence_0") and table["rows"][0]["mathematical_equality"] is False
               for table in answer_tables)
    # The full owner is retained once; card views only point back to that owner.
    for subject in view["subjects"]:
        for reference in subject.get("interpretation_refs", []):
            owner = next(item["result"] for item in view["attachments"] if item["id"] == reference["attachment_id"])
            for key in reference["evidence_path"]:
                owner = owner[key]
            assert owner["id"] == subject["id"]

    def forbidden(*args, **kwargs):
        pytest.fail("Comparison must quote stored mathematical evidence without a new model or solver call")

    monkeypatch.setattr("ml_platform_symbolic.formula.analyze_formula", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.symbolic_analysis.compare_real", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.hypotheses.evaluate_prediction", forbidden)
    replay = compare_equations(study, pair_ids=["line@manual", "cubic@manual"], evaluations=[analysis], run_dir=tmp_path / "replay")
    assert read_json(replay / "comparison.json")["pairs"][0]["mathematics"] == pair["mathematics"]
    changed = tmp_path / "changed-mathematical-state"
    shutil.copytree(analysis, changed)
    payload = read_json(changed / "result.json")
    item = payload["results"][0]
    item["math"]["equivalence"][0]["right_binding"]["subject"]["relation_state_sha256"] = "0"*64
    write_json(changed / "result.json", payload)
    child = changed / item["math_artifacts"]
    write_json(child / "result.json", item["math"])
    for directory in (child, changed):
        manifest = read_json(directory / "manifest.json")
        manifest["files"] = {path.relative_to(directory).as_posix(): digest(path) for path in directory.rglob("*")
                             if path.is_file() and path != directory / "manifest.json"}
        write_json(directory / "manifest.json", manifest)
    with pytest.raises(ValueError, match="binding.*(state|declaration)"):
        compare_equations(study, pair_ids=["line@manual", "cubic@manual"], evaluations=[changed], run_dir=tmp_path / "rejected")


def test_formula_questions_and_relative_parts_keep_public_names_units_and_reference(tmp_path):
    from ml_platform_symbolic import analyze_formula, export_outputs
    from ml_platform_symbolic.data import digest

    run = analyze_formula({"id": "public-pressure", "schema": {
        "variables": [{"id": "x0", "column": "x", "unit": "Pa", "domain": None}],
        "target": {"column": "y", "unit": "Pa", "domain": None}, "public_units": {"x": "kPa", "y": "kPa"}},
        "expression": "x+x", "parameters": {}, "options": {"forms": ["factor"], "reference": {"x": 1},
            "paths": [{"id": "vary_x", "at": {"x": 0}, "direction": {"x": 1}, "steps": [1, 2], "path_unit": "kPa"}],
            "boundaries": [{"kind": "limit", "variable": "x0", "point": 1, "side": "+"},
                           {"kind": "integral", "variable": "x0", "interval": [1, 2]}]}}, run_dir=tmp_path / "analysis")
    before = {name: digest(run / name) for name in ("request.json", "result.json", "formula.json")}
    saved = read_json(run / "result.json")
    view = load_report_view(run)
    [table] = [table for section in view["sections"] for table in section["tables"] if table["id"].endswith("_boundaries")]
    assert "request_display" in table["primary_columns"] and "request" not in table["primary_columns"]
    for row, original in zip(table["rows"], saved["boundaries"], strict=True):
        assert row["subject_id"] == "public-pressure"
        assert row["request"] == original["request"] and row["request_public"] == original["request_public"]
        assert row["request"]["variable"] == "source_0"
        assert row["request_display"]["variable"] == "x" and row["request_display"]["input_unit"] == "kPa"
        assert row["request_display"]["coordinates"] == original["coordinates"]
        assert "x [kPa]" in row["question_title"] and "source_0" not in row["question_title"]
    assert table["rows"][0]["request_display"]["point"] == 1
    assert table["rows"][1]["request_display"]["interval"] == [1, 2]
    assert [row["expression"] for row in table["rows"]] == ["2", "3"]
    assert [row["answer_display"] for row in table["rows"]] == ["2", "3"]
    answers = [item for section in view["sections"] for item in section.get("answer_items", [])
               if any(ref["table_id"] == table["id"] for ref in item["answer_refs"])]
    assert len(answers) == 2 and all(item["target_subject_ids"] == ["public-pressure"] for item in answers)
    assert all("x [kPa]" in item["title"] and "source_0" not in item["title"] for item in answers)
    relative = [row for row in _readout_table(view, "interpretation_terms")["rows"] if row.get("relative_value") is not None]
    references = {row["subject_id"]: row for row in _readout_table(view, "interpretation_summary")["rows"]
                  if row.get("reference") is not None}
    assert {row["subject_id"] for row in relative} == set(references) == {card["id"] for card in view["subjects"]}
    for reference in references.values():
        assert reference["reference"] == {"x": 1}
        assert reference["reference_input_units"] == {"x": "kPa"}
    original = [row for row in relative if row["subject_id"] == "public-pressure"]
    assert original and {row["relative_value"] for row in original} == {0.0, 1000.0}
    for row in original:
        term = saved["paths"][0]["terms"][row["term_index"]]
        i = row["point_index"]
        assert row["coordinates"] == term["coordinates"] == "working" and row["unit"] == term["unit"] == "Pa"
        assert row["inputs"] == {"x": i + 1} and row["input_units"] == {"x": "kPa"}
        assert row["relative_value"] == term["relative_values"][i]
    output = export_outputs(run, output_dir=tmp_path / "output", figures=False)
    exported = [row for row in _exported_rows(output, "interpretation_terms") if row["subject_id"] == "public-pressure"]
    assert [float(row["relative_value"]) for row in exported] == [row["relative_value"] for row in original]
    guide = (output / "README.txt").read_text(encoding="utf-8")
    main = guide.split("問いと保存された答え:", 1)[1].split("保存と次の利用:", 1)[0]
    assert "x [kPa]" in main and "source_0" not in main
    assert {name: digest(run / name) for name in before} == before


def test_boundary_answers_keep_original_symbols_and_all_saved_extrema_values(tmp_path):
    from ml_platform_symbolic import analyze_formula

    schema = {"variables": [{"id": "x0", "column": "x", "unit": "Pa", "domain": [0, 2000]}],
              "target": {"column": "y", "unit": "Pa"}, "public_units": {"x": "kPa", "y": "Pa"}}
    run = analyze_formula({"id": "calibrated-line", "schema": schema, "expression": "x", "parameters": {},
        "options": {"boundaries": [{"kind": "derivative", "variable": "x0"},
                                   {"kind": "series", "variable": "x0", "point": 1, "order": 3},
                                   {"kind": "extrema", "variable": "x0", "interval": [0, 2]}]}}, run_dir=tmp_path / "line")
    saved = read_json(run / "result.json")["boundaries"]
    assert saved[0]["expression"] == saved[0]["display_expression"] == "1000"
    assert saved[1]["expression"] == "1000*v0" and saved[1]["display_expression"] == "1000*x"
    assert saved[2]["locations"] == saved[2]["display_result"]["locations"] == ["0", "2"]
    assert saved[2]["values"] == saved[2]["display_result"]["values"] == ["0", "2000"]
    assert saved[2]["minimum"] == "0" and saved[2]["maximum"] == "2000"
    assert saved[1]["symbol_bindings"]["v0"] == {"kind": "input", "id": "source_0", "name": "x", "unit": "kPa"}
    view = load_report_view(run)
    [table] = [table for section in view["sections"] for table in section["tables"] if table["id"].endswith("_boundaries")]
    derivative_answer = table["rows"][0]["answer_display"]
    assert derivative_answer["形式微分（成立証明とは別）"] == "1000"
    assert derivative_answer["古典導関数の枝"] == [{"式": "1000", "域": "Interval.open(0, 2)"}]
    assert derivative_answer["証拠付き除外域"] == "{0, 2}" and derivative_answer["未証明域"] == "EmptySet"
    assert table["rows"][1]["answer_display"] == "1000*x"
    assert table["rows"][0]["answer_quantity_display"] == "d(y [Pa]) / d(x [kPa])"
    assert table["rows"][2]["answer_display"] == {"位置": ["0", "2"], "値": ["0", "2000"], "最小値": "0", "最大値": "2000"}
    unbound = analyze_formula({"id": "symbolic", "schema": {"variables": [{"id": "x0", "column": "x", "unit": "1", "domain": [0, 2]}],
        "target": {"column": "y", "unit": "1"}}, "expression": "a*x*x", "parameters": {"a": {"role": "free", "unit": "1", "bounds": [1, 3]}},
        "options": {"boundaries": [{"kind": "derivative", "variable": "x0"}, {"kind": "roots", "variable": "x0", "interval": [0, 2]}]}},
        run_dir=tmp_path / "unbound")
    derivative, roots = read_json(unbound / "result.json")["boundaries"]
    assert derivative["expression"] == "2*p0*v0" and derivative["display_expression"] == "2*a*x"
    assert derivative["symbol_bindings"]["p0"]["name"] == "a"
    assert roots["expression"] == roots["display_expression"] == "{0}"


def test_boundary_applied_conditions_preserve_omitted_defaults_and_actual_domains(tmp_path):
    from ml_platform_symbolic import analyze_formula

    run = analyze_formula({"id": "reciprocal", "schema": {
        "variables": [{"id": "x0", "column": "x", "unit": "1", "domain": [-2, 3]}],
        "target": {"column": "y", "unit": "1"}}, "expression": "1/x", "parameters": {},
        "options": {"boundaries": [{"variable": "x0"}, {"variable": "x0", "side": "+-"},
            {"kind": "derivative", "variable": "x0"}, {"kind": "series", "variable": "x0"},
            {"kind": "roots", "variable": "x0", "interval": [-1, 1]},
            {"kind": "integral", "variable": "x0", "interval": [1, 2]},
            {"kind": "extrema", "variable": "x0", "interval": [1, 2]}]}}, run_dir=tmp_path / "reciprocal")
    boundaries = read_json(run / "result.json")["boundaries"]
    right, both, derivative, series, roots, integral, extrema = boundaries
    assert "kind" not in right["request"] and "point" not in right["request"] and "side" not in right["request"]
    assert {key: right["effective_request"][key] for key in ("kind", "point", "side")} == {
        "kind": "limit", "point": 0, "side": "+"}
    assert right["expression"] == "oo" and right["outcome"] == "ok"
    assert both["outcome"] == "unavailable" and both["effective_request"]["side"] == "+-"
    assert derivative["effective_request"]["order"] == 1 and "order" not in derivative["request"]
    assert {key: series["effective_request"][key] for key in ("point", "order", "side")} == {
        "point": 0, "order": 3, "side": "+"}
    assert roots["effective_request"]["value"] == 0 and roots["expression"] == "EmptySet"
    assert roots["effective_domain"] == "Union(Interval.Ropen(-1, 0), Interval.Lopen(0, 1))"
    assert integral["effective_request"]["improper"] is False and integral["expression"] == "log(2)"
    assert integral["effective_domain"] == extrema["effective_domain"] == "Interval(1, 2)"
    view = load_report_view(run)
    [table] = [table for section in view["sections"] for table in section["tables"] if table["id"].endswith("_boundaries")]
    assert "点=0" in table["rows"][0]["question_title"] and "右側から" in table["rows"][0]["question_title"]
    assert "両側から" in table["rows"][1]["question_title"] and table["rows"][1]["status"] == "unavailable"
    assert "次数=1" in table["rows"][2]["question_title"] and "次数=3" in table["rows"][3]["question_title"]
    assert "display_effective_domain" in table["primary_columns"]


def test_boundary_queries_respect_original_applicability_without_clipping_or_filling_holes(tmp_path):
    from ml_platform_symbolic import analyze_formula

    schema = {"variables": [{"id": "x0", "column": "x", "unit": "1", "domain": [-1, 1]}],
              "target": {"column": "y", "unit": "1"}}
    requests = [{"kind": "roots", "variable": "x0", "interval": [-3, 3]},
                {"kind": "roots", "variable": "x0", "interval": [-1, 1]},
                {"kind": "limit", "variable": "x0", "point": 2, "side": "+"},
                {"kind": "limit", "variable": "x0", "point": 1, "side": "+"},
                {"kind": "limit", "variable": "x0", "point": 1, "side": "-"},
                {"kind": "integral", "variable": "x0", "interval": [-2, 1]},
                {"kind": "extrema", "variable": "x0", "interval": [-1, 2]}]
    run = analyze_formula({"id": "restricted-line", "schema": schema, "expression": "x-2", "parameters": {},
        "options": {"boundaries": requests}}, run_dir=tmp_path / "line")
    values = read_json(run / "result.json")["boundaries"]
    assert [row["outcome"] for row in values] == ["unavailable", "ok", "unavailable", "unavailable", "ok", "unavailable", "unavailable"]
    assert all("expression" not in values[index] for index in (0, 2, 3, 5, 6))
    assert values[1]["expression"] == "EmptySet" and values[4]["expression"] == "-1"
    assert values[0]["request_public"]["interval"] == [-3, 3] and "silent clipping" in values[0]["reason"]
    assert all(row["declared_input_domains"]["x"] == ["-1", "1"] for row in values)
    hole = analyze_formula({"id": "hole", "schema": schema, "expression": "(x*x-1)/(x-1)", "parameters": {},
        "options": {"boundaries": requests[3:5]}}, run_dir=tmp_path / "hole")
    right, left = read_json(hole / "result.json")["boundaries"]
    assert right["outcome"] == "unavailable" and left["outcome"] == "ok" and left["expression"] == "2"
    assert left["effective_domain"] == "Interval.Ropen(-1, 1)"  # The excluded endpoint is approached, never filled.


@pytest.mark.parametrize(("scale", "offset", "input_unit", "left_value", "right_value"), [
    (1000., 0., "kPa", "-1000", "1000"), (-1000., 2000., "Pa", "1000", "-1000")])
def test_boundary_domain_and_sides_use_exact_signed_public_coordinates(tmp_path, scale, offset, input_unit, left_value, right_value):
    from ml_platform_symbolic import analyze_formula

    schema = {"variables": [{"id": "x0", "column": "x", "unit": "Pa", "domain": [0, 2000]}],
              "target": {"column": "y", "unit": "Pa"}, "public_units": {"x": input_unit, "y": "Pa"},
              "unit_coordinates": {"columns": {"x": {"source_unit": input_unit, "problem_unit": "Pa",
                                                       "scale": scale, "offset": offset,
                                                       "origin": "calibration" if input_unit == "Pa" else "unit"}}}}
    run = analyze_formula({"id": "signed-pressure", "schema": schema, "expression": "x-c",
        "parameters": {"c": {"role": "fixed", "value": 1000., "unit": "Pa"}},
        "options": {"boundaries": [{"kind": "roots", "variable": "x0", "interval": [0, 2]},
            {"kind": "roots", "variable": "x0", "interval": [-1, 3]},
            {"kind": "limit", "variable": "x0", "point": 0, "side": "+"},
            {"kind": "limit", "variable": "x0", "point": 2, "side": "-"},
            {"kind": "limit", "variable": "x0", "point": 2, "side": "+"},
            {"kind": "derivative", "variable": "x0"},
            {"kind": "roots", "variable": "x0", "interval": [0, 2], "value": {"value": .5, "unit": "kPa"}}]}}, run_dir=tmp_path / "signed")
    roots, outside, low, high, absent, derivative, threshold = read_json(run / "result.json")["boundaries"]
    assert roots["expression"] == "{1}" and roots["effective_domain"] == "Interval(0, 2)"
    assert outside["outcome"] == absent["outcome"] == "unavailable"
    assert low["expression"] == left_value and high["expression"] == right_value
    assert low["request_public"]["point"] == 0 and low["effective_request"]["side"] == "+"
    assert derivative["expression"] == str(int(scale))
    assert threshold["expression"] == ("{3/2}" if scale > 0 else "{1/2}")
    assert threshold["request_public"]["value"] == {"value": .5, "unit": "kPa"}
    assert threshold["effective_request"]["value"] == 500.
    assert all(row["declared_input_domains"]["x"] == ["0", "2"] for row in (roots, outside, low, high, absent, derivative))
    view = load_report_view(run)
    [table] = [table for section in view["sections"] for table in section["tables"] if table["id"].endswith("_boundaries")]
    assert table["rows"][-2]["answer_quantity_display"] == "d(y [Pa]) / d(x [" + input_unit + "])"
    assert table["rows"][-1]["request_display"]["value_unit"] == "Pa" and "式の値=500.0 [Pa]" in table["rows"][-1]["question_title"]


@pytest.mark.parametrize(("expression", "outcomes", "raw"), [
    ("1/x", ["ok", "ok", "unavailable"], ["-oo", "oo", "zoo"]),
    ("1/(x*x)", ["ok", "ok", "ok"], ["oo", "oo", "oo"]),
    ("sin(1/x)", ["unavailable", "unavailable", "unavailable"], None)])
def test_boundary_limits_keep_extended_real_answers_and_retain_nonunique_raw_results(tmp_path, expression, outcomes, raw):
    from ml_platform_symbolic import analyze_formula

    run = analyze_formula({"id": "limit", "schema": {"variables": [{"id": "x0", "column": "x", "unit": "1", "domain": [-1, 1]}],
        "target": {"column": "y", "unit": "1"}}, "expression": expression, "parameters": {},
        "options": {"boundaries": [{"kind": "limit", "variable": "x0", "point": 0, "side": side}
                                    for side in ("-", "+", "+-")]}}, run_dir=tmp_path / "limit")
    values = read_json(run / "result.json")["boundaries"]
    assert [row["outcome"] for row in values] == outcomes
    if raw is not None:
        assert [row["expression"] for row in values] == raw
    else:
        assert all("AccumBounds" in row["expression"] and row["reason"] for row in values)


def test_boundary_requests_reject_ignored_options_and_unproved_joint_or_chart_approaches(tmp_path):

    from ml_platform_symbolic import analyze_formula
    from ml_platform_symbolic.coordinates import freeze_input_geometry

    source = {"id": "requests", "schema": {"variables": [{"id": "x0", "column": "x", "unit": "1", "domain": [-1, 1]}],
        "target": {"column": "y", "unit": "1"}}, "expression": "x", "parameters": {}, "options": {"boundaries": [
            {"kind": "derivative", "variable": "x0", "point": 0},
            {"kind": "roots", "variable": "x0", "interval": [-1, 1], "side": "+"}]}}
    run = analyze_formula(source, run_dir=tmp_path / "ignored")
    values = read_json(run / "result.json")["boundaries"]
    assert all(row["outcome"] == "unavailable" and "Unknown option" in row["reason"] for row in values)
    assert values[0]["request_public"]["point"] == 0  # Never substituted by derivative_at.
    source["options"]["boundaries"] = [{"kind": "limit", "variable": "x0", "point": 0, "side": "+"}]
    fixed = deepcopy(source)
    fixed["schema"]["variables"].append({"id": "x1", "column": "z", "unit": "1", "domain": [1, 3]})
    fixed["expression"] = "x*z"
    fixed["options"]["boundaries"][0]["at"] = {"x1": 4}
    value = read_json(analyze_formula(fixed, run_dir=tmp_path / "fixed-outside") / "result.json")["boundaries"][0]
    assert value["outcome"] == "unavailable" and "fixed boundary input" in value["reason"]
    singleton = deepcopy(source)
    singleton["schema"]["variables"][0]["domain"] = [0, 0]
    value = read_json(analyze_formula(singleton, run_dir=tmp_path / "singleton") / "result.json")["boundaries"][0]
    assert value["outcome"] == "unavailable" and "nontrivial approach" in value["reason"]
    joint = deepcopy(source)
    joint["schema"]["input_geometry"] = {"schema_version": 1, "source_variables": deepcopy(source["schema"]["variables"]),
        "map": None, "domain": {"kind": "affine", "columns": ["x"], "bounds": [[-1, 1]],
                                "inequalities": {"matrix": [[1.]], "rhs": [0.]}}}
    value = read_json(analyze_formula(joint, run_dir=tmp_path / "joint") / "result.json")["boundaries"][0]
    assert value["outcome"] == "unavailable" and "joint/chart" in value["reason"]
    geometry, variables = freeze_input_geometry({"data": {"units": {"x": "1"}, "source_units": {"x": "1"}, "coordinate_roles": {}},
        "domain": {"kind": "box", "columns": ["x"], "bounds": [[-1., 1.]]}, "input_map": {
            "kind": "affine_chart", "source_columns": ["x"], "target_columns": ["x"], "target_units": {"x": "1"},
            "forward": {"matrix": [[1.]], "offset": [0.]}, "inverse": {"matrix": [[1.]], "offset": [0.]}}}, source["schema"]["variables"])
    source["schema"].update(input_geometry=geometry, variables=variables)
    value = read_json(analyze_formula(source, run_dir=tmp_path / "chart") / "result.json")["boundaries"][0]
    assert value["outcome"] == "unavailable" and "joint/chart" in value["reason"]


def test_improper_integration_keeps_isolated_holes_and_rejects_excluded_intervals(tmp_path):

    from ml_platform_symbolic import analyze_formula

    source = {"id": "guarded-input", "schema": {
        "variables": [{"id": "x0", "column": "x", "unit": "1", "domain": [-1, 1]}],
        "target": {"column": "y", "unit": "1"}}, "equation": {"schema_version": 3, "ast": {"var": "x0"},
            "parameters": {}, "guards": [{"expression": {"var": "x0"}, "relation": "open", "lower": 0., "upper": None}]},
        "options": {"boundaries": [{"kind": "integral", "variable": "x0", "interval": [-1, 1], "improper": True},
            {"kind": "integral", "variable": "x0", "interval": [0, 1], "improper": True},
            {"kind": "integral", "variable": "x0", "interval": [.25, .5]}]}}
    values = read_json(analyze_formula(source, run_dir=tmp_path / "excluded-interval") / "result.json")["boundaries"]
    assert values[0]["outcome"] == "unavailable" and "expression" not in values[0]
    assert values[0]["missing_interval_set"] == "Interval(-1, 0)" and "excluded interval" in values[0]["reason"]
    assert values[0]["request_public"]["interval"] == [-1, 1]
    assert values[1]["outcome"] == "ok" and values[1]["expression"] == "1/2" and values[1]["missing_interval_set"] == "{0}"
    assert values[2]["outcome"] == "ok" and values[2]["expression"] == "3/32"
    isolated = deepcopy(source)
    isolated["equation"]["guards"] = [{"expression": {"var": "x0"}, "relation": "nonzero", "lower": 0., "upper": None}]
    isolated["options"]["boundaries"] = isolated["options"]["boundaries"][:1]
    [value] = read_json(analyze_formula(isolated, run_dir=tmp_path / "isolated-hole") / "result.json")["boundaries"]
    assert value["outcome"] == "ok" and value["expression"] == "0" and value["missing_interval_set"] == "{0}"


def test_extrema_requires_finite_attainment_without_restricting_other_infinite_interval_questions(tmp_path):
    from ml_platform_symbolic import analyze_formula

    schema = {"variables": [{"id": "x0", "column": "x", "unit": "1", "domain": [0, None]}],
              "target": {"column": "y", "unit": "1"}}
    run = analyze_formula({"id": "decay", "schema": schema, "expression": "exp(-x)", "parameters": {},
        "options": {"boundaries": [{"kind": "extrema", "variable": "x0", "interval": [0, "inf"]},
            {"kind": "extrema", "variable": "x0", "interval": [0, 1]},
            {"kind": "integral", "variable": "x0", "interval": [0, "inf"], "improper": True}]}}, run_dir=tmp_path / "decay")
    infinite, finite, integral = read_json(run / "result.json")["boundaries"]
    assert infinite["outcome"] == "unavailable" and "finite closed interval" in infinite["reason"]
    assert infinite["request_public"]["interval"] == [0, "inf"] and infinite["requested_interval"] == "Interval(0, oo)"
    assert all(key not in infinite for key in ("locations", "minimum", "maximum", "display_result"))
    assert finite["outcome"] == "ok" and finite["locations"] == ["0", "1"]
    assert finite["minimum"] == "exp(-1)" and finite["maximum"] == "1"
    assert integral["outcome"] == "ok" and integral["expression"] == "1"
    roots = analyze_formula({"id": "root", "schema": schema, "expression": "x-1", "parameters": {},
        "options": {"boundaries": [{"kind": "roots", "variable": "x0", "interval": [0, "inf"]}]}}, run_dir=tmp_path / "root")
    [value] = read_json(roots / "result.json")["boundaries"]
    assert value["outcome"] == "ok" and value["expression"] == "{1}"


@pytest.mark.parametrize(("expression", "domain", "order", "branches", "classical_domain", "excluded"), [
    ("abs(x)", [-1, 1], 1, {"1", "-1"}, "Union(Interval.open(-1, 0), Interval.open(0, 1))", "{-1, 0, 1}"),
    ("abs(x)", [-1, 1], 2, {"0"}, "Union(Interval.open(-1, 0), Interval.open(0, 1))", "{-1, 0, 1}"),
    ("sqrt(x)", [0, 1], 1, {"1/(2*sqrt(x))"}, "Interval.open(0, 1)", "{0, 1}"),
    ("abs(x*x)", [-1, 1], 1, {"2*x"}, "Interval.open(-1, 1)", "{-1, 1}"),
    ("abs(x*x)", [-1, 1], 2, {"2"}, "Interval.open(-1, 1)", "{-1, 1}"),
    ("abs(x*x*x)", [-1, 1], 1, {"3*x**2", "-3*x**2"}, "Interval.open(-1, 1)", "{-1, 1}"),
    ("abs(x*x*x)", [-1, 1], 2, {"6*x", "-6*x"}, "Interval.open(-1, 1)", "{-1, 1}"),
    ("abs(x*x*x)", [-1, 1], 3, {"6", "-6"}, "Union(Interval.open(-1, 0), Interval.open(0, 1))", "{-1, 0, 1}"),
    ("x*x", None, 2, {"2"}, "Reals", "EmptySet"),
    ("1/x", None, 1, {"-1/x**2"}, "Union(Interval.open(-oo, 0), Interval.open(0, oo))", "EmptySet"),
    ("exp(x)", None, 1, {"exp(x)"}, "Reals", "EmptySet"),
    ("log(x)", None, 1, {"1/x"}, "Interval.open(0, oo)", "EmptySet"),
])
def test_classical_derivative_domains_keep_formal_results_and_exact_join_evidence(tmp_path, expression, domain, order, branches, classical_domain, excluded):
    import sympy as sp
    from ml_platform_symbolic import analyze_formula, export_outputs

    run = analyze_formula({"id": "derivative", "schema": {
        "variables": [{"id": "x0", "column": "x", "unit": "1", "domain": domain}], "target": {"column": "y", "unit": "1"}},
        "expression": expression, "parameters": {}, "options": {"boundaries": [{"kind": "derivative", "variable": "x0", "order": order}]}},
        run_dir=tmp_path / "derivative")
    [saved] = read_json(run / "result.json")["boundaries"]
    evidence = saved["display_derivative"]
    assert saved["outcome"] == "ok" and evidence["unknown_domain"] == "EmptySet"
    actual_domain = sp.sympify(evidence["domain"], locals={"Reals": sp.S.Reals})
    expected_domain = sp.sympify(classical_domain, locals={"Reals": sp.S.Reals})
    assert actual_domain.symmetric_difference(expected_domain) is sp.S.EmptySet and evidence["excluded_domain"] == excluded
    assert {row["expression"] for row in evidence["branches"]} == branches
    assert all("DiracDelta" not in row["expression"] for row in evidence["branches"])
    if expression == "abs(x)" and order == 2 or expression == "abs(x*x*x)" and order >= 2:
        assert "DiracDelta" in saved["expression"]  # Preserve the raw formal/distributional answer.
    if expression == "abs(x*x*x)":
        for step in evidence["steps"][:2]:
            [point] = [point for point in step["point_checks"] if point["point"] == "0"]
            assert point["outcome"] == "proved" and point["left"] == point["right"] == point["value"] == "0"
        if order == 3:
            [point] = [point for point in evidence["point_checks"] if point["point"] == "0"]
            assert point["outcome"] == "excluded" and (point["left"], point["right"]) == ("-6", "6")
    view = load_report_view(run)
    [table] = [table for section in view["sections"] for table in section["tables"] if table["id"].endswith("_boundaries")]
    answer = table["rows"][0]["answer_display"]
    assert answer["形式微分（成立証明とは別）"] == saved["display_expression"]
    assert answer["成立域"] == evidence["domain"] and answer["証拠付き除外域"] == excluded and answer["未証明域"] == "EmptySet"
    if expression == "abs(x*x*x)" and order == 2:
        output = export_outputs(run, output_dir=tmp_path / "output", figures=False)
        guide = (output / "README.txt").read_text(encoding="utf-8")
        main = guide.split("問いと保存された答え:", 1)[1].split("保存と次の利用:", 1)[0]
        assert all(label in main for label in ("古典導関数の枝", "接合点の確認値", "証拠付き除外域", "未証明域"))
        assert "v0" not in main and "source_0" not in main


def test_unresolved_classical_domain_is_partial_and_not_a_proof_of_nondifferentiability(tmp_path):
    from ml_platform_symbolic import analyze_formula

    run = analyze_formula({"id": "periodic-joins", "schema": {
        "variables": [{"id": "x0", "column": "x", "unit": "1", "domain": None}], "target": {"column": "y", "unit": "1"}},
        "expression": "abs(sin(x))", "parameters": {}, "options": {"boundaries": [{"kind": "derivative", "variable": "x0"}]}},
        run_dir=tmp_path / "periodic")
    [saved] = read_json(run / "result.json")["boundaries"]
    evidence = saved["display_derivative"]
    assert saved["expression"] and saved["outcome"] == "unavailable" and saved["reason"]
    assert evidence["unknown_domain"] != "EmptySet" and evidence["excluded_domain"] == "EmptySet"
    assert evidence["unresolved"]  # Unsolved finite-branch decomposition is not a nonsmoothness proof.


def test_classical_derivative_join_uses_shifted_negative_public_coordinates(tmp_path):
    from ml_platform_symbolic import analyze_formula

    run = analyze_formula({"id": "calibrated-corner", "schema": {
        "variables": [{"id": "x0", "column": "pressure", "unit": "Pa", "domain": [-2, 2]}],
        "target": {"column": "response", "unit": "Pa"}, "unit_coordinates": {"columns": {
            "pressure": {"origin": "calibration", "source_unit": "Pa", "problem_unit": "Pa", "scale": -2., "offset": 2.}}}},
        "expression": "abs(pressure)", "parameters": {}, "options": {"boundaries": [{"kind": "derivative", "variable": "x0"}]}},
        run_dir=tmp_path / "calibrated")
    [saved] = read_json(run / "result.json")["boundaries"]
    evidence = saved["display_derivative"]
    assert evidence["domain"] == "Union(Interval.open(0, 1), Interval.open(1, 2))"
    assert evidence["excluded_domain"] == "{0, 1, 2}" and evidence["unknown_domain"] == "EmptySet"
    [point] = [point for point in evidence["point_checks"] if point["point"] == "1"]
    assert point["outcome"] == "excluded" and (point["left"], point["right"]) == ("-2", "2")
    assert saved["input_units"] == {"pressure": "Pa"} and saved["output_unit"] == "Pa"


@pytest.mark.parametrize("expression", ["sqrt(x)", "x**.5"])
def test_power_realness_uses_local_positive_bases_for_each_approach(tmp_path, expression):
    from ml_platform_symbolic import analyze_formula

    run = analyze_formula({"id": "positive-local-power", "schema": {
        "variables": [{"id": "x0", "column": "x", "unit": "1", "domain": [-1, 2]}],
        "target": {"column": "y", "unit": "1"}}, "expression": expression, "parameters": {}, "options": {
            "boundaries": [{"kind": "limit", "variable": "x0", "point": 1, "side": side} for side in ("-", "+")],
            "quantities": {"slope": {"unit": "1", "definition": {"derivative_at": {"column": "x", "point": {"x": 1}, "side": "both"}}}}}},
        run_dir=tmp_path / "local-power")
    saved = read_json(run / "result.json")
    assert [row["expression"] for row in saved["boundaries"]] == ["1", "1"]
    assert all(row["outcome"] == "ok" for row in saved["boundaries"])
    [slope] = saved["quantities"]
    assert slope["valid"] and slope["value"] == .5


@pytest.mark.parametrize("expression", ["x**(1/3)", "x**x", "x**a"])
def test_power_domains_keep_positive_derivatives_and_original_negative_fibers(tmp_path, expression):
    import sympy as sp
    from ml_platform_symbolic import analyze_formula

    parameters = {"a": {"role": "free", "unit": "1", "bounds": [.5, 1.5]}} if expression == "x**a" else {}
    run = analyze_formula({"id": "real-power", "schema": {
        "variables": [{"id": "x0", "column": "x", "unit": "1", "domain": [-1, 1]}],
        "target": {"column": "y", "unit": "1"}}, "expression": expression, "parameters": parameters, "options": {
            "boundaries": [{"kind": "derivative", "variable": "x0"}, {"kind": "limit", "variable": "x0", "point": 0, "side": "-"}],
            "quantities": {"left": {"unit": "1", "definition": {"limit_at": {"column": "x", "point": {"x": 0}, "side": "left"}}}}}},
        run_dir=tmp_path / "power")
    saved = read_json(run / "result.json")
    derivative, left = saved["boundaries"]
    evidence = derivative["display_derivative"]
    assert derivative["expression"] and evidence["domain"] == "Interval.open(0, 1)"
    x, a = sp.symbols("x a", real=True)
    names = {"x": x, "a": a}
    original = sp.sympify(derivative["display_admissible_domain"], locals=names)
    differentiated = sp.sympify(evidence["domain"], locals=names)
    unknown = sp.sympify(evidence["unknown_domain"], locals=names)
    if expression == "x**(1/3)":
        # Ordinary real pow excludes every negative base here. Its elementary
        # derivative is finite on (0,1); neither endpoint is a two-sided point.
        assert original == sp.Interval(0, 1)
        assert differentiated.is_subset(original) is True
        assert evidence["excluded_domain"] == "{0, 1}"
        assert derivative["outcome"] == "ok" and unknown is sp.S.EmptySet
        assert evidence["input_realness_unproved"] == "EmptySet"
        positive = sp.Symbol("x", positive=True)
        formal = sp.sympify(derivative["display_expression"], locals={"x": positive})
        assert sp.simplify(formal - positive**sp.Rational(-2, 3) / 3) == 0
    else:
        assert derivative["outcome"] == "unavailable" and unknown is not sp.S.EmptySet
        assert evidence["input_realness_unproved"] != "EmptySet"
        if expression == "x**a":
            # At a=1 negative bases are legal and F=x. A partial generic
            # certificate must preserve those fibers without claiming them.
            original_at_one = original.xreplace({a: sp.S.One})
            assert original_at_one == sp.Interval(-1, 1)
            assert differentiated.is_subset(original_at_one) is True
            assert unknown.xreplace({a: sp.S.One}).contains(-sp.S.Half) is sp.true
            positive = sp.Symbol("x", positive=True)
            formal = sp.sympify(derivative["display_expression"], locals={"x": positive, "a": a})
            assert sp.simplify(formal - sp.diff(sp.exp(a*sp.log(positive)), positive)) == 0
    assert left["outcome"] == "unavailable" and "expression" not in left
    [quantity] = saved["quantities"]
    assert not quantity["valid"] and quantity["value"] is None and quantity["reason"]


def test_positive_free_power_and_explicit_real_root_keep_their_distinct_meanings(tmp_path):
    from ml_platform_symbolic import analyze_formula
    from ml_platform_symbolic.hypotheses import load_prediction

    schema = {"variables": [{"id": "x0", "column": "x", "unit": "1", "domain": [.5, 2]}], "target": {"column": "y", "unit": "1"}}
    positive = analyze_formula({"id": "positive", "schema": schema, "expression": "x**a",
        "parameters": {"a": {"role": "free", "unit": "1", "bounds": [.5, 1.5]}},
        "options": {"boundaries": [{"kind": "derivative", "variable": "x0"}]}}, run_dir=tmp_path / "positive")
    [value] = read_json(positive / "result.json")["boundaries"]
    assert value["outcome"] == "ok" and value["display_derivative"]["unknown_domain"] == "EmptySet"
    assert value["display_derivative"]["domain"] == "Interval.open(1/2, 2)" and "a" in value["display_expression"]
    schema["variables"][0]["domain"] = [-1, 1]
    for name, expression in (("generic", {"op": "pow", "args": [{"var": "x0"}, {"op": "div", "args": [{"const": 1}, {"const": 3}]}]}),
                             ("real-root", {"op": "rootn", "args": [{"var": "x0"}, {"const": 3}]})):
        run = analyze_formula({"id": name, "schema": schema, "equation": {"schema_version": 3, "ast": expression, "parameters": {}},
            "options": {}}, run_dir=tmp_path / name)
        saved = read_json(run / "result.json")
        _, valid = load_prediction(run / saved["prediction"]).evaluate_working(np.asarray([[-.5], [.5]]))
        assert valid.tolist() == ([False, True] if name == "generic" else [True, True])
