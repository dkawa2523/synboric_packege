"""Named quantities have meanings independently of confidence and measurement noise."""
from copy import deepcopy

import numpy as np
import pytest
from ml_platform_symbolic import create_study, evaluate_equations
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.question_results import answer_evidence, conditional_request, inference_request, read_quantity_result
from ml_platform_symbolic.report_data import resolve_report_view
from ml_platform_symbolic.report_storage import read_report_document
from scipy.stats import chi2


def quantity_plan(config):
    return {"problem": deepcopy(config), "sources": [{"manual": {
        "id": "line", "expression": "a*x+b", "parameters": {
            "a": {"value": 2., "unit": "1", "trainable": True, "bounds": [-10, 10]},
            "b": {"value": 3., "unit": "1", "trainable": True, "bounds": [-10, 10]}}}}]}, {
        "sum": {"definition": {"expression": "a+b"}, "unit": "1"},
        "at_two": {"definition": {"prediction_at": {"x": 2.}}, "unit": "1"}}


def test_point_values_need_no_inference_request_and_preserve_frozen_coefficients(synthetic_problem, tmp_path):
    import csv
    import shutil

    from ml_platform_symbolic import export_outputs
    from ml_platform_symbolic.question_results import quantity_correspondence, quantity_signature

    plan, declarations = quantity_plan(synthetic_problem)
    plan["problem"]["data"]["quantity_kinds"] = {"y": "normalized response"}
    plan["sources"][0]["manual"]["parameters"]["a"]["quantity_kind"] = "curve scale"
    declarations["sum"]["label"] = "Coefficient sum"
    declarations["sum"]["quantity_kind"] = "coefficient sum"
    declarations["direct"] = {"definition": {"expression": "a"}, "unit": "1"}
    declarations["wrong_kind"] = {**deepcopy(declarations["at_two"]), "quantity_kind": "normalized input"}
    study = create_study(plan, run_dir=tmp_path / "study")
    context, records, _, _ = load_study(study)
    assert "questions" not in context and "quantities" not in context
    before = records[0]["equation"]
    analysis = evaluate_equations(study, {"kind": "quantity", "quantities": declarations}, run_dir=tmp_path / "values")
    result = read_quantity_result(analysis)
    assert result["outcome"] == "unavailable"
    quantities = {q["quantity_id"]: q for q in result["results"][0]["quantities"]}
    assert quantities["sum"]["value"] == 5.
    assert quantities["sum"]["label"] == quantities["sum"]["compiled_definition"]["label"] == "Coefficient sum"
    assert quantities["sum"]["quantity_kind"] == "coefficient sum"
    assert quantities["at_two"]["value"] == 7.
    point = quantities["at_two"]
    assert point["quantity_kind"] == point["compiled_definition"]["quantity_kind"] == "normalized response"
    assert quantities["direct"]["value"] == 2. and quantities["direct"]["quantity_kind"] == "curve scale"
    assert quantities["wrong_kind"]["value"] is None and "kind conflicts" in quantities["wrong_kind"]["reason"]
    assert quantity_signature(declarations["wrong_kind"]) != quantity_signature(declarations["at_two"])
    assert quantity_correspondence(point, {**point, "quantity_kind": "normalized input"}) == (None, "Declared quantity kinds differ")
    answer = next(answer for answer in result["answers"] if answer["request_item"] == "quantities/sum")
    assert answer_evidence(result, answer) == quantities["sum"]
    assert all(quantities[key]["valid"] and quantities[key]["quantity_binding"]["sha256"] for key in ("sum", "at_two"))
    assert all("request" not in quantities[key]["compiled_definition"] for key in ("sum", "at_two"))
    assert load_study(study)[1][0]["equation"] == before
    assert not list(tmp_path.rglob("fit_*.json"))
    assert read_quantity_result(analysis / "result.json") == result
    detached = tmp_path / "detached-values"
    shutil.copytree(analysis, detached)
    study.rename(tmp_path / "study-hidden")
    output = tmp_path / "detached-output"
    export_outputs(detached, output_dir=output, figures=False)
    saved_rows = []
    for table in (output / "tables").glob("*.csv"):
        with table.open(encoding="utf-8-sig", newline="") as stream:
            saved_rows.extend(csv.DictReader(stream))
    assert any(row.get("saved_answer_id") == answer["id"] and row.get("quantity_id") == "sum"
               and row.get("quantity_kind") == "coefficient sum" and float(row["value"]) == 5. for row in saved_rows)
    assert (output / "report.html").is_file() and (output / "equations.txt").is_file()
    assert read_quantity_result(detached) == result
    original = (analysis / "result.json").read_bytes()
    (analysis / "result.json").write_bytes(original.replace(b'5.0', b'9.0', 1))
    with pytest.raises(ValueError, match="changed"):
        read_quantity_result(analysis)
    changed = read_json(detached / "result.json")
    indexed = next(row for row in changed["answers"] if row["id"] == answer["id"])
    indexed["evidence_ref"][-1] = next(row["evidence_ref"][-1] for row in changed["answers"] if row["id"] != answer["id"])
    write_json(detached / "result.json", changed)
    manifest = read_json(detached / "manifest.json")
    manifest["files"]["result.json"] = digest(detached / "result.json")
    write_json(detached / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Saved answers differ"):
        read_quantity_result(detached)


def test_quantity_invalid_value_is_retained_without_an_inference_model(synthetic_problem, tmp_path):
    plan, _ = quantity_plan(synthetic_problem)
    quantities = {"undefined": {"definition": {"expression": "1/(a-a)"}, "unit": "1"}}
    study = create_study(plan, run_dir=tmp_path / "study")
    analysis = evaluate_equations(study, {"kind": "quantity", "quantities": quantities}, run_dir=tmp_path / "invalid")
    [item] = read_json(analysis / "result.json")["results"][0]["quantities"]
    assert item["value"] is None and item["valid"] is False
    assert item["reason"]


def test_two_inference_questions_reuse_one_quantity_and_keep_independent_conditions(synthetic_problem, tmp_path):
    plan, quantities = quantity_plan(synthetic_problem)
    plan["problem"]["requirements"]["required_responses"] = {
        "points": [{"x": 0.}], "bounds": [-10, None], "enforcement": "hard"}
    questions = {name: conditional_request("sum", confidence_level=confidence,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "1"},
        scope={"extent": "local_numerical"}) for name, confidence in (("sum80", .8), ("sum95", .95))}
    study = create_study(plan, run_dir=tmp_path / "study")
    context, _, _, arrays = load_study(study)
    analysis = evaluate_equations(study, {"kind": "interval", "method": "profile", "quantities": quantities,
        "questions": {name: {**request, "range": [-10, 10]} for name, request in questions.items()}},
        run_dir=tmp_path / "intervals")
    result = read_json(analysis / "result.json")
    assert result["outcome"] == "ok", result
    design = np.column_stack([arrays["train_X"][:, 0], np.ones(len(arrays["train_y"]))])
    center = np.linalg.lstsq(design, arrays["train_y"], rcond=None)[0].sum()
    variance = .01 * np.ones(2) @ np.linalg.inv(design.T @ design) @ np.ones(2)
    answers = {q["question_id"]: q for item in result["results"] for q in item["questions"]}
    assert set(answers) == {"sum80", "sum95"}
    for name, confidence in (("sum80", .8), ("sum95", .95)):
        question = answers[name]
        assert question["quantity"] == "sum"
        assert question["request"] == inference_request({"quantities": quantities, "questions": questions}, name)
        radius = np.sqrt(chi2.ppf(confidence, 1) * variance)
        np.testing.assert_allclose(question["numerical_endpoints"], [center-radius, center+radius], atol=1e-4)


def test_inference_cannot_redeclare_quantity_or_select_unknown_definition(synthetic_problem, tmp_path):
    with pytest.raises(ValueError, match="quantity ID"):
        conditional_request({"expression": "a"}, confidence_level=.9,
            observation_model={"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "1"})
    plan, quantities = quantity_plan(synthetic_problem)
    questions = {"bad": conditional_request("absent", confidence_level=.9,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "1"})}
    study = create_study(plan, run_dir=tmp_path / "study")
    with pytest.raises(ValueError, match="declared quantity"):
        evaluate_equations(study, {"kind": "interval", "method": "profile", "quantities": quantities,
            "questions": {name: {**request, "range": [-10, 10]} for name, request in questions.items()}},
            run_dir=tmp_path / "bad")


def test_observation_free_quantities_keep_unbound_values_and_use_ordinary_bound_prediction(tmp_path):
    from ml_platform_symbolic import analyze_formula, bind_formula, load_prediction
    from ml_platform_symbolic.formula import read_formula_analysis

    source = {"id": "law", "expression": "a*x+b", "parameters": {
        "a": {"role": "free", "unit": "1", "bounds": [0, 5]},
        "b": {"role": "fixed", "value": 3., "unit": "1"}},
        "schema": {"variables": [{"id": "x0", "column": "x", "unit": "1", "domain": [0, 3]}],
                   "target": {"column": "y", "unit": "1"}},
        "options": {"quantities": {
            "sum": {"unit": "1", "definition": {"expression": "a+b"}},
            "fixed": {"unit": "1", "definition": {"expression": "b"}},
            "response": {"unit": "1", "definition": {"prediction_at": {"x": 2.}}}}}}
    declared = analyze_formula(source, run_dir=tmp_path / "declared")
    declaration, result = read_formula_analysis(declared)
    rows = {row["quantity_id"]: row for row in result["quantities"]}
    assert rows["sum"]["status"] == rows["response"]["status"] == "unbound"
    assert rows["sum"]["value"] is None and rows["sum"]["missing_parameters"] == ["a"]
    assert rows["sum"]["compiled_definition"]["ast"]
    assert rows["fixed"]["value"] == 3. and rows["fixed"]["valid"]
    assert "value" not in declaration["equation"]["parameters"]["a"]
    from ml_platform_symbolic.reporting import load_report_view

    view = load_report_view(declared)
    projected = {row["quantity_id"]: row for section in view["sections"] for table in section["tables"]
                 if table["id"].endswith("_formula_quantities") for row in table["rows"]}
    assert "係数点は未確定" in projected["fixed"]["point_scope_display"] and projected["fixed"]["value"] == 3.
    assert projected["sum"]["status"] == "unbound" and "係数点は未確定" in projected["sum"]["point_scope_display"]
    bound = bind_formula(declared, {"a": 2.}, run_dir=tmp_path / "bound")
    analyzed = analyze_formula({"source": str(bound), "options": source["options"]}, run_dir=tmp_path / "values")
    _, result = read_formula_analysis(analyzed)
    values = {row["quantity_id"]: row["value"] for row in result["quantities"]}
    assert values == {"sum": 5., "fixed": 3., "response": 7.}
    predictor = load_prediction(bound / "prediction.json")
    assert values["response"] == predictor.evaluate_working(np.array([[2.]]))[0][0]
    assert not list(tmp_path.rglob("train.npz")) and not list(tmp_path.rglob("fit_*.json"))


def test_explicit_subject_quantities_connect_different_structures_without_coefficient_name_inference(synthetic_problem, tmp_path):
    from ml_platform_symbolic import compare_equations
    from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result

    plan, _ = quantity_plan(synthetic_problem)
    plan["problem"]["requirements"]["required_responses"] = {
        "points": [{"x": 0.}], "bounds": [-10, None], "enforcement": "hard"}
    plan["sources"].append({"manual": {"id": "proportional", "expression": "c*(x+1)", "parameters": {
        "c": {"value": 2.5, "unit": "1", "trainable": True, "bounds": [-10, 10]}}}})
    quantities = {"at_one": {"unit": "1", "label": "Response at x=1", "definitions": {
        "line@manual": {"expression": "a+b"}, "proportional@manual": {"expression": "2*c"}}}}
    questions = {"response80": conditional_request("at_one", confidence_level=.8,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "1"},
        scope={"extent": "local_numerical"})}
    study = create_study(plan, run_dir=tmp_path / "study")
    values = evaluate_equations(study, {"kind": "quantity", "quantities": quantities}, run_dir=tmp_path / "values")
    rows = [item["quantities"][0] for item in read_quantity_result(values)["results"]]
    assert [row["value"] for row in rows] == [5., 5.]
    bindings = [row["quantity_binding"] for row in rows]
    assert bindings[0]["sha256"] != bindings[1]["sha256"]
    assert bindings[0]["common_quantity_sha256"] == bindings[1]["common_quantity_sha256"]
    intervals = evaluate_equations(study, {"kind": "interval", "method": "profile", "quantities": quantities,
        "questions": {name: {**request, "range": [-10, 10]} for name, request in questions.items()}},
        run_dir=tmp_path / "intervals")
    result = read_evaluation_result(intervals)
    assert result["outcome"] == "ok", result
    context, _, _, arrays = load_study(study)
    x, y = arrays["train_X"][:, 0], arrays["train_y"]
    for item in result["results"]:
        design = np.column_stack([x, np.ones(len(x))]) if item["id"] == "line@manual" else (x+1)[:, None]
        gradient = np.ones(2) if item["id"] == "line@manual" else np.array([2.])
        center = gradient @ np.linalg.lstsq(design, y, rcond=None)[0]
        radius = np.sqrt(chi2.ppf(.8, 1) * .01 * gradient @ np.linalg.inv(design.T @ design) @ gradient)
        [question] = item["questions"]
        assert question["request"] == inference_request({"quantities": quantities, "questions": questions}, "response80")
        np.testing.assert_allclose(question["numerical_endpoints"], [center-radius, center+radius], atol=1e-4)
    compared = compare_equations(study, run_dir=tmp_path / "comparison",
        pair_ids=["line@manual", "proportional@manual"], evaluations=[intervals, values])
    pairs = read_json(compared / "comparison.json")["analysis_comparisons"]
    point = next(pair for pair in pairs if pair["axis"] == "quantity_point")
    assert point["comparable"] and point["difference"] == 0.
    from ml_platform_symbolic.reporting import export_outputs, load_report_view

    view = load_report_view(compared)
    interval_table = next(table for section in view["sections"] for table in section["tables"]
                          if table["id"] == "quantity_interval_comparisons")
    [interval_pair] = interval_table["rows"]
    operand_table = next(table for section in view["sections"] for table in section["tables"]
                         if table["id"] == "quantity_interval_operands")
    assert {row["subject_id"] for row in operand_table["rows"]} == {interval_pair["left"], interval_pair["right"]}
    assert "target_state_display" in operand_table["primary_columns"] and "result_display" in operand_table["primary_columns"]
    assert all("point_scope_display" not in row for row in operand_table["rows"])
    assert interval_table["role"] == "evidence" and operand_table["role"] == "answer"
    candidates = {card["id"]: card for card in view["subjects"]}
    by_id = {item["id"]: item for item in result["results"]}
    for side in ("left", "right"):
        item = by_id[interval_pair[side]]
        question = item["questions"][0]
        assert interval_pair[side + "_optimum_value"] == question["optimum_value"]
        assert interval_pair[side + "_definition"] == question["definition"]
        fit_id = interval_pair[side + "_fit_subject_id"]
        assert fit_id != interval_pair[side] and candidates[fit_id]["parent_id"] == interval_pair[side]
        assert "selection" not in candidates[fit_id]
        reference = interval_pair[side + "_answer_ref"]
        owner = next(a["result"] for a in view["attachments"] if a["id"] == reference["attachment_id"])
        for key in reference["evidence_path"]:
            owner = owner[key]
        assert owner["optimum_value"] == question["optimum_value"]
        assert interval_pair[side + "_request"] == question["request"]
        operand = next(row for row in operand_table["rows"] if row["subject_id"] == interval_pair[side])
        assert operand["optimum_value"] == question["optimum_value"] and operand["endpoints"] == question["endpoints"]
        assert operand["left_fit_subject_id"] == interval_pair["left_fit_subject_id"]
        assert operand["right_fit_subject_id"] == interval_pair["right_fit_subject_id"]
        assert "Train基準fit" in operand["target_state_display"] and "80%" in operand["condition_summary"]
    assert point["left_value"] == point["right_value"] == 5.
    quantity_items = [(section, item) for section in view["sections"] for item in section["answer_items"]
                      if "questions/response80" in item.get("request_items", [])]
    assert len(quantity_items) == 1
    primary_section, primary_item = quantity_items[0]
    assert primary_section["id"] in view["reading_order"]
    assert set(primary_item["request_items"]) >= {"questions/response80", "quantities/at_one"}
    assert set(primary_item["comparison_subject_ids"]) == {interval_pair["left"], interval_pair["right"],
        interval_pair["left_fit_subject_id"], interval_pair["right_fit_subject_id"]}
    table_by_id = {table["id"]: table for section in view["sections"] for table in section["tables"]}
    primary_rows = [table_by_id[ref["table_id"]]["rows"][index]
                    for ref in primary_item["answer_refs"] for index in ref["row_indices"]]
    assert [row["value"] for row in primary_rows if row.get("request_item") == "quantities/at_one"] == [5., 5.]
    assert {row["fit_subject_id"] for row in primary_rows if row.get("kind") == "conditional_interval"} == {
        interval_pair["left_fit_subject_id"], interval_pair["right_fit_subject_id"]}
    assert all(ref["table_id"] != "quantity_interval_operands" for ref in primary_item["answer_refs"])
    assert any(ref["table_id"] == "quantity_interval_operands" for ref in primary_item["detail_refs"])
    diagnostic_tables = [table for name, table in table_by_id.items() if "_fit_observations_" in name]
    assert len(diagnostic_tables) == len(result["results"])
    for item in result["results"]:
        fit_id = item["prediction_record"]["id"]
        assert candidates[fit_id]["subject"] == item["prediction_record"]["subject"] == item["fit_diagnostics"]["fit_subject"]
        [fit_table] = [table for table in diagnostic_tables if table["rows"][0]["fit_subject_id"] == fit_id]
        points = fit_table["rows"]
        diagnostic = item["fit_diagnostics"]
        assert [row["sample_id"] for row in points] == diagnostic["sample_ids"]
        assert [row["residual"] for row in points] == diagnostic["residual"]
        assert [row["prediction"] for row in points] == diagnostic["prediction"]
        assert [row["working_input"] for row in points] == diagnostic["X"]
        assert [row["original_input"] for row in points] == [{"x": row[0]} for row in result["fit_observations"]["input_text"]]
        assert [row["original_target"] for row in points] == result["fit_observations"]["target_text"]
        [question] = item["questions"]
        assert all(row["fit_subject_id"] == fit_id and row["subject_id"] == item["id"] and row["data_role"] == "train"
                   and row["inference_conditions"] == {"observation_model": question["request"]["observation_model"]}
                   and row["inference_question_refs"][0]["fit_sha256"] == question["fit_sha256"] == item["fit_sha256"]
                   for row in points)
    output = export_outputs(compared, output_dir=tmp_path / "output", figures=False)
    import csv
    import json

    # Main references can cross owners; their complete source tables remain ordinary files.
    for reference in primary_item["answer_refs"] + primary_item["detail_refs"]:
        table = table_by_id[reference["table_id"]]
        with (output / "tables" / (table["id"] + ".csv")).open(encoding="utf-8", newline="") as stream:
            saved_rows = list(csv.DictReader(stream))
        assert len(saved_rows) == len(table["rows"])
        text = (output / "metadata" / (table["id"] + ".txt")).read_text(encoding="utf-8")
        for index in reference["row_indices"]:
            original_row, saved_row = table["rows"][index], saved_rows[index]
            for field in ("value", "optimum_value", "endpoints"):
                if field in original_row and (field == "endpoints" or original_row[field] is None or isinstance(original_row[field], (int, float))):
                    restored = json.loads(saved_row[field]) if saved_row[field] else None
                    assert restored == original_row[field]
                    assert field + ": " + json.dumps(original_row[field], ensure_ascii=False, allow_nan=False) in text

    with (output / "tables/quantity_interval_comparisons.csv").open(encoding="utf-8", newline="") as stream:
        [saved_pair] = csv.DictReader(stream)
    assert saved_pair["left_fit_subject_id"] == interval_pair["left_fit_subject_id"]
    assert float(saved_pair["right_optimum_value"]) == interval_pair["right_optimum_value"]
    separate = [evaluate_equations(study, {"kind": "quantity", "quantities": quantities, "ids": [identifier]},
                                  run_dir=tmp_path / f"value_{index}")
                for index, identifier in enumerate(["line@manual", "proportional@manual"])]
    split = compare_equations(study, run_dir=tmp_path / "split", evaluations=separate,
        pair_ids=["line@manual", "proportional@manual"])
    [pair] = read_json(split / "comparison.json")["analysis_comparisons"]
    assert pair["axis"] == "quantity_point" and pair["difference"] == point["difference"]
    assert pair["left_sources"] and pair["right_sources"]


def test_explicit_subject_quantity_mapping_rejects_unknown_target_and_keeps_missing_mapping_unavailable(synthetic_problem, tmp_path):
    plan, _ = quantity_plan(synthetic_problem)
    quantities = {"slope": {"unit": "1", "definitions": {"absent": {"expression": "a"}}}}
    study = create_study(plan, run_dir=tmp_path / "unknown")
    with pytest.raises(ValueError, match="record|subject|ID"):
        evaluate_equations(study, {"kind": "quantity", "quantities": quantities}, run_dir=tmp_path / "unknown_q")
    quantities["slope"]["definitions"] = {"line@manual": {"expression": "a"}}
    plan["sources"].append({"manual": {"id": "fixed", "expression": "x+1"}})
    study = create_study(plan, run_dir=tmp_path / "study")
    values = evaluate_equations(study, {"kind": "quantity", "quantities": quantities}, run_dir=tmp_path / "values")
    rows = {item["id"]: item["quantities"][0] for item in read_quantity_result(values)["results"]}
    assert rows["line@manual"]["value"] == 2.
    assert rows["fixed@manual"]["value"] is None and not rows["fixed@manual"]["valid"]
    assert "no explicit definition" in rows["fixed@manual"]["reason"]


def test_fixed_response_quantities_use_saved_ensemble_view_and_do_not_invent_an_implicit_branch(tmp_path):
    from ml_platform_symbolic.execution_views import bind_view
    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.question_results import run
    from test_ensemble import calibrated_ensemble

    prediction = calibrated_ensemble(["x0", "3*x0"], [.25, .75])._prediction()
    quantities = {"response": {"unit": "1", "definition": {"prediction_at": {"x": 2.}}}}
    context = {**prediction.schema, "quantities": quantities}
    result = run(context, [prediction.record], [], {}, tmp_path, {})
    [row] = result["results"][0]["quantities"]
    assert row["valid"] and row["value"] == 5.
    assert row["value"] == prediction.evaluate_working(np.array([[2.]]))[0][0]
    assert row["compiled_definition"]["ast"] is None  # No single-expression surrogate for the ensemble.
    residual = parse_expression("target*target-x0", [*prediction.schema["variables"], {"id": "target", "column": "y", "unit": "1"}], trainable=False)
    implicit = bind_view({"id": "relation", "kind": "implicit", "residual": residual, "predictor": None,
                          "prediction_unavailable_reason": "No branch declared", "applicable_schema": prediction.schema})
    result = run(context, [implicit], [], {}, tmp_path, {})
    [row] = result["results"][0]["quantities"]
    assert not row["valid"] and row["value"] is None and row["reason"]


def response_plan(expression, quantities, parameters=None, schema=None):
    return {"id": "law", "expression": expression, "parameters": parameters or {},
            "schema": schema or {"variables": [{"id": "x0", "column": "x", "unit": "1", "domain": [0, None]}],
                                 "target": {"column": "y", "unit": "1"}},
            "options": {"quantities": quantities}}


def response_quantity(kind, point=0., side="right", *, unit="1", role=None):
    result = {"unit": unit, "definition": {kind: {"column": "x", "point": {"x": point}, "side": side}}}
    if role is not None:
        result["coordinate_role"] = role
    return result


@pytest.mark.parametrize("expression", ["a*abs(x)", "abs(a*x)"])
def test_saved_coefficient_point_response_is_separate_from_undefined_family(tmp_path, expression):
    from copy import deepcopy

    from ml_platform_symbolic import analyze_formula, load_prediction, read_formula_analysis
    from ml_platform_symbolic.expressions import with_parameters
    from ml_platform_symbolic.question_results import compile_quantity, quantity_function, require_inference_quantity

    quantity = response_quantity("derivative_at", side="both")
    source = response_plan(expression, {"slope": quantity}, {
        "a": {"value": 0., "role": "free", "unit": "1", "bounds": [-1, 1]}})
    source["schema"]["variables"][0]["domain"] = [-1, 1]
    run = analyze_formula(source, run_dir=tmp_path / "zero")
    declaration, result = read_formula_analysis(run)
    [row] = result["quantities"]
    # F is identically zero, so (F(h)-F(0))/h is exactly zero for all h != 0.
    assert row["status"] == "computed" and row["value"] == 0. and row["valid"]
    assert row["definition"] == {**quantity["definition"], "input_units": {"x": "1"}}
    assert row["coefficient_family"]["status"] == "unknown"
    assert row["point_response"]["coefficient_values"] == {"a": 0.}
    assert row["point_response"]["display_expression"] == "0"
    assert row["compiled_definition"]["ast"] is None
    assert declaration["equation"]["parameters"]["a"]["trainable"]
    model = load_prediction(run / result["prediction"])
    values, valid = model.evaluate_working(np.array([[-1.], [0.], [1.]]))
    np.testing.assert_array_equal(values, [0., 0., 0.])
    assert valid.all()
    compiled = row["compiled_definition"]
    assert quantity_function(compiled)(model.record) == 0.
    with pytest.raises(ValueError, match="saved-point"):
        require_inference_quantity(compiled, model.record["equation"])
    trial = deepcopy(model.record)
    trial["equation"] = with_parameters(trial["equation"], ["a"], [1.])
    with pytest.raises(ValueError, match="different coefficient or input state"):
        quantity_function(compiled)(trial)
    with pytest.raises(ValueError, match="difference quotients"):
        compile_quantity(model.record, model.schema, {"id": "slope", **quantity})
    source["parameters"]["a"]["value"] = 1.
    _, nonzero = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "nonzero"))
    assert nonzero["quantities"][0]["status"] == "unavailable"
    assert nonzero["quantities"][0]["value"] is None
    source["parameters"]["a"] = {"value": 0., "role": "fixed", "unit": "1"}
    _, fixed = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "fixed"))
    assert fixed["quantities"][0]["value"] == row["value"] == 0.
    # A matching file manifest must not detach point evidence from its owner.
    from ml_platform_symbolic.data import digest, read_json, write_json

    corrupt = deepcopy(result)
    corrupt["quantities"][0]["point_response"]["state_sha256"] = "0" * 64
    corrupt["quantities"][0]["compiled_definition"]["point_response"]["state_sha256"] = "0" * 64
    write_json(run / "result.json", corrupt)
    manifest = read_json(run / "manifest.json")
    manifest["files"]["result.json"] = digest(run / "result.json")
    write_json(run / "manifest.json", manifest)
    with pytest.raises(ValueError, match="different coefficient or input state"):
        read_formula_analysis(run)
    missing = deepcopy(result)
    missing["quantities"][0].pop("point_response")
    missing["quantities"][0]["compiled_definition"].pop("point_response")
    write_json(run / "result.json", missing)
    manifest["files"]["result.json"] = digest(run / "result.json")
    write_json(run / "manifest.json", manifest)
    with pytest.raises(ValueError, match="requires its saved-point evidence"):
        read_formula_analysis(run)


def test_saved_point_limit_keeps_the_exception_to_a_generic_coefficient_branch(tmp_path):
    import csv

    from ml_platform_symbolic import analyze_formula, export_outputs, read_formula_analysis
    from ml_platform_symbolic.data import digest, read_json, write_json

    source = response_plan("a*x/(b+x)", {"limit": response_quantity("limit_at")}, {
        "a": {"value": 2., "role": "free", "unit": "1", "bounds": [1, 3]},
        "b": {"value": 0., "role": "free", "unit": "1", "bounds": [-1, 1]}})
    run = analyze_formula(source, run_dir=tmp_path / "limit")
    _, result = read_formula_analysis(run)
    [row] = result["quantities"]
    # For b=0, F(x)=2 for every positive x; for b!=0 the same right limit is 0.
    assert row["valid"] and row["value"] == 2.
    assert row["compiled_definition"]["response_quantity"]["display_expression"] == "0"
    assert row["point_response"]["display_expression"] == "2"
    assert row["compiled_definition"]["response_evaluation"] == "saved_point"
    assert row["coefficient_family"]["status"] == "unknown"
    output = export_outputs(run, output_dir=tmp_path / "output", figures=False)
    [table] = list((output / "tables").glob("*_formula_quantities.csv"))
    with table.open(encoding="utf8", newline="") as stream:
        [display] = list(csv.DictReader(stream))
    assert display["calculation_display"] == "2（保存係数点）"
    row.pop("point_response")
    row["compiled_definition"].pop("point_response")
    write_json(run / "result.json", result)
    manifest = read_json(run / "manifest.json")
    manifest["files"]["result.json"] = digest(run / "result.json")
    write_json(run / "manifest.json", manifest)
    with pytest.raises(ValueError, match="requires its saved-point evidence"):
        read_formula_analysis(run)


def test_saturation_response_quantities_keep_free_coefficients_and_saved_meaning(tmp_path):
    from ml_platform_symbolic import analyze_formula
    from ml_platform_symbolic.expressions import with_parameters
    from ml_platform_symbolic.formula import read_formula_analysis
    from ml_platform_symbolic.question_results import quantity_function, require_inference_quantity

    source = response_plan("a*x/(b+x)", {
        "initial_slope": response_quantity("derivative_at"),
        "saturation": response_quantity("limit_at", "inf", "left")}, {
            "a": {"role": "free", "unit": "1", "value": 6., "bounds": [1, 10]},
            "b": {"role": "free", "unit": "1", "value": 2., "bounds": [.5, 4]}})
    run = analyze_formula(source, run_dir=tmp_path / "saturation")
    declaration, result = read_formula_analysis(run)
    rows = {row["quantity_id"]: row for row in result["quantities"]}
    assert rows["initial_slope"]["value"] == 3.
    assert rows["saturation"]["value"] == 6.
    compiled = rows["initial_slope"]["compiled_definition"]
    assert compiled["response_quantity"]["expression"] == "p0/p1"
    assert compiled["response_quantity"]["display_expression"] == "a/b"
    assert compiled["response_quantity"]["display_latex"] == r"\frac{a}{b}"
    assert compiled["response_quantity"]["family_defined"]["status"] == "proved"
    require_inference_quantity(compiled, declaration["equation"])
    trial = {"id": "law", "equation": with_parameters(declaration["equation"], ["a", "b"], [6., 3.])}
    assert quantity_function(compiled)(trial) == 2.  # No substitution of fitted free values during compile.
    assert compiled["response_quantity"]["source_equation_sha256"]
    assert read_formula_analysis(run)[1]["quantities"] == result["quantities"]
    unbound = response_plan("a*x/(b+x)", source["options"]["quantities"], {
        key: {field: value for field, value in item.items() if field != "value"}
        for key, item in source["parameters"].items()})
    _, symbolic = read_formula_analysis(analyze_formula(unbound, run_dir=tmp_path / "unbound"))
    assert all(row["status"] == "unbound" and row["compiled_definition"]["ast"] for row in symbolic["quantities"])


@pytest.mark.parametrize(("expression", "domain", "expected"), [
    ("sqrt(x)", [0, None], {"left": None, "right": None, "both": None, "limit": 0.}),
    ("abs(x)", [-1, 1], {"left": -1., "right": 1., "both": None, "limit": 0.}),
    ("x/x", [-1, 1], {"left": None, "right": None, "both": None, "limit": 1.}),
])
def test_original_point_and_approach_domains_distinguish_derivative_from_limit(tmp_path, expression, domain, expected):
    from ml_platform_symbolic import analyze_formula
    from ml_platform_symbolic.formula import read_formula_analysis

    quantities = {side: response_quantity("derivative_at", side=side) for side in ("left", "right", "both")}
    quantities["limit"] = response_quantity("limit_at")
    source = response_plan(expression, quantities)
    source["schema"]["variables"][0]["domain"] = domain
    _, result = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "values"))
    rows = {row["quantity_id"]: row for row in result["quantities"]}
    for name, value in expected.items():
        assert rows[name]["value"] == value, rows[name]
        assert rows[name]["valid"] is (value is not None)
        if value is None:
            assert rows[name]["reason"]


def test_response_quantity_partial_parameter_domain_is_not_silently_used_for_inference(tmp_path):
    from ml_platform_symbolic import analyze_formula
    from ml_platform_symbolic.expressions import with_parameters
    from ml_platform_symbolic.formula import read_formula_analysis
    from ml_platform_symbolic.question_results import quantity_function, require_inference_quantity

    source = response_plan("a*x/(b+x)", {"slope": response_quantity("derivative_at")}, {
        "a": {"role": "free", "value": 2., "unit": "1", "bounds": [1, 3]},
        "b": {"role": "free", "value": .5, "unit": "1", "bounds": [-1, 1]}})
    declaration, result = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "partial"))
    [row] = result["quantities"]
    assert row["valid"] and row["value"] == 4.
    compiled = row["compiled_definition"]
    assert compiled["response_quantity"]["conditions"]
    assert compiled["response_quantity"]["family_defined"]["status"] == "unknown"
    assert declaration["equation"]["parameters"]["b"]["bounds"] == [-1, 1]
    with pytest.raises(ValueError, match="complete coefficient family"):
        require_inference_quantity(compiled, declaration["equation"])
    bad = {"equation": with_parameters(declaration["equation"], ["a", "b"], [2., 0.])}
    with pytest.raises(ValueError, match="undefined|unrepresentable"):
        quantity_function(compiled)(bad)


def test_public_response_quantity_units_offsets_and_negative_input_side(tmp_path):
    import pandas as pd

    from ml_platform_symbolic import analyze_formula, load_prediction
    from ml_platform_symbolic.formula import read_formula_analysis

    schema = {"variables": [{"id": "x0", "column": "x", "unit": "m", "domain": [0, 3]}],
              "target": {"column": "y", "unit": "K", "coordinate_role": "value"},
              "public_units": {"x": "cm", "y": "degC"},
              "unit_coordinates": {"columns": {
                  "x": {"source_unit": "cm", "problem_unit": "m", "scale": .01, "offset": 0.},
                  "y": {"source_unit": "degC", "problem_unit": "K", "scale": 1., "offset": 273.15}}}}
    source = response_plan("a*x+b", {
        "slope": response_quantity("derivative_at", 100., "both", unit="delta_K/m", role="difference"),
        "temperature": response_quantity("limit_at", 100., unit="K", role="value")}, {
            "a": {"role": "free", "value": 2., "unit": "delta_K/m", "bounds": [1, 3]},
            "b": {"role": "fixed", "value": 280., "unit": "K", "coordinate_role": "value"}}, schema)
    _, result = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "physical"))
    values = {row["quantity_id"]: row for row in result["quantities"]}
    assert values["slope"]["value"] == pytest.approx(2.)
    assert values["temperature"]["value"] == pytest.approx(282.)
    assert values["slope"]["coordinate_role"] == "difference"

    # Water's 273.15 K reference becomes exactly 32 °F through the same
    # publication map for the prediction, named point and coefficient quantity.
    constant = response_plan("b", {
        "freezing_point": {"unit": "degF", "definition": {"prediction_at": {"x": 100.}}},
        "coefficient": {"unit": "degF", "definition": {"expression": "b"}},
        "limit": response_quantity("limit_at", 100., unit="degF", role="value"),
    }, {"b": {"role": "fixed", "value": 273.15, "unit": "K", "coordinate_role": "value"}}, schema)
    run = analyze_formula(constant, run_dir=tmp_path / "freezing-point")
    _, result = read_formula_analysis(run)
    saved = load_prediction(run / result["prediction"])
    published = saved.predict(pd.DataFrame({"x": [100.]}), output_unit="degF")
    assert published[0] == 32.0
    assert {row["quantity_id"]: row["value"] for row in result["quantities"]} == {
        "freezing_point": 32.0, "coefficient": 32.0, "limit": 32.0,
    }

    calibrated = response_plan("x", {
        "point": {"unit": "cm", "definition": {"prediction_at": {"x": 3.}}},
        "limit": response_quantity("limit_at", 3., unit="cm"),
    }, schema={"variables": [{"id": "x0", "column": "x", "unit": "m", "domain": [0, 20]}],
        "target": {"column": "y", "unit": "m"}, "unit_coordinates": {"columns": {
            "x": {"origin": "calibration", "source_unit": "m", "problem_unit": "m", "scale": 2., "offset": 10.},
            "y": {"origin": "calibration", "source_unit": "m", "problem_unit": "m", "scale": 4., "offset": 20.},
        }}})
    run = analyze_formula(calibrated, run_dir=tmp_path / "calibrated-point")
    _, result = read_formula_analysis(run)
    saved = load_prediction(run / result["prediction"])
    assert saved.predict(pd.DataFrame({"x": [300.]}), units={"x": "cm"}, output_unit="cm")[0] == -100.0
    assert {row["quantity_id"]: row["value"] for row in result["quantities"]} == {"point": -100.0, "limit": -100.0}

    # -459.6699 °F = 1/18000 K. Passing through the default Celsius
    # representation before converting to K rounds across this upper bound.
    upper = 1. / 18000
    declared = -459.6699
    boundary = response_plan("x", {
        "point": {"unit": "K", "definition": {"prediction_at": {"x": declared}, "input_units": {"x": "degF"}}},
        "left": {"unit": "K", "definition": {"limit_at": {"column": "x", "point": {"x": declared}, "side": "left"},
                                               "input_units": {"x": "degF"}}},
    }, schema={"variables": [{"id": "x0", "column": "x", "unit": "K", "domain": [0., upper], "coordinate_role": "value"}],
               "target": {"column": "y", "unit": "K", "coordinate_role": "value"}, "public_units": {"x": "degC"},
               "unit_coordinates": {"columns": {"x": {"source_unit": "degC", "problem_unit": "K", "scale": 1., "offset": 273.15}}}})
    run = analyze_formula(boundary, run_dir=tmp_path / "temperature-boundary")
    _, result = read_formula_analysis(run)
    saved = load_prediction(run / result["prediction"])
    rows = saved.evaluate_rows(pd.DataFrame({"x": [declared, np.nextafter(declared, np.inf)]}),
                               units={"x": "degF"}, output_unit="K")
    assert rows["valid"].tolist() == [True, False]
    assert rows.iloc[0]["prediction"] == upper
    assert {row["quantity_id"]: row["value"] for row in result["quantities"]} == {"point": upper, "left": upper}

    negative = response_plan("sqrt(x)", {
        "left": response_quantity("limit_at", side="left"),
        "right": response_quantity("limit_at", side="right")})
    negative["schema"]["unit_coordinates"] = {"columns": {
        "x": {"origin": "calibration", "source_unit": "1", "problem_unit": "1", "scale": -2., "offset": 0.},
        "y": {"origin": "calibration", "source_unit": "1", "problem_unit": "1", "scale": -4., "offset": 8.}}}
    _, result = read_formula_analysis(analyze_formula(negative, run_dir=tmp_path / "negative"))
    rows = {row["quantity_id"]: row for row in result["quantities"]}
    assert rows["left"]["valid"] and rows["left"]["value"] == 2.
    assert not rows["right"]["valid"] and rows["right"]["value"] is None
    negative["expression"] = "abs(x)"
    negative["schema"]["variables"][0]["domain"] = [-1, 1]
    negative["options"]["quantities"] = {side: response_quantity("derivative_at", side=side)
                                          for side in ("left", "right", "both")}
    _, result = read_formula_analysis(analyze_formula(negative, run_dir=tmp_path / "negative_derivative"))
    rows = {row["quantity_id"]: row for row in result["quantities"]}
    assert rows["left"]["value"] == .5 and rows["right"]["value"] == -.5
    assert not rows["both"]["valid"]


@pytest.mark.parametrize("coefficient_names", [("a", "b"), ("傾き", "切片")])
def test_response_derivative_quantity_reuses_ordinary_profile_and_request_binding(synthetic_problem, tmp_path, monkeypatch, coefficient_names):
    import csv
    import json
    import shutil

    import pandas as pd
    from ml_platform_symbolic import export_outputs, export_result, load_result
    from ml_platform_symbolic.data import digest, write_json
    from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result
    from ml_platform_symbolic.hypothesis_storage import unpack_hypotheses

    plan, _ = quantity_plan(synthetic_problem)
    original = plan["sources"][0]["manual"]
    original["expression"] = coefficient_names[0] + "*x+" + coefficient_names[1]
    original["parameters"] = {name: parameter for name, parameter in zip(coefficient_names, original["parameters"].values(), strict=True)}
    plan["problem"]["requirements"]["required_responses"] = {
        "points": [{"x": 0.}], "bounds": [-10, None], "enforcement": "hard"}
    study = create_study(plan, run_dir=tmp_path / "study")
    quantities = {"slope": response_quantity("derivative_at", 0., "both")}
    inference = conditional_request("slope", confidence_level=.8,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "1"},
        scope={"extent": "local_numerical"})
    analysis = evaluate_equations(study, {"kind": "interval", "method": "profile", "quantities": quantities,
        "questions": {"slope80": {**inference, "range": [-10, 10]}}}, run_dir=tmp_path / "profile")
    result = read_json(analysis / "result.json")
    assert result["outcome"] == "ok", result
    _, _, _, arrays = load_study(study)
    design = np.column_stack([arrays["train_X"][:, 0], np.ones(len(arrays["train_y"]))])
    fitted_coefficients = np.linalg.lstsq(design, arrays["train_y"], rcond=None)[0]
    center = fitted_coefficients[0]
    radius = np.sqrt(chi2.ppf(.8, 1) * .01 * np.linalg.inv(design.T @ design)[0, 0])
    [question] = result["results"][0]["questions"]
    np.testing.assert_allclose(question["numerical_endpoints"], [center-radius, center+radius], atol=1e-4)
    assert "derivative_at" in question["request"]["definition"]
    assert question["quantity"] == "slope"
    assert question["optimum_value"] == pytest.approx(center, abs=1e-5)
    np.testing.assert_allclose([question["fit_parameters"][name] for name in coefficient_names], fitted_coefficients, atol=1e-5)
    assert question["response_quantity"]["display_expression"] == coefficient_names[0]
    assert coefficient_names[0] in question["response_quantity"]["display_latex"]
    study.rename(tmp_path / "study-hidden")
    saved = read_evaluation_result(analysis)
    assert saved == read_evaluation_result(analysis / "result.json")
    assert saved["results"][0]["questions"][0] == question
    assert set(saved["request_subjects"]) == {"line@manual"}
    output = export_outputs(analysis, output_dir=tmp_path / "profile-output", figures=False)
    view = resolve_report_view(read_report_document(output))
    assert view["artifact_kind"] == "equation_evaluation" and view["purpose"] == "interval"
    fit_record = saved["results"][0]["prediction_record"]
    assert fit_record["id"] == "line@manual/fit/" + question["fit_sha256"][:12]
    assert {subject["id"] for subject in view["subjects"]} == {"line@manual", fit_record["id"]}
    records = unpack_hypotheses(view["hypotheses"])
    subjects = {subject["id"]: subject for subject in view["subjects"]}
    assert records[subjects["line@manual"]["record_index"]] == saved["request_subjects"]["line@manual"]
    assert records[subjects[fit_record["id"]]["record_index"]] == fit_record
    assert subjects["line@manual"]["state_role"] != subjects[fit_record["id"]]["state_role"]
    assert subjects[fit_record["id"]]["source"]["parent"]["id"] == "line@manual"
    assert subjects[fit_record["id"]]["source"]["fit_sha256"] == question["fit_sha256"]
    assert subjects[fit_record["id"]]["source"]["fit_role"] == "train"
    np.testing.assert_allclose([fit_record["equation"]["parameters"][name]["value"] for name in coefficient_names],
                               fitted_coefficients, atol=1e-5)
    assert (output / "report.html").is_file()
    matches = [(table, row) for section in view["sections"] for table in section["tables"] for row in table["rows"]
               if row.get("question_id") == "slope80" and row.get("quantity") == "slope" and "lower" in row]
    assert len(matches) == 1
    table, projected = matches[0]
    assert projected["definition"]["derivative_at"] == quantities["slope"]["definition"]["derivative_at"]
    assert projected["calculation_display"] == coefficient_names[0]
    assert "dF/dx" in projected["definition_display"] and "x=0" in projected["definition_display"]
    assert projected["definition_display"] != projected["calculation_display"]
    assert projected["confidence_level"] == .8
    assert projected["request"]["observation_model"] == inference["observation_model"]
    assert projected["optimum_value"] == pytest.approx(center, abs=1e-5)
    assert projected["fit_subject_id"] == fit_record["id"]
    np.testing.assert_allclose(projected["numerical_endpoints"], [center-radius, center+radius], atol=1e-4)
    with (output / "tables" / (table["id"] + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        [csv_row] = csv.DictReader(stream)
    assert csv_row["subject_id"] == "line@manual" and csv_row["question_id"] == "slope80"
    assert csv_row["fit_subject_id"] == fit_record["id"]
    assert json.loads(csv_row["definition"]) == projected["definition"]
    assert json.loads(csv_row["request"]) == projected["request"]
    assert json.loads(csv_row["response_quantity"])["display_expression"] == coefficient_names[0]
    assert float(csv_row["confidence_level"]) == .8 and csv_row["coordinate_role"] == "difference"
    assert float(csv_row["optimum_value"]) == pytest.approx(center, abs=1e-5)
    np.testing.assert_allclose(json.loads(csv_row["numerical_endpoints"]), [center-radius, center+radius], atol=1e-4)
    assert (output / "metadata" / (table["id"] + ".txt")).is_file()
    fit_rows = [row for section in view["sections"] for table in section["tables"] for row in table["rows"]
                if row.get("question_id") == "slope80" and "profile_fit_value" in row]
    assert len(fit_rows) == 2
    fitted = {row["parameter"]: row for row in fit_rows}
    assert fitted[coefficient_names[0]]["requested_value"] == 2. and fitted[coefficient_names[1]]["requested_value"] == 3.
    np.testing.assert_allclose([fitted[name]["profile_fit_value"] for name in coefficient_names], fitted_coefficients, atol=1e-5)
    assert all(row["fit_feasible"] and row["fit_sha256"] == question["fit_sha256"] for row in fit_rows)
    package = export_result(analysis, subjects={"original_curve": "line@manual"}, run_dir=tmp_path / "handoff")
    analysis.rename(tmp_path / "profile-hidden")
    received = load_result(package)
    assert received["records"]["original_curve"]["equation"] == saved["request_subjects"]["line@manual"]["equation"]
    # Export preserves the requested source state, not the fitted profile optimum.
    prediction_rows = received["predictions"]["original_curve"].evaluate_rows(pd.DataFrame({"x": [0., 1.]}))
    np.testing.assert_array_equal(prediction_rows["prediction"], [3., 5.])
    assert prediction_rows["valid"].all()
    assert not received["view"].get("decision") and received["interval"] is None
    [rebound] = received["request_templates"].values()
    assert rebound["kind"] == "interval" and rebound["method"] == "profile"
    assert rebound["ids"] == [received["subject_ids"]["original_curve"]]
    assert rebound["questions"]["slope80"]["observation_model"] == inference["observation_model"]
    assert rebound["quantities"]["slope"]["definition"]["derivative_at"] == quantities["slope"]["definition"]["derivative_at"]
    actions = received["view"]["reuse"]["quantity_actions"]
    [action] = [item for item in actions if item["answer_ref"]["table_id"] == table["id"]]
    assert action["target_subject_id"] == fit_record["id"] and action["source_subject_id"] == "line@manual"
    assert action["status"] == "not_included" and action["included_alias"] is None and action["next_action"] is None
    assert action["include_action"] and set(received["manifest"]["subjects"]) == {"original_curve"}
    # Execute the carried operation without the original Study/profile paths.
    package.rename(tmp_path / "received-result")
    monkeypatch.chdir(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("A saved Q point operation must not fit or reload an original Study")

    with monkeypatch.context() as patch:
        patch.setattr("ml_platform_symbolic.fitting.fit_coefficients", forbidden)
        patch.setattr("ml_platform_symbolic.equation_evaluation.api.load_study", forbidden)
        exec(action["include_action"], {})
    selected = load_result(tmp_path / "quantity-state")
    assert set(selected["records"]) == {"quantity_state"} and selected["records"]["quantity_state"] == fit_record
    point_answers = read_json(tmp_path / "new-quantity-values/result.json")["quantities"]
    [point_answer] = [value for value in point_answers if value["quantity_id"] == "slope"]
    assert point_answer["value"] == pytest.approx(center, abs=1e-5)
    assert point_answer["definition"] == projected["definition"]
    [included] = [item for item in selected["view"]["reuse"]["quantity_actions"]
                  if item["answer_ref"] == action["answer_ref"]]
    assert included["status"] == "included" and included["included_alias"] == "quantity_state"
    assert included["next_action"] and included["include_action"] is None
    original_again = load_result(tmp_path / "received-result")
    assert set(original_again["records"]) == {"original_curve"}
    assert original_again["view"]["sections"] == received["view"]["sections"]
    changed = tmp_path / "changed-profile"
    shutil.copytree(tmp_path / "profile-hidden", changed)
    assert read_evaluation_result(changed) == saved
    altered = read_json(changed / "result.json")
    altered["results"][0]["questions"][0]["request"]["confidence_level"] = .95
    write_json(changed / "result.json", altered)
    manifest = read_json(changed / "manifest.json")
    manifest["files"]["result.json"] = digest(changed / "result.json")
    write_json(changed / "manifest.json", manifest)
    with pytest.raises(ValueError):
        read_evaluation_result(changed)


def test_response_quantities_intersect_axis_applicability_without_inventing_joint_approaches(tmp_path):
    from copy import deepcopy

    from ml_platform_symbolic import analyze_formula
    from ml_platform_symbolic.formula import read_formula_analysis

    source = response_plan("x*x", {
        "inside": response_quantity("derivative_at", 1.5, "both"),
        "boundary": response_quantity("derivative_at", 1., "both"),
        "right": response_quantity("limit_at", 1., "right"),
        "left": response_quantity("limit_at", 1., "left")})
    variables = source["schema"]["variables"]
    source["schema"]["input_geometry"] = {"schema_version": 1,
        "source_variables": deepcopy(variables), "map": None, "domain": {
            "kind": "intersection", "columns": ["x"], "regions": [
                {"kind": "observed", "columns": ["x"], "bounds": [[0, 3]]},
                {"kind": "box", "columns": ["x"], "bounds": [[1, 2]]}]}}
    _, result = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "axes"))
    rows = {row["quantity_id"]: row for row in result["quantities"]}
    assert rows["inside"]["valid"] and rows["inside"]["value"] == 3.
    assert rows["right"]["valid"] and rows["right"]["value"] == 1.
    assert not rows["boundary"]["valid"] and not rows["left"]["valid"]
    source["schema"]["input_geometry"]["domain"] = {"kind": "affine", "columns": ["x"],
        "bounds": [[0, 3]], "inequalities": {"matrix": [[1.]], "rhs": [2.]}}
    _, result = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "joint"))
    assert all(not row["valid"] and "joint input geometry" in row["reason"] for row in result["quantities"])


def normalized_parameters(*, values=False):
    return {name: {"role": "free", "unit": "1", "bounds": [-1, 1],
                   "normalization_group": "denominator", "normalization_norm": 5., "normalization_target": 1.,
                   **({"value": value} if values else {})}
            for name, value in (("a", 1.), ("b", 0.))}


def test_quantity_fixed_by_declared_family_is_not_an_observed_estimate_or_a_bound_predictor(tmp_path):
    from ml_platform_symbolic import analyze_formula
    from ml_platform_symbolic.formula import read_formula_analysis

    source = response_plan("(a*a+b*b)*x", {
        "slope": response_quantity("derivative_at"),
        "at_one": {"unit": "1", "definition": {"prediction_at": {"x": 1.}}},
        "coefficient_sum": {"unit": "1", "definition": {"expression": "a*a+b*b"}}}, normalized_parameters())
    source["options"]["parameter_maps"] = [{"id": "sum", "expression": "a*a+b*b"}]
    run = analyze_formula(source, run_dir=tmp_path / "family")
    declaration, result = read_formula_analysis(run)
    assert "prediction" not in result
    assert all("value" not in parameter for parameter in declaration["equation"]["parameters"].values())
    for row in result["quantities"]:
        family = row["coefficient_family"]
        assert row["status"] == "unbound" and row["value"] is None
        assert family["status"] == family["definition_status"] == family["nonempty_status"] == "proved"
        assert family["constant_expression"] == "1" and family["constant_value"] == 1.
        assert family["feasible_witness"]["coefficients_exact"]
        assert family["normalization_groups"]["denominator"]["norm"] == 1.
        assert family["normalization_groups"]["denominator"]["native_norm"] == 5.
        assert family["model_real_input_existence"]["status"] == "proved"
        assert "observation" in family["scope"].lower()
    assert result["parameter_maps"][0]["coefficient_family"]["constant_value"] == 1.
    assert read_formula_analysis(run)[1]["quantities"] == result["quantities"]


def test_local_zero_slope_sensitivity_does_not_prove_quantity_constancy(tmp_path):
    from ml_platform_symbolic import analyze_formula
    from ml_platform_symbolic.formula import read_formula_analysis

    source = response_plan("a*a*x", {"slope": response_quantity("derivative_at")}, {
        "a": {"role": "free", "unit": "1", "value": 0., "bounds": [-1, 1]}})
    _, result = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "nonconstant"))
    [row] = result["quantities"]
    assert row["value"] == 0.  # dQ/da also vanishes at this saved coefficient point.
    family = row["coefficient_family"]
    assert family["status"] == "refuted"
    witness = family["counterexample"]
    assert {witness[side]["quantity_source_exact"] for side in ("left", "right")} == {"0", "1"}
    assert "constant_value" not in family


def test_quantity_family_reduction_retains_guard_holes_and_requires_nonempty_theta(tmp_path):
    from ml_platform_symbolic import analyze_formula
    from ml_platform_symbolic.formula import read_formula_analysis

    source = response_plan("(a*a+b*b)*x", {
        "defined_ratio": {"unit": "1", "definition": {"expression": "(a*a+b*b)/(a*a+b*b)"}},
        "hole": {"unit": "1", "definition": {"expression": "a/a"}}}, normalized_parameters())
    _, result = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "guards"))
    rows = {row["quantity_id"]: row for row in result["quantities"]}
    assert rows["defined_ratio"]["coefficient_family"]["status"] == "proved"
    assert rows["hole"]["coefficient_family"]["status"] == "unknown"
    assert rows["hole"]["coefficient_family"]["definition_status"] == "unknown"
    assert "constant_value" not in rows["hole"]["coefficient_family"]
    source["parameters"]["a"]["bounds"] = [2, 3]
    _, result = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "empty"))
    for row in result["quantities"]:
        family = row["coefficient_family"]
        assert family["status"] == family["nonempty_status"] == "unknown"
        assert "constant_value" not in family


def test_quantity_constancy_uses_shared_parameter_identity_and_exact_witnesses(tmp_path):
    from ml_platform_symbolic import analyze_formula
    from ml_platform_symbolic.formula import read_formula_analysis

    parameters = normalized_parameters()
    parameters["a"]["bounds"] = [0, 1]
    parameters["b"].update(role="shared", tied_to="a", bounds=[.5, 1])
    source = response_plan("(a*a+b*b)*x", {"slope": response_quantity("derivative_at")}, parameters)
    _, result = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "shared"))
    family = result["quantities"][0]["coefficient_family"]
    assert family["status"] == "proved" and family["constant_value"] == 1.
    assert family["coefficient_bounds"] == {"a": [.5, 1]}
    assert family["feasible_witness"]["coefficients_exact"] == {"a": "sqrt(2)/2"}


def test_finite_hard_value_condition_fixes_the_family_quantity_without_observed_identification(synthetic_problem, tmp_path):
    plan, _ = quantity_plan(synthetic_problem)
    plan["problem"]["requirements"]["required_responses"] = {
        "points": [{"x": 1.}], "bounds": [0., 0.], "enforcement": "hard"}
    plan["sources"] = [{"manual": {"id": "line", "expression": "a*x", "parameters": {
        "a": {"value": 0., "unit": "1", "trainable": True, "bounds": [-1, 1]}}}}]
    study = create_study(plan, run_dir=tmp_path / "study")
    values = evaluate_equations(study, {"kind": "quantity", "quantities": {
        "a": {"unit": "1", "definition": {"expression": "a"}}}}, run_dir=tmp_path / "values")
    [row] = read_quantity_result(values)["results"][0]["quantities"]
    assert row["valid"] and row["value"] == 0.
    family = row["coefficient_family"]
    # Independent exact oracle: a*1=0 and -1<=a<=1 give Theta={0}.
    assert family["status"] == family["definition_status"] == family["nonempty_status"] == "proved"
    assert family["constant_expression"] == "0" and family["constant_value"] == 0.
    assert family["feasible_witness"]["coefficients_exact"] == {"a": "0"}
    assert set(family["equality_constraints"]) == {"a = 0"}
    assert "counterexample" not in family


def test_unvalued_fixed_normalization_is_not_a_generic_inconsistent_coefficient(tmp_path):
    from ml_platform_symbolic import analyze_formula
    from ml_platform_symbolic.formula import read_formula_analysis

    parameters = {name: {"role": role, "unit": "1", "bounds": [-2, 2],
                         "normalization_group": name, "normalization_norm": 1.}
                  for name, role in (("a", "free"), ("b", "fixed"))}
    source = response_plan("a*a*x", {"Q": {"unit": "1", "definition": {"expression": "a*a"}}}, parameters)
    _, result = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "unvalued_fixed"))
    family = result["quantities"][0]["coefficient_family"]
    assert family["status"] == family["nonempty_status"] == "unknown"
    assert "fixed coefficient" in family["reason"]


def test_coefficient_only_source_guard_is_part_of_the_certified_family(tmp_path):
    from ml_platform_symbolic import analyze_formula
    from ml_platform_symbolic.formula import read_formula_analysis

    source = response_plan("a*x", {"Q": {"unit": "1", "definition": {"expression": "a"}}}, {
        "a": {"role": "free", "unit": "1", "bounds": [-2, 2]}})
    source.pop("expression")
    source["equation"] = {"schema_version": 3,
        "ast": {"op": "mul", "args": [{"param": "a"}, {"var": "x0"}]},
        "guards": [{"expression": {"param": "a"}, "relation": "closed", "lower": 1., "upper": 1.}]}
    declaration, result = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "source_guard"))
    assert declaration["equation"]["guards"]
    family = result["quantities"][0]["coefficient_family"]
    assert family["status"] == "proved" and family["constant_value"] == 1.
    assert family["feasible_witness"]["coefficients_exact"] == {"a": "1"}
    assert family["coefficient_conditions"]


def test_declared_family_conditions_survive_prediction_save_reload_without_inventing_unknown_conditions(tmp_path):
    from copy import deepcopy

    from ml_platform_symbolic import analyze_formula, bind_formula, load_prediction
    from ml_platform_symbolic.formula import read_formula_analysis
    from ml_platform_symbolic.hypotheses import Prediction, save_prediction

    quantities = {"slope": response_quantity("derivative_at")}
    source = response_plan("(a*a+b*b)*x", quantities, normalized_parameters())
    declared = analyze_formula(source, run_dir=tmp_path / "declared")
    bound = bind_formula(declared, {"a": 1., "b": 0.}, run_dir=tmp_path / "bound")
    prediction = load_prediction(bound / "prediction.json")
    assert prediction.record["source_constraints"] == {}
    _, result = read_formula_analysis(analyze_formula({"source": str(bound / "prediction.json"),
        "options": {"quantities": quantities}}, run_dir=tmp_path / "reloaded"))
    [row] = result["quantities"]
    assert row["value"] == 1. and row["coefficient_family"]["constant_value"] == 1.
    unknown = deepcopy(prediction.record)
    unknown.pop("source_constraints")
    save_prediction(tmp_path / "unknown.json", Prediction(unknown, prediction.metadata))
    _, result = read_formula_analysis(analyze_formula({"source": str(tmp_path / "unknown.json"),
        "options": {"quantities": quantities}}, run_dir=tmp_path / "unknown"))
    [row] = result["quantities"]
    assert row["value"] == 1.
    assert row["coefficient_family"]["status"] == "unknown"
    assert "original coefficient admissibility" in row["coefficient_family"]["reason"]


def test_coefficient_box_nonempty_is_not_a_model_input_existence_certificate(tmp_path):
    from ml_platform_symbolic import analyze_formula
    from ml_platform_symbolic.formula import read_formula_analysis

    source = response_plan("a/x", {"a": {"unit": "1", "definition": {"expression": "a"}}}, {
        "a": {"role": "free", "unit": "1", "bounds": [-1, 1]}})
    source["schema"]["variables"][0]["domain"] = [0, 0]
    _, result = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "no_input"))
    family = result["quantities"][0]["coefficient_family"]
    assert family["status"] == family["nonempty_status"] == "unknown"
    assert family["model_real_input_existence"]["status"] == "unknown"
    assert "Input-dependent original guards" in family["reason"]
    assert "feasible_witness" not in family


def test_response_quantity_respects_narrowed_execution_axis_and_keeps_chart_point_evidence(tmp_path):
    from ml_platform_symbolic import analyze_formula
    from ml_platform_symbolic.coordinates import freeze_input_geometry
    from ml_platform_symbolic.formula import read_formula_analysis

    source = response_plan("x*x", {
        "outside": response_quantity("derivative_at", 0., "right"),
        "inside": response_quantity("derivative_at", 1.5, "both")})
    source["schema"]["execution_domain"] = {"kind": "box", "columns": ["x"], "bounds": [[1., 2.]]}
    _, result = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "narrowed"))
    rows = {row["quantity_id"]: row for row in result["quantities"]}
    assert rows["outside"]["value"] is None and not rows["outside"]["valid"]
    assert rows["inside"]["value"] == 3. and rows["inside"]["valid"]
    source["schema"].pop("execution_domain")
    geometry, variables = freeze_input_geometry({
        "data": {"units": {"x": "1"}, "source_units": {"x": "1"}, "coordinate_roles": {}},
        "domain": {"kind": "box", "columns": ["x"], "bounds": [[0., None]]},
        "input_map": {"kind": "affine_chart", "source_columns": ["x"], "target_columns": ["x"],
                      "target_units": {"x": "1"}, "forward": {"matrix": [[1.]], "offset": [0.]},
                      "inverse": {"matrix": [[1.]], "offset": [0.]}}}, source["schema"]["variables"])
    source["schema"].update(input_geometry=geometry, variables=variables)
    source["options"]["quantities"]["point"] = {"unit": "1", "definition": {"prediction_at": {"x": 1.}}}
    _, result = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "chart"))
    rows = {row["quantity_id"]: row for row in result["quantities"]}
    assert not rows["inside"]["valid"] and "chart" in rows["inside"]["reason"]
    assert rows["point"]["valid"] and rows["point"]["value"] == 1.
    assert rows["point"]["coefficient_family"]["status"] == "proved"
    assert rows["point"]["coefficient_family"]["model_real_input_existence"]["point_working_exact"] == {"x": "1"}


def test_public_prediction_quantity_preserves_rounded_chart_boundary_and_separate_guards(tmp_path):
    from ml_platform_symbolic import analyze_formula
    from ml_platform_symbolic.coordinates import freeze_input_geometry
    from ml_platform_symbolic.formula import read_formula_analysis

    geometry, variables = freeze_input_geometry({
        "data": {"units": {"x": "K"}, "source_units": {"x": "degC"},
                 "source_domain": {"x": [0, None]}, "coordinate_roles": {"x": "value"}},
        "input_map": {
            "kind": "affine_chart", "source_units": {"x": "K"},
            "target_columns": ["u"], "target_units": {"u": "K"}, "target_roles": {"u": "difference"},
            "forward": {"matrix": [[8]], "offset": [100000]},
            "inverse": {"matrix": [[0.125]], "offset": [-12500]},
        },
    }, [{"id": "x0", "column": "x", "unit": "K", "coordinate_role": "value", "domain": [273.15, None]}])

    def point(reading, unit=None):
        definition = {"prediction_at": {"x": reading}}
        if unit is not None:
            definition["input_units"] = {"x": unit}
        return {"definition": definition, "unit": "K", "coordinate_role": "difference"}

    source = response_plan("u", {
        "boundary": point(0), "same_in_fahrenheit": point(32, "degF"), "source_outside": point(-1e-15),
        "working_outside": point(2), "target_outside": point(1.5),
    }, schema={
        "variables": variables, "input_geometry": geometry, "public_units": {"x": "degC"},
        "execution_domain": {"kind": "box", "columns": ["u"], "bounds": [[None, 102200]]},
        "target": {"column": "y", "unit": "K", "coordinate_role": "difference", "domain": [None, 102194]},
    })
    _, result = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "chart-point"))
    rows = {row["quantity_id"]: row for row in result["quantities"]}
    assert 0.125 * 102185.2 - 12500 < 273.15
    assert rows["boundary"]["valid"] and rows["boundary"]["value"] == 102185.2
    assert rows["same_in_fahrenheit"]["valid"] and rows["same_in_fahrenheit"]["value"] == 102185.2
    assert rows["boundary"]["quantity_binding"] == rows["same_in_fahrenheit"]["quantity_binding"]
    for name in ("source_outside", "working_outside", "target_outside"):
        assert not rows[name]["valid"] and rows[name]["value"] is None and rows[name]["reason"]
    assert "compiled_definition" not in rows["source_outside"]
    assert "compiled_definition" not in rows["working_outside"]
    assert rows["target_outside"]["compiled_definition"]["X"] == [102197.2]
