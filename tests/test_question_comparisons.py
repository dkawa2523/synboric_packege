"""Stored quantity comparisons do not depend on how evaluation runs are partitioned."""
from copy import deepcopy

import pytest
from ml_platform_symbolic.equation_comparison import _analysis_comparisons
from ml_platform_symbolic.question_results import QUESTION_SCHEMA_VERSION, answer_evidence, conditional_request, evaluation_answers
from ml_platform_symbolic.units import EVIDENCE_COORDINATE_POLICY


def question():
    return {"kind": "conditional_interval", "estimand": "conditional_model", "quantity": "prediction", "question_id": "prediction95",
            "unit": "m", "coordinate_role": None, "status": "established", "endpoints": [1., 2.],
            "request": conditional_request("prediction",
                confidence_level=.95, observation_model={"family": "iid_gaussian_known_sigma", "sigma": .2, "unit": "m"}) | {"definition": {"prediction_at": {"x": 1.}, "input_units": {"x": "1"}}},
            "quantity_binding": {"kind": "prediction_at", "sha256": "shared-point"},
            "fit_artifact": "frozen-fit.json", "fit_sha256": "frozen-fit"}


def analysis(name, items, version=QUESTION_SCHEMA_VERSION):
    for _, question in items:
        level = question["request"]["confidence_level"]
        question["confidence_level"] = level
        question["statistical_support"] = {
            "status": "established", "confidence_level": level, "components": [question["endpoints"]],
        }
    result = {"outcome": "ok", "result_kind": "evidence.profile/v1", "coordinate_policy": EVIDENCE_COORDINATE_POLICY,
              "request": {"kind": "interval", "questions": {q["question_id"]: q["request"] for _, q in items}},
              "results": [{"id": candidate, "outcome": "ok", "question_schema_version": version, "questions": [q]}
                          for candidate, q in items]}
    result["answers"] = evaluation_answers(result, {candidate: {} for candidate, _ in items})
    return {"path": name+"/result.json", "sha256": name, "result": result}


def test_matching_questions_compare_across_analysis_files_with_source_references():
    q = question()
    combined = _analysis_comparisons([analysis("both", [("a", q), ("b", q)])], [("a", "b")])
    sources = [analysis("one", [("a", q)]), analysis("two", [("b", q)])]
    split = _analysis_comparisons(sources, [("a", "b")])
    assert len(combined) == len(split) == 1
    for key in ("axis", "left", "right", "quantity", "left_endpoints", "right_endpoints", "left_quantity_binding", "right_quantity_binding"):
        assert combined[0][key] == split[0][key]
    for side, source in zip(("left", "right"), sources, strict=True):
        [reference] = split[0][side + "_sources"]
        assert reference["analysis_path"] == source["path"] and reference["analysis_sha256"] == source["sha256"]
        assert reference["inference_policy_version"] == QUESTION_SCHEMA_VERSION and reference["inference_policy"] == "current"
        [answer] = source["result"]["answers"]
        assert reference["saved_answer_id"] == answer["id"]
        assert answer_evidence(source["result"], {"evidence_ref": reference["evidence_path"]}) == q
    assert split[0]["left_fit_sha256"] == "frozen-fit"


def test_exact_copies_preserve_references_without_duplicate_pairs():
    q = question()
    results = _analysis_comparisons([analysis("one", [("a", q)]), analysis("copy", [("a", q)]),
                                     analysis("two", [("b", q)])], [("a", "b")])
    assert len(results) == 1
    assert [source["analysis_path"] for source in results[0]["left_sources"]] == ["one/result.json", "copy/result.json"]


def test_distinct_fit_results_are_not_overwritten_or_selected_by_width():
    first, changed = question(), question()
    changed.update(endpoints=[1.4, 1.6], fit_artifact="other-fit.json", fit_sha256="other-fit")
    results = _analysis_comparisons([analysis("one", [("a", first)]), analysis("other", [("a", changed)]),
                                     analysis("two", [("b", first)])], [("a", "b")])
    assert len(results) == 2
    assert {tuple(row["left_endpoints"]) for row in results} == {(1., 2.), (1.4, 1.6)}
    assert {row["left_fit_sha256"] for row in results} == {"frozen-fit", "other-fit"}
    assert len({row["left_question_sha256"] for row in results}) == 2


def test_interval_matching_preserves_original_scales_and_distinguishes_inference():
    left, right = question(), question()
    right.update(unit="cm", endpoints=[120., 230.])
    [pair] = _analysis_comparisons([analysis("one", [("a", left)]), analysis("two", [("b", right)])], [("a", "b")])
    assert pair["comparable"] and pair["quantity_corresponds"] and pair["unit"] == "m"
    assert pair["right_endpoints"] == [120., 230.]
    assert pair["right_endpoints_in_comparison_unit"] == pytest.approx([1.2, 2.3])
    right["request"]["confidence_level"] = .8
    [other] = _analysis_comparisons([analysis("one", [("a", left)]), analysis("two", [("b", right)])], [("a", "b")])
    assert not other["comparable"] and other["quantity_corresponds"]
    assert other["quantity_group_sha256"] == pair["quantity_group_sha256"]
    assert other["right_endpoints_in_comparison_unit"] is None and other["right_endpoints"] == [120., 230.]


def test_equal_quantity_names_keep_operand_units_through_publication(tmp_path):
    import csv

    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.report_data import _declaration_card, project_report_view
    from ml_platform_symbolic.reporting import export_output_data, load_report_view

    left, right = question(), question()
    right.update(unit="m/s", coordinate_role="difference", endpoints=[3., 4.])
    left["optimum_value"], right["optimum_value"] = 1.5, 3.5
    sources = [analysis("interval_a", [("a", left)]), analysis("interval_b", [("b", right)])]
    for index, (identifier, interval) in enumerate((("a", left), ("b", right))):
        point = {"quantity_id": interval["quantity"], "definition": interval["request"]["definition"],
                 "unit": interval["unit"], "coordinate_role": interval["coordinate_role"],
                 "quantity_binding": interval["quantity_binding"], "status": "ok", "valid": True, "value": float(index + 1)}
        result = {"result_kind": "quantity.values/v1", "outcome": "ok",
                  "request": {"kind": "quantity", "quantities": {point["quantity_id"]: {"definition": point["definition"], "unit": point["unit"]}}},
                  "results": [{"id": identifier, "quantities": [point]}]}
        result["answers"] = evaluation_answers(result, {identifier: {}})
        sources.append({"path": f"{identifier}/result.json", "sha256": f"point_{identifier}", "result": result})
    for source in sources:
        source["result"]["analysis_sha256"] = source["sha256"]
    saved = _analysis_comparisons(sources, [("a", "b")])
    assert {row["axis"] for row in saved} == {"quantity_point", "conditional_quantity"}
    for row in saved:
        assert row["comparable"] is False and row.get("difference") is None and row["unit"] is None
        assert (row["left_unit"], row["right_unit"]) == ("m", "m/s")
        assert (row["left_coordinate_role"], row["right_coordinate_role"]) == (None, "difference")
    schema = {"variables": [{"id": "x", "column": "x", "unit": "s"}], "target": {"column": "y", "unit": "m"}}
    cards = [_declaration_card(identifier, parse_expression("k", schema["variables"],
        parameters={"k": {"value": float(index + 1), "unit": "m", "trainable": False}}),
        schema, method="manual", origin="Frozen test declaration") for index, identifier in enumerate(("a", "b"))]
    view = project_report_view({"artifact_kind": "equation_evaluation", "question": "Saved quantities on distinct scales",
        "unit": "m", "working_unit": "m", "context": schema,
        "candidates": cards, "display_ids": ["a", "b"], "analysis_comparisons": saved,
        "artifact_readouts": [{"title": source["sha256"], "result": source["result"]} for source in sources]})
    tables = {table["id"]: table for section in view["sections"] for table in section["tables"]}
    operands = tables["quantity_interval_operands"]["rows"]
    assert [(row["unit"], row["optimum_value"], row["endpoints"]) for row in operands] == [
        ("m", 1.5, [1., 2.]), ("m/s", 3.5, [3., 4.])]
    for name in ("quantity_point_comparisons", "quantity_interval_comparisons"):
        [row] = tables[name]["rows"]
        assert (row["left_unit"], row["right_unit"]) == ("m", "m/s")
    out = export_output_data(view, output_dir=tmp_path / "published", figures=False)
    assert load_report_view(out)["sections"] == view["sections"]
    assert (out / "report.html").is_file()
    for name in ("quantity_point_comparisons", "quantity_interval_comparisons"):
        with (out / "tables" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
            [row] = csv.DictReader(stream)
        assert (row["left_unit"], row["right_unit"]) == ("m", "m/s")
    assert 'unit: "m/s"' in (out / "metadata" / "quantity_interval_operands.txt").read_text(encoding="utf-8")


def test_external_evaluator_is_not_labelled_as_current_builtin_policy():
    q = question()
    external = analysis("extension", [("a", q)])
    external["result"]["result_kind"] = "custom.evidence/v1"
    [pair] = _analysis_comparisons([external, analysis("builtin", [("b", q)])], [("a", "b")])
    assert pair["left_sources"][0]["inference_policy"] == "external"
    assert pair["right_sources"][0]["inference_policy"] == "current"


@pytest.mark.parametrize("difference", ["noise", "scope", "definition", "binding", "missing_binding"])
def test_different_meanings_do_not_become_comparable_across_files(difference):
    left, right = question(), deepcopy(question())
    if difference == "noise":
        right["request"]["observation_model"]["sigma_canonical"] *= 2
    elif difference == "scope":
        right["request"]["scope"] = {"extent": "local_numerical"}
    elif difference == "definition":
        right["request"]["definition"]["prediction_at"]["x"] = 2.
        right["quantity_binding"]["sha256"] = "response-at-x2"
    elif difference == "binding":
        right["quantity_binding"]["sha256"] = "different-structure"
    else:
        right.pop("quantity_binding")
    [pair] = _analysis_comparisons([analysis("one", [("a", left)]), analysis("two", [("b", right)])], [("a", "b")])
    assert pair["comparable"] is False and pair["reason"]
    assert "difference" not in pair and "rms_difference" not in pair
    assert pair["left_request"] == left["request"] and pair["right_request"] == right["request"]


def test_explicit_subject_map_changes_only_definition_not_inference_conditions():
    from ml_platform_symbolic.question_results import same_quantity_binding, same_question

    left, right = question(), question()
    left["request"]["definition"] = {"expression": "a+b"}
    right["request"]["definition"] = {"expression": "2*c"}
    for item, local in ((left, "line"), (right, "proportional")):
        item["quantity_binding"] = {"kind": "structure_coefficient", "sha256": local,
            "common_quantity_sha256": "explicit-common-Q", "correspondence": "explicit_subject_definitions"}
    assert same_quantity_binding(left["quantity_binding"], right["quantity_binding"])
    assert same_question(left, right)
    [pair] = _analysis_comparisons([analysis("one", [("a", left)]), analysis("two", [("b", right)])], [("a", "b")])
    assert pair["comparable"] and pair["left_quantity_binding"] != pair["right_quantity_binding"]
    changed = deepcopy(right)
    changed["request"]["confidence_level"] = .8
    assert not same_question(left, changed)
    for invalid in (None, [], {}, {"kind": "coefficient", "sha256": None}, {"kind": "coefficient", "sha256": ""}):
        assert not same_quantity_binding(invalid, invalid)
        assert not same_question({**left, "quantity_binding": invalid}, {**right, "quantity_binding": invalid})


def test_point_comparison_requires_the_same_physical_point(tmp_path):
    import csv

    from ml_platform_symbolic import compare_equations, create_study, evaluate_equations, export_outputs, export_result, load_result
    from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result

    table = tmp_path / "data.csv"
    table.write_text("sample_id,x,y\nr1,1,2\nr2,2,4\nr3,3,6\nr4,4,8\nr5,5,10\nr6,6,12\n", encoding="utf-8")
    split = tmp_path / "split.csv"
    split.write_text("sample_id,partition\nr1,train\nr2,train\nr3,train\nr4,train\nr5,selection\nr6,final\n", encoding="utf-8")
    study = create_study({"problem": {"data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                                  "units": {"x": "m", "y": "m"}},
                                     "split": {"file": str(split)}, "search": {"engines": []}},
                          "sources": [{"manual": {"id": name, "expression": formula}}
                                      for name, formula in [("left", "2*x"), ("right", "3*x")]]},
                         run_dir=tmp_path / "study")
    pair = ["left@manual", "right@manual"]

    def values(subject, name, point, input_unit, unit):
        return evaluate_equations(study, {"kind": "quantity", "ids": [subject],
            "quantities": {"q": {"unit": unit, "definition": {"prediction_at": {"x": point},
                                                              "input_units": {"x": input_unit}}},
                           "slope": {"unit": "1", "definition": {"derivative_at": {"column": "x", "point": {"x": point},
                                                                                 "side": "both"},
                                                                  "input_units": {"x": input_unit}}}}},
            run_dir=tmp_path / name)

    left, other_point, same_point = (values(pair[0], "left", 1, "m", "m"),
                                    values(pair[1], "other_point", 3, "m", "m"),
                                    values(pair[1], "same_point", 100, "cm", "cm"))
    for result, expected in [(left, [2, 2]), (other_point, [9, 3]), (same_point, [300, 3])]:
        [subject] = read_evaluation_result(result)["results"]
        assert [row["value"] for row in subject["quantities"]] == expected
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pairs=[pair],
                                   evaluations=[left, other_point, same_point])
    output = export_outputs(comparison, output_dir=tmp_path / "output", figures=False)
    with (output / "tables/quantity_point_comparisons.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    q = {row["right_unit"]: row for row in rows if row["quantity"] == "q"}
    assert (q["m"]["left_value"], q["m"]["right_value"], q["m"]["difference"]) == ("2.0", "9.0", "")
    assert q["m"]["reason"] and q["m"]["right_sources"]
    assert float(q["cm"]["difference"]) == pytest.approx(-1)
    assert q["cm"]["unit"] == "m" and float(q["cm"]["right_value_in_comparison_unit"]) == pytest.approx(3)
    slopes = [row for row in rows if row["quantity"] == "slope"]
    assert sorted(row["difference"] for row in slopes) == ["", "-1.0"]
    package = export_result(comparison, run_dir=tmp_path / "package", figures=False,
                            subjects={"left": pair[0], "right": pair[1]})
    detached = load_result(package)
    [portable] = [table for section in detached["view"]["sections"] for table in section["tables"]
                  if table["id"] == "quantity_point_comparisons"]
    assert [row["difference"] for row in portable["rows"]] == [
        None if row["difference"] == "" else float(row["difference"]) for row in rows]
    assert all(row["saved_answer_refs"] for row in portable["rows"])
