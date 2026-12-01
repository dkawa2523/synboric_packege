"""Purpose and detached handoff counterexamples, not native performance tests."""
import json
import re
import shutil
from copy import deepcopy
from os import pathsep
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import (
    assess_prediction_use,
    calibrate_prediction,
    choose_hypothesis,
    compare_equations,
    create_study,
    export_result,
    finalize_hypothesis,
    load_result,
    render_report,
)
from ml_platform_symbolic.config import resolve_config as resolve_public_config
from ml_platform_symbolic.data import digest, prepare, read_json, read_observations, write_json
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction
from ml_platform_symbolic.report_data import REPORT_SCHEMA
from ml_platform_symbolic.portable_results import RESULT_SCHEMA
from ml_platform_symbolic.report_storage import OUTPUT_LAYOUT, read_report_document
from ml_platform_symbolic.units import canonical_unit


def problem(root, feature="x"):
    root.mkdir()
    x = np.arange(12, dtype=float)
    frame = pd.DataFrame({"sample_id": [f"{i:03d}" for i in range(12)], feature: x, "y": 2 * x + 5})
    frame.to_csv(root / "data.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"] * 6 + ["selection"] * 4 + ["final"] * 2).to_csv(
        root / "split.csv", index=False
    )
    return {'data': {'local_path': str(root / 'data.csv'), 'feature_columns': [feature], 'target_column': 'y', 'units': {feature: '1', 'y': '1'}}, 'split': {'file': str(root / 'split.csv')}, 'search': {'engines': ['linear']}, 'requirements': {'allowed_operators': ['add', 'mul']}}, frame


@pytest.mark.parametrize(
    ("source_unit", "receiving_unit", "output_unit", "origin", "scale", "offset", "expected"),
    [("cm", "m", "m", 2., .01, 0., [.02, .01]),
     ("degC", "K", "degC", 20., 1., 273.15, [20., 19.])],
)
def test_received_path_keeps_its_physical_points_direction_and_output(
    tmp_path, source_unit, receiving_unit, output_unit, origin, scale, offset, expected,
):
    from ml_platform_symbolic import evaluate_equations
    from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result

    def observations(root, unit, target_unit, x, y):
        cfg, frame = problem(root)
        frame.assign(x=x, y=y).to_csv(root / "data.csv", index=False)
        cfg["data"].update(units={"x": unit, "y": target_unit},
                           coordinate_roles={"x": "value", "y": "value"})
        return cfg

    x = origin + np.arange(12)
    receiving_x = x * scale + offset
    receiving_y = receiving_x
    original = tmp_path / "original"
    cfg = observations(original, source_unit, output_unit, x, x if offset else receiving_y)
    study = create_study({"problem": cfg, "sources": [{"manual": {"id": "f", "expression": "x"}}]},
                         run_dir=original / "study")
    request = {"kind": "interpretation", "ids": ["f@manual"], "paths": [
        {"id": "backward", "at": {"x": origin}, "direction": {"x": -1.}, "steps": [0., 1.],
         "path_unit": source_unit, "derivative_step": .125, "analytic_orders": [1]}
    ]}
    analysis = evaluate_equations(study, request, run_dir=original / "analysis")
    old = read_evaluation_result(analysis)["results"][0]["paths"][0]
    package = export_result(analysis, subjects={"f": "f@manual"}, run_dir=tmp_path / "transfer", figures=False)
    original.rename(tmp_path / "hidden")
    package = package.rename(tmp_path / "received")
    transfer = load_result(package, load_predictors=False)
    cfg = observations(tmp_path / "receiver", receiving_unit, "K" if offset else output_unit,
                       receiving_x, receiving_y)
    requirement = {"kind": "path_execution", "request": request["paths"][0]}
    new_study = create_study(
        {"problem": cfg, "sources": transfer["sources"], "required_answers": [requirement],
         "engineering_tolerance": {"metric": "rmse", "value": .1, "unit": "K" if offset else output_unit}},
        run_dir=tmp_path / "receiving-study",
    )
    replay = evaluate_equations(new_study, next(iter(transfer["request_templates"].values())),
                                run_dir=tmp_path / "replay")
    path = read_evaluation_result(replay)["results"][0]["paths"][0]
    for item in (old, path):
        assert item["source_points"] == [[origin], [origin - 1]]
        assert item["input_units"] == {"x": source_unit} and item["unit"] == output_unit
        assert item["valid"] == [True, True] and item["prediction"] == pytest.approx(expected)
        assert item["secants"]["values"] == pytest.approx([expected[1] - expected[0]])
        assert item["derivative"]["values"] == pytest.approx([expected[1] - expected[0]] * 2)
        [partial] = item["analytic_derivatives"]
        assert partial["values"] == pytest.approx([expected[0] - expected[1]] * 2)

    comparison = compare_equations(new_study, run_dir=tmp_path / "comparison", evaluations=[replay], pair_ids=[])
    choice = choose_hypothesis(comparison, run_dir=tmp_path / "choice", reason="Different physical use points",
                               candidate_id=transfer["subject_ids"]["f"])
    [support] = read_json(choice / "decision.json")["required_answer_support"]
    assert support["status"] == "unavailable"
    assert not support["matches"]


def test_evaluate_cli_preserves_failed_answers_and_returns_failure(tmp_path, monkeypatch, capsys):
    import sys

    from ml_platform_symbolic.__main__ import main
    from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result

    cfg, _ = problem(tmp_path / "input")
    study = create_study({"problem": cfg, "sources": [{"manual": {"id": "line", "expression": "2*x+5"}}]},
                         run_dir=tmp_path / "study")
    request = write_json(tmp_path / "request.json", {"kind": "interpretation", "max_wall_seconds": .001,
        "paths": [{"id": "path", "at": {"x": 1.}, "direction": {"x": 1.}, "steps": [0., 1.], "path_unit": "1"}]})
    target = tmp_path / "timeout"
    monkeypatch.setattr(sys, "argv", ["symbolic", "evaluate", str(study), "--request", str(request), "--run-dir", str(target)])
    with pytest.raises(SystemExit) as exit:
        main()
    assert exit.value.code == 1
    assert json.loads(capsys.readouterr().out) == {"output": str(target), "outcome": "failed", "reason": "worker timeout"}
    saved = read_evaluation_result(target)
    assert saved["worker_exit_code"] != 0
    assert saved["answers"][0]["status"] == "unavailable"


def _rehash_result(directory):
    """Reach scientific binding checks after deliberate, fully rehashed damage."""
    index = read_json(directory / "metadata/output_index.json")
    index["files"] = {name: digest(directory / name) for name in index["files"]}
    from ml_platform_symbolic.report_storage import write_inventory
    write_inventory(directory, index)
    manifest = read_json(directory / "result_manifest.json")
    manifest["execution_files"] = {name: index["files"][name] for name in manifest["execution_files"]}
    manifest["publication_sha256"] = digest(directory / "metadata/publication.json")
    write_json(directory / "result_manifest.json", manifest)


def _replace_result_report(directory, view):
    """Regenerate the report blocks before testing a scientific binding mutation."""
    from ml_platform_symbolic.report_storage import EVIDENCE_DIRECTORY, INDEX_NAME, MEDIA_NAME, write_inventory, write_report_document

    index = read_json(directory / MEDIA_NAME)
    manifest = read_json(directory / "result_manifest.json")
    hashes = {}
    write_report_document(directory, view, file_hashes=hashes)
    referenced = {Path(name).stem for name in hashes if name.startswith(EVIDENCE_DIRECTORY)}
    for name in index["files"]:
        if name.startswith(EVIDENCE_DIRECTORY) and Path(name).stem not in referenced:
            (directory / name).unlink()
    names = [name for name in index["files"] if not name.startswith(EVIDENCE_DIRECTORY)]
    names.extend(EVIDENCE_DIRECTORY + sha + ".bin" for sha in sorted(referenced))
    index["files"] = {name: digest(directory / name) for name in names}
    write_inventory(directory, index)
    manifest["publication_sha256"] = digest(directory / INDEX_NAME)
    manifest["execution_files"] = {name: index["files"][name] for name in manifest["execution_files"]}
    write_json(directory / "result_manifest.json", manifest)


def test_response_use_does_not_adopt_absolute_levels_or_open_final(tmp_path, monkeypatch):
    cfg, frame = problem(tmp_path / "input")
    plan = {
        "problem": cfg,
        "sources": [
            {"manual": {"id": "biased", "expression": "2*x+1005"}},
            {"manual": {"id": "flat", "expression": "5"}},
        ],
        "purpose": "response_comparison",
        "engineering_tolerance": {"metric": "rmse", "value": 0.001, "unit": canonical_unit(cfg["data"]["units"][cfg["data"]["target_column"]])},
        "response_validation": {
            "pairs": [["006", "007"], ["008", "009"]],
            "tolerance": {"value": 0.001, "unit": "1"},
            "scope": "Two specified paired changes; level offset is outside this response purpose",
        },
    }
    study = create_study(plan, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=["biased@manual", "flat@manual"])
    choice = choose_hypothesis(
        comparison, run_dir=tmp_path / "choice", candidate_id="biased@manual", reason="Observed-pair response only"
    )
    decision = read_json(choice / "decision.json")
    assert decision["status"] == "adopt"
    assert decision["response_evidence"]["metrics"]["rmse"] == 0
    with pytest.raises(ValueError, match="local_prediction-purpose"):
        calibrate_prediction(
            study,
            choice,
            tmp_path / "never-read.csv",
            run_dir=tmp_path / "wrong-purpose-interval",
            exchangeability="independent_rows",
            observation_model="Not a prediction choice",
        )
    response_handoff = export_result(comparison, decision_dir=choice, run_dir=tmp_path / "response-handoff")
    assert load_result(response_handoff)["predictions"] == {}
    executable = export_result(comparison, decision_dir=choice, run_dir=tmp_path / "received-result",
                               subjects={"response": "biased@manual"}, figures=False)
    frame.to_csv(tmp_path / "new-input.csv", index=False)
    monkeypatch.chdir(tmp_path)
    entry = load_result(executable)["manifest"]["subjects"]["response"]
    operations = {item["id"]: item for item in entry["operations"]}
    assert set(operations) == {"point_prediction", "response_difference", "formula_analysis"}
    assert operations["point_prediction"]["identifier"]["required"] is False
    pair_operation = operations["response_difference"]
    assert pair_operation["identifier"]["required"] is True and pair_operation["csv_header"] == "sample_id,x"
    assert [row["column"] for row in pair_operation["required_columns"]] == ["sample_id", "x"]
    assert "006,<xの実値>" in pair_operation["csv_example"] and "第2点−第1点" in pair_operation["output_meaning"]
    assert "response_comparison" in pair_operation["support_meaning"] and "新入力" in pair_operation["support_meaning"]
    exec(pair_operation["next_action"], {})
    changes = pd.read_csv("predictions/predictions.csv", dtype={"left_sample_id": str, "right_sample_id": str})
    assert changes.left_sample_id.tolist() == ["006", "008"]
    assert changes.right_sample_id.tolist() == ["007", "009"]
    assert changes.left_row_index.tolist() == [6, 8] and changes.right_row_index.tolist() == [7, 9]
    assert changes.difference.tolist() == [2., 2.] and changes.valid.all()
    info = read_json("predictions/prediction_info.json")
    assert info["operation"] == "response_difference" and info["response_definition"] == "second minus first"
    assert "not a replay" in info["response_meaning"] and info["use_decision"]["purpose"] == "response_comparison"
    readme = Path("predictions/README.txt").read_text(encoding="utf-8")
    assert all(text in readme for text in ("二点間", "第2点−第1点", "biased@manual", "response_comparison",
                                            "left_row_index", "新入力の精度", info["consumed_inputs"]["sha256"]))
    example_root = tmp_path / "guide-example"
    example_root.mkdir()
    shutil.copytree(executable, example_root / "received-result")
    example_csv = example_root / "new-input.csv"
    example_csv.write_text(pair_operation["csv_example"], encoding="utf-8")
    example = read_observations(example_csv)
    expected_ids = list(dict.fromkeys(identifier for pair in info["response_pairs"] for identifier in pair))
    assert example.sample_id.tolist() == expected_ids == ["006", "007", "008", "009"]
    assert list(example) == ["sample_id", "x"] and example.x.tolist() == ["<xの実値>"] * len(example)
    example["x"] = example.sample_id.map(frame.set_index("sample_id").x)
    example.to_csv(example_csv, index=False)
    with monkeypatch.context() as receiving:
        receiving.chdir(example_root)
        exec(pair_operation["next_action"], {})
    example_rows = pd.read_csv(example_root / "predictions/predictions.csv", dtype={"left_sample_id": str, "right_sample_id": str})
    pd.testing.assert_frame_equal(example_rows.drop(columns=["left_row_index", "right_row_index"]),
                                  changes.drop(columns=["left_row_index", "right_row_index"]))
    assert example_rows.left_row_index.tolist() == [0, 2] and example_rows.right_row_index.tolist() == [1, 3]
    pd.testing.assert_frame_equal(read_observations(example_root / "predictions/inputs.csv"), example)
    example_info = read_json(example_root / "predictions/prediction_info.json")
    assert example_info["response_pairs"] == info["response_pairs"]
    assert example_info["consumed_inputs"]["n_rows"] == len(expected_ids)
    exec(operations["formula_analysis"]["next_action"], {})
    assert read_json("new-formula-analysis/request.json") == {}
    assert read_json("new-formula-analysis/formula.json")["equation"] == info["record"]["equation"]
    mathematical = read_json("new-formula-analysis/result.json")
    assert not mathematical["paths"] and not mathematical["equivalence"] and not mathematical.get("quantities")
    assert "engineering_tolerance" not in decision["criteria"]
    result = finalize_hypothesis(study, choice, run_dir=tmp_path / "response-result")
    assert read_json(result.artifacts["response_result"])["final_accessed"] is False
    flat = choose_hypothesis(
        comparison, run_dir=tmp_path / "flat-choice", candidate_id="flat@manual", reason="Wrong response retained"
    )
    assert read_json(flat / "decision.json")["status"] == "defer"
    point_study = create_study({**plan, "purpose": "local_prediction"}, run_dir=tmp_path / "point-study")
    point_comparison = compare_equations(point_study, run_dir=tmp_path / "point-comparison", pair_ids=["biased@manual", "flat@manual"])
    point_choice = choose_hypothesis(
        point_comparison,
        run_dir=tmp_path / "point-choice",
        candidate_id="biased@manual",
        reason="Absolute prediction requires its own error",
    )
    assert read_json(point_choice / "decision.json")["status"] == "defer"
    html = render_report(comparison, output=tmp_path / "response.html", decision_dir=choice)
    assert "Paired-response analysis" in html.read_text(encoding="utf-8")


@pytest.mark.parametrize(("feature", "quantity_name"), [("x", "at_one"), ("x", "ids"),
                                                       ("ids", "at_one"), ("definitions", "ids")])
def test_unadopted_named_equations_and_quantities_move_into_a_new_observation_study(
        tmp_path, monkeypatch, feature, quantity_name):
    from ml_platform_symbolic import evaluate_equations

    original = tmp_path / "original"
    cfg, frame = problem(original, feature)
    study = create_study({"problem": cfg, "sources": [
        {"manual": {"id": "line", "expression": f"2*{feature}+5"}},
        {"manual": {"id": "alternative", "expression": f"2*{feature}+6"}},
    ]}, run_dir=original / "study")
    request = {"kind": "quantity", "quantities": {quantity_name: {
        "definitions": {identifier: {"prediction_at": {feature: 1.}}
                        for identifier in ("line@manual", "alternative@manual")}, "unit": "1",
        "quantity_kind": "declared response quantity", "label": "Named prediction",
    }}}
    values = evaluate_equations(study, request, run_dir=original / "values")
    mathematics = evaluate_equations(study, {"kind": "interpretation", "ids": ["line@manual"],
        "math": {"compare": [{"subject": "alternative@manual"}]},
        "paths": [{"id": "named-input", "at": {feature: 0.}, "direction": {feature: 1.},
                   "steps": [0., 1.], "path_unit": "1"}]}, run_dir=original / "mathematics")
    comparison = compare_equations(study, run_dir=original / "comparison",
                                  evaluations=[values, mathematics], pair_ids=["line@manual", "alternative@manual"])
    package = export_result(comparison, run_dir=tmp_path / "handoff",
                            subjects={"line": "line@manual", "alternative": "alternative@manual"})
    original.rename(tmp_path / "hidden-original")
    moved = tmp_path / "moved"
    shutil.move(str(package), moved)
    saved = load_result(moved)
    assert saved["manifest"]["schema_version"] == RESULT_SCHEMA and saved["view"]["schema_version"] == REPORT_SCHEMA
    assert read_json(moved / "metadata/output_index.json")["layout_version"] == OUTPUT_LAYOUT
    assert (moved / "report.html").is_file()
    assert (moved / "figures/comparison").is_dir()
    assert (moved / "tables/subjects.csv").is_file()
    assert (moved / "equations.txt").is_file()
    assert not saved["view"].get("decision")
    assert not [row for section in saved["view"]["sections"] for table in section["tables"]
                for row in table["rows"] if row.get("request_item") == "math/compare/0"
                and row.get("answer_available") is False]
    assert {"line@manual", "alternative@manual"} <= set(saved["view"]["display_ids"])
    assert set(saved["predictions"]) == {"line", "alternative"}
    actions = [action for action in saved["view"]["reuse"]["quantity_actions"] if action["quantity_id"] == quantity_name
               and action["target_subject_id"] in {"line@manual", "alternative@manual"}]
    assert {action["target_subject_id"] for action in actions} == {"line@manual", "alternative@manual"}
    assert all(action["status"] == "included" and action["next_action"] for action in actions)
    assert {action["quantity"]["quantity_kind"] for action in actions} == {"declared response quantity"}
    assert {action["quantity"]["label"] for action in actions} == {"Named prediction"}
    action_refs = [(action["answer_ref"]["table_id"], action["answer_ref"]["row_index"]) for action in actions]
    assert len(action_refs) == len(set(action_refs))
    assert any((ref["table_id"], index) in action_refs for section in saved["view"]["sections"]
               for item in section["answer_items"] for ref in item["answer_refs"] for index in ref["row_indices"]
               if ref["table_id"] not in {table["id"] for table in section["tables"]})
    np.testing.assert_array_equal(saved["predictions"]["line"].evaluate(frame)[0], 2 * frame[feature] + 5)
    np.testing.assert_array_equal(saved["predictions"]["alternative"].evaluate(frame)[0], 2 * frame[feature] + 6)
    if (feature, quantity_name) == ("x", "at_one"):
        from ml_platform_symbolic import read_formula_analysis

        receiving = tmp_path / "receiving"
        receiving.mkdir()
        shutil.copytree(moved, receiving / "received-result")
        with monkeypatch.context() as cwd:
            cwd.chdir(receiving)
            exec(next(action["next_action"] for action in actions if action["target_subject_id"] == "line@manual"), {})
        _, point = read_formula_analysis(receiving / "new-quantity-values")
        [recomputed] = point["quantities"]
        assert (recomputed["value"], recomputed["quantity_kind"], recomputed["label"]) == (
            7, "declared response quantity", "Named prediction")
        all_tables = {table["id"]: table for section in saved["view"]["sections"] for table in section["tables"]}
        [counter_table] = [table for table in all_tables.values() if table["id"].endswith("equivalence_0_counterexample")]
        [input_row] = [row for row in counter_table["rows"] if row["kind"] == "入力"]
        assert (input_row["name"], input_row["exact_value"], input_row["unit"], input_row["coordinates"]) == ("x", "0", "1", "公開入力")
        exact_values = {row["side"]: row for row in counter_table["rows"] if row["kind"] in {"式の値", "式の差"}}
        assert {side: row["exact_value"] for side, row in exact_values.items()} == {"left": "5", "right": "6", "difference": "-1"}
        assert all(row["unit"] == "1" and row["coordinates"] == "公開出力" and isinstance(row["exact_value"], str)
                   for row in exact_values.values())
        [membership] = all_tables[counter_table["id"] + "_membership"]["rows"]
        assert membership["requested_input_domain"] == "satisfied"
        assert membership["original_guards"] == {"left": "satisfied", "right": "satisfied"}
        assert set(membership["coefficient_status"].split("; ")) == {"left: proved", "right: proved"}
        assert membership["coefficient_membership_statuses"] == {"left": "proved", "right": "proved"}
        assert "coefficient_admissibility" not in membership
        assert not [row for table in all_tables.values() for row in table["rows"]
                    if row.get("answer_table_id") == counter_table["id"] + "_membership"
                    and row.get("condition_kind") == "形式未確定の元宣言"]
        assert any({counter_table["id"], counter_table["id"] + "_membership"} <= {ref["table_id"] for ref in item["answer_refs"]}
                   for section in saved["view"]["sections"] for item in section["answer_items"])
        before = deepcopy(saved["view"])

        def forbidden(*args, **kwargs):
            raise AssertionError("Repackaging saved subjects must not evaluate or add comparisons")

        with monkeypatch.context() as patch:
            patch.setattr("ml_platform_symbolic.hypotheses.evaluate_prediction", forbidden)
            patch.setattr("ml_platform_symbolic.equation_comparison.compare_equations", forbidden)
            repackaged = export_result(moved, run_dir=tmp_path / "repackaged",
                                       subjects={"renamed": "alternative@manual"}, figures=False)
            second = load_result(repackaged, load_predictors=False)
        assert load_result(moved, load_predictors=False)["view"] == before
        assert second["view"]["plots"] == before["plots"]
        assert second["view"]["analysis_comparisons"] == before["analysis_comparisons"]
        assert {table["id"]: table["rows"] for section in second["view"]["sections"] for table in section["tables"]} == {
            table["id"]: table["rows"] for section in before["sections"] for table in section["tables"]}
        assert set(second["manifest"]["subjects"]) == {"renamed"}
        assert second["manifest"]["subjects"]["renamed"]["source_id"] == "alternative@manual"
        assert not second["request_templates"] and len(second["unavailable_requests"]) == 2
        np.testing.assert_array_equal(load_result(repackaged)["predictions"]["renamed"].predict(frame),
                                      2 * frame[feature] + 6)
    next_cfg, _ = problem(tmp_path / "new-observations", feature)
    new_study = create_study({"problem": next_cfg, "sources": saved["sources"]},
                             run_dir=tmp_path / "new-study")
    assert len(saved["request_templates"]) == 2 and not saved["unavailable_requests"]
    quantity_request = next(r for r in saved["request_templates"].values() if r["kind"] == "quantity")
    assert set(quantity_request["quantities"]) == {quantity_name}
    assert quantity_request["quantities"][quantity_name]["definitions"] == {
        identifier: {"prediction_at": {feature: 1.}, "input_units": {feature: "1"}}
        for identifier in saved["subject_ids"].values()}
    repeated = evaluate_equations(new_study, quantity_request,
                                  run_dir=tmp_path / "new-quantity")
    result = read_json(repeated / "result.json")
    observed = {item["id"]: item["quantities"][0]["value"] for item in result["results"]}
    assert observed[saved["subject_ids"]["line"]] == 7.
    assert observed[saved["subject_ids"]["alternative"]] == 8.
    comparison_request = next(r for r in saved["request_templates"].values() if r["kind"] == "interpretation")
    assert comparison_request["math"]["compare"][0]["subject"] == saved["subject_ids"]["alternative"]
    assert comparison_request["paths"][0]["at"] == {feature: 0.}
    assert comparison_request["paths"][0]["direction"] == {feature: 1.}
    replayed_math = evaluate_equations(new_study, comparison_request, run_dir=tmp_path / "new-mathematics")
    answer = read_json(replayed_math / "result.json")["results"][0]["math"]["equivalence"][0]
    assert answer["mathematical_equality"] is False
    import sys

    from ml_platform_symbolic.__main__ import main

    monkeypatch.setattr(sys, "argv", ["symbolic", "predict", str(moved), "--subject", "alternative",
        "--data", str(tmp_path / "new-observations/data.csv"), "--run-dir", str(tmp_path / "recipient-predictions")])
    main()
    recipient = pd.read_csv(tmp_path / "recipient-predictions/predictions.csv", dtype={"sample_id": str})
    np.testing.assert_array_equal(recipient.prediction, 2 * frame[feature] + 6)
    assert recipient.valid.all() and recipient.sample_id.tolist() == frame.sample_id.tolist()
    # Execute the very instructions carried by the moved package, not a second
    # hand-written approximation of the receiving workflow.
    moved = moved.rename(tmp_path / "received-result")
    frame.to_csv(tmp_path / "new-input.csv", index=False)
    monkeypatch.chdir(tmp_path)
    entry = read_json(moved / "result_manifest.json")["subjects"]["alternative"]
    point_operation = next(item for item in entry["operations"] if item["id"] == "point_prediction")
    assert point_operation["csv_header"] == feature and not point_operation["identifier"]["required"]
    assert [row["column"] for row in point_operation["required_columns"]] == [feature]
    formula_operation = next(item for item in entry["operations"] if item["id"] == "formula_analysis")
    assert "analyze_formula" in formula_operation["next_action"] and "predict_csv" not in formula_operation["next_action"]
    from ml_platform_symbolic.hypotheses import read_prediction_evidence

    reads = []
    with monkeypatch.context() as target_only:
        def selected_prediction(path):
            assert Path(path).resolve() == (moved / entry["file"]).resolve()
            reads.append(path)
            return read_prediction_evidence(path)

        target_only.setattr("ml_platform_symbolic.hypotheses.read_prediction_evidence", selected_prediction)
        exec(point_operation["next_action"], {})
    assert len(reads) == 1
    guided = pd.read_csv("predictions/predictions.csv", dtype={"sample_id": str})
    np.testing.assert_array_equal(guided.prediction, 2 * frame[feature] + 6)
    assert guided.sample_id.tolist() == frame.sample_id.tolist()
    with pytest.raises(FileExistsError):
        exec(point_operation["next_action"], {})
    info = read_json("predictions/prediction_info.json")
    assert info["input_observations"]["sha256"] == digest("new-input.csv")
    assert info["record"] == read_json(moved / entry["file"])["record"]
    assert info["schema"] == saved["predictions"]["alternative"].schema
    assert info["source_runtime"]["producer_runtime"] == saved["view"]["reuse"]["runtime"]["producer_runtime"]
    assert "SOURCE_MANIFEST.json.runtime" in info["source_runtime"]["installation"]
    assert "MANIFEST.json.runtime" in info["source_runtime"]["installation"]
    assert {path.name for path in Path("predictions").iterdir()} == {"README.txt", "inputs.csv", "predictions.csv", "prediction_info.json"}
    readme = Path("predictions/README.txt").read_text(encoding="utf-8")
    assert "alternative@manual" in readme and info["predictions_sha256"] in readme
    Path("predictions").rename("package-predictions")
    shutil.copy2(moved / entry["file"], Path(entry["file"]).name)
    exec(point_operation["file_next_action"], {})
    pd.testing.assert_frame_equal(pd.read_csv("predictions/predictions.csv", dtype={"sample_id": str}), guided)
    assert read_json("predictions/prediction_info.json")["input_artifact"]["sha256"] == digest(Path(entry["file"]).name)
    Path("predictions").rename("file-predictions")
    Path("new-input.csv").write_text("x,x\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate CSV header"):
        exec(point_operation["file_next_action"], {})


def test_shared_fit_preserves_each_saved_quantity_and_replays_only_its_member(tmp_path, monkeypatch):
    from test_eiv import eiv_request, eiv_study

    from ml_platform_symbolic import analyze_formula, evaluate_equations, read_formula_analysis, read_report_evidence, verify_report
    from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result

    study = eiv_study(tmp_path / "observations", target_only=True, covariance={"kind": "known", "values": [[1.]]},
                      questions=True, question_confidence=.8)
    request = eiv_request(study, "interval", questions=[{"id": "slope", "range": [-5., 8.]}], tolerance=1e-6)
    worker_setup = tmp_path / "sitecustomize.py"
    worker_setup.write_text(
        "from ml_platform_symbolic import fitting\n"
        "_solve = fitting.sparse_minimum\n"
        "def solve_with_same_recorded_time(*args, **kwargs):\n"
        "    optimum, diagnostic = _solve(*args, **kwargs)\n"
        "    return optimum, {**diagnostic, 'wall_seconds': 1.0}\n"
        "fitting.sparse_minimum = solve_with_same_recorded_time\n",
        encoding="utf-8",
    )
    with monkeypatch.context() as workers:
        # The fit content differs only when actual science differs; do not use clock jitter as an answer identity.
        workers.setenv("PYTHONPATH", str(tmp_path), prepend=pathsep)
        analyses = []
        for index, expression in enumerate(("a", "a+1")):
            request["quantities"]["slope"]["definition"] = {"expression": expression}
            analyses.append(evaluate_equations(study, request, run_dir=tmp_path / f"analysis{index}"))
    results = [read_evaluation_result(directory) for directory in analyses]
    [left, right] = [result["results"][0] for result in results]
    assert left["prediction_record"]["id"] == right["prediction_record"]["id"]
    assert results[0]["answers"][0]["id"] == results[1]["answers"][0]["id"]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=analyses, pair_ids=[])
    package = export_result(comparison, run_dir=tmp_path / "received-result", figures=False,
                            subjects={"fit": left["prediction_record"]["id"]})
    received = load_result(package, load_predictors=False)
    actions = received["view"]["reuse"]["quantity_actions"]
    assert [action["status"] for action in actions] == ["included", "included"]
    assert [action["quantity"]["definition"]["expression"] for action in actions] == ["a", "a+1"]
    assert {action["saved_answer_ref"]["analysis_sha256"] for action in actions} == {
        digest(directory / "result.json") for directory in analyses
    }
    coefficients = left["prediction_record"]["equation"]["parameters"]
    fitted_slope = coefficients["a"]["value"]
    assert [item["questions"][0]["optimum_value"] for item in (left, right)] == pytest.approx([fitted_slope, fitted_slope + 1])
    assert verify_report(package)["files_checked"] > 0
    catalog = read_report_evidence(package)["catalog"]
    for index, action in enumerate(actions):
        reference = action["answer_ref"]
        csv_file = package / "tables" / (reference["table_id"] + ".csv")
        row = pd.read_csv(csv_file).iloc[reference["row_index"]]
        assert json.loads(row["saved_answer_ref"]) == action["saved_answer_ref"]
        assert json.loads(row["definition"]) == action["quantity"]["definition"]
        assert row["optimum_value"] == pytest.approx(fitted_slope + index)
        answer, = [item for section in received["view"]["sections"] for item in section["answer_items"]
                   if any(ref["table_id"] == reference["table_id"] and reference["row_index"] in ref["row_indices"]
                          for ref in item["answer_refs"])]
        assert any(item["id"] == answer["id"] and item["title"] == answer["title"] for item in catalog["answers"])
        focused = read_report_evidence(package, answers=[answer["id"]])
        assert focused["answers"] == {answer["id"]: answer}
        assert focused["execution"]["quantity_actions"] == [action]
        assert focused["execution"]["subjects"]["fit"]["file"] == action["file"]
        selection = focused["tables"][reference["table_id"]]
        assert selection["rows"][selection["row_indices"].index(reference["row_index"])]["saved_answer_ref"] == action["saved_answer_ref"]
        complete_figures = {figure["id"]: figure for figure in received["view"]["plots"]["figures"]}
        assert focused["figures"] == {identifier: complete_figures[identifier] for identifier in answer["figure_ids"]}

    # Formula replay has a complete named execution input even without the visualization files.
    (package / "report.html").rename(tmp_path / "separate-report.html")
    with pytest.raises(ValueError, match="missing.*report.html|inventory differs"):
        load_result(package, load_predictors=False)
    monkeypatch.chdir(tmp_path)
    for index, action in enumerate(actions):
        run = {}
        exec(action["next_action"], run)
        declaration, outcome = read_formula_analysis(run["analysis"])
        assert outcome["quantities"][0]["value"] == pytest.approx(fitted_slope + index)
        assert declaration["source"]["result_member"]["sha256"] == digest(package / action["file"])
        run["analysis"].rename(tmp_path / f"point{index}")
    member = package / received["manifest"]["subjects"]["fit"]["file"]
    member.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact changed"):
        analyze_formula({"source": {"package": package, "subject": "fit"}}, run_dir=tmp_path / "changed-member")


def test_row_prediction_reasons_survive_handoff_and_public_cli(tmp_path, monkeypatch):
    import sys

    from ml_platform_symbolic import predict_csv
    from ml_platform_symbolic.__main__ import main
    from ml_platform_symbolic.expressions import parse_expression

    variables = [{"id": "x0", "column": "x", "unit": "1", "domain": [-2., 2.]}]
    predictor = Prediction.bind({"id": "reciprocal", "kind": "explicit",
        "equation": parse_expression("1/x0", variables, trainable=False)}, {
        "variables": variables, "target": {"column": "y", "unit": "1", "domain": [0., 10.]},
        "feature_ranges": [[-1., 1.]],
    })
    path = save_prediction(tmp_path / "prediction.json", predictor)
    frame = pd.DataFrame({"sample_id": ["domain", "target", "hole", "inside", "outside", "nonnumeric"],
                          "measurement_id": ["0001", "0002", "0003", "0004", "0005", "0006"],
                          "batch_id": ["07"] * 6, "x": ["-3", "-2", "0", "0.5", "2", "missing"],
                          "y": [99.] * 6, "unused": ["not consumed"] * 6})
    status = load_prediction(path).evaluate_rows(frame)
    np.testing.assert_array_equal(status.valid, [False, False, False, True, True, False])
    np.testing.assert_allclose(status.prediction, [np.nan, np.nan, np.nan, 2., .5, np.nan], equal_nan=True)
    assert status.invalid_reason.tolist() == [
        "outside_declared_input_domain",
        "outside_declared_target_domain", "frozen_prediction_view_undefined_or_unrepresentable", None, None,
        "input_coordinate_unrepresentable"]
    assert status.training_range_status.tolist() == [
        "input_unavailable", "outside_marginal_ranges", "inside_marginal_ranges",
        "inside_marginal_ranges", "outside_marginal_ranges", "input_unavailable"]
    assert pd.isna(status.prediction_view_valid.iloc[0])
    assert pd.isna(status.target_domain_valid.iloc[2])
    assert pd.isna(status.output_coordinate_valid.iloc[1])
    values, valid = predictor.evaluate(frame)
    np.testing.assert_array_equal(valid, status.valid)
    np.testing.assert_allclose(values, status.prediction, equal_nan=True)
    with pytest.raises(ValueError, match="undefined/outside domain"):
        predictor.predict(frame.iloc[[2]])
    from ml_platform_symbolic.implicit import ImplicitRelation, load_relation

    with pytest.raises(ValueError, match="saved implicit relation"):
        load_relation(path)

    relation = ImplicitRelation.bind({"id": "reciprocal-relation", "kind": "implicit",
        "residual": parse_expression("target*x0-1", [*variables,
            {"id": "target", "column": "y", "unit": "1"}], trainable=False),
        "predictor": predictor.equation}, predictor.schema)
    pd.testing.assert_frame_equal(relation.evaluate_rows(frame), status)
    data = tmp_path / "new-input.csv"
    frame.to_csv(data, index=False)
    output = tmp_path / "prediction-output"
    units_file = write_json(tmp_path / "units.json", {"x": "1"})
    monkeypatch.setattr(sys, "argv", ["symbolic", "predict", str(path), "--data", str(data),
                                     "--id-column", "measurement_id", "--id-column", "batch_id",
                                     "--units", str(units_file), "--output-unit", "1",
                                     "--run-dir", str(output)])
    main()
    rows = pd.read_csv(output / "predictions.csv")
    assert rows.sample_id.tolist() == frame.sample_id.tolist()
    np.testing.assert_allclose(rows.prediction, status.prediction, equal_nan=True)
    np.testing.assert_array_equal(rows.valid, status.valid)
    assert rows.training_range_status.tolist() == status.training_range_status.tolist()
    info = read_json(output / "prediction_info.json")
    assert "not accuracy" in info["valid_meaning"]
    assert info["input_artifact"]["sha256"] == digest(path)
    assert info["input_observations"]["sha256"] == digest(data)
    assert info["predictions_sha256"] == digest(output / "predictions.csv")
    identifiers = ["measurement_id", "batch_id"]
    consumed = read_observations(output / info["consumed_inputs"]["file"], optional_identifiers=identifiers)
    assert info["consumed_inputs"]["sha256"] == digest(output / "inputs.csv")
    assert info["consumed_inputs"]["columns"] == ["sample_id", *identifiers, "x"]
    assert info["consumed_inputs"]["identifier_columns"] == ["sample_id", *identifiers]
    assert info["consumed_inputs"]["n_rows"] == len(frame)
    assert info["consumed_inputs"]["input_units"] == {"x": "1"} and info["consumed_inputs"]["target_column"] is None
    readme = (output / "README.txt").read_text(encoding="utf-8")
    assert all(reason in readme for reason in rows.invalid_reason.dropna())
    assert "0-based" in readme and "使っていません" in readme and "各軸範囲" in readme
    assert info["predictions_sha256"] in readme and info["consumed_inputs"]["sha256"] in readme
    pd.testing.assert_frame_equal(consumed, frame[["sample_id", *identifiers, "x"]])
    pd.testing.assert_frame_equal(predictor.evaluate_rows(consumed, units=info["consumed_inputs"]["input_units"]), status)


    direct = predict_csv(path, data, run_dir=tmp_path / "point-direct",
                         units={"x": "1"}, output_unit="1", id_columns=identifiers)
    files = {"README.txt", "inputs.csv", "predictions.csv", "prediction_info.json"}
    assert {file.name for file in output.iterdir()} == {file.name for file in direct.iterdir()} == files
    assert info["input_observations"] == {"path": str(data), "sha256": digest(data), "n_rows": len(frame)}
    for name in files:
        assert (output / name).read_bytes() == (direct / name).read_bytes()
    saved_rows = pd.read_csv(output / "predictions.csv", dtype=dict.fromkeys(identifiers, str))
    assert saved_rows.measurement_id.tolist() == frame.measurement_id.tolist()
    assert saved_rows.batch_id.tolist() == frame.batch_id.tolist()
    np.testing.assert_allclose(saved_rows.prediction, status.prediction, equal_nan=True)
    np.testing.assert_array_equal(saved_rows.valid, status.valid)
    pair_file = write_json(tmp_path / "pairs.json", [["inside", "outside"], ["domain", "inside"], ["inside", "hole"]])
    paired_output = tmp_path / "paired-output"
    monkeypatch.setattr(sys, "argv", ["symbolic", "predict", str(path), "--data", str(data),
                                     "--pairs", str(pair_file), "--run-dir", str(paired_output)])
    main()
    paired = pd.read_csv(paired_output / "predictions.csv")
    assert paired.left_row_index.tolist() == [3, 0, 3] and paired.right_row_index.tolist() == [4, 3, 2]
    assert paired.left_valid.tolist() == [True, False, True] and paired.right_valid.tolist() == [True, True, False]
    assert paired.valid.tolist() == [True, False, False] and paired.difference.iloc[0] == -1.5
    assert paired.left_invalid_reason.iloc[1] == status.invalid_reason.iloc[0]
    assert paired.right_invalid_reason.iloc[2] == status.invalid_reason.iloc[2]
    pair_info = read_json(paired_output / "prediction_info.json")
    assert pair_info["response_pairs"] == read_json(pair_file)
    pair_inputs = read_observations(paired_output / "inputs.csv")
    assert pair_inputs.x.iloc[paired.left_row_index].astype(float).tolist() == [.5, -3., .5]
    assert pair_inputs.x.iloc[paired.right_row_index].astype(float).tolist() == [2., .5, 0.]
    repeated = predict_csv(path, paired_output / "inputs.csv", run_dir=tmp_path / "paired-repeat",
                           units=pair_info["consumed_inputs"]["input_units"], pairs=pair_info["response_pairs"])
    pd.testing.assert_frame_equal(pd.read_csv(repeated / "predictions.csv"), paired)
    # Rejected input must leave no output, and publication requires a new directory.
    bad = tmp_path / "malformed-input.csv"
    corruptions = [("x,x\n1,2\n", "Duplicate CSV header"),
                   ("measurement_id,batch_id,x\n0001,07,1,2\n", "Malformed CSV rows"),
                   ("measurement_id,batch_id,x\n,07,1\n", "Missing/empty identifier"),
                   ("measurement_id,x\n0001,1\n", "Missing declared identity/group column")]
    for index, (content, reason) in enumerate(corruptions):
        bad.write_text(content, encoding="utf-8")
        destination = tmp_path / f"invalid-{index}"
        with pytest.raises(ValueError, match=reason):
            predict_csv(path, bad, run_dir=destination, id_columns=identifiers)
        assert not destination.exists()
    empty = tmp_path / "existing-empty-output"
    empty.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        predict_csv(path, data, run_dir=empty)
    assert not list(empty.iterdir())


def test_new_input_response_difference_cancels_output_origin_and_keeps_units(tmp_path, monkeypatch):
    from ml_platform_symbolic import predict_csv
    from ml_platform_symbolic.expressions import parse_expression

    variables = [{"id": "x0", "column": "temperature", "unit": "K", "coordinate_role": "value"}]
    model = Prediction.bind({"id": "temperature", "kind": "explicit",
        "equation": parse_expression("x0", variables, trainable=False)}, {
            "variables": variables, "target": {"column": "response", "unit": "K", "coordinate_role": "value"}})
    artifact = save_prediction(tmp_path / "temperature.json", model)
    data = tmp_path / "input.csv"
    pd.DataFrame({"sample_id": ["cold", "warm"], "temperature": [0., 10.], "unused": [1, 2]}).to_csv(data, index=False)
    from ml_platform_symbolic import hypotheses


    execute, calls = hypotheses._prediction_evaluation, []

    def once(*args, **kwargs):
        calls.append(None)
        return execute(*args, **kwargs)

    monkeypatch.setattr(hypotheses, "_prediction_evaluation", once)
    calculation_data, input_units = data, {"temperature": "degC"}
    for index, difference_unit in enumerate(("degC", "delta_degC", "K"), 1):
        output = predict_csv(artifact, calculation_data, run_dir=tmp_path / ("difference-" + str(index)), units=input_units,
                             output_unit=difference_unit, pairs=[["cold", "warm"]])
        [row] = pd.read_csv(output / "predictions.csv").to_dict("records")
        assert len(calls) == index and row["difference"] == pytest.approx(10.)
        assert row["left_prediction"] == 273.15 and row["right_prediction"] == 283.15
        assert row["operand_unit"] == row["working_unit"] == "K" and row["difference_unit"] == difference_unit
        info = read_json(output / "prediction_info.json")
        assert info["output_unit"] == difference_unit and info["output_quantity_role"] == "difference"
        assert info["response_operand_unit"] == info["working_prediction_unit"] == "K"
        assert info["requested_input_units"] == {"temperature": "degC"}
        assert info["input_observations"]["sha256"] == digest(calculation_data)
        consumed = read_observations(output / "inputs.csv")
        assert list(consumed) == ["sample_id", "temperature"] and consumed.temperature.tolist() == [0., 10.]
        assert info["consumed_inputs"]["input_units"] == {"temperature": "degC"}
        assert info["consumed_inputs"]["sha256"] == digest(output / "inputs.csv")
        readme = (output / "README.txt").read_text(encoding="utf-8")
        assert "左右の公開点の単位: K" in readme and "出力量の単位: " + difference_unit in readme
        calculation_data, input_units = output / "inputs.csv", info["consumed_inputs"]["input_units"]
    # Independent numeric calibration: public values round together, but the
    # signed working contrast is 1 and must keep the negative inverse scale.
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    for index, scale in enumerate((-2., -.5), 4):
        affine = Prediction.bind({"id": "affine", "kind": "explicit",
            "equation": parse_expression("x0", variables, trainable=False)}, {
                "variables": variables, "target": {"column": "y", "unit": "1"},
                "unit_coordinates": {"columns": {"y": {
                    "source_unit": "1", "problem_unit": "1", "scale": scale, "offset": 1e16,
                    "origin": "calibration"}}}})
        path = save_prediction(tmp_path / "affine.json", affine)
        pd.DataFrame({"sample_id": ["zero", "one", "huge"], "x": [0., 1., 1e308]}).to_csv(data, index=False)
        output = predict_csv(path, data, run_dir=tmp_path / ("difference-" + str(index)),
                             pairs=[["zero", "one"], ["zero", "huge"]])
        rows = pd.read_csv(output / "predictions.csv")
        assert len(calls) == index
        assert rows.left_prediction.iloc[0] == rows.right_prediction.iloc[0] == -1e16 / scale
        assert rows.left_working_prediction.iloc[0] == 0. and rows.right_working_prediction.iloc[0] == 1.
        assert rows.working_difference.iloc[0] == 1. and rows.difference.iloc[0] == 1. / scale
        assert rows.valid.iloc[0]
        assert rows.right_valid.iloc[1] == rows.valid.iloc[1] == (scale == -2.)
        if scale == -.5:
            assert pd.isna(rows.difference.iloc[1])
            assert rows.right_invalid_reason.iloc[1] == "public_output_coordinate_unrepresentable"
        info = read_json(output / "prediction_info.json")
        assert info["response_operand_unit"] == info["output_unit"] == info["working_prediction_unit"] == "1"
        assert "public operands" in info["response_calculation"]


def test_row_prediction_reports_unrepresentable_public_output_without_filling_it():
    from ml_platform_symbolic.expressions import parse_expression

    variables = [{"id": "x0", "column": "x", "unit": "m"}]
    predictor = Prediction.bind({"id": "length", "kind": "explicit",
        "equation": parse_expression("x0", variables, trainable=False)}, {
        "variables": variables, "target": {"column": "y", "unit": "m"},
    })
    rows = predictor.evaluate_rows(pd.DataFrame({"x": [1., 2.e307]}), output_unit="nm")
    np.testing.assert_array_equal(rows.valid, [True, False])
    np.testing.assert_allclose(rows.prediction, [1.e9, np.nan], equal_nan=True)
    assert rows.invalid_reason.iloc[1] == "public_output_coordinate_unrepresentable"
    assert rows.prediction_view_valid.iloc[1] and rows.target_domain_valid.iloc[1]
    assert not rows.output_coordinate_valid.iloc[1]
    assert rows.training_range_status.tolist() == ["not_recorded", "not_recorded"]


@pytest.mark.parametrize("with_ids", [False, True])
def test_zero_feature_csv_keeps_input_row_positions_without_inventing_observation_ids(tmp_path, with_ids):
    from ml_platform_symbolic import predict_csv
    from ml_platform_symbolic.expressions import parse_expression

    predictor = Prediction.bind({"id": "constant", "kind": "explicit",
        "equation": parse_expression("5", [], trainable=False)},
        {"variables": [], "target": {"column": "y", "unit": "1"}})
    artifact = save_prediction(tmp_path / "constant.json", predictor)
    frame = pd.DataFrame({"row_position": [999, 888], "unused": ["first", "second"]})
    if with_ids:
        frame.insert(0, "sample_id", ["001", "002"])
    data = tmp_path / "original.csv"
    frame.to_csv(data, index=False)
    output = predict_csv(artifact, data, run_dir=tmp_path / "result")
    info = read_json(output / "prediction_info.json")["consumed_inputs"]
    consumed = read_observations(output / "inputs.csv", identifiers=(), optional_identifiers=("sample_id",))
    assert len(consumed) == info["n_rows"] == 2 and info["feature_columns"] == [] and info["input_units"] == {}
    assert info["sha256"] == digest(output / "inputs.csv")
    readme = (output / "README.txt").read_text(encoding="utf-8")
    assert "保存式: y [1] = 5" in readme
    if with_ids:
        assert list(consumed) == ["sample_id"] and consumed.sample_id.tolist() == ["001", "002"]
        assert info["identifier_columns"] == ["sample_id"] and info["row_position_column"] is None
    else:
        position = info["row_position_column"]
        assert list(consumed) == [position] and consumed[position].tolist() == [0, 1]
        assert info["identifier_columns"] == []
        assert "sample_id" not in consumed
        assert "観測IDを作成していません" in readme and position in readme
    assert pd.read_csv(output / "predictions.csv").prediction.tolist() == [5., 5.]
    data.rename(tmp_path / "hidden-original.csv")
    repeated = predict_csv(artifact, output / "inputs.csv", units=info["input_units"], run_dir=tmp_path / "repeated")
    pd.testing.assert_frame_equal(pd.read_csv(repeated / "predictions.csv"), pd.read_csv(output / "predictions.csv"))


def test_ensemble_row_results_keep_invalid_zero_weight_members(tmp_path):
    from ml_platform_symbolic.ensemble import FormulaEnsemble
    from ml_platform_symbolic.equation_evaluation import load_study
    from ml_platform_symbolic.expressions import parse_expression

    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    ensemble = FormulaEnsemble({"variables": variables, "target": {"column": "y", "unit": "1"}}, [
        {"weight": 0., "equation": parse_expression("1/x0", variables, trainable=False)},
        {"weight": 1., "equation": parse_expression("2", variables, trainable=False)},
    ], {})
    rows = ensemble.evaluate_rows(pd.DataFrame({"x": [0., 1.]}))
    np.testing.assert_array_equal(rows.valid, [False, True])
    np.testing.assert_allclose(rows.prediction, [np.nan, 2.], equal_nan=True)
    assert rows.invalid_reason.iloc[0] == "frozen_prediction_view_undefined_or_unrepresentable"
    assert pd.isna(rows.target_domain_valid.iloc[0])
    artifact = save_prediction(tmp_path / "ensemble.json", ensemble._prediction())
    cfg, _ = problem(tmp_path / "input")
    study = create_study({"problem": cfg, "sources": [{"bundle": str(artifact)}]},
                         run_dir=tmp_path / "study")
    identifier = load_study(study)[1][0]["id"]
    comparison = compare_equations(study, pair_ids=[], run_dir=tmp_path / "comparison")
    package = export_result(comparison, subjects={"ensemble": identifier}, figures=False, run_dir=tmp_path / "handoff")
    saved = load_result(package)
    [model] = saved["view"]["plots"]["models"]
    assert model["formula"].startswith("Native ensemble;") and model["display_formula_label"] is None
    assert model["coordinate"] == "public" and model["formula_input_coordinates"] == "public source inputs"
    assert model["formula_inputs"] == [{"column": "x", "unit": "1", "coordinate_role": None}]
    assert len(model["components"]) == 2
    assert all(member["formula_input_coordinates"] == "public source inputs" and member["formula_inputs"] == model["formula_inputs"]
               for member in model["components"])
    receiving_rows = saved["predictions"]["ensemble"].evaluate_rows(pd.DataFrame({"x": [0., 1.]}))
    np.testing.assert_array_equal(receiving_rows.valid, [False, True])
    np.testing.assert_allclose(receiving_rows.prediction, [np.nan, 2.], equal_nan=True)
    operations = saved["manifest"]["subjects"]["ensemble"]["operations"]
    assert {operation["id"] for operation in operations} == {"point_prediction", "response_difference"}
    for operation in operations:
        assert "保存した実行viewと各memberの元guardに依存" in operation["guard_summary"]
        assert "重み0のmemberも無効値を隠しません" in operation["guard_summary"]
        assert "追加の演算guardは保存されていません" not in operation["guard_summary"]
    condition_tables = {table["id"]: table for section in saved["view"]["sections"] for table in section["tables"]}
    guard_rows = [condition_tables[ref["table_id"]]["rows"][index] for ref in operations[0]["condition_refs"] for index in ref["row_indices"]
                  if condition_tables[ref["table_id"]]["rows"][index].get("condition_kind") == "式の実行guard"]
    assert any(row.get("equation_role") == "ensemble_member" and row.get("member_index") == 0
               and row.get("member_weight") == 0 and row.get("coordinates") == "public" and "!= 0" in row["text"] for row in guard_rows)
    blocks = {block.splitlines()[0]: block for block in (package / "README.txt").read_text(encoding="utf-8").split("\n操作: ")[1:]}
    for operation in operations:
        block = blocks[operation["title"]]
        assert "member 0 / 保存重み 0.0:" in block and "1 / x" in block
        assert "member 1 / 保存重み 1.0:" in block
        assert "member固有guard [public]:" in block and "!= 0" in block
        assert "重み0からguard無視を推論しません" in block


def test_unvalued_family_handoff_stays_a_declaration_until_explicit_binding(tmp_path):
    from ml_platform_symbolic import analyze_formula, bind_formula
    from ml_platform_symbolic.reporting import export_outputs

    analysis = analyze_formula({"id": "family", "schema": {"variables": [
        {"id": "x", "column": "x", "unit": "1", "domain": [-1, 1]}],
        "target": {"column": "y", "unit": "1"}}, "expression": "a*x",
        "parameters": {"a": {"unit": "1", "trainable": True, "bounds": [-3, 3]}},
        "options": {"quantities": {"slope": {"unit": "1", "definition": {"derivative_at": {
            "column": "x", "point": {"x": 0.}, "side": "both"}}}}}},
        run_dir=tmp_path / "analysis")
    readout = export_outputs(analysis, output_dir=tmp_path / "readout", figures=False)
    readme = (readout / "README.txt").read_text(encoding="utf-8")
    guide = readme.split("保存と次の利用:", 1)[1].split("全保存表:", 1)[0]
    assert "この出力は読解資料です" in guide and "実行ファイルの同梱判定ではありません" in guide
    assert "tables/subject_inputs.csv" in guide and "tables/subject_conditions.csv" in guide
    assert "export_result('.', subjects={'chosen': 'SUBJECT_ID'}" in guide
    assert "未値式" in guide and "明示bind" in guide
    assert not (readout / "result_manifest.json").exists() and not (readout / "subjects").exists()
    analysis.rename(tmp_path / "hidden-analysis")
    package = export_result(readout, subjects={"family": "family"}, run_dir=tmp_path / "handoff")
    saved = load_result(package)
    assert saved["predictions"] == {} and saved["sources"] == []
    assert set(saved["formulas"]) == {"family"}
    [operation] = saved["manifest"]["subjects"]["family"]["operations"]
    assert operation["id"] == "formula_analysis" and operation["input_kind"] == "saved_formula"
    assert operation["csv_header"] is None and operation["required_columns"] == []
    assert operation["missing_parameters"] == ["a"] and "明示bind" in operation["invalid_meaning"]
    assert "value" not in saved["records"]["family"]["equation"]["parameters"]["a"]
    [template] = saved["formula_templates"].values()
    assert "slope" in template["options"]["quantities"]
    assert template["quantity_request"] is None
    guidance = template["quantity_unavailable_reason"]
    assert "analyze_formula options" in guidance and "no Prediction-backed quantity request" in guidance
    assert "Unvalued" not in guidance and "bind explicitly" not in guidance
    bound = bind_formula(saved["formulas"]["family"], {"a": 2.}, run_dir=tmp_path / "bound")
    prediction = load_prediction(bound / "prediction.json")
    np.testing.assert_array_equal(prediction.predict(pd.DataFrame({"x": [.5]})), [1.])

    # The same receiving field also describes valued native mathematics. A
    # missing Prediction-backed request does not make its coefficient Q unknown
    # and must not suggest a numerical bind that its capability forbids.
    from ml_platform_symbolic.data import value_digest
    from ml_platform_symbolic.engines.base import (
        DiscoveryRequest,
        ExportError,
        checked_candidate,
        native_input_context,
        native_output,
    )
    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.formula import native_declaration, read_formula_analysis

    schema = {"variables": [{"id": "x", "column": "x", "unit": "1", "domain": [-1, 1]}],
              "target": {"column": "y", "unit": "1"}}
    request = DiscoveryRequest(np.array([[-.5], [.5]]), np.array([-1., 1.]), np.array(["left", "right"]),
        schema["variables"], schema["target"], ["exp", "div"], {"probes": []}, 3, {})
    equation = parse_expression("exp(a/x)", schema["variables"], parameters={
        "a": {"value": 2., "trainable": True, "unit": "1", "bounds": [1, 3]}}, trainable=False)
    with pytest.raises(ExportError) as caught:
        checked_candidate(0, equation, request, lambda rows: np.exp(2 / rows[:, 0]))
    assert caught.value.stage == "ieee_composition_eligibility"
    output = native_output(0, request, {"prefix": ["exp", "div", "a", "x"], "coefficients": [2.]},
        error=caught.value, semantics={"basis": "ordinary real exponential and division"})
    context = native_input_context(request, schema["variables"], schema["target"])
    output["native_context_sha256"] = value_digest(context)
    declaration = native_declaration(output, schema, identifier="valued_native")
    record = {"id": declaration["id"], "kind": "native_result", "native_output_id": output["native_output_id"],
        "formal_declaration": declaration, "origin": {"summary": {"native_outputs": [output],
            "native_output_context": context, "native_probe_tables": request._probe_tables}}}
    options = {"quantities": {"coefficient": {"unit": "1", "definition": {"expression": "a"}}}}
    native_analysis = analyze_formula({"source": record, "options": options}, run_dir=tmp_path / "native-analysis")
    native_package = export_result(native_analysis, subjects={"native": declaration["id"]}, figures=False,
                                   run_dir=tmp_path / "native-handoff")
    received = load_result(native_package)
    [native_template] = received["formula_templates"].values()
    capability = received["manifest"]["subjects"]["native"]["capabilities"]
    assert received["predictions"] == {} and capability["formula_analysis"]
    assert not capability["prediction"] and not capability["numerical_binding"]
    assert native_template["options"] == options and native_template["quantity_request"] is None
    assert native_template["quantity_unavailable_reason"] == guidance
    replay = analyze_formula({"source": native_template["source"], "options": native_template["options"]},
                             run_dir=tmp_path / "received-native-math")
    _, answer = read_formula_analysis(replay)
    [quantity] = answer["quantities"]
    assert quantity["valid"] and quantity["status"] == "computed"
    assert quantity["value"] == 2. and quantity["unit"] == "1" and "prediction" not in answer
    assert quantity["native_admission"]["status"] == "rejected"
    with pytest.raises(ValueError, match="numerical execution is unavailable"):
        bind_formula(native_template["source"], {}, run_dir=tmp_path / "forbidden-native-bind")


def test_formula_comparison_replays_frozen_rhs_after_sender_files_move(tmp_path, monkeypatch):
    from ml_platform_symbolic import analyze_formula, predict_csv
    from ml_platform_symbolic.reporting import load_report_view

    sender = tmp_path / "sender"
    sender.mkdir()
    schema = {"variables": [{"id": "x", "column": "x", "unit": "1"}],
              "target": {"column": "y", "unit": "1"}}
    right = write_json(sender / "right.json", {"id": "same-name", "schema": schema,
                                              "expression": "2*x+6", "parameters": {}})
    analysis = analyze_formula({"id": "same-name", "schema": schema, "expression": "2*x+5", "parameters": {},
        "options": {"compare": [str(right)]}}, run_dir=sender / "analysis")
    view = load_report_view(analysis)
    for display in (["missing-subject"], ["same-name", "same-name"]):
        with pytest.raises(ValueError, match="unique frozen analysis subjects"):
            load_report_view(analysis, show_ids=display)
    assert len(view["subjects"]) == 2
    right_card, = [card for card in view["subjects"] if card["id"] != "same-name"]
    package = export_result(analysis, subjects={"left": "same-name", "right": right_card["id"]},
                            run_dir=tmp_path / "handoff")
    sender.rename(tmp_path / "sender-hidden")
    moved = tmp_path / "received-result"
    shutil.move(str(package), moved)
    received = load_result(moved)
    data = tmp_path / "right-input.csv"
    data.write_text("x\n1\n2\n", encoding="utf-8")
    right_values = predict_csv(moved, data, subject="right", run_dir=tmp_path / "rhs-values")
    np.testing.assert_array_equal(pd.read_csv(right_values / "predictions.csv").prediction, [8., 10.])
    assert read_json(right_values / "prediction_info.json")["metadata"]["source_id"] == right_card["id"]
    before = deepcopy(received["view"])
    for name, display in (("left", ["same-name"]), ("none", [])):
        explicit = export_result(moved, subjects={"right_input": right_card["id"]}, show_ids=display,
                                 figures=False, run_dir=tmp_path / ("explicit-" + name))
        shown = load_result(explicit, load_predictors=False)
        assert shown["view"]["display_ids"] == display and set(shown["manifest"]["subjects"]) == {"right_input"}
        for key in ("subjects", "hypotheses", "sections", "plots", "pairs", "comparison_subject_ids", "comparison_subject_rule", "decision", "interval"):
            assert shown["view"].get(key) == before.get(key)
        if name == "left":
            default = export_result(explicit, subjects={"right_again": right_card["id"]}, figures=False,
                                    run_dir=tmp_path / "default-included-display")
            assert load_result(default, load_predictors=False)["view"]["display_ids"] == ["same-name", right_card["id"]]
    for display in (["same-name"], [right_card["id"]], []):
        shown = load_report_view(moved, show_ids=display)
        assert shown["display_ids"] == display
        assert {key: value for key, value in shown.items() if key not in {"display_ids", "display_rule"}} == {
            key: value for key, value in before.items() if key not in {"display_ids", "display_rule"}}
    for display in (["missing-subject"], ["same-name", "same-name"]):
        with pytest.raises(ValueError, match="unique frozen analysis subjects"):
            load_report_view(moved, show_ids=display)
    for options in ({"decision_dir": "new-decision"}, {"audit_dir": "new-audit"}):
        with pytest.raises(ValueError, match="detached result keeps its frozen evidence"):
            load_report_view(moved, **options)
    render_report(moved, show_ids=["same-name"], output=tmp_path / "single-formula.html")
    assert load_result(moved, load_predictors=False)["view"] == before
    [template] = received["formula_templates"].values()
    comparison, = template["options"]["compare"]
    assert comparison["source"]["kind"] == "formula_declaration"
    assert comparison["source"]["id"] == "same-name"
    monkeypatch.chdir(tmp_path)
    mathematical_operation = next(operation for operation in received["manifest"]["subjects"]["left"]["operations"]
                                  if operation["id"] == "formula_analysis")
    exec(mathematical_operation["next_action"], {})
    replay = tmp_path / "new-formula-analysis"
    answer, = read_json(replay / "result.json")["equivalence"]
    assert answer["mathematical_equality"] is False
    original = read_json(tmp_path / "sender-hidden/analysis/result.json")["equivalence"][0]
    assert answer["equality_status"] == original["equality_status"] == "refuted"
    witness = answer["equality_evidence"]["counterexample"]
    assert witness == original["equality_evidence"]["counterexample"]
    assert {key: witness[key] for key in ("coordinates", "left_exact", "right_exact", "difference_exact")} == {
        "coordinates": {"v0": "0"}, "left_exact": "5", "right_exact": "6", "difference_exact": "-1"}
    bindings = witness["bindings"]
    [input_point] = bindings["inputs"]
    assert (input_point["column"], input_point["working_exact"], input_point["public_exact"], input_point["public_unit"]) == ("x", "0", "0", "1")
    assert {side: value["public_exact"] for side, value in bindings["values"].items()} == {"left": "5", "right": "6", "difference": "-1"}
    assert bindings["values"]["difference"]["coordinate_role"] == "difference"
    assert bindings["feasibility"]["original_guards"] == {"left": "satisfied", "right": "satisfied"}
    for side in ("left", "right"):
        assert bindings["subject_bindings"][side] == {key: answer[side + "_binding"][key] for key in ("equation_sha256", "schema_sha256")}
    for key in ("coefficient_scope", "same_bound_domain_conditions", "domain_evidence", "scope"):
        assert answer[key] == original[key]
    for key in ("equation_sha256", "schema_sha256"):
        assert answer["left_binding"][key] == original["left_binding"][key]
    assert answer["right_binding"] == original["right_binding"]


@pytest.mark.parametrize("with_projection", [False, True])
def test_implicit_handoff_retains_residual_and_only_the_declared_projection(tmp_path, monkeypatch, with_projection):
    import sys

    from ml_platform_symbolic import ImplicitRelation, load_relation, predict_csv
    from ml_platform_symbolic.__main__ import main
    from ml_platform_symbolic.equation_evaluation import load_study
    from ml_platform_symbolic.expressions import parse_expression

    cfg, _ = problem(tmp_path / "input")
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    target = {"column": "y", "unit": "1"}
    residual = parse_expression("target*target-x0", [*variables, {"id": "target", **target}], trainable=False)
    projection = parse_expression("sqrt(x0)", variables, trainable=False) if with_projection else None
    declaration = {"id": "two-branches", "kind": "implicit", "residual": residual, "predictor": projection,
                   "prediction_unavailable_reason": None if with_projection else "Both target branches remain possible"}
    schema = {"variables": variables, "target": target}
    path = ImplicitRelation.bind(declaration, schema).save(tmp_path / "relation.json")
    study = create_study({"problem": cfg,
        "sources": [{"relation": str(path), "candidate_id": "two-branches"}]}, run_dir=tmp_path / "study")
    source_context, [source_record], _, _ = load_study(study)
    assert source_record["native_check"]["passed"] is None
    assert "no independent native comparison" in source_record["native_check"]["kind"]
    if with_projection:
        failed_check = {"passed": False, "kind": "Controlled saved native-fidelity rejection"}
        rejected_path = ImplicitRelation.bind({**declaration, "native_check": failed_check}, schema).save(
            tmp_path / "rejected-relation.json")
        rejected_relation = load_relation(rejected_path)
        with pytest.raises(ValueError, match="Confirmed native fidelity failure"):
            rejected_relation.predict(pd.DataFrame({"x": [1.]}))
        np.testing.assert_array_equal(rejected_relation.residual(pd.DataFrame({"x": [1.], "y": [-1.]})), [0.])
        rejected_study = create_study({"prepared_run": source_context["prepared"]["run"],
            "sources": [{"relation": str(rejected_path), "candidate_id": declaration["id"]}]},
            run_dir=tmp_path / "rejected-study")
        _, [rejected_record], [rejected_row], _ = load_study(rejected_study)
        assert rejected_record["native_check"] == failed_check
        assert rejected_row["prediction_available"] is False
        assert not rejected_row["requirements_eligible"] and rejected_row["native_fidelity"] == "failed"
        invalid_path = ImplicitRelation.bind({**declaration, "native_check": False}, schema).save(
            tmp_path / "invalid-native-check.json")
        with pytest.raises(ValueError, match="native_check must be a mapping or null"):
            create_study({"prepared_run": source_context["prepared"]["run"],
                "sources": [{"relation": str(invalid_path), "candidate_id": declaration["id"]}]},
                run_dir=tmp_path / "invalid-native-check-study")
    identifier = source_record["id"]
    comparison = compare_equations(study, pair_ids=[], run_dir=tmp_path / "comparison")
    package = export_result(comparison, subjects={"relation": identifier}, run_dir=tmp_path / "received-result")
    saved = load_result(package)
    assert set(saved["predictions"]) == ({"relation"} if with_projection else set())
    assert set(saved["relations"]) == {"relation"}
    [card] = saved["view"]["subjects"]
    assert card["prediction_available"] is with_projection
    [model] = saved["view"]["plots"]["models"]
    [residual_component] = model["components"]
    assert [item["column"] for item in residual_component["formula_inputs"]] == ["x", "y"]
    assert [item["unit"] for item in residual_component["formula_inputs"]] == ["1", "1"]
    assert [item["column"] for item in model["formula_inputs"]] == (["x"] if with_projection else ["x", "y"])
    relation = saved["relations"]["relation"]
    original_relation = deepcopy(relation.record)
    source_bytes = (package / saved["manifest"]["subjects"]["relation"]["file"]).read_bytes()
    np.testing.assert_array_equal(relation.residual(pd.DataFrame({"x": [1., 4.], "y": [-1., 2.]})), [0., 0.])
    np.testing.assert_array_equal(relation.residual(pd.DataFrame({"x": [-1.], "y": [0.]})), [1.])
    if with_projection:
        np.testing.assert_array_equal(saved["predictions"]["relation"].predict(pd.DataFrame({"x": [1., 4.]})), [1., 2.])
        assert saved["predictions"]["relation"].evaluate_rows(pd.DataFrame({"x": [-1.]})).valid.tolist() == [False]
    else:
        with pytest.raises(ValueError, match="Both target branches"):
            relation.predict(pd.DataFrame({"x": [1.]}))
        with pytest.raises(ValueError, match="Both target branches"):
            relation.evaluate_rows(pd.DataFrame({"x": [1.]}))
    received = create_study({"problem": cfg, "sources": saved["sources"]},
                            run_dir=tmp_path / "received")
    record = load_study(received)[1][0]
    assert (record["predictor"] is not None) == with_projection
    assert record["execution_view"]["name"] == ("projection" if with_projection else "residual")
    assert load_result(package, load_predictors=False)["relations"] == {}
    pd.DataFrame({"sample_id": ["negative", "positive"], "x": [1., 4.], "y": [-1., 2.], "unused": [99, 99]}).to_csv(
        tmp_path / "new-input.csv", index=False)
    monkeypatch.chdir(tmp_path)
    entry = saved["manifest"]["subjects"]["relation"]
    operations = {operation["id"]: operation for operation in entry["operations"]}
    assert set(operations) == ({"point_prediction", "response_difference", "relation_residual"} if with_projection else {"relation_residual"})
    readme_blocks = {block.splitlines()[0]: block for block in (package / "README.txt").read_text(encoding="utf-8").split("\n操作: ")[1:]}
    residual_block = readme_blocks[operations["relation_residual"]["title"]]
    assert "この操作の式: ((y * y) - x) = 0" in residual_block
    assert "sqrt(" not in residual_block and "0.0 <= (x)" not in residual_block
    assert "演算guard [working]: 演算の全中間値と結果が有限であること" in residual_block
    for operation_id in ("point_prediction", "response_difference") if with_projection else ():
        block = readme_blocks[operations[operation_id]["title"]]
        assert "この操作の式: y [1] = sqrt(x)" in block
        assert "演算guard [public]: 0.0 <= (x)" in block
        assert "((y * y) - x) = 0" not in block
    residual_operation = operations["relation_residual"]
    assert all("invalid_reason" in residual_operation[key] for key in ("next_action", "file_next_action"))
    assert residual_operation["csv_header"] == "x,y" and not residual_operation["identifier"]["required"]
    assert [row["column"] for row in residual_operation["required_columns"]] == ["x", "y"]
    assert "0.0 <= (x)" not in residual_operation["guard_summary"]
    condition_tables = {table["id"]: table for section in saved["view"]["sections"] for table in section["tables"]}
    assert not [condition_tables[ref["table_id"]]["rows"][index] for ref in residual_operation["condition_refs"]
                for index in ref["row_indices"] if condition_tables[ref["table_id"]]["rows"][index].get("condition_kind") == "式の実行guard"]
    if with_projection:
        assert "0.0 <= (x)" in operations["point_prediction"]["guard_summary"]
    exec(residual_operation["next_action"], {})
    residual_rows = pd.read_csv("predictions/predictions.csv")
    assert residual_rows.residual.tolist() == [0., 0.] and residual_rows.valid.all()
    assert residual_rows.sample_id.tolist() == ["negative", "positive"]
    assert "prediction" not in residual_rows
    info = read_json("predictions/prediction_info.json")
    assert info["operation"] == "relation_residual" and info["equation"] == relation.equation
    assert info["record"]["execution_view"] == {"name": "residual", "settings": {}}
    assert info["subject"] == info["record"]["subject"] and info["subject"]["view"] == "residual"
    assert info["metadata"]["source_subject"] == original_relation["subject"]
    assert relation.record == original_relation
    assert (package / entry["file"]).read_bytes() == source_bytes
    assert info["schema"] == relation.schema and info["requested_target_unit"] == "1"
    assert info["residual_quantity"] == relation.residual_quantity
    assert info["output_unit"] == info["residual_quantity"]["unit"] == "1"
    assert info["output_quantity_role"] == info["residual_quantity"]["coordinate_role"]
    assert info["residual_quantity"]["unit_status"] == "known"
    assert "on supplied observed targets" in info["residual_meaning"]
    assert "Invalid rows retain their reasons" in info["residual_meaning"]
    assert info["residual_unit_meaning"] == relation.residual_quantity["scale_meaning"]
    readme = Path("predictions/README.txt").read_text(encoding="utf-8")
    assert "raw残差" in readme and "観測target: y [1]" in readme
    assert relation.residual_quantity["scale_meaning"] in readme and info["residual_meaning"] in readme
    assert info["predictions_sha256"] == digest("predictions/predictions.csv")
    consumed = read_observations("predictions/inputs.csv")
    assert list(consumed) == ["sample_id", "x", "y"] and consumed.y.tolist() == [-1., 2.]
    assert info["consumed_inputs"]["input_units"] == {"x": "1"}
    assert info["consumed_inputs"]["target_column"] == "y" and info["consumed_inputs"]["target_unit"] == "1"
    assert info["consumed_inputs"]["sha256"] == digest("predictions/inputs.csv")
    np.testing.assert_array_equal(relation.residual(consumed, units=info["consumed_inputs"]["input_units"],
        target_unit=info["consumed_inputs"]["target_unit"]), residual_rows.residual)
    Path("predictions").rename("package-residuals")
    shutil.copy2(package / entry["file"], Path(entry["file"]).name)
    scaled_target = read_observations("new-input.csv").drop(columns="sample_id")
    scaled_target["y"] *= 100
    scaled_target.to_csv("scaled-target.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["symbolic", "predict", Path(entry["file"]).name, "--residual",
        "--target-unit", "pct", "--data", "scaled-target.csv", "--run-dir", "file-residuals"])
    main()
    pd.testing.assert_frame_equal(pd.read_csv("file-residuals/predictions.csv"), residual_rows.drop(columns="sample_id"))
    file_info = read_json("file-residuals/prediction_info.json")["consumed_inputs"]
    file_inputs = read_observations("file-residuals/inputs.csv", identifiers=())
    assert file_info["target_unit"] == "pct" and file_inputs.y.tolist() == [-100., 200.]
    assert file_info["identifier_columns"] == [] and "sample_id" not in file_inputs
    np.testing.assert_array_equal(relation.residual(file_inputs, units=file_info["input_units"],
        target_unit=file_info["target_unit"]), residual_rows.residual)
    pd.DataFrame({"x": [1., 4.]}).to_csv("missing-target.csv", index=False)
    with pytest.raises(ValueError, match="observed target column"):
        predict_csv(package, "missing-target.csv", subject="relation", residual=True, run_dir="missing-target-output")
    assert not Path("missing-target-output").exists()
    pd.DataFrame({"sample_id": ["001", "002", "003", "004"], "x": [1., np.nan, 1., 1.],
                  "y": [1., 2., np.nan, 1e308], "extra": [0, 1, 2, 3]}).to_csv("mixed-residual-input.csv", index=False)
    output = predict_csv(package, "mixed-residual-input.csv", subject="relation", residual=True, run_dir="mixed-residual-output")
    rows = pd.read_csv(output / "predictions.csv", dtype={"sample_id": str})
    assert rows.sample_id.tolist() == ["001", "002", "003", "004"]
    assert rows.valid.tolist() == [True, False, False, False]
    assert rows.residual.iloc[0] == 0 and rows.residual.iloc[1:].isna().all()
    assert rows.invalid_reason.iloc[1:].tolist() == ["input_coordinate_unrepresentable",
        "observed_target_coordinate_unavailable", "frozen_residual_undefined_or_unrepresentable"]
    assert rows.residual_view_valid.iloc[1:3].isna().all() and not rows.residual_view_valid.iloc[3]
    assert list(read_observations(output / "inputs.csv").columns) == ["sample_id", "x", "y"]


@pytest.mark.parametrize("load_predictors", [False, True])
@pytest.mark.parametrize("mutation", ["equation", "admissibility", "operation"])
def test_rehashed_predictor_cannot_change_the_equation_shown_in_a_result(tmp_path, load_predictors, mutation):
    from ml_platform_symbolic.execution_views import bind_view

    cfg, _ = problem(tmp_path / "input")
    study = create_study({"problem": cfg, "sources": [
        {"manual": {"id": "line", "expression": "2*x+5"}}]}, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison")
    package = export_result(comparison, subjects={"line": "line@manual"}, run_dir=tmp_path / "handoff")
    manifest = read_json(package / "result_manifest.json")
    name = manifest["subjects"]["line"]["file"]
    payload = read_json(package / name)
    if mutation == "equation":
        payload["record"]["equation"]["ast"] = {"const": 9999.}
        payload["record"] = bind_view(payload["record"], payload["record"]["execution_view"])
    elif mutation == "admissibility":
        payload["metadata"]["constraint_application"] = {"additional": {"response_bounds": [0., None]}}
    else:
        view = read_report_document(package)
        manifest["subjects"]["line"]["operations"][0]["required_columns"] = []
        view["reuse"]["subjects"] = deepcopy(manifest["subjects"])
        write_json(package / "result_manifest.json", manifest)
        _replace_result_report(package, view)
    if mutation != "operation":
        write_json(package / name, payload)
    _rehash_result(package)
    messages = {"operation": "operation instructions", "equation": "differs from the displayed frozen subject",
                "admissibility": "metadata differs from its frozen source"}
    with pytest.raises(ValueError, match=messages[mutation]):
        load_result(package, load_predictors=load_predictors)


def test_report_record_indices_cannot_attach_another_state_to_the_displayed_answer(tmp_path):
    cfg, _ = problem(tmp_path / "input")
    study = create_study({"problem": cfg, "sources": [
        {"manual": {"id": "line", "expression": "2*x+5"}},
        {"manual": {"id": "other", "expression": "3*x+7"}},
    ]}, run_dir=tmp_path / "study")
    compared = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=["line@manual", "other@manual"])
    package = export_result(compared, subjects={"line": "line@manual", "other": "other@manual"},
                            run_dir=tmp_path / "handoff")
    for load_predictors in (False, True):
        original = load_result(package, load_predictors=load_predictors)
        assert set(original["manifest"]["subjects"]) == {"line", "other"}
    report = read_report_document(package)
    a, b = report["subjects"]
    a["record_index"], b["record_index"] = b["record_index"], a["record_index"]
    _replace_result_report(package, report)
    for load_predictors in (False, True):
        # Both readers must reject the attachment, regardless of whether the
        # equation reference or the subject binding detects it first.
        with pytest.raises(ValueError, match="frozen record state differs|frozen equation record reference"):
            load_result(package, load_predictors=load_predictors)


def test_prediction_validates_its_selected_closure_without_claiming_the_whole_package(tmp_path, monkeypatch):
    from ml_platform_symbolic import predict_csv
    from ml_platform_symbolic import report_storage
    from ml_platform_symbolic.report_storage import read_report_document

    monkeypatch.setattr(report_storage, "INLINE_BYTES", 256)
    monkeypatch.setattr(report_storage, "REPORT_BLOCK_BYTES", 1024)

    cfg, frame = problem(tmp_path / "input")
    study = create_study({"problem": cfg, "sources": [
        {"manual": {"id": "one", "expression": "2*x+5"}},
        {"manual": {"id": "two", "expression": "2*x+6"}},
    ]}, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=["one@manual", "two@manual"])
    with monkeypatch.context() as insufficient_index:
        insufficient_index.setattr(report_storage, "REPORT_INDEX_BYTES", 100)
        with pytest.raises(ValueError, match="(report.json.*100 bytes|index.*byte limit)"):
            export_result(comparison, run_dir=tmp_path / "incomplete", figures=False)
    assert not (tmp_path / "incomplete").exists() and not list(tmp_path.glob(".incomplete-*"))
    package = export_result(comparison, run_dir=tmp_path / "package", figures=False,
                            subjects={"one": "one@manual", "two": "two@manual"})
    opened_packs = []
    verified_pack = report_storage.ReportDocument._verified_pack
    def count_pack(report, checksum):
        opened_packs.append(checksum)
        return verified_pack(report, checksum)
    with monkeypatch.context() as measured:
        measured.setattr(report_storage.ReportDocument, "_verified_pack", count_pack)
        packed = read_report_document(package)
    assert len(opened_packs) == len(set(opened_packs)) > 1
    report = report_storage.ReportDocument(*report_storage._report_inventory(package))
    path, parts = next((path, parts) for path, parts in report.owners.items() if path[0] == "sections" and len(parts) > 1)
    value = packed
    for step in path:
        value = value[step]
    assert read_report_document(package, path=path) == value
    part = parts[0]
    sha256 = part["pack"]
    block = package / report_storage.EVIDENCE_DIRECTORY / (sha256 + ".bin")
    raw = block.read_bytes()
    with block.open("r+b") as stream:
        stream.seek(part["offset"])
        stream.write(bytes([raw[part["offset"]] ^ 1]))
    assert read_report_document(package, path=["subjects", 0, "id"]) == "one@manual"
    with pytest.raises(ValueError, match="artifact changed"):
        load_result(package, load_predictors=False)
    block.write_bytes(raw)
    manifest = read_json(package / "result_manifest.json")
    unrelated = manifest["subjects"]["two"]["file"]
    chosen = manifest["subjects"]["one"]["file"]
    (package / unrelated).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact changed"):
        load_result(package, load_predictors=False)
    for name in ("metadata/report.json", "metadata/output_index.json", unrelated, block.relative_to(package).as_posix()):
        (package / name).rename(tmp_path / Path(name).name)
    with pytest.raises(ValueError, match="missing.*metadata/output_index.json"):
        load_result(package, load_predictors=False)
    data = tmp_path / "new.csv"
    frame.to_csv(data, index=False)
    walk = Path.rglob

    def no_package_scan(path, *args, **kwargs):
        if path == package:
            pytest.fail("A named prediction must use its verified members without enumerating output files")
        return walk(path, *args, **kwargs)

    with monkeypatch.context() as selected_only:
        selected_only.setattr(Path, "rglob", no_package_scan)
        result = predict_csv(package, data, subject="one", units={"x": "1"}, run_dir=tmp_path / "new-result")
    values = pd.read_csv(result / "predictions.csv")
    np.testing.assert_allclose(values.prediction, frame.y)
    assert values.valid.all()
    scope = read_json(result / "prediction_info.json")["input_artifact"]["integrity_scope"]
    assert scope["kind"] == "selected_execution_closure"
    assert set(scope["files"]) == {"result_manifest.json", chosen}
    payload = read_json(package / chosen)
    payload["metadata"]["source_id"] = "unrelated@manual"
    write_json(package / chosen, payload)
    with pytest.raises(ValueError, match="artifact changed"):
        predict_csv(package, data, subject="one", run_dir=tmp_path / "corrupt-member")
    manifest["execution_files"][chosen] = digest(package / chosen)
    write_json(package / "result_manifest.json", manifest)
    with pytest.raises(ValueError, match="metadata differs from its frozen source"):
        predict_csv(package, data, subject="one", run_dir=tmp_path / "rebased-member")


def test_response_pairs_cannot_name_final_or_silently_infer_numeric_ids(tmp_path):
    cfg, _ = problem(tmp_path / "input")
    for pair in [["010", "011"], [6, 7]]:
        with pytest.raises(ValueError, match="Selection IDs"):
            create_study(
                {
                    "problem": cfg,
                    "sources": [{"manual": {"id": "m", "expression": "2*x+5"}}],
                    "response_validation": {
                        "pairs": [pair],
                        "tolerance": {"value": 0.1, "unit": "1"},
                        "scope": "Not a valid Selection pair",
                    },
                },
                run_dir=tmp_path / f"bad-{pair[0]}",
            )


def test_detached_result_moves_with_same_prediction_interval_and_no_source(tmp_path, monkeypatch):
    original = tmp_path / "original"
    cfg, frame = problem(original)
    study = create_study(
        {
            "problem": cfg,
            "sources": [{"manual": {"id": "m", "expression": "2*x+5"}}],
            "engineering_tolerance": {"metric": "rmse", "value": 0.001, "unit": canonical_unit(cfg["data"]["units"][cfg["data"]["target_column"]])},
            "final_history": "known_exposed",
        },
        run_dir=original / "study",
    )
    comparison = compare_equations(study, run_dir=original / "comparison")
    policy = dict(
        alpha=0.1,
        exchangeability="independent_rows",
        group_column=None,
        observation_model="Technical independent-row fixture, not a scientific coverage study",
        max_width=0.5,
        unit="1",
    )
    choice = choose_hypothesis(
        comparison,
        run_dir=original / "choice",
        candidate_id="m@manual",
        reason="Frozen point/interval fixture",
        calibration_plan=policy,
    )
    x = np.linspace(0, 10, 30)
    pd.DataFrame({"sample_id": [f"cal-{i}" for i in range(30)], "x": x, "y": 2 * x + 5 + 0.01}).to_csv(
        original / "calibration.csv", index=False
    )
    interval = calibrate_prediction(
        study,
        choice,
        original / "calibration.csv",
        run_dir=original / "interval",
        alpha=0.1,
        exchangeability=policy["exchangeability"],
        observation_model=policy["observation_model"],
    )
    from ml_platform_symbolic import prediction_intervals

    failed_interval = tmp_path / "unpublished-interval"
    with monkeypatch.context() as patch:
        patch.setattr(prediction_intervals, "MAX_INTERVAL_METADATA_BYTES", 100)
        with pytest.raises(ValueError, match="interval.json.*100 bytes"):
            calibrate_prediction(study, choice, original / "calibration.csv", run_dir=failed_interval,
                alpha=policy["alpha"], exchangeability=policy["exchangeability"],
                observation_model=policy["observation_model"])
        with pytest.raises(ValueError, match="reader limit is 100 bytes"):
            prediction_intervals.load_prediction_interval(interval)
    assert not failed_interval.exists() and not list(tmp_path.glob(".unpublished-interval-*"))
    use = assess_prediction_use(choice, interval, run_dir=original / "use")
    finalize_hypothesis(study, use, run_dir=original / "final")
    with pytest.raises(ValueError, match="Choose one displayed subject"):
        export_result(comparison, run_dir=tmp_path / "wrong-handoff", decision_dir=use,
                      subjects={"chosen": "not-a-frozen-subject"}, prediction_interval=interval)
    package = export_result(
        comparison,
        run_dir=tmp_path / "handoff",
        decision_dir=use,
        audit_dir=original / "final",
        subjects={"chosen": "m@manual"},
        prediction_interval=interval,
    )
    interval_only = export_result(
        comparison, run_dir=tmp_path / "interval-handoff", decision_dir=use,
        audit_dir=original / "final", prediction_interval=interval, figures=False,
    )
    from ml_platform_symbolic import audit_prediction_interval

    identity = {"namespace": "independent-coverage-instrument"}
    audited = frame.assign(sample_id=[f"prior-coverage-{i}" for i in range(len(frame))])
    audit_input = original / "coverage-input.csv"
    audited.to_csv(audit_input, index=False)
    coverage = audit_prediction_interval(
        interval, audit_input, run_dir=original / "coverage", observation_identity=identity,
    )
    audited_handoff = export_result(
        comparison, run_dir=tmp_path / "audited-interval", decision_dir=use, prediction_interval=interval,
        coverage=coverage, figures=False,
    )
    packaged = load_result(audited_handoff)
    artifacts = packaged["view"]["reuse"]["interval_artifact"]
    coverage_file = artifacts["coverage_observations_file"]
    assert coverage_file in packaged["manifest"]["execution_files"]
    assert coverage_file in (audited_handoff / "README.txt").read_text(encoding="utf-8")
    standalone = tmp_path / "individual-interval-files"
    standalone.mkdir()
    for name in (artifacts["file"], artifacts["prediction_file"], coverage_file):
        path = audited_handoff / name
        shutil.copy2(path, standalone / path.name)
    assert (standalone / "interval.json").read_bytes() == (interval / "interval.json").read_bytes()
    assert (standalone / "prediction.json").read_bytes() == (interval / "prediction.json").read_bytes()
    copied = export_result(
        comparison, run_dir=tmp_path / "copied-audited-interval", decision_dir=use, prediction_interval=standalone,
        figures=False,
    )
    assert (copied / coverage_file).read_bytes() == (audited_handoff / coverage_file).read_bytes()
    other_input = original / "other-coverage-input.csv"
    audited.assign(sample_id="second-" + audited["sample_id"]).to_csv(other_input, index=False)
    other_coverage = audit_prediction_interval(
        standalone, other_input, run_dir=original / "other-coverage", observation_identity=identity,
    )
    combined = export_result(
        comparison, run_dir=tmp_path / "merged-audited-interval", decision_dir=use, prediction_interval=standalone,
        coverage=other_coverage, figures=False,
    )
    prior, added = read_json(combined / coverage_file)["observations"]
    assert prior["observation_cohort"] == read_json(coverage)["observation_cohort"]
    assert added["observation_cohort"] == read_json(other_coverage)["observation_cohort"]

    assert original.resolve().is_relative_to(tmp_path.resolve()) and (
        tmp_path / "hidden-original"
    ).resolve().is_relative_to(tmp_path.resolve())
    original.rename(tmp_path / "hidden-original")  # Only this newly created fixture tree.
    moved = tmp_path / "moved"
    assert package.resolve().is_relative_to(tmp_path.resolve()) and moved.resolve().is_relative_to(tmp_path.resolve())
    shutil.move(str(package), moved)
    result = load_result(moved)
    np.testing.assert_allclose(result["predictions"]["chosen"].predict(frame), frame.y)
    np.testing.assert_array_equal(result["interval"].predict(frame)[0], result["predictions"]["chosen"].predict(frame))
    shutil.move(str(interval_only), tmp_path / "received-result")
    interval_only = tmp_path / "received-result"
    received_interval = load_result(interval_only)
    assert received_interval["predictions"] == {} and received_interval["interval"] is not None
    audit_table = tmp_path / "receiving-observations.csv"
    frame.assign(sample_id=[f"receipt-audit-{i}" for i in range(len(frame))]).to_csv(audit_table, index=False)
    audit_result = audit_prediction_interval(interval_only / "interval", audit_table, run_dir=tmp_path / "coverage")
    audit = read_json(audit_result)
    assert audit["audit_independence"]["status"] == "supported_by_declaration"
    assert audit["unit_coverage"] == 1 and audit["coverage_scope"] == "marginal new observation"
    receiving = tmp_path / "detached-audit-inputs"
    receiving.mkdir()
    aliased = receiving / "same-observations.csv"
    audited.iloc[::-1].to_csv(aliased, index=False)
    replay = audit_prediction_interval(standalone, aliased, run_dir=receiving / "replay", observation_identity=identity)
    replayed = read_json(replay)
    assert not replayed["exposure"]["prior_use"]
    assert replayed["audit_independence"]["status"] == "unestablished"
    assert replayed["coverage_scope"] == "descriptive audit; independent evaluation unestablished"
    [prior] = replayed["audit_independence"]["conflicting_prior_use"]
    assert prior["source"] == "packaged interval coverage observations" and prior["overlapping_rows"] == len(audited)
    fresh = receiving / "new-observations.csv"
    audited.assign(sample_id="fresh-" + audited["sample_id"]).to_csv(fresh, index=False)
    followup = audit_prediction_interval(standalone, fresh, run_dir=receiving / "followup", observation_identity=identity)
    assert read_json(followup)["audit_independence"]["status"] == "supported_by_declaration"
    reuse = received_interval["view"]["reuse"]
    assert reuse["interval_artifact"]["runtime"]["extensions"] == []
    assert reuse["interval_artifact"]["conditions"]["exchangeability"] == policy["exchangeability"]
    assert "元観測" in reuse["operations"]["repeat_inference"]
    interval_operation = reuse["interval_artifact"]["operation"]
    assert interval_operation["id"] == "observation_interval" and interval_operation["csv_header"] == "x"
    assert not interval_operation["identifier"]["required"]
    assert interval_operation["calibration"]["calibration_sha256"] == reuse["interval_artifact"]["conditions"]["calibration_sha256"]
    assert "pairとの併用は拒否" in interval_operation["invalid_meaning"]

    def embedded_report(path):
        from ml_platform_symbolic.report_data import resolve_report_view

        elements = {}
        for attributes, body in re.findall(r"<script([^>]*)>(.*?)</script>", path.read_text(encoding="utf-8"), re.S):
            identifier = re.search(r'\bid="([^"]+)"', attributes)
            if identifier and 'type="application/json"' in attributes:
                elements[identifier.group(1)] = json.loads(body)
        assert "report-data" in elements
        report = elements["report-data"]

        def expand(value):
            if isinstance(value, dict):
                if set(value) == {"embedded_element"}:
                    return expand(elements[value["embedded_element"]])
                result = {}
                for key, item in value.items():
                    if key in {"symbolic_asset_ids", "approximate_asset_ids"}:
                        result[key.removesuffix("_asset_ids") + "_svg"] = [elements[report["math_assets"][identity]] for identity in item]
                    else:
                        result[key] = expand(item)
                return result
            return [expand(item) for item in value] if isinstance(value, list) else value

        return resolve_report_view(expand(report))

    assert embedded_report(interval_only / "report.html")["presentation"]["reuse_interval_available"] is True
    for name in ("file", "prediction_file"):
        assert (interval_only / reuse["interval_artifact"][name]).is_file()
    standalone = render_report(interval_only, output=tmp_path / "interval-reading/report.html")
    standalone_data = embedded_report(standalone)
    assert standalone_data["presentation"]["reuse_interval_available"] is False
    assert standalone_data["plots"] == received_interval["view"]["plots"]
    assert standalone_data["decision"] == received_interval["view"]["decision"]
    assert not (standalone.parent / "interval").exists()
    before_interval = deepcopy(received_interval["view"])
    reexported = export_result(interval_only, run_dir=tmp_path / "reexported-interval", figures=False)
    reloaded_interval = load_result(reexported, load_predictors=False)
    assert reloaded_interval["view"]["plots"] == before_interval["plots"]
    assert reloaded_interval["view"]["decision"] == before_interval["decision"]
    assert reloaded_interval["view"]["interval"] == before_interval["interval"]
    assert not reloaded_interval["manifest"]["subjects"]
    for file in ("interval.json", "prediction.json", "coverage_observations.json"):
        assert digest(reexported / "interval" / file) == digest(interval_only / "interval" / file)
    assert load_result(interval_only, load_predictors=False)["view"] == before_interval
    frame.to_csv(tmp_path / "new-input.csv", index=False)
    monkeypatch.chdir(tmp_path)
    exec(interval_operation["next_action"], {})
    interval_rows = pd.read_csv("interval-predictions/predictions.csv", dtype={"sample_id": str})
    np.testing.assert_allclose(interval_rows.prediction, frame.y)
    np.testing.assert_allclose(interval_rows.upper - interval_rows.lower, .02)
    assert interval_rows.sample_id.tolist() == frame.sample_id.tolist()
    interval_info = read_json("interval-predictions/prediction_info.json")
    assert interval_info["operation"] == "observation_interval"
    assert interval_info["interval"]["calibration_sha256"] == reuse["interval_artifact"]["conditions"]["calibration_sha256"]
    assert interval_info["predictions_sha256"] == digest("interval-predictions/predictions.csv")
    assert interval_info["source_runtime"]["producer_runtime"] == reuse["runtime"]["producer_runtime"]
    assert set(interval_info["input_artifact"]["integrity_scope"]["files"]) == {
        "result_manifest.json", "interval/interval.json", "interval/prediction.json", "interval/coverage_observations.json",
    }
    assert interval_info["consumed_inputs"]["columns"] == ["sample_id", "x"]
    assert interval_info["consumed_inputs"]["sha256"] == digest("interval-predictions/inputs.csv")
    assert read_observations("interval-predictions/inputs.csv").sample_id.tolist() == frame.sample_id.tolist()
    readme = Path("interval-predictions/README.txt").read_text(encoding="utf-8")
    assert "校正済み" in readme and interval_info["interval"]["calibration_sha256"] in readme
    assert "新入力の交換可能性や被覆を確認した値ではありません" in readme
    from ml_platform_symbolic import predict_csv

    import sys
    from ml_platform_symbolic.__main__ import main

    report = interval_only / "metadata/report.json"
    index = interval_only / "metadata/output_index.json"
    temporary_report = report.rename(tmp_path / "saved-interval-report.json")
    temporary_index = index.rename(tmp_path / "saved-interval-index.json")
    try:
        monkeypatch.setattr(sys, "argv", ["symbolic", "predict", str(interval_only), "--interval",
            "--data", "new-input.csv", "--run-dir", "interval-cli"])
        main()
        pd.testing.assert_frame_equal(pd.read_csv("interval-cli/predictions.csv", dtype={"sample_id": str}), interval_rows)
    finally:
        temporary_report.rename(report)
        temporary_index.rename(index)

    invalid_frame = frame.iloc[:2].drop(columns="sample_id").copy()
    invalid_frame.loc[invalid_frame.index[1], "x"] = np.nan
    invalid_frame.to_csv("invalid-input.csv", index=False)
    invalid_output = predict_csv(interval_only, "invalid-input.csv", interval=True, run_dir="invalid-interval")
    invalid_rows = pd.read_csv(invalid_output / "predictions.csv")
    assert invalid_rows.valid.tolist() == [True, False] and pd.isna(invalid_rows.interval_valid.iloc[1])
    assert invalid_rows.invalid_reason.iloc[1] == "input_coordinate_unrepresentable"
    invalid_info = read_json(invalid_output / "prediction_info.json")
    consumed = read_observations(invalid_output / "inputs.csv", identifiers=())
    assert consumed.x.iloc[1] == "" and "sample_id" not in consumed
    assert invalid_rows.invalid_reason.iloc[1] in (invalid_output / "README.txt").read_text(encoding="utf-8")
    repeated = predict_csv(interval_only, invalid_output / "inputs.csv", interval=True, run_dir="invalid-interval-repeat",
                           units=invalid_info["consumed_inputs"]["input_units"])
    pd.testing.assert_frame_equal(pd.read_csv(repeated / "predictions.csv"), invalid_rows)
    with pytest.raises(ValueError, match="marginal intervals"):
        predict_csv(interval_only, "new-input.csv", interval=True, pairs=[["000", "001"]], run_dir="wrong-difference")
    assert not Path("wrong-difference").exists()
    damaged = tmp_path / "wrong-runtime-description"
    shutil.copytree(interval_only, damaged)
    changed = read_report_document(damaged)
    changed["reuse"]["interval_artifact"]["runtime"]["unit_resolver"] = "changed"
    _replace_result_report(damaged, changed)
    with pytest.raises(ValueError, match="Interval reuse requirements"):
        load_result(damaged, load_predictors=False)

    def missing_runtime(_path):
        raise ValueError("controlled unavailable predictor runtime")

    monkeypatch.setattr("ml_platform_symbolic.hypotheses.load_prediction", missing_runtime)
    render_report(moved, output=tmp_path / "detached.html")
    assert result["view"]["decision"]["selected_id"] == "m@manual"
    assert result["view"]["detached_result"]
    (moved / "metadata/report.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact changed"):
        load_result(moved)


def test_native_only_payload_survives_detached_readout_without_becoming_predictor(tmp_path):
    from ml_platform_symbolic.data import value_digest
    from ml_platform_symbolic.engines.runner import _finalize_discovery, discovery_job
    from ml_platform_symbolic.profile_evidence import native_output_evidence

    cfg, _ = problem(tmp_path / "input")
    cfg["data"]["units"] = {"x": "Pa", "y": "mol/kg"}
    refs = prepare(resolve_public_config(cfg), tmp_path / "prepared")
    job = discovery_job(refs, read_json(refs["run"]), "linear", 0)
    job["engine"] = "unavailable_native_fixture"
    job_path = write_json(tmp_path / "job.json", job)
    rejected = {"index": 0, "stage": "common_coefficient_unit_validation",
        "reason": "Exported equation has inconsistent structural coefficient dimensions",
        "native_model": {"indices": [0], "descriptors": ["(ln(x0))"], "coefficients": [0.14616388693490004],
                         "intercept": -0.025541512155242252},
        "inputs": [{key: variable.get(key) for key in ("id", "column", "unit", "coordinate_role")} for variable in job["variables"]],
        "target": job["target"], "coordinates": "native working inputs and target", "dimensional": False,
        "scope": "Rejected native export evidence only; cannot be used as a Prediction"}
    output_id = "0"
    input_context = {"inputs": rejected["inputs"], "target": rejected["target"],
                     "coordinates": rejected["coordinates"]}
    original = {"native_output_id": output_id, "candidate_id": output_id,
                "native": deepcopy(rejected["native_model"]),
                "native_snapshot_sha256": value_digest(rejected["native_model"]),
                "native_context_sha256": value_digest(input_context),
                "admission": {"status": "rejected", "stage": rejected["stage"], "reason": rejected["reason"], "details": {}}}
    original["numerical_availability"] = {"status": "unavailable", "stage": rejected["stage"], "reason": rejected["reason"]}
    rejection_ref = {"native_output_id": output_id, "index": 0,
                     "stage": rejected["stage"], "reason": rejected["reason"]}
    summary = Path(_finalize_discovery(
        {
            "engine": "unavailable_native_fixture",
            "seed": 0,
            "status": "failed",
            "native_execution_status": "completed",
            "portable_status": "unavailable",
            "reason": "Native execution completed but no faithfully portable candidates survived export",
            "native_formula": "intercept + c0*ln(x0)",
            "native_candidates": 1, "exported_candidates": 0, "selection_candidates": 0,
            "rejected_exports": [rejection_ref], "native_outputs": [original],
            "native_output_context": input_context, "native_probe_tables": {},
        }, job_path, job,
    )["summary"])
    study = create_study(
        {"prepared_run": refs["run"], "sources": [{"discovery": str(summary)}]}, run_dir=tmp_path / "study"
    )
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    from ml_platform_symbolic.hypothesis_storage import discovery_subject_id

    cid = discovery_subject_id(read_json(summary), digest(summary), "native_output", local_id=output_id)
    package = export_result(comparison, run_dir=tmp_path / "handoff", show_ids=[cid], subjects={"native_record": cid})
    result = load_result(package)
    assert result["predictions"] == {} and result["interval"] is None
    entry = result["view"]["reuse"]["subjects"]["native_record"]
    assert entry["kind"] == "record" and [operation["id"] for operation in entry["operations"]] == ["saved_record"]
    assert not entry["capabilities"]["formula_analysis"] and not entry["capabilities"]["numerical_binding"]
    assert not result["view"]["reuse"]["quantity_actions"]
    card = result["view"]["subjects"][0]
    evidence = native_output_evidence(result["records"]["native_record"])
    assert evidence["output"] == original and evidence["input_context"] == input_context
    assert card["native_result"]["native_output_id"] == output_id
    assert card["native_result"]["native_snapshot_sha256"] == original["native_snapshot_sha256"]
    assert card["native_result"]["prediction_status"] == "unavailable"
    assert card["state_role"] and card["prediction_available"] is False
    assert card["native_admission"]["status"] == "rejected"
    assert card["numerical_availability"] == original["numerical_availability"]
    assert card["formula_display"] is None
    [native_model] = result["view"]["plots"]["models"]
    assert native_model["formula"] is None and native_model["display_formula"] is None
    assert not {"formula_input_summary", "formula_input_coordinates", "formula_inputs"}.intersection(native_model)
    assert card["source"]["profile_evidence"]["rejected_output_ids"] == [output_id]
    assert card["source"]["profile_evidence"]["rejected_count"] == 1
    assert card["source"]["rejected_exports"] == [rejection_ref]
    tables = {table["id"]: table for section in result["view"]["sections"] for table in section["tables"]}
    [main] = tables["method_usefulness"]["rows"]
    assert main["subject_id"] is None and main["saved_candidate_id"] == cid  # An execution record is not a representative equation.
    section = next(section for section in result["view"]["sections"] if section["id"] == "observation_summary")
    [item] = section["answer_items"]
    assert item["comparison_subject_ids"] == item["target_subject_ids"] == [cid]
    assert result["view"]["display_ids"] == [cid] and result["view"]["comparison_subject_ids"] == []
    assert "native_export_summary" in tables["method_usefulness"]["primary_columns"]
    assert "native生成1件 / 可搬式0件 / 変換拒否1件" in main["native_export_summary"]
    assert "共通の係数単位検証: 係数の次元条件が矛盾" in main["native_export_summary"]
    [detail] = tables["native_export_rejections"]["rows"]
    assert detail["native_model"] == rejected["native_model"] and detail["inputs"] == rejected["inputs"]
    assert detail["stage"] == rejected["stage"] and detail["reason"] == rejected["reason"]
    assert detail["native_descriptors"] == ["(ln(x0))"] and detail["native_inputs_display"] == "x0 → x [Pa]"
    [problem_input] = tables["subject_inputs"]["rows"]
    assert problem_input["subject_id"] == cid and problem_input["input_role"] == "保存した元problem入力（実行物なし）"
    assert problem_input["public_unit"] == "Pa" and problem_input["column"] == "x"
    assert "元problemの公開入力定義" in problem_input["input_definition_scope"] and "working入力とは別" in problem_input["input_definition_scope"]
    assert tables["subject_inputs"]["title"] == "保存対象の元problem入力・操作別入力列・単位・宣言域"
    assert detail["answer_table_id"] == "method_usefulness" and detail["answer_row_index"] == 0
    assert any(ref["table_id"] == "native_export_rejections" and ref["row_indices"] == [0]
               for section in result["view"]["sections"] for item in section["answer_items"] for ref in item["detail_refs"])
    assert main["native_export_summary"] in (package / "README.txt").read_text(encoding="utf-8")
    equations = read_json(package / "metadata/equations.json")
    assert len(equations) == 1 and equations[0]["equation"] is None and equations[0]["text"] is None
    assert equations[0]["display_status"] == "nonportable native execution record; no executable equation"
    assert equations[0]["native_result"]["native_output_id"] == output_id
    assert equations[0]["native_result"]["admission"] == original["admission"]
    from ml_platform_symbolic.data import value_digest
    from ml_platform_symbolic.hypothesis_storage import unpack_hypotheses
    from ml_platform_symbolic.profile_evidence import native_output_evidence

    reference = equations[0]["native_result"]["original_evidence_ref"]
    assert digest(package / reference["artifact"]) == reference["sha256"]
    owner = read_report_document(package / reference["artifact"], path=("hypotheses",))
    index = reference["record_index"]
    assert owner["records"][index]["sha256"] == reference["record_sha256"]
    evidence = native_output_evidence(unpack_hypotheses(owner)[index])
    assert value_digest(evidence) == reference["value_sha256"]
    assert evidence["output"] == original and evidence["input_context"] == input_context
    text = (package / "equations.txt").read_text(encoding="utf-8")
    assert "use the saved working equation" not in text and "No public or working equation" in text
    assert rejected["stage"] in text and repr(rejected["native_model"]["coefficients"][0]) in text
    rejection_text = (package / "metadata/native_export_rejections.txt").read_text(encoding="utf-8")
    assert output_id in rejection_text and repr(rejected["native_model"]["coefficients"][0]) in rejection_text
    from ml_platform_symbolic.reporting import export_outputs
    ordinary = export_outputs(comparison, output_dir=tmp_path / "ordinary", figures=False, show_ids=[cid])
    assert read_report_document(ordinary, path=("subjects", 0, "state_role")) == card["state_role"]
    assert main["native_export_summary"] in (ordinary / "README.txt").read_text(encoding="utf-8")
    guide = (ordinary / "README.txt").read_text(encoding="utf-8")
    assert "元problemの公開入力・操作別の入力roleと単位" in guide and "native_resultの列は実行用入力ではありません" in guide
    assert "操作に必要な公開入力と単位:" not in guide
    assert "native実行記録は読取のみ" in guide and "予測や再計算の実行物にはなりません" in guide
    assert (ordinary / "tables/native_export_rejections.csv").is_file()
    assert "(ln(x0))" in (ordinary / "metadata/native_export_rejections.txt").read_text(encoding="utf-8")
    assert rejected["reason"] in (ordinary / "report.html").read_text(encoding="utf-8")
    assert all(row["rmse"] is None for section in result["view"]["sections"]
               for table in section["tables"] for row in table["rows"]
               if row.get("subject_id") == cid and "rmse" in row)



@pytest.mark.parametrize("refusal", ["eligibility", "parity"])
def test_native_interpretation_quantity_action_replays_same_saved_math_after_detachment(tmp_path, monkeypatch, refusal):
    from ml_platform_symbolic import evaluate_equations
    from ml_platform_symbolic.data import value_digest
    from ml_platform_symbolic.engines.base import ExportError, checked_candidate, native_input_context, native_output
    from ml_platform_symbolic.engines.runner import _finalize_discovery, discovery_job, discovery_request
    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.formula import read_formula_analysis

    sender = tmp_path / "sender"
    sender.mkdir()
    cfg, _ = problem(sender / "input")
    refs = prepare(resolve_public_config(cfg), sender / "prepared")
    job = discovery_job(refs, read_json(refs["run"]), "linear", 0)
    request = discovery_request(job)
    job["engine"] = "native_math_fixture"
    job_path = write_json(sender / "job.json", job)
    parameters = {"a": {"value": 2., "trainable": True, "unit": "1", "bounds": [1., 3.]}}
    checked = parse_expression("exp(a/x0)" if refusal == "eligibility" else "a*x0", request.variables,
                               parameters=parameters, trainable=False)
    formal = checked if refusal == "eligibility" else parse_expression("a*x0+1", request.variables,
                                                                          parameters=parameters, trainable=False)
    native_predict = (lambda rows: np.exp(2 / rows[:, 0])) if refusal == "eligibility" else (lambda rows: 2 * rows[:, 0] + 1)
    with pytest.raises(ExportError) as caught:
        checked_candidate(0, checked, request, native_predict)
    assert caught.value.stage == ("ieee_composition_eligibility" if refusal == "eligibility" else "native_portable_parity")
    output = native_output(0, request, {"expression": "exp(a/x0)" if refusal == "eligibility" else "a*x0+1",
        "coefficients": [2.]}, error=caught.value, formal_equation=formal,
        semantics={"basis": "ordinary real exponential and division" if refusal == "eligibility" else "ordinary real addition and multiplication"})
    context = native_input_context(request, request.variables, request.target)
    output["native_context_sha256"] = value_digest(context)
    summary = Path(_finalize_discovery({
        "engine": job["engine"], "seed": 0, "status": "failed", "native_execution_status": "completed",
        "portable_status": "unavailable", "reason": "Native execution completed without an admitted portable candidate",
        "native_candidates": 1, "exported_candidates": 0, "selection_candidates": 0,
        "rejected_exports": [{"native_output_id": output["native_output_id"], "index": 0,
                              "stage": caught.value.stage, "reason": str(caught.value)}],
        "native_outputs": [output], "native_output_context": context,
        "native_probe_tables": request._probe_tables,
    }, job_path, job)["summary"])
    study_input = {"prepared_run": refs["run"], "sources": [{"discovery": str(summary)}]}
    additional = {"probes": [{"x": 1.}], "response_bounds": [3., 3.]}
    if refusal == "parity":
        study_input["additional_constraints"] = additional
    study = create_study(study_input, run_dir=sender / "study")
    from ml_platform_symbolic.hypothesis_storage import discovery_subject_id

    subject = discovery_subject_id(read_json(summary), digest(summary), "native_output", local_id=output["native_output_id"])
    quantities = {"coefficient": {"unit": "1", "definition": {"expression": "a"}}}
    analysis = evaluate_equations(study, {"kind": "interpretation", "ids": [subject], "math": {
        "quantities": quantities, "compare": [{"subject": subject, "coefficients": "fixed"}]}},
                                  run_dir=sender / "analysis")
    saved_math = read_json(analysis / "result.json")["results"][0]
    original = saved_math["math"]
    original_declaration, _ = read_formula_analysis(analysis / saved_math["math_artifacts"])
    [comparison] = original["equivalence"]
    assert comparison["coefficient_scope"] == "fixed" and comparison["outcome"] == "ok"
    assert comparison["left_binding"] == comparison["right_binding"]
    assert original["prediction_unavailable_reason"] and "prediction" not in original
    [original_quantity] = original["quantities"]
    assert original_quantity["valid"] and original_quantity["value"] == 2.
    if refusal == "parity":
        assert {"condition": additional, "stage": "study_postcheck"} in original_quantity["coefficient_family"]["coefficient_admissibility"]["evaluation_conditions"]
    receivers = []
    for include in (True, False):
        receiver = tmp_path / ("included" if include else "not-included")
        receiver.mkdir()
        package = export_result(analysis, subjects={"native": subject} if include else {}, figures=False,
                                run_dir=receiver / "received-result")
        received = load_result(package)
        actions = [action for action in received["view"]["reuse"]["quantity_actions"]
                   if action["quantity_id"] == "coefficient" and action["target_subject_id"] == subject]
        assert actions and {action["status"] for action in actions} == {"included" if include else "not_included"}
        action = actions[0]
        assert action["source_subject_id"] == subject
        code = action["next_action"] if include else action["include_action"]
        assert code and "analyze_formula" in code and "bind_formula" not in code
        assert received["predictions"] == {} and received["interval"] is None
        if include:
            entry = received["manifest"]["subjects"]["native"]
            assert entry["kind"] == "record" and entry["capabilities"]["formula_analysis"]
            assert not entry["capabilities"]["prediction"] and not entry["capabilities"]["numerical_binding"]
            assert received["records"]["native"]["kind"] == "native_result"
            if refusal == "parity":
                assert received["records"]["native"]["native_check"]["passed"] is False
        receivers.append((receiver, code))
    sender.rename(tmp_path / "hidden-sender")
    for receiver, code in receivers:
        with monkeypatch.context() as cwd:
            cwd.chdir(receiver)
            exec(code, {})
        declaration, answer = read_formula_analysis(receiver / "new-quantity-values")
        used = declaration["source"].pop("result_member")
        assert used["sha256"] == digest(Path(used["package"]) / used["file"])
        assert declaration == original_declaration  # Same family, Study conditions, original native evidence and subject.
        [quantity] = answer["quantities"]
        assert quantity["quantity_id"] == "coefficient" and quantity["valid"]
        assert quantity["value"] == 2. and quantity["unit"] == "1"
        assert quantity["definition"] == original_quantity["definition"]
        for key in ("native_admission", "numerical_availability", "native_state", "mathematical_state"):
            assert answer[key] == original[key] and quantity[key] == original_quantity[key]
        assert answer["native_output_id"] == output["native_output_id"]
        assert answer["native_admission"]["status"] == "rejected" and "prediction" not in answer
        assert not (receiver / "new-quantity-values/prediction.json").exists()

def test_zero_weight_extreme_row_does_not_set_metric_scale_or_hide_nonfinite_input():
    from ml_platform_symbolic.metrics import prediction_metrics

    for scale in (1e-200, 1.0, 1e200):
        result = prediction_metrics([scale, 1e308], [0, -1e308], weights=[1, 0])
        assert result["rmse"] == pytest.approx(scale, rel=1e-12, abs=0)
        assert result["mae"] == pytest.approx(scale, rel=1e-12, abs=0)
    invalid = prediction_metrics([1e-200, np.inf], [0, 0], weights=[1, 0])
    assert invalid["rmse"] is None and "nonfinite" in invalid["reason"]


def test_public_pair_comparison_preserves_unrepresentable_squared_contrast(tmp_path):
    cfg, frame = problem(tmp_path / "input")
    frame["y"] = frame.x * 1e-200
    frame.to_csv(cfg["data"]["local_path"], index=False)
    study = create_study(
        {
            "problem": cfg,
            "sources": [
                {"manual": {"id": "zero", "expression": "0"}},
                {"manual": {"id": "tiny", "expression": "1e-200*x"}},
            ],
        },
        run_dir=tmp_path / "study",
    )
    compared = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=["zero@manual", "tiny@manual"])
    pair = read_json(compared / "comparison.json")["pairs"][0]
    assert pair["prediction_rms_difference"] > 0
    assert pair["paired_mse_difference"] is None
    assert pair["paired_mse_difference_reason"]
    assert pair["paired_mse_difference_unit"] == "(1)^2"


def test_implicit_residual_diagnostic_reuses_stable_common_norm(tmp_path):
    from ml_platform_symbolic import ImplicitRelation
    from ml_platform_symbolic.equation_evaluation import load_study
    from ml_platform_symbolic.expressions import parse_expression

    cfg, _ = problem(tmp_path / "input")
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    target = {"column": "y", "unit": "1"}
    equation = parse_expression("1e-200*target", [*variables, {"id": "target", **target}], trainable=False)
    path = ImplicitRelation.bind({"id": "scaled", "kind": "implicit", "residual": equation},
                                 {"variables": variables, "target": target}).save(tmp_path / "relation.json")
    study = create_study({"problem": cfg, "sources": [{"relation": str(path), "candidate_id": "scaled"}]},
                         run_dir=tmp_path / "study")
    _, _, [row], arrays = load_study(study)
    for partition in ("train", "selection"):
        expected = 1e-200 * np.sqrt(np.mean(arrays[f"{partition}_y"] ** 2))
        evidence = row["residual_evidence"][partition]
        assert evidence["residual_rms"] == pytest.approx(expected, rel=1e-12, abs=0)
        assert evidence["residual_rms_reason"] is None and not evidence["prediction_available"]


def test_assessed_interval_identity_is_shared_by_display_export_and_both_readers(tmp_path):
    """Same predictor/width cannot transfer an assessed calibration decision."""
    original = tmp_path / "original"
    cfg, frame = problem(original)
    study = create_study(
        {
            "problem": cfg,
            "sources": [{"manual": {"id": "m", "expression": "2*x+5"}}],
            "engineering_tolerance": {"metric": "rmse", "value": 0.001, "unit": canonical_unit(cfg["data"]["units"][cfg["data"]["target_column"]])},
            "final_history": "known_exposed",
        },
        run_dir=original / "study",
    )
    comparison = compare_equations(study, run_dir=original / "comparison")
    policy = dict(
        alpha=0.1,
        exchangeability="independent_rows",
        group_column=None,
        observation_model="Artifact identity fixture, not a coverage study",
        max_width=0.5,
        unit="1",
    )
    choice = choose_hypothesis(
        comparison,
        run_dir=original / "choice",
        candidate_id="m@manual",
        reason="Freeze predictor and width policy",
        calibration_plan=policy,
    )
    intervals = {}
    for name, delta in [("A", 0.01), ("B", 10.0), ("C", 0.01)]:
        x = np.linspace(0, 10, 20)
        csv = original / (name + ".csv")
        pd.DataFrame({"sample_id": [f"{name}-{i:03d}" for i in range(20)], "x": x, "y": 2 * x + 5 + delta}).to_csv(
            csv, index=False
        )
        intervals[name] = calibrate_prediction(
            study,
            choice,
            csv,
            run_dir=original / name,
            alpha=0.1,
            exchangeability=policy["exchangeability"],
            observation_model=policy["observation_model"],
        )
    use = assess_prediction_use(choice, intervals["A"], run_dir=original / "use-A")
    assert read_json(use / "decision.json")["status"] == "adopt"
    from ml_platform_symbolic import predict_csv
    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.prediction_intervals import read_interval_evidence

    # A standalone interval uses its own frozen choice; a package additionally
    # binds the displayed choice and catalog, even with no named point subjects.
    read_interval_evidence(intervals["A"])
    with pytest.raises(ValueError, match="frozen selected decision"):
        export_result(comparison, prediction_interval=intervals["A"], subjects={}, figures=False,
                      run_dir=tmp_path / "interval-without-choice")
    interval_only = export_result(comparison, decision_dir=use, prediction_interval=intervals["A"],
        subjects={}, figures=False, run_dir=tmp_path / "interval-only")
    for load_predictors in (False, True):
        received_interval = load_result(interval_only, load_predictors=load_predictors)
        assert received_interval["manifest"]["subjects"] == {}
        assert received_interval["manifest"]["interval"] == "interval"
        if load_predictors:
            point_values, _, _ = received_interval["interval"].predict(frame)
            np.testing.assert_allclose(point_values, frame.y)

    members = ("interval.json", "prediction.json", "coverage_observations.json")
    assert set(path.name for path in intervals["A"].iterdir()) == set(members)
    different_admission = deepcopy(read_json(intervals["A"] / members[0])["observation_admission"])
    different_admission["target"]["domain"] = [-1000, 1000]
    for field, value in (("quantile", 123.0), ("rank", 120), ("n_calibration_units", 19),
                         ("calibration_scores", [-1.] * 20), ("calibration_unit_ids", ["unrelated"] * 20),
                         ("observation_admission", different_admission)):
        corrupted = tmp_path / ("corrupted-" + field)
        shutil.copytree(intervals["A"], corrupted)
        metadata_path = corrupted / "interval.json"
        write_json(metadata_path, {**read_json(metadata_path), field: value})
        write_json(corrupted / members[2], {"interval_sha256": digest(metadata_path), "observations": []})
        with pytest.raises(ValueError, match="Calibration (rank|score units|observation admission)|Invalid calibration scores"):
            read_interval_evidence(corrupted)

    stripped = tmp_path / "stripped-standalone"
    shutil.copytree(intervals["A"], stripped)
    (stripped / members[2]).unlink()
    with pytest.raises(ValueError, match="coverage observations"):
        read_interval_evidence(stripped)
    for field in ("quantile", "missing-history"):
        damaged_package = tmp_path / ("damaged-" + field)
        shutil.copytree(interval_only, damaged_package)
        metadata_path = damaged_package / "interval" / members[0]
        receipt = damaged_package / "interval" / members[2]
        if field == "quantile":
            metadata = read_json(metadata_path)
            write_json(metadata_path, {**metadata, "quantile": metadata["quantile"] * 2})
            write_json(receipt, {"interval_sha256": digest(metadata_path), "observations": []})
            expected_error = "order statistic"
        else:
            receipt.unlink()
            for inventory, key in (("metadata/output_index.json", "files"), ("result_manifest.json", "execution_files")):
                listing = damaged_package / inventory
                saved = read_json(listing)
                saved[key].pop("interval/" + members[2])
                write_json(listing, saved)
            expected_error = "missing|coverage_observations"
        _rehash_result(damaged_package)
        with pytest.raises(ValueError, match=expected_error):
            load_result(damaged_package)
        with pytest.raises(ValueError, match=expected_error):
            predict_csv(damaged_package, original / "A.csv", interval=True, run_dir=tmp_path / ("inference-" + field))
    different_point = tmp_path / "same-id-other-point"
    shutil.copytree(intervals["A"], different_point)
    source_point = load_prediction(different_point / "prediction.json")
    changed_point = Prediction.bind({"id": source_point.record["id"], "kind": "explicit", "equation":
        parse_expression("3*x0+5", source_point.schema["variables"], trainable=False)},
        source_point.schema, metadata=source_point.metadata)
    save_prediction(different_point / "prediction.json", changed_point)
    metadata = read_json(different_point / "interval.json")
    metadata["prediction_sha256"] = digest(different_point / "prediction.json")
    write_json(different_point / "interval.json", metadata)
    with pytest.raises(ValueError, match="frozen predictor/view"):
        read_interval_evidence(different_point)

    adopted = read_json(use / "decision.json")
    for field, message in (("equation", "equation differs"), ("applicability_schema", "applicability differs")):
        damaged = deepcopy(adopted)
        if field == "equation":
            damaged[field]["ast"] = {"const": 0.}
        else:
            damaged[field]["target"]["column"] = "another quantity"
        with pytest.raises(ValueError, match=message):
            read_interval_evidence(intervals["A"], decision=damaged, decision_sha256=digest(use / "decision.json"))
    for name in ("B", "C"):
        with pytest.raises(ValueError, match="calibration artifact assessed"):
            render_report(
                comparison, decision_dir=use, prediction_interval=intervals[name], output=tmp_path / (name + ".html")
            )
        with pytest.raises(ValueError, match="calibration artifact assessed"):
            export_result(
                comparison, decision_dir=use, prediction_interval=intervals[name], run_dir=tmp_path / ("wrong-" + name)
            )
    with pytest.raises(ValueError, match="already assessed"):
        calibrate_prediction(
            study,
            use,
            original / "A.csv",
            run_dir=tmp_path / "recalibrated",
            exchangeability=policy["exchangeability"],
            observation_model=policy["observation_model"],
        )
    # Omitting a display argument resolves the one adopted reference, never another calibration.
    html = render_report(comparison, decision_dir=use, output=tmp_path / "automatic-A.html")
    assert digest(intervals["A"] / "interval.json") in html.read_text(encoding="utf-8")
    good = export_result(comparison, decision_dir=use, prediction_interval=intervals["A"], run_dir=tmp_path / "good")
    from ml_platform_symbolic.reporting import load_report_view

    frozen = load_result(good, load_predictors=False)["view"]
    shown = load_report_view(good, show_ids=[])
    for key in ("plots", "comparison_subject_ids", "comparison_subject_rule", "pairs", "decision", "interval"):
        assert shown.get(key) == frozen.get(key)
    assert shown["display_ids"] == []
    for interval_path in (good / "interval", intervals["B"]):
        with pytest.raises(ValueError, match="detached result keeps its frozen evidence"):
            export_result(good, prediction_interval=interval_path, run_dir=tmp_path / "detached-new-interval")
    with pytest.raises(ValueError, match="detached result keeps its frozen evidence"):
        export_result(good, decision_dir=use, run_dir=tmp_path / "detached-new-decision")
    # An over-wide, explicitly deferred calibration is retained as evidence, not deleted.
    deferred = assess_prediction_use(choice, intervals["B"], run_dir=original / "use-B")
    b_package = export_result(
        comparison, decision_dir=deferred, prediction_interval=intervals["B"], run_dir=tmp_path / "deferred-B"
    )
    assert load_result(b_package)["view"]["decision"]["status"] == "defer"
    # A substituted calibration cannot inherit the decision for another artifact.
    swapped_package = tmp_path / "swapped-A-B"
    shutil.copytree(good, swapped_package)
    view = read_report_document(b_package)
    view["decision"] = read_report_document(good, path=("decision",))
    view["decision_sha256"] = read_report_document(good, path=("decision_sha256",))
    for file in ("interval.json", "prediction.json", "coverage_observations.json"):
        shutil.copy2(intervals["B"] / file, swapped_package / "interval" / file)
    _replace_result_report(swapped_package, view)
    for load_predictors in (False, True):
        with pytest.raises(ValueError, match="calibration artifact assessed"):
            load_result(swapped_package, load_predictors=load_predictors)
    with pytest.raises(ValueError, match="calibration artifact assessed"):
        predict_csv(swapped_package, original / "A.csv", interval=True, run_dir=tmp_path / "wrong-execution")
    moved = tmp_path / "moved-A"
    assert original.resolve().is_relative_to(tmp_path.resolve())
    assert moved.resolve().is_relative_to(tmp_path.resolve())
    original.rename(tmp_path / "hidden-original")
    shutil.move(str(good), moved)
    for load_predictors in (False, True):
        result = load_result(moved, load_predictors=load_predictors)
        assert result["view"]["decision"]["interval_sha256"] == digest(moved / "interval/interval.json")
        if load_predictors:
            point, lower, upper = result["interval"].predict(frame)
            np.testing.assert_allclose(point, frame.y)
            np.testing.assert_allclose(upper - lower, 0.02)
