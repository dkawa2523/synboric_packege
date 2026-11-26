import csv
import json
from pathlib import Path

import pandas as pd
import pytest
from ml_platform_symbolic import (
    assess_audit_support,
    audit_hypotheses,
    choose_hypothesis,
    compare_equations,
    create_study,
    export_outputs,
)
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.report_data import resolve_report_view


def _rows(directory, name):
    with (directory / "tables" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_fixed_final_and_external_pairs_keep_units_observations_and_audit_scope(synthetic_problem, tmp_path, monkeypatch):
    data = synthetic_problem["data"]
    data.update(units={"x": "cm", "y": "cm"}, domain={"x": [0, 300]})
    frame = pd.read_csv(data["local_path"])
    x_cm = frame.x * 100
    frame.assign(x=x_cm, y=x_cm, regime="routine").to_csv(data["local_path"], index=False)
    study = create_study({
        "problem": synthetic_problem, "strata_column": "regime", "input_distance": True,
        "regions": {"window": {"x": [90, 210]}, "empty": {"x": [700, 710]}},
        "sources": [{"manual": {"id": name, "expression": expression}}
                    for name, expression in (("identity", "x"), ("zero", "0"), ("other", "2*x"))],
    }, run_dir=tmp_path / "study")
    ids = ["identity@manual", "zero@manual"]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=ids)
    choice = choose_hypothesis(comparison, run_dir=tmp_path / "choice", audit_ids=ids, reason="Fixed contrast")
    assert read_json(choice / "decision.json")["audit_pairs"] == [ids]
    final = audit_hypotheses(study, choice, run_dir=tmp_path / "final")
    external_csv = tmp_path / "new.csv"
    pd.DataFrame({
        "sample_id": ["new01", "new02", "new03"], "x": [1000, 2000, 4000], "y": [1000, 2000, 4000],
        "group": ["newA", "newA", "newB"], "regime": ["routine", "routine", "outside"],
    }).to_csv(external_csv, index=False)
    request = write_json(tmp_path / "external.json", {
        "table": external_csv.name, "source": "Separate instrument batch",
        "units": {"x": "mm", "y": "mm"}, "history": "known_exposed",
    })
    external = audit_hypotheses(study, choice, run_dir=tmp_path / "external", external=request)
    support = assess_audit_support(external, choice, run_dir=tmp_path / "support")
    saved_sources = [comparison / "comparison.json", comparison / "pair_arrays.npz",
                     final / "audit.json", final / "predictions.npz", external / "audit.json", external / "predictions.npz"]
    original_hashes = {str(path): digest(path) for path in saved_sources}
    selection_pair = read_json(comparison / "comparison.json")["pairs"][0]
    external_csv.unlink()
    Path(request).unlink()

    def forbidden(*args, **kwargs):
        pytest.fail("Presentation must only read the saved observations and contrasts")

    monkeypatch.setattr("ml_platform_symbolic.hypotheses.evaluate_prediction", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.selection.load_external_observations", forbidden)
    for label, audit in (("Final", final), ("External", external), ("Replayed", support)):
        output = export_outputs(comparison, output_dir=tmp_path / f"output-{label}", figures=False,
                                decision_dir=choice, audit_dir=audit, show_ids=ids[1:])
        view = resolve_report_view(read_json(output / "metadata/report.json"))
        assert {subject["id"] for subject in view["subjects"]} == {*ids, "other@manual"}
        assert view["display_ids"] == ids[1:]
        assert "observation_audit" in view["reading_order"]
        section = next(section for section in view["sections"] if section["id"] == "observation_audit")
        [table] = section["tables"]
        assert {"history", "role"}.issubset(table["primary_columns"])
        assert all(row["history"] == view["audit"]["history"] and row["role"] == view["audit"]["role"] for row in table["rows"])
        assert any(ref["table_id"] == "audit_metrics" for item in section["answer_items"] for ref in item["answer_refs"])
        guide = (output / "README.txt").read_text(encoding="utf-8")
        main = guide.split("問いと保存された答え:\n", 1)[1].split("保存と次の利用:", 1)[0]
        assert table["title"] in main and view["audit"]["history"] in main and view["audit"]["role"] in main
        pair_tables = {table["id"]: table for section in view["sections"] for table in section["tables"]
                       if table["id"] in {"pair_metrics", "audit_pair_metrics"}}
        selection_table, audit_table = pair_tables["pair_metrics"], pair_tables["audit_pair_metrics"]
        assert selection_table["title"].startswith("Selection：") and audit_table["title"].startswith(view["audit"]["partition"] + "：")
        assert selection_table["title"] != audit_table["title"]
        for pair_table in pair_tables.values():
            assert "condition_summary" not in pair_table["primary_columns"]
            assert all(row["condition_summary"] in main for row in pair_table["rows"])
            assert pair_table["title"] in main
            assert all(row["target_unit"] == "cm" and row["scope"] == row["subset"] == "all" for row in pair_table["rows"])
            assert all(row["risk_summary"] in main and row["history_display"] in main for row in pair_table["rows"])
        [selected_pair] = selection_table["rows"]
        assert selected_pair["partition"] == "Selection" and selected_pair["history"] == "used_for_comparison"
        assert selected_pair["risk"] == selection_pair["risk"] and selected_pair["source_sha256"] == original_hashes[str(comparison / "comparison.json")]
        [audited_pair] = audit_table["rows"]
        audit_source = external if label != "Final" else final
        saved_audit = read_json(audit_source / "audit.json")
        assert audited_pair["partition"] == view["audit"]["partition"]
        assert audited_pair["history"] == view["audit"]["history"] == ("unknown" if label == "Final" else "known_exposed")
        assert audited_pair["history_scope"] == saved_audit["history_scope"] and audited_pair["role"] == saved_audit["final_evidence_role"]
        assert audited_pair["risk"] == saved_audit["pairs"][0]["risk"]
        assert view["audit"]["comparison_risk"] == saved_audit["comparison_risk"]
        assert view["audit"]["selection_changed"] is False and view["audit"]["refit"] is False
        observed = [figure for figure in view["plots"]["figures"] if figure.get("evaluation_quantity") == "absolute_target_level"
                    and figure.get("partition") == view["audit"]["partition"]]
        assert observed
        assert all(figure["observation_history"] == view["audit"]["history"] and figure["observation_role"] == view["audit"]["role"]
                   for figure in observed)
        assert all("observation_history" not in figure and "observation_role" not in figure
                   for figure in view["plots"]["figures"] if figure.get("partition") == "Selection")
        observations = _rows(output, "audit_pair_points.csv")
        [whole] = _rows(output, "audit_pair_metrics.csv")
        metrics = {("all", "all"): whole, **{(row["scope"], row["subset"]): row
            for row in _rows(output, "pair_subset_metrics.csv") if row["partition"] == view["audit"]["partition"]}}
        assert {(row["left"], row["right"]) for row in observations} == {tuple(ids)}
        assert all(row["unit"] == "cm" and row["squared_error_difference_unit"] == "(cm)^2" for row in observations)
        assert all(row["paired_mse_difference_unit"] == "(cm)^2" for row in metrics.values())
        assert all(row["target_unit"] == "cm" and row["partition"] == view["audit"]["partition"] for row in metrics.values())
        assert all(row["history"] == view["audit"]["history"] and row["history_scope"] == saved_audit["history_scope"] for row in metrics.values())
        assert all(json.loads(row["risk"])["n_rows"] == int(row["n_rows"]) for row in metrics.values())
        [selection_csv] = _rows(output, "pair_metrics.csv")
        assert selection_csv["partition"] == "Selection" and selection_csv["target_unit"] == "cm"
        assert json.loads(selection_csv["risk"]) == selection_pair["risk"]
        assert metrics["region", "empty"]["n_rows"] == "0" and metrics["region", "empty"]["paired_mse_difference_reason"]
        assert metrics["region", "empty"]["paired_mse_difference"] == ""
        if label == "Final":
            assert len(observations) == 12 and observations[0]["sample_id"] == "r48"
            assert observations[0]["group"] == "16" and observations[0]["partition"] == "Final"
            assert metrics["all", "all"]["n_squared_error_difference_valid"] == "12"
        else:
            assert [row["sample_id"] for row in observations] == ["new01", "new02", "new03"]
            first, _, last = observations
            assert first["partition"] == "External" and first["history"] == "known_exposed"
            assert json.loads(first["inputs"]) == {"x": 100.0} and json.loads(first["regions"]) == ["window"]
            assert first["group"] == "newA" and first["strata"] == "routine" and first["input_distance"]
            assert float(first["observed"]) == float(first["left_minus_right"]) == 100.0
            assert float(first["squared_error_difference"]) == -10000.0
            assert last["joint_prediction_valid"] == "False" and last["input_distance_status"] == "invalid_inputs"
            assert last["left_minus_right"] == last["squared_error_difference"] == ""
            for subset in (("group", "newA"), ("stratum", "routine"), ("region", "window")):
                assert float(metrics[subset]["paired_mse_difference"]) == pytest.approx(-25000.0)
            assert metrics["all", "all"]["paired_mse_difference"] == ""
            assert metrics["train_range", "invalid_inputs"]["n_rows"] == "1"
        if label == "External":
            external_rows, external_metrics = observations, metrics
        elif label == "Replayed":
            assert (observations, metrics) == (external_rows, external_metrics)
    assert {str(path): digest(path) for path in saved_sources} == original_hashes


def test_audit_pairs_survive_display_filter_and_missing_unit_stays_unknown(synthetic_problem, tmp_path):
    synthetic_problem["data"]["units"].pop("y")
    study = create_study({
        "problem": synthetic_problem,
        "sources": [{"manual": {"id": name, "expression": value}}
                    for name, value in (("first", "x"), ("second", "2*x"), ("third", "0"))],
    }, run_dir=tmp_path / "study")
    ids = ["first@manual", "second@manual", "third@manual"]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=ids)
    choice = choose_hypothesis(comparison, run_dir=tmp_path / "choice", audit_ids=ids, reason="Fixed audit set")
    audit = audit_hypotheses(study, choice, run_dir=tmp_path / "audit")
    output = export_outputs(comparison, output_dir=tmp_path / "output", figures=False, audit_dir=audit,
                            decision_dir=choice, show_ids=ids[:1])
    view = read_json(output / "metadata/report.json")
    assert {subject["id"] for subject in view["subjects"]} == set(ids)
    assert view["display_ids"] == ids[:1]
    pair_rows = _rows(output, "audit_pair_points.csv")
    expected = {(ids[0], ids[1]), (ids[0], ids[2]), (ids[1], ids[2])}
    assert {(row["left"], row["right"]) for row in pair_rows} == expected
    assert len(pair_rows) == 3 * 12
    metrics = _rows(output, "audit_pair_metrics.csv")
    assert {(row["left"], row["right"]) for row in metrics} == expected
    assert all(row["unit"] == row["squared_error_difference_unit"] == "" for row in pair_rows)
    assert all(row["target_unit"] == row["paired_mse_difference_unit"] == "" for row in metrics)

    older = choose_hypothesis(comparison, run_dir=tmp_path / "older-choice", reason="Audit without a declared pair contrast")
    old_audit = audit_hypotheses(study, older, run_dir=tmp_path / "older-audit")
    support = assess_audit_support(old_audit, older, run_dir=tmp_path / "older-support")
    old_output = export_outputs(comparison, output_dir=tmp_path / "older-output", figures=False,
                                decision_dir=older, audit_dir=support)
    assert not (old_output / "tables/audit_pair_points.csv").exists()
    assert not (old_output / "tables/audit_pair_metrics.csv").exists()
