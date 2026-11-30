import csv
import json
from pathlib import Path

import pandas as pd
import pytest
from ml_platform_symbolic.report_storage import read_report_document
from ml_platform_symbolic import (
    audit_hypotheses,
    choose_hypothesis,
    compare_equations,
    create_study,
    export_outputs,
    export_result,
    load_result,
)
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.report_data import resolve_report_view
from ml_platform_symbolic.selection import EXTERNAL_EXPOSED, EXTERNAL_HOLDOUT, load_audit


def _rows(directory, name):
    with (directory / "tables" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_fixed_final_and_external_pairs_keep_units_observations_and_audit_scope(synthetic_problem, tmp_path, monkeypatch):
    from ml_platform_symbolic import hypotheses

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
        "units": {"x": "mm", "y": "mm"}, "history": "declared_unseen",
    })
    external = audit_hypotheses(study, choice, run_dir=tmp_path / "external", external=request)
    alias = tmp_path / "reissued.csv"
    reordered = pd.read_csv(external_csv).iloc[::-1]
    reordered.assign(x=reordered.x / 1000, y=reordered.y / 1000).to_csv(alias, index=False)
    reissued = write_json(tmp_path / "reissued.json", {
        "table": alias.name, "source": "Separate instrument batch, reissued in metres",
        "units": {"x": "m", "y": "m"}, "history": "declared_unseen",
    })
    repeated = audit_hypotheses(study, choice, run_dir=tmp_path / "external-repeat", external=reissued)
    first_audit, _ = load_audit(external)
    repeat_audit, _ = load_audit(repeated)
    first_cohort, = first_audit["observation_use"]
    repeat_cohort, = repeat_audit["observation_use"]
    assert first_cohort["data_sha256"] != repeat_cohort["data_sha256"]
    assert first_cohort["collection_sha256"] == repeat_cohort["collection_sha256"] is not None
    assert first_audit["final_evidence_role"] == EXTERNAL_HOLDOUT
    assert repeat_audit["final_evidence_role"] == EXTERNAL_EXPOSED
    assert repeat_audit["final_history"] == "declared_unseen"
    assert repeat_audit["exposure"]["prior_use"][0]["overlapping_rows"] == 3
    assert first_audit["results"] == repeat_audit["results"]
    bundle = export_result(comparison, decision_dir=choice, audit_dir=external,
                           subjects={"identity": ids[0]}, run_dir=tmp_path / "bundle", figures=False)
    with monkeypatch.context() as separate:
        separate.setenv("SYMBOLIC_OBSERVATION_HISTORY", str(tmp_path / "receiver-history.sqlite3"))
        separate.delenv("SYMBOLIC_OBSERVATION_ROOTS", raising=False)
        transfer = load_result(bundle)
        received = create_study({"problem": synthetic_problem, "sources": transfer["sources"]},
                                run_dir=tmp_path / "received-study")
        comparison_received = compare_equations(received, run_dir=tmp_path / "received-comparison", pair_ids=[])
        candidate = transfer["manifest"]["subjects"]["identity"]
        received_choice = choose_hypothesis(comparison_received, run_dir=tmp_path / "received-choice",
                                            audit_ids=[candidate["receiving_id"]], reason="Repeat source audit after handoff")
        received_audit = audit_hypotheses(received, received_choice, run_dir=tmp_path / "received-audit", external=reissued)
        inherited, _ = load_audit(received_audit)
        assert inherited["final_evidence_role"] == EXTERNAL_EXPOSED
        assert not inherited["exposure"]["prior_use"]
        assert inherited["exposure"]["subject_observation_use"][0]["overlapping_rows"] == 3
    saved_sources = [comparison / "comparison.json", comparison / "pair_arrays.npz",
                     final / "audit.json", final / "predictions.npz", external / "audit.json", external / "predictions.npz"]
    original_hashes = {str(path): digest(path) for path in saved_sources}
    selection_pair = read_json(comparison / "comparison.json")["pairs"][0]
    external_csv.unlink()
    Path(request).unlink()

    def forbidden(*args, **kwargs):
        pytest.fail("Presentation must only read the saved observations and contrasts")

    monkeypatch.setattr(hypotheses, "_prediction_evaluation", forbidden)
    for label, audit in (("Final", final), ("External", external)):
        output = export_outputs(comparison, output_dir=tmp_path / f"output-{label}", figures=False,
                                decision_dir=choice, audit_dir=audit, show_ids=ids[1:])
        view = resolve_report_view(read_report_document(output))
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
        assert audited_pair["history"] == view["audit"]["history"] == ("unknown" if label == "Final" else "declared_unseen")
        assert audited_pair["history_scope"] == saved_audit["history_scope"] and audited_pair["role"] == saved_audit["final_evidence_role"]
        assert audited_pair["risk"] == saved_audit["pairs"][0]["risk"]
        assert view["audit"]["comparison_risk"] == saved_audit["comparison_risk"]
        assert view["audit"]["selection_changed"] is False and view["audit"]["refit"] is False
        original = next(table for section in view["sections"] for table in section["tables"]
                        if table["id"] == f"original_observations_{label.lower()}")
        assert len(_rows(output, f"original_observations_{label.lower()}.csv")) == len(original["rows"])
        if label == "External":
            assert [row["sample_id"] for row in original["rows"]] == ["new01", "new02", "new03"]
            assert [row["original_input"] for row in original["rows"]] == [{"x": "1000"}, {"x": "2000"}, {"x": "4000"}]
            assert [row["original_target"] for row in original["rows"]] == ["1000", "2000", "4000"]
            assert all(row["original_input_units"] == {"x": "mm"} and row["original_target_unit"] == "mm"
                       for row in original["rows"])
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
            assert first["partition"] == "External" and first["history"] == "declared_unseen"
            assert audited_pair["role"] == EXTERNAL_HOLDOUT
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
    view = read_report_document(output)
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

    full_choice = choose_hypothesis(comparison, run_dir=tmp_path / "full-choice", reason="Audit without a declared pair contrast")
    full_audit = audit_hypotheses(study, full_choice, run_dir=tmp_path / "full-audit")
    full_output = export_outputs(comparison, output_dir=tmp_path / "full-output", figures=False,
                                 decision_dir=full_choice, audit_dir=full_audit)
    assert not (full_output / "tables/audit_pair_points.csv").exists()
    assert not (full_output / "tables/audit_pair_metrics.csv").exists()
