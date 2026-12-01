from pathlib import Path

import numpy as np
import pytest
from ml_platform_symbolic import compare_equations, create_study, evaluate_equations, score_representatives
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.hypotheses import load_prediction
from ml_platform_symbolic.selection import choose_hypothesis, finalize_hypothesis, load_audit
from ml_platform_symbolic.units import canonical_unit


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("safe", None),
        ("safe_without_monotonicity", None),
        ("wrong_interval", "No matching answer"),
        ("out_of_scope", "out_of_scope"),
        ("unsafe", "unsafe"),
        ("unknown", "unknown"),
        ("refuted_monotonicity", "monotonicity"),
        ("wrong_subject", None),
        ("changed_file", "analysis changed"),
        ("changed_embedding", None),
    ],
)
def test_required_interval_binds_adoption_to_matching_saved_proof(synthetic_problem, tmp_path, case, reason):
    synthetic_problem["data"]["domain"] = {"x": [0, 3]}
    synthetic_problem["requirements"]["allowed_operators"] = ["add", "sub", "mul", "div", "pow_int"]
    request = {"column": "x", "unit": "1", "interval": [0.5, 4 if case == "out_of_scope" else 2]}
    if case != "safe_without_monotonicity":
        request["monotonicity"] = "nonincreasing" if case == "refuted_monotonicity" else "nondecreasing"
    expression = {"unsafe": "(x-1.113)/(x-1.113)*(2*x*x+1)", "unknown": "2*x*x+1+0*((x**8)**8)"}.get(case, "2*x*x+1")
    requirement = {"kind": "rational_interval", "request": {"at": {}, **request}}
    study = create_study({
        "problem": synthetic_problem, "engineering_tolerance": {"metric": "rmse", "value": 0.1, "unit": canonical_unit(synthetic_problem["data"]["units"][synthetic_problem["data"]["target_column"]])},
        "required_answers": [requirement],
        "sources": [{"manual": {"id": "quadratic", "expression": expression}}],
    }, run_dir=tmp_path / "study")
    evaluated_request = {**request, "at": {}}
    if case == "wrong_interval":
        evaluated_request["interval"] = [1, 2]
    analysis = evaluate_equations(study, {'kind': 'interpretation', 'rational_interval': evaluated_request}, run_dir=tmp_path / "analysis")
    path = analysis / "result.json"
    result = read_json(path)
    candidate, = result["results"]
    proof, = candidate["rational_interval"]
    if case == "wrong_subject":
        proof["subject"]["view"] = "residual"
        write_json(path, result)
        with pytest.raises(ValueError, match="checksum"):
            compare_equations(study, run_dir=tmp_path / "corrupt-analysis", evaluations=[analysis])
        manifest = read_json(analysis / "manifest.json")
        manifest["files"]["result.json"] = digest(path)
        write_json(analysis / "manifest.json", manifest)
        with pytest.raises(ValueError, match="differs from its frozen subject or request"):
            compare_equations(study, run_dir=tmp_path / "wrong-subject", evaluations=[analysis])
        return
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[analysis])
    if case == "changed_file":
        write_json(path, {**result, "outcome": "partial"})
    elif case == "changed_embedding":
        path_comparison = comparison / "comparison.json"
        altered = read_json(path_comparison)
        altered["analyses"][0]["result"]["results"][0]["rational_interval"][0]["scope"] = "Altered evidence"
        write_json(path_comparison, altered)
        with pytest.raises(ValueError, match="Stored comparison evidence changed"):
            choose_hypothesis(comparison, run_dir=tmp_path / "choose", candidate_id=candidate["id"], reason="Declared input slice")
        assert not (tmp_path / "choose").exists()
        return
    chosen = choose_hypothesis(
        comparison, run_dir=tmp_path / "choose", candidate_id=candidate["id"], reason="Declared input slice",
    )
    decision = read_json(chosen / "decision.json")
    assert decision["criteria"]["required_answers"] == [requirement]
    support, = decision["required_answer_support"]
    if reason:
        assert decision["status"] == "defer" and support["status"] != "established"
        assert reason in support["reason"] and decision["missing_support"] == [support["reason"]]
    else:
        assert decision["status"] == "adopt" and support["status"] == "established"
        assert support["subject"] == proof["subject"] == decision["subject"]
        match, = support["matches"]
        assert match["analysis_sha256"] == digest(path)
        assert match["answer_id"] == result["answers"][0]["id"]
        write_json(path, {**result, "message": "Later edit"})
        with pytest.raises(ValueError, match="lacks its frozen required answer evidence"):
            finalize_hypothesis(study, chosen, run_dir=tmp_path / "final")


def test_adoption_binds_original_criterion_and_selection_values(synthetic_problem, tmp_path, monkeypatch, capsys):
    import json
    import sys
    from zipfile import ZipFile

    from ml_platform_symbolic.__main__ import main

    plan = {"problem": synthetic_problem, "engineering_tolerance": {"metric": "rmse", "value": 0.1, "unit": "1"},
            "sources": [{"manual": {"id": "approximation", "expression": "x"}}]}
    study = create_study(plan, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison")
    candidate = "approximation@manual"
    open_member = ZipFile.open

    def check_member(archive, name, mode="r", *args, **kwargs):
        member = name if isinstance(name, str) else name.filename
        if mode == "r" and str(archive.filename).endswith("evidence.zip") and member.endswith(".npy"):
            pytest.fail("A metadata-only operation read a saved Study array")
        return open_member(archive, name, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ZipFile, "open", check_member)
        choice = choose_hypothesis(comparison, run_dir=tmp_path / "choice", candidate_id=candidate, reason="Local use")
        request = write_json(tmp_path / "listing.json", plan)
        patch.setattr(sys, "argv", ["symbolic", "study", str(request), "--run-dir", str(tmp_path / "listed")])
        main()
        [listed] = json.loads(capsys.readouterr().out)["subjects"]
        assert listed["id"] == candidate
    decision_path = choice / "decision.json"
    decision = read_json(decision_path)
    assert decision["status"] == "defer"
    assert decision["selection_support"]["observed_score"] > 0.1
    write_json(decision_path, {**decision, "status": "adopt"})
    with pytest.raises(ValueError, match="lacks its frozen Selection prediction criterion"):
        finalize_hypothesis(study, choice, run_dir=tmp_path / "tampered-decision")
    path = comparison / "comparison.json"
    saved = read_json(path)
    altered = read_json(path)
    altered["candidates"][0]["rmse"] = altered["candidates"][0]["metrics"]["selection"]["rmse"] = 0.0
    write_json(path, altered)
    with pytest.raises(ValueError, match="Stored comparison evidence changed"):
        choose_hypothesis(comparison, run_dir=tmp_path / "tampered-comparison", candidate_id=candidate, reason="Local use")
    write_json(path, saved)
    write_json(study / "request.json", {**plan, "engineering_tolerance": {"metric": "rmse", "value": 100., "unit": "1"}})
    with pytest.raises(ValueError, match="Study evidence changed: request.json"):
        choose_hypothesis(comparison, run_dir=tmp_path / "tampered-request", candidate_id=candidate, reason="Local use")
    assert not (tmp_path / "tampered-comparison").exists() and not (tmp_path / "tampered-request").exists()


@pytest.mark.parametrize("last_point", [2.0, 4.0])
def test_required_path_uses_saved_finite_answer_through_handoff(synthetic_problem, tmp_path, last_point):
    import csv

    from ml_platform_symbolic import export_result, load_result
    from ml_platform_symbolic.reporting import load_report_view

    subject = "quadratic@manual"
    synthetic_problem["data"]["domain"] = {"x": [0, 3]}
    route = {"id": "commissioning", "at": {"x": 0.}, "direction": {"x": 1.}, "steps": [1., last_point], "path_unit": "1"}
    study = create_study({"problem": synthetic_problem,
        "engineering_tolerance": {"metric": "rmse", "value": 0.1, "unit": "1"},
        "required_answers": [{"kind": "path_execution", "request": route}],
        "sources": [{"manual": {"id": "quadratic", "expression": "2*x*x+1"}}]}, run_dir=tmp_path / "study")
    analysis = evaluate_equations(study, {"kind": "interpretation", "paths": [route]}, run_dir=tmp_path / "analysis")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[analysis])
    choice = choose_hypothesis(comparison, run_dir=tmp_path / "choice", candidate_id=subject, reason="Commissioning points")
    decision = read_json(choice / "decision.json")
    answer, = read_json(analysis / "result.json")["answers"]
    accepted = last_point == 2.0
    assert decision["status"] == ("adopt" if accepted else "defer")
    assert answer["status"] == ("established" if accepted else "refuted")
    output = export_result(comparison, run_dir=tmp_path / "package", decision_dir=choice, subjects={"curve": subject}, figures=False)
    load_result(output)
    view = load_report_view(output)
    path_section = next(section for section in view["sections"] if section.get("request_kind") == "interpretation")
    assert any(item.get("saved_answer_refs") == [{"id": answer["id"], "analysis_sha256": digest(analysis / "result.json")}]
               for item in path_section["answer_items"])
    with next((output / "tables").glob("*_path_answers.csv")).open(encoding="utf-8-sig", newline="") as stream:
        values = list(csv.DictReader(stream))
    assert [row["saved_answer_id"] for row in values] == [answer["id"], answer["id"]]
    assert [row["prediction"] for row in values] == ["3.0", "9.0" if accepted else ""]
    with (output / "tables/use_required_answers.csv").open(encoding="utf-8-sig", newline="") as stream:
        support, = csv.DictReader(stream)
    assert answer["id"] in support["answer_ids"] and answer["status"] == support["status"]
    if accepted:
        final = finalize_hypothesis(study, choice, run_dir=tmp_path / "final")
        assert final.artifacts["model_bundle"].is_file()


def test_audit_seal_binds_reported_values_history_and_role(synthetic_problem, tmp_path):
    study = create_study({
        "problem": synthetic_problem, "final_history": "known_exposed",
        "sources": [{"manual": {"id": "sensor", "expression": "2*x*x+1"}}],
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    output = score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison)
    audit_path = output / "audit.json"
    audit, pool = load_audit(output)
    assert pool["scored_ids"] == [row["id"] for row in audit["results"]]
    for field, value in (("final_history", "declared_unseen"), ("final_evidence_role", "Changed evidence role")):
        write_json(audit_path, {**audit, field: value})
        with pytest.raises(ValueError, match="Completed audit results changed"):
            load_audit(output)
    results = read_json(audit_path)["results"]
    results[0]["target_metrics"]["rmse"] = 99
    write_json(audit_path, {**audit, "results": results})
    with pytest.raises(ValueError, match="Completed audit results changed"):
        load_audit(output)
    write_json(audit_path, audit)
    assert load_audit(output) == (audit, pool)

    (study / "prepare/final.npz").unlink()
    assert load_audit(output)[0] == audit

    archive = output / "predictions.npz"
    with np.load(archive, allow_pickle=False) as arrays:
        remaining = {key: arrays[key] for key in arrays.files if key != "public_inputs"}
    np.savez_compressed(archive, **remaining)
    write_json(audit_path, {**audit, "predictions_sha256": digest(archive)})
    with pytest.raises(ValueError, match="requires frozen public source input coordinates"):
        load_audit(output)


def test_finalize_owns_one_selected_audit_and_displays_only_saved_evidence(synthetic_problem, tmp_path, monkeypatch):
    import pandas as pd
    from ml_platform_symbolic import data, selection
    from ml_platform_symbolic.report_data import build_report_view

    synthetic_problem['requirements']['allowed_operators'] = ["add", "sub", "mul", "sqrt"]
    table = Path(synthetic_problem["data"]["local_path"])
    pd.read_csv(table).assign(regime="routine").to_csv(table, index=False)
    study = create_study({
        "problem": synthetic_problem, "engineering_tolerance": {"metric": "rmse", "value": .01, "unit": canonical_unit(synthetic_problem["data"]["units"][synthetic_problem["data"]["target_column"]])},
        "final_history": "declared_unseen", "strata_column": "regime",
        "regions": {"tail": {"x": [2.8, 3]}, "empty": {"x": [7, 8]}},
        "sources": [{"manual": {"id": name, "expression": expression}} for name, expression in (
            ("full", "2*x*x+1"), ("limited", "sqrt(2.8-x)*0+2*x*x+1"),
        )],
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=["full@manual", "limited@manual"])
    choice = choose_hypothesis(
        comparison, run_dir=tmp_path / "choice", candidate_id="limited@manual",
        audit_ids=["full@manual", "limited@manual"], reason="Freeze this predictor before its Final audit",
    )
    claim, read = selection._final_access_role, selection.read_final_targets
    claims, final_reads = [], []

    def record_claim(*args, **kwargs):
        claims.append(kwargs)
        return claim(*args, **kwargs)

    def record_load(snapshot, provenance, ids, *args, **kwargs):
        final_reads.append(tuple(ids))
        return read(snapshot, provenance, ids, *args, **kwargs)

    monkeypatch.setattr(selection, "_final_access_role", record_claim)
    monkeypatch.setattr(selection, "read_final_targets", record_load)
    result = finalize_hypothesis(study, choice, run_dir=tmp_path / "final")
    audit_directory = result.artifacts["final_audit"].parent
    audit, pool = load_audit(audit_directory)
    assert len(claims) == len(final_reads) == 1
    assert "frozen_pool_sha256" in claims[0]
    assert pool["scored_indices"] == [1] and pool["scored_ids"] == ["limited@manual"]
    scored, = audit["results"]
    assert scored["target_metrics"]["rmse"] is None and 0 < scored["coverage"] < 1
    assert set(scored["regions"]) == {"tail", "empty"} and "routine" in scored["strata"]
    assert audit["selection_changed"] is audit["refit"] is False
    assert audit["final_evidence_role"] == result.extra["final_evidence_role"] == "holdout under explicit user declaration"
    assert result.extra["final_metrics"] == {**scored["target_metrics"], "coverage": scored["coverage"]}
    result_directory = result.artifacts["result_summary"].parent
    assert not (result_directory / "predictions.csv").exists()
    model = load_prediction(result.artifacts["model_bundle"])
    with np.load(audit_directory / "predictions.npz", allow_pickle=False) as arrays:
        assert "c0_prediction" not in arrays
        prediction, valid = arrays["c1_prediction"], arrays["c1_valid"]
        assert len(prediction) == len(arrays["sample_id"]) == 12 and np.isnan(prediction[~valid]).all()
        frame = pd.read_csv(table).set_index("sample_id").loc[arrays["sample_id"]]
        np.testing.assert_array_equal(model.predict(frame.loc[valid]), prediction[valid])
        with pytest.raises(ValueError, match="undefined"):
            model.predict(frame)

    repeated = finalize_hypothesis(study, choice, run_dir=tmp_path / "repeated")
    assert len(claims) == len(final_reads) == 2
    assert repeated.extra["final_evidence_role"].startswith("post-selection audit")

    def forbidden(*args, **kwargs):
        raise AssertionError("Displaying saved Final evidence must not load observations or predict")

    monkeypatch.setattr(data, "load_prepared", forbidden)
    monkeypatch.setattr(selection, "open_final_partition", forbidden)
    monkeypatch.setattr(selection, "read_final_targets", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.hypotheses.evaluate_prediction", forbidden)
    view = build_report_view(comparison, decision_dir=choice, audit_dir=result_directory)
    displayed, = view["audit"]["rows"].values()
    assert displayed["id"] == "limited@manual" and displayed["coverage"] == scored["coverage"]
    assert displayed["prediction_scatter"]["valid"] == valid.tolist()
    assert set(displayed["regions"]) == {"tail", "empty"}
    audit_path = result.artifacts["final_audit"]
    saved_audit = audit_path.read_bytes()
    write_json(audit_path, {**audit, "final_evidence_role": "Changed role"})
    with pytest.raises(ValueError, match="Final audit changed"):
        build_report_view(comparison, decision_dir=choice, audit_dir=result_directory)
    audit_path.write_bytes(saved_audit)



def test_finalize_without_final_preserves_predictor_without_scoring(synthetic_problem, tmp_path, monkeypatch):
    import pandas as pd
    from ml_platform_symbolic import load_prediction, selection

    synthetic_problem["evaluation"] = {"mode": "exploratory"}
    split = pd.read_csv(synthetic_problem["split"]["file"])
    split.loc[split.partition == "final", "partition"] = "selection"
    split.to_csv(synthetic_problem["split"]["file"], index=False)
    study = create_study({
        "problem": synthetic_problem, "engineering_tolerance": {"metric": "rmse", "value": .01, "unit": canonical_unit(synthetic_problem["data"]["units"][synthetic_problem["data"]["target_column"]])},
        "sources": [{"manual": {"id": "full", "expression": "2*x*x+1"}}],
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison")
    choice = choose_hypothesis(comparison, run_dir=tmp_path / "choice", candidate_id="full@manual",
                               reason="Exploratory predictor without a Final partition")

    def forbidden(*args, **kwargs):
        raise AssertionError("A predictor without Final must not invoke the Final scorer")

    monkeypatch.setattr(selection, "_score_frozen_pool", forbidden)
    result = finalize_hypothesis(study, choice, run_dir=tmp_path / "final")
    assert result.extra["final_metrics"] is None and not result.metrics
    assert "audit_path" not in result.extra and "No Final partition" in result.extra["final_evidence_role"]
    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    np.testing.assert_allclose(load_prediction(result.artifacts["model_bundle"]).predict(frame), frame.y)


def test_finalize_preserves_predictor_when_final_inputs_make_an_audit_unassessable(synthetic_problem, tmp_path):
    import pandas as pd
    from ml_platform_symbolic import load_prediction
    from ml_platform_symbolic.reporting import load_report_view

    table = synthetic_problem["data"]["local_path"]
    frame = pd.read_csv(table)
    final_ids = pd.read_csv(synthetic_problem["split"]["file"]).query("partition == 'final'").sample_id
    final = frame.sample_id.isin(final_ids)
    frame.loc[~final, "y"] = 1 / frame.loc[~final, "x"]
    frame.loc[final, ["x", "y"]] = [0, np.nan]
    frame.to_csv(table, index=False)
    synthetic_problem["split"]["final_labels"] = "deferred"
    study = create_study({
        "problem": synthetic_problem, "final_history": "declared_unseen",
        "engineering_tolerance": {"metric": "rmse", "value": 1e-8, "unit": "1"},
        "sources": [{"manual": {"id": "valid-on-selection", "expression": "1/x"}}],
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison")
    choice = choose_hypothesis(comparison, run_dir=tmp_path / "choice", candidate_id="valid-on-selection@manual",
                               reason="Freeze Selection-supported predictor before receiving labels")
    result = finalize_hypothesis(study, choice, run_dir=tmp_path / "final")
    assert result.extra["final_metrics"] is None and not result.metrics
    assert "audit_path" not in result.extra and not (tmp_path / "final" / "audit").exists()
    assert "No frozen predictor is valid" in result.extra["final_evidence_role"]
    readout = load_report_view(comparison, decision_dir=choice, audit_dir=tmp_path / "final")["audit"]
    assert readout["label"] == result.extra["final_evidence_role"] and not readout["rows"]
    model = load_prediction(result.artifacts["model_bundle"])
    np.testing.assert_allclose(model.predict(pd.DataFrame({"x": [2.0]})), [.5])


def test_completed_full_audit_publishes_after_relocation_and_preserves_criterion(synthetic_problem, tmp_path):
    from copy import deepcopy
    from shutil import rmtree

    from ml_platform_symbolic import audit_hypotheses, export_outputs, export_result, load_result, predict_csv, read_report_evidence
    from ml_platform_symbolic.report_data import build_report_view
    from ml_platform_symbolic.report_storage import INDEX_NAME, read_report_document

    author = tmp_path / "author"
    study = create_study({
        "problem": synthetic_problem,
        "engineering_tolerance": {"metric": "rmse", "value": 0.01, "unit": "1"},
        "sources": [{"manual": {"id": name, "expression": expression}}
                    for name, expression in (("exact", "2*x*x+1"), ("poor", "x"))],
    }, run_dir=author / "study")
    subjects = ["exact@manual", "poor@manual"]
    comparison = compare_equations(study, run_dir=author / "comparison", pair_ids=subjects)
    choice = choose_hypothesis(comparison, run_dir=author / "choice", candidate_id=subjects[0],
                               reason="Fixed use decision; audit the complete pool")
    audit_dir = audit_hypotheses(study, choice, run_dir=author / "audit")
    audit, _ = load_audit(audit_dir)
    assert {row["id"] for row in audit["results"]} == set(subjects)
    moved = author.rename(tmp_path / "moved")
    comparison, choice, audit_dir = (moved / name for name in ("comparison", "choice", "audit"))
    report = build_report_view(comparison, decision_dir=choice, audit_dir=audit_dir)
    displayed = report["audit"]["rows"]
    for row in audit["results"]:
        view = displayed[row["id"]]
        assert view["target_metrics"]["rmse"] == pytest.approx(row["target_metrics"]["rmse"])
        assert view["prediction_support"]["established"] == row["prediction_support"]["established"]
    assert displayed[subjects[0]]["prediction_support"]["established"] is True
    assert displayed[subjects[1]]["prediction_support"]["established"] is False
    output = export_outputs(comparison, decision_dir=choice, audit_dir=audit_dir, figures=False,
                            output_dir=tmp_path / "output")
    assert (output / "tables/audit_metrics.csv").is_file()
    selected = read_report_evidence(output, subjects=subjects, tables=["audit_metrics"])
    assert [selected["subjects"][identity]["public_formula"] for identity in subjects] == [
        card["public_formula"] for identity in subjects
        for card in report["subjects"]
        if card["id"] == identity
    ]
    assert {row["subject_id"]: row["prediction_support"] for row in selected["tables"]["audit_metrics"]["rows"]} == {
        subjects[0]: True, subjects[1]: False,
    }
    package = export_result(comparison, decision_dir=choice, audit_dir=audit_dir, figures=False,
                            subjects={"answer": subjects[0]}, run_dir=tmp_path / "package")

    path = audit_dir / "audit.json"
    changed = deepcopy(audit)
    changed["results"][1]["prediction_support"].update(established=True, observed_score=0.)
    write_json(path, changed)
    with pytest.raises(ValueError, match="Completed audit results changed"):
        build_report_view(comparison, decision_dir=choice, audit_dir=audit_dir)
    rmtree(moved)

    receiver = package.rename(tmp_path / "recipient")
    opened = load_result(receiver)
    assert opened["view"]["audit"]["rows"][subjects[0]]["prediction_support"]["established"] is True
    assert opened["view"]["audit"]["rows"][subjects[1]]["prediction_support"]["established"] is False
    packaged_evidence = read_report_evidence(receiver, subjects=subjects, tables=["audit_metrics"])
    package_index = receiver / INDEX_NAME
    bound_index = package_index.read_bytes()
    package_index.write_bytes((output / INDEX_NAME).read_bytes())
    with pytest.raises(ValueError, match="artifact changed"):
        read_report_evidence(receiver, subjects=subjects, tables=["audit_metrics"])
    with pytest.raises(ValueError, match="artifact changed"):
        read_report_document(receiver, path=("comparison_sha256",))
    package_index.write_bytes(bound_index)
    (receiver / "tables" / "subjects.csv").write_text("unrelated media", encoding="utf-8")
    assert read_report_evidence(receiver, subjects=subjects, tables=["audit_metrics"]) == packaged_evidence
    with pytest.raises(ValueError, match="changed|checksum|SHA"):
        load_result(receiver)
    data = tmp_path / "new.csv"
    data.write_text("x\n1\n2\n", encoding="utf-8")
    result = predict_csv(receiver, data, subject="answer", run_dir=tmp_path / "new-predictions")
    assert np.genfromtxt(result / "predictions.csv", delimiter=",", names=True)["prediction"] == pytest.approx([3., 9.])


def test_finalized_absolute_audit_keeps_unavailable_relative_plan_answer(synthetic_problem, tmp_path):
    import csv

    from ml_platform_symbolic.report_data import build_report_view
    from ml_platform_symbolic.reporting import export_outputs

    study = create_study({
        "problem": synthetic_problem,
        "engineering_tolerance": {"metric": "rmse", "value": 0.01, "unit": "1"},
        "prediction_comparison": {"reference": {"engine": "mean", "seed": 43}, "region": "all",
                                  "metric": "rmse", "minimum_improvement": {"value": 0.1, "unit": "1"}},
        "sources": [{"manual": {"id": "exact", "expression": "2*x*x+1"}}],
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    choice = choose_hypothesis(comparison, run_dir=tmp_path / "choice", candidate_id="exact@manual",
                               reason="Absolute criterion")
    final = finalize_hypothesis(study, choice, run_dir=tmp_path / "final")
    view = build_report_view(comparison, decision_dir=choice, audit_dir=final.artifacts["result_summary"].parent)
    section = next(section for section in view["sections"] if section["id"] == "observation_audit")
    tables = {table["id"]: table for table in section["tables"]}
    [absolute] = [row for row in tables["audit_metrics"]["rows"] if row["subset"] == "all"]
    [relative] = tables["audit_prediction_comparison"]["rows"]
    assert absolute["partition"] == "Final" and absolute["prediction_support"] is True
    assert relative["partition"] == "Audit plan" and relative["status"] == "not_assessable"
    assert relative["reference_id"] is None and relative["n_rows"] is None
    assert relative["source_sha256"] == digest(comparison / "comparison.json")
    assert {part["partition"] for part in view["plots"]["comparison"]["partitions"]} >= {"Final", "Audit plan"}

    output = export_outputs(comparison, output_dir=tmp_path / "published", decision_dir=choice,
                            audit_dir=final.artifacts["result_summary"].parent, figures=False, include_html=False)
    with (output / "tables" / "audit_prediction_comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
        [relative_csv] = csv.DictReader(stream)
    assert relative_csv["partition"] == "Audit plan"
    assert relative_csv["status"] == "not_assessable"
    assert relative_csv["source_sha256"] == relative["source_sha256"]
    relative_txt = (output / "metadata" / "audit_prediction_comparison.txt").read_text(encoding="utf-8")
    assert 'partition: "Audit plan"' in relative_txt and 'status: "not_assessable"' in relative_txt

    from ml_platform_symbolic.hypotheses import Prediction, save_prediction

    bundle = final.artifacts["model_bundle"]
    original = load_prediction(bundle)
    bundle.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Final prediction changed"):
        build_report_view(comparison, decision_dir=choice, audit_dir=final.artifacts["result_summary"].parent)

    different = Prediction.bind(
        {"id": original.record["id"], "kind": "explicit",
         "equation": {"schema_version": 3, "ast": {"const": 99.0}, "parameters": {}}},
        original.schema, original.metadata,
    )
    save_prediction(bundle, different)
    updated = read_json(final.artifacts["result_summary"])
    updated["prediction_sha256"] = digest(bundle)
    write_json(final.artifacts["result_summary"], updated)
    with pytest.raises(ValueError, match="Final prediction differs from the saved adopted subject"):
        build_report_view(comparison, decision_dir=choice, audit_dir=final.artifacts["result_summary"].parent)
