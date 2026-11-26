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
        ("wrong_interval", "No matching rational interval evidence"),
        ("out_of_scope", "out_of_scope"),
        ("unsafe", "unsafe"),
        ("unknown", "unknown"),
        ("refuted_monotonicity", "monotonicity"),
        ("wrong_subject", "No matching rational interval evidence"),
        ("changed_file", "analysis changed"),
        ("changed_embedding", "analysis changed"),
    ],
)
def test_required_interval_binds_adoption_to_matching_saved_proof(synthetic_problem, tmp_path, case, reason):
    synthetic_problem["data"]["domain"] = {"x": [0, 3]}
    request = {"column": "x", "unit": "1", "interval": [0.5, 4 if case == "out_of_scope" else 2]}
    if case != "safe_without_monotonicity":
        request["monotonicity"] = "nonincreasing" if case == "refuted_monotonicity" else "nondecreasing"
    expression = "(x-1.113)/(x-1.113)*(2*x*x+1)" if case == "unsafe" else "2*x*x+1"
    study = create_study({
        "problem": synthetic_problem, "engineering_tolerance": {"value": 0.1, "unit": canonical_unit(synthetic_problem["data"]["units"][synthetic_problem["data"]["target_column"]])},
        "required_analyses": ["interpretation"], "required_rational_interval": request,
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
    if case == "unknown":
        proof["status"] = "unknown"
        write_json(path, result)
    elif case == "wrong_subject":
        proof["subject"]["view"] = "residual"
        write_json(path, result)
    if case in {"unknown", "wrong_subject"}:
        # An unsealed edit is corruption. A sealed negative-evidence fixture
        # instead exercises the adoption decision without inventing support.
        with pytest.raises(ValueError, match="checksum"):
            compare_equations(study, run_dir=tmp_path / "corrupt-analysis", evaluations=[analysis])
        manifest = read_json(analysis / "manifest.json")
        manifest["files"]["result.json"] = digest(path)
        write_json(analysis / "manifest.json", manifest)
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[analysis])
    if case == "changed_file":
        write_json(path, {**result, "outcome": "partial"})
    elif case == "changed_embedding":
        path_comparison = comparison / "comparison.json"
        altered = read_json(path_comparison)
        altered["analyses"][0]["result"]["results"][0]["rational_interval"][0]["scope"] = "Altered evidence"
        write_json(path_comparison, altered)
    chosen = choose_hypothesis(
        comparison, run_dir=tmp_path / "choose", candidate_id=candidate["id"], reason="Declared input slice",
    )
    decision = read_json(chosen / "decision.json")
    assert decision["criteria"]["required_rational_interval"] == request
    support = decision["rational_interval_support"]
    if reason:
        assert decision["status"] == "defer" and not support["established"]
        assert reason in support["reason"] and decision["missing_support"] == [support["reason"]]
    else:
        assert decision["status"] == "adopt" and support["established"]
        assert support["proof"]["subject"] == decision["subject"]
        assert support["analysis_sha256"] == digest(path)
        write_json(path, {**result, "message": "Later edit"})
        with pytest.raises(ValueError, match="lacks its frozen rational interval evidence"):
            finalize_hypothesis(study, chosen, run_dir=tmp_path / "final")
        assert not list(tmp_path.rglob("final_access.json"))


def test_audit_seal_binds_reported_values_history_and_role(synthetic_problem, tmp_path):
    study = create_study({
        "problem": synthetic_problem, "final_history": "known_exposed",
        "sources": [{"manual": {"id": "sensor", "expression": "2*x*x+1"}}],
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    output = score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison)
    audit_path = output / "audit.json"
    audit, pool = load_audit(output)
    assert pool["audit_result_schema"] == 1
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

    Path(read_json(study / "resolved.json")["prepared"]["final"]).unlink()
    assert load_audit(output)[0] == audit


def test_finalize_owns_one_selected_audit_and_displays_only_saved_evidence(synthetic_problem, tmp_path, monkeypatch):
    import pandas as pd
    from ml_platform_symbolic import data, selection
    from ml_platform_symbolic.report_data import build_report_view

    synthetic_problem['requirements']['allowed_operators'] = ["add", "sub", "mul", "sqrt"]
    table = Path(synthetic_problem["data"]["local_path"])
    pd.read_csv(table).assign(regime="routine").to_csv(table, index=False)
    study = create_study({
        "problem": synthetic_problem, "engineering_tolerance": {"value": .01, "unit": canonical_unit(synthetic_problem["data"]["units"][synthetic_problem["data"]["target_column"]])},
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
    claim, load = selection._final_access_role, data.load_prepared
    claims, final_reads = [], []

    def record_claim(*args, **kwargs):
        claims.append(kwargs)
        return claim(*args, **kwargs)

    def record_load(refs, provenance, partition, **kwargs):
        if partition == "final":
            final_reads.append(refs[partition])
        return load(refs, provenance, partition, **kwargs)

    monkeypatch.setattr(selection, "_final_access_role", record_claim)
    monkeypatch.setattr(data, "load_prepared", record_load)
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
        "problem": synthetic_problem, "engineering_tolerance": {"value": .01, "unit": canonical_unit(synthetic_problem["data"]["units"][synthetic_problem["data"]["target_column"]])},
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
    assert not list(tmp_path.rglob("final_access.json"))
    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    np.testing.assert_allclose(load_prediction(result.artifacts["model_bundle"]).predict(frame), frame.y)
