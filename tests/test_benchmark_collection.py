from problem_fixtures import public_study_input
import csv
import runpy
from pathlib import Path

import pytest
from ml_platform_symbolic import compare_equations, create_study, score_representatives
from ml_platform_symbolic.config import _resolve_config as resolve_config
from ml_platform_symbolic.data import prepare, read_json, write_json
from ml_platform_symbolic.engines.runner import _finalize_discovery, discovery_job, run_discovery


@pytest.fixture
def collect(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "benchmarks"
    monkeypatch.syspath_prepend(str(directory))
    return runpy.run_path(str(directory / "collect.py"))["collect"]


def test_collection_preserves_plan_and_only_reads_saved_evidence(collect, synthetic_config, tmp_path):
    run = tmp_path / "calculation"
    synthetic_config["search"].update(engines=["mean", "e2e", "linear"], seeds=[42])
    refs = prepare(resolve_config(synthetic_config), run / "prepare")
    provenance = read_json(refs["run"])
    completed = run_discovery(refs, "mean", 42, run / "discover/mean/42")
    blocked_job = discovery_job(refs, provenance, "e2e", 42)
    blocked_path = write_json(run / "discover/e2e/42/job.json", blocked_job)
    blocked_result = _finalize_discovery({
        "engine": "e2e", "seed": 42, "status": "blocked", "native_execution_status": "not_started",
        "reason": "asset guard", "exported_candidates": 0,
    }, blocked_path, blocked_job)
    blocked = Path(blocked_result["summary"])
    write_json(run / "discovery_results.json", {
        "results": [{**read_json(completed["summary"]), "summary_path": "old mount"},
                    read_json(blocked), {"engine": "linear", "seed": 42, "status": "not_run"}],
    })
    study = create_study(public_study_input({
        "prepared_run": refs["run"], "sources": [{"discovery": str(completed["summary"])}, {"discovery": str(blocked)}],
        "purpose": "local_prediction", "final_history": "known_exposed",
        "regions": {"first": {"x": [2.5, 2.8]}, "overlap": {"x": [2.6, 3.0]}, "empty": {"x": [8, 9]}},
    }), run_dir=run / "study")
    comparison = compare_equations(study, run_dir=run / "comparison", by_method=True)
    score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison)

    # The readout can run without the original Final array.
    (run / "prepare/final.npz").unlink()
    plan = write_json(tmp_path / "cases.json", {
        "Renamed comparison": {"run": "calculation", "audit": "audit"},
        "Same split as Selection only": {"run": "calculation"},
    })
    result = collect(plan, tmp_path / "readout")
    report = read_json(result / "summary.json")
    assert len(report["attempts"]) == 6
    audited, unscored = report["cases"]
    assert audited["data_sha256"] == unscored["data_sha256"] and audited["split_sha256"] == unscored["split_sha256"]
    assert audited["audit_partition"] == "Final" and audited["audit_history"] == "known_exposed"
    assert unscored["audit_partition"] is None
    by_case = {(row["case"], row["method"]): row for row in report["attempts"]}
    row = by_case["Renamed comparison", "mean"]
    assert row["status"] == "scored" and row["candidate_id"] == "mean/42/0@native" and row["rmse"] > 0
    assert by_case["Same split as Selection only", "mean"]["status"] == "representative_unscored"
    assert by_case["Renamed comparison", "e2e"]["run_status"] == "blocked"
    assert by_case["Renamed comparison", "e2e"]["reason"] == "asset guard"
    assert by_case["Renamed comparison", "linear"]["status"] == "not_run"
    with (result / "attempts.csv").open(newline="", encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 6
    with (result / "audit_subsets.csv").open(newline="", encoding="utf-8") as file:
        regions = {row["subset"]: row for row in csv.DictReader(file) if row["scope"] == "regions"}
    assert set(regions) == {"first", "overlap", "empty"}
    assert int(regions["first"]["n_rows"]) + int(regions["overlap"]["n_rows"]) > 12
    assert regions["empty"]["n_rows"] == "0" and regions["empty"]["rmse"] == ""
    assert regions["empty"]["reason"] == "No observations in the frozen region"
    assert regions["overlap"]["audit_history"] == "known_exposed"
    assert audited["audit_region_definitions"]["first"] == {"x": [2.5, 2.8]}

    changed = read_json(blocked)
    write_json(blocked, {**changed, "reason": "other run"})
    with pytest.raises(ValueError, match="differs from the frozen study"):
        collect(plan, tmp_path / "changed")


def test_unprepared_case_reports_unknown_attempt_count(collect, tmp_path):
    run = tmp_path / "calculation"
    plan = write_json(tmp_path / "cases.json", {"No preparation": {"run": "calculation"}})
    state = run / "container_execution.json"
    write_json(state, {"status": "failed", "phase": "prepare", "error": "bad fixed split"})
    report = read_json(collect(plan, tmp_path / "first") / "summary.json")
    assert report["attempts"] == []
    assert report["cases"][0]["planned_attempts"] is None
    assert report["cases"][0]["execution_reason"] == "bad fixed split"
    write_json(state, {"status": "running", "phase": "prepare"})
    with pytest.raises(ValueError, match="still writing"):
        collect(plan, tmp_path / "second")
