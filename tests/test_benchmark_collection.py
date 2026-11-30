import csv
import math
import runpy
from pathlib import Path

import pytest
from ml_platform_symbolic import prepare_problem
from ml_platform_symbolic import compare_equations, create_study, score_representatives
from ml_platform_symbolic.config import resolve_config as resolve_public_config
from ml_platform_symbolic.data import digest, prepare, read_json, write_json
from ml_platform_symbolic.engines.runner import _finalize_discovery, discovery_job, run_discovery


@pytest.fixture
def collect(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "benchmarks"
    monkeypatch.syspath_prepend(str(directory))
    return runpy.run_path(str(directory / "collect.py"))["collect"]


def test_collection_preserves_plan_and_only_reads_saved_evidence(collect, synthetic_problem, tmp_path):
    run = tmp_path / "calculation"
    synthetic_problem["search"].update(engines=["mean", "e2e", "linear"], seeds=[42])
    refs = prepare(resolve_public_config(synthetic_problem), tmp_path / "shared-preparation")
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
    study = create_study({
        "prepared_run": refs["run"], "sources": [{"discovery": str(completed["summary"])}, {"discovery": str(blocked)}],
        "purpose": "local_prediction", "final_history": "known_exposed",
        "regions": {"first": {"x": [2.5, 2.8]}, "overlap": {"x": [2.6, 3.0]}, "empty": {"x": [8, 9]}},
    }, run_dir=run / "study")
    comparison = compare_equations(study, run_dir=run / "comparison", by_method=True)
    score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison)

    # The readout can run without the original Final array.
    Path(refs["final"]).unlink()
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
    assert row["status"] == "scored" and row["candidate_id"] == f"mean/42/0~{row['attempt_id'][:16]}@native" and row["rmse"] > 0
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


@pytest.mark.parametrize("kind", ["values", "equation", "equation_units"])
def test_independent_reference_scores_only_the_fixed_representative(collect, synthetic_problem, tmp_path, kind):
    script = Path(__file__).resolve().parents[1] / "benchmarks/score.py"
    score = runpy.run_path(str(script))["main"]
    run = tmp_path / "run"
    synthetic_problem["search"]["engines"] = ["mean"]
    if kind == "equation_units":
        synthetic_problem["data"]["units"] = {"x": "m", "y": "m"}
        path = Path(synthetic_problem["data"]["local_path"])
        with path.open(newline="", encoding="utf-8") as stream:
            data = list(csv.DictReader(stream))
        data[54]["x"] = "2.75"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    refs = prepare_problem(synthetic_problem, run_dir=tmp_path / "shared")
    summary = run_discovery(refs, "mean", 42, run / "discover/mean/42")["summary"]
    study = create_study({"prepared_run": refs["run"], "sources": [{"discovery": summary}],
                          "final_history": "known_exposed"}, run_dir=run / "study")
    comparison = compare_equations(study, run_dir=run / "comparison", by_method=True)
    prepared = read_json(refs["run"])
    reference = {"source_table_sha256": prepared["data_sha256"], "source_split_sha256": prepared["split_sha256"]}
    if kind == "values":
        values = tmp_path / "values.csv"
        with values.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "answer", "region"])
            writer.writerows((f"r{i}", i, "even" if i % 2 == 0 else "odd") for i in reversed(range(60)))
        reference["values"] = {"table": values.name, "column": "answer", "region_column": "region",
                               "unit": "1", "sha256": digest(values)}
    elif kind == "equation":
        reference.update(equation="2*x*x+1", domain={"x": [0.5, 3.]},
                         schema={"variables": [{"id": "x0", "column": "x", "unit": "1"}],
                                 "target": {"column": "y", "unit": "1"}})
    else:
        reference.update(equation="x", domain={"x": [275, 300]},
                         schema={"variables": [{"id": "x0", "column": "x", "unit": "cm"}],
                                 "target": {"column": "y", "unit": "cm"}})
    before = digest(comparison / "comparison.json")
    option = write_json(tmp_path / "reference.json", reference)
    output = tmp_path / "score"
    score(comparison, output, reference=option)
    readout = read_json(output / "summary.json")
    [answer] = readout["independent_reference"]["results"]
    [subject] = readout["attempts"]
    assert answer["id"] == subject["candidate_id"]
    assert digest(comparison / "comparison.json") == before and readout["selection_changed"] is False
    assert readout["final_accessed"] is True and (output / "reference_metrics.csv").is_file()
    if kind == "values":
        mean = math.fsum(2 * (0.5 + 2.5 * i / 59)**2 + 1 for i in range(36)) / 36
        targets = {None: list(range(48, 60)), "even": list(range(48, 60, 2)), "odd": list(range(49, 60, 2))}
        for row in answer["metrics"]:
            expected = targets[row["region"]]
            assert row["n_rows"] == row["n_valid"] == len(expected)
            assert row["rmse"] == pytest.approx(math.sqrt(math.fsum((y - mean)**2 for y in expected) / len(expected)))
    elif kind == "equation":
        assert answer["equality_status"] == "unknown" and "admissibility" in answer["reason"], answer
        [row] = answer["metrics"]
        assert row["n_rows"] == row["n_valid"] == 12
        assert row["rmse"] == pytest.approx(subject["rmse"])
    else:
        from ml_platform_symbolic.formula import read_formula_analysis

        [row] = answer["metrics"]
        fit_mean = math.fsum(float(row["y"]) for row in data[:36]) / 36
        expected = [float(row["x"]) for row in data[48:] if 2.75 <= float(row["x"]) <= 3.]
        assert min(expected) == 2.75 and max(expected) == 3.
        assert row["n_rows"] == row["n_valid"] == len(expected)
        assert row["rmse"] == pytest.approx(math.sqrt(math.fsum((y - fit_mean)**2 for y in expected) / len(expected)))
        report = read_formula_analysis(output / answer["analysis"])[1]
        [pair] = report["equivalence"]
        assert pair["comparison_domain"]["public_domain"] == {"x": [2.75, 3.]}
        assert pair["comparison_domain"]["input_units"] == {"x": "m"}
        assert readout["independent_reference"]["domain"] == {
            "bounds": {"x": [275, 300]}, "units": {"x": "cm"}, "n_audit_rows": 12, "n_in_domain": len(expected)}
    option.unlink()
    if kind == "values":
        values.unlink()
    Path(refs["final"]).unlink()
    plan = write_json(tmp_path / "cases.json", {"Reference": {"run": "run", "score": "score"}})
    collected = collect(plan, tmp_path / "collect")
    [rebased] = read_json(collected / "summary.json")["cases"][0]["independent_reference"]["results"]
    if kind != "values":
        assert (collected / rebased["analysis"]).resolve() == (output / answer["analysis"]).resolve()
        assert {**rebased, "analysis": answer["analysis"]} == answer
    else:
        assert rebased == answer
    answer["metrics"][0]["rmse"] = 9999.
    write_json(output / "summary.json", readout)
    with pytest.raises(ValueError, match="reference metrics differ from the saved observations"):
        collect(plan, tmp_path / "changed-score")
