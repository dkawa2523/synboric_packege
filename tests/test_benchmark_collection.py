from copy import deepcopy
import csv
import math
import runpy
from decimal import Decimal
from pathlib import Path

import pytest
from ml_platform_symbolic import prepare_problem
from ml_platform_symbolic import compare_equations, create_study, score_representatives
from ml_platform_symbolic.config import resolve_config as resolve_public_config
from ml_platform_symbolic.data import digest, prepare, read_json, write_json
from ml_platform_symbolic.engines.runner import (
    prepare_discovery_task, run_discovery, run_task_discovery, summarize_discoveries,
)


@pytest.fixture
def collect(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "benchmarks"
    monkeypatch.syspath_prepend(str(directory))
    return runpy.run_path(str(directory / "collect.py"))["collect"]


def test_collection_preserves_plan_and_only_reads_saved_evidence(collect, synthetic_problem, tmp_path):
    run = tmp_path / "calculation"
    synthetic_problem["search"].update(engines=["mean", "e2e", "linear"], seeds=[42])
    refs = prepare(resolve_public_config(synthetic_problem), tmp_path / "shared-preparation")
    prepare_discovery_task(refs, run_dir=run)
    completed = run_task_discovery(run, "mean", 42)
    write_json(run / "container_execution.json", {
        "attempt_failures": {"e2e/42": {"runtime_unavailable": "asset guard"}},
    })
    summarize_discoveries(run)
    blocked = run / "discover/e2e/42/engine_summary.json"
    incomplete = write_json(tmp_path / "incomplete.json", {"Before comparison": {"run": "calculation"}})
    inventory = read_json(collect(incomplete, tmp_path / "pre-comparison") / "summary.json")
    attempts = {row["method"]: row for row in inventory["attempts"]}
    assert all(row["planned"] for row in attempts.values())
    assert attempts["mean"]["status"] == "not_evaluated"
    assert attempts["e2e"]["run_status"] == "blocked" and attempts["linear"]["status"] == "not_run"
    assert len({row["planned_job_sha256"] for row in attempts.values()}) == 3
    other = run_discovery(refs, "mean", 42, tmp_path / "same-settings")
    scheduled_directory = Path(completed["summary"]).parent
    temporary_directory = scheduled_directory.rename(tmp_path / "scheduled-mean")
    Path(other["summary"]).parent.rename(scheduled_directory)
    with pytest.raises(ValueError, match="job differs from the scheduled attempt"):
        collect(incomplete, tmp_path / "wrong-attempt")
    independent = scheduled_directory.rename(tmp_path / "independent-mean") / "engine_summary.json"
    temporary_directory.rename(scheduled_directory)
    foreign = create_study({"prepared_run": refs["run"], "sources": [{"discovery": str(independent)}]},
                           run_dir=tmp_path / "foreign-study")
    compare_equations(foreign, run_dir=tmp_path / "foreign-comparison", by_method=True)
    mismatched = write_json(tmp_path / "mismatched.json", {
        "Different attempt": {"run": "calculation", "comparison": "foreign-comparison"},
    })
    with pytest.raises(ValueError, match="differs from the committed task's published attempts"):
        collect(mismatched, tmp_path / "wrong-study")
    study_plan = {
        "prepared_run": refs["run"], "sources": [{"discovery": str(completed["summary"])}, {"discovery": str(blocked)}],
        "purpose": "local_prediction", "final_history": "known_exposed",
        "regions": {"first": {"x": [2.5, 2.8]}, "overlap": {"x": [2.6, 3.0]}, "empty": {"x": [8, 9]}},
    }
    study = create_study(study_plan, run_dir=run / "study")
    comparison = compare_equations(study, run_dir=run / "comparison", by_method=True)
    representative, = read_json(comparison / "comparison.json")["display_ids"]
    score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison)
    tail = create_study({**study_plan, "scoring": {"primary": "abs_error_p95", "report": ["abs_error_p95"]}},
                        run_dir=tmp_path / "tail-study")
    compare_equations(tail, run_dir=tmp_path / "tail-comparison", by_method=True)

    # The readout can run without the original Final array.
    Path(refs["final"]).unlink()
    plan = write_json(tmp_path / "cases.json", {
        "Renamed comparison": {"run": "calculation", "audit": "audit"},
        "Same split as Selection only": {"run": "calculation", "comparison": "tail-comparison"},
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
    assert row["status"] == "scored" and row["candidate_id"] == representative and row["rmse"] > 0
    assert by_case["Same split as Selection only", "mean"]["status"] == "audit_not_supplied"
    assert by_case["Renamed comparison", "e2e"]["run_status"] == "blocked"
    assert by_case["Renamed comparison", "e2e"]["reason"] == "asset guard"
    assert by_case["Renamed comparison", "linear"]["status"] == "not_run"
    with (result / "attempts.csv").open(newline="", encoding="utf-8") as file:
        attempt_table = list(csv.DictReader(file))
    assert len(attempt_table) == 6
    assert all(row["abs_error_p95"] == "" for row in attempt_table)
    assert {row["audit_role"] for row in attempt_table if row["case"] == "Renamed comparison"} == {audited["audit_role"]}
    with (result / "audit_subsets.csv").open(newline="", encoding="utf-8") as file:
        subsets = list(csv.DictReader(file))
    assert all(row["n_valid"] == row["n_rows"] for row in subsets)
    assert subsets and all(row["abs_error_p95"] == "" for row in subsets)
    regions = {row["subset"]: row for row in subsets if row["scope"] == "regions"}
    assert set(regions) == {"first", "overlap", "empty"}
    assert int(regions["first"]["n_rows"]) + int(regions["overlap"]["n_rows"]) > 12
    assert regions["empty"]["n_rows"] == "0" and regions["empty"]["rmse"] == ""
    assert regions["empty"]["reason"] == "No observations in the frozen region"
    assert regions["overlap"]["audit_history"] == "known_exposed"
    assert audited["audit_region_definitions"]["first"] == {"x": [2.5, 2.8]}

    job = blocked.with_name("job.json")
    job_bytes = job.read_bytes()
    job.unlink()
    with pytest.raises(ValueError):
        collect(plan, tmp_path / "broken-publication")
    job.write_bytes(job_bytes)
    changed = read_json(blocked)
    write_json(blocked, {**changed, "reason": "other run"})
    with pytest.raises(ValueError, match="differs from the frozen study"):
        collect(plan, tmp_path / "changed")
    (run / "state.json").unlink()
    with pytest.raises(ValueError, match="missing its committed plan"):
        collect(plan, tmp_path / "missing-schedule")


def test_unprepared_case_reports_unknown_attempt_count(collect, tmp_path):
    run = tmp_path / "calculation"
    plan = write_json(tmp_path / "cases.json", {"No preparation": {"run": "calculation"}})
    state = run / "container_execution.json"
    write_json(state, {"status": "failed", "phase": "prepare", "error": "bad fixed split"})
    # A leftover file at a conventional path does not bind this failed launch to a preparation.
    write_json(run / "prepare/run.json", {"unowned": True})
    report = read_json(collect(plan, tmp_path / "first") / "summary.json")
    assert report["attempts"] == []
    assert report["cases"][0]["planned_attempts"] is None
    assert report["cases"][0]["execution_reason"] == "bad fixed split"
    write_json(state, {"status": "running", "phase": "prepare"})
    with pytest.raises(ValueError, match="still writing"):
        collect(plan, tmp_path / "second")


@pytest.mark.parametrize("kind", ["values", "values_domain", "equation", "equation_units"])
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
        data[53]["x"] = "2.74999999999999999"
        data[54]["x"] = "2.75"
        data[55]["x"] = "2.75000000000000001"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    refs = prepare_problem(synthetic_problem, run_dir=tmp_path / "shared")
    summary = run_discovery(refs, "mean", 42, run / "discover/mean/42")["summary"]
    scoring = {"primary": "abs_error_p95", "report": ["abs_error_p95", "r2"]}
    study = create_study({"prepared_run": refs["run"], "sources": [{"discovery": summary}],
                          "scoring": scoring, "final_history": "known_exposed"}, run_dir=run / "study")
    comparison = compare_equations(study, run_dir=run / "comparison", by_method=True)
    prepared = read_json(refs["run"])
    reference = {"source_table_sha256": prepared["data_sha256"], "source_split_sha256": prepared["split_sha256"]}
    if kind.startswith("values"):
        values = tmp_path / "values.csv"
        with values.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "answer", "region"])
            writer.writerows((f"r{i}", i, "even" if i % 2 == 0 else "odd") for i in reversed(range(60)))
        if kind == "values_domain":
            reference["domain"] = {"x": [3, 3]}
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
    audit = score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison)
    Path(refs["final"]).unlink()
    score(comparison, audit, option, output)
    readout = read_json(output / "reference.json")
    [answer] = readout["results"]
    [subject] = read_json(audit / "audit.json")["results"]
    assert answer["id"] == subject["id"]
    assert digest(comparison / "comparison.json") == before == readout["comparison_sha256"]
    assert readout["audit_sha256"] == digest(audit / "audit.json")
    with (output / "reference_metrics.csv").open(newline="", encoding="utf-8") as stream:
        reference_rows = list(csv.DictReader(stream))
    assert readout["scoring"] == scoring
    assert len(reference_rows) == len(answer["metrics"])
    for visible, metric in zip(reference_rows, answer["metrics"], strict=True):
        assert visible["error_unit"] == readout["unit"] and "rmse" not in visible and "mae" not in visible
        assert visible["reason"] == (answer.get("reason") or "")
        assert visible["metric_reason"] == (metric["reason"] or "")
        for key in scoring["report"]:
            assert (float(visible[key]) if visible[key] else None) == metric[key]
    if kind.startswith("values"):
        mean = math.fsum(2 * (0.5 + 2.5 * i / 59)**2 + 1 for i in range(36)) / 36
        targets = {None: list(range(48, 60)), "even": list(range(48, 60, 2)), "odd": list(range(49, 60, 2))}
        for row in answer["metrics"]:
            expected = targets[row["region"]]
            if kind == "values_domain":
                expected = [i for i in expected if i == 59]
                assert readout["domain"] == {"bounds": {"x": [3, 3]}, "units": {"x": "1"},
                                             "n_audit_rows": 12, "n_in_domain": 1}

            assert row["n_rows"] == row["n_valid"] == len(expected)
            if expected:
                assert row["rmse"] == pytest.approx(math.sqrt(math.fsum((y - mean)**2 for y in expected) / len(expected)))
                assert row["abs_error_p95"] == pytest.approx(sorted(abs(y - mean) for y in expected)[math.ceil(.95*len(expected))-1])
            else:
                assert row["rmse"] is None
    elif kind == "equation":
        assert answer["equality_status"] == "unknown" and "admissibility" in answer["reason"], answer
        [row] = answer["metrics"]
        assert row["n_rows"] == row["n_valid"] == 12
        assert row["rmse"] == pytest.approx(subject["target_metrics"]["rmse"])
    else:
        from ml_platform_symbolic.formula import read_formula_analysis

        [row] = answer["metrics"]
        fit_mean = math.fsum(float(row["y"]) for row in data[:36]) / 36
        expected = [float(row["x"]) for row in data[48:] if Decimal("2.75") <= Decimal(row["x"]) <= 3]
        assert min(expected) == 2.75 and max(expected) == 3.
        assert row["n_rows"] == row["n_valid"] == len(expected)
        assert row["rmse"] == pytest.approx(math.sqrt(math.fsum((y - fit_mean)**2 for y in expected) / len(expected)))
        report = read_formula_analysis(output / answer["analysis"])[1]
        [pair] = report["equivalence"]
        assert pair["comparison_domain"]["public_domain"] == {"x": [2.75, 3.]}
        assert pair["comparison_domain"]["input_units"] == {"x": "m"}
        assert readout["domain"] == {
            "bounds": {"x": [275, 300]}, "units": {"x": "cm"}, "n_audit_rows": 12, "n_in_domain": len(expected)}
    if kind == "equation_units":
        for field, expected in (("coordinate_role", "roles"), ("quantity_kind", "kinds")):
            invalid = deepcopy(reference)
            if field == "quantity_kind":
                # A known kind must be established on both sides of a reference comparison.
                invalid["schema"]["target"][field] = "separation"
            else:
                invalid["schema"]["target"][field] = "difference"
            with pytest.raises(ValueError, match=expected):
                score(comparison, audit, write_json(tmp_path / (field + ".json"), invalid), tmp_path / field)
            assert not (tmp_path / field).exists()
    option.unlink()
    if kind.startswith("values"):
        values.unlink()
    plan = write_json(tmp_path / "cases.json", {"Reference": {"run": "run", "audit": "audit", "reference": "score"}})
    collected = collect(plan, tmp_path / "collect")
    report = read_json(collected / "summary.json")
    assert report["cases"][0]["planned_attempts"] is None
    assert all(not row["planned"] for row in report["attempts"])
    [rebased] = report["cases"][0]["independent_reference"]["results"]
    if not kind.startswith("values"):
        assert (collected / rebased["analysis"]).resolve() == (output / answer["analysis"]).resolve()
        assert {**rebased, "analysis": answer["analysis"]} == answer
    else:
        assert rebased == answer
    if kind == "values_domain":
        bad_scope = deepcopy(readout)
        bad_scope["domain"]["bounds"]["x"] = [0, 3]
        write_json(output / "reference.json", bad_scope)
        with pytest.raises(ValueError, match="domain or quantity differs"):
            collect(plan, tmp_path / "changed-domain")
    answer["metrics"][0]["rmse"] = 9999.
    write_json(output / "reference.json", readout)
    with pytest.raises(ValueError, match="reference metrics differ from the saved observations"):
        collect(plan, tmp_path / "changed-score")
