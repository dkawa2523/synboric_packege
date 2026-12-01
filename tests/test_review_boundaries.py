"""Regressions for observed export, status and failed-execution provenance defects."""
import json
import shutil
import signal
import subprocess
import sys
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import freeze_discovery_comparison, publish_discovery_comparison
from ml_platform_symbolic.config import resolve_config
from ml_platform_symbolic.data import digest, prepare, read_json, write_json
from ml_platform_symbolic.engines.base import DiscoveryRequest, checked_candidate
from ml_platform_symbolic.engines.runner import _finalize_discovery, prepare_discovery_task, run_task_discovery, summarize_discoveries
from ml_platform_symbolic.report_storage import read_report_document


@pytest.mark.parametrize("facts,expected", [
    ({"runtime_unavailable": "No image"}, ("blocked", "not_started", None)),
    ({"container_exit": {"status": "exited", "running": False, "oom_killed": True, "exit_code": 137},
      "container_returncode": 137}, ("failed", "interrupted", "container_oom_kill")),
    ({"container_exit": {"status": "exited", "running": False, "oom_killed": False, "exit_code": 137},
      "container_returncode": 137}, ("failed", "unknown", "container_exit")),
    ({"storage_error": {"capacity_stop": {"boundary": "before"}}}, ("failed", "not_started", "storage_capacity")),
    ({"storage_error": {"capacity_stop": {"boundary": "during"}}}, ("failed", "unknown", "storage_capacity")),
])
def test_transport_facts_do_not_invent_native_execution(facts, expected):
    from ml_platform_symbolic.engines.runner import container_failure

    before = json.dumps(facts, sort_keys=True)
    summary = container_failure(facts)
    assert (summary["status"], summary["native_execution_status"], summary.get("termination_reason")) == expected
    assert json.dumps(facts, sort_keys=True) == before


def test_published_trial_moves_with_its_native_files_and_bounded_pool(synthetic_problem, tmp_path, monkeypatch):
    from ml_platform_symbolic.engines import dictionary, runner
    from ml_platform_symbolic.engines.base import Candidate, DiscoveryContext
    from ml_platform_symbolic.engines.progress import load_progress, save_progress
    from ml_platform_symbolic.profile_evidence import read_discovery_publication

    synthetic_problem["search"].update(engines=["linear"], candidate_pool_policy="pareto_diverse", max_export_candidates=1)
    refs = prepare(resolve_config(synthetic_problem), tmp_path / "prepared")
    source = tmp_path / "original"
    directory = source / "discover/linear/42"
    state = prepare_discovery_task(refs, run_dir=source)
    job = read_json(source / state["jobs"]["linear/42"]["file"])
    job_path = write_json(directory / "job.json", job)
    request = runner.discovery_request(job, record_use=False)
    result = dictionary.discover(request, DiscoveryContext(directory, provenance={"engine": "linear"}))
    returned = [entry["native"] for entry in result.summary["native_outputs"]]
    result.native_artifacts = {"design": write_json(directory / "native/design.json", returned)}
    result.status = "failed"
    with pytest.raises(ValueError, match="requires an ok or partial"):
        runner._persist_result(result, job_path, job, request, {})
    with pytest.raises(ValueError, match="requires an ok or partial"):
        save_progress(job_path, result, {}, request._probe_tables)
    assert not (directory / "candidates.jsonl").exists() and not (directory / "completed_progress.json").exists()
    result.status = "ok"
    job_bytes, expected_job = job_path.read_bytes(), digest(job_path)
    save_progress(job_path, result, {}, request._probe_tables, expected_job)
    progress_path = directory / "completed_progress.json"
    saved_progress = progress_path.read_bytes()
    write_json(job_path, {**job, "attempt_id": "e" * 32})
    with pytest.raises(ValueError, match="Checkpoint discovery job checksum mismatch"):
        save_progress(job_path, result, {}, request._probe_tables, expected_job)
    assert progress_path.read_bytes() == saved_progress
    with pytest.raises(ValueError, match="identity/checksum mismatch"):
        load_progress(job_path, job["variables"], expected_job_sha256=expected_job)
    job_path.write_bytes(job_bytes)
    completed = runner._persist_result(result, job_path, job, request, {})
    private = write_json(directory / "worker_result.json", completed)
    with pytest.raises(ValueError, match="engine_summary.json"):
        read_discovery_publication(private)
    runner._finalize_discovery(completed, job_path, job)
    assert not private.exists()

    moved = source.rename(tmp_path / "relocated")
    trial = moved / "discover/linear/42"
    path = trial / "engine_summary.json"
    with monkeypatch.context() as observed:
        observed.setattr(Candidate, "__init__", lambda *a, **kw: pytest.fail("Metadata-only read decoded candidates"))
        inspection = read_discovery_publication(path)
    assert inspection["candidates"] is None
    assert {Path(member).relative_to(trial).as_posix() for member in inspection["bindings"]} == {
        "engine_summary.json", "job.json", "candidates.jsonl", "portable_candidates.jsonl", "native/design.json",
    }
    decoded = read_discovery_publication(path, load_candidates=True)
    assert len(decoded["candidates"]) == 1 and completed["candidate_pool"]["emitted"] == 2
    artifact = trial / completed["native_artifacts"]["design"]
    assert read_json(artifact) == returned
    write_json(artifact, returned[:-1])
    for decode in (False, True):
        with pytest.raises(ValueError, match="Native artifact design checksum mismatch"):
            read_discovery_publication(path, load_candidates=decode)
    with pytest.raises(ValueError, match="Native artifact design checksum mismatch"):
        runner.discovery_records(moved)


def test_task_rejects_another_valid_attempt_but_study_compares_both(synthetic_problem, tmp_path, monkeypatch):
    from ml_platform_symbolic import compare_equations, create_study, prepare_problem
    from ml_platform_symbolic.engines import runner
    from ml_platform_symbolic.equation_evaluation import load_study
    from ml_platform_symbolic.profile_evidence import read_discovery_publication

    synthetic_problem["search"].update(engines=["linear"], seeds=[42])
    prepared = prepare_problem(synthetic_problem, run_dir=tmp_path / "observations")
    assert read_json(prepared["review"])["prepared_sha256"] == digest(prepared["run"])
    assert read_json(prepared["study_plan"]) == {
        "purpose": "local_prediction", "question": "Compare equations on fixed Selection rows."}
    assert digest(prepared["study_plan"]) == read_json(prepared["run"])["preparation"]["study_plan_sha256"]
    assert "review_sha256" not in read_json(prepared["run"]).get("preparation", {})
    roots = [tmp_path / name for name in ("first", "second")]
    sources, jobs = [], []
    for root in roots:
        with pytest.raises(ValueError, match="missing its committed plan"):
            runner.discovery_records(root)
        state = prepare_discovery_task(prepared, run_dir=root)
        assert "study_plan" not in state
        reference = runner.task_job_reference(root, state, "linear", 42)
        output = root / "discover/linear/42"
        assert not output.exists()
        _, inventory = runner.discovery_records(root)
        waiting, = inventory["linear"]
        assert waiting["status"] == "not_run" and "summary_path" not in waiting
        assert root / waiting["planned_job"] == reference[0]
        assert waiting["planned_job_sha256"] == digest(reference[0])
        assert waiting["planned_attempt_id"] == read_json(reference[0])["attempt_id"]
        # Launching the committed attempt must not create another job or run its static review again in the parent.
        with monkeypatch.context() as committed:
            committed.setattr(runner, "discovery_job", lambda *args, **kwargs: pytest.fail("job rebuilt after planning"))
            result = run_task_discovery(root, "linear", 42)
        source = read_discovery_publication(result["summary"], expected_job_sha256=reference[1])
        with monkeypatch.context() as metadata:
            metadata.setattr(np, "load", lambda *args, **kwargs: pytest.fail("Task inventory opened observation arrays"))
            _, saved = runner.discovery_records(root, expected_prepared_sha256=digest(prepared["run"]),
                                                 expected_summary_hashes={result["summary"]: source["summary_sha256"]})
        assert saved["linear"][0]["summary_sha256"] == source["summary_sha256"]
        assert source["job_sha256"] == digest(output / "job.json")
        assert (output / "job.json").read_bytes() == reference[0].read_bytes()
        assert source["summary"]["native_execution_status"] == "completed"
        assert source["summary"]["wall_seconds"] > 0
        sources.append({"discovery": result["summary"]})
        jobs.append(source["job"])
    assert jobs[0]["preflight"] == jobs[1]["preflight"]
    assert jobs[0]["attempt_id"] != jobs[1]["attempt_id"]
    explicit = create_study({"prepared_run": prepared["run"], "sources": sources}, run_dir=tmp_path / "study")
    _, records, rows, _ = load_study(explicit)
    attempts = {record["origin"]["attempt_id"] for record in records}
    assert attempts == {digest(source["discovery"]) for source in sources}
    assert all(row["metrics"]["selection"]["rmse"] is not None for row in rows)
    # A valid independent publication is importable by name; directory placement never creates a schedule.
    unscheduled = tmp_path / "unscheduled"
    shutil.copytree(Path(sources[0]["discovery"]).parent, unscheduled / "discover/linear/42")
    with pytest.raises(ValueError, match="missing its committed plan"):
        freeze_discovery_comparison(unscheduled)
    compared = compare_equations(explicit, by_method=True, run_dir=tmp_path / "comparison")
    assert len(read_json(compared / "comparison.json")["display_ids"]) == 2
    first_dir = Path(sources[0]["discovery"]).parent
    # Keeping the UUID and rebinding a locally coherent summary cannot change the task's reviewed bytes.
    first_job, first_summary = first_dir / "job.json", first_dir / "engine_summary.json"
    job_bytes, summary_bytes = first_job.read_bytes(), first_summary.read_bytes()
    write_json(first_job, {**jobs[0], "max_export_candidates": jobs[0]["max_export_candidates"] + 1})
    write_json(first_summary, {**read_json(first_summary), "job_sha256": digest(first_job)})
    with pytest.raises(ValueError, match="differs from the scheduled attempt"):
        freeze_discovery_comparison(roots[0])
    first_job.write_bytes(job_bytes)
    first_summary.write_bytes(summary_bytes)
    first_dir.rename(tmp_path / "original-first")
    shutil.copytree(Path(sources[1]["discovery"]).parent, first_dir)
    with pytest.raises(ValueError, match="differs from the scheduled attempt"):
        freeze_discovery_comparison(roots[0])
    assert not (roots[0] / "comparison").exists()


def test_nested_reciprocal_boundary_is_not_accepted_from_train_only_check():
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    equation = {
        "schema_version": 3,
        "ast": {"op": "tanh", "args": [{"op": "div", "args": [{"const": 1}, {"var": "x0"}]}]},
        "parameters": {},
    }
    request = DiscoveryRequest(
        np.array([[1.0], [2.0], [3.0]]), np.ones(3), np.arange(3), variables, {"unit": "1"}, ["div", "tanh"], {}, 42, {}
    )
    with pytest.raises(ValueError, match="IEEE"):
        checked_candidate(0, equation, request, lambda X: np.tanh(1 / X[:, 0]))


@pytest.mark.parametrize("extension", ["json", "yaml"])
def test_task_and_explicit_study_use_the_same_authored_selection_boundary(synthetic_problem, tmp_path, extension):
    from decimal import Decimal

    from ml_platform_symbolic import create_study, prepare_problem
    from ml_platform_symbolic.equation_evaluation import load_study

    table = Path(synthetic_problem["data"]["local_path"])
    frame = pd.read_csv(table)
    frame.loc[frame.sample_id == "r36", ["x", "y"]] = [1, 3]
    frame.to_csv(table, index=False)
    synthetic_problem["search"]["engines"] = ["linear"]
    bound = "1.00000000000000001"
    plan = tmp_path / f"policy.{extension}"
    region = '{"near":{"x":[' + bound + ',2.5]}}'
    plan.write_text('{"regions":' + region + '}' if extension == "json"
                    else f"regions:\n  near:\n    x: [{bound}, 2.5]\n", encoding="utf-8")
    refs = prepare_problem(synthetic_problem, run_dir=tmp_path / "prepared", study_plan=plan)
    task = tmp_path / "task"
    prepare_discovery_task(refs, run_dir=task)
    result = run_task_discovery(task, "linear", 42)
    freeze_discovery_comparison(task)
    # Construct the independent user's JSON without first projecting their endpoint to a float.
    explicit = tmp_path / "explicit.json"
    sources = json.dumps([{"discovery": result["summary"]}])
    explicit.write_text('{"prepared_run":' + json.dumps(refs["run"]) + ',"sources":' + sources
                        + ',"regions":' + region + '}', encoding="utf-8")
    other = create_study(explicit, run_dir=tmp_path / "explicit-study")
    scores = []
    for directory in (task / "study", other):
        context, _, rows, arrays = load_study(directory)
        assert context["regions"]["near"]["x"][0] == bound
        ids = list(arrays["selection_ids"])
        keep = [i for i, identity in enumerate(ids) if identity != "r36"]
        assert len(keep) == 11
        for i, row in enumerate(rows):
            metric = row["regions"]["near"]
            assert metric["n_rows"] == 11
            differences = arrays[f"c{i}_selection_prediction"][keep] - arrays["selection_y"][keep]
            assert metric["rmse"] == pytest.approx(np.sqrt(np.mean(differences**2)))
        scores.append([row["regions"]["near"] for row in rows])
    assert scores[0] == scores[1]
    for path in (refs["study_plan"], task / "study/request.json", other / "request.json"):
        assert read_json(path, parse_float=Decimal)["regions"]["near"]["x"][0] == Decimal(bound)
    genuine = digest(task / "comparison/comparison.json")
    assert digest(freeze_discovery_comparison(task) / "comparison.json") == genuine
    # Resume before a comparison exists. Both Studies have the same jobs, candidates, observations and projected bounds.
    (task / "comparison").rename(tmp_path / "genuine-comparison")
    (task / "comparison_summary.json").rename(tmp_path / "genuine-summary.json")
    original_study = (task / "study").rename(tmp_path / "genuine-study")
    independent_request = tmp_path / "different-bound.json"
    independent_request.write_text((original_study / "request.json").read_text(encoding="utf-8").replace(bound, "1.0"),
                                   encoding="utf-8")
    foreign = create_study(independent_request, run_dir=task / "study")
    assert all(row["regions"]["near"]["n_rows"] == 12 for row in load_study(foreign)[2])
    with pytest.raises(ValueError, match="Saved Study belongs to a different discovery comparison"):
        freeze_discovery_comparison(task)
    assert not (task / "comparison").exists()


@pytest.mark.parametrize("status", ["timeout", "ok"])
def test_all_failed_and_successful_ineligible_have_distinct_saved_status(synthetic_problem, tmp_path, status):
    cfg = resolve_config(synthetic_problem)
    cfg["search"]["allow_partial_engines"] = True
    cfg["constraints"]["allowed_variables"] = []
    root = tmp_path / "case"
    refs = prepare(cfg, root / "prepare")
    directory = root / "discover/dictionary/42"
    directory.mkdir(parents=True)
    state = prepare_discovery_task(refs, run_dir=root)
    job = read_json(root / state["jobs"]["dictionary/42"]["file"])
    job_path = write_json(directory / "job.json", job)
    # An ineligible formal candidate with valid standalone finite-point evidence.
    publication = {}
    if status == "ok":
        from ml_platform_symbolic.engines.base import DiscoveryResult
        from ml_platform_symbolic.engines.runner import _persist_result, discovery_request

        request = discovery_request(job, record_use=False)
        equation = {"schema_version": 3, "ast": {"var": "x0"}, "parameters": {}}
        candidate = checked_candidate(0, equation, request, lambda X: X[:, 0], origin="constructed")
        publication = _persist_result(DiscoveryResult([candidate], "ok", {}), job_path, job,
                                      request, {})
    _finalize_discovery(
        {
            **publication,
            "engine": "dictionary",
            "seed": 42,
            "status": status,
            "native_execution_status": "completed" if status == "ok" else "interrupted",
            "portable_status": "candidates" if status == "ok" else "unavailable",
            "reason": "Hard wall limit" if status == "timeout" else None,
            "wall_seconds": 7,
            "exported_candidates": 1 if status == "ok" else 0,
        },
        job_path, job,
    )
    summarize_discoveries(root)
    table = pd.read_csv(root / 'discovery_results.csv').set_index('engine')
    assert table.loc['dictionary', 'status'] == status
    assert table.loc['dictionary', 'wall_seconds'] == 7
    assert not (root / 'finalize').exists()
    # The standard readout also retains failures rather than silently losing the method.
    from ml_platform_symbolic import compare_equations, create_study, export_outputs

    study = create_study(
        {"prepared_run": refs["run"], "sources": [{"discovery": str(directory / "engine_summary.json")}]},
        run_dir=root / "study",
    )
    comparison = compare_equations(study, run_dir=root / "comparison")
    output = export_outputs(comparison, output_dir=root / "output", figures=False)
    reported = pd.read_csv(output / "tables/subjects.csv")
    assert len(reported) == 1
    assert reported.loc[0, "run_status"] == status
    assert reported.loc[0, "run_wall_seconds"] == 7
    assert not reported.loc[0, "eligible"]
    if status == "timeout":
        scores = pd.read_csv(output / "tables/observation_summary.csv")
        assert scores["rmse"].isna().all()
        assert reported.loc[0, "kind"] == "native_result"
        [equation] = read_json(output / "metadata/equations.json")
        retained = equation["native_result"]["retained_native_record"]
        assert retained == read_json(directory / "engine_summary.json")
        assert retained["status"] == "timeout" and retained["wall_seconds"] == 7
        assert retained["reason"] == "Hard wall limit"
        from ml_platform_symbolic import export_result, load_result

        package = export_result(comparison, run_dir=root / "handoff", subjects={"attempt": equation["candidate_id"]},
                                figures=False)
        received = load_result(package)
        assert received["records"]["attempt"]["origin"]["summary"] == retained
        assert not received["predictions"]
        assert equation["native_result"]["native_output_id"] is None
        assert equation["native_result"]["prediction_status"] == "unavailable"
        assert equation["equation"] is None


@pytest.mark.parametrize(
    "counters, killed, timed_out, termination",
    [
        ((2, 3), True, False, "cgroup_oom_kill"),
        ((2, 2), True, False, "native_failure"),
        ((None, None), True, False, "native_failure"),
        ((2, 3), False, False, "native_failure"),
        ((2, 3), True, True, "hard_wall_limit"),
    ],
)
def test_discovery_stop_uses_exit_and_local_oom_evidence(
    synthetic_problem, tmp_path, monkeypatch, counters, killed, timed_out, termination
):
    from ml_platform_symbolic.engines import runner

    cfg = resolve_config(synthetic_problem)
    cfg["search"]["allow_partial_engines"] = True
    refs = prepare(cfg, tmp_path / "prepare")
    readings = iter(counters)

    class Process:
        returncode = -int(getattr(signal, "SIGKILL", 9)) if killed else 1

        def wait(self, timeout):
            if timed_out:
                raise subprocess.TimeoutExpired(["worker"], timeout)

    @contextmanager
    def worker(*args, **kwargs):
        yield Process()

    monkeypatch.setattr(runner, "worker_process", worker)
    monkeypatch.setattr(runner, "stop_worker", lambda process: None)
    monkeypatch.setattr(runner, "_container_oom_kills", lambda: next(readings))
    prepare_discovery_task(refs, run_dir=tmp_path)
    path = run_task_discovery(tmp_path, "dictionary", 42)["summary"]
    result = read_json(path)
    assert result["termination_reason"] == termination
    assert result["status"] == ("timeout" if timed_out else "failed")
    assert result["worker_returncode"] == Process.returncode
    expected_kills = None if counters[0] is None else counters[1] - counters[0]
    assert result.get("cgroup_v2_local_oom_kills") == expected_kills
    _, summaries = runner.discovery_records(tmp_path)
    row, = summaries["dictionary"]
    assert row["termination_reason"] == termination and row.get("cgroup_v2_local_oom_kills") == expected_kills


@pytest.mark.parametrize("snapshot,termination", [
    (snapshot, "container_exit") for snapshot in
    ("valid", "archive_exists", "wrong_job", "missing_job", "wrong_state", "wrong_image", "pending", "tampered",
     "empty", "rejected_only", "unconfirmed", "cleanup_error")
] + [("valid", "storage_capacity"), ("unconfirmed", "storage_capacity"), ("stop_unconfirmed", "storage_capacity")])
def test_container_recovery_verifies_frozen_attempt_before_publication(
    synthetic_problem, tmp_path, monkeypatch, snapshot, termination,
):
    from ml_platform_symbolic import compare_equations, create_study
    from ml_platform_symbolic.engines import runner
    from ml_platform_symbolic.engines.base import DiscoveryResult, ExportError, native_input_context, native_output
    from ml_platform_symbolic.engines.progress import save_progress
    from ml_platform_symbolic.equation_evaluation import load_study

    cfg = resolve_config(synthetic_problem)
    refs = prepare(cfg, tmp_path / "prepare")
    directory = tmp_path / "discover/dictionary/42"
    state = prepare_discovery_task(refs, run_dir=tmp_path)
    reference = runner.task_job_reference(tmp_path, state, "dictionary", 42)
    job = read_json(reference[0])
    stored_job = {**job, "seed": 11} if snapshot == "wrong_job" else job
    path = write_json(directory / "job.json", stored_job)
    image = "sha256:fixture"
    monkeypatch.setenv("SYMBOLIC_CONTAINER_IMAGE_ID", image)
    monkeypatch.setattr(runner, "worker_process", lambda *args, **kw: pytest.fail("recovery must not run native work"))
    expected = {key: job[key] for key in ("prepared_sha256", "split_seed", "public_units", "unit_coordinates", "input_geometry")}
    expected["runtime_image_id"] = "other" if snapshot == "wrong_image" else image
    request = runner.discovery_request(job, record_use=False)
    candidate = checked_candidate("completed", {"schema_version": 3, "ast": {"var": "x0"}, "parameters": {}},
                                  request, lambda rows: rows[:, 0], origin="constructed")
    saved_candidates = [] if snapshot in {"empty", "rejected_only"} else [candidate]
    saved_summary = {}
    if snapshot == "rejected_only":
        with pytest.raises(ExportError) as caught:
            checked_candidate("rejected", candidate.equation, request, lambda rows: rows[:, 0] + 0.5)
        saved_summary = {
            "native_outputs": [native_output("rejected", request, {"formula": "x0+0.5"}, error=caught.value)],
            "native_output_context": native_input_context(request, request.variables, request.target),
        }
    save_progress(path, DiscoveryResult(saved_candidates, "partial", saved_summary), expected, request._probe_tables)
    published = directory / "completed_progress.json"
    if snapshot == "pending":
        published.rename(published.with_suffix(".pending"))
    elif snapshot == "tampered":
        record = read_json(published)
        record["payload"]["candidates"][0]["candidate_id"] = "tampered"
        write_json(published, record)
    elif snapshot == "wrong_state":
        import hashlib
        import json

        record = read_json(published)
        record["payload"]["candidates"][0]["equation"]["ast"] = {"const": 1}
        content = json.dumps(record["payload"], allow_nan=False, sort_keys=True)
        record["sha256"] = hashlib.sha256(content.encode()).hexdigest()
        write_json(published, record)
    if snapshot == "missing_job":
        path.unlink()
    cid = "a" * 64
    failure = {"runtime_image_id": image,
               "container_returncode": None if termination == "storage_capacity" else 137,
               "transport_error": "Whole container was stopped", "container_exit": {"container_id": cid},
               "container_cleanup": {"attempted": True, "confirmed": snapshot != "unconfirmed", "container_id": cid}}
    def recover():
        return runner.recover_container_discovery(tmp_path, "dictionary", 42, failure)

    if snapshot == "cleanup_error":
        failure["container_cleanup"].update(attempted=False, confirmed=False, error="Docker inspection failed")
    if termination == "storage_capacity":
        failure.update(storage_error={"capacity_stop": {"boundary": "during"}})
        # This is the genuine observation before the owned container was stopped/removed.
        failure["container_exit"].update(available=True, running=True, status="running", exit_code=0)
        failure["container_cleanup"]["stopped_confirmed"] = snapshot != "stop_unconfirmed"
    raw = directory / "engine_summary.json"
    private = write_json(directory / "worker_result.json", {"status": "ok", "unpublished": True})
    archive = directory / "interrupted_worker_result.json"
    if snapshot == "archive_exists":
        write_json(archive, {"already_archived": True})
        archive = directory / "interrupted_worker_result-1.json"
    if snapshot in {"unconfirmed", "stop_unconfirmed", "cleanup_error"}:
        with pytest.raises(ValueError, match="confirmed stopped writer"):
            recover()
        if snapshot in {"unconfirmed", "cleanup_error"}:
            write_json(tmp_path / "container_execution.json", {"attempt_failures": {"dictionary/42": failure}})
            with pytest.raises(ValueError, match="writer may still be active"):
                summarize_discoveries(tmp_path)
        assert read_json(private)["unpublished"] and not raw.exists() and not (directory / "candidates.jsonl").exists()
        return
    if snapshot == "wrong_job":
        before = path.read_bytes()
        with pytest.raises(ValueError, match="Discovery job differs from the committed task job"):
            recover()
        assert path.read_bytes() == before and not raw.exists()
        assert read_json(private)["unpublished"] and not archive.exists()
        return
    result = recover()
    summary = read_json(raw)
    assert read_json(archive)["unpublished"]
    assert summary["termination_reason"] == termination and summary["container_returncode"] == failure["container_returncode"]
    assert summary["container_exit"] == failure["container_exit"]
    if termination == "storage_capacity":
        assert summary["native_execution_status"] == "unknown"
        assert summary["storage_error"] == failure["storage_error"]
    if snapshot == "rejected_only":
        assert result and summary["status"] == "partial" and summary["exported_candidates"] == 0
        assert summary["native_outputs"][0]["admission"]["status"] == "rejected"
        study = create_study({"prepared_run": refs["run"], "sources": [{"discovery": str(raw)}]},
                             run_dir=tmp_path / "recovered-formal-study")
        _, [record], [row], _ = load_study(study)
        assert record["kind"] == "native_result" and not row["prediction_available"]
        return
    if snapshot not in {"valid", "archive_exists"}:
        assert result is None and summary["status"] == "failed" and summary["progress_error"]
        assert not (directory / "candidates.jsonl").exists()
        assert read_json(path) == job and summary["job_sha256"] == digest(path)
        study = create_study({"prepared_run": refs["run"], "sources": [{"discovery": str(raw)}]},
                             run_dir=tmp_path / "failed-study")
        _, [record], [row], _ = load_study(study)
        assert record["kind"] == "native_result" and not row["prediction_available"]
        comparison = compare_equations(
            study, run_dir=tmp_path / "failed-comparison", by_method=True,
        )
        assert read_json(comparison / "comparison.json")["display_ids"] == []
        return
    if snapshot == "archive_exists":
        assert read_json(directory / "interrupted_worker_result.json")["already_archived"]
    assert result and summary["status"] == "partial" and summary["exported_candidates"] == 1
    assert summary["original_execution"]["transport_error"] == failure["transport_error"]
    assert summary["prepared_sha256"] == job["prepared_sha256"] and summary["job_sha256"] == digest(path)
    assert summary["candidates_sha256"] == digest(result["candidates"])
    before = Path(result["summary"]).read_bytes()
    assert recover() is None
    assert Path(result["summary"]).read_bytes() == before
    study = create_study({"prepared_run": refs["run"], "sources": [{"discovery": result["summary"]}]}, run_dir=tmp_path / "study")
    _, [record], rows, _ = load_study(study)
    assert record["candidate_id"] == candidate.candidate_id
    assert record["id"] == f"dictionary/42/{candidate.candidate_id}~{digest(result['summary'])[:16]}@constructed"
    assert rows[0]["metrics"]["selection"]["rmse"] is not None
    write_json(archive, {"interrupted": "changed"})
    with pytest.raises(ValueError, match="Interrupted worker result checksum mismatch"):
        recover()
    assert Path(result["summary"]).read_bytes() == before



def test_launcher_saves_image_and_terminal_status_on_prepare_failure(tmp_path, monkeypatch):
    from scripts import run_linux

    project = tmp_path / "project"
    (project / "scripts").mkdir(parents=True)
    (project / "containers").mkdir()
    original = Path(__file__).resolve().parents[1] / "scripts/run_linux.py"
    launcher = project / "scripts/run_linux.py"
    shutil.copyfile(original, launcher)
    monkeypatch.setattr(run_linux, "__file__", str(launcher))
    monkeypatch.setattr(run_linux, "runtime_source", lambda _: {"package": {"version": "fixture"}, "mounted_files": {}})
    monkeypatch.setattr(run_linux, "runtime_probe", lambda expected, inspect: {"installed": expected, "matches": True})
    (project / "containers/profiles.json").write_text(
        json.dumps({"core": {"image": "test-only", "gpu": False, "engines": ["dictionary"]}})
    )
    (project / "input.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", [str(launcher), "--config", "input.json", "--run-dir", "results/failed/calculation"])
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: "sha256:test-fixture\n")

    def fail(arguments, **kwargs):
        raise subprocess.CalledProcessError(42, arguments)

    monkeypatch.setattr(subprocess, "Popen", fail)
    with pytest.raises(subprocess.CalledProcessError):
        run_linux.main()
    record = read_json(project / "results/failed/calculation/container_execution.json")
    assert record["status"] == "failed" and record["phase"] == "prepare"
    assert record["images"] == {"core": "sha256:test-fixture"}
    assert record["finished_at"] and "42" in record["error"]


def test_launcher_wait_is_interruptible_and_reaps_only_owned_client(monkeypatch):
    from scripts import run_linux

    class Client:
        def __init__(self):
            self.timeouts = []
            self.terminated = False

        def wait(self, timeout):
            self.timeouts.append(timeout)
            if self.terminated:
                return 143
            if len(self.timeouts) == 1:
                raise subprocess.TimeoutExpired("docker", timeout)
            raise KeyboardInterrupt

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

    client = Client()
    monkeypatch.setattr(subprocess, "Popen", lambda args: client)
    with pytest.raises(KeyboardInterrupt):
        run_linux.checked(["docker", "run", "fixture"])
    assert client.timeouts == [0.2, 0.2, 10] and client.terminated


@pytest.mark.parametrize("present_code,present_output,warning", [(0, "", False), (0, "a" * 64, True), (1, "", True)])
def test_launcher_distinguishes_absent_container_from_unknown_cleanup(tmp_path, monkeypatch, present_code, present_output, warning):
    from scripts import run_linux

    project = tmp_path / "project"
    (project / "containers").mkdir(parents=True)
    (project / "containers/profiles.json").write_text(json.dumps({"core": {"image": "fixture", "gpu": False}}))
    monkeypatch.setattr(run_linux, "__file__", str(project / "scripts/run_linux.py"))
    monkeypatch.setattr(run_linux, "runtime_source", lambda _: {"package": {"version": "fixture"}, "mounted_files": {}})
    monkeypatch.setattr(run_linux, "runtime_probe", lambda expected, inspect: {"installed": expected, "matches": True})
    monkeypatch.setattr(sys, "argv", ["run_linux.py", "--", "false"])
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "sha256:fixture\n")

    def failed_command(args, **_):
        Path(args[args.index("--cidfile") + 1]).write_text("a" * 64)
        raise subprocess.CalledProcessError(7, args)

    def docker_status(args, **kwargs):
        if args[1] == "stop" or args[1:3] in (["container", "inspect"], ["container", "rm"]):
            assert args[-1] == "a" * 64
            return subprocess.CompletedProcess(args, 1, "", "No such container")
        assert args[1:3] == ["container", "ls"]
        return subprocess.CompletedProcess(args, present_code, present_output, "daemon unavailable" if present_code else "")

    monkeypatch.setattr(run_linux, "checked", failed_command)
    monkeypatch.setattr(subprocess, "run", docker_status)
    with pytest.raises(subprocess.CalledProcessError) as caught:
        run_linux.main()
    assert caught.value.returncode == 7
    notes = getattr(caught.value, "__notes__", [])
    assert bool(notes) is warning
    assert all("execution record" in note for note in notes)
    records = list((project / "results/executions").glob("*/container_execution.json"))
    assert len(records) == 1
    saved = json.loads(records[0].read_text())
    assert saved["status"] == "failed"
    assert saved["failed_process"]["returncode"] == 7
    assert saved["command_returncode"] is None  # No guest evidence; do not infer a native exit.
    assert saved["container_cleanup"]["confirmed"] is not warning


@pytest.mark.parametrize(
    "plan, message",
    [
        ({"engineering_tolerance": {"metric": "rmse", "value": 1, "unit": "m"}}, "unit"),
        ({"strata_column": "y"}, "held-out target"),
        ({"response_validation": {"pairs": [["r36", "r59"]], "scope": "pair", "tolerance": {"value": 1, "unit": "1"}}},
         "existing Selection IDs"),
    ],
)
def test_container_prepares_and_checks_study_before_discovery(synthetic_problem, tmp_path, monkeypatch, plan, message):
    import sys

    from ml_platform_symbolic.equation_evaluation import api

    from scripts import container_stage

    root = tmp_path / "calculation"
    config = write_json(tmp_path / "config.json", deepcopy(synthetic_problem))
    request = write_json(tmp_path / "plan.json", plan)
    monkeypatch.setattr(sys, "argv", ["container_stage", "prepare", "--run-dir", str(root),
                                     "--config", str(config), "--study-plan", str(request)])
    load = api.load_prepared

    def load_visible(refs, provenance, partition, **options):
        assert partition in {"train", "selection"}
        return load(refs, provenance, partition, **options)

    monkeypatch.setattr(api, "load_prepared", load_visible)
    with pytest.raises(ValueError, match=message):
        container_stage.main()
    assert not (root / "state.json").exists() and not (root / "discover").exists()


def test_prepared_selection_comparison_exports_without_final(synthetic_problem, tmp_path, monkeypatch):
    import csv
    import xml.etree.ElementTree as ET

    cfg = resolve_config(synthetic_problem)
    root = tmp_path / 'analysis'
    plan = {
        'purpose': 'response_comparison', 'question': 'Compare the declared ordered difference',
        'response_validation': {'pairs': [['r36', 'r37']], 'scope': 'one observed pair',
                                'tolerance': {'value': 1., 'unit': '1'}},
    }
    refs = prepare(cfg, root / 'prepare', study_plan=plan)
    prepare_discovery_task(refs, run_dir=root)
    for engine in cfg['search']['engines']:
        for seed in cfg['search']['seeds']:
            run_task_discovery(root, engine, seed)
    def forbidden(*args, **kwargs):
        raise AssertionError('Comparison must never finalize')
    from ml_platform_symbolic import data, selection
    monkeypatch.setattr(selection, 'finalize_hypothesis', forbidden)
    load_prepared = data.load_prepared
    def no_final(refs, provenance, partition, **options):
        if partition == 'final':
            raise AssertionError('Selection comparison must never load Final')
        return load_prepared(refs, provenance, partition, **options)
    monkeypatch.setattr(data, 'load_prepared', no_final)
    freeze_discovery_comparison(root)
    output = publish_discovery_comparison(root)
    summary = read_json(root / 'comparison_summary.json')
    assert summary['final_accessed'] is False
    assert summary['adoption_performed'] is False
    assert summary['display_ids']
    assert output == root / 'outputs'
    from ml_platform_symbolic.equation_evaluation import load_study
    context, records, rows, arrays = load_study(root / 'study')
    assert context['purpose'] == 'response_comparison'
    assert context['response_validation']['pairs'] == [['r36', 'r37']]
    assert [row['response_validation']['n_pairs'] for row in rows if row['eligible']]
    table = pd.read_csv(output / 'tables' / 'subjects.csv')
    assert len(table) == len(records) > len(summary['display_ids'])
    from ml_platform_symbolic.report_data import resolve_report_view
    view = resolve_report_view(read_report_document(output))
    assert view['display_ids'] == summary['display_ids']
    groups = view['plots']['method_groups']
    assert {key for group in groups for key in group['candidate_ids']} == {record['id'] for record in records}
    predictions = {f['candidate_id']: f for f in view['plots']['figures']
                   if f['kind'] == 'observed_prediction' and f.get('evaluation_quantity') == 'absolute_target_level'}
    assert set(predictions) == {record['id'] for record in records}
    observed = data.model_output(arrays['selection_y'], context)
    for index, record in enumerate(records):
        saved = predictions[record['id']]['rows']
        assert [row['point_index'] for row in saved] == list(range(len(arrays['selection_ids'])))
        assert [row['sample_id'] for row in saved] == arrays['selection_ids'].tolist()
        predicted = data.model_output(arrays[f'c{index}_selection_prediction'], context)
        valid = arrays[f'c{index}_selection_valid']
        np.testing.assert_allclose(np.asarray([row['x'] for row in saved], dtype=float), observed, rtol=0, atol=0, equal_nan=True)
        np.testing.assert_allclose(np.asarray([row['y'] for row in saved], dtype=float), predicted, rtol=0, atol=0, equal_nan=True)
        assert [row['valid'] for row in saved] == valid.tolist()
        assert [row['plotted'] for row in saved] == (valid & np.isfinite(observed) & np.isfinite(predicted)).tolist()
    # Static figures choose representatives from that complete source. Their
    # data-row references resolve against the actual companion CSV, for any glyph.
    svg_files = [path for figure in predictions.values() for path in
                 (output / 'figures' / 'methods').rglob(figure['id'] + '.svg')]
    assert len(svg_files) == len(summary['display_ids'])
    displayed = set()
    for path in svg_files:
        svg = ET.fromstring(path.read_text(encoding='utf-8'))
        assert svg.attrib['data-kind'] == 'observed_prediction'
        source_csv = (path.parent / svg.attrib['data-source-csv']).resolve()
        assert source_csv.is_relative_to(output.resolve())
        assert digest(source_csv) == svg.attrib['data-source-sha256']
        with source_csv.open(encoding='utf-8', newline='') as stream:
            source_rows = list(csv.DictReader(stream))
        points = [element for element in svg.iter() if 'data-row' in element.attrib]
        expected = {index for index, row in enumerate(source_rows)
                    if row['candidate_id'] in summary['display_ids'] and row['plotted'].lower() == 'true'}
        assert {int(point.attrib['data-row']) for point in points} == expected
        assert len(points) == len(expected)
        for point in points:
            saved = source_rows[int(point.attrib['data-row'])]
            assert saved['candidate_id'] in summary['display_ids']
            assert float(point.attrib['data-x']) == float(saved['x'])
            assert float(point.attrib['data-y']) == float(saved['y'])
            displayed.add(saved['candidate_id'])
    assert displayed == set(summary['display_ids'])
    assert not any(name.startswith('final_') for name in arrays)
    assert list(output.rglob('*.png'))
    assert not list(root.rglob('final_metrics.json'))
    assert freeze_discovery_comparison(root) == root / "comparison"


def test_container_comparison_refuses_unrun_methods(synthetic_problem, tmp_path):
    cfg = resolve_config(synthetic_problem)
    root = tmp_path / 'result' / 'calculation'
    refs = prepare(cfg, root / 'prepare')
    prepare_discovery_task(refs, run_dir=root)
    with pytest.raises(ValueError, match='missing discoveries'):
        freeze_discovery_comparison(root)
    worker = root / 'discover/dictionary/42/worker.log'
    worker.parent.mkdir(parents=True)
    worker.write_text('native worker entered search')
    with pytest.raises(ValueError, match='unpublished execution evidence'):
        freeze_discovery_comparison(root)


@pytest.mark.parametrize("late_collision", [False, True])
def test_container_comparison_keeps_failed_method(synthetic_problem, tmp_path, monkeypatch, late_collision):
    cfg = resolve_config(synthetic_problem)
    root = tmp_path / 'result' / 'calculation'
    refs = prepare(cfg, root / 'prepare')
    host_failure = {
        "container_returncode": 125, "runtime_image_id": "sha256:native-fixture",
        "container_exit": {"available": True, "running": False, "status": "exited",
                           "oom_killed": False, "exit_code": 125},
        "transport_error": "fixture host failure",
        "container_cleanup": {"attempted": True, "confirmed": True},
    }
    prepare_discovery_task(refs, run_dir=root)
    write_json(root / "container_execution.json", {"attempt_failures": {
        f"{engine}/{seed}": host_failure
        for engine in cfg["search"]["engines"] for seed in cfg["search"]["seeds"]
    }})
    # Exercise the actual host producer, rather than fabricating an already
    # complete summary with a job the host never wrote.
    monkeypatch.setenv("SYMBOLIC_CONTAINER_IMAGE_ID", "sha256:publisher-fixture")
    summarize_discoveries(root)
    for engine in cfg["search"]["engines"]:
        for seed in cfg["search"]["seeds"]:
            path = root / "discover" / engine / str(seed)
            summary = read_json(path / "engine_summary.json")
            assert summary["runtime_image_id"] == "sha256:native-fixture"
            assert summary["native_execution_status"] == "unknown"
            assert summary["container_returncode"] == 125
            assert summary["job_sha256"] == digest(path / "job.json")
    if late_collision:
        from errno import ENOSPC
        from ml_platform_symbolic import equation_comparison

        def comparison_write_failed(*args, **kwargs):
            raise OSError(ENOSPC, "Insufficient space for the comparison")

        with monkeypatch.context() as patch:
            patch.setattr(equation_comparison, "compare_equations", comparison_write_failed)
            with pytest.raises(OSError, match="Insufficient space"):
                freeze_discovery_comparison(root)
        study_hash = digest(root / "study/study.json")
        assert not (root / "comparison").exists()
        freeze_discovery_comparison(root)
        assert digest(root / "study/study.json") == study_hash
    else:
        freeze_discovery_comparison(root)
    if late_collision:
        import ml_platform_symbolic
        original = ml_platform_symbolic.export_outputs
        sentinel = root / 'outputs' / 'report.html'
        def collide(*args, **kwargs):
            sentinel.parent.mkdir()
            sentinel.write_text('concurrent result')
            return original(*args, **kwargs)
        monkeypatch.setattr(ml_platform_symbolic, 'export_outputs', collide)
        with pytest.raises(ValueError, match='already exists'):
            publish_discovery_comparison(root)
        assert sentinel.read_text() == 'concurrent result'
        assert (root / 'study').is_dir()
        assert (root / 'comparison').is_dir()
        summary = read_json(root / 'comparison_summary.json')
        assert summary['output'] is None
        assert summary['comparison_sha256'] == digest(root / 'comparison' / 'comparison.json')
        assert not (root / 'outputs' / 'tables').exists()
        monkeypatch.setattr(ml_platform_symbolic, 'export_outputs', original)
        recovered = publish_discovery_comparison(root, output_dir=root / 'recovered')
        assert (recovered / 'report.html').is_file()
        assert read_json(root / 'comparison_summary.json')['output'] == str(recovered)
        return
    output = publish_discovery_comparison(root)
    rows = pd.read_csv(output / 'tables/subjects.csv')
    assert set(rows['run_status']) == {'failed'}
    for equation in read_json(output / "metadata/equations.json"):
        retained = equation["native_result"]["retained_native_record"]
        assert retained["status"] == "failed" and retained["container_returncode"] == 125
        assert retained["native_execution_status"] == "unknown"
        assert retained["runtime_image_id"] == "sha256:native-fixture"
        assert equation["native_result"]["native_output_id"] is None
        assert equation["native_result"]["prediction_status"] == "unavailable"
        assert equation["equation"] is None
    summary = read_json(root / 'comparison_summary.json')
    assert summary['discovery_complete'] is False
    assert summary['display_ids'] == []


def test_container_resume_uses_the_moved_preparation_and_keeps_completed_comparison(
    synthetic_problem, tmp_path, monkeypatch,
):
    import sys

    from ml_platform_symbolic import evaluate_equations
    from scripts import container_stage

    def stage(name, root, *options):
        monkeypatch.setattr(sys, "argv", ["container_stage", name, "--run-dir", str(root), *options])
        container_stage.main()

    initial = tmp_path / "initial"
    synthetic_problem["search"].update(engines=["linear"], seeds=[42])
    config = write_json(tmp_path / "problem.json", synthetic_problem)
    stage("prepare", initial, "--config", str(config))
    state = read_json(initial / "state.json")
    assert state["prepare"] == "prepare/run.json"
    assert state["prepared_sha256"] == digest(initial / state["prepare"])
    stage("discover", initial, "--engine", "linear", "--seed", "42")
    monkeypatch.setattr("ml_platform_symbolic.evaluate_equations", lambda study, request, **options:
        evaluate_equations(study, {**request, "max_wall_seconds": .001}, **options))
    stage("compare", initial, "--interpretation")
    comparison = digest(initial / "comparison/comparison.json")
    analysis = read_json(initial / "comparison_summary.json")["interpretation"]
    assert analysis["outcome"] == "failed" and analysis["reason"] == "worker timeout"
    assert analysis["worker_exit_code"] != 0

    moved = initial.rename(tmp_path / "moved")
    stage("resume", moved, "--interpretation")
    assert digest(moved / "comparison/comparison.json") == comparison
    assert (moved / "outputs/report.html").is_file()
    assert read_json(moved / "comparison_summary.json")["interpretation"] == analysis
    assert not initial.exists()

    run = moved / "prepare/run.json"
    run.write_bytes(run.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Task preparation checksum mismatch"):
        stage("resume", moved, "--interpretation", "--output", str(moved / "elsewhere"))
    assert not (moved / "elsewhere").exists()
