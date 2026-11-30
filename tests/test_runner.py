"""A hard timeout must stop the task's native descendants as well as its worker."""
import os
import signal
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

import pytest
from ml_platform_symbolic.config import resolve_config
from ml_platform_symbolic.data import digest, prepare, read_json, write_json
from ml_platform_symbolic.engines import runner


def test_source_worker_imports_the_same_package_as_parent():
    import ml_platform_symbolic

    result = subprocess.run(
        [sys.executable, "-c", "import ml_platform_symbolic; print(ml_platform_symbolic.__file__)"],
        capture_output=True, text=True, check=True,
    )
    assert Path(result.stdout.strip()).resolve() == Path(ml_platform_symbolic.__file__).resolve()


def test_initialization_failure_preserves_unstarted_native_stage(tmp_path, monkeypatch):
    from ml_platform_symbolic import domains
    from ml_platform_symbolic.data import write_json

    def missing_runtime(_extensions):
        raise ImportError("Requested runtime module is not installed")

    monkeypatch.setattr(domains, "initialize_runtime_extensions", missing_runtime)
    extensions = [{"module": "missing_runtime_fixture", "version": "1"}]
    job = write_json(tmp_path / "job.json", {"engine": "linear", "seed": 0, "runtime_extensions": extensions})
    runner._worker(job)
    summary = read_json(tmp_path / "worker_result.json")
    assert summary["status"] == "failed"
    assert summary["failure_stage"] == "initialization"
    assert summary["native_execution_status"] == "not_started"
    assert "Requested runtime module" in summary["reason"]
    assert not (tmp_path / "candidates.jsonl").exists()


@pytest.mark.parametrize("allow_partial", [False, True])
def test_public_static_block_matches_launcher_without_starting_worker(synthetic_problem, tmp_path, monkeypatch, allow_partial):
    from ml_platform_symbolic import prepare_problem


    engine = "pysr"
    synthetic_problem["requirements"]["required_responses"].update(
        points=[{"x": 0.5}], bounds=[0, 40], enforcement="hard",
    )
    synthetic_problem["search"].update(
        engines=[engine], engine_options={engine: {"not_an_option": True}},
        allow_partial_engines=allow_partial,
    )
    refs = prepare_problem(deepcopy(synthetic_problem), run_dir=tmp_path / "prepared")
    launcher_root = tmp_path / "launcher"
    state = runner.prepare_discovery_task(refs, run_dir=launcher_root)
    assert read_json(refs["review"])["attempts"][f"{engine}/42"]["adapter_validation"] == "blocked"
    monkeypatch.setattr(runner, "worker_process", lambda *a, **k: pytest.fail("Static blocker started a worker"))
    monkeypatch.setattr(runner, "_recover_completed", lambda *a, **k: pytest.fail("Unstarted native execution was recovered"))
    directory = tmp_path / "sdk"
    if allow_partial:
        discovery = runner.run_discovery(refs, engine, 42, directory)
        assert Path(discovery["summary"]) == directory / "engine_summary.json"
        assert "candidates" not in discovery
    else:
        with pytest.raises(RuntimeError, match="blocked.*Unsupported native options"):
            runner.run_discovery(refs, engine, 42, directory)
    summary = read_json(directory / "engine_summary.json")
    assert summary["status"] == "blocked"
    assert summary["native_execution_status"] == "not_started"
    assert summary["reason"] == state["blocked"][f"{engine}/42"]
    planned = summary["resolved_native_profile"]["constraint_application"]["response_enforcement"]
    assert planned["effective"] == "hard" and planned["stage"]
    assert summary["response_enforcement"]["effective"] == "not_applied"
    assert summary["response_enforcement"]["stage"] is None
    assert summary["failure_stage"] == "initialization"
    assert "termination_reason" not in summary
    assert not (directory / "candidates.jsonl").exists()
    from ml_platform_symbolic.data import write_json
    runner.summarize_discoveries(launcher_root)
    launcher_path = tmp_path / "launcher/discover" / engine / "42/engine_summary.json"
    launcher = read_json(launcher_path)
    for key in ("status", "native_execution_status", "reason", "exported_candidates"):
        assert launcher[key] == summary[key]
    assert launcher["job_sha256"] == digest(launcher_path.with_name("job.json"))
    from ml_platform_symbolic import compare_equations, create_study
    from ml_platform_symbolic.equation_evaluation import load_study

    study = create_study({"prepared_run": refs["run"], "sources": [{"discovery": str(launcher_path)}]},
                         run_dir=tmp_path / "blocked-study")
    _, [record], [row], _ = load_study(study)
    assert record["kind"] == "native_result" and not row["prediction_available"]
    comparison = compare_equations(study, run_dir=tmp_path / "blocked-comparison", by_method=True)
    assert read_json(comparison / "comparison.json")["display_ids"] == []
    artifacts, _ = runner.discovery_records(launcher_root)
    assert artifacts == [{"summary": str(launcher_path), "summary_sha256": digest(launcher_path)}]
    write_json(launcher_path, {"engine": engine, "seed": 42, "status": "blocked"})
    with pytest.raises(ValueError, match="Unpublished or invalid discovery evidence"):
        runner.discovery_records(launcher_root)


def test_worker_static_validation_precedes_native_stage(synthetic_problem, tmp_path, monkeypatch):
    from ml_platform_symbolic.engines import physo
    cfg = resolve_config(synthetic_problem)
    cfg["search"]["engines"] = ["physo"]
    cfg["search"]["engine_options"]["physo"] = {"not_an_option": True}
    refs = prepare(cfg, tmp_path / "prepared")
    provenance = read_json(refs["run"])
    job = runner.discovery_job(refs, provenance, "physo", 42)
    path = write_json(tmp_path / "job.json", job)
    monkeypatch.setattr(physo, "discover", lambda *a, **k: pytest.fail("Static validation reached native discovery"))
    runner._worker(path)
    summary = read_json(tmp_path / "worker_result.json")
    assert summary["status"] == "blocked"
    assert summary["native_execution_status"] == "not_started"
    assert summary["failure_stage"] == "initialization"
    assert "Unsupported native options" in summary["reason"]
    assert not (tmp_path / "candidates.jsonl").exists()


@pytest.mark.parametrize("work, effective", [(None, "not_established"), (0, "not_applied"), (7, "hard")])
def test_published_response_application_is_independent_of_completion_and_exports(synthetic_problem, tmp_path, work, effective):
    synthetic_problem["requirements"]["required_responses"].update(points=[{"x": 0.5}], bounds=[0, 40], enforcement="hard")
    synthetic_problem["search"]["engines"] = ["pysr"]
    refs = prepare(resolve_config(synthetic_problem), tmp_path / "prepared")
    job = runner.discovery_job(refs, read_json(refs["run"]), "pysr", 42)
    result = {"status": "failed", "native_execution_status": "completed", "native_candidates": 0,
              "exported_candidates": 0}
    if work is not None:
        from ml_platform_symbolic.engines.base import constraint_activity

        result["constraint_activity"] = {"required_responses": constraint_activity(
            "direct", work, unit="fixture callback evaluations", stage="search_fitness", source="fixture counter",
        )}
    path = write_json(tmp_path / "job.json", job)
    summary = read_json(runner._finalize_discovery(result, path, job)["summary"])
    assert summary["native_candidates"] == summary["exported_candidates"] == 0
    assert summary["resolved_native_profile"]["constraint_application"]["response_enforcement"]["effective"] == "hard"
    assert summary["response_enforcement"]["effective"] == effective
    assert (summary["response_enforcement"]["stage"] is None) == (effective != "hard")
    assert summary["reason"] == "Native execution returned no candidates"


def test_response_activity_does_not_claim_standalone_target_domain_use():
    from ml_platform_symbolic.profile_evidence import observed_search_application

    planned = {"response_enforcement": {"effective": "hard"}, "search_target_domain": {"stage": "search"}}
    from ml_platform_symbolic.engines.base import constraint_activity

    support = constraint_activity("finite_witness", 4, unit="finite native objectives", stage="search_fitness",
                                  source="fixture native front with guarded objective")
    summary = {"native_execution_status": "completed", "constraint_activity": {"required_responses": support}}
    actual = observed_search_application(planned, summary)
    assert actual["response_enforcement"]["effective"] == "hard"
    assert actual["search_target_domain"]["status"] == "not_established"
    summary["constraint_activity"] = {"search_target_domain": support}
    actual = observed_search_application(planned, summary)
    assert actual["response_enforcement"]["effective"] == "not_established"
    assert actual["search_target_domain"]["status"] == "observed"


def test_optional_adapter_recovery_uses_common_worker_and_completed_snapshot(
    synthetic_problem, tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from ml_platform_symbolic.data import write_json
    from ml_platform_symbolic.engines import dictionary
    from ml_platform_symbolic.engines.base import DiscoveryResult, checked_candidate
    from ml_platform_symbolic.engines.progress import load_progress

    refs = prepare(resolve_config(synthetic_problem), tmp_path / "prepared")
    job = runner.discovery_job(refs, read_json(refs["run"]), "dictionary", 42)
    path = write_json(tmp_path / "attempt/job.json", job)
    observed = []

    def recover(request, context):
        observed.append(context.provenance["engine"])
        candidate = checked_candidate(
            0, {"schema_version": 3, "ast": {"var": "x0"}, "parameters": {}},
            request, lambda X: X[:, 0], native_ieee=False, origin="constructed",
        )
        return DiscoveryResult([candidate], "partial", {"native_execution_status": "interrupted"})

    adapter = SimpleNamespace(
        capabilities=dictionary.capabilities, validate_request=dictionary.validate_request,
        discover=lambda *a, **k: pytest.fail("Recovery started a new native search"), recover=recover,
    )
    monkeypatch.setattr(runner, "get_engine", lambda name: adapter)
    runner._worker(path, recover=True)
    summary = read_json(path.with_name("native_recovery_status.json"))
    recovered, provenance, _ = load_progress(path, job["variables"])
    assert observed == ["dictionary"] and summary["status"] == "partial"
    assert recovered.candidates[0].native_check["passed"]
    assert provenance["engine"] == "dictionary"
    assert not path.with_name("engine_summary.json").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups; Windows keeps its taskkill process-tree path")
def test_timeout_stops_descendant_process(synthetic_problem, tmp_path, monkeypatch):
    cfg = resolve_config(synthetic_problem)
    cfg["search"].update(max_wall_seconds=1, allow_partial_engines=True)
    refs = prepare(cfg, tmp_path / "prepare")
    pid_path = tmp_path / "child.pid"
    original_popen = subprocess.Popen
    script = (
        "import subprocess, sys, time\n"
        "from pathlib import Path\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "Path(sys.argv[1]).write_text(str(child.pid))\n"
        "time.sleep(60)\n"
    )

    def start_worker(_command, **options):
        assert options["start_new_session"]
        return original_popen([sys.executable, "-c", script, str(pid_path)], **options)  # noqa: S603

    monkeypatch.setattr(runner.subprocess, "Popen", start_worker)
    child_pid = None
    try:
        result = runner.run_discovery(refs, "dictionary", 42, tmp_path / "discover")
        assert read_json(result["summary"])["status"] == "timeout"
        child_pid = int(pid_path.read_text())
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                return
            status = Path(f"/proc/{child_pid}/stat")
            if status.exists() and status.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return  # A killed zombie is waiting for the OS reaper, not executing.
            time.sleep(0.05)
        pytest.fail("Task-owned descendant was still executing after its worker timed out")
    finally:
        if child_pid is not None:
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
