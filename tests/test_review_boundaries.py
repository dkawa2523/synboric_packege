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
from ml_platform_symbolic.engines.runner import _finalize_discovery, discovery_job, summarize_discoveries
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
        checked_candidate("flash_ansr", 0, equation, request, lambda X: np.tanh(1 / X[:, 0]))


@pytest.mark.parametrize("status", ["timeout", "ok"])
def test_all_failed_and_successful_ineligible_have_distinct_saved_status(synthetic_problem, tmp_path, status):
    cfg = resolve_config(synthetic_problem)
    cfg["search"]["allow_partial_engines"] = True
    cfg["constraints"]["allowed_variables"] = []
    root = tmp_path / "case"
    refs = prepare(cfg, root / "prepare")
    directory = root / "discover/dictionary/42"
    directory.mkdir(parents=True)
    candidates = directory / "candidates.jsonl"
    # Transport fixture only; this test does not claim a native search/checkpoint run.
    candidates.write_text(
        json.dumps(
            {
                "candidate_id": "dictionary/42/0",
                "engine": "dictionary",
                "seed": 42,
                "equation": {"schema_version": 3, "ast": {"var": "x0"}, "parameters": {}},
                "native_check": {"passed": True, "max_abs_error": 0},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    job = discovery_job(refs, read_json(refs["run"]), "dictionary", 42)
    job_path = write_json(directory / "job.json", job)
    _finalize_discovery(
        {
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
    summarize_discoveries(refs, root)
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
    path = runner.run_discovery(refs, "dictionary", 42,
                                tmp_path / "discover/dictionary/42")["summary"]
    result = read_json(path)
    assert result["termination_reason"] == termination
    assert result["status"] == ("timeout" if timed_out else "failed")
    assert result["worker_returncode"] == Process.returncode
    expected_kills = None if counters[0] is None else counters[1] - counters[0]
    assert result.get("cgroup_v2_local_oom_kills") == expected_kills
    summarize_discoveries(refs, tmp_path)
    row = read_json(tmp_path / "discovery_results.json")["results"][0]
    assert row["termination_reason"] == termination and row["cgroup_v2_local_oom_kills"] == expected_kills


@pytest.mark.parametrize("snapshot,termination", [
    (snapshot, "container_exit") for snapshot in
    ("valid", "archive_exists", "wrong_job", "missing_job", "wrong_candidate", "wrong_image", "pending", "tampered", "empty", "unconfirmed", "cleanup_error")
] + [("valid", "storage_capacity"), ("unconfirmed", "storage_capacity"), ("stop_unconfirmed", "storage_capacity")])
def test_container_recovery_verifies_frozen_attempt_before_publication(
    synthetic_problem, tmp_path, monkeypatch, snapshot, termination,
):
    from ml_platform_symbolic import compare_equations, create_study
    from ml_platform_symbolic.engines import runner
    from ml_platform_symbolic.engines.base import Candidate, DiscoveryResult
    from ml_platform_symbolic.engines.progress import save_progress
    from ml_platform_symbolic.equation_evaluation import load_study

    cfg = resolve_config(synthetic_problem)
    refs = prepare(cfg, tmp_path / "prepare")
    provenance = read_json(refs["run"])
    directory = tmp_path / "discover/dictionary/42"
    job = runner.discovery_job(refs, provenance, "dictionary", 42)
    stored_job = {**job, "seed": 11} if snapshot == "wrong_job" else job
    path = write_json(directory / "job.json", stored_job)
    image = "sha256:fixture"
    monkeypatch.setenv("SYMBOLIC_CONTAINER_IMAGE_ID", image)
    monkeypatch.setattr(runner, "worker_process", lambda *args, **kw: pytest.fail("recovery must not run native work"))
    expected = {key: job[key] for key in ("prepared_sha256", "split_seed", "public_units", "unit_coordinates", "input_geometry")}
    expected["runtime_image_id"] = "other" if snapshot == "wrong_image" else image
    candidate = Candidate("dictionary/42/completed", "dictionary", 11 if snapshot == "wrong_candidate" else 42,
                          {"schema_version": 3, "ast": {"var": "x0"}, "parameters": {}}, {"passed": True})
    save_progress(path, DiscoveryResult([] if snapshot == "empty" else [candidate], "partial", {}), expected)
    published = directory / "completed_progress.json"
    if snapshot == "pending":
        published.rename(published.with_suffix(".pending"))
    elif snapshot == "tampered":
        record = read_json(published)
        record["payload"]["candidates"][0]["candidate_id"] = "tampered"
        write_json(published, record)
    if snapshot == "missing_job":
        path.unlink()
    cid = "a" * 64
    failure = {"runtime_image_id": image,
               "container_returncode": None if termination == "storage_capacity" else 137,
               "transport_error": "Whole container was stopped", "container_exit": {"container_id": cid},
               "container_cleanup": {"attempted": True, "confirmed": snapshot != "unconfirmed", "container_id": cid}}
    if snapshot == "cleanup_error":
        failure["container_cleanup"].update(attempted=False, confirmed=False, error="Docker inspection failed")
    if termination == "storage_capacity":
        failure.update(storage_error={"capacity_stop": {"boundary": "during"}})
        # This is the genuine observation before the owned container was stopped/removed.
        failure["container_exit"].update(available=True, running=True, status="running", exit_code=0)
        failure["container_cleanup"]["stopped_confirmed"] = snapshot != "stop_unconfirmed"
    raw = write_json(directory / "engine_summary.json", {"status": "ok", "unpublished": True})
    archive = directory / "unpublished_engine_summary.json"
    if snapshot == "archive_exists":
        write_json(archive, {"already_archived": True})
        archive = directory / "unpublished_engine_summary-1.json"
    if snapshot in {"unconfirmed", "stop_unconfirmed", "cleanup_error"}:
        with pytest.raises(ValueError, match="confirmed stopped writer"):
            runner.recover_container_discovery(refs, "dictionary", 42, directory, failure)
        if snapshot in {"unconfirmed", "cleanup_error"}:
            write_json(tmp_path / "container_execution.json", {"attempt_failures": {"dictionary/42": failure}})
            with pytest.raises(ValueError, match="writer may still be active"):
                summarize_discoveries(refs, tmp_path)
        assert read_json(raw)["unpublished"] and not (directory / "candidates.jsonl").exists()
        return
    if snapshot == "wrong_job":
        before = path.read_bytes()
        with pytest.raises(ValueError, match="Stored discovery job differs"):
            runner.recover_container_discovery(refs, "dictionary", 42, directory, failure)
        assert path.read_bytes() == before and not raw.exists()
        assert read_json(archive)["unpublished"]
        return
    result = runner.recover_container_discovery(refs, "dictionary", 42, directory, failure)
    summary = read_json(raw)
    assert read_json(archive)["unpublished"]
    assert summary["termination_reason"] == termination and summary["container_returncode"] == failure["container_returncode"]
    assert summary["container_exit"] == failure["container_exit"]
    if termination == "storage_capacity":
        assert summary["native_execution_status"] == "unknown"
        assert summary["storage_error"] == failure["storage_error"]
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
        assert read_json(directory / "unpublished_engine_summary.json")["already_archived"]
    assert result and summary["status"] == "partial" and summary["exported_candidates"] == 1
    assert summary["original_execution"]["transport_error"] == failure["transport_error"]
    assert summary["prepared_sha256"] == job["prepared_sha256"] and summary["job_sha256"] == digest(path)
    assert summary["candidates_sha256"] == digest(result["candidates"])
    before = Path(result["summary"]).read_bytes()
    assert runner.recover_container_discovery(refs, "dictionary", 42, directory, failure) is None
    assert Path(result["summary"]).read_bytes() == before
    study = create_study({"prepared_run": refs["run"], "sources": [{"discovery": result["summary"]}]}, run_dir=tmp_path / "study")
    _, [record], rows, _ = load_study(study)
    assert record["candidate_id"] == candidate.candidate_id and rows[0]["metrics"]["selection"]["rmse"] is not None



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
        ({"engineering_tolerance": {"value": 1, "unit": "m"}}, "unit"),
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

    from ml_platform_symbolic.engines.runner import run_discovery

    cfg = resolve_config(synthetic_problem)
    root = tmp_path / 'analysis'
    refs = prepare(cfg, root / 'prepare')
    for engine in cfg['search']['engines']:
        for seed in cfg['search']['seeds']:
            run_discovery(refs, engine, seed, root / 'discover' / engine / str(seed))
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
    plan = {
        'purpose': 'response_comparison', 'question': 'Compare the declared ordered difference',
        'response_validation': {'pairs': [['r36', 'r37']], 'scope': 'one observed pair',
                                'tolerance': {'value': 1., 'unit': '1'}},
    }
    freeze_discovery_comparison(refs, root, study_plan=plan)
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
    with pytest.raises(ValueError):
        freeze_discovery_comparison(refs, root)


def test_container_comparison_refuses_unrun_methods(synthetic_problem, tmp_path):
    cfg = resolve_config(synthetic_problem)
    root = tmp_path / 'result' / 'calculation'
    refs = prepare(cfg, root / 'prepare')
    with pytest.raises(ValueError, match='uses this prepared problem'):
        freeze_discovery_comparison(refs, root, study_plan={'prepared_run': str(tmp_path / 'another/run.json')})
    with pytest.raises(ValueError, match='missing discoveries'):
        freeze_discovery_comparison(refs, root)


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
    write_json(root / "container_execution.json", {"attempt_failures": {
        f"{engine}/{seed}": host_failure
        for engine in cfg["search"]["engines"] for seed in cfg["search"]["seeds"]
    }})
    # Exercise the actual host producer, rather than fabricating an already
    # complete summary with a job the host never wrote.
    monkeypatch.setenv("SYMBOLIC_CONTAINER_IMAGE_ID", "sha256:publisher-fixture")
    summarize_discoveries(refs, root)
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
                freeze_discovery_comparison(refs, root)
        study_hash = digest(root / "study/study.json")
        assert not (root / "comparison").exists()
        freeze_discovery_comparison(refs, root)
        assert digest(root / "study/study.json") == study_hash
    else:
        freeze_discovery_comparison(refs, root)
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
    with pytest.raises(ValueError, match="Task preparation changed"):
        stage("resume", moved, "--interpretation", "--output", str(moved / "elsewhere"))
    assert not (moved / "elsewhere").exists()
