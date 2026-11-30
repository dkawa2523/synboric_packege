"""Storage failures must retain readable scientific evidence and native execution meaning."""
import errno
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ml_platform_symbolic import data
from ml_platform_symbolic.engines import progress, runner
from ml_platform_symbolic.engines.base import Candidate, DiscoveryRequest, DiscoveryResult, checked_candidate
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction

VARIABLES = [{"id": "x", "column": "x", "unit": "1"}]


@pytest.mark.native
def test_real_physo_optional_snapshot_io_error_preserves_native_result(tmp_path):
    pytest.importorskip("physo")
    import pandas as pd
    from ml_platform_symbolic.engines.base import DiscoveryContext
    from ml_platform_symbolic.engines.physo import discover
    from ml_platform_symbolic.expressions import evaluate


    X = np.linspace(0.2, 1.5, 24)[:, None]
    variables = [{"id": "x", "column": "x", "unit": "m", "domain": [0.1, 2.0]}]
    target = {"column": "y", "unit": "m"}
    request = DiscoveryRequest(X, 2 * X[:, 0], np.arange(len(X)), variables, target,
                               ["add", "mul"], {"max_nodes": 20}, 17,
                               {"epochs": 1, "batch_size": 48, "max_n_evaluations": 48,
                                "parameter_units": {"a": "1"}})
    attempts = []

    def full_disk(result):
        attempts.append(len(result.candidates))
        raise OSError(errno.ENOSPC, "Injected optional snapshot full disk")

    result = discover(request, DiscoveryContext(tmp_path, checkpoint=full_disk))
    assert result.status == "ok" and result.candidates, result.summary
    assert attempts and result.summary["checkpoint_error"]["errno"] == errno.ENOSPC
    for index, candidate in enumerate(result.candidates):
        assert candidate.native_check["passed"]
        expected = evaluate(candidate.equation, X, variables)
        model = save_prediction(tmp_path / f"model-{index}.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": candidate.equation}, {
            "variables": variables, "target": target, "feature_ranges": [[0.2, 1.5]],
        }, {"scope": "native optional snapshot failure transport"}))
        np.testing.assert_array_equal(load_prediction(model).predict(pd.DataFrame({"x": X[:, 0]})), expected)


@pytest.mark.parametrize("format_name", ["json", "jsonl"])
@pytest.mark.parametrize("failure", ["write", "fsync", "replace"])
def test_atomic_output_failure_retains_old_file_and_removes_temporary(tmp_path, monkeypatch, format_name, failure):
    target = tmp_path / f"evidence.{format_name}"
    old = b'{"old": "valid scientific evidence"}\n'
    target.write_bytes(old)
    if failure == "write":
        temporary_file = data.tempfile.NamedTemporaryFile
        written = []

        def failing_temporary(*args, **kwargs):
            stream = temporary_file(*args, **kwargs)
            write = stream.write

            def fail_write(value):
                partial = value[:max(1, len(value) // 2)]
                write(partial)
                written.append(partial)
                raise OSError(errno.ENOSPC, "Injected full volume during stream write")

            stream.write = fail_write
            return stream

        monkeypatch.setattr(data.tempfile, "NamedTemporaryFile", failing_temporary)
    elif failure == "fsync":
        def fail_sync(_fd):
            raise OSError(errno.ENOSPC, "Injected full volume on flush")
        monkeypatch.setattr(data.os, "fsync", fail_sync)
    else:
        def fail_replace(source, destination):
            assert source.parent == destination.parent == tmp_path
            raise PermissionError(errno.EACCES, "Injected shared handle rename refusal")
        monkeypatch.setattr(data.os, "replace", fail_replace)
    with pytest.raises(OSError):
        if format_name == "json":
            data.write_json(target, {"new": [1.0, 2.0]})
        else:
            data.write_jsonl(target, [{"new": 1.0}, {"new": 2.0}])
    if failure == "write":
        assert written and all(written)
    assert target.read_bytes() == old
    assert list(tmp_path.iterdir()) == [target]


def test_jsonl_serializes_before_requesting_next_record_and_preserves_values(tmp_path, monkeypatch):
    serialized = []
    original = data.json.dump

    def dump(record, *args, **kwargs):
        serialized.append(record)
        return original(record, *args, **kwargs)

    monkeypatch.setattr(data.json, "dump", dump)
    first = {"coefficient": 1.2345678901234567, "invalid_mask": [True, False]}
    second = {"coefficient": 1e-200, "native_check": {"passed": True}}

    def records():
        yield first
        assert serialized == [first]  # A full-pool string/list materialization would fail here.
        yield second

    target = data.write_jsonl(tmp_path / "candidates.jsonl", records())
    assert [json.loads(line) for line in target.read_text().splitlines()] == [first, second]


@pytest.mark.parametrize("primary_failure", [OSError(errno.ENOSPC, "Injected full volume"), None])
def test_cleanup_failure_preserves_original_error_and_is_not_silent(tmp_path, monkeypatch, primary_failure):
    target = tmp_path / "evidence.json"
    target.write_bytes(b'{"old":true}')
    unlink = Path.unlink

    def fail_cleanup(path, *args, **kwargs):
        if path.suffix == ".pending":
            raise PermissionError(errno.EACCES, "Injected temporary handle refusal")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as injected:
        injected.setattr(Path, "unlink", fail_cleanup)
        if primary_failure is not None:
            def fail_sync(_fd):
                raise primary_failure
            injected.setattr(data.os, "fsync", fail_sync)
        with pytest.raises(OSError) as captured:
            data.write_json(target, {"new": True})
    if primary_failure is not None:
        assert captured.value is primary_failure and captured.value.errno == errno.ENOSPC
        assert any("temporary handle refusal" in note for note in captured.value.__notes__)
        assert target.read_bytes() == b'{"old":true}'
    else:
        assert captured.value.errno == errno.EACCES
    # A refused cleanup is disclosed above; remove only this test's temporary after releasing the handle.
    for temporary in tmp_path.glob("*.pending"):
        temporary.unlink()


def saved_snapshot(tmp_path):
    job = data.write_json(tmp_path / "job.json", {"seed": 17, "variables": VARIABLES})
    native = data.write_json(tmp_path / "native.json", {"prefix": ["add", "x", "1"], "value": 1.0})
    X = np.ones((2, 1))
    request = DiscoveryRequest(X, X[:, 0] + 1, np.arange(len(X)), VARIABLES, {"unit": "1"}, ["add"], {}, 17, {})
    candidate = checked_candidate("0", parse_expression("x+1", VARIABLES, trainable=False), request,
                                  lambda rows: rows[:, 0] + 1, origin="constructed")
    result = DiscoveryResult([candidate], "partial", {"native_work": {"optimizer_steps": 3}}, {"native": str(native)})
    assert progress.save_progress(job, result, {"seed": 17}, request._probe_tables)
    return job, native, result, request._probe_tables


@pytest.mark.parametrize("failure", ["fsync", "replace"])
def test_snapshot_io_failure_keeps_old_checksum_artifact_and_unique_pending(tmp_path, monkeypatch, failure):
    job, native, result, tables = saved_snapshot(tmp_path)
    target = tmp_path / "completed_progress.json"
    previous = target.read_bytes()
    # This name was used by old versions; a concurrent/stale file is not ours to overwrite or remove.
    unrelated = tmp_path / "completed_progress.pending"
    unrelated.write_bytes(b"another writer")
    native.write_bytes(b"incomplete later native export")
    result.summary["native_work"]["optimizer_steps"] = 4
    with monkeypatch.context() as injected:
        if failure == "fsync":
            def fail(_fd):
                raise OSError(errno.ENOSPC, "Injected full progress volume")
            injected.setattr(data.os, "fsync", fail)
        else:
            def fail(source, destination):
                assert source != unrelated and source != target.with_suffix(".pending")
                raise PermissionError(errno.EACCES, "Injected snapshot rename refusal")
            injected.setattr(data.os, "replace", fail)
        with pytest.raises(OSError):
            progress.save_progress(job, result, {"seed": 17}, tables)
    assert target.read_bytes() == previous
    recovered, provenance, checksum = progress.load_progress(job, VARIABLES)
    assert recovered.summary["native_work"]["optimizer_steps"] == 3
    assert data.read_json(recovered.native_artifacts["native"])["value"] == 1.0
    assert recovered.candidates == result.candidates and provenance == {"seed": 17}
    assert checksum == json.loads(previous)["sha256"]
    assert list(tmp_path.glob("*.pending")) == [unrelated]


def worker_fixture(tmp_path, monkeypatch, discover, *, persist=None):
    job = {"engine": "probe", "seed": 17, "operators": ["add"], "limits": {"max_wall_seconds": 60},
           "runtime_extensions": [], "preflight": {"reason": ""}}
    request = DiscoveryRequest(np.ones((2, 1)), np.ones(2), np.arange(2), VARIABLES,
                               {"unit": "1"}, ["add"], job["limits"], 17, {})
    module = SimpleNamespace(discover=discover,
                             capabilities=lambda: {"operators": ["add"], "requires_assets": False})
    monkeypatch.setattr(runner, "discovery_request", lambda _, **options: request)
    monkeypatch.setattr(runner, "get_engine", lambda _: module)
    monkeypatch.setattr(runner, "verify_review_runtime", lambda *args, **kwargs: None)
    if persist is not None:
        monkeypatch.setattr(runner, "_persist_result", persist)
    path = data.write_json(tmp_path / "job.json", job)
    runner._worker(path)
    return data.read_json(tmp_path / "worker_result.json")


@pytest.mark.parametrize("error", [OSError(errno.ENOSPC, "Injected candidate storage full"),
                                   ValueError("Injected invalid parity evidence")])
def test_worker_distinguishes_returned_native_from_persistence_failure(tmp_path, monkeypatch, error):
    def discover(request, context):
        return DiscoveryResult([], "ok", {"native_execution_status": "completed"})

    def persist(*args):
        raise error

    summary = worker_fixture(tmp_path, monkeypatch, discover, persist=persist)
    assert summary["status"] == "failed" and summary["native_execution_status"] == "completed"
    assert summary["failure_stage"] == "candidate_persistence"
    assert isinstance(error, OSError) == ("storage_error" in summary)
    if isinstance(error, OSError):
        assert summary["storage_error"]["errno"] == errno.ENOSPC
    else:
        assert "invalid parity" in summary["reason"]


def test_failed_publication_does_not_report_converted_candidates_as_saved(tmp_path, monkeypatch):
    equation = parse_expression("x+1", VARIABLES, trainable=False)
    candidates = [Candidate(str(index), equation, {}) for index in range(2)]

    def discover(request, context):
        return DiscoveryResult(candidates, "ok", {"native_execution_status": "completed", "optimizer_steps": 7})

    def interrupted_publication(*args):
        # A file can have reached disk before another required file failed. Its final publication count is unknown.
        data.write_jsonl(tmp_path / "candidates.jsonl", [{"candidate_id": candidates[0].candidate_id}])
        raise OSError(errno.ENOSPC, "Injected publication failure after first file")

    summary = worker_fixture(tmp_path, monkeypatch, discover, persist=interrupted_publication)
    assert summary["converted_candidates"] == 2 and summary["exported_candidates"] is None
    assert summary["details"]["optimizer_steps"] == 7
    assert summary["status"] == "failed" and summary["native_execution_status"] == "completed"


def test_optional_checkpoint_io_failure_is_recorded_without_becoming_size_cap(tmp_path, monkeypatch):
    def fail(*args):
        raise OSError(errno.ENOSPC, "Injected optional snapshot full volume")

    monkeypatch.setattr(runner, "save_progress", fail)

    def discover(request, context):
        result = DiscoveryResult([], "ok", {"native_execution_status": "completed"})
        # Match adapters' existing OSError handling; False is reserved for the 64MB size cap.
        with pytest.raises(OSError, match="optional snapshot"):
            context.checkpoint(result)
        return result

    summary = worker_fixture(tmp_path, monkeypatch, discover,
                             persist=lambda *args: {"status": "ok", "native_execution_status": "completed"})
    assert summary["status"] == "ok" and summary["native_execution_status"] == "completed"
    assert summary["checkpoint_io_error"]["count"] == 1
    assert summary["checkpoint_io_error"]["errno"] == errno.ENOSPC


def test_checkpoint_validation_error_is_not_hidden_as_optional_io_failure(tmp_path, monkeypatch):
    def invalid_snapshot(*args):
        raise ValueError("Injected invalid native parity snapshot")

    monkeypatch.setattr(runner, "save_progress", invalid_snapshot)

    def discover(request, context):
        context.checkpoint(DiscoveryResult([], "partial", {}))
        pytest.fail("Native execution must not continue after invalid scientific evidence")

    summary = worker_fixture(tmp_path, monkeypatch, discover)
    assert summary["status"] == "failed" and summary["native_execution_status"] == "failed"
    assert "invalid native parity" in summary["reason"]
    assert "checkpoint_io_error" not in summary and "storage_error" not in summary


def test_storage_recovery_keeps_completed_native_distinct_from_partial_saved_pool(tmp_path, monkeypatch):
    job_path, _, _, _ = saved_snapshot(tmp_path)
    job = {"variables": VARIABLES, "operators": ["add"], "engine": "probe", "device": "cpu"}
    request = SimpleNamespace(operators=[], _probe_tables={})
    monkeypatch.setattr(runner, "discovery_request", lambda *args, **kwargs: request)
    monkeypatch.setattr(runner, "get_engine", lambda _: SimpleNamespace(capabilities=lambda: {"operators": ["add"]}))
    monkeypatch.setattr(runner, "verify_recovery_runtime", lambda _: None)
    monkeypatch.setattr(runner, "_persist_result", lambda *args: {"status": "partial"})
    original = {"status": "failed", "native_execution_status": "completed", "reason": "Candidate save failed",
                "storage_error": {"errno": errno.ENOSPC, "stage": "candidate_persistence"}}
    recovered = runner._recover_completed(job_path, job, tmp_path, original, "storage_failure")
    assert recovered["status"] == "partial" and recovered["native_execution_status"] == "completed"
    assert recovered["termination_reason"] == "storage_failure" and recovered["storage_error"] == original["storage_error"]
    assert "publication failed" in recovered["reason"] and "search did not complete" not in recovered["reason"]
