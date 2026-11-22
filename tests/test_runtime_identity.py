"""Installed/source parity before a command or any native task work."""

import json
import shutil
import sys
from pathlib import Path
from subprocess import CalledProcessError, CompletedProcess

import pytest
from ml_platform_symbolic._version import runtime_identity

from scripts import run_linux


@pytest.mark.parametrize("change", ["python", "julia", "html", "rename", "version"])
def test_runtime_identity_detects_semantic_payload_drift_at_any_install_location(tmp_path, change):
    source = tmp_path / "source"
    package = source / "src/ml_platform_symbolic"
    package.mkdir(parents=True)
    (source / "pyproject.toml").write_text('[project]\nname="ml-platform-symbolic"\nversion="1.0"\n')
    for name, text in {"__init__.py": "", "model.py": "VALUE=1\n", "worker.jl": "value=1\n", "report.html": "one"}.items():
        (package / name).write_text(text)
    installed = tmp_path / "installed"
    shutil.copytree(source, installed)
    actual = installed / "src/ml_platform_symbolic"
    assert runtime_identity(package) == runtime_identity(actual)
    if change == "rename":
        (actual / "model.py").rename(actual / "renamed.py")
    elif change == "version":
        (installed / "pyproject.toml").write_text('[project]\nname="ml-platform-symbolic"\nversion="1.1"\n')
    else:
        name = {"python": "model.py", "julia": "worker.jl", "html": "report.html"}[change]
        (actual / name).write_text("changed")
    assert runtime_identity(package) != runtime_identity(actual)


@pytest.fixture
def identity_launcher(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / "containers").mkdir(parents=True)
    (project / "containers/profiles.json").write_text(json.dumps({
        "core": {"image": "core-fixture", "gpu": False, "engines": ["linear"]},
        "classic": {"image": "classic-fixture", "gpu": False, "engines": ["pysr"]},
    }))
    expected = {"version": "1.0", "payload_sha256": "current", "runtime_files": 3}
    monkeypatch.setattr(run_linux, "__file__", str(project / "scripts/run_linux.py"))
    monkeypatch.setattr(run_linux, "runtime_source", lambda _: {"package": expected, "mounted_files": {"stage": "current"}})
    monkeypatch.setattr(run_linux.subprocess, "check_output", lambda *a, **k: "sha256:fixture\n")
    monkeypatch.setattr(run_linux.subprocess, "run", lambda args, **k: CompletedProcess(args, 0, "", ""))
    return project, expected


@pytest.mark.parametrize("change", ["version", "payload_sha256", "runtime_files"])
def test_command_rejects_runtime_mismatch_before_user_work(identity_launcher, monkeypatch, change):
    project, expected = identity_launcher
    installed = {**expected, change: "old"}
    calls = []

    def checked(arguments, **options):
        calls.append(arguments)
        assert options.get("capture_output") is True
        assert arguments[-3:] == ["python", "-I", "/work/pkgs/symbolic/src/ml_platform_symbolic/_version.py"]
        return json.dumps(installed)

    monkeypatch.setattr(run_linux, "checked", checked)
    monkeypatch.setattr(sys, "argv", ["run_linux.py", "--run-dir", "results/probe", "--", "user-work"])
    with pytest.raises(RuntimeError, match="differs.*Rebuild"):
        run_linux.main()
    assert len(calls) == 1
    record = json.loads((project / "results/probe/container_execution.json").read_text())
    assert record["status"] == "failed" and record["command_returncode"] is None
    assert record["runtimes"]["core"]["installed"] == installed
    assert record["runtimes"]["core"]["status"] == "mismatch"
    assert record["storage"]["observations"][-1]["operation"] == "runtime_identity"


@pytest.mark.parametrize("allow_partial", [False, True])
def test_task_checks_all_runtime_families_before_any_native_work(identity_launcher, monkeypatch, allow_partial):
    project, expected = identity_launcher
    (project / "input.json").write_text("{}")
    root = project / "results/task/calculation"
    probes, stages = [], []

    def checked(arguments, **options):
        if options.get("capture_output"):
            probes.append(arguments)
            return json.dumps(expected if len(probes) == 1 else {**expected, "payload_sha256": "other-source"})
        stage = arguments[arguments.index("scripts/container_stage.py") + 1]
        stages.append(stage)
        if stage == "prepare":
            (root / "state.json").write_text(json.dumps({"search": {
                "engines": ["linear", "pysr"], "seeds": [42], "allow_partial_engines": allow_partial}}))

    monkeypatch.setattr(run_linux, "checked", checked)
    monkeypatch.setattr(sys, "argv", ["run_linux.py", "--config", "input.json", "--run-dir", "results/task/calculation"])
    with pytest.raises(RuntimeError, match="differs"):
        run_linux.main()
    assert len(probes) == 2 and "discover" not in stages
    record = json.loads((root / "container_execution.json").read_text())
    assert record["runtimes"]["core"]["status"] == "verified"
    assert record["runtimes"]["classic"]["status"] == "mismatch"


def test_stage_refuses_mounted_source_drift_after_runtime_probe(identity_launcher, monkeypatch):
    project, expected = identity_launcher
    (project / "input.json").write_text("{}")
    root = project / "results/task/calculation"
    sources = {"package": expected, "mounted_files": {"stage": "current"}}
    monkeypatch.setattr(run_linux, "runtime_source", lambda _: sources.copy())
    calls = []

    def checked(arguments, **options):
        calls.append(arguments)
        if options.get("capture_output"):
            return json.dumps(expected)
        (root / "state.json").write_text(json.dumps({"search": {"engines": ["linear"], "seeds": [42]}}))
        sources["mounted_files"] = {"stage": "changed"}

    monkeypatch.setattr(run_linux, "checked", checked)
    monkeypatch.setattr(sys, "argv", ["run_linux.py", "--config", "input.json", "--run-dir", "results/task/calculation"])
    with pytest.raises(RuntimeError, match="changed during"):
        run_linux.main()
    assert len(calls) == 2  # Identity probe and prepare; no discover after drift.


@pytest.mark.parametrize("code", [0, 7])
def test_verified_command_keeps_real_exit_separate_from_probe(identity_launcher, monkeypatch, code):
    project, expected = identity_launcher
    calls = []

    def checked(arguments, **options):
        calls.append(arguments)
        if options.get("capture_output"):
            return json.dumps(expected)
        scratch = Path(arguments[arguments.index("--cidfile") + 1]).parent
        (scratch / "guest_storage.json").write_text(json.dumps([{"command_returncode": code}]))
        if code:
            raise CalledProcessError(code, arguments)

    monkeypatch.setattr(run_linux, "checked", checked)
    monkeypatch.setattr(sys, "argv", ["run_linux.py", "--run-dir", "results/command", "--", "user-work"])
    if code:
        with pytest.raises(CalledProcessError):
            run_linux.main()
    else:
        run_linux.main()
    record = json.loads((project / "results/command/container_execution.json").read_text())
    assert len(calls) == 2 and calls[-1][-1] == "user-work"
    assert record["command_returncode"] == code and record["runtimes"]["core"]["status"] == "verified"


def test_final_command_cannot_finish_successfully_after_source_drift(identity_launcher, monkeypatch):
    project, expected = identity_launcher
    source = {"package": expected, "mounted_files": {"stage": "current"}}
    monkeypatch.setattr(run_linux, "runtime_source", lambda _: source.copy())

    def checked(arguments, **options):
        if options.get("capture_output"):
            return json.dumps(expected)
        source["mounted_files"] = {"stage": "modified during command"}

    monkeypatch.setattr(run_linux, "checked", checked)
    monkeypatch.setattr(sys, "argv", ["run_linux.py", "--run-dir", "results/drift", "--", "user-work"])
    with pytest.raises(RuntimeError, match="changed during"):
        run_linux.main()
    record = json.loads((project / "results/drift/container_execution.json").read_text())
    assert record["status"] == "failed" and record["finished_at"]
