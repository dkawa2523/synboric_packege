"""Runtime storage boundaries and writable result mounts, without Docker/network."""

import errno
import json
import subprocess
import sys
from pathlib import Path
from subprocess import CalledProcessError, CompletedProcess

import pytest

from scripts import run_linux


@pytest.fixture
def launcher_project(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / "containers").mkdir(parents=True)
    (project / "containers/profiles.json").write_text(
        json.dumps({"core": {"image": "fixture", "gpu": False}}), encoding="utf-8"
    )
    monkeypatch.setattr(run_linux, "__file__", str(project / "scripts/run_linux.py"))
    monkeypatch.setattr(run_linux, "runtime_source", lambda _: {"package": {"version": "fixture", "payload_sha256": "fixture", "runtime_files": 1}, "mounted_files": {}})
    monkeypatch.setattr(run_linux, "runtime_probe", lambda expected, inspect: {"installed": expected, "matches": True})
    monkeypatch.setattr(
        run_linux.subprocess, "check_output", lambda *a, **k: "sha256:fixture\n"
    )
    monkeypatch.setattr(
        run_linux.subprocess, "run", lambda args, **k: CompletedProcess(args, 0)
    )
    return project


@pytest.mark.parametrize("memory", ["8g", "10g"])
def test_launcher_separates_readonly_inputs_from_writable_results(
    launcher_project, monkeypatch, memory
):
    project = launcher_project
    commands = []
    cleanup = []
    names = {}

    def inspect_or_tag(command, **_):
        if command[1:3] == ["image", "tag"]:
            assert command[3] == "fixture"
            names["owned"] = command[4]
            return ""
        assert command[-1] == names["owned"]
        return "sha256:fixture\n"

    def checked(args, **_):
        commands.append(args)
        cid = Path(args[args.index("--cidfile") + 1])
        assert cid.parent.parent == project / "results"
        assert not any(value.startswith("TMPDIR=") for value in args)
        cid.write_text("a" * 64)

    def remove(args, **_):
        cleanup.append(args)
        return CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(run_linux, "checked", checked)
    monkeypatch.setattr(run_linux.subprocess, "check_output", inspect_or_tag)
    monkeypatch.setattr(run_linux.subprocess, "run", remove)
    monkeypatch.setattr(
        sys, "argv", ["run_linux.py", "--memory", memory, "--", "python", "-V"]
    )
    run_linux.main()
    args = commands[0]
    mounts = [args[i + 1] for i, value in enumerate(args) if value == "--mount"]
    assert mounts == [
        f"type=bind,source={project},target=/work,readonly",
        f"type=bind,source={project / 'results'},target=/work/results",
    ]
    assert "SYMBOLIC_OBSERVATION_HISTORY=/work/results/.observation-history/observations.sqlite3" in args
    assert args[args.index("--network") + 1] == "none"
    assert args[args.index("--memory") + 1] == memory
    assert "--rm" not in args
    assert names["owned"] in args and names["owned"] != "fixture"
    assert cleanup == [["docker", "container", "rm", "--volumes", "a" * 64],
                       ["docker", "image", "rm", names["owned"]]]
    assert not (project / "runtime").exists()
    records = list((project / "results/executions").glob("*/container_execution.json"))
    assert len(records) == 1
    execution = json.loads(records[0].read_text())
    assert execution["status"] == "command_finished"
    assert execution["command"] == ["python", "-V"]
    assert execution["images"]["core"] == "sha256:fixture"
    assert execution["memory_limit"] == memory
    assert execution["container_cleanup"]["confirmed"]
    assert execution["storage"]["observations"][-1]["guest"]["available"] is False
    assert not list((project / "results").glob(".docker-*"))


def test_command_records_guest_observations_exit_and_unchanged_cwd(
    launcher_project, monkeypatch
):
    project = launcher_project
    record_dir = project / "results/explicit-record"
    calls = []

    def checked(command, **_):
        calls.append(command)
        cid = Path(command[command.index("--cidfile") + 1])
        cid.write_text("a" * 64)
        (cid.parent / "guest_storage.json").write_text(
            json.dumps(
                [
                    {
                        "boundary": "after",
                        "command_returncode": 7,
                        "paths": {"scratch": {"free_bytes": 1234}},
                    }
                ]
            )
        )
        raise CalledProcessError(7, command)

    def release(*_, **__):
        return {"confirmed": True, "attempted": True, "stopped_confirmed": True}, {
            "available": True,
            "running": False,
            "exit_code": 7,
        }

    monkeypatch.setattr(run_linux, "checked", checked)
    monkeypatch.setattr(run_linux, "release_container", release)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_linux.py",
            "--run-dir",
            "results/explicit-record",
            "--",
            "python",
            "work.py",
        ],
    )
    with pytest.raises(CalledProcessError) as caught:
        run_linux.main()
    assert caught.value.returncode == 7
    command = calls[0]
    assert command[command.index("--workdir") + 1] == "/work"
    assert command[-2:] == ["python", "work.py"]
    saved = json.loads((record_dir / "container_execution.json").read_text())
    assert saved["invocation"] == "command" and saved["status"] == "failed"
    assert saved["command_returncode"] == saved["container_exit"]["exit_code"] == 7
    assert (
        saved["storage"]["observations"][0]["guest"][-1]["paths"]["scratch"][
            "free_bytes"
        ]
        == 1234
    )
    assert saved["storage"]["observations"][0]["container_cleanup"]["confirmed"]
    assert saved["finished_at"]
    assert not list((project / "results").glob(".docker-*"))


def test_command_record_defaults_are_unique_and_do_not_replace_results(
    launcher_project, monkeypatch
):
    sentinel = launcher_project / "results/prediction.json"
    sentinel.parent.mkdir()
    sentinel.write_bytes(b"saved model")
    monkeypatch.setattr(run_linux, "checked", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["run_linux.py", "--", "true"])
    run_linux.main()
    run_linux.main()
    assert (
        len(
            list(
                (launcher_project / "results/executions").glob(
                    "*/container_execution.json"
                )
            )
        )
        == 2
    )
    assert sentinel.read_bytes() == b"saved model"


@pytest.mark.parametrize("destination", ["../outside", "results/existing"])
def test_command_record_rejects_escape_and_nonempty_directory(
    launcher_project, monkeypatch, destination
):
    existing = launcher_project / "results/existing"
    existing.mkdir(parents=True)
    (existing / "saved.txt").write_text("keep")
    calls = []
    monkeypatch.setattr(run_linux, "checked", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(
        sys, "argv", ["run_linux.py", "--run-dir", destination, "--", "true"]
    )
    with pytest.raises(ValueError, match="run-dir|new/empty"):
        run_linux.main()
    assert not calls
    assert (existing / "saved.txt").read_text() == "keep"


@pytest.mark.parametrize(
    "destination",
    ["pretrained", "runtime", "outputs", "../outside", "results/../pretrained"],
)
def test_launcher_rejects_non_result_write_roots(
    launcher_project, monkeypatch, destination
):
    monkeypatch.setattr(
        sys, "argv", ["run_linux.py", "--output-root", destination, "--", "true"]
    )
    with pytest.raises(ValueError, match="output-root|Writable roots"):
        run_linux.main()


@pytest.mark.parametrize("directory", ["pretrained", "data"])
def test_asset_setup_writes_only_requested_root(
    launcher_project, monkeypatch, directory
):
    commands = []
    monkeypatch.setattr(run_linux, "checked", lambda args, **_: commands.append(args))
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_linux.py", "--setup-network", "--output-root", directory, "--", "true"],
    )
    run_linux.main()
    args = commands[0]
    mounts = [args[i + 1] for i, value in enumerate(args) if value == "--mount"]
    assert mounts == [
        f"type=bind,source={launcher_project},target=/work,readonly",
        f"type=bind,source={launcher_project / directory},target=/work/{directory}",
    ]
    assert args[args.index("--network") + 1] == "bridge"
    assert not any(value.startswith("SYMBOLIC_OBSERVATION_HISTORY=") for value in args)


@pytest.mark.parametrize("directory", ["results"])
def test_launcher_rejects_symlink_escape(
    launcher_project, tmp_path, monkeypatch, directory
):
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (launcher_project / directory).symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation unavailable on this host")
    monkeypatch.setattr(sys, "argv", ["run_linux.py", "--", "true"])
    with pytest.raises(ValueError, match="output-root|Writable roots"):
        run_linux.main()


def test_data_command_mounts_explicit_data_root_and_shared_observation_history_without_network(
    launcher_project, monkeypatch
):
    commands = []
    monkeypatch.setattr(run_linux, "checked", lambda args, **_: commands.append(args))
    monkeypatch.setattr(
        sys, "argv", ["run_linux.py", "--output-root", "data", "--", "true"]
    )
    run_linux.main()
    args = commands[0]
    mounts = [args[i + 1] for i, value in enumerate(args) if value == "--mount"]
    assert mounts == [
        f"type=bind,source={launcher_project},target=/work,readonly",
        f"type=bind,source={launcher_project / 'results/.observation-history'},target=/observation-history",
        f"type=bind,source={launcher_project / 'data'},target=/work/data",
    ]
    assert "SYMBOLIC_OBSERVATION_HISTORY=/observation-history/observations.sqlite3" in args
    assert args[args.index("--network") + 1] == "none"


def test_memory_cap_cannot_be_disabled_by_zero(launcher_project, monkeypatch):
    calls = []
    monkeypatch.setattr(run_linux, "checked", lambda args, **_: calls.append(args))
    monkeypatch.setattr(sys, "argv", ["run_linux.py", "--memory", "0", "--", "true"])
    with pytest.raises(SystemExit):
        run_linux.main()
    assert not calls


@pytest.mark.parametrize(
    "output_root,run_dir",
    [
        ("results", "results/check"),
        ("results/check", "results/check/output"),
    ],
)
@pytest.mark.parametrize(("source_flag", "external"), [
    ("--config", False), ("--prepared", False), ("--prepared", True),
])
def test_compare_launcher_stops_before_final(
    launcher_project, monkeypatch, output_root, run_dir, source_flag, external
):
    project = launcher_project
    (project / "containers/profiles.json").write_text(
        json.dumps({"core": {"image": "fixture", "gpu": False, "engines": ["linear"]}})
    )
    (project / "input.json").write_text("{}")
    source, expected_source = "input.json", "/work/input.json"
    if external:
        mount = project.parent / "external"
        prepared = mount / "prepared"
        prepared.mkdir(parents=True)
        (prepared / "run.json").write_text("{}")
        source, expected_source = str(prepared), "/run-output/prepared/run.json"
        output_root, run_dir = str(mount), "task"
    stages = []
    images_used = []
    root = (mount if external else project) / run_dir

    def checked(command, **_):
        index = command.index("scripts/container_stage.py")
        stage = command[index + 1]
        stages.append(stage)
        images_used.append(command[command.index("python") - 1])
        if stage == "publish":
            checkpoint = json.loads((root / "container_execution.json").read_text())
            assert checkpoint["comparison_complete"] and checkpoint["phase"] == "publish"
        if stage == "prepare":
            assert ("--prepared" in command) == (source_flag == "--prepared")
            assert command[command.index(source_flag) + 1] == expected_source
            root.mkdir(parents=True, exist_ok=True)
            (root / "state.json").write_text(
                json.dumps({"search": {"engines": ["linear"], "seeds": [42]}})
            )
        if stage == "compare" and external:
            assert "--interpretation" in command
            (root / "comparison_summary.json").write_text(json.dumps({
                "interpretation": {"outcome": "failed", "worker_exit_code": -9, "reason": "worker timeout"},
            }))

    monkeypatch.setattr(run_linux, "checked", checked)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_linux.py",
            source_flag,
            source,
            "--output-root",
            output_root,
            "--run-dir",
            run_dir,
            "--compare",
            *(["--interpretation"] if external else []),
        ],
    )
    assert run_linux.main() == (1 if external else 0)
    assert stages == ["prepare", "discover", "summarize", "compare", "publish"]
    assert len(set(images_used)) == 1 and images_used[0].startswith(
        "symbolic-handoff:run-"
    )
    execution = json.loads((root / "container_execution.json").read_text())
    assert execution["comparison_complete"] and execution["phase"] == "published"
    assert execution["status"] == ("comparison_finished_with_analysis_failure" if external else "comparison_finished")
    if external:
        assert execution["interpretation"]["reason"] == "worker timeout"


@pytest.mark.parametrize("allow_partial", [True, False])
def test_task_preflights_all_requested_images_and_preserves_engine_local_failure(
    launcher_project, monkeypatch, allow_partial
):
    project = launcher_project
    (project / "containers/profiles.json").write_text(
        json.dumps(
            {
                "core": {"image": "fixture", "gpu": False, "engines": ["linear"]},
                "classic": {"image": "unavailable", "gpu": False, "engines": ["pysr"]},
            }
        )
    )
    (project / "input.json").write_text("{}")
    (project / "plan.json").write_text('{"question":"engineering question"}')
    root = project / "results/check/calculation"
    calls = []

    def image(command, **_):
        if command[:4] == ["docker", "image", "tag", "unavailable"]:
            calls.append("check classic")
            raise CalledProcessError(1, command)
        return "sha256:fixture\n"

    def checked(command, **_):
        stage = command[command.index("scripts/container_stage.py") + 1]
        calls.append(stage)
        if stage == "prepare":
            assert command[command.index("--study-plan") + 1] == "/work/plan.json"
            (root / "state.json").write_text(
                json.dumps(
                    {
                        "search": {
                            "engines": ["linear", "pysr"],
                            "seeds": [42],
                            "allow_partial_engines": allow_partial,
                        }
                    }
                )
            )
        if stage == "discover":
            assert command[command.index("--engine") + 1] == "linear"

    monkeypatch.setattr(run_linux.subprocess, "check_output", image)
    monkeypatch.setattr(run_linux, "checked", checked)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_linux.py",
            "--config",
            "input.json",
            "--run-dir",
            "results/check/calculation",
            "--compare",
            "--study-plan",
            "plan.json",
        ],
    )
    if allow_partial:
        run_linux.main()
        assert calls == ["prepare", "check classic", "discover", "summarize", "compare", "publish"]
    else:
        with pytest.raises(RuntimeError, match="preflight blocked"):
            run_linux.main()
        assert calls == ["prepare", "check classic", "summarize"]
    execution = json.loads((root / "container_execution.json").read_text())
    failure = execution["attempt_failures"]["pysr/42"]
    assert "unavailable" in failure["runtime_unavailable"]
    assert "native_execution_status" not in failure


@pytest.mark.parametrize("declaration_drift", [False, True])
def test_task_forwards_explicit_extensions_and_profile_without_importing_them_on_host(
    launcher_project, monkeypatch, declaration_drift
):
    project = launcher_project
    (project / "input.json").write_text("{}")
    declarations = project / "extensions.json"
    declarations.write_text('[{"module":"installed_in_container_only","version":"1"}]')
    root = project / "results/extensions"
    stages = []

    def checked(command, **_):
        stage = command[command.index("scripts/container_stage.py") + 1]
        stages.append(stage)
        assert command[command.index("--runtime-extensions") + 1] == "/work/extensions.json"
        if stage == "prepare":
            (root / "state.json").write_text(json.dumps({"search": {
                "engines": ["external_method"], "seeds": [0], "allow_partial_engines": False,
                "runtimes": {"external_method": {"profile": "core"}},
            }}))
            if declaration_drift:
                declarations.write_text('[{"module":"different_module","version":"1"}]')

    monkeypatch.setattr(run_linux, "checked", checked)
    monkeypatch.setattr(sys, "argv", [
        "run_linux.py", "--config", "input.json", "--run-dir", "results/extensions",
        "--runtime-extensions", "extensions.json", "--compare",
    ])
    if declaration_drift:
        with pytest.raises(RuntimeError, match="extension declarations changed"):
            run_linux.main()
        assert stages == ["prepare"]
    else:
        run_linux.main()
        assert stages == ["prepare", "discover", "summarize", "compare", "publish"]
    execution = json.loads((root / "container_execution.json").read_text())
    assert execution["status"] == ("failed" if declaration_drift else "comparison_finished")
    assert execution["runtime_extensions"]["declaration_file"] == str(declarations)
    assert "installed_in_container_only" not in sys.modules


@pytest.mark.parametrize("partial", [False, True])
def test_task_dispatch_keeps_static_refusal_on_one_seed(launcher_project, monkeypatch, partial):
    project = launcher_project
    (project / "input.json").write_text("{}")
    root = project / "results/seed-review"
    ran = []

    def checked(command, **_):
        stage = command[command.index("scripts/container_stage.py") + 1]
        if stage == "prepare":
            (root / "state.json").write_text(json.dumps({
                "search": {"engines": ["external"], "seeds": [3, 4], "allow_partial_engines": partial,
                           "runtimes": {"external": {"profile": "core"}}},
                "blocked": {"external/3": "unsupported seed"},
            }))
        if stage == "discover":
            ran.append(command[command.index("--seed") + 1])

    monkeypatch.setattr(run_linux, "checked", checked)
    monkeypatch.setattr(sys, "argv", [
        "run_linux.py", "--config", "input.json", "--run-dir", "results/seed-review",
    ])
    if partial:
        assert run_linux.main() == 0 and ran == ["4"]
    else:
        with pytest.raises(RuntimeError, match="external/3: unsupported seed"):
            run_linux.main()
        assert ran == []
        assert json.loads((root / "container_execution.json").read_text())["preflight_not_run"] == ["external/4"]


def test_task_refuses_ambiguous_runtime_before_native_work(launcher_project, monkeypatch):
    project = launcher_project
    (project / "containers/profiles.json").write_text(json.dumps({
        name: {"image": "fixture", "gpu": False, "engines": ["linear"]}
        for name in ("core", "alternative")
    }))
    (project / "input.json").write_text("{}")
    root = project / "results/ambiguous"
    stages = []

    def checked(command, **_):
        stage = command[command.index("scripts/container_stage.py") + 1]
        stages.append(stage)
        if stage == "prepare":
            (root / "state.json").write_text(json.dumps({"search": {
                "engines": ["linear"], "seeds": [0], "allow_partial_engines": False,
            }}))

    monkeypatch.setattr(run_linux, "checked", checked)
    monkeypatch.setattr(sys, "argv", [
        "run_linux.py", "--config", "input.json", "--run-dir", "results/ambiguous",
    ])
    with pytest.raises(RuntimeError, match="Ambiguous Linux runtime"):
        run_linux.main()
    assert stages == ["prepare", "summarize"]
    saved = json.loads((root / "container_execution.json").read_text())
    assert "Ambiguous" in saved["attempt_failures"]["linear/0"]["runtime_unavailable"]


@pytest.mark.parametrize(
    ("docker_oom", "allow_partial", "has_snapshot", "cleaned"),
    [
        (True, True, True, True),
        (True, False, True, True),
        (False, True, False, True),
        (None, True, False, True),
        (True, True, True, False),
    ],
)
def test_task_keeps_owned_container_exit_evidence_before_cleanup(
    launcher_project,
    monkeypatch,
    docker_oom,
    allow_partial,
    has_snapshot,
    cleaned,
):
    project = launcher_project
    (project / "containers/profiles.json").write_text(
        json.dumps(
            {
                "core": {
                    "image": "fixture",
                    "gpu": False,
                    "engines": ["linear", "mean"],
                },
            }
        )
    )
    (project / "input.json").write_text("{}")
    root = project / "results/exit/calculation"
    stages, docker, images = [], [], []
    cid = "a" * 64

    def checked(args, **_):
        stage = args[args.index("scripts/container_stage.py") + 1]
        if stage == "discover":
            stage += ":" + args[args.index("--engine") + 1]
        stages.append(stage)
        images.append(args[args.index("python") - 1])
        if stage == "prepare":
            (root / "state.json").write_text(
                json.dumps(
                    {
                        "search": {
                            "engines": ["linear", "mean"],
                            "seeds": [42],
                            "allow_partial_engines": allow_partial,
                        }
                    }
                )
            )
        if stage == "discover:linear":
            Path(args[args.index("--cidfile") + 1]).write_text(cid)
            if has_snapshot:
                snapshot = root / "discover/linear/42/completed_progress.json"
                snapshot.parent.mkdir(parents=True)
                snapshot.write_text("fixture; only recovery container can validate")
            raise CalledProcessError(137, args)
        if stage == "recover":
            failure = json.loads((root / "container_execution.json").read_text())[
                "attempt_failures"
            ]["linear/42"]
            assert (
                failure["container_cleanup"]["confirmed"]
                and failure["container_recovery_attempted"]
            )
            assert args[-4:] == ["--engine", "linear", "--seed", "42"]

    def docker_status(args, **_):
        if args[1:3] == ["image", "rm"]:
            return CompletedProcess(args, 0, "", "")
        assert args[-1] == (f"id={cid}" if args[1:3] == ["container", "ls"] else cid)
        docker.append(args[1:3])
        if args[1:3] == ["container", "inspect"]:
            if docker_oom is None:
                return CompletedProcess(args, 1, "", "inspect unavailable")
            state = {
                "Status": "exited",
                "Running": False,
                "ExitCode": 137,
                "OOMKilled": docker_oom,
            }
            return CompletedProcess(args, 0, cid + " " + json.dumps(state), "")
        if not cleaned:
            return CompletedProcess(args, 1, "", "cleanup unavailable")
        return CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(run_linux, "checked", checked)
    monkeypatch.setattr(run_linux.subprocess, "run", docker_status)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_linux.py",
            "--config",
            "input.json",
            "--run-dir",
            "results/exit/calculation",
        ],
    )
    if allow_partial and cleaned:
        run_linux.main()
    else:
        with pytest.raises(CalledProcessError) as caught:
            run_linux.main()
        assert caught.value.returncode == 137
    assert stages == [
        "prepare",
        "discover:linear",
        *(["recover"] if has_snapshot and cleaned else []),
        *(["discover:mean"] if allow_partial and cleaned else []),
        *(["summarize"] if cleaned else []),
    ]
    assert len(set(images)) == 1
    assert docker == [
        ["container", "inspect"],
        *([["stop", "--time"]] if docker_oom is None else []),
        ["container", "rm"],
        *([["container", "ls"]] if not cleaned else []),
    ]
    execution = json.loads((root / "container_execution.json").read_text())
    failure = execution["attempt_failures"]["linear/42"]
    assert failure["container_returncode"] == 137
    assert failure["container_exit"]["available"] is (docker_oom is not None)
    assert failure["container_exit"].get("oom_killed") is docker_oom
    assert "native_execution_status" not in failure
    assert execution["container_cleanup"]["confirmed"] is cleaned
    identity = Path(failure["container_cleanup"]["identity_file"])
    assert identity.exists() is (not cleaned)
    if not cleaned:
        assert identity.read_text() == cid


def test_task_refuses_nonempty_run_directory_before_native_work(launcher_project, monkeypatch):
    project = launcher_project
    (project / "input.json").write_text("{}")
    destination = project / "results/check"
    destination.mkdir(parents=True)
    (destination / "report.html").write_text("existing result")
    commands = []
    monkeypatch.setattr(run_linux, "checked", lambda args, **_: commands.append(args))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_linux.py",
            "--config",
            "input.json",
            "--run-dir",
            "results/check",
            "--compare",
        ],
    )
    with pytest.raises(ValueError, match="Run directory must be new/empty"):
        run_linux.main()
    assert commands == []
    assert (destination / "report.html").read_text() == "existing result"


def test_external_output_keeps_source_readonly_and_maps_all_stages(
    launcher_project, tmp_path, monkeypatch
):
    project = launcher_project
    (project / "input.json").write_text("{}")
    (project / "containers/profiles.json").write_text(
        json.dumps(
            {
                "core": {"image": "fixture", "gpu": False, "engines": ["linear"]},
            }
        )
    )
    output = tmp_path / "separate-storage"
    root = output / "example/calculation"
    stages = []

    def checked(command, **_):
        stage = command[command.index("scripts/container_stage.py") + 1]
        stages.append(stage)
        mounts = [
            command[i + 1] for i, value in enumerate(command) if value == "--mount"
        ]
        assert mounts == [
            f"type=bind,source={project},target=/work,readonly",
            f"type=bind,source={project / 'results/.observation-history'},target=/observation-history",
            f"type=bind,source={output},target=/run-output",
        ]
        assert "SYMBOLIC_OBSERVATION_HISTORY=/observation-history/observations.sqlite3" in command
        assert (
            command[command.index("--run-dir") + 1] == "/run-output/example/calculation"
        )
        cid = Path(command[command.index("--cidfile") + 1])
        assert cid.parent.parent == output
        assert not any(value.startswith("TEMP=") for value in command)
        if stage == "prepare":
            assert command[command.index("--config") + 1] == "/work/input.json"
            (root / "state.json").write_text(
                json.dumps(
                    {
                        "prepare": {
                            "run": "/run-output/example/calculation/prepare/run.json"
                        },
                        "search": {"engines": ["linear"], "seeds": [42]},
                    }
                )
            )

    monkeypatch.setattr(run_linux, "checked", checked)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_linux.py",
            "--config",
            "input.json",
            "--output-root",
            str(output),
            "--run-dir",
            "example/calculation",
            "--compare",
        ],
    )
    run_linux.main()
    assert stages == ["prepare", "discover", "summarize", "compare", "publish"]
    execution = json.loads((root / "container_execution.json").read_text())
    assert execution["output_mount"] == {
        "host": str(output),
        "container": "/run-output",
    }
    assert execution["storage"]["docker_backing_host"]["available"] is False
    assert execution["storage"]["docker_backing_host"]["free_bytes"] is None
    observations = execution["storage"]["observations"]
    assert [item["phase"] for item in observations] == [
        "prepare",
        "discover:linear/42",
        "summarize",
        "compare",
        "publish",
    ]
    assert all(
        item["unknown_growth"] and item["known_incremental_bytes"] > 0
        for item in observations
    )
    assert all(
        item["host"]["output"]["filesystem_device"]
        == item["host"]["identity"]["filesystem_device"]
        for item in observations
    )
    assert not list(output.glob(".docker-*"))
    # Old source-side references remain valid and are never rewritten to the external mount.
    assert (
        run_linux.container_path(
            project / "results/old/prepare/run.json", project, output, "/run-output"
        )
        == "/work/results/old/prepare/run.json"
    )


@pytest.mark.parametrize(
    "kind", ["drive", "home", "project", "ancestor", "missing_parent"]
)
def test_external_output_rejects_broad_or_disconnected_roots(
    launcher_project, tmp_path, kind
):
    project = launcher_project
    requested = {
        "drive": Path(project.anchor),
        "home": Path.home(),
        "project": project,
        "ancestor": project.parent,
        "missing_parent": tmp_path / "disconnected/work",
    }[kind]
    with pytest.raises(ValueError, match="output-root"):
        run_linux.output_path(project, str(requested))


def test_external_run_cannot_escape_declared_output(
    launcher_project, tmp_path, monkeypatch
):
    (launcher_project / "input.json").write_text("{}")
    output = tmp_path / "external"
    commands = []
    monkeypatch.setattr(run_linux, "checked", lambda args, **_: commands.append(args))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_linux.py",
            "--config",
            "input.json",
            "--output-root",
            str(output),
            "--run-dir",
            "../escape",
        ],
    )
    with pytest.raises(ValueError, match="run-dir"):
        run_linux.main()
    assert commands == []
    assert not (tmp_path / "escape").exists()


@pytest.mark.parametrize("failure", ["dump", "fsync", "replace"])
def test_execution_record_failure_keeps_last_valid_file(tmp_path, monkeypatch, failure):
    path = tmp_path / "container_execution.json"
    original = b'{"status":"running","evidence":"keep"}'
    path.write_bytes(original)

    def full(*args, **kwargs):
        if failure == "dump":
            args[1].write('{"partial":')
        raise OSError(errno.ENOSPC, "injected full storage")

    monkeypatch.setattr(
        {"dump": run_linux.json, "fsync": run_linux.os, "replace": run_linux.os}[
            failure
        ],
        failure,
        full,
    )
    with pytest.raises(OSError) as caught:
        run_linux.write_execution(path, {"status": "finished"})
    assert caught.value.errno == errno.ENOSPC
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("persistent", [False, True])
def test_execution_record_windows_reader_lock_is_bounded(tmp_path, monkeypatch, persistent):
    path = tmp_path / "container_execution.json"
    original = b'{"status":"running","evidence":"keep"}'
    path.write_bytes(original)
    replace = run_linux.os.replace
    calls = []
    delays = []

    def reader_locked(source, target):
        calls.append((source, target))
        assert path.read_bytes() == original
        if persistent or len(calls) < 3:
            error = PermissionError("record reader temporarily denies replacement")
            error.winerror = 5
            raise error
        replace(source, target)

    monkeypatch.setattr(run_linux.os, "replace", reader_locked)
    monkeypatch.setattr(run_linux.time, "sleep", delays.append)
    if persistent:
        with pytest.raises(PermissionError, match="record reader"):
            run_linux.write_execution(path, {"status": "complete"})
        assert path.read_bytes() == original
        assert len(calls) == 6
        assert sum(delays) == pytest.approx(1.55)
    else:
        run_linux.write_execution(path, {"status": "complete"})
        assert json.loads(path.read_text()) == {"status": "complete"}
        assert len(calls) == 3
        assert delays == [0.05, 0.1]
    assert list(tmp_path.iterdir()) == [path]


def test_execution_record_non_windows_permission_failure_is_not_retried(tmp_path, monkeypatch):
    path = tmp_path / "container_execution.json"
    path.write_text('{"status":"running"}')
    calls = []

    def denied(*args):
        calls.append(args)
        raise PermissionError("persistent ordinary permission denial")

    monkeypatch.setattr(run_linux.os, "replace", denied)
    with pytest.raises(PermissionError, match="ordinary permission"):
        run_linux.write_execution(path, {"status": "complete"})
    assert len(calls) == 1
    assert json.loads(path.read_text()) == {"status": "running"}
    assert list(tmp_path.iterdir()) == [path]


def test_capacity_loss_between_stages_stops_without_altering_search(
    launcher_project, monkeypatch
):
    project = launcher_project
    (project / "input.json").write_text("{}")
    (project / "containers/profiles.json").write_text(
        json.dumps(
            {
                "core": {"image": "fixture", "gpu": False, "engines": ["linear"]},
            }
        )
    )
    root = project / "results/capacity/calculation"
    search = {
        "engines": ["linear"],
        "seeds": [42],
        "max_export_candidates": 91,
        "allow_partial_engines": True,
    }
    stages = []

    def checked(command, **_):
        stage = command[command.index("scripts/container_stage.py") + 1]
        stages.append(stage)
        (root / "state.json").write_text(json.dumps({"search": search}))

    def storage(path):
        return {
            "path": str(path),
            "available": True,
            "filesystem_device": 1,
            "total_bytes": 10**9,
            "used_bytes": 0,
            "free_bytes": 1 if stages else 10**9,
        }

    monkeypatch.setattr(run_linux, "checked", checked)
    monkeypatch.setattr(run_linux, "host_storage", storage)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_linux.py",
            "--config",
            "input.json",
            "--run-dir",
            "results/capacity/calculation",
            "--storage-reserve",
            "4k",
        ],
    )
    with pytest.raises(OSError) as caught:
        run_linux.main()
    assert caught.value.errno == errno.ENOSPC
    assert stages == ["prepare"]
    assert json.loads((root / "state.json").read_text())["search"] == search
    execution = json.loads((root / "container_execution.json").read_text())
    assert execution["status"] == "failed"
    assert execution["storage"]["reserve_bytes"] == 4096
    failure = execution["attempt_failures"]["linear/42"]
    assert failure["storage_error"]["capacity_stop"]["boundary"] == "before"
    assert "native_execution_status" not in failure
    assert not list((project / "results").glob(".docker-*"))


def test_guest_observer_runs_original_command_and_preserves_exit_code(tmp_path):
    record = tmp_path / "guest_storage.json"
    environment = tmp_path / "child_environment.json"
    # Exercise the exact wrapper on Windows too, changing only its Linux /tmp
    # fixture location. Actual Docker/Linux execution is a separate integration.
    code = run_linux.GUEST_STORAGE.replace('dir="/tmp"', f"dir={str(tmp_path)!r}")
    # The execution record goes to output. A smaller scratch/root free reading
    # still satisfies its own explicit reserve, so must not block the command.
    readings = (
        "import shutil\n"
        "real_usage = shutil.disk_usage\n"
        "def usage(path):\n"
        "    result = real_usage(path)\n"
        f"    return result._replace(free=100000 if str(path) == {str(tmp_path)!r} else 10)\n"
        "shutil.disk_usage = usage\n"
    )
    child = "import json, os, pathlib, sys, tempfile; pathlib.Path(sys.argv[1]).write_text(json.dumps([tempfile.gettempdir(), os.environ['TMPDIR'], os.environ['TEMP'], os.environ['TMP']])); sys.exit(7)"
    command = [
        sys.executable,
        "-c",
        readings + code,
        str(record),
        str(tmp_path),
        "20",
        "1",
        sys.executable,
        "-c",
        child,
        str(environment),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 7, result.stderr
    observations = json.loads(record.read_text())
    assert [item["boundary"] for item in observations] == ["before", "after"]
    assert all(item["paths"]["output"]["free_bytes"] >= 0 for item in observations)
    scratch = observations[0]["paths"]["scratch"]["path"]
    assert json.loads(environment.read_text()) == [scratch] * 4
    assert observations[-1]["command_returncode"] == 7
    assert observations[-1]["paths"]["scratch"]["free_bytes"] == 10


def test_execution_cleanup_failure_does_not_hide_enospc(tmp_path, monkeypatch):
    path = tmp_path / "container_execution.json"
    path.write_text('{"status":"running"}')

    def full(*args):
        raise OSError(errno.ENOSPC, "primary storage failure")

    def cannot_remove(*args, **kwargs):
        raise PermissionError("secondary cleanup failure")

    monkeypatch.setattr(run_linux.os, "fsync", full)
    monkeypatch.setattr(Path, "unlink", cannot_remove)
    with pytest.raises(OSError) as caught:
        run_linux.write_execution(path, {"status": "complete"})
    assert caught.value.errno == errno.ENOSPC
    assert "secondary cleanup failure" in str(caught.value.__notes__)
    assert json.loads(path.read_text()) == {"status": "running"}


def test_owned_directory_cleanup_failure_preserves_native_error(
    launcher_project, monkeypatch
):
    def failed(command, **kwargs):
        raise CalledProcessError(7, command)

    def cannot_remove(*args, **kwargs):
        raise PermissionError("owned directory is busy")

    monkeypatch.setattr(run_linux, "checked", failed)
    monkeypatch.setattr(run_linux.shutil, "rmtree", cannot_remove)
    monkeypatch.setattr(sys, "argv", ["run_linux.py", "--", "false"])
    with pytest.raises(CalledProcessError) as caught:
        run_linux.main()
    assert caught.value.returncode == 7
    assert "owned directory is busy" in str(caught.value.__notes__)


def test_periodic_capacity_check_interrupts_and_reaps_only_owned_client(monkeypatch):
    class Client:
        terminated = False

        def wait(self, timeout):
            if self.terminated:
                return 143
            raise subprocess.TimeoutExpired("docker", timeout)

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

    client = Client()
    moments = iter([0, 6])
    monkeypatch.setattr(run_linux.subprocess, "Popen", lambda args: client)
    monkeypatch.setattr(run_linux.time, "monotonic", lambda: next(moments))

    def full():
        raise OSError(errno.ENOSPC, "capacity fell during search")

    with pytest.raises(OSError) as caught:
        run_linux.checked(["docker", "run", "owned-fixture"], storage_check=full)
    assert caught.value.errno == errno.ENOSPC and client.terminated


def test_guest_capacity_guard_stops_running_command_and_records_resource_reason(
    tmp_path,
):
    record = tmp_path / "guest_storage.json"
    marker = tmp_path / "command_started"
    code = run_linux.GUEST_STORAGE.replace(
        'dir="/tmp"', f"dir={str(tmp_path)!r}"
    ).replace("interval = 5.0", "interval = 0.01")
    # The child makes the capacity change observable. No real filesystem is filled.
    simulated_capacity = (
        "import shutil, pathlib\n"
        "real_usage = shutil.disk_usage\n"
        f"marker = pathlib.Path({str(marker)!r})\n"
        "def usage(path):\n"
        "    result = real_usage(path)\n"
        "    return result._replace(free=0) if marker.exists() else result\n"
        "shutil.disk_usage = usage\n"
    )
    child = "import pathlib, sys, time; pathlib.Path(sys.argv[1]).write_text('started'); time.sleep(60)"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            simulated_capacity + code,
            str(record),
            str(tmp_path),
            "1",
            "0",
            sys.executable,
            "-c",
            child,
            str(marker),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 75, result.stderr
    observations = json.loads(record.read_text())
    assert observations[-1]["command_started"] is True
    assert observations[-1]["capacity_stop"]["scope"] == "guest"
    assert observations[-1]["capacity_stop"]["boundary"] == "during"
    assert observations[-1]["command_returncode"] != 0


def test_additional_host_capacity_directory_is_observed_without_mount_or_write(
    launcher_project, tmp_path, monkeypatch
):
    extra = tmp_path / "docker-backing-parent"
    extra.mkdir()
    evidence = extra / "unrelated.vhdx"
    evidence.write_bytes(b"keep")
    readings, commands = [], []
    original = run_linux.host_storage

    def observe(path):
        readings.append(path)
        return original(path)

    monkeypatch.setattr(run_linux, "host_storage", observe)
    monkeypatch.setattr(run_linux, "checked", lambda args, **_: commands.append(args))
    monkeypatch.setattr(
        sys, "argv", ["run_linux.py", "--storage-check-root", str(extra), "--", "true"]
    )
    run_linux.main()
    assert extra in readings
    assert not any(str(extra) in value for value in commands[0])
    assert list(extra.iterdir()) == [evidence] and evidence.read_bytes() == b"keep"


@pytest.mark.parametrize("observed_exit", [None, 143])
def test_inflight_capacity_stop_recovers_completed_snapshot_and_stops_other_engines(
    launcher_project, monkeypatch, observed_exit
):
    project = launcher_project
    (project / "input.json").write_text("{}")
    (project / "containers/profiles.json").write_text(
        json.dumps(
            {
                "core": {
                    "image": "fixture",
                    "gpu": False,
                    "engines": ["linear", "mean"],
                },
            }
        )
    )
    root = project / "results/inflight/calculation"
    snapshot = root / "discover/linear/42/completed_progress.json"
    stages = []
    full = False
    original = run_linux.host_storage

    def observe(path):
        reading = original(path)
        if full:
            reading["free_bytes"] = 0
        return reading

    def checked(command, *, storage_check):
        nonlocal full
        stage = command[command.index("scripts/container_stage.py") + 1]
        stages.append(stage)
        if stage == "prepare":
            (root / "state.json").write_text(
                json.dumps(
                    {
                        "search": {
                            "engines": ["linear", "mean"],
                            "seeds": [42],
                            "allow_partial_engines": True,
                        }
                    }
                )
            )
        elif stage == "discover":
            snapshot.parent.mkdir(parents=True)
            snapshot.write_text(
                "completed evidence: only recovery validates its content"
            )
            Path(command[command.index("--cidfile") + 1]).write_text("a" * 64)
            full = True
            storage_check()
        elif stage == "recover":
            failure = json.loads((root / "container_execution.json").read_text())[
                "attempt_failures"
            ]["linear/42"]
            assert failure["container_returncode"] == observed_exit
            assert failure["container_cleanup"]["container_id"] == "a" * 64
            assert failure["container_cleanup"]["stopped_confirmed"] is True
            # This fixture checks host dispatch. Runner's storage tests validate
            # the actual snapshot and candidate round trip, without native fit.
            (snapshot.parent / "recovery_dispatched.json").write_text(
                json.dumps(failure)
            )

    def released(cid_file, **kwargs):
        nonlocal full
        full = False
        state = (
            {
                "available": True,
                "running": False,
                "status": "exited",
                "exit_code": observed_exit,
            }
            if observed_exit is not None
            else None
        )
        return {
            "attempted": cid_file.exists(),
            "confirmed": True,
            "stopped_confirmed": True,
            "container_id": "a" * 64,
            "identity_file": str(cid_file),
        }, state

    monkeypatch.setattr(run_linux, "checked", checked)
    monkeypatch.setattr(run_linux, "host_storage", observe)
    monkeypatch.setattr(run_linux, "release_container", released)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_linux.py",
            "--config",
            "input.json",
            "--run-dir",
            "results/inflight/calculation",
        ],
    )
    with pytest.raises(OSError) as caught:
        run_linux.main()
    assert caught.value.errno == errno.ENOSPC
    assert stages == ["prepare", "discover", "recover", "summarize"]
    assert (
        snapshot.read_text()
        == "completed evidence: only recovery validates its content"
    )
    execution = json.loads((root / "container_execution.json").read_text())
    failure = execution["attempt_failures"]["linear/42"]
    assert failure["storage_error"]["capacity_stop"]["boundary"] == "during"
    assert "native_execution_status" not in failure
    assert failure["container_recovery_attempted"] is True
    assert "container_recovery_error" not in failure
    assert (snapshot.parent / "recovery_dispatched.json").is_file()
