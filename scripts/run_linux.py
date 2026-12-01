"""Run the common package CLI in a task-owned local Linux image. Standard library only."""

import argparse
import errno
import hashlib
import json
import os
import re
import runpy
import shutil
import stat
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile, mkdtemp
from uuid import uuid4


def write_execution(path, execution):
    """Publish a host record on its own filesystem; a failed write keeps the old file."""
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}-",
            suffix=".pending",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(execution, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        # A serialization/flush failure must never publish a truncated record.
        with temporary.open(encoding="utf-8") as stream:
            json.load(stream)
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                break
            except PermissionError as error:
                # Windows readers can briefly deny replacement of an open record.
                # Preserve atomic publication and surface persistent denial.
                if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 5:
                    raise
                time.sleep(0.05 * 2**attempt)
        temporary = None
    finally:
        if temporary is not None:
            active_error = sys.exception()
            try:
                temporary.unlink(missing_ok=True)
            except OSError as cleanup_error:
                if active_error is None:
                    raise
                active_error.add_note(
                    f"Execution temporary cleanup failed at {temporary}: {cleanup_error}"
                )


def output_path(project, value, *, setup=False):
    """Use writable project trees or an explicit dedicated external absolute root."""
    requested = Path(value)
    declared = Path(os.path.abspath(project / requested))
    output = declared.resolve()
    if declared != output:
        raise ValueError(
            "Writable roots must not redirect through symlinks; specify the resolved output-root"
        )
    allowed = [project / name for name in ("results", "build", "data")]
    if setup:
        allowed.append(project / "pretrained")
    if output.is_relative_to(project):
        if not any(output.is_relative_to(path) for path in allowed):
            raise ValueError(
                "Project output-root must remain inside results, build or data; pretrained requires explicit --setup-network"
            )
        return output, "/work/" + output.relative_to(project).as_posix()
    if (
        not requested.is_absolute()
        or output == Path(output.anchor)
        or project.is_relative_to(output)
        or Path.home().resolve().is_relative_to(output)
    ):
        raise ValueError(
            "External output-root must be an explicit dedicated absolute directory, not a drive, home or project ancestor"
        )
    if not output.parent.is_dir():
        raise ValueError(
            "External output-root parent is unavailable; connect the storage or create its parent first"
        )
    return output, "/run-output"


def container_path(path, project, output, mounted_output):
    path = path.resolve()
    if path.is_relative_to(output):
        suffix = path.relative_to(output).as_posix()
        return mounted_output + ("/" + suffix if suffix != "." else "")
    if path.is_relative_to(project):
        return "/work/" + path.relative_to(project).as_posix()
    raise ValueError("Path is outside the declared source and output mounts")


def host_storage(path):
    """Do not add free capacities: output and scratch often share a volume."""
    try:
        usage = shutil.disk_usage(path)
        return {
            "path": str(path),
            "available": True,
            "filesystem_device": path.stat().st_dev,
            "total_bytes": usage.total,
            "used_bytes": usage.used,
            "free_bytes": usage.free,
        }
    except OSError as exc:
        return {
            "path": str(path),
            "available": False,
            "free_bytes": None,
            "error": str(exc),
        }


def tree_bytes(directory):
    """File lengths only, including neither external links nor target values."""
    def ordinary_entry(path):
        status = path.lstat()
        # Linux-created links on a Windows bind mount are LX reparse points,
        # which Path.is_symlink() does not recognize. Never follow them or
        # junctions while measuring files owned by this output directory.
        if (stat.S_ISLNK(status.st_mode)
                or getattr(status, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            return None
        return status

    total = 0
    for base, directories, files in os.walk(directory, followlinks=False):
        directories[:] = [
            name for name in directories if ordinary_entry(Path(base) / name) is not None
        ]
        for name in files:
            status = ordinary_entry(Path(base) / name)
            if status is not None:
                total += status.st_size
    return total


# Run inside the same owned container as the original command. No Docker info or
# unrelated container is inspected, and exit codes remain those of the command.
# These guest filesystem readings do not identify Docker's physical host backing.
GUEST_STORAGE = r"""
import errno, json, os, shutil, subprocess, sys, tempfile, time
from datetime import datetime, timezone
from pathlib import Path
record, output, required, reserve = sys.argv[1:5]
required = int(required)
reserve = int(reserve)
scratch = tempfile.mkdtemp(prefix="symbolic-", dir="/tmp")
# Keep native Linux filesystem semantics. The owned container's deletion frees
# this directory; changing output-root does not move Docker's physical backing.
os.environ.update(TMPDIR=scratch, TMP=scratch, TEMP=scratch)
observations = []
code = None
child = None
capacity_stop = None
checks = 0
def observe(boundary):
    paths = {}
    for name, path in (("output", output), ("scratch", scratch), ("container_root", "/")):
        try:
            usage = shutil.disk_usage(path)
            paths[name] = {"path": path, "available": True, "filesystem_device": os.stat(path).st_dev,
                           "total_bytes": usage.total, "used_bytes": usage.used, "free_bytes": usage.free}
        except OSError as error:
            paths[name] = {"path": path, "available": False, "free_bytes": None, "error": str(error)}
    global checks
    checks += 1
    item = {"boundary": boundary, "observed_at": datetime.now(timezone.utc).isoformat(),
            "command_returncode": code, "command_started": child is not None, "paths": paths,
            "capacity_stop": capacity_stop, "checks": checks}
    if boundary == "during" and observations[-1]["boundary"] == "during":
        observations[-1] = item
    else:
        observations.append(item)
    temporary = Path(record).with_suffix(".pending")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(observations, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, record)
    finally:
        active_error = sys.exception()
        try:
            temporary.unlink(missing_ok=True)
        except OSError as cleanup_error:
            if active_error is None:
                raise
            active_error.add_note("Guest observation temporary cleanup failed: " + str(cleanup_error))
    return paths
before = observe("before")
def insufficient(paths):
    return [{**item, "role": name, "required_free_bytes": required if name == "output" else reserve}
            for name, item in paths.items() if item["available"] and
            (item["free_bytes"] == 0 or item["free_bytes"] < (required if name == "output" else reserve))]
if insufficient(before):
    capacity_stop = {"scope": "guest", "boundary": "before", "required_output_free_bytes": required, "reserve_bytes": reserve,
                     "paths": insufficient(before)}
    observe("after")
    raise OSError(errno.ENOSPC, "Known incremental write plus the explicit storage reserve exceeds guest free space")
child = subprocess.Popen(sys.argv[5:])
interval = 5.0
next_check = time.monotonic() + interval
try:
    while True:
        try:
            code = child.wait(timeout=0.2)
            break
        except subprocess.TimeoutExpired:
            if time.monotonic() < next_check:
                continue
            paths = observe("during")
            if insufficient(paths):
                capacity_stop = {"scope": "guest", "boundary": "during", "required_output_free_bytes": required, "reserve_bytes": reserve,
                                 "paths": insufficient(paths)}
                child.terminate()
                try:
                    code = child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    code = child.wait(timeout=5)
                break
            next_check = time.monotonic() + interval
except BaseException as error:
    try:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=5)
    except (OSError, subprocess.SubprocessError) as cleanup_error:
        error.add_note("Owned guest command cleanup unconfirmed: " + str(cleanup_error))
    raise
try:
    observe("after")
except OSError as error:
    print("Guest storage observation failed after command completion: " + str(error), file=sys.stderr)
sys.exit(75 if capacity_stop else code if code >= 0 else 128 - code)
"""


def checked(arguments, *, storage_check=None, capture_output=False):
    # Probe output is small JSON. A file avoids pipe backpressure while retaining
    # the same interruptible wait and owned-client cleanup as ordinary stages.
    with TemporaryFile(mode="w+t", encoding="utf-8") if capture_output else nullcontext(None) as output:
        return _checked(arguments, storage_check=storage_check, output=output)


def _checked(arguments, *, storage_check, output):
    # A blocking Windows wait delays Python's Ctrl-C handler until Docker exits.
    process = subprocess.Popen(arguments, **({"stdout": output} if output is not None else {}))
    next_storage_check = time.monotonic() + 5.0
    try:
        while True:
            try:
                code = process.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                if storage_check is not None and time.monotonic() >= next_storage_check:
                    storage_check()
                    next_storage_check = time.monotonic() + 5.0
    except BaseException as error:
        # Reap this invocation's client. invoke() separately stops its owned container.
        try:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=10)
        except Exception as cleanup_error:
            error.add_note(f"Owned Docker client cleanup unconfirmed: {cleanup_error}")
        raise
    if code:
        raise subprocess.CalledProcessError(code, arguments)
    if output is not None:
        output.seek(0)
        return output.read()


def runtime_source(project):
    """Freeze only code consumed by this launch, not the whole worktree."""
    helper = project / "pkgs/symbolic/src/ml_platform_symbolic/_version.py"
    identity = runpy.run_path(str(helper))["runtime_identity"](helper.parent)
    files = ("scripts/run_linux.py", "scripts/container_stage.py", "pkgs/symbolic/src/ml_platform_symbolic/_version.py")
    return {"package": identity, "mounted_files": {
        name: hashlib.sha256((project / name).read_bytes()).hexdigest() for name in files
    }}


def runtime_probe(expected, inspect):
    """Measure with the common reader; keep mismatch evidence for the caller."""
    installed = json.loads(inspect())
    if not isinstance(installed, dict):
        raise ValueError("Runtime identity must be an object")
    return {"installed": installed, "matches": all(installed.get(key) == value for key, value in expected.items())}


def docker_result(*arguments):
    return subprocess.run(
        ["docker", *arguments], capture_output=True, text=True, timeout=15, check=False
    )


def container_exit_state(cid):
    """Read only the explicitly owned container before any stop or removal."""
    try:
        observed = docker_result(
            "container", "inspect", "--format", "{{.Id}} {{json .State}}", cid
        )
        if observed.returncode:
            return {
                "container_id": cid,
                "available": False,
                "detail": observed.stderr[-1000:],
            }
        observed_id, _, raw_state = observed.stdout.strip().partition(" ")
        state = json.loads(raw_state)
        if (
            observed_id != cid
            or not isinstance(state.get("Status"), str)
            or type(state.get("Running")) is not bool
            or type(state.get("OOMKilled")) is not bool
            or type(state.get("ExitCode")) is not int
        ):
            raise ValueError(
                "Docker returned an unrecognized container identity or state"
            )
        return {
            "container_id": cid,
            "available": True,
            "status": state["Status"],
            "running": state["Running"],
            "oom_killed": state["OOMKilled"],
            "exit_code": state["ExitCode"],
            "finished_at": state.get("FinishedAt"),
            "detail": str(state.get("Error", ""))[-1000:],
        }
    except (AttributeError, OSError, subprocess.SubprocessError, ValueError) as exc:
        return {"container_id": cid, "available": False, "detail": str(exc)}


def release_container(cid_file, *, failed):
    cleanup = {"identity_file": str(cid_file), "attempted": False}
    try:
        cid = cid_file.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return cleanup, None
    except (OSError, UnicodeError) as exc:
        cleanup["error"] = str(exc)
        return cleanup, None
    if re.fullmatch(r"[a-f0-9]{64}", cid) is None:
        cleanup["error"] = "Invalid owned container identity; no cleanup attempted"
        return cleanup, None

    cleanup.update(container_id=cid, attempted=True)
    state = container_exit_state(cid) if failed else None
    try:
        if failed and (not state["available"] or state["running"]):
            stopped = docker_result("stop", "--time", "5", cid)
            cleanup.update(
                stop_return_code=stopped.returncode, stop_detail=stopped.stderr[-1000:]
            )
        removed = docker_result("container", "rm", "--volumes", cid)
        cleanup.update(
            return_code=removed.returncode,
            detail=removed.stderr[-1000:],
            confirmed=removed.returncode == 0,
        )
        if removed.returncode:
            present = docker_result(
                "container",
                "ls",
                "--all",
                "--quiet",
                "--no-trunc",
                "--filter",
                f"id={cid}",
            )
            if present.returncode == 0 and not present.stdout.strip():
                cleanup.update(confirmed=True, state="already_absent")
    except (OSError, subprocess.SubprocessError) as exc:
        cleanup.update(confirmed=False, error=str(exc))
    # rm without --force only succeeds for a stopped container. A successful
    # absence check likewise proves this owned ID can no longer be running.
    cleanup["stopped_confirmed"] = cleanup.get("confirmed") is True
    return cleanup, state


def recorded_oom(state):
    return bool(
        state
        and state.get("status") == "exited"
        and state.get("running") is False
        and state.get("oom_killed") is True
    )


def cleanup_unconfirmed(cleanup):
    return bool(
        (cleanup.get("attempted") or cleanup.get("error"))
        and not cleanup.get("confirmed")
    )


def runtime_profile(engine, runtime, profiles):
    """An explicit runtime wins; otherwise a method must have one default route."""
    requested = runtime.get("profile")
    if requested is not None:
        if requested not in profiles:
            raise ValueError(f"Unknown Linux runtime profile {requested!r} for {engine}")
        return requested
    matches = [name for name, info in profiles.items() if engine in info.get("engines", [])]
    if not matches:
        raise ValueError(f"No accepted Linux runtime profile for {engine}; declare search.runtimes.{engine}.profile")
    if len(matches) != 1:
        raise ValueError(f"Ambiguous Linux runtime profiles for {engine}: {matches}; select search.runtimes.{engine}.profile")
    return matches[0]


def assert_source(project, expected, extensions=None):
    if runtime_source(project) != expected:
        raise RuntimeError("Common package or mounted launcher code changed during this run; start a new run")
    if extensions is not None:
        path, checksum = extensions
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise RuntimeError("Explicit runtime extension declarations changed during this run; start a new run")


def persist_execution(runtime):
    execution = runtime["execution"]
    execution_file = runtime["execution_file"]
    write_execution(execution_file, execution)


@contextmanager
def execution_scope(runtime, phase):
    directory = runtime["directory"]
    execution = runtime["execution"]
    execution_file = runtime["execution_file"]
    image_refs = runtime["image_refs"]
    project = runtime["project"]
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Run directory must be new/empty")
    directory.mkdir(parents=True, exist_ok=True)
    execution.update(
        status="running",
        started_at=datetime.now(UTC).isoformat(),
        phase=phase,
        attempt_failures={},
    )
    persist_execution(runtime)
    print(f"Execution record: {execution_file}", flush=True)
    try:
        execution["source"] = runtime_source(project)
        persist_execution(runtime)
        yield
    except BaseException as exc:
        execution.update(status="failed", error=str(exc))
        if isinstance(exc, subprocess.CalledProcessError):
            execution["failed_process"] = {
                "command": exc.cmd,
                "returncode": exc.returncode,
            }
        raise
    finally:
        cleanup_errors = {}
        for image_ref in image_refs.values() if runtime.get("owns_image_refs", True) else ():
            try:
                removed = subprocess.run(
                    ["docker", "image", "rm", image_ref],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                if removed.returncode:
                    cleanup_errors[image_ref] = removed.stderr.strip()
            except (OSError, subprocess.SubprocessError) as exc:
                cleanup_errors[image_ref] = str(exc)
        if cleanup_errors:
            execution["image_reference_cleanup_errors"] = cleanup_errors
        execution["finished_at"] = datetime.now(UTC).isoformat()
        active_error = sys.exception()
        try:
            persist_execution(runtime)
        except OSError as record_error:
            if active_error is None:
                raise
            active_error.add_note(
                f"Final execution record could not be published; its last valid version is preserved: {record_error}"
            )


def host_readings(runtime, identity=None):
    capacity_roots = runtime["capacity_roots"]
    output = runtime["output"]
    paths = {"output": host_storage(output)}
    if identity is not None:
        paths["identity"] = host_storage(identity)
    paths.update(
        {
            f"additional_{i}": host_storage(path)
            for i, path in enumerate(capacity_roots)
        }
    )
    return paths


def require_capacity(runtime, paths, required):
    reserve = runtime["reserve"]
    for name, reading in paths.items():
        if not reading["available"]:
            raise OSError(
                f"Cannot inspect declared storage {reading['path']}: {reading['error']}"
            )
        # The extra filesystem may hold Docker/WSL, but the host execution
        # JSON is not written there. Its growth is unknown: only the user's
        # reserve and an actually full filesystem can be enforced there.
        threshold = reserve if name.startswith("additional_") else required
        if reading["free_bytes"] == 0 or reading["free_bytes"] < threshold:
            raise OSError(
                errno.ENOSPC,
                f"Insufficient free space for the declared storage requirement at {reading['path']}",
            )


def update_incremental(runtime, observation):
    execution = runtime["execution"]
    reserve = runtime["reserve"]
    # Account for this observation too. Decimal field lengths converge in a
    # handful of iterations; no data or candidate budget is inspected.
    while True:
        incremental = len(
            json.dumps(
                execution, indent=2, ensure_ascii=False, allow_nan=False
            ).encode("utf-8")
        )
        if observation["known_incremental_bytes"] == incremental:
            break
        observation.update(
            known_incremental_bytes=incremental,
            required_free_bytes=incremental + reserve,
        )


def observe_storage(runtime, boundary, identity=None):
    execution = runtime["execution"]
    reserve = runtime["reserve"]
    paths = host_readings(runtime, identity)
    # Only a serialized execution replacement has a known size here. Native
    # intermediates, candidate count and comparison arrays can grow; this is
    # explicitly a lower bound, not an invented per-model capacity estimate.
    observation = {
        "boundary": boundary,
        "phase": execution.get("phase", "command"),
        "observed_at": datetime.now(UTC).isoformat(),
        "host": paths,
        "known_incremental_bytes": 0,
        "estimate_scope": "new atomic host execution record only; existing files already consume observed space; guest observation size is not estimated",
        "unknown_growth": [
            "guest observations",
            "native intermediates",
            "candidate exports",
            "evaluation and display arrays",
        ],
        "required_free_bytes": reserve,
    }
    execution["storage"]["observations"].append(observation)
    update_incremental(runtime, observation)
    try:
        require_capacity(runtime, paths, observation["required_free_bytes"])
    except OSError as capacity_error:
        observation["capacity_stop"] = {
            "scope": "host",
            "boundary": "before",
            "required_free_bytes": observation["required_free_bytes"],
            "reason": str(capacity_error),
        }
        raise
    persist_execution(runtime)
    return observation


def resolve_image(runtime, name):
    args = runtime["args"]
    execution = runtime["execution"]
    extensions = runtime["extensions"]
    image_refs = runtime["image_refs"]
    images = runtime["images"]
    profiles = runtime["profiles"]
    project = runtime["project"]
    run_tag = runtime["run_tag"]
    assert_source(project, execution["source"], extensions)
    if name in images:
        return images[name]
    profile = profiles[name]
    pin = f"{run_tag}-{name}"
    if args.build:
        observe_storage(runtime, "before_build")
        checked(
            [
                "docker",
                "build",
                "--file",
                str(project / profile["dockerfile"]),
                "--target",
                profile["target"],
                "--tag",
                profile["image"],
                "--tag", pin,
                str(project),
            ]
        )
    else:
        subprocess.check_output(
            ["docker", "image", "tag", profile["image"], pin], text=True
        )
    image_refs[name] = pin
    images[name] = subprocess.check_output(
        [
            "docker",
            "image",
            "inspect",
            "--format",
            "{{.Id}}",
            pin,
        ],
        text=True,
    ).strip()
    execution["runtimes"][name] = {"status": "checking", "image_id": images[name]}
    persist_execution(runtime)
    try:
        measured = runtime_probe(
            execution["source"]["package"],
            lambda: invoke(runtime, name, [], runtime_probe=True),
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        execution["runtimes"][name].update(status="failed", reason=str(error))
        persist_execution(runtime)
        raise RuntimeError(
            f"Cannot verify common package in profile {name}; rebuild it with --profile {name} --build"
        ) from error
    execution["runtimes"][name].update(measured, status="verified" if measured["matches"] else "mismatch")
    persist_execution(runtime)
    if not measured["matches"]:
        raise RuntimeError(
            f"Runtime common package differs from this checkout in profile {name}: "
            f"expected {execution['source']['package']}, installed {measured['installed']}. "
            f"Rebuild with --profile {name} --build before running this source"
        )
    return images[name]


def invoke(runtime, name, command, *, runtime_probe=False):
    directory = runtime["directory"]
    execution = runtime["execution"]
    extensions = runtime["extensions"]
    image_refs = runtime["image_refs"]
    images = runtime["images"]
    mount_arguments = runtime["mount_arguments"]
    mounted_output = runtime["mounted_output"]
    output = runtime["output"]
    profiles = runtime["profiles"]
    project = runtime["project"]
    reserve = runtime["reserve"]
    # Resolve and verify before allocating this command's owned container.
    # The identity probe uses the same lifecycle but cannot run user work.
    image = images[name] if runtime_probe else resolve_image(runtime, name)
    scratch = Path(mkdtemp(prefix=".docker-", dir=output)).resolve()
    cid_file = scratch / "container.cid"
    guest_file = scratch / "guest_storage.json"
    mounted_scratch = container_path(scratch, project, output, mounted_output)
    cleanup = {}
    state = None
    observation = None
    before_bytes = (
        tree_bytes(directory)
        if directory is not None and directory.is_dir()
        else None
    )
    try:
        observation = observe_storage(runtime, "before", scratch)
        observation["operation"] = "runtime_identity" if runtime_probe else "command"

        def running_storage():
            readings = host_readings(runtime, scratch)
            earlier = observation.get("host_during", {})
            observation["host_during"] = {
                "observed_at": datetime.now(UTC).isoformat(),
                "paths": readings,
                "checks": earlier.get("checks", 0) + 1,
                "minimum_free_bytes": {
                    name: min(
                        reading["free_bytes"],
                        earlier.get("minimum_free_bytes", {}).get(
                            name, reading["free_bytes"]
                        ),
                    )
                    for name, reading in readings.items()
                    if reading["available"]
                },
            }
            update_incremental(runtime, observation)
            try:
                require_capacity(runtime, readings, observation["required_free_bytes"])
            except OSError as capacity_error:
                observation["capacity_stop"] = {
                    "scope": "host",
                    "boundary": "during",
                    "required_free_bytes": observation["required_free_bytes"],
                    "reason": str(capacity_error),
                }
                try:
                    persist_execution(runtime)
                except OSError as record_error:
                    capacity_error.add_note(
                        f"Capacity stop could not be recorded: {record_error}"
                    )
                raise
            persist_execution(runtime)

        if runtime_probe:
            command = ["python", "-I", "/work/pkgs/symbolic/src/ml_platform_symbolic/_version.py"]
        gpu = ["--gpus", "all"] if profiles[name]["gpu"] else []
        captured = checked(
            [
                *mount_arguments,
                *gpu,
                "--cidfile",
                str(cid_file),
                "--env",
                f"SYMBOLIC_CONTAINER_IMAGE_ID={image}",
                image_refs[name],
                "python",
                "-c",
                GUEST_STORAGE,
                mounted_scratch + "/guest_storage.json",
                mounted_output,
                str(observation["required_free_bytes"]),
                str(reserve),
                *command,
            ],
            storage_check=running_storage,
            **({"capture_output": True} if runtime_probe else {}),
        )
    except BaseException as exc:
        cleanup, state = release_container(cid_file, failed=True)
        execution["container_cleanup"] = cleanup
        execution["container_exit"] = state
        try:
            persist_execution(runtime)
        except OSError as record_error:
            exc.add_note(
                f"Execution record could not be updated; its last valid version is preserved: {record_error}"
            )
        if recorded_oom(state):
            exc.add_note(
                f"Docker reported OOMKilled for container {state['container_id']} (exit {state['exit_code']})."
            )
        if cleanup_unconfirmed(cleanup):
            exc.add_note(
                f"Owned container {cleanup.get('container_id')} cleanup is unconfirmed: "
                f"{cleanup.get('error') or cleanup.get('detail') or 'Docker state unavailable'}. "
                + f"Owned CID evidence retained at {cid_file}. "
                + "See container_cleanup in the execution record."
            )
        raise
    else:
        cleanup, state = release_container(cid_file, failed=False)
        if cleanup.get("attempted"):
            execution["container_cleanup"] = cleanup
            execution["container_exit"] = state
        if cleanup_unconfirmed(cleanup):
            execution["container_cleanup"] = cleanup
            persist_execution(runtime)
            print(
                f"Owned container identity {cid_file} removal is unconfirmed: "
                f"{cleanup.get('error') or cleanup.get('detail') or 'Docker state unavailable'}.",
                file=sys.stderr,
            )
    finally:
        # Copy resource evidence before removing any owned temporary files.
        # A failed record write must not replace the original stage error.
        active_error = sys.exception()
        try:
            if observation is not None:
                observation["container_cleanup"] = cleanup
                observation["container_exit"] = state
                if guest_file.is_file():
                    observation["guest"] = json.loads(
                        guest_file.read_text(encoding="utf-8")
                    )
                else:
                    observation["guest"] = {
                        "available": False,
                        "reason": "Container did not publish a storage observation",
                    }
                guest = observation["guest"]
                if (
                    execution["invocation"] == "command"
                    and not runtime_probe
                    and isinstance(guest, list)
                    and guest
                ):
                    execution["command_returncode"] = guest[-1].get(
                        "command_returncode"
                    )
                observation["host_after"] = host_readings(runtime, scratch)
                if before_bytes is not None:
                    after_bytes = tree_bytes(directory)
                    observation["stage_output_bytes_before"] = before_bytes
                    observation["stage_output_bytes_after"] = after_bytes
                    observation["stage_output_growth_bytes"] = (
                        after_bytes - before_bytes
                    )
                persist_execution(runtime)
        except (OSError, ValueError) as record_error:
            if active_error is not None:
                active_error.add_note(
                    f"Storage observation could not be saved: {record_error}"
                )
            else:
                raise
        finally:
            if cleanup.get("confirmed") or not cid_file.exists():
                # Only this mkdtemp child may be removed, never a shared root.
                if (
                    scratch.parent != output
                    or scratch.resolve() != scratch
                    or not scratch.name.startswith(".docker-")
                ):
                    raise ValueError(
                        "Owned scratch path changed; no cleanup attempted"
                    )
                active_error = sys.exception()
                try:
                    shutil.rmtree(scratch)
                except OSError as cleanup_error:
                    if active_error is None:
                        raise
                    active_error.add_note(
                        f"Owned CID directory cleanup failed at {scratch}: {cleanup_error}"
                    )
    assert_source(project, execution["source"], extensions)
    if runtime_probe:
        return captured


def run_task(runtime, source, plan_argument, container_dir, extension_arguments):
    args = runtime["args"]
    directory = runtime["directory"]
    execution = runtime["execution"]
    images = runtime["images"]
    profiles = runtime["profiles"]
    common = ["python", "scripts/container_stage.py"]
    with execution_scope(runtime, "prepare"):
        try:
            source_option = "--prepared" if args.prepared else "--config"
            invoke(runtime, "core", [*common, "prepare", source_option, source, *plan_argument,
                                     "--run-dir", container_dir, *extension_arguments])
            state = json.loads((directory / "state.json").read_text(encoding="utf-8"))
            search = state["search"]
            continue_on_failure = search.get("allow_partial_engines", False)
            blocked = dict(state.get("blocked", {}))
            families = {}
            unavailable_images = {}
            for engine in search["engines"]:
                if all(f"{engine}/{seed}" in blocked for seed in search["seeds"]):
                    continue
                try:
                    family = runtime_profile(engine, search.get("runtimes", {}).get(engine, {}), profiles)
                except ValueError as error:
                    reason = str(error)
                else:
                    if family not in unavailable_images:
                        try:
                            resolve_image(runtime, family)
                        except (OSError, subprocess.CalledProcessError) as exc:
                            unavailable_images[family] = (
                                f"Runtime image {profiles[family]['image']} unavailable: {exc}"
                            )
                    reason = unavailable_images.get(family)
                if reason is not None:
                    for seed in search["seeds"]:
                        key = f"{engine}/{seed}"
                        if key in blocked:
                            continue
                        blocked[key] = reason
                        execution["attempt_failures"][key] = {
                            "runtime_unavailable": reason,
                        }
                else:
                    families[engine] = family
            persist_execution(runtime)
            if blocked and not continue_on_failure:
                execution["preflight_not_run"] = [
                    f"{engine}/{seed}" for engine in search["engines"] for seed in search["seeds"]
                    if f"{engine}/{seed}" not in blocked
                ]
                persist_execution(runtime)
                raise RuntimeError(
                    "Input/runtime preflight blocked: "
                    + " | ".join(f"{k}: {v}" for k, v in blocked.items())
                )
            for engine in state["search"]["engines"]:
                for seed in search["seeds"]:
                    if f"{engine}/{seed}" in blocked:
                        continue
                    execution["phase"] = f"discover:{engine}/{seed}"
                    persist_execution(runtime)
                    try:
                        invoke(runtime,
                            families[engine],
                            [
                                *common,
                                "discover",
                                "--run-dir",
                                container_dir,
                                "--engine",
                                engine,
                                "--seed",
                                str(seed),
                                *extension_arguments,
                            ],
                        )
                    except (subprocess.CalledProcessError, OSError) as exc:
                        if isinstance(exc, OSError) and exc.errno != errno.ENOSPC:
                            raise
                        cleanup = execution.get("container_cleanup", {})
                        container_exit = execution.get("container_exit")
                        latest = execution["storage"]["observations"][-1]
                        guest = latest.get("guest", [])
                        guest_last = (
                            guest[-1] if isinstance(guest, list) and guest else {}
                        )
                        capacity_stop = latest.get("capacity_stop") or guest_last.get(
                            "capacity_stop"
                        )
                        storage_error = bool(
                            capacity_stop
                            or isinstance(exc, OSError)
                            and exc.errno == errno.ENOSPC
                        )
                        returncode = (
                            exc.returncode
                            if isinstance(exc, subprocess.CalledProcessError)
                            else (
                                container_exit.get("exit_code")
                                if container_exit
                                and container_exit.get("available")
                                and container_exit.get("running") is False
                                and container_exit.get("status") == "exited"
                                else None
                            )
                        )
                        failure = execution["attempt_failures"][f"{engine}/{seed}"] = {
                            "transport_error": str(exc),
                            "container_returncode": returncode,
                            "container_exit": container_exit,
                            "container_cleanup": cleanup,
                            "runtime_image_id": images[families[engine]],
                        }
                        if storage_error:
                            failure["storage_error"] = {
                                "reason": str(exc),
                                "capacity_stop": capacity_stop,
                            }
                        snapshot = (
                            directory
                            / "discover"
                            / engine
                            / str(seed)
                            / "completed_progress.json"
                        )
                        if cleanup.get("confirmed") and snapshot.is_file():
                            failure["container_recovery_attempted"] = True
                            execution["phase"] = f"recover:{engine}/{seed}"
                            try:
                                invoke(runtime,
                                    families[engine],
                                    [
                                        *common,
                                        "recover",
                                        "--run-dir",
                                        container_dir,
                                        "--engine",
                                        engine,
                                        "--seed",
                                        str(seed),
                                        *extension_arguments,
                                    ],
                                )
                            except (
                                OSError,
                                subprocess.CalledProcessError,
                            ) as recovery_error:
                                failure["container_recovery_error"] = str(
                                    recovery_error
                                )
                            finally:
                                execution["phase"] = f"discover:{engine}/{seed}"
                            cleanup = execution.get("container_cleanup", {})
                        persist_execution(runtime)
                        if (
                            storage_error
                            or not continue_on_failure
                            or cleanup_unconfirmed(cleanup)
                        ):
                            raise
            execution["phase"] = "summarize"
            persist_execution(runtime)
            invoke(runtime, "core", [*common, "summarize", "--run-dir", container_dir, *extension_arguments])
            execution.update(
                status="discovery_finished",
                phase="awaiting_explicit_scientific_comparison",
            )
            interpretation_failed = False
            if args.compare:
                execution["phase"] = "compare"
                persist_execution(runtime)
                interpretation = ["--interpretation"] if args.interpretation else []
                invoke(runtime, "core", [*common, "compare", "--run-dir", container_dir,
                                         *interpretation, *extension_arguments])
                if args.interpretation:
                    summary = json.loads((directory / "comparison_summary.json").read_text(encoding="utf-8"))
                    analysis = summary["interpretation"]
                    execution["interpretation"] = analysis
                    interpretation_failed = (analysis["outcome"] == "failed"
                                             or analysis["worker_exit_code"] not in (None, 0))
                execution.update(status="comparison_finished", phase="publish", comparison_complete=True)
                persist_execution(runtime)
                invoke(runtime, "core", [*common, "publish", "--run-dir", container_dir, *extension_arguments])
                execution.update(
                    status=("comparison_finished_with_analysis_failure" if interpretation_failed else "comparison_finished"),
                    phase="published",
                )
                if interpretation_failed:
                    print(f"Interpretation failed: {analysis['reason'] or analysis['worker_exit_code']}", file=sys.stderr)
            persist_execution(runtime)
            return int(interpretation_failed)
        except BaseException as exc:
            cleanup = execution.get("container_cleanup", {})
            if (
                isinstance(exc, Exception)
                and (directory / "state.json").exists()
                and not execution.get("comparison_complete")
                and not cleanup_unconfirmed(cleanup)
            ):
                try:
                    invoke(runtime, "core", [*common, "summarize", "--run-dir", container_dir, *extension_arguments])
                except Exception as diagnostic:
                    execution["diagnostic_summary_error"] = str(diagnostic)
            raise


def run_validation_task(runtime, source, extension_arguments):
    """Dispatch each requested fold search through the same profile-aware discovery launcher."""
    workspace = runtime["directory"]
    workspace.mkdir(parents=True, exist_ok=True)
    experiment = workspace / "validation"
    launch = Path(mkdtemp(prefix="launch-", dir=workspace))
    original = runtime["execution"]
    controller = {**runtime, "directory": launch, "execution_file": launch / "container_execution.json"}

    def mounted(path):
        return container_path(path, runtime["project"], runtime["output"], runtime["mounted_output"])

    receipt = launch / "step.json"
    with execution_scope(controller, "validation"):
        while True:
            invoke(controller, "core", ["python", "scripts/container_stage.py", "validation", "--prepared", source,
                   "--run-dir", mounted(experiment), "--receipt", mounted(receipt), *extension_arguments])
            step = json.loads(receipt.read_text(encoding="utf-8"))
            if "result" in step:
                result = (experiment / step["result"]).resolve()
                if not result.is_relative_to(experiment):
                    raise ValueError("Validation result is outside the experiment")
                counts = step["execution"]
                original.update(status=counts["status"], validation=counts, result=str(result))
                print(result, flush=True)
                return 0 if counts["status"] == "validation_finished" else 1
            prepared, task = ((experiment / step[key]).resolve() for key in ("prepared", "task"))
            if not all(p.is_relative_to(experiment) for p in (prepared, task)):
                raise ValueError("Requested validation job is outside the experiment")
            execution = {key: original[key] for key in ("images", "runtimes", "cpus", "memory_limit", "network",
                         "output_mount", "runtime_extensions", "profile")}
            execution.update(invocation="task", command=None, command_returncode=None,
                             storage={**original["storage"], "observations": []})
            child = {**runtime, "directory": task, "execution": execution,
                     "execution_file": task / "container_execution.json", "owns_image_refs": False}
            try:
                run_task(child, mounted(prepared), [], mounted(task), extension_arguments)
            except (RuntimeError, subprocess.CalledProcessError):
                # The experiment reads the terminal reason and keeps the failed procedure in its population.
                if not execution.get("finished_at") or cleanup_unconfirmed(execution.get("container_cleanup", {})):
                    raise


def main():
    project = Path(__file__).resolve().parents[1]
    profiles = json.loads(
        (project / "containers/profiles.json").read_text(encoding="utf-8")
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=profiles, default="core")
    parser.add_argument(
        "--build", action="store_true", help="Build the selected pinned runtime first"
    )
    parser.add_argument(
        "--memory",
        default="10g",
        help="Container memory cap: positive bytes or integer k/m/g (default 10g)",
    )
    parser.add_argument(
        "--setup-network",
        action="store_true",
        help="Explicit asset setup only; forbidden in task mode",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare Selection equations and export PNG/tables; never choose or read Final",
    )
    parser.add_argument(
        "--study-plan",
        help="Optional JSON for --compare, using the prepared problem and discoveries from this run",
    )
    parser.add_argument("--interpretation", action="store_true",
                        help="Also analyze the fixed representatives' behavior before publishing")
    parser.add_argument(
        "--runtime-extensions",
        help="Explicit trusted installed module/version JSON list for this task; never read from a model",
    )
    parser.add_argument(
        "--config",
        help="Run all configured engines using their runtime families and shared stages",
    )
    parser.add_argument("--prepared", help="Run from a frozen preparation directory or its run.json")
    parser.add_argument("--cross-validate", action="store_true",
                        help="Execute the prepared Study validation plan using each engine's declared profile")
    parser.add_argument(
        "--run-dir",
        help="New task or command-record directory; project-relative normally, output-root-relative externally; command cwd is unchanged",
    )
    parser.add_argument(
        "--output-root",
        default="results",
        help="Writable project results/build/data, or an explicit absolute dedicated external root mounted at /run-output",
    )
    parser.add_argument(
        "--storage-reserve",
        default="0",
        help="Additional free bytes to preserve per filesystem, optionally integer k/m/g; no search-budget changes",
    )
    parser.add_argument(
        "--storage-check-root",
        action="append",
        default=[],
        metavar="PATH",
        help="Also check this existing host filesystem directory (repeatable, read only, never mounted or deleted); use Docker/WSL backing location when known",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Command following --, e.g. python -m pytest -q",
    )
    args = parser.parse_args()
    if args.cross_validate and (not args.prepared or args.compare):
        parser.error("--cross-validate requires --prepared with a frozen validation plan")
    if args.config and args.prepared:
        parser.error("Choose --config or --prepared")
    if args.prepared and args.study_plan:
        parser.error("--prepared uses its frozen study plan")
    task_source = args.prepared or args.config
    if args.compare and not task_source:
        parser.error("--compare requires --config or --prepared")
    if args.study_plan and not args.compare:
        parser.error("--study-plan requires --compare")
    if args.interpretation and not args.compare:
        parser.error("--interpretation requires --compare")
    if args.runtime_extensions and not task_source:
        parser.error("--runtime-extensions requires --config or --prepared; command mode forwards its own CLI arguments")
    args.memory = args.memory.lower()
    if re.fullmatch(r"[1-9][0-9]*[kmg]?", args.memory) is None:
        parser.error("--memory requires positive bytes or an integer with k/m/g suffix")
    reserve_text = args.storage_reserve.lower()
    if re.fullmatch(r"(?:0|[1-9][0-9]*[kmg]?)", reserve_text) is None:
        parser.error(
            "--storage-reserve requires nonnegative bytes or an integer with k/m/g suffix"
        )
    reserve = int(reserve_text.rstrip("kmg")) * (
        1024 ** ({"k": 1, "m": 2, "g": 3}.get(reserve_text[-1], 0))
    )
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if task_source:
        if args.setup_network:
            raise ValueError(
                "Discovery/evaluation task mode always has networking disabled"
            )
        if not args.run_dir or command:
            raise ValueError("Task mode needs --run-dir and no trailing command")
    elif not command:
        parser.error("Provide a command after --")
    output, mounted_output = output_path(
        project, args.output_root, setup=args.setup_network and not task_source
    )
    capacity_roots = list(
        dict.fromkeys((project / value).resolve() for value in args.storage_check_root)
    )
    if any(not path.is_dir() for path in capacity_roots):
        raise ValueError(
            "Every --storage-check-root must be an existing accessible host directory"
        )
    run_base = output if mounted_output == "/run-output" else project
    declared = (
        Path(os.path.abspath(run_base / args.run_dir))
        if args.run_dir
        else (
            output
            / "executions"
            / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex)
        )
    )
    directory = declared.resolve()
    if directory != declared or not directory.is_relative_to(output):
        raise ValueError(
            "run-dir must stay within output-root without symlink redirection"
        )
    output.mkdir(parents=True, exist_ok=True)
    mount_arguments = [
        "docker",
        "run",
        "--init",
        "--pull=never",
        "--network",
        "bridge" if args.setup_network else "none",
        "--cpus",
        "4",
        "--memory",
        args.memory,
        "--mount",
        f"type=bind,source={project},target=/work,readonly",
        "--workdir",
        "/work",
    ]
    # Computation and its readable output share one result tree. Development
    # checks use an explicitly selected build tree; inputs remain read-only.
    if not args.setup_network:
        history, _ = output_path(project, "results/.observation-history")
        history.mkdir(parents=True, exist_ok=True)
        if history.is_relative_to(output):
            mounted_history = f"{mounted_output}/{history.relative_to(output).as_posix()}"
        else:
            mounted_history = "/observation-history"
            mount_arguments.extend(["--mount", f"type=bind,source={history},target={mounted_history}"])
        mount_arguments.extend([
            "--env", f"SYMBOLIC_OBSERVATION_HISTORY={mounted_history}/observations.sqlite3",
            "--env", f"SYMBOLIC_OBSERVATION_ROOTS=/work:{mounted_output}",
        ])
    mount_arguments.extend(
        ["--mount", f"type=bind,source={output},target={mounted_output}"]
    )
    images, image_refs = {}, {}
    run_tag = f"symbolic-handoff:run-{uuid4().hex}"
    execution_file = directory / "container_execution.json"
    extensions = None
    extension_arguments = []
    if args.runtime_extensions:
        extension_file = (project / args.runtime_extensions).resolve()
        if not extension_file.is_relative_to(project) or not extension_file.is_file():
            parser.error("--runtime-extensions must be an existing project file")
        extensions = (extension_file, hashlib.sha256(extension_file.read_bytes()).hexdigest())
        extension_arguments = ["--runtime-extensions", "/work/" + extension_file.relative_to(project).as_posix()]
    execution = {
        "images": images,
        "runtimes": {},
        "cpus": 4,
        "memory_limit": args.memory,
        "network": "bridge" if args.setup_network else "none",
        "status": "starting",
        "invocation": "task" if task_source else "command",
        "command": command or None,
        "command_returncode": None,
        "profile": None if task_source else args.profile,
        "output_mount": {"host": str(output), "container": mounted_output},
        "storage": {
            "reserve_bytes": reserve,
            "observations": [],
            "additional_host_roots": [str(path) for path in capacity_roots],
            "scratch": "Owned Linux /tmp directory inside each container; output-root only relocates results and host CID records",
            "docker_backing_host": {
                "available": False,
                "free_bytes": None,
                "reason": "Docker/WSL physical host backing is not identified by guest filesystem readings",
            },
        },
        "runtime_extensions": None if extensions is None else {
            "declaration_file": str(extensions[0]), "sha256": extensions[1],
            "scope": "explicit caller authorization; installed implementations are bound during prepare",
        },
    }


    runtime = {
        'args': args,
        'capacity_roots': capacity_roots,
        'directory': directory,
        'execution': execution,
        'execution_file': execution_file,
        'extensions': extensions,
        'image_refs': image_refs,
        'images': images,
        'mount_arguments': mount_arguments,
        'mounted_output': mounted_output,
        'output': output,
        'profiles': profiles,
        'project': project,
        'reserve': reserve,
        'run_tag': run_tag,
    }

    if not task_source:
        with execution_scope(runtime, "command"):
            invoke(runtime, args.profile, command)
            execution.update(status="command_finished")
        return
    source = (project / task_source).resolve()
    if args.prepared:
        if source.is_dir():
            source = (source / "run.json").resolve()
        if not source.is_file() or not (source.is_relative_to(project) or source.is_relative_to(output)):
            raise ValueError("Prepared run.json must be within the project or the declared output-root")
    elif not source.is_relative_to(project) or not source.is_file():
        raise ValueError("Config must be an existing project file")
    plan_argument = []
    if args.study_plan:
        study_plan = (project / args.study_plan).resolve()
        if not study_plan.is_relative_to(project) or not study_plan.is_file():
            parser.error("--study-plan must be an existing project file")
        plan_argument = [
            "--study-plan",
            "/work/" + study_plan.relative_to(project).as_posix(),
        ]
    container_dir = container_path(directory, project, output, mounted_output)
    if args.cross_validate:
        return run_validation_task(runtime, container_path(source, project, output, mounted_output), extension_arguments)
    return run_task(runtime, container_path(source, project, output, mounted_output),
                    plan_argument, container_dir, extension_arguments)


if __name__ == "__main__":
    raise SystemExit(main())
