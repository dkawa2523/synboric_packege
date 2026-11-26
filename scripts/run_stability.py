"""Run explicit stability draws through the normal launcher and fixed profiles."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--memory", default="10g")
    parser.add_argument("--runtime-extensions", help="Explicit trusted runtime extension declarations")
    args = parser.parse_args()
    root = (project / args.run_dir).resolve()
    if not root.is_relative_to(project / "results"):
        parser.error("Stability run-dir must be inside project results")
    if root.exists():
        parser.error("Stability run-dir must be new")

    def guest(value):
        value = (project / value).resolve()
        if not value.is_relative_to(project):
            raise ValueError("Input must be a project file or frozen run")
        return "/work/" + value.relative_to(project).as_posix()

    launcher = [sys.executable, str(project / "scripts/run_linux.py"), "--memory", args.memory]
    build = ["--build"] if args.build else []
    extension = ["--runtime-extensions", args.runtime_extensions] if args.runtime_extensions else []
    guest_extension = ["--runtime-extensions", guest(args.runtime_extensions)] if args.runtime_extensions else []
    subprocess.run([*launcher, *build, "--profile", "core", "--run-dir", str(root / "prepare-execution"), "--",
        "python", "-m", "ml_platform_symbolic", "stability-prepare", guest(args.prepared),
        "--options", guest(args.plan), "--run-dir", guest(root / "experiment"), *guest_extension], cwd=project, check=True)
    experiment = root / "experiment"
    manifest = json.loads((experiment / "experiment.json").read_text(encoding="utf-8"))
    failures = []
    for run in manifest["runs"]:
        task = experiment / run["task"]
        if run["operation"] == "discover":
            command = [*launcher, *build, "--prepared", str(experiment / run["prepared"]),
                       "--run-dir", str(task), "--compare", *extension]
        else:
            command = [*launcher, "--profile", "core", "--run-dir", str(root / "executions" / run["run_id"]), "--",
                       "python", "-m", "ml_platform_symbolic", "stability-fit", guest(experiment),
                       "--id", run["run_id"], "--run-dir", guest(task), *guest_extension]
        completed = subprocess.run(command, cwd=project)
        if completed.returncode:
            failures.append({"run_id": run["run_id"], "returncode": completed.returncode})
    # Partial experiments are still inspectable; every scheduled run remains in the result.
    subprocess.run([*launcher, "--profile", "core", "--run-dir", str(root / "aggregate-execution"), "--",
        "python", "-m", "ml_platform_symbolic", "stability-compare", guest(experiment),
        "--run-dir", guest(root / "result"), *guest_extension], cwd=project, check=True)
    subprocess.run([*launcher, "--profile", "core", "--run-dir", str(root / "output-execution"), "--",
        "python", "-m", "ml_platform_symbolic", "outputs", guest(root / "result"),
        "--output", guest(root / "outputs"), *guest_extension], cwd=project, check=True)
    print(json.dumps({"output": str(root / "outputs"), "failed_attempts": failures}, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
