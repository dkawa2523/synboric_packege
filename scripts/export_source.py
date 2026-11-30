"""Export current source into a new build directory, without Git history or local assets."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

TOP = (
    ".gitignore", ".gitattributes", ".dockerignore", "AGENTS.md", "pyproject.toml", "README.md",
    "pkgs/symbolic/pyproject.toml", "pkgs/symbolic/README.md",
    "pkgs/spdml_layer/src/ml_platform_spdml/symbolic.py", "tests/README.md", "data/README.md",
    "docs/figures/workflow.svg", "docs/figures/architecture.svg", "docs/figures/constraints.svg",
    "docs/figures/graph_detail_behavior.png", "docs/figures/graph_detail_structure_effects.png",
    "docs/figures/graph_detail_evidence.png",
)
# Only named public observations, origin records and maintained mechanism fixtures travel.
DATA_FILES = (
    'data/yacht/metadata.json',
    'data/yacht/source.sha256',
    'data/yacht/source.zip',
    'data/yacht/split.csv',
    'data/yacht/table.csv',
    'data/refraction/metadata.json',
    'data/refraction/raw/test.txt',
    'data/refraction/raw/train.txt',
    'data/refraction/raw/val.txt',
    'data/refraction/scorer-truth.json',
    'data/refraction/split.csv',
    'data/refraction/table.csv',
    'data/langmuir/metadata.json',
    'data/langmuir/original/data-README.md',
    'data/langmuir/original/langmuir_sun_et_al.dat',
    'data/langmuir/original/LICENSE',
    'data/langmuir/original/README.md',
    'data/langmuir/prepare.py',
    'data/langmuir/split.csv',
    'data/langmuir/table.csv',
    'data/noaa/CRND0103-2022-NC_Asheville_8_SSW.txt',
    'data/noaa/CRND0103-2023-NC_Asheville_8_SSW.txt',
    'data/noaa/excluded.csv',
    'data/noaa/metadata.json',
    'data/noaa/protocol.json',
    'data/noaa/split.csv',
    'data/noaa/table.csv',
    'data/noaa/external-2025/CRND0103-2025-NC_Asheville_8_SSW.txt',
    'data/noaa/external-2025/excluded.csv',
    'data/noaa/external-2025/metadata.json',
    'data/noaa/external-2025/request.json',
    'data/noaa/external-2025/table.csv',
    'data/noaa/external-2026/CRND0103-2026-NC_Asheville_8_SSW.txt',
    'data/noaa/external-2026/excluded.csv',
    'data/noaa/external-2026/metadata.json',
    'data/noaa/external-2026/request.json',
    'data/noaa/external-2026/table.csv',
    'data/nonlinear_noisy_ood/table.csv',
    'data/nonlinear_noisy_ood/split.csv',
    'data/nonlinear_noisy_ood/scorer_only.csv',
    'data/nonlinear_noisy_ood/scorer-reference.json',
    'data/nonlinear_noisy_ood/metadata.json',
    'data/dimensional_sparse/table.csv',
    'data/dimensional_sparse/split.csv',
    'data/dimensional_sparse/scorer_only.csv',
    'data/dimensional_sparse/scorer-reference.json',
    'data/dimensional_sparse/metadata.json',
    'data/nist/Chwirut2.dat',
    'data/nist/LICENSE-NIST-PD.txt',
    'data/exposure.json',
    'data/manifest.json',
)
MECHANISM_CASES = ("multiplicative", "positive_domain", "wrong_prior", "zero_factor")

# Explicit source roots only. Never walk results, build, runtime, weights, or private data.
ROOTS = ("docs", "examples", "benchmarks", "scripts", "pkgs/symbolic/src", "containers", "tests")
SUFFIXES = {".py", ".jl", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".csv", ".html", ".js", ".mjs", ".cjs", ".sh", ".ps1"}


def _runtime_module(package):
    import importlib.util

    spec = importlib.util.spec_from_file_location("symbolic_payload", package / "_version.py")
    payload = importlib.util.module_from_spec(spec)
    write_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(payload)
    finally:
        sys.dont_write_bytecode = write_bytecode
    return payload


def source_paths(project):
    paths = {project / name for name in (*TOP, *DATA_FILES)}
    package = project / "pkgs/symbolic/src/ml_platform_symbolic"
    payload = _runtime_module(package)
    paths.update(payload.runtime_files(package))
    for directory in ROOTS:
        paths.update(
            p for p in (project / directory).rglob("*")
            if p.is_file() and not p.is_symlink()
            and not {"__pycache__", "build", "dist"} & set(p.relative_to(project).parts)
            and not any(part.endswith((".egg-info", ".dist-info")) for part in p.relative_to(project).parts)
            and (p.suffix in SUFFIXES or p.name.startswith("Dockerfile"))
        )
    for case in MECHANISM_CASES:
        folder = project / "data/partial_equations/synthetic" / case
        paths.update(folder / "1729" / name for name in ("table.csv", "split.csv", "oracle_scoring_only.csv"))
        paths.add(folder / "spec.json")
    paths.update(project / "data/partial_equations" / name for name in ("files_sha256.json", "generator_environment.json"))
    return sorted(paths)


def source_identity(project, paths):
    """Record an export's version and Git state without changing the worktree."""
    version = tomllib.loads((project / "pkgs/symbolic/pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    try:
        def git(*arguments):
            return subprocess.check_output(["git", "-C", str(project), *arguments], stderr=subprocess.DEVNULL, text=True)

        commit = git("rev-parse", "--verify", "HEAD").strip()
        tracked = set(git("ls-files", "-z").split("\0"))
        missing = sum(path.relative_to(project).as_posix() not in tracked for path in paths)
        dirty = bool(git("status", "--porcelain"))
        state = {"available": True, "commit": commit, "working_tree_dirty": dirty,
                 "export_entries_not_tracked": missing, "commit_represents_export": not dirty and not missing}
    except (OSError, subprocess.CalledProcessError):
        state = {"available": False, "commit_represents_export": False}
    return {"package_version": version, "git": state}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if not output.is_relative_to((project / "build").resolve()):
        raise ValueError("Export must remain inside this project's build directory")
    paths = source_paths(project)
    for path in paths:
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 2_000_000:
            raise ValueError(f"Invalid source entry: {path.relative_to(project)}")
    output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for path in paths:
        rel = path.relative_to(project)
        dst = output / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
        hashes[rel.as_posix()] = hashlib.sha256(dst.read_bytes()).hexdigest()
    exported_package = output / "pkgs/symbolic/src/ml_platform_symbolic"
    runtime = _runtime_module(exported_package).runtime_identity(exported_package)
    (output / "SOURCE_MANIFEST.json").write_text(
        json.dumps({
            "scope": "Current internal source; no Git history, commit, publication or remote created",
            "rights": "Internal use/copy/handoff authority requires confirmation before distribution",
            "source_identity": source_identity(project, paths),
            "runtime": runtime,
            "files": hashes,
            "excluded": ["results", "build outputs", "runtime", "private data", "weights/indexes", "wheelhouse", "venv/cache", "secrets"],
        }, indent=2), encoding="utf-8",
    )
    print(f"Exported {len(hashes)} source files to {output}")


if __name__ == "__main__":
    main()
