"""Identify the executing package rather than stale metadata in a mounted runtime."""

import hashlib
import json
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def package_identity(package=None):
    package = Path(__file__).resolve().parent if package is None else Path(package)
    try:
        installed = version("ml-platform-symbolic")
    except PackageNotFoundError:
        installed = None
    source = package.parent.parent / "pyproject.toml"
    if package.parent.name == "src" and source.is_file():
        project = tomllib.loads(source.read_text(encoding="utf-8"))["project"]
        if project.get("name") == "ml-platform-symbolic":
            return {"version": project["version"], "mode": "source", "installed_metadata_version": installed}
    if installed is None:
        raise PackageNotFoundError("Executing symbolic package has neither source metadata nor an installed distribution")
    return {"version": installed, "mode": "installed", "installed_metadata_version": installed}


def is_runtime_file(path):
    """Recognize a package-relative executable or offline renderer asset."""
    return (
        not {"__pycache__", "build", "dist"} & set(path.parts)
        and (path.suffix in {".py", ".jl", ".html", ".js", ".mjs"} or path.parts[:1] == ("math_render",))
    )


def runtime_files(package):
    """One payload inventory, including the bounded offline math renderer assets."""
    package = Path(package)
    return sorted(
        path for path in package.rglob("*")
        if path.is_file() and is_runtime_file(path.relative_to(package))
    )


def runtime_identity(package=None):
    """Identify common executable payload, independently of native dependencies.

    Paths are part of the digest: renamed, missing, added and changed runtime
    files must all differ. Documentation, caches and build products are excluded.
    This module uses only the standard library so the host and image can use the
    same reader without importing the numerical package or trusting an old API.
    """
    package = Path(__file__).resolve().parent if package is None else Path(package)
    files = {
        path.relative_to(package).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in runtime_files(package)
    }
    if "__init__.py" not in files:
        raise ValueError("Runtime package has no executable payload")
    payload = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"version": package_identity(package)["version"], "payload_sha256": hashlib.sha256(payload).hexdigest(),
            "runtime_files": len(files)}


if __name__ == "__main__":
    from importlib.util import find_spec

    spec = find_spec("ml_platform_symbolic")
    if spec is None or spec.origin is None:
        raise ValueError("Runtime package is not installed in this image")
    package = Path(spec.origin).resolve().parent
    print(json.dumps({**runtime_identity(package), "package": str(package)}))
