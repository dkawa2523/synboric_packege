"""One atomic, data-only completed-native-iteration snapshot. No optimizer resume."""

import base64
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from ..data import _snapshot, atomic_open, decode_json, digest
from .base import Candidate, DiscoveryResult, result_evidence, validate_result_evidence

_MAX_SNAPSHOT_BYTES = 64_000_000


def save_progress(job_path, result, provenance, probe_tables, expected_job_sha256=None):
    """Keep the previous readable snapshot if this update exceeds the reader's limit."""
    directory = Path(job_path).parent.resolve()
    with _snapshot(job_path, expected_job_sha256, name="Checkpoint discovery job") as (stream, job_sha256):
        variables = decode_json(stream.read())["variables"]
    summary = result_evidence(result, probe_tables, variables)
    if len(result.native_artifacts) > 32:
        raise ValueError("Too many native progress artifacts")
    files = {}
    for name, filename in result.native_artifacts.items():
        source = Path(filename).resolve()
        if not source.is_relative_to(directory) or source.stat().st_size > 20_000_000:
            raise ValueError("Native progress artifacts must be bounded local data")
        files[name] = {"name": source.name, "bytes": base64.b64encode(source.read_bytes()).decode("ascii")}
    payload = {
        "job_sha256": job_sha256,
        "candidates": [asdict(c) for c in result.candidates],
        "summary": summary,
        "artifacts": files,
        "provenance": provenance,
    }
    content = json.dumps(payload, allow_nan=False, sort_keys=True)
    record = {"payload": payload, "sha256": hashlib.sha256(content.encode()).hexdigest()}
    encoded = json.dumps(record, allow_nan=False).encode("utf-8")
    if len(encoded) > _MAX_SNAPSHOT_BYTES:
        return False
    target = directory / "completed_progress.json"
    with atomic_open(target, mode="wb") as stream:
        stream.write(encoded)
    return True


def load_progress(job_path, variables, *, validate=None, expected_job_sha256=None):
    directory = Path(job_path).parent
    target = directory / "completed_progress.json"
    if not target.exists():
        return None
    if target.stat().st_size > _MAX_SNAPSHOT_BYTES:
        raise ValueError("Completed progress exceeds data resource limit")
    record = json.loads(target.read_text(encoding="utf-8"))
    payload = record["payload"]
    content = json.dumps(payload, allow_nan=False, sort_keys=True)
    actual_job_sha256 = digest(job_path)
    if (hashlib.sha256(content.encode()).hexdigest() != record["sha256"] or payload["job_sha256"] != actual_job_sha256
            or expected_job_sha256 is not None and expected_job_sha256 != actual_job_sha256):
        raise ValueError("Completed progress identity/checksum mismatch")
    candidates = [Candidate(**v) for v in payload["candidates"]]
    validate_result_evidence(candidates, payload["summary"], variables)
    if validate is not None:
        validate(candidates, payload["provenance"])
    artifacts = {}
    for index, (name, item) in enumerate(payload["artifacts"].items()):
        # Never trust incoming path names or execute any saved content.
        output = directory / "recovered_native" / f"{index}_{Path(item['name']).name}"
        if output.parent.is_symlink() or output.is_symlink():
            raise ValueError("Native progress artifact destination must be local data")
        output.parent.mkdir(exist_ok=True)
        with atomic_open(output, mode="wb") as stream:
            stream.write(base64.b64decode(item["bytes"], validate=True))
        artifacts[name] = str(output)
    summary = payload["summary"]
    result = DiscoveryResult(candidates, "partial" if candidates or summary.get("native_outputs") else "timeout",
                             summary, artifacts)
    return result, payload["provenance"], record["sha256"]
