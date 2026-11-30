from copy import deepcopy

import pytest
from ml_platform_symbolic.assets import verify_assets
from ml_platform_symbolic.data import digest, write_json


@pytest.mark.parametrize("case", ["not_object", "files_object", "entry_scalar", "path_missing", "size_bool", "bad_hash", "duplicate", "traversal", "valid"])
def test_asset_manifest_rejects_ambiguous_shape_and_identity(tmp_path, case):
    asset = tmp_path / "weights.bin"
    asset.write_bytes(b"fixture data, never deserialized")
    manifest = {"engine": "e2e", "source": "local fixture", "source_revision": "fixed-v1", "directory": ".",
                "files": [{"path": asset.name, "size_bytes": asset.stat().st_size, "sha256": digest(asset)}]}
    if case == "not_object":
        manifest = []
    elif case == "files_object":
        manifest["files"] = {"weights.bin": "ignored"}
    elif case == "entry_scalar":
        manifest["files"] = ["weights.bin"]
    elif case == "path_missing":
        manifest["files"][0].pop("path")
    elif case == "size_bool":
        manifest["files"][0]["size_bytes"] = True
    elif case == "bad_hash":
        manifest["files"][0]["sha256"] = "not-a-hash"
    elif case == "duplicate":
        manifest["files"].append(deepcopy(manifest["files"][0]))
        manifest["files"][1]["path"] = "./weights.bin"
    elif case == "traversal":
        manifest["files"][0]["path"] = "../weights.bin"
    path = write_json(tmp_path / "assets.json", manifest)
    if case == "valid":
        directory, verified = verify_assets(path, "e2e")
        assert directory == tmp_path and verified["manifest_sha256"] == digest(path)
    else:
        with pytest.raises(ValueError):
            verify_assets(path, "e2e")


def symlink_or_skip(link, target):
    try:
        link.symlink_to(target)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows host does not grant symbolic-link creation privilege")
        raise


@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
def test_verified_asset_snapshot_and_blob_may_share_storage(tmp_path, link_kind):
    blob = tmp_path / "blob.bin"
    blob.write_bytes(b"shared verified checkpoint bytes")
    snapshot = tmp_path / "snapshot.bin"
    if link_kind == "symlink":
        symlink_or_skip(snapshot, blob)
    else:
        snapshot.hardlink_to(blob)
    manifest = {"engine": "rasr", "source": "local HF cache fixture", "source_revision": "fixed-v1",
                "directory": ".", "files": [
                    {"path": path.name, "size_bytes": path.stat().st_size, "sha256": digest(path)}
                    for path in (blob, snapshot)]}
    path = write_json(tmp_path / "assets.json", manifest)
    directory, verified = verify_assets(path, "rasr")
    assert directory == tmp_path and len(verified["files"]) == 2


def test_asset_symlink_must_still_resolve_inside_declared_directory(tmp_path):
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"not in assets root")
    directory = tmp_path / "assets"
    directory.mkdir()
    link = directory / "link.bin"
    symlink_or_skip(link, outside)
    manifest = {"engine": "rasr", "source": "local fixture", "source_revision": "fixed-v1", "directory": "assets",
                "files": [{"path": "link.bin", "size_bytes": outside.stat().st_size, "sha256": digest(outside)}]}
    path = write_json(tmp_path / "assets.json", manifest)
    with pytest.raises(ValueError, match="Invalid/missing/duplicate"):
        verify_assets(path, "rasr")


@pytest.mark.parametrize("change", ["bytes", "manifest"])
def test_preflight_binds_assets_to_worker_and_recovery(synthetic_problem, tmp_path, monkeypatch, change):
    from ml_platform_symbolic import prepare_problem
    from ml_platform_symbolic.data import read_json
    from ml_platform_symbolic.engines import dictionary, runner

    asset = tmp_path / "weights"
    asset.write_bytes(b"original")
    manifest = {"engine": "dictionary", "source": "asset binding test", "source_revision": "revision-1",
                "directory": ".", "files": [{"path": asset.name, "size_bytes": asset.stat().st_size, "sha256": digest(asset)}]}
    path = write_json(tmp_path / "asset-manifest.json", manifest)
    synthetic_problem["model_assets"] = {"dictionary": {"manifest_file": str(path)}}
    caps = {**dictionary.capabilities(), "requires_assets": True}
    monkeypatch.setattr(dictionary, "capabilities", lambda: caps)
    monkeypatch.setattr(dictionary, "discover", lambda *_: pytest.fail("Changed assets reached native search"))
    refs = prepare_problem(synthetic_problem, run_dir=tmp_path / "prepared")
    job = runner.discovery_job(refs, read_json(refs["run"]), "dictionary", 42)
    assert not job["preflight"]["reason"]
    job_path = write_json(tmp_path / "attempt/job.json", job)

    if change == "bytes":
        asset.write_bytes(b"modified")
        message = "checksum/size mismatch"
    else:
        write_json(path, {**manifest, "source_revision": "revision-2"})
        message = "asset integrity differs"
    runner._worker(job_path)
    summary = read_json(job_path.with_name("worker_result.json"))
    assert summary["native_execution_status"] == "not_started" and message in summary["reason"]
    with pytest.raises(ValueError, match=message):
        runner.verify_recovery_runtime(job)
    previous_review = digest(refs["review"])
    task = tmp_path / "renewed"
    state = runner.prepare_discovery_task(refs, run_dir=task)
    reviewed = read_json(task / state["review"])["attempts"]["dictionary/42"]
    assert digest(refs["review"]) == previous_review
    if change == "bytes":
        assert reviewed["status"] == "blocked" and "checksum/size mismatch" in state["blocked"]["dictionary/42"]
    else:
        assert reviewed["status"] == "inputs_valid"
        assert reviewed["asset_verification"]["manifest_sha256"] == digest(path)
