"""Preflight/worker source coordinates; real boundaries, dummy asset bytes only."""
from copy import deepcopy

import numpy as np
import pytest
from ml_platform_symbolic.config import resolve_config as resolve_public_config
from ml_platform_symbolic.data import digest, prepare, read_json, write_json
from ml_platform_symbolic.engines import e2e
from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryResult
from ml_platform_symbolic.engines.runner import _worker, discovery_job, discovery_request
from ml_platform_symbolic.input_review import review_inputs


def test_mapped_public_preflight_matches_worker_coordinates(synthetic_problem, tmp_path, monkeypatch):
    cfg = deepcopy(synthetic_problem)
    cfg["data"]["domain"] = {"x": [0.1, 4.0]}
    cfg["input_map"] = {
        "kind": "affine_chart",
        "target_columns": ["u"],
        "target_units": {"u": "1"},
        "forward": {"matrix": [[2.0]], "offset": [3.0]},
        "inverse": {"matrix": [[0.5]], "offset": [-1.5]},
    }
    cfg["search"].update(
        engines=["e2e"],
        response_mode="search",
        engine_options={
            "e2e": {
                "rational_domain_admission": {
                    "column": "x",
                    "interval": [0.1, 4.0],
                    "max_calls": 20,
                    "max_total_operations": 10000,
                }
            }
        },
    )
    cfg["requirements"]["allowed_operators"] = ["add", "sub", "mul", "div", "rootn"]
    cfg['requirements']['required_responses'].update(points=[{'x': 1.0}], bounds=[-100.0, 100.0], enforcement='hard')
    assets = tmp_path / "assets"
    assets.mkdir()
    weights = assets / "dummy.pt"
    weights.write_bytes(b"fixture only; never deserialize")
    manifest = write_json(
        assets / "manifest.json",
        {
            "engine": "e2e",
            "source": "coordinate test fixture",
            "source_revision": "fixed-test-fixture",
            "directory": ".",
            "files": [{"path": weights.name, "size_bytes": weights.stat().st_size, "sha256": digest(weights)}],
        },
    )
    cfg["model_assets"] = {"e2e": {"manifest_file": str(manifest)}}
    before = deepcopy(cfg)
    seen = []
    original = e2e.validate_request

    def validate(request, context):
        seen.append((deepcopy(request), deepcopy(context.provenance)))
        return original(request, context)

    monkeypatch.setattr(e2e, "validate_request", validate)
    review = review_inputs(deepcopy(cfg))
    assert review["status"] == "inputs_valid" and review["attempts"]["e2e/42"]["adapter_validation"] == "passed"
    assert cfg == before
    preflight_request, preflight = seen[-1]
    refs = prepare(resolve_public_config(cfg), tmp_path / "prepare")
    job = discovery_job(refs, read_json(refs["run"]), "e2e", 42)
    request = discovery_request(job)
    assert request.variables[0]["column"] == "u"
    # Demonstrate the old empty-provenance failure, not merely a spy assertion.
    with pytest.raises(NotImplementedError, match="matching public source"):
        original(request, DiscoveryContext(tmp_path, assets_dir=assets))
    worker_inputs = []

    def discover(request, context):
        worker_inputs.append((deepcopy(request), deepcopy(context.provenance)))
        original(request, context)
        return DiscoveryResult([], "failed", {"native_execution_status": "not_started",
                                              "scope": "coordinate boundary test; no native execution"})

    monkeypatch.setattr(e2e, "discover", discover)
    job_dir = tmp_path / "worker"
    job_dir.mkdir()
    job_path = write_json(job_dir / "job.json", job)
    _worker(job_path)
    assert len(worker_inputs) == 1
    worker_request, worker_context = worker_inputs[0]
    for key in ("X", "y", "row_ids"):
        np.testing.assert_array_equal(getattr(preflight_request, key), getattr(worker_request, key))
    for key in ("variables", "target", "operators", "limits", "options", "fixed_constants", "domain", "equation_template", "seed"):
        assert getattr(preflight_request, key) == getattr(worker_request, key)
    assert len(worker_request.X) == 36
    np.testing.assert_allclose(worker_request.X[:, 0], 2 * np.linspace(0.5, 3, 60)[:36] + 3)
    assert set(worker_request.row_ids) == {f"r{i}" for i in range(36)}
    assert worker_request.operators == ["add", "sub", "mul", "div"]
    for key in ["public_units", "unit_coordinates", "input_geometry"]:
        assert preflight[key] == worker_context[key] == job[key]
    assert preflight["input_geometry"]["source_variables"][0]["column"] == "x"
    assert read_json(job_dir / "worker_result.json")["native_execution_status"] == "not_started"
