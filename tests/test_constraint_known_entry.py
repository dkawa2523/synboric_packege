"""Known-relation benchmark input checks, not native search or model quality."""

import importlib.util
from copy import deepcopy
from pathlib import Path

import pytest
from ml_platform_symbolic import prepare_problem
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.engines.registry import get_engine
from ml_platform_symbolic.problem import problem_config


@pytest.fixture
def entry():
    path = Path(__file__).parents[1] / "benchmarks/constraints/prepare_inputs.py"
    spec = importlib.util.spec_from_file_location("constraint_known_entry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def settings(tmp_path, monkeypatch):
    # The input review verifies these fixture bytes, never loads a native model.
    monkeypatch.chdir(tmp_path)
    assets = tmp_path / "pretrained/e2e"
    assets.mkdir(parents=True)
    weights = assets / "fixture.bin"
    weights.write_bytes(b"input-review-only; not a native model")
    write_json(assets / "manifest.json", {
        "engine": "e2e", "source": "input-review fixture", "source_revision": "fixed-test-fixture",
        "directory": ".", "files": [{"path": weights.name, "size_bytes": weights.stat().st_size,
                                      "sha256": digest(weights)}],
    })
    return {
        "methods": {
            "pysr": {"niterations": 2, "seconds": 20},
            "parfam": {"family": "rational", "functions": [], "degree": 1, "maxiter": 2},
            "torchsisso": {"dimensional": True},
            "physo": {"epochs": 1, "batch_size": 8, "risk_factor": 0.25, "max_n_evaluations": 8},
            "e2e": {"operator_mask": True, "max_train_rows": None},
        },
        "operators": ["add", "sub", "mul", "div"],
        "max_nodes": 64,
        "arms": ["none", "search"], "response_enforcement": "hard",
    }


@pytest.mark.parametrize("engine", ["pysr", "parfam", "torchsisso", "e2e", "physo"])
def test_each_primary_adapter_receives_identity_known_relation_without_native_search(
    entry, settings, tmp_path, monkeypatch, engine,
):
    adapter = get_engine(engine)
    original = adapter.validate_request
    seen = []

    def validate(request, context):
        if request.equation_template is not None:
            seen.append(deepcopy(request.equation_template))
            assert request.variables[0]["id"] == "x0"
            assert request.equation_template["slots"]["h"]["arguments"] == [{"name": "x0", "unit": "1"}]
        return original(request, context)

    def forbidden(*args, **kwargs):
        raise AssertionError("Entry preparation must never run native discovery")

    monkeypatch.setattr(adapter, "validate_request", validate)
    monkeypatch.setattr(adapter, "discover", forbidden)
    before = deepcopy(settings)
    root = tmp_path / "campaign"
    configs = entry.prepare_inputs(root, [engine], [17], 60, test_seed=17001, known_relation=True, settings=settings)
    prepared = {arm: prepare_problem(path, run_dir=tmp_path / (arm + "-prepared")) for arm, path in configs.items()}
    assert seen and all(template == seen[0] for template in seen)
    assert settings == before
    for refs in prepared.values():
        cfg = problem_config(read_json(refs["run"]))
        assert cfg["constraints"]["equation_template"] == seen[0]
        assert cfg["search"]["engines"] == [engine]
        assert refs.get("final")
    assert not list(tmp_path.rglob("final_access.json"))


def test_unsupported_template_is_preserved_as_blocked_without_unconstrained_fallback(entry, settings, tmp_path):
    settings["methods"]["proged"] = {}
    configs = entry.prepare_inputs(tmp_path / "blocked", ["proged"], [17], 60, known_relation=True, settings=settings)
    prepared = {arm: prepare_problem(path, run_dir=tmp_path / (arm + "-prepared")) for arm, path in configs.items()}
    for refs in prepared.values():
        assert problem_config(read_json(refs["run"]))["constraints"]["equation_template"] is not None
        review = read_json(refs["review"])
        assert review["status"] == "blocked"
        issues = review["engines"]["proged"]
        assert any("template is unsupported" in issue["reason"] for key in (
            "declared_input_issues", "adapter_input_issues") for issue in issues[key])
    assert not list((tmp_path / "blocked").rglob("worker.log"))


def test_incompatible_template_profile_is_preserved_as_blocked(entry, settings, tmp_path):
    settings["methods"]["torchsisso"]["dimensional"] = False
    configs = entry.prepare_inputs(tmp_path / "blocked", ["torchsisso"], [17], 60, known_relation=True, settings=settings)
    prepared = {arm: prepare_problem(path, run_dir=tmp_path / (arm + "-prepared")) for arm, path in configs.items()}
    for refs in prepared.values():
        cfg = problem_config(read_json(refs["run"]))
        assert cfg["constraints"]["equation_template"] is not None
        assert cfg["search"]["engine_options"]["torchsisso"]["dimensional"] is False
        review = read_json(refs["review"])
        assert review["status"] == "blocked"
        issues = review["engines"]["torchsisso"]
        assert any("dimensional" in issue["reason"] for key in (
            "declared_input_issues", "adapter_input_issues") for issue in issues[key])
    assert not list((tmp_path / "blocked").rglob("worker.log"))
