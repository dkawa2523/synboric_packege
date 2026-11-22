"""A saved job's unit meanings apply during preparation, native calls and recovery."""

from types import SimpleNamespace

import numpy as np
from ml_platform_symbolic.data import read_json, write_json
from ml_platform_symbolic.engines import runner
from ml_platform_symbolic.engines.base import DiscoveryRequest, DiscoveryResult
from ml_platform_symbolic.units import UNIT_RESOLVER, unit_spec


def coordinates():
    return {"unit_coordinates": {"unit_resolver": UNIT_RESOLVER}}


def test_saved_policy_applies_while_building_execution_constraints(synthetic_config, tmp_path, monkeypatch):
    from ml_platform_symbolic.config import _resolve_config as resolve_config
    from ml_platform_symbolic.data import prepare

    refs = prepare(resolve_config(synthetic_config), tmp_path / "prepared")
    provenance = read_json(refs["run"])
    observed = []
    original = runner.execution_constraints

    def constraints(*args):
        observed.append(unit_spec("J") is not None)
        return original(*args)

    monkeypatch.setattr(runner, "execution_constraints", constraints)
    runner.discovery_job(refs, provenance, "dictionary", 42)
    assert observed == [True]
    assert unit_spec("J") is not None


def test_saved_policy_is_used_for_unit_search_preflight():
    job = {
        **coordinates(), "engine": "pysr", "limits": {"unit_search": True},
        "options": {"unit_mode": "hard"}, "operators": ["add"],
        "variables": [{"id": "x", "column": "x", "unit": "J"}], "target": {"unit": "J"},
    }
    capability = {"operators": ["add"], "requires_assets": False,
                  "unit_search": {"choices": {"unit_mode": ["hard"]}}}
    issues = runner.engine_input_issues(job, capability)
    assert not issues
    assert unit_spec("J") is not None  # The saved policy must not leak into the next job.


def test_worker_keeps_policy_through_adapter_and_result_persistence(tmp_path, monkeypatch):
    observed = []
    job = {**coordinates(), "engine": "probe", "seed": 17,
           "operators": ["add"], "limits": {"max_wall_seconds": 60}}
    search = DiscoveryRequest(np.ones((2, 1)), np.ones(2), np.arange(2),
        [{"id": "x", "column": "x", "unit": "J"}], {"unit": "J"}, ["add"], job["limits"], 17, {})
    monkeypatch.setattr(runner, "discovery_request", lambda _: search)

    def discover(request, context):
        observed.append(("discover", unit_spec("J") is not None))
        return DiscoveryResult([], "ok", {})

    module = SimpleNamespace(discover=discover,
        capabilities=lambda: {"operators": ["add"], "requires_assets": False})
    monkeypatch.setattr(runner, "get_engine", lambda _: module)

    def persist(*args):
        observed.append(("persist", unit_spec("J") is not None))
        return {"status": "ok"}

    monkeypatch.setattr(runner, "_persist_result", persist)
    path = write_json(tmp_path / "job.json", job)
    runner._worker(path)
    assert read_json(tmp_path / "engine_summary.json")["status"] == "ok"
    assert observed == [("discover", True), ("persist", True)]
    assert unit_spec("J") is not None


def test_recovery_reads_checkpoint_with_saved_unit_meanings(tmp_path, monkeypatch):
    observed = []

    def load(*args, **kwargs):
        observed.append(unit_spec("J") is not None)
        return None

    monkeypatch.setattr(runner, "load_progress", load)
    job = {**coordinates(), "variables": [], "engine": "mean"}
    assert runner._recover_completed(tmp_path / "job.json", job, tmp_path, {}, "hard_wall_limit") is None
    assert observed == [True]
    assert unit_spec("J") is not None
