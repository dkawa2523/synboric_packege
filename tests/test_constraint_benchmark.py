"""Benchmark inputs and the common fixed-audit boundary, not native model quality."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import compare_equations, create_study, prepare_problem, run_discovery, score_representatives
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.problem import constraint_limits, load_problem


def entry(relative, name):
    path = Path(__file__).parents[1] / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def benchmark():
    return entry("benchmarks/constraints/prepare_inputs.py", "response_input_benchmark")


def settings():
    return read_json(Path(__file__).parents[1] / "benchmarks/constraints/settings-main.json")


def test_paired_inputs_use_common_preparation_and_keep_separate_response_points(tmp_path):
    root = tmp_path / "inputs"
    protocol = {**settings(), "arms": ["none", "filter", "search"], "response_enforcement": "soft"}
    configs = benchmark().prepare_inputs(root, protocol, engines=["pysr", "parfam"])
    refs = {arm: prepare_problem(path, run_dir=tmp_path / arm) for arm, path in configs.items()}
    prepared = {arm: read_json(paths["run"]) for arm, paths in refs.items()}
    for partition in ("train", "selection", "final"):
        assert len({p["partition_hashes"][partition] for p in prepared.values()}) == 1
    cfg = {arm: constraint_limits(p["requirements"]) for arm, p in prepared.items()}
    assert not cfg["none"]["probes"]
    assert {k: v for k, v in cfg["filter"].items() if k != "response_enforcement"} == {
        k: v for k, v in cfg["search"].items() if k != "response_enforcement"}
    assert cfg["filter"]["response_enforcement"] is None
    assert cfg["search"]["response_enforcement"] == "soft"
    search_points = {p["x"] for p in cfg["search"]["probes"]}
    checks = read_json(root / "response-checks.json")
    check_points = {p["x"] for p in checks["conditions"]["probes"]}
    assert len(check_points) == 103 and search_points.isdisjoint(check_points)
    with np.load(refs["search"]["train"]) as data:
        assert data["X"].max() < .65 and len(data["X"]) == 16
    assert len(pd.read_csv(root / "data.csv")) == 182
    assert pd.read_csv(root / "split.csv").partition.value_counts().to_dict() == {
        "final": 142, "selection": 24, "train": 16}
    assert checks["source_table_sha256"] == prepared["search"]["data_sha256"]
    assert checks["source_split_sha256"] == prepared["search"]["split_sha256"]


def test_input_generation_does_not_overwrite_existing_inputs(tmp_path):
    module = benchmark()
    root = tmp_path / "inputs"
    protocol = settings()
    with pytest.raises(ValueError, match="configured in the response settings"):
        module.prepare_inputs(root, protocol, engines=["not_configured"])
    assert not root.exists()
    module.prepare_inputs(root, protocol, engines=["pysr"])
    original = (root / "data.csv").read_bytes()
    with pytest.raises(FileExistsError):
        module.prepare_inputs(root, protocol, engines=["pysr"])
    assert (root / "data.csv").read_bytes() == original


def test_known_outer_relation_is_identical_across_response_arms(tmp_path):
    root = tmp_path / "inputs"
    protocol = settings()
    protocol.update(arms=["none", "filter", "search"], test_seed=34091)
    protocol["methods"] = {"pysr": protocol["methods"]["pysr"], "template_enumeration": {"max_structures": 32}}
    paths = benchmark().prepare_inputs(root, protocol, known_relation=True)
    configs = [load_problem(prepare_problem(path, run_dir=tmp_path / arm)["run"])
               for arm, path in paths.items()]
    templates = [cfg["requirements"]["equation_template"] for cfg in configs]
    assert templates[0] == templates[1] == templates[2]
    assert all(cfg["config"]["search"]["engines"] == ["pysr", "template_enumeration"] for cfg in configs)
    assert "response-checks.json" not in str(configs)
    assert read_json(root / "study-plan.json")["final_history"] == "known_exposed"


@pytest.mark.parametrize("case", ["multiplicative", "positive_domain", "wrong_prior", "zero_factor"])
def test_partial_inputs_keep_predeclared_domain_and_original_observations(case, tmp_path):
    from ml_platform_symbolic.domains import region_mask
    module = entry("benchmarks/partial_equations/prepare_inputs.py", "partial_input_benchmark")
    root = tmp_path / "inputs"
    path = module.prepare_inputs(root, [case], ["template_enumeration"], 30, 32)[case]
    refs = prepare_problem(path, run_dir=tmp_path / "prepared")
    cfg = load_problem(refs["run"])["config"]
    assert "final" in refs and cfg["evaluation"]["mode"] == "holdout"
    assert read_json(path.with_name("study-plan.json"))["final_history"] == "known_exposed"
    frame = pd.read_csv(root / case / "data.csv")
    split = pd.read_csv(root / case / "split.csv")
    extra = frame[frame.region == "extrapolation"]
    assert len(extra) == 32 and (extra[["x", "z"]].to_numpy() > 1.).all()
    domain = {"kind": "box", "columns": ["x", "z"], "bounds": [[-1., 2.], [-1., 2.]]}
    assert region_mask(extra[["x", "z"]].to_numpy(), domain).all()
    assert not region_mask(extra[["x", "z"]].to_numpy(), {**domain, "bounds": [[-1., 1.], [-1., 1.]]}).any()
    with np.load(refs["train"]) as arrays:
        assert np.abs(arrays["X"]).max() <= 1. and len(arrays["X"]) == 120
    assert not set(extra.sample_id) & set(split[split.partition.isin(["train", "selection"])].sample_id)


def test_main_five_preserve_options_split_and_explicit_hard_intent(tmp_path):
    protocol = settings()
    root = tmp_path / "inputs"
    configs = benchmark().prepare_inputs(root, protocol)
    refs = {arm: prepare_problem(path, run_dir=tmp_path / arm) for arm, path in configs.items()}
    none, search = [read_json(refs[arm]["run"]) for arm in ("none", "search")]
    assert set(configs) == {"none", "search"}
    assert none["partition_hashes"] == search["partition_hashes"]
    cfg = search["config"]
    assert search["requirements"]["required_responses"]["enforcement"] == "hard"
    assert search["requirements"]["max_nodes"] == 64
    assert cfg["search"]["engine_options"] == protocol["methods"]
    assert cfg["search"]["seeds"] == [protocol["seed"]]
    assert cfg["search"]["max_wall_seconds"] == protocol["max_wall_seconds"]
    assert set(cfg["search"]["engines"]) == {"pysr", "parfam", "torchsisso", "e2e", "physo"}


def test_separate_response_grid_reuses_frozen_common_audit(tmp_path, monkeypatch):
    root = tmp_path / "inputs"
    configs = benchmark().prepare_inputs(root, {**settings(), "methods": {"mean": {}, "linear": {}}})
    plan = read_json(root / "study-plan.json")
    refs = prepare_problem(configs["none"], run_dir=tmp_path / "prepare", study_plan=plan)
    sources = [{"discovery": run_discovery(refs, engine, 17, tmp_path / "discovery" / engine)["summary"]}
               for engine in ("mean", "linear")]
    study = create_study({"prepared_run": refs["run"], "sources": sources, **plan}, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    audit = score_representatives(study, comparison_dir=comparison, run_dir=tmp_path / "audit")
    module = entry("benchmarks/constraints/check_response.py", "separate_response_check")
    audit_hash = digest(audit / "audit.json")

    def forbidden(*args, **kwargs):
        raise AssertionError("A response-grid check must not rescore observations")

    monkeypatch.setattr("ml_platform_symbolic.selection._score_frozen_pool", forbidden)
    result = read_json(module.check_response(comparison, audit, root / "response-checks.json", tmp_path / "checks"))
    assert len(result["results"]) == 2
    passed = {row["id"].split("/")[0]: row["passed"] for row in result["results"]}
    assert passed == {"mean": True, "linear": False}
    assert result["audit_sha256"] == audit_hash
    assert digest(audit / "audit.json") == audit_hash
    write_json(root / "response-checks.json", {})
    with pytest.raises(ValueError, match="differs"):
        module.check_response(comparison, audit, root / "response-checks.json", tmp_path / "changed")
    assert not (tmp_path / "changed").exists()
