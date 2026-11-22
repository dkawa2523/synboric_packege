"""Benchmark inputs and the common fixed-audit boundary, not native model quality."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import compare_equations, create_study, prepare_problem, run_discovery, score_representatives
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.problem import problem_config


def entry(relative, name):
    path = Path(__file__).parents[1] / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def benchmark():
    return entry("benchmarks/constraints/prepare_inputs.py", "response_input_benchmark")


def test_paired_inputs_use_common_preparation_and_keep_separate_response_points(tmp_path):
    root = tmp_path / "inputs"
    configs = benchmark().prepare_inputs(root, ["pysr", "parfam"], [17], 60)
    refs = {arm: prepare_problem(path, run_dir=tmp_path / arm) for arm, path in configs.items()}
    prepared = {arm: read_json(paths["run"]) for arm, paths in refs.items()}
    for partition in ("train", "selection", "final"):
        assert len({p["partition_hashes"][partition] for p in prepared.values()}) == 1
    cfg = {arm: problem_config(p) for arm, p in prepared.items()}
    assert not cfg["none"]["constraints"]["probes"]
    assert {k: v for k, v in cfg["filter"]["constraints"].items() if k != "response_enforcement"} == {
        k: v for k, v in cfg["search"]["constraints"].items() if k != "response_enforcement"}
    assert cfg["filter"]["constraints"]["response_enforcement"] is None
    assert cfg["search"]["constraints"]["response_enforcement"] == "soft"
    search_points = {p["x"] for p in cfg["search"]["constraints"]["probes"]}
    check_points = {p["x"] for p in read_json(root / "response-checks.json")["probes"]}
    assert len(check_points) == 103 and search_points.isdisjoint(check_points)
    with np.load(refs["search"]["train"]) as data:
        assert data["X"].max() < .65 and len(data["X"]) == 16
    assert len(pd.read_csv(root / "data.csv")) == 182
    assert pd.read_csv(root / "split.csv").partition.value_counts().to_dict() == {
        "final": 142, "selection": 24, "train": 16}
    assert prepared["search"]["source_metadata"]["response_checks_sha256"] == digest(root / "response-checks.json")


def test_input_generation_does_not_overwrite_existing_inputs(tmp_path):
    module = benchmark()
    root = tmp_path / "inputs"
    module.prepare_inputs(root, ["pysr"], [17], 60)
    original = (root / "data.csv").read_bytes()
    with pytest.raises(FileExistsError):
        module.prepare_inputs(root, ["pysr"], [17], 60)
    assert (root / "data.csv").read_bytes() == original


def test_known_outer_relation_is_identical_across_response_arms(tmp_path):
    root = tmp_path / "inputs"
    paths = benchmark().prepare_inputs(root, ["pysr", "template_enumeration"], [17], 60,
                                       test_seed=34091, known_relation=True)
    configs = [problem_config(read_json(prepare_problem(path, run_dir=tmp_path / arm)["run"]))
               for arm, path in paths.items()]
    templates = [cfg["constraints"]["equation_template"] for cfg in configs]
    assert templates[0] == templates[1] == templates[2]
    assert all(cfg["search"]["engines"] == ["pysr", "template_enumeration"] for cfg in configs)
    assert "response_checks_sha256" not in str(configs)
    assert read_json(root / "study-plan.json")["final_history"] == "known_exposed"


@pytest.mark.parametrize("case", ["multiplicative", "positive_domain", "wrong_prior", "zero_factor"])
def test_partial_inputs_keep_predeclared_domain_and_original_observations(case, tmp_path):
    from ml_platform_symbolic.domains import region_mask
    module = entry("benchmarks/partial_equations/prepare_inputs.py", "partial_input_benchmark")
    root = tmp_path / "inputs"
    path = module.prepare_inputs(root, [case], ["template_enumeration"], 30, 32)[case]
    refs = prepare_problem(path, run_dir=tmp_path / "prepared")
    cfg = problem_config(read_json(refs["run"]))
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
    settings = read_json(Path(__file__).parents[1] / "benchmarks/constraints/settings-main.json")
    root = tmp_path / "inputs"
    configs = benchmark().prepare_inputs(root, list(settings["methods"]), [17], 600, settings=settings)
    refs = {arm: prepare_problem(path, run_dir=tmp_path / arm) for arm, path in configs.items()}
    none, search = [read_json(refs[arm]["run"]) for arm in ("none", "search")]
    assert set(configs) == {"none", "search"}
    assert none["partition_hashes"] == search["partition_hashes"]
    cfg = problem_config(search)
    assert cfg["constraints"]["response_enforcement"] == "hard"
    assert cfg["constraints"]["max_nodes"] == 64
    assert cfg["search"]["engine_options"] == settings["methods"]
    assert set(cfg["search"]["engines"]) == {"pysr", "parfam", "torchsisso", "e2e", "physo"}


def test_separate_response_grid_reuses_frozen_common_audit(tmp_path, monkeypatch):
    root = tmp_path / "inputs"
    configs = benchmark().prepare_inputs(root, ["mean", "linear"], [17], 30)
    refs = prepare_problem(configs["none"], run_dir=tmp_path / "prepare")
    sources = [{"discovery": run_discovery(refs, engine, 17, tmp_path / "discovery" / engine)["summary"]}
               for engine in ("mean", "linear")]
    study = create_study({"prepared_run": refs["run"], "sources": sources,
                          **read_json(root / "study-plan.json")}, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    audit = score_representatives(study, comparison_dir=comparison, run_dir=tmp_path / "audit")
    module = entry("benchmarks/constraints/check_response.py", "separate_response_check")
    access = (tmp_path / "final_access.json").read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("A response-grid check must not rescore observations")

    monkeypatch.setattr("ml_platform_symbolic.selection._score_frozen_pool", forbidden)
    result = read_json(module.check_response(comparison, audit, root / "response-checks.json", tmp_path / "checks"))
    assert len(result["results"]) == 2
    passed = {row["id"].split("/")[0]: row["passed"] for row in result["results"]}
    assert passed == {"mean": True, "linear": False}
    assert (tmp_path / "final_access.json").read_bytes() == access
    write_json(root / "response-checks.json", {})
    with pytest.raises(ValueError, match="differs"):
        module.check_response(comparison, audit, root / "response-checks.json", tmp_path / "changed")
    assert not (tmp_path / "changed").exists()
