"""Candidate allocation keeps full archives and never hides constraint-valid choices."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
from current_flow import make_study, prepare_discover
from ml_platform_symbolic.candidate_pool import allocate_candidates, structure_key
from ml_platform_symbolic.config import resolve_config
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.expressions import parse_expression


def candidate(name, text):
    return {"candidate_id": name, "equation": parse_expression(text, [{"id": "x0", "unit": "1"}], trainable=False)}


def test_emitted_archive_allocation_is_explicit_and_diverse():
    records = [
        candidate("best", "x0*x0+1"),
        candidate("simple", "x0"),
        candidate("other", "sin(x0)"),
        candidate("bad", "x0/0"),
    ]
    qualities = {
        name: {"train_checks_pass": name != "bad", "train_rmse": error, "nodes": nodes, "free_parameters": 0}
        for name, error, nodes in [("best", 0.01, 5), ("simple", 0.1, 1), ("other", 0.1, 2), ("bad", 0, 3)]
    }
    original = deepcopy(records)
    assert allocate_candidates(records, {}, 1, "all") == records
    selected = allocate_candidates(records, qualities, 2, "pareto_diverse")
    assert [r["candidate_id"] for r in selected] == ["best", "simple"]
    assert records == original


def test_unbounded_pool_keeps_all_candidates_for_selection(synthetic_problem, tmp_path):
    cfg = deepcopy(synthetic_problem)
    cfg["search"].update(engines=["dictionary"], max_export_candidates=1)
    _, discoveries = prepare_discover(cfg, tmp_path / "unbounded")
    discovery = discoveries[0]
    summary = read_json(discovery["summary"])
    assert summary["candidate_pool"]["policy"] == "all"
    assert summary["selection_candidates"] == summary["exported_candidates"] > 1
    assert Path(discovery["candidates"]) == Path(discovery["summary"]).parent / summary["portable_candidates"]
    assert len(Path(discovery["candidates"]).read_text().splitlines()) == summary["exported_candidates"]


def test_scaffold_does_not_erase_fixed_literals_or_parameter_ties():
    variables = [{"id": "x0", "unit": "1"}]
    parameters = {
        "a": {"value": 2.0, "trainable": True, "unit": "1"},
        "b": {"value": 2.0, "trainable": False, "tied_to": "a", "unit": "1"},
    }
    tied = parse_expression("a*x0+b", variables, parameters=parameters)
    same = deepcopy(tied)
    same["parameters"]["a"]["value"] = same["parameters"]["b"]["value"] = 4.0
    assert structure_key(tied) == structure_key(same)
    independent = deepcopy(tied)
    independent["parameters"]["b"].pop("tied_to")
    independent["parameters"]["b"]["trainable"] = True
    assert structure_key(tied) != structure_key(independent)
    assert structure_key(candidate("a", "x0+1")["equation"]) != structure_key(candidate("b", "x0+2")["equation"])


def test_candidate_cap_does_not_discard_every_constraint_valid_formula(synthetic_problem, tmp_path):
    cfg = deepcopy(synthetic_problem)
    cfg["search"].update(
        max_export_candidates=1, candidate_pool_policy="pareto_diverse", engine_options={"dictionary": {"max_terms": 3}}
    )
    cfg['requirements']['max_nodes'] = 5
    # Better training fits use more terms and violate the already declared node
    # limit. A one-term candidate remains usable; allocation must not hide it.
    refs, discoveries = prepare_discover(cfg, tmp_path / "capped")
    discovery = discoveries[0]
    summary = read_json(discovery["summary"])
    assert summary["prelimit_constraint_eligible"] > 0
    assert summary["selection_candidates"] == 1
    study = make_study(refs, discoveries, tmp_path / 'study')
    context, records, rows, _ = load_study(study)
    assert any(row['eligible'] and row['metrics']['selection']['rmse'] is not None for row in rows)
    assert records and not context['final_exposure']['same_data_exposed']
    from ml_platform_symbolic import compare_equations, score_representatives
    comparison = compare_equations(study, run_dir=tmp_path / 'comparison', by_method=True)
    audit_dir = score_representatives(study, run_dir=tmp_path / 'explicit-final-score', comparison_dir=comparison)
    audit = read_json(audit_dir / 'audit.json')
    assert audit['results'] and audit['results'][0]['target_metrics']['rmse'] is not None
    assert all(check['status'] == 'pass' for row in rows if row['eligible'] for check in row['checks'] if check['required'])


@pytest.mark.parametrize("mode, kept", [("search", "response-fit"), ("filter", "original")])
def test_candidate_cap_uses_the_required_fit_lineage(tmp_path, mode, kept, bounded_pool_job):
    from ml_platform_symbolic.engines.base import DiscoveryRequest, DiscoveryResult, checked_candidate, constraint_activity
    from ml_platform_symbolic.engines.runner import _persist_result

    variables = [{"id": "x0", "column": "x0", "unit": "1"}]
    target = {"column": "y", "unit": "1"}
    equation = parse_expression("x0", variables)
    limits = {
        "max_nodes": 1, "require_units": False, "response_mode": mode,
        "probes": [{"x0": 0.4}], "response_bounds": [0.35, 0.45],
    }
    X = np.array([[0.4], [0.7]])
    request = DiscoveryRequest(X, X[:, 0], np.arange(len(X)), variables, target, ["add"], limits, 17, {})
    job = bounded_pool_job("e2e", request)
    original = checked_candidate("original", equation, request, lambda rows: rows[:, 0], origin="constructed")
    child = checked_candidate("response-fit", equation, request, lambda rows: rows[:, 0],
                              origin="derived", parent=original)
    original.fit["response_fit_applied"] = False
    child.fit["response_fit_applied"] = True
    evidence = {"native_execution_status": "completed", "constraint_activity": {"required_responses": constraint_activity(
        "direct", 1, unit="constraint callback evaluations", stage="coefficient_optimization", source="fixture counter",
    )}} if mode == "search" else {}
    summary = _persist_result(
        DiscoveryResult([original, child], "ok", evidence), tmp_path / "job.json", job, request, {},
    )
    assert summary["prelimit_constraint_eligible"] == (1 if mode == "search" else 2)
    assert json.loads((tmp_path / "candidates.jsonl").read_text())["candidate_id"] == kept
    assert len((tmp_path / summary["portable_candidates"]).read_text().splitlines()) == 2


def test_finite_candidate_does_not_establish_required_target_domain_search(synthetic_problem, tmp_path, monkeypatch):
    from ml_platform_symbolic import compare_equations, prepare_problem
    from ml_platform_symbolic.data import write_json
    from ml_platform_symbolic.engines import dictionary, runner
    from ml_platform_symbolic.profile_evidence import read_discovery_publication

    capabilities = dictionary.capabilities()
    monkeypatch.setattr(dictionary, "capabilities", lambda: {**capabilities, "search_constraints": ["search_target_domain"]})
    synthetic_problem["data"]["domain"] = {"x": [0, 3], "y": [-20, 60]}
    synthetic_problem["search"].update(engines=["linear"], candidate_pool_policy="pareto_diverse", max_export_candidates=1)
    synthetic_problem["requirements"]["search_target_domain"] = True
    refs = prepare_problem(synthetic_problem, run_dir=tmp_path / "prepared")
    job = runner.discovery_job(refs, read_json(refs["run"]), "linear", 42)
    job_path = write_json(tmp_path / "discovery/job.json", job)
    runner._worker(job_path)
    worker_result = read_json(job_path.with_name("worker_result.json"))
    assert worker_result["prelimit_constraint_eligible"] == 0
    discovery = runner._finalize_discovery(worker_result, job_path, job)

    publication = read_discovery_publication(discovery["summary"], load_candidates=True)
    assert publication["candidates"]
    assert publication["summary"]["constraint_application"]["search_target_domain"]["status"] == "not_established"
    study = make_study(refs, [discovery], tmp_path / "study")
    _, records, rows, _ = load_study(study)
    assert len(records) == len(rows) == 2
    [row] = [item for item in rows if item["kind"] == "explicit"]
    assert any(item["kind"] == "native_result" for item in rows)
    assert row["prediction_available"] and row["metrics"]["selection"]["rmse"] is not None
    assert not row["requirements_eligible"] and not row["eligible"]
    assert row["requirement_failures"] == ["search_target_domain_activity:not_established"]
    assert any(check["name"] == "target_domain_validity" and check["status"] == "pass" for check in row["checks"])
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    assert read_json(comparison / "comparison.json")["display_ids"] == []

    published = read_json(discovery["summary"])
    write_json(discovery["summary"], {**published, "fit_risk": "fictional"})
    with pytest.raises(ValueError, match="profile differs from its committed job"):
        read_discovery_publication(discovery["summary"])
    assert published["capability_declaration"]["requires_assets"] is False
    different_type = {**published["capability_declaration"], "requires_assets": 0}
    write_json(discovery["summary"], {**published, "capability_declaration": different_type})
    with pytest.raises(ValueError, match="profile differs from its committed job"):
        read_discovery_publication(discovery["summary"])
    published["constraint_application"]["search_target_domain"]["status"] = "observed"
    write_json(discovery["summary"], published)
    with pytest.raises(ValueError, match="constraint claims differ"):
        read_discovery_publication(discovery["summary"])


def test_original_guard_evidence_is_scoped_to_the_native_search_points():
    from ml_platform_symbolic.candidate_pool import search_activity_checks

    template = {"slots": {"q": {"guards": [{"relation": "nonzero"}]}}}
    source = {"equation_template": template, "response_mode": "search", "probes": [{"x": 0.5}]}
    recorded = {"template_guards": {"status": "observed", "stage": "search_fitness"}}
    assert search_activity_checks({}, source, recorded)[-1]["status"] == "pass"
    changed = {**source, "probes": [{"x": 0.7}]}
    assert search_activity_checks({}, changed, recorded, source_constraints=source)[-1]["status"] == "not_established"
    changed = {**source, "response_mode": "filter"}
    assert search_activity_checks({}, changed, recorded, source_constraints=source)[-1]["status"] == "not_established"


def test_adapter_work_cannot_change_original_probe_or_bounded_allocation(tmp_path, bounded_pool_job):
    from ml_platform_symbolic.engines.base import DiscoveryRequest, DiscoveryResult, checked_candidate
    from ml_platform_symbolic.engines.runner import _adapter_request, _persist_result

    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    target = {"column": "y", "unit": "1"}
    X = np.linspace(0.5, 2, 8)[:, None]
    request = DiscoveryRequest(X, X[:, 0].copy(), np.arange(len(X)), variables, target, ["mul"],
                               {"max_nodes": 8, "require_units": False}, 2, {})
    adapter = _adapter_request(request)
    adapter.y.setflags(write=True)
    adapter.y[:] = 0
    adapter.X = np.zeros_like(X)
    adapter.variables[0]["column"] = "local"
    zero = checked_candidate("a", parse_expression("0", variables, trainable=False), adapter,
                             lambda rows: np.zeros(len(rows)), origin="constructed")
    observation = checked_candidate("b", parse_expression("x0", variables, trainable=False), adapter,
                                    lambda rows: rows[:, 0], origin="constructed")
    job = bounded_pool_job("dictionary", request)
    unexpected_summary = {"engine": "other_method", "seed": 99, "portable_status": "unavailable"}
    evidence = _persist_result(DiscoveryResult([zero, observation], "ok", unexpected_summary), tmp_path / "job.json", job,
                               request, {})

    table = evidence["native_probe_tables"][observation.native_check["probe_table_id"]]
    positions = table["train_row_positions"]
    assert table["X"][:len(positions)] == X[positions].tolist()
    assert request.variables[0]["column"] == "x"
    assert (evidence["engine"], evidence["seed"], evidence["portable_status"]) == ("dictionary", 2, "candidates")
    assert json.loads((tmp_path / "candidates.jsonl").read_text())["candidate_id"] == "b"


def test_unknown_candidate_pool_policy_is_rejected(synthetic_problem):
    synthetic_problem["search"]["candidate_pool_policy"] = "unspecified"
    with pytest.raises(ValueError, match="candidate_pool_policy"):
        resolve_config(synthetic_problem)
