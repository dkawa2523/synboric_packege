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
    assert Path(discovery["candidates"]) == Path(summary["portable_candidates"])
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
def test_candidate_cap_uses_the_required_fit_lineage(tmp_path, mode, kept):
    from ml_platform_symbolic.engines.base import Candidate, DiscoveryContext, DiscoveryRequest, DiscoveryResult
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
    job = {"engine": "e2e", "seed": 17, "max_export_candidates": 1, "candidate_pool_policy": "pareto_diverse"}
    candidates = [
        Candidate("original", "e2e", 17, equation, {"passed": True, "response_fit_applied": False}),
        Candidate("response-fit", "e2e", 17, equation, {"passed": True, "response_fit_applied": True}),
    ]
    summary = _persist_result(
        DiscoveryResult(candidates, "ok", {}), tmp_path / "job.json", job, request, DiscoveryContext(tmp_path), None, ["add"],
    )
    assert summary["prelimit_constraint_eligible"] == (1 if mode == "search" else 2)
    assert json.loads((tmp_path / "candidates.jsonl").read_text())["candidate_id"] == kept
    assert len(Path(summary["portable_candidates"]).read_text().splitlines()) == 2


def test_unknown_candidate_pool_policy_is_rejected(synthetic_problem):
    synthetic_problem["search"]["candidate_pool_policy"] = "unspecified"
    with pytest.raises(ValueError, match="candidate_pool_policy"):
        resolve_config(synthetic_problem)
