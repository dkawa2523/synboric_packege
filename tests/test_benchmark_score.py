
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import compare_equations, create_study, export_outputs, score_representatives
from ml_platform_symbolic.data import read_json, write_json

def test_committed_attempt_projection_keeps_partial_and_unobserved_results(monkeypatch):
    import runpy

    directory = Path(__file__).resolve().parents[1] / "benchmarks"
    monkeypatch.syspath_prepend(str(directory))
    attempt_rows = runpy.run_path(str(directory / "collect.py"))["attempt_rows"]
    partial = {"engine": "pysr", "seed": 43, "summary_sha256": "partial", "status": "partial",
               "native_execution_status": "interrupted", "termination_reason": "hard_wall_limit",
               "reason": "Time limit with a saved checkpoint", "exported_candidates": 2}
    candidates = [
        {"id": "saved", "kind": "explicit", "origin": {"engine": "pysr", "seed": 43, "attempt_id": "partial"}},
        {"id": "other", "kind": "explicit", "origin": {"engine": "pysr", "seed": 43, "attempt_id": "other"}},
    ]
    rows = [{"eligible": True, "metrics": {"selection": {"rmse": 1.25}}} for _ in candidates]
    discovery = [
        partial,
        {"engine": "parfam", "seed": 43, "planned_attempt_id": "waiting", "status": "not_run", "reason": "No dispatch"},
        {"engine": "e2e", "seed": 43, "summary_sha256": "published", "status": "ok", "exported_candidates": 4},
    ]
    audit = {"error_unit": "1", "results": [{"id": "saved", "coverage": 0.5,
                         "target_metrics": {"rmse": None, "reason": "Incomplete coverage"}}]}
    collected = {
        row["attempt_id"] or row["planned_attempt_id"]: row
        for row in attempt_rows({"scoring": {"primary": "rmse", "report": ["rmse"]},
                                 "tolerance_metric": None, "engineering_tolerance": None},
                                candidates, rows, audit, discovery=discovery, representative_ids=["saved", "other"])
    }
    assert set(collected) == {"partial", "other", "waiting", "published"}
    scored = collected["partial"]
    assert scored["planned"] and scored["status"] == "scored" and scored["run_status"] == "partial"
    assert scored["termination_reason"] == "hard_wall_limit" and scored["reason"] == partial["reason"]
    assert scored["metric_reason"] == "Incomplete coverage" and scored["rmse"] is None
    assert collected["waiting"]["status"] == "not_run"
    assert collected["published"]["status"] == "not_evaluated"
    assert collected["published"]["candidate_count"] is collected["published"]["eligible_candidates"] is None
    assert not collected["other"]["planned"] and collected["other"]["status"] == "audit_not_supplied"


def test_saved_benchmark_audit_is_published_without_reopening_final(synthetic_problem, tmp_path):
    study = create_study({
        "problem": synthetic_problem,
        "scoring": {"primary": "abs_error_p95", "report": ["abs_error_p95"]},
        "engineering_tolerance": {"metric": "mae", "value": 0.1, "unit": "1"},
        "sources": [{"manual": {"id": "manual", "expression": "2*x*x+1"}}],
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "compare", by_method=True)
    another = compare_equations(study, run_dir=tmp_path / "individual", pair_ids=[])
    audit_dir = score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison)
    (study / "prepare/final.npz").unlink()
    output = export_outputs(comparison, output_dir=tmp_path / "output", audit_dir=audit_dir,
                            figures=False, include_html=False)
    [saved_audit] = read_json(audit_dir / "audit.json")["results"]
    with (output / "tables/audit_metrics.csv").open(encoding="utf-8", newline="") as file:
        [row] = [item for item in csv.DictReader(file) if item["scope"] == "all"]
    assert row["subject_id"] == saved_audit["id"]
    assert float(row["abs_error_p95"]) == saved_audit["target_metrics"]["abs_error_p95"]
    assert row["criterion_metric"] == "mae" and float(row["observed_score"]) == saved_audit["target_metrics"]["mae"]
    with (output / "tables/observation_summary.csv").open(encoding="utf-8", newline="") as file:
        [selection] = list(csv.DictReader(file))
    for visible in (row, selection):
        assert "abs_error_p95" in visible and {"mae", "r2", "rmse"}.isdisjoint(visible)
    with pytest.raises(ValueError, match="different frozen study/comparison"):
        export_outputs(another, output_dir=tmp_path / "changed", audit_dir=audit_dir,
                       figures=False, include_html=False)


def test_named_regions_use_saved_public_bounds_for_final_and_external(synthetic_problem, tmp_path):
    config = synthetic_problem
    config["data"].update(units={"x": "cm", "y": "cm"}, domain={"x": [0, 3]})
    table = Path(config["data"]["local_path"])
    frame = pd.read_csv(table)
    frame.assign(y=frame.x).to_csv(table, index=False)
    study = create_study({
        "problem": config,
        "engineering_tolerance": {"metric": "rmse", "value": 0.1, "unit": "cm"},
        "regions": {"band": {"x": [2, 3]}, "overlapping": {"x": [2.8, 4]}, "empty": {"x": [7, 8]}},
        "sources": [{"manual": {"id": "sensor", "expression": "x"}}],
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "compare", by_method=True)
    [candidate_id] = read_json(comparison / "comparison.json")["display_ids"]
    observations = tmp_path / "external.csv"
    pd.DataFrame({
        "sample_id": ["a", "b", "c", "d"], "group": ["g0", "g0", "g1", "g1"],
        "x": [0.020, 0.029, 0.040, 0.010], "y": [0.020, 0.029, 0.040, 0.010],
    }).to_csv(observations, index=False)
    request = write_json(tmp_path / "external.json", {
        "table": observations.name, "source": "Separate measurement batch", "units": {"x": "m", "y": "m"},
    })
    output = tmp_path / "external"
    score_representatives(study, run_dir=output, comparison_dir=comparison, external=request)
    summary = read_json(output / "audit.json")
    [subject] = summary["results"]
    assert subject["id"] == candidate_id
    scopes = subject["regions"]
    support = subject["regions_prediction_support"]
    assert subject["target_metrics"]["rmse"] is None and subject["coverage"] == 3 / 4
    assert scopes["band"]["n_rows"] == scopes["band"]["n_valid"] == 2
    assert scopes["band"]["coverage"] == 1 and scopes["band"]["rmse"] == pytest.approx(0)
    assert support["band"]["established"] is True
    assert scopes["overlapping"]["n_rows"] == 2 and scopes["overlapping"]["n_valid"] == 1
    assert scopes["overlapping"]["coverage"] == 0.5 and scopes["overlapping"]["rmse"] is None
    assert support["overlapping"]["established"] is False
    assert scopes["empty"]["n_rows"] == scopes["empty"]["n_valid"] == 0
    assert scopes["empty"]["coverage"] is scopes["empty"]["rmse"] is None
    assert support["empty"]["established"] is None and "No observations" in scopes["empty"]["reason"]
    keys = summary["region_masks"]
    with np.load(output / "predictions.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays[keys["band"]], [True, True, False, False])
        np.testing.assert_array_equal(arrays[keys["overlapping"]], [False, True, True, False])
        np.testing.assert_array_equal(arrays[keys["empty"]], [False] * 4)
    final = tmp_path / "final"
    score_representatives(study, run_dir=final, comparison_dir=comparison)
    final_summary = read_json(final / "audit.json")
    assert final_summary["exposure"]["partition"] == "final"
    assert final_summary["results"][0]["regions"]["band"]["n_rows"] == 12
    assert final_summary["results"][0]["regions"]["band"]["rmse"] == pytest.approx(0)
