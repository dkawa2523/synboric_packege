
import csv
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import compare_equations, create_study, export_outputs, score_representatives
from ml_platform_symbolic.data import read_json, write_json

SCORE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks/score.py"))
attempt_rows = SCORE["attempt_rows"]


def test_attempt_inventory_joins_frozen_grid_and_keeps_partial_and_unevaluated_runs():
    engines = ["pysr", "parfam", "torchsisso", "e2e", "physo"]
    search = {"engines": engines, "seeds": [43, 44]}
    context = {"config": {"search": search}, "target": {"unit": "m"}}
    partial = {"status": "partial", "reason": "Time limit with a saved checkpoint",
               "native_execution_status": "interrupted", "termination_reason": "hard_wall_limit", "exported_candidates": 2}
    records = [
        {"id": "survived", "kind": "explicit", "origin": {"engine": "pysr", "seed": 43, "summary": partial,
                                                        "prepared_run": "saved/prepare/run.json"}},
        {"id": "rejected", "kind": "explicit", "origin": {"engine": "pysr", "seed": 43, "summary": partial}},
        {"id": "invalid", "kind": "explicit", "origin": {"engine": "physo", "seed": 43, "summary": {"status": "ok"}}},
    ]
    rows = [
        {"eligible": True, "metrics": {"selection": {"rmse": 1.25}}},
        {"eligible": False, "metrics": {"selection": {"rmse": 2.5}}},
        {"eligible": False, "metrics": {"selection": {"rmse": 0.5}}, "reason": "Declared units failed"},
    ]
    discovery = [
        {"engine": "pysr", "seed": 43, "status": "failed", "exported_candidates": 0},
        {"engine": "parfam", "seed": 43, "status": "not_run", "reason": "No dispatch"},
        {"engine": "torchsisso", "seed": 43, "status": "unsupported", "exported_candidates": 0,
         "reason": "Requested coordinate view unsupported"},
        {"engine": "e2e", "seed": 43, "status": "ok", "exported_candidates": 4},
    ]
    audit = {"results": [{"id": "survived", "coverage": 0.5,
                         "target_metrics": {"rmse": None, "reason": "Incomplete coverage"}}]}
    output = {
        (row["method"], row["seed"]): row
        for row in attempt_rows(context, records, rows, audit, discovery=discovery, representative_ids=["survived"])
    }
    assert set(output) == {(engine, seed) for engine in engines for seed in (43, 44)}
    assert all(row["planned"] for row in output.values())
    partial_row = output["pysr", 43]
    assert partial_row["status"] == "scored" and partial_row["run_status"] == "partial"
    assert partial_row["candidate_count"] == 2 and partial_row["eligible_candidates"] == 1
    assert partial_row["termination_reason"] == "hard_wall_limit" and partial_row["reason"] == partial["reason"]
    assert partial_row["metric_reason"] == "Incomplete coverage" and partial_row["rmse"] is None
    assert output["parfam", 43]["status"] == "not_run" and output["parfam", 43]["eligible_candidates"] is None
    assert output["torchsisso", 43]["candidate_status"] == "no_candidates"
    assert output["torchsisso", 43]["run_status"] == "unsupported"
    assert output["physo", 43]["candidate_status"] == "ineligible"
    assert "Declared units failed" in output["physo", 43]["reason"]
    assert output["physo", 44]["status"] == "missing_attempt"
    unevaluated = output["e2e", 43]
    assert unevaluated["status"] == "not_evaluated" and unevaluated["exported_candidates"] == 4
    assert unevaluated["candidate_count"] is unevaluated["eligible_candidates"] is None


def test_manual_only_study_has_only_the_explicit_source():
    [row] = attempt_rows(
        {"config": {"search": {"engines": ["pysr", "e2e"], "seeds": [43]}}},
        [{"id": "manual", "kind": "explicit"}],
        [{"eligible": True, "metrics": {"selection": {"rmse": 1.0}}}],
        None,
        representative_ids=["manual"],
    )
    assert row["candidate_id"] == "manual" and row["status"] == "representative_unscored"
    assert not row["planned"]


def test_saved_benchmark_audit_is_published_without_reopening_final(synthetic_problem, tmp_path):
    study = create_study({
        "problem": synthetic_problem,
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
    assert float(row["rmse"]) == saved_audit["target_metrics"]["rmse"]
    with pytest.raises(ValueError, match="different frozen study/comparison"):
        export_outputs(another, output_dir=tmp_path / "changed", audit_dir=audit_dir,
                       figures=False, include_html=False)


def test_named_regions_use_saved_public_bounds_for_final_and_external(synthetic_problem, tmp_path, monkeypatch):
    config = synthetic_problem
    config["data"].update(units={"x": "cm", "y": "cm"}, domain={"x": [0, 3]})
    table = Path(config["data"]["local_path"])
    frame = pd.read_csv(table)
    frame.assign(y=frame.x).to_csv(table, index=False)
    study = create_study({
        "problem": config,
        "engineering_tolerance": {"value": 0.1, "unit": "cm"},
        "regions": {"band": {"x": [2, 3]}, "overlapping": {"x": [2.8, 4]}, "empty": {"x": [7, 8]}},
        "sources": [{"manual": {"id": "sensor", "expression": "x"}}],
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "compare", by_method=True)
    [candidate_id] = read_json(comparison / "comparison.json")["display_ids"]
    score = SCORE["main"]
    monkeypatch.setitem(score.__globals__, "export_outputs", lambda *args, **kwargs: None)
    observations = tmp_path / "external.csv"
    pd.DataFrame({
        "sample_id": ["a", "b", "c", "d"], "group": ["g0", "g0", "g1", "g1"],
        "x": [0.020, 0.029, 0.040, 0.010], "y": [0.020, 0.029, 0.040, 0.010],
    }).to_csv(observations, index=False)
    request = write_json(tmp_path / "external.json", {
        "table": observations.name, "source": "Separate measurement batch", "units": {"x": "m", "y": "m"},
    })
    output = tmp_path / "external"
    score(comparison, output, external=request)
    summary = read_json(output / "summary.json")
    scopes = summary["regions"][candidate_id]
    assert summary["attempts"][0]["rmse"] is None and summary["attempts"][0]["coverage"] == 3 / 4
    assert scopes["band"]["n_rows"] == scopes["band"]["n_valid"] == 2
    assert scopes["band"]["coverage"] == 1 and scopes["band"]["rmse"] == pytest.approx(0)
    assert scopes["band"]["prediction_support"]["established"] is True
    assert scopes["overlapping"]["n_rows"] == 2 and scopes["overlapping"]["n_valid"] == 1
    assert scopes["overlapping"]["coverage"] == 0.5 and scopes["overlapping"]["rmse"] is None
    assert scopes["overlapping"]["prediction_support"]["established"] is False
    assert scopes["empty"]["n_rows"] == scopes["empty"]["n_valid"] == 0
    assert scopes["empty"]["coverage"] is scopes["empty"]["rmse"] is None
    assert scopes["empty"]["prediction_support"]["established"] is None and "No observations" in scopes["empty"]["reason"]
    keys = summary["region_masks"]
    with np.load(output / "test" / "predictions.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays[keys["band"]], [True, True, False, False])
        np.testing.assert_array_equal(arrays[keys["overlapping"]], [False, True, True, False])
        np.testing.assert_array_equal(arrays[keys["empty"]], [False] * 4)
    final = tmp_path / "final"
    score(comparison, final)
    final_summary = read_json(final / "summary.json")
    assert final_summary["partition"] == "Final"
    assert final_summary["regions"][candidate_id]["band"]["n_rows"] == 12
    assert final_summary["regions"][candidate_id]["band"]["rmse"] == pytest.approx(0)
