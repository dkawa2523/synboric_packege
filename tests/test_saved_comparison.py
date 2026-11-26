import csv
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import (
    compare_equations,
    create_study,
    evaluate_equations,
    export_outputs,
    score_representatives,
)
from ml_platform_symbolic.config import resolve_config as resolve_public_config
from ml_platform_symbolic.data import digest, prepare, read_json, write_json
from ml_platform_symbolic.engines.runner import run_discovery
from ml_platform_symbolic.equation_comparison import _paired_scores, observation_pair, observation_segments
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.metrics import squared_error_contrast
from ml_platform_symbolic.report_data import _public_pair_metrics, build_report_view, resolve_report_view


def test_method_representatives_and_same_rows_survive_redraw_and_final(synthetic_problem, tmp_path, monkeypatch):
    seeds = [5, 1, 7, 2, 9]
    synthetic_problem["search"].update(engines=["mean"], seeds=seeds)
    refs = prepare(resolve_public_config(synthetic_problem), tmp_path / "prepare")
    sources = []
    for seed in seeds:
        discovery = run_discovery(refs, "mean", seed, tmp_path / f"seed{seed}")
        sources.append({"discovery": str(discovery["summary"])})

    study = create_study({"prepared_run": refs["run"], "sources": sources}, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    saved = read_json(comparison / "comparison.json")
    assert [int(cid.split("/")[1]) for cid in saved["display_ids"]] == seeds
    assert len(saved["pairs"]) == 10
    assert len(saved["method_summaries"]) == len(seeds)
    assert all(row["reference_id"] is None and "no substitute" in row["reference_reason"]
               for row in saved["method_summaries"])

    def forbidden(*args, **kwargs):
        raise AssertionError("A saved representative must not be selected again")

    with monkeypatch.context() as readout:
        readout.setattr("ml_platform_symbolic.selection.select_representatives", forbidden)
        output = export_outputs(comparison, output_dir=tmp_path / "output", figures=False)
    report = resolve_report_view(read_json(output / "metadata/report.json"))
    assert report["display_ids"] == saved["display_ids"]
    with (output / "tables/observation_pair_points.csv").open(encoding="utf-8", newline="") as stream:
        pairs = list(csv.DictReader(stream))
    assert len(pairs) == 120
    assert {row["sample_id"] for row in pairs} == {f"r{i}" for i in range(36, 48)}
    assert {row["group"] for row in pairs} == {"12", "13", "14", "15"}
    assert all(float(row["left_minus_right"]) == 0 for row in pairs)
    figures = [f for f in report["plots"]["figures"] if f["kind"] == "selection_pair_difference"]
    assert [(f["left"], f["right"]) for f in figures] == [(p["left"], p["right"]) for p in saved["pairs"]]
    assert all(f["collection"] == "comparison" and f["partition"] == "Selection" and len(f["rows"]) == 12 for f in figures)

    final = score_representatives(study, run_dir=tmp_path / "final", comparison_dir=comparison)
    pool = read_json(final / "frozen_pool.json")
    assert pool["scored_ids"] == saved["display_ids"]
    assert pool["comparison_sha256"] == digest(comparison / "comparison.json")
    assert build_report_view(comparison, audit_dir=final)["display_ids"] == saved["display_ids"]



def test_subset_pair_metrics_and_simpler_alternatives_survive_export(synthetic_problem, tmp_path):
    sources = [
        {"manual": {"id": "simple", "equation": {"schema_version": 3, "ast": {"const": 1}, "parameters": {}}}},
        {"manual": {"id": "better", "equation": {"schema_version": 3,
            "ast": {"op": "add", "args": [{"var": "x0"}, {"const": 9}]}, "parameters": {}}}},
    ]
    study = create_study({
        "problem": synthetic_problem, "sources": sources, "strata_column": "group",
        "regions": {"unobserved": {"x": [9, 10]}},
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=["simple@manual", "better@manual"])
    saved = read_json(comparison / "comparison.json")
    pair, = saved["pairs"]
    segments = {(row["kind"], row["label"]): row for row in pair["selection_segments"]}
    assert segments["train_range", "out_of_range"]["n_rows"] == 12
    assert segments["region", "unobserved"]["n_rows"] == 0
    assert segments["region", "unobserved"]["paired_mse_difference"] is None
    assert segments["region", "unobserved"]["paired_mse_difference_reason"]
    with np.load(study / "numerical.npz", allow_pickle=False) as data:
        indices = data["selection_strata"] == "12"
        loss = data["c0_selection_residual"][indices] ** 2 - data["c1_selection_residual"][indices] ** 2
        prediction_difference = data["c0_selection_prediction"][indices] - data["c1_selection_prediction"][indices]
    stratum = segments["stratum", "12"]
    assert stratum["n_prediction_valid"] == len(loss)
    assert stratum["n_squared_error_difference_valid"] == len(loss)
    assert stratum["prediction_rms_difference"] == pytest.approx(np.sqrt(np.mean(prediction_difference ** 2)))
    assert stratum["paired_mse_difference"] == pytest.approx(np.mean(loss))
    with np.load(comparison / "pair_arrays.npz", allow_pickle=False) as data:
        key = f"{pair['array_key']}_selection_squared_error_difference"
        np.testing.assert_allclose(data[key][indices], loss)
        assert data[key + "_valid"][indices].all()
    assert saved["display_ids"] == ["simple@manual", "better@manual"]
    method_comparison = compare_equations(study, run_dir=tmp_path / "methods", by_method=True)
    method_saved = read_json(method_comparison / "comparison.json")
    assert method_saved["display_ids"] == ["better@manual"]
    alternative, = method_saved["simpler_alternatives"]
    assert alternative["alternative_id"] == "simple@manual"
    assert alternative["nodes_saved"] == 2 and alternative["rmse_increase"] > 0
    output = export_outputs(method_comparison, output_dir=tmp_path / "output", figures=False,
                            supplemental_comparison=comparison, show_ids=["simple@manual", "better@manual"])
    with (output / "tables/pair_metrics.csv").open(encoding="utf-8", newline="") as stream:
        [whole] = csv.DictReader(stream)
    assert whole["partition"] == "Selection" and whole["history"] == "used_for_comparison"
    assert whole["source_sha256"] == digest(comparison / "comparison.json")
    assert whole["source_sha256"] != digest(method_comparison / "comparison.json")
    with (output / "tables/pair_subset_metrics.csv").open(encoding="utf-8", newline="") as stream:
        exported = {(row["scope"], row["subset"]): row for row in csv.DictReader(stream) if row["partition"] == "Selection"}
    assert float(exported["stratum", "12"]["paired_mse_difference"]) == pytest.approx(np.mean(loss))
    assert int(exported["stratum", "12"]["n_squared_error_difference_valid"]) == len(loss)
    assert int(exported["train_range", "out_of_range"]["n_rows"]) == 12
    assert exported["region", "unobserved"]["paired_mse_difference"] == ""
    assert exported["region", "unobserved"]["paired_mse_difference_reason"]
    with (output / "tables" / "simpler_alternatives.csv").open(encoding="utf-8", newline="") as stream:
        alternate, = csv.DictReader(stream)
    assert alternate["alternative_id"] == "simple@manual" and alternate["alternative_formula"]


def test_declared_slice_pair_keeps_original_points_and_partial_prediction_validity(
    synthetic_problem, tmp_path, monkeypatch,
):
    cfg = synthetic_problem
    data = cfg["data"]
    frame = pd.read_csv(data["local_path"])
    frame["x"] *= 100
    frame["z"] = 100
    frame.to_csv(data["local_path"], index=False)
    data.update(feature_columns=["x", "z"], units={"x": "cm", "z": "cm", "y": "mm"}, domain={"x": [0, 300]})
    cfg["input_map"] = {
        "kind": "affine_chart", "source_units": {"x": "m", "z": "m"},
        "target_columns": ["u", "v"], "target_units": {"u": "m", "v": "m"},
        "forward": {"matrix": [[1, 1], [-1, 1]], "offset": [0, 0]},
        "inverse": {"matrix": [[.5, -.5], [.5, .5]], "offset": [0, 0]},
    }
    cfg['requirements']['max_nodes'] = 100
    cfg['requirements']['allowed_operators'] = ["add", "sub", "mul", "div"]
    study = create_study({
        "problem": cfg, "slices": {"axis": {"feature": "x", "at": {"z": 100}, "grid": [50, 100, 150, 400]}},
        "sources": [
            {"manual": {"id": "left", "expression": "(u-v)/2"}},
            {"manual": {"id": "right", "expression": "((u+v)/2)*((u-v)/2-a)/((u-v)/2-a)",
                        "parameters": {"a": {"value": 1.0, "trainable": False, "unit": "m"}}}},
            {"manual": {"id": "other", "expression": "u"}},
        ],
    }, run_dir=tmp_path / "study")
    left, right = "left@manual", "right@manual"
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=[left, right])
    saved = read_json(comparison / "comparison.json")
    pair, = saved["pairs"]
    key = pair["slice_differences"]["axis"]
    with np.load(comparison / "pair_arrays.npz", allow_pickle=False) as evidence:
        np.testing.assert_allclose(evidence[key], [-.5, np.nan, .5, np.nan])
        assert evidence[key + "_joint_valid"].tolist() == [True, False, True, False]
    artifacts = [study / "study.json", study / "numerical.npz", comparison / "comparison.json", comparison / "pair_arrays.npz"]
    before = {path: digest(path) for path in artifacts}

    def forbidden(*args, **kwargs):
        raise AssertionError("Rendering a saved slice cannot predict or fit")

    monkeypatch.setattr("ml_platform_symbolic.hypotheses.evaluate_prediction", forbidden)
    output = export_outputs(comparison, output_dir=tmp_path / "output", figures=False, show_ids=["other@manual"])
    rows = read_json(output / "metadata/report.json")["slice_pair_rows"]
    assert {(row["left"], row["right"]) for row in rows} == {(left, right)}
    assert [row["inputs"] for row in rows] == [{"x": x, "z": 100} for x in [50, 100, 150, 400]]
    assert all(row["input_units"] == {"x": "cm", "z": "cm"} and row["unit"] == "mm" for row in rows)
    assert [row["input_valid"] for row in rows] == [True, True, True, False]
    assert [row["left_valid"] for row in rows] == [True, True, True, False]
    assert [row["right_valid"] for row in rows] == [True, False, True, False]
    assert [row["left_minus_right"] for row in rows] == [-500, None, 500, None]
    assert [row["right_prediction"] for row in rows] == [1000, None, 1000, None]
    with (output / "tables/declared_slice_points.csv").open(encoding="utf-8", newline="") as stream:
        assert [row["left_minus_right"] for row in csv.DictReader(stream)] == ["-500.0", "", "500.0", ""]
    assert {path: digest(path) for path in before} == before


def test_same_row_loss_difference_does_not_mask_nonzero_contrasts_as_zero():
    high, near = 1e155, np.nextafter(1e155, 0.)
    left = np.array([2., 0., 1e308, -high, 1e-200, 3., -1e308])
    right = np.array([1., 3., -1e308, -near, 0., 2., -1e308])
    lv, rv = np.array([1, 1, 1, 1, 1, 0, 1], dtype=bool), np.ones(7, dtype=bool)
    observed = np.array([0.] * 6 + [1e308])
    strata = np.array(["ordinary"] * 2 + ["wide"] * 5)
    segments = observation_segments(strata=strata, regions={"empty": np.zeros(7, dtype=bool)})
    summary, arrays = observation_pair(
        (left, right), (lv, rv), observed=observed, weights=np.ones(7), sample_ids=np.arange(7), segments=segments,
    )
    np.testing.assert_array_equal(arrays["joint_valid"], [1, 1, 1, 1, 1, 0, 1])
    np.testing.assert_array_equal(arrays["difference_valid"], [1, 1, 0, 1, 1, 0, 1])
    np.testing.assert_array_equal(arrays["squared_error_difference_valid"], [1, 1, 1, 1, 0, 0, 1])
    np.testing.assert_allclose(
        arrays["squared_error_difference"], [3., -9., 0., (high - near) * (high + near), np.nan, np.nan, 0.],
    )
    assert summary["n_squared_error_difference_valid"] == 5
    assert summary["squared_error_difference_reason"]
    assert summary["paired_mse_difference"] is None
    assert summary["segments"][0]["paired_mse_difference"] == pytest.approx(-3.)
    assert summary["segments"][-1]["n_rows"] == 0 and summary["segments"][-1]["paired_mse_difference"] is None


@pytest.mark.parametrize(("observed", "left", "right", "expected"), [
    (1e20, 1., 2., 2e20),  # Both saved residuals would round to 1e20.
    (1., 1e20, -1e20, -4e20),  # Opposite residuals would round to equal magnitudes.
    (1e-308, 1e308, -1e308, -4.),  # The prediction difference itself overflows.
])
def test_error_contrast_retains_differences_smaller_than_residual_resolution(observed, left, right, expected):
    valid = np.ones(1, dtype=bool)
    summary, arrays = observation_pair(
        (np.array([left]), np.array([right])), (valid, valid), observed=np.array([observed]),
        weights=np.ones(1), sample_ids=np.array(["row"]),
    )
    assert arrays["squared_error_difference_valid"][0]
    assert arrays["squared_error_difference"][0] == pytest.approx(expected)
    assert summary["paired_mse_difference"] == pytest.approx(expected)


def test_weighted_error_contrast_can_fit_when_individual_row_does_not():
    valid = np.ones(2, dtype=bool)
    summary, arrays = observation_pair(
        (np.array([1e200, 1.]), np.zeros(2)), (valid, valid), observed=np.zeros(2),
        weights=np.array([1e-120, 1.]), sample_ids=np.array(["large", "ordinary"]),
    )
    assert arrays["squared_error_difference_valid"].tolist() == [False, True]
    assert summary["paired_mse_difference"] == pytest.approx(1e280)


def test_pair_scores_keep_partial_and_unweighted_subsets_unscored():
    left, right = np.array([3., 1.]), np.array([2., 6.])
    actual = np.array([1., 0.])
    valid, weights = np.array([True, True]), np.array([2., 1.])
    contrasts = squared_error_contrast(actual, left, right)
    direct = _paired_scores(left, right, valid, weights, contrasts)
    reverse = _paired_scores(right, left, valid, weights, squared_error_contrast(actual, right, left))
    assert direct[0] == reverse[0]
    assert direct[2] == -reverse[2]
    for mask, subset_weights in (([True, False], weights), ([False, False], weights), (valid, np.zeros(2))):
        rms, reason, loss, loss_reason = _paired_scores(
            left, right, np.asarray(mask), subset_weights, contrasts,
        )
        assert rms is loss is None
        assert reason and loss_reason


@pytest.mark.parametrize(("working", "public", "width"), [("K", "degC", 1.), ("m", "cm", 100.)])
def test_pair_loss_uses_only_squared_width_in_the_public_readout(working, public, width):
    schema = {
        "target": {"column": "y", "unit": working, "coordinate_role": "value"},
        "public_units": {"y": public},
    }
    projected = _public_pair_metrics({"prediction_rms_difference": 2., "paired_mse_difference": -3.}, schema)
    assert projected["target_unit"] == public
    assert projected["prediction_rms_difference"] == pytest.approx(2 * width)
    assert projected["paired_mse_difference"] == pytest.approx(-3 * width ** 2)
    assert projected["paired_mse_difference_unit"] == f"({public})^2"


def test_fixed_audit_rejects_other_eligible_candidates_before_opening_observations(synthetic_problem, tmp_path, monkeypatch):
    sources = [
        {"manual": {"id": name, "equation": {"schema_version": 3, "ast": {"const": value}, "parameters": {}}}}
        for name, value in (("worse", 0), ("best", 11))
    ]
    study = create_study({"problem": synthetic_problem, "sources": sources}, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    saved = read_json(comparison / "comparison.json")
    assert saved["display_ids"] == ["best@manual"]
    assert saved["schema_version"] == 3
    assert "representative_ids" not in saved and "representative_rule" not in saved
    assert {row["id"] for row in saved["candidates"]} == {"worse@manual", "best@manual"}
    opened = []
    monkeypatch.setattr("ml_platform_symbolic.selection._score_frozen_pool", lambda *a, **k: opened.append(True))
    score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison)
    assert opened == [True]
    for ids in (["worse@manual"], [], ["best@manual", "best@manual"]):
        write_json(comparison / "comparison.json", {**saved, "display_ids": ids})
        for external in (None, {"unused": True}):
            with pytest.raises(ValueError, match="saved Selection rule"):
                score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison, external=external)
    assert opened == [True]


@pytest.mark.parametrize(
    ("bounds", "minimum_cm", "status", "n_rows", "n_valid"),
    [
        ([2, 3], 10, "threshold_met", 2, 2),
        ([2, 3], 1000, "threshold_not_met", 2, 2),
        ([2, 4], 10, "not_assessable", 3, 2),
        ([5, 6], 10, "not_assessable", 0, 0),
    ],
)
def test_audit_compares_fixed_reference_on_named_source_region(
    synthetic_problem, tmp_path, monkeypatch, bounds, minimum_cm, status, n_rows, n_valid,
):
    cfg = synthetic_problem
    cfg["data"].update(units={"x": "m", "y": "m"}, domain={"x": [0, 3]})
    cfg["search"].update(engines=["mean", "linear"], seeds=[43])
    table = Path(cfg["data"]["local_path"])
    frame = pd.read_csv(table)
    frame.assign(y=2 * frame.x + 1).to_csv(table, index=False)
    refs = prepare(resolve_public_config(cfg), tmp_path / "prepare")
    sources = []
    for engine in ("mean", "linear"):
        result = run_discovery(refs, engine, 43, tmp_path / engine)
        sources.append({"discovery": str(result["summary"])})
    study = create_study({
        "prepared_run": refs["run"], "sources": sources, "engineering_tolerance": {"value": 0.5, "unit": "cm"},
        "regions": {"planned": {"x": bounds}},
        "prediction_comparison": {"reference": {"engine": "mean", "seed": 43}, "region": "planned",
                                  "minimum_rmse_improvement": {"value": minimum_cm, "unit": "cm"}},
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    original = read_json(comparison / "comparison.json")
    protocol = original["prediction_comparison"]
    assert protocol["reference_id"].startswith("mean/43/")
    assert protocol["bounds"] == {"x": bounds} and protocol["bound_units"] == {"x": "m"}
    assert protocol["minimum_rmse_improvement"] == {"value": minimum_cm / 100, "unit": "m"}
    with pytest.raises(ValueError, match="original frozen method comparison"):
        score_representatives(study, run_dir=tmp_path / "no-comparison")
    with monkeypatch.context() as changed:
        def forbidden(*args, **kwargs):
            raise AssertionError("A modified protocol reached observational data")

        changed.setattr("ml_platform_symbolic.selection._score_frozen_pool", forbidden)
        tampered = {**original, "prediction_comparison": {**protocol, "region": "other"}}
        write_json(comparison / "comparison.json", tampered)
        with pytest.raises(ValueError, match="differs from the saved study plan"):
            score_representatives(study, run_dir=tmp_path / "tampered", comparison_dir=comparison)
        write_json(comparison / "comparison.json", original)

    observations = tmp_path / "external.csv"
    pd.DataFrame({"sample_id": ["a", "b", "c"], "group": ["g1", "g1", "g2"],
                  "x": [200, 300, 400], "y": [501, 701, 901]}).to_csv(observations, index=False)
    request = write_json(tmp_path / "external.json", {"table": observations.name, "source": "Synthetic new batch",
                         "units": {"x": "cm", "y": "cm"}, "history": "known_exposed"})
    score = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks/score.py"))["main"]
    monkeypatch.setitem(score.__globals__, "export_outputs", lambda *args, **kwargs: None)
    scored = tmp_path / "audit"
    score(None, scored, comparison=comparison, external=request)
    summary = read_json(scored / "summary.json")
    evidence = summary["prediction_comparison"]
    assert evidence["protocol"] == protocol and evidence["n_rows"] == n_rows
    assert evidence["history"] == "known_exposed" and evidence["evidence_role"] == "External observation audit"
    assert {row["id"] for row in evidence["results"]} == set(original["display_ids"])
    alternate = next(row for row in evidence["results"] if row["id"].startswith("linear/43/"))
    assert alternate["status"] == status and alternate["n_joint_valid"] == n_valid
    if status == "not_assessable":
        assert alternate["rmse_improvement"] is None and alternate["reason"]
    else:
        assert alternate["rmse_improvement"] == pytest.approx(alternate["reference_rmse"] - alternate["candidate_rmse"])
        assert alternate["candidate_rmse"] == pytest.approx(0.01, abs=1e-6)
    assert next(row for row in summary["attempts"] if row["method"] == "linear")["prediction_support"] is False
    with np.load(scored / "test" / "predictions.npz", allow_pickle=False) as arrays:
        region = arrays["prediction_comparison_region"]
        assert region.sum() == n_rows
        np.testing.assert_array_equal(region, arrays[summary["region_masks"]["planned"]])
        assert summary["regions"][alternate["id"]]["planned"]["rmse"] == alternate["candidate_rmse"]
        if status != "not_assessable":
            pool = read_json(scored / "test" / "frozen_pool.json")
            index = pool["ids"].index(alternate["id"])
            residuals = arrays["observed"][region] - arrays[f"c{index}_prediction"][region]
            assert alternate["candidate_rmse"] == pytest.approx(np.sqrt(np.mean(residuals ** 2)), abs=1e-14)
    assert not list(tmp_path.rglob("final_access.json"))
    observations.unlink()
    request.unlink()
    replay = tmp_path / "replay"
    score(None, replay, comparison=comparison, saved_audit=scored / "test")
    assert read_json(replay / "summary.json") == {**summary, "external_read_in_this_run": False}
    if status == "threshold_met":
        final = score_representatives(study, run_dir=tmp_path / "final", comparison_dir=comparison)
        final_evidence = read_json(final / "audit.json")["prediction_comparison"]
        assert final_evidence["protocol"] == protocol and final_evidence["partition"] == "Final"
        assert final_evidence["history"] == "unknown" and final_evidence["n_rows"] == 12


def test_declared_missing_reference_is_rejected_before_observations(synthetic_problem, tmp_path):
    study = create_study({
        "problem": synthetic_problem, "sources": [{"manual": {"id": "f", "expression": "2*x*x+1"}}],
        "prediction_comparison": {"reference": {"engine": "mean", "seed": 43}, "region": "all",
                                  "minimum_rmse_improvement": {"value": 0.1, "unit": "1"}},
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    assert read_json(comparison / "comparison.json")["prediction_comparison"]["reference_id"] is None
    for external in (None, tmp_path / "missing-external.json"):
        with pytest.raises(ValueError, match="reference has no eligible Selection representative"):
            score_representatives(study, run_dir=tmp_path / "must-not-score", comparison_dir=comparison, external=external)
    assert not (tmp_path / "must-not-score").exists()
    assert not list(tmp_path.rglob("final_access.json"))


def test_overflow_and_invalid_path_keep_independent_prediction_and_difference_masks(synthetic_problem, tmp_path):
    synthetic_problem["data"]["domain"] = {"x": [0, 4]}
    sources = [{"manual": {"id": identifier, "equation": {"schema_version": 3, "ast": {"const": number}, "parameters": {}}}}
               for identifier, number in (("positive", 1e308), ("negative", -1e308))]
    study = create_study({"problem": synthetic_problem, "sources": sources}, run_dir=tmp_path / "study")
    analysis = evaluate_equations(study, {'kind': 'interpretation', 'paths': [{"id": "line", "at": {"x": 1}, "direction": {"x": 1}, "steps": [0, 4], "path_unit": "1"}]}, run_dir=tmp_path / "analysis")
    native_paths = read_json(analysis / "result.json")["results"]
    assert len(native_paths) == 2
    for item in native_paths:
        assert item["paths"][0]["valid"] == [True, False]
        assert "Outside declared" in item["paths"][0]["invalid_reason"][1]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[analysis], pair_ids=[r["id"] for r in load_study(study)[1]])
    saved = read_json(comparison / "comparison.json")
    pair, = saved["pairs"]
    assert pair["common_coverage"] == 1 and pair["difference_coverage"] == 0
    assert pair["maximum_prediction_difference"] is None
    path_pair, = saved["analysis_comparisons"]
    assert path_pair["joint_prediction_valid"] == [True, False]
    assert path_pair["valid"] == [False, False]
    assert path_pair["maximum_difference"] is None
    with np.load(comparison / "pair_arrays.npz", allow_pickle=False) as arrays:
        key = pair["array_key"] + "_selection"
        assert np.isnan(arrays[key]).all()
        assert arrays[key + "_joint_valid"].all() and not arrays[key + "_valid"].any()
