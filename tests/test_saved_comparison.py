import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.report_storage import read_report_document
from ml_platform_symbolic import (
    compare_equations,
    create_study,
    evaluate_equations,
    export_outputs,
    export_result,
    load_result,
    score_representatives,
)
from ml_platform_symbolic.config import resolve_config as resolve_public_config
from ml_platform_symbolic.data import digest, prepare, read_json, write_json
from ml_platform_symbolic.engines.runner import run_discovery
from ml_platform_symbolic.equation_comparison import _paired_scores, observation_pair, observation_segments
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.metrics import squared_error_contrast
from ml_platform_symbolic.report_data import _public_pair_metrics, build_report_view, resolve_report_view
from ml_platform_symbolic.selection import EXTERNAL_EXPOSED, AuditUnavailable


def test_moved_working_evidence_reissues_and_scores_a_single_frozen_choice(synthetic_problem, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from ml_platform_symbolic import prepare_problem
    from ml_platform_symbolic.selection import audit_hypotheses, choose_hypothesis, load_audit

    original = tmp_path / "working"
    synthetic_problem["search"].update(engines=["linear"], seeds=[42])
    prepared = prepare_problem(synthetic_problem, run_dir=original / "prepare")
    found = run_discovery(prepared, "linear", 42, original / "discover")
    study = create_study({"prepared_run": prepared["run"], "sources": [
        {"discovery": found["summary"]}, {"manual": {"id": "other", "expression": "x"}},
    ]}, run_dir=original / "study")
    second = "other@manual"
    first = next(record["id"] for record in load_study(study)[1] if record["kind"] == "explicit"
                 and record["origin"].get("engine") == "linear")
    analysis = evaluate_equations(study, {"kind": "quantity", "ids": [second],
        "quantities": {"at_one": {"definition": {"prediction_at": {"x": 1.}}, "unit": "1"}}},
        run_dir=original / "answer")
    comparison = compare_equations(study, run_dir=original / "compare", pairs=[(first, second)], evaluations=[analysis])
    first_view = export_outputs(comparison, output_dir=tmp_path / "issued", figures=False)

    def choose(reason):
        try:
            return choose_hypothesis(comparison, run_dir=original / "choice", reason=reason, audit_ids=[second])
        except ValueError as error:
            assert "new directory" in str(error)
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(path is not None for path in pool.map(choose, ("reviewer one", "reviewer two"))) == 1
    moved = tmp_path / "relocated" / "record"
    moved.parent.mkdir()
    original.rename(moved)
    reissued = export_outputs(moved / "compare", output_dir=tmp_path / "reissued", figures=False)
    assert (first_view / "tables/pair_metrics.csv").read_bytes() == (reissued / "tables/pair_metrics.csv").read_bytes()
    result = audit_hypotheses(moved / "study", moved / "choice", run_dir=moved / "audit")
    _, pool = load_audit(result)
    assert pool["scored_ids"] == [second]


def test_same_method_seed_distinct_attempts_keep_representatives_and_audit(synthetic_problem, tmp_path):
    from copy import deepcopy

    from ml_platform_symbolic import prepare_problem
    from ml_platform_symbolic.selection import load_audit

    sources = []
    for ridge in (0.0, 1.0):
        cfg = deepcopy(synthetic_problem)
        cfg["search"].update(engines=["linear"], seeds=[42], engine_options={"linear": {"ridge": ridge}})
        prepared = prepare_problem(cfg, run_dir=tmp_path / f"prepare-{ridge}")
        discovered = run_discovery(prepared, "linear", 42, tmp_path / f"discovery-{ridge}")
        sources.append({"discovery": discovered["summary"], "prepared_run": prepared["run"]})
    plan = {"prepared_run": prepared["run"], "sources": sources, "final_history": "known_exposed",
            "engineering_tolerance": {"metric": "rmse", "value": 100., "unit": "1"},
            "prediction_comparison": {"reference": {"engine": "linear", "seed": 42}, "region": "all",
                                      "metric": "rmse", "minimum_improvement": {"value": 0.01, "unit": "1"}}}
    study = create_study(plan, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    saved = read_json(comparison / "comparison.json")
    expected = [digest(item["discovery"]) for item in sources]
    assert [group["attempt_id"] for group in saved["method_groups"]] == expected
    assert [entry["attempt_id"] for entry in saved["method_summaries"]] == expected
    assert [group["representative_id"] for group in saved["method_groups"]] == saved["display_ids"]
    assert len(set(saved["display_ids"])) == 2
    assert len(saved["pairs"]) == 1
    assert saved["prediction_comparison"]["reference_id"] is None
    assert "multiple" in saved["prediction_comparison"]["reference_unavailable_reason"]
    audit = score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison)
    assert load_audit(audit)[1]["scored_ids"] == saved["display_ids"]
    output = export_outputs(comparison, output_dir=tmp_path / "output", audit_dir=audit, figures=False)
    assert (output / "tables/method_1_candidates.csv").is_file()
    assert (output / "tables/method_2_candidates.csv").is_file()
    for index, attempt_id in enumerate(expected, 1):
        details = (output / f"metadata/figures/method_{index}_tradeoff.txt").read_text(encoding="utf-8")
        assert attempt_id in details and f"Run {attempt_id[:10]}" in details.splitlines()[0]

    plan["prediction_comparison"]["reference"]["attempt_id"] = expected[0]
    named_study = create_study(plan, run_dir=tmp_path / "named-study")
    named = compare_equations(named_study, run_dir=tmp_path / "named-comparison", by_method=True)
    protocol = read_json(named / "comparison.json")["prediction_comparison"]
    assert protocol["reference_id"] == saved["display_ids"][0]


def test_cli_ordered_pairs_freeze_only_the_requested_observation_differences(synthetic_problem, tmp_path, monkeypatch):
    import sys

    from ml_platform_symbolic.__main__ import main

    synthetic_problem["search"]["engines"] = []
    study = create_study({"problem": synthetic_problem, "sources": [
        {"manual": {"id": name, "expression": expression}}
        for name, expression in (("a", "x"), ("b", "x+1"), ("c", "x+3"))
    ]}, run_dir=tmp_path / "study")
    a, b, c = (f"{name}@manual" for name in "abc")
    output = tmp_path / "comparison"
    monkeypatch.setattr(sys, "argv", ["symbolic", "compare", str(study), "--pair", c, a,
                                      "--pair", b, a, "--run-dir", str(output)])
    main()
    saved = read_json(output / "comparison.json")
    assert saved["pair_scope"]["pairs"] == [[c, a], [b, a]]
    assert [(pair["left"], pair["right"]) for pair in saved["pairs"]] == [(c, a), (b, a)]
    assert len(saved["candidates"]) == 3
    with np.load(output / "pair_arrays.npz", allow_pickle=False) as arrays:
        assert "pair_2_selection" not in arrays
        np.testing.assert_allclose(arrays["pair_0_selection"], 3.)
        np.testing.assert_allclose(arrays["pair_1_selection"], 1.)
    report = export_outputs(output, output_dir=tmp_path / "outputs", figures=False)
    with (report / "tables/pair_metrics.csv").open(encoding="utf-8", newline="") as stream:
        assert [(row["left"], row["right"]) for row in csv.DictReader(stream)] == [(c, a), (b, a)]
    with pytest.raises(ValueError, match="requested once"):
        compare_equations(study, run_dir=tmp_path / "unpublished", pairs=[(a, b), (b, a)])


@pytest.mark.parametrize(("command", "flags", "reason"), [
    ("audit", [], "one of the arguments --decision --comparison is required"),
    ("audit", ["--decision", "choice", "--comparison", "comparison"], "not allowed with argument --decision"),
    ("audit", ["--comparison", "comparison", "--external", "external", "--final-labels", "labels"],
     "not allowed with argument --external"),
    ("finalize", ["--comparison", "comparison"], "required: --decision"),
    ("finalize", ["--decision", "choice", "--comparison", "comparison"], "unrecognized arguments: --comparison"),
])
def test_audit_cli_requires_one_subject_source_and_keeps_finalize_decision_only(command, flags, reason,
                                                                                monkeypatch, capsys):
    import sys

    from ml_platform_symbolic.__main__ import main

    monkeypatch.setattr(sys, "argv", ["symbolic", command, "study", "--run-dir", "audit", *flags])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 2 and reason in capsys.readouterr().err


def test_audit_cli_explains_unavailable_representative_criterion_before_opening_observations(
        synthetic_problem, tmp_path, monkeypatch, capsys):
    import sys

    from ml_platform_symbolic.__main__ import main

    study = create_study({
        "problem": synthetic_problem, "sources": [{"manual": {"id": "f", "expression": "x"}}],
        "prediction_comparison": {"reference": {"engine": "mean", "seed": 43}, "region": "all",
                                  "metric": "rmse", "minimum_improvement": {"value": 0.1, "unit": "1"}},
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    expected = read_json(comparison / "comparison.json")["prediction_comparison"]["reference_unavailable_reason"]
    audit = tmp_path / "audit"
    monkeypatch.setattr(sys, "argv", ["symbolic", "audit", str(study), "--comparison", str(comparison),
                                      "--external", str(tmp_path / "missing-external.json"), "--run-dir", str(audit)])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 1
    assert capsys.readouterr().err.strip() == f"audit: {expected}. Audit labels were not opened"
    assert not audit.exists()


@pytest.mark.parametrize("namespace", [None, "instrument-a"])
def test_deferred_final_binds_released_labels_after_comparison(synthetic_problem, tmp_path, monkeypatch, namespace):
    import sys
    from copy import deepcopy

    from ml_platform_symbolic import choose_hypothesis
    from ml_platform_symbolic.__main__ import main
    from ml_platform_symbolic.selection import audit_hypotheses, load_audit

    cfg = synthetic_problem
    cfg["search"]["engines"] = []
    cfg["split"]["final_labels"] = "deferred"
    if namespace:
        cfg["data"]["observation_identity"] = {"namespace": namespace}
    table = pd.read_csv(cfg["data"]["local_path"])
    split = pd.read_csv(cfg["split"]["file"])
    selected = table.sample_id.isin(split.loc[split.partition == "final", "sample_id"])
    released = table.loc[selected, ["sample_id", "y"]].iloc[::-1]
    table.loc[selected, "y"] = np.nan
    table.to_csv(cfg["data"]["local_path"], index=False)
    study = create_study({"problem": cfg, "final_history": "declared_unseen",
        "sources": [{"manual": {"id": "known", "expression": "2*x*x+1"}}]}, run_dir=tmp_path / "study")
    context, _, _, _ = load_study(study)
    with np.load(context["prepared"]["final"], allow_pickle=False) as inputs:
        assert "y" not in inputs
        expected_ids = inputs["row_ids"].tolist()
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=[])
    decision = choose_hypothesis(comparison, run_dir=tmp_path / "decision", reason="Freeze the audit cohort",
                                 audit_ids=["known@manual"])
    with pytest.raises(ValueError, match="separate --final-labels"):
        audit_hypotheses(study, decision, run_dir=tmp_path / "no-labels")
    assert not (tmp_path / "no-labels").exists()

    path = tmp_path / "released.csv"
    released.to_csv(path, index=False)
    audit_dir = tmp_path / "audit"
    monkeypatch.setattr(sys, "argv", ["symbolic", "audit", str(study), "--decision", str(decision),
                                      "--run-dir", str(audit_dir), "--final-labels", str(path)])
    main()
    audit, frozen = load_audit(audit_dir)
    assert audit["deferred_final_labels"]["sha256"] == digest(path)
    assert frozen["deferred_final_labels"]["target_column"] == "y"
    assert audit["exposure"]["status"] == "read"
    assert audit["exposure"]["released_labels"]["status"] == "read"
    assert audit["final_evidence_role"] == "holdout under explicit user declaration"
    assert audit["selection_changed"] is audit["refit"] is False
    with np.load(audit_dir / "predictions.npz", allow_pickle=False) as arrays:
        assert arrays["sample_id"].tolist() == expected_ids
        np.testing.assert_allclose(arrays["observed"], released.set_index("sample_id").loc[expected_ids, "y"])
    path.rename(tmp_path / "labels-removed-from-original-path.csv")
    report = export_outputs(comparison, decision_dir=decision, audit_dir=audit_dir,
                            output_dir=tmp_path / "outputs", figures=False)
    with (report / "tables/final_label_source.csv").open(encoding="utf-8", newline="") as stream:
        [row] = csv.DictReader(stream)
    assert row["sha256"] == audit["deferred_final_labels"]["sha256"] and row["target_column"] == "y"

    # Renamed/reordered labels remain the same evidence after the draft Train changes.
    fresh_cfg = deepcopy(cfg)
    other_source = Path(cfg["data"]["local_path"]).with_name("new-preparation.csv")
    table.loc[~selected, "y"] += .25
    table.to_csv(other_source, index=False)
    fresh_cfg["data"]["local_path"] = str(other_source)
    fresh = create_study({"problem": fresh_cfg, "final_history": "declared_unseen",
        "sources": [{"manual": {"id": "known", "expression": "2*x*x+1"}}]}, run_dir=tmp_path / "fresh-study")
    fresh_comparison = compare_equations(fresh, run_dir=tmp_path / "fresh-comparison", pair_ids=[])
    fresh_decision = choose_hypothesis(fresh_comparison, run_dir=tmp_path / "fresh-decision",
                                      reason="Independent declared choice", audit_ids=["known@manual"])
    copied = tmp_path / "reordered-labels.csv"
    released.iloc[::-1].to_csv(copied, index=False)
    second_dir = audit_hypotheses(fresh, fresh_decision, run_dir=tmp_path / "second-audit", final_labels=copied)
    second, _ = load_audit(second_dir)
    assert second["deferred_final_labels"]["sha256"] != audit["deferred_final_labels"]["sha256"]
    assert second["deferred_final_labels"]["collection_sha256"] == audit["deferred_final_labels"]["collection_sha256"]
    assert second["exposure"]["released_labels"]["prior_use"]
    assert second["final_evidence_role"].startswith("post-selection audit")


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
    report = resolve_report_view(read_report_document(output))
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



@pytest.mark.parametrize(("metric", "winner", "value"), [
    ("rmse", "three", 3), ("mae", "zero", 2), ("abs_error_p95", "three", 3),
])
def test_selection_metric_changes_representative_and_plot(synthetic_problem, tmp_path, metric, winner, value):
    path = synthetic_problem["data"]["local_path"]
    frame = pd.read_csv(path)
    frame["y"] = np.tile([0, 0, 6], len(frame) // 3)
    frame.to_csv(path, index=False)
    sources = [{"manual": {"id": name, "expression": str(constant)}}
               for name, constant in [("zero", 0), ("three", 3)]]
    study = create_study({"problem": synthetic_problem, "sources": sources,
                          "engineering_tolerance": {"metric": "mae", "value": 2.5, "unit": "1"},
                          "scoring": {"primary": metric, "report": [metric]}}, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    saved = read_json(comparison / "comparison.json")
    assert saved["display_ids"] == [winner + "@manual"]
    audit = score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison)
    support = read_json(audit / "audit.json")["results"][0]["prediction_support"]
    assert support["criteria"]["metric"] == "mae"
    assert support["observed_score"] == (2 if winner == "zero" else 3)
    assert support["established"] == (winner == "zero")
    assert next(row[metric] for row in saved["candidates"] if row["id"] in saved["display_ids"]) == pytest.approx(value)
    explicit = compare_equations(study, run_dir=tmp_path / "pair", pair_ids=["zero@manual", "three@manual"])
    view = build_report_view(explicit)
    figure = next(item for item in view["plots"]["figures"] if item["kind"] == "selection_tradeoff")
    assert figure["axes"]["y"]["quantity"] == metric
    assert next(row["y"] for row in figure["rows"] if row["candidate_id"] in saved["display_ids"]) == pytest.approx(value)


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
    from ml_platform_symbolic.equation_evaluation.api import open_study_evidence

    with open_study_evidence(study) as (_, _, _, data):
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
    assert alternative["nodes_saved"] == 2 and alternative["score_increase"] > 0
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
    artifacts = [study / "study.json", study / "evidence.zip", comparison / "comparison.json", comparison / "pair_arrays.npz"]
    before = {path: digest(path) for path in artifacts}

    def forbidden(*args, **kwargs):
        raise AssertionError("Rendering a saved slice cannot predict or fit")

    monkeypatch.setattr("ml_platform_symbolic.hypotheses.evaluate_prediction", forbidden)
    output = export_outputs(comparison, output_dir=tmp_path / "output", figures=False, show_ids=["other@manual"])
    rows = read_report_document(output)["slice_pair_rows"]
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
        (left, right), (lv, rv), observed=observed, risk={"aggregation": "rows"}, sample_ids=np.arange(7), segments=segments,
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
        risk={"aggregation": "rows"}, sample_ids=np.array(["row"]),
    )
    assert arrays["squared_error_difference_valid"][0]
    assert arrays["squared_error_difference"][0] == pytest.approx(expected)
    assert summary["paired_mse_difference"] == pytest.approx(expected)


def test_weighted_error_contrast_can_fit_when_individual_row_does_not():
    from ml_platform_symbolic.metrics import mean_squared_error_contrast

    contrast = squared_error_contrast(np.zeros(2), np.array([1e200, 1.]), np.zeros(2))
    loss, reason = mean_squared_error_contrast(*contrast, weights=np.array([1e-120, 1.]))
    assert reason is None and loss == pytest.approx(1e280)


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
    assert "representative_ids" not in saved and "representative_rule" not in saved
    assert {row["id"] for row in saved["candidates"]} == {"worse@manual", "best@manual"}
    opened = []
    monkeypatch.setattr("ml_platform_symbolic.selection._score_frozen_pool", lambda *a, **k: opened.append(True))
    score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison)
    assert opened == [True]
    for ids in (["worse@manual"], [], ["best@manual", "best@manual"]):
        write_json(comparison / "comparison.json", {**saved, "display_ids": ids})
        for external in (None, {"unused": True}):
            with pytest.raises(ValueError, match="Stored comparison evidence changed"):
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
    metric = "mae" if status == "threshold_not_met" else "rmse"
    study = create_study({
        "prepared_run": refs["run"], "sources": sources, "engineering_tolerance": {"metric": "rmse", "value": 0.5, "unit": "cm"},
        "regions": {"planned": {"x": bounds}},
        "prediction_comparison": {"reference": {"engine": "mean", "seed": 43}, "region": "planned",
                                  "metric": metric, "minimum_improvement": {"value": minimum_cm, "unit": "cm"}},
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    original = read_json(comparison / "comparison.json")
    protocol = original["prediction_comparison"]
    assert protocol["metric"] == metric
    assert protocol["reference_id"].startswith("mean/43/")
    assert protocol["bounds"] == {"x": bounds} and protocol["bound_units"] == {"x": "m"}
    assert protocol["minimum_improvement"] == {"value": minimum_cm / 100, "unit": "m"}
    assert protocol["declared_minimum_improvement"] == {"value": minimum_cm, "unit": "cm"}
    with monkeypatch.context() as changed:
        def forbidden(*args, **kwargs):
            raise AssertionError("A modified protocol reached observational data")

        changed.setattr("ml_platform_symbolic.selection._score_frozen_pool", forbidden)
        tampered = {**original, "prediction_comparison": {**protocol, "region": "other"}}
        write_json(comparison / "comparison.json", tampered)
        with pytest.raises(ValueError, match="Stored comparison evidence changed"):
            score_representatives(study, run_dir=tmp_path / "tampered", comparison_dir=comparison)
        write_json(comparison / "comparison.json", original)

    observations = tmp_path / "external.csv"
    pd.DataFrame({"sample_id": ["a", "b", "c"], "group": ["g1", "g1", "g2"],
                  "x": [200, 300, 400], "y": [501, 701, 901]}).to_csv(observations, index=False)
    request = write_json(tmp_path / "external.json", {"table": observations.name, "source": "Synthetic new batch",
                         "units": {"x": "cm", "y": "cm"}, "history": "known_exposed"})
    scored = tmp_path / "audit"
    score_representatives(study, run_dir=scored, comparison_dir=comparison, external=request)
    summary = read_json(scored / "audit.json")
    evidence = summary["prediction_comparison"]
    assert evidence["protocol"] == protocol and evidence["n_rows"] == n_rows
    assert evidence["history"] == "known_exposed" and evidence["evidence_role"] == EXTERNAL_EXPOSED
    assert {row["id"] for row in evidence["results"]} == set(original["display_ids"])
    alternate = next(row for row in evidence["results"] if row["id"].startswith("linear/43/"))
    assert alternate["status"] == status and alternate["n_joint_valid"] == n_valid
    if status == "not_assessable":
        assert alternate["improvement"] is None and alternate["reason"]
    else:
        assert alternate["improvement"] == pytest.approx(alternate["reference_score"] - alternate["candidate_score"])
        assert alternate["candidate_score"] == pytest.approx(0.01, abs=1e-6)
    result = next(row for row in summary["results"] if row["id"] == alternate["id"])
    assert result["prediction_support"]["established"] is False
    with np.load(scored / "predictions.npz", allow_pickle=False) as arrays:
        region = arrays["prediction_comparison_region"]
        assert region.sum() == n_rows
        np.testing.assert_array_equal(region, arrays[summary["region_masks"]["planned"]])
        assert result["regions"]["planned"][metric] == alternate["candidate_score"]
        if status != "not_assessable":
            pool = read_json(scored / "frozen_pool.json")
            index = pool["ids"].index(alternate["id"])
            residuals = arrays["observed"][region] - arrays[f"c{index}_prediction"][region]
            expected = np.mean(abs(residuals)) if metric == "mae" else np.sqrt(np.mean(residuals ** 2))
            assert alternate["candidate_score"] == pytest.approx(expected, abs=1e-14)
            reference_index = pool["ids"].index(protocol["reference_id"])
            errors = arrays["observed"][region] - arrays[f"c{reference_index}_prediction"][region]
            expected_reference = np.mean(abs(errors)) if metric == "mae" else np.sqrt(np.mean(errors ** 2))
            assert alternate["reference_score"] == pytest.approx(expected_reference)
    if status == "threshold_not_met":
        from ml_platform_symbolic import audit_hypotheses, choose_hypothesis
        from ml_platform_symbolic.selection import load_audit

        fixed_ids = original["display_ids"]
        choice = choose_hypothesis(comparison, run_dir=tmp_path / "explicit-choice", audit_ids=fixed_ids,
                                   reason="Audit both already frozen representatives")
        explicit = audit_hypotheses(study, choice, run_dir=tmp_path / "explicit-audit", external=request)
        explicit_data, explicit_pool = load_audit(explicit)
        assert explicit_data["prediction_comparison"] == evidence
        assert explicit_pool["scored_ids"] == fixed_ids
        subset_choice = choose_hypothesis(comparison, run_dir=tmp_path / "subset-choice", audit_ids=[alternate["id"]],
                                          reason="Assess just the alternate predictor's absolute criterion")
        subset = audit_hypotheses(study, subset_choice, run_dir=tmp_path / "subset-audit", external=request)
        subset_data, subset_pool = load_audit(subset)
        assert subset_pool["scored_ids"] == [alternate["id"]]
        assert subset_data["results"][0]["prediction_support"]["established"] is False
        relative = subset_data["prediction_comparison"]
        assert relative["protocol"]["reference_id"] is None
        assert relative["results"][0]["status"] == "not_assessable"
        assert "outside the frozen audit subjects" in relative["results"][0]["reason"]
        output = export_outputs(comparison, output_dir=tmp_path / "output", audit_dir=scored, figures=False)
        with (output / "tables/audit_prediction_comparison.csv").open(encoding="utf-8", newline="") as stream:
            [actual] = [row for row in csv.DictReader(stream) if row["subject_id"] == alternate["id"]]
        assert actual["reference_id"] == protocol["reference_id"] and actual["status"] == status
        assert actual["metric"] == metric
        assert actual["region"] == "planned" and int(actual["n_joint_valid"]) == n_valid
        assert float(actual["improvement"]) == alternate["improvement"]
        assert float(actual["minimum_improvement"]) == minimum_cm / 100
        assert status in (output / "README.txt").read_text(encoding="utf-8")
        assert status in (output / "report.html").read_text(encoding="utf-8")
        package = export_result(comparison, run_dir=tmp_path / "result", audit_dir=scored, figures=False,
                                subjects={"alternate": alternate["id"]}, show_ids=[alternate["id"]])
        view = load_result(package)["view"]
        section = next(s for s in view["sections"] if s["id"] == "observation_audit")
        relative = next(table for table in section["tables"] if table["id"] == "audit_prediction_comparison")
        [answer] = [row for row in relative["rows"] if row["subject_id"] == alternate["id"]]
        assert answer["status"] == status and answer["reference_id"] == protocol["reference_id"]
        cohort = next(table for table in section["tables"] if table["id"] == "audit_prediction_comparison_cohort")
        assert [row["sample_id"] for row in cohort["rows"]] == ["a", "b"]
    if status == "threshold_met":
        final = score_representatives(study, run_dir=tmp_path / "final", comparison_dir=comparison)
        final_evidence = read_json(final / "audit.json")["prediction_comparison"]
        assert final_evidence["protocol"] == protocol and final_evidence["partition"] == "Final"
        assert final_evidence["history"] == "unknown" and final_evidence["n_rows"] == 12


@pytest.mark.parametrize("also_absolute", [False, True])
def test_declared_missing_reference_is_unanswerable_without_suppressing_independent_criteria(
    synthetic_problem, tmp_path, also_absolute,
):
    study = create_study({
        "problem": synthetic_problem, "sources": [{"manual": {"id": "f", "expression": "2*x*x+1"}}],
        "prediction_comparison": {"reference": {"engine": "mean", "seed": 43}, "region": "all",
                                  "metric": "rmse", "minimum_improvement": {"value": 0.1, "unit": "1"}},
        **({"engineering_tolerance": {"metric": "rmse", "value": 0.1, "unit": "1"}} if also_absolute else {}),
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    protocol = read_json(comparison / "comparison.json")["prediction_comparison"]
    assert protocol["reference_id"] is None
    assert "no supplied comparison group" in protocol["reference_unavailable_reason"]
    final = Path(load_study(study)[0]["prepared"]["final"])
    if not also_absolute:
        final.unlink()
        with pytest.raises(AuditUnavailable, match="no supplied comparison group"):
            score_representatives(study, run_dir=tmp_path / "external", comparison_dir=comparison,
                                  external=tmp_path / "missing-external.json")
        with pytest.raises(AuditUnavailable, match="no supplied comparison group"):
            score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison)
        audit = None
    else:
        audit = score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison)
    view = build_report_view(comparison, audit_dir=audit)
    section = next(s for s in view["sections"] if s["id"] == "observation_audit")
    [answer] = next(table for table in section["tables"] if table["id"] == "audit_prediction_comparison")["rows"]
    assert answer["status"] == "not_assessable" and answer["reason"] == protocol["reference_unavailable_reason"]
    if also_absolute:
        [absolute] = next(table for table in section["tables"] if table["id"] == "audit_metrics")["rows"][:1]
        assert absolute["prediction_support"] is True and absolute["n_rows"] == 12
        assert answer["candidate_score"] == absolute["rmse"] and answer["partition"] == "Final"
    else:
        assert [table["id"] for table in section["tables"]] == ["audit_prediction_comparison"]
        assert answer["partition"] == "Audit plan" and answer["n_rows"] is None
        assert not (tmp_path / "audit").exists()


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
