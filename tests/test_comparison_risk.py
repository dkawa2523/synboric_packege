"""Purpose-defined comparison weights never change the fitting problem or rows."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import audit_hypotheses, choose_hypothesis, compare_equations, create_study, fit_hypotheses
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.metrics import residual_summary, score_prediction
from ml_platform_symbolic.units import canonical_unit


def problem(tmp_path):
    x = np.tile([0.] * 9 + [1.], 3)
    table = pd.DataFrame({"sample_id": [f"s{i}" for i in range(30)], "site": [f"site{i}" for i in range(30)],
                          "regime": np.tile(["A"] * 9 + ["B"], 3),
                          "condition": np.tile(["edge"] * 2 + ["routine"] * 7 + ["edge"], 3),
                          "x": x, "y": np.zeros(30)})
    table.to_csv(tmp_path / "data.csv", index=False)
    table[["sample_id"]].assign(partition=np.repeat(["train", "selection", "final"], 10)).to_csv(tmp_path / "split.csv", index=False)
    return {'data': {'local_path': str(tmp_path / 'data.csv'), 'feature_columns': ['x'], 'target_column': 'y', 'units': {'x': '1', 'y': '1'}}, 'split': {'file': str(tmp_path / 'split.csv'), 'group_column': 'site'}, 'search': {'engines': []}, 'evaluation': {'mode': 'holdout'}, 'requirements': {'max_nodes': 30}}


def test_residual_percentiles_keep_exact_empirical_mass_boundaries():
    observed = np.r_[np.arange(1., 10.), 1000.]
    result = score_prediction(observed, np.zeros(10), valid=np.ones(10, bool), risk={"aggregation": "rows"})
    assert result["residual_summary"]["absolute_error_quantiles"][1] == {"probability": .9, "value": 9.}

    # One of two equally weighted groups has all three residuals at or below 3.
    observed = np.array([1., 2., 3., 1000.])
    result = score_prediction(observed, np.zeros(4), valid=np.ones(4, bool),
                              risk={"aggregation": "equal_groups"}, labels=["a", "a", "a", "b"])
    assert result["residual_summary"]["absolute_error_quantiles"][0] == {"probability": .5, "value": 3.}

    # Exactly 95% of the row mass is at zero, but only half of the group mass.
    errors = np.r_[np.zeros(19), 8.]
    options = {"valid": np.ones(20, bool)}
    assert score_prediction(errors, np.zeros(20), **options, risk={"aggregation": "rows"})["abs_error_p95"] == 0.
    group_score = score_prediction(errors, np.zeros(20), **options, risk={"aggregation": "equal_groups"},
                                   labels=["A"] * 19 + ["B"])
    assert group_score["abs_error_p95"] == 8.


def test_public_equal_group_risk_changes_ranking_and_survives_fixed_audit(tmp_path):
    cfg = problem(tmp_path)
    base = {"problem": cfg, "strata_column": "condition", "engineering_tolerance": {"metric": "rmse", "value": .5, "unit": canonical_unit(cfg["data"]["units"][cfg["data"]["target_column"]])},
            "sources": [{"manual": {"id": "f", "expression": "1-x"}},
                        {"manual": {"id": "g", "expression": "2*x"}}]}
    studies = {}
    for label, policy in (("row", {"aggregation": "rows"}),
                          ("group", {"aggregation": "equal_groups", "group_column": "regime"})):
        studies[label] = create_study({**base, "comparison_risk": policy}, run_dir=tmp_path / label)
    row_context, _, row_scores, _ = load_study(studies["row"])
    context, _, scores, _ = load_study(studies["group"])
    assert row_context["comparison_risk"]["aggregation"] == "rows"
    np.testing.assert_allclose([r["metrics"]["selection"]["rmse"]**2 for r in row_scores], [.9, .4])
    np.testing.assert_allclose([r["metrics"]["selection"]["rmse"]**2 for r in scores], [.5, 2.])
    for record in scores:
        assert record["strata"]["selection"]["edge"]["rmse"] == pytest.approx(record["metrics"]["selection"]["rmse"])
        assert record["metrics"]["selection"]["residual_summary"]["n_rows"] == 10
        assert record["strata"]["selection"]["routine"]["risk"]["missing_groups"] == ["B"]
    summary = scores[0]["metrics"]["selection"]["residual_summary"]
    assert summary["bias"] == pytest.approx(-.5)
    assert summary["exceedance_fraction"] == pytest.approx(.5)
    assert summary["absolute_error_quantiles"][1]["value"] == 1
    comparison = compare_equations(studies["group"], run_dir=tmp_path / "comparison", pair_ids=["f@manual", "g@manual"])
    pair = read_json(comparison / "comparison.json")["pairs"][0]
    assert pair["risk"]["n_groups"] == 2
    assert pair["paired_mse_difference"] == pytest.approx(-1.5)
    from ml_platform_symbolic.reporting import load_report_view

    view = load_report_view(comparison)
    [difference] = [figure for figure in view["plots"]["figures"] if figure["kind"] == "selection_pair_difference"]
    assert difference["collection"] == "comparison" and len(difference["rows"]) == 10
    assert {(row["left"], row["right"]) for row in difference["rows"]} == {(pair["left"], pair["right"])}
    main_tables = {table["id"]: table for section in view["sections"] for table in section["tables"]}
    assert "risk_summary" in main_tables["observation_summary"]["primary_columns"]
    for row in main_tables["observation_summary"]["rows"]:
        assert row["risk"]["aggregation"] == "equal_groups" and row["risk"]["n_groups"] == 2
        assert all(fragment in row["risk_summary"] for fragment in ("各群を等重み", "regime", "全10行", "2群"))
    [pair_row] = main_tables["pair_metrics"]["rows"]
    assert pair_row["risk"] == pair["risk"] and pair_row["partition"] == "Selection"
    assert all(fragment in pair_row["risk_summary"] for fragment in ("各群を等重み", "regime", "全10行", "2群"))
    import csv
    import json

    from ml_platform_symbolic.reporting import export_output_data

    original = deepcopy(view)
    comparison_hash = digest(comparison / "comparison.json")
    output = export_output_data(view, output_dir=tmp_path / "readout", figures=False, include_html=False)
    assert view == original and digest(comparison / "comparison.json") == comparison_hash
    main = (output / "README.txt").read_text(encoding="utf-8").split("保存と次の利用:", 1)[0]
    primary = main_tables["observation_summary"]
    assert primary["scope"] in main
    for row in primary["rows"]:
        assert row["risk_summary"] in main
    with (output / "tables/observation_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        exported = list(csv.DictReader(stream))
    assert [row["risk_summary"] for row in exported] == [row["risk_summary"] for row in primary["rows"]]
    assert [json.loads(row["risk"]) for row in exported] == [row["risk"] for row in primary["rows"]]
    answer = next(item for section in view["sections"] for item in section["answer_items"]
                  if any(ref["table_id"] == primary["id"] for ref in item["answer_refs"]))
    assert answer["condition_table_ids"]
    for identifier in answer["condition_table_ids"]:
        assert "tables/" + identifier + ".csv" in main and "metadata/" + identifier + ".txt" in main
        assert (output / "tables" / (identifier + ".csv")).is_file()
        assert (output / "metadata" / (identifier + ".txt")).is_file()
    choice = choose_hypothesis(comparison, run_dir=tmp_path / "choice", reason="Predeclare the same two audit subjects",
                              audit_ids=["f@manual", "g@manual"])
    final = read_json(audit_hypotheses(studies["group"], choice, run_dir=tmp_path / "audit") / "audit.json")
    assert final["comparison_risk"] == context["comparison_risk"]
    np.testing.assert_allclose([r["target_metrics"]["rmse"]**2 for r in final["results"]], [.5, 2.])
    assert final["pairs"][0]["paired_mse_difference"] == pytest.approx(-1.5)
    final_view = load_report_view(comparison, decision_dir=choice, audit_dir=tmp_path / "audit")
    [audit_pair] = final_view["audit"]["pairs"]
    assert audit_pair["risk"] == final["pairs"][0]["risk"] and audit_pair["partition"] == "Final"
    assert audit_pair["risk_summary"] == pair_row["risk_summary"]
    assert final_view["audit"]["comparison_risk"] == final["comparison_risk"]
    external = pd.read_csv(cfg["data"]["local_path"]).iloc[:10].copy()
    external["sample_id"] = [f"external{i}" for i in range(10)]
    external["site"] = [f"external-site{i}" for i in range(10)]
    external.to_csv(tmp_path / "external.csv", index=False)
    request = write_json(tmp_path / "external.json", {"table": "external.csv", "units": {"x": "1", "y": "1"},
                         "source": "Independent synthetic reference", "history": "known_exposed"})
    audited = read_json(audit_hypotheses(studies["group"], choice, run_dir=tmp_path / "external-audit", external=request) / "audit.json")
    np.testing.assert_allclose([r["target_metrics"]["rmse"]**2 for r in audited["results"]], [.5, 2.])


def test_invalid_predictions_do_not_redefine_equal_group_population(tmp_path):
    study = create_study({"problem": problem(tmp_path),
        "comparison_risk": {"aggregation": "equal_groups", "group_column": "regime"},
        "sources": [{"manual": {"id": "pole", "expression": "1/x"}}]}, run_dir=tmp_path / "study")
    _, _, scores, _ = load_study(study)
    metric = scores[0]["metrics"]["selection"]
    assert metric["rmse"] is None and metric["residual_summary"]["bias"] is None
    assert metric["risk"]["n_rows"] == 10 and metric["risk"]["n_groups"] == 2
    assert metric["residual_summary"]["n_valid"] == 1


def test_residual_summary_preserves_representable_small_differences_at_large_offset():
    base = 1e100
    observed = np.asarray([base, np.nextafter(base, np.inf)])
    predicted = np.asarray([base, base])
    expected = observed[1] - base
    result = residual_summary(observed, predicted, valid=np.ones(2, bool), tolerance=0)
    assert result["bias"] == expected / 2
    assert result["absolute_error_quantiles"][-1]["value"] == expected
    assert result["exceedance_fraction"] == .5


def test_comparison_risk_does_not_change_least_squares_fit(tmp_path):
    cfg = problem(tmp_path)
    frame = pd.read_csv(cfg["data"]["local_path"])
    frame["y"] = np.where(frame.regime == "A", 1., 2.)
    frame.to_csv(cfg["data"]["local_path"], index=False)
    fitted = []
    for name, policy in (("rows", {"aggregation": "rows"}),
                         ("groups", {"aggregation": "equal_groups", "group_column": "regime"})):
        study = create_study({"problem": cfg, "comparison_risk": policy,
            "sources": [{"manual": {"id": "constant", "expression": "a",
                "parameters": {"a": {"value": 0., "trainable": True, "unit": "1", "bounds": [None, None]}}}}]},
            run_dir=tmp_path / name)
        fit = fit_hypotheses(study, run_dir=tmp_path / (name + "-fit"), ids=["constant@manual"])
        fitted.append(read_json(fit / "fit_0.json")["equation"]["parameters"]["a"]["value"])
    np.testing.assert_allclose(fitted, [1.1, 1.1], atol=1e-7)
