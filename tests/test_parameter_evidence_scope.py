"""Expensive coefficient diagnostics are explicit and cannot change prediction decisions."""
import csv
from copy import deepcopy

import numpy as np
import pytest
from ml_platform_symbolic import compare_equations, create_study
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.equation_evaluation import api, numerical
from ml_platform_symbolic.report_data import build_report_view
from ml_platform_symbolic.selection import choose_hypothesis, select_representatives
from ml_platform_symbolic.units import canonical_unit
from problem_fixtures import report_subject_evidence


def study_plan(config):
    return {
        "problem": config,
        "engineering_tolerance": {"metric": "rmse", "value": 0.01, "unit": canonical_unit(config["data"]["units"][config["data"]["target_column"]])},
        "sources": [
            {"manual": {"id": "fit", "expression": "a*x*x+1", "parameters": {
                "a": {"value": 2., "trainable": True, "unit": "1"},
            }}},
            {"manual": {"id": "fixed", "expression": "2*x+1"}},
            {"manual": {"id": "invalid", "expression": "sqrt(x-2)"}},
        ],
    }


def prediction_rows(rows):
    return [{k: v for k, v in row.items() if k != "local_parameter_identifiability"} for row in rows]


def test_optional_diagnostic_preserves_metrics_masks_selection_and_saved_report(synthetic_problem, tmp_path, monkeypatch):
    plan = study_plan(synthetic_problem)
    original = deepcopy(plan)
    calls = []
    original_evidence, original_load = numerical.local_parameter_evidence, api.load_prepared

    def diagnose(record, *args, **kwargs):
        calls.append(record["id"])
        return original_evidence(record, *args, **kwargs)

    def load(refs, provenance, partition, **options):
        assert partition in {"train", "selection"}
        return original_load(refs, provenance, partition, **options)

    monkeypatch.setattr(numerical, "local_parameter_evidence", diagnose)
    monkeypatch.setattr(api, "load_prepared", load)
    skipped = create_study(plan, run_dir=tmp_path / "skipped")
    assert plan == original and calls == []
    context, records, rows, arrays = api.load_study(skipped)
    assert all(row["local_parameter_identifiability"]["status"] == "not_computed" for row in rows)
    assert not rows[2]["eligible"]  # no invalid row exclusion or diagnostic-based eligibility
    assert not arrays["c2_train_valid"].all()
    original_records = deepcopy(records)
    replay = {k: v for k, v in plan.items() if k != "problem"}
    replay["prepared_run"] = context["prepared"]["run"]
    replay["parameter_evidence_ids"] = [r["id"] for r in records]
    requested = create_study(replay, run_dir=tmp_path / "requested")
    _, replay_records, replay_rows, replay_arrays = api.load_study(requested)
    assert calls == ["fit@manual", "fixed@manual"]
    assert records == original_records == replay_records
    assert prediction_rows(rows) == prediction_rows(replay_rows)
    assert arrays.keys() == replay_arrays.keys()
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], replay_arrays[key])
    assert [r["local_parameter_identifiability"]["status"] for r in replay_rows] == [
        "computed", "not_applicable", "unavailable",
    ]
    assert context["parameter_evidence_ids"] == []
    decisions = []
    comparisons = []
    for index, (study, source, evidence) in enumerate(((skipped, records, rows), (requested, replay_records, replay_rows))):
        [(record, _)] = select_representatives(source, evidence, metric="rmse").values()
        representative = record["id"]
        assert representative == "fit@manual"
        comparison = compare_equations(study, run_dir=tmp_path / f"compare{index}", pair_ids=["fit@manual", "fixed@manual", "invalid@manual"])
        comparisons.append(comparison)
        choice = choose_hypothesis(comparison, run_dir=tmp_path / f"choice{index}", candidate_id=representative,
                                   reason="Same frozen Selection RMSE rule")
        decision = read_json(choice / "decision.json")
        decisions.append((decision["selected_id"], decision["status"]))
    assert decisions == [("fit@manual", "adopt")] * 2

    def forbidden(*args, **kwargs):
        raise AssertionError("Reports must read saved evidence, never recompute")

    monkeypatch.setattr(numerical, "local_parameter_evidence", forbidden)
    for comparison, saved in zip(comparisons, (rows, replay_rows), strict=True):
        view = build_report_view(comparison)
        assert [report_subject_evidence(view, r["id"])["local_parameter_identifiability"] for r in view["subjects"]] == [
            r["local_parameter_identifiability"] for r in saved
        ]
        requested_ids = {row["id"] for row in saved if row["local_parameter_identifiability"]["status"] != "not_computed"}
        assert ("coefficients" in view["reading_order"]) is bool(requested_ids)
        sections = [section for section in view["sections"] if section["id"] == "coefficients"]
        if requested_ids:
            assert {row["subject_id"] for table in sections[0]["tables"] for row in table["rows"]} == requested_ids
            assert sections[0]["tables"][0]["role"] == "answer"
        else:
            assert not sections


def test_only_explicit_ids_receive_diagnostic(synthetic_problem, tmp_path, monkeypatch):
    plan = study_plan(synthetic_problem)
    plan["parameter_evidence_ids"] = ["fit@manual"]
    called = []
    original = numerical.local_parameter_evidence

    def counted(record, *args, **kwargs):
        called.append(record["id"])
        return original(record, *args, **kwargs)

    monkeypatch.setattr(numerical, "local_parameter_evidence", counted)
    study = create_study(plan, run_dir=tmp_path / "study")
    context, _, rows, _ = api.load_study(study)
    assert called == context["parameter_evidence_ids"] == ["fit@manual"]
    assert [row["local_parameter_identifiability"]["status"] for row in rows] == [
        "computed", "not_computed", "not_computed",
    ]
    # Explicit coefficient questions are visible without expanding the scientific pair cohort.
    comparison = compare_equations(study, pair_ids=["fixed@manual"], run_dir=tmp_path / "comparison")
    saved = read_json(comparison / "comparison.json")
    view = build_report_view(comparison)
    assert view["comparison_subject_ids"] == saved["display_ids"] == ["fixed@manual"]
    assert view["pairs"] == saved["pairs"] == []
    assert view["display_ids"] == ["fixed@manual", "fit@manual"]
    assert "coefficients" in view["reading_order"]
    local = rows[0]["local_parameter_identifiability"]
    assert local["n_samples"] == 12  # Four Selection groups, three rows per group.
    table = next(table for section in view["sections"] for table in section["tables"] if table["id"] == "local_coefficients")
    assert table["role"] == "answer" and "condition_summary" in table["primary_columns"]
    [answer] = table["rows"]
    assert answer["subject_id"] == "fit@manual"
    summary = answer["condition_summary"]
    assert all(text in summary for text in ("Selection", "n=12", "unweighted", "有限差分", "尺度付きJacobian SVD",
                                            "÷ √n", "ambient", "可行接方向ではない", "CI・大域同定の証明ではない"))
    for key, value in local.items():
        assert answer[key] == value
    # Ordinary exports retain the same local meaning alongside full saved scales/steps.
    from ml_platform_symbolic.reporting import export_output_data
    output = export_output_data(view, output_dir=tmp_path / "output", figures=False, include_html=False)
    with (output / "tables/local_coefficients.csv").open(encoding="utf-8", newline="") as stream:
        [exported] = csv.DictReader(stream)
    assert exported["condition_summary"] == summary
    assert exported["method"] == local["method"] and exported["coordinate_scope"] == local["coordinate_scope"]
    assert summary in (output / "README.txt").read_text(encoding="utf-8")
    focused = build_report_view(comparison, show_ids=["fixed@manual"])
    assert focused["display_ids"] == ["fixed@manual"] and focused["plots"] == view["plots"]
    assert called == ["fit@manual"]


@pytest.mark.parametrize("ids", [None, True, "fit@manual", {}, [None], [[]], [""], [" "], ["fit@manual"] * 2,
                                  ["missing@manual"]])
def test_rejects_ambiguous_or_unknown_diagnostic_request(synthetic_problem, tmp_path, ids):
    plan = study_plan(synthetic_problem)
    plan["parameter_evidence_ids"] = ids
    with pytest.raises(ValueError, match="parameter_evidence_ids"):
        create_study(plan, run_dir=tmp_path / "invalid")


def test_requested_native_failure_does_not_become_an_equation(synthetic_problem, tmp_path):
    study = create_study(study_plan(synthetic_problem), run_dir=tmp_path / "study")
    context, _, _, arrays = api.load_study(study)
    failed = {"id": "engine/42@native_result", "kind": "native_result", "unavailable_reason": "native failed"}
    context["parameter_evidence_ids"] = [failed["id"]]
    row = numerical._numerical(context, [failed], arrays)[0]
    assert not row["prediction_available"] and not row["eligible"]
    assert row["local_parameter_identifiability"]["status"] == "unavailable"
    assert "metrics" not in row
