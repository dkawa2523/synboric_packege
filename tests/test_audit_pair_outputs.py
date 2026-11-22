from problem_fixtures import public_study_input
import csv
import json
from pathlib import Path

import pandas as pd
import pytest
from ml_platform_symbolic import (
    assess_audit_support,
    audit_hypotheses,
    choose_hypothesis,
    compare_equations,
    create_study,
    export_outputs,
)
from ml_platform_symbolic.data import read_json, write_json


def _rows(directory, name):
    with (directory / "tables" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_fixed_final_and_external_pairs_keep_units_observations_and_audit_scope(synthetic_config, tmp_path, monkeypatch):
    data = synthetic_config["data"]
    data.update(units={"x": "cm", "y": "cm"}, domain={"x": [0, 300]})
    frame = pd.read_csv(data["local_path"])
    x_cm = frame.x * 100
    frame.assign(x=x_cm, y=x_cm, regime="routine").to_csv(data["local_path"], index=False)
    study = create_study(public_study_input({
        "problem": synthetic_config, "strata_column": "regime", "input_distance": True,
        "regions": {"window": {"x": [90, 210]}, "empty": {"x": [700, 710]}},
        "sources": [{"manual": {"id": name, "expression": expression}}
                    for name, expression in (("identity", "x"), ("zero", "0"), ("other", "2*x"))],
    }), run_dir=tmp_path / "study")
    ids = ["identity@manual", "zero@manual"]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=ids)
    choice = choose_hypothesis(comparison, run_dir=tmp_path / "choice", audit_ids=ids, reason="Fixed contrast")
    assert read_json(choice / "decision.json")["audit_pairs"] == [ids]
    final = audit_hypotheses(study, choice, run_dir=tmp_path / "final")
    external_csv = tmp_path / "new.csv"
    pd.DataFrame({
        "sample_id": ["new01", "new02", "new03"], "x": [1000, 2000, 4000], "y": [1000, 2000, 4000],
        "group": ["newA", "newA", "newB"], "regime": ["routine", "routine", "outside"],
    }).to_csv(external_csv, index=False)
    request = write_json(tmp_path / "external.json", {
        "table": external_csv.name, "source": "Separate instrument batch",
        "units": {"x": "mm", "y": "mm"}, "history": "known_exposed",
    })
    external = audit_hypotheses(study, choice, run_dir=tmp_path / "external", external=request)
    support = assess_audit_support(external, choice, run_dir=tmp_path / "support")
    external_csv.unlink()
    Path(request).unlink()

    def forbidden(*args, **kwargs):
        pytest.fail("Presentation must only read the saved observations and contrasts")

    monkeypatch.setattr("ml_platform_symbolic.hypotheses.evaluate_prediction", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.selection.load_external_observations", forbidden)
    for label, audit in (("Final", final), ("External", external), ("Replayed", support)):
        output = export_outputs(comparison, output_dir=tmp_path / f"output-{label}", figures=False,
                                decision_dir=choice, audit_dir=audit, representative_ids=ids[1:], representatives_only=True)
        observations = _rows(output, "audit_pair_rows.csv")
        metrics = {(row["scope"], row["subset"]): row for row in _rows(output, "audit_pair_metrics.csv")}
        assert {(row["left"], row["right"]) for row in observations} == {tuple(ids)}
        assert all(row["unit"] == "cm" and row["paired_mse_difference_unit"] == "(cm)^2" for row in observations)
        assert metrics["region", "empty"]["n_rows"] == "0" and metrics["region", "empty"]["reason"]
        assert metrics["region", "empty"]["paired_mse_difference"] == ""
        if label == "Final":
            assert len(observations) == 12 and observations[0]["sample_id"] == "r48"
            assert observations[0]["group"] == "16" and observations[0]["partition"] == "Final"
            assert metrics["all", "all"]["n_squared_error_difference_valid"] == "12"
        else:
            assert [row["sample_id"] for row in observations] == ["new01", "new02", "new03"]
            first, _, last = observations
            assert first["partition"] == "External" and first["history"] == "known_exposed"
            assert json.loads(first["inputs"]) == {"x": 100.0} and json.loads(first["regions"]) == ["window"]
            assert first["group"] == "newA" and first["stratum"] == "routine" and first["input_distance"]
            assert float(first["observed"]) == float(first["left_minus_right"]) == 100.0
            assert float(first["squared_error_difference"]) == -10000.0
            assert last["joint_prediction_valid"] == "False" and last["input_distance_status"] == "invalid_inputs"
            assert last["left_minus_right"] == last["squared_error_difference"] == ""
            assert last["difference_reason"] and last["squared_error_difference_reason"]
            for subset in (("group", "newA"), ("stratum", "routine"), ("region", "window")):
                assert float(metrics[subset]["paired_mse_difference"]) == pytest.approx(-25000.0)
            assert metrics["all", "all"]["paired_mse_difference"] == ""
            assert metrics["train_range", "invalid_inputs"]["n_rows"] == "1"
        if label == "External":
            external_rows, external_metrics = observations, metrics
        elif label == "Replayed":
            assert (observations, metrics) == (external_rows, external_metrics)


def test_audit_pairs_survive_display_filter_and_missing_unit_stays_unknown(synthetic_config, tmp_path):
    synthetic_config["data"]["units"].pop("y")
    study = create_study(public_study_input({
        "problem": synthetic_config,
        "sources": [{"manual": {"id": name, "expression": value}}
                    for name, value in (("first", "x"), ("second", "2*x"), ("third", "0"))],
    }), run_dir=tmp_path / "study")
    ids = ["first@manual", "second@manual", "third@manual"]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=ids)
    choice = choose_hypothesis(comparison, run_dir=tmp_path / "choice", audit_ids=ids, reason="Fixed audit set")
    audit = audit_hypotheses(study, choice, run_dir=tmp_path / "audit")
    output = export_outputs(comparison, output_dir=tmp_path / "output", figures=False, audit_dir=audit,
                            decision_dir=choice, representative_ids=ids[:1], representatives_only=True)
    pair_rows = _rows(output, "audit_pair_rows.csv")
    expected = {(ids[0], ids[1]), (ids[0], ids[2]), (ids[1], ids[2])}
    assert {(row["left"], row["right"]) for row in pair_rows} == expected
    assert len(pair_rows) == 3 * 12
    metrics = _rows(output, "audit_pair_metrics.csv")
    assert {(row["left"], row["right"]) for row in metrics if row["scope"] == "all"} == expected
    assert all(row["unit"] == "" and row["paired_mse_difference_unit"] == "" for row in [*pair_rows, *metrics])

    older = choose_hypothesis(comparison, run_dir=tmp_path / "older-choice", reason="Legacy whole-pool audit")
    old_audit = audit_hypotheses(study, older, run_dir=tmp_path / "older-audit")
    support = assess_audit_support(old_audit, older, run_dir=tmp_path / "older-support")
    old_output = export_outputs(comparison, output_dir=tmp_path / "older-output", figures=False,
                                decision_dir=older, audit_dir=support)
    assert not list((old_output / "tables").glob("audit_pair_*.csv"))
