"""Saved counterexample points keep working evidence and explicit source coordinates."""
import csv
import json
from copy import deepcopy

import numpy as np
import pandas as pd
from ml_platform_symbolic import compare_equations, create_study, export_outputs
from ml_platform_symbolic.config import _resolve_config as resolve_config
from ml_platform_symbolic.data import digest, prepare, read_json
from ml_platform_symbolic.report_data import _public_pair_metrics


def voltage_schema(config, tmp_path, *, mapped=False):
    config = deepcopy(config)
    config["search"]["engines"] = ["linear"]
    data = config["data"]
    if mapped:
        frame = pd.read_csv(data["local_path"])
        frame["z"] = frame.x * 2
        frame.to_csv(data["local_path"], index=False)
        data["feature_columns"] = ["x", "z"]
    data["units"] = {name: "mV" for name in data["feature_columns"]} | {"y": "1"}
    data["domain"] = {name: [-10, 10] for name in data["feature_columns"]}
    if mapped:
        config["input_map"] = {
            "kind": "affine_chart", "source_units": {"x": "V", "z": "V"},
            "target_columns": ["u", "v"], "target_units": {"u": "V", "v": "V"},
            "forward": {"matrix": [[1, 1], [-1, 1]], "offset": [.001, -.002]},
            "inverse": {"matrix": [[.5, -.5], [.5, .5]], "offset": [-.0015, .0005]},
        }
    refs = prepare(resolve_config(config), tmp_path / "prepare")
    return read_json(refs["run"])


def test_working_voltage_witness_is_preserved_and_public_point_is_named(synthetic_config, tmp_path):
    schema = voltage_schema(synthetic_config, tmp_path)
    evidence = {"counterexample_X": [-.002], "equivalence": "domain counterexample"}
    before = deepcopy(evidence)
    shown = _public_pair_metrics(evidence, schema)
    assert evidence == before and shown["counterexample_X"] == [-.002]
    assert shown["counterexample_coordinates"] == "working inputs"
    assert shown["counterexample_working_columns"] == ["x"]
    assert shown["counterexample_working_units"] == [v["unit"] for v in schema["variables"]]
    assert shown["counterexample_inputs"] == {"x": -2.}
    assert shown["counterexample_input_units"] == {"x": "mV"}
    assert shown["counterexample_conversion_reason"] is None


def test_affine_inverse_and_unit_conversion_describe_same_point(synthetic_config, tmp_path):
    schema = voltage_schema(synthetic_config, tmp_path, mapped=True)
    shown = _public_pair_metrics({"counterexample_X": [.006, .001]}, schema)
    assert shown["counterexample_X"] == [.006, .001]
    assert shown["counterexample_working_columns"] == ["u", "v"]
    np.testing.assert_allclose([shown["counterexample_inputs"][name] for name in ("x", "z")], [1., 4.])
    assert shown["counterexample_input_units"] == {"x": "mV", "z": "mV"}
    assert shown["counterexample_input_coordinates"] == "public source inputs"


def test_unrepresentable_frozen_affine_conversion_keeps_raw_and_reason(synthetic_config, tmp_path):
    config = deepcopy(synthetic_config)
    config["data"]["units"] = {"x": "mV", "y": "1"}
    config["search"]["engines"] = ["linear"]
    config["input_map"] = {
        "kind": "affine_chart", "source_units": {"x": "V"},
        "target_columns": ["u"], "target_units": {"u": "V"},
        "forward": {"matrix": [[.01]], "offset": [0.]},
        "inverse": {"matrix": [[100.]], "offset": [0.]},
    }
    refs = prepare(resolve_config(config), tmp_path / "overflow-prepare")
    schema = read_json(refs["run"])
    evidence = {"counterexample_X": [1e308]}
    before = deepcopy(evidence)
    with np.errstate(over="ignore", invalid="ignore"):
        shown = _public_pair_metrics(evidence, schema)
    assert evidence == before and shown["counterexample_X"] == [1e308]
    assert shown["counterexample_working_columns"] == ["u"]
    assert shown["counterexample_inputs"] is None and shown["counterexample_input_units"] is None
    assert shown["counterexample_conversion_reason"]
    assert "Infinity" not in json.dumps(shown, allow_nan=False)


def test_malformed_witness_shape_is_preserved_without_public_guess(synthetic_config, tmp_path):
    schema = voltage_schema(synthetic_config, tmp_path)
    evidence = {"counterexample_X": [1., 2.]}
    before = deepcopy(evidence)
    shown = _public_pair_metrics(evidence, schema)
    assert evidence == before and shown["counterexample_X"] == [1., 2.]
    assert shown["counterexample_inputs"] is None
    assert "frozen working schema" in shown["counterexample_conversion_reason"]


def test_saved_pair_csv_and_replay_keep_units_without_predicting(synthetic_config, tmp_path, monkeypatch):
    from ml_platform_symbolic.equation_evaluation.backends import interpretation

    voltage_schema(synthetic_config, tmp_path)
    study = create_study({"prepared_run": str(tmp_path / "prepare/run.json"), "sources": [
        {"manual": {"id": "log", "expression": "log(x/reference)", "parameters": {
            "reference": {"value": .001, "trainable": False, "unit": "V"}}}},
        {"manual": {"id": "abs_log", "expression": "log(abs(x)/reference)", "parameters": {
            "reference": {"value": .001, "trainable": False, "unit": "V"}}}},
    ]}, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=["log@manual", "abs_log@manual"])
    saved = read_json(comparison / "comparison.json")
    assert saved["pairs"][0]["counterexample_X"][0] < 0
    protected = {str(p): digest(p) for p in (comparison / "comparison.json", comparison / "pair_arrays.npz", study / "study.json")}

    def forbidden(*args, **kwargs):
        raise AssertionError("Witness presentation cannot evaluate or select again")

    monkeypatch.setattr("ml_platform_symbolic.hypotheses.evaluate_prediction", forbidden)
    monkeypatch.setattr(interpretation, "evaluate_prediction", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.expressions.evaluate", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.selection.select_representatives", forbidden)
    output = export_outputs(comparison, output_dir=tmp_path / "output", figures=False, include_html=True)
    with (output / "tables/pair_metrics.csv").open(encoding="utf-8", newline="") as stream:
        row, = csv.DictReader(stream)
    assert json.loads(row["counterexample_X"]) == saved["pairs"][0]["counterexample_X"]
    point = json.loads(row["counterexample_inputs"])
    np.testing.assert_allclose(point["x"], saved["pairs"][0]["counterexample_X"][0] * 1000)
    assert json.loads(row["counterexample_input_units"]) == {"x": "mV"}
    assert row["counterexample_coordinates"] == "working inputs"
    replay = export_outputs(output, output_dir=tmp_path / "replay", figures=False)
    assert (replay / "tables/pair_metrics.csv").read_bytes() == (output / "tables/pair_metrics.csv").read_bytes()
    html = (output / "report.html").read_text(encoding="utf-8")
    assert "counterexample_inputs" in html and "counterexample_input_units" in html
    assert {name: digest(name) for name in protected} == protected
