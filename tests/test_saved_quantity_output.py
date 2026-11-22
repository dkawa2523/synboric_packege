"""Ordinary output projects saved quantities without estimating them."""
from problem_fixtures import public_study_input

import csv
import json
from copy import deepcopy

from ml_platform_symbolic import compare_equations, create_study, export_outputs
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.report_data import build_report_view
from ml_platform_symbolic.reporting import export_output_data


def test_quantity_and_native_provenance_survive_plain_output_without_calculation(synthetic_config, tmp_path, monkeypatch):
    study = create_study(public_study_input({"problem": synthetic_config, "sources": [{"manual": {
        "id": "law", "expression": "a*x*x+1", "parameters": {"a": {"value": 2, "unit": "1", "trainable": True}},
    }}]}), run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison")
    view = build_report_view(comparison)
    quantity = {"quantity": "q", "kind": "conditional_interval", "definition": {"expression": "a"},
                "estimand": "conditional_model", "status": "established", "endpoints": [1.9, 2.1], "unit": "1",
                "scope": {"extent": "local_numerical"}, "confidence_level": .95, "inference_policy_version": 3,
                "request": {"scope": {"extent": "local_numerical"}}, "assumptions": "fixed structure; known sigma",
                "fit_artifact": "saved/fit.json", "fit_sha256": "a" * 64}
    card = view["candidates"][0]
    card["questions"] = [quantity, {**quantity, "quantity": "unresolved", "status": "undetermined", "endpoints": None}]
    card["equation_output"]["parameters"][0].update(
        native_value=6, normalization_group="denominator", normalization_norm=3,
    )
    before = deepcopy(view)

    def forbidden(*args, **kwargs):
        raise AssertionError("Saved output must not fit, evaluate or infer units")

    monkeypatch.setattr("ml_platform_symbolic.expressions.evaluate", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.fitting.fit_coefficients", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.parameters.infer_quantity_unit", forbidden)
    output = export_output_data(view, output_dir=tmp_path / "output", figures=False, include_html=True)
    replay = export_outputs(output, output_dir=tmp_path / "replay", figures=False, include_html=True)
    assert view == before
    with (replay / "tables/quantities.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert json.loads(rows[0]["endpoints"]) == quantity["endpoints"]
    assert json.loads(rows[0]["scope"]) == quantity["scope"]
    assert rows[0]["fit_sha256"] == quantity["fit_sha256"]
    assert json.loads(rows[0]["details"]) == quantity
    assert [row["inference_policy_version"] for row in rows] == ["3", "3"]
    assert rows[1]["status"] == "undetermined" and not rows[1]["endpoints"] and json.loads(rows[1]["scope"]) == quantity["scope"]
    with (replay / "tables/parameters.csv").open(encoding="utf8", newline="") as stream:
        parameter = next(csv.DictReader(stream))
    assert (parameter["native_value"], parameter["normalization_norm"], parameter["normalization_group"]) == (
        "6", "3", "denominator",
    )
    text = (replay / "equations.txt").read_text(encoding="utf8")
    assert "local_numerical" in text and quantity["fit_sha256"] in text
    assert "inference policy: 3" in text
    assert "固定構造に条件付けた係数・機能量区間" in (replay / "report.html").read_text(encoding="utf8")
    assert read_json(replay / "metadata/report.json")["candidates"][0]["questions"] == card["questions"]
