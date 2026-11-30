"""Current projected quantity evidence survives every plain output without estimation."""
import csv
import json
from copy import deepcopy

from ml_platform_symbolic.report_storage import read_report_document
from ml_platform_symbolic import compare_equations, create_study, export_outputs
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.question_results import QUESTION_SCHEMA_VERSION, compile_quantity, conditional_request
from ml_platform_symbolic.report_data import project_report_view
from ml_platform_symbolic.reporting import export_output_data
from problem_fixtures import report_projection_input, report_subject_evidence


def test_saved_point_response_keeps_its_scope_and_family_reason_in_plain_outputs(tmp_path, monkeypatch):
    from ml_platform_symbolic import analyze_formula, read_formula_analysis

    analysis = analyze_formula({
        "id": "zero_amplitude",
        "schema": {"variables": [{"id": "x0", "column": "x", "unit": "1", "domain": [-1, 1]}],
                   "target": {"column": "y", "unit": "1"}},
        "expression": "a*abs(x)",
        "parameters": {"a": {"value": 0., "trainable": True, "unit": "1", "bounds": [-1, 1]}},
        "options": {"quantities": {"slope": {"unit": "1", "definition": {
            "derivative_at": {"column": "x", "point": {"x": 0.}, "side": "both"}}}}},
    }, run_dir=tmp_path / "analysis")
    declaration, saved = read_formula_analysis(analysis)
    [quantity] = saved["quantities"]
    assert declaration["equation"]["parameters"]["a"]["trainable"] is True
    assert quantity["status"] == "computed" and quantity["value"] == 0.
    assert quantity["coefficient_family"]["status"] != "proved"

    def forbidden(*args, **kwargs):
        raise AssertionError("Output must use the saved point answer, without recalculating Q")

    monkeypatch.setattr("ml_platform_symbolic.question_results.compile_quantity", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.question_results.quantity_function", forbidden)
    output = export_outputs(analysis, output_dir=tmp_path / "output", figures=False, include_html=True)
    [table] = list((output / "tables").glob("*_formula_quantities.csv"))
    with table.open(encoding="utf8", newline="") as stream:
        [row] = list(csv.DictReader(stream))
    assert row["value_display"] == "0.0" and row["status"] == "computed"
    assert row["calculation_display"] == "0（保存係数点）"
    assert row["family_reason"]
    assert json.loads(row["point_response"]) == quantity["point_response"]
    assert json.loads(row["definition"]) == quantity["definition"]
    text = (output / "metadata" / (table.stem + ".txt")).read_text(encoding="utf8")
    assert "0（保存係数点）" in text and row["family_reason"] in text


def test_quantity_and_native_provenance_survive_plain_output_without_calculation(synthetic_problem, tmp_path, monkeypatch):
    study = create_study({"problem": synthetic_problem, "sources": [{"manual": {
        "id": "law", "expression": "a*x*x+1", "parameters": {"a": {"value": 2, "unit": "1", "trainable": True}},
    }}]}, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison")
    raw = report_projection_input(comparison)
    card = raw["candidates"][0]
    compiled = compile_quantity(card["record"], raw["context"], {"id": "q", "unit": "1", "definition": {"expression": "a"}})
    request = conditional_request("q", confidence_level=.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "1"},
        scope={"extent": "local_numerical"})
    quantity = {"quantity": "q", "question_id": "q95", "kind": "conditional_interval", "definition": compiled["definition"],
        "quantity_binding": compiled["quantity_binding"], "coordinate_role": compiled["coordinate_role"],
        "estimand": "conditional_model", "status": "established", "endpoints": [1.9, 2.1], "unit": "1",
        "scope": request["scope"], "confidence_level": .95, "inference_policy_version": QUESTION_SCHEMA_VERSION,
        "request": {**request, "definition": compiled["definition"]}, "assumptions": "Serialization fixture; no native CI execution claimed",
        "fit_artifact": "saved/fit.json", "fit_sha256": "a"*64}
    questions = [quantity, {**quantity, "quantity": "unresolved", "question_id": "unresolved95", "request": {**quantity["request"], "quantity": "unresolved"}, "status": "undetermined", "endpoints": None}]
    card["questions"] = questions
    card["equation_output"]["parameters"][0].update(native_value=6, normalization_group="denominator", normalization_norm=3)
    raw["artifact_readouts"] = [{"title": "Saved inference serialization fixture", "result": {
        "outcome": "partial", "results": [{"id": card["id"], "outcome": "partial", "questions": questions}]}}]
    view = project_report_view(raw)
    table = next(t for section in view["sections"] for t in section["tables"] if t["id"].endswith("_intervals"))
    before = deepcopy(view)

    def forbidden(*args, **kwargs):
        raise AssertionError("Saved output must not fit, evaluate or infer units")

    monkeypatch.setattr("ml_platform_symbolic.expressions.evaluate", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.fitting.fit_coefficients", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.parameters.infer_quantity_unit", forbidden)
    output = export_output_data(view, output_dir=tmp_path / "output", figures=False, include_html=True)
    replay = export_outputs(output, output_dir=tmp_path / "replay", figures=False, include_html=True)
    assert view == before
    with (replay / "tables" / (table["id"]+".csv")).open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for field in ("endpoints", "scope", "request", "quantity_binding"):
        assert json.loads(rows[0][field]) == quantity[field]
    assert rows[0]["fit_sha256"] == quantity["fit_sha256"]
    assert [row["inference_policy_version"] for row in rows] == [str(QUESTION_SCHEMA_VERSION)]*2
    assert rows[1]["status"] == "undetermined" and not rows[1]["endpoints"]
    with (replay / "tables/parameters.csv").open(encoding="utf8", newline="") as stream:
        parameter = next(csv.DictReader(stream))
    assert (parameter["native_value"], parameter["normalization_norm"], parameter["normalization_group"]) == ("6", "3", "denominator")
    text = (replay / "metadata" / (table["id"]+".txt")).read_text(encoding="utf8")
    assert "local_numerical" in text and quantity["fit_sha256"] in text
    saved = read_report_document(replay)
    assert report_subject_evidence(saved, card["id"])["questions"] == questions
    assert (replay / "report.html").is_file()
