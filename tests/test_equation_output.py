"""Presentation never invents equations, parameter meaning or evaluation data."""
import csv
import json
from copy import deepcopy

import numpy as np
import pytest
from ml_platform_symbolic.report_storage import read_report_document
from ml_platform_symbolic import compare_equations, create_study, export_outputs, export_result, load_result
from ml_platform_symbolic.data import digest, read_json
from ml_platform_symbolic.equation_output import equation_outputs, equation_rows, format_equation
from ml_platform_symbolic.expressions import evaluate, parse_expression
from ml_platform_symbolic.report_data import build_report_view, project_report_view, resolve_report_view
from ml_platform_symbolic.reporting import csv_cell, export_output_data, normalize_report_data


def context():
    return {"variables": [{"id": "x0", "column": "a", "unit": "1"}],
            "target": {"column": "y", "unit": "1"}}


def test_coefficients_keep_identity_precision_bounds_units_and_namespaces():
    schema = context()
    parameters = {
        "a": {"value": 1.2345678901234567, "trainable": True, "unit": None, "bounds": [0, 2]},
        "same": {"value": 1.2345678901234567, "trainable": False, "unit": None, "tied_to": "a"},
        "physical": {"value": 3.141592653589793, "trainable": False, "unit": "1", "origin": "known constant"},
    }
    equation = parse_expression("a*x0 + same + physical + x0**2", schema["variables"], parameters=parameters)
    before = deepcopy(equation)
    output = equation_outputs(equation, schema)
    assert output["equation"] == equation == before
    assert "coef['a']" in output["public_text"] and r"\theta_{\text{a}}" in output["public_latex"]
    assert {p["name"]: p["role"] for p in output["parameters"]} == {"a": "free", "same": "tied", "physical": "fixed"}
    assert output["parameters"][0]["unit"] is None
    assert output["parameters"][0]["value"] == parameters["a"]["value"]
    assert output["parameters"][0]["bounds"] == [0, 2]
    assert output["parameters"][1]["tied_to"] == "a"
    assert "2" not in {p["name"] for p in output["parameters"]}


def test_operator_semantics_and_domain_holes_are_not_simplified():
    schema = context()
    equations = [parse_expression(text, schema["variables"], trainable=False)
                 for text in ("x0/x0", "log(x0)**0", "x0**(1/3)")]
    root = {"schema_version": 3, "arithmetic": "numpy_ieee", "parameters": {},
            "ast": {"op": "rootn", "args": [{"var": "x0"}, {"const": 3}]}}
    assert evaluate(root, np.array([[-8.0]]), schema["variables"])[0] == -2
    assert np.isnan(evaluate(equations[-1], np.array([[-8.0]]), schema["variables"])[0])
    for equation in [*equations, root]:
        output = equation_outputs(equation, schema)
        assert output["equation"] == equation
        assert "intermediate" in " ".join(output["semantic_notes"])
    assert r"\frac" in equation_outputs(equations[0], schema)["latex"]
    assert "log" in equation_outputs(equations[1], schema)["latex"]
    assert r"\operatorname{pow}" in equation_outputs(equations[2], schema)["latex"]
    output = equation_outputs(root, schema)
    assert "rootn" in output["latex"] and output["arithmetic"] == "numpy_ieee"
    root["ast"]["op"] = "unknown_protected_div"
    with pytest.raises(ValueError, match="Unknown operator"):
        equation_outputs(root, schema)
    negative_base = {"schema_version": 3, "parameters": {},
                     "ast": {"op": "pow_int", "args": [{"const": -8}, {"const": 2}]}}
    assert "(-8)" in format_equation(negative_base, [])
    domain_example = {"schema_version": 3, "parameters": {},
                      "ast": {"op": "pow_int", "args": [{"var": "x0"}, {"const": 2}]}}
    assert not equation_outputs(domain_example, schema)["domain_conditions"]
    domain_example["ast"]["args"][1]["const"] = -2
    assert equation_outputs(domain_example, schema)["domain_conditions"] == [
        "(a_work) != 0.0"
    ]


def test_frozen_public_maps_apply_once_and_keep_residual_scale():
    schema = context()
    schema["variables"][0].update(unit="s", column="elapsed")
    schema["target"].update(unit="K", column="temperature")
    schema["unit_coordinates"] = {"columns": {
        "elapsed": {"scale": 86400.0, "offset": 0.0, "source_unit": "day", "problem_unit": "s"},
        "temperature": {"scale": 1.0, "offset": 273.15, "source_unit": "degC", "problem_unit": "K"},
    }}
    equation = parse_expression("2*x0+300", schema["variables"], trainable=False)
    output = equation_outputs(equation, schema)
    assert output["public_text"].count("273.15") == 1
    assert output["public_latex"].count("273.15") == 1
    assert "86400" in output["public_text"] and output["equation"] == equation
    variables = [*schema["variables"], {"id": "target", "column": "temperature"}]
    residual = parse_expression("target - 2*x0", variables, trainable=False)
    displayed = equation_outputs(residual, schema, residual=True)
    assert displayed["public_text"].endswith(" = 0")
    assert displayed["public_text"].count("273.15") == 1
    assert displayed["equation"] == residual


def test_fixed_train_normalization_recognized_from_ast_without_rewriting():
    schema = context()
    schema["variables"][0].update(unit="K", column="temperature", coordinate_role="value")
    parameters = {
        "center": {"value": 285.0, "unit": "K", "trainable": False, "origin": "train_normalization"},
        "scale": {"value": 10.0, "unit": "K", "trainable": False, "origin": "train_normalization"},
    }
    expression = "(x0-center)/scale + ((x0-center)/scale)**2"
    equation = parse_expression(expression, schema["variables"], trainable=False, parameters=parameters)
    output = equation_outputs(equation, schema)
    normalization, = output["fixed_normalizations"]
    assert normalization["center_role"] == "value"
    assert normalization["working_input"] == "temperature_work"
    assert (normalization["center"], normalization["scale"]) == (285.0, 10.0)
    assert output["equation"] == equation
    assert output["working_n_nodes"] == output["n_nodes"]
    assert evaluate(equation, np.array([[295.0]]), schema["variables"])[0] == 2.0


def test_compact_definitions_polynomials_and_tex_labels_are_preserved():
    schema = context()
    schema["variables"][0]["column"] = r"input_1%\write18{bad}"
    equation = {"schema_version": 3, "parameters": {},
                "definitions": {"part": {"op": "log", "args": [{"var": "x0"}]}},
                "ast": {"poly": [{"coefficient": {"const": 2.0}, "powers": [[0, 2]]}],
                        "args": [{"ref": "part"}]}}
    output = equation_outputs(equation, schema)
    assert output["equation"] == equation and "definitions" in output["equation"]
    assert output["latex"].count("log") == 2
    assert r"\write18" not in output["latex"] and r"\%" in output["latex"]
    with pytest.raises(ValueError, match="format"):
        format_equation(equation, schema["variables"], format="html")


def test_ensemble_and_implicit_components_retain_current_ast_evidence():
    schema = context()
    first = parse_expression("x0", schema["variables"], trainable=False)
    second = parse_expression("x0+1", schema["variables"], trainable=False)
    residual = parse_expression("100*(target-x0)", [*schema["variables"], {"id": "target", **schema["target"]}], trainable=False)
    view = {"subjects": [
        {"id": "ensemble", "kind": "ensemble", "execution_view": {"name": "weighted_mean", "settings": {}},
         "uncertainty_scope": "Native posterior, not mechanism probabilities", "members": [
            {"index": 0, "weight": 1, "equation_output": equation_outputs(first, schema)},
            {"index": 1, "weight": 0, "equation_output": equation_outputs(second, schema)}]},
        {"id": "relation", "kind": "implicit", "residual": {"equation_output": equation_outputs(residual, schema, residual=True)},
         "formula": None, "parameters": [{"name": "residual_scale", "value": 100}]},
    ]}
    rows = equation_rows(view)
    assert len(rows) == 4 and rows[1]["weight"] == 0
    assert rows[2]["component"] == "implicit_residual" and rows[2]["equation"] == residual
    assert rows[3]["component"] == "implicit_predictor" and rows[3]["parameters"] == []
    assert all(row["equation"] is not None for row in rows[:3])
    assert rows[1]["execution_view"] == {"name": "weighted_mean", "settings": {}}
    assert "not mechanism" in rows[0]["uncertainty_scope"]


@pytest.mark.parametrize("text", ["=FORMULA()", "+SUM(1)", "-name", "@something", " =formula", "\ttab"])
def test_csv_text_is_inert_without_changing_numeric_values(text):
    assert csv_cell(text) == "'" + text
    assert csv_cell(-1.2345678901234567) == -1.2345678901234567
    assert csv_cell(None) is None


def test_outputs_save_reload_without_model_evaluation_or_final(synthetic_problem, tmp_path, monkeypatch):
    study = create_study({"problem": synthetic_problem, "sources": [
        {"manual": {"id": "quadratic", "expression": "2*x*x+1"}},
        {"manual": {"id": "linear", "expression": "2*x+1"}},
    ]}, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=["quadratic@manual", "linear@manual"])
    before = {str(p): digest(p) for p in tmp_path.rglob("*") if p.is_file()}

    def forbidden(*args, **kwargs):
        raise AssertionError("Output must not execute or evaluate a model")

    monkeypatch.setattr("ml_platform_symbolic.expressions.evaluate", forbidden)
    view = build_report_view(comparison)
    package = export_result(comparison, run_dir=tmp_path / "handoff")
    result = load_result(package, load_predictors=False)
    monkeypatch.setattr("ml_platform_symbolic.report_data.open_study_evidence", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.hypotheses.load_prediction", forbidden)
    assert result["view"]["subjects"][0]["equation_output"]["equation"] == view["subjects"][0]["equation_output"]["equation"]
    output = export_outputs(package, output_dir=tmp_path / "files")
    assert {p.name for p in output.iterdir()} == {"README.txt", "equations.txt", "report.html", "figures", "tables", "metadata"}
    assert list((output / "figures" / "comparison").glob("*.png"))
    assert {p.suffix for p in (output / "figures").rglob("*") if p.is_file()} == {".png", ".svg"}
    index = read_json(output / "metadata/output_index.json")
    assert all(digest(output / name) == sha for name, sha in index["files"].items())
    equations = read_json(output / "metadata/equations.json")
    assert len(equations) == 2 and all(row["equation"] and row["latex"] for row in equations)
    with (output / "tables/subjects.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        assert len(rows) == 2
        assert "coverage" not in reader.fieldnames
        assert "id" in reader.fieldnames and "label" in reader.fieldnames
    assert all(digest(path) == sha for path, sha in before.items())
    with pytest.raises(ValueError, match="already exists"):
        export_outputs(package, output_dir=output)
    focused = export_outputs(package, output_dir=tmp_path / "focused", show_ids=["quadratic@manual"],
                             figures=False, include_html=False)
    focused_view = resolve_report_view(read_report_document(focused))
    assert focused_view["display_ids"] == ["quadratic@manual"]
    assert {key: value for key, value in focused_view.items() if key not in {"display_ids", "display_rule"}} == {
        key: value for key, value in normalize_report_data(result["view"]).items() if key not in {"display_ids", "display_rule"}}
    with pytest.raises(ValueError, match="detached result"):
        export_outputs(package, output_dir=tmp_path / "mix", decision_dir=tmp_path / "another-decision")
    snapshot = deepcopy(result["view"])
    export_output_data(snapshot, output_dir=tmp_path / "no-figures", figures=False)
    assert snapshot == result["view"]
    snapshot["subjects"][0]["source"] = {**snapshot["subjects"][0]["source"], "status": "partial", "wall_seconds": 12.5}
    timed = export_output_data(snapshot, output_dir=tmp_path / "timed", figures=False)
    with (timed / "tables/subjects.csv").open(encoding="utf-8", newline="") as stream:
        timing_rows = list(csv.DictReader(stream))
    assert timing_rows[0]["run_status"] == "partial"
    assert timing_rows[0]["run_wall_seconds"] == "12.5"
    assert timing_rows[1]["run_wall_seconds"] == ""
    assert "partition" not in timing_rows[0]
    assert resolve_report_view(read_report_document(tmp_path / "no-figures")) == normalize_report_data(result["view"])


def test_saved_output_can_be_rerendered_without_sources_and_detects_tampering(tmp_path):
    view = project_report_view({"question": "A saved equation", "candidates": [], "display_ids": [], "unit": "mm"})
    original = export_output_data(view, output_dir=tmp_path / "old", figures=False)
    assert {p.name for p in original.iterdir()} == {"README.txt", "equations.txt", "report.html", "tables", "metadata"}
    replay = export_outputs(original, output_dir=tmp_path / "new", figures=False, include_html=True)
    assert (replay / "report.html").is_file()
    assert resolve_report_view(read_report_document(replay)) == view
    without_html = export_output_data(view, output_dir=tmp_path / "without-html", figures=False, include_html=False)
    assert not (without_html / "report.html").exists()
    guide = (without_html / "README.txt").read_text(encoding="utf-8")
    assert "HTML: この出力では省略" in guide and "report.html:" not in guide
    with pytest.raises(ValueError, match="frozen evidence"):
        export_outputs(original, output_dir=tmp_path / "mixed", figures=False, decision_dir="new-decision")
    (original / "metadata/report.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact changed"):
        export_outputs(original, output_dir=tmp_path / "corrupt", figures=False)
    assert not (tmp_path / "corrupt").exists()


def test_report_uses_saved_observation_context_without_final_or_train_outcomes(
    synthetic_problem, tmp_path, monkeypatch,
):
    study = create_study({"problem": synthetic_problem, "sources": [
        {"manual": {"id": "quadratic", "expression": "2*x*x+1"}},
        {"manual": {"id": "linear", "expression": "2*x+1"}},
    ]}, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=["quadratic@manual", "linear@manual"])
    from ml_platform_symbolic.equation_evaluation.api import open_study_evidence

    with open_study_evidence(study) as (_, _, _, arrays):
        archive_class = type(arrays)
        assert "train_y" in arrays
    read_keys = []
    original = archive_class.__getitem__

    def track(archive, key):
        value = original(archive, key)
        read_keys.append(key)
        return value

    monkeypatch.setattr(archive_class, "__getitem__", track)
    view = build_report_view(comparison, show_ids=["quadratic@manual"])
    assert {"selection_y", "selection_ids", "c0_selection_prediction", "c1_selection_prediction"} <= set(read_keys)
    assert not any(key.startswith("final_") or key == "train_y" or
                   key.startswith(("c0_train_", "c1_train_")) for key in read_keys)
    assert view["observation_context"]["available_rows"]["selection"]["groups"]
    first, other = view["subjects"]
    assert view["display_ids"] == [first["id"]]
    evidence = {a["id"]: a["result"] for a in view["attachments"]}
    first_evidence, other_evidence = evidence[first["evidence_id"]], evidence[other["evidence_id"]]
    assert len(other_evidence["prediction_scatter"]["predicted"]) == view["selection_rows"]
    assert first_evidence["prediction_scatter"]["observed"] is not other_evidence["prediction_scatter"]["observed"]
    assert other_evidence["prediction_scatter"]["valid"] is not other_evidence["residual_scatter"]["valid"]
    output = export_outputs(comparison, output_dir=tmp_path / "files", figures=False, show_ids=[first["id"]])
    replay = export_outputs(output, output_dir=tmp_path / "replay", figures=False, include_html=True)
    saved = read_report_document(replay)
    assert saved["display_ids"] == [first["id"]]
    before_evidence = next(a["result"] for a in view["attachments"] if a["id"] == other["evidence_id"])
    after_evidence = next(a["result"] for a in saved["attachments"] if a["id"] == saved["subjects"][1]["evidence_id"])
    assert after_evidence["prediction_scatter"] == normalize_report_data(before_evidence["prediction_scatter"])




def test_failed_render_does_not_leave_a_partial_result_directory(synthetic_problem, tmp_path, monkeypatch):
    import errno
    from ml_platform_symbolic.reporting import load_report_view
    study = create_study({"problem": synthetic_problem, "sources": [{"manual": {"id": "f", "expression": "x"}}]},
                         run_dir=tmp_path / "study")
    comparison = compare_equations(study, by_method=True, run_dir=tmp_path / "comparison")
    view = load_report_view(comparison)

    def failed(*args, **kwargs):
        with pytest.raises(BlockingIOError, match="Another process owns"):
            export_output_data(view, output_dir=tmp_path / "failed", figures=False)
        raise OSError(errno.ENOSPC, "No space in staged HTML")

    monkeypatch.setattr("ml_platform_symbolic.reporting.render_report_data", failed)
    with pytest.raises(OSError, match="No space"):
        export_output_data(view, output_dir=tmp_path / "failed", figures=False, include_html=True)
    from ml_platform_symbolic.reporting import verify_report
    assert not (tmp_path / "failed").exists()
    stage = tmp_path / ".failed.publication" / "result"
    with pytest.raises(ValueError, match="private workspace"):
        verify_report(stage)
    block = next((stage / "metadata" / "evidence").glob("*.bin"))
    block.write_bytes(b"interrupted block")
    with pytest.raises(ValueError, match="different inputs"):
        export_output_data(view, output_dir=tmp_path / "failed", figures=False, include_html=False)
    monkeypatch.undo()
    finished = export_output_data(view, output_dir=tmp_path / "failed", figures=False, include_html=True)
    assert verify_report(finished)["files_checked"] > 0
    assert not stage.parent.exists()


def test_retry_commits_verified_result_after_rename_failure_or_interrupted_acknowledgment(tmp_path, monkeypatch):
    from importlib import import_module
    from ml_platform_symbolic.reporting import verify_report

    publisher = import_module("ml_platform_symbolic.publication")
    view = project_report_view({"question": "Saved", "candidates": [], "display_ids": [], "unit": "1"})
    actual = publisher.publish_new
    for after in (False, True):
        destination = tmp_path / str(after)
        def interrupt(source, target, **kwargs):
            if target == destination:
                if after:
                    actual(source, target, **kwargs)
                raise PermissionError("interrupted commit")
            actual(source, target, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(publisher, "publish_new", interrupt)
            with pytest.raises(PermissionError):
                export_output_data(view, output_dir=destination, figures=False)
        assert destination.exists() is after
        with monkeypatch.context() as patch:
            patch.setattr("ml_platform_symbolic.reporting._write_output_data", lambda *args, **kw: pytest.fail("regenerated"))
            export_output_data(view, output_dir=destination, figures=False)
        assert verify_report(destination)["files_checked"] > 0


def test_result_is_published_beside_existing_calculation_records(tmp_path):
    from ml_platform_symbolic.reporting import load_report_view
    view = project_report_view({"question": "Saved", "candidates": [], "display_ids": [], "unit": "1"})
    root = tmp_path / "experiment"
    records = root / "calculation"
    records.mkdir(parents=True)
    evidence = records / "state.json"
    evidence.write_text('{"untouched": true}', encoding="utf-8")
    before = digest(evidence)
    with pytest.raises(ValueError, match="already exists"):
        export_output_data(view, output_dir=root, figures=False)
    assert list(root.iterdir()) == [records]
    output = export_output_data(view, output_dir=root / "outputs", figures=False)
    assert digest(evidence) == before
    assert load_report_view(output) == view
    with pytest.raises(ValueError, match="already exists"):
        export_output_data(view, output_dir=output, figures=False)


def test_graph_csv_is_in_tables_and_svg_references_its_exact_bytes(tmp_path):
    import hashlib
    import xml.etree.ElementTree as ET
    view = project_report_view({"question": "Saved", "candidates": [], "display_ids": [], "unit": "1"})
    output = export_output_data(view, output_dir=tmp_path / "result")
    for svg in (output / "figures").glob("*.svg"):
        raw = svg.read_text(encoding="utf-8")
        ET.fromstring(raw)
        table = output / "tables" / (svg.stem + ".csv")
        assert table.is_file()
        assert "../tables/" + table.name in raw
        assert hashlib.sha256(table.read_bytes()).hexdigest() in raw




def test_saved_slot_structure_is_rendered_without_coordinate_invention(synthetic_problem, tmp_path, monkeypatch):
    from ml_platform_symbolic.equation_output import template_lines, template_rows

    study = create_study({"problem": synthetic_problem, "sources": [{"manual": {"id": "f", "expression": "2*x+1"}}]},
                         run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison")
    template = dict(status="computed", coordinates="canonical working; saved coordinates only",
                    declared_formula="known + h(x) + h(x)",
                    knowledge={"kind": "hypothesis", "statement": "User supplied relation"},
                    components=[dict(name="known", formula="k", unit="1", description="Declared fixed contribution")],
                    slots=[dict(name="h", arguments=[dict(name="u",unit="m")], unit="1", formula="c*u",
                                parameters=[dict(name="c",value=2.,unit="1/m",role="free")])],
                    dependent_parameters=[dict(name="b",value=4.,formula="2*c",unit="1/m")],
                    sharing="Repeated h calls share the function and coefficients.",
                    interpretation_limit="Declared structure is not a discovered physical law.")
    from ml_platform_symbolic import report_data
    original_cards = report_data._candidate_cards
    def with_structure(*args, **kwargs):
        cards = original_cards(*args, **kwargs)
        cards[0]["template"] = deepcopy(template)
        return cards
    monkeypatch.setattr(report_data, "_candidate_cards", with_structure)
    view = build_report_view(comparison)
    before = deepcopy(view)
    def forbidden(*args, **kwargs):
        raise AssertionError("Saved named metadata is presentation only")
    monkeypatch.setattr("ml_platform_symbolic.expressions.evaluate", forbidden)
    output = export_output_data(view, output_dir=tmp_path / "output")
    assert view == before
    assert len([row for row in template_rows(template) if row["section"] == "fitted_slot"]) == 1
    text = (output / "equations.txt").read_text(encoding="utf-8")
    assert "h(x) + h(x)" in text and "role=free" in text and "canonical working" in text
    assert "Repeated h calls share" in text and "dependent parameter: b = 2*c" in text
    assert "fitted slot: h(u [m]) = c*u" in text
    with (output / "tables" / "subject_structure.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(template_rows(template))
    assert {row["subject_id"] for row in rows} == {"f@manual"}
    assert {row["coordinates"] for row in rows} == {template["coordinates"]}
    slot, = [row for row in rows if row["section"] == "fitted_slot"]
    assert (slot["name"], slot["formula"], slot["unit"]) == ("h", "c*u", "1")
    assert json.loads(slot["arguments"]) == template["slots"][0]["arguments"]
    assert json.loads(slot["parameters"]) == template["slots"][0]["parameters"]
    detail = (output / "metadata" / "subject_structure.txt").read_text(encoding="utf-8")
    assert 'section: "fitted_slot"' in detail and 'formula: "c*u"' in detail
    html = (output / "report.html").read_text(encoding="utf-8")
    assert 'href="#condition-table-subject_structure"' in html and 'canonical working; saved coordinates only' in html
    assert template_lines(None) == [] and template_rows(None) == []


def test_unavailable_template_keeps_reason_without_inventing_parts():
    from ml_platform_symbolic.equation_output import template_lines, template_rows
    metadata = {"status": "unavailable", "reason": "Missing saved slot binding"}
    rows = template_rows(metadata)
    assert rows == [{"coordinates": None, "status": "unavailable", "section": "status", "reason": metadata["reason"]}]
    lines = template_lines(metadata)
    assert lines == ["Template readout: unavailable", "Reason: Missing saved slot binding"]


def test_public_guards_use_the_same_frozen_coordinate_ast_as_the_public_equation():
    schema = context()
    schema["unit_coordinates"] = {"columns": {"a": {"origin": "calibration", "source_unit": "1", "problem_unit": "1", "scale": -2., "offset": 3.}}}
    equation = parse_expression("1 + x0", schema["variables"], trainable=False)
    equation["guards"] = [{"expression": {"op": "sub", "args": [{"var": "x0"}, {"const": 1}]},
                            "relation": "nonzero", "lower": 0}]
    before = deepcopy(equation)
    output = equation_outputs(equation, schema)
    working = [row for row in output["domain_condition_rows"] if row["coordinates"] == "working"]
    public = [row for row in output["domain_condition_rows"] if row["coordinates"] == "public"]
    assert len(working) == len(public) == 1
    assert "a_work" in working[0]["text"] and "a_work" not in public[0]["text"]
    assert "-2" in public[0]["text"] and "3" in public[0]["text"] and "a" in public[0]["text"]
    assert public[0]["relation"] == "nonzero" and public[0]["lower"] == 0
    assert output["public_domain_conditions"] == [public[0]["text"]]
    assert output["domain_conditions"] == [working[0]["text"]]
    assert equation == before
