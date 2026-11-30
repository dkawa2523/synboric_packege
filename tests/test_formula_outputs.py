"""Independent formula readout never invents observations or coefficient values."""
import csv
from copy import deepcopy

import numpy as np
import pytest
from ml_platform_symbolic import analyze_formula
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.equation_output import equation_outputs
from ml_platform_symbolic.report_data import REPORT_SCHEMA
from ml_platform_symbolic.reporting import export_outputs, load_report_view


def declaration():
    return {"id": "spring", "schema": {"variables": [{"id": "x", "column": "length", "unit": "m"}],
            "target": {"column": "force", "unit": "N"}}, "expression": "a*length+b",
            "parameters": {"a": {"role": "free", "unit": "N/m"},
                           "b": {"role": "fixed", "value": 1., "unit": "N"}}}


def test_unvalued_formula_outputs_preserve_symbolic_parts_without_fake_data(tmp_path):
    source = declaration()
    original = deepcopy(source)
    analysis = analyze_formula(source, run_dir=tmp_path / "analysis")
    view = load_report_view(analysis)
    result = analysis / "result.json"
    assert load_report_view(result) == view
    assert source == original
    assert view["schema_version"] == REPORT_SCHEMA and view["artifact_kind"] == "formula_analysis"
    assert view["observations"] == {"available": False, "sets": [], "default_axes": []}
    assert "selection_rows" not in view and "decision" not in view
    card, = view["subjects"]
    assert "selection" not in card and not card["prediction_available"]
    assert card["parameters"][0]["value"] is None
    assert card["equation_output"]["readable"]["approximate_lines"] == []
    parts = card["equation_output"]["readable"]["parts"]
    assert len(parts) == 2 and parts[0]["id"] != parts[1]["id"]
    assert [part["symbol"] for part in parts] == ["A1", "A2"]
    saved_parts = read_json(analysis / "result.json")["parts"]
    assert [part["id"] for part in parts] == [part["id"] for part in saved_parts]
    section = next(section for section in view["sections"] if section.get("request_kind") == "formula")
    structure = next(table for table in section["tables"] if table["id"].endswith("_formula_structure"))
    [structural_answer] = structure["rows"]
    assert any(ref["table_id"] == structure["id"] for item in section["answer_items"] for ref in item["answer_refs"])
    assert section["id"] in view["reading_order"]
    assert structural_answer["variables"] == ["x"] and structural_answer["missing_parameters"] == ["a"]
    assert structural_answer["display_variables"] == [{"name": "length", "unit": "m"}]
    assert structural_answer["variables_display"] == "length [m]" and structural_answer["variable_coordinates"] == "公開入力座標"
    assert "numerical_request_status" not in structural_answer
    assert not any(table["id"].endswith("_numerical_requests") for table in section["tables"])
    parameters = next(table for table in section["tables"] if table["id"].endswith("_formula_parameters"))
    assert {row["name"]: (row["value"], row["unit"]) for row in parameters["rows"]} == {"a": (None, "N/m"), "b": (1., "N")}
    [structure_item] = [item for item in section["answer_items"] if item["request_item"] == "structure"]
    assert {ref["table_id"] for ref in structure_item["answer_refs"]} >= {structure["id"], parameters["id"]}
    assert {row["role"] for row in parameters["rows"]} == {"free", "fixed"}
    assert "arithmetic" not in structure["primary_columns"] and "missing_parameters" in structure["primary_columns"]
    unit_answer = next(table for table in section["tables"] if table["id"].endswith("_formula_units"))["rows"][0]
    assert unit_answer["status"] == "unique" and unit_answer["basis"]
    assert unit_answer["units"] == {} and unit_answer["units_display"] == "宣言単位からの追加推定なし"
    output = export_outputs(analysis, output_dir=tmp_path / "output", figures=False, include_html=False)
    replay = load_report_view(output)
    assert replay == view
    with (output / "tables" / (structure["id"] + ".csv")).open(encoding="utf-8", newline="") as stream:
        [saved_structure] = csv.DictReader(stream)
    assert saved_structure["variables_display"] == "length [m]" and '"a"' in saved_structure["missing_parameters"]
    main = (output / "README.txt").read_text(encoding="utf-8").split("全保存表:")[0]
    assert '"N/m"' in main and '"fixed"' in main and '"free"' in main
    with (output / "tables/parameters.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["value"] == "" and rows[0]["value_status"] == "unspecified"
    with (output / "tables/subjects.csv").open(encoding="utf-8", newline="") as stream:
        candidate, = csv.DictReader(stream)
    assert "partition" not in candidate and "rmse" not in candidate
    assert candidate["id"] == card["id"]
    assert replay["attachments"]
    assert not (output / "tables/methods.csv").exists()
    with pytest.raises(ValueError, match="frozen"):
        load_report_view(analysis, decision_dir="unrelated")
    copied = analysis / "copied-answer.json"
    copied.write_bytes(result.read_bytes())
    with pytest.raises(ValueError, match="Unsupported statistical result file"):
        load_report_view(copied)


def test_component_id_and_quantity_survive_public_affine_output_origin():
    schema = {"variables": [{"id": "x", "column": "x", "unit": "1"}],
              "target": {"column": "y", "unit": "K"},
              "unit_coordinates": {"columns": {"y": {"source_unit": "deg_C", "problem_unit": "K",
                                                       "scale": 1., "offset": 273.15}}}}
    equation = {"schema_version": 3, "ast": {"op": "add", "args": [{"param": "a"}, {"param": "b"}]},
                "parameters": {"a": {"value": 270., "trainable": False, "unit": "K"},
                               "b": {"value": 5., "trainable": False, "unit": "K"}}}
    output = equation_outputs(equation, schema)
    parts = output["readable"]["parts"]
    assert all("273.15" not in part["public_formula"] for part in parts), "No public origin may be assigned per term"
    assert all(part["display_coordinates"] == "public inputs; working part quantity" for part in parts)
    assert "273.15" in output["public_text"]
    np.testing.assert_array_equal([part["equation"]["parameters"][name]["value"]
                                  for part, name in zip(parts, ["a", "b"], strict=True)], [270., 5.])


def test_cse_answers_keep_definitions_public_coordinates_and_alias_roles(tmp_path):
    import sympy as sp

    run = analyze_formula({"id": "shared", "schema": {
        "variables": [{"id": "x0", "column": "x0", "unit": "1"}], "target": {"column": "y", "unit": "1"},
        "unit_coordinates": {"columns": {
            "x0": {"origin": "calibration", "source_unit": "1", "problem_unit": "1", "scale": -2., "offset": 2.},
            "y": {"origin": "calibration", "source_unit": "1", "problem_unit": "1", "scale": 4., "offset": 3.}}}},
        "expression": "(a*x0+t1)**2+sin(a*x0+t1)",
        "parameters": {name: {"role": "free", "unit": "1"} for name in ("a", "t1")},
        "options": {"forms": ["cse"]}}, run_dir=tmp_path / "analysis")
    saved = read_json(run / "result.json")
    [cse] = saved["transformations"]
    assert cse["definitions"][0][0] == "x0"  # Canonical CSE remains untouched, including its original alias.
    [definition] = cse["display_definitions"]
    assert definition["symbol"] == "t2"  # Public x0 and coefficient t1 retain their own meanings.
    assert {item["name"] for item in cse["display_symbol_bindings"] if item["kind"] == "display_alias"} == {"t2"}
    names = {name: sp.Symbol(name, real=True) for name in ("x0", "a", "t1", "t2")}
    scope = {**names, "coef": {name: names[name] for name in ("a", "t1")}}
    value = sp.sympify(cse["display_expression"], locals=scope).subs(names["t2"], sp.sympify(definition["expression"], locals=scope))
    base = names["a"] * (2 - 2 * names["x0"]) + names["t1"]
    assert sp.simplify(value - ((base ** 2 + sp.sin(base) - 3) / 4)) == 0
    original = {path: path.read_bytes() for path in run.rglob('*') if path.is_file()}
    view = load_report_view(run)
    table = next(table for section in view["sections"] for table in section["tables"] if table["id"].endswith("_transformations"))
    [row] = table["rows"]
    assert row["equation"] == cse["display_expression"] and row["definitions"] == cse["display_definitions"]
    assert row["subject_role"] == "保存された派生式" and row["source_subject_id"] == "shared"
    assert "definitions" in table["primary_columns"]
    output = export_outputs(run, output_dir=tmp_path / "output", figures=False, include_html=False)
    replay = load_report_view(output)
    assert replay == view and not view["observations"]["available"]
    with (output / "tables" / (table["id"] + ".csv")).open(encoding='utf-8', newline='') as stream:
        [csv_row] = csv.DictReader(stream)
    assert csv_row["equation"] == row["equation"] and "t2" in csv_row["definitions"]
    assert all(path.read_bytes() == content for path, content in original.items())


@pytest.mark.parametrize('column', ['p0', "coef['p0']", 't1'])
def test_cse_distinguishes_legal_chart_inputs_coefficients_and_aliases(tmp_path, column):
    import sympy as sp

    schema = {"variables": [{"id": "x0", "column": "t", "unit": "1", "domain": [0, 1]}],
        "target": {"column": "y", "unit": "1"}, "input_geometry": {
            "schema_version": 1, "source_variables": [{"id": "original", "column": column, "unit": "1", "domain": [0, 1]}],
            "domain": {"kind": "affine", "columns": [column], "bounds": [[0, 1]]},
            "map": {"kind": "affine_chart", "source_columns": [column], "target_columns": ["t"], "target_space": "working-t",
                "source_units": {column: "1"}, "target_units": {"t": "1"},
                "forward": {"matrix": [[1]], "offset": [0]}, "inverse": {"matrix": [[1]], "offset": [0]}}}}
    run = analyze_formula({"id": "separate-roles", "schema": schema,
        "expression": "(p0*t+1)**2+sin(p0*t+1)", "parameters": {"p0": {"role": "free", "unit": "1"}},
        "options": {"forms": ["cse"]}}, run_dir=tmp_path / "analysis")
    [cse] = read_json(run / "result.json")["transformations"]
    [definition] = cse["display_definitions"]
    observed, parameter = sp.symbols('observed parameter', real=True)
    scope = {column: observed, "coef": {"p0": parameter}, "input": {column: observed}}
    parsed = sp.sympify(definition["expression"], locals=scope)
    assert sp.simplify(parsed - (observed * parameter + 1)) == 0
    assert parsed.subs({observed: 2, parameter: 3}) == 7  # Merging the roles would instead give 5 or 10.
    assert r"\theta_" in definition["latex"]
    assert definition["symbol"] != column and definition["symbol"] != "p0"
    assert {item["kind"] for item in cse["display_symbol_bindings"]} >= {"input", "public_input", "parameter", "display_alias"}
    view = load_report_view(run)
    [answer] = next(table["rows"] for section in view["sections"] for table in section["tables"] if table["id"].endswith("_transformations"))
    assert answer["definitions"] == cse["display_definitions"]


def test_surface_comparison_subtracts_working_values_before_signed_public_conversion():
    from ml_platform_symbolic.data import value_digest
    from ml_platform_symbolic.equation_comparison import _surface_comparisons
    from ml_platform_symbolic.report_data import project_report_view

    schema = {"target": {"column": "y", "unit": "1"},
              "unit_coordinates": {"columns": {"y": {"origin": "calibration", "source_unit": "1", "problem_unit": "1", "scale": -2., "offset": 1e16}}}}
    output_hash = value_digest({key: schema.get(key) for key in ("target", "unit_coordinates", "public_units")})
    surface = {"id": "grid", "surface_identity": "same-grid", "axes": [{"column": "x", "unit": "1"}, {"column": "z", "unit": "1"}],
               "input_reading_units": {"x": "1", "z": "1"}, "input_readings": [[0, 0], [1, 0]],
               "at": {"x": 0, "z": 0}, "source_columns": ["x", "z"], "source_points": [[0, 0], [1, 0]], "grid_shape": [1, 2],
               "working_unit": "1", "working_coordinate_role": None, "unit": "1", "output_schema_sha256": output_hash,
               "prediction": [5e15, None], "valid": [True, False], "working_prediction": [1., None], "working_valid": [True, False]}
    second = deepcopy(surface)
    second["working_prediction"] = [0., 2.]
    second["working_valid"] = [True, True]
    analyses = [{"path": "saved", "sha256": "hash", "result": {"result_kind": "interpretation.readout/v3", "results": [
        {"id": "left", "math": {"surfaces": [surface]}}, {"id": "right", "math": {"surfaces": [second]}}
    ]}}]
    original = deepcopy(analyses)
    difference, = _surface_comparisons(analyses, [("left", "right")], schema)
    assert difference["difference"] == [-.5, None]
    assert difference["valid"] == [True, False]
    assert difference["left_source"]["analysis_sha256"] == "hash"
    assert analyses == original
    # A viewing override cannot delete an already saved two-state difference.
    raw = {"question": "Saved same-grid difference", "unit": "1", "working_unit": "1", "context": schema,
        "candidates": [{"id": name, "kind": "explicit", "method": "manual"} for name in ("left", "right")],
        "display_ids": ["left"], "analysis_comparisons": [difference]}
    left_view = project_report_view(raw)
    raw["display_ids"] = ["right"]
    right_view = project_report_view(raw)
    assert left_view["plots"] == right_view["plots"]
    def rows(view):
        table, = [table for section in view["sections"] for table in section["tables"] if table["id"] == "surface_pair_points"]
        return table["rows"]
    assert rows(left_view) == rows(right_view)
    assert [(row["left"], row["right"], row["difference"], row["valid"]) for row in rows(left_view)] == [
        ("left", "right", -.5, True), ("left", "right", None, False)]
    assert all(row["left_source"]["analysis_sha256"] == "hash" for row in rows(left_view))
    [figure] = left_view["plots"]["figures"]
    assert (figure["detail_kind"], figure["geometry"], figure["color_center"]) == ("surface_difference", "grid", 0)
    assert [(row["x"], row["y"], row["z"], row["plotted"]) for row in figure["rows"]] == [
        (0, 0, -.5, True), (1, 0, None, False)]
    second["surface_identity"] = "other-grid"
    assert _surface_comparisons(analyses, [("left", "right")], schema) == []


def test_saved_transform_is_a_separate_readout_with_original_hole_and_reusable_subject(tmp_path):
    from ml_platform_symbolic.portable_results import export_result, load_result

    schema = {"variables": [{"id": "x", "column": "x", "unit": "1"}], "target": {"column": "y", "unit": "1"}}
    analysis = analyze_formula({"id": "hole", "schema": schema, "expression": "(x*x-1)/(x-1)", "parameters": {},
        "options": {"forms": ["cancel"], "paths": [{"id": "x", "at": {"x": 0}, "direction": {"x": 1},
                    "steps": [0, 1, 2], "path_unit": "1", "derivative_step": .001}]}}, run_dir=tmp_path / "analysis")
    view = load_report_view(analysis)
    first, second = view["subjects"]
    assert first["id"] != second["id"] and second["source"]["equivalence_scope"]
    focused = load_report_view(analysis, show_ids=[second["id"]])
    assert focused["display_ids"] == [second["id"]]
    assert focused["plots"] == view["plots"]  # A display override cannot discard another saved source.
    from problem_fixtures import report_subject_evidence

    assert report_subject_evidence(view, first["id"])["interpretations"][0]["paths"][0]["valid"] == [True, False, True]
    assert report_subject_evidence(view, second["id"])["interpretations"][0]["paths"][0]["valid"] == [True, False, True]
    figures = {figure["detail_kind"]: figure for figure in view["plots"]["figures"]}
    assert set(figures) == {"path", "derivative"}
    assert [(row["x"], row["y"], row["plotted"]) for row in figures["path"]["rows"]] == [(0, 1, True), (1, None, False), (2, 3, True)]
    assert [row["plotted"] for row in figures["derivative"]["rows"]] == [True, False, True]
    assert figures["derivative"]["answer_refs"][1]["table_id"] == "path_rate_points"
    assert first["interpretation_refs"][0]["attachment_id"] == second["interpretation_refs"][0]["attachment_id"]
    assert first["interpretation_refs"][0]["evidence_path"] != second["interpretation_refs"][0]["evidence_path"]
    assert second["subject"] != first["subject"]
    handoff = export_result(analysis, run_dir=tmp_path / "handoff", subjects={"transformed": second["id"]})
    detached = load_result(handoff)
    assert detached["view"]["artifact_kind"] == "formula_analysis"
    assert "selection_rows" not in detached["view"]
    # Every ordinary equation medium retains the transformed formula's hole.
    with (handoff / "tables/equations.csv").open(encoding="utf-8", newline="") as stream:
        equation_rows = [row for row in csv.DictReader(stream) if row["candidate_id"] == second["id"]]
    assert equation_rows and any("!= 0" in value and "1" in value for value in equation_rows[0].values())
    for name in ("equations.txt", "metadata/equations.tex"):
        text = (handoff / name).read_text(encoding="utf-8")
        assert second["id"] in text and "!= 0" in text and "1" in text
    predictor = detached["predictions"]["transformed"]
    _, valid = predictor.evaluate_working(np.array([[0.], [1.], [2.]]))
    assert valid.tolist() == [True, False, True]


def test_finite_interaction_plot_projects_saved_operands_and_guard_holes(tmp_path):
    schema = {"variables": [{"id": name, "column": name, "unit": "1"} for name in ("x", "z")],
              "target": {"column": "y", "unit": "1"}}
    result = analyze_formula({"id": "plane_with_hole", "schema": schema,
        "expression": "(x*x-1)/(x-1)+x*z", "parameters": {}, "options": {"surfaces": [{"id": "grid",
            "axes": [{"column": "x", "values": [0, 1, 2], "unit": "1"}, {"column": "z", "values": [0, 2], "unit": "1"}],
            "at": {"x": 0, "z": 0}, "reference": {"x": 0, "z": 0}}]}}, run_dir=tmp_path / "formula")
    view = load_report_view(result)
    figures = {figure["detail_kind"]: figure for figure in view["plots"]["figures"]}
    assert set(figures) == {"surface", "finite_contrast"}
    response, contrast = (figures[key] for key in ("surface", "finite_contrast"))
    assert response["answer_refs"] == contrast["answer_refs"]
    assert contrast["color_center"] == 0 and contrast["geometry"] == "grid"
    assert [(row["z"], row["plotted"]) for row in contrast["rows"] if row["x"] == 1] == [(None, False)] * 2
    [corner] = [row for row in contrast["rows"] if (row["x"], row["y"]) == (2, 2)]
    assert corner["z"] == 4 and len(corner["operands"]) == 4
    assert corner["condition"]["reference"] == {"x": 0, "z": 0}


@pytest.mark.parametrize("stability", [{}, {"precision": 80, "input_steps": {"x": {"value": .1, "unit": "1"}},
                                          "parameter_states": [{"id": "a2", "values": {"a": 2}}]}])
def test_unvalued_numerical_requests_finish_in_all_outputs_without_invented_curves(tmp_path, stability):
    from ml_platform_symbolic import export_result, load_result

    source = {"id": "unbound-plane", "schema": {"variables": [
        {"id": "x", "column": "x", "unit": "1", "domain": [0, 2]},
        {"id": "z", "column": "z", "unit": "1", "domain": [0, 2]}],
        "target": {"column": "y", "unit": "1"}}, "expression": "a*x+z",
        "parameters": {"a": {"role": "free", "unit": "1", "bounds": [0, 5]}},
        "options": {"quantities": {"slope": {"definition": {"expression": "a"}, "unit": "1"}},
            "paths": [{"id": "x-path", "at": {"x": 0, "z": 0}, "direction": {"x": 1, "z": 0},
                       "steps": [0, 1], "path_unit": "1"}],
            "surfaces": [{"id": "plane", "axes": [{"column": "x", "values": [0, 1], "unit": "1"},
                {"column": "z", "values": [0, 1], "unit": "1"}], "at": {"x": 0, "z": 0}}],
            "stability": stability}}
    analysis = analyze_formula(source, run_dir=tmp_path / "analysis")
    view = load_report_view(analysis)
    table = next(table for section in view["sections"] for table in section["tables"] if table["id"].endswith("_numerical_requests"))
    expected = {"paths/0", "surfaces/0", "stability/precision"}
    if stability:
        expected |= {"stability/input_steps/x", "stability/parameter_states/0"}
    assert {row["request_item"] for row in table["rows"]} == expected
    assert all(row["status"] == "unavailable" and row["missing_parameters"] == ["a"] and row["answer_available"] for row in table["rows"])
    assert not view["plots"]["figures"]
    items = [item for section in view["sections"] for item in section["answer_items"]]
    assert {request for item in items for request in item.get("request_items", [item["request_item"]])
            if any(ref["table_id"] == table["id"] for ref in item["answer_refs"])} >= {"paths/0", "surfaces/0"}
    package = export_result(analysis, subjects={"declaration": "unbound-plane"}, run_dir=tmp_path / "received")
    analysis.rename(tmp_path / "original-hidden")
    received = load_result(package, load_predictors=False)
    assert "declaration" in received["formulas"] and not received["predictions"]
    assert received["view"]["sections"] == view["sections"]
    assert (package / "report.html").is_file()
    with (package / "tables" / (table["id"] + ".csv")).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["request_item"] for row in rows} == {row["request_item"] for row in table["rows"]}
    text = (package / "metadata" / (table["id"] + ".txt")).read_text(encoding="utf-8")
    assert "stability/precision" in text and "unavailable" in text
