"""A saved answer has one quantity/condition projection in every output."""
import csv
import json
from copy import deepcopy

import pytest
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.equation_evaluation.backends.interpretation import answer_requests, saved_answers
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.question_results import evaluation_answers
from ml_platform_symbolic.report_data import REPORT_SCHEMA, _declaration_card, _eiv_measurement_tables, _metrics, project_report_view
from ml_platform_symbolic.report_storage import read_report_document
from ml_platform_symbolic.reporting import export_output_data, load_report_view


def independent(result, *, kind="equation_evaluation", candidates=()):
    return {"artifact_kind": kind, "scoring": {"primary": "rmse", "report": ["rmse", "mae", "r2"]}, "question": "Compare the declared finite candidates",
            "unit": "m", "working_unit": "m", "context": {"variables": [], "target": {"column": "y", "unit": "m"}},
            "candidates": list(candidates), "display_ids": [card["id"] for card in candidates],
            "artifact_readouts": [{"title": "Saved answer", "result": result}]}


def tables(view):
    return {table["id"]: table for section in view["sections"] for table in section["tables"]}


def analysis_table(view, name):
    """Find a semantic table without depending on attachment position."""
    return next(table for table in tables(view).values() if table["id"].endswith("_" + name))


def test_saved_method_front_is_local_and_keeps_fixed_representative_and_all_candidate_ids():
    from ml_platform_symbolic.equation_comparison import _method_groups
    from ml_platform_symbolic.report_data import pack_report_view, resolve_report_view
    from ml_platform_symbolic.selection import selection_groups

    cases = [
        ("A", "pysr", 4, "schema1", True, 9, .1),
        ("B", "pysr", 4, "schema1", True, 3, .1),
        ("C", "pysr", 4, "schema1", True, 3, .1),
        ("ineligible", "pysr", 4, "schema1", False, 2, .01),
        ("missing", "pysr", 4, "schema1", False, None, None),
        ("native_sibling", "pysr", 4, None, False, None, None),
        ("other_schema", "pysr", 4, "schema2", True, 1, .2),
        ("other_seed", "pysr", 5, "schema1", True, 1, .5),
        ("other_method", "parfam", 4, "schema1", True, 1, .2),
        ("native_only", "pysr", 6, "schema1", False, None, None),
    ]
    records = [{"id": key, "origin": {"engine": method, "seed": seed,
        **({"attempt_id": "same-verified-discovery"}
           if key in {"A", "B", "C", "ineligible", "missing", "native_sibling"} else {}),
        **({"summary": {"status": "oom", "reason": "Native process ran out of memory"}} if key == "native_only" else {})}}
        for key, method, seed, *_ in cases]
    candidates = [{"id": key, "index": index, "applicable_schema": {"identity": schema} if schema else None,
        "eligible": eligible, "n_nodes": nodes, "rmse": rmse}
        for index, (key, _, _, schema, eligible, nodes, rmse) in enumerate(cases)]
    indexed = selection_groups(records, candidates)
    groups = _method_groups({"scoring": {"primary": "rmse", "report": ["rmse"]}}, records, candidates,
                            {next(iter(indexed)): (records[0], candidates[0])}, indexed)
    result = independent({}, kind="observation_comparison", candidates=[{"id": key,
        "kind": "native_result" if key in {"native_only", "native_sibling"} else "explicit", "method": method,
        "eligible": eligible, "selection": {"rmse": rmse}, "complexity": {"nodes": nodes},
        "reason": "Nothing exported" if nodes is None else None}
        for key, method, _, _, eligible, nodes, rmse in cases])
    result.update(method_groups=groups, display_ids=["A"], selection_rows=4)
    view = project_report_view(result)
    restored = resolve_report_view(pack_report_view(view))
    first, other_schema, other_seed, other_method, failed = restored["plots"]["method_groups"]
    assert first["candidate_ids"] == ["A", "B", "C", "ineligible", "missing", "native_sibling"]
    assert first["representative_id"] == "A" and first["pareto_ids"] == ["B", "C"]
    assert other_schema["condition_sha256"] != first["condition_sha256"] and other_schema["representative_id"] is None
    assert other_seed["seed"] != first["seed"] and other_method["method"] != first["method"]
    assert failed["figure_id"] is None and failed["execution_states"][0]["status"] == "oom"
    figure = next(figure for figure in restored["plots"]["figures"] if figure["id"] == first["figure_id"])
    assert [(r["candidate_id"], r["pareto"], r["representative"], r["plotted"]) for r in figure["rows"]] == [
        ("A", False, True, True), ("B", True, False, True), ("C", True, False, True),
        ("ineligible", False, False, True), ("missing", False, False, False), ("native_sibling", False, False, False)]
    assert figure["rows"][-1]["reason"] == "Nothing exported"
    assert not restored["plots"]["comparison"]["overview_figure_ids"]


def test_method_front_uses_one_saved_working_unit_when_public_metric_is_unrepresentable():
    cards = [{"id": identifier, "kind": "explicit", "method": "example", "eligible": True,
              "selection": {"rmse": public, "working_quantities": {"rmse": working, "unit": "K"}},
              "complexity": {"nodes": nodes}}
             for identifier, public, working, nodes in (("a", None, 1e308, 1), ("b", 0.5, 0.5, 2))]
    raw = independent({}, kind="observation_comparison", candidates=cards)
    raw.update(method_groups=[{"id": "method_1", "method": "example", "seed": 1,
        "candidate_ids": ["a", "b"], "pareto_ids": ["a", "b"], "representative_id": "b"}])
    [figure] = project_report_view(raw)["plots"]["figures"]
    assert figure["y_label"] == "Selection RMSE [K (working)]"
    assert [(row["unit"], row["coordinate"], row["y"], row["public_score"]) for row in figure["rows"]] == [
        ("K", "saved working target", 1e308, None), ("K", "saved working target", 0.5, 0.5)]


def test_fixed_comparison_diagnostics_share_saved_rows_and_partition_scales():
    from ml_platform_symbolic.report_data import _storage_key, pack_report_view, resolve_report_view

    sample_ids = ["s1", "s2"]
    cards = [{
        "id": identifier, "kind": "explicit", "method": "example", "eligible": True,
        "selection": {"rmse": 1.}, "complexity": {"nodes": 2},
        "prediction_scatter": {"observed": [20., 21.], "predicted": values, "valid": mask, "sample_id": sample_ids},
        "residual_scatter": {"y": errors, "valid": mask},
    } for identifier, values, errors, mask in (
        ("a", [19., 22.], [1., -1.], [True, True]),
        ("b", [200., 20.], [-180., 1.], [False, True]),
        ("other", [300., 500.], [-280., -479.], [True, True]),
    )]
    raw = independent({}, kind="observation_comparison", candidates=cards)
    raw.update(unit="degC", display_ids=["other"], comparison_subject_ids=["a", "b"],
               pair_scope={"mode": "all frozen method representatives"}, selection_rows=2,
               observations={"sets": [{"role": "Selection", "sample_id": sample_ids,
                                       "source_points": [[2.], [3.]], "columns": ["x"], "input_units": {"x": "m"}}]})
    raw["context"].update(target={"column": "y", "unit": "degC"}, data_sha256="saved-source")
    projected = project_report_view(raw)
    packed = pack_report_view(projected)
    view = resolve_report_view(packed)
    assert _storage_key(view) == _storage_key(projected)
    compare = view["plots"]["comparison"]
    assert compare["active"] and compare["subject_ids"] == ["a", "b"]
    partition, = compare["partitions"]
    assert partition["source_sha256"] == "saved-source" and partition["n_rows"] == 2
    figures = {figure["id"]: figure for figure in view["plots"]["figures"]}
    original = {figure["id"]: figure for figure in packed["plots"]["figures"]}
    for entry in partition["diagnostics"]:
        parity = figures[entry["observed_prediction_id"]]
        residual = figures[entry["residual_id"]]
        assert parity["axis_ranges"] == {"x": [19., 22.], "y": [19., 22.]}
        assert residual["axis_ranges"] == {"x": [19., 22.], "y": [-1., 1.]}
        assert residual["axes"]["y"] == {"quantity": "residual", "unit": "degC", "label": "ΔdegC"}
        for figure in (parity, residual):
            assert "row_storage" not in original[figure["id"]]
            recipe = original[figure["id"]]["diagnostic"]
            start, count = recipe["start"], recipe["count"]
            values = tables(view)[figure["source_table"]]["rows"][start:start + count]
            assert [value["candidate_id"] for value in values] == [entry["subject_id"]] * count
            assert [row["observed"] for row in figure["rows"]] == [20., 21.]
            field = "predicted" if figure is parity else "residual"
            assert [row["y"] for row in figure["rows"]] == [value[field] for value in values]
            assert [row["sample_id"] for row in figure["rows"]] == sample_ids
            assert [row["inputs"] for row in figure["rows"]] == [{"x": 2.}, {"x": 3.}]
            assert figure["rows"][0]["plotted"] is (entry["subject_id"] == "a")
        by_input = next(figure for figure in figures.values()
                        if figure["kind"] == "residual_by_input" and figure["candidate_id"] == entry["subject_id"])
        overlay = tables(packed)[by_input["source_table"]]
        assert by_input["source_table"] == residual["source_table"]
        assert by_input["diagnostic"] == {**residual["diagnostic"], "input_column": "x", "input_unit": "m"}
        assert "sample_id" not in overlay["row_storage"]["keys"] and "inputs" not in overlay["row_storage"]["keys"]
        assert [(row["sample_id"], row["x"], row["y"], row["valid"]) for row in by_input["rows"]] == [
            (row["sample_id"], row["inputs"]["x"], row["y"], row["valid"]) for row in residual["rows"]]


def test_formula_comparison_links_ordered_states_and_saved_path_across_a_guard(tmp_path):
    from ml_platform_symbolic import analyze_formula
    from ml_platform_symbolic.data import write_json

    schema = {"variables": [{"id": "x0", "column": "x", "unit": "1", "domain": [0., 2.]}],
              "target": {"column": "y", "unit": "1"}}
    formula = write_json(tmp_path / "right.json", {"id": "right", "schema": schema, "expression": "x+1"})
    path = {"id": "declared-path", "at": {"x": 0.}, "direction": {"x": 1.}, "steps": [0., 1., 2.],
            "path_unit": "1", "derivative_step": 0.001}
    result = analyze_formula({"id": "left", "schema": schema, "expression": "(x*x-1)/(x-1)",
                              "options": {"compare": [str(formula)], "paths": [path]}}, run_dir=tmp_path / "analysis")
    view = load_report_view(result)
    comparison = view["plots"]["comparison"]
    assert comparison["active"] and not comparison["partitions"] and not comparison["overview_figure_ids"]
    assert all(figure["collection"] != "comparison" for figure in view["plots"]["figures"])
    pair, = comparison["pairs"]
    assert pair["left"] == "left" and pair["right"] == "right" and pair["partition"] is None
    assert analysis_table(view, "equivalence_0")["id"] in pair["detail_table_ids"]
    difference = next(figure for figure in view["plots"]["figures"]
                      if figure["id"] in pair["detail_figure_ids"] and figure["detail_kind"] == "path_difference")
    assert [row["plotted"] for row in difference["rows"]] == [True, False, True]


def test_measurement_rows_csv_and_text_share_saved_values_and_failures(tmp_path):
    result = {"result_kind": "measurement.design/v2", "outcome": "partial", "results": [
        {"id": "generator", "measurement_id": "request:upper", "request_id": "request", "kind": "rival_refit",
         "outcome": "partial", "point": {"at": {"x": 3.2}, "cost": {"value": 2, "unit": "measurement"}},
         "protocol": {"columns": ["x", "y"], "units": {"x": "m", "y": "m"}}, "rivals": [
             {"rival": "rival", "outcome": "ok", "minimum_objective_increment": 1021.518173476627,
              "real_train_objective_increment": 66.13608979317729,
              "virtual_mahalanobis_objective": 955.3820836834498},
             {"rival": "failed", "outcome": "unavailable", "reason": "No feasible refit", "minimum_objective_increment": None}]}]}
    original = deepcopy(result)
    schema = {"variables": [{"id": "x", "column": "x", "unit": "m"}], "target": {"column": "y", "unit": "m"}}
    card = _declaration_card("generator", parse_expression("x", schema["variables"], trainable=False), schema,
                             method="Manual", origin="Declared readout fixture; not measured evidence")
    rival = _declaration_card("rival", parse_expression("2*x", schema["variables"], trainable=False), schema,
                              method="Manual", origin="Declared readout fixture; not measured evidence")
    view = project_report_view(independent(result, candidates=[card, rival]))
    table = next(value for value in tables(view).values() if value["id"].endswith("_rivals"))
    assert len(table["rows"]) == 2
    assert table["rows"][0]["real_train_increment"] == 66.13608979317729
    assert table["rows"][1]["status"] == "unavailable" and not table["rows"][1]["valid"]
    [figure] = view["plots"]["figures"]
    assert (figure["detail_kind"], figure["source_table"], figure["subject_ids"]) == ("rival_refit", table["id"], ["generator", "rival"])
    assert figure["rows"][0]["x"] == table["rows"][0]["total_increment"]
    assert figure["answer_refs"] == [{"table_id": table["id"], "row_indices": [0]}]
    assert result == original
    output = export_output_data(view, output_dir=tmp_path / "readout", figures=False, include_html=False)
    with (output / "tables" / (table["id"] + ".csv")).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert float(rows[0]["total_increment"]) == table["rows"][0]["total_increment"]
    assert rows[1]["reason"] == "No feasible refit" and rows[1]["total_increment"] == ""
    assert "1021.518173476627" in (output / "metadata" / (table["id"] + ".txt")).read_text(encoding="utf-8")
    assert load_report_view(output) == view
    assert load_report_view(output)["attachments"][0]["result"] == original


def test_report_reuses_explicit_transformation_identity_even_when_asts_match():
    schema = {"variables": [{"id": "x0", "column": "length", "unit": "m"}], "target": {"column": "height", "unit": "m"}}
    equation = parse_expression("x0", schema["variables"], trainable=False)
    equation["guards"] = [{"expression": {"var": "x0"}, "relation": "nonzero", "lower": 0}]
    original = _declaration_card("original", equation, schema, method="declared", origin="saved source", declaration=True)
    original["record"] = {"id": "original", "kind": "formula_declaration", "schema": schema, "equation": equation}
    cards = [original]
    for identifier, owner, index in (("other-owner", "other-analysis", 1), ("cancel", "this-analysis", 1), ("factor", "this-analysis", 2)):
        card = _declaration_card(identifier, equation, schema, method="saved transform", origin="saved evidence", declaration=True)
        card.update(source={"formula": f"derived/{index:03d}/formula.json"},
                    record={"id": identifier, "kind": "formula_declaration", "schema": schema, "equation": equation},
                    interpretations=[{"analysis_sha256": owner, "equation": equation}])
        cards.append(card)
    result = {"result_kind": "formula.analysis/v2", "id": "original", "outcome": "ok", "analysis_sha256": "this-analysis", "transformations": [
        {"kind": kind, "outcome": "ok", "formula": f"derived/{index:03d}/formula.json", "equation": equation}
        for index, kind in enumerate(("cancel", "factor"), 1)]}
    view = project_report_view(independent(result, kind="formula_analysis", candidates=cards))
    rows = analysis_table(view, "transformations")["rows"]
    assert [(row["kind"], row["subject_id"]) for row in rows] == [("cancel", "cancel"), ("factor", "factor")]
    assert all("length" in row["conditions"] and "!= 0" in row["conditions"] for row in rows)
    assert all("length" in row["equation"] and row["subject_role"] == "保存された派生式" for row in rows)
    assert all(key not in view for key in ("selection_rows", "decision", "audit", "exposure"))


def test_residual_bias_is_signed_while_absolute_quantities_use_width_without_offset():
    schema = {"variables": [], "target": {"column": "y", "unit": "1"},
              "unit_coordinates": {"columns": {"y": {"origin": "calibration", "source_unit": "1", "problem_unit": "1", "scale": -2., "offset": 1e16}}}}
    saved = {"rmse": 8., "mae": 6., "risk": {"aggregation": "equal_groups", "n_groups": 2},
             "residual_summary": {"n_rows": 7, "n_valid": 7, "bias": 2., "tolerance": 6., "exceedance_fraction": .25,
                                  "absolute_error_quantiles": [{"probability": .9, "value": 4.}]}}
    result = _metrics(saved, schema)
    assert result["rmse"] == 4.
    assert result["residual_summary"]["bias"] == -1.
    assert result["residual_summary"]["absolute_error_quantiles"][0]["value"] == 2.
    assert result["residual_summary"]["tolerance"] == 3.
    assert result["residual_summary"]["exceedance_fraction"] == .25
    assert result["working_quantities"]["residual_summary"]["bias"] == saved["residual_summary"]["bias"] == 2.
    raw = independent({})
    raw["context"] = schema
    raw["interval"] = {"alpha": .1, "exchangeability": "exchangeable_rows", "n_calibration_units": 10,
        "heldout": {"schema": schema, "n_rows": 1, "rows": {"sample_id": ["one"], "group": ["one"],
            "inputs": {}, "input_units": {}, "observed_source": [-2.], "observed_source_unit": "1",
            "observed": [1e16 + 4], "prediction": [1e16 + 8],
            "lower": [1e16 + 6], "upper": [1e16 + 10], "valid": [True], "covered": [False],
            "observation_valid": [True], "observation_invalid_reason": [None], "prediction_invalid_reason": [None],
            "unit": "1", "coordinates": "working target"}}}
    view = project_report_view(raw)
    [figure] = [figure for figure in view["plots"]["figures"] if figure.get("evaluation_quantity") == "prediction_interval_audit"]
    [point] = figure["rows"]
    assert (point["x"], point["y"], point["y_lower"], point["y_upper"]) == (-2., -4., -5., -3.)
    assert point["observed"] == 1e16 + 4 and point["lower"] == 1e16 + 6 and point["unit"] == "1"
    assert point["valid"] is True and point["covered"] is False and point["display_coordinates"] == "public target"


def test_quantity_difference_uses_its_own_unit_and_keeps_uncomparable_pairs():
    view = independent({})
    view["analysis_comparisons"] = [
        {"axis": "quantity_point", "left": "a", "right": "b", "quantity": "force", "unit": "N",
         "left_value": 5., "right_value": 3., "difference": 2., "comparable": True},
        {"axis": "quantity_point", "left": "a", "right": "c", "quantity": "force", "unit": "N",
         "left_value": 5., "right_value": None, "difference": None, "comparable": False, "reason": "Unknown binding"}]
    projected = project_report_view(view)
    rows = tables(projected)["quantity_point_comparisons"]["rows"]
    assert rows[0]["unit"] == "N" and rows[0]["difference"] == 2.
    assert rows[1]["comparable"] is False and rows[1]["reason"] == "Unknown binding"


def test_coverage_table_keeps_names_and_denominators_without_changing_values():
    subsets = [{"name": f"group{i}", "kind": "group", "n_rows": 3, "n_valid": 3,
                "n_independent_units": 1, "row_coverage": 2 / 3, "unit_coverage": 0.} for i in range(17)]
    view = independent({})
    view.update(interval={"heldout": {"subsets": subsets}})
    # Independent-result empty stages are removed only after their evidence is projected.
    view = project_report_view(view)
    rows = tables(view)["interval_coverage"]["rows"]
    assert [row["name"] for row in rows] == [f"group{i}" for i in range(17)]
    assert all(row["n_rows"] == 3 and row["row_coverage"] == 2 / 3 for row in rows)
    assert not any(figure["kind"] == "coverage" for figure in view["plots"]["figures"])


def test_pure_formula_quantities_keep_unbound_and_declared_values_without_observations():
    result = {"result_kind": "formula.analysis/v2", "outcome": "ok", "quantities": [
        {"quantity_id": "slope", "subject_id": "line", "definition": {"expression": "a"},
         "status": "unbound", "value": None, "valid": False, "reason": "a is unspecified", "unit": "N/m"},
        {"quantity_id": "known", "subject_id": "line", "definition": {"expression": "1"},
         "status": "computed", "value": 1., "valid": True, "unit": "1"}]}
    view = project_report_view(independent(result, kind="formula_analysis"))
    rows = analysis_table(view, "formula_quantities")["rows"]
    assert rows[0]["status"] == "unbound" and rows[0]["value"] is None
    assert rows[0]["point_scope_display"] == "係数未指定の数量宣言（数値の係数点は未確定）"
    assert rows[0]["calculation_display"] == "a" and "calculation_display" in analysis_table(view, "formula_quantities")["primary_columns"]
    assert rows[1]["value"] == 1. and rows[1]["valid"]
    assert "selection_rows" not in view
    json.dumps(view, allow_nan=False)


def test_formula_owner_to_all_outputs_and_detached_same_subject_prediction(tmp_path):
    import pandas as pd
    from ml_platform_symbolic import analyze_formula, bind_formula, export_outputs, export_result, load_result

    plan = {"id": "declared_line", "schema": {"variables": [{"id": "x", "column": "length", "unit": "m", "domain": [0, 2]}],
            "target": {"column": "force", "unit": "N"}}, "expression": "a*length+b",
            "parameters": {"a": {"role": "free", "unit": "N/m", "bounds": [0, 5]},
                           "b": {"role": "fixed", "unit": "N", "value": 1}},
            "options": {"quantities": {"slope": {"definition": {"expression": "a"}, "unit": "N/m"}},
                        "paths": [{"id": "length_path", "at": {"length": 0}, "direction": {"length": 1},
                                    "steps": [0, 1, 2], "path_unit": "m"}]}}
    declaration = analyze_formula(plan, run_dir=tmp_path / "declaration")
    unbound = load_report_view(declaration)
    quantity_rows = next(table["rows"] for table in tables(unbound).values() if table["id"].endswith("formula_quantities"))
    assert quantity_rows[0]["status"] == "unbound" and quantity_rows[0]["value"] is None
    bound = bind_formula(declaration, {"a": 2.}, run_dir=tmp_path / "bound")
    analyzed = analyze_formula({"source": str(bound), "options": plan["options"]}, run_dir=tmp_path / "bound_analysis")
    view = load_report_view(analyzed)
    quantity_rows = next(table["rows"] for table in tables(view).values() if table["id"].endswith("formula_quantities"))
    assert quantity_rows[0]["value"] == 2. and quantity_rows[0]["unit"] == "N/m"
    family, = analysis_table(view, "quantity_family")["rows"]
    assert family["status_display"] == "宣言族では一定でない"
    assert family["counterexample"]["left"]["quantity_exact"] != family["counterexample"]["right"]["quantity_exact"]
    assert family["point_answer_table"] == analysis_table(view, "formula_quantities")["id"]
    assert "family_status" not in analysis_table(view, "formula_quantities")["primary_columns"]
    output = export_outputs(analyzed, output_dir=tmp_path / "all_formats")
    reloaded = load_report_view(output)
    assert reloaded["sections"] == view["sections"]
    assert (output / "report.html").is_file()
    figures = {figure["detail_kind"]: figure for figure in reloaded["plots"]["figures"]}
    assert set(figures) == {"path", "secants"}
    assert (figures["path"]["x_label"], figures["path"]["y_label"]) == ("length [m]", "Predicted force [N]")
    assert [(row["x"], row["y"], row["x_end"]) for row in figures["secants"]["rows"]] == [(0, 2, 1), (1, 2, 2)]
    for figure in figures.values():
        assert (output / "tables" / "figures" / f"{figure['id']}.csv").is_file()
        for extension in ("svg", "png"):
            assert (output / "figures" / "requests" / f"{figure['id']}.{extension}").is_file()
    assert list((output / "tables").rglob("*.csv")) and list((output / "metadata").glob("*.txt"))
    assert not (output / "tables/candidates.csv").exists()
    subject_id = view["subjects"][0]["subject"]
    assert "selection_rows" not in reloaded and "audit" not in reloaded
    package = export_result(analyzed, run_dir=tmp_path / "portable", subjects={"curve": view["subjects"][0]["id"]})
    declaration.rename(tmp_path / "original_declaration_moved")
    bound.rename(tmp_path / "original_binding_moved")
    analyzed.rename(tmp_path / "original_analysis_moved")
    detached = load_result(package)
    assert detached["predictions"]["curve"].record["subject"] == subject_id
    frame = pd.DataFrame({"length": [0., 2.]})
    assert detached["predictions"]["curve"].predict(frame).tolist() == [1., 5.]
    assert detached["view"]["sections"] == view["sections"]


def test_readable_property_and_unbound_quantity_keep_original_evidence_and_symbol_units():
    from ml_platform_symbolic.report_data import _counterexample_rows

    property_evidence = {"id": "growth", "kind": "monotonicity", "request": {"kind": "monotonicity", "variable": "length", "direction": "increasing"},
        "status": "proved", "truth": True, "coefficient_scope": "family", "domain": {"v0": ["0", "10"], "p0": ["1", "3"]},
        "symbol_bindings": {"v0": {"input": "length", "unit": "m"}, "p0": {"parameter": "a", "unit": "N/m"}}}
    result = {"result_kind": "formula.analysis/v2", "properties": [property_evidence], "quantities": [
        {"quantity_id": "slope", "label": "Initial slope", "definition": {"expression": "a/b"},
         "status": "unbound", "value": None, "valid": False, "missing_parameters": ["a", "b"], "unit": "N/m"}]}
    view = project_report_view(independent(result, kind="formula_analysis"))
    property_table = analysis_table(view, "properties")
    row = property_table["rows"][0]
    assert row["claim"] == "lengthについて単調増加"
    assert row["coefficient_scope_display"] == "宣言係数族の全体"
    assert "length [m]" in row["domain_display"] and "a [N/m]" in row["domain_display"]
    assert row["domain"] == property_evidence["domain"] and row["status"] == "proved" and row["truth"]
    assert "request" not in property_table["primary_columns"]
    quantity = analysis_table(view, "formula_quantities")["rows"][0]
    assert quantity["definition_display"] == "a/b" and quantity["value_display"] == "係数未指定"
    assert quantity["quantity_name"] == "Initial slope" and quantity["value"] is None and quantity["valid"] is False
    assert view["attachments"][0]["result"] == result
    # Monotonicity compares two ordered inputs of one expression: F(right)-F(left).
    witness = {"left": {"coordinates": {"v0": "0"}, "value_exact": "0"},
               "right": {"coordinates": {"v0": "1"}, "value_exact": "-1"}, "difference_exact": "-1",
               "bindings": {"values_role": {"left": "first_point", "right": "second_point", "difference": "second_minus_first"},
                   "difference_definition": "second_minus_first", "values": {side: {"public_exact": value, "public_unit": "N"}
                   for side, value in (("left", "0"), ("right", "-1"), ("difference", "-1"))}}}
    values = _counterexample_rows(witness, {"subject_id": "law"})
    assert [(value["name"], value["exact_value"]) for value in values] == [
        ("左点の式値", "0"), ("右点の式値", "-1"), ("右点−左点", "-1")]
    assert [value["point"] for value in values[:2]] == ["left", "right"]


def test_audit_quantity_difference_and_interval_primary_columns_keep_conditions_and_values():
    result = {"result_kind": "evidence.bootstrap/v1", "results": [{"id": "line", "questions": [{
        "kind": "conditional_interval", "quantity": "slope", "question_id": "interval80", "endpoints": [1.9, 2.1], "unit": "N/m",
        "confidence_level": .8, "status": "established", "planned_draws": 40, "successful_draws": 40,
        "optimum_value": None, "optimum_value_reason": "Numerical baseline evaluation failed; mathematical undefinedness is not established",
        "assumptions": {"noise": "specified Gaussian model"}}]}]}
    card = {"id": "line", "selection": {"rmse": .2}, "complexity": {"nodes": 3}}
    view = independent(result, kind="observation_comparison", candidates=[card])
    view.update(selection_rows=4, audit={"partition": "External", "history": "known_exposed", "role": "Fixed exposed external audit", "rows": {
        "line": {"target_metrics": {"rmse": .4}, "coverage": .75, "prediction_support": {"established": False,
                  "reason": "Recorded requirement not met"}}}}, decision={
        "selected_id": "line", "status": "defer", "reason": "Recorded requirement not met", "use_scope": "Specified external observations only",
        "missing_support": ["Required performance"], "applicability_schema": {"full_saved_schema": {"nested": [1, 2, 3]}},
        "criteria": {"saved_decision_rule": "complete-criteria-marker"}}, analysis_comparisons=[{
        "axis": "quantity_point", "left": "line", "right": "other", "quantity": "slope", "unit": "N/m",
        "left_value": 2., "right_value": 3., "difference": -1., "comparable": True,
        "left_definition": {"expression": "a"}, "right_definition": {"expression": "c/d"}}])
    projected = project_report_view(view)
    interval_owner = analysis_table(projected, "intervals")["rows"][0]
    assert interval_owner["assumptions"] == {"noise": "specified Gaussian model"}
    assert '"noise": "specified Gaussian model"' in interval_owner["condition_summary"]
    audit = tables(projected)["audit_metrics"]
    assert "rmse" in audit["primary_columns"] and "prediction_valid_fraction" in audit["primary_columns"]
    assert {"history", "role"}.issubset(audit["primary_columns"])
    assert audit["rows"][0]["rmse"] == .4 and audit["rows"][0]["prediction_valid_fraction"] == .75
    assert audit["rows"][0]["history"] == "known_exposed"
    assert audit["rows"][0]["role"] == "Fixed exposed external audit"
    assert "observation_audit" in projected["reading_order"]
    section = next(section for section in projected["sections"] if section["id"] == "observation_audit")
    assert any(ref["table_id"] == "audit_metrics" and ref["row_indices"] == [0]
               for item in section["answer_items"] for ref in item["answer_refs"])
    quantity = tables(projected)["quantity_point_comparisons"]
    assert "difference" in quantity["primary_columns"] and "comparable" in quantity["primary_columns"]
    assert quantity["rows"][0]["difference"] == -1. and quantity["rows"][0]["right_definition"] == {"expression": "c/d"}
    interval = next(t for t in tables(projected).values() if t["id"].endswith("_intervals"))
    [answer] = interval["rows"]
    assert answer["endpoints"] == [1.9, 2.1] and answer["lower"] == 1.9 and answer["upper"] == 2.1
    assert answer["status"] == "established" and answer["confidence_level"] == .8
    assert "result_display" in interval["primary_columns"] and "condition_summary" in interval["primary_columns"]
    assert answer["result_display"] == "基準fit Q点値は利用不可: Numerical baseline evaluation failed; mathematical undefinedness is not established / 80%条件付き区間 [≈1.9, ≈2.1]"
    assert answer["optimum_value_reason"] == result["results"][0]["questions"][0]["optimum_value_reason"]
    assert "point_scope_display" not in answer
    assert "assumptions" not in interval["primary_columns"]
    assert interval["rows"][0]["assumptions"] == {"noise": "specified Gaussian model"}
    use = tables(projected)["use_decision"]
    assert use["rows"][0]["status"] == "defer" and use["rows"][0]["reason"] == "Recorded requirement not met"
    assert use["rows"][0]["criteria"] == view["decision"]["criteria"]
    assert use["rows"][0]["applicability_schema"] == view["decision"]["applicability_schema"]
    assert {"subject_id", "status", "reason", "use_scope", "missing_support"}.issubset(use["primary_columns"])
    assert not {"criteria", "applicability_schema", "equation", "history"}.intersection(use["primary_columns"])


def test_subject_identity_requests_and_rows_have_one_presentation_owner(tmp_path):
    schema = {"variables": [{"id": "x", "column": "x", "unit": "1"}], "target": {"column": "y", "unit": "1"}}
    card = _declaration_card("line", parse_expression("x+1", schema["variables"], trainable=False), schema,
                             method="manual", origin="Explicit independent hypothesis")
    card["subject"] = {"relation_ref": "local-id", "relation_state_sha256": "state", "view": "value", "settings_ref": "settings", "schema_sha256": "schema"}
    card["prediction_scatter"] = {"observed": [1., 2.], "predicted": [1., None], "valid": [True, False]}
    owner = {"result_kind": "quantity.values/v1", "request": {"kind": "quantity", "quantities": {"Q": {"definition": {"expression": "1"}, "unit": "1"}}},
             "results": [{"id": "line", "outcome": "ok", "quantities": [{"quantity_id": "Q", "definition": {"expression": "1"}, "value": 1., "valid": True, "unit": "1"}]}]}
    original = deepcopy(owner)
    expected_scatter = deepcopy(card["prediction_scatter"])
    view = project_report_view(independent(owner, candidates=[card]))
    assert view["schema_version"] == REPORT_SCHEMA and "candidates" not in view and "readout_summary" not in view
    subject, = view["subjects"]
    assert "prediction_scatter" not in subject and "interpretations" not in subject
    evidence = next(a["result"] for a in view["attachments"] if a["id"] == subject["evidence_id"])
    assert evidence["prediction_scatter"] == expected_scatter
    assert view["requests"][0]["request"] == original["request"]
    reference, = view["requests"][0]["owner_refs"]
    assert reference["evidence_path"] == ["request"]
    assert next(a for a in view["attachments"] if a["id"] == reference["attachment_id"])["result"] == original
    assert owner == original
    reordered = deepcopy(card)
    reordered["id"] = "a-new-local-id"
    reordered["subject"]["relation_ref"] = "another-local-id"
    other = project_report_view(independent({}, candidates=[reordered]))
    assert other["subjects"][0]["label"] == subject["label"]
    reordered["prediction_scatter"]["observed"] = [3., 4.]
    shared = project_report_view(independent(owner, candidates=[card, reordered]))
    output = export_output_data(shared, output_dir=tmp_path / "shared-state", figures=False, include_html=False)
    saved = load_report_view(output)
    attachments = {a["id"]: a for a in saved["attachments"]}
    assert [attachments[s["evidence_id"]]["subject_ids"] for s in saved["subjects"]] == [["line"], ["a-new-local-id"]]
    assert [attachments[s["evidence_id"]]["result"]["prediction_scatter"]["observed"]
            for s in saved["subjects"]] == [[1., 2.], [3., 4.]]


def test_export_never_reprojects_an_already_frozen_answer(tmp_path, monkeypatch):
    from ml_platform_symbolic import report_data
    view = project_report_view(independent({"result_kind": "quantity.values/v1", "results": []}))
    before = deepcopy(view)
    def forbidden(*args, **kwargs):
        raise AssertionError("An output must only typeset the saved projection")
    monkeypatch.setattr(report_data, "_project_plot_data", forbidden)
    export_output_data(view, output_dir=tmp_path / "saved", figures=False, include_html=False)
    assert view == before
    assert load_report_view(tmp_path / "saved") == before


@pytest.mark.parametrize("saved_request", [{"kind": "interval", "method": "profile"},
    {"kind": "measurement"}, {"kind": "unknown_extension"}])
def test_failed_analysis_preserves_request_and_reason_without_fabricating_a_figure(saved_request):
    result = {"request": saved_request, "outcome": "unavailable", "reason": "Native dependency not installed", "results": []}
    view = project_report_view(independent(result, kind="equation_evaluation"))
    assert any(section.get("reason") == result["reason"] for section in view["sections"])
    assert view["requests"][0]["request"] == saved_request
    assert not view["plots"]["figures"]



def test_profile_main_answer_distinguishes_request_point_from_saved_fit_optimum():
    schema = {"variables": [{"id": "x", "column": "x", "unit": "1"}], "target": {"column": "y", "unit": "1"}}
    equation = parse_expression("a*x+b", schema["variables"], parameters={
        "a": {"value": 2., "trainable": True, "unit": "1"}, "b": {"value": 3., "trainable": True, "unit": "1"}})
    card = _declaration_card("line", equation, schema, method="manual", origin="Saved requested state")
    interval = {"kind": "conditional_interval", "question_id": "I", "quantity": "Q", "definition": {"expression": "a"},
        "endpoints": [4.9, 5.1], "optimum_value": 5., "fit_parameters": {"a": 5., "b": -2.}, "unit": "1",
        "confidence_level": .8, "status": "established", "fit_artifact": "fit_0.json", "fit_sha256": "saved-fit-sha",
        "inference_validation": {"fit_feasible": True}}
    profile = {"name": "I", "kind": "saved grid", "x": [-1., 5., 10.], "delta_nll": [3., 0., 4.], "valid": [True]*3,
        "unit": "1", "confidence_level": .8, "threshold_increment": .8, "optimum_value": 5.,
        "parameter_names": ["a", "b"], "parameters": [[-1., 3.], [5., -2.], [10., -3.]]}
    result = {"request": {"kind": "interval", "method": "profile"}, "results": [{"id": "line", "outcome": "ok",
        "questions": [interval], "native": {"quantities": [profile]}}]}
    original = deepcopy(result)
    view = project_report_view(independent(result, candidates=[card]))
    answer = analysis_table(view, "intervals")
    assert "result_display" in answer["primary_columns"] and answer["rows"][0]["optimum_value"] == 5.
    assert "基準fit Q ≈5" in answer["rows"][0]["result_display"]
    points = analysis_table(view, "profile_fit_points")["rows"]
    assert [(row["parameter"], row["requested_value"], row["profile_fit_value"]) for row in points] == [("a", 2., 5.), ("b", 3., -2.)]
    assert all(row["fit_sha256"] == "saved-fit-sha" and row["unit"] == "1" for row in points)
    figure = next(f for f in view["plots"]["figures"] if f["kind"] == "profile")
    assert figure["optimum_value"] == 5. and figure["rows"][0]["x"] == -1.
    assert result == original and equation["parameters"]["a"]["value"] == 2.


def test_requested_interval_items_use_accepted_endpoints_and_keep_unestablished_answers_separate(tmp_path):
    schema = {"variables": [{"id": "x", "column": "x", "unit": "1"}], "target": {"column": "y", "unit": "1"}}
    card = _declaration_card("line", parse_expression("a*x", schema["variables"], parameters={
        "a": {"value": 2., "trainable": True, "unit": "1"}}), schema, method="manual", origin="Requested state")
    request = {"kind": "interval", "method": "profile", "ids": ["line"], "quantities": {
        "slope": {"definition": {"expression": "a"}, "unit": "1", "label": "勾配"}},
        "questions": {name: {"quantity": "slope", "confidence_level": .8} for name in ("I2", "I1", "I3")}}
    questions = [{"kind": "conditional_interval", "question_id": "I1", "quantity": "slope", "definition": {"expression": "a"},
        "unit": "1", "confidence_level": .8, "status": "established", "endpoints": [1., 2.], "optimum_value": 1.5,
        "endpoint_kinds": {"left": "feasible_boundary", "right": "likelihood_threshold"}},
        {"kind": "conditional_interval", "question_id": "I2", "quantity": "slope", "definition": {"expression": "a"},
         "unit": "1", "confidence_level": .8, "status": "undetermined", "endpoints": None,
         "numerical_endpoints": [-99., 99.], "optimum_value": 4., "reason": "No verified endpoint"},
        {"kind": "conditional_interval", "question_id": "I3", "quantity": "slope", "definition": {"expression": "a"},
         "unit": "1", "confidence_level": .8, "status": "undetermined", "endpoints": None, "reason": "No feasible baseline fit"}]
    result = {"request": request, "results": [{"id": "line", "questions": questions}]}
    result["answers"] = evaluation_answers(result, {"line": {}})
    original = deepcopy(result)
    view = project_report_view(independent(result, candidates=[card]))
    section = next(section for section in view["sections"] if section.get("request_kind") == "interval")
    items = section["answer_items"]
    assert [item["request_item"] for item in items] == ["questions/I2", "questions/I1", "questions/I3"]
    table = analysis_table(view, "intervals")
    assert [item["answer_refs"][0]["row_indices"] for item in items] == [[1], [0], [2]]
    assert [item["saved_answer_refs"][0]["id"] for item in items] == [answer["id"] for answer in result["answers"]]
    accepted, unresolved, missing = table["rows"]
    assert accepted["status"] == "established"
    assert (accepted["lower"], accepted["upper"], accepted["optimum_value"]) == (1., 2., 1.5)
    assert accepted["endpoint_kinds"]["left"] == "feasible_boundary"
    assert unresolved["optimum_value"] == 4. and unresolved["lower"] is unresolved["upper"] is None
    assert missing.get("optimum_value") is None and missing["reason"] == "No feasible baseline fit"
    assert table["rows"][1]["numerical_endpoints"] == [-99., 99.] and table["rows"][1]["endpoints"] is None
    output = export_output_data(view, output_dir=tmp_path / "output", figures=False, include_html=False)
    assert load_report_view(output)["sections"] == view["sections"]
    assert result == original


@pytest.mark.parametrize("sampling", ["endpoints", "scan"])
@pytest.mark.parametrize("coordinates", [[0., .75, 1.], [.75, 0., 1.], [0., .75, .75]])
def test_profile_uses_explicit_sampling_and_keeps_failed_scan_attempts_as_gaps(sampling, coordinates):
    card = {"id": "line", "method": "manual"}
    profile = {"name": "I", "x": coordinates, "delta_nll": [0., 3., 6.], "unit": "1",
        "kind": "not a sampling discriminator", "threshold_increment": 1., "optimum_value": .75,
        "accepted_endpoints": {"left": 0., "right": 1.},
        "curve_sampling": {"kind": sampling, "range": [-10., 10.], "step": .25 if sampling == "scan" else None},
        "scan_failures": [{"x": .5, "reason": "No feasible solve", "solver": {"success": False}}] if sampling == "scan" else []}
    result = {"request": {"kind": "interval", "method": "profile"}, "results": [{"id": "line", "native": {"quantities": [profile]}}]}
    original = deepcopy(result)
    view = project_report_view(independent(result, candidates=[card]))
    figures = [f for f in view["plots"]["figures"] if f["kind"] == "profile"]
    main = figures[0]
    assert main["curve_sampling"] == profile["curve_sampling"]
    monotone = coordinates == [0., .75, 1.]
    assert main["line"] == (sampling == "scan" and monotone)
    assert "全走査" not in str(figures)
    assert len(figures) == 1
    if sampling == "endpoints":
        assert [row["x"] for row in main["rows"]] == profile["x"]
    else:
        valid_rows = [row for row in main["rows"] if row["plotted"]]
        assert [row["x"] for row in valid_rows] == coordinates
        assert [row["source_point_index"] for row in valid_rows] == [0, 1, 2]
        assert [row["y"] for row in valid_rows] == [2 * value for value in profile["delta_nll"]]
        assert [row["delta_nll"] for row in valid_rows] == profile["delta_nll"]
        if monotone:
            for left, right in zip(main["rows"][:-1], main["rows"][1:], strict=True):
                assert not (left["plotted"] and right["plotted"] and min(left["x"], right["x"]) < .5 < max(left["x"], right["x"]))
        else:
            assert "点表示" in main["line_omission_reason"]
        assert all(row["scan_failure"] == profile["scan_failures"][0] for row in main["rows"] if not row["plotted"])
    assert result == original


def test_request_main_conditions_explain_saved_noise_in_coherent_difference_units():
    from ml_platform_symbolic.question_results import conditional_request
    question = conditional_request("Q", confidence_level=.8,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": 100., "unit": "mm"},
        scope={"extent": "local_numerical"})
    request = {"kind": "interval", "method": "profile", "quantities": {
        "Q": {"definition": {"expression": "a"}, "unit": "m"}}, "questions": {"I": question}}
    original = deepcopy(request)
    view = project_report_view(independent({"request": request}))
    table, = view["requests"][0]["tables"]
    row, = table["rows"]
    text = row["condition_summary"]
    assert "Train観測" in text and "入力xは観測値を固定" in text and "行ごとに独立" in text
    assert "正規誤差" in text and "既知σ=0.1 [m]" in text and "80%" in text and "局所の数値解" in text
    assert "condition_summary" in table["primary_columns"] and "observation_model" not in table["primary_columns"]
    assert row["observation_model"] == question["observation_model"] and row["request"] == question
    assert request == original


@pytest.mark.parametrize("missing", ["threshold_increment", "accepted_endpoints", "optimum_value"])
@pytest.mark.parametrize("sampling", ["endpoints", "scan"])
def test_profile_without_saved_accepted_interval_evidence_keeps_the_complete_view(missing, sampling):
    profile = {"name": "I", "x": [0., 1., 2.], "delta_nll": [8., 0., 8.], "unit": "1",
        "threshold_increment": 1., "optimum_value": 1., "accepted_endpoints": {"left": .5, "right": 1.5},
        "curve_sampling": {"kind": sampling, "range": [0., 2.]}}
    profile.pop(missing)
    result = {"request": {"kind": "interval", "method": "profile"}, "results": [{"id": "line", "native": {"quantities": [profile]}}]}
    view = project_report_view(independent(result, candidates=[{"id": "line", "method": "manual"}]))
    figure, = [figure for figure in view["plots"]["figures"] if figure["kind"] == "profile"]
    assert "profile_view_range" not in figure and "full_extent_figure" not in figure
    assert [row["x"] for row in figure["rows"]] == profile["x"]
    assert figure["line"] is (sampling == "scan")


def test_partial_profile_endpoint_proof_reaches_main_answer_and_interval_points(tmp_path):
    import xml.etree.ElementTree as ET

    from ml_platform_symbolic.figure_render import render_figure

    validation = {"endpoint_kinds": {"left": "likelihood_threshold", "right": "unavailable"},
        "reasons": {"left": None, "right": "No feasible crossing accepted"},
        "delta_nll": {"left": .8, "right": None}, "threshold_increment": .8,
        "objective_tolerance": 1e-7, "scope": {"extent": "local_numerical"}, "validation_scope": "Saved feasible endpoint checks"}
    question = {"kind": "conditional_interval", "question_id": "I", "quantity": "slope",
        "definition": {"expression": "a"}, "unit": "1", "status": "undetermined", "optimum_value": 2.,
        "endpoints": None, "accepted_endpoints": {"left": 1.5, "right": None},
        "endpoint_kinds": validation["endpoint_kinds"], "endpoint_validation": validation,
        "crossing_status": "left threshold verified; right unavailable"}
    profile = {"name": "I", "question_id": "I", "unit": "1", "x": [0., 1.4, 1.5, 1.8, 2., 2.1, 5.],
        "delta_nll": [10., .9, .8, .1, 0., .1, None], "valid": [True, True, True, True, True, True, False],
        "threshold_increment": .8, "optimum_value": 2., "accepted_endpoints": question["accepted_endpoints"],
        "endpoint_validation": validation, "crossing_status": question["crossing_status"], "curve_sampling": {"kind": "endpoints"}}
    result = {"request": {"kind": "interval", "method": "profile"}, "results": [{"id": "line", "questions": [question], "native": {"quantities": [profile]}}]}
    schema = {"variables": [{"id": "x", "column": "x", "unit": "1"}], "target": {"column": "y", "unit": "1"}}
    card = _declaration_card("line", parse_expression("a*x", schema["variables"], parameters={
        "a": {"value": 2., "trainable": True, "unit": "1"}}), schema, method="manual", origin="Requested state")
    source = independent(result, candidates=[card])
    source.update(unit="1", working_unit="1", context=schema)
    view = project_report_view(source)
    table = analysis_table(view, "intervals")
    answer, = table["rows"]
    assert "区間は未確立" in answer["result_display"] and "受理済み≈1.5" in answer["result_display"]
    assert "下端: 尤度閾値" in answer["result_display"] and "上端: 未確認" in answer["result_display"]
    assert validation["reasons"]["right"] in answer["result_display"]
    assert answer["endpoint_validation"] == validation and answer["crossing_status"] == question["crossing_status"]
    detail, = [figure for figure in view["plots"]["figures"] if figure["kind"] == "profile"]
    assert detail["accepted_endpoints"] == {"left": 1.5, "right": None}
    assert detail["endpoint_kinds"] == {"left": "likelihood_threshold", "right": "unavailable"}
    assert detail["threshold"] == detail["profile_endpoint_y"]["left"] == 1.6
    assert detail["endpoint_validation"] == validation
    for width in (1000, 400):
        profile_svg = ET.fromstring(render_figure(detail, "full-attempts.csv", "full-sha", width=width))
        left, = [node for node in profile_svg.iter() if node.get("data-profile-endpoint")]
        assert left.get("data-profile-endpoint") == "left" and left.get("data-endpoint-kind") == "likelihood_threshold"
    output = export_output_data(view, output_dir=tmp_path / "partial", figures=False, include_html=False)
    with (output / "tables" / (table["id"] + ".csv")).open(encoding="utf-8", newline="") as stream:
        saved, = csv.DictReader(stream)
    assert json.loads(saved["endpoint_validation"]) == validation
    assert "区間は未確立" in (output / "README.txt").read_text(encoding="utf-8")


def test_quantity_uses_original_display_names_while_retaining_internal_math_evidence():
    response = {"expression": "p0/p1", "latex": r"p_0/p_1", "display_expression": "a/b",
                "display_latex": "a/b", "symbol_bindings": {"p0": {"parameter": "a"}, "p1": {"parameter": "b"}}}
    row = {"quantity_id": "slope", "definition": {"derivative_at": {"column": "x", "point": {"x": 0}}},
           "compiled_definition": {"response_quantity": response}, "status": "unbound", "value": None, "unit": "1"}
    result = {"result_kind": "formula.analysis/v2", "quantities": [row]}
    view = project_report_view(independent(result, kind="formula_analysis"))
    answer, = analysis_table(view, "formula_quantities")["rows"]
    assert answer["calculation_display"] == "a/b" and answer["value_display"] == "係数未指定"
    assert "dF/dx" in answer["definition_display"] and "x=0" in answer["definition_display"]
    assert "a/b" not in answer["definition_display"]
    assert "calculation_display" in {column["key"] for column in analysis_table(view, "formula_quantities")["columns"]}
    assert answer["compiled_definition"]["response_quantity"] == response


def test_failed_method_remains_identifiable_in_the_main_comparison():
    source = independent({})
    source.update(selection_rows=10, method_summaries=[{"engine": "example_native", "status": "oom",
        "reason": "Native memory limit", "representative_id": None, "candidate_ids": []}])
    projected = project_report_view(source)
    table = tables(projected)["observation_summary"]
    assert "method" in table["primary_columns"]
    assert table["rows"][0]["method"] == "example_native" and table["rows"][0]["subject_id"] is None
    assert table["rows"][0]["execution_status"] == "oom" and table["rows"][0]["reason"] == "Native memory limit"
    method, = tables(projected)["method_usefulness"]["rows"]
    assert method["subject_id"] is None and "Native memory limit" in method["evaluation_display"]
    assert method.get("reference_id") is None and method.get("improvement") is None
    assert method.get("wall_seconds") is None
    section = next(section for section in projected["sections"] if section["id"] == "observation_summary")
    [item] = section["answer_items"]
    assert item["comparison_subject_ids"] == item["target_subject_ids"] == []  # No subject identity was saved for this attempt.


def test_saved_eiv_measurements_keep_sample_alignment_affine_values_signed_residuals_and_joint_units():
    schema = {"variables": [{"id": "x0", "column": "x", "unit": "m", "coordinate_role": "difference"}],
        "target": {"column": "temperature", "unit": "K", "coordinate_role": "value"},
        "unit_coordinates": {"columns": {
            "x": {"source_unit": "cm", "problem_unit": "m", "scale": .01, "offset": 0, "coordinate_role": "difference"},
            "temperature": {"source_unit": "degC", "problem_unit": "K", "scale": 1., "offset": 273.15, "coordinate_role": "value"}}}}
    result = {"candidate_id": "fit", "prediction_record": {"schema": schema}, "eiv": {
        "sample_ids": ["measurement-7"], "replicate_sites": ["site-A"], "error_groups": ["instrument-A"],
        "measurement_columns": ["x", "temperature"], "latent_input_columns": ["x"], "measurement_units": {"x": "m", "temperature": "K"},
        "observed_X": [[1.]], "observed_y": [300.], "latent_X": [[.99]], "prediction": [298.98],
        "residual": [[.01, 1.02]], "covariance": [[[.0004, .002], [.002, 4.]]],
        "covariance_kind": "known", "inference_scope": "fixed-structure Train fit"}}
    original = deepcopy(result)
    measurement, covariance = _eiv_measurement_tables({"candidates": []}, result, "analysis_001")
    x, y = measurement["rows"]
    assert x["sample_id"] == y["sample_id"] == "measurement-7"
    assert x["replicate_site"] == y["replicate_site"] == "site-A"
    assert [x[key] for key in ("observed", "fitted_mean", "raw_residual")] == pytest.approx([100., 99., 1.])
    assert [y[key] for key in ("observed", "fitted_mean", "raw_residual")] == pytest.approx([26.85, 25.83, 1.02])
    assert x["unit"] == "cm" and y["unit"] == "degC"
    assert x["raw_residual_working"] == .01 and y["raw_residual_working"] == 1.02
    assert all(row["residual_definition"] == "元測定−解析内の潜在量/モデル平均" for row in measurement["rows"])
    assert [row["value"] for row in covariance["rows"]] == pytest.approx([4., .2, .2, 4.])
    assert [row["unit"] for row in covariance["rows"]] == ["Δ(cm) · Δ(cm)", "Δ(cm) · Δ(degC)", "Δ(degC) · Δ(cm)", "Δ(degC) · Δ(degC)"]
    assert all(row["sample_id"] == "measurement-7" and row["error_group"] == "instrument-A" and row["covariance_kind"] == "known"
               for row in covariance["rows"])
    assert measurement["role"] == covariance["role"] == "evidence" and result == original


def test_saved_observation_answers_do_not_depend_on_later_display_selection(tmp_path):
    schema = {"variables": [{"id": "x", "column": "x", "unit": "m"}], "target": {"column": "y", "unit": "m"}}
    evaluated, failed, fit = [_declaration_card(identifier, parse_expression("x", schema["variables"], trainable=False), schema,
        method="manual", origin="Saved projection fixture; no estimation") for identifier in ("supplied", "invalid", "fit")]
    evaluated.update(selection={"rmse": 9.062327651439192, "mae": 7., "n_valid": 4}, variant="manual",
                     prediction_scatter={"observed": [1., 2.], "predicted": [1., None], "valid": [True, False]},
                     residual_scatter={"y": [0., None], "valid": [True, False]})
    failed.update(selection={"rmse": None, "reason": "A saved invalid row"})
    fit.update(role="analysis_fit", parent_id="supplied")
    raw = independent({}, kind="observation_comparison", candidates=[evaluated, failed, fit])
    raw.update(selection_rows=4, display_ids=[], method_summaries=[], observations={"sets": [{
        "role": "Selection", "sample_id": ["one", "two"], "source_points": [[10.], [20.]],
        "input_units": {"x": "m"}, "columns": ["x"], "coordinate_valid": [True, True]}]})
    view = project_report_view(raw)
    view["display_ids"].append("supplied")  # Explicit portable inclusion happens after projection.
    answer = tables(view)["observation_summary"]["rows"]
    assert {row["subject_id"] for row in answer} == {"supplied", "invalid"}
    assert next(row for row in answer if row["subject_id"] == "supplied")["rmse"] == evaluated["selection"]["rmse"]
    assert next(row for row in answer if row["subject_id"] == "invalid")["reason"] == "A saved invalid row"
    assert {row["subject_id"] for row in tables(view)["selection_residual_summary"]["rows"]} == {"supplied", "invalid"}
    scatter = next(figure for figure in view["plots"]["figures"] if figure["kind"] == "observed_prediction")
    assert {row["candidate_id"] for row in scatter["rows"]} == {"supplied"}
    assert [row["y"] for row in scatter["rows"]] == [1., None] and [row["valid"] for row in scatter["rows"]] == [True, False]
    residual = next(figure for figure in view["plots"]["figures"] if figure["kind"] == "residual")
    assert [row["x"] for row in residual["rows"]] == [1., None]
    assert residual["rows"][0]["inputs"] == {"x": 10.} and residual["rows"][1]["sample_id"] == "two"
    assert not any(row.get("candidate_id") == "fit" for figure in view["plots"]["figures"] for row in figure["rows"])
    output = export_output_data(view, output_dir=tmp_path / "output", figures=False, include_html=False)
    assert tables(load_report_view(output))["observation_summary"]["rows"] == answer
    assert raw["display_ids"] == [] and "selection" not in fit


def test_residual_only_relation_declares_observed_target_as_a_required_distinct_input():
    schema = {"variables": [{"id": "x", "column": "x", "unit": "m", "domain": [0., 2.]}],
              "target": {"column": "y", "unit": "m", "domain": [0., 1.]},
              "unit_coordinates": {"columns": {"y": {"source_unit": "cm", "scale": .01, "offset": 0}}}}
    record = {"id": "law", "kind": "implicit", "predictor": None, "execution_view": {"name": "residual"},
              "applicable_schema": schema}
    card = {"id": "law", "kind": "implicit", "record": record}
    view = project_report_view(independent({}, candidates=[card]))
    rows = tables(view)["subject_inputs"]["rows"]
    assert [row["column"] for row in rows] == ["x", "y"]
    assert "残差R評価に必要" in rows[1]["input_role"] and "X-only予測の入力ではない" in rows[1]["input_role"]
    assert rows[1]["public_unit"] == "cm" and rows[1]["declared_public_domain"] == [0., 100.]
    assert rows[1]["declared_working_domain"] == [0., 1.] and rows[1]["joint_domain"] is None
    assert record["predictor"] is None


def test_request_answer_membership_excludes_raw_points_and_keeps_zero_row_failure():
    request = {"kind": "interval", "method": "bootstrap", "quantities": {"Q": {"definition": {"expression": "a"}, "unit": "1"}}}
    result = {"request": request, "outcome": "partial", "results": [{"id": "line", "outcome": "ok",
        "questions": [{"kind": "conditional_interval", "quantity": "Q", "question_id": "I", "definition": {"expression": "a"},
            "endpoints": [1.9, 2.1], "unit": "1", "status": "established"}],
        "draws": [{"index": 0, "status": "ok", "quantities": {"Q": 1.9}},
                  {"index": 1, "status": "ok", "quantities": {"Q": 2.1}}]}]}
    projected = project_report_view(independent(result, candidates=[{"id": "line", "method": "manual"}]))
    section = next(s for s in projected["sections"] if s.get("request_kind") == "interval")
    assert section["id"] in projected["reading_order"]
    refs = [ref for item in section["answer_items"] for ref in item["answer_refs"]]
    assert refs and any(ref["table_id"].endswith("_intervals") for ref in refs)
    assert not any(ref["table_id"].endswith("_draws") for ref in refs)
    assert next(t for t in section["tables"] if t["id"].endswith("_draws"))["role"] == "evidence"
    assert all(t["role"] == "evidence" for t in section["tables"] if t["id"].endswith("_items"))
    failed = project_report_view(independent({"request": request, "outcome": "unavailable", "reason": "Missing native dependency", "results": []}))
    reply = next(s for s in failed["sections"] if s.get("request_kind") == "interval")
    assert not reply["tables"] and reply["id"] in failed["reading_order"] and reply["reason"] == "Missing native dependency"


def test_owned_stage_writer_preserves_selected_members_and_refuses_presentation_overwrite(tmp_path):
    from ml_platform_symbolic.reporting import _write_output_data
    result = {"result_kind": "quantity.values/v1", "request": {"kind": "quantity"}, "results": []}
    view = project_report_view(independent(result))
    stage = tmp_path / "unpublished"
    member = stage / "subjects" / "selected.json"
    member.parent.mkdir(parents=True)
    member.write_bytes(b'{"id":"selected","meaning":"frozen scientific input"}')
    before = member.read_bytes()
    _write_output_data(view, output_dir=stage, figures=False, include_html=False)
    assert member.read_bytes() == before
    index = read_json(stage / "metadata/output_index.json")
    from ml_platform_symbolic.data import digest
    assert index["files"]["subjects/selected.json"] == digest(member)
    with pytest.raises(ValueError, match="presentation files"):
        _write_output_data(view, output_dir=stage, figures=False, include_html=False)
    assert member.read_bytes() == before and load_report_view(stage)["sections"] == view["sections"]


def test_math_pair_preserves_owner_orientation_conditions_and_unresolved_evidence():
    owner = {"left": "b", "right": "a", "orientation": "opposite_to_pair", "coefficient_scope": "family",
        "equality_status": "unknown", "mathematical_equality": None, "reason": "Complete family admissibility unresolved",
        "coefficient_admissibility": {"left": {"status": "unknown"}, "right": {"status": "proved"}},
        "request": {"compare": [{"subject": "a"}]}, "source": {"analysis_sha256": "math-sha", "equivalence_index": 0}}
    guarded = {**owner, "coefficient_scope": "fixed", "equality_status": "proved_equal", "mathematical_equality": True,
        "reason": "Equal on the common defined domain; left guard excludes x=1",
        "comparison_domain": {"public_domain": {"x": [0, 2]}, "working_domain_exact": {"x": ["0", "2"]}, "input_units": {"x": "m"}},
        "whole_domain_definition": {"left": {"status": "refuted", "counterexample": {"x": 1}}, "right": {"status": "proved"}},
        "whole_domain_substitution": {"status": "refuted", "reason": "The retained left guard excludes x=1"}}
    view = independent({})
    view["pairs"] = [{"left": "a", "right": "b", "mathematics": [owner, guarded],
                      "frozen_state_equal": False},
                     {"left": "a", "right": "a-copy", "prediction_rms_difference": 0.,
                      "frozen_state_equal": True}]
    saved = deepcopy(view)
    projected = project_report_view(view)
    row, domain_row = tables(projected)["math_pair"]["rows"]
    assert row["pair_left"] == "a" and row["pair_right"] == "b"
    assert all(row[key] == value for key, value in owner.items())
    assert row["mathematical_equality"] is None and view == saved
    assert domain_row["equality_status_display"] == "等しさを証明"
    assert domain_row["whole_domain_substitution_display"] == "指定D全域では代替不可の根拠あり"
    assert "whole_domain_substitution_display" in tables(projected)["math_pair"]["primary_columns"]
    pair_table = tables(projected)["pair_metrics"]
    assert {"frozen_state_check_display", "mathematics_display"}.isdisjoint(pair_table["primary_columns"])
    assert {"frozen_state_check_display", "mathematics_display"} <= {column["key"] for column in pair_table["columns"]}
    assert "equivalence" not in pair_table["primary_columns"] and "equivalence_scope" not in pair_table["primary_columns"]
    assert [row.get("frozen_state_equal") for row in pair_table["rows"]] == [row.get("frozen_state_equal") for row in saved["pairs"]]
    assert pair_table["rows"][1]["frozen_state_check_display"] == "保存状態が一致"
    assert "共通実定義域の値" in pair_table["rows"][0]["mathematics_display"]
    assert "等しさを証明" in pair_table["rows"][0]["mathematics_display"] and "指定D全域では代替不可" in pair_table["rows"][0]["mathematics_display"]


def test_public_math_and_quantity_answers_link_actual_retained_hard_conditions_as_rows(tmp_path):
    from fractions import Fraction

    from ml_platform_symbolic import analyze_formula, export_outputs
    from ml_platform_symbolic.hypotheses import Prediction

    schema = {"variables": [{"id": "x0", "column": "x", "unit": "1", "domain": [0, 1]}],
              "target": {"column": "y", "unit": "1"}}
    equation = parse_expression("a*x0", schema["variables"], parameters={
        "a": {"value": 1., "trainable": True, "unit": "1", "bounds": [-1, 1]}})
    condition = {"points": [{"x": 1.}], "bounds": [0., None], "enforcement": "hard"}
    prediction = Prediction.bind({"id": "retained-law", "kind": "explicit", "equation": equation,
        "source_constraints": condition}, schema)
    analysis = analyze_formula({"source": prediction, "options": {
        "properties": [{"id": "positive-family", "kind": "sign", "relation": "nonnegative", "coefficients": "family"}],
        "quantities": {"slope": {"unit": "1", "definition": {"expression": "a"}}}}}, run_dir=tmp_path / "analysis")
    view = load_report_view(analysis)
    property_table = analysis_table(view, "properties")
    quantity_table = analysis_table(view, "formula_quantities")
    assert property_table["rows"][0]["status"] == "unknown"
    quantity, = quantity_table["rows"]
    family = quantity["coefficient_family"]
    assert quantity["family_status"] == "refuted" and family["definition_status"] == family["nonempty_status"] == "proved"
    # Independently check the original family: -1 <= a <= 1 and F(1)=a >= 0.
    # An outer-box point with a < 0 would not be a legal constancy witness.
    values = []
    for witness in family["counterexample"].values():
        coefficient = Fraction(witness["coefficients_exact"]["a"])
        assert -1 <= coefficient <= 1 and coefficient * 1 >= 0
        assert Fraction(witness["quantity_exact"]) == Fraction(witness["quantity_source_exact"]) == coefficient
        values.append(coefficient)
    assert len(values) == 2 and values[0] != values[1]
    assert property_table["condition_table_ids"] == quantity_table["condition_table_ids"]
    conditions = tables(view)[property_table["condition_table_ids"][0]]
    actual = [row for row in conditions["rows"] if row.get("enforcement") == "hard" and row.get("input:x") == 1.]
    assert {row["question_id"] for row in actual} == {"positive-family", "slope"}
    assert all(row["subject_id"] == view["subjects"][0]["id"] for row in actual)
    assert all(row["lower"] == 0. and row["upper"] is None for row in actual)
    assert {row["question_id"]: row["owner_status"] for row in actual} == {"positive-family": "unknown", "slope": "proved"}
    assert all(row["quantity_unit"] == row["input_unit:x"] == row["coordinate_scope"] == "不明" for row in actual)
    assert all(row["saved_declaration"] == condition and "condition_status" not in row for row in actual)
    output = export_outputs(analysis, output_dir=tmp_path / "output", figures=False)
    with (output / "tables" / (conditions["id"] + ".csv")).open(encoding="utf-8", newline="") as stream:
        saved = [row for row in csv.DictReader(stream) if row["enforcement"] == "hard" and row["input:x"]]
    assert {row["question_id"] for row in saved} == {"positive-family", "slope"}
    assert all(float(row["input:x"]) == 1. and float(row["lower"]) == 0. for row in saved)
    text = (output / "metadata" / (conditions["id"] + ".txt")).read_text(encoding="utf-8")
    assert "input:x: 1.0" in text and '"hard"' in text and "条件ごとの合否ではない" in text


def test_original_condition_rows_keep_unknown_declarations_and_explicit_native_coordinates():
    from ml_platform_symbolic.report_data import _admissibility_condition_rows

    native = {"coordinates": "working", "input_units": {"x0": "cm"}, "unit": "K/s", "order": 1,
              "step": .1, "sign": 1, "points": [{"x0": 25.}]}
    evidence = {"status": "unknown", "reason": "Complete original membership unresolved",
                "conditions": [None, {}, {"checks": None}, {"response_enforcement": "hard", "response_checks": [native]}],
                "target_support": [0., None]}
    original = deepcopy(evidence)
    rows = _admissibility_condition_rows(evidence, {"subject_id": "law", "question_id": "slope"})
    unknown = next(row for row in rows if row["condition_index"] == 0)
    assert unknown["saved_declaration"] is None and unknown["owner_reason"] == evidence["reason"]
    assert any(row["condition_index"] == 2 and row["saved_declaration"] is None for row in rows)
    assert not any(row["condition_index"] == 1 for row in rows)
    check = next(row for row in rows if row.get("input:x0") == 25.)
    assert check["coordinate_scope"] == "working" and check["input_unit:x0"] == "cm" and check["quantity_unit"] == "K/s"
    support = next(row for row in rows if row["condition_kind"] == "target_support")
    assert support["lower"] == 0. and support["quantity_unit"] == support["coordinate_scope"] == "不明"
    assert evidence == original


def test_resolved_fit_answers_keep_the_raw_packed_attachment_and_only_their_fit_association():
    semantic = {"request": {"kind": "interval", "method": "profile"}, "outcome": "ok", "results": [{"id": "line",
        "prediction_record": {"id": "fit"}, "questions": [{"kind": "conditional_interval", "quantity": "Q", "unit": "1",
            "question_id": "I", "definition": {"expression": "a"}, "endpoints": [4.9, 5.1], "status": "established"}]}]}
    raw = deepcopy(semantic)
    raw["results"][0]["prediction_record"] = 1
    raw["hypotheses"] = {"records": ["original-slot", "fit-slot"]}
    source = independent(semantic, candidates=[{"id": "line", "method": "manual"}, {"id": "fit", "method": "Train fit"}])
    source["artifact_readouts"][0]["stored_result"] = raw
    source["artifact_readouts"].append({"title": "Separate quantity", "result": {"request": {"kind": "quantity"}, "results": [
        {"id": "line", "quantities": [{"quantity_id": "other", "definition": {"expression": "b"}, "value": 1., "valid": True, "unit": "1"}]}]}})
    original = deepcopy(source)
    view = project_report_view(source)
    interval = analysis_table(view, "intervals")
    assert interval["rows"][0]["fit_subject_id"] == "fit"
    section = next(s for s in view["sections"] if any(ref["table_id"] == interval["id"] for item in s["answer_items"] for ref in item["answer_refs"]))
    assert "fit" in section["subject_ids"] and "line" in section["subject_ids"]
    other = next(s for s in view["sections"] if s.get("request_kind") == "quantity")
    assert "fit" not in other["subject_ids"]
    assert view["attachments"][0]["result"] == raw and "stored_result" not in view["attachments"][0]
    assert source == original


def test_profile_axes_name_the_defined_quantity_and_level_with_compact_display_only():
    import xml.etree.ElementTree as ET

    from ml_platform_symbolic.figure_render import render_figure

    optimum = 4.966101694733212
    question = {"kind": "conditional_interval", "question_id": "slope80", "quantity": "slope", "label": "slope80",
        "definition": {"derivative_at": {"column": "x", "point": {"x": 0.}, "side": "both"}},
        "response_quantity": {"display_expression": "a", "expression": "p0"}, "unit": "1", "confidence_level": .8,
        "optimum_value": optimum, "endpoints": [4.9, 5.1], "status": "established",
        "scope": {"extent": "full_parameter_domain", "basis": "Saved outer enclosure", "meaning": "Asymptotic likelihood interpretation; no finite-sample coverage guarantee"}}
    profile = {"name": "slope80", "question_id": "slope80", "quantity_id": "slope", "x": [optimum, 4.9, 5.1],
        "delta_nll": [0., .821187207574909, .821187207574909], "unit": "1", "optimum_value": optimum,
        "threshold_increment": .821187207574909, "curve_sampling": {"kind": "endpoints", "range": [-10., 10.], "step": None}}
    result = {"request": {"kind": "interval", "method": "profile", "quantities": {
        "slope": {"definition": question["definition"], "label": "初期勾配", "unit": "1"}}},
        "results": [{"id": "line", "questions": [question], "native": {"quantities": [profile]}}]}
    original = deepcopy(result)
    view = project_report_view(independent(result, candidates=[{"id": "line", "method": "manual"}]))
    figure = next(f for f in view["plots"]["figures"] if f["kind"] == "profile")
    assert figure["quantity_definition"] == "dF/dx | x=0.0（両側）"
    assert figure["quantity_calculation"] == "a"
    assert figure["x_label"] == "初期勾配 [1]" and figure["confidence_level"] == .8
    answer, = analysis_table(view, "intervals")["rows"]
    assert answer["definition"] == question["definition"]
    assert answer["definition_display"] == figure["quantity_definition"] and answer["calculation_display"] == "a"
    assert figure["optimum_value"] == optimum and [row["x"] for row in figure["rows"]] == profile["x"]
    assert figure["inference_scope"] == question["scope"]
    assert "Saved outer enclosure" in figure["scope"]
    assert question["scope"]["meaning"] in answer["condition_summary"]
    assert figure["inference_contexts"][0]["scope"] == question["scope"]
    assert question["scope"]["meaning"] in figure["inference_summary"][0]
    root = ET.fromstring(render_figure(figure, "full-precision.csv", "same-sha", width=400))
    texts = "".join(node.get("data-text", "") for node in root.iter())
    saved_context = json.loads(root.find("{http://www.w3.org/2000/svg}metadata").text)
    assert saved_context["inference_contexts"][0]["scope"] == question["scope"]
    assert question["scope"]["meaning"] in root.find("{http://www.w3.org/2000/svg}desc").text
    assert "初期勾配" in texts and "dF/dx" not in texts
    assert "80%条件付き" not in texts
    assert result == original


def test_requested_quantities_retain_each_missing_answer_without_inventing_a_status(tmp_path):
    result = {"request": {"kind": "quantity", "ids": ["line"], "quantities": {
        "given": {"definition": {"expression": "a"}, "unit": "m"},
        "missing": {"definition": {"expression": "b"}, "unit": "m"}}},
        "results": [{"id": "line", "outcome": "partial", "reason": "Saved worker stopped before the second quantity",
                     "quantities": [{"quantity_id": "given", "definition": {"expression": "a"},
                                     "value": 2.5, "valid": True, "unit": "m", "status": "computed"}]}]}
    result["answers"] = evaluation_answers(result, {"line": {}})
    original = deepcopy(result)
    schema = {"variables": [{"id": "x0", "column": "x", "unit": "1"}], "target": {"column": "y", "unit": "m"}}
    card = _declaration_card("line", parse_expression("a*x0 + b", schema["variables"], parameters={
        "a": {"value": 2.5, "trainable": True, "unit": "m"}, "b": {"value": 0., "trainable": True, "unit": "m"}}),
        schema, method="manual", origin="Saved partially completed quantity request")
    view = project_report_view(independent(result, candidates=[card]))
    table = analysis_table(view, "quantity_values")
    given, missing = table["rows"]
    assert given["value"] == 2.5 and given["answer_available"] is True
    assert missing["quantity_id"] == "missing" and missing["definition_display"] == "b"
    assert missing["answer_available"] is False and missing.get("status") is None
    assert missing["answer_reason"] == result["results"][0]["reason"] and missing["value_display"] == "回答記録なし"
    out = export_output_data(view, output_dir=tmp_path / "requested", figures=False, include_html=False)
    with (out / "tables" / (table["id"] + ".csv")).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[1]["answer_available"] == "False" and rows[1]["answer_reason"] == missing["answer_reason"]
    assert [row["saved_answer_id"] for row in rows] == [answer["id"] for answer in result["answers"]]
    assert result == original


def test_response_purpose_uses_saved_pair_answers_and_folds_absolute_prediction_scores():
    saved = {"pairs": [["a", "b"], ["c", "d"]], "unit": "m", "max_rmse": .1,
             "n_pairs": 2, "n_valid_pairs": 2, "n_observations": 4,
             "observed_difference": [2., 2.], "predicted_difference": [2., 2.], "valid": [True, True],
             "metrics": {"rmse": 0., "mae": 0.}, "scope": "Two paired changes only", "data_role": "selection", "request_sha256": "frozen-pair-request"}
    card = {"id": "offset", "method": "manual", "response_validation": saved,
            "selection": {"rmse": 1000., "mae": 1000.}, "complexity": {"nodes": 5},
            "constraint_application": {"native_declaration": "not established; do not infer enforcement from a common pass"}}
    raw = independent({}, kind="observation_comparison", candidates=[card, {
        "id": "unrequested-fit", "role": "analysis_fit", "parent_id": "offset", "method": "Train fit"}])
    raw.update(purpose="response_comparison", selection_rows=4, display_ids=[], audit={
        "partition": "Final", "history": "known_exposed", "role": "Post-selection descriptive audit",
        "rows": {"offset": {"target_metrics": {"rmse": 1000.}, "coverage": 1.}}})
    before = deepcopy(raw)
    view = project_report_view(raw)
    assert view["reading_order"][0] == "response_answers" and "observation_summary" not in view["reading_order"]
    assert "observation_audit" in view["reading_order"]
    assert "絶対水準" in next(s for s in view["sections"] if s["id"] == "observation_audit")["title"]
    assert "応答差とは別" in next(s for s in view["sections"] if s["id"] == "observation_audit")["title"]
    audit = tables(view)["audit_metrics"]
    assert audit["role"] == "answer"
    assert {"history", "role"}.issubset(audit["primary_columns"])
    assert [(row["partition"], row["history"], row["role"], row["rmse"]) for row in audit["rows"]] == [
        ("Final", "known_exposed", "Post-selection descriptive audit", 1000.)]
    assert tables(view)["observation_summary"]["role"] == "evidence"
    answer, = tables(view)["response_answers"]["rows"]
    assert answer["subject_id"] == "offset"
    assert answer["rmse"] == 0. and answer["max_rmse"] == .1 and answer["scope"] == saved["scope"]
    assert answer["use_status"] is None
    rows = tables(view)["response_observation_pairs"]["rows"]
    assert [(r["first_sample"], r["second_sample"], r["observed_difference"], r["predicted_difference"], r["valid"]) for r in rows] == [
        ("a", "b", 2., 2., True), ("c", "d", 2., 2., True)]
    assert tables(view)["observation_summary"]["rows"][0]["rmse"] == 1000.
    [response] = [figure for figure in view["plots"]["figures"] if figure.get("evaluation_quantity") == "paired_response_change"]
    assert response["kind"] == "observed_prediction" and response["reference"] == "identity" and not response["supplementary"]
    assert [(row["x"], row["y"], row["valid"], row["first_sample"], row["second_sample"]) for row in response["rows"]] == [
        (2., 2., True, "a", "b"), (2., 2., True, "c", "d")]
    assert response["response_metrics"] == saved["metrics"] and response["request_sha256"] == saved["request_sha256"]
    assert "second - first" in response["x_label"] and "Predicted change" in response["y_label"]
    assert response["response_scope"] == saved["scope"] and response["response_metrics"]["rmse"] == 0.
    [item] = next(section for section in view["sections"] if section["id"] == "response_answers")["answer_items"]
    assert {ref["table_id"] for ref in item["answer_refs"]} == {"response_answers", "response_observation_pairs"}
    assert response["id"] in item["figure_ids"]
    [native_reason] = [row for row in tables(view)["subject_conditions"]["rows"] if row.get("application_stage") == "native_capability"]
    assert native_reason["actual_application"] is None and native_reason["owner_status"] == "not_established"
    assert native_reason["text"] == native_reason["owner_reason"] == card["constraint_application"]["native_declaration"]
    assert raw == before


def test_conditions_catalog_keeps_inherited_hard_separate_from_public_execution_guard():
    import numpy as np
    from ml_platform_symbolic.engines.base import constraint_activity
    from ml_platform_symbolic.hypotheses import Prediction
    from ml_platform_symbolic.profile_evidence import observed_search_application

    schema = {"variables": [{"id": "x0", "column": "x", "unit": "1", "domain": [0, 2]}], "target": {"column": "y", "unit": "1"},
              "execution_domain": {"kind": "box", "columns": ["x"], "bounds": [[.25, 1.25]]}}
    equation = parse_expression("x0 + 1", schema["variables"], trainable=False)
    equation["guards"] = [{"expression": {"op": "sub", "args": [{"var": "x0"}, {"const": 1}]}, "relation": "nonzero", "lower": 0}]
    card = _declaration_card("line", equation, schema, method="manual", origin="declared")
    card["record"] = Prediction.bind({"id": "line", "kind": "explicit", "equation": equation,
        "source": {"metadata": {"inherited_constraint_applications": [{
            "kind": "postcheck only; not native search enforcement",
            "condition_coordinates": {"coordinates": "canonical source inputs", "input_units": {"x": "1"}, "response_unit": "1"},
            "discovery_constraints": {"response_bounds": [0, None], "points": [{"x": 1}], "enforcement": "hard"}}]}}}, schema).record
    card["subject"] = deepcopy(card["record"]["subject"])
    requested = {"require_units": True, "max_nodes": 9, "response_bounds": [0, None], "points": [{"x": 1}], "enforcement": "hard"}
    native = _declaration_card("searched", equation, schema, method="native", origin="saved native search")
    native["record"] = Prediction.bind({"id": "searched", "kind": "explicit", "equation": equation,
        "source_constraints": requested}, schema).record
    plan = {"units": "structural unit check before fitting",
            "response_enforcement": {"requested": "hard", "effective": "hard"}}
    execution = constraint_activity("direct", 2, unit="bounded joint Train coefficient fit",
                                    stage="coefficient_optimization", source="fixture counter")
    application = observed_search_application(plan, {
        "native_execution_status": "completed", "constraint_activity": {"required_responses": execution}})
    native["constraint_application"] = {"requested": requested, "search_conditions_match": True,
        "search_plan": plan, "search_application": application,
        "search_requirements_ref": {"requirements_sha256": "original-request"},
        "native_declaration": {"response_bounds": "supports constrained coefficient fitting"},
        "evaluation": [{"name": "domain_prediction_validity", "status": "pass", "method": "finite domain points"},
                       {"name": "search_response_activity", "stage": "search_evidence", "status": "pass"}]}
    view = project_report_view(independent({}, candidates=[card, native]))
    subject = next(card for card in view["subjects"] if card["id"] == "line")
    assert subject["guard_coordinates"] == "public" and "x_work" not in subject["guard_summary"]
    assert "!= 0" in subject["guard_summary"]
    rows = tables(view)["subject_conditions"]["rows"]
    inherited = next(r for r in rows if r.get("condition_origin") == "継承した元宣言")
    assert inherited["inputs"] == {"x": 1} and inherited["bounds"] == [0, None]
    assert inherited["enforcement"] == "hard" and inherited["quantity_unit"] == inherited["input_unit:x"] == "1"
    assert inherited["coordinate_scope"] == "canonical source inputs" and inherited["owner_status"] is None
    assert inherited["actual_application"] == "postcheck only; not native search enforcement"
    native_conditions = [row for row in rows if row["subject_id"] == "searched"]
    source_condition = next(row for row in native_conditions if row.get("condition_kind") == "応答値の宣言条件")
    assert source_condition["application_stage"] == "source_request" and source_condition["search_application"] == native["constraint_application"]["search_application"]
    assert "postcheck only" not in source_condition["actual_application"]
    observed = {row["quantity"]: row for row in native_conditions if row.get("application_stage") == "search"}
    assert "bounded joint Train coefficient fit" in observed["response_enforcement"]["actual_application"]
    assert observed["response_enforcement"]["source_requirements_ref"] == {"requirements_sha256": "original-request"}
    assert observed["native_execution_status"]["text"] == "completed"
    assert observed["native_execution_status"]["actual_application"] is None
    planned_units = next(row for row in native_conditions
                         if row.get("application_stage") == "search_plan" and row.get("quantity") == "units")
    assert planned_units["actual_application"] is None
    assert any(row.get("application_stage") == "postcheck" and row["owner_status"] == "pass" for row in native_conditions)
    assert [row["quantity"] for row in native_conditions if row.get("application_stage") == "search_evidence"] == ["search_response_activity"]
    assert any(row.get("application_stage") == "native_capability" and row["actual_application"] is None for row in native_conditions)
    model = next(model for model in view["plots"]["models"] if model["candidate_id"] == "line")
    assert model["conditions"] == subject["conditions"] and model["condition_ids"] == subject["condition_ids"]
    assert model["input_domains"][0]["domain"] == schema["variables"][0].get("domain")
    assert model["input_domain_coordinates"] == "canonical source inputs before input geometry"
    assert "x [1]" in model["input_domain_summary"] and "[0, 2]" in model["input_domain_summary"]
    native["constraint_application"]["search_conditions_match"] = False
    changed_view = project_report_view(independent({}, candidates=[native]))
    changed_conditions = tables(changed_view)["subject_conditions"]["rows"]
    declaration_row = next(row for row in changed_conditions if row.get("condition_kind") == "応答値の宣言条件")
    assert declaration_row["search_application"] is None
    assert model["execution_domain"] == schema["execution_domain"]
    assert model["execution_domain_label"] == "式の入力域（計算座標）" and "[0.25, 1.25]" in model["execution_domain_summary"]
    assert "input_geometry" not in model["execution_domain_summary"] and model["execution_domain_relation"] == "separate"
    assert "x [1]" in model["execution_domain_summary"]
    assert model["execution_domain_coordinates"] == "frozen working input coordinates after input geometry"
    frozen = Prediction.bind(card["record"], card["record"]["applicable_schema"])
    _, mask = frozen.evaluate_working(np.array([[.1], [.5], [1.]]))
    assert mask.tolist() == [False, True, False], "Execution bounds reject .1; the original guard independently rejects 1"


@pytest.mark.parametrize("declaration_unavailable", [False, True])
def test_uncomputed_nested_mathematics_keeps_each_requested_item_and_the_original_reason(declaration_unavailable):
    reason = "formula representation unavailable" if declaration_unavailable else "dependency unavailable"
    result = {"request": {"kind": "interpretation", "ids": ["line"], "math": {
        "properties": [{"id": "positive", "kind": "sign", "relation": "nonnegative"}],
        "quantities": {"slope": {"definition": {"expression": "a"}, "unit": "1"}},
        "compare": [{"subject": "rival"}]}},
        "results": [{"id": "line", "outcome": "failed", "reason": "dependency unavailable"}]}
    if declaration_unavailable:
        result["results"][0]["math"] = {"outcome": "unavailable", "reason": reason}
    result["answers"] = saved_answers(result, answer_requests({"variables": []}, result["request"]), [{"id": "line"}])
    view = project_report_view(independent(result, candidates=[{"id": "line"}, {"id": "rival"}]))
    rows = analysis_table(view, "unanswered")["rows"]
    assert {row["request_item"] for row in rows} == {"math/properties/0", "math/quantities/slope", "math/compare/0"}
    assert all(row["subject_id"] == "line" and row["answer_reason"] == reason for row in rows)
    assert all(row["answer_available"] is False and "status" not in row for row in rows)
    section = next(section for section in view["sections"] if section["request_kind"] == "interpretation")
    assert section["id"] in view["reading_order"] and section["answer_items"]
    assert "応答" not in section["title"]


def test_default_response_declarations_do_not_become_unknown_input_conditions():
    from ml_platform_symbolic.report_data import _admissibility_condition_rows

    default = {"response_bounds": [None, None], "probes": [], "checks": [], "response_enforcement": "hard"}
    assert _admissibility_condition_rows({"status": "proved", "conditions": [default], "target_support": [None, None]}, {}) == []
    meaningful = {**default, "response_bounds": [0, None]}
    rows = _admissibility_condition_rows({"conditions": [meaningful]}, {})
    assert len(rows) == 1 and rows[0]["bounds"] == [0, None] and rows[0]["enforcement"] == "hard"
    rows = _admissibility_condition_rows({"status": "unknown", "reason": "normalization retained",
        "coefficient_bounds": {"a": [-1, 1]}, "coefficient_units": {"a": None},
        "normalization_groups": {"original-group": {"names": ["a", "b"], "norm": 1, "native_norm": 9}}}, {})
    assert rows[0]["quantity_unit"] == "不明"
    group = next(row for row in rows if row["condition_kind"] == "係数正規化の宣言")
    assert group["quantity"] == "original-group" and group["norm"] == 1 and group["native_norm"] == 9


def test_display_storage_preserves_complete_equations_and_independent_coefficient_states():
    import math

    from ml_platform_symbolic.report_data import _storage_key, pack_report_view, resolve_report_view

    schema = {"variables": [{"id": "x0", "column": "length", "unit": "m"}], "target": {"column": "force", "unit": "N"}}
    equation = parse_expression("a*x0", schema["variables"], trainable=False, parameters={
        "a": {"value": -0.0, "trainable": True, "unit": "N/m", "bounds": [-1, 1]}})
    equation["guards"] = [{"expression": {"var": "x0"}, "relation": "nonzero", "lower": 0}]
    cards = [_declaration_card(name, deepcopy(equation), schema, method="manual", origin="declared") for name in ("left", "right")]
    evidence = {"prediction_scatter": [{"sample_id": "first", "observed": 0, "predicted": -0.0, "valid": True},
                                        {"sample_id": "invalid", "observed": None, "valid": False}],
                "residual_scatter": [{"sample_id": "first", "residual": -0.0, "inputs": {"length": 1.0}}]}
    view = project_report_view(independent(evidence, candidates=cards))
    packed = pack_report_view(view)
    assert len(packed["equation_display"]["parameters"]) < sum(
        len(card["equation_output"]["parameters"]) + len(card["equation_output"]["readable"]["symbols"]) for card in cards)
    restored = resolve_report_view(json.loads(json.dumps(packed, allow_nan=False)))
    assert _storage_key(restored) == _storage_key(view)
    left, right = restored["subjects"]
    parameter = left["equation_output"]["parameters"][0]
    assert math.copysign(1, parameter["value"]) == -1
    parameter["bounds"][0] = -7
    assert right["equation_output"]["parameters"][0]["bounds"][0] == -1
    symbol = next(row for row in left["equation_output"]["readable"]["symbols"] if row["kind"] == "parameter")
    symbol["bounds"][0] = -9
    assert parameter["bounds"][0] == -7
    assert next(row for row in right["equation_output"]["readable"]["symbols"] if row["kind"] == "parameter")["bounds"][0] == -1
    saved = restored["attachments"][0]["result"]["prediction_scatter"]
    assert type(saved[0]["observed"]) is int and saved[0]["valid"] is True
    assert math.copysign(1, saved[0]["predicted"]) == -1
    assert saved[1]["observed"] is None and "predicted" not in saved[1]
    broken = deepcopy(packed)
    broken["subjects"][0]["equation_output"]["parameters_refs"][0] = 10**9
    with pytest.raises(ValueError, match="display parameters reference"):
        resolve_report_view(broken)


def test_request_snapshot_reuses_only_its_exact_frozen_state_and_rejects_changed_owner():
    from ml_platform_symbolic.hypotheses import Prediction
    from ml_platform_symbolic.report_data import _storage_key, pack_report_view, resolve_report_view

    schema = {"variables": [{"id": "x0", "column": "x", "unit": "1"}], "target": {"column": "y", "unit": "1"}}
    equation = parse_expression("a*x0", schema["variables"], trainable=False, parameters={"a": {"value": 2., "trainable": True, "unit": "1"}})
    record = Prediction.bind({"id": "law", "kind": "explicit", "equation": equation,
                              "origin": {"kind": "declaration", "native_evidence": {"all_original_outputs": [1, 2, 3]}}}, schema).record
    card = _declaration_card("law", equation, schema, method="manual", origin="declared")
    card["record"] = record
    changed = deepcopy(record)
    changed["equation"]["parameters"]["a"]["value"] = 3.
    view = project_report_view(independent({"request_subjects": {"law": deepcopy(record)}}, candidates=[card]))
    view["attachments"].append({"id": "changed_state", "result": {"request_subjects": {"law": changed}}})
    packed = pack_report_view(view)
    exact = packed["attachments"][0]
    assert "request_subjects" not in exact["result"] and exact["request_subject_refs"]["law"]["record_index"] == 0
    assert packed["attachments"][-1]["result"]["request_subjects"]["law"]["equation"]["parameters"]["a"]["value"] == 3.
    restored = resolve_report_view(json.loads(json.dumps(packed, allow_nan=False)))
    assert _storage_key(restored) == _storage_key(view)
    restored["attachments"][0]["result"]["request_subjects"]["law"]["equation"]["parameters"]["a"]["value"] = 7.
    assert restored["hypotheses"]["records"][0]["record"]["equation"]["parameters"]["a"]["value"] == 2.
    broken = deepcopy(packed)
    broken["attachments"][0]["request_subject_refs"]["law"]["record_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="subject state differs"):
        resolve_report_view(broken)


def test_normal_media_references_resolve_from_their_actual_saved_owner(tmp_path, monkeypatch):
    from ml_platform_symbolic import report_storage
    from ml_platform_symbolic.data import digest, value_digest

    monkeypatch.setattr(report_storage, "INLINE_BYTES", 400)
    monkeypatch.setattr(report_storage, "REPORT_BLOCK_BYTES", 512)
    schema = {"variables": [{"id": "x0", "column": "x", "unit": "1"}], "target": {"column": "y", "unit": "1"}}
    card = _declaration_card("law", parse_expression("x0+1", schema["variables"], trainable=False), schema,
                             method="manual", origin="declared")
    card["source"].update(status="completed", wall_seconds=1.25,
        rejected_exports=[{"stage": "native_check", "value": -0.0, "unchanged": True}],
        profile_evidence={"native_train_loss": -0.0, "signed_reference_values": [float(i) / 7 for i in range(160)]},
        source_complexity_budget={"max_nodes": 9, "families": [{"included": False}]})
    view = project_report_view(independent({}, candidates=[card]))
    output = export_output_data(view, output_dir=tmp_path / "normal", figures=False, include_html=False)
    loaded = load_report_view(output)
    [equation] = read_json(output / "metadata/equations.json")
    assert "readable" not in equation and equation["public_text"] == view["subjects"][0]["equation_output"]["public_text"]
    readable_ref = equation["readable_ref"]
    assert readable_ref["reader"] == "load_report_view"
    assert digest(output / readable_ref["artifact"]) == readable_ref["sha256"]
    value = loaded
    for step in readable_ref["view_path"]:
        value = value[step]
    assert value_digest(value) == readable_ref["value_sha256"]
    with (output / "tables/parts.csv").open(encoding="utf-8", newline="") as stream:
        parts = list(csv.DictReader(stream))
    assert len(parts) == len(value["parts"])
    assert [json.loads(part["equation"]) for part in parts] == [part["equation"] for part in value["parts"]]
    with (output / "tables/execution_states.csv").open(encoding="utf-8", newline="") as stream:
        [row] = list(csv.DictReader(stream))
    assert row["status"] == "completed" and float(row["wall_seconds"]) == 1.25
    for field in ("rejected_exports", "profile_evidence", "source_complexity_budget"):
        reference = json.loads(row[field])
        assert reference["reader"] == "read_report_document" and digest(output / reference["artifact"]) == reference["sha256"]
        value = read_report_document(output / reference["artifact"], path=reference["path"])
        assert value_digest(value) == reference["value_sha256"] == value_digest(card["source"][field])
    text = (output / "metadata/execution_states.txt").read_text(encoding="utf-8")
    assert "value_sha256" in text and "metadata/report.json" in text


def test_named_read_verifies_only_its_transitive_report_evidence(tmp_path, monkeypatch):
    from ml_platform_symbolic import read_report_evidence, report_storage, verify_report
    from ml_platform_symbolic.data import digest, write_json
    from ml_platform_symbolic.hypotheses import Prediction

    from ml_platform_symbolic import report_pages
    monkeypatch.setattr(report_pages, "PAGE_BYTES", 450)
    monkeypatch.setattr(report_storage, "INLINE_BYTES", 256)
    schema = {"variables": [{"id": "x0", "column": "x", "unit": "1"}], "target": {"column": "y", "unit": "1"}}
    cards = []
    for i, identifier in enumerate(("observed", "other"), 1):
        equation = parse_expression(f"{i}*x0+1", schema["variables"], trainable=False)
        card = _declaration_card(identifier, equation, schema, method="manual", origin="declared")
        budget = {"max_nodes": i + 3, "families": []}
        card["source"]["source_complexity_budget"] = budget
        card["equation_output"]["semantic_notes"] = [identifier * 120]
        card["record"] = Prediction.bind({"id": identifier, "kind": "explicit", "equation": equation,
            "origin": {"kind": "declaration", "summary": {"source_complexity_budget": budget},
                       "native_evidence": {"original": identifier * 150}}}, schema).record
        cards.append(card)
    view = project_report_view(independent({}, candidates=cards))
    for identifier in ("observed", "other"):
        for suffix in ("", "_details"):
            view["sections"][0]["tables"].append({"id": identifier + suffix, "title": identifier, "role": "evidence",
                "columns": [{"key": "value", "label": "Value"}], "rows": [{"value": identifier * 80}]})
    output = export_output_data(view, output_dir=tmp_path / "published", figures=False, include_html=False)
    full = load_report_view(output)
    assert verify_report(output)["integrity_scope"] == "complete_inventory_bytes"
    expected = read_report_evidence(output, subjects=["observed"], tables=["observed"])
    assert expected["subjects"]["observed"] == full["subjects"][0]
    assert expected["tables"]["observed"] == tables(full)["observed"]
    assert expected["subjects"]["observed"]["source"]["source_complexity_budget"]["max_nodes"] == 4
    assert expected["tables"]["observed"]["rows"] == [{"value": "observed" * 80}]

    # A named read authenticates only the reached index pages. The media catalogue
    # and an unrelated leaf can be unavailable even when the named evidence is intact.
    media = output / report_storage.MEDIA_NAME
    moved = media.rename(tmp_path / "media.json")
    assert read_report_evidence(output, subjects=["observed"], tables=["observed"]) == expected
    with pytest.raises(ValueError, match="missing"):
        verify_report(output)
    moved.rename(media)
    opened = set()
    read_page = report_pages.ReportPages._read
    def track(self, ref):
        opened.add(ref)
        return read_page(self, ref)
    with monkeypatch.context() as patch:
        patch.setattr(report_pages.ReportPages, "_read", track)
        read_report_evidence(output, subjects=["observed"], tables=["observed"])
        selected_pages = opened.copy()
        opened.clear()
        read_report_evidence(output, subjects=["other"], tables=["other"])
    extra = opened - selected_pages
    assert extra
    offset = next(iter(extra))[0]
    with (output / report_pages.PAGE_FILE).open("r+b") as stream:
        stream.seek(offset)
        original = stream.read(1)
        stream.seek(offset)
        stream.write(bytes([original[0] ^ 1]))
    assert read_report_evidence(output, subjects=["observed"], tables=["observed"]) == expected
    with pytest.raises(ValueError, match="artifact changed"):
        read_report_evidence(output, subjects=["other"], tables=["other"])
    with pytest.raises(ValueError, match="artifact changed"):
        verify_report(output)
    with (output / report_pages.PAGE_FILE).open("r+b") as stream:
        stream.seek(offset)
        stream.write(original)

    packed = read_report_document(output)
    stale = deepcopy(packed)
    stale["hypotheses"]["records"][0]["record"]["equation"]["ast"] = {"const": 99}
    rehashed = tmp_path / "rehashed"
    rehashed.mkdir()
    hashes = {}
    report_path = report_storage.write_report_document(rehashed, stale, file_hashes=hashes)
    hashes[report_storage.REPORT_NAME] = digest(report_path)
    report_storage.write_inventory(rehashed, {"layout_version": report_storage.OUTPUT_LAYOUT, "files": hashes})
    assert verify_report(rehashed)["integrity_scope"] == "complete_inventory_bytes"
    with pytest.raises(ValueError, match="Independent hypothesis state checksum differs"):
        read_report_evidence(rehashed, subjects=["observed"])
    # Even after rehashing the metadata, a range outside its scientific pack is invalid.
    from ml_platform_symbolic.report_pages import PAGE_FILE, ReportPages, write_pages
    header = read_json(report_path)
    entries = dict(ReportPages(rehashed, header["pages"], report_storage.REPORT_INDEX_BYTES, complete=True).entries())
    one = next(value for name, value in entries.items() if json.loads(name)[0] == "value" and value[0] == "parts")
    one[1][0]["offset"] = report_storage.REPORT_BLOCK_BYTES
    header["pages"] = write_pages(rehashed, entries, report_storage.REPORT_INDEX_BYTES)
    write_json(report_path, header)
    hashes[report_storage.REPORT_NAME] = digest(report_path)
    hashes[PAGE_FILE] = digest(rehashed / PAGE_FILE)
    report_storage.write_inventory(rehashed, {"layout_version": report_storage.OUTPUT_LAYOUT, "files": hashes})
    with pytest.raises(ValueError, match="Invalid saved report evidence block"):
        verify_report(rehashed)

    other_display = packed["subjects"][1]["equation_output"]["display_fields"]["semantic_notes"]
    owners = report_storage.ReportDocument(*report_storage._report_inventory(output)).owners
    other_context = packed["hypotheses"]["records"][1]["context"]
    shared = packed["shared_table_values"].index("other" * 80)
    unrelated = [("hypotheses", "contexts", other_context), ("equation_display", "texts", other_display),
                 ("shared_table_values", shared), ("subjects", 1)]

    def damage_owner(path):
        _damage_report_part(output, owners[path][-1])

    for path in unrelated:
        damage_owner(path)
    assert read_report_evidence(output, subjects=["observed"], tables=["observed"]) == expected
    with pytest.raises(ValueError, match="artifact changed"):
        verify_report(output)
    with pytest.raises(ValueError, match="artifact changed"):
        load_report_view(output)
    damage_owner(("shared_table_values", packed["shared_table_values"].index("observed" * 80)))
    with pytest.raises(ValueError, match="artifact changed"):
        read_report_evidence(output, tables=["observed"])


def _damage_report_part(directory, part):
    from ml_platform_symbolic.report_storage import _block_name

    path = directory / _block_name(part["pack"])
    with path.open("r+b") as stream:
        stream.seek(part["offset"])
        first = stream.read(1)
        stream.seek(part["offset"])
        stream.write(bytes([first[0] ^ 1]))


def test_named_answer_reads_only_requested_physical_blocks_inside_a_table(tmp_path, monkeypatch):
    from ml_platform_symbolic import analyze_formula, read_report_evidence, report_storage, verify_report

    run = analyze_formula({
        "id": "law", "expression": "x", "parameters": {},
        "schema": {"variables": [{"id": "x0", "column": "x", "unit": "1"}], "target": {"column": "y", "unit": "1"}},
        "options": {"paths": [{"id": "path", "at": {"x": 0}, "direction": {"x": 1}, "steps": [0, 1], "path_unit": "1"}]},
    }, run_dir=tmp_path / "formula")
    view = load_report_view(run)
    section = next(section for section in view["sections"] if section["answer_items"])
    answer = section["answer_items"][0]
    rows = [{"sample_id": str(i), "value": None if i == 512 else float(i)} for i in range(1025)]
    section["tables"].append({"id": "many-rows", "title": "Saved observations", "role": "evidence",
                              "columns": [{"key": "sample_id", "label": "Observation"}], "rows": rows})
    answer["detail_refs"].append({"table_id": "many-rows", "row_indices": [512]})
    output = export_output_data(view, output_dir=tmp_path / "output", figures=False, include_html=False)
    storage = report_storage.ReportDocument(*report_storage._report_inventory(output))
    path = tuple(storage.index["tables"]["many-rows"])
    chunks = {owner[-1]: parts for owner, parts in storage.owners.items()
              if owner[:-1] == (*path, "row_storage", "chunks")}
    assert set(chunks) == {0, 1, 2}
    assert read_report_evidence(output, tables=["many-rows"])["tables"]["many-rows"]["rows"] == rows

    read_part = report_storage.ReportDocument._read_part
    opened = set()

    def record(self, part):
        opened.add(part["sha256"])
        return read_part(self, part)

    with monkeypatch.context() as patch:
        patch.setattr(report_storage.ReportDocument, "_read_part", record)
        focused = read_report_evidence(output, answers=[answer["id"]])
    assert focused["tables"]["many-rows"]["row_indices"] == [512]
    assert focused["tables"]["many-rows"]["rows"] == [rows[512]]
    assert {part["sha256"] for part in chunks[1]} <= opened
    assert not opened.intersection(part["sha256"] for part in chunks[0] + chunks[2])

    _damage_report_part(output, chunks[0][0])
    assert read_report_evidence(output, answers=[answer["id"]]) == focused
    with pytest.raises(ValueError, match="artifact changed"):
        verify_report(output)
    _damage_report_part(output, chunks[1][0])
    with pytest.raises(ValueError, match="artifact changed"):
        read_report_evidence(output, answers=[answer["id"]])


@pytest.mark.parametrize("saved", [False, True])
def test_requested_interpretation_path_keeps_its_saved_answer_or_failure(saved):
    from ml_platform_symbolic.equation_evaluation.backends.interpretation import saved_answers

    path = {"id": "response", "at": {"x": 0}, "direction": {"x": 1}, "steps": [0, 1], "path_unit": "1"}
    row = {"id": "line", "outcome": "ok" if saved else "unavailable", "reason": None if saved else "X-only prediction unavailable"}
    if saved:
        row["paths"] = [{**path, "source_columns": ["x"], "source_points": [[0], [1]], "prediction": [0, None], "valid": [True, False],
                         "invalid_reason": [None, "original guard excludes point"], "unit": "1"}]
    result = {"result_kind": "interpretation.readout/v3", "request": {"kind": "interpretation", "ids": ["line"], "paths": [path]},
              "results": [row]}
    result["answers"] = saved_answers(result, [{"kind": "path_execution", "request_item": "paths/0", "request": path}], [{"id": "line"}])
    original = deepcopy(result)
    view = project_report_view(independent(result, candidates=[{"id": "line", "method": "manual"}]))
    section = next(section for section in view["sections"] if section["request_kind"] == "interpretation")
    assert section["id"] in view["reading_order"] and "応答" in section["title"]
    answer = next(table for table in section["tables"] if table["role"] == "answer")
    if saved:
        assert [item["prediction"] for item in answer["rows"]] == [0, None]
        assert [item["valid"] for item in answer["rows"]] == [True, False]
        assert answer["rows"][1]["reason"] == row["paths"][0]["invalid_reason"][1]
    else:
        assert answer["rows"][0]["answer_available"] is True
        assert answer["rows"][0]["answer_status"] == "unavailable"
        assert answer["rows"][0]["answer_reason"] == row["reason"]
    assert result == original
