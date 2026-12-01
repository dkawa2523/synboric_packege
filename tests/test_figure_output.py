"""Publication and exact provenance of frozen method and pair figures."""

import csv
import hashlib
import io
import json
import xml.etree.ElementTree as ET
from collections import defaultdict

import pytest
from ml_platform_symbolic import compare_equations, create_study, evaluate_equations, export_outputs, read_report_evidence
from ml_platform_symbolic.data import digest, read_json
from ml_platform_symbolic.figure_equations import equation_lines
from ml_platform_symbolic.figure_output import _figure_csv_digest, write_figures
from ml_platform_symbolic.report_storage import OUTPUT_LAYOUT
from ml_platform_symbolic.reporting import load_report_view, render_report

from current_flow import study_flow


def test_report_glyph_atlas_keeps_labels_across_figure_row_batches():
    from ml_platform_symbolic.figure_render import call_renderer, glyph_atlas

    figures = [{"title": "Pressure", "rows": [{"series": "Trial", "observed": i} for i in range(5000)]
                + [{"cell_label": "圧力"}]}, {"title": "屈折", "rows": []}]
    combined = call_renderer({"operation": "glyphs", "figures": figures})
    assert set(glyph_atlas(iter(figures))["glyphs"]) == set(combined)


def embedded_report(html):
    """Resolve the actual data-only HTML assets through the public codec."""
    import base64
    import gzip
    import re

    from ml_platform_symbolic.math_render import materialize_math_asset
    from ml_platform_symbolic.report_data import resolve_report_view

    elements = {name: json.loads(value) for name, value in re.findall(
        r'<script id="([^"]+)" type="application/json">(.*?)</script>', html, re.S)}
    elements.update({name: json.loads(gzip.decompress(base64.b64decode(value, validate=True)))
                     for name, value in re.findall(
                         r'<script id="([^"]+)" type="application/octet-stream" data-saved-encoding="gzip">(.*?)</script>',
                         html, re.S)})
    view = elements["report-data"]
    math = view.pop("math_assets")
    glyphs = elements[view.pop("math_glyphs_element")]

    def restore(value):
        if isinstance(value, dict):
            if set(value) == {"embedded_element"}:
                return elements[value["embedded_element"]]
            result = {}
            for key, item in value.items():
                if key in {"symbolic_asset_ids", "approximate_asset_ids"}:
                    result[key.removesuffix("_asset_ids") + "_svg"] = [materialize_math_asset(elements[math[name]], glyphs, name) for name in item]
                else:
                    result[key] = restore(item)
            return result
        return [restore(item) for item in value] if isinstance(value, list) else value

    return resolve_report_view(restore(view))


def test_declared_regions_and_derivatives_publish_linked_panels(synthetic_problem, tmp_path):
    synthetic_problem["search"]["engines"] = []
    study = create_study({"problem": synthetic_problem, "question": "Separate two responses on shared points",
                          "sources": [{"manual": {"id": key, "expression": formula}}
                                      for key, formula in (("linear", "x+x"), ("quadratic", "x*x"))]},
                         run_dir=tmp_path / "study")
    ids = ["linear@manual", "quadratic@manual"]
    paths = [{"id": key, "at": {"x": 0}, "direction": {"x": 1}, "steps": steps, "path_unit": "1", "analytic_orders": [1, 2]}
             for key, steps in (("reference", [.8, 1, 1.2]), ("extrapolation", [2, 2.5, 3]))]
    analysis = evaluate_equations(study, {"kind": "interpretation", "ids": ids, "paths": paths,
        "distance": {"domains": [{"kind": "path", "id": path["id"]} for path in paths], "output_scale": {"value": 1, "unit": "1"}}},
        run_dir=tmp_path / "analysis")
    comparison = compare_equations(study, pair_ids=ids, evaluations=[analysis], run_dir=tmp_path / "comparison")
    view = load_report_view(comparison)
    figures = view["plots"]["figures"]
    cohorts = [figure for figure in figures if figure.get("detail_kind", "").startswith("cohort_")]
    assert {figure["detail_kind"] for figure in cohorts} == {"cohort_response", "cohort_partial_1", "cohort_partial_2"}
    assert all(sum(other["panel_group"] == figure["panel_group"] for other in cohorts) == 3 for figure in cohorts)
    assert not any(figure.get("detail_kind") in {"candidate_band", "path", "analytic_partial"} for figure in figures)
    distance = [figure for figure in figures if figure.get("detail_kind") == "distance"]
    assert len(distance) == 2 and distance[0]["color_range"] == distance[1]["color_range"]
    assert all(len(figure["rows"]) == 4 for figure in distance)
    output = export_outputs(comparison, output_dir=tmp_path / "report")
    index = read_json(output / "metadata/output_index.json")["figures"]
    files = [index[figure["id"]]["files"] for figure in distance]
    assert files[0]["panel_png"] == files[1]["panel_png"]
    assert (output / files[0]["panel_png"]).is_file()
    chart = ET.parse(output / files[0]["panel_svg"]).getroot()
    panels = [element for element in chart if element.tag.endswith("}svg")]
    assert len(panels) == 2 and {panel.get("data-source-sha256") for panel in panels} == {
        index[figure["id"]]["csv_sha256"] for figure in distance}
    assert sum(element.get("data-colorbar-label") == "true" for element in chart.iter()) == 1


@pytest.mark.parametrize("with_band", [False, True])
def test_identical_path_coordinates_keep_each_requested_derivative(synthetic_problem, tmp_path, with_band):
    synthetic_problem["search"]["engines"] = []
    ids = ["linear@manual", "quadratic@manual"]
    study = create_study({"problem": synthetic_problem, "sources": [
        {"manual": {"id": "linear", "expression": "x"}}, {"manual": {"id": "quadratic", "expression": "x*x"}}]},
        run_dir=tmp_path / "study")
    path = {"at": {"x": 0}, "direction": {"x": 1}, "steps": [1, 2], "path_unit": "1"}
    analysis = evaluate_equations(study, {"kind": "interpretation", "ids": ids, "candidate_band": with_band,
        "paths": [{**path, "id": "slope", "analytic_orders": [1]}, {**path, "id": "curvature", "analytic_orders": [2]}]},
        run_dir=tmp_path / "analysis")
    comparison = compare_equations(study, pair_ids=ids, evaluations=[analysis], run_dir=tmp_path / "comparison")
    saved = read_json(comparison / "comparison.json")["analysis_comparisons"]
    assert [(row["path_id"], row["analytic_differences"][0]["columns"]) for row in saved] == [
        ("slope", ["x"]), ("curvature", ["x", "x"])]
    result = load_report_view(comparison)
    slopes = [figure for figure in result["plots"]["figures"] if figure.get("detail_kind") in {"cohort_partial_1", "cohort_partial_2"}]
    assert [(figure["detail_kind"], figure["rows"][0]["path_id"]) for figure in slopes] == [
        ("cohort_partial_1", "slope"), ("cohort_partial_2", "curvature")]


def test_physical_consistency_distinguishes_check_strength_and_missing_evidence():
    from ml_platform_symbolic.report_data import _consistency_table

    unit = {"name": "units", "required": True}
    response = {"name": "increasing", "point_origin": "additional_study", "points": [{"x": 1}], "order": 1}
    interval = {"request": {"feature": "x", "interval": [0, 2]}}
    table = _consistency_table({"comparison_subject_ids": ["A", "B"]}, {
        "constraints": [{**unit, "subject_id": "A", "status": "pass"}, {**unit, "subject_id": "B", "status": "unknown"}],
        "response_checks": [{**response, "subject_id": "A", "status": "pass"},
                            {**response, "subject_id": "B", "status": "fail", "n_invalid": 1, "n_violating": 0}],
        "domain_intervals": [{**interval, "subject_id": "A", "status": "safe"}],
    })
    assert [row["status"] for row in table["rows"]] == [
        "Verified", "Unresolved", "Finite check", "Invalid rows", "Proved", "Not evaluated"]
    assert table["rows"][2]["assessments"][0]["condition"]["points"] == response["points"]
    assert table["rows"][4]["assessments"][0]["source_table"] == "domain_intervals"


@pytest.fixture
def comparison(synthetic_problem, tmp_path):
    synthetic_problem["search"].update(engines=["dictionary", "linear"], seeds=[5])
    _, _, study = study_flow(synthetic_problem, tmp_path / "science")
    return compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)


def test_static_method_and_comparison_exports_bind_complete_rows(comparison, tmp_path, monkeypatch):
    frozen = read_json(comparison / "comparison.json")
    output = export_outputs(comparison, output_dir=tmp_path / "view")
    view = load_report_view(output)
    saved_plots = view["plots"]
    index = read_json(output / "metadata/output_index.json")
    assert index["layout_version"] == OUTPUT_LAYOUT
    assert not list((output / "figures").rglob("equation*.png"))
    assert not list((output / "figures").rglob("equation*.svg"))
    assert (output / "equations.txt").is_file()
    assert (output / "tables/equations.csv").is_file()
    assert set(index["figures"]) == {f["id"] for f in saved_plots["figures"]}
    assert all(digest(output / name) == sha for name, sha in index["files"].items())
    plot_sources = [entry for entry in index["tables"] if entry["role"] == "figure_rows"]
    assert plot_sources
    for entry in plot_sources:
        csv_path = entry["files"]["csv"]
        assert set(entry["files"]) == {"csv"}
        assert not (output / "metadata" / (entry["id"] + ".txt")).exists()
        assert any(figure["files"]["csv"] == csv_path and figure["files"]["txt"] in index["files"]
                   for figure in index["figures"].values())
    for entry in index["tables"]:
        if entry["role"] in {"answer", "condition"}:
            assert set(entry["files"]) == {"csv", "txt"}
            assert all(path in index["files"] for path in entry["files"].values())

    embedded = embedded_report((output / "report.html").read_text(encoding="utf-8"))
    assert {key: item["files"] for key, item in embedded["presentation"]["figures"].items()} == {
        key: item["files"] for key, item in index["figures"].items()}
    assert [g["candidate_ids"] for g in saved_plots["method_groups"]] == [
        g["candidate_ids"] for g in frozen["method_groups"]]
    figures_by_id = {figure["id"]: figure for figure in saved_plots["figures"]}
    subject_by_id = {subject["id"]: subject for subject in view["subjects"]}
    embedded_by_id = {subject["id"]: subject for subject in embedded["subjects"]}
    assert len(saved_plots["method_groups"]) == 2
    from ml_platform_symbolic import read_report_evidence
    from ml_platform_symbolic.report_storage import ReportDocument

    group_reads = []
    resolve = ReportDocument._resolve
    def record_group(report, path, *args, **kwargs):
        if path[:2] == ("plots", "method_groups"):
            group_reads.append(path)
        return resolve(report, path, *args, **kwargs)

    first_group = saved_plots["method_groups"][0]
    with monkeypatch.context() as patch:
        patch.setattr(ReportDocument, "_resolve", record_group)
        one = read_report_evidence(output, figures=[first_group["figure_id"]])
    assert group_reads == [("plots", "method_groups", 0)]
    assert one["method_groups"] == [{k: first_group[k] for k in
        ("id", "attempt_id", "method", "seed", "conditions", "condition_sha256", "evaluation") if k in first_group}]
    for group in saved_plots["method_groups"]:
        figure = figures_by_id[group["figure_id"]]
        files = index["figures"][figure["id"]]["files"]
        group_id = figure["method_group_id"]
        assert files["csv"] == f"tables/{group_id}_candidates.csv"
        assert files["svg"].startswith(f"figures/methods/{group_id}/")
        assert "/candidates/" not in files["svg"]
        other_rows = [row for row in figure["rows"] if row["plotted"] and not row["pareto"]]
        assert len(other_rows) == group["n_other_plotted"]
        assert group["n_pareto_plotted"] + group["n_other_plotted"] == group["n_plotted"]
        assert [item["id"] for item in saved_plots["figures"]
                if item.get("method_group_id") == group_id and item["kind"] == "selection_tradeoff"] == [figure["id"]]

    assert saved_plots["comparison"]["subject_ids"] == frozen["display_ids"]
    symbols = saved_plots["equation_symbols"]
    assert symbols == embedded["plots"]["equation_symbols"]
    assert [symbols[identifier] for identifier in frozen["display_ids"]] == list(range(1, len(frozen["display_ids"]) + 1))
    diagnostics = [figure for figure in saved_plots["figures"]
                   if figure["collection"] == "comparison" and figure["kind"] in {"observed_prediction", "residual"}]
    assert len(diagnostics) == 2 * len(frozen["display_ids"])
    for kind in ("observed_prediction", "residual"):
        plotted = [figure for figure in diagnostics if figure["kind"] == kind]
        assert {figure["subject_ids"][0] for figure in plotted} == set(frozen["display_ids"])
        assert all(figure["axis_ranges"] == plotted[0]["axis_ranges"] for figure in plotted)
        assert all(figure["series_order"] == frozen["display_ids"] for figure in plotted)
    pairs = [f for f in saved_plots["figures"] if f["kind"] == "selection_pair_difference"]
    assert [(p["left"], p["right"]) for p in pairs] == [(p["left"], p["right"]) for p in frozen["pairs"]]
    assert all(p["series_order"] == frozen["display_ids"] for p in pairs)
    comparison_positions = set()
    for figure in saved_plots["figures"]:
        reference = index["figures"][figure["id"]]
        files = reference["files"]
        table = output / files["csv"]
        with table.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if binding := reference.get("diagnostic_source"):
            start, count = binding["start"], binding["count"]
            rows = rows[start:start + count]
            assert [row["candidate_id"] for row in rows] == [figure["candidate_id"]] * count
            obs = output / files["observations_csv"]
            assert digest(obs) == binding["observations_sha256"]
            with obs.open(encoding="utf-8", newline="") as stream:
                rows = [{**values, **observed} for values, observed in zip(rows, csv.DictReader(stream), strict=True)]
        assert len(rows) == len(figure["rows"]) == reference["row_count"]
        assert reference["csv_sha256"] == digest(table)
        note = (output / files["txt"]).read_text(encoding="utf-8")
        assert figure["title"] in note and files["csv"] in note
        metadata = (next(item for item in map(json.loads, note.splitlines()) if item["id"] == figure["id"])
                    if binding else json.loads(note[note.index("\n{\n"):]))
        assert {row["id"]: row["figure_symbol"] for row in metadata.get("equation_references", [])} == {
            identifier: f"f{symbols[identifier]}" for identifier in figure["equation_symbols"]}
        assert all(row["public_equation"] == subject_by_id[row["id"]]["equation_output"]["public_text"]
                   for row in metadata.get("equation_references", []))
        if figure["collection"] == "comparison":
            assert files["svg"].startswith("figures/comparison/")
        if figure["kind"] in {"observed_prediction", "residual"}:
            assert len(figure["subject_ids"]) == 1
            assert bool(files.get("svg")) == (figure["subject_ids"][0] in frozen["display_ids"])
            assert [row["sample_id"] for row in rows] == [f"r{i}" for i in range(36, 48)]
            assert files["csv"] == f"tables/{figure['source_table']}.csv"
        elif figure["kind"] == "selection_pair_difference":
            assert files["csv"] == f"tables/figures/{figure['id']}.csv"
        if "svg" not in files:
            continue
        svg = output / files["svg"]
        chart = ET.parse(svg).getroot()
        assert {node.get("data-equation-subject"): node.get("data-equation-symbol")
                for node in chart.iter() if node.get("data-equation-symbol")} == {
            identifier: f"f{number}" for identifier, number in figure["equation_symbols"].items()}
        formula_nodes = [element for element in chart.iter() if element.get("data-chart-equation") is not None]
        if figure["kind"] == "selection_tradeoff" and figure["collection"] == "method":
            assert not formula_nodes
        else:
            assert {node.get("data-chart-equation") for node in formula_nodes} == set(figure["subject_ids"])
            assert all(any(glyph.get("data-mml-node") for glyph in node.iter()) for node in formula_nodes)
            frame = next(element for element in chart.iter() if element.get("data-plot-bottom"))
            key = next(element for element in chart.iter() if element.get("data-equation-key") == "true")
            position = key.get("data-equation-position")
            if figure["collection"] == "comparison":
                comparison_positions.add(position)
            if position == "header":
                top = float(frame.get("data-plot-top"))
                background = key[0]
                assert float(background.get("y")) + float(background.get("height")) < top
                assert all(float(node.get("y")) + float(node.get("height").removesuffix("px")) < top
                           for node in formula_nodes)
            else:
                assert all(float(node.get("y")) > float(frame.get("data-plot-bottom")) for node in formula_nodes)
        if figure["collection"] == "comparison":
            for subject_id in figure["subject_ids"]:
                subject = subject_by_id[subject_id]
                lines = equation_lines(subject)
                nodes = [node for node in formula_nodes if node.get("data-chart-equation") == subject_id]
                assert [node.get("data-equation-line") for node in nodes] == [str(i) for i in range(len(lines))]
                assert all(float(node.get("x")) + float(node.get("width").removesuffix("px")) <= float(chart.get("width"))
                           for node in nodes)
                equation = embedded_by_id[subject_id]["equation_output"]
                if equation.get("parameters"):
                    assert len(equation["readable"]["approximate_svg"]) == len(lines)
        if figure["id"] in {item["id"] for item in diagnostics}:
            assert {element.get("data-math-axis") for element in chart.iter()
                    if element.get("data-math-axis")} == {"x", "y"}
            assert {"x", "y"} <= set(embedded["presentation"]["figures"][figure["id"]]["axis_math"])
        assert (svg.parent / chart.get("data-source-csv")).resolve() == table.resolve()
        assert chart.get("data-source-sha256") == digest(table)
        assert json.loads(chart.get("data-source-row-indices")) == list(range(len(rows)))
        assert (output / files["png"]).read_bytes().startswith(b"\x89PNG")
        plotted_rows = set()
        for point in chart.iter():
            if point.get("data-row") is not None:
                row_index = int(point.get("data-row"))
                plotted_rows.add(row_index)
                row = figure["rows"][row_index]
                assert row["plotted"]
                assert float(point.get("data-x")) == row["x"]
                assert float(point.get("data-y")) == row["y"]
        if figure["collection"] == "method" and figure["kind"] == "selection_tradeoff":
            assert plotted_rows == {i for i, row in enumerate(figure["rows"]) if row["plotted"]}
    assert comparison_positions == {"header", "below"}
    from ml_platform_symbolic.report_storage import write_inventory
    from ml_platform_symbolic.reporting import verify_report
    assert verify_report(output)["diagnostic_bindings_checked"] > 1
    wrong = index["figures"][diagnostics[0]["id"]]["diagnostic_source"]
    wrong["start"] += 1
    write_inventory(output, index)
    with pytest.raises(ValueError, match="Diagnostic figure inventory"):
        verify_report(output)



def test_no_images_and_standalone_report_keep_exact_figure_values(comparison, tmp_path):
    saved = load_report_view(comparison)
    selected = [saved["display_ids"][-1]]
    output = export_outputs(comparison, output_dir=tmp_path / "text", figures=False, show_ids=selected)
    assert not (output / "figures").exists()
    index = read_json(output / "metadata/output_index.json")
    assert index["figures"]
    assert all(set(item["files"]) == ({"csv", "observations_csv", "txt"} if item.get("diagnostic_source") else {"csv", "txt"})
               for item in index["figures"].values())
    loaded = load_report_view(output)
    assert loaded["display_ids"] == selected
    assert loaded["plots"] == saved["plots"]
    overlay = next(figure for figure in loaded["plots"]["figures"] if figure["kind"] == "residual_by_input")
    subset = read_report_evidence(output, figures=[overlay["id"]])
    assert subset["figures"][overlay["id"]]["rows"] == overlay["rows"]

    standalone = render_report(output, output=tmp_path / "standalone.html")
    parsed = embedded_report(standalone.read_text(encoding="utf-8"))
    figures = parsed.pop("presentation")["figures"]
    for identifier, entry in figures.items():
        assert entry["csv"] == "embedded:" + identifier
        assert not entry["files"]
    assert parsed["plots"] == loaded["plots"]


def test_prediction_distance_matrix_reuses_only_saved_same_observation_pairs(synthetic_problem, tmp_path):
    from ml_platform_symbolic.report_data import _prediction_distance_matrix

    study = create_study({"problem": synthetic_problem, "engineering_tolerance": {"metric": "rmse", "value": 2.0, "unit": "1"}, "sources": [
        {"manual": {"id": name, "expression": formula}}
        for name, formula in (("a", "x"), ("b", "2*x"), ("c", "3*x"))
    ]}, run_dir=tmp_path / "study")
    ids = ["c@manual", "a@manual", "b@manual"]
    analysis = evaluate_equations(study, {"kind": "interpretation", "ids": [ids[2], ids[0]], "paths": [
        {"id": "subset", "at": {"x": 0}, "direction": {"x": 1}, "steps": [1, 2], "path_unit": "1",
         "analytic_orders": [1]}]}, run_dir=tmp_path / "subset")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=ids, evaluations=[analysis])
    output = export_outputs(comparison, output_dir=tmp_path / "view")
    view = load_report_view(output)
    plots = view["plots"]
    assert plots["equation_symbols"] == dict(zip(ids, [1, 2, 3], strict=True))
    cohort = [figure for figure in plots["figures"] if figure.get("detail_kind") in {"cohort_response", "cohort_partial_1"}]
    assert len(cohort) == 2
    assert all(figure["equation_symbols"] == {ids[0]: 1, ids[2]: 3} for figure in cohort)
    [matrix] = [f for f in view["plots"]["figures"] if f["kind"] == "prediction_distance_matrix"]
    saved = read_json(comparison / "comparison.json")
    values = {frozenset((pair["left"], pair["right"])): pair for pair in saved["pairs"]}
    assert matrix["subject_ids"] == ids
    assert matrix["observation_ids"] == [f"r{i}" for i in range(36, 48)]
    assert [tick["subject_id"] for tick in matrix["x_ticks"]] == ids
    assert [tick["subject_id"] for tick in matrix["y_ticks"]] == list(reversed(ids))
    assert [tick["label"] for tick in matrix["y_ticks"]] == [tick["label"] for tick in reversed(matrix["x_ticks"])]
    assert {key: matrix["normalization"][key] for key in ("value", "unit")} == {"value": 2.0, "unit": "1"}
    assert len(matrix["rows"]) == 9
    assert [(row["left"], row["right"]) for row in matrix["rows"]] == [(left, right) for left in ids for right in ids]
    for row in matrix["rows"]:
        assert row["source_sha256"] == digest(comparison / "comparison.json")
        if row["left"] == row["right"]:
            assert row["z"] == 0 and row["source_pair_ids"] is None
        else:
            pair = values[frozenset(row["source_pair_ids"])]
            assert row["z"] == pair["engineering_scale_ratio"] == pair["prediction_rms_difference"] / 2
            assert row["prediction_rms_difference"] == pair["prediction_rms_difference"]
    files = read_json(output / "metadata/output_index.json")["figures"][matrix["id"]]["files"]
    assert files["svg"].startswith("figures/comparison/")
    chart = ET.parse(output / files["svg"]).getroot()
    assert [float(element.get("data-z")) for element in chart.iter() if element.get("data-z") is not None] == [
        row["z"] for row in matrix["rows"]]
    assert {element.get("data-chart-equation") for element in chart.iter()
            if element.get("data-chart-equation") is not None} == set(ids)
    for axis, order in (("x", ["f1", "f2", "f3"]), ("y", ["f3", "f2", "f1"])):
        ticks = [element for element in chart.iter()
                 if element.get("data-axis") == axis and element.get("data-math-tick") == "true"]
        assert [tick.get("aria-label") for tick in ticks] == order
        assert all(any(glyph.get("data-mml-node") for glyph in tick.iter()) for tick in ticks)
        assert any(glyph.get("data-mml-node") == "mo" for tick in ticks for glyph in tick.iter())
    assert any(element.get("data-math-axis") == "color" for element in chart.iter())
    later_pair = next(figure for figure in view["plots"]["figures"] if figure["kind"] == "selection_pair_difference"
                      and {figure["left"], figure["right"]} == set(ids[1:]))
    pair_svg = read_json(output / "metadata/output_index.json")["figures"][later_pair["id"]]["files"]["svg"]
    pair_chart = ET.parse(output / pair_svg).getroot()
    assert any("f2 − f3" in (node.text or "") for node in pair_chart.iter() if node.tag.endswith("}title"))

    point_table = next(table for section in view["sections"] for table in section["tables"]
                       if table["id"] == "observation_pair_points")
    groups = defaultdict(list)
    for row in point_table["rows"]:
        groups[row["left"], row["right"], "Selection"].append(row)
    summaries = {(pair["left"], pair["right"], "Selection"): pair for pair in view["pairs"]}
    cards = {card["id"]: card for card in view["subjects"]}
    key, points = next(iter(groups.items()))
    def reject(*args, **kwargs):
        pytest.fail("Mismatched binding was projected")

    groups[key] = list(reversed(points))
    assert _prediction_distance_matrix(ids, cards, groups, summaries, reject) is None
    groups[key] = [{**points[0], "difference_valid": False}, *points[1:]]
    assert _prediction_distance_matrix(ids, cards, groups, summaries, reject) is None
    groups[key] = points
    pair = summaries[key]
    for mismatch in ({"risk": {**pair["risk"], "aggregation": "equal_groups"}}, {"target_unit": "m"},
                     {"source_sha256": "different"}, {"prediction_rms_difference": None}):
        summaries[key] = {**pair, **mismatch}
        assert _prediction_distance_matrix(ids, cards, groups, summaries, reject) is None
    summaries[key] = pair
    shared_alias = cards[ids[0]]["label"]
    cards[ids[1]] = {**cards[ids[1]], "label": shared_alias}
    labeled = _prediction_distance_matrix(ids, cards, groups, summaries, lambda *args, **kwargs: kwargs)
    assert [tick["label"] for tick in labeled["x_ticks"][:2]] == [f"{shared_alias}-1", f"{shared_alias}-2"]
    summaries[key] = {**pair, "engineering_scale_ratio": None}
    raw = _prediction_distance_matrix(ids, cards, groups, summaries,
                                      lambda *args, **kwargs: {**kwargs, "rows": args[-1]}, tolerance=2)
    assert raw["normalization"] is None
    assert [row["z"] for row in raw["rows"]] == [row["prediction_rms_difference"] for row in matrix["rows"]]


def test_raster_failure_does_not_publish_partial_result(comparison, tmp_path, monkeypatch):
    destination = tmp_path / "view"
    calculation = tmp_path / "calculation"
    calculation.mkdir()
    original = calculation / "saved.txt"
    original.write_text("saved calculation", encoding="utf-8")
    calls = 0

    def rasterize(**_):
        nonlocal calls
        calls += 1
        if calls == 2:
            assert not destination.exists()
            raise RuntimeError("Rasterization failed")
        return b"first raster"

    monkeypatch.setattr("resvg_py.svg_to_bytes", rasterize)
    with pytest.raises(RuntimeError, match="Rasterization failed"):
        export_outputs(comparison, output_dir=destination)
    assert not destination.exists()
    assert original.read_text(encoding="utf-8") == "saved calculation"


def test_invalid_row_keeps_provenance_without_image(tmp_path):
    row = {"sample_id": "r9", "x": 2.3, "y": None, "valid": False, "plotted": False,
           "plot_reason": "outside output domain"}
    figure = {"id": "candidate_selection", "title": "Observed vs predicted", "kind": "observed_prediction",
              "collection": "individual", "subject_ids": ["equation"], "partition": "Selection", "rows": [row]}
    inventory = write_figures({"figures": [figure]}, tmp_path, display_ids=["equation"], images=True)
    item = inventory[figure["id"]]
    assert item["row_count"] == 1 and item["plotted_count"] == 0
    assert set(item["files"]) == {"csv", "txt"}
    raw = (tmp_path / item["files"]["csv"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == item["csv_sha256"]
    saved, = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    assert saved == {"sample_id": "r9", "x": "2.3", "y": "", "valid": "False", "plotted": "False",
                     "plot_reason": "outside output domain"}


def test_csv_retains_order_and_escapes_formula_like_labels(tmp_path):
    rows = [{"row_id": "=SUM(1)", "x": -0.0, "valid": True},
            {"row_id": "+2", "x": None, "valid": False},
            {"row_id": "observation\rthree", "x": 3, "valid": True}]
    figure = {"id": "points", "title": "Saved points", "kind": "observed_prediction",
              "collection": "individual", "rows": rows}
    hashes = {}
    [saved] = write_figures({"figures": [figure]}, tmp_path, display_ids=[], images=False, file_hashes=hashes).values()
    path = tmp_path / saved["files"]["csv"]
    assert _figure_csv_digest(rows) == digest(path) == hashes[saved["files"]["csv"]]
    with path.open(encoding="utf-8", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert [row["row_id"] for row in csv_rows] == ["'=SUM(1)", "'+2", "observation\rthree"]
    assert [row["x"] for row in csv_rows] == ["-0.0", "", "3"]
    assert rows[0]["row_id"] == "=SUM(1)"
