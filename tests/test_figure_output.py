"""Publication and exact provenance of frozen method and pair figures."""

import csv
import hashlib
import io
import json
import xml.etree.ElementTree as ET
from collections import defaultdict

import pytest
from ml_platform_symbolic import compare_equations, create_study, export_outputs
from ml_platform_symbolic.data import digest, read_json
from ml_platform_symbolic.figure_output import _csv_bytes, build_plot_data, write_figures
from ml_platform_symbolic.reporting import OUTPUT_LAYOUT, load_report_view, render_report

from current_flow import study_flow


def embedded_report(html):
    """Resolve the actual data-only HTML assets through the public codec."""
    import re

    from ml_platform_symbolic.math_render import materialize_math_asset
    from ml_platform_symbolic.report_data import resolve_report_view

    elements = {name: json.loads(value) for name, value in re.findall(
        r'<script id="([^"]+)" type="application/json">(.*?)</script>', html, re.S)}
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
                elif key in {"values_element", "chunks_element"}:
                    result[key.removesuffix("_element")] = elements[item]
                else:
                    result[key] = restore(item)
            return result
        return [restore(item) for item in value] if isinstance(value, list) else value

    return resolve_report_view(restore(view))


@pytest.fixture
def comparison(synthetic_problem, tmp_path):
    synthetic_problem["search"].update(engines=["dictionary", "linear"], seeds=[5])
    _, _, study = study_flow(synthetic_problem, tmp_path / "science")
    return compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)


def test_static_method_and_comparison_exports_bind_complete_rows(comparison, tmp_path):
    frozen = read_json(comparison / "comparison.json")
    output = export_outputs(comparison, output_dir=tmp_path / "view")
    view = load_report_view(output)
    saved_plots = build_plot_data(view)
    index = read_json(output / "metadata/output_index.json")
    assert index["layout_version"] == OUTPUT_LAYOUT
    assert not (output / "graphs.html").exists()
    assert not (output / "metadata/plot_data.json").exists()
    assert not list((output / "figures").rglob("equation*.png"))
    assert not list((output / "figures").rglob("equation*.svg"))
    assert (output / "equations.txt").is_file()
    assert (output / "tables/equations.csv").is_file()
    assert set(index["figures"]) == {f["id"] for f in saved_plots["figures"]}
    assert all(digest(output / name) == sha for name, sha in index["files"].items())

    embedded = embedded_report((output / "report.html").read_text(encoding="utf-8"))
    assert {key: item["files"] for key, item in embedded["presentation"]["figures"].items()} == {
        key: item["files"] for key, item in index["figures"].items()}
    assert [g["candidate_ids"] for g in saved_plots["method_groups"]] == [
        g["candidate_ids"] for g in frozen["method_groups"]]
    figures_by_id = {figure["id"]: figure for figure in saved_plots["figures"]}
    assert len(saved_plots["method_groups"]) == 2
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
    for figure in saved_plots["figures"]:
        reference = index["figures"][figure["id"]]
        files = reference["files"]
        table = output / files["csv"]
        with table.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == len(figure["rows"]) == reference["row_count"]
        assert reference["csv_sha256"] == digest(table)
        note = (output / files["txt"]).read_text(encoding="utf-8")
        assert figure["title"] in note and files["csv"] in note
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
        formula_nodes = [element for element in chart.iter() if element.get("data-chart-equation") is not None]
        if figure["kind"] == "selection_tradeoff" and figure["collection"] == "method":
            assert not formula_nodes
        else:
            assert {node.get("data-chart-equation") for node in formula_nodes} == set(figure["subject_ids"])
            assert all(any(glyph.get("data-mml-node") for glyph in node.iter()) for node in formula_nodes)
            bottom = max(float(frame.get("data-plot-bottom")) for frame in chart.iter() if frame.get("data-plot-bottom"))
            assert all(float(node.get("y")) > bottom for node in formula_nodes)
        if figure["id"] in {item["id"] for item in diagnostics}:
            assert {element.get("data-math-axis") for element in chart.iter()
                    if element.get("data-math-axis")} == {"x", "y"}
            assert set(embedded["presentation"]["figures"][figure["id"]]["axis_math"]) == {"x", "y"}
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


def test_no_images_and_standalone_report_keep_exact_figure_values(comparison, tmp_path):
    saved = load_report_view(comparison)
    selected = [saved["display_ids"][-1]]
    output = export_outputs(comparison, output_dir=tmp_path / "text", figures=False, show_ids=selected)
    assert not (output / "figures").exists()
    index = read_json(output / "metadata/output_index.json")
    assert index["figures"]
    assert all(set(item["files"]) == {"csv", "txt"} for item in index["figures"].values())
    loaded = load_report_view(output)
    assert loaded["display_ids"] == selected
    assert loaded["plots"] == saved["plots"]

    standalone = render_report(output, output=tmp_path / "standalone.html")
    parsed = embedded_report(standalone.read_text(encoding="utf-8"))
    figures = parsed.pop("presentation")["figures"]
    for identifier, entry in figures.items():
        assert entry["csv"] == "embedded:" + identifier
        assert not entry["files"]
    assert parsed["plots"] == loaded["plots"]


def test_prediction_distance_matrix_reuses_only_saved_same_observation_pairs(synthetic_problem, tmp_path):
    from ml_platform_symbolic.report_data import _prediction_distance_matrix

    study = create_study({"problem": synthetic_problem, "engineering_tolerance": {"value": 2.0, "unit": "1"}, "sources": [
        {"manual": {"id": name, "expression": formula}}
        for name, formula in (("a", "x"), ("b", "2*x"), ("c", "3*x"))
    ]}, run_dir=tmp_path / "study")
    ids = ["c@manual", "a@manual", "b@manual"]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=ids)
    output = export_outputs(comparison, output_dir=tmp_path / "view")
    view = load_report_view(output)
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
    assert [element.get("data-text") for element in chart.iter() if element.get("data-axis") == "x"] == ["f1", "f2", "f3"]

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
    calculation = destination / "calculation"
    calculation.mkdir(parents=True)
    original = calculation / "saved.txt"
    original.write_text("saved calculation", encoding="utf-8")
    calls = 0

    def rasterize(**_):
        nonlocal calls
        calls += 1
        if calls == 2:
            assert list(destination.iterdir()) == [calculation]
            raise RuntimeError("Rasterization failed")
        return b"first raster"

    monkeypatch.setattr("resvg_py.svg_to_bytes", rasterize)
    with pytest.raises(RuntimeError, match="Rasterization failed"):
        export_outputs(comparison, output_dir=destination)
    assert list(destination.iterdir()) == [calculation]
    assert original.read_text(encoding="utf-8") == "saved calculation"


def test_invalid_row_keeps_provenance_without_image(tmp_path):
    row = {"sample_id": "r9", "x": 2.3, "y": None, "valid": False, "plotted": False,
           "plot_reason": "outside output domain"}
    figure = {"id": "candidate_selection", "title": "Observed vs predicted", "kind": "observed_prediction",
              "collection": "individual", "subject_ids": ["equation"], "partition": "Selection", "rows": [row]}
    inventory = write_figures({"figures": [figure]}, tmp_path, table_rows={}, display_ids=["equation"], images=True)
    item = inventory[figure["id"]]
    assert item["row_count"] == 1 and item["plotted_count"] == 0
    assert set(item["files"]) == {"csv", "txt"}
    raw = (tmp_path / item["files"]["csv"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == item["csv_sha256"]
    saved, = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    assert saved == {"sample_id": "r9", "x": "2.3", "y": "", "valid": "False", "plotted": "False",
                     "plot_reason": "outside output domain"}


def test_csv_retains_order_and_escapes_formula_like_labels():
    rows = [{"row_id": "=SUM(1)", "x": -0.0, "valid": True},
            {"row_id": "+2", "x": None, "valid": False},
            {"row_id": "observation\rthree", "x": 3, "valid": True}]
    csv_rows = list(csv.DictReader(io.StringIO(_csv_bytes(rows).decode("utf-8"))))
    assert [row["row_id"] for row in csv_rows] == ["'=SUM(1)", "'+2", "observation\rthree"]
    assert [row["x"] for row in csv_rows] == ["-0.0", "", "3"]
    assert rows[0]["row_id"] == "=SUM(1)"
