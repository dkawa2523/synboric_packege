import pytest

from ml_platform_symbolic import analyze_formula, export_outputs
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.reporting import load_report_view


def test_sobol_saves_first_and_total_indices_under_the_declared_distribution(tmp_path):
    columns = ("x", "z", "unused")
    plan = {"id": "product", "schema": {"variables": [
        {"id": c, "column": c, "unit": "1", "domain": [0, 1]} for c in columns],
        "target": {"column": "y", "unit": "1"}}, "expression": "x+z+x*z", "parameters": {},
        "options": {"sobol": {"independent_uniform": {c: {"bounds": [0, 1], "unit": "1"} for c in columns},
                              "base_size": 4096, "seed": 17}}}
    analysis = analyze_formula(plan, run_dir=tmp_path / "analysis")
    saved = read_json(analysis / "result.json")["sobol"]
    assert saved["outcome"] == "ok"
    [x, z, unused] = saved["rows"]
    for row in (x, z):
        assert row["first_order"] == pytest.approx(27 / 55, abs=.004)
        assert row["total_order"] == pytest.approx(28 / 55, abs=.004)
    assert unused["first_order"] == pytest.approx(0, abs=.004)
    assert unused["total_order"] == 0
    output = export_outputs(analysis, output_dir=tmp_path / "output")
    figure, = [f for f in load_report_view(output)["plots"]["figures"] if f.get("detail_kind") == "sobol"]
    assert [row["y"] for row in figure["rows"]] == [row[key] for key in ("first_order", "total_order") for row in saved["rows"]]
    index = read_json(output / "metadata" / "output_index.json")["figures"][figure["id"]]["files"]
    svg = (output / index["svg"]).read_text(encoding="utf-8")
    assert 'data-category-bars="true"' in svg and 'data-row="5"' in svg

    plan["options"]["sobol"]["independent_uniform"]["x"]["bounds"] = [-1, 1]
    invalid = read_json(analyze_formula(plan, run_dir=tmp_path / "invalid") / "result.json")["sobol"]
    assert invalid["outcome"] == "unavailable" and not invalid["rows"]
    assert invalid["evaluations"]["A"]["n_valid"] < 4096
