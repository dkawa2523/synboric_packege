import csv
import subprocess
import sys
import xml.etree.ElementTree as ET

from ml_platform_symbolic import compare_equations, export_outputs
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.equation_comparison import _cross_method_pareto
from ml_platform_symbolic.reporting import load_report_view

from current_flow import study_flow


def test_cross_front_uses_exact_conditions_and_preserves_failed_discovery_rows():
    cases = [
        ("a", "pysr", 4, "common", "schema", True, 1, 2.0),
        ("b", "pysr", 4, "common", "schema", True, 3, 1.0),
        ("c", "parfam", 4, "common", "schema", True, 2, 1.0),
        ("tie", "parfam", 4, "common", "schema", True, 2, 1.0),
        ("ineligible", "parfam", 4, "common", "schema", False, 1, 0.0),
        ("failed", "physo", 4, "common", None, False, None, None),
        ("other_seed", "torchsisso", 5, "common", "schema", True, 1, 0.0),
        ("other_plan", "torchsisso", 4, "other", "schema", True, 1, 0.0),
        ("missing_attempt", "pysr", 4, "common", "schema", True, 1, 0.0),
        ("unbound", "manual", None, None, "schema", True, 1, 0.0),
    ]
    records = [{"id": name, "origin": {"engine": method, "seed": seed,
        "attempt_id": None if name == "missing_attempt" else f"{method}-{seed}-{plan}",
        "summary": {
        "prepared_sha256": plan, "status": "failed" if name == "failed" else "ok", "job_sha256": method,
    }}} for name, method, seed, plan, *_ in cases]
    candidates = [{"id": name, "index": index, "eligible": eligible, "rmse": rmse, "n_nodes": nodes,
        "applicable_schema": {"identity": schema, "unit_coordinates": {"unit_definitions": {name: "1"}}} if schema else None,
    } for index, (name, _, _, _, schema, eligible, nodes, rmse) in enumerate(cases)]
    saved = _cross_method_pareto({"scoring": {"primary": "rmse", "report": ["rmse"]}},
                                 records, candidates, {("pysr", 4): (records[1], candidates[1])})
    [front] = saved["fronts"]
    assert front["candidate_ids"] == ["a", "b", "c", "tie", "ineligible", "failed"]
    assert front["pareto_ids"] == ["a", "c", "tie"]
    assert front["representative_ids"] == ["b"]
    assert {item["method"]: item["status"] for item in front["attempts"]} == {
        "pysr": "ok", "parfam": "ok", "physo": "failed",
    }
    assert {item["candidate_id"] for item in saved["excluded"]} == {
        "other_seed", "other_plan", "missing_attempt", "unbound",
    }


def test_cli_cross_front_preserves_saved_pair_scope_and_publishes_exact_candidates(synthetic_problem, tmp_path):
    synthetic_problem["search"].update(engines=["dictionary", "linear"], seeds=[5])
    _, _, study = study_flow(synthetic_problem, tmp_path / "science")
    ordinary = compare_equations(study, run_dir=tmp_path / "ordinary", by_method=True)
    cross = tmp_path / "cross"
    cli = subprocess.run([sys.executable, "-m", "ml_platform_symbolic", "compare", str(study), "--run-dir", str(cross),
                          "--by-method", "--cross-method-pareto"], capture_output=True, text=True)
    assert cli.returncode == 0, cli.stderr
    normal, saved = [read_json(directory / "comparison.json") for directory in (ordinary, cross)]
    assert "cross_method_pareto" not in normal
    for key in ("pairs", "display_ids", "method_groups", "candidates", "pair_scope"):
        assert saved[key] == normal[key]
    [cohort] = saved["cross_method_pareto"]["fronts"]
    assert set(cohort["methods"]) == {"dictionary", "linear"}
    assert cohort["candidate_ids"] == [row["id"] for row in saved["candidates"]]

    output = export_outputs(cross, output_dir=tmp_path / "output")
    restored = load_report_view(output)
    plots = restored["plots"]
    explorer = plots["comparison"]["cross_method_pareto"]
    [group] = explorer["groups"]
    figure = next(figure for figure in plots["figures"] if figure["id"] == group["figure_id"])
    supplemented = load_report_view(ordinary, supplemental_comparison=cross)
    assert supplemented["plots"]["comparison"]["cross_method_pareto"] == explorer
    assert supplemented["comparison_sha256"] != restored["comparison_sha256"]
    assert figure["candidate_scope"] == "cross_method" and figure["formula_subject_ids"] == []
    assert figure["id"] not in plots["comparison"]["overview_figure_ids"]
    assert [row["candidate_id"] for row in figure["rows"]] == cohort["candidate_ids"]
    assert [row["candidate_id"] for row in figure["rows"] if row["pareto"]] == cohort["pareto_ids"]
    assert group["n_plotted"] + group["n_undrawn"] == len(figure["rows"])
    assert (group["n_pareto_plotted"] + group["n_dominated_plotted"] + group["n_ineligible_plotted"]
            + group["n_unknown_plotted"]) == group["n_plotted"]
    inventory = read_json(output / "metadata/output_index.json")["figures"][figure["id"]]["files"]
    assert inventory["svg"].startswith("figures/comparison/candidates/")
    with (output / inventory["csv"]).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["candidate_id"] for row in rows] == cohort["candidate_ids"]
    plotted_rows = [row for row in rows if row["plotted"] == "True"]
    assert len(plotted_rows) == group["n_plotted"] and all(row["formula"] for row in plotted_rows)
    svg = ET.parse(output / inventory["svg"]).getroot()
    assert svg.attrib["data-figure-id"] == figure["id"]
    marks = [mark for mark in svg.iter() if "data-mark-role" in mark.attrib]
    assert len(marks) == group["n_plotted"]
    assert {mark.attrib["data-series"] for mark in marks} == {"dictionary", "linear"}
    assert not any("data-equation-subject" in item.attrib for item in svg.iter())
