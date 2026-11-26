import pytest

from ml_platform_symbolic import create_study, run_discovery
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.reporting import load_report_view
from ml_platform_symbolic.stability import (
    _validate_stability_result,
    compare_stability,
    prepare_stability,
    read_stability_result,
)

from test_stability import plan, problem


def test_stability_public_ast_patterns_retain_method_and_planned_denominators(tmp_path):
    patterns = [{"id": "uses_x", "label": "Uses x", "pattern": {"var": "x"}},
                {"id": "log_x", "pattern": {"op": "log", "args": [{"var": "x"}]}}]
    experiment = prepare_stability(problem(tmp_path, engines=("linear", "mean")),
                                   plan(structure_patterns=patterns), run_dir=tmp_path / "experiment")
    manifest = read_json(experiment / "experiment.json")
    first, corrupt, *_ = manifest["runs"]
    prepared, task = experiment / first["prepared"], experiment / first["task"]
    discoveries = [run_discovery(prepared, engine, first["search_seed"],
                                 task / "discover" / engine / str(first["search_seed"]))
                   for engine in manifest["plan"]["engines"]]
    create_study({"prepared_run": str(prepared), "sources": [{"discovery": str(item["summary"])} for item in discoveries]},
                 run_dir=task / "study")
    (experiment / corrupt["prepared"]).write_text("{}", encoding="utf-8")

    output = compare_stability(experiment, run_dir=tmp_path / "readout")
    saved = read_stability_result(output)
    evidence = saved["structure_patterns"]
    assert evidence["mode"] == "crossed" and evidence["methods"] == ["linear", "mean"]
    assert evidence["patterns"] == patterns and not saved["final_accessed"]
    cells = {(row["method"], row["pattern_id"]): row for row in evidence["rows"]}
    assert cells["linear", "uses_x"]["n_present"] == 1
    assert cells["linear", "log_x"]["n_absent"] == cells["mean", "uses_x"]["n_absent"] == 1
    for row in cells.values():
        assert (row["n_scheduled"], row["n_assessed"], row["n_failed"], row["n_not_run"], row["n_unavailable"]) == (4, 1, 1, 2, 3)
        assert row["rate"] is None
    assert (cells["linear", "uses_x"]["rate_lower"], cells["linear", "uses_x"]["rate_upper"]) == (.25, 1.)
    assert (cells["mean", "uses_x"]["rate_lower"], cells["mean", "uses_x"]["rate_upper"]) == (0., .75)
    run_evidence = saved["runs"][0]["structure_patterns"]
    assert run_evidence[0]["subject_id"] and run_evidence[0]["evidence"]["patterns"][0]["matches"]
    assert not run_evidence[1]["evidence"]["patterns"][0]["present"]

    view = load_report_view(output)
    [matrix] = [figure for figure in view["plots"]["figures"] if figure.get("detail_kind") == "structure_frequency"]
    assert matrix["color_range"] == [0, 1]
    assert [(row["cell_label"], row["z"]) for row in matrix["rows"]] == [("1/4", .25), ("0/4", 0.), ("0/4", 0.), ("0/4", 0.)]
    assert all(row["rate"] is None for row in matrix["rows"])

    evidence["rows"][0]["rate"] = .25
    with pytest.raises(ValueError, match="frequencies differ"):
        _validate_stability_result(saved)


def test_stability_pattern_declaration_checks_public_input_before_scheduling(tmp_path):
    with pytest.raises(ValueError, match="declared public variables"):
        prepare_stability(problem(tmp_path), plan(structure_patterns=[{"id": "bad", "pattern": {"var": "y"}}]),
                          run_dir=tmp_path / "uncreated")
    assert not (tmp_path / "uncreated").exists()
