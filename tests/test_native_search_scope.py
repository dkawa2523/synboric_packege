"""Search admission and observed fitting are separate saved scientific evidence."""
import csv
from copy import deepcopy
from types import SimpleNamespace

import pytest
from ml_platform_symbolic.report_storage import read_report_document
from ml_platform_symbolic import compare_equations, create_study, export_outputs
from ml_platform_symbolic.config import resolve_config as resolve_public_config
from ml_platform_symbolic.data import prepare, read_json, write_json
from ml_platform_symbolic.engines.parfam_budget import family_budget, started_family
from ml_platform_symbolic.engines.runner import run_discovery
from ml_platform_symbolic.report_data import build_report_view, project_report_view
from problem_fixtures import report_projection_input


def family(functions, nodes):
    return dict(degree_input_polynomials=1, degree_output_polynomials=1,
                degree_input_denominator=0, degree_output_denominator=0,
                functions=functions, function_names=functions, width=1, nodes=nodes)


def test_family_gate_keeps_identity_repetitions_and_unvisited_occurrences():
    parameters = [family([], 25), family(["log"], 151), family([], 25)]
    original = deepcopy(parameters)

    def get_model_parameter_list(model_parameters_max, config, training_parameters, x, y):
        return parameters

    native = SimpleNamespace(get_model_parameter_list=get_model_parameter_list,
                             setup_model=lambda p, *args: SimpleNamespace(source_complexity=lambda limit: p["nodes"]))
    audit = []
    import numpy as np
    with family_budget(native, 40, [1], 0, audit=audit):
        retained = native.get_model_parameter_list({}, {"META": {"model_parameter_search": "No"}},
             {"model": "ParFamTorch", "normalization": False, "parallel": False, "repetitions": 1},
             np.zeros((4, 1)), np.zeros(4))
    assert retained == [parameters[0], parameters[2]] and parameters == original
    first = started_family(audit, {**retained[0], "stabilize_denominator": False})
    first["fit_status"] = "no_finite_result"
    assert [row["fit_status"] for row in audit] == ["no_finite_result", "excluded_before_fit", "not_started"]
    assert started_family(audit, retained[1]) is audit[2]
    assert native.get_model_parameter_list is get_model_parameter_list
    with pytest.raises(ValueError, match="missing from its source-size gate"):
        started_family(audit, parameters[1])


def test_saved_search_scope_reaches_readout_without_recomputing(synthetic_problem, tmp_path, monkeypatch):
    synthetic_problem["search"].update(engines=["linear"], seeds=[17])
    refs = prepare(resolve_public_config(synthetic_problem), tmp_path / "prepared")
    discovery = run_discovery(refs, "linear", 17, tmp_path / "discovery")
    summary = read_json(discovery["summary"])
    budget = {"max_nodes": 40, "families": [
        {"nodes": 25, "node_count_kind": "expanded_source_ast", "included": True, "origin": "native", "degrees": {"degree_output_polynomials": 1},
         "parameters": {"functions": []}, "fit_status": "finite_result"},
        {"nodes": 151, "included": False, "origin": "native", "degrees": {"degree_output_polynomials": 2}},
    ]}
    summary["source_complexity_budget"] = budget
    summary["requested_constraints"]["max_nodes"] = 40
    write_json(discovery["summary"], summary)
    study = create_study({"prepared_run": refs["run"], "sources": [{"discovery": discovery["summary"]}]},
                         run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("Output must only project saved search evidence")

    monkeypatch.setattr("ml_platform_symbolic.expressions.evaluate", forbidden)
    view = build_report_view(comparison)
    assert view["subjects"][0]["source"]["source_complexity_budget"] == budget
    assert len(view["subjects"]) == 2
    assert all(card["source"]["source_complexity_budget_ref"] == view["subjects"][0]["id"]
               for card in view["subjects"][1:])
    assert sum("source_complexity_budget" in card["source"] for card in view["subjects"]) == 1
    output = export_outputs(comparison, output_dir=tmp_path / "output", figures=False, include_html=True)
    with (output / "tables/search_families.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert rows[0]["fit_status"] == "finite_result"
    assert rows[1]["fit_status"] == "not_recorded"  # No fitted outcome inferred for a family not fitted.
    assert rows[1]["included_before_fit"] == "False" and rows[1]["source_nodes"] == ""
    assert rows[1]["recorded_gate_value"] == "151"
    assert {row["max_source_nodes"] for row in rows} == {"40"}
    from ml_platform_symbolic import read_report_evidence

    second = view["subjects"][1]["id"]
    named = read_report_evidence(output, subjects=[second])["subjects"][second]
    assert named["source"]["source_complexity_budget"] == budget
    replay = export_outputs(output, output_dir=tmp_path / "replay", figures=False)
    assert (replay / "tables/search_families.csv").read_bytes() == (output / "tables/search_families.csv").read_bytes()
    shown = [view["subjects"][0]["id"]]
    compact = export_outputs(comparison, output_dir=tmp_path / "selected", figures=False, show_ids=shown)
    compact_view = read_report_document(compact)
    assert compact_view["display_ids"] == shown and len(compact_view["subjects"]) == 2
    assert (compact / "tables/search_families.csv").read_bytes() == (output / "tables/search_families.csv").read_bytes()
    # Relation powers are saved rational strings, not reconstructed algebra.
    raw = report_projection_input(comparison)
    displayed = next(card for card in raw["candidates"] if card["id"] in raw["display_ids"])
    displayed["coefficient_unit_inference"] = {
        "status": "underdetermined", "unknown_parameters": ["b", "c"],
        "unit_relations": [{"powers": {"b": "1/2", "c": "-1"}, "unit": "A/V"}],
    }
    from ml_platform_symbolic.reporting import _write_output_data
    view = project_report_view(raw)
    _write_output_data(view, output_dir=tmp_path / "relations", figures=False, include_html=True)
    explanation = (tmp_path / "relations/equations.txt").read_text(encoding="utf-8")
    assert "unknown_parameters" in explanation and '"b"' in explanation and '"c"' in explanation
    assert '"b": "1/2"' in explanation and '"c": "-1"' in explanation and '"A/V"' in explanation
