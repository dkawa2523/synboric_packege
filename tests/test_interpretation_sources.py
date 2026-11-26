"""Additional interpretation evidence must not replace or mix frozen sources."""
import xml.etree.ElementTree as ET
from copy import deepcopy

import pytest
from ml_platform_symbolic import compare_equations, create_study, evaluate_equations, export_result, load_result
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.equation_evaluation.backends.interpretation import _paths
from ml_platform_symbolic.report_data import build_report_view
from problem_fixtures import report_subject_evidence
from test_figure_output import embedded_report


def test_supplement_preserves_both_interpretations_and_binds_same_source_paths(synthetic_problem, tmp_path):
    study = create_study(
        {
            "problem": synthetic_problem,
            "sources": [{"manual": {"id": "a", "expression": "x"}}, {"manual": {"id": "b", "expression": "2*x"}}],
        },
        run_dir=tmp_path / "study",
    )
    analyses = []
    for index, at in enumerate((1.0, 2.0)):
        analysis = evaluate_equations(study, {'kind': 'interpretation', 'reference': {"x": at},
            'math': {'forms': ['factor', 'expand', 'cancel', {'kind': 'collect', 'variable': 'x0'}, 'cse']}, 'paths': [{
                "id": "response", "at": {"x": at}, "direction": {"x": 1.0},
                "steps": [0.0, 0.1], "path_unit": "1",
            }]}, run_dir=tmp_path / f"analysis{index}")
        assert read_json(analysis / "result.json")["outcome"] == "ok"
        analyses.append(analysis)
    primary = compare_equations(study, run_dir=tmp_path / "primary", evaluations=analyses[:1], pair_ids=[r["id"] for r in load_study(study)[1]])
    supplement = compare_equations(study, run_dir=tmp_path / "supplement", evaluations=analyses[1:], pair_ids=[r["id"] for r in load_study(study)[1]])
    original = {p: p.read_bytes() for directory in [study, *analyses, primary, supplement] for p in directory.iterdir() if p.is_file()}
    view = build_report_view(primary, supplemental_comparison=supplement)
    transformations = [table for section in view["sections"] for table in section["tables"]
                       if table["id"].endswith("_transformations")]
    assert len(transformations) == 4
    for table in transformations:
        assert {row["kind"] for row in table["rows"]} == {"factor", "expand", "cancel", "collect", "cse"}
        assert all(row["status"] == "ok" and row["subject_id"] in {"a@manual", "b@manual"}
                   and row["source_subject_id"] == row["subject_id"] and row["analysis_sha256"]
                   and row["subject_role"] == "変形元（変形式は別の保存状態）" for row in table["rows"])
        assert all("x" in row["equation"] and "v0" not in row["equation"] and "p0" not in row["equation"] for row in table["rows"])
    assert [a["analysis_sha256"] for a in view["analysis_sources"]] == [a["analysis_sha256"] for a in report_subject_evidence(view, view["subjects"][0]["id"])["interpretations"]]
    for card in view["subjects"]:
        evidence = report_subject_evidence(view, card["id"])
        assert [item["reference"]["x"] for item in evidence["interpretations"]] == [1.0, 2.0]
        assert "interpretation" not in card
        keys = [item["paths"][0]["path_identity"] for item in evidence["interpretations"]]
        assert len(set(keys)) == 2
        assert keys == [item["path_display_id"] for item in view["analysis_comparisons"]]
    assert [item["difference"] for item in view["analysis_comparisons"]] == [[-1.0, -1.1], [-2.0, -2.1]]
    detached = export_result(primary, run_dir=tmp_path / "detached", supplemental_comparison=supplement)
    saved = load_result(detached, load_predictors=False)["view"]
    candidates = deepcopy(saved["subjects"])
    # Scientific records keep the original LaTeX/parts; vector glyph assets
    # belong to the self-contained readout, rather than each source card.
    html = (detached / "report.html").read_text(encoding="utf-8")
    document = embedded_report(html)
    displayed = {card["id"]: card for card in document["subjects"]}
    from ml_platform_symbolic.math_render import svg_dimensions

    for card in candidates:
        original_parts = {part["id"]: part for original in view["subjects"] if original["id"] == card["id"]
                          for part in original["equation_output"]["readable"].get("parts", [])}
        readable = card["equation_output"]["readable"]
        assert "symbolic_svg" not in readable and "approximate_svg" not in readable
        rendered = displayed[card["id"]]["equation_output"]["readable"]
        assert rendered["symbolic_lines"] == readable["symbolic_lines"]
        assert rendered["symbols"] == readable["symbols"]
        assert len(rendered["symbolic_svg"]) == len(readable["symbolic_lines"])
        for field in ("equation", "parameters", "domain_conditions", "public_domain_conditions", "domain_condition_rows"):
            assert displayed[card["id"]]["equation_output"][field] == card["equation_output"][field]
        for svg in rendered["symbolic_svg"]:
            root = ET.fromstring(svg)
            ids = {node.get("id") for node in root.iter() if node.get("id")}
            refs = {value[1:] for node in root.iter() for key, value in node.attrib.items()
                    if key.rsplit("}", 1)[-1] == "href"}
            assert refs <= ids and list(root.iter("{http://www.w3.org/2000/svg}path"))
            assert all(size > 0 for size in svg_dimensions(svg))
            assert not list(root.iter("{http://www.w3.org/2000/svg}text"))
        for part in rendered.get("parts", []):
            assert part["equation"] == original_parts[part["id"]]["equation"]
            assert part["readable"]["symbolic_lines"] == original_parts[part["id"]]["readable"]["symbolic_lines"]
    assert candidates == view["subjects"]
    assert saved["analysis_comparisons"] == view["analysis_comparisons"]
    assert all(p.read_bytes() == before for p, before in original.items())



@pytest.mark.parametrize("ids", [[None], [""], ["  "], [123], ["repeated", "repeated"]])
def test_interpretation_paths_require_unambiguous_names(ids):
    schema = {"variables": [{"id": "x0", "column": "x", "unit": "1"}], "target": {"column": "y", "unit": "1"}}
    path = {"at": {"x": 1.0}, "direction": {"x": 1.0}, "steps": [0.0, 0.1], "path_unit": "1"}
    options = {"paths": [dict(path, **({"id": name} if name is not None else {})) for name in ids]}
    before = deepcopy(options)
    with pytest.raises(ValueError, match="unique nonempty string IDs"):
        _paths({}, options, schema)
    assert options == before


def test_report_preserves_invalid_metric_reasons_and_dataset_identity(synthetic_problem, tmp_path, monkeypatch):
    study = create_study(
        {"problem": synthetic_problem, "sources": [
            {"manual": {"id": "invalid_domain", "expression": "sqrt(x-2.5)"}},
            {"manual": {"id": "valid", "expression": "x"}},
        ]},
        run_dir=tmp_path / "study",
    )
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=[r["id"] for r in load_study(study)[1]])
    original = {p: p.read_bytes() for directory in [study, comparison] for p in directory.iterdir() if p.is_file()}
    from ml_platform_symbolic import hypotheses, metrics

    def forbidden(*args, **kwargs):
        raise AssertionError("Reporting must not recompute predictions or metric scores")

    monkeypatch.setattr(hypotheses, "evaluate_prediction", forbidden)
    monkeypatch.setattr(metrics, "prediction_metrics", forbidden)
    view = build_report_view(comparison)
    invalid = next(c for c in view["subjects"] if c["id"] == "invalid_domain@manual")
    evidence = report_subject_evidence(view, invalid["id"])
    assert evidence["selection"]["rmse"] is None
    assert "invalid" in evidence["selection"]["reason"]
    assert invalid["eligible"] is False
    assert invalid["checks"]
    assert len(evidence["prediction_scatter"]["observed"]) == view["selection_rows"]
    assert len(evidence["prediction_scatter"]["predicted"]) == view["selection_rows"]
    assert not all(evidence["prediction_scatter"]["valid"])
    assert view["audit"]["provided"] is False
    context = read_json(study / "resolved.json")
    for key in ("data_sha256", "split_sha256", "group_column", "strata_column"):
        assert view["context"][key] == context.get(key)
    assert view["context"]["target"]["column"] == "y"
    assert all(p.read_bytes() == before for p, before in original.items())
