"""Render the current NIST and collected-run writers without computing scores."""

import json
from copy import deepcopy

import pytest

from scripts.benchmark_readout import observation_figure, render, write_report


def collection_attempt(method, **values):
    return {"case": "measured", "method": method, "seed": 17, "planned": True,
            "status": "scored", "run_status": "ok", "native_execution_status": "completed",
            "candidate_count": 3, "eligible_candidates": 1, "candidate_id": method + "/17/0",
            "selection_rmse": 2000., "audit_partition": "Final", "audit_history": "known_exposed",
            "error_unit": "MPa", "rmse": 2., "mae": 1., "r2": -3., "coverage": .5, **values}


def test_nist_formulas_failures_reference_and_exact_saved_arrays(tmp_path):
    evidence = {"purpose": "supplied_formula_numerical_estimation", "attempts": [
        {"dataset": "Chwirut2", "start": 1, "formula": "exp(-a*x)/(b+c*x)",
         "status": "agreement", "rss": 42., "certified_rss": 42., "rss_relative_error": 0.,
         "parameters": {"a": 2.}, "certified": {"a": 2.},
         "prediction_rows": {"partition": "NIST all observations used for coefficient fit; not held-out",
                             "observed": [1, 2, 3], "predicted": [1, 2, 4],
                             "residual": [0, 0, -1], "valid": [True, True, True]}},
        {"dataset": "Chwirut2", "start": 2, "formula": "exp(-a*x)/(b+c*x)",
         "status": "failed", "reason": "<script>alert(1)</script>"},
    ], "case_context": {"Chwirut2": {"target_unit": "source coordinates", "truth_status": "Certified fitted reference"}}}
    source = tmp_path / 'scores.json'
    raw = json.dumps(evidence, indent=3).encode()
    source.write_bytes(raw)
    target = write_report(source, tmp_path / 'readout')
    page = target.read_text(encoding='utf-8')
    assert '<svg' in page and 'exp(-a*x)/(b+c*x)' in page
    assert '全観測へのfit（独立testではない）' in page and 'rss_relative_error' in page
    assert '公式開始点 1' in page and '公式開始点 2' in page
    assert '&lt;script&gt;' in page and '<script>alert' not in page
    assert '描画 3 / 保存 3行' in page and 'Certified fitted reference' in page
    assert 'Observed vs predicted · Full-data fit' in page and 'Residuals · Full-data fit' in page
    assert page.count('data-math-axis="x"') == page.count('data-math-axis="y"') == 2
    assert (target.parent / 'evidence.json').read_bytes() == source.read_bytes() == raw
    with pytest.raises(FileExistsError):
        write_report(source, target.parent)


def test_collected_metrics_keep_selection_and_audit_units_separate(tmp_path):
    evidence = {"cases": [{"case": "measured", "target_unit": "Pa", "question": "Frozen representatives"}],
                "attempts": [collection_attempt("model"), collection_attempt(
                    "failed", status="no_eligible_candidate", run_status="blocked",
                    native_execution_status="not_started", candidate_count=0, eligible_candidates=0,
                    candidate_id=None, reason="dimensional contradiction")]}
    for key in ('rmse', 'mae', 'r2', 'coverage', 'selection_rmse', 'error_unit'):
        evidence['attempts'][1].pop(key, None)
    before = deepcopy(evidence)
    page = render(evidence, source_name='source', source_sha256='digest')
    assert '<td>Final</td><td>MPa</td><td>2</td>' in page
    assert '<td>Selection</td><td>Pa</td><td>2000</td>' in page
    assert '探索seed 17' in page and 'known_exposed' in page
    assert 'dimensional contradiction' in page and 'not_started' in page
    assert 'この要約に実測・予測・残差の行配列は含まれません' in page
    assert '<svg' not in page
    assert evidence == before


def test_invalid_attempts_container_is_rejected_before_output(tmp_path):
    source = tmp_path / 'bad.json'
    source.write_text('{"attempts": 4}')
    with pytest.raises(ValueError, match='attempts array'):
        write_report(source, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_unprepared_case_keeps_failure_without_inventing_attempts():
    evidence = {"attempts": [], "cases": [{"case": "No preparation", "planned_attempts": None,
                  "execution_status": "failed", "execution_phase": "prepare", "execution_reason": "bad fixed split"}]}
    before = deepcopy(evidence)
    page = render(evidence, source_name='source', source_sha256='digest')
    assert 'No preparation' in page and 'bad fixed split' in page and 'prepare' in page
    assert '0保存試行' in page and '1ケース' in page
    assert '<svg' not in page and '<article>' not in page
    assert evidence == before


def test_reference_and_observational_truth_are_distinct_and_escaped():
    evidence = {"attempts": [{"dataset": "observed", "start": 1, "formula": 'x', "status": "agreement"},
                             {"dataset": "synthetic", "start": 1, "formula": '2*x', "status": "agreement"}]}
    context = {"observed": {"truth_status": 'No known true formula', "target_unit": 'N'},
               "synthetic": {"truth_status": 'Known generator', "reference_formula": 'y = 2*x',
                             "source": '<img src=x onerror=alert(1)>'}}
    page = render(evidence, source_name='source', source_sha256='digest', context=context)
    assert 'No known true formula' in page and 'Known generator' in page
    assert '生成式 / 公表reference（推定式とは別）' in page
    assert '<img' not in page


def test_plot_handles_invalid_and_extreme_rows_without_changing_data():
    x, y = [-1e308, 0, 1e308, None], [1e308, 0, -1e308, 2]
    before = deepcopy((x, y))
    options = dict(valid=None, identifier='fixture', kind='residual', title='Residuals',
                   unit='m', partition='Final', source_sha256='saved')
    page = observation_figure(x, y, **options)
    assert page.count('data-row=') == 3 and 'Infinity' not in page and 'NaN' not in page
    assert (x, y) == before
    with pytest.raises(ValueError, match='different lengths'):
        observation_figure([1], [1, 2], **options)
    page = observation_figure([1], [None], **options)
    assert '<svg' not in page
