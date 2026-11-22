import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("benchmark_nist", Path(__file__).parents[1] / "scripts/benchmark_nist.py")
nist = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nist)


@pytest.mark.parametrize("name", nist.CASES)
def test_certified_formula_reproduces_published_objective(name):
    parameters, X, y, rss, lines = nist.parse_nist((nist.DATA / f"{name}.dat").read_bytes())
    prediction = nist.evaluate(nist.equation(nist.CASES[name][0], parameters, 2), X, nist.VARIABLES)
    assert np.sum((prediction - y) ** 2) == pytest.approx(rss, rel=1e-9)
    assert lines["data"][1] - lines["data"][0] + 1 == len(y)


def test_parser_rejects_missing_observation():
    raw = (nist.DATA / "Chwirut2.dat").read_bytes()
    with pytest.raises(ValueError):
        nist.parse_nist(b"\n".join(raw.splitlines()[:-1]))


def test_agreement_keeps_objective_and_prediction_distinct():
    metrics = nist.agreement(np.array([2.0, 3.0]), np.array([1.0, 2.0]), np.array([1.0, 3.0]), 1.0)
    assert metrics["rss_relative_error"] == 0
    assert metrics["prediction_relative_l2"] > 0


@pytest.mark.parametrize("cases", [None, ["Chwirut2"]])
def test_scorer_preserves_selected_rows_without_optimizing(cases, monkeypatch, tmp_path):
    selected = ["Chwirut2"] if cases is None else cases
    references = {}
    for name in selected:
        raw = (nist.DATA / f"{name}.dat").read_bytes()
        (tmp_path / f"{name}.dat").write_bytes(raw)
        parameters, X, y, _, _ = nist.parse_nist(raw)
        references[nist.CASES[name][0]] = (parameters, X, y)
    monkeypatch.setattr(nist, "DATA", tmp_path)
    calls = []

    def certified_fit(equation, X, y, variables, *, max_nfev):
        formula = nist.CASES[selected[len(calls) // 2]][0]
        parameters, expected_X, expected_y = references[formula]
        start = len(calls) % 2
        assert {key: value["value"] for key, value in equation["parameters"].items()} == {
            key: values[start] for key, values in parameters.items()
        }
        np.testing.assert_array_equal(X, expected_X)
        np.testing.assert_array_equal(y, expected_y)
        assert variables == nist.VARIABLES and max_nfev == 1000
        calls.append(formula)
        return nist.equation(formula, parameters, 2)

    monkeypatch.setattr(nist, "fit_coefficients", certified_fit)
    result = nist.run(max_nfev=1000, cases=cases)
    assert len(calls) == len(selected) * 2
    assert [row["dataset"] for row in result["attempts"]] == [name for name in selected for _ in range(2)]
    assert list(result["case_context"]) == selected
    for row in result["attempts"]:
        assert row["status"] == "agreement"
        saved = row["prediction_rows"]
        _, _, observed, _, _ = nist.parse_nist((nist.DATA / f"{row['dataset']}.dat").read_bytes())
        np.testing.assert_array_equal(saved["observed"], observed)
        np.testing.assert_allclose(saved["residual"], observed - np.array(saved["predicted"]))
        assert len(saved["valid"]) == row["rows"] and all(saved["valid"])
        assert "not held-out" in saved["partition"]
        assert "not a true physical law" in result["case_context"][row["dataset"]]["truth_status"]


@pytest.mark.parametrize("cases", [[], ["Chwirut2", "Chwirut2"], ["unknown"], ["Chwirut2", "unknown"]])
def test_invalid_case_selection_rejected_before_reading_or_fitting(cases, monkeypatch, tmp_path):
    monkeypatch.setattr(nist, "DATA", tmp_path)
    monkeypatch.setattr(nist, "fit_coefficients", lambda *args, **kwargs: pytest.fail("must not fit"))
    with pytest.raises(ValueError, match="unique known NIST cases"):
        nist.run(cases=cases)
