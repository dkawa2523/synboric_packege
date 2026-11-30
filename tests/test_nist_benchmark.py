import hashlib
import json

import numpy as np
import pytest

from scripts import benchmark_nist as nist
from scripts.nist_readout import write_report


def test_certified_formula_reproduces_published_objective():
    parameters, X, y, rss, lines = nist.parse_nist(nist.DATA.read_bytes())
    b1, b2, b3 = (parameters[key][2] for key in ("b1", "b2", "b3"))
    x = X[:, 0]
    prediction = np.exp(-b1 * x) / (b2 + b3 * x)
    assert np.sum((prediction - y) ** 2) == pytest.approx(rss, rel=1e-9)
    assert lines["data"][1] - lines["data"][0] + 1 == len(y)


def test_parser_rejects_missing_observation():
    raw = nist.DATA.read_bytes()
    with pytest.raises(ValueError):
        nist.parse_nist(b"\n".join(raw.splitlines()[:-1]))


def test_agreement_keeps_objective_and_prediction_distinct():
    metrics = nist.agreement(np.array([2.0, 3.0]), np.array([1.0, 2.0]), np.array([1.0, 3.0]), 1.0)
    assert metrics["rss_relative_error"] == 0
    assert metrics["prediction_relative_l2"] > 0


def test_changed_source_is_refused_before_fitting(monkeypatch, tmp_path):
    modified = tmp_path / "Chwirut2.dat"
    modified.write_bytes(nist.DATA.read_bytes() + b"\n")
    monkeypatch.setattr(nist, "DATA", modified)
    monkeypatch.setattr(nist, "fit_coefficients", lambda *args, **kwargs: pytest.fail("must not fit"))
    with pytest.raises(ValueError, match="source hash mismatch"):
        nist.run()


def test_report_binds_published_reference_and_official_starts_to_saved_observation_figures(tmp_path):
    evidence = nist.run()
    parameters, X, observed, _, _ = nist.parse_nist(nist.DATA.read_bytes())
    case = evidence["case_context"]
    assert case["rows"] == 54 and "not a true physical law" in case["truth_status"]
    assert [row["start"] for row in evidence["attempts"]] == [1, 2]
    for start, row in enumerate(evidence["attempts"]):
        assert row["status"] == "agreement"
        assert row["initial"] == {key: value[start] for key, value in parameters.items()}
        b1, b2, b3 = (row["parameters"][key] for key in ("b1", "b2", "b3"))
        x = X[:, 0]
        expected = np.exp(-b1 * x) / (b2 + b3 * x)
        saved = row["prediction_rows"]
        np.testing.assert_array_equal(saved["observed"], observed)
        np.testing.assert_allclose(saved["predicted"], expected, rtol=1e-13)
        np.testing.assert_allclose(saved["residual"], observed - expected, atol=1e-13, rtol=1e-13)
        assert saved["valid"] == [True] * len(observed)
        assert "not held-out" in saved["partition"]
    failed = evidence["attempts"][1]
    failed.update(status="failed", reason="<script>alert(1)</script>")
    for key in ("prediction_rows", "parameters", "prediction_relative_l2", "rss", "rss_relative_error"):
        del failed[key]
    source = tmp_path / "results.json"
    raw = json.dumps(evidence, indent=3).encode()
    source.write_bytes(raw)
    report = write_report(tmp_path)
    page = report.read_text(encoding="utf-8")
    assert nist.FORMULA in page
    assert "全観測へのfit（独立testではない）" in page
    assert "公式開始点 1 · agreement" in page and "公式開始点 2 · failed" in page
    assert "&lt;script&gt;" in page and "<script>alert" not in page
    assert page.count("描画 54 / 保存 54 行") == 2
    assert "照合上限" in page and "rss_relative_error" in page
    assert "Observed vs predicted · Full-data fit" in page and "Residuals · Full-data fit" in page
    assert page.count('data-math-axis="x"') == page.count('data-math-axis="y"') == 2
    assert 'href="results.json"' in page and hashlib.sha256(raw).hexdigest() in page
    assert set(tmp_path.iterdir()) == {source, report} and source.read_bytes() == raw
    with pytest.raises(FileExistsError):
        write_report(tmp_path)
    incomplete = tmp_path / "truncated"
    incomplete.mkdir()
    evidence["attempts"][0]["prediction_rows"]["observed"].pop()
    (incomplete / "results.json").write_text(json.dumps(evidence), encoding="utf-8")
    with pytest.raises(ValueError, match="every published observation"):
        write_report(incomplete)
    assert not (incomplete / "report.html").exists()
