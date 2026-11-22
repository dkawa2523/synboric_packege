"""Unsupported statistical runtimes fail before input or solver calculation."""
import pytest
from ml_platform_symbolic.equation_evaluation.backends import evidence


def test_unsupported_scipy_is_rejected_before_input_or_solver_calculation(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence.scipy, "__version__", "1.99.0")
    monkeypatch.setattr(evidence.chi2, "ppf", lambda *a, **k: pytest.fail("No statistical calculation before runtime validation"))
    monkeypatch.setattr(evidence, "_profile_job", lambda *a, **k: pytest.fail("No profile job before runtime validation"))
    monkeypatch.setattr(evidence, "_execute_profile", lambda *a, **k: pytest.fail("No solver before runtime validation"))
    with pytest.raises(ImportError, match="requires SciPy 1.14.1.*1.99.0"):
        evidence.run({}, [], [], {}, tmp_path, {})
    assert not list(tmp_path.iterdir())


