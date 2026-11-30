from pathlib import Path

import numpy as np
import pytest

from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryRequest


def request(X, y, operators, options=None, **limits):
    variables = [{"id": f"x{i}", "column": f"x{i}", "unit": "1", "domain": None}
                 for i in range(X.shape[1])]
    return DiscoveryRequest(X, y, np.arange(len(y)), variables, {"column": "y", "unit": "1"},
                            operators, {"max_wall_seconds": 60, "max_nodes": 45, **limits}, 731, options or {})


def test_pysr_review_checks_native_source_budget(tmp_path):
    from ml_platform_symbolic.engines import pysr

    X = np.arange(12.0).reshape(-1, 1)
    problem = request(X, X[:, 0], ["add"], max_nodes=3)
    with pytest.raises(ValueError, match="requires at least 7 source nodes"):
        pysr.validate_request(problem, DiscoveryContext(tmp_path))


def test_torchsisso_review_checks_required_affine_operators(tmp_path):
    from ml_platform_symbolic.engines import torchsisso

    X = np.exp(np.linspace(0.12, 1.2, 20)).reshape(-1, 1)
    problem = request(X, 2.7 * np.log(X[:, 0]) + 0.31, ["log"])
    with pytest.raises(NotImplementedError, match="require add and mul"):
        torchsisso.validate_request(problem, DiscoveryContext(tmp_path))


def test_e2e_width_limit_for_explicit_native_inputs(tmp_path):
    from ml_platform_symbolic.engines import e2e

    X = np.arange(36.0).reshape(3, 12)
    problem = request(X, X[:, 0], ["add", "sub", "div"], allowed_variables=["x10", "x1"])
    prepared, template = e2e.validate_request(problem, DiscoveryContext(tmp_path))
    assert template is None
    indices = prepared[2]
    assert indices == [1, 10]
    np.testing.assert_array_equal(problem.X, X)


def test_physo_review_checks_batch_and_risk_together(tmp_path):
    from ml_platform_symbolic.engines import physo

    X = np.arange(12.0).reshape(-1, 1)
    problem = request(X, X[:, 0], ["add"], {"batch_size": 8})
    with pytest.raises(ValueError, match="batch_size=8.*risk_factor=0.05.*zero elite"):
        physo.validate_request(problem, DiscoveryContext(tmp_path))


@pytest.mark.native
def test_physo_native_empty_front_is_completed_without_candidate(tmp_path, monkeypatch):
    native = pytest.importorskip("physo")
    from ml_platform_symbolic.engines import physo

    # Reproduce the fixed native return path's attempt to get the best program
    # when learning supplies no positive reward; avoid depending on sampling.
    def without_positive_reward(*args, get_run_logger, **kwargs):
        logger = get_run_logger()
        _, programs, _, _ = logger.get_pareto_front()
        return programs[-1], logger

    monkeypatch.setattr(native, "SR", without_positive_reward)
    X = np.arange(12.0).reshape(-1, 1)
    result = physo.discover(request(X, X[:, 0], ["add"]), DiscoveryContext(tmp_path))
    assert not result.candidates and result.summary["native_execution_status"] == "completed"
    assert result.summary["termination_reason"] == "no_positive_reward"


@pytest.mark.native
def test_e2e_no_ref_and_export_ignore_excluded_feature(tmp_path):
    pytest.importorskip("symbolicregression")
    assets = Path("pretrained/e2e").resolve()
    if not (assets / "model1.pt").is_file():
        pytest.skip("Run explicit official E2E asset setup")

    from ml_platform_symbolic.data import read_json
    from ml_platform_symbolic.engines import e2e
    from ml_platform_symbolic.expressions import inspect_equation

    x = np.linspace(0.6, 2.4, 41)
    y = np.sin(2.1 * x) + 0.2 * x
    options = {"beam_size": 2, "n_trees_to_refine": 1, "refinement_seconds": 0.1, "max_generated_output_len": 45}
    no_ref = []
    for index, excluded in enumerate([y, np.random.default_rng(123).normal(size=len(x))]):
        problem = request(np.column_stack([excluded, x]), y, ["add", "sub", "mul", "div", "sin"],
                          options, allowed_variables=["x1"])
        context = DiscoveryContext(tmp_path / str(index), assets_dir=assets)
        result = e2e.discover(problem, context)
        assert result.candidates and result.summary["native_input_columns"] == ["x1"]
        assert all(c.native_check["passed"] and inspect_equation(c.equation, problem.variables)["variables"] <= {"x1"}
                   for c in result.candidates)
        raw = read_json(result.native_artifacts["native_candidates"])
        assert raw["X_variables"] == ["x1"]
        no_ref.append({c["prefix"] for c in raw["candidates"] if c["refinement_type"] == "NoRef"})
    assert no_ref[0] and no_ref[0] == no_ref[1]


@pytest.mark.native
def test_dimensional_torchsisso_preserves_log_and_invalid_probe_mask(tmp_path):
    pytest.importorskip("TorchSisso")
    from ml_platform_symbolic.engines import torchsisso
    from ml_platform_symbolic.expressions import evaluate, evaluate_native

    X = np.exp(np.linspace(0.14, 1.6, 12)).reshape(-1, 1)
    problem = request(X, np.log(X[:, 0]), ["log", "mul", "add"],
                      {"dimensional": True, "n_expansion": 2, "n_term": 1, "k": 3})
    result = torchsisso.discover(problem, DiscoveryContext(tmp_path))
    assert result.status == "ok" and len(result.candidates) == 1
    candidate = result.candidates[0]
    assert candidate.native_check["finite_and_signed_nonfinite_masks_match"]
    probes = np.array([[-1.0], [0.0], [2.0]])
    assert np.isneginf(evaluate_native(candidate.equation, probes, problem.variables)[1])
    np.testing.assert_allclose(evaluate(candidate.equation, probes, problem.variables), [np.nan, np.nan, np.log(2)])


@pytest.mark.native
def test_parfam_filter_keeps_unconstrained_native_objective(tmp_path, monkeypatch):
    parfam_native = pytest.importorskip("parfam")
    from ml_platform_symbolic.engines import parfam

    class ObservedObjective(Exception):
        pass

    seen = []

    def observe_fit(*args, **kwargs):
        objective = kwargs["custom_loss"]
        seen.append(None if objective is None else (objective.enforce, objective.compiled["points"]))
        raise ObservedObjective

    monkeypatch.setattr(parfam_native.ParFamWrapper, "fit", observe_fit)
    X = np.linspace(0.1, 2, 16).reshape(-1, 1)
    for mode, constraint in [("search", {}), ("filter", {"probes": [{"x0": 0.5}]}),
                             ("search", {"probes": [{"x0": 0.5}]})]:
        problem = request(X, X[:, 0] ** 2 + 0.5, ["add", "mul", "pow_int"], {"family": "polynomial"},
                          response_mode=mode, **constraint)
        with pytest.raises(ObservedObjective):
            parfam.discover(problem, DiscoveryContext(tmp_path))
    assert seen == [None, None, (True, [[0.5]])]


@pytest.mark.native
def test_parfam_inner_denominator_is_pointwise_through_saved_prediction(tmp_path):
    import pandas as pd
    from ml_platform_symbolic.engines.parfam import _export
    from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction

    torch = pytest.importorskip("torch")
    native = pytest.importorskip("parfam.parfam_torch")

    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        model = native.ParFamTorch(n_input=1, degree_input_numerator=1, degree_output_numerator=1,
                                   functions=[torch.sin], function_names=["sin"], degree_input_denominator=1,
                                   degree_output_denominator=0, width=1, device="cpu", stabilize_denominator=False)
        coefficients = torch.tensor([1., 0., 0., 1., 0., 1., 0.])

        def predict(X):
            return model.predict(coefficients, torch.as_tensor(X)).detach().numpy()

        X = np.array([[0.], [.5], [1.]])
        expected = np.r_[np.nan, np.sin([2., 1.])]
        np.testing.assert_allclose(predict(X), expected)
        np.testing.assert_allclose(np.concatenate([predict(X[i:i+1]) for i in range(len(X))]), expected)
        variables = [{"id": "x", "column": "x", "unit": "1"}]
        equation = _export(model, coefficients.numpy(), variables, ["sin"])
        receiver = Prediction.bind({"id": "inner_rational", "kind": "explicit", "equation": equation},
                                   {"variables": variables, "target": {"column": "y", "unit": "1"},
                                    "feature_ranges": [[.2, 2.]]})
        path = save_prediction(tmp_path / "prediction.json", receiver)
        result = load_prediction(path).evaluate_rows(pd.DataFrame(X, columns=["x"]))
        assert result["valid"].tolist() == [False, True, True]
        np.testing.assert_allclose(result["prediction"], expected)
    finally:
        torch.set_default_dtype(previous_dtype)
