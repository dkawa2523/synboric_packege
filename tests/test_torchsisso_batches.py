"""Native subset parity and bounded batching; no row/candidate budget changes."""

import hashlib
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ml_platform_symbolic.engines import torchsisso_budget as budget

pytestmark = pytest.mark.native


def original_class(filename):
    module = importlib.import_module("TorchSisso." + filename.removesuffix(".py"))
    original = Path(module.__file__).with_suffix(".py.original").read_bytes()
    assert hashlib.sha256(original).hexdigest() == budget.HASHES[filename]
    if filename == "Regressor.py":
        from ml_platform_symbolic.engines.torchsisso_precision import instrument

        source = instrument(original.decode())
    else:
        source = original.decode()
    namespace = {"__name__": "native_unbatched_reference"}
    exec(compile(source, filename, "exec"), namespace)
    return namespace["Regressor"]


def models(regressor):
    """Observe real native locals in either source without parsing equation text."""
    import sys

    if hasattr(type(regressor), "symbolic_handoff_precision_version"):
        regressor.regressor_fit()
        return regressor.portable_models_
    results = []
    outer, higher = type(regressor).regressor_fit.__code__, type(regressor).higher_dimension.__code__

    def observe(frame, event, value):
        if event == "call" and frame.f_code is higher and not results:
            first(frame.f_back.f_locals)
        elif event == "return" and value is not None and frame.f_code is higher:
            values = frame.f_locals
            results.append(
                {
                    "indices": values["indices_min"].reshape(-1).tolist(),
                    "coefficients": values["non_std_coeff"].reshape(-1).tolist(),
                    "intercept": float(values["non_std_intercept"]),
                }
            )
        elif event == "return" and value is not None and frame.f_code is outer and not results:
            first(frame.f_locals)

    def first(values):
        index = int(values["selected_index"])
        results.append(
            {
                "indices": [index],
                "coefficients": [(values["coef"][1] / regressor.x_std[index]).item()],
                "intercept": float(values["intercept"]),
            }
        )

    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        regressor.regressor_fit()
    finally:
        sys.setprofile(previous)
    return results


@pytest.mark.parametrize("filename", ["Regressor.py", "Regressor_dimension.py"])
@pytest.mark.parametrize("terms", [2, 3])
def test_chunked_native_subset_selection_matches_pinned_unbatched(filename, terms, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("TorchSisso")
    torch.set_num_threads(1)
    rng = np.random.default_rng(593)
    x = torch.tensor(rng.normal(size=(96, 7)), dtype=torch.float64)
    y = 0.47 + 1.13 * x[:, 0] - 0.81 * x[:, 1] + 0.029 * x[:, 2] + torch.tensor(rng.normal(0, 0.003, 96))
    names = [f"x{i}" for i in range(x.shape[1])]
    kwargs = {"dimension": terms, "sis_features": 3}
    if filename == "Regressor_dimension.py":
        sp = pytest.importorskip("sympy")
        kwargs.update(dimensionality=[sp.Symbol("L")] * len(names), output_dim=sp.Symbol("L"))
    baseline = original_class(filename)(x.clone(), y.clone(), names.copy(), **kwargs)
    expected = models(baseline)
    # Force batches of at most two to exercise winner transfer repeatedly.
    monkeypatch.setattr(budget, "SOLVE_BATCH_BYTES", 96 * 8 * (2 * terms + 6) * 2)
    native = importlib.import_module("TorchSisso." + filename.removesuffix(".py")).Regressor
    actual_reg = native(x.clone(), y.clone(), names.copy(), **kwargs)
    actual = models(actual_reg)
    assert len(actual) == len(expected) == terms
    for a, e in zip(actual, expected, strict=True):
        assert a["indices"] == e["indices"]
        np.testing.assert_allclose(a["coefficients"], e["coefficients"], rtol=2e-12, atol=2e-12)
        assert a["intercept"] == pytest.approx(e["intercept"], rel=2e-12, abs=2e-12)
        pa = a["intercept"] + x[:, a["indices"]].numpy() @ a["coefficients"]
        pe = e["intercept"] + x[:, e["indices"]].numpy() @ e["coefficients"]
        np.testing.assert_allclose(pa, pe, rtol=2e-12, atol=2e-12)
        assert np.array_equal(np.isfinite(pa), np.isfinite(pe))
    np.testing.assert_allclose(actual_reg.residual, baseline.residual, rtol=2e-12, atol=2e-12)


def test_combinations_preserve_native_position_order_repeats_and_budget(monkeypatch):
    torch = pytest.importorskip("torch")
    indices = torch.tensor([3.0, 1.0, 1.0, 0.0])
    reg = SimpleNamespace(y=torch.ones(10), x_standardized=torch.ones((10, 4)), node_budget=None)
    monkeypatch.setattr(budget, "SOLVE_BATCH_BYTES", 1)
    batches = list(budget.combination_batches(reg, indices, 2))
    assert all(len(batch) == 1 for batch in batches)
    assert torch.equal(torch.cat(batches), torch.combinations(indices, 2))
    reg.node_budget = budget.NodeBudget(11, lambda _: 1)
    reg.node_costs, reg.node_budget_events = [1, 2, 3, 4], []
    actual = torch.cat(list(budget.combination_batches(reg, indices, 2)))
    expected = [
        row for row in torch.combinations(indices, 2).tolist() if reg.node_budget.admissible(row, reg.node_costs)
    ]
    assert actual.tolist() == expected
    assert reg.node_budget_events == [{"proposed": 6, "feasible": len(expected)}]


def test_native_equal_error_keeps_first_combination_across_batches(monkeypatch):
    torch = pytest.importorskip("torch")
    x = torch.arange(1.0, 11.0).unsqueeze(1).repeat(1, 4)
    reg = SimpleNamespace(
        y=torch.zeros(10), y_centered=torch.zeros(10), x_standardized=x, node_budget=None, device="cpu"
    )
    monkeypatch.setattr(budget, "SOLVE_BATCH_BYTES", 1)
    indices = torch.tensor([3.0, 1.0, 0.0, 2.0])
    selected, coefficients = budget.least_squares_subset(reg, budget.combination_batches(reg, indices, 2))
    assert selected.tolist() == [3, 1]
    assert torch.equal(coefficients, torch.zeros_like(coefficients))


@pytest.mark.parametrize("filename", ["Regressor", "Regressor_dimension"])
def test_constrained_sis_uses_all_same_subsets_across_batch_sizes(filename, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("TorchSisso")
    from ml_platform_symbolic.engines.torchsisso_response import ResponseSearch
    from ml_platform_symbolic.response_search import compile_response_constraints

    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 3))
    y = 0.3 + x[:, 0] - 0.6 * x[:, 1]
    variables = [{"id": f"x{i}", "column": f"x{i}", "unit": "1"} for i in range(3)]
    request = SimpleNamespace(
        X=x,
        y=y,
        variables=variables,
        target={"unit": "1"},
        limits={"probes": [{"x0": 0.0, "x1": 0.0, "x2": 0.0}], "response_bounds": [0.0, 0.1]},
    )
    compiled = compile_response_constraints(request)
    native = importlib.import_module("TorchSisso." + filename).Regressor
    results = []
    for batch_bytes in [2**30, 1]:
        monkeypatch.setattr(budget, "SOLVE_BATCH_BYTES", batch_bytes)
        response = ResponseSearch(compiled, lambda names: np.zeros((1, len(names))))
        kwargs = {
            "dimension": 2,
            "sis_features": 2,
            "node_budget": budget.NodeBudget(100, lambda _: 1),
            "response_search": response,
        }
        if filename.endswith("dimension"):
            sp = pytest.importorskip("sympy")
            kwargs.update(dimensionality=[sp.Symbol("1")] * 3, output_dim=sp.Symbol("1"))
        reg = native(torch.tensor(x), torch.tensor(y), [v["id"] for v in variables], **kwargs)
        reg.regressor_fit()
        results.append((reg.portable_models_, response.counts, reg.residual.numpy()))
    expected, actual = results
    assert actual[1] == expected[1]
    assert len(actual[0]) == len(expected[0])
    for a, e in zip(actual[0], expected[0], strict=True):
        assert a["indices"] == e["indices"]
        np.testing.assert_allclose(a["coefficients"], e["coefficients"], rtol=1e-12, atol=1e-12)
        assert a["intercept"] == pytest.approx(e["intercept"], rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(actual[2], expected[2], rtol=1e-12, atol=1e-12)
