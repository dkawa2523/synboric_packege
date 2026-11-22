import sys
from types import SimpleNamespace

import numpy as np
import pytest
from ml_platform_symbolic.engines import e2e, parfam, rasr, torch_runtime
from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryRequest


@pytest.mark.parametrize("value", [True, 0, -1, 1.5, "2", 3])
def test_thread_limits(monkeypatch, value):
    monkeypatch.setattr(torch_runtime.os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    with pytest.raises(ValueError, match="threads"):
        torch_runtime.thread_count({"threads": value})


@pytest.mark.parametrize("engine", [rasr, parfam, e2e])
@pytest.mark.parametrize("fail", [False, True])
def test_adapter_thread_scope_restores_on_success_and_error(tmp_path, monkeypatch, engine, fail):
    state = {"threads": 8, "dtype": "float32"}
    torch = SimpleNamespace(get_num_threads=lambda: state["threads"], set_num_threads=lambda n: state.update(threads=n),
                            get_default_dtype=lambda: state["dtype"], set_default_dtype=lambda d: state.update(dtype=d),
                            float64="float64")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(torch_runtime.os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    if engine is not e2e:
        monkeypatch.setattr(engine, "validate_request", lambda *args: None)

    def native(*args):
        assert state["threads"] == 2
        if fail:
            raise RuntimeError("native failure")
        return "result"

    monkeypatch.setattr(engine, "_discover", native)
    X = np.array([[0.0], [1.0]])
    request = DiscoveryRequest(
        X, X[:, 0], np.arange(len(X)), [{"id": "x0", "column": "x", "unit": "1"}],
        {"column": "y", "unit": "1"}, ["sub", "div"], {}, 0, {"threads": 2},
    )
    context = DiscoveryContext(tmp_path, assets_dir=tmp_path)
    if fail:
        with pytest.raises(RuntimeError, match="native failure"):
            engine.discover(request, context)
    else:
        assert engine.discover(request, context) == "result"
    assert state["threads"] == 8
    assert state["dtype"] == "float32"


def test_default_one():
    assert torch_runtime.thread_count({}) == 1
