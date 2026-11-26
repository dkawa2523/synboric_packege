"""SI7 adapter boundaries and native arithmetic, not benchmark quality claims."""
import json
from copy import deepcopy
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.constraints import dimensions
from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryRequest
from ml_platform_symbolic.expressions import evaluate
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction
from ml_platform_symbolic.units import DIMENSION_NAMES, SI_BASE_UNITS, unit_dimensions

CASES = [
    pytest.param(["A", "s"], "A*s", "mul", id="charge-current-time"),
    pytest.param(["mol", "kg"], "mol/kg", "div", id="amount-mass-ratio"),
]


def request(tmp_path, inputs, target, operation):
    X = np.random.default_rng(438).uniform(0.3, 2.5, (64, len(inputs)))
    signal = X[:, 0] * X[:, 1] if operation == "mul" else X[:, 0] / X[:, 1]
    variables = [
        {"id": f"x{i}", "column": f"x{i}", "unit": label, "domain": [0.2, 3.0]}
        for i, label in enumerate(inputs)
    ]
    return DiscoveryRequest(
        X, 0.37 + 1.43 * signal, np.arange(len(X)), variables,
        {"column": "y", "unit": target}, ["add", "mul", "div"],
        {"max_nodes": 25}, 17, {},
    ), DiscoveryContext(tmp_path)


def roundtrip(tmp_path, equation, search, X, expected):
    assert dimensions(equation, search.variables, search.target)[0] == "pass"
    schema = {
        "variables": search.variables, "target": search.target,
        "feature_ranges": np.column_stack([search.X.min(axis=0), search.X.max(axis=0)]).tolist(),
    }
    path = save_prediction(tmp_path / "model.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {"scope": "native SI7 mechanism"}))
    saved = load_prediction(path)
    assert saved.equation == equation
    np.testing.assert_allclose(evaluate(equation, X, search.variables), expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(saved.predict(pd.DataFrame(X, columns=[v["column"] for v in search.variables])),
                               expected, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("inputs,target,operation", CASES)
def test_pysr_profiles_project_all_seven_named_axes(tmp_path, inputs, target, operation):
    from ml_platform_symbolic.engines.pysr import unit_profile

    search, _ = request(tmp_path, inputs, target, operation)
    search.options["unit_mode"] = "hard"
    model, fit, evidence = unit_profile(search)
    assert len(DIMENSION_NAMES) == len(SI_BASE_UNITS) == 7
    assert model["dimensional_constraint_penalty"] == float("inf")
    for label, native in zip([*inputs, target], [*fit["X_units"], fit["y_units"]], strict=True):
        expected = " * ".join(
            f"{base}^({power.numerator}/{power.denominator})"
            for base, power in zip(SI_BASE_UNITS, unit_dimensions(label), strict=True) if power
        ) or "1"
        assert native == expected
    assert evidence["native_variable_ids"] == ["x0", "x1"]


@pytest.mark.parametrize("source,target", [("A", "A*s"), ("A", "mol/kg"), ("mol", "A")])
def test_pysr_unique_coefficient_dimensions_retain_added_axes(source, target):
    pytest.importorskip("sympy", reason="Coefficient dimension inference is tested in the PySR runtime")
    from ml_platform_symbolic.engines.pysr import export_expression
    from ml_platform_symbolic.parameters import infer_coefficient_units

    variables = [{"id": "x0", "column": "x", "unit": source}]
    equation = export_expression("2.0*x0+3.0", variables)
    before = deepcopy(equation)
    result = infer_coefficient_units(equation, variables, {"unit": target})
    assert result["status"] == "unique"
    assert equation == before
    expected = tuple(a - b for a, b in zip(unit_dimensions(target), unit_dimensions(source), strict=True))
    assert unit_dimensions(result["units"]["c0"]) == expected
    assert unit_dimensions(result["units"]["c1"]) == unit_dimensions(target)
    for name, label in result["units"].items():
        equation["parameters"][name]["unit"] = label
    assert dimensions(equation, variables, {"unit": target})[0] == "pass"


@pytest.mark.parametrize("inputs,target,operation", CASES)
def test_torchsisso_span_retains_added_axes_and_rejects_missing_basis(tmp_path, inputs, target, operation):
    from ml_platform_symbolic.engines.torchsisso import validate_request

    search, context = request(tmp_path, inputs, target, operation)
    search.options = {"dimensional": True, "n_expansion": 2}
    assert validate_request(search, context)[0]
    search.variables[0]["unit"] = "K"
    with pytest.raises(ValueError, match="outside the rational span"):
        validate_request(search, context)


def test_enumeration_coefficient_units_retain_current_amount_and_cycle():
    from ml_platform_symbolic.engines._enumeration_units import assign_coefficient_units

    slot = {"arguments": [{"name": "u", "unit": "A"}], "unit": "mol/kg*Hz*s"}
    equation = {"schema_version": 3, "ast": {"op": "mul", "args": [{"param": "a"}, {"var": "u"}]},
                "parameters": {"a": {"value": 2.0, "unit": None, "trainable": True}}}
    assign_coefficient_units(equation, slot)
    label = equation["parameters"]["a"]["unit"]
    from ml_platform_symbolic.units import unit_spec
    assert unit_spec(label).cycle == Fraction(1)
    assert unit_dimensions(label) == tuple(a - b for a, b in zip(
        unit_dimensions(slot["unit"]), unit_dimensions("A"), strict=True))


def test_enumeration_uses_local_named_basis_beyond_native_si7():
    from ml_platform_symbolic.engines._enumeration_units import assign_coefficient_units
    from ml_platform_symbolic.units import unit_spec

    slot = {"arguments": [{"name": "u", "unit": "pix/s"}], "unit": "mol"}
    equation = {
        "schema_version": 3,
        "ast": {"op": "add", "args": [
            {"op": "mul", "args": [{"param": "a"}, {"var": "u"}]}, {"param": "b"},
        ]},
        "parameters": {name: {"value": 2.0, "unit": None, "trainable": True} for name in ["a", "b"]},
    }
    assign_coefficient_units(equation, slot)
    assert unit_spec(equation["parameters"]["a"]["unit"]) == unit_spec("mol*s/pix")
    assert unit_spec(equation["parameters"]["b"]["unit"]) == unit_spec("mol")
    assert dimensions(equation, [{"id": "u", "unit": "pix/s"}], {"unit": "mol"})[0] == "pass"
    assert unit_dimensions("pix/s") is None  # Common inference does not widen native SI7 boundaries.


@pytest.mark.native
@pytest.mark.parametrize("inputs,target,operation", CASES)
def test_native_torchsisso_si7_search_and_saved_predictions(tmp_path, inputs, target, operation):
    torch = pytest.importorskip("torch")
    sp = pytest.importorskip("sympy")
    constructor = pytest.importorskip("TorchSisso.DimensionalFeatureSpaceConstruction").feature_space_construction
    from ml_platform_symbolic.engines.torchsisso import discover

    search, context = request(tmp_path, inputs, target, operation)
    search.options = {"dimensional": True, "n_expansion": 2, "n_term": 1, "k": 6}
    result = discover(search, context)
    assert result.candidates, result.summary
    candidate = result.candidates[0]
    assert candidate.native_check["passed"]
    for name, spec in candidate.equation["parameters"].items():
        assert unit_dimensions(spec["unit"]) == unit_dimensions(target if name == "intercept" else "1")
    state = json.loads((tmp_path / "torchsisso_native.json").read_text())["models"][0]
    fresh = np.random.default_rng(815).uniform(0.5, 2.0, (17, len(inputs)))
    # Independent native expansion uses explicitly constructed physical dimensions,
    # not the adapter's projection helper or its descriptor evaluator.
    current, time, amount, mass = sp.symbols("I T N M", positive=True)
    native_units = [current, time] if operation == "mul" else [amount, mass]
    frame = pd.DataFrame(fresh, columns=["x0", "x1"])
    frame.insert(0, "target", np.arange(len(fresh), dtype=float))
    builder = constructor(frame, operators=["+", "*", "/"], no_of_operators=2,
                          dimensionality=[str(unit) for unit in native_units])
    builder.dimensionality = native_units
    features, _, names, vectors = builder.feature_expansion()
    output = current*time if operation == "mul" else amount/mass
    assert all(vectors[names.index(name)] == output for name in state["descriptors"])
    selected = features[:, [names.index(name) for name in state["descriptors"]]]
    expected = (selected @ torch.as_tensor(state["coefficients"], dtype=features.dtype) + state["intercept"]).numpy()
    roundtrip(tmp_path, candidate.equation, search, fresh, expected)
    expected_signal = fresh[:, 0] * fresh[:, 1] if operation == "mul" else fresh[:, 0] / fresh[:, 1]
    np.testing.assert_allclose(expected, 0.37 + 1.43 * expected_signal, rtol=1e-11, atol=1e-12)


@pytest.mark.native
@pytest.mark.parametrize("inputs,target,operation", CASES)
def test_native_pysr_si7_search_and_saved_predictions(tmp_path, monkeypatch, inputs, target, operation):
    pysr = pytest.importorskip("pysr")
    from ml_platform_symbolic.engines.pysr import discover

    original = pysr.PySRRegressor
    native_models = []

    def observe(**kwargs):
        model = original(**kwargs)
        native_models.append(model)
        return model

    monkeypatch.setattr(pysr, "PySRRegressor", observe)
    search, context = request(tmp_path, inputs, target, operation)
    search.limits["max_wall_seconds"] = 120
    search.options = {"unit_mode": "hard", "niterations": 10, "populations": 2,
                      "population_size": 30, "ncycles_per_iteration": 50}
    result = discover(search, context)
    assert result.candidates, result.summary
    assert result.summary["unit_search"]["native_units"]
    valid = [candidate for candidate in result.candidates
             if dimensions(candidate.equation, search.variables, search.target)[0] == "pass"]
    assert valid, result.summary
    candidate = min(valid, key=lambda c: np.linalg.norm(evaluate(c.equation, search.X, search.variables) - search.y))
    assert candidate.native_check["passed"]
    rank = int(candidate.candidate_id.rsplit("/", 1)[-1])
    fresh = np.random.default_rng(815).uniform(0.5, 2.0, (17, len(inputs)))
    expected = native_models[0].predict(fresh, index=rank)
    roundtrip(tmp_path, candidate.equation, search, fresh, expected)


@pytest.mark.native
@pytest.mark.parametrize("inputs,target,operation", CASES)
def test_native_physo_si7_program_and_saved_predictions(tmp_path, inputs, target, operation):
    torch = pytest.importorskip("torch")
    library_module = pytest.importorskip("physo.physym.library")
    from ml_platform_symbolic.engines.physo import _export
    from physo.physym.vect_programs import VectPrograms

    search, _ = request(tmp_path, inputs, target, operation)
    vectors = {f"x{i}": [float(p) for p in unit_dimensions(label)] for i, label in enumerate(inputs)}
    target_vector = [float(p) for p in unit_dimensions(target)]
    lib = library_module.Library(args_make_tokens={
        "op_names": ["add", "mul", "div"], "use_protected_ops": False,
        "input_var_ids": {"x0": 0, "x1": 1}, "input_var_units": vectors,
        "class_free_constants": {"a", "b"},
        "class_free_constants_units": {"a": [0.0] * 7, "b": target_vector},
    }, superparent_units=target_vector)
    for name, vector in vectors.items():
        np.testing.assert_array_equal(lib.lib_tokens[lib.lib_name_to_idx[name]].phy_units, vector)
    np.testing.assert_array_equal(lib.superparent.phy_units, target_vector)
    tokens = ["add", "b", "mul", "a", operation, "x0", "x1"]
    programs = VectPrograms(batch_size=1, max_time_step=len(tokens), library=lib, n_realizations=1)
    programs.set_programs(np.array([[lib.lib_name_to_idx[name] for name in tokens]]))
    for name, value in {"a": 1.43, "b": 0.37}.items():
        token = lib.lib_tokens[lib.lib_name_to_idx[name]]
        programs.free_consts.class_values[0, token.var_id] = value
    program = programs.get_prog(0)
    equation = _export(program, search.variables, {"a": "1", "b": target})
    fresh = np.random.default_rng(815).uniform(0.5, 2.0, (17, len(inputs)))
    expected = program(torch.as_tensor(fresh.T, dtype=torch.float64)).detach().cpu().numpy()
    roundtrip(tmp_path, equation, search, fresh, expected)
