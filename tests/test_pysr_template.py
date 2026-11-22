from types import SimpleNamespace

import numpy as np
import pytest
from ml_platform_symbolic.engines.pysr_template import export_slot_tree, template_specification
from ml_platform_symbolic.expressions import evaluate


def literal(value):
    return SimpleNamespace(degree=0, constant=True, val=value)


def feature(index):
    return SimpleNamespace(degree=0, constant=False, feature=index)


def operator(index, *children):
    return SimpleNamespace(degree=len(children), op=index, l=children[0], r=children[-1])


def test_template_native_leaf_values_and_structural_integer_power():
    tree = operator(1, literal(1.2345678901234567), operator(1, feature(1)))
    equation = export_slot_tree(tree, [{"name": "u"}], {1: ["square"], 2: ["*"]})
    X = np.array([[-2.0], [0.0], [1.37]])
    np.testing.assert_allclose(evaluate(equation, X, [{"id": "u"}]), 1.2345678901234567 * X[:, 0] ** 2)
    assert len(equation["parameters"]) == 1
    assert equation["parameters"]["c0"]["value"] == 1.2345678901234567
    with pytest.raises(ValueError, match="formal arity"):
        export_slot_tree(feature(2), [{"name": "u"}], {1: [], 2: []})


def specification():
    return {
        "ast": {"op": "add", "args": [{"slot": "f", "args": [{"var": "x0"}]}, {"param": "b"}]},
        "slots": {"f": {"arguments": [{"name": "u", "unit": "1"}], "allowed_operators": ["add"]}},
        "parameters": {
            "a": {"value": 2.0, "trainable": True, "bounds": [None, None]},
            "b": {"derived_from": {"op": "mul", "args": [{"param": "a"}, {"const": 3.0}]}},
        },
    }


@pytest.mark.parametrize("initialization", [None, "native"])
def test_template_renderer_expands_dependencies(initialization):
    template = specification()
    spec, mapping = template_specification(template, [{"id": "x0"}], ["add"], parameter_initialization=initialization)
    assert spec["parameters"] == {"parameter0": 1}
    assert "parameter0[1]" in spec["combine"]
    assert mapping["slots"] == {"f": "slot0"}
    assert spec.get("initial_values") == ({"parameter0": 2.0} if initialization is None else None)


@pytest.mark.parametrize("bounds", [[0, None], [None, 4], [0, 4]])
def test_template_preserves_outer_parameter_bounds(bounds):
    template = specification()
    template["parameters"]["a"]["bounds"] = bounds
    spec, _ = template_specification(template, [{"id": "x0"}], ["add"])
    assert spec["parameter_bounds"] == {"parameter0": tuple(bounds)}
    assert spec["initial_values"] == {"parameter0": 2.0}


def test_native_slot_units_are_not_inferred_for_dimensioned_coefficients():
    unitless = export_slot_tree(literal(2.0), [{"name": "u", "unit": "1"}], {1: [], 2: []}, output_unit="1")
    assert unitless["parameters"]["c0"]["unit"] == "1"
    assert unitless["parameters"]["c0"]["unit_origin"] == "declared_dimensionless_template_slot_convention"
    dimensional = export_slot_tree(literal(2.0), [{"name": "u", "unit": "m"}], {1: [], 2: []}, output_unit="m")
    assert dimensional["parameters"]["c0"]["unit"] is None


def test_named_component_renders_its_ast():
    template = specification()
    template["components"] = {"term": {"ast": template["ast"], "description": "shared form"}}
    template["ast"] = {"ref": "term"}
    spec, _ = template_specification(template, [{"id": "x0"}], ["add"], parameter_initialization="native")
    assert "slot0(input0)" in spec["combine"]


def test_unverified_native_version_rejects_before_model_construction(monkeypatch, tmp_path):
    import sys

    from ml_platform_symbolic.engines import pysr as adapter
    from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryRequest

    constructed = []
    monkeypatch.setitem(sys.modules, "pysr", SimpleNamespace(PySRRegressor=lambda **kwargs: constructed.append(kwargs)))
    monkeypatch.setattr(adapter, "version", lambda name: "2.8.0")
    X = np.arange(3.0)[:, None]
    request = DiscoveryRequest(
        X, X[:, 0], np.arange(len(X)),
        options={"template_parameter_initialization": "native"},
        operators=["add"],
        limits={"max_wall_seconds": 100, "max_nodes": 30},
        equation_template=specification(),
        variables=[{"id": "x0", "column": "x", "unit": "1"}],
        target={"column": "y", "unit": "1"},
        seed=42,
    )
    for slot in request.equation_template["slots"].values():
        slot["max_nodes"] = 8  # Normalized requests declare this search limit.
    with pytest.raises(NotImplementedError, match="2.7.2"):
        adapter.discover(request, DiscoveryContext(tmp_path))
    assert not constructed


@pytest.mark.parametrize("restriction", ["bounds", "equal_bounds", "multiprocessing", "slot_operators", "complete_form"])
def test_unsupported_template_rejects_before_dependency_access(monkeypatch, tmp_path, restriction):
    import builtins

    from ml_platform_symbolic.engines import pysr as adapter

    request = unsupported_request(restriction)
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in {"pysr", "juliacall"}:
            pytest.fail("Unsupported request initialized an optional native runtime")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(adapter, "version", lambda name: pytest.fail("Preflight accessed native dependency metadata"))
    with pytest.raises(NotImplementedError):
        adapter.discover(request, SimpleNamespace(work_dir=tmp_path))


def unsupported_request(restriction):
    template = specification()
    options = {"template_parameter_initialization": "native"}
    if restriction in {"bounds", "multiprocessing"}:
        template["parameters"]["a"]["bounds"] = [0, None]
        if restriction == "multiprocessing":
            options = {"parallelism": "multiprocessing"}
    elif restriction == "equal_bounds":
        template["parameters"]["a"]["bounds"] = [2.0, 2.0]
        options = {}
    elif restriction == "slot_operators":
        template["slots"]["f"]["allowed_operators"] = ["mul"]
    elif restriction == "complete_form":
        template["slots"] = {}
    return SimpleNamespace(
        options=options,
        operators=["add"],
        limits={"max_wall_seconds": 30, "max_nodes": 20},
        equation_template=template,
        variables=[{"id": "x0"}],
    )


@pytest.mark.parametrize(
    "engine,restriction",
    [
        ("pysr", "bounds"),
        ("pysr", "equal_bounds"),
        ("pysr", "multiprocessing"),
        ("pysr", "slot_operators"),
        ("pysr", "complete_form"),
        ("known_form", "slots"),
    ],
)
def test_unsupported_template_subprocess_records_not_started(tmp_path, engine, restriction):
    import os
    import subprocess
    import sys

    from ml_platform_symbolic.data import read_json, write_json

    request = unsupported_request(restriction)
    # A native import would fail even if the optional dependency were installed.
    (tmp_path / "pysr.py").write_text("raise RuntimeError('native import reached')\n")
    train = tmp_path / "train.npz"
    np.savez(train, X=np.ones((2, 1)), y=np.ones(2), row_ids=np.array(["a", "b"]))
    job = write_json(
        tmp_path / "job.json",
        {
            "train": str(train),
            "variables": request.variables,
            "target": {"id": "y"},
            "operators": request.operators,
            "limits": {**request.limits, "equation_template": request.equation_template},
            "seed": 7,
            "options": request.options if engine == "pysr" else {},
            "engine": engine,
        },
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path])}
    result = subprocess.run(
        [sys.executable, "-m", "ml_platform_symbolic.engines.worker", str(job)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    summary = read_json(tmp_path / "engine_summary.json")
    assert summary["status"] == "blocked"
    assert summary["native_execution_status"] == "not_started"
    assert "native import reached" not in summary["reason"]
    assert not (tmp_path / "candidates.jsonl").exists()


@pytest.mark.native
def test_pysr_native_candidate_creation_uses_declared_values():
    from pysr.julia_import import jl

    from ml_platform_symbolic.engines.pysr_template_spec import DeclaredTemplateExpressionSpec

    template = specification()
    template["parameters"]["offset"] = {"value": -13.75, "trainable": True}
    template["ast"] = {"op": "add", "args": [template["ast"], {"param": "offset"}]}
    spec, _ = template_specification(template, [{"id": "x0"}], ["add"])
    expression_spec = DeclaredTemplateExpressionSpec(**spec).julia_expression_spec()
    create = jl.seval("""spec -> begin
        SR = SymbolicRegression
        dataset = SR.Dataset(ones(1, 3), ones(3))
        options = SR.Options(; binary_operators=[+], expression_spec=spec)
        SR.ExpressionBuilderModule.create_expression(SR.Node{Float64}(; val=0.0), options, dataset)
    end""")
    candidate = create(expression_spec)
    assert list(candidate.metadata.parameters.parameter0) == [2.0]
    assert list(candidate.metadata.parameters.parameter2) == [-13.75]


@pytest.mark.native
def test_pysr_box_keeps_parent_and_handles_infinite_loss():
    from pysr.julia_import import jl

    from ml_platform_symbolic.engines.pysr_template_spec import DeclaredTemplateExpressionSpec

    template = specification()
    template["parameters"]["a"].update(value=0.4, bounds=[0.0, 1.0])
    spec, _ = template_specification(template, [{"id": "x0"}], ["add"])
    expression_spec = DeclaredTemplateExpressionSpec(**spec).julia_expression_spec()
    probe = jl.seval("""spec -> begin
        SR = SymbolicRegression
        DE = SR.TemplateExpressionModule.DE
        data = SR.Dataset(ones(1, 3), ones(3))
        seen_infinite = Ref(false)
        objective_calls = Ref(0)
        function objective(tree, data, options)
            objective_calls[] += 1
            coefficient = only(SR.get_metadata(tree).parameters.parameter0)
            @assert 0.0 <= coefficient <= 1.0
            if coefficient >= 0.5
                seen_infinite[] = true
                return Inf
            end
            return (coefficient - 0.7)^2
        end
        options = SR.Options(; binary_operators=[+], expression_spec=spec, loss_function_expression=objective)
        parent = SR.PopMember(data, SR.Node{Float64}(feature=1), options; deterministic=true)
        scratch = DE.copy_into!(DE.allocate_container(parent.tree), parent.tree)
        vector(tree) = SR.get_metadata(tree).parameters.parameter0._data
        @assert vector(scratch) !== vector(parent.tree)
        # The pinned native mutation negates when its draw exceeds this value.
        mutation = SR.ConstantMutation(; probability_negate=0.0)
        native = invoke(
            SR.mutate!,
            Tuple{SR.AbstractExpression,SR.AbstractPopMember,SR.ConstantMutation,SR.AbstractOptions},
            copy(parent.tree), parent, mutation, options; trace=nothing,
        )
        @assert only(vector(native.tree)) < 0.0
        result = SR.mutate!(scratch, parent, mutation, options; trace=nothing)
        old = only(vector(parent.tree))
        proposed = only(vector(result.tree))
        member = SR.PopMember(data, SR.Node{Float64}(feature=1), options; deterministic=true)
        before = objective_calls[]
        optimized, count = SR.optimize_constants(data, member, options)
        @assert count == objective_calls[] - before
        (old, proposed, only(vector(optimized.tree)), optimized.loss, count, seen_infinite[])
    end""")
    old, proposed, fitted, loss, count, seen_infinite = probe(expression_spec)
    assert old == proposed == 0.4
    assert 0.4 <= fitted < 0.5 and np.isfinite(loss) and count > 0
    assert seen_infinite


@pytest.mark.native
@pytest.mark.parametrize("parallelism", ["serial", "multithreading"])
def test_pysr_joint_box_fits_closed_endpoint_and_mixed_bounds(tmp_path, parallelism):
    import pandas as pd
    from scipy.linalg import hadamard
    from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryRequest
    from ml_platform_symbolic.engines.pysr import discover
    from ml_platform_symbolic.equation_templates import validate_template
    from ml_platform_symbolic.model import load_model, save_model

    variables = [{"id": f"x{i}", "column": f"feature{i}", "unit": "1"} for i in range(5)]
    target = {"column": "signal", "unit": "1"}
    upper = 10.00000001
    bounds = [(10.0, upper), (None, 0.0), (None, None), (0.25, 0.25)]
    initial = [10.000000005, -1.0, 4.0, 0.25]
    operators = ["add", "mul"]
    template_ast = {"slot": "f", "args": [{"var": "x0"}]}
    parameters = {}
    for i, (interval, start) in enumerate(zip(bounds, initial, strict=True), 1):
        name = f"a{i}"
        parameters[name] = {"value": start, "bounds": list(interval), "trainable": i != 4, "unit": "1"}
        term = {"op": "mul", "args": [{"param": name}, {"var": f"x{i}"}]}
        template_ast = {"op": "add", "args": [template_ast, term]}
    template = validate_template({
        "coordinate_space": "working",
        "knowledge": {"kind": "requirement", "statement": "Joint unknown response and bounded outer coefficients"},
        "ast": template_ast,
        "slots": {"f": {"arguments": [{"name": "u", "unit": "1"}], "unit": "1",
                        "max_nodes": 1, "allowed_operators": operators}},
        "parameters": parameters,
    }, variables, target, operators, {})
    # Orthogonal Train features give a known constrained optimum with two active endpoints.
    train = hadamard(16)[:, 1:6].astype(float)
    y = train @ np.array([0.0, 11.0, 1.0, -0.37, 0.25])
    request = DiscoveryRequest(train, y, np.arange(len(y)), variables, target, operators,
                               {"max_nodes": 25, "max_wall_seconds": 90}, 17,
                               {"seconds": 45, "niterations": 6, "populations": 2,
                                "population_size": 25, "ncycles_per_iteration": 30,
                                "parallelism": parallelism, "optimizer_f_calls_limit": 1000},
                               equation_template=template)
    result = discover(request, DiscoveryContext(tmp_path))
    assert result.candidates, result.summary
    runtime = result.summary["template_native_support"]["outer_parameter_bounds_runtime"]
    assert runtime["SymbolicRegression"] == "2.7.2" and runtime["Optim"] == "2.2.2"
    assert len(runtime["extension_sha256"]) == 64
    assert result.summary["native_search_limits"]["optimizer_f_calls_limit"] == 1000
    assert all(candidate.native_check["passed"] for candidate in result.candidates)
    for candidate in result.candidates:
        for key, declaration in parameters.items():
            saved = candidate.equation["parameters"][key]
            assert saved["bounds"] == declaration["bounds"]
            lo, hi = saved["bounds"]
            assert lo is None or lo <= saved["value"]
            assert hi is None or saved["value"] <= hi
    best = min(result.candidates, key=lambda c: np.mean((evaluate(c.equation, train, variables) - y)**2))
    equation = best.equation
    actual = [equation["parameters"][name]["value"] for name in parameters]
    assert actual[0] == upper
    assert actual[1] == 0.0
    np.testing.assert_allclose(actual[2:], [-0.37, 0.25], rtol=0.0, atol=1e-6)
    holdout = np.random.default_rng(119).uniform(-1, 1, (16, 5))
    path = save_model(tmp_path / "box.zip", equation,
                      {"variables": variables, "target": target, "feature_ranges": [[-1., 1.]] * 5}, {})
    model = load_model(path)
    assert model.equation == equation
    prediction = model.predict(pd.DataFrame(holdout, columns=[v["column"] for v in variables]))
    np.testing.assert_allclose(prediction, holdout @ np.array([0.0, upper, 0.0, -0.37, 0.25]), atol=1e-6)


@pytest.mark.native
@pytest.mark.parametrize("gain_bounds", [[None, None], [0.0, 0.8]])
def test_pysr_joint_shared_template_preserves_fit_and_reload_on_held_out_inputs(tmp_path, gain_bounds):
    import pandas as pd
    from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryRequest
    from ml_platform_symbolic.engines.pysr import discover
    from ml_platform_symbolic.equation_templates import validate_template
    from ml_platform_symbolic.expressions import inspect_equation
    from ml_platform_symbolic.model import load_model, save_model

    def node(operator, *arguments):
        return {"op": operator, "args": list(arguments)}

    def truth(matrix):
        x, y, z = matrix.T
        return 0.4 * z + 0.8 * (x**2 - y**2) + 0.3 * np.cos(y)

    x, y, z = ({"var": name} for name in ("x0", "x1", "x2"))
    variables = [{"id": f"x{i}", "column": name, "unit": "1", "domain": [-1.6, 1.6]}
                 for i, name in enumerate(("x", "y", "z"))]
    target = {"column": "signal", "unit": "1"}
    operators = ["add", "sub", "mul", "cos", "pow_int"]
    template = validate_template({
        "coordinate_space": "working",
        "knowledge": {"kind": "requirement", "statement": "One shared response at two inputs and a separate correction"},
        "ast": node("add", node("add", node("mul", {"param": "gain"}, z),
                               node("sub", {"slot": "shared", "args": [x]}, {"slot": "shared", "args": [y]})),
                    node("mul", {"param": "scale"}, {"slot": "correction", "args": [y]})),
        "slots": {name: {"arguments": [{"name": "u", "unit": "1"}], "unit": "1",
                         "max_nodes": limit, "allowed_operators": allowed}
                  for name, limit, allowed in (("shared", 5, ["pow_int", "mul"]), ("correction", 2, ["cos"]))},
        "parameters": {"gain": {"value": -4. if gain_bounds[0] is None else .05, "bounds": gain_bounds,
                                "trainable": True, "unit": "1"},
                       "scale": {"value": .3, "trainable": False, "unit": "1"}},
    }, variables, target, operators, {})
    train = np.random.default_rng(20261118).uniform(-1.6, 1.6, (48, 3))
    req = DiscoveryRequest(train, truth(train), np.arange(len(train)), variables, target, operators,
                           {"max_nodes": 30, "max_wall_seconds": 90}, 17,
                           {"seconds": 45, "niterations": 22,
                            "populations": 4, "population_size": 40, "ncycles_per_iteration": 80},
                           equation_template=template)
    result = discover(req, DiscoveryContext(tmp_path))
    assert result.candidates
    assert result.summary["template_native_support"]["outer_parameter_initialization"].startswith("declared values")
    assert all(candidate.native_check["passed"] for candidate in result.candidates)
    for candidate in result.candidates:
        for name, equation in candidate.equation["template"]["slots"].items():
            assert inspect_equation(equation, [{"id": "u"}])["operators"] <= set(template["slots"][name]["allowed_operators"])
    selected = min(result.candidates, key=lambda c: np.mean((evaluate(c.equation, req.X, variables) - req.y)**2))
    equation = selected.equation
    assert equation["parameters"]["gain"]["value"] == pytest.approx(0.4, abs=0.03)
    assert equation["parameters"]["scale"]["value"] == 0.3
    holdout = np.random.default_rng(20261119).uniform(-1.2, 1.2, (16, 3))
    bundle = save_model(tmp_path / "joint.zip", equation,
                        {"variables": variables, "target": target, "feature_ranges": np.array([train.min(0), train.max(0)]).T.tolist()}, {})
    saved = load_model(bundle)
    assert saved.equation == equation
    prediction = saved.predict(pd.DataFrame(holdout, columns=[v["column"] for v in variables]))
    np.testing.assert_array_equal(prediction, evaluate(equation, holdout, variables))
    assert np.sqrt(np.mean((prediction - truth(holdout))**2)) < 0.03
