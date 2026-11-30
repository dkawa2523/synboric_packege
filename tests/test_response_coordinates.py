"""The same source prediction and finite path retain one soft objective."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from ml_platform_symbolic.coordinates import (
    execution_constraints,
    execution_region,
    freeze_input_geometry,
    map_input_values,
    source_input_values,
)
from ml_platform_symbolic.response_search import (
    compile_response_constraints,
    response_feasible,
    response_penalty,
    response_values,
)

SOURCE = np.array([[0., 0.], [1., -.1], [.25, -.024], [.75, -.076]])
SHEAR = {"matrix": [[1., 10.], [0., 1.]], "offset": [0., 0.]}
INVERSE = {"matrix": [[1., -10.], [0., 1.]], "offset": [0., 0.]}


def request(*, mapped, order=1, direction=None, step=.01, point=None, tolerance=0.):
    variables = [{"id": f"x{i}", "column": name, "unit": "1", "domain": [-2., 2.],
                  "coordinate_role": None} for i, name in enumerate(("x", "z"))]
    config = {"data": {"units": {"x": "1", "z": "1"}, "source_units": {"x": "1", "z": "1"},
                       "coordinate_roles": {}}, "domain": None, "input_map": None}
    if mapped:
        config["input_map"] = {"kind": "affine_chart", "target_columns": ["u", "v"],
                               "target_units": {"u": "1", "v": "1"},
                               "forward": SHEAR, "inverse": INVERSE}
    geometry, working = freeze_input_geometry(config, variables)
    check = {"order": order, "sign": 1, "step": step, "tolerance": tolerance,
             "points": [point or {"x": .5, "z": -.05}]}
    check.update({"feature": "x"} if direction is None else {"direction": direction, "path_unit": "1"})
    schema = {"input_geometry": geometry, "variables": working, "target": {"unit": "1"}}
    limits = execution_constraints({"response_enforcement": "soft", "response_mode": "search",
                                   "response_checks": [check]}, schema, train=SOURCE)
    return SimpleNamespace(X=map_input_values(SOURCE, geometry), y=-SOURCE[:, 0], variables=working,
                           target={"unit": "1"}, limits=limits, domain=execution_region(geometry, working),
                           input_geometry=geometry)


def test_soft_counterexample_keeps_penalty_and_candidate_order_under_shear():
    scores = []
    for mapped in (False, True):
        req = request(mapped=mapped)
        compiled = compile_response_constraints(req)
        points = source_input_values(np.asarray(compiled["points"]), req.input_geometry)
        decreasing_penalty = response_penalty(-points[:, 0], compiled)
        constant_mse = float(np.mean(((-.5 - req.y) / compiled["data_scale"]) ** 2))
        assert decreasing_penalty == pytest.approx(6.4)
        assert decreasing_penalty > constant_mse
        scores.append(decreasing_penalty)
    assert scores[0] == pytest.approx(scores[1])


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("direction", [{"x": 1., "z": 0.}, {"x": 0., "z": -2.}, {"x": 2., "z": -.5}])
def test_source_direction_scale_and_raw_feasibility_survive_affine_mixing(order, direction):
    results = []
    for mapped in (False, True):
        req = request(mapped=mapped, order=order, direction=direction)
        compiled = compile_response_constraints(req)
        points = source_input_values(np.asarray(compiled["points"]), req.input_geometry)
        prediction = -(points[:, 0] + 2 * points[:, 1]) ** order
        results.append((compiled["terms"][0]["scale"],
                        response_values(prediction, compiled, normalized=False),
                        response_penalty(prediction, compiled), response_feasible(prediction, compiled)))
    assert results[0][0] == pytest.approx(results[1][0])
    np.testing.assert_allclose(results[0][1], results[1][1], atol=3e-11)
    assert results[0][2] == pytest.approx(results[1][2], abs=3e-10)
    assert results[0][3] == results[1][3]




def test_prepare_freezes_canonical_source_scale_before_public_unit_and_chart_changes(synthetic_problem, tmp_path):
    import pandas as pd
    from ml_platform_symbolic.config import resolve_config
    from ml_platform_symbolic.data import prepare, read_json
    from ml_platform_symbolic.engines.runner import discovery_job, discovery_request

    original = pd.read_csv(synthetic_problem["data"]["local_path"])
    original["z"] = -.1 * original.x + .01 * np.sin(np.arange(len(original)))
    original["y"] = -original.x
    scales = []
    for public in (False, True):
        frame, cfg = original.copy(), deepcopy(synthetic_problem)
        cfg["data"]["feature_columns"] = ["x", "z"]
        cfg["data"]["units"] = {"x": "m", "z": "m", "y": "m"}
        cfg["data"]["domain"] = {"x": [0., 4.], "z": [-1., 1.]}
        check = {"feature": "x", "order": 1, "sign": 1, "step": .01, "tolerance": 0.,
                 "points": [{"x": 1., "z": -.05}]}
        cfg["requirements"]["required_responses"] = {"enforcement": "soft", "checks": [check]}
        if public:
            frame["x"] *= 100
            frame["z"] *= 1000
            frame["y"] *= 1e9
            cfg["data"]["units"] = {"x": "cm", "z": "mm", "y": "nm"}
            cfg["data"]["domain"] = {"x": [0., 400.], "z": [-1000., 1000.]}
            check.update(step=1., points=[{"x": 100., "z": -50.}])
            cfg["input_map"] = {"kind": "affine_chart", "target_columns": ["u", "v"],
                "target_units": {"u": "m", "v": "m"},
                "forward": {"matrix": [[.01, .01], [0., .001]], "offset": [0., 0.]},
                "inverse": {"matrix": [[100., -1000.], [0., 1000.]], "offset": [0., 0.]}}
        table = tmp_path / f"public-{public}.csv"
        frame.to_csv(table, index=False)
        cfg["data"]["local_path"] = str(table)
        refs = prepare(resolve_config(cfg), tmp_path / f"prepare-{public}")
        provenance = read_json(refs["run"])
        compiled = compile_response_constraints(discovery_request(discovery_job(refs, provenance, "dictionary", 17)))
        scales.append((compiled["data_scale"], compiled["terms"][0]["scale"]))
    np.testing.assert_allclose(scales[0], scales[1], rtol=1e-13)


def test_authored_boundary_is_checked_before_affine_rounding(tmp_path):
    from ml_platform_symbolic import create_study, prepare_problem
    from ml_platform_symbolic.data import read_json
    from ml_platform_symbolic.engines.runner import discovery_job, discovery_request
    from ml_platform_symbolic.equation_evaluation.api import load_study

    table, split = tmp_path / "points.csv", tmp_path / "split.csv"
    table.write_text("sample_id,x,y\na,1,1\nb,5,5\nc,9,9\nd,13,13\n", encoding="utf-8")
    split.write_text("sample_id,partition\na,train\nb,train\nc,selection\nd,final\n", encoding="utf-8")
    check = {"feature": "x", "order": 1, "sign": 1, "step": 4, "tolerance": 0, "points": [{"x": 5}]}
    problem = {
        "data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                 "units": {"x": "1", "y": "1"}, "domain": {"x": [1, None]}},
        "split": {"file": str(split)}, "search": {"engines": ["pysr"]},
        "input_map": {"kind": "affine_chart", "target_columns": ["u"], "target_units": {"u": "1"},
                      "forward": {"matrix": [[1]], "offset": [-1e16]}, "inverse": {"matrix": [[1]], "offset": [1e16]}},
        "requirements": {"required_responses": {"checks": [check]}},
    }
    refs = prepare_problem(problem, run_dir=tmp_path / "valid")
    provenance = read_json(refs["run"])
    request = discovery_request(discovery_job(refs, provenance, "pysr", 42))
    compiled = compile_response_constraints(request)
    stencil = [float(x - 10**16) for x in (1, 5, 9)]
    assert compiled["points"] == [[x] for x in stencil]
    assert response_values([1., 5., 9.], compiled, normalized=False) == [1.]

    study = create_study({"prepared_run": str(refs["run"]),
                          "sources": [{"manual": {"id": "constant", "expression": "1"}}]},
                         run_dir=tmp_path / "study")
    [candidate] = load_study(study)[2]
    [recorded] = [item for item in candidate["response_evaluation"] if item["point_origin"] == "prepared_problem"]
    assert (recorded["status"], recorded["n_valid"]) == ("pass", 1)

    check["points"] = [{"x": 4}]
    assert [float(x - 10**16) for x in (0, 4, 8)] == stencil
    with pytest.raises(ValueError, match="outside the declared original-coordinate domain"):
        prepare_problem(problem, run_dir=tmp_path / "invalid")

    check.update(points=[{"x": 5}], step=1)
    with pytest.raises(ValueError, match="collapses|unresolved"):
        prepare_problem(problem, run_dir=tmp_path / "unresolved")


def test_finite_response_is_determined_by_expression_arithmetic(synthetic_problem, tmp_path):
    from ml_platform_symbolic import create_study
    from ml_platform_symbolic.constraints import response_check
    from ml_platform_symbolic.equation_evaluation.api import load_study
    from ml_platform_symbolic.expressions import parse_expression

    synthetic_problem["requirements"]["required_responses"] = {
        "checks": [{"feature": "x", "order": 1, "sign": 1, "step": 1, "tolerance": 0, "points": [{"x": 0}]}],
    }
    study = create_study({"problem": synthetic_problem, "sources": [
        {"manual": {"id": "declining", "expression": "10000000000000000-x"}},
        {"manual": {"id": "cancellation", "expression": "(10000000000000000+1.1*x)-10000000000000000-1.2*x"}},
        {"manual": {"id": "fixed", "expression": "10000000000000000"}},
    ]}, run_dir=tmp_path / "study")
    _, _, rows, _ = load_study(study)
    by_id = {row["id"]: row for row in rows}
    declining = by_id["declining@manual"]
    fixed = by_id["fixed@manual"]
    response = declining["response_evaluation"][0]
    assert not declining["eligible"] and response["status"] == "fail"
    assert response["n_roundoff_unresolved"] == 0 and response["worst_response"] == -1
    cancellation = by_id["cancellation@manual"]
    assert not cancellation["eligible"] and cancellation["response_evaluation"][0]["status"] == "fail"
    assert cancellation["response_evaluation"][0]["worst_response"] == pytest.approx(-.1)
    assert fixed["eligible"] and fixed["response_evaluation"][0]["worst_response"] == 0

    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    guarded = parse_expression("1", variables, trainable=False)
    guarded["guards"] = [{"expression": {"var": "x0"}, "relation": "open", "lower": 0}]
    [check] = synthetic_problem["requirements"]["required_responses"]["checks"]
    assert response_check(guarded, variables, {"unit": "1"}, {**check, "points": [{"x": 2}]})["status"] == "pass"
    assert response_check(guarded, variables, {"unit": "1"}, check)["status"] == "fail"
    rising_at_limit = parse_expression("10000000000000000+x0", variables, trainable=False)
    assert response_check(rising_at_limit, variables, {"unit": "1", "domain": [None, 1e16]}, check)["status"] == "fail"
    quadratic = parse_expression("-(x0*x0)", variables, trainable=False)
    curvature = response_check(quadratic, variables, {"unit": "1"}, {**check, "step": .7, "order": 2, "tolerance": 2})
    assert curvature["status"] == "pass" and curvature["worst_response"] == -2
    flat_curvature = response_check(parse_expression("-x0", variables, trainable=False), variables, {"unit": "1"},
                                    {**check, "step": .1, "order": 2, "points": [{"x": 1.}]})
    assert flat_curvature["status"] == "pass" and flat_curvature["worst_response"] == 0
    decimal = parse_expression("-.3*x0", variables, trainable=False, declared=True)
    at_threshold = response_check(decimal, variables, {"unit": "1"}, {**check, "tolerance": .3})
    assert at_threshold["status"] == "pass" and at_threshold["worst_response"] == -.3


@pytest.mark.native
def test_fixed_julia_hard_response_uses_candidate_arithmetic():
    import pysr
    from juliacall import Main as jl
    from ml_platform_symbolic.engines.pysr_objective import native_response_objective

    assert pysr.__version__ == "2.7.2"
    req = request(mapped=False, step=1., point={"x": 0., "z": 0.})
    req.limits["response_enforcement"] = "hard"
    req.options, req.operators, req.equation_template = {}, ["add", "mul", "sub", "neg"], None
    source, _ = native_response_objective(req)
    jl.seval("using SymbolicRegression")
    jl.constrained_loss = jl.seval(source["loss_function"])
    jl.response_chart_X, jl.response_chart_y = req.X.T.copy(), req.y.copy()
    dependent, cancellation, constant, increasing = jl.seval("""let
        opts = Options(binary_operators=[+, *, -], unary_operators=[-])
        data = Dataset(response_chart_X, response_chart_y)
        x = Node{Float64}(feature=1)
        constant = Node{Float64}(val=1e16)
        rounded_decrease = Node{Float64}(op=3, l=constant, r=x)
        a, b = Node{Float64}(val=1.1), Node{Float64}(val=1.2)
        offset = Node{Float64}(op=1, l=constant, r=Node{Float64}(op=2, l=a, r=x))
        lost = Node{Float64}(op=3, l=Node{Float64}(op=3, l=offset, r=constant),
                            r=Node{Float64}(op=2, l=b, r=x))
        (constrained_loss(rounded_decrease, data, opts), constrained_loss(lost, data, opts),
         constrained_loss(constant, data, opts), constrained_loss(x, data, opts))
    end""")
    assert np.isinf(dependent) and np.isinf(cancellation)
    assert np.isfinite(constant) and np.isfinite(increasing)

    req = request(mapped=False, order=2, step=.1, point={"x": 1., "z": 0.})
    req.limits["response_enforcement"] = "hard"
    req.options, req.operators, req.equation_template = {}, ["add", "mul", "sub", "neg"], None
    source, _ = native_response_objective(req)
    jl.constrained_loss = jl.seval(source["loss_function"])
    assert np.isfinite(jl.seval("""let
        opts = Options(binary_operators=[+, *, -], unary_operators=[-])
        data = Dataset(response_chart_X, response_chart_y)
        x = Node{Float64}(feature=1)
        constrained_loss(Node{Float64}(op=1, l=x), data, opts)
    end"""))

    req = request(mapped=False, step=1., point={"x": 0., "z": 0.}, tolerance=.3)
    req.limits["response_enforcement"] = "hard"
    req.options, req.operators, req.equation_template = {}, ["mul", "div"], None
    source, _ = native_response_objective(req)
    jl.constrained_loss = jl.seval(source["loss_function"])
    assert np.isfinite(jl.seval("""let
        opts = Options(binary_operators=[*, /], unary_operators=[])
        data = Dataset(response_chart_X, response_chart_y)
        x = Node{Float64}(feature=1)
        numerator = Node{Float64}(op=1, l=Node{Float64}(val=-3.), r=x)
        exact_decimal = Node{Float64}(op=2, l=numerator, r=Node{Float64}(val=10.))
        constrained_loss(exact_decimal, data, opts)
    end"""))

    for point, bounds, enforcement, target, feasible in (
        (1., [.5, None], "hard", None, False),
        (-1., [0., None], "hard", None, False),
        (1., [.5, None], "soft", None, True),
        (2., [2., 2.], "hard", None, True),
        (1., [None, None], "soft", [.5, None], False),
    ):
        req.limits = {"probes": [{"x": point, "z": 0.}], "response_bounds": bounds,
                      "response_enforcement": enforcement}
        req.target["domain"] = target
        req.operators = ["add", "sub"]
        source, _ = native_response_objective(req)
        jl.constrained_loss = jl.seval(source["loss_function"])
        loss = jl.seval("""let
            opts = Options(binary_operators=[+, -], unary_operators=[])
            data = Dataset(response_chart_X, response_chart_y)
            x = Node{Float64}(feature=1)
            offset = Node{Float64}(val=1.e16)
            f = Node{Float64}(op=2, l=Node{Float64}(op=1, l=offset, r=x), r=offset)
            constrained_loss(f, data, opts)
        end""")
        assert bool(np.isfinite(loss)) is feasible


@pytest.mark.native
def test_fixed_julia_soft_objective_receives_source_scale_under_shear():
    import pysr
    from juliacall import Main as jl
    from ml_platform_symbolic.engines.pysr_objective import native_response_objective

    assert pysr.__version__ == "2.7.2"
    jl.seval("using SymbolicRegression")
    objectives = []
    for mapped in (False, True):
        req = request(mapped=mapped)
        req.options, req.operators, req.equation_template = {}, ["add", "mul", "sub", "neg"], None
        source, evidence = native_response_objective(req)
        jl.constrained_loss = jl.seval(source["loss_function"])
        jl.response_chart_X, jl.response_chart_y = req.X.T, req.y
        original = "Node{Float64}(op=3, l=x, r=Node{Float64}(op=2, l=Node{Float64}(val=10.), r=z))" if mapped else "x"
        value = jl.seval("""let
            opts = Options(binary_operators=[+, *, -], unary_operators=[-])
            data = Dataset(response_chart_X, response_chart_y)
            x, z = Node{Float64}(feature=1), Node{Float64}(feature=2)
            original = """ + original + """
            decreasing = Node{Float64}(op=1, l=original)
            constant = Node{Float64}(val=-.5)
            (constrained_loss(decreasing, data, opts), constrained_loss(constant, data, opts))
        end""")
        assert evidence["terms"][0]["scale"] == pytest.approx(np.std(req.y))
        objectives.append(value)
    np.testing.assert_allclose(objectives, [[6.4, 1.], [6.4, 1.]], rtol=1e-12)
