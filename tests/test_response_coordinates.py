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


def request(*, mapped, order=1, direction=None):
    variables = [{"id": f"x{i}", "column": name, "unit": "1", "domain": [-2., 2.],
                  "coordinate_role": None} for i, name in enumerate(("x", "z"))]
    config = {"data": {"units": {"x": "1", "z": "1"}, "source_units": {"x": "1", "z": "1"},
                       "coordinate_roles": {}}, "domain": None, "input_map": None}
    if mapped:
        config["input_map"] = {"kind": "affine_chart", "target_columns": ["u", "v"],
                               "target_units": {"u": "1", "v": "1"},
                               "forward": SHEAR, "inverse": INVERSE}
    geometry, working = freeze_input_geometry(config, variables)
    check = {"order": order, "sign": 1, "step": .01, "tolerance": 0.,
             "points": [{"x": .5, "z": -.05}]}
    check.update({"feature": "x"} if direction is None else {"direction": direction, "path_unit": "1"})
    limits = execution_constraints({"response_enforcement": "soft", "response_mode": "search",
                                   "response_checks": [check]}, geometry, working)
    return SimpleNamespace(X=map_input_values(SOURCE, geometry), y=-SOURCE[:, 0], variables=working,
                           target={"unit": "1"}, limits=limits, domain=execution_region(geometry, working),
                           geometry=geometry)


def test_soft_counterexample_keeps_penalty_and_candidate_order_under_shear():
    scores = []
    for mapped in (False, True):
        req = request(mapped=mapped)
        compiled = compile_response_constraints(req)
        points = source_input_values(np.asarray(compiled["points"]), req.geometry)
        decreasing_penalty = response_penalty(-points[:, 0], compiled)
        constant_mse = float(np.mean(((-.5 - req.y) / compiled["data_scale"]) ** 2))
        assert decreasing_penalty == pytest.approx(6.4)
        assert decreasing_penalty > constant_mse
        scores.append(decreasing_penalty)
    assert scores[0] == pytest.approx(scores[1])


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("direction", [{"x": 1., "z": 0.}, {"x": 0., "z": -2.}, {"x": 2., "z": -1.}])
def test_source_direction_scale_and_raw_feasibility_survive_affine_mixing(order, direction):
    results = []
    for mapped in (False, True):
        req = request(mapped=mapped, order=order, direction=direction)
        compiled = compile_response_constraints(req)
        points = source_input_values(np.asarray(compiled["points"]), req.geometry)
        prediction = -(points[:, 0] + 2 * points[:, 1]) ** order
        results.append((compiled["terms"][0]["scale"],
                        response_values(prediction, compiled, normalized=False),
                        response_penalty(prediction, compiled), response_feasible(prediction, compiled)))
    assert results[0][0] == pytest.approx(results[1][0])
    np.testing.assert_allclose(results[0][1], results[1][1], atol=3e-11)
    assert results[0][2] == pytest.approx(results[1][2], abs=3e-10)
    assert results[0][3] == results[1][3]




def test_new_scale_policy_requires_its_frozen_inverse_and_rejects_unknown_policy():
    req = request(mapped=True)
    req.domain = None
    with pytest.raises(ValueError, match="frozen inverse"):
        compile_response_constraints(req)
    req = request(mapped=True)
    req.limits["response_checks"][0]["response_scale_policy"] = "future-policy"
    with pytest.raises(ValueError, match="Unknown frozen"):
        compile_response_constraints(req)


def test_prepare_freezes_canonical_source_scale_before_public_unit_and_chart_changes(synthetic_config, tmp_path):
    import pandas as pd
    from ml_platform_symbolic.config import _resolve_config as resolve_config
    from ml_platform_symbolic.data import prepare, read_json
    from ml_platform_symbolic.engines.runner import discovery_job, discovery_request

    original = pd.read_csv(synthetic_config["data"]["local_path"])
    original["z"] = -.1 * original.x + .01 * np.sin(np.arange(len(original)))
    original["y"] = -original.x
    scales = []
    for public in (False, True):
        frame, cfg = original.copy(), deepcopy(synthetic_config)
        cfg["data"]["feature_columns"] = ["x", "z"]
        cfg["data"]["units"] = {"x": "m", "z": "m", "y": "m"}
        cfg["data"]["domain"] = {"x": [0., 4.], "z": [-1., 1.]}
        check = {"feature": "x", "order": 1, "sign": 1, "step": .01, "tolerance": 0.,
                 "points": [{"x": 1., "z": -.05}]}
        cfg["constraints"] = {"response_enforcement": "soft", "response_checks": [check]}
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
        assert provenance["input_geometry"]["response_scale_policy"] == "source-problem/v1"
        compiled = compile_response_constraints(discovery_request(discovery_job(refs, provenance, "dictionary", 17)))
        scales.append((compiled["data_scale"], compiled["terms"][0]["scale"]))
    np.testing.assert_allclose(scales[0], scales[1], rtol=1e-13)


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
        jl.seval(source["loss_function"])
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
