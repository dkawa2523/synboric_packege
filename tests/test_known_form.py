"""A supplied physical family is an explicit baseline, not symbolic discovery."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from current_flow import explicit_choice, study_flow
from ml_platform_symbolic import finalize_hypothesis
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.hypotheses import load_prediction


def test_supplied_dimensional_family_fits_only_free_parameters(synthetic_problem, tmp_path):
    template = {
        "coordinate_space": "working",
        "ast": {
            "op": "add",
            "args": [
                {
                    "op": "add",
                    "args": [{"param": "offset"}, {"op": "mul", "args": [{"param": "velocity"}, {"var": "x0"}]}],
                },
                {
                    "op": "mul",
                    "args": [
                        {"param": "scale"},
                        {
                            "op": "mul",
                            "args": [{"param": "g"}, {"op": "pow_int", "args": [{"var": "x0"}, {"const": 2}]}],
                        },
                    ],
                },
            ],
        },
        "parameters": {
            "offset": {"value": 0, "unit": "m", "trainable": True, "bounds": [None, None]},
            "velocity": {"value": 0, "unit": "m/s", "trainable": True, "bounds": [None, None]},
            "scale": {"value": 1, "unit": "1", "trainable": True, "bounds": [None, None]},
        },
        "components": {},
        "slots": {},
        "knowledge": {
            "kind": "hypothesis",
            "statement": "Supplied dimensional coefficient family with immutable acceleration",
        },
    }
    template["parameters"]["scale"]["bounds"] = [0, 1]
    cfg = deepcopy(synthetic_problem)
    cfg["data"].update(units={"x": "s", "y": "m"})
    cfg["requirements"]["fixed_constants"] = {"g": {"value": 9.80665, "unit": "m/s2"}}
    cfg["requirements"]["allowed_operators"] = ["add", "mul", "pow_int"]
    cfg["search"].update(engines=["known_form"])
    cfg["requirements"]["require_units"] = True
    cfg["requirements"]["equation_template"] = template
    _, _, study = study_flow(
        cfg, tmp_path / "known-family", purpose="local_prediction", engineering_tolerance={"metric": "rmse", "value": 1e-7, "unit": "m"}
    )
    _, decision = explicit_choice(study, tmp_path / "known-family")
    result = finalize_hypothesis(study, decision, run_dir=tmp_path / "known-family/final-audit")
    _, records, rows, _ = load_study(study)
    selected = next(i for i, record in enumerate(records) if record["id"] == result.extra["selected_id"])
    assert result.metrics["final_rmse"] < 1e-7
    model = load_prediction(result.artifacts["model_bundle"])
    assert {key: model.equation["parameters"]["g"][key] for key in ("value", "unit", "trainable", "origin")} == {
        "value": 9.80665,
        "unit": "m/s2",
        "trainable": False,
        "origin": "requirements.fixed_constants",
    }
    assert 0 <= model.equation["parameters"]["scale"]["value"] <= 1
    origin = records[selected]["origin"]
    assert model.record["origin"]["attempt_id"] == origin["attempt_id"]
    assert origin["summary"]["method_kind"] == "user_supplied_family_reference"
    diagnostic = origin["summary"]["coefficient_fit"]
    assert diagnostic["success"] and diagnostic["nfev"] > 0
    assert "g" not in diagnostic["free_parameters"]
    assert all(check["status"] == "pass" for check in rows[selected]["checks"] if check["required"])


@pytest.mark.parametrize("mode,expected,eligible", [("search", 2.9, True), ("filter", 2.0, False)])
def test_known_form_response_changes_the_fit_only_in_search_mode(synthetic_problem, tmp_path, mode, expected, eligible):
    cfg = synthetic_problem
    table = pd.read_csv(cfg["data"]["local_path"])
    table["y"] = 2 * table["x"]
    table.to_csv(cfg["data"]["local_path"], index=False)
    equation = {
        "schema_version": 3,
        "ast": {"op": "mul", "args": [{"param": "a"}, {"var": "x0"}]},
        "parameters": {"a": {"value": 2.0, "unit": "1", "trainable": True}},
    }
    cfg["search"].update(engines=["known_form"], response_mode=mode)
    cfg["requirements"]["equation_template"] = {
        "coordinate_space": "working",
        "ast": equation["ast"],
        "parameters": equation["parameters"],
        "components": {},
        "slots": {},
        "knowledge": {"kind": "hypothesis", "statement": "Supplied line coefficient family"},
    }
    cfg["requirements"]["required_responses"].update(points=[{"x": 1}], bounds=[2.9, 3.1])
    _, _, study = study_flow(cfg, tmp_path / mode)
    _, [record], [row], _ = load_study(study)
    assert row["eligible"] is eligible
    np.testing.assert_allclose(record["equation"]["parameters"]["a"]["value"], expected, atol=1e-6)
    assert ("response_fit" in record["origin"]["summary"]) is (mode == "search")
    if mode == "search":
        work = record["origin"]["summary"]["constraint_activity"]["required_responses"]
        assert work["measurement"] == "direct" and work["count"] > 0 and work["evaluated"]


@pytest.mark.parametrize("sign", [-1., 1.])
def test_known_complete_family_keeps_nonzero_guard_on_both_coefficient_sides(synthetic_problem, tmp_path, sign):
    from ml_platform_symbolic.expressions import evaluate
    from ml_platform_symbolic.hypotheses import Prediction, save_prediction
    from ml_platform_symbolic.parameters import with_parameters

    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    frame["y"] = sign * .5 * frame["x"]
    frame.to_csv(synthetic_problem["data"]["local_path"], index=False)
    guards = [{"expression": {"param": "a"}, "relation": "nonzero", "lower": 0.}]
    synthetic_problem["search"]["engines"] = ["known_form"]
    synthetic_problem["requirements"].update(allowed_operators=["mul"], equation_template={
        "coordinate_space": "working", "ast": {"op": "mul", "args": [{"param": "a"}, {"var": "x0"}]},
        "parameters": {"a": {"value": sign * .6, "trainable": True, "unit": "1", "bounds": [-1, 1]}},
        "components": {}, "slots": {}, "guards": guards,
        "knowledge": {"kind": "hypothesis", "statement": "Nonzero coefficient on either connected component"},
    })
    _, _, study = study_flow(synthetic_problem, tmp_path / "guarded")
    context, [record], [row], _ = load_study(study)
    assert row["eligible"]
    equation = record["equation"]
    assert equation["guards"] == guards
    assert equation["parameters"]["a"]["bounds"] == [-1, 1]
    assert equation["parameters"]["a"]["value"] == pytest.approx(sign * .5)
    assert np.isnan(evaluate(with_parameters(equation, ["a"], [0.]), np.ones((2, 1)), context["variables"])).all()
    path = save_prediction(tmp_path / "guarded.json", Prediction(record, record["origin"]))
    loaded = load_prediction(path)
    assert loaded.equation["guards"] == guards
    np.testing.assert_allclose(loaded.predict(pd.DataFrame({"x": [1., 2.]})), sign * np.array([.5, 1.]))
