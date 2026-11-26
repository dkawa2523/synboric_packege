"""Original target support remains hard while response intent stays independent."""
import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import create_study, fit_hypotheses
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.equation_evaluation.api import load_study
from ml_platform_symbolic.expressions import evaluate


@pytest.mark.parametrize("scale", [1.0, 1e-9])
@pytest.mark.parametrize("response", [None, "hard", "soft", "filter"])
def test_fit_enforces_support_without_changing_response_intent(tmp_path, scale, response):
    table, split = tmp_path / "table.csv", tmp_path / "split.csv"
    frame = pd.DataFrame({"sample_id": ["t0", "t1", "t2", "s", "f"],
                          "x": [0, 1, 2, .5, 1.5], "y": np.array([0, 0, 10, 2, 6]) * scale})
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train"] * 3 + ["selection", "final"]).to_csv(split, index=False)
    requirements = {"max_nodes": 20, "allowed_operators": ["add", "mul"]}
    if response is not None:
        requirements["required_responses"] = {"points": [{"x": 2}], "bounds": [10 * scale, None]}
        if response != "filter":
            requirements["required_responses"]["enforcement"] = response
    config = {
        "data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                 "units": {"x": "1", "y": "A"}, "domain": {"x": [0, 2], "y": [0, None]}},
        "split": {"file": str(split)},
        "search": {"engines": ["mean"],
                   "response_mode": "filter" if response == "filter" else "search"},
        "requirements": requirements,
    }
    parameters = {name: {"value": scale, "unit": "A", "trainable": True, "bounds": [-20 * scale, 20 * scale]}
                  for name in ("a", "b")}
    study = create_study({"problem": config, "sources": [{"manual": {
        "id": "line", "expression": "a*x+b", "parameters": parameters,
    }}]}, run_dir=tmp_path / "study")
    original = (study / "hypotheses.json").read_bytes()
    fit = fit_hypotheses(study, ids=["line@manual"], run_dir=tmp_path / "fit")
    artifact = read_json(fit / "fit_0.json")
    expected = 5 if response == "hard" else 80 / 17 if response == "soft" else 4
    assert artifact["equation"]["parameters"]["a"]["value"] / scale == pytest.approx(expected, abs=3e-5)
    assert artifact["equation"]["parameters"]["b"]["value"] / scale == pytest.approx(0, abs=3e-5)
    assert artifact["target_support"]["finite_point_feasible"]
    assert artifact["solver"]["success"]
    assert artifact["solver"]["additional_objective_residuals"] == (response == "soft")
    context, _, _, arrays = load_study(study)
    replay = create_study({"prepared_run": context["prepared"]["run"],
                           "sources": [{"derived": str(fit / "fit_0.json")}]}, run_dir=tmp_path / "replay")
    _, records, _, _ = load_study(replay)
    expected_prediction = evaluate(artifact["equation"], arrays["train_X"], context["variables"])
    actual_prediction = evaluate(records[0]["equation"], arrays["train_X"], context["variables"])
    assert expected_prediction.tobytes() == actual_prediction.tobytes()
    assert np.all(actual_prediction >= 0)
    assert (study / "hypotheses.json").read_bytes() == original
    if response == "filter":
        assert artifact["response_fit"]["stage"] == "after_fit"
        assert not artifact["response_fit"]["finite_point_feasible"]


@pytest.mark.parametrize("scale", [1, 1e-9])
def test_known_form_uses_the_same_hard_support_for_its_train_fit(tmp_path, scale):
    from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryRequest
    from ml_platform_symbolic.engines.known_form import discover
    from ml_platform_symbolic.expressions import parse_expression

    variables = [{"id": "x0", "column": "x", "unit": "1", "domain": [0, 2]}]
    equation = parse_expression("a*x0+b", variables, parameters={
        name: {"value": float(scale), "unit": "A", "trainable": True, "bounds": [-20 * scale, 20 * scale]}
        for name in ("a", "b")
    }, trainable=False)
    request = DiscoveryRequest(X=np.arange(3.)[:, None], y=np.array([0, 0, 10.]) * scale,
                               row_ids=np.arange(3), variables=variables, target={"unit": "A", "domain": [0, None]},
                               operators=["add", "mul"], limits={"response_mode": "filter"}, seed=17,
                               options={}, equation_template={
                                   "coordinate_space": "working", "ast": equation["ast"],
                                   "parameters": equation["parameters"], "components": {}, "slots": {},
                                   "knowledge": {"kind": "hypothesis", "statement": "Supplied affine current family"},
                               })
    result = discover(request, DiscoveryContext(tmp_path))
    fitted = result.candidates[0].equation
    assert fitted["parameters"]["a"]["value"] / scale == pytest.approx(4, abs=3e-5)
    assert fitted["parameters"]["b"]["value"] / scale == pytest.approx(0, abs=3e-5)
    assert result.summary["coefficient_fit"]["success"]
    assert result.summary["target_support_fit"]["finite_point_feasible"]
