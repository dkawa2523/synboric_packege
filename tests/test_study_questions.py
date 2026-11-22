"""Fixed scientific questions, real shared solver evidence and old-entry rejection."""
from copy import deepcopy

import numpy as np
import pytest
from scipy.stats import chi2

from ml_platform_symbolic import create_study, evaluate_equations
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.question_results import conditional_request, precision_questions, precision_requirements
from problem_fixtures import public_input


def plan(config):
    config = public_input(config)
    config["requirements"]["required_responses"] = {
        "points": [{"x": 1.0}], "bounds": [0.0, None], "enforcement": "hard"}
    config["observation_model"] = {"target_meaning": "observed_response", "errors": {
        "kind": "independent_additive_known_sigma", "inputs": {}, "target": {"value": .7, "unit": "1"}}}
    questions = {name: {"unit": "1", "request": conditional_request({"expression": "a+b"},
        confidence_level=.95, observation_model={"family": "iid_gaussian_known_sigma", "sigma": sigma, "unit": "1"},
        scope={"extent": "full_parameter_domain"})} for name, sigma in (("measured", .1), ("sensitivity", .2))}
    return {"problem": config, "questions": questions,
        "quantity_tolerances": {"measured": {"max_width": 1., "unit": "1"}},
        "sources": [{"manual": {"id": "quadratic", "expression": "a*x*x+b", "parameters": {
            "a": {"value": 2., "unit": "1", "bounds": [-10, 10], "trainable": True},
            "b": {"value": 1., "unit": "1", "bounds": [-10, 10], "trainable": True}}}}]}


def test_distinct_declared_noise_questions_keep_separate_evidence_and_analytic_intervals(synthetic_config, tmp_path):
    source = plan(synthetic_config)
    study = create_study(source, run_dir=tmp_path / "study")
    context, _, _, arrays = load_study(study)
    analysis = evaluate_equations(study, "likelihood_profiler", run_dir=tmp_path / "analysis", options={
        "quantities": [{"id": name, "range": [-10, 10]} for name in source["questions"]]})
    result = read_json(analysis / "result.json")
    assert result["outcome"] == "ok", result
    assert len(result["results"]) == 2
    design = np.column_stack((arrays["train_X"][:, 0] ** 2, np.ones(len(arrays["train_y"]))))
    center = np.linalg.lstsq(design, arrays["train_y"], rcond=None)[0].sum()
    covariance = np.linalg.inv(design.T @ design)
    for index, (name, sigma) in enumerate((("measured", .1), ("sensitivity", .2))):
        job = read_json(analysis / f"job_{index}.json")
        assert job["likelihood"]["sigma"] == sigma
        assert job["likelihood"]["sigma"] != .7  # Problem metadata is not an evaluator fallback.
        [question] = result["results"][index]["questions"]
        assert question["quantity"] == name and question["status"] == "established", question
        assert question["request"] == context["questions"][name]["request"]
        radius = np.sqrt(chi2.ppf(.95, 1) * sigma ** 2 * np.ones(2) @ covariance @ np.ones(2))
        np.testing.assert_allclose(question["endpoints"], [center-radius, center+radius], atol=1e-4)
    sensitivity_only = {**result, "results": [result["results"][1]]}
    assert precision_questions(sensitivity_only, "quadratic@manual", precision_requirements(context)) == []
    assert read_json(study / "resolved.json")["questions"] == source["questions"]
    assert not list(tmp_path.rglob("final_access.json"))


@pytest.mark.parametrize("override", [
    {"sigma": .1}, {"confidence_level": .9}, {"parameter_ranges": {"a": [0, 3]}},
    {"quantities": [{"id": "measured", "range": [-5, 5], "expression": "a"}]},
])
def test_evaluator_cannot_redeclare_the_fixed_question(synthetic_config, tmp_path, override):
    study = create_study(plan(synthetic_config), run_dir=tmp_path / "study")
    with pytest.raises(ValueError):
        evaluate_equations(study, "likelihood_profiler", run_dir=tmp_path / "redeclare", options=override)
    assert not (tmp_path / "redeclare/result.json").exists()


def test_new_precision_criteria_require_a_declared_question(synthetic_config, tmp_path):
    source = plan(synthetic_config)
    source["quantity_tolerances"]["measured"]["request"] = deepcopy(source["questions"]["measured"]["request"])
    with pytest.raises(ValueError, match="declared question"):
        create_study(source, run_dir=tmp_path / "old-criterion")
    source = plan(synthetic_config)
    source["questions"].pop("measured")
    with pytest.raises(ValueError, match="declared question"):
        create_study(source, run_dir=tmp_path / "missing-question")


def test_one_unusable_question_does_not_discard_an_independent_noise_question(synthetic_config, tmp_path):
    source = plan(synthetic_config)
    for question in source["questions"].values():
        question["request"]["definition"] = {"expression": "a"}
    study = create_study(source, run_dir=tmp_path / "study")
    analysis = evaluate_equations(study, "likelihood_profiler", run_dir=tmp_path / "analysis", options={"quantities": [
        {"id": "measured", "range": [-20, 20], "step": 2.},  # Exceeds the physical parameter box.
        {"id": "sensitivity", "range": [-10, 10], "step": 2.},
    ]})
    result = read_json(analysis / "result.json")
    assert result["results"][0]["outcome"] == "unavailable"
    assert result["results"][0]["question_ids"] == ["measured"]
    assert result["results"][1]["outcome"] == "ok", result
    assert result["results"][1]["questions"][0]["quantity"] == "sensitivity"
    assert not (analysis / "job_0.json").exists()
    assert (analysis / "job_1.json").is_file()


@pytest.mark.parametrize("coefficient", ["fixed", "shared"])
def test_fixed_and_shared_coefficient_questions_preserve_their_mathematical_meaning(synthetic_config, tmp_path, coefficient):
    source = plan(synthetic_config)
    request = conditional_request({"expression": "b"}, confidence_level=.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "1"},
        scope={"extent": "full_parameter_domain"})
    source["questions"] = {"wanted": {"unit": "1", "request": request}}
    source["quantity_tolerances"] = {}
    b = source["sources"][0]["manual"]["parameters"]["b"]
    b["trainable"] = False
    if coefficient == "shared":
        b.update(tied_to="a", value=2.)
    study = create_study(source, run_dir=tmp_path / "study")
    context, _, _, arrays = load_study(study)
    analysis = evaluate_equations(study, "likelihood_profiler", run_dir=tmp_path / "analysis", options={
        "quantities": [{"id": "wanted", "range": [-10, 10]}]})
    result = read_json(analysis / "result.json")
    assert result["outcome"] == "ok", result
    [question] = result["results"][0]["questions"]
    assert question["status"] == "established", question
    assert question["request"] == context["questions"]["wanted"]["request"]
    if coefficient == "fixed":
        assert question["endpoints"][0] <= 1. <= question["endpoints"][1]
        assert question["endpoints"][1] - question["endpoints"][0] <= 4*np.spacing(1.)
    else:
        design = arrays["train_X"][:, 0] ** 2 + 1
        center = float(design @ arrays["train_y"] / (design @ design))
        radius = .1 * np.sqrt(chi2.ppf(.95, 1) / (design @ design))
        assert read_json(analysis / "native_0.json")["optimum"][0] == pytest.approx(center, abs=1e-7)
        np.testing.assert_allclose(question["endpoints"], [center-radius, center+radius], atol=1e-4)


@pytest.mark.parametrize("curve", [False, True])
def test_one_free_coefficient_in_two_units_retains_both_question_ids(synthetic_config, tmp_path, curve):
    source = plan(synthetic_config)
    source["sources"][0]["manual"]["parameters"]["b"]["trainable"] = False
    request = conditional_request({"expression": "a"}, confidence_level=.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "1"},
        scope={"extent": "full_parameter_domain"})
    source["questions"] = {"coefficient": {"unit": "1", "request": request},
                           "percent": {"unit": "pct", "request": request}}
    source["quantity_tolerances"] = {}
    study = create_study(source, run_dir=tmp_path / "study")
    quantities = [{"id": "coefficient", "range": [-10, 10]}, {"id": "percent", "range": [-1000, 1000]}]
    if curve:
        quantities[0]["step"], quantities[1]["step"] = 1., 100.
    analysis = evaluate_equations(study, "likelihood_profiler", run_dir=tmp_path / "analysis", options={"quantities": quantities})
    result = read_json(analysis / "result.json")
    questions = {q["quantity"]: q for item in result["results"] for q in item["questions"]}
    assert set(questions) == {"coefficient", "percent"}, result
    assert all(q["status"] == "established" for q in questions.values())
    assert all(bool(item["native"]["profiles"]) == curve for item in result["results"])
    np.testing.assert_allclose(questions["percent"]["endpoints"], np.array(questions["coefficient"]["endpoints"])*100,
                               rtol=1e-9, atol=1e-8)


@pytest.mark.parametrize("quantity", ["composite", "fixed", "shared"])
def test_curve_request_is_rejected_when_the_native_parameter_curve_is_inapplicable(synthetic_config, tmp_path, quantity):
    source = plan(synthetic_config)
    b = source["sources"][0]["manual"]["parameters"]["b"]
    if quantity != "composite":
        b["trainable"] = False
    if quantity == "shared":
        b.update(tied_to="a", value=2.)
    definition = {"expression": "a+b" if quantity == "composite" else "b"}
    source["questions"] = {"wanted": {"unit": "1", "request": conditional_request(definition, confidence_level=.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "1"})}}
    source["quantity_tolerances"] = {}
    study = create_study(source, run_dir=tmp_path / "study")
    analysis = evaluate_equations(study, "likelihood_profiler", run_dir=tmp_path / "analysis", options={
        "quantities": [{"id": "wanted", "range": [-10, 10], "step": 1.}]})
    result = read_json(analysis / "result.json")
    assert result["outcome"] == "unavailable"
    assert "independent free coefficient" in result["results"][0]["reason"]
    assert not (analysis / "job_0.json").exists()
