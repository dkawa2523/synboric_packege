"""Inference boundaries: truthful analytic oracles, not native execution evidence."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import create_study, evaluate_equations
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.equation_evaluation.api import load_study
from ml_platform_symbolic.equation_evaluation.backends import evidence
from ml_platform_symbolic.estimation import fit_hypotheses
from ml_platform_symbolic.question_results import (
    QUESTION_SCHEMA_VERSION,
    conditional_request,
    precision_questions,
)
from ml_platform_symbolic.units import EVIDENCE_COORDINATE_POLICY
from problem_fixtures import gaussian_question, public_study_input


def problem(synthetic_config, tmp_path, monkeypatch, *, slope=0.01, hard=True, questions=None):
    cfg = deepcopy(synthetic_config)
    frame = pd.read_csv(cfg["data"]["local_path"])
    frame["y"] = slope * frame.x
    frame.to_csv(cfg["data"]["local_path"], index=False)
    cfg["data"]["domain"] = {"x": [0.1, 4.0]}
    if hard:
        cfg["constraints"].update(response_enforcement="hard", response_checks=[{
            "feature": "x", "order": 1, "sign": 1, "step": 0.1, "tolerance": 1e-10,
            "points": [{"x": 1.0}, {"x": 2.0}],
        }])
    study = create_study(public_study_input({"problem": cfg, "questions": questions or {
        "slope": gaussian_question({"expression": "a"}, sigma=.1)}, "sources": [{"manual": {
        "id": "line", "expression": "a*x", "parameters": {
            "a": {"value": abs(slope), "unit": "1", "trainable": True, "bounds": [-3, 3]},
        },
    }}]}), run_dir=tmp_path / "study")
    context, records, rows, arrays = load_study(study)
    context["study_sha256"] = digest(study / "study.json")
    monkeypatch.setenv("SYMBOLIC_LIKELIHOOD_PROJECT", str(tmp_path))
    monkeypatch.setattr(evidence.shutil, "which", lambda _: "julia")
    return context, records, rows, arrays


def oracle(args, *, violating_fit=False, wrong_quantity=False):
    def run(command, **kwargs):
        job = command if isinstance(command, dict) else read_json(command[-2])
        x, y = args[-1]["train_X"][:, 0], args[-1]["train_y"]
        sigma = job["sigma"]
        center = float(x @ y / (x @ x))
        if violating_fit:
            center = -1.0
        def nll(a):
            return float(np.sum(((y-a*x)/sigma)**2/2 + np.log(sigma) + np.log(2*np.pi)/2))
        width = np.sqrt(2*job["threshold_increment"]*sigma**2 / (x @ x))
        endpoints = [center-width, center+width]
        reported = [value + (0.1 if wrong_quantity else 0) for value in endpoints]
        constrained = job["compiled_constraints"] is not None
        payload = {"version": "foundation-profile/v1" if constrained else "1.6.1", "solver_version": "1.14.1",
                   "solver": "scipy/SLSQP",
                   "inference_binding": job["inference_binding"],
                   "source_predictions": args[-1]["c0_train_prediction"].tolist(), "outcome": "ok",
                   "optimum": [center], "objective_min": nll(center), "profiles": [], "quantities": []}
        curve = {"name": "a" if job["parameter_ranges"] else "slope", "x": reported, "parameters": [[v] for v in endpoints],
                       "objective": [nll(v) for v in endpoints],
                       "native_endpoints": dict(zip(("left", "right"), reported, strict=True)),
                       "retcodes": {"left": "Identifiable", "right": "Identifiable"},
                   }
        payload["profiles" if job["parameter_ranges"] else "quantities"].append(curve)
        if isinstance(command, dict):
            return payload
        write_json(command[-1], payload)
    return run


def mock_worker(monkeypatch, callback):
    from ml_platform_symbolic.equation_evaluation.backends import likelihood

    monkeypatch.setattr(evidence.subprocess, "run", callback)
    monkeypatch.setattr(likelihood, "profile_likelihood", callback)


def options():
    return {"quantities": [{"id": "slope", "range": [-3, 3]}]}


def test_profile_rejects_a_refit_that_drops_the_required_response(synthetic_config, tmp_path, monkeypatch):
    args = problem(synthetic_config, tmp_path, monkeypatch)
    original = deepcopy(args[1])
    mock_worker(monkeypatch, oracle(args, violating_fit=True))
    result = evidence.run(*args, tmp_path, options())
    assert result["outcome"] == "unavailable"
    assert "required conditions" in result["results"][0]["reason"]
    assert args[1] == original
    assert not (tmp_path / "fit_0.json").exists()


def test_feasible_optimum_does_not_certify_an_infeasible_endpoint(synthetic_config, tmp_path, monkeypatch):
    args = problem(synthetic_config, tmp_path, monkeypatch, questions={
        "slope": gaussian_question({"expression": "a"}, sigma=.1, extent="local_numerical")})
    mock_worker(monkeypatch, oracle(args))
    result = evidence.run(*args, tmp_path, options())
    assert result["outcome"] == "ok"
    [item] = result["results"]
    [profile] = item["native"]["profiles"] + item["native"]["quantities"]
    assert item["inference_validation"]["status"] == "verified"
    assert profile["accepted_endpoints"]["left"] is None
    assert profile["accepted_endpoints"]["right"] > 0
    assert item["questions"][0]["status"] == "undetermined"
    assert "required conditions" in profile["endpoint_validation"]["reasons"]["left"]
    assert read_json(item["fit_artifact"])["fit_schema_version"] == 1


def test_endpoints_bind_quantity_values_to_their_saved_coefficients(synthetic_config, tmp_path, monkeypatch):
    args = problem(synthetic_config, tmp_path, monkeypatch, slope=1.0, hard=False)
    mock_worker(monkeypatch, oracle(args, wrong_quantity=True))
    result = evidence.run(*args, tmp_path, options())
    [profile] = result["results"][0]["native"]["profiles"] + result["results"][0]["native"]["quantities"]
    # The incorrect native claim remains unchanged in its raw artifact. The
    # independent affine projection may establish correct replacement evidence.
    saved = read_json(tmp_path / "native_0.json")
    raw = (saved["profiles"] + saved["quantities"])[0]
    assert raw["native_endpoints"]["left"] != raw["parameters"][0][0]
    assert "affine_interval" in profile
    for side, endpoint in profile["accepted_endpoints"].items():
        assert endpoint == pytest.approx(profile["affine_interval"]["native_endpoints"][side])
    assert result["results"][0]["questions"][0]["scope"]["extent"] == "full_parameter_domain"


def test_precision_evidence_matches_only_verified_frozen_questions():
    request = conditional_request({"expression": "a"}, confidence_level=0.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": 1, "unit": "1"})
    question = {"kind": "conditional_interval", "estimand": "conditional_model", "quantity": "a", "unit": "1",
                "request": request, "status": "established", "endpoints": [1, 1.1]}
    requirements = {"a": {"unit": "1", "max_width": 1, "request": request}}
    current = {"result_kind": "evidence.profile/v1", "coordinate_policy": EVIDENCE_COORDINATE_POLICY,
        "results": [{"id": "line", "outcome": "ok", "questions": [question],
            "inference_validation": {"status": "verified", "binding_sha256": "same fit"},
            "question_schema_version": QUESTION_SCHEMA_VERSION}]}
    wrong = deepcopy(question)
    wrong["request"]["definition"] = {"expression": "2*a"}
    current["results"][0]["questions"].extend([wrong, {**question, "status": "undetermined"}])
    assert precision_questions(current, "line", requirements) == [{"candidate_id": "line", **question,
        "inference_policy_version": QUESTION_SCHEMA_VERSION}]
    current["results"][0]["inference_validation"]["status"] = "unverified"
    assert precision_questions(current, "line", requirements) == []


def test_stationary_functional_cannot_certify_zero_width_precision(synthetic_config, tmp_path, monkeypatch):
    args = problem(synthetic_config, tmp_path, monkeypatch, slope=0, questions={
        "squared_slope": gaussian_question({"expression": "a*a"}, sigma=1)})
    monkeypatch.delenv("SYMBOLIC_LIKELIHOOD_PROJECT")
    result = evidence.run(*args, tmp_path, {"maxiters": 100, "quantities": [
        {"id": "squared_slope", "range": [-0.1, 9.1]},
    ]})
    [item] = result["results"]
    assert item["native"]["solver"] == "scipy/SLSQP"  # real core solver, no Julia project
    assert item["questions"][0]["status"] == "undetermined"
    assert item["questions"][0]["endpoints"] is None
    assert item["native"]["quantities"][0]["accepted_endpoints"] == {"left": None, "right": None}


def test_named_deming_fit_resolves_the_same_latent_question(synthetic_config, tmp_path):
    cfg = deepcopy(synthetic_config)
    cfg["observation_model"] = {
        "target_meaning": "latent_relation_response", "errors": {
            "kind": "independent_additive_known_sigma", "inputs": {"x": {"value": 0.1, "unit": "1"}},
            "target": {"value": 0.2, "unit": "1"},
        }, "assumptions": "Independent known measurement errors, latent design treated as fixed nuisance",
    }
    parameters = {name: {"value": value, "unit": "1", "trainable": True, "bounds": [-20, 20]}
                  for name, value in (("a", 2.0), ("b", 1.0))}
    study = create_study(public_study_input({"problem": cfg, "sources": [{"manual": {
        "id": "line", "expression": "a*x+b", "parameters": parameters,
    }}]}), run_dir=tmp_path / "point")
    fitted = fit_hypotheses(study, run_dir=tmp_path / "deming", ids=["line@manual"], estimator="linear_deming",
                            options={"feature": "x", "slope": "a", "intercept": "b"})
    request = conditional_request({"expression": "a"}, confidence_level=.95, scope={"extent": "local_numerical"},
        observation_model={"family": "linear_deming_known_sigma", "feature": "x", "slope": "a", "intercept": "b",
                           "sigma_x": .1, "sigma_y": .2, "input_unit": "1", "unit": "1"})
    questions = {"slope": {"unit": "1", "request": request}}
    context = load_study(study)[0]
    second = create_study(public_study_input({"prepared_run": context["prepared"]["run"], "purpose": "parameter_interpretation",
                           "parameter_target": "latent_relation", "questions": questions,
                           "sources": [{"derived": str(fitted / "fit_0.json")}]}),
                          run_dir=tmp_path / "latent")
    context, records, _, _ = load_study(second)
    model = evidence._likelihood(records[0], context, request)
    assert model["family"] == "linear_deming_known_sigma" and model["estimand"] == "latent_relation"
    assert model["sigma_x"] == 0.1 and model["sigma_y"] == 0.2
    assert request["observation_model"]["conditioning"] == "fixed_latent_design_profiled"
    conflicting = deepcopy(request)
    conflicting["observation_model"]["sigma_y_canonical"] = 1
    with pytest.raises(ValueError, match="same|preserve"):
        evidence._likelihood(records[0], context, conflicting)
    first = evaluate_equations(second, "likelihood_profiler", run_dir=tmp_path / "profile-first", options={
        "quantities": [{"id": "slope", "range": [0, 15]}],
    })
    result = read_json(first / "result.json")
    assert result["outcome"] == "ok", result
    again = create_study(public_study_input({"prepared_run": context["prepared"]["run"], "purpose": "parameter_interpretation",
                           "parameter_target": "latent_relation", "questions": questions,
                           "sources": [{"derived": str(first / "fit_0.json")}]}),
                          run_dir=tmp_path / "latent-again")
    repeated = evaluate_equations(again, "likelihood_profiler", run_dir=tmp_path / "profile-again", options={
        "quantities": [{"id": "slope", "range": [0, 15]}],
    })
    repeated_result = read_json(repeated / "result.json")
    assert repeated_result["outcome"] == "ok", repeated_result
    first_question = result["results"][0]["questions"][0]
    second_question = repeated_result["results"][0]["questions"][0]
    assert first_question["status"] == second_question["status"] == "established"
    assert first_question["request"] == second_question["request"]
    np.testing.assert_allclose(first_question["endpoints"], second_question["endpoints"], atol=1e-6)


def test_periodic_local_interval_cannot_answer_a_full_domain_precision_request(synthetic_config, tmp_path):
    cfg = deepcopy(synthetic_config)
    frame = pd.read_csv(cfg["data"]["local_path"])
    frame["x"], frame["y"] = 1., 0.
    frame.to_csv(cfg["data"]["local_path"], index=False)
    cfg["search"]["operators"] = ["sin", "mul"]
    cfg["constraints"].update(response_enforcement="hard", response_bounds=[-1, 1], probes=[{"x": 1.}])
    study = create_study(public_study_input({"problem": cfg, "questions": {
        extent: gaussian_question({"expression": "a"}, sigma=.1, extent=extent)
        for extent in ("full_parameter_domain", "local_numerical")},
        "sources": [{"manual": {"id": "periodic", "expression": "sin(a*x)",
        "parameters": {"a": {"value": 0., "unit": "1", "trainable": True, "bounds": [-10, 10]}}}}]}),
        run_dir=tmp_path / "periodic")
    context, records, rows, arrays = load_study(study)
    context["study_sha256"] = digest(study / "study.json")
    for extent in ("full_parameter_domain", "local_numerical"):
        result = evidence.run(context, records, rows, arrays, tmp_path / extent, {"quantities": [
            {"id": extent, "range": [-10, 10]},
        ]})
        assert result["outcome"] == "ok", result
        [question] = result["results"][0]["questions"]
        assert question["scope"]["extent"] == "local_numerical"
        assert question["numerical_endpoints"][1]-question["numerical_endpoints"][0] < .2
        assert question["status"] == ("established" if extent == "local_numerical" else "undetermined")
        assert (question["endpoints"] is None) == (extent == "full_parameter_domain")


def line_study(directory, *, initial=1., bounds=(-3., 3.), factor=1., slope=1., hard=True, questions=None):
    """Current public input; numerical scale changes preserve the same Gaussian problem."""
    directory.mkdir()
    x = np.linspace(.5, 2., 18)
    frame = pd.DataFrame({"sample_id": [f"r{i}" for i in range(18)], "x": x, "y": factor*slope*x})
    frame.to_csv(directory / "table.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"]*12+["selection"]*4+["final"]*2).to_csv(directory / "split.csv", index=False)
    requirements = {"allowed_operators": ["mul"], "require_units": True}
    if hard:
        requirements["required_responses"] = {"points": [{"x": 1.}], "bounds": [-100*factor, 100*factor]}
    plan = {"problem": {
        "data": {"local_path": str(directory / "table.csv"), "feature_columns": ["x"], "target_column": "y",
                 "units": {"x": "1", "y": "m"}, "domain": {"x": [.1, 3.]}},
        "split": {"file": str(directory / "split.csv")}, "search": {"engines": ["mean"]},
        "requirements": requirements},
        "questions": questions or {"slope": gaussian_question({"expression": "a"}, sigma=.1*factor,
            unit="m", noise_unit="m", extent="local_numerical")},
        "sources": [{"manual": {"id": "line", "expression": "a*x", "parameters": {
            "a": {"value": factor*initial, "unit": "m", "trainable": True,
                  "bounds": [None if v is None else factor*v for v in bounds]}}}}]}
    return create_study(plan, run_dir=directory / "study"), x[:12]


def test_coefficient_adoption_rechecks_fit_problem_parent_and_validation(tmp_path):
    from ml_platform_symbolic import choose_hypothesis, compare_equations

    prepared_study, _ = line_study(tmp_path / "line")
    question = gaussian_question({"expression": "a"}, sigma=.1, unit="m", noise_unit="m", extent="local_numerical")
    context = load_study(prepared_study)[0]
    study = create_study({
        "prepared_run": context["prepared"]["run"], "purpose": "parameter_interpretation",
        "questions": {"slope": question}, "quantity_tolerances": {"slope": {"unit": "m", "max_width": 1.}},
        "sources": [{"manual": {"id": "line", "expression": "a*x", "parameters": {
            "a": {"value": 1.1, "unit": "m", "trainable": True, "bounds": [-3., 3.]}}}}],
    }, run_dir=tmp_path / "coefficient-study")
    analysis = evaluate_equations(study, "likelihood_profiler", run_dir=tmp_path / "analysis",
        options={"maxiters": 1000, "quantities": [{"id": "slope", "range": [.5, 1.5]}]})
    result_path = analysis / "result.json"
    result = read_json(result_path)
    [item] = result["results"]
    assert item["inference_validation"]["status"] == "verified"
    assert item["questions"][0]["status"] == "established"
    fit_path = item["fit_artifact"]
    fit = read_json(fit_path)
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[analysis])
    choice = choose_hypothesis(comparison, run_dir=tmp_path / "choice", candidate_id="line@manual",
                              reason="Declared conditional coefficient precision")
    assert read_json(choice / "decision.json")["status"] == "adopt"

    for change in ("artifact_hash", "train_binding", "input_coordinates", "parent_subject", "parent_equation",
                   "parent_study", "inference_validation"):
        changed, changed_result = deepcopy(fit), deepcopy(result)
        if change == "train_binding":
            changed["fit_binding"]["train_sha256"] = "different Train"
        elif change == "input_coordinates":
            changed["variables"][0]["column"] = "different input"
        elif change.startswith("parent_"):
            key = {"parent_subject": "subject", "parent_equation": "equation_sha256", "parent_study": "study_sha256"}[change]
            changed["parent"][key] = "different parent"
        else:
            changed["inference_validation"] = {"status": "verified", "binding_sha256": "different validation"}
        write_json(fit_path, changed)
        if change != "artifact_hash":
            changed_result["results"][0]["fit_sha256"] = digest(fit_path)
        write_json(result_path, changed_result)
        comparison = compare_equations(study, run_dir=tmp_path / f"comparison-{change}", evaluations=[analysis])
        with pytest.raises(ValueError, match="missing or changed|prepared Train|coordinates differ|different fitted problem"):
            choose_hypothesis(comparison, run_dir=tmp_path / f"choice-{change}", candidate_id="line@manual",
                              reason="Reject a fit rebound after analysis")
    assert not list(tmp_path.rglob("final_access.json"))


@pytest.mark.parametrize("extent", ["local_numerical", "full_parameter_domain"])
def test_curve_and_endpoints_keep_the_same_compiled_question_and_output_coordinates(tmp_path, extent):
    question = gaussian_question({"expression": "a"}, sigma=.1, unit="mm", noise_unit="m", extent=extent)
    study, x = line_study(tmp_path / "line", questions={"slope": question})
    original = {name: digest(study / name) for name in ("study.json", "hypotheses.json", "numerical.npz")}
    expected = 1000*(1+np.array([-1, 1])*np.sqrt(2*1.920729410347062*.1**2/(x@x)))
    for label, extra in (("endpoints", {}), ("curve", {"step": 100.})):
        analysis = evaluate_equations(study, "likelihood_profiler", run_dir=tmp_path / label,
            options={"maxiters": 1000, "quantities": [{"id": "slope", "range": [500., 1500.], **extra}]})
        result = read_json(analysis / "result.json")
        [item] = result["results"]
        [actual] = item["questions"]
        assert item["native"]["solver"] == "scipy/SLSQP"
        assert actual["status"] == "established", result
        assert actual["request"] == question["request"] and actual["scope"]["extent"] == extent
        np.testing.assert_allclose(actual["endpoints"], expected, rtol=1e-7)
        if extra:
            raw = read_json(analysis / "native_0.json")["profiles"][0]
            assert max(raw["x"]) < 2. and "affine_interval" not in raw
        assert all(digest(study / name) == value for name, value in original.items())


@pytest.mark.parametrize("factor", [1., 1e-9])
def test_zero_unbounded_initial_state_is_conditioned_without_new_physical_bounds(tmp_path, factor):
    study, x = line_study(tmp_path / "line", initial=0., bounds=(None, None), factor=factor)
    analysis = evaluate_equations(study, "likelihood_profiler", run_dir=tmp_path / "analysis",
        options={"maxiters": 1000, "quantities": [{"id": "slope", "range": [.5*factor, 1.5*factor]}]})
    result = read_json(analysis / "result.json")
    [item] = result["results"]
    [question] = item["questions"]
    assert question["status"] == "established", result
    expected = factor*(1+np.array([-1, 1])*np.sqrt(2*1.920729410347062*.1**2/(x@x)))
    np.testing.assert_allclose(question["endpoints"], expected, rtol=1e-7)
    job = read_json(analysis / "job_0.json")
    assert job["equation"]["parameters"]["a"]["value"] == 0.
    assert job["lower"] == job["upper"] == [None]
    assert 0 < job["parameter_scales"][0] < factor


def test_native_coefficient_bound_is_verified_without_inventing_a_threshold_crossing(tmp_path, monkeypatch):
    question = gaussian_question({"expression": "a"}, sigma=.5, unit="m", noise_unit="m", extent="local_numerical")
    study, x = line_study(tmp_path / "line", initial=.8, bounds=(-1., 1.), slope=.8, hard=False, questions={"slope": question})
    args = load_study(study)
    args[0]["study_sha256"] = digest(study / "study.json")
    monkeypatch.setenv("SYMBOLIC_LIKELIHOOD_PROJECT", str(tmp_path))
    monkeypatch.setattr(evidence.shutil, "which", lambda _: "julia")
    independent = oracle(args)

    def native_bound(command, **kwargs):
        independent(command, **kwargs)
        payload, job = read_json(command[-1]), read_json(command[-2])
        profile = payload["quantities"][0]
        profile["x"][1] = profile["parameters"][1][0] = profile["native_endpoints"]["right"] = 1.
        profile["objective"][1] = float(np.sum(((np.asarray(job["y"])-x)/.5)**2/2+np.log(.5)+np.log(2*np.pi)/2))
        write_json(command[-1], payload)

    monkeypatch.setattr(evidence.subprocess, "run", native_bound)
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    result = evidence.run(*args, analysis, {"quantities": [{"id": "slope", "range": [-2., 2.]}]})
    [actual] = result["results"][0]["questions"]
    assert actual["status"] == "established", result
    expected = [.8-np.sqrt(2*1.920729410347062*.5**2/(x@x)), 1.]
    np.testing.assert_allclose(actual["endpoints"], expected, rtol=1e-9)
    assert actual["endpoint_kinds"]["right"] == "parameter_bound"
    raw = read_json(analysis / "native_0.json")["quantities"][0]
    assert "endpoint_kinds" not in raw and raw["native_endpoints"]["right"] == 1.
