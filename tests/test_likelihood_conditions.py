"""Inference boundaries: truthful analytic oracles, not native execution evidence."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import create_study, evaluate_equations
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.equation_evaluation.api import _observation_context, load_study, read_evaluation_result
from ml_platform_symbolic.equation_evaluation.backends import evidence
from ml_platform_symbolic.estimation import fit_hypotheses
from ml_platform_symbolic.question_results import (
    QUESTION_SCHEMA_VERSION,
    conditional_request,
    inference_request,
    precision_questions,
)
from ml_platform_symbolic.units import EVIDENCE_COORDINATE_POLICY
from problem_fixtures import gaussian_quantity, gaussian_question, interval_request


def problem(synthetic_problem, tmp_path, monkeypatch, *, slope=0.01, hard=True, quantities=None, questions=None):
    cfg = deepcopy(synthetic_problem)
    frame = pd.read_csv(cfg["data"]["local_path"])
    frame["y"] = slope * frame.x
    frame.to_csv(cfg["data"]["local_path"], index=False)
    cfg["data"]["domain"] = {"x": [0.1, 4.0]}
    if hard:
        cfg['requirements']['required_responses'].update(enforcement='hard', checks=[{'feature': 'x', 'order': 1, 'sign': 1, 'step': 0.1, 'tolerance': 1e-10, 'points': [{'x': 1.0}, {'x': 2.0}]}])
    analysis_3_quantities = quantities or {"slope": gaussian_quantity({"expression": "a"})}
    analysis_3_inference = questions or {"slope": gaussian_question("slope", sigma=.1)}

    study = create_study({"problem": cfg, "sources": [{"manual": {
        "id": "line", "expression": "a*x", "parameters": {
            "a": {"value": abs(slope), "unit": "1", "trainable": True, "bounds": [-3, 3]},
        },
    }}]}, run_dir=tmp_path / "study")
    context, records, rows, arrays = load_study(study)
    context["study_sha256"] = digest(study / "study.json")
    context["observation_context"] = _observation_context(context, arrays)
    context.update(quantities=analysis_3_quantities, questions=analysis_3_inference)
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
    return {"questions": [{"id": "slope", "range": [-3, 3]}]}


def test_profile_rejects_a_refit_that_drops_the_required_response(synthetic_problem, tmp_path, monkeypatch):
    args = problem(synthetic_problem, tmp_path, monkeypatch)
    original = deepcopy(args[1])
    mock_worker(monkeypatch, oracle(args, violating_fit=True))
    result = evidence.run(*args, tmp_path, options())
    assert result["outcome"] == "unavailable"
    assert "required conditions" in result["results"][0]["reason"]
    assert "prediction_record" not in result["results"][0]
    native = read_json(tmp_path / "native_0.json")
    assert native["outcome"] == "ok" and native["optimum"] == [-1.0]
    [profile] = native["profiles"] + native["quantities"]
    assert profile["retcodes"] == {"left": "Identifiable", "right": "Identifiable"}
    assert profile["parameters"] == [[value] for value in profile["x"]]
    assert args[1] == original
    assert not (tmp_path / "fit_0.json").exists()


def test_feasible_optimum_does_not_certify_an_infeasible_endpoint(synthetic_problem, tmp_path, monkeypatch):
    args = problem(synthetic_problem, tmp_path, monkeypatch, questions={
        "slope": gaussian_question("slope", sigma=.1, extent="local_numerical")})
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
    assert read_json(item["fit_artifact"])["fit_schema_version"] == 2


def test_endpoints_bind_quantity_values_to_their_saved_coefficients(synthetic_problem, tmp_path, monkeypatch):
    args = problem(synthetic_problem, tmp_path, monkeypatch, slope=1.0, hard=False)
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
    request = conditional_request("a", confidence_level=0.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": 1, "unit": "1"})
    request = {**request, "definition": {"expression": "a"}}
    question = {"kind": "conditional_interval", "estimand": "conditional_model", "quantity": "a", "unit": "1",
                "question_id": "a", "request": request, "status": "established", "endpoints": [1, 1.1]}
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


def test_stationary_functional_cannot_certify_zero_width_precision(synthetic_problem, tmp_path, monkeypatch):
    args = problem(synthetic_problem, tmp_path, monkeypatch, slope=0,
        quantities={"squared_slope": gaussian_quantity({"expression": "a*a"})},
        questions={"squared_slope": gaussian_question("squared_slope", sigma=1)})
    monkeypatch.delenv("SYMBOLIC_LIKELIHOOD_PROJECT")
    result = evidence.run(*args, tmp_path, {"maxiters": 100, "questions": [
        {"id": "squared_slope", "range": [-0.1, 9.1]},
    ]})
    [item] = result["results"]
    assert item["native"]["solver"] == "scipy/SLSQP"  # real core solver, no Julia project
    assert item["questions"][0]["status"] == "undetermined"
    assert item["questions"][0]["endpoints"] is None
    assert item["native"]["quantities"][0]["accepted_endpoints"] == {"left": None, "right": None}


def test_named_deming_fit_resolves_the_same_latent_question(synthetic_problem, tmp_path):
    cfg = deepcopy(synthetic_problem)
    cfg["observation_model"] = {
        "target_meaning": "latent_relation_response", "errors": {
            "kind": "independent_additive_known_sigma", "inputs": {"x": {"value": 0.1, "unit": "1"}},
            "target": {"value": 0.2, "unit": "1"},
        }, "assumptions": "Independent known measurement errors, latent design treated as fixed nuisance",
    }
    parameters = {name: {"value": value, "unit": "1", "trainable": True, "bounds": [-20, 20]}
                  for name, value in (("a", 2.0), ("b", 1.0))}
    study = create_study({"problem": cfg, "sources": [{"manual": {
        "id": "line", "expression": "a*x+b", "parameters": parameters,
    }}]}, run_dir=tmp_path / "point")
    fitted = fit_hypotheses(study, run_dir=tmp_path / "deming", ids=["line@manual"], estimator="linear_deming",
                            options={"feature": "x", "slope": "a", "intercept": "b"})
    request = conditional_request("slope", confidence_level=.95, scope={"extent": "local_numerical"},
        observation_model={"family": "linear_deming_known_sigma", "feature": "x", "slope": "a", "intercept": "b",
                           "sigma_x": .1, "sigma_y": .2, "input_unit": "1", "unit": "1"})
    quantities = {"slope": gaussian_quantity({"expression": "a"})}
    questions = {"slope": request}
    context = load_study(study)[0]
    second = create_study({"prepared_run": context["prepared"]["run"], "purpose": "parameter_interpretation", "parameter_target": "latent_relation", "sources": [{"derived": str(fitted / "fit_0.json")}]},
                          run_dir=tmp_path / "latent")
    context, records, _, _ = load_study(second)
    assert "quantities" not in context and "questions" not in context
    profile_request = interval_request(quantities, questions, [{"id": "slope", "range": [0, 15]}])
    first = evaluate_equations(second, profile_request, run_dir=tmp_path / "profile-first")
    result = read_evaluation_result(first)
    assert result["outcome"] == "ok", result
    declarations = read_json(first / "job.json")["declarations"]
    resolved_request = inference_request(declarations, "slope")
    assert declarations["quantities"] == result["request"]["quantities"]
    assert resolved_request == {**request, "definition": quantities["slope"]["definition"]}
    model = evidence._likelihood(records[0], context, resolved_request)
    assert model["family"] == "linear_deming_known_sigma" and model["estimand"] == "latent_relation"
    assert model["sigma_x"] == 0.1 and model["sigma_y"] == 0.2
    assert model["input_unit"] == model["unit"] == "1"
    assert request["observation_model"]["conditioning"] == "fixed_latent_design_profiled"
    conflicting = deepcopy(resolved_request)
    conflicting["observation_model"]["sigma_y_canonical"] = 1
    with pytest.raises(ValueError, match="same|preserve"):
        evidence._likelihood(records[0], context, conflicting)
    again = create_study({"prepared_run": context["prepared"]["run"], "purpose": "parameter_interpretation", "parameter_target": "latent_relation", "sources": [{"derived": str(first / "fit_0.json")}]},
                          run_dir=tmp_path / "latent-again")
    repeated = evaluate_equations(again, profile_request, run_dir=tmp_path / "profile-again")
    repeated_result = read_evaluation_result(repeated)
    assert repeated_result["outcome"] == "ok", repeated_result
    first_question = result["results"][0]["questions"][0]
    second_question = repeated_result["results"][0]["questions"][0]
    assert first_question["status"] == second_question["status"] == "established"
    assert first_question["request"] == second_question["request"] == resolved_request
    assert first_question["unit"] == second_question["unit"] == "1"
    assert first_question["estimand"] == second_question["estimand"] == "latent_relation"
    np.testing.assert_allclose(first_question["endpoints"], second_question["endpoints"], atol=1e-6)


def test_periodic_local_interval_cannot_answer_a_full_domain_precision_request(synthetic_problem, tmp_path):
    cfg = deepcopy(synthetic_problem)
    frame = pd.read_csv(cfg["data"]["local_path"])
    frame["x"], frame["y"] = 1., 0.
    frame.to_csv(cfg["data"]["local_path"], index=False)
    cfg['requirements']['allowed_operators'] = ["sin", "mul"]
    cfg['requirements']['required_responses'].update(enforcement='hard', bounds=[-1, 1], points=[{'x': 1.0}])
    analysis_6_quantities = {"slope": gaussian_quantity({"expression": "a"})}
    analysis_6_inference = {
        extent: gaussian_question("slope", sigma=.1, extent=extent)
        for extent in ("full_parameter_domain", "local_numerical")}

    study = create_study({"problem": cfg, "sources": [{"manual": {"id": "periodic", "expression": "sin(a*x)",
        "parameters": {"a": {"value": 0., "unit": "1", "trainable": True, "bounds": [-10, 10]}}}}]},
        run_dir=tmp_path / "periodic")
    context, records, rows, arrays = load_study(study)
    context["study_sha256"] = digest(study / "study.json")
    context["observation_context"] = _observation_context(context, arrays)
    context.update(quantities=analysis_6_quantities, questions=analysis_6_inference)
    for extent in ("full_parameter_domain", "local_numerical"):
        result = evidence.run(context, records, rows, arrays, tmp_path / extent, {"questions": [
            {"id": extent, "range": [-10, 10]},
        ]})
        assert result["outcome"] == "ok", result
        [question] = result["results"][0]["questions"]
        assert question["scope"]["extent"] == "local_numerical"
        assert question["numerical_endpoints"][1]-question["numerical_endpoints"][0] < .2
        assert question["status"] == ("established" if extent == "local_numerical" else "undetermined")
        assert (question["endpoints"] is None) == (extent == "full_parameter_domain")


def line_study(directory, *, initial=1., bounds=(-3., 3.), factor=1., slope=1., hard=True):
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
        "requirements": requirements}, "sources": [{"manual": {"id": "line", "expression": "a*x", "parameters": {
            "a": {"value": factor*initial, "unit": "m", "trainable": True,
                  "bounds": [None if v is None else factor*v for v in bounds]}}}}]}
    return create_study(plan, run_dir=directory / "study"), x[:12]


def test_coefficient_adoption_rechecks_fit_problem_parent_and_validation(tmp_path):
    from ml_platform_symbolic import choose_hypothesis, compare_equations
    from ml_platform_symbolic.estimation import fit_prediction_record
    from ml_platform_symbolic.hypothesis_storage import pack_hypotheses, unpack_hypotheses

    prepared_study, _ = line_study(tmp_path / "line")
    question = gaussian_question("slope", sigma=.1, noise_unit="m", extent="local_numerical")
    context = load_study(prepared_study)[0]
    analysis_2_quantities = {"slope": gaussian_quantity({"expression": "a"}, unit="m")}
    analysis_2_inference = {"slope": question}

    study = create_study({"prepared_run": context["prepared"]["run"], "purpose": "parameter_interpretation", "quantity_tolerances": {"slope": {"unit": "m", "max_width": 1., "quantity": analysis_2_quantities["slope"], "request": question}}, "sources": [{"manual": {"id": "line", "expression": "a*x", "parameters": {
            "a": {"value": 1.1, "unit": "m", "trainable": True, "bounds": [-3., 3.]}}}}]}, run_dir=tmp_path / "coefficient-study")
    analysis = evaluate_equations(study, interval_request(analysis_2_quantities, analysis_2_inference, [{"id": "slope", "range": [.5, 1.5]}], maxiters=1000), run_dir=tmp_path / "analysis")
    result_path = analysis / "result.json"
    result = read_json(result_path)
    verified = read_evaluation_result(analysis)
    [item] = result["results"]
    assert item["inference_validation"]["status"] == "verified"
    assert item["questions"][0]["status"] == "established"
    fit_path = Path(item["fit_artifact"])
    fit = read_json(fit_path)
    manifest_path = analysis / "manifest.json"
    manifest = read_json(manifest_path)
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[analysis])
    choice = choose_hypothesis(comparison, run_dir=tmp_path / "choice", candidate_id="line@manual",
                              reason="Declared conditional coefficient precision")
    assert read_json(choice / "decision.json")["status"] == "adopt"

    # Rehashing does not turn invalid inputs into valid same-fit evidence or
    # permit an ordinary profile to bypass its saved observations as fake EIV.
    for damage, message in (("nonfinite_input", "residual rows"), ("fake_eiv", "Ordinary profile")):
        damaged = deepcopy(result)
        answer = damaged["results"][0]
        if damage == "nonfinite_input":
            assert answer["fit_diagnostics"]["valid"][0] is True
            answer["fit_diagnostics"]["X"][0][0] = None
        else:
            del answer["fit_diagnostics"]
            answer["native"]["eiv"] = {}
            # Even a checksum-matched native attachment cannot relabel an
            # ordinary fitted subject or replace its same-fit observations.
            native_path = write_json(analysis / "fake_eiv_native.json", answer["native"])
            answer.update(native_artifact=str(native_path), native_sha256=digest(native_path))
        write_json(result_path, damaged)
        sealed = deepcopy(manifest)
        sealed["files"]["result.json"] = digest(result_path)
        if damage == "fake_eiv":
            sealed["files"][native_path.name] = digest(native_path)
        write_json(manifest_path, sealed)
        with pytest.raises(ValueError, match=message):
            read_evaluation_result(analysis)
        if damage == "fake_eiv":
            native_path.unlink()
    write_json(result_path, result)
    write_json(manifest_path, manifest)

    # Corruption is rejected by the common reader before comparison/adoption.
    changed = deepcopy(fit)
    changed["inference_validation"]["binding_sha256"] = "different validation"
    write_json(fit_path, changed)
    with pytest.raises(ValueError, match="checksum changed"):
        read_evaluation_result(analysis)
    with pytest.raises(ValueError, match="checksum changed"):
        compare_equations(study, run_dir=tmp_path / "comparison-unsealed", evaluations=[analysis])

    for change, rejected_by_reader, reason in (
        ("artifact_hash", True, "artifact changed or is unavailable"),
        ("train_binding", False, "same prepared Train"),
        ("input_coordinates", True, "parent's frozen coordinates"),
        ("parent_subject", True, "exact parent binding"),
        ("parent_equation", True, "exact parent binding"),
        ("parent_study", False, "different fitted problem"),
        ("inference_validation", False, "different fitted problem"),
    ):
        changed, changed_result = deepcopy(fit), deepcopy(result)
        if change == "train_binding":
            changed["fit_binding"]["train_sha256"] = "different Train"
        elif change == "input_coordinates":
            changed["variables"][0]["column"] = "different input"
        elif change.startswith("parent_"):
            key = {"parent_subject": "subject", "parent_equation": "equation_sha256", "parent_study": "study_sha256"}[change]
            changed["parent"][key] = "different parent"
        else:
            changed["inference_validation"]["binding_sha256"] = "different validation"
        write_json(fit_path, changed)
        changed_item = changed_result["results"][0]
        if change != "artifact_hash":
            changed_item["fit_sha256"] = digest(fit_path)
            for question in changed_item["questions"]:
                question["fit_sha256"] = changed_item["fit_sha256"]
        if not rejected_by_reader:
            # Keep the serialized fitted subject consistent with this artifact,
            # so adoption must inspect Train/parent-study/validation semantics.
            records = unpack_hypotheses(changed_result["hypotheses"])
            original = records[changed_item["prediction_record"]]
            rebound = fit_prediction_record(
                verified["request_subjects"][item["id"]], fit_path, artifact_reference=item["fit_artifact"])
            # These changes affect provenance only. The same numerical point
            # and coordinates retain their saved values, masks and metrics.
            assert rebound["equation"] == original["equation"]
            assert rebound["applicable_schema"] == original["applicable_schema"]
            records[changed_item["prediction_record"]] = rebound
            changed_item["fit_diagnostics"].update(
                fit_subject_id=rebound["id"], fit_subject=deepcopy(rebound["subject"]))
            changed_result["hypotheses"] = pack_hypotheses(records)
        write_json(result_path, changed_result)
        sealed = deepcopy(manifest)
        for path in (fit_path, result_path):
            sealed["files"][path.relative_to(analysis).as_posix()] = digest(path)
        write_json(manifest_path, sealed)
        if rejected_by_reader:
            with pytest.raises(ValueError, match=reason):
                read_evaluation_result(analysis)
            with pytest.raises(ValueError, match=reason):
                compare_equations(study, run_dir=tmp_path / f"comparison-{change}", evaluations=[analysis])
            continue
        assert read_evaluation_result(analysis)["results"][0]["fit_sha256"] == digest(fit_path)
        comparison = compare_equations(study, run_dir=tmp_path / f"comparison-{change}", evaluations=[analysis])
        with pytest.raises(ValueError, match=reason):
            choose_hypothesis(comparison, run_dir=tmp_path / f"choice-{change}", candidate_id="line@manual",
                              reason="Reject a fit rebound after analysis")
    assert read_json(fit_path)["inference_validation"]["status"] == "verified"
    assert not list(tmp_path.rglob("final_access.json"))


@pytest.mark.parametrize("extent", ["local_numerical", "full_parameter_domain"])
def test_curve_and_endpoints_keep_the_same_compiled_question_and_output_coordinates(tmp_path, extent):
    question = gaussian_question("slope", sigma=.1, noise_unit="m", extent=extent)
    quantity = gaussian_quantity({"expression": "a"}, unit="mm")
    study, x = line_study(tmp_path / "line", initial=.5)
    original = {name: digest(study / name) for name in ("study.json", "hypotheses.json", "numerical.npz")}
    expected = 1000*(1+np.array([-1, 1])*np.sqrt(2*1.920729410347062*.1**2/(x@x)))
    for label, extra in (("endpoints", {}), ("curve", {"step": 100.})):
        analysis = evaluate_equations(study, interval_request({"slope": quantity}, {"slope": question}, [{"id": "slope", "range": [500., 1500.], **extra}], maxiters=1000), run_dir=tmp_path / label)
        result = read_evaluation_result(analysis)
        [item] = result["results"]
        [actual] = item["questions"]
        assert item["native"]["solver"] == "scipy/SLSQP"
        assert actual["status"] == "established", result
        assert actual["request"] == {**question, "definition": quantity["definition"]} and actual["scope"]["extent"] == extent
        np.testing.assert_allclose(actual["endpoints"], expected, rtol=1e-7)
        fit = item["fit_diagnostics"]
        assert fit["status"] == "computed" and fit["reason"] is None
        assert fit["fit_subject_id"] == item["prediction_record"]["id"]
        assert fit["fit_subject"] == item["prediction_record"]["subject"]
        assert fit["inference_binding_sha256"] == item["inference_validation"]["binding_sha256"]
        assert fit["data_role"] == fit["fit_role"] == "train" and fit["n_rows"] == len(x)
        assert fit["sample_ids"] == [f"r{i}" for i in range(len(x))]
        assert fit["groups"] is None and fit["input_columns"] == ["x"] and fit["input_units"] == {"x": "1"}
        np.testing.assert_allclose(np.asarray(fit["X"])[:, 0], x, rtol=1e-14, atol=0)
        np.testing.assert_allclose(fit["observed_y"], x, rtol=1e-14, atol=0)
        # Independent affine oracle: y=x gives fitted a=1, whereas the frozen
        # requested state has a=.5. Native source_predictions are not this fit.
        np.testing.assert_allclose(fit["prediction"], x, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(fit["residual"], np.zeros(len(x)), atol=1e-8)
        assert fit["observed_prediction_metrics"]["rmse"] == pytest.approx(0., abs=1e-8)
        np.testing.assert_allclose(item["native"]["source_predictions"], .5*x, rtol=1e-14, atol=0)
        assert fit["valid"] == [True]*len(x) and fit["invalid_reason"] == [None]*len(x)
        assert fit["target_unit"] == "m" and fit["residual_coordinate_role"] == "difference"
        assert fit["observation_model"] == {"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "m", "estimand": "conditional_model"}
        assert fit["nll"] == pytest.approx(len(x)*(np.log(.1)+np.log(2*np.pi)/2), abs=1e-8)
        assert fit["data_sha256"] == result["observation_context"]["data_sha256"]
        if extra:
            raw = read_json(analysis / "native_0.json")["profiles"][0]
            assert max(raw["x"]) < 2. and "affine_interval" not in raw
        assert all(digest(study / name) == value for name, value in original.items())
    assert not list(tmp_path.rglob("final_access.json"))


@pytest.mark.parametrize("factor", [1., 1e-9])
def test_zero_unbounded_initial_state_is_conditioned_without_new_physical_bounds(tmp_path, factor):
    quantity = gaussian_quantity({"expression": "a"}, unit="m")
    question = gaussian_question("slope", sigma=.1*factor, noise_unit="m", extent="local_numerical")
    study, x = line_study(tmp_path / "line", initial=0., bounds=(None, None), factor=factor)
    analysis = evaluate_equations(study, interval_request({"slope": quantity}, {"slope": question}, [{"id": "slope", "range": [.5*factor, 1.5*factor]}], maxiters=1000), run_dir=tmp_path / "analysis")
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
    question = gaussian_question("slope", sigma=.5, noise_unit="m", extent="local_numerical")
    study, x = line_study(tmp_path / "line", initial=.8, bounds=(-1., 1.), slope=.8, hard=False)
    args = load_study(study)
    args[0].update(quantities={"slope": gaussian_quantity({"expression": "a"}, unit="m")}, questions={"slope": question})
    args[0]["study_sha256"] = digest(study / "study.json")
    args[0]["observation_context"] = _observation_context(args[0], args[3])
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
    result = evidence.run(*args, analysis, {"questions": [{"id": "slope", "range": [-2., 2.]}]})
    [actual] = result["results"][0]["questions"]
    assert actual["status"] == "established", result
    expected = [.8-np.sqrt(2*1.920729410347062*.5**2/(x@x)), 1.]
    np.testing.assert_allclose(actual["endpoints"], expected, rtol=1e-9)
    assert actual["endpoint_kinds"]["right"] == "parameter_bound"
    raw = read_json(analysis / "native_0.json")["quantities"][0]
    assert "endpoint_kinds" not in raw and raw["native_endpoints"]["right"] == 1.
