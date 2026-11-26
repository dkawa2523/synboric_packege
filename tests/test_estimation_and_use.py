from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import (
    assess_prediction_use,
    calibrate_prediction,
    choose_hypothesis,
    compare_equations,
    create_study,
    finalize_hypothesis,
    load_prediction_interval,
    render_report,
)
from ml_platform_symbolic.data import read_json, write_json
from ml_platform_symbolic.estimation import deming_line
from ml_platform_symbolic.execution_views import bind_view
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.hypotheses import predict_working
from ml_platform_symbolic.question_results import conditional_request, missing_precision
from ml_platform_symbolic.units import canonical_unit


def test_deming_recovers_latent_slope_and_coordinate_changes_preserve_it():
    rng = np.random.default_rng(87011)
    latent = rng.normal(size=20000)
    X = (latent + rng.normal(0, 0.7, len(latent)))[:, None]
    y = 4 * latent + 2 + rng.normal(0, 0.3, len(latent))
    variables = [{"id": "x0", "column": "x", "unit": "m"}]
    parameters = {
        "b": {"value": 1.0, "unit": "N/m", "bounds": [0, 10], "trainable": True, "origin": "user_declared"},
        "a": {"value": 0.0, "unit": "N", "bounds": [-10, 10], "trainable": True, "origin": "user_declared"},
    }
    equation = parse_expression("b*x0+a", variables, parameters=parameters, trainable=False)
    original = deepcopy(equation)
    options = dict(feature="x", slope="b", intercept="a", sigma_x=0.7, sigma_y=0.3, sigma_x_unit="m", sigma_y_unit="N")
    fitted, meaning = deming_line(equation, X, y, variables, {"unit": "N"}, options)
    assert fitted["parameters"]["b"]["value"] == pytest.approx(4, abs=0.05)
    assert np.polyfit(X[:, 0], y, 1)[0] < 3.0
    scaled = deepcopy(equation)
    scaled["parameters"]["b"].update(value=0.001, unit="kN/mm", bounds=[0, 0.01])
    scaled["parameters"]["a"].update(value=0, unit="kN", bounds=[-1, 1])
    # Compatible force/length units plus explicitly specified numerical origin shifts.
    converted, _ = deming_line(
        scaled,
        X * 1000 + 7,
        y / 1000 + 0.12,
        [{"id": "x0", "column": "x", "unit": "mm"}],
        {"unit": "kN"},
        {**options, "sigma_x": 700, "sigma_x_unit": "mm", "sigma_y": 0.0003, "sigma_y_unit": "kN"},
    )
    assert converted["parameters"]["b"]["value"] == pytest.approx(fitted["parameters"]["b"]["value"] / 1e6)
    assert equation == original and "latent" in meaning["estimation_target"]


@pytest.mark.parametrize("x_scale,y_scale", [(1e160, 1e160), (1e-170, 1e-170), (1e120, 1e-120), (1e-120, 1e120)])
def test_deming_keeps_finite_information_across_extreme_coordinates(x_scale, y_scale):
    import json

    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    parameters = {
        name: {"value": value, "unit": "1", "trainable": True, "bounds": [None, None], "origin": "user_declared"}
        for name, value in (("a", 1.0), ("b", 0.5))
    }
    equation = parse_expression("a*x0+b", variables, parameters=parameters, trainable=False)
    base = np.array([1.0, 2.0, 3.0, 4.0])
    fitted, evidence = deming_line(
        equation, (base * x_scale)[:, None], (2 * base + 1) * y_scale, variables, {"unit": "1"},
        dict(feature="x", slope="a", intercept="b", sigma_x=0.01*x_scale, sigma_y=0.01*y_scale,
             sigma_x_unit="1", sigma_y_unit="1"),
    )
    assert fitted["parameters"]["a"]["value"] / (y_scale / x_scale) == pytest.approx(2.0)
    assert fitted["parameters"]["b"]["value"] / y_scale == pytest.approx(1.0)
    json.dumps(evidence, allow_nan=False)


def test_deming_constant_target_does_not_lose_positive_tiny_error_variance():
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    equation = parse_expression("a*x0+b", variables, parameters={
        n: {"value": v, "unit": "1", "trainable": True, "origin": "user_declared"}
        for n, v in (("a", 1.0), ("b", 0.5))
    }, trainable=False)
    fitted, evidence = deming_line(
        equation, np.arange(4.0)[:, None], np.ones(4), variables, {"unit": "1"},
        dict(feature="x", slope="a", intercept="b", sigma_x=1.0, sigma_y=1e-300,
             sigma_x_unit="1", sigma_y_unit="1"),
    )
    assert fitted["parameters"]["a"]["value"] == 0
    assert fitted["parameters"]["b"]["value"] == 1
    assert evidence["sigma_y_working"] == 1e-300


@pytest.mark.parametrize("change", ["column", "public_unit", "requirements", "missing_schema"])
def test_derived_fit_cannot_be_reassigned_to_another_training_problem(synthetic_problem, tmp_path, change):
    from ml_platform_symbolic import fit_hypotheses
    from ml_platform_symbolic.equation_evaluation.api import load_study

    config = deepcopy(synthetic_problem)
    frame = pd.read_csv(config["data"]["local_path"])
    frame["z"] = 10 * frame["x"]
    frame.to_csv(config["data"]["local_path"], index=False)
    source = {"manual": {"id": "line", "expression": "a*x*x+b", "parameters": {
        "a": {"value": 1.0, "unit": "1", "trainable": True},
        "b": {"value": 0.5, "unit": "1", "trainable": True},
    }}}
    study = create_study({"problem": config, "sources": [source]}, run_dir=tmp_path / "study")
    fitted = fit_hypotheses(study, ids=["line@manual"], run_dir=tmp_path / "fit")
    artifact = fitted / "fit_0.json"
    original = artifact.read_bytes()
    modified = deepcopy(config)
    if change == "column":
        modified["data"].update(feature_columns=["z"], units={"z": "1", "y": "1"})
    elif change == "public_unit":
        modified["data"]["units"]["y"] = "pct"
    elif change == "requirements":
        modified['requirements']['max_nodes'] = 29
    else:
        incomplete = read_json(artifact)
        incomplete.pop("fit_schema_version")
        artifact = write_json(tmp_path / "incomplete_fit.json", incomplete)
    with pytest.raises(ValueError, match="prepared Train|Unsupported derived"):
        create_study({"problem": modified, "sources": [{"derived": str(artifact)}]}, run_dir=tmp_path / "different")
    assert (fitted / "fit_0.json").read_bytes() == original
    assert load_study(study)[1][0]["id"] == "line@manual"


@pytest.mark.parametrize("change", ["input_role", "target_unit", "public_conversion", "missing_parent"])
def test_derived_import_checks_saved_coordinates_beside_the_train_binding(synthetic_problem, tmp_path, change):
    from ml_platform_symbolic import fit_hypotheses

    study = create_study({"problem": synthetic_problem, "sources": [{"manual": {
        "id": "law", "expression": "a*x*x+b", "parameters": {
            name: {"value": 1, "unit": "1", "trainable": True} for name in ("a", "b")
        },
    }}]}, run_dir=tmp_path / "study")
    fitted = fit_hypotheses(study, ids=["law@manual"], run_dir=tmp_path / "fit")
    artifact = read_json(fitted / "fit_0.json")
    if change == "input_role":
        artifact["variables"][0]["coordinate_role"] = "difference"
    elif change == "target_unit":
        artifact["target"]["unit"] = "pct"
    elif change == "public_conversion":
        artifact["unit_coordinates"] = {**(artifact["unit_coordinates"] or {}), "target": {"scale": 2}}
    else:
        artifact["parent"].pop("subject")
    changed = write_json(tmp_path / "changed-fit.json", artifact)
    with pytest.raises(ValueError, match="coordinates differ|conversion differs|parent subject"):
        create_study({"problem": synthetic_problem, "sources": [{"derived": str(changed)}]},
                     run_dir=tmp_path / "import")


def test_derived_fit_replays_in_an_equivalent_prepare_without_changing_its_parent(synthetic_problem, tmp_path):
    from ml_platform_symbolic import fit_hypotheses
    from ml_platform_symbolic.equation_evaluation.api import load_study

    source = {"manual": {"id": "line", "expression": "a*x*x+b", "parameters": {
        "a": {"value": 1.0, "unit": "1", "trainable": True},
        "b": {"value": 0.5, "unit": "1", "trainable": True},
    }}}
    study = create_study({"problem": synthetic_problem, "sources": [source]}, run_dir=tmp_path / "study")
    parent_bytes = (study / "hypotheses.json").read_bytes()
    fitted = fit_hypotheses(study, ids=["line@manual"], run_dir=tmp_path / "fit")
    artifact = read_json(fitted / "fit_0.json")
    replay = create_study({"problem": synthetic_problem, "sources": [{"derived": str(fitted / "fit_0.json")}]},
                          run_dir=tmp_path / "another-prepare")
    _, records, rows, _ = load_study(replay)
    assert records[0]["equation"] == artifact["equation"]
    assert records[0]["subject"] != artifact["parent"]["subject"]
    assert records[0]["origin"]["parent"] == artifact["parent"]
    assert rows[0]["eligible"] and rows[0]["metrics"]["selection"]["rmse"] < 1e-7
    assert artifact["solver"]["success"] and artifact["solver"]["nfev"] > 0
    assert artifact["fit_binding"]["train_sha256"]
    assert (study / "hypotheses.json").read_bytes() == parent_bytes


@pytest.mark.parametrize("mode,enforcement", [("search", "hard"), ("search", "soft"), ("filter", None)])
def test_fit_inherits_the_declared_response_intent(synthetic_problem, tmp_path, mode, enforcement):
    from ml_platform_symbolic import fit_hypotheses

    config = deepcopy(synthetic_problem)
    config["search"]["response_mode"] = mode
    config['requirements']['required_responses'].update(points=[{'x': 1.0}], bounds=[None, 1.5], enforcement=enforcement)
    source = {"manual": {"id": "restricted", "expression": "a*x+fixed", "parameters": {
        "a": {"value": 0.5, "unit": "1", "trainable": True, "bounds": [0, 20]},
        "fixed": {"value": 1.0, "unit": "1", "trainable": False},
    }}}
    study = create_study({"problem": config, "sources": [source]}, run_dir=tmp_path / "study")
    fitted = fit_hypotheses(study, ids=["restricted@manual"], run_dir=tmp_path / "fit")
    artifact = read_json(fitted / "fit_0.json")
    response = artifact["response_fit"]
    assert response["enforcement"] == (enforcement or "filter")
    assert artifact["equation"]["parameters"]["fixed"]["value"] == 1.0
    if enforcement == "hard":
        assert response["finite_point_feasible"] and artifact["equation"]["parameters"]["a"]["value"] <= 0.5
    elif enforcement == "soft":
        assert artifact["solver"]["additional_objective_residuals"]
        assert "shared mean squared response" in artifact["observation_model"]["objective"]
    else:
        assert response["stage"] == "after_fit" and not response["finite_point_feasible"]


def test_common_precision_question_does_not_depend_on_backend_name():
    request = conditional_request(
        "slope",
        confidence_level=0.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": 0.1, "unit": "N"},
    )
    request = {**request, "definition": {"expression": "slope"}}
    question = dict(
        request=request,
        candidate_id="law",
        kind="conditional_interval",
        estimand="conditional_model",
        quantity="slope",
        question_id="slope",
        status="established",
        unit="N/m",
        endpoints=[3.9, 4.1],
    )
    analysis = [{"result": {"method": "replacement_evaluator", "results": [{"id": "law", "questions": [question]}]}}]
    assert missing_precision(analysis, "law", {"slope": {"unit": "N/m", "max_width": 0.3, "request": request}}) == []
    assert missing_precision(analysis, "law", {"slope": {"unit": "N/m", "max_width": 0.1, "request": request}})


def test_weighted_views_preserve_mass_and_freeze_settings():
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    records = {
        "id": "smc",
        "kind": "ensemble",
        "members": [
            {"equation": parse_expression("x0", variables, trainable=False), "weight": 0.8},
            {"equation": parse_expression("x0+10", variables, trainable=False), "weight": 0.2},
        ],
    }
    mean = bind_view(records)
    high = bind_view(records, {"name": "weighted_quantile", "settings": {"q": 0.9}})
    np.testing.assert_allclose(predict_working(mean, np.array([[1.0]]), variables)[0], [3])
    np.testing.assert_allclose(predict_working(high, np.array([[1.0]]), variables)[0], [11])
    assert mean["members"] == high["members"] and mean["subject"] != high["subject"]
    high["execution_view"]["settings"]["q"] = 0.1
    with pytest.raises(ValueError, match="subject"):
        predict_working(high, np.array([[1.0]]), variables)


def test_frozen_point_calibration_then_use_not_adoption_before_width(synthetic_problem, tmp_path):
    study = create_study(
        {
            "problem": synthetic_problem,
            "engineering_tolerance": {"value": 0.1, "unit": canonical_unit(synthetic_problem["data"]["units"][synthetic_problem["data"]["target_column"]])},
            "sources": [{"manual": {"id": "point", "expression": "2*x*x+1"}}],
        },
        run_dir=tmp_path / "study",
    )
    comparison = compare_equations(study, run_dir=tmp_path / "comparison")
    policy = dict(
        alpha=0.1,
        exchangeability="exchangeable_groups",
        group_column="group",
        observation_model="independent grouped additive observations",
        max_width=0.1,
        unit="1",
    )
    choice = choose_hypothesis(
        comparison,
        run_dir=tmp_path / "frozen",
        candidate_id="point@manual",
        reason="Fixed before independent calibration",
        calibration_plan=policy,
    )
    assert read_json(choice / "decision.json")["status"] == "frozen_prediction"
    with pytest.raises(ValueError, match="adopted"):
        finalize_hypothesis(study, choice, run_dir=tmp_path / "premature")
    x = np.linspace(0.5, 3, 120)
    calibration = tmp_path / "cal.csv"
    pd.DataFrame(
        dict(
            sample_id=[f"cal{i}" for i in range(120)],
            group=np.repeat([f"calg{i}" for i in range(40)], 3),
            x=x,
            y=2 * x * x + 1 + 0.02,
        )
    ).to_csv(calibration, index=False)
    interval = calibrate_prediction(
        study,
        choice,
        calibration,
        run_dir=tmp_path / "interval",
        **{k: policy[k] for k in ("alpha", "exchangeability", "group_column", "observation_model")},
    )
    use = assess_prediction_use(choice, interval, run_dir=tmp_path / "use")
    assessed = read_json(use / "decision.json")
    assert assessed["status"] == "adopt"
    assert "does not preserve nominal coverage" in assessed["use_scope"]
    assert "conditional on acceptance" in read_json(interval / "interval.json")["limits"]
    assert load_prediction_interval(interval).metadata["candidate_id"] == "point@manual"
    render_report(comparison, output=tmp_path / "report.html", decision_dir=use, prediction_interval=interval)
    from ml_platform_symbolic.report_data import build_report_view

    displayed = build_report_view(comparison, decision_dir=use, prediction_interval=interval)
    assert displayed["decision"]["use_scope"] == assessed["use_scope"]
    result = finalize_hypothesis(study, use, run_dir=tmp_path / "final")
    assert result.artifacts["model_bundle"].is_file()


def test_public_estimator_reads_error_assumptions_from_problem_only(synthetic_problem, tmp_path):
    from ml_platform_symbolic import fit_hypotheses

    config = deepcopy(synthetic_problem)
    config["observation_model"] = {
        "target_meaning": "observed_response",
        "errors": {
            "kind": "independent_additive_known_sigma",
            "inputs": {"x": {"value": 0.1, "unit": "1"}},
            "target": {"value": 0.2, "unit": "1"},
        },
        "assumptions": "synthetic known homoscedastic error example",
    }
    params = {
        n: {"value": 1.0, "unit": "1", "trainable": True, "bounds": [-100.0, 100.0], "origin": "user_declared"}
        for n in ("slope", "offset")
    }
    study = create_study(
        {
            "problem": config,
            "sources": [{"manual": {"id": "line", "expression": "slope*x+offset", "parameters": params}}],
        },
        run_dir=tmp_path / "study",
    )
    before = (study / "hypotheses.json").read_bytes()
    fits = fit_hypotheses(
        study,
        run_dir=tmp_path / "deming",
        ids=["line@manual"],
        estimator="linear_deming",
        options={"feature": "x", "slope": "slope", "intercept": "offset"},
    )
    artifact = read_json(read_json(fits / "fits.json")["artifacts"][0])
    assert artifact["observation_model"]["variance_ratio"] == pytest.approx(4.0)
    assert artifact["fit_role"] == "train" and (study / "hypotheses.json").read_bytes() == before
    with pytest.raises(ValueError, match="known errors belong"):
        fit_hypotheses(
            study,
            run_dir=tmp_path / "duplicate",
            ids=["line@manual"],
            estimator="linear_deming",
            options={"feature": "x", "slope": "slope", "intercept": "offset", "sigma_x": 0.1},
        )


def test_zero_covariance_deming_horizontal_limit_is_not_misreported_as_unidentified():
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    parameters = {
        name: {"value": 0.5, "unit": "1", "trainable": True, "bounds": [-5, 5], "origin": "user_declared"}
        for name in ("a", "b")
    }
    equation = parse_expression("a*x0+b", variables, parameters=parameters, trainable=False)
    fitted, _ = deming_line(
        equation,
        np.array([[-1.0], [0.0], [1.0]]),
        np.array([1.0, 0.0, 1.0]),
        variables,
        {"unit": "1"},
        dict(feature="x", slope="a", intercept="b", sigma_x=1.0, sigma_y=1.0, sigma_x_unit="1", sigma_y_unit="1"),
    )
    assert fitted["parameters"]["a"]["value"] == 0
    assert fitted["parameters"]["b"]["value"] == pytest.approx(2 / 3)


def test_declared_constrained_fit_retains_fixed_coefficients_and_is_replayable(synthetic_problem, tmp_path):
    from ml_platform_symbolic import fit_hypotheses
    from ml_platform_symbolic.equation_evaluation.api import load_study

    config = deepcopy(synthetic_problem)
    config["search"]["response_mode"] = "search"
    config['requirements']['required_responses'].update(points=[{'x': 1.0}], bounds=[None, 1.5], enforcement='hard')
    source = {"manual": {"id": "restricted", "expression": "slope*x+offset", "parameters": {
        "slope": {"value": 0.5, "unit": "1", "trainable": True, "bounds": [0, 20]},
        "offset": {"value": 1.0, "unit": "1", "trainable": False},
    }}}
    study = create_study({"problem": config, "sources": [source]}, run_dir=tmp_path / "study")
    context, parent, _, _ = load_study(study)
    constrained = fit_hypotheses(study, ids=["restricted@manual"], run_dir=tmp_path / "constrained")
    artifact = read_json(constrained / "fit_0.json")
    assert artifact["equation"]["parameters"]["slope"]["value"] == pytest.approx(0.5)
    assert artifact["equation"]["parameters"]["offset"] == parent[0]["equation"]["parameters"]["offset"]
    assert artifact["solver"]["solver"] == "SLSQP"
    assert artifact["fit_binding"]["train_sha256"]
    assert artifact["parent"]["subject"] == parent[0]["subject"]
    assert artifact["response_fit"]["finite_point_feasible"] is True
    replay = create_study({
        "prepared_run": context["prepared"]["run"], "sources": [source, {"derived": str(constrained / "fit_0.json")}],
    }, run_dir=tmp_path / "replay")
    _, records, rows, _ = load_study(replay)
    assert records[1]["id"] == "restricted@manual/train_response_fit"
    assert records[1]["origin"]["fit"]["response_fit"] == artifact["response_fit"]
    assert records[1]["equation"] == artifact["equation"] and rows[1]["requirements_eligible"] is True

    config['requirements']['required_responses']['enforcement'] = "soft"
    soft = create_study({"problem": config, "sources": [source]}, run_dir=tmp_path / "soft")
    with pytest.raises(ValueError, match="no condition overrides"):
        fit_hypotheses(soft, ids=["restricted@manual"], run_dir=tmp_path / "conflict",
                       options={"response_constraints": True})


def test_explicit_audit_keeps_subjects_and_external_history(synthetic_problem, tmp_path):
    import csv

    from ml_platform_symbolic import audit_hypotheses
    from ml_platform_symbolic.report_data import build_report_view
    from ml_platform_symbolic.reporting import export_outputs
    from ml_platform_symbolic.selection import load_audit

    ids = ["restricted@manual", "full@manual"]
    study = create_study({
        "problem": synthetic_problem,
        "sources": [{"manual": {"id": name, "expression": expression}} for name, expression in (
            ("full", "2*x*x+1"), ("restricted", "2*x+1"), ("unused", "x"),
        )],
        "purpose": "local_prediction", "engineering_tolerance": {"value": 0.01, "unit": canonical_unit(synthetic_problem["data"]["units"][synthetic_problem["data"]["target_column"]])}, "final_history": "declared_unseen",
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, pair_ids=ids, run_dir=tmp_path / "comparison")
    with pytest.raises(ValueError, match="nonempty, unique"):
        choose_hypothesis(comparison, audit_ids=[ids[0], ids[0]], reason="Compare", run_dir=tmp_path / "duplicate")
    decision = choose_hypothesis(comparison, audit_ids=ids, reason="Fixed contrast", run_dir=tmp_path / "choice")
    frozen_pair = [["full@manual", "restricted@manual"]]
    choice = read_json(decision / "decision.json")
    assert choice["audit_pairs"] == frozen_pair
    altered = tmp_path / "altered-choice"
    write_json(altered / "decision.json", {**choice, "audit_pairs": [ids]})
    with pytest.raises(ValueError, match="pairs differ from the frozen comparison"):
        audit_hypotheses(study, altered, run_dir=tmp_path / "must-not-open-final")
    assert not (tmp_path / "must-not-open-final").exists()
    final = audit_hypotheses(study, decision, run_dir=tmp_path / "final")
    table = tmp_path / "external.csv"
    table.write_text("sample_id,group,x,y\nnew-a,21,2,9\nnew-b,22,3,19\n", encoding="utf-8")
    plan = write_json(tmp_path / "external.json", {"table": table.name, "source": "Constructed follow-up observations",
                      "units": {"x": "1", "y": "1"}, "history": "known_exposed"})
    external = audit_hypotheses(study, decision, external=plan, run_dir=tmp_path / "external")
    for completed in (final, external):
        audit, pool = load_audit(completed)
        assert pool["scored_ids"] == [r["id"] for r in audit["results"]] == ids
        pair, = audit["pairs"]
        assert pool["pair_ids"] == [[pair["left"], pair["right"]]] == frozen_pair
        assert pair["paired_mse_difference"] < 0
        assert audit["selection_changed"] is False and audit["refit"] is False
        assert audit["results"][0]["target_metrics"]["rmse"] > 1
        assert audit["results"][1]["target_metrics"]["rmse"] == pytest.approx(0, abs=1e-12)
        view = build_report_view(comparison, decision_dir=decision, audit_dir=completed, show_ids=ids)
        assert set(view["audit"]["rows"]) == set(ids)
    assert load_audit(external)[0]["final_history"] == "known_exposed"
    with np.load(external / "predictions.npz", allow_pickle=False) as data:
        np.testing.assert_allclose(data["pair_0_difference"], [4, 12])
        np.testing.assert_allclose(data["pair_0_squared_error_difference"], [-16, -144])
        np.testing.assert_allclose(data["pair_inputs"], [[2], [3]])
    output = export_outputs(comparison, output_dir=tmp_path / "outputs", figures=False, decision_dir=decision,
                            audit_dir=external, show_ids=ids)
    with (output / "tables/audit_metrics.csv").open(newline="", encoding="utf-8") as file:
        overall = [r for r in csv.DictReader(file) if r["scope"] == "all"]
    assert [r["subject_id"] for r in overall] == ids
    assert all(r["partition"] == "External" and r["history"] == "known_exposed" for r in overall)
    assert read_json(decision / "decision.json")["status"] == "defer"


def test_predeclared_prediction_criterion_does_not_turn_selection_adopt_into_final_success():
    from ml_platform_symbolic.selection import prediction_support

    frozen_tolerance = 8.0
    assert prediction_support({"rmse": 7.28}, tolerance=frozen_tolerance)["established"] is True
    result = prediction_support({"rmse": 12.35}, tolerance=frozen_tolerance)
    assert result["established"] is False and result["criteria"]["rmse_max"] == frozen_tolerance
    assert prediction_support({"rmse": 1.0}, tolerance=frozen_tolerance, coverage=0.9)["established"] is False
    assert prediction_support(None, tolerance=frozen_tolerance)["established"] is None


def test_input_error_cannot_promote_fixed_x_interval_to_latent_coefficients():
    request = conditional_request(
        "slope",
        confidence_level=0.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": 0.1, "unit": "N"},
    )
    request = {**request, "definition": {"expression": "slope"}}
    question = {
        "request": request,
        "kind": "conditional_interval",
        "estimand": "conditional_model",
        "quantity": "slope",
        "question_id": "slope",
        "status": "established",
        "unit": "N/m",
        "endpoints": [3.0, 3.01],
    }
    analyses = [{"result": {"method": "any_fixed_X_backend", "results": [{"id": "line", "questions": [question]}]}}]
    required = {"slope": {"unit": "N/m", "max_width": 0.1, "request": request}}
    assert not missing_precision(analyses, "line", required, estimand="conditional_model")
    assert missing_precision(analyses, "line", required, estimand="latent_relation")


def test_coefficient_choice_uses_questions_not_prediction_rmse(synthetic_problem, tmp_path):
    from ml_platform_symbolic import evaluate_equations, export_result, load_result
    from ml_platform_symbolic.equation_evaluation.api import load_study, read_evaluation_result
    from scipy.stats import chi2

    request = conditional_request("slope", confidence_level=.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "1"})
    quantities = {"slope": {"unit": "1", "definition": {"expression": "slope"}}}
    config = deepcopy(synthetic_problem)
    config["requirements"]["required_responses"] = {
        "points": [{"x": 1.}], "bounds": [0., None], "enforcement": "hard"}
    study = create_study({"problem": config, "purpose": "parameter_interpretation",
        "engineering_tolerance": {"value": 1e-8, "unit": "1"},
        "quantity_tolerances": {"slope_precision": {"unit": "1", "max_width": .5,
            "quantity": quantities["slope"], "request": request}},
        "sources": [{"manual": {"id": "line", "expression": "slope*x", "parameters": {
            "slope": {"value": 1., "unit": "1", "trainable": True, "bounds": [0., 20.]}}}}]}, run_dir=tmp_path / "study")
    analysis = evaluate_equations(study, {"kind": "interval", "method": "profile", "quantities": quantities,
        "questions": {"slope_precision": {**request, "range": [0., 20.]}}}, run_dir=tmp_path / "profile")
    result = read_evaluation_result(analysis)
    [question] = result["results"][0]["questions"]
    fitted = result["results"][0]["prediction_record"]
    assert fitted["id"] != "line@manual" and fitted["native_check"]["passed"] is None
    assert result["request_subjects"]["line@manual"]["equation"]["parameters"]["slope"]["value"] == 1.
    arrays = load_study(study)[3]
    x, y = arrays["train_X"][:, 0], arrays["train_y"]
    center = x @ y / (x @ x)
    radius = np.sqrt(chi2.ppf(.95, 1) * .1**2 / (x @ x))
    np.testing.assert_allclose(question["endpoints"], [center-radius, center+radius], atol=1e-5)
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[analysis])
    assert read_json(comparison / "comparison.json")["candidates"][0]["rmse"] > 1e-8
    choice = choose_hypothesis(comparison, run_dir=tmp_path / "choice", candidate_id="line@manual",
                               reason="Declared fixed-structure coefficient precision, not prediction accuracy")
    assert read_json(choice / "decision.json")["status"] == "adopt"
    result = finalize_hypothesis(study, choice, run_dir=tmp_path / "result")
    assert set(result.artifacts) == {"coefficient_result"} and result.extra["final_accessed"] is False
    package = export_result(analysis, subjects={"initial": "line@manual", "baseline": fitted["id"]}, run_dir=tmp_path / "handoff")
    study.rename(tmp_path / "hidden-study")
    analysis.rename(tmp_path / "hidden-profile")
    reloaded = load_result(package, load_predictors=True)
    [template] = [value for value in reloaded["request_templates"].values() if value["kind"] == "interval"]
    assert template["ids"] == [reloaded["subject_ids"]["initial"]]
    assert reloaded["subject_ids"]["baseline"] not in template["ids"]
    point = pd.DataFrame({"x": [1.]})
    np.testing.assert_allclose(reloaded["predictions"]["baseline"].predict(point), [center], atol=1e-6)
    np.testing.assert_array_equal(reloaded["predictions"]["initial"].predict(point), [1.])
    assert reloaded["records"]["baseline"]["equation"] == fitted["equation"]
    assert not list(tmp_path.rglob("final_access.json"))
