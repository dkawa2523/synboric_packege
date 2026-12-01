from copy import deepcopy
from pathlib import Path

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
from ml_platform_symbolic.hypotheses import Prediction
from ml_platform_symbolic.question_results import conditional_request
from ml_platform_symbolic.units import canonical_unit


def test_hard_response_fit_requires_exact_and_executable_feasibility(tmp_path):
    from ml_platform_symbolic import fit_hypotheses

    frame = pd.DataFrame(dict(sample_id=[f"s{i}" for i in range(8)], x=np.arange(8.), y=np.full(8, .75)))
    table = tmp_path / "observations.csv"
    split = tmp_path / "split.csv"
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train"] * 4 + ["selection"] * 2 + ["final"] * 2).to_csv(split, index=False)
    problem = {
        "data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y", "units": {"x": "1", "y": "1"}},
        "split": {"file": str(split)}, "search": {"engines": []},
        "requirements": {"required_responses": {"points": [{"x": 1e16}], "bounds": [0., 0.], "enforcement": "hard"}},
    }
    source = {"manual": {"id": "trial", "expression": "(x+a)-x", "parameters": {
        "a": {"value": .75, "unit": "1", "trainable": True, "bounds": [.5, 2.]},
    }}}
    study = create_study({"problem": problem, "sources": [source]}, run_dir=tmp_path / "study")
    # The real response equals a throughout the box. Rounding to zero at
    # the saved Float64 point cannot satisfy the original equality.
    assert (1e16 + .75) - 1e16 == 0.
    with pytest.raises(ValueError, match="No feasible coefficient iterate"):
        fit_hypotheses(study, run_dir=tmp_path / "fit", ids=["trial@manual"])

    source["manual"]["parameters"]["a"].update(value=0., bounds=[0., 2.])
    feasible = create_study({"problem": problem, "sources": [source]}, run_dir=tmp_path / "feasible")
    fit = fit_hypotheses(feasible, run_dir=tmp_path / "fit-zero", ids=["trial@manual"])
    result = read_json(fit / "fit_0.json")
    assert result["equation"]["parameters"]["a"]["value"] == 0
    assert result["response_fit"]["finite_point_feasible"] and result["response_fit"]["source_point_feasible"]


def test_fit_keeps_distinct_decimal_readings_across_source_and_study(synthetic_problem, tmp_path):
    import json
    from fractions import Fraction

    from ml_platform_symbolic import export_result, load_result, prepare_problem
    from ml_platform_symbolic.equation_evaluation.api import load_study
    from ml_platform_symbolic.estimation import compile_fit_response, fit_response_checks

    def prepared(name, literal, intent):
        config = deepcopy(synthetic_problem)
        config["search"]["engines"] = []
        response = {"points": [{"x": "reading"}], "bounds": ["reading", None]}
        if intent == "filter":
            config["search"]["response_mode"] = intent
        else:
            response["enforcement"] = intent
        config["requirements"]["required_responses"] = response
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(config).replace('"reading"', literal), encoding="utf-8")
        return prepare_problem(path, run_dir=tmp_path / (name + "-prepared"))["run"]

    low, high = "0.999999999999999999", "1.000000000000000001"
    assert float(low) == float(high) == 1.
    source = create_study({"prepared_run": prepared("source", low, "hard"),
                           "sources": [{"manual": {"id": "line", "expression": "x"}}]}, run_dir=tmp_path / "source")
    comparison = compare_equations(source, pair_ids=[], run_dir=tmp_path / "comparison")
    package = export_result(comparison, run_dir=tmp_path / "package", figures=False, subjects={"line": "line@manual"})
    for intent in ("hard", "soft", "filter"):
        study = create_study({"prepared_run": prepared(intent, high, intent), "sources": load_result(package)["sources"]},
                             run_dir=tmp_path / intent)
        context, [record], _, arrays = load_study(study)
        variables = context["variables"]
        compiled, enforcement = compile_fit_response(record, context, arrays, variables, context["target"])
        target = (compiled if intent == "hard" else compiled["soft_response" if intent == "soft" else "post_response"])
        source_term = next(term for term in compiled["terms"] if "source_coefficient_premise" in term["origins"])
        target_term = next(term for term in target["terms"] if intent != "hard" or "study_coefficient_requirement" in term["origins"])
        for scope, term, literal in ((compiled, source_term, low), (target, target_term, high)):
            [index] = term["indices"]
            assert scope["points"][index] == [1.]
            assert scope["exact_points"][index] == [str(Fraction(literal))]
            assert term["exact_bounds"] == [str(Fraction(literal)), None]
        assert all(fit_response_checks(record["equation"], variables, compiled, enforcement).values())
        constant = parse_expression("1", variables, trainable=False)
        expected = {"hard": False} if intent == "hard" else {"hard": True, intent: False}
        assert fit_response_checks(constant, variables, compiled, enforcement) == expected


def test_imported_hard_response_constrains_train_fits_through_a_second_handoff(tmp_path):
    from ml_platform_symbolic import evaluate_equations, export_result, fit_hypotheses, load_result
    from ml_platform_symbolic.equation_evaluation.api import load_study, read_evaluation_result

    x = np.tile(np.arange(1., 5.), 4)
    group = np.repeat(["A", "B", "C", "D"], 4)
    y = 2 * x + np.repeat([5., 8., 3., 4.], 4)
    ids = [f"r{i}" for i in range(len(x))]
    split = tmp_path / "split.csv"
    pd.DataFrame(dict(sample_id=ids, partition=np.repeat(["train", "train", "selection", "final"], 4))).to_csv(
        split, index=False,
    )

    def problem(unit, factor, lower):
        path = tmp_path / f"data-{unit}.csv"
        pd.DataFrame(dict(sample_id=ids, batch=group, x=x * factor, y=y * factor)).to_csv(path, index=False)
        return {"data": {"local_path": str(path), "feature_columns": ["x"], "target_column": "y",
                         "units": {"x": unit, "y": unit}, "domain": {"x": [lower, 4 * factor]}},
                "split": {"file": str(split), "group_column": "batch"}, "search": {"engines": []}}

    def response(problem, enforcement, value):
        bounds = {"points": [{"x": 0.}], "bounds": [value, value]}
        if enforcement == "filter":
            return {**problem, "search": {**problem["search"], "response_mode": "filter"},
                    "requirements": {"required_responses": bounds}}
        return {**problem, "requirements": {"required_responses": {**bounds, "enforcement": enforcement}}}

    parameter = {"value": 1., "unit": "1", "trainable": True}
    line = {"manual": {"id": "line", "expression": "a*x+b",
                       "parameters": {"a": parameter, "b": {**parameter, "value": 0., "unit": "m"}}}}
    source = create_study({"problem": response(problem("cm", 100, 0), "hard", 0.), "sources": [line]},
                          run_dir=tmp_path / "source")
    comparison = compare_equations(source, pair_ids=[], run_dir=tmp_path / "source-comparison")
    package = export_result(comparison, run_dir=tmp_path / "source-package", figures=False, subjects={"line": "line@manual"})
    imports = load_result(package)["sources"]
    receiver = problem("m", 1, 1)
    study = create_study({"problem": receiver, "sources": imports}, run_dir=tmp_path / "receiver")
    [line_record] = load_study(study)[1]
    identifier = line_record["id"]
    expected = x[:8] @ y[:8] / (x[:8] @ x[:8])
    directory = fit_hypotheses(study, run_dir=tmp_path / "fit", ids=[identifier])
    fit = directory / "fit_0.json"
    artifact = read_json(fit)
    assert artifact["equation"]["parameters"]["a"]["value"] == pytest.approx(expected, abs=1e-6)
    assert artifact["equation"]["parameters"]["b"]["value"] == 0.
    assert artifact["fit_response"]["compiled"]["points"] == [[0.]]
    assert artifact["condition_metadata"]["declared_response_premise"]["schema"]["variables"][0]["domain"] == [0., 4.]
    assert artifact["variables"][0]["domain"] == [1., 4.]
    with pytest.raises(NotImplementedError, match="Deming does not optimize hard response"):
        fit_hypotheses(study, run_dir=tmp_path / "deming", ids=[identifier], estimator="linear_deming")

    group_fit = evaluate_equations(study, {"kind": "group_fit", "id": identifier, "shared_parameters": ["a"],
                                           "group_parameters": ["b"]}, run_dir=tmp_path / "group")
    grouped = read_evaluation_result(group_fit)
    assert grouped["outcome"] == "ok", grouped.get("reason")
    assert grouped["fit"]["shared"]["a"] == pytest.approx(expected, abs=1e-6)
    assert grouped["fit"]["by_group"] == {"A": {"b": 0.}, "B": {"b": 0.}}
    assert grouped["fit"]["solver"]["joint_feasible_dimension"] == 1

    zero = {"manual": {"id": "zero", "expression": "z", "parameters": {"z": {"value": 0., "unit": "m", "trainable": False}}}}
    paired = create_study({"problem": receiver, "sources": [*imports, zero]}, run_dir=tmp_path / "paired-study")
    pair = [identifier, "zero@manual"]
    contrast = evaluate_equations(paired, {"kind": "quantity_difference", "pair": pair, "sampling_unit": "groups",
        "assumptions": "Independent synthetic groups", "draws": 4, "seed": 10, "confidence_level": .5,
        "quantities": {"intercept": {"unit": "m", "definitions": {
            identifier: {"expression": "b"}, "zero@manual": {"expression": "z"},
        }}}}, run_dir=tmp_path / "contrast")
    result = read_evaluation_result(contrast)
    [answer] = result["answers"]
    assert answer["baseline_difference"] == 0. and answer["endpoints"] is None
    assert all(draw["operands"][identifier]["coefficients"]["b"] == 0. for draw in result["draws"])

    new_study = create_study({"problem": receiver, "sources": [{"derived": str(fit)}]}, run_dir=tmp_path / "derived")
    [derived] = load_study(new_study)[1]
    new_comparison = compare_equations(new_study, pair_ids=[], run_dir=tmp_path / "derived-comparison")
    new_package = export_result(new_comparison, run_dir=tmp_path / "derived-package", figures=False,
                                subjects={"line": derived["id"]})
    receiver_open = problem("m", 1, 0)
    second_import = load_result(new_package)["sources"]
    detached = create_study({"problem": receiver_open, "sources": second_import}, run_dir=tmp_path / "reimport")
    [detached_record] = load_study(detached)[1]
    assert detached_record["origin"]["metadata"]["declared_response_premise"] == artifact["condition_metadata"]["declared_response_premise"]
    reestimated = fit_hypotheses(detached, run_dir=tmp_path / "refit-after-second-handoff", ids=[detached_record["id"]])
    replay = read_json(reestimated / "fit_0.json")
    assert replay["equation"]["parameters"]["b"]["value"] == 0.
    assert replay["variables"][0]["domain"] == [1., 4.]

    for intent in ("hard", "soft", "filter"):
        next_study = create_study({"problem": response(receiver_open, intent, 1.), "sources": imports},
                                  run_dir=tmp_path / f"receive-{intent}")
        [record] = load_study(next_study)[1]
        assert record["origin"]["metadata"]["declared_response_premise"] == artifact["condition_metadata"]["declared_response_premise"]
        if intent == "hard":
            with pytest.raises(ValueError, match="Contradictory response constraint bounds"):
                fit_hypotheses(next_study, run_dir=tmp_path / "contradiction", ids=[record["id"]])
        else:
            second = fit_hypotheses(next_study, run_dir=tmp_path / f"{intent}-fit", ids=[record["id"]])
            saved = read_json(second / "fit_0.json")
            assert saved["equation"]["parameters"]["b"]["value"] == 0.
            phase = "soft_response" if intent == "soft" else "post_response"
            assert saved["fit_response"]["compiled"][phase]["terms"][0]["lower"] == 1.
            assert saved["fit_response"]["checks"] == {"hard": True, intent: False}
            assert saved["solver"]["additional_objective_residuals"] == (intent == "soft")


def test_group_fit_risk_is_independent_of_row_evaluation_risk(tmp_path):
    from ml_platform_symbolic import fit_hypotheses, prepare_problem, run_discovery
    from ml_platform_symbolic.equation_evaluation.api import load_study

    groups = ["A"] * 100 + ["B", "C", "C", "D"]
    values = [0.] * 100 + [10., 0., 0., 0.]
    frame = pd.DataFrame({"sample_id": [f"p{i}" for i in range(len(groups))],
                          "batch": groups, "x": np.linspace(.1, .9, len(groups)), "y": values})
    frame.to_csv(tmp_path / "table.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"] * 101 + ["selection"] * 2 + ["final"]).to_csv(
        tmp_path / "split.csv", index=False)
    problem = {"data": {"local_path": str(tmp_path / "table.csv"), "feature_columns": ["x"], "target_column": "y",
                        "units": {"x": "1", "y": "1"}},
               "split": {"file": str(tmp_path / "split.csv"), "group_column": "batch"}, "fit_risk": "equal_groups",
               "search": {"engines": ["mean"], "engine_options": {"mean": {"ridge": 0}}}}
    prepared = prepare_problem(problem, run_dir=tmp_path / "prepare")
    attempt = run_discovery(prepared, "mean", 42, tmp_path / "mean")
    study = create_study({"prepared_run": prepared["run"], "sources": [
        {"discovery": attempt["summary"]},
        {"manual": {"id": "constant", "expression": "a", "parameters": {
            "a": {"value": 1., "unit": "1", "trainable": True}}}},
    ]}, run_dir=tmp_path / "study")
    context, _, _, arrays = load_study(study)
    assert context["comparison_risk"]["aggregation"] == "rows"
    np.testing.assert_allclose(arrays["c0_selection_prediction"], [5., 5.], rtol=1e-12)
    assert read_json(attempt["summary"])["fit_risk"] == "equal_groups"
    fit = fit_hypotheses(study, run_dir=tmp_path / "fit", ids=["constant@manual"])
    item = read_json(fit / "fit_0.json")
    assert item["equation"]["parameters"]["a"]["value"] == pytest.approx(5.)
    assert item["fit_binding"]["fit_risk"]["group_column"] == "batch"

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


@pytest.mark.parametrize("change", ["column", "public_unit", "requirements", "missing_schema", "missing_lineage"])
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
        incomplete.pop("fit_schema_version" if change == "missing_schema" else "observation_use")
        artifact = write_json(tmp_path / "incomplete_fit.json", incomplete)
    with pytest.raises(ValueError, match="prepared Train|Unsupported derived|lost its observation lineage"):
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
    parent_bytes = (study / "evidence.zip").read_bytes()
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
    assert (study / "evidence.zip").read_bytes() == parent_bytes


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
    schema = {"variables": variables, "target": {"column": "y", "unit": "1"}, "feature_ranges": [[0, 2]]}
    frame = pd.DataFrame({"x": [1.]})
    np.testing.assert_allclose(Prediction.bind(mean, schema).predict(frame), [3])
    np.testing.assert_allclose(Prediction.bind(high, schema).predict(frame), [11])
    assert mean["members"] == high["members"] and mean["subject"] != high["subject"]
    high["execution_view"]["settings"]["q"] = 0.1
    with pytest.raises(ValueError, match="subject"):
        Prediction.bind(high, schema)


def test_frozen_point_calibration_then_use_not_adoption_before_width(synthetic_problem, tmp_path):
    study = create_study(
        {
            "problem": synthetic_problem,
            "engineering_tolerance": {"metric": "rmse", "value": 0.1, "unit": canonical_unit(synthetic_problem["data"]["units"][synthetic_problem["data"]["target_column"]])},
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
    options = {k: policy[k] for k in ("alpha", "exchangeability", "group_column", "observation_model")}
    repeated = calibrate_prediction(study, choice, calibration, run_dir=tmp_path / "same-calibration", **options)
    assert load_prediction_interval(repeated).metadata["calibration_support"]["status"] == "supported_by_declaration"
    next_choice = choose_hypothesis(comparison, run_dir=tmp_path / "revised-choice", candidate_id="point@manual",
                                    reason="New decision after observing the earlier width", calibration_plan=policy)
    reused = calibrate_prediction(study, next_choice, calibration, run_dir=tmp_path / "reused-calibration", **options)
    meta = load_prediction_interval(reused).metadata
    assert meta["calibration_support"]["status"] == "prior_observation_use"
    assert {event["overlapping_groups"] for event in meta["calibration_support"]["conflicting_prior_use"]} == {40}
    assert "descriptive" in meta["coverage_scope"]
    delayed = assess_prediction_use(next_choice, reused, run_dir=tmp_path / "delayed")
    assert read_json(delayed / "decision.json")["status"] == "defer"


@pytest.mark.parametrize("refit", [False, True], ids=["native-handoff", "derived-handoff"])
def test_received_search_rule_cannot_calibrate_on_its_source_train(synthetic_problem, tmp_path, refit):
    from pathlib import Path

    from ml_platform_symbolic import (
        audit_hypotheses, export_outputs, export_result, fit_hypotheses, load_prediction, prepare_problem, run_discovery,
    )
    from ml_platform_symbolic.data import digest
    from ml_platform_symbolic.hypothesis_storage import bundle_subject_id

    table = pd.read_csv(synthetic_problem["data"]["local_path"], dtype={"sample_id": str, "group": str})
    split = pd.read_csv(synthetic_problem["split"]["file"], dtype={"sample_id": str})
    source = deepcopy(synthetic_problem)
    source["search"]["engines"] = ["linear"]
    source["data"]["observation_identity"] = {"namespace": "original-instrument", "target": "response"}
    refs = prepare_problem(source, run_dir=tmp_path / "source-prepare")
    native = run_discovery(refs, "linear", 42, tmp_path / "source-search")
    first_study = create_study({"prepared_run": refs["run"], "sources": [{"discovery": str(native["summary"])}]},
                               run_dir=tmp_path / "source-study")
    first_comparison = compare_equations(first_study, by_method=True, run_dir=tmp_path / "source-comparison")
    candidates = read_json(first_comparison / "comparison.json")["candidates"]
    picked = min((item for item in candidates if item["eligible"]), key=lambda item: item["rmse"])
    package = export_result(first_comparison, run_dir=tmp_path / "handoff", figures=False,
                            subjects={"fit": picked["candidate_id"]})
    point = package / read_json(package / "result_manifest.json")["subjects"]["fit"]["file"]

    if refit:
        refitting = tmp_path / "refitting"
        refitting.mkdir()
        local = deepcopy(synthetic_problem)
        local["data"].update(local_path=str(refitting / "observations.csv"),
                             observation_identity={"namespace": "refitting-instrument", "target": "response"})
        local["split"]["file"] = str(refitting / "split.csv")
        table.assign(sample_id="fit-" + table["sample_id"], group="fit-" + table["group"]).to_csv(
            local["data"]["local_path"], index=False)
        split.assign(sample_id="fit-" + split["sample_id"]).to_csv(local["split"]["file"], index=False)
        fit_study = create_study({"problem": local, "sources": [{"bundle": str(point)}]}, run_dir=refitting / "study")
        fit = fit_hypotheses(fit_study, ids=[bundle_subject_id(point)], run_dir=refitting / "fit") / "fit_0.json"
        local["data"]["observation_identity"]["namespace"] = "other-preparation"
        derived = create_study({"problem": local, "sources": [{"derived": str(fit)}]}, run_dir=refitting / "derived")
        compared = compare_equations(derived, run_dir=refitting / "comparison")
        derived_id = read_json(compared / "comparison.json")["candidates"][0]["candidate_id"]
        result = export_result(compared, run_dir=refitting / "handoff", figures=False, subjects={"fit": derived_id})
        point = result / read_json(result / "result_manifest.json")["subjects"]["fit"]["file"]
        train_by_namespace = {item["identity"]["namespace"]: item["sample_ids"]
                              for item in load_prediction(point).record["origin"]["observation_use"]
                              if item["partition"] == "train"}
        original_ids = split.loc[split["partition"] == "train", "sample_id"]
        assert train_by_namespace["original-instrument"] == sorted(original_ids)
        assert train_by_namespace["refitting-instrument"] == sorted("fit-" + original_ids)

    receiving = tmp_path / "receiving"
    receiving.mkdir()
    target = deepcopy(synthetic_problem)
    target["data"].update(local_path=str(receiving / "observations.csv"),
                          observation_identity={"namespace": "receiving-instrument", "target": "response"})
    target["split"]["file"] = str(receiving / "split.csv")
    table.assign(sample_id="new-" + table["sample_id"], group="new-" + table["group"]).to_csv(target["data"]["local_path"], index=False)
    split.assign(sample_id="new-" + split["sample_id"]).to_csv(target["split"]["file"], index=False)
    study = create_study({"problem": target, "engineering_tolerance": {"metric": "rmse", "value": 100, "unit": "1"},
                          "sources": [{"bundle": str(point)}]}, run_dir=receiving / "study")
    comparison = compare_equations(study, run_dir=receiving / "comparison")
    policy = {"alpha": .2, "exchangeability": "exchangeable_groups", "group_column": "group",
              "observation_model": "Declared exchangeable instrument groups"}
    choice = choose_hypothesis(comparison, run_dir=receiving / "choice", candidate_id=bundle_subject_id(point),
                               reason="Freeze received predictor", calibration_plan={**policy, "max_width": 100, "unit": "1",
                                   "observation_identity": source["data"]["observation_identity"]})
    aliased = receiving / "aliased-calibration.csv"
    train = set(split.loc[split["partition"] == "train", "sample_id"])
    table.loc[table["sample_id"].isin(train)].iloc[::-1].to_csv(aliased, index=False)
    assert digest(aliased) != digest(Path(source["data"]["local_path"]))
    with pytest.raises(ValueError, match="policy frozen before calibration"):
        calibrate_prediction(study, choice, aliased, run_dir=receiving / "different-identity", **policy,
                             observation_identity={"namespace": "wrong-instrument"})
    interval = calibrate_prediction(study, choice, aliased, run_dir=receiving / "interval", **policy)
    metadata = load_prediction_interval(interval).metadata
    assert not metadata["exposure"]["prior_use"]  # Distinct local histories. The model carries the source cohort.
    assert metadata["calibration_support"]["status"] == "overlapping_model_observations"
    assert metadata["calibration_support"]["model_overlaps"][0]["overlapping_rows"] == len(train)
    assessed = assess_prediction_use(choice, interval, run_dir=receiving / "assessment")
    assert read_json(assessed / "decision.json")["status"] == "defer"
    outputs = export_outputs(comparison, output_dir=receiving / "report", decision_dir=assessed,
                             prediction_interval=interval, figures=False)
    table_output = (outputs / "tables/calibration_summary.csv").read_text(encoding="utf-8")
    assert "overlapping_model_observations" in table_output

    audit_root = tmp_path / "receiving-audit"
    audit_root.mkdir()
    final_problem = deepcopy(target)
    final_problem["data"].update(local_path=str(audit_root / "data.csv"),
                                 observation_identity=source["data"]["observation_identity"])
    final_problem["split"]["file"] = str(audit_root / "split.csv")
    old_train = table.loc[table["sample_id"].isin(train)].iloc[:12]
    new_labeled = pd.read_csv(target["data"]["local_path"], dtype={"sample_id": str, "group": str}).iloc[:-12]
    pd.concat([new_labeled, old_train]).to_csv(final_problem["data"]["local_path"], index=False)
    new_split = pd.read_csv(target["split"]["file"], dtype={"sample_id": str}).iloc[:-12]
    final_split = old_train[["sample_id"]].assign(partition="final")
    pd.concat([new_split, final_split]).to_csv(final_problem["split"]["file"], index=False)
    audit_study = create_study({"problem": final_problem, "sources": [{"bundle": str(point)}],
                                "final_history": "declared_unseen"}, run_dir=audit_root / "study")
    audit_comparison = compare_equations(audit_study, run_dir=audit_root / "comparison")
    audit_choice = choose_hypothesis(audit_comparison, audit_ids=[bundle_subject_id(point)],
                                     reason="Freeze Final targets", run_dir=audit_root / "choice")
    audit = audit_hypotheses(audit_study, audit_choice, run_dir=audit_root / "audit")
    evidence = read_json(audit / "audit.json")
    assert not evidence["exposure"]["prior_use"]
    assert evidence["final_evidence_role"].startswith("post-selection audit")
    inherited = [item for item in evidence["exposure"]["prior_exposure"]["evidence"]
                 if item["source"] == "frozen subject observation lineage"]
    assert inherited[0]["overlapping_rows"] == 12 and inherited[0]["overlapping_groups"] == 4


@pytest.mark.parametrize(("history", "same_cohort", "expected_holdout"), [
    ("known_exposed", True, False), ("unknown", True, True), ("known_exposed", False, True),
    ("previous_audit", True, False), ("previous_audit", False, True),
])
def test_handoff_preserves_final_exposure_only_on_matching_observations(
    synthetic_problem, tmp_path, history, same_cohort, expected_holdout,
):
    from pathlib import Path

    from ml_platform_symbolic import audit_hypotheses, export_result
    from ml_platform_symbolic.hypothesis_storage import bundle_subject_id

    source = deepcopy(synthetic_problem)
    source["data"]["observation_identity"] = {"namespace": "source"}
    study = create_study({"problem": source, "final_history": "declared_unseen" if history == "previous_audit" else history,
                          "sources": [{"manual": {"id": "law", "expression": "2*x*x+1"}}]},
                         run_dir=tmp_path / "source-study")
    comparison = compare_equations(study, run_dir=tmp_path / "source-comparison")
    audit_options = {}
    if history == "previous_audit":
        decision = choose_hypothesis(comparison, audit_ids=["law@manual"], reason="Freeze source Final subject",
                                     run_dir=tmp_path / "source-choice")
        audit = audit_hypotheses(study, decision, run_dir=tmp_path / "source-audit")
        assert read_json(audit / "audit.json")["final_evidence_role"].startswith("holdout")
        audit_options = {"decision_dir": decision, "audit_dir": audit}
    package = export_result(comparison, run_dir=tmp_path / "handoff", figures=False, subjects={"law": "law@manual"},
                            **audit_options)
    point = package / read_json(package / "result_manifest.json")["subjects"]["law"]["file"]

    receiving = tmp_path / "receiving"
    receiving.mkdir()
    target = deepcopy(source)
    for part, field in (("data", "local_path"), ("split", "file")):
        old = Path(source[part][field])
        new = receiving / old.name
        target[part][field] = str(new)
        if same_cohort:
            new.write_bytes(old.read_bytes())
        else:
            data = pd.read_csv(old, dtype={"sample_id": str, **({"group": str} if part == "data" else {})})
            data["sample_id"] = "other-" + data["sample_id"]
            if "group" in data:
                data["group"] = "other-" + data["group"]
            data.to_csv(new, index=False)
    study = create_study({"problem": target, "final_history": "declared_unseen",
                          "sources": [{"bundle": str(point)}]}, run_dir=receiving / "study")
    comparison = compare_equations(study, run_dir=receiving / "comparison")
    choice = choose_hypothesis(comparison, audit_ids=[bundle_subject_id(point)],
                               reason="Freeze Final subjects", run_dir=receiving / "choice")
    audit = audit_hypotheses(study, choice, run_dir=receiving / "audit")
    evidence = read_json(audit / "audit.json")
    assert not evidence["exposure"]["prior_use"]
    assert evidence["final_evidence_role"].startswith("holdout") == expected_holdout
    if not expected_holdout:
        expected_state = "declared_known_exposed" if history == "known_exposed" else "read"
        [prior] = [event for event in evidence["exposure"]["prior_exposure"]["evidence"]
                   if event.get("state") == expected_state and event.get("source") == "frozen subject observation lineage"]
        assert prior["overlapping_rows"] == 12 and prior["overlapping_groups"] == 4


def test_public_estimator_reads_error_assumptions_from_problem_only(synthetic_problem, tmp_path):
    from ml_platform_symbolic import fit_hypotheses

    config = deepcopy(synthetic_problem)
    config["search"]["response_mode"] = "filter"
    config["requirements"]["required_responses"].update(points=[{"x": 1.}], bounds=[-100., 100.])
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
    before = (study / "evidence.zip").read_bytes()
    fits = fit_hypotheses(
        study,
        run_dir=tmp_path / "deming",
        ids=["line@manual"],
        estimator="linear_deming",
        options={"feature": "x", "slope": "slope", "intercept": "offset"},
    )
    artifact = read_json(read_json(fits / "fits.json")["artifacts"][0])
    assert artifact["observation_model"]["variance_ratio"] == pytest.approx(4.0)
    assert artifact["response_fit"]["stage"] == "after_fit" and artifact["response_fit"]["finite_point_feasible"]
    assert artifact["fit_role"] == "train" and (study / "evidence.zip").read_bytes() == before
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
        "purpose": "local_prediction", "engineering_tolerance": {"metric": "rmse", "value": 0.01, "unit": canonical_unit(synthetic_problem["data"]["units"][synthetic_problem["data"]["target_column"]])}, "final_history": "declared_unseen",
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
    second = audit_hypotheses(study, decision, external=plan, run_dir=tmp_path / "repeated-external")
    [prior] = load_audit(second)[0]["exposure"]["prior_use"]
    assert prior["partition"] == "external" and prior["overlapping_rows"] == 2
    assert prior["access_id"] == load_audit(external)[0]["exposure"]["reservation"]
    # The raw integrity hash differs, so only the measured content can identify this reuse.
    table.write_text("sample_id,group,x,y,unused\nnew-b,22,3,19,second\nnew-a,21,2,9,first\n", encoding="utf-8")
    write_json(plan, {**read_json(plan), "history": "declared_unseen"})
    reordered = audit_hypotheses(study, decision, external=plan, run_dir=tmp_path / "reordered-external")
    reordered_audit = load_audit(reordered)[0]
    assert reordered_audit["exposure"]["prior_use"][0]["access_id"] == prior["access_id"]
    assert reordered_audit["exposure"]["prior_use"][0]["overlapping_rows"] == 2
    assert reordered_audit["final_evidence_role"] == load_audit(second)[0]["final_evidence_role"]
    table.write_text("sample_id,group,x,y\nnew-a,21,2.0,9.0\nnew-b,22,3.0,19.0\n", encoding="utf-8")
    respelled = audit_hypotheses(study, decision, external=plan, run_dir=tmp_path / "respelled-external")
    respelled_audit = load_audit(respelled)[0]
    assert respelled_audit["exposure"]["prior_use"][0]["access_id"] == prior["access_id"]
    assert respelled_audit["results"] == load_audit(external)[0]["results"]
    with np.load(external / "predictions.npz", allow_pickle=False) as data:
        np.testing.assert_allclose(data["pair_0_difference"], [4, 12])
        np.testing.assert_allclose(data["pair_0_squared_error_difference"], [-16, -144])
        np.testing.assert_allclose(data["public_inputs"], [[2], [3]])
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
    assert prediction_support({"rmse": 7.28}, metric="rmse", tolerance=frozen_tolerance)["established"] is True
    result = prediction_support({"rmse": 12.35}, metric="rmse", tolerance=frozen_tolerance)
    assert result["established"] is False and result["criteria"]["maximum_error"] == frozen_tolerance
    assert prediction_support({"rmse": 1.0}, metric="rmse", tolerance=frozen_tolerance, coverage=0.9)["established"] is False
    assert prediction_support(None, metric="rmse", tolerance=frozen_tolerance)["established"] is None


def test_coefficient_choice_uses_questions_not_prediction_rmse(synthetic_problem, tmp_path):
    from ml_platform_symbolic import evaluate_equations, export_result, load_result
    from ml_platform_symbolic.equation_evaluation.api import load_study, read_evaluation_result
    from scipy.stats import chi2

    request = conditional_request("slope", confidence_level=.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "1"})
    quantities = {"slope": {"unit": "1", "definition": {"expression": "slope"}}}
    config = deepcopy(synthetic_problem)
    table = pd.read_csv(config["data"]["local_path"])
    table["y"] = 2. * table["x"] + np.random.default_rng(185).normal(0., .1, len(table))
    table.to_csv(config["data"]["local_path"], index=False)
    config["requirements"]["required_responses"] = {
        "points": [{"x": 1.}], "bounds": [0., None], "enforcement": "hard"}
    study = create_study({"problem": config, "purpose": "parameter_interpretation",
        "coefficient_inference": {"basis": "prespecified", "reason": "The equation and criterion were fixed in the synthetic design."},
        "engineering_tolerance": {"metric": "rmse", "value": 1e-8, "unit": "1"},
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


def test_selected_equation_can_use_separate_inference_observations(tmp_path, monkeypatch):
    from ml_platform_symbolic import evaluate_equations, export_result
    from ml_platform_symbolic.equation_evaluation.api import load_study, read_evaluation_result

    monkeypatch.setenv("SYMBOLIC_OBSERVATION_HISTORY", str(tmp_path / "history.sqlite3"))
    monkeypatch.delenv("SYMBOLIC_OBSERVATION_ROOTS", raising=False)

    def problem(label, group_label, *, group_column="lot", namespace="same-instrument-campaigns"):
        x = np.arange(1., 11.)
        noise = [.04, -.06] if label == "fresh" else [-.1, .1]
        frame = pd.DataFrame({"sample_id": [f"{label}-{i}" for i in range(10)],
                              group_column: [f"{group_label}-{i}" for i in range(10)],
                              "x": x, "y": 2 * x + np.resize(noise, 10)})
        table, split = tmp_path / f"{label}.csv", tmp_path / f"{label}-split.csv"
        frame.to_csv(table, index=False)
        frame[["sample_id"]].assign(partition=["train"] * 6 + ["selection"] * 2 + ["final"] * 2).to_csv(split, index=False)
        return {"data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                         "units": {"x": "1", "y": "1"},
                         "observation_identity": {"namespace": namespace, "group": "specimen"}},
                "split": {"file": str(split), "group_column": group_column}, "search": {"engines": []}}

    line = {"manual": {"id": "line", "expression": "slope*x", "parameters": {
        "slope": {"value": 2.1, "unit": "1", "trainable": True, "bounds": [0., 4.]}}}}
    source_problem = problem("source", "old")
    source = create_study({"problem": source_problem,
                           "sources": [line, {"manual": {"id": "constant", "expression": "3"}}]},
                          run_dir=tmp_path / "explored")
    comparison = compare_equations(source, run_dir=tmp_path / "source-comparison",
                                   pairs=[("line@manual", "constant@manual")])
    package = export_result(comparison, subjects={"candidate": "line@manual"}, run_dir=tmp_path / "package", figures=False)
    candidate = package / read_json(package / "result_manifest.json")["subjects"]["candidate"]["file"]
    quantity = {"unit": "1", "definition": {"expression": "slope"}}
    question = conditional_request("slope", confidence_level=.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "1"})
    interpretation = {"purpose": "parameter_interpretation",
        "quantity_tolerances": {"slope": {"unit": "1", "max_width": .2, "quantity": quantity, "request": question}}}
    independent = {**interpretation, "sources": [{"bundle": str(candidate)}],
        "coefficient_inference": {"basis": "independent", "reason": "Distinct specimens acquired for the frozen relation."}}
    prepared = load_study(source)[0]["prepared"]["run"]
    reused = create_study({**independent, "prepared_run": prepared}, run_dir=tmp_path / "reused")
    assert "overlaps" in load_study(reused)[0]["coefficient_inference"]["reason"]
    other_rows = problem("other-rows", "old", group_column="specimen_tag")
    same_groups = create_study({**independent, "problem": other_rows}, run_dir=tmp_path / "same-groups")
    assert "overlaps" in load_study(same_groups)[0]["coefficient_inference"]["reason"]
    unknown_identity = problem("unknown-identity", "other", namespace="changed-identities")
    renamed = create_study({**independent, "problem": unknown_identity}, run_dir=tmp_path / "renamed")
    assert "same stable observation namespace" in load_study(renamed)[0]["coefficient_inference"]["reason"]
    clone = deepcopy(source_problem)
    (tmp_path / "copy").mkdir()
    for section, name in (("data", "local_path"), ("split", "file")):
        original = Path(clone[section][name])
        copied = tmp_path / "copy" / original.name
        copied.write_bytes(original.read_bytes())
        clone[section][name] = str(copied)
    relabeled = create_study({**interpretation, "sources": [{"manual": {**line["manual"], "id": "renamed"}}], "problem": clone,
        "coefficient_inference": {"basis": "prespecified", "reason": "The same equation as a manual input."}},
        run_dir=tmp_path / "relabeled")
    assert "already examined" in load_study(relabeled)[0]["coefficient_inference"]["reason"]

    fresh = problem("fresh", "new")
    fresh["requirements"] = {"required_responses": {"points": [{"x": 1.}], "bounds": [0., None], "enforcement": "hard"}}
    study = create_study({**independent, "problem": fresh}, run_dir=tmp_path / "inference")
    context, [record], _, arrays = load_study(study)
    assert context["coefficient_inference"]["status"] == "eligible"
    repeat = {**independent, "prepared_run": context["prepared"]["run"]}
    repeated = create_study(repeat, run_dir=tmp_path / "repeat")
    assert load_study(repeated)[0]["coefficient_inference"] == context["coefficient_inference"]
    revised = {"slope": {**repeat["quantity_tolerances"]["slope"], "max_width": .3}}
    changed = create_study({**repeat, "quantity_tolerances": revised}, run_dir=tmp_path / "changed")
    assert "already examined" in load_study(changed)[0]["coefficient_inference"]["reason"]
    request = {"kind": "interval", "method": "profile", "quantities": {"slope": quantity},
               "questions": {"slope": {**question, "range": [0., 4.]}}}
    analysis = evaluate_equations(study, request, run_dir=tmp_path / "analysis")
    result = read_evaluation_result(analysis)
    assert result["observation_context"]["coefficient_inference"] == context["coefficient_inference"]
    x, y = arrays["train_X"][:, 0], arrays["train_y"]
    assert result["observation_context"]["available_rows"]["train"]["sample_ids"] == [f"fresh-{i}" for i in range(6)]
    optimum = x @ y / (x @ x)
    assert result["results"][0]["questions"][0]["optimum_value"] == pytest.approx(optimum)
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[analysis])
    decision = choose_hypothesis(comparison, run_dir=tmp_path / "choice", candidate_id=record["id"],
                                 reason="Prespecified quantity width on independent specimens")
    chosen = read_json(decision / "decision.json")
    assert chosen["status"] == "adopt" and chosen["coefficient_inference"] == context["coefficient_inference"]
    assert chosen["data_role"] == "train"
    final = finalize_hypothesis(study, decision, run_dir=tmp_path / "final")
    assert final.extra["final_accessed"] is False

    exploratory = evaluate_equations(changed, request, run_dir=tmp_path / "exploratory-analysis")
    answer = read_evaluation_result(exploratory)["results"][0]["questions"][0]
    assert answer["statistical_support"]["status"] == "established"
    comparison = compare_equations(changed, run_dir=tmp_path / "exploratory-comparison", evaluations=[exploratory])
    deferred = choose_hypothesis(comparison, run_dir=tmp_path / "exploratory-choice", candidate_id=record["id"],
                                   reason="Check the wider criterion added after the observations were used")
    assert read_json(deferred / "decision.json")["status"] == "defer"

    original = problem("mapped", "mapped")
    prespecified = {**interpretation, "sources": [{"manual": {**line["manual"], "expression": "slope*u"}}],
        "coefficient_inference": {"basis": "prespecified", "reason": "Fix the equation in its declared chart."}}
    for scale in (1, 2):
        chart = {"kind": "affine_chart", "source_units": {"x": "1"}, "target_columns": ["u"],
                 "target_units": {"u": "1"}, "forward": {"matrix": [[scale]], "offset": [0]},
                 "inverse": {"matrix": [[1 / scale]], "offset": [0]}}
        mapped = create_study({**prespecified, "problem": {**original, "input_map": chart}},
                              run_dir=tmp_path / f"chart-{scale}")
        saved = load_study(mapped)[0]["coefficient_inference"]
        assert saved["status"] == ("eligible" if scale == 1 else "unverified")
        if scale == 2:
            assert "already examined" in saved["reason"]
