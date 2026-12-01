"""Finite response evidence and coefficient regularization must retain scientific meaning."""
from copy import deepcopy

import pytest
from current_flow import prepare_discover
from ml_platform_symbolic.config import resolve_config
from ml_platform_symbolic.constraints import check_constraints
from ml_platform_symbolic.data import prepare, read_json
from ml_platform_symbolic.equation_comparison import compare_equations
from ml_platform_symbolic.equation_evaluation.api import create_study, load_study
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.hypotheses import load_prediction
from ml_platform_symbolic.selection import choose_hypothesis, finalize_hypothesis
from ml_platform_symbolic.units import canonical_unit

VARIABLES = [{"id": "x0", "column": "temperature", "unit": "1", "domain": [1, 5]}]


def test_discovered_prediction_reimport_checks_search_evidence_on_the_actual_train(synthetic_problem, tmp_path):
    import pandas as pd
    from current_flow import study_flow
    from ml_platform_symbolic import prepare_problem
    from ml_platform_symbolic.coordinates import prediction_schema
    from ml_platform_symbolic.hypotheses import Prediction, save_prediction

    config = deepcopy(synthetic_problem)
    config["search"]["engines"] = ["known_form"]
    config["requirements"]["equation_template"] = {
        "coordinate_space": "working", "ast": {"var": "x0"}, "parameters": {}, "components": {}, "slots": {},
        "knowledge": {"kind": "hypothesis", "statement": "Fixed identity"},
    }
    config["requirements"]["required_responses"].update(points=[{"x": 1}], bounds=[0, 2])
    refs, _, study = study_flow(config, tmp_path / "source")
    _, [record], [original], _ = load_study(study)
    assert original["requirements_eligible"]
    schema = prediction_schema(record)
    path = save_prediction(tmp_path / "identity.json", Prediction.bind(record, schema))
    imported = load_prediction(path)
    assert "summary" not in imported.record["origin"]
    evidence = imported.record["origin"]["search_evidence"]
    work = evidence["constraint_activity"]["required_responses"]
    assert work["measurement"] == "direct" and work["count"] > 0

    def evaluate_bundle(preparation, bundle, name):
        plan = {"prepared_run": preparation["run"], "sources": [{"bundle": str(bundle)}]}
        _, _, [row], _ = load_study(create_study(plan, run_dir=tmp_path / name))
        [check] = [item for item in row["constraint_application"]["evaluation"] if item["name"] == "search_response_activity"]
        return row, check

    same, check = evaluate_bundle(refs, path, "same-train")
    assert check["status"] == "pass" and same["requirements_eligible"]
    assert same["constraint_application"]["search_conditions_match"] is True
    assert same["constraint_application"]["search_application"]["response_enforcement"]["execution"] == work
    assert same["metrics"] == original["metrics"]

    missing = deepcopy(imported.record)
    missing["origin"].pop("search_evidence")
    without = save_prediction(tmp_path / "no-evidence.json", Prediction.bind(missing, schema))
    unverified, check = evaluate_bundle(refs, without, "unverified")
    assert check["status"] == "not_established" and not unverified["requirements_eligible"]
    assert unverified["metrics"] == same["metrics"]

    observations = pd.read_csv(config["data"]["local_path"])
    observations.loc[0, "y"] += 0.1
    changed_data = tmp_path / "changed.csv"
    observations.to_csv(changed_data, index=False)
    config["data"]["local_path"] = str(changed_data)
    other = prepare_problem(config, run_dir=tmp_path / "other-prepared")
    new_row, check = evaluate_bundle(other, path, "other-train")
    assert check["status"] == "not_established" and "Train cohort" in check["reason"]
    assert new_row["constraint_application"]["search_conditions_match"] is False
    assert not new_row["requirements_eligible"] and new_row["metrics"]["selection"]["rmse"] is not None


def checks(text, request, parameters=None):
    equation = parse_expression(text, VARIABLES, trainable=False, parameters=parameters)
    return check_constraints(
        equation,
        VARIABLES,
        {"unit": "1"},
        ["mul", "add", "sub", "pow_int", "div"],
        {"max_nodes": 50, "require_units": False, **request},
    )


def question(order=1):
    return {
        "feature": "temperature",
        "order": order,
        "sign": 1,
        "step": 0.1,
        "tolerance": 1e-10,
        "points": [{"temperature": 2.0}, {"temperature": 3.0}],
        "knowledge": "declared synthetic test property",
    }


def test_direction_and_curvature_are_distinct_finite_step_questions():
    first = checks("-x0**2", {"response_checks": [question()]})[-1]
    second = checks("x0**2", {"response_checks": [question(2)]})[-1]
    assert first["status"] == "fail" and first["max_violation"] > 5.9
    assert first["worst_point"] == {"temperature": 3.0}
    assert second["status"] == "pass" and second["n_valid"] == 2
    assert second["order"] == 2 and "no global guarantee" in second["method"]


def test_undefined_response_row_cannot_be_dropped():
    request = question()
    request["points"] = [{"temperature": 2.0}, {"temperature": 3.0}]
    result = checks("1/(x0-2)", {"response_checks": [request]})[-1]
    assert result["status"] == "fail" and result["n_valid"] == 1
    assert result["max_violation"] is None and result["worst_response"] is None


def test_parameter_cap_counts_independent_used_coordinates_not_literals_or_aliases():
    params = {
        "a": {"value": 2.0, "unit": "1", "trainable": True, "bounds": [None, None]},
        "b": {"value": 2.0, "unit": "1", "trainable": False, "tied_to": "a", "bounds": [None, None]},
        "fixed": {"value": 4.0, "unit": "1", "trainable": False, "bounds": [4.0, 4.0]},
        "unused": {"value": 9.0, "unit": "1", "trainable": True, "bounds": [None, None]},
    }
    result = checks("a*x0+b+fixed+x0**2", {"max_free_parameters": 1}, params)
    cap = next(c for c in result if c["name"] == "max_free_parameters")
    assert cap["status"] == "pass" and cap["count"] == 1


@pytest.mark.parametrize("mutation", ["outside", "unknown_column", "zero_step"])
def test_invalid_response_requests_fail_before_discovery(synthetic_problem, mutation, tmp_path):
    cfg = deepcopy(synthetic_problem)
    cfg["data"]["domain"] = {"x": [0.1, 10]}
    request = {**question(), "feature": "x", "points": [{"x": 1.0}]}
    if mutation == "outside":
        request["points"] = [{"x": 0.1}]
    elif mutation == "unknown_column":
        request["feature"] = "not_a_column"
    else:
        request["step"] = 0
    cfg["requirements"]["required_responses"]["checks"] = [request]
    with pytest.raises(ValueError):
        prepare(resolve_config(cfg), tmp_path / "rejected")


def test_independent_postcheck_studies_preserve_one_source_and_never_open_final(synthetic_problem, tmp_path):
    cfg = resolve_config(synthetic_problem)
    refs = prepare(cfg, tmp_path / "source")
    source_bytes = (tmp_path / "source/run.json").read_bytes()
    plan = {
        "prepared_run": refs["run"],
        "sources": [{"manual": {"id": "decreasing", "expression": "0-x"}}],
    }
    base = create_study(plan, run_dir=tmp_path / "base")
    ctx, _, base_rows, _ = load_study(base)
    assert base_rows[0]["eligible"]
    request = {**question(), "feature": "x", "points": [{"x": 1.0}]}
    constrained = create_study(
        {**plan, "additional_constraints": {"response_checks": [request]}}, run_dir=tmp_path / "shape"
    )
    added, _, rows, _ = load_study(constrained)
    assert not rows[0]["eligible"]
    origin = rows[0]["response_evaluation"]
    assert origin[0]["status"] == "not_evaluated"
    assert origin[1]["point_origin"] == "additional_study"
    assert origin[1]["violation_rate"] == 1.0
    assert origin[1]["n_points"] == 1 and origin[1]["n_invalid"] == 0
    assert origin[1]["max_violation"] > .99
    assert "Selection" in origin[1]["data_role"]
    import csv

    from ml_platform_symbolic.reporting import export_outputs
    comparison = compare_equations(constrained, run_dir=tmp_path / "comparison")
    export_outputs(comparison, output_dir=tmp_path / "output", figures=False)
    with (tmp_path / "output/tables/response_checks.csv").open() as handle:
        saved = list(csv.DictReader(handle))
    assert saved[1]["violation_rate"] == "1.0"
    assert saved[1]["point_origin"] == "additional_study"
    assert saved[1]["response_unit"] == origin[1]["response_unit"]
    assert saved[1]["feature"] == "x"
    assert "direction" in saved[1] and "path_unit" in saved[1]
    assert added["prepared_sha256"] == ctx["prepared_sha256"]
    assert "postcheck only" in added["constraint_application"]["kind"]
    assert (tmp_path / "source/run.json").read_bytes() == source_bytes
    source_problem = read_json(refs["run"])
    assert source_problem["requirements"]["required_responses"]["checks"] == []
    assert "constraints" not in source_problem["config"]


def test_added_study_constraints_cannot_weaken_source(synthetic_problem, tmp_path):
    cfg = resolve_config(synthetic_problem)
    refs = prepare(cfg, tmp_path / "source")
    with pytest.raises(ValueError, match="cannot increase"):
        create_study(
            {
                "prepared_run": refs["run"],
                "sources": [{"manual": {"id": "x", "expression": "x"}}],
                "additional_constraints": {"max_nodes": 60},
            },
            run_dir=tmp_path / "bad",
        )


def test_value_bounds_are_kept_with_their_separate_points(synthetic_problem, tmp_path):
    synthetic_problem['requirements']['required_responses'].update(points=[{'x': 0.0}], bounds=[0.0, 1.0])
    study = create_study({
        "problem": synthetic_problem,
        "sources": [{"manual": {"id": "linear", "expression": "2*x"}}],
        "additional_constraints": {"probes": [{"x": 1.}], "response_bounds": [2., 3.]},
    }, run_dir=tmp_path / "study")
    context, _, rows, _ = load_study(study)
    prepared, additional = rows[0]["response_evaluation"]
    assert rows[0]["eligible"]
    assert (prepared["status"], prepared["response_bounds"], prepared["points"]) == ("pass", [0., 1.], [{"x": 0.}])
    assert (additional["status"], additional["response_bounds"], additional["points"]) == ("pass", [2., 3.], [{"x": 1.}])
    assert context["requirements"]["required_responses"]["bounds"] == [0., 1.]


def test_soft_prepared_constraint_and_hard_study_request_at_same_point(synthetic_problem, tmp_path):
    problem = synthetic_problem
    problem["requirements"]["required_responses"].update(
        points=[{"x": 1.}], bounds=[0., .9], enforcement="soft",
    )
    sources = [{"manual": {"id": "line", "expression": "x"}},
               {"manual": {"id": "hole", "expression": "1/(x-1)"}}]
    plan = {"problem": problem, "sources": sources}
    study = create_study(plan, run_dir=tmp_path / "soft")
    _, _, (line, hole), _ = load_study(study)
    assert line["eligible"] and not hole["eligible"]
    row = line["response_evaluation"][0]
    assert (row["status"], row["required"], row["response_enforcement"]) == ("fail", False, "soft")
    assert row["max_violation"] == pytest.approx(.1)
    assert "probe_response_validity:fail" in hole["requirement_failures"]

    study = create_study({**plan, "additional_constraints": {"probes": [{"x": 1.}], "response_bounds": [0., .9]}},
                         run_dir=tmp_path / "postcheck")
    _, _, (line, _), _ = load_study(study)
    prepared, additional = line["response_evaluation"]
    assert not line["eligible"] and line["requirement_failures"] == ["probe_response:fail"]
    assert prepared["point_origin"] == "prepared_problem" and not prepared["required"]
    assert additional["point_origin"] == "additional_study" and additional["required"]
    assert additional["response_enforcement"] == "filter" and additional["overlap_with_prepared_points"] == 1


def test_export_retains_effective_postcheck_requirements(synthetic_problem, tmp_path):
    request = {**question(), "feature": "x", "points": [{"x": 1.0}]}
    study = create_study(
        {
            "problem": synthetic_problem,
            "sources": [{"manual": {"id": "x", "expression": "x"}}],
            "engineering_tolerance": {"metric": "rmse", "value": 1e6, "unit": canonical_unit(synthetic_problem["data"]["units"][synthetic_problem["data"]["target_column"]])},
            "additional_constraints": {"max_free_parameters": 0, "response_checks": [request]},
        },
        run_dir=tmp_path / "study",
    )
    comparison = compare_equations(study, run_dir=tmp_path / "comparison")
    choice = choose_hypothesis(
        comparison, run_dir=tmp_path / "choice", candidate_id="x@manual", reason="synthetic export regression"
    )
    result = finalize_hypothesis(study, choice, run_dir=tmp_path / "finalize")
    model = load_prediction(result.artifacts["model_bundle"])
    requirements = model.metadata["provenance"]["requirements"]
    assert requirements["required_responses"]["checks"] == []
    assert requirements["max_free_parameters"] == 0
    application = model.metadata["provenance"]["evaluation_constraint_application"]
    assert "postcheck" in application["kind"]
    assert application["additional"]["response_checks"] == [request]
    [resolved] = application["additional_response_constraints"]["response_checks"]
    assert resolved["working_stencil"] == [[[.9]], [[1.]], [[1.1]]]


def test_explicit_native_context_allows_method_settings_not_information_changes(synthetic_problem, tmp_path):
    refs, discoveries = prepare_discover(synthetic_problem, tmp_path / "native")
    source = {
        "discovery": str(discoveries[0]["summary"]),
        "prepared_run": str(refs["run"]),
    }
    other = deepcopy(synthetic_problem)
    other["search"]["engines"] = ["linear"]
    study = create_study({"problem": other, "sources": [source]}, run_dir=tmp_path / "study")
    context, records, _, _ = load_study(study)
    assert records and not context["final_exposure"]["same_data_exposed"]
    assert all(record["origin"]["search_conditions_match"] for record in records)
    other["search"]["response_mode"] = "filter"
    control = create_study({"problem": other, "sources": [source]}, run_dir=tmp_path / "control")
    _, control_records, _, _ = load_study(control)
    assert all(not record["origin"]["search_conditions_match"] for record in control_records)
    assert all(record["origin"]["search_response_mode"] == "search" for record in control_records)
    assert control_records[0]["origin"]["search_requirements_ref"] == records[0]["origin"]["search_requirements_ref"]
    # Same numeric CSV is insufficient when the physical meaning changes.
    other["data"]["units"]["x"] = "s"
    with pytest.raises(ValueError, match="information differs"):
        create_study({"problem": other, "sources": [source]}, run_dir=tmp_path / "different_units")

def test_named_direction_is_preserved_in_normal_csv(synthetic_problem, tmp_path):
    import csv
    import json

    from ml_platform_symbolic.reporting import export_outputs
    request = {'name':'arbitrary-condition','direction':{'x':-1.0},'path_unit':'1',
               'order':1,'sign':1,'step':.1,'tolerance':0,'points':[{'x':1.0}]}
    study = create_study({'problem':synthetic_problem,
        'sources':[{'manual':{'id':'direction','expression':'x'}}],
        'additional_constraints':{'response_checks':[request]}},run_dir=tmp_path/'study')
    comparison=compare_equations(study,run_dir=tmp_path/'comparison')
    export_outputs(comparison,output_dir=tmp_path/'output',figures=False)
    with (tmp_path/'output/tables/response_checks.csv').open() as handle:
        row=next(r for r in csv.DictReader(handle) if r['name']=='arbitrary-condition')
    assert json.loads(row['direction'])=={'x':-1.0}
    assert json.loads(row['working_direction'])=={'x':-1.0}
    assert row['path_unit']=='1' and row['feature']=='' and row['status']=='fail'
