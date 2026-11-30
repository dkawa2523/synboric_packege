"""Additional scientific requests keep the observed Study and prior criteria fixed."""
from copy import deepcopy

import numpy as np
import pytest
from ml_platform_symbolic.report_storage import read_report_document
from ml_platform_symbolic import create_study, evaluate_equations
from ml_platform_symbolic.data import digest, read_json
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.question_results import conditional_request, precision_questions, precision_requirements
from problem_fixtures import interval_request
from scipy.stats import chi2


def inputs(config):
    config = deepcopy(config)
    config["requirements"]["required_responses"] = {
        "points": [{"x": 1.0}], "bounds": [0.0, None], "enforcement": "hard"}
    config["observation_model"] = {"target_meaning": "observed_response", "errors": {
        "kind": "independent_additive_known_sigma", "inputs": {}, "target": {"value": .7, "unit": "1"}}}
    quantities = {"sum": {"unit": "1", "definition": {"expression": "a+b"}}}
    inference = {name: conditional_request("sum", confidence_level=.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": sigma, "unit": "1"},
        scope={"extent": "full_parameter_domain"}) for name, sigma in (("measured", .1), ("sensitivity", .2))}
    plan = {"problem": config, "quantity_tolerances": {"measured": {
        "quantity": quantities["sum"], "request": inference["measured"], "max_width": 1., "unit": "1"}},
        "sources": [{"manual": {"id": "quadratic", "expression": "a*x*x+b", "parameters": {
            "a": {"value": 2., "unit": "1", "bounds": [-10, 10], "trainable": True},
            "b": {"value": 1., "unit": "1", "bounds": [-10, 10], "trainable": True}}}}]}
    return plan, quantities, inference


def test_distinct_request_noise_keeps_one_study_and_independent_analytic_intervals(synthetic_problem, tmp_path):
    plan, quantities, inference = inputs(synthetic_problem)
    study = create_study(plan, run_dir=tmp_path / "study")
    before = {name: digest(study / name) for name in ("study.json", "resolved.json", "evidence.zip")}
    context, _, _, arrays = load_study(study)
    request = interval_request(quantities, inference, [{"id": name, "range": [-10, 10]} for name in inference])
    original = deepcopy(request)
    analysis = evaluate_equations(study, request, run_dir=tmp_path / "analysis")
    result = read_json(analysis / "result.json")
    assert result["outcome"] == "ok", result
    assert len(result["results"]) == 2
    design = np.column_stack((arrays["train_X"][:, 0] ** 2, np.ones(len(arrays["train_y"]))))
    center = np.linalg.lstsq(design, arrays["train_y"], rcond=None)[0].sum()
    covariance = np.linalg.inv(design.T @ design)
    for index, (name, sigma) in enumerate((("measured", .1), ("sensitivity", .2))):
        job = read_json(analysis / f"job_{index}.json")
        assert job["likelihood"]["sigma"] == sigma != .7
        [question] = result["results"][index]["questions"]
        assert question["question_id"] == name and question["status"] == "established"
        assert question["request"] == {**inference[name], "definition": quantities["sum"]["definition"]}
        assert question["statistical_support"]["degrees_of_freedom"] == 2
        radius = np.sqrt(chi2.ppf(.95, 2) * sigma ** 2 * np.ones(2) @ covariance @ np.ones(2))
        np.testing.assert_allclose(question["endpoints"], [center-radius, center+radius], atol=1e-4)
    assert precision_questions({**result, "results": [result["results"][1]]}, "quadratic@manual", precision_requirements(context)) == []
    assert request == original
    assert all(digest(study / name) == value for name, value in before.items())
    assert all(name not in context for name in ("quantities", "questions", "measurement_requests"))
    assert context["source_bindings"] == {}
    assert result["study_sha256"] == digest(study / "study.json")


def test_later_point_quantity_needs_no_noise_and_does_not_replace_prior_criteria(synthetic_problem, tmp_path):
    plan, _, _ = inputs(synthetic_problem)
    study = create_study(plan, run_dir=tmp_path / "study")
    before = digest(study / "study.json")
    result = evaluate_equations(study, {"kind": "quantity", "quantities": {
        "product": {"unit": "1", "definition": {"expression": "a*b"}}}}, run_dir=tmp_path / "point")
    row = read_json(result / "result.json")["results"][0]["quantities"][0]
    assert row["value"] == 2. and row["valid"] and row["quantity_id"] == "product"
    context = load_study(study)[0]
    assert digest(study / "study.json") == before
    assert set(precision_requirements(context)) == {"measured"}
    assert context["quantity_tolerances"]["measured"]["quantity"]["definition"] == {"expression": "a+b"}


@pytest.mark.parametrize("field", ["quantities", "questions", "measurement_requests"])
def test_study_rejects_analysis_declarations(synthetic_problem, tmp_path, field):
    plan, _, _ = inputs(synthetic_problem)
    plan[field] = {}
    with pytest.raises(ValueError, match="Unknown study"):
        create_study(plan, run_dir=tmp_path / "invalid-study")


@pytest.mark.parametrize("analysis_request", [{"kind": "interval"}, {"kind": "unregistered"},
    {"kind": "interval", "method": "profile", "sigma": .1},
    {"kind": "quantity", "quantity_ids": ["sum"]}])
def test_request_requires_a_supported_kind_and_explicit_definition(synthetic_problem, tmp_path, analysis_request):
    plan, _, _ = inputs(synthetic_problem)
    study = create_study(plan, run_dir=tmp_path / "study")
    with pytest.raises(ValueError):
        evaluate_equations(study, analysis_request, run_dir=tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()


def test_prior_precision_criterion_requires_complete_quantity_and_inference(synthetic_problem, tmp_path):
    plan, _, _ = inputs(synthetic_problem)
    del plan["quantity_tolerances"]["measured"]["quantity"]
    with pytest.raises(ValueError, match="precision criterion"):
        create_study(plan, run_dir=tmp_path / "incomplete")


def test_one_unusable_question_preserves_independent_request(synthetic_problem, tmp_path):
    plan, quantities, inference = inputs(synthetic_problem)
    quantities["sum"]["definition"] = {"expression": "a"}
    study = create_study(plan, run_dir=tmp_path / "study")
    analysis = evaluate_equations(study, interval_request(quantities, inference, [
        {"id": "measured", "range": [-20, 20], "step": 2.},
        {"id": "sensitivity", "range": [-10, 10], "step": 2.}]), run_dir=tmp_path / "analysis")
    result = read_json(analysis / "result.json")
    assert result["results"][0]["outcome"] == "unavailable"
    assert result["results"][0]["question_ids"] == ["measured"]
    assert result["results"][1]["outcome"] == "ok", result
    assert not (analysis / "job_0.json").exists() and (analysis / "job_1.json").is_file()


@pytest.mark.parametrize("coefficient", ["fixed", "shared"])
def test_fixed_and_shared_quantity_keeps_the_mathematical_family(synthetic_problem, tmp_path, coefficient):
    plan, _, _ = inputs(synthetic_problem)
    b = plan["sources"][0]["manual"]["parameters"]["b"]
    b["trainable"] = False
    if coefficient == "shared":
        b.update(tied_to="a", value=2.)
    study = create_study(plan, run_dir=tmp_path / "study")
    arrays = load_study(study)[3]
    quantities = {"wanted": {"unit": "1", "definition": {"expression": "b"}}}
    inference = {"wanted": conditional_request("wanted", confidence_level=.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "1"},
        scope={"extent": "full_parameter_domain"})}
    analysis = evaluate_equations(study, interval_request(quantities, inference, [{"id": "wanted", "range": [-10, 10]}]),
                                  run_dir=tmp_path / "analysis")
    result = read_json(analysis / "result.json")
    assert result["outcome"] == "ok", result
    [question] = result["results"][0]["questions"]
    assert question["status"] == "established", question
    if coefficient == "fixed":
        assert question["endpoints"][0] <= 1. <= question["endpoints"][1]
        assert question["endpoints"][1] - question["endpoints"][0] <= 4*np.spacing(1.)
    else:
        design = arrays["train_X"][:, 0] ** 2 + 1
        center = float(design @ arrays["train_y"] / (design @ design))
        radius = .1*np.sqrt(chi2.ppf(.95, 1)/(design @ design))
        np.testing.assert_allclose(question["endpoints"], [center-radius, center+radius], atol=1e-4)


@pytest.mark.parametrize("curve", [False, True])
def test_one_coefficient_in_two_requested_units_retains_question_identity(synthetic_problem, tmp_path, curve):
    from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result

    plan, _, _ = inputs(synthetic_problem)
    plan["sources"][0]["manual"]["parameters"]["b"]["trainable"] = False
    study = create_study(plan, run_dir=tmp_path / "study")
    quantities = {name: {"unit": unit, "definition": {"expression": "a"}}
                  for name, unit in (("coefficient", "1"), ("percent", "pct"))}
    inference = {name: conditional_request(name, confidence_level=.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "1"},
        scope={"extent": "full_parameter_domain"}) for name in quantities}
    scans = [{"id": "coefficient", "range": [-10, 10]}, {"id": "percent", "range": [-1000, 1000]}]
    if curve:
        scans[0]["step"], scans[1]["step"] = 1., 100.
    analysis = evaluate_equations(study, interval_request(quantities, inference, scans), run_dir=tmp_path / "analysis")
    result = read_evaluation_result(analysis)
    questions = {q["quantity"]: q for item in result["results"] for q in item["questions"]}
    assert set(questions) == {"coefficient", "percent"}, result
    assert all(q["status"] == "established" for q in questions.values())
    assert all(bool(item["native"]["profiles"]) == curve for item in result["results"])
    for scan in scans:
        assert questions[scan["id"]]["curve_sampling"] == {
            "kind": "scan" if curve else "endpoints", "range": scan["range"], "step": scan.get("step")}
    np.testing.assert_allclose(questions["percent"]["endpoints"], np.asarray(questions["coefficient"]["endpoints"])*100,
                               rtol=1e-9, atol=1e-8)
    if not curve:
        from ml_platform_symbolic.data import write_json

        job = read_json(analysis / "job.json")
        saved = read_json(analysis / "result.json")
        job["observation_context"]["data_sha256"] = "a" * 64
        saved["observation_context"] = deepcopy(job["observation_context"])
        write_json(analysis / "job.json", job)
        saved["job_sha256"] = digest(analysis / "job.json")
        write_json(analysis / "result.json", saved)
        manifest = read_json(analysis / "manifest.json")
        for name in ("job.json", "result.json"):
            manifest["files"][name] = digest(analysis / name)
        write_json(analysis / "manifest.json", manifest)
        with pytest.raises(ValueError, match="Fitted analysis observations"):
            read_evaluation_result(analysis)


@pytest.mark.parametrize("quantity", ["composite", "fixed", "shared"])
def test_coefficient_curve_rejects_inapplicable_quantities(synthetic_problem, tmp_path, quantity):
    plan, _, _ = inputs(synthetic_problem)
    b = plan["sources"][0]["manual"]["parameters"]["b"]
    if quantity != "composite":
        b["trainable"] = False
    if quantity == "shared":
        b.update(tied_to="a", value=2.)
    study = create_study(plan, run_dir=tmp_path / "study")
    quantities = {"wanted": {"unit": "1", "definition": {"expression": "a+b" if quantity == "composite" else "b"}}}
    inference = {"wanted": conditional_request("wanted", confidence_level=.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "1"})}
    result = evaluate_equations(study, interval_request(quantities, inference, [{"id": "wanted", "range": [-10, 10], "step": 1.}]),
                                run_dir=tmp_path / "analysis")
    data = read_json(result / "result.json")
    assert data["outcome"] == "unavailable"
    assert "independent free coefficient" in data["results"][0]["reason"]


def test_prior_subject_specific_quantity_uses_saved_local_binding(synthetic_problem, tmp_path):
    plan, quantities, inference = inputs(synthetic_problem)
    quantity = {"unit": "1", "definitions": {"quadratic@manual": {"expression": "a+b"}}}
    plan["quantity_tolerances"]["measured"]["quantity"] = quantity
    study = create_study(plan, run_dir=tmp_path / "study")
    request = interval_request({"sum": quantity}, {"measured": inference["measured"]},
                               [{"id": "measured", "range": [-10, 10]}])
    analysis = evaluate_equations(study, request, run_dir=tmp_path / "interval")
    result = read_json(analysis / "result.json")
    assert result["outcome"] == "ok", result
    context = load_study(study)[0]
    expected = context["quantity_tolerances"]["measured"]["subject_bindings"]["quadratic@manual"]
    [question] = result["results"][0]["questions"]
    assert question["quantity_binding"] == expected["quantity_binding"]
    assert precision_questions(result, "quadratic@manual", precision_requirements(context)) == [
        {"candidate_id": "quadratic@manual", **question, "inference_policy_version": result["results"][0]["question_schema_version"]}]


def test_prior_quantity_binding_preserves_imported_prediction_source_inventory(synthetic_problem, tmp_path):
    from ml_platform_symbolic.hypotheses import Prediction, save_prediction

    plan, _, _ = inputs(synthetic_problem)
    criterion = deepcopy(plan.pop("quantity_tolerances"))
    original = create_study(plan, run_dir=tmp_path / "original")
    context, records, _, _ = load_study(original)
    artifact = save_prediction(tmp_path / "prediction.json", Prediction(records[0], {}))
    imported = create_study({"prepared_run": context["prepared"]["run"],
        "sources": [{"bundle": str(artifact)}], "quantity_tolerances": criterion}, run_dir=tmp_path / "imported")
    replay, subjects, _, _ = load_study(imported)
    assert replay["source_bindings"] == {str(artifact.resolve()): digest(artifact)}
    saved = replay["quantity_tolerances"]["measured"]["subject_bindings"]
    assert list(saved) == [subjects[0]["id"]] and saved[subjects[0]["id"]]["status"] == "compiled"
    result = evaluate_equations(imported, {"kind": "quantity", "quantities": {
        "sum": {"unit": "1", "definition": {"expression": "a+b"}}}}, run_dir=tmp_path / "values")
    [row] = read_json(result / "result.json")["results"]
    assert row["quantities"][0]["valid"] and row["quantities"][0]["value"] == 3.


@pytest.mark.parametrize("kind", ["interpretation", "effects", "structure", "missing_fixture", "uninitialized_fixture"])
def test_every_saved_evaluation_can_be_read_without_its_study(synthetic_problem, tmp_path, monkeypatch, kind):
    import os
    from pathlib import Path

    from ml_platform_symbolic import compare_equations, export_outputs
    from ml_platform_symbolic.data import write_json
    from ml_platform_symbolic.equation_evaluation import api
    from ml_platform_symbolic.hypothesis_storage import unpack_hypotheses

    if kind in {"missing_fixture", "uninitialized_fixture"}:
        from ml_platform_symbolic import domains

        monkeypatch.setattr(domains, "_INSTALLED_EXTENSIONS", domains._INSTALLED_EXTENSIONS)
        if kind == "missing_fixture":
            module = "unavailable_evaluator_extension_fixture"
            (tmp_path / f"{module}.py").write_text(
                "__version__ = '1'\n"
                "def initialize():\n"
                "    from ml_platform_symbolic.equation_evaluation.api import register_evaluator\n"
                "    register_evaluator('missing_fixture', axis='fixture', "
                "module='absent_evaluation_fixture', options=[])\n",
                encoding="utf-8",
            )
            monkeypatch.syspath_prepend(str(tmp_path))
            monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
            domains.initialize_runtime_extensions([{"module": module, "version": "1"}])
        else:
            api.register_evaluator(kind, axis="fixture", module="absent_evaluation_fixture", options=[])
    source = Path(synthetic_problem["data"]["local_path"])
    source_metadata = {"source": "deterministic synthetic fixture", "independence": "not established",
                       "table_sha256": digest(source)}
    synthetic_problem["data"]["source_metadata"] = str(write_json(source.with_name("metadata.json"), source_metadata))
    data_kind = "Constructed deterministic fixture; not equipment measurements"
    study = create_study({"problem": deepcopy(synthetic_problem), "data_kind": data_kind,
        "final_history": "known_exposed", "sources": [
        {"manual": {"id": "identity", "expression": "x"}},
        {"manual": {"id": "other", "expression": "2*x"}}]}, run_dir=tmp_path / "study")
    context, records, _, arrays = load_study(study)
    wanted = records[0]
    analysis = evaluate_equations(study, {"kind": kind, "ids": [wanted["id"]]}, run_dir=tmp_path / "analysis")
    raw = read_json(analysis / "result.json")
    pool = unpack_hypotheses(raw["hypotheses"])
    assert len(pool) == 1 and pool[raw["request_subjects"][wanted["id"]]] == wanted
    assert read_json(analysis / "manifest.json")["kind"] == "equation_evaluation"
    before = api.read_evaluation_result(analysis)
    observations = before["observation_context"]
    assert observations["data_kind"] == data_kind and observations["source_metadata"] == source_metadata
    assert observations["data_roles"] == context["data_roles"]
    assert observations["available_rows"]["train"]["sample_ids"] == arrays["train_ids"].tolist()
    assert observations["available_rows"]["selection"]["sample_ids"] == arrays["selection_ids"].tolist()
    assert observations["partitions"] == context["partitions"]
    assert observations["final_exposure"]["declared_history"] == "known_exposed"
    assert "file" not in observations["split_definition"]
    assert "final" not in observations["available_rows"]
    if kind == "missing_fixture":
        assert before["outcome"] == "unavailable" and "absent_evaluation_fixture" in before["reason"]
        comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[analysis], pair_ids=[])
        assert read_json(comparison / "comparison.json")["analyses"][0]["result"]["outcome"] == "unavailable"
    if kind == "uninitialized_fixture":
        assert before["outcome"] == "failed" and "not registered in this worker" in before["reason"]
    study.rename(tmp_path / "hidden-study")

    def forbidden(*args, **kwargs):
        pytest.fail("A standalone saved answer must not reopen observations or execute a prediction")

    monkeypatch.setattr("ml_platform_symbolic.equation_evaluation.api.load_study", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.data.load_prepared", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.hypotheses.evaluate_prediction", forbidden)
    assert api.read_evaluation_result(analysis / "result.json") == before
    output = export_outputs(analysis, output_dir=tmp_path / "output", figures=False, include_html=False)
    view = read_report_document(output)
    assert {subject["id"] for subject in view["subjects"]} == {wanted["id"]}
    assert view["requests"][0]["request"] == before["request"]
    assert view["observation_context"] == observations and view["data_kind"] == data_kind
    assert (output / "tables/observation_context_summary.csv").is_file()


def test_evaluation_pool_keeps_original_and_fitted_states_distinct(synthetic_problem, tmp_path):
    from ml_platform_symbolic.equation_evaluation.api import _pack_evaluation, _unpack_evaluation
    from ml_platform_symbolic.execution_views import bind_view
    from ml_platform_symbolic.hypothesis_storage import unpack_hypotheses

    study = create_study({"problem": deepcopy(synthetic_problem), "sources": [
        {"manual": {"id": "line", "expression": "a*x", "parameters": {
            "a": {"value": 1., "unit": "1", "trainable": True}}}}]}, run_dir=tmp_path / "study")
    original = load_study(study)[1][0]
    fitted = deepcopy(original)
    fitted["equation"]["parameters"]["a"]["value"] = 2.
    fitted = bind_view(fitted, original["execution_view"])
    packed = _pack_evaluation({"subjects": {original["id"]: fitted}, "results": [
        {"id": original["id"], "prediction_record": fitted}]}, [original])
    assert len(unpack_hypotheses(packed["hypotheses"])) == 2
    restored, _ = _unpack_evaluation(packed)
    assert restored["request_subjects"][original["id"]]["equation"]["parameters"]["a"]["value"] == 1.
    assert restored["subjects"][original["id"]]["equation"]["parameters"]["a"]["value"] == 2.
    assert restored["results"][0]["prediction_record"] == fitted


@pytest.mark.parametrize(("changed", "reason"), [
    ("request", "job/request"),
    ("observation_rows", "rows disagree"),
    ("runtime_extensions", "registered runtime owner"),
])
def test_rehashed_evaluation_cannot_detach_the_answer_from_its_frozen_job(synthetic_problem, tmp_path, changed, reason):
    from ml_platform_symbolic.data import write_json
    from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result

    study = create_study({"problem": deepcopy(synthetic_problem), "sources": [
        {"manual": {"id": "identity", "expression": "x"}}]}, run_dir=tmp_path / "study")
    analysis = evaluate_equations(study, {"kind": "interpretation"}, run_dir=tmp_path / "analysis")
    job = read_json(analysis / "job.json")
    saved = read_json(analysis / "result.json")
    if changed == "request":
        job["request"] = {**job["request"], "kind": "structure"}
    elif changed == "observation_rows":
        job["observation_context"]["available_rows"]["train"]["sample_ids"].append("foreign-row")
        saved["observation_context"] = deepcopy(job["observation_context"])
    else:
        del job["runtime_extensions"]
    write_json(analysis / "job.json", job)
    saved["job_sha256"] = digest(analysis / "job.json")
    write_json(analysis / "result.json", saved)
    manifest = read_json(analysis / "manifest.json")
    manifest["files"]["job.json"] = digest(analysis / "job.json")
    manifest["files"]["result.json"] = digest(analysis / "result.json")
    write_json(analysis / "manifest.json", manifest)
    with pytest.raises(ValueError, match=reason):
        read_evaluation_result(analysis)


@pytest.mark.parametrize("inference", [False, True])
def test_saved_derivative_quantity_cannot_be_relabelled_as_a_point_value(synthetic_problem, tmp_path, inference):
    from ml_platform_symbolic.equation_evaluation.api import _validate_inference_conditions
    from ml_platform_symbolic.question_results import (
        QUANTITY_SCHEMA_VERSION,
        _validate_quantity_result,
        inference_request,
    )
    from ml_platform_symbolic.units import EVIDENCE_COORDINATE_POLICY

    study = create_study({"problem": deepcopy(synthetic_problem), "sources": [
        {"manual": {"id": "line", "expression": "a*x", "parameters": {
            "a": {"value": 2., "unit": "1", "trainable": True}}}}]}, run_dir=tmp_path / "study")
    context, records, _, _ = load_study(study)
    record = records[0]
    quantity = {"unit": "1", "definition": {"derivative_at": {
        "column": "x", "point": {"x": 1.}, "side": "both"}, "input_units": {"x": "1"}}}
    declarations = {"quantities": {"slope": quantity}, "questions": {"slope95": conditional_request(
        "slope", confidence_level=.95, observation_model={"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "1"})}}
    job = {"declarations": declarations,
           "quantity_context": {"variables": context["variables"], "target": context["target"]}}
    # The forged labels agree with each other. A derivative is still a
    # difference quantity even when its declaration did not repeat that role.
    if inference:
        answer = {"question_id": "slope95", "quantity": "slope", "confidence_level": .95,
                  "request": inference_request(declarations, "slope95"), "unit": "1",
                  "definition": quantity["definition"], "coordinate_role": "value"}
        result = {"result_kind": "evidence.profile/v1", "coordinate_policy": EVIDENCE_COORDINATE_POLICY,
                  "request_subjects": {record["id"]: record}, "results": [{"id": record["id"], "questions": [answer]}]}
        with pytest.raises(ValueError, match="Derivative.*coordinate role"):
            _validate_inference_conditions(result, job)
    else:
        result = {"result_kind": "quantity.values/v1", "quantity_schema_version": QUANTITY_SCHEMA_VERSION,
                  "subjects": {record["id"]: record}, "definitions": declarations["quantities"],
                  "results": [{"id": record["id"], "quantities": [{"quantity_id": "slope",
                      "definition": quantity["definition"], "unit": "1", "coordinate_role": "value", "value": 2., "valid": True}]}]}
        with pytest.raises(ValueError, match="Derivative.*coordinate role"):
            _validate_quantity_result(result, job)


@pytest.mark.parametrize("reference", ["old-file.json", {"source": "other.json"}, {"subject": "missing"}])
def test_study_math_comparisons_require_frozen_subjects(synthetic_problem, tmp_path, reference):
    study = create_study({"problem": deepcopy(synthetic_problem), "sources": [
        {"manual": {"id": "line", "expression": "x"}}]}, run_dir=tmp_path / "study")
    with pytest.raises(ValueError, match="Study math.compare"):
        evaluate_equations(study, {"kind": "interpretation", "math": {"compare": [reference]}}, run_dir=tmp_path / "analysis")
    assert not (tmp_path / "analysis").exists()
