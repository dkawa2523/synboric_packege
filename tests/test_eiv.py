"""Independent measurement-error references and immutable public fit evidence."""
import csv
import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import create_study, evaluate_equations, fit_hypotheses
from ml_platform_symbolic.data import digest, read_json, value_digest, write_json
from ml_platform_symbolic.eiv import covariance_factor, pooled_covariance
from ml_platform_symbolic.equation_evaluation.api import (
    _observation_context,
    load_study,
    read_evaluation_result,
    resolve_evaluation_request,
)
from ml_platform_symbolic.estimation import deming_line
from ml_platform_symbolic.implicit import ImplicitRelation
from ml_platform_symbolic.question_results import conditional_request
from problem_fixtures import interval_request


def eiv_study(directory, *, covariance=None, response=None, questions=False, measurement_requests=None, target_only=False,
              outside_measurements=False, replicates=False, question_confidence=.9, expression="a*x+b", quantity_expressions=None,
              parameter_overrides=None, rival_expression="a*x*x+b", rival_id="quadratic", target_unit="1", quantity_units=None,
              extra_sources=None, infer_quantities=True):
    directory.mkdir(parents=True)
    frame = pd.DataFrame(dict(sample_id=[f"r{i}" for i in range(8)],
                              x=[.1, .9, 2.2, 2.8, 4, 5, 6, 7],
                              y=[1.05, 2.95, 5.05, 6.95, 9, 11, 13, 15]))
    n_train = 4
    if replicates:
        x = np.repeat([.5, 1.5, 2.5], 4) + np.tile([-.1, .1, -.05, .05], 3)
        y = np.repeat([2., 4., 6.], 4) + np.tile([-.1, .03, .08, -.01], 3)
        frame = pd.DataFrame(dict(sample_id=[f"r{i}" for i in range(16)], x=np.r_[x, [3, 4, 5, 6]],
                                  y=np.r_[y, [7, 9, 11, 13]], site=[str(i // 4) for i in range(16)], instrument=["g"] * 16))
        n_train = 12
        covariance = dict(kind="replicates", structure="full", replicate_site_column="site", error_group_column="instrument")
    if outside_measurements:
        frame.loc[0, ["x", "y"]] = [-.1, -.05]
    frame.to_csv(directory / "table.csv", index=False)
    pd.DataFrame(dict(sample_id=frame.sample_id, partition=["train"] * n_train + ["selection"] * 2 + ["final"] * 2)).to_csv(directory / "split.csv", index=False)
    errors = dict(kind="gaussian_eiv", columns=["y"] if target_only else ["x", "y"], units={"y": target_unit} if target_only else {"x": "1", "y": target_unit},
                  covariance=covariance or dict(kind="known", values=[[.04, 0], [0, .01]]))
    problem = dict(data=dict(local_path=str(directory / "table.csv"), feature_columns=["x"], target_column="y", units={"x": "1", "y": target_unit}),
                   split=dict(file=str(directory / "split.csv")), search=dict(engines=[]),
                   observation_model=dict(target_meaning="latent_relation_response", errors=errors,
                                          assumptions="Independent Gaussian measurement rows, fixed source design"))
    if response:
        requested = dict(points=[{"x": 2.8}], bounds=[9, None])
        problem["search"]["response_mode"] = "filter" if response == "filter" else "search"
        if response != "filter":
            requested["enforcement"] = response
        problem["requirements"] = {"required_responses": requested}
    if outside_measurements:
        problem["data"]["domain"] = {"x": [0, None], "y": [0, None]}
    parameters = {name: dict(value=value, trainable=True, unit=target_unit, bounds=[-20, 20]) for name, value in (("a", 1.8), ("b", 1.2))}
    for name, change in (parameter_overrides or {}).items():
        parameters[name].update(change)
    plan = dict(problem=problem, parameter_target="latent_relation", sources=[
        {"manual": dict(id="line", expression=expression, parameters=parameters)}])
    definitions = ({"slope": {"expression": "a"}} if questions else {})
    definitions.update({name: {"expression": value} for name, value in (quantity_expressions or {}).items()})
    quantities = {name: dict(unit=(quantity_units or {}).get(name, "1" if name == "slope" else target_unit),
                             definition=definition) for name, definition in definitions.items()}
    inference = {name: conditional_request(name, confidence_level=question_confidence,
        observation_model={"family": "gaussian_eiv", "errors": errors}, scope={"extent": "local_numerical"})
        for name in definitions} if infer_quantities else {}
    write_json(directory / "evaluation_inputs.json", dict(quantities=quantities, inference=inference,
                                                        measurements=measurement_requests or {}))
    if measurement_requests:
        plan["sources"].append({"manual": dict(id=rival_id, expression=rival_expression, parameters=deepcopy(parameters))})
    plan["sources"].extend(extra_sources or [])
    study = create_study(plan, run_dir=directory / "study")
    return study


def eiv_request(study, kind, *, questions=(), method="profile", **settings):
    """Current request inputs live beside, not inside, the immutable Study fixture."""
    inputs = read_json(study.parent / "evaluation_inputs.json")
    if kind == "interval":
        return interval_request(inputs["quantities"], inputs["inference"], questions, method=method, **settings)
    if kind == "measurement":
        return dict(kind=kind, quantities=inputs["quantities"], requests=inputs["measurements"], **settings)
    return dict(kind=kind, quantities=inputs["quantities"], **settings)


def test_contrast_covariance_excludes_site_means_and_records_support():
    observed = [[-1, 0], [0, -1], [1, 1], [9, 20], [10, 19], [11, 21]]
    original = deepcopy(observed)
    covariance, evidence = pooled_covariance(observed, ["a"] * 3 + ["b"] * 3, ["instrument"] * 6, structure="full")
    np.testing.assert_allclose(covariance["instrument"], [[1, .5], [.5, 1]], atol=0)
    assert evidence[0]["degrees_of_freedom"] == 4
    assert observed == original
    with pytest.raises(ValueError, match="degrees of freedom"):
        pooled_covariance(observed, list("abcdef"), ["instrument"] * 6, structure="full")
    with pytest.raises(ValueError, match="positive definite"):
        pooled_covariance([[0, 0], [1, 1], [2, 2]], ["a"] * 3, ["g"] * 3, structure="full")
    diagonal, _ = pooled_covariance([[0, 0], [1, 1], [2, 2]], ["a"] * 3, ["g"] * 3, structure="diagonal")
    np.testing.assert_array_equal(diagonal["g"], np.eye(2))


def test_covariance_cholesky_preserves_signed_correlations_and_rejects_singular():
    matrix = np.array([[4., -1.], [-1., 9.]])
    factor = covariance_factor(matrix)
    np.testing.assert_allclose(factor @ factor.T, matrix, rtol=1e-14, atol=1e-14)
    with pytest.raises(ValueError, match="positive definite"):
        covariance_factor([[1, 1], [1, 1]])
    with pytest.raises(ValueError, match="symmetric"):
        covariance_factor([[1, .2], [.3, 1]])


def test_public_eiv_matches_independent_affine_deming_and_preserves_parent(tmp_path):
    from ml_platform_symbolic import export_outputs
    from ml_platform_symbolic.eiv import read_eiv_fit
    from ml_platform_symbolic.estimation import read_fit
    from ml_platform_symbolic.reporting import load_report_view

    study = eiv_study(tmp_path / "data")
    before = (study / "hypotheses.json").read_bytes()
    context, records, _, arrays = load_study(study)
    expected, _ = deming_line(records[0]["equation"], arrays["train_X"], arrays["train_y"], context["variables"], context["target"],
                             dict(feature="x", slope="a", intercept="b", sigma_x=.2, sigma_y=.1, sigma_x_unit="1", sigma_y_unit="1"))
    result = fit_hypotheses(study, run_dir=tmp_path / "eiv", ids=["line@manual"], estimator="eiv",
                            options=dict(max_wall_seconds=40, max_evaluations=20000, tolerance=1e-5))
    artifact = read_json(read_json(result / "fits.json")["artifacts"][0])
    for name in ("a", "b"):
        assert artifact["equation"]["parameters"][name]["value"] == pytest.approx(expected["parameters"][name]["value"], rel=2e-4, abs=2e-4)
    assert artifact["eiv"]["solver"]["solver"] == "scipy/trust-constr"
    assert artifact["eiv"]["sample_ids"] == ["r0", "r1", "r2", "r3"]
    assert artifact["eiv"]["response_feasible"] is True
    assert artifact["eiv"]["covariance_kind"] == "known"
    assert (study / "hypotheses.json").read_bytes() == before
    imported = create_study(dict(prepared_run=context["prepared"]["run"], parameter_target="latent_relation",
                                sources=[{"derived": read_json(result / "fits.json")["artifacts"][0]}]), run_dir=tmp_path / "imported")
    _, replay, _, _ = load_study(imported)
    assert replay[0]["equation"] == artifact["equation"]
    assert artifact["fit_schema_version"] == 2
    observations = artifact["observation_context"]
    assert observations["available_rows"]["train"]["sample_ids"] == ["r0", "r1", "r2", "r3"]
    assert observations["data_roles"]["evidence_fit"] == "train"
    assert observations["observation_model"] == context["observation_model"]
    artifact_path = result / "fit_0.json"
    study.parent.rename(tmp_path / "hidden-data")
    assert read_eiv_fit(artifact_path) == artifact
    assert read_fit(artifact_path, binding=artifact["fit_binding"], data_sha256=artifact["data_sha256"],
                    split_sha256=artifact["split_sha256"]) == artifact
    output = export_outputs(artifact_path, output_dir=tmp_path / "offline-fit-output", figures=False, include_html=False)
    view = load_report_view(output)
    assert view["observation_context"] == observations
    assert any(table["id"] == "observation_context_summary" for section in view["sections"] for table in section["tables"])
    tables = {table["id"]: table for section in view["sections"] for table in section["tables"]}
    measurements = {(row["sample_id"], row["measurement_column"]): row
                    for row in tables["analysis_001_eiv_measurements"]["rows"]}
    evidence = artifact["eiv"]
    for index, sample in enumerate(evidence["sample_ids"]):
        x, y = measurements[sample, "x"], measurements[sample, "y"]
        assert x["observed"] == evidence["observed_X"][index][0]
        assert y["observed"] == evidence["observed_y"][index]
        assert x["fitted_mean"] == evidence["latent_X"][index][0]
        assert y["fitted_mean"] == evidence["prediction"][index]
        assert [x["raw_residual"], y["raw_residual"]] == evidence["residual"][index]
        assert x["unit"] == y["unit"] == "1"
        assert x["mean_role"] != y["mean_role"]
        covariance = {(row["row_column"], row["column_column"]): row["value"]
                      for row in tables["analysis_001_eiv_covariance"]["rows"] if row["sample_id"] == sample}
        np.testing.assert_allclose([[covariance[left, right] for right in ("x", "y")] for left in ("x", "y")],
                                   [[.04, 0.], [0., .01]], rtol=1e-14, atol=0)
    for name in ("data_sha256", "split_sha256", "prepared_sha256"):
        changed = deepcopy(artifact)
        changed["observation_context"][name] = "0" * 64
        write_json(artifact_path, changed)
        with pytest.raises(ValueError, match="observation context"):
            read_eiv_fit(artifact_path)
        with pytest.raises(ValueError, match="observation context"):
            read_fit(artifact_path, binding=artifact["fit_binding"], data_sha256=artifact["data_sha256"],
                     split_sha256=artifact["split_sha256"])
    write_json(artifact_path, artifact)


def test_known_eiv_profile_has_the_independent_latent_affine_likelihood(tmp_path):
    study = eiv_study(tmp_path / "profile-data", questions=True)
    result = evaluate_equations(study, eiv_request(study, 'interval', **dict(ids=["line@manual"], questions=[dict(id="slope", range=[1, 3])],
                                             max_wall_seconds=120, max_evaluations=20000, tolerance=1e-5)), run_dir=tmp_path / "profile")
    data = read_json(result / "result.json")
    assert data["outcome"] == "ok", data
    item = data["results"][0]
    profile = item["native"]["profiles"][0]
    x, y = np.array([.1, .9, 2.2, 2.8]), np.array([1.05, 2.95, 5.05, 6.95])
    for parameters, objective in zip(profile["parameters"], profile["objective"], strict=True):
        a, b = dict(zip(profile["parameter_names"], parameters, strict=True))["a"], dict(zip(profile["parameter_names"], parameters, strict=True))["b"]
        oracle = .5 * np.sum((y - a * x - b) ** 2 / (.01 + a * a * .04)) + len(x) * np.log(2 * np.pi * .2 * .1)
        assert objective == pytest.approx(oracle, abs=1e-5)
    assert profile["endpoint_validation"]["all_verified"] is True
    question = item["questions"][0]
    assert question["status"] == "established"
    assert 1 <= profile["accepted_endpoints"]["left"] <= profile["optimum_value"] <= profile["accepted_endpoints"]["right"] <= 3
    assert question["endpoint_kinds"] == {"left": "likelihood_threshold", "right": "likelihood_threshold"}
    assert question["accepted_endpoints"] == profile["accepted_endpoints"]
    assert question["endpoint_validation"] == profile["endpoint_validation"]
    assert question["crossing_status"] == "verified threshold crossings; conditional interval"
    assert question["endpoint_validation"]["scope"] == profile["numerical_scope"]
    assert "No global" in question["endpoint_validation"]["validation_scope"]
    assert read_json(item["native_artifact"]) == item["native"]
    reread = read_evaluation_result(result)["results"][0]
    assert reread["questions"] == item["questions"]
    assert reread["native"] == item["native"]
    assert np.ptp([state[0][0] for state in profile["latent_states"]]) > .01

    original_raw = read_json(item["native_artifact"])
    original_job = read_json(result / "job.json")
    changes = ("endpoint_kinds", "crossing_status", "objective", "wrong_side", "outside_range", "native_reference", "native_attachment")
    for change in changes:
        changed = deepcopy(data)
        native = changed["results"][0]["native"]
        if change == "endpoint_kinds":
            del native["profiles"][0]["endpoint_validation"]["endpoint_kinds"]
            expected = "endpoint acceptance meaning"
        elif change == "crossing_status":
            native["profiles"][0]["crossing_status"] = None
            expected = "crossing status"
        elif change == "objective":
            current = native["profiles"][0]
            index = current["x"].index(current["accepted_endpoints"]["left"])
            current["objective"][index] += current["threshold_increment"]
            expected = "saved feasible point or objective"
        elif change == "wrong_side":
            current, answer = native["profiles"][0], changed["results"][0]["questions"][0]
            left = current["accepted_endpoints"]["left"]
            current["accepted_endpoints"]["right"] = current["native_endpoints"]["right"] = left
            current["endpoint_validation"]["delta_nll"]["right"] = current["endpoint_validation"]["delta_nll"]["left"]
            answer.update(accepted_endpoints=deepcopy(current["accepted_endpoints"]), endpoints=[left, left],
                          numerical_endpoints=[left, left], endpoint_validation=deepcopy(current["endpoint_validation"]))
            expected = "wrong side of its named optimum"
        elif change == "outside_range":
            current, answer = native["profiles"][0], changed["results"][0]["questions"][0]
            # Keep the authentic solved point and likelihood, while making all
            # saved copies of the requested scan stop before that endpoint.
            narrowed = [1., (current["optimum_value"] + current["accepted_endpoints"]["right"]) / 2]
            current["curve_sampling"]["range"] = current["range"] = list(narrowed)
            current["compiled_definition"]["curve_sampling"]["range"] = list(narrowed)
            current["compiled_definition"]["range"] = list(narrowed)
            answer["curve_sampling"]["range"] = list(narrowed)
            changed["request"]["questions"]["slope"]["range"] = list(narrowed)
            changed["options"]["questions"][0]["range"] = list(narrowed)
            job = deepcopy(original_job)
            job.update(request=changed["request"], options=changed["options"], request_sha256=value_digest(changed["request"]))
            write_json(result / "job.json", job)
            changed.update(request_sha256=job["request_sha256"], job_sha256=digest(result / "job.json"))
            expected = "outside its requested scan range"
        elif change == "native_reference":
            del changed["results"][0]["native_artifact"]
            expected = "explicit native artifact reference"
        else:
            raw = deepcopy(original_raw)
            raw["profiles"][0]["crossing_status"] = "unverified"
            write_json(item["native_artifact"], raw)
            changed["results"][0]["native_sha256"] = digest(item["native_artifact"])
            expected = "saved native artifact"
        if change in {"wrong_side", "outside_range"}:
            write_json(item["native_artifact"], native)
            changed["results"][0]["native_sha256"] = digest(item["native_artifact"])
        write_json(result / "result.json", changed)
        manifest = read_json(result / "manifest.json")
        manifest["files"] = {name: digest(result / name) for name in manifest["files"]}
        write_json(result / "manifest.json", manifest)
        with pytest.raises(ValueError, match=expected):
            read_evaluation_result(result)
        write_json(item["native_artifact"], original_raw)
        write_json(result / "job.json", original_job)
    write_json(result / "result.json", data)
    manifest["files"] = {name: digest(result / name) for name in manifest["files"]}
    write_json(result / "manifest.json", manifest)
    assert read_evaluation_result(result)["results"][0]["questions"] == item["questions"]


@pytest.mark.parametrize("scan, accepted_side", [([2., 2.2], None), ([1., 2.2], "left")])
def test_eiv_scan_limit_below_threshold_retains_partial_crossings_without_an_interval(tmp_path, scan, accepted_side):
    study = eiv_study(tmp_path / "partial-data", questions=True)
    result = evaluate_equations(study, eiv_request(study, "interval", questions=[dict(id="slope", range=scan)],
                                                 max_wall_seconds=120, max_evaluations=20000, tolerance=1e-5),
                                run_dir=tmp_path / "partial-profile")
    item = read_evaluation_result(result)["results"][0]
    assert item["outcome"] == "ok", item
    profile, question = item["native"]["profiles"][0], item["questions"][0]
    assert question["status"] == "undetermined" and question["endpoints"] is None
    assert question["numerical_endpoints"] is None
    assert question["accepted_endpoints"] == profile["accepted_endpoints"]
    assert question["endpoint_validation"]["all_verified"] is False
    assert "not verified in all directions" in question["crossing_status"]
    assert profile["optimum_value"] in profile["x"]
    for side in ("left", "right"):
        if side == accepted_side:
            assert profile["accepted_endpoints"][side] is not None
            assert question["endpoint_kinds"][side] == "likelihood_threshold"
            assert question["endpoint_validation"]["reasons"][side] is None
        else:
            assert profile["accepted_endpoints"][side] is None
            assert question["endpoint_kinds"][side] == "unavailable"
            assert "Scan limit is reached below" in question["endpoint_validation"]["reasons"][side]
    assert all(state is None or len(state) == 4 for state in profile["latent_states"])
    assert not list(tmp_path.rglob("final_access.json"))


def test_failed_eiv_scan_is_not_promoted_to_a_physical_endpoint(tmp_path, monkeypatch):
    from ml_platform_symbolic.equation_evaluation.backends import eiv_profiles

    study = eiv_study(tmp_path / "failed-scan-data", questions=True)
    context, records, rows, arrays = load_study(study)
    context["study_sha256"] = digest(study / "study.json")
    _, options, declarations, _ = resolve_evaluation_request(context, records,
        eiv_request(study, "interval", questions=[dict(id="slope", range=[1., 3.])],
                    max_wall_seconds=120, max_evaluations=20000, tolerance=1e-5))
    context.update(declarations)
    context["observation_context"] = _observation_context(context, arrays)
    original_solve, baseline = eiv_profiles.solve_eiv, {}

    def fail_right(*args, **kwargs):
        if kwargs.get("quantity") is not None and kwargs["quantity_value"] > baseline["center"]:
            raise ValueError("Controlled numerical failure; physical feasibility not determined")
        solution = original_solve(*args, **kwargs)
        if kwargs.get("quantity") is None:
            baseline["center"] = solution["equation"]["parameters"]["a"]["value"]
        return solution

    monkeypatch.setattr(eiv_profiles, "solve_eiv", fail_right)
    directory = tmp_path / "failed-scan"
    directory.mkdir()
    result = eiv_profiles.run(context, records, rows, arrays, directory, options)
    item = result["results"][0]
    assert item["outcome"] == "ok", item
    profile, question = item["native"]["profiles"][0], item["questions"][0]
    assert question["status"] == "undetermined" and question["endpoints"] is None
    assert profile["accepted_endpoints"]["left"] is not None
    assert profile["accepted_endpoints"]["right"] is None
    assert question["endpoint_kinds"] == {"left": "likelihood_threshold", "right": "unavailable"}
    assert "No verified likelihood-threshold bracket" in question["endpoint_validation"]["reasons"]["right"]
    failed = [i for i, valid in enumerate(profile["valid"]) if not valid]
    assert failed
    for index in failed:
        assert "Controlled numerical failure" in profile["invalid_reason"][index]
        assert all(profile[key][index] is None for key in
                   ("actual_x", "objective", "delta_nll", "parameters", "latent_states"))
    assert read_json(item["native_artifact"]) == item["native"]
    assert not list(tmp_path.rglob("final_access.json"))


def test_gaussian_measurements_can_leave_latent_domains_without_truncation(tmp_path):
    study = eiv_study(tmp_path / "outside", outside_measurements=True)
    result = fit_hypotheses(study, run_dir=tmp_path / "outside-fit", ids=["line@manual"], estimator="eiv",
                            options=dict(max_wall_seconds=60, max_evaluations=20000, tolerance=1e-5))
    item = read_json(read_json(result / "fits.json")["artifacts"][0])
    evidence = item["eiv"]
    assert evidence["observed_X"][0][0] == -.1 and evidence["observed_y"][0] == -.05
    assert all(row[0] >= 0 for row in evidence["latent_X"])
    assert all(value >= 0 for value in evidence["prediction"])
    assert len(evidence["residual"]) == 4


def test_finite_measurement_refits_rival_and_saves_a_readonly_explicit_plan(tmp_path):
    from ml_platform_symbolic.measurement_design import (
        read_measurement_plan,
        read_measurement_result,
        save_measurement_plan,
    )

    protocol = dict(columns=["y"], units={"y": "1"}, covariance=dict(kind="known", values=[[.01]]))
    requests = {"discriminate": dict(kind="rival_refit", ids=["line@manual", "quadratic@manual"],
                                     points=[dict(id="far", at={"x": 5}, cost=dict(value=1, unit="measurement"))],
                                     input_units={"x": "1"}, protocol=protocol)}
    study = eiv_study(tmp_path / "design-data", covariance=dict(kind="known", values=[[.01]]),
                      target_only=True, measurement_requests=requests)
    result = evaluate_equations(study, eiv_request(study, 'measurement', **dict(max_evaluations=15000, max_wall_seconds=90, tolerance=1e-5)), run_dir=tmp_path / "design")
    data = read_measurement_result(result)
    generator = next(row for row in data["results"] if row["id"] == "line@manual")
    assert generator["outcome"] == "ok", data
    x, y = np.array([.1, .9, 2.2, 2.8]), np.array([1.05, 2.95, 5.05, 6.95])
    A = np.column_stack([x*x, np.ones(4)])
    before = np.linalg.lstsq(A, y, rcond=None)[0]
    augmented = np.vstack([A, [25, 1]])
    observed = np.r_[y, generator["prediction"]]
    after = np.linalg.lstsq(augmented, observed, rcond=None)[0]
    expected = .5 / .01 * (np.sum((augmented @ after - observed)**2) - np.sum((A @ before - y)**2))
    assert generator["rivals"][0]["minimum_objective_increment"] == pytest.approx(expected, rel=2e-4, abs=2e-4)
    plan = save_measurement_plan(result, ["discriminate:far"], reason="Explicit finite candidate, no experiment performed", run_dir=tmp_path / "plan")
    stored = read_measurement_plan(plan)
    assert stored["schema_version"] == 2 and stored["request"] == data["request"]
    assert stored["observation_context"] == data["observation_context"]
    assert stored["request_subjects"] == data["request_subjects"] and stored["subjects"] == data["subjects"]
    assert stored["ids"] == ["discriminate:far"] and len(stored["selected"]) == 2
    assert stored["selected"][0]["protocol"] == protocol
    from ml_platform_symbolic import export_outputs
    from ml_platform_symbolic.data import write_json
    from ml_platform_symbolic.reporting import load_report_view

    directory_view, file_view = load_report_view(plan), load_report_view(plan / "measurement_plan.json")
    assert directory_view["sections"] == file_view["sections"]
    assert directory_view["attachments"] == file_view["attachments"]
    assert directory_view["subjects"] == file_view["subjects"]
    rival_table = next(table for section in directory_view["sections"] for table in section["tables"] if table["id"].endswith("_rivals"))
    for row in rival_table["rows"]:
        owner = next(item for item in stored["selected"] if item["id"] == row["subject_id"])
        rival = next(item for item in owner["rivals"] if item["rival"] == row["rival"])
        assert row["total_increment"] == rival["minimum_objective_increment"]
        assert row["objective_scope"] == rival["scope"]
    for row in rival_table["rows"]:
        assert row["point"] == {"x": 5} and row["protocol"] == protocol
        assert row["baseline_subject"] and row["rival_baseline_subject"]
        assert "fixed covariance, no Gaussian normalizers, no power/expected-utility claim" in row["objective_scope"]
    output = export_outputs(plan, output_dir=tmp_path / "plan-output", figures=False, include_html=False)
    with (output / "tables" / (rival_table["id"] + ".csv")).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["subject_id"], row["rival"], json.loads(row["protocol"])) for row in rows] == [
        (row["subject_id"], row["rival"], protocol) for row in rival_table["rows"]]
    assert (tmp_path / "plan-output" / "equations.txt").is_file()

    original_plan = (plan / "measurement_plan.json").read_bytes()
    original_manifest = (plan / "manifest.json").read_bytes()
    modified = read_json(plan / "measurement_plan.json")
    modified["selected"][0]["rivals"][0]["minimum_objective_increment"] += 1
    write_json(plan / "measurement_plan.json", modified)
    with pytest.raises(ValueError, match="checksum"):
        read_measurement_plan(plan)
    (plan / "measurement_plan.json").write_bytes(original_plan)
    modified = read_json(result / "result.json")
    modified["results"][0]["rivals"][0]["minimum_objective_increment"] += 1
    write_json(result / "result.json", modified)
    with pytest.raises(ValueError, match="checksum"):
        read_measurement_result(result)
    result.rename(tmp_path / "hidden-design")
    study.parent.rename(tmp_path / "hidden-design-data")
    assert read_measurement_plan(plan) == stored
    offline = export_outputs(plan, output_dir=tmp_path / "offline-plan-output", figures=False, include_html=False)
    assert load_report_view(offline)["observation_context"] == stored["observation_context"]
    for changed in ("observation", "protocol", "omitted_model"):
        modified = read_json(plan / "measurement_plan.json")
        if changed == "observation":
            modified["observation_context"]["prepared_sha256"] = "0" * 64
        elif changed == "protocol":
            modified["selected"][0]["protocol"]["covariance"]["values"][0][0] *= 2
        else:
            modified["selected"].pop()
        write_json(plan / "measurement_plan.json", modified)
        manifest = read_json(plan / "manifest.json")
        manifest["files"]["measurement_plan.json"] = digest(plan / "measurement_plan.json")
        write_json(plan / "manifest.json", manifest)
        with pytest.raises(ValueError, match="observation context|condition/protocol|every declared model"):
            read_measurement_plan(plan)
        (plan / "measurement_plan.json").write_bytes(original_plan)
        (plan / "manifest.json").write_bytes(original_manifest)


def test_raw_replicate_bootstrap_reestimates_covariance_and_retains_all_scheduled_draws(tmp_path):
    from ml_platform_symbolic.eiv import read_eiv_fit
    from ml_platform_symbolic.equation_evaluation.backends.replicate_uncertainty import read_replicate_result

    study = eiv_study(tmp_path / "replicate-data", replicates=True, questions=True, question_confidence=.8, quantity_units={"slope": "pct"})
    result = evaluate_equations(study, eiv_request(study, 'interval', method='bootstrap', **dict(ids=["line@manual"], questions=[dict(id="slope", range=[0, 400])], draws=10,
                                             seed=19, max_wall_seconds=120, max_evaluations=20000, tolerance=1e-5)), run_dir=tmp_path / "bootstrap")
    data = read_replicate_result(result)
    item = data["results"][0]
    assert item["outcome"] == "ok", item
    assert len(item["draws"]) == 10 and all(draw["status"] == "ok" for draw in item["draws"])
    original = np.asarray(item["eiv"]["covariance"])[0]
    for draw in item["draws"]:
        observed = np.column_stack([draw["observed_X"], draw["observed_y"]])
        centered = observed.reshape(3, 4, 2) - observed.reshape(3, 4, 2).mean(axis=1, keepdims=True)
        expected = np.einsum("sri,srj->ij", centered, centered) / 9
        np.testing.assert_allclose(draw["fit"]["covariance"][0], expected, rtol=1e-12, atol=1e-15)
        assert not np.array_equal(draw["fit"]["covariance"][0], original)
        assert len(draw["fit"]["latent_sites"]) == 3
    q = item["questions"][0]
    expected = np.quantile([draw["quantities"]["slope"] for draw in item["draws"]], [.1, .9], method="inverted_cdf")
    np.testing.assert_array_equal(q["endpoints"], expected)
    assert q["status"] == "established" and q["percentile_method"] == "inverted_cdf"
    assert q["monte_carlo_resolution"] == .1 and q["successful_draws"] == 10
    fit_path = result / "fit_0.json"
    fit = read_eiv_fit(fit_path)
    assert q["fit_sha256"] == item["fit_sha256"] == digest(fit_path)
    assert q["inference_validation"] == item["inference_validation"] and q["optimum_value_reason"] is None
    assert q["unit"] == "pct" and q["compiled_definition"]["coordinate_conversion"]["scale"] == 100
    # Independent generalized TLS on equally replicated site means, in the saved covariance metric.
    measured = np.column_stack([item["eiv"]["observed_X"], item["eiv"]["observed_y"]])
    sites = np.asarray(item["eiv"]["replicate_sites"])
    means = np.array([measured[sites == site].mean(axis=0) for site in dict.fromkeys(sites)])
    factor = np.linalg.cholesky(original)
    whitened = np.linalg.solve(factor, (means - means.mean(axis=0)).T).T
    _, vectors = np.linalg.eigh(whitened.T @ whitened)
    direction = factor @ vectors[:, -1]
    assert q["optimum_value"] == pytest.approx(100 * direction[1] / direction[0], rel=2e-5)
    assert q["optimum_value"] == pytest.approx(100 * fit["equation"]["parameters"]["a"]["value"], rel=1e-13)
    requested_a = data["request_subjects"][item["id"]]["equation"]["parameters"]["a"]["value"]
    assert abs(q["optimum_value"] - 100 * requested_a) > 1
    from ml_platform_symbolic.reporting import export_output_data, load_report_view
    view = load_report_view(result)
    tables = [table for section in view["sections"] for table in section["tables"]]
    interval = next(table for table in tables if table["id"].endswith("_intervals"))
    [interval_row] = interval["rows"]
    assert interval_row["optimum_value"] == q["optimum_value"] and interval_row["status"] == "established"
    assert interval_row["unit"] == "pct" and [interval_row["lower"], interval_row["upper"]] == q["endpoints"]
    assert interval_row["fit_subject_id"] == item["prediction_record"]["id"]
    assert interval_row["request"] == q["request"] and interval_row["scope"] == q["scope"]
    assert interval_row["assumptions"] == q["assumptions"] and interval_row["meaning"] == q["meaning"]
    assert interval_row["planned_draws"] == interval_row["successful_draws"] == 10
    draws = next(table for table in tables if table["id"].endswith("_draws"))
    assert [(row["draw"], row["value"], row["valid"]) for row in draws["rows"]] == [
        (draw["index"], draw["quantities"]["slope"], True) for draw in item["draws"]]
    assert {row["question_id"] for row in draws["rows"]} == {q["question_id"]}
    output = export_output_data(view, output_dir=tmp_path / "bootstrap-output", figures=False, include_html=False)
    with (output / "tables" / (draws["id"] + ".csv")).open(encoding="utf-8", newline="") as stream:
        saved_draws = list(csv.DictReader(stream))
    assert [float(row["value"]) for row in saved_draws] == [draw["quantities"]["slope"] for draw in item["draws"]]
    assert "plug-in潜在設計を固定" in (output / "README.txt").read_text(encoding="utf-8")
    assert read_replicate_result(result) == data
    study.parent.rename(tmp_path / "hidden-replicate-data")
    assert read_eiv_fit(fit_path) == fit
    for label in ("replicate_sites", "error_groups"):
        changed = deepcopy(fit)
        changed["eiv"][label][0] = "different-frozen-label"
        write_json(fit_path, changed)
        with pytest.raises(ValueError, match="labels differ.*frozen Train"):
            read_eiv_fit(fit_path)
    write_json(fit_path, fit)


def test_bootstrap_never_forms_interval_from_successful_subset(tmp_path, monkeypatch):
    from ml_platform_symbolic.equation_evaluation.backends import replicate_uncertainty

    study = eiv_study(tmp_path / "failed-draw-data", replicates=True, questions=True, question_confidence=.8)
    context, records, rows, arrays = load_study(study)
    context["study_sha256"] = digest(study / "study.json")
    context["observation_context"] = _observation_context(context, arrays)
    context.update(resolve_evaluation_request(context, records, eiv_request(study, "interval",
        questions=[dict(id="slope", range=[0, 4])], method="bootstrap", draws=10, seed=19))[2])
    solver = replicate_uncertainty.solve_eiv
    quantity = replicate_uncertainty.quantity_function
    count = 0
    value_calls = 0

    def one_failed_refit(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 3:
            raise ValueError("Deliberate failed refit: a failed scheduled draw must block the formal CI")
        return solver(*args, **kwargs)

    monkeypatch.setattr(replicate_uncertainty, "solve_eiv", one_failed_refit)
    def unavailable_baseline_quantity(definition, context):
        value = quantity(definition, context)
        def evaluate(record):
            nonlocal value_calls
            value_calls += 1
            if value_calls == 1:
                raise ValueError("Deliberate numerical baseline quantity failure; not a mathematical undefinedness proof")
            return value(record)
        return evaluate
    monkeypatch.setattr(replicate_uncertainty, "quantity_function", unavailable_baseline_quantity)
    directory = tmp_path / "failed-draw"
    directory.mkdir()
    result = replicate_uncertainty.run(context, records, rows, arrays, directory,
        dict(ids=["line@manual"], questions=[dict(id="slope", range=[0, 4])], draws=10, seed=19,
             max_wall_seconds=120, max_evaluations=20000, tolerance=1e-5))
    item = result["results"][0]
    assert item["outcome"] == "unavailable" and len(item["draws"]) == 10
    assert [draw["status"] for draw in item["draws"]].count("failed") == 1
    assert item["questions"][0]["endpoints"] is None and item["questions"][0]["numerical_endpoints"] is None
    assert item["questions"][0]["status"] == "undetermined"
    assert item["questions"][0]["optimum_value"] is None
    assert item["questions"][0]["optimum_value_reason"] == "Deliberate numerical baseline quantity failure; not a mathematical undefinedness proof"
    assert value_calls == 10, "One baseline evaluation and nine successful draw refits; no fallback point or skipped draws"


@pytest.mark.parametrize("target_only", [False, True])
def test_parameter_information_matches_independent_affine_nuisance_projection(tmp_path, target_only):
    from ml_platform_symbolic.measurement_design import read_measurement_result

    matrix = [[.01]] if target_only else [[.04, .005], [.005, .01]]
    columns = ["y"] if target_only else ["x", "y"]
    protocol = dict(columns=columns, units={c: "1" for c in columns}, covariance=dict(kind="known", values=matrix))
    request = {"information": dict(kind="parameter_information", ids=["line@manual"],
                                   points=[dict(id="far", at={"x": 5}, cost=dict(value=1, unit="measurement"))],
                                   input_units={"x": "1"}, protocol=protocol)}
    study = eiv_study(tmp_path / "information-data", covariance=dict(kind="known", values=matrix),
                      target_only=target_only, measurement_requests=request)
    result = evaluate_equations(study, eiv_request(study, 'measurement', **dict(max_wall_seconds=60, max_evaluations=20000, tolerance=1e-5)), run_dir=tmp_path / "information")
    data = read_measurement_result(result)
    item = data["results"][0]
    assert item["outcome"] == "ok", item
    fitted = item["real_fit"]
    a = item["parameter_scales"][0]
    scales = np.diag(item["parameter_scales"])
    variance = .01 if target_only else .01 + a*a*.04 - 2*a*.005
    x = np.asarray(fitted["latent_X"])[:, 0]
    design = np.column_stack([x, np.ones(len(x))]) @ scales
    expected = design.T @ design / variance
    addition = np.outer(np.array([5, 1]) @ scales, np.array([5, 1]) @ scales) / variance
    np.testing.assert_allclose(item["before"]["matrix"], expected, rtol=1e-8, atol=1e-7)
    np.testing.assert_allclose(item["increment"], addition, rtol=1e-8, atol=1e-7)
    np.testing.assert_allclose(item["after"]["matrix"], expected + addition, rtol=1e-8, atol=1e-7)


def test_estimated_covariance_rejects_uncalibrated_wilks_and_insufficient_tail_resolution(tmp_path):
    study = eiv_study(tmp_path / "estimated-data", replicates=True, questions=True, question_confidence=.95)
    profile = evaluate_equations(study, eiv_request(study, 'interval', **dict(questions=[dict(id="slope", range=[0, 4])])), run_dir=tmp_path / "no-wilks")
    assert "uncalibrated Wilks" in read_json(profile / "result.json")["results"][0]["reason"]
    bootstrap = evaluate_equations(study, eiv_request(study, 'interval', method='bootstrap', **dict(questions=[dict(id="slope", range=[0, 4])], draws=10, seed=19, tolerance=1e-5)), run_dir=tmp_path / "too-few-draws")
    item = read_json(bootstrap / "result.json")["results"][0]
    assert item["questions"] == [] and "percentile tails" in item["reason"]
    assert len(item["draws"]) == 10 and all(draw["status"] == "not_started" for draw in item["draws"])


@pytest.mark.parametrize("composite", [False, True])
def test_quantity_information_distinguishes_coefficient_and_identifiable_product(tmp_path, composite):
    from ml_platform_symbolic.measurement_design import (
        read_measurement_plan,
        read_measurement_result,
        save_measurement_plan,
    )

    expressions = {"coefficient": "a", "product": "a*b"} if composite else {"coefficient": "a"}
    protocol = dict(columns=["y"], units={"y": "1"}, covariance=dict(kind="known", values=[[.01]]))
    request = {"information": dict(kind="parameter_information", ids=["line@manual"], quantity_ids=list(expressions),
                                   points=[dict(id="far", at={"x": 5}, cost=dict(value=1, unit="measurement"))],
                                   input_units={"x": "1"}, protocol=protocol)}
    study = eiv_study(tmp_path / "quantity-data", covariance=dict(kind="known", values=[[.01]]), target_only=True,
                      measurement_requests=request, expression="a*b*x" if composite else "a*x+b", quantity_expressions=expressions,
                      infer_quantities=False)
    assert "questions" not in load_study(study)[0]
    result = evaluate_equations(study, eiv_request(study, 'measurement', **dict(max_wall_seconds=60, max_evaluations=20000, tolerance=1e-5)), run_dir=tmp_path / "quantity-information")
    data = read_measurement_result(result)
    item = data["results"][0]
    assert item["outcome"] == "ok", item
    quantities = {q["quantity_id"]: q for q in item["quantities"]}
    x = np.array([.1, .9, 2.2, 2.8])
    if composite:
        assert quantities["coefficient"]["before"]["status"] == "unavailable"
        assert quantities["coefficient"]["after"]["variance_proxy"] is None
        q = quantities["product"]
        assert q["before"]["variance_proxy"] == pytest.approx(.01 / (x @ x), rel=1e-7)
        assert q["after"]["variance_proxy"] == pytest.approx(.01 / (x @ x + 25), rel=1e-7)
        assert item["before"]["rank"] == item["after"]["rank"] == 1
    else:
        q = quantities["coefficient"]
        design = np.column_stack([x, np.ones(4)])
        assert q["before"]["variance_proxy"] == pytest.approx(.01 * np.linalg.inv(design.T @ design)[0, 0], rel=1e-7)
        design = np.vstack([design, [5, 1]])
        assert q["after"]["variance_proxy"] == pytest.approx(.01 * np.linalg.inv(design.T @ design)[0, 0], rel=1e-7)
    from ml_platform_symbolic.reporting import export_outputs, load_report_view

    view = load_report_view(result)
    tables = {table["id"]: table for section in view["sections"] for table in section["tables"]}
    [proxy] = [table for table in tables.values() if table["id"].endswith("_quantity_proxy") and not table["id"].endswith("_feasible_quantity_proxy")]
    assert not any(table["id"].endswith("_quantity_values") for table in tables.values())
    assert {"measurement_id", "quantity_display", "baseline_state_display", "before", "after", "proxy_unit"} <= set(proxy["primary_columns"])
    for row in proxy["rows"]:
        saved_quantity = quantities[row["quantity_id"]]
        assert row["measurement_id"] == "information:far" and row["point"] == {"x": 5}
        assert row["quantity_definition"] == saved_quantity["definition"]["definition"]
        assert row["definition_display"] == expressions[row["quantity_id"]]
        assert row["baseline_value"] == saved_quantity["value"]
        assert row["baseline_subject"] == data["subjects"]["line@manual"]["subject"]
        assert row["baseline_owner_ref"]["evidence_path"] == ["subjects", "line@manual"]
        assert [row[stage] for stage in ("before", "after")] == [saved_quantity[stage]["variance_proxy"] for stage in ("before", "after")]
        assert row["proxy_unit"] == "(1)^2" and row["protocol"] == protocol
        assert "definition" not in row and "value_display" not in row, "A prospective variance criterion is not a point-value answer"
    [answer] = [item for section in view["sections"] for item in section["answer_items"] if item["request_item"] == "measurement/information:far"]
    assert any(ref["table_id"] == proxy["id"] for ref in answer["answer_refs"])
    output = export_outputs(result, output_dir=tmp_path / "quantity-information-output", figures=False, include_html=False)
    with (output / "tables" / (proxy["id"] + ".csv")).open(encoding="utf-8", newline="") as stream:
        saved_rows = list(csv.DictReader(stream))
    for row, saved in zip(proxy["rows"], saved_rows, strict=True):
        assert saved["quantity_display"] == row["quantity_display"]
        assert json.loads(saved["baseline_subject"]) == row["baseline_subject"]
        assert json.loads(saved["protocol"]) == protocol and saved["proxy_unit"] == row["proxy_unit"]
        for stage in ("before", "after"):
            assert (float(saved[stage]) if saved[stage] else None) == row[stage]
            assert saved[stage + "_status"] == (row[stage + "_status"] or "")
    assert load_report_view(output) == view
    assert "information:far" in (output / "README.txt").read_text(encoding="utf-8")
    original_request = data["request"]
    plan = save_measurement_plan(result, ["information:far"], reason="Inspect the saved local quantity criterion only",
                                 run_dir=tmp_path / "quantity-plan")
    study.parent.rename(tmp_path / "hidden-quantity-data")
    result.rename(tmp_path / "hidden-quantity-analysis")
    saved = read_measurement_plan(plan)
    assert saved["request"] == original_request
    assert saved["declarations"]["quantities"] == original_request["quantities"]
    assert saved["selected"][0]["quantities"] == item["quantities"]
    assert saved["selected"][0]["protocol"] == protocol
    modified = read_json(plan / "measurement_plan.json")
    modified["declarations"]["quantities"]["coefficient"]["definition"]["expression"] = "b"
    write_json(plan / "measurement_plan.json", modified)
    manifest = read_json(plan / "manifest.json")
    manifest["files"]["measurement_plan.json"] = digest(plan / "measurement_plan.json")
    write_json(plan / "manifest.json", manifest)
    with pytest.raises(ValueError, match="request/declarations"):
        read_measurement_plan(plan)


@pytest.mark.parametrize("response", ["hard", "soft", "filter"])
def test_eiv_retains_distinct_hard_soft_filter_meanings(tmp_path, response):
    study = eiv_study(tmp_path / "response-data", covariance=dict(kind="known", values=[[.01]]), target_only=True, response=response)
    result = fit_hypotheses(study, run_dir=tmp_path / "response-fit", ids=["line@manual"], estimator="eiv",
                            options=dict(max_wall_seconds=60, max_evaluations=20000, tolerance=1e-5))
    item = read_json(result / "fit_0.json")
    at_probe = 2.8 * item["equation"]["parameters"]["a"]["value"] + item["equation"]["parameters"]["b"]["value"]
    evidence = item["eiv"]
    assert evidence["response_enforcement"] == response
    if response == "hard":
        assert at_probe >= 9 and evidence["response_feasible"]
    else:
        assert at_probe < 9 and not evidence["response_feasible"]
        if response == "soft":
            assert evidence["objective"] > evidence["measurement_nll"]
        else:
            x, y = np.array([.1, .9, 2.2, 2.8]), np.array([1.05, 2.95, 5.05, 6.95])
            expected = np.linalg.lstsq(np.column_stack([x, np.ones(4)]), y, rcond=None)[0]
            assert at_probe == pytest.approx(expected @ [2.8, 1], abs=1e-5)


def test_nonlinear_eiv_matches_independent_whitened_least_squares(tmp_path):
    from ml_platform_symbolic.eiv import read_eiv_fit
    from scipy.optimize import least_squares

    matrix = [[.04, -.003], [-.003, .01]]
    study = eiv_study(tmp_path / "nonlinear-data", covariance=dict(kind="known", values=matrix), expression="a*x*x+b")
    result = fit_hypotheses(study, run_dir=tmp_path / "nonlinear-fit", ids=["line@manual"], estimator="eiv",
                            options=dict(max_wall_seconds=60, max_evaluations=30000, tolerance=1e-5))
    item = read_eiv_fit(result / "fit_0.json")
    x, y = np.array([.1, .9, 2.2, 2.8]), np.array([1.05, 2.95, 5.05, 6.95])
    L = np.linalg.cholesky(matrix)

    def residual(state):
        a, b, *latent = state
        latent = np.asarray(latent)
        raw = np.column_stack([x - latent, y - (a * latent**2 + b)])
        return np.linalg.solve(L, raw.T).T.ravel()

    oracle = least_squares(residual, np.r_[.7, 1., x], xtol=1e-12, ftol=1e-12, gtol=1e-12)
    fitted = np.r_[[item["equation"]["parameters"][n]["value"] for n in ("a", "b")], np.asarray(item["eiv"]["latent_X"])[:, 0]]
    np.testing.assert_allclose(fitted, oracle.x, rtol=1e-4, atol=1e-4)
    assert item["eiv"]["measurement_nll"] == pytest.approx(.5 * np.sum(oracle.fun**2) + 4 * np.log(2*np.pi*np.linalg.det(L)), abs=1e-6)


def test_eiv_keeps_declared_coefficient_norm_as_a_fit_equality(tmp_path):
    change = {"a": dict(value=.6, normalization_group="shared", normalization_norm=1.),
              "b": dict(value=.8, normalization_group="shared", normalization_norm=1.)}
    study = eiv_study(tmp_path / "norm-data", covariance=dict(kind="known", values=[[.01]]), target_only=True,
                      parameter_overrides=change)
    result = fit_hypotheses(study, run_dir=tmp_path / "norm-fit", ids=["line@manual"], estimator="eiv",
                            options=dict(max_wall_seconds=60, max_evaluations=30000, tolerance=1e-6))
    item = read_json(result / "fit_0.json")
    parameters = item["equation"]["parameters"]
    assert sum(parameters[n]["value"]**2 for n in ("a", "b")) == pytest.approx(1., rel=1e-10, abs=0)
    assert item["eiv"]["normalization_groups"]["shared"]["norm"] == 1.
    assert item["eiv"]["solver"]["constraint_violation"] <= 1e-6


def test_reduced_composition_eiv_uses_source_measurements_and_exact_latent_manifold(tmp_path):
    from ml_platform_symbolic.eiv import read_eiv_fit
    from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction
    from scipy.optimize import least_squares

    directory = tmp_path / "composition"
    directory.mkdir()
    source = np.array([[.1, .2, .7], [.3, .3, .4], [.6, .2, .2], [.8, .1, .1], [.2, .2, .6], [.4, .3, .3]])
    observed = source + np.array([[.01, -.02, .03], [-.02, .01, .01], [.02, -.01, -.02], [-.01, .02, .02], [0, 0, 0], [0, 0, 0]])
    y = 2 * source[:, 0] + 1 + np.array([.02, -.03, .04, -.02, 0, 0])
    table = pd.DataFrame(observed, columns=["x", "z", "w"])
    table["y"], table["sample_id"] = y, [f"r{i}" for i in range(6)]
    table.to_csv(directory / "table.csv", index=False)
    table[["sample_id"]].assign(partition=["train"]*4 + ["selection", "final"]).to_csv(directory / "split.csv", index=False)
    matrix = np.diag([.01**2, .02**2, .02**2, .05**2])
    problem = dict(data=dict(local_path=str(directory / "table.csv"), feature_columns=["x", "z", "w"], target_column="y",
                              units={c: "1" for c in ("x", "z", "w", "y")}),
                   split=dict(file=str(directory / "split.csv")), search=dict(engines=[]),
                   domain=dict(kind="affine", columns=["x", "z", "w"], bounds=[[0, 1]]*3,
                               equalities=dict(matrix=[[1, 1, 1]], rhs=[1])),
                   input_map=dict(kind="affine_chart", target_columns=["u", "v"], target_units={"u": "1", "v": "1"},
                                  forward=dict(matrix=[[1, 0, 0], [0, 1, 0]], offset=[0, 0]),
                                  inverse=dict(matrix=[[1, 0], [0, 1], [-1, -1]], offset=[0, 0, 1])),
                   observation_model=dict(target_meaning="latent_relation_response", assumptions="Gaussian source measurement rows",
                                          errors=dict(kind="gaussian_eiv", columns=["x", "z", "w", "y"], units={c: "1" for c in ("x", "z", "w", "y")},
                                                      covariance=dict(kind="known", values=matrix.tolist()))))
    parameters = {n: dict(value=v, unit="1", trainable=True, bounds=[-10, 10]) for n, v in (("a", 1.8), ("b", 1.1))}
    study = create_study(dict(problem=problem, parameter_target="latent_relation", sources=[
        {"manual": dict(id="composition", expression="a*u+b", parameters=parameters)}]), run_dir=directory / "study")
    _, _, rows, arrays = load_study(study)
    with np.load(study / "numerical.npz", allow_pickle=False) as saved:
        assert not saved["c0_train_valid"][0]
        np.testing.assert_array_equal(saved["c0_train_valid"], arrays["train_input_observation_valid"])
    assert rows[0]["metrics"]["train"]["rmse"] is None
    np.testing.assert_allclose(arrays["train_source_X"], observed[:4], rtol=0, atol=2e-16)
    with pytest.raises(ValueError, match="projection"):
        fit_hypotheses(study, run_dir=directory / "ordinary-fit", ids=["composition@manual"])
    result = fit_hypotheses(study, run_dir=directory / "fit", ids=["composition@manual"], estimator="eiv",
                            options=dict(max_wall_seconds=60, max_evaluations=50000, tolerance=1e-5))
    item = read_eiv_fit(result / "fit_0.json")
    latent = np.asarray(item["eiv"]["latent_X"])
    np.testing.assert_allclose(latent.sum(axis=1), 1, atol=2e-15, rtol=0)
    assert np.all(latent >= 0) and np.all(latent <= 1)
    np.testing.assert_allclose(item["eiv"]["observed_X"], observed[:4], rtol=0, atol=2e-16)
    assert np.asarray(item["eiv"]["latent_parameterization"]["basis"]).shape == (3, 2)
    L = np.linalg.cholesky(matrix)

    def residual(state):
        a, b = state[:2]
        uv = state[2:].reshape(4, 2)
        true = np.column_stack([uv, 1 - uv.sum(axis=1), a*uv[:, 0]+b])
        return np.linalg.solve(L, (np.column_stack([observed[:4], y[:4]]) - true).T).T.ravel()

    oracle = least_squares(residual, np.r_[1.8, 1.1, source[:4, :2].ravel()], xtol=1e-12, ftol=1e-12, gtol=1e-12)
    fitted = [item["equation"]["parameters"][n]["value"] for n in ("a", "b")]
    np.testing.assert_allclose(fitted, oracle.x[:2], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(latent[:, :2], oracle.x[2:].reshape(4, 2), rtol=1e-4, atol=1e-4)
    prediction = Prediction(item["prediction_record"], dict(estimand="latent_relation"))
    save_prediction(directory / "prediction.json", prediction)
    replay = load_prediction(directory / "prediction.json")
    point = pd.DataFrame({"x": [.25], "z": [.25], "w": [.5]})
    before, before_valid = prediction.evaluate(point)
    after, after_valid = replay.evaluate(point)
    np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(before_valid, after_valid)


@pytest.mark.parametrize("columns,real_target_only,expected", [(["x", "y"], False, .1), (["y", "x"], False, .1),
                                                             (["y"], False, .5), (["y"], True, .5)])
def test_fixed_rival_profiles_virtual_latent_inputs_and_independent_future_protocol(tmp_path, columns, real_target_only, expected):
    from ml_platform_symbolic.measurement_design import read_measurement_result

    covariance = [[1.]] if real_target_only else [[1., 0.], [0., 1.]]
    protocol = dict(columns=columns, units={c: "1" for c in columns},
                    covariance=dict(kind="known", values=np.eye(len(columns)).tolist()))
    requests = {"fixed": dict(kind="rival_refit", ids=["line@manual", "double@manual"],
                               points=[dict(id="one", at={"x": 1}, cost=dict(value=1, unit="measurement"))],
                               input_units={"x": "1"}, protocol=protocol)}
    study = eiv_study(tmp_path / "fixed-models", covariance=dict(kind="known", values=covariance), target_only=real_target_only,
                      expression="x", parameter_overrides={"a": dict(trainable=False), "b": dict(trainable=False)},
                      measurement_requests=requests, rival_expression="2*x", rival_id="double")
    fitted = fit_hypotheses(study, run_dir=tmp_path / "fixed-public-fit", ids=["line@manual"], estimator="eiv",
                            options=dict(max_wall_seconds=60, max_evaluations=30000, tolerance=1e-6))
    assert read_json(fitted / "fit_0.json")["eiv"]["parameter_names"] == []
    result = evaluate_equations(study, eiv_request(study, 'measurement', **dict(max_wall_seconds=60, max_evaluations=30000, tolerance=1e-6)), run_dir=tmp_path / "fixed-measurements")
    rows = read_measurement_result(result)["results"]
    item = next(row for row in rows if row["id"] == "line@manual")
    assert item["outcome"] == "ok", item
    rival = item["rivals"][0]
    assert rival["minimum_objective_increment"] == pytest.approx(expected, abs=2e-6)
    assert rival["real_train_objective_increment"] == pytest.approx(0., abs=2e-6)
    assert rival["virtual_mahalanobis_objective"] == pytest.approx(expected, abs=2e-6)
    virtual = rival["refit"]["virtual"]
    assert virtual["measurement_columns"] == columns
    assert virtual["latent_X"][0][0] == pytest.approx(1. if columns == ["y"] else .6, abs=1e-5)
    if real_target_only:
        assert item["real_fit"]["solver"]["termination"] == "No independent optimization coordinates"


def test_bootstrap_preallocates_all_candidates_before_an_interrupt(tmp_path, monkeypatch):
    from ml_platform_symbolic.equation_evaluation.backends import replicate_uncertainty

    protocol = dict(columns=["y"], units={"y": "1"}, covariance=dict(kind="known", values=[[.01]]))
    request = {"unused": dict(kind="parameter_information", ids=["line@manual"],
                               points=[dict(id="one", at={"x": 1}, cost=dict(value=1, unit="measurement"))],
                               input_units={"x": "1"}, protocol=protocol)}
    study = eiv_study(tmp_path / "interrupt-data", replicates=True, questions=True, measurement_requests=request, question_confidence=.8)
    context, records, rows, arrays = load_study(study)

    context.update(resolve_evaluation_request(context, records, eiv_request(study, "interval",
        questions=[dict(id="slope", range=[0, 4])], method="bootstrap", draws=10, seed=1))[2])

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("External interruption during first baseline")

    monkeypatch.setattr(replicate_uncertainty, "solve_eiv", interrupted)
    directory = tmp_path / "interrupt"
    directory.mkdir()
    with pytest.raises(KeyboardInterrupt):
        replicate_uncertainty.run(context, records, rows, arrays, directory,
            dict(questions=[dict(id="slope", range=[0, 4])], draws=10, seed=1))
    saved = read_json(directory / "progress.json")
    assert [item["id"] for item in saved["results"]] == ["line@manual", "quadratic@manual"]
    assert all(len(item["draws"]) == 10 and all(draw["status"] == "not_started" for draw in item["draws"]) for item in saved["results"])


def test_known_eiv_profile_is_invariant_to_pa_mpa_quantity_coordinates(tmp_path):
    study = eiv_study(tmp_path / "profile-unit-data", target_unit="Pa", quantity_expressions={"pa": "a", "mpa": "a"},
                      quantity_units={"pa": "Pa", "mpa": "MPa"})
    result = evaluate_equations(study, eiv_request(study, 'interval', **dict(questions=[dict(id="pa", range=[1, 3]), dict(id="mpa", range=[1e-6, 3e-6])],
                                             max_wall_seconds=120, max_evaluations=30000, tolerance=1e-5)), run_dir=tmp_path / "unit-profile")
    item = read_json(result / "result.json")["results"][0]
    assert item["outcome"] == "ok", item
    profiles = {p["quantity_id"]: p for p in item["native"]["profiles"]}
    pa, mpa = profiles["pa"], profiles["mpa"]
    assert pa["endpoint_validation"]["all_verified"] and mpa["endpoint_validation"]["all_verified"]
    for side in ("left", "right"):
        assert pa["accepted_endpoints"][side] == pytest.approx(1e6*mpa["accepted_endpoints"][side], abs=1e-7)
    for profile in (pa, mpa):
        tolerance = profile["scan_tolerance"]
        assert all(not valid or abs(actual - requested) <= tolerance for requested, actual, valid in
                   zip(profile["x"], profile["actual_x"], profile["valid"], strict=True))


def test_known_repeats_keep_exact_input_value_instead_of_rounded_average(tmp_path):
    from ml_platform_symbolic.eiv import measurements

    study = eiv_study(tmp_path / "exact-repeat-data", target_only=True, covariance=dict(kind="known", values=[[.01]]))
    context, records, _, arrays = load_study(study)
    context["observation_model"]["errors"]["covariance"]["replicate_site_column"] = "site"
    arrays.update(train_source_X=np.full((3, 1), .1), train_y=np.array([1, 1.1, .9]), train_ids=np.array(["a", "b", "c"]),
                  train_replicate_site=np.array(["one"]*3))
    model = measurements(records[0], context, arrays)
    assert np.mean(arrays["train_source_X"]) != .1
    assert model["centers"][0, 0] == .1


@pytest.mark.parametrize("kind,method", [("interval", "bootstrap"), ("measurement", None)])
def test_public_startup_timeout_keeps_complete_schedule_and_readonly_outputs(tmp_path, kind, method):
    from ml_platform_symbolic import export_outputs
    from ml_platform_symbolic.equation_evaluation.backends.replicate_uncertainty import read_replicate_result
    from ml_platform_symbolic.measurement_design import read_measurement_result

    protocol = dict(columns=["y"], units={"y": "1"}, covariance=dict(kind="known", values=[[.01]]))
    request = {"finite": dict(kind="rival_refit", ids=["line@manual", "quadratic@manual"],
                               points=[dict(id=name, at={"x": x}, cost=dict(value=1, unit="measurement")) for name, x in (("one", 1), ("two", 2))],
                               input_units={"x": "1"}, protocol=protocol)}
    study = eiv_study(tmp_path / "startup-data", replicates=True, questions=True, measurement_requests=request, question_confidence=.8)
    options = dict(max_wall_seconds=1e-9)
    if kind == "interval":
        options.update(questions=[dict(id="slope", range=[0, 4])], draws=10, seed=1)
    result = evaluate_equations(study, eiv_request(study, kind, method=method, **options), run_dir=tmp_path / "startup-timeout")
    saved = read_replicate_result(result) if kind == "interval" else read_measurement_result(result)
    if kind == "interval":
        assert [item["id"] for item in saved["results"]] == ["line@manual", "quadratic@manual"]
        assert all(len(item["draws"]) == 10 and all(draw["status"] == "not_started" for draw in item["draws"]) for item in saved["results"])
    else:
        assert len(saved["results"]) == 4 and all(row["status"] == "not_started" for row in saved["results"])
    assert all(item["outcome"] == "unavailable" for item in saved["results"])
    export_outputs(result, output_dir=tmp_path / "startup-output", figures=False, include_html=False)
    assert (tmp_path / "startup-output" / "equations.txt").is_file()


def test_known_eiv_profile_recovers_crossings_before_failed_physical_scan_endpoints(tmp_path):
    from scipy.optimize import brentq
    from scipy.stats import chi2

    study = eiv_study(tmp_path / "bounded-profile-data", questions=True, parameter_overrides={"a": dict(bounds=[1, 3])})
    result = evaluate_equations(study, eiv_request(study, 'interval', **dict(questions=[dict(id="slope", range=[1, 3])], max_wall_seconds=120,
                                             max_evaluations=20000, tolerance=1e-5)), run_dir=tmp_path / "bounded-profile")
    item = read_json(result / "result.json")["results"][0]
    assert item["outcome"] == "ok", item
    profile = item["native"]["profiles"][0]
    assert profile["endpoint_validation"]["all_verified"], profile["endpoint_validation"]
    assert 1 < profile["accepted_endpoints"]["left"] < 2 < profile["accepted_endpoints"]["right"] < 3
    x, y = np.array([.1, .9, 2.2, 2.8]), np.array([1.05, 2.95, 5.05, 6.95])
    x, y = x - x.mean(), y - y.mean()
    delta, xx, yy, xy = .25, x @ x, y @ y, x @ y
    optimum = (yy - delta*xx + np.sqrt((yy-delta*xx)**2 + 4*delta*xy**2)) / (2*xy)

    def excess(slope):
        value = .5 * np.sum((y-slope*x)**2) / (.01+slope*slope*.04)
        minimum = .5 * np.sum((y-optimum*x)**2) / (.01+optimum*optimum*.04)
        return value - minimum - chi2.ppf(.9, 1)/2

    for side, bounds in (("left", (1, optimum)), ("right", (optimum, 3))):
        endpoint = profile["accepted_endpoints"][side]
        assert endpoint == pytest.approx(brentq(excess, *bounds), abs=2e-5)
        validation = profile["endpoint_validation"]
        independent_delta = excess(endpoint) + chi2.ppf(.9, 1)/2
        assert validation["delta_nll"][side] == pytest.approx(independent_delta, abs=2e-5)
        assert abs(validation["delta_nll"][side] - validation["threshold_increment"]) <= validation["objective_tolerance"]
        assert validation["endpoint_kinds"][side] == "likelihood_threshold"
        assert validation["reasons"][side] is None
        assert profile["valid"][profile["x"].index(endpoint)] is True


def test_measurement_and_quantity_coordinates_reject_finite_underflow():
    from ml_platform_symbolic.measurement_design import _protocol
    from ml_platform_symbolic.question_results import quantity_function

    record = {"equation": {"schema_version": 3, "ast": {"param": "a"}, "parameters": {
        "a": dict(value=1e-320, unit="Pa", trainable=False, origin="user_declared")}}}
    function = quantity_function(dict(definition={"expression": "a"}, X=[], ast={"param": "a"}, coordinate_conversion=dict(scale=1e-6, offset=0.)), {})
    with pytest.raises(ValueError, match="underflow"):
        function(record)
    request = dict(input_units={"x": "ms"}, protocol=dict(columns=["y"], units={"y": "1"}, covariance=dict(kind="known", values=[[1.]])))
    model = dict(source_variables=[dict(column="x", unit="s")], schema=dict(target=dict(column="y", unit="1")), columns=["x"])
    with pytest.raises(ValueError, match="underflow"):
        _protocol(request, dict(at={"x": 5e-322}, id="tiny"), model)


def test_measurement_plan_cannot_ignore_an_unavailable_declared_rival(tmp_path):
    from ml_platform_symbolic.measurement_design import read_measurement_result, save_measurement_plan

    protocol = dict(columns=["y"], units={"y": "1"}, covariance=dict(kind="known", values=[[.01]]))
    request = {"all_models": dict(kind="rival_refit", ids=["line@manual", "quadratic@manual", "invalid@manual"],
                                  points=[dict(id="far", at={"x": 5}, cost=dict(value=1, unit="measurement"))],
                                  input_units={"x": "1"}, protocol=protocol)}
    study = eiv_study(tmp_path / "partial-rivals", covariance=dict(kind="known", values=[[.01]]), target_only=True,
                      measurement_requests=request, extra_sources=[{"manual": dict(id="invalid", expression="sqrt(-x)", parameters={})}])
    result = evaluate_equations(study, eiv_request(study, 'measurement', **dict(max_wall_seconds=60, max_evaluations=20000, tolerance=1e-5)), run_dir=tmp_path / "partial-design")
    saved = read_measurement_result(result)
    line = next(row for row in saved["results"] if row["id"] == "line@manual")
    assert [pair["outcome"] for pair in line["rivals"]] == ["ok", "unavailable"]
    assert line["outcome"] == "unavailable"
    with pytest.raises(ValueError, match="unavailable criteria"):
        save_measurement_plan(result, ["all_models:far"], reason="Cannot ignore the declared unsupported rival", run_dir=tmp_path / "no-partial-plan")


def test_final_and_external_audits_preserve_eiv_source_observation_masks(tmp_path):
    from ml_platform_symbolic import audit_hypotheses, choose_hypothesis, compare_equations
    from ml_platform_symbolic.data import load_partition, read_json, write_json
    from ml_platform_symbolic.expressions import parse_expression

    measured = np.array([[0., 0., 1.], [1., 0., 0.], [0., .5, .5], [.5, 0., .5], [.25, .25, .75], [.5, .25, .5]])
    frame = pd.DataFrame(measured, columns=["x", "z", "w"])
    frame["y"], frame["sample_id"] = 2*measured[:, 0]+1, [f"r{i}" for i in range(6)]
    frame.to_csv(tmp_path / "measured.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"]*2+["selection"]*2+["final"]*2).to_csv(tmp_path / "split.csv", index=False)
    problem = {"data": {"local_path": str(tmp_path / "measured.csv"), "feature_columns": ["x", "z", "w"],
                         "target_column": "y", "units": {name: "1" for name in ("x", "z", "w", "y")},
                         "domain": {"y": [0, None]}},
        "split": {"file": str(tmp_path / "split.csv")}, "search": {"engines": []},
        "domain": {"kind": "affine", "columns": ["x", "z", "w"], "bounds": [[0, 1]]*3,
                   "equalities": {"matrix": [[1, 1, 1]], "rhs": [1]}},
        "input_map": {"kind": "affine_chart", "target_columns": ["u", "v"], "target_units": {"u": "1", "v": "1"},
                      "forward": {"matrix": [[1, 0, 0], [0, 1, 0]], "offset": [0, 0]},
                      "inverse": {"matrix": [[1, 0], [0, 1], [-1, -1]], "offset": [0, 0, 1]}},
        "observation_model": {"target_meaning": "latent_relation_response", "errors": {
            "kind": "gaussian_eiv", "columns": ["x", "z", "w", "y"], "units": {name: "1" for name in ("x", "z", "w", "y")},
            "covariance": {"kind": "known", "values": (np.eye(4)*.01).tolist()}}}}
    sources = [{"manual": {"id": "law", "expression": "2*u+1"}}, {"manual": {"id": "rival", "expression": "3*u+1"}}]
    original = create_study({"problem": problem, "sources": sources}, run_dir=tmp_path / "original")
    context, records, _, _ = load_study(original)
    schema = records[0]["applicable_schema"]
    residual = parse_expression("target-2*" + schema["variables"][0]["id"] + "-1",
        [*schema["variables"], {**schema["target"], "id": "target"}], trainable=False)
    relation = ImplicitRelation.bind({"id": "relation", "kind": "implicit", 'residual': residual, 'predictor': None}, schema, {}).save(tmp_path / "relation.json")
    study = create_study({"prepared_run": context["prepared"]["run"], "sources": [*sources,
        {"relation": str(relation), "candidate_id": "relation"}], "engineering_tolerance": {"value": .5, "unit": "1"}},
        run_dir=tmp_path / "study")
    _, records, _, _ = load_study(study)
    ids = [record["id"] for record in records]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=ids)
    choice = choose_hypothesis(comparison, audit_ids=ids, reason="Fixed observations and subjects, no adoption", run_dir=tmp_path / "choice")
    external = frame.iloc[-2:].copy()
    external["sample_id"] = ["new1", "new2"]
    external.loc[external.index[-1], ["w", "y"]] = [.25, -.1]  # A valid input with noisy target outside the latent target domain.
    external.to_csv(tmp_path / "external.csv", index=False)
    request = write_json(tmp_path / "external.json", {"table": "external.csv", "source": "Independent Gaussian measurements",
        "units": {name: "1" for name in ("x", "z", "w", "y")}, "history": "known_exposed"})
    for name, options, expected in (("final", {}, [False, False]), ("external", {"external": request}, [False, True])):
        audit = audit_hypotheses(study, choice, run_dir=tmp_path / name, **options)
        saved = read_json(audit / "audit.json")
        with np.load(audit / "predictions.npz", allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["input_observation_valid"], expected)
            np.testing.assert_array_equal(arrays["c0_valid"], expected)
            assert np.isfinite(arrays["c0_prediction"]).all()  # The projection is numerically usable, but does not authorize the source rows.
            np.testing.assert_array_equal(arrays["public_inputs"], measured[-2:] if name == "final" else external[["x", "z", "w"]].to_numpy())
        assert saved["results"][0]["target_metrics"]["rmse"] is None
        assert saved["results"][0]["prediction_support"]["established"] is False
        assert saved["results"][2]["native_residual_evidence"]["residual_rms"] is None
        assert saved["pairs"][0]["paired_mse_difference"] is None
    missing = tmp_path / "missing-mask.npz"
    np.savez(missing, X=np.zeros((1, 2)), source_X=np.zeros((1, 3)), y=[0.], row_ids=["one"])
    with pytest.raises(ValueError, match="saved source-observation validity"):
        load_partition(missing, include_observation_valid=True)
    for invalid in (np.array([1], dtype=int), np.array([True, False])):
        np.savez(missing, X=np.zeros((1, 2)), source_X=np.zeros((1, 3)), y=[0.], row_ids=["one"], input_observation_valid=invalid)
        with pytest.raises(ValueError, match="aligned source-observation validity"):
            load_partition(missing, include_observation_valid=True)
