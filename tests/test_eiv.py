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
              extra_sources=None, infer_quantities=True, observations=None, max_slope_width=None, domains=None,
              operators=None):
    directory.mkdir(parents=True)
    frame = pd.DataFrame(dict(sample_id=[f"r{i}" for i in range(8)],
                              x=[.1, .9, 2.2, 2.8, 4, 5, 6, 7],
                              y=[1.05, 2.95, 5.05, 6.95, 9, 11, 13, 15]))
    if observations is not None:
        frame[["x", "y"]] = np.asarray(observations).T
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
    if replicates:
        # Selection and Final are repeated observations at the same fourth site.
        problem["observation_model"]["site_scope"] = "existing_sites"
    if response:
        requested = deepcopy(response) if isinstance(response, dict) else dict(points=[{"x": 2.8}], bounds=[9, None])
        intent = response if isinstance(response, str) else requested["enforcement"]
        problem["search"]["response_mode"] = "filter" if intent == "filter" else "search"
        if intent != "filter":
            requested["enforcement"] = intent
        problem["requirements"] = {"required_responses": requested}
    if operators is not None:
        problem.setdefault("requirements", {})["allowed_operators"] = operators
    if outside_measurements:
        problem["data"]["domain"] = {"x": [0, None], "y": [0, None]}
    if domains is not None:
        problem["data"]["domain"] = domains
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
    if max_slope_width is not None:
        plan.update(purpose="parameter_interpretation",
            coefficient_inference={"basis": "prespecified", "reason": "The synthetic equation and quantity were set in this experiment."},
            quantity_tolerances={"slope": {"unit": quantities["slope"]["unit"], "max_width": max_slope_width,
                               "quantity": quantities["slope"], "request": inference["slope"]}})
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


def test_eiv_latent_point_can_share_a_noncoherent_unit_boundary(tmp_path):
    from ml_platform_symbolic.eiv import read_eiv_fit

    samples = [f"r{i}" for i in range(8)]
    table, split = tmp_path / "table.csv", tmp_path / "split.csv"
    pd.DataFrame({"sample_id": samples, "x": [33, 34, 35, 34, 35, 34, 35, 33], "y": [.7] * 8}).to_csv(table, index=False)
    pd.DataFrame({"sample_id": samples, "partition": ["train"] * 4 + ["selection"] * 2 + ["final"] * 2}).to_csv(split, index=False)
    study = create_study({
        "problem": {"data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                             "units": {"x": "cm", "y": "m"}, "domain": {"x": [25, 35]}},
                    "split": {"file": str(split)}, "search": {"engines": []},
                    "observation_model": {"target_meaning": "latent_relation_response", "errors": {
                        "kind": "gaussian_eiv", "columns": ["x", "y"], "units": {"x": "cm", "y": "m"},
                        "covariance": {"kind": "known", "values": [[1., 0], [0, .01]]},
                        "latent_bounds": {"x": [35, None]}}}},
        "parameter_target": "latent_relation",
        "sources": [{"manual": {"id": "line", "expression": "a*x",
                                "parameters": {"a": {"value": 2., "trainable": True, "unit": "1", "bounds": [0, 5]}}}}],
    }, run_dir=tmp_path / "study")
    result = fit_hypotheses(study, ids=["line@manual"], estimator="eiv", run_dir=tmp_path / "fit")
    fit = read_eiv_fit(result / "fit_0.json")
    assert fit["eiv"]["real_problem"]["source_bounds"] == [[.35, .35]]
    np.testing.assert_array_equal(fit["eiv"]["latent_X"], np.full((4, 1), .35))
    assert fit["equation"]["parameters"]["a"]["value"] == pytest.approx(.7 / .35, abs=1e-8)


def test_constant_large_residual_energy_preserves_eiv_fit_and_profile(tmp_path):
    from scipy.stats import chi2

    study = eiv_study(
        tmp_path / "observations", target_only=True, covariance={"kind": "known", "values": [[1.]]},
        observations=([0., 0., 1., 1., 2., 3., 4., 5.], [1e10, -1e10, 2., 2., 4., 6., 8., 10.]),
        expression="a*x", parameter_overrides={"a": {"value": 1., "bounds": [None, None]}}, questions=True,
    )
    options = {"tolerance": 1e-6, "max_wall_seconds": 45}
    fit = fit_hypotheses(study, ids=["line@manual"], estimator="eiv", options=options, run_dir=tmp_path / "fit")
    fitted = read_json(fit / "fit_0.json")
    assert fitted["equation"]["parameters"]["a"]["value"] == pytest.approx(2., abs=1e-6)
    assert fitted["eiv"]["residual"][:2] == [[1e10], [-1e10]]

    request = eiv_request(study, "interval", questions=[{"id": "slope", "range": [0., 4.]}], **options)
    result = read_evaluation_result(evaluate_equations(study, request, run_dir=tmp_path / "profile"))
    [answer] = result["results"][0]["questions"]
    # The two cells at x=0 add a constant. The other two contribute (a-2)^2.
    radius = np.sqrt(chi2.ppf(.9, 1) / 2)
    assert answer["status"] == "established"
    assert answer["endpoints"] == pytest.approx([2 - radius, 2 + radius], abs=1e-5)


def test_eiv_profile_better_feasible_point_withdraws_answers_from_shared_fit(tmp_path):
    from ml_platform_symbolic import export_outputs

    study = eiv_study(
        tmp_path / "observations", target_only=True, covariance={"kind": "known", "values": [[1.]]},
        observations=(np.arange(8.), np.zeros(8)),
        expression="1+a*a-5*exp(-100*(a-2)*(a-2))",
        parameter_overrides={"a": {"value": 0., "bounds": [-10., 10.]}}, questions=True, question_confidence=.8,
        operators=["add", "sub", "mul", "neg", "exp"],
    )
    request = eiv_request(study, "interval", questions=[{"id": "slope", "range": [-1., 1.]}], max_wall_seconds=90)
    request["questions"]["wide"] = {**request["questions"]["slope"], "range": [-1., 3.], "step": .1}
    result = read_evaluation_result(evaluate_equations(study, request, run_dir=tmp_path / "profile"))
    [item] = result["results"]
    assert [answer["status"] for answer in item["questions"]] == ["undetermined", "undetermined"]
    for answer in item["questions"]:
        assert answer["endpoints"] is None
        assert "improves the named EIV baseline" in answer["endpoint_validation"]["reasons"]["left"]
        assert answer["endpoint_validation"]["reasons"]["left"] in answer["reason"]
    witness = item["native"]["profiles"][1]
    point = int(np.argmin(abs(np.asarray(witness["x"]) - 2.)))
    assert witness["valid"][point] and witness["x"][point] == pytest.approx(2.)
    assert witness["delta_nll"][point] == pytest.approx(-2.)
    outputs = export_outputs(tmp_path / "profile", output_dir=tmp_path / "report", figures=False, include_html=False)
    with (outputs / "tables/analysis_001_intervals.csv").open(encoding="utf-8", newline="") as stream:
        rows = {row["question_id"]: row for row in csv.DictReader(stream)}
    for answer in item["questions"]:
        assert rows[answer["question_id"]]["status"] == "undetermined"
        assert rows[answer["question_id"]]["reason"] == answer["reason"]


def test_eiv_interval_uses_the_named_optimum_component_with_or_without_a_curve(tmp_path):
    from scipy.stats import chi2
    from ml_platform_symbolic import export_outputs

    study = eiv_study(
        tmp_path / "observations", target_only=True, covariance={"kind": "known", "values": [[1.]]},
        observations=(np.arange(8.), np.zeros(8)),
        expression="a*a-1", parameter_overrides={"a": {"value": 1., "bounds": [-10., 10.]}},
        questions=True, question_confidence=.8,
    )
    # Four zero responses with known variance 1 give ΔNLL(a) = 2(a²-1)².
    threshold = chi2.ppf(.8, 1) / 2
    right = float(np.sqrt(1 + np.sqrt(threshold / 2)))
    positive_left = float(np.sqrt(1 - np.sqrt(threshold / 2)))
    scan = [-right, 1.3]
    request = eiv_request(study, "interval", questions=[{"id": "slope", "range": scan, "step": right / 10}],
                          max_wall_seconds=90)
    request["questions"]["no_curve"] = {key: value for key, value in request["questions"]["slope"].items() if key != "step"}
    request["questions"]["local"] = {**request["questions"]["no_curve"], "range": [0., 1.3]}
    result = evaluate_equations(study, request, run_dir=tmp_path / "profile")
    [item] = read_evaluation_result(result)["results"]
    for answer in item["questions"]:
        assert answer["optimum_value"] == 1. and answer["status"] == "undetermined"
        assert answer["endpoints"] is None
        assert answer["numerical_endpoints"] == pytest.approx([positive_left, right])
    wide, no_curve, _ = item["questions"]
    assert wide["curve_sampling"]["step"] == right / 10
    assert no_curve["curve_sampling"]["step"] is None

    profile = item["native"]["profiles"][0]
    zero = int(np.argmin(abs(np.asarray(profile["x"]))))
    assert profile["x"][zero] == pytest.approx(0., abs=1e-12)
    assert profile["delta_nll"][zero] == pytest.approx(2.)
    outputs = export_outputs(result, output_dir=tmp_path / "report", figures=False, include_html=False)
    with (outputs / "tables/analysis_001_intervals.csv").open(encoding="utf-8", newline="") as stream:
        rows = {row["question_id"]: row for row in csv.DictReader(stream)}
    assert set(rows) == {"slope", "no_curve", "local"}
    for row in rows.values():
        assert row["status"] == "undetermined"

    # Reinstating the old left crossing contradicts the original saved scan,
    # even with its exact fit, valid per-point objective and updated inventory.
    data = read_json(result / "result.json")
    [item] = data["results"]
    profile = item["native"]["profiles"][0]
    old_left = int(np.argmin(abs(np.asarray(profile["x"]) + right)))
    assert profile["x"][old_left] == pytest.approx(-right)
    validation = profile["endpoint_validation"]
    profile["accepted_endpoints"]["left"] = profile["native_endpoints"]["left"] = profile["x"][old_left]
    profile["retcodes"]["left"] = "ThresholdCrossing"
    profile["crossing_status"] = "verified threshold crossings; local likelihood-difference set"
    validation["all_verified"] = True
    validation["delta_nll"]["left"] = profile["delta_nll"][old_left]
    validation["endpoint_kinds"]["left"] = "likelihood_threshold"
    validation["reasons"]["left"] = None
    native = result / item["native_artifact"]
    write_json(native, item["native"])
    item["native_sha256"] = digest(native)
    write_json(result / "result.json", data)
    manifest = read_json(result / "manifest.json")
    for name in (native.name, "result.json"):
        manifest["files"][name] = digest(result / name)
    write_json(result / "manifest.json", manifest)
    with pytest.raises(ValueError, match="exceeds the likelihood threshold before this crossing"):
        read_evaluation_result(result)


def test_eiv_requested_samples_refine_a_narrow_crossing_in_each_quantity_coordinate(tmp_path):
    from scipy.optimize import brentq
    from scipy.stats import chi2
    from ml_platform_symbolic import export_outputs

    study = eiv_study(
        tmp_path / "observations", target_only=True, covariance={"kind": "known", "values": [[1.]]},
        observations=(np.arange(8.), np.zeros(8)),
        expression="a-1+2*exp(-100000*(a-0.9)*(a-0.9))", parameter_overrides={"a": {"value": 1., "bounds": [-2., 3.]}},
        questions=True, quantity_expressions={"double": "2*a"}, question_confidence=.8,
    )
    request = eiv_request(study, "interval", questions=[
        {"id": "slope", "range": [0., 2.], "step": .1}, {"id": "double", "range": [0., 4.], "step": .2},
    ], max_wall_seconds=90)
    result = evaluate_equations(study, request, run_dir=tmp_path / "profile")
    [item] = read_evaluation_result(result)["results"]
    # Four zero responses with independent variance 1 give ΔNLL = 2 f(a)².
    threshold_height = np.sqrt(chi2.ppf(.8, 1) / 4)
    left = brentq(lambda a: a - 1 + 2 * np.exp(-100000 * (a - .9)**2) - threshold_height, .9, 1.)
    for scale, question in zip((1., 2.), item["questions"], strict=True):
        assert question["status"] == "undetermined" and question["endpoints"] is None
        assert question["numerical_endpoints"] == pytest.approx([scale * left, scale * (1 + threshold_height)])
        assert question["scope"]["extent"] == "local_numerical"
        assert 0 < question["endpoint_validation"]["maximum_unprobed_gap"]["left"] <= scale * .1
    parameter_profile, functional_profile = item["native"]["profiles"]
    assert functional_profile["definition"] == {"expression": "2*a"}
    assert parameter_profile["delta_nll"][parameter_profile["x"].index(.9)] == pytest.approx(2 * 1.9**2)
    output = export_outputs(result, output_dir=tmp_path / "report", figures=False, include_html=False)
    with (output / "tables/analysis_001_intervals.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    for row, question in zip(rows, item["questions"], strict=True):
        assert row["question_id"] == question["question_id"]
        gaps = question["endpoint_validation"]["maximum_unprobed_gap"]
        assert json.loads(row["endpoint_validation"])["maximum_unprobed_gap"] == gaps
        assert "指定水準の信頼集合は未確定" in row["result_display"]
        assert "局所の尤度差による数値交差" in row["result_display"]
        assert all(f"最大未評価幅≈{gap:.6g}" in row["result_display"] for gap in gaps.values())
    assert "最大未評価幅" in (output / "README.txt").read_text(encoding="utf-8")


def test_precise_new_measurement_preserves_information_in_other_directions(tmp_path):
    from ml_platform_symbolic.measurement_design import read_measurement_result

    protocol = {"columns": ["y"], "units": {"y": "1"}, "covariance": {"kind": "known", "values": [[1e-12]]}}
    requests = {"local": dict(kind="parameter_information", ids=["line@manual"], quantity_ids=["slope"],
                               points=[dict(id="next", at={"x": 0.}, cost=dict(value=1, unit="measurement"))],
                               input_units={"x": "1"}, protocol=protocol)}
    x = np.arange(8.)
    study = eiv_study(tmp_path / "observations", target_only=True, covariance={"kind": "known", "values": [[.01]]},
                      observations=(x, 1 + 2 * x),
                      quantity_expressions={"slope": "a", "unknown": "absent"}, infer_quantities=False, measurement_requests=requests)
    request = eiv_request(study, "measurement", max_wall_seconds=45)
    result = read_measurement_result(evaluate_equations(study, request, run_dir=tmp_path / "measure"))
    [row] = result["results"]
    assert row["before"]["rank"] == row["after"]["rank"] == 2
    [slope] = row["quantities"]
    design = np.column_stack((x[:4], np.ones(4))) / .1
    updated = np.vstack((design, [0., 1e6]))
    for status, factor in (("before", design), ("after", updated)):
        _, triangular = np.linalg.qr(factor)
        direction = np.linalg.solve(triangular.T, [1., 0.])
        assert slope[status]["variance_proxy"] == pytest.approx(direction @ direction, rel=1e-7)
    request["requests"]["local"]["quantity_ids"].append("unknown")
    result = read_measurement_result(evaluate_equations(study, request, run_dir=tmp_path / "missing_quantity"))
    [row] = result["results"]
    assert row["outcome"] == "unavailable"
    slope, unknown = row["quantities"]
    assert slope["after"]["status"] == "ok"
    assert unknown["after"]["status"] == "unavailable" and "absent" in unknown["after"]["reason"]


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
    before = (study / "evidence.zip").read_bytes()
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
    assert (study / "evidence.zip").read_bytes() == before
    imported = create_study(dict(prepared_run=context["prepared"]["run"], parameter_target="latent_relation",
                                sources=[{"derived": read_json(result / "fits.json")["artifacts"][0]}]), run_dir=tmp_path / "imported")
    _, replay, _, _ = load_study(imported)
    assert replay[0]["equation"] == artifact["equation"]
    assert artifact["fit_response"]["enforcement"] == "none"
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
    from ml_platform_symbolic import choose_hypothesis, compare_equations, export_outputs
    from scipy.optimize import brentq
    from scipy.stats import chi2

    study = eiv_study(tmp_path / "profile-data", questions=True, quantity_expressions={"offset": "b"}, max_slope_width=.8)
    result = evaluate_equations(study, eiv_request(study, 'interval', **dict(ids=["line@manual"],
                                             questions=[dict(id="slope", range=[1, 3]), dict(id="offset", range=[10, 12])],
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
    def fixed_slope_test(a):
        residual = y - a * x
        return np.sum((residual - residual.mean())**2) / (.01 + a*a*.04)

    cutoff = chi2.ppf(.9, len(x)-1)
    exact = [brentq(lambda a: fixed_slope_test(a) - cutoff, *bracket) for bracket in ((1., 2.), (2., 4.))]
    assert question["statistical_support"]["degrees_of_freedom"] == 3
    assert question["endpoints"] == pytest.approx(exact, abs=1e-10)
    assert question["numerical_endpoints"] != pytest.approx(exact)
    assert np.ptp(question["numerical_endpoints"]) < .8 < np.ptp(question["endpoints"])
    deming_options = {"feature": "x", "slope": "a", "intercept": "b"}
    deming = create_study({"problem": {
        "data": {"local_path": str(study.parent / "table.csv"), "feature_columns": ["x"], "target_column": "y",
                 "units": {"x": "1", "y": "1"}},
        "split": {"file": str(study.parent / "split.csv")}, "search": {"engines": []},
        "observation_model": {"target_meaning": "latent_relation_response",
            "errors": {"kind": "independent_additive_known_sigma", "inputs": {"x": {"value": .2, "unit": "1"}},
                       "target": {"value": .1, "unit": "1"}},
            "assumptions": "Independent Gaussian measurement rows, fixed source design"}},
        "sources": [{"manual": {"id": "line", "expression": "a*x+b",
            "parameters": {name: {"value": value, "unit": "1", "trainable": True, "bounds": [-20, 20]}
                           for name, value in (("a", 1.8), ("b", 1.2))}}}]}, run_dir=tmp_path / "deming-study")
    deming_fit = fit_hypotheses(deming, run_dir=tmp_path / "deming-fit", ids=["line@manual"],
                               estimator="linear_deming", options=deming_options)
    deming_subject = create_study({"prepared_run": load_study(deming)[0]["prepared"]["run"],
        "parameter_target": "latent_relation", "sources": [{"derived": str(deming_fit / "fit_0.json")}]},
        run_dir=tmp_path / "deming-subject")
    deming_request = conditional_request("slope", confidence_level=.9,
        observation_model={"family": "linear_deming_known_sigma", **deming_options,
                           "sigma_x": .2, "sigma_y": .1, "input_unit": "1", "unit": "1"})
    deming_result = evaluate_equations(deming_subject, interval_request({"slope": {"unit": "1", "definition": {"expression": "a"}}},
        {"slope": deming_request}, [{"id": "slope", "range": [1, 3]}]), run_dir=tmp_path / "deming-profile")
    [deming_item] = read_evaluation_result(deming_result)["results"]
    [deming_answer] = deming_item["questions"]
    assert deming_answer["statistical_support"]["method"] == question["statistical_support"]["method"]
    assert deming_answer["statistical_support"]["degrees_of_freedom"] == 3
    assert deming_answer["endpoints"] == pytest.approx(exact, abs=1e-10)
    assert question["real_problem_sha256"] == item["native"]["eiv"]["real_problem_sha256"]
    unavailable = item["questions"][1]
    assert unavailable["question_id"] == "offset"
    assert unavailable["status"] == "unavailable" and unavailable["execution_status"] == "failed"
    assert unavailable["endpoints"] is None and unavailable["fit_sha256"] == question["fit_sha256"]
    assert "scan must contain the named optimum" in unavailable["reason"]
    outputs = export_outputs(result, output_dir=tmp_path / "profile-output", figures=False)
    with (outputs / "tables/analysis_001_intervals.csv").open(encoding="utf-8", newline="") as stream:
        rows = {row["question_id"]: row for row in csv.DictReader(stream)}
    assert rows["slope"]["status"] == "established"
    assert json.loads(rows["slope"]["statistical_support"]) == question["statistical_support"]
    assert json.loads(rows["slope"]["numerical_endpoints"]) == question["numerical_endpoints"]
    assert "90% 信頼集合" in (outputs / "report.html").read_text(encoding="utf-8")
    assert rows["offset"]["reason"] == unavailable["reason"]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[result])
    selection = choose_hypothesis(comparison, run_dir=tmp_path / "selection", candidate_id="line@manual", reason="Fixed slope precision")
    decision = read_json(selection / "decision.json")
    assert decision["status"] == "defer" and not decision["quantity_evidence"]
    from ml_platform_symbolic.equation_evaluation.api import _interrupted_evaluation
    checkpoint = tmp_path / "stopped-after-slope"
    checkpoint.mkdir()
    partial = read_json(result / "progress.json")
    partial["results"][0]["native"]["unavailable_profiles"][0].update(execution_status="running", reason="Question running")
    write_json(checkpoint / "progress.json", partial)
    recovered = _interrupted_evaluation(checkpoint, "worker timeout")
    assert recovered["outcome"] == "failed"
    assert recovered["results"][0]["questions"][0] == question
    assert recovered["results"][0]["questions"][1]["execution_status"] == "interrupted"
    assert 1 <= profile["accepted_endpoints"]["left"] <= profile["optimum_value"] <= profile["accepted_endpoints"]["right"] <= 3
    assert question["endpoint_kinds"] == {"left": "likelihood_threshold", "right": "likelihood_threshold"}
    assert question["accepted_endpoints"] == profile["accepted_endpoints"]
    assert question["endpoint_validation"] == profile["endpoint_validation"]
    assert question["crossing_status"] == "verified threshold crossings; local likelihood-difference set"
    assert question["endpoint_validation"]["scope"] == profile["numerical_scope"]
    for side, gap in question["endpoint_validation"]["maximum_unprobed_gap"].items():
        assert 0 < gap < abs(question["accepted_endpoints"][side] - question["optimum_value"])
    native_path = result / item["native_artifact"]
    assert read_json(native_path) == item["native"]
    reread = read_evaluation_result(result)["results"][0]
    assert reread["questions"] == item["questions"]
    assert reread["native"] == item["native"]
    assert np.ptp([state[0][0] for state in profile["latent_states"]]) > .01

    original_raw = read_json(native_path)
    original_job = read_json(result / "job.json")
    changes = ("endpoint_kinds", "crossing_status", "statistical_support", "objective", "sampling_gap", "wrong_side", "outside_range",
               "native_reference", "native_attachment")
    for change in changes:
        changed = deepcopy(data)
        native = changed["results"][0]["native"]
        if change == "endpoint_kinds":
            del native["profiles"][0]["endpoint_validation"]["endpoint_kinds"]
            expected = "endpoint acceptance meaning"
        elif change == "crossing_status":
            native["profiles"][0]["crossing_status"] = None
            expected = "crossing status"
        elif change == "statistical_support":
            support = native["profiles"][0]["statistical_support"]
            support["components"] = [[2., 2.]]
            changed["results"][0]["questions"][0].update(statistical_support=deepcopy(support), endpoints=[2., 2.])
            expected = "statistical support differs"
        elif change == "objective":
            current = native["profiles"][0]
            index = current["x"].index(current["accepted_endpoints"]["left"])
            current["objective"][index] += current["threshold_increment"]
            expected = "saved feasible point or objective"
        elif change == "sampling_gap":
            native["profiles"][0]["endpoint_validation"]["maximum_unprobed_gap"]["left"] *= 2
            expected = "sampling gap disagrees with the retained profile points"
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
            write_json(native_path, raw)
            changed["results"][0]["native_sha256"] = digest(native_path)
            expected = "saved native artifact"
        if change in {"wrong_side", "outside_range", "statistical_support"}:
            write_json(native_path, native)
            changed["results"][0]["native_sha256"] = digest(native_path)
        write_json(result / "result.json", changed)
        manifest = read_json(result / "manifest.json")
        manifest["files"] = {name: digest(result / name) for name in manifest["files"]}
        write_json(result / "manifest.json", manifest)
        with pytest.raises(ValueError, match=expected):
            read_evaluation_result(result)
        write_json(native_path, original_raw)
        write_json(result / "job.json", original_job)
    write_json(result / "result.json", data)
    manifest["files"] = {name: digest(result / name) for name in manifest["files"]}
    write_json(result / "manifest.json", manifest)
    assert read_evaluation_result(result)["results"][0]["questions"] == item["questions"]


def test_eiv_confidence_and_adoption_require_the_original_quantity_domain(tmp_path):
    from ml_platform_symbolic import choose_hypothesis, compare_equations, export_outputs

    study = eiv_study(tmp_path / "observations", questions=True, max_slope_width=1.,
                      quantity_expressions={"slope": "a+0*log(2.3-a)", "hole": "a+0/(a-2.3)",
                                            "defined": "a+0*log(a+21)", "plain": "a"})
    questions = [dict(id=name, range=[1., 2.2]) for name in ("slope", "hole", "defined", "plain")]
    result = evaluate_equations(study, eiv_request(study, "interval", questions=questions,
                                                  max_wall_seconds=120, max_evaluations=20000, tolerance=1e-5),
                                run_dir=tmp_path / "interval")
    item = read_evaluation_result(result)["results"][0]
    answers = {answer["question_id"]: answer for answer in item["questions"]}
    assert answers["defined"]["status"] == answers["plain"]["status"] == "established"
    assert answers["defined"]["endpoints"] == answers["plain"]["endpoints"]
    low, high = answers["plain"]["endpoints"]
    assert low < 2.3 < high
    for name in ("slope", "hole"):
        answer = answers[name]
        assert answer["status"] == "undetermined" and answer["endpoints"] is None
        assert answer["accepted_endpoints"]["left"] is not None
        assert "original quantity" in answer["statistical_support"]["reason"]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[result])
    selected = choose_hypothesis(comparison, run_dir=tmp_path / "selected", candidate_id="line@manual",
                                 reason="Require precision for the defined measurement quantity")
    decision = read_json(selected / "decision.json")
    assert decision["status"] == "defer" and not decision["quantity_evidence"]
    output = export_outputs(result, output_dir=tmp_path / "output", figures=False)
    with (output / "tables/analysis_001_intervals.csv").open(encoding="utf-8", newline="") as stream:
        rows = {row["question_id"]: row for row in csv.DictReader(stream)}
    for name, answer in answers.items():
        assert rows[name]["status"] == answer["status"]
        assert json.loads(rows[name]["statistical_support"]) == answer["statistical_support"]


@pytest.mark.parametrize("case", ["conflict", "fixed_intercept", "free_intercept", "unsupported_intercept"])
def test_eiv_confidence_uses_the_hard_response_family_of_its_named_fit(tmp_path, case):
    from fractions import Fraction

    from ml_platform_symbolic import choose_hypothesis, compare_equations, export_outputs
    from scipy.stats import chi2

    x = np.array([.1, .9, 2.2, 2.8, 4., 5., 6., 7.])
    fixed = case in {"conflict", "fixed_intercept"}
    y = (2. if case != "fixed_intercept" else 3.3) * x + (0 if fixed else 2.1)
    point, lower = (2.8, 9.) if fixed else (2., 6.)
    overrides = {"a": {"value": 3.4 if fixed else 2.},
                 "b": {"value": 0., "trainable": False} if fixed else {"value": 2.1, "bounds": [0., 2.25]}}
    if case == "unsupported_intercept":
        overrides["b"] = {"value": 2.1 ** .5, "bounds": [.25, 2.]}
    response = {"points": [{"x": point}], "bounds": [lower, None], "enforcement": "hard"}
    guarded = case == "fixed_intercept"
    study = eiv_study(tmp_path / "observations", questions=True, response=response, observations=(x, y),
                      expression="a*x+b*b" if case == "unsupported_intercept" else "a*x+b",
                      parameter_overrides=overrides, max_slope_width=1.,
                      quantity_expressions={"slope": "a+0*log(a-3)", "plain": "a",
                                            "hole": "a+0/(a-3.5)"} if guarded else None)
    scan = {"conflict": [3., 3.23], "fixed_intercept": [3.28, 3.32],
            "free_intercept": [1.98, 2.02], "unsupported_intercept": [1.98, 2.02]}[case]
    result = evaluate_equations(study, eiv_request(study, "interval",
        questions=[dict(id=name, range=scan) for name in (("slope", "plain", "hole") if guarded else ("slope",))],
        max_wall_seconds=120, max_evaluations=5000, tolerance=3e-5),
        run_dir=tmp_path / "interval")
    [item] = read_evaluation_result(result)["results"]
    answers = {answer["question_id"]: answer for answer in item["questions"]}
    answer = answers["slope"]
    assert item["outcome"] == "ok", answer.get("reason")
    support = answer["statistical_support"]
    assert item["native"]["eiv"]["response_checks"]["hard"]
    if case == "unsupported_intercept":
        assert support["status"] == "unavailable" and "requires an affine intercept" in support["reason"]
        assert answer["endpoints"] is None and answer["status"] == "undetermined"
    else:
        highest_intercept = 0. if fixed else overrides["b"]["bounds"][1]
        feasible_minimum = (Fraction(lower) - Fraction(highest_intercept)) / Fraction(point)
        assert support["feasible_slope_regions"] == [[str(feasible_minimum), "20"]]
        assert support["fit_problem_sha256"] == item["native"]["eiv"]["real_problem_sha256"]
        # Independent inversion: sum((observed_y - slope*observed_x)²) over
        # the four Train rows divided by the variance of the residual contrast.
        u, v = x[:4], y[:4]
        if not fixed:
            u, v = u - u.mean(), v - v.mean()
        threshold = chi2.ppf(.9, 4 if fixed else 3)
        raw = np.roots([u @ u - .04 * threshold, -2 * (u @ v), v @ v - .01 * threshold])
        raw.sort()
        if case == "conflict":
            assert raw[1] < float(feasible_minimum)
            assert answer["optimum_value"] >= float(feasible_minimum)
            assert support["status"] == "established" and support["components"] == []
            assert "feasible family" in support["reason"]
            assert answer["endpoints"] is None and answer["status"] == "undetermined"
        else:
            assert raw[0] < float(feasible_minimum) < raw[1]
            assert answer["endpoints"] == pytest.approx([float(feasible_minimum), raw[1]])
            assert answer["status"] == "established"
    if guarded:
        assert answers["plain"]["endpoints"] == answer["endpoints"]
        assert answer["endpoints"][0] < 3.5 < answer["endpoints"][1]
        assert answers["hole"]["status"] == "undetermined" and answers["hole"]["endpoints"] is None
        assert "original quantity" in answers["hole"]["statistical_support"]["reason"]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[result])
    selection = choose_hypothesis(comparison, run_dir=tmp_path / "selection", candidate_id="line@manual",
                                  reason="Require inference about the constrained latent relation")
    decision = read_json(selection / "decision.json")
    expected = "adopt" if case in {"fixed_intercept", "free_intercept"} else "defer"
    assert decision["status"] == expected
    output = export_outputs(result, output_dir=tmp_path / "output", figures=False, include_html=False)
    with (output / "tables/analysis_001_intervals.csv").open(encoding="utf-8", newline="") as stream:
        rows = {row["question_id"]: row for row in csv.DictReader(stream)}
    for name, current in answers.items():
        assert rows[name]["status"] == current["status"]
        assert json.loads(rows[name]["statistical_support"]) == current["statistical_support"]


def test_eiv_zero_residual_start_does_not_override_a_required_response(tmp_path):
    from ml_platform_symbolic.eiv import read_eiv_fit

    x = np.array([.1, .9, 2.2, 2.8, 4., 5., 6., 7.])
    study = eiv_study(tmp_path / "observations", target_only=True, covariance={"kind": "known", "values": [[.04]]},
                      response={"points": [{"x": 2.8}], "bounds": [9., None], "enforcement": "hard"},
                      observations=(x, 2 * x),
                      parameter_overrides={"a": {"value": 2.}, "b": {"value": 0., "trainable": False}})
    output = fit_hypotheses(study, run_dir=tmp_path / "fit", ids=["line@manual"], estimator="eiv",
                            options=dict(max_wall_seconds=120, max_evaluations=10000, tolerance=3e-5))
    fit = read_eiv_fit(output / "fit_0.json")
    assert fit["equation"]["parameters"]["a"]["value"] >= 9. / 2.8
    assert fit["eiv"]["response_checks"]["hard"]
    assert np.square(fit["eiv"]["whitened_residual"]).sum() > 0


def test_eiv_preserves_the_zero_residual_fit_at_the_upper_latent_bound(tmp_path):
    from ml_platform_symbolic.eiv import read_eiv_fit

    x = np.array([1.005, 1.015, 1.025, 1.035, 1.01, 1.02, 1.03, 1.034])
    study = eiv_study(tmp_path / "observations", observations=(x, 3.8 * x),
                      domains={"x": [1., 1.035], "y": [0., 4.]},
                      parameter_overrides={"a": {"value": 3.8}, "b": {"value": 0., "trainable": False}})
    output = fit_hypotheses(study, run_dir=tmp_path / "fit", ids=["line@manual"], estimator="eiv",
                            options=dict(max_wall_seconds=120, max_evaluations=10000, tolerance=3e-5))
    fit = read_eiv_fit(output / "fit_0.json")
    assert fit["equation"]["parameters"]["a"]["value"] == 3.8
    np.testing.assert_array_equal(fit["eiv"]["latent_X"], x[:4, None])
    np.testing.assert_array_equal(fit["eiv"]["whitened_residual"], np.zeros((4, 2)))


def test_eiv_retains_the_fixed_slope_set_when_the_numerical_scan_is_interrupted(tmp_path, monkeypatch):
    from ml_platform_symbolic.equation_evaluation.api import _interrupted_evaluation
    from ml_platform_symbolic.equation_evaluation.backends import eiv_profiles
    from ml_platform_symbolic.question_results import precision_questions
    from scipy.stats import chi2

    x = np.array([1., 1.015, 1.025, 1.035, 1.01, 1.02, 1.03, 1.034])
    y = 3.8 * x
    study = eiv_study(tmp_path / "observations", observations=(x, y), domains={"x": [1., 1.035], "y": [0., 4.]},
                      questions=True, max_slope_width=2.,
                      parameter_overrides={"a": {"value": 3.8}, "b": {"value": 0., "trainable": False}})
    context, records, rows, arrays = load_study(study)
    scans = [dict(id="slope", range=[3.76, 3.84])]
    _, options, declarations, _ = resolve_evaluation_request(context, records, eiv_request(study, "interval", questions=scans))
    context.update(declarations)
    context.update(study_sha256=digest(study / "study.json"), observation_context=_observation_context(context, arrays))
    solve = eiv_profiles.solve_eiv

    def interrupt_scanning(*args, reference=None, **kwargs):
        if reference is not None:
            raise KeyboardInterrupt
        return solve(*args, **kwargs)

    monkeypatch.setattr(eiv_profiles, "solve_eiv", interrupt_scanning)
    directory = tmp_path / "interrupted"
    directory.mkdir()
    with pytest.raises(KeyboardInterrupt):
        eiv_profiles.run(context, records, rows, arrays, directory, options)
    recovered = _interrupted_evaluation(directory, "worker timeout")
    [item] = recovered["results"]
    [answer] = item["questions"]
    assert recovered["outcome"] == "failed" and answer["execution_status"] == "interrupted"
    assert answer["status"] == "unavailable" and answer["endpoints"] is None and answer["numerical_endpoints"] is None
    assert answer["optimum_value"] == 3.8
    u, v, cutoff = x[:4], y[:4], chi2.ppf(.9, 4)
    roots = np.sort(np.roots([u @ u - .04 * cutoff, -2 * (u @ v), v @ v - .01 * cutoff]))
    assert roots[0] < 4 < roots[1]
    [component] = answer["statistical_support"]["components"]
    assert component == pytest.approx([roots[0], 4.])
    native = read_json(directory / item["native_artifact"])
    assert answer["statistical_support"] == native["unavailable_profiles"][0]["statistical_support"]
    assert answer["fit_sha256"] == digest(directory / item["fit_artifact"])
    assert not precision_questions(recovered, item["id"], context["quantity_tolerances"], estimand="latent_relation")


@pytest.mark.parametrize("case", ["exact_x", "measured_x", "near_measured_boundary", "lower_measured_bound"])
def test_eiv_confidence_respects_target_support_on_original_input_space(tmp_path, case):
    from scipy.stats import chi2

    x_measured = case != "exact_x"
    boundary = case in {"near_measured_boundary", "lower_measured_bound"}
    if boundary:
        x = np.array([1.005, 1.015, 1.025, 1.035, 1.01, 1.02, 1.03, 1.034])
        slope, input_limits, projected_max = 3.8, [1., 3.], 4.
        if case == "lower_measured_bound":
            x[0] = input_limits[0]
    elif case == "measured_x":
        x = np.array([1.1, 1.12, 1.14, 1.16, 1.11, 1.13, 1.15, 1.17])
        slope, input_limits, projected_max = 3.35, [1., 3.], 4.
    else:
        x = np.array([.25, 1., 1.8, 2., .5, 1., 1.5, 2.])
        slope, input_limits, projected_max = 1.95, [0., 3.], 2.
    if x_measured:
        covariance = {"kind": "known", "values": [[.04, 0], [0, .01]]}
    else:
        covariance = {"kind": "known", "values": [[.04]]}
    y = slope * x
    study = eiv_study(tmp_path / "observations", questions=True, observations=(x, y), target_only=not x_measured,
                      covariance=covariance, domains={"x": input_limits, "y": [0., 4.]}, expression="a*x+b",
                      parameter_overrides={"a": {"value": slope}, "b": {"value": 0., "trainable": False}})
    scan = [slope - .04, slope + .04] if x_measured else [slope - .01, slope + .01]
    tolerance = 1e-6 if case == "measured_x" else 3e-5
    result = evaluate_equations(study, eiv_request(study, "interval",
        questions=[dict(id="slope", range=scan)], max_wall_seconds=120, max_evaluations=10000, tolerance=tolerance),
        run_dir=tmp_path / "interval")
    [item] = read_evaluation_result(result)["results"]
    [answer] = item["questions"]
    assert item["outcome"] == "ok", answer.get("reason")
    threshold = chi2.ppf(.9, 4 if x_measured else 1)
    u, v = x[:4], y[:4]
    if x_measured:
        raw = np.roots([u @ u - .04 * threshold, -2 * (u @ v), v @ v - .01 * threshold])
        raw.sort()
    else:
        radius = np.sqrt(threshold * .04 / (u @ u))
        raw = [slope-radius, slope+radius]
    assert raw[0] < projected_max < raw[1]
    support = answer["statistical_support"]
    assert support["status"] == "established"
    assert support["feasible_slope_regions"] == [["0", str(int(projected_max))]]
    [component] = support["components"]
    assert component == pytest.approx([raw[0], projected_max])
    assert answer["status"] == "established" and answer["endpoints"] == component
    if boundary:
        # Nonnegative measurement loss attains zero at the named affine fit.
        fit = item["native"]["eiv"]
        assert answer["optimum_value"] == slope
        np.testing.assert_array_equal(fit["prediction"], np.asarray(fit["observed_y"]))
        np.testing.assert_array_equal(fit["latent_X"], np.asarray(fit["observed_X"]))
        np.testing.assert_array_equal(fit["whitened_residual"], np.zeros((4, 2)))


@pytest.mark.parametrize("scan, accepted_side", [([2., 2.2], None), ([1., 2.2], "left")])
def test_eiv_short_scan_retains_partial_crossings_and_independent_confidence_set(tmp_path, scan, accepted_side):
    from ml_platform_symbolic import choose_hypothesis, compare_equations

    study = eiv_study(tmp_path / "partial-data", questions=True, max_slope_width=1.)
    result = evaluate_equations(study, eiv_request(study, "interval", questions=[dict(id="slope", range=scan)],
                                                 max_wall_seconds=120, max_evaluations=20000, tolerance=1e-5),
                                run_dir=tmp_path / "partial-profile")
    item = read_evaluation_result(result)["results"][0]
    assert item["outcome"] == "ok", item
    profile, question = item["native"]["profiles"][0], item["questions"][0]
    assert question["status"] == "established" and question["endpoints"] == question["statistical_support"]["components"][0]
    assert question["scope"]["extent"] == "full_parameter_domain"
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
    if accepted_side is None:
        comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[result])
        selection = choose_hypothesis(comparison, run_dir=tmp_path / "selection", candidate_id="line@manual", reason="Fixed slope precision")
        decision = read_json(selection / "decision.json")
        assert decision["status"] == "adopt"
        assert decision["quantity_evidence"][0]["question"]["statistical_support"] == question["statistical_support"]


def test_eiv_does_not_turn_an_unobserved_free_coefficient_into_a_constant(tmp_path):
    from ml_platform_symbolic import choose_hypothesis, compare_equations

    study = eiv_study(tmp_path / "observations", questions=True, expression="a*x", max_slope_width=2.,
                      quantity_expressions={"slope": "a+b", "observed": "a"})
    result = evaluate_equations(study, eiv_request(study, "interval",
        questions=[dict(id="slope", range=[1, 6]), dict(id="observed", range=[1, 6])],
        max_wall_seconds=120, max_evaluations=20000, tolerance=1e-5), run_dir=tmp_path / "interval")
    item = read_evaluation_result(result)["results"][0]
    answers = {answer["question_id"]: answer for answer in item["questions"]}
    assert item["prediction_record"]["equation"]["parameters"]["b"]["trainable"]
    assert answers["observed"]["status"] == "established"
    assert answers["slope"]["status"] == "unavailable" and answers["slope"]["endpoints"] is None
    assert "outside the fitted model: b" in answers["slope"]["reason"]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[result])
    selected = choose_hypothesis(comparison, run_dir=tmp_path / "selected", candidate_id="line@manual",
                                 reason="The unused coefficient is still a declared free quantity contribution")
    decision = read_json(selected / "decision.json")
    assert decision["status"] == "defer" and not decision["quantity_evidence"]


@pytest.mark.parametrize(("expression", "quantity", "reason"), [
    ("a*x+b", "(a+1e20-1e20)+a", "quantity cannot verify the affine map at the named EIV fit"),
    ("a*x+b", "a+0*exp(707.2+a)", "quantity cannot verify the affine map at a finite confidence-set endpoint"),
    ("(1e20+a*x-1e20)+a*x+b", "a", "Float equation disagrees with the affine model at the named EIV fit"),
])
def test_eiv_confidence_maps_must_replay_the_original_float_state(tmp_path, expression, quantity, reason):
    from ml_platform_symbolic import choose_hypothesis, compare_equations

    study = eiv_study(tmp_path / "observations", questions=True, expression=expression, max_slope_width=2.,
                      quantity_expressions={"slope": quantity})
    result = evaluate_equations(study, eiv_request(study, "interval", questions=[dict(id="slope", range=[1., 2.2])],
        max_wall_seconds=120, max_evaluations=1500, tolerance=1e-5), run_dir=tmp_path / "interval")
    [answer] = read_evaluation_result(result)["results"][0]["questions"]
    assert answer["status"] == "undetermined" and answer["endpoints"] is None
    assert answer["accepted_endpoints"]["left"] == pytest.approx(1.8075528828, abs=1e-6)
    assert reason in answer["statistical_support"]["reason"]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[result])
    selected = choose_hypothesis(comparison, run_dir=tmp_path / "selected", candidate_id="line@manual",
                                 reason="Only infer from an affine map of the original executable equation and quantity")
    decision = read_json(selected / "decision.json")
    assert decision["status"] == "defer" and not decision["quantity_evidence"]


@pytest.mark.parametrize("failed_point", [None, 2.05])
def test_failed_eiv_scan_remains_unresolved_before_an_endpoint(tmp_path, monkeypatch, failed_point):
    from ml_platform_symbolic.equation_evaluation.backends import eiv_profiles

    x = np.arange(8.)
    study = eiv_study(tmp_path / "failed-scan-data", questions=True, target_only=True,
                      covariance={"kind": "known", "values": [[.04]]}, observations=(x, 1 + 2*x))
    context, records, rows, arrays = load_study(study)
    context["study_sha256"] = digest(study / "study.json")
    scan = dict(id="slope", range=[1., 3.], scan_tolerance=1e-6)
    if failed_point is not None:
        scan["step"] = .05
    _, options, declarations, _ = resolve_evaluation_request(context, records,
        eiv_request(study, "interval", questions=[scan],
                    max_wall_seconds=120, max_evaluations=20000, tolerance=1e-5))
    context.update(declarations)
    context["observation_context"] = _observation_context(context, arrays)
    original_solve, baseline = eiv_profiles.solve_eiv, {}

    def fail_right(*args, **kwargs):
        value = kwargs.get("quantity_value")
        if value is not None and (np.isclose(value, failed_point, rtol=0, atol=1e-12) if failed_point is not None
                                  else value > baseline["center"]):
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
    from scipy.stats import chi2

    radius = np.sqrt(chi2.ppf(.9, 1) * .04 / 5.)
    assert question["endpoints"] == pytest.approx([2. - radius, 2. + radius])
    assert question["numerical_endpoints"] is None
    assert profile["accepted_endpoints"]["left"] is not None
    assert profile["accepted_endpoints"]["right"] is None
    assert question["endpoint_kinds"] == {"left": "likelihood_threshold", "right": "unavailable"}
    assert "No verified likelihood-threshold bracket" in question["endpoint_validation"]["reasons"]["right"]
    if failed_point is not None:
        assert any(valid and planned > failed_point and delta > profile["threshold_increment"]
                   for valid, planned, delta in zip(profile["valid"], profile["x"], profile["delta_nll"], strict=True))
    failed = [i for i, valid in enumerate(profile["valid"]) if not valid]
    assert failed
    for index in failed:
        assert "Controlled numerical failure" in profile["invalid_reason"][index]
        assert all(profile[key][index] is None for key in
                   ("actual_x", "objective", "delta_nll", "parameters", "latent_states"))
    assert read_json(directory / item["native_artifact"]) == item["native"]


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
    assert stored["schema_version"] == 3 and stored["request"] == data["request"]
    assert stored["observation_context"] == data["observation_context"]
    assert stored["request_subjects"] == data["request_subjects"] and stored["subjects"] == data["subjects"]
    assert stored["real_fits"] == data["real_fits"]
    assert set(data["real_fits"]) == set(data["subjects"])
    assert all("real_fit" not in row for row in data["results"])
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
    from ml_platform_symbolic import choose_hypothesis, compare_equations, finalize_hypothesis
    from ml_platform_symbolic.eiv import read_eiv_fit
    from ml_platform_symbolic.equation_evaluation.backends.replicate_uncertainty import read_replicate_result

    study = eiv_study(tmp_path / "replicate-data", replicates=True, questions=True, question_confidence=.7,
                      quantity_units={"slope": "pct"}, max_slope_width=25)
    request = eiv_request(study, 'interval', method='bootstrap', ids=["line@manual"], questions=[dict(id="slope", range=[0, 400])],
                          draws=20, seed=19, max_wall_seconds=120, max_evaluations=20000, tolerance=1e-5)
    request["questions"]["tight_tail"] = {**request["questions"]["slope"], "confidence_level": .9000000000000001}
    result = evaluate_equations(study, request, run_dir=tmp_path / "bootstrap")
    data = read_replicate_result(result)
    item = data["results"][0]
    assert item["outcome"] == "ok", item
    assert len(item["draws"]) == 20 and all(draw["status"] == "ok" for draw in item["draws"])
    original = np.asarray(item["eiv"]["covariance"])[0]
    for draw in item["draws"]:
        observed = np.column_stack([draw["observed_X"], draw["observed_y"]])
        centered = observed.reshape(3, 4, 2) - observed.reshape(3, 4, 2).mean(axis=1, keepdims=True)
        expected = np.einsum("sri,srj->ij", centered, centered) / 9
        np.testing.assert_allclose(draw["fit"]["covariance"][0], expected, rtol=1e-12, atol=1e-15)
        assert not np.array_equal(draw["fit"]["covariance"][0], original)
        assert len(draw["fit"]["latent_sites"]) == 3
    q = item["questions"][0]
    unavailable = item["questions"][1]
    assert unavailable["question_id"] == "tight_tail" and unavailable["status"] == "unavailable"
    assert unavailable["endpoints"] is None and "percentile tails" in unavailable["reason"]
    assert all(set(draw["quantities"]) == {"slope"} for draw in item["draws"])
    ordered = sorted(draw["quantities"]["slope"] for draw in item["draws"])
    assert ordered[2] < ordered[3]
    assert q["numerical_endpoints"] == [ordered[2], ordered[16]]
    assert q["endpoints"] is None and q["status"] == "undetermined" and q["percentile_method"] == "inverted_cdf"
    assert q["statistical_support"]["status"] == "unavailable"
    assert np.ptp(q["numerical_endpoints"]) < 25
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[result])
    choice = choose_hypothesis(comparison, run_dir=tmp_path / "choice", candidate_id="line@manual",
                               reason="Use the prespecified coefficient width")
    decision = read_json(choice / "decision.json")
    assert decision["coefficient_inference"]["status"] == "eligible"
    assert decision["status"] == "defer" and not decision["quantity_evidence"]
    assert any("precision" in reason for reason in decision["missing_support"])
    with pytest.raises(ValueError, match="requires an adopted choice"):
        finalize_hypothesis(study, choice, run_dir=tmp_path / "final")
    assert q["monte_carlo_resolution"] == .05 and q["successful_draws"] == 20 and q["tail_expected_draws"] == 3
    fit_path = result / "fit_0.json"
    fit = read_eiv_fit(fit_path)
    assert q["fit_sha256"] == item["fit_sha256"] == digest(fit_path)
    assert q["inference_validation"] == item["inference_validation"] and q["optimum_value_reason"] is None
    assert q["unit"] == "pct"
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
    interval_row, unavailable_row = interval["rows"]
    assert unavailable_row["question_id"] == "tight_tail" and unavailable_row["reason"] == unavailable["reason"]
    assert interval_row["optimum_value"] == q["optimum_value"] and interval_row["status"] == "undetermined"
    assert interval_row["unit"] == "pct" and [interval_row["lower"], interval_row["upper"]] == [None, None]
    assert interval_row["numerical_endpoints"] == q["numerical_endpoints"]
    assert interval_row["fit_subject_id"] == item["prediction_record"]["id"]
    assert interval_row["request"] == q["request"] and interval_row["scope"] == q["scope"]
    assert interval_row["assumptions"] == q["assumptions"] and interval_row["meaning"] == q["meaning"]
    assert interval_row["planned_draws"] == interval_row["successful_draws"] == 20
    draws = next(table for table in tables if table["id"].endswith("_draws"))
    assert [(row["draw"], row["value"], row["valid"]) for row in draws["rows"] if row["question_id"] == "slope"] == [
        (draw["index"], draw["quantities"]["slope"], True) for draw in item["draws"]]
    assert {row["question_id"] for row in draws["rows"]} == {"slope", "tight_tail"}
    output = export_output_data(view, output_dir=tmp_path / "bootstrap-output", figures=False, include_html=False)
    with (output / "tables" / (draws["id"] + ".csv")).open(encoding="utf-8", newline="") as stream:
        saved_draws = list(csv.DictReader(stream))
    assert [float(row["value"]) for row in saved_draws if row["question_id"] == "slope"] == [draw["quantities"]["slope"] for draw in item["draws"]]
    assert "plug-in潜在設計を固定" in (output / "README.txt").read_text(encoding="utf-8")
    assert read_replicate_result(result) == data
    result_path, manifest_path = result / "result.json", result / "manifest.json"
    result_bytes, manifest_bytes = result_path.read_bytes(), manifest_path.read_bytes()
    try:
        forged, manifest = read_json(result_path), read_json(manifest_path)
        question = forged["results"][0]["questions"][0]
        question["numerical_endpoints"] = [ordered[3], ordered[16]]
        write_json(result_path, forged)
        manifest["files"]["result.json"] = digest(result_path)
        write_json(manifest_path, manifest)
        with pytest.raises(ValueError, match="endpoints disagree.*scheduled draws"):
            read_replicate_result(result)
    finally:
        result_path.write_bytes(result_bytes)
        manifest_path.write_bytes(manifest_bytes)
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
    fitted = data["real_fits"][item["candidate_id"]]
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
    assert "Estimated covariance is outside the known-covariance profile" in read_json(profile / "result.json")["results"][0]["reason"]
    bootstrap = evaluate_equations(study, eiv_request(study, 'interval', method='bootstrap', **dict(questions=[dict(id="slope", range=[0, 4])], draws=10, seed=19, tolerance=1e-5)), run_dir=tmp_path / "too-few-draws")
    item = read_json(bootstrap / "result.json")["results"][0]
    [question] = item["questions"]
    assert question["status"] == "unavailable" and "percentile tails" in question["reason"]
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


def test_imported_exact_response_constrains_nonlinear_eiv_and_profile(tmp_path, monkeypatch):
    from scipy.stats import chi2

    from ml_platform_symbolic import compare_equations, export_result, load_result
    from ml_platform_symbolic.eiv import read_eiv_fit, solve_eiv

    x = np.arange(1., 9.)
    y = 2 * x*x + 3
    ids = [f"r{i}" for i in range(len(x))]
    table, split = tmp_path / "data.csv", tmp_path / "split.csv"
    pd.DataFrame(dict(sample_id=ids, x=x, y=y)).to_csv(table, index=False)
    pd.DataFrame(dict(sample_id=ids, partition=["train"] * 4 + ["selection"] * 2 + ["final"] * 2)).to_csv(split, index=False)
    noise = {"kind": "gaussian_eiv", "columns": ["y"], "units": {"y": "1"},
             "covariance": {"kind": "known", "values": [[.01]]}}
    problem = {"data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y", "units": {"x": "1", "y": "1"}},
               "split": {"file": str(split)}, "search": {"engines": []}, "observation_model": {
                   "target_meaning": "latent_relation_response", "errors": noise, "assumptions": "Independent Gaussian target errors",
               }}

    def declaration(enforcement, value):
        return {"required_responses": {"points": [{"x": 0.}], "bounds": [value, value], "enforcement": enforcement}}

    parameter = {"value": 1., "unit": "1", "trainable": True, "bounds": [-20., 20.]}
    manual = {"manual": {"id": "quadratic", "expression": "a*x*x+b", "parameters": {"a": parameter, "b": parameter}}}
    original = create_study({"problem": {**problem, "requirements": declaration("hard", 0.)}, "parameter_target": "latent_relation",
                             "sources": [manual]}, run_dir=tmp_path / "original")
    comparison = compare_equations(original, pair_ids=[], run_dir=tmp_path / "comparison")
    bundle = export_result(comparison, subjects={"quadratic": "quadratic@manual"}, figures=False, run_dir=tmp_path / "bundle")
    imports = load_result(bundle)["sources"]
    receiver = {**problem, "data": {**problem["data"], "domain": {"x": [1., 8.]}}}
    study = create_study({"problem": receiver, "sources": imports, "parameter_target": "latent_relation"}, run_dir=tmp_path / "receiver")
    [record] = load_study(study)[1]
    identifier = record["id"]
    fit = fit_hypotheses(study, run_dir=tmp_path / "target-only-fit", ids=[identifier], estimator="eiv")
    saved = read_eiv_fit(fit / "fit_0.json")
    slope = x[:4]**2
    expected = slope @ y[:4] / (slope @ slope)
    params = saved["equation"]["parameters"]
    assert params["a"]["value"] == pytest.approx(expected, abs=1e-6) and params["b"]["value"] == 0.
    assert saved["fit_response"]["checks"] == {"hard": True}
    quantities = {"slope": {"unit": "1", "definition": {"expression": "a"}}}
    confidence = .9
    inference = {"slope": conditional_request("slope", confidence_level=confidence,
                  observation_model={"family": "gaussian_eiv", "errors": noise}, scope={"extent": "local_numerical"})}
    profile = evaluate_equations(study, interval_request(quantities, inference, [{"id": "slope", "range": [2., 3.]}],
                                 ids=[identifier], max_evaluations=20000, tolerance=1e-5), run_dir=tmp_path / "profile")
    [item] = read_evaluation_result(profile)["results"]
    [answer] = item["questions"]
    radius = np.sqrt(chi2.ppf(confidence, 1) * .01 / (slope @ slope))
    assert answer["status"] == "undetermined" and answer["endpoints"] is None
    np.testing.assert_allclose(answer["numerical_endpoints"], [expected - radius, expected + radius], atol=2e-5, rtol=0)
    assert all(parameters[1] == 0. for parameters in item["native"]["profiles"][0]["parameters"] if parameters is not None)

    mixed = create_study({"problem": {**problem, "requirements": declaration("soft", 1.)}, "sources": imports,
                          "parameter_target": "latent_relation"}, run_dir=tmp_path / "mixed")
    context, [model], _, arrays = load_study(mixed)
    mixed_fit = fit_hypotheses(mixed, run_dir=tmp_path / "soft-hard", ids=[identifier], estimator="eiv")
    penalized = read_eiv_fit(mixed_fit / "fit_0.json")
    assert penalized["fit_response"]["checks"] == {"hard": True, "soft": False}
    assert penalized["eiv"]["objective"] > penalized["eiv"]["measurement_nll"]

    def unexpected_solver(*args, **kwargs):
        raise AssertionError("Penalized fit reached a likelihood optimizer")

    monkeypatch.setattr("ml_platform_symbolic.fitting.sparse_minimum", unexpected_solver)
    with pytest.raises(ValueError, match="Soft response penalties are not an observation likelihood"):
        solve_eiv(model, context, arrays, likelihood_only=True)


def test_eiv_output_support_does_not_depend_on_the_latent_start(tmp_path):
    from ml_platform_symbolic.eiv import read_eiv_fit

    x = np.array([.9, .82, .8, .7, .65, .62, .7, .5])
    y = np.array([.1, .2, .25, .3, .65, .62, .7, .5])
    ids = [f"r{i}" for i in range(len(x))]
    table, split = tmp_path / "table.csv", tmp_path / "split.csv"
    pd.DataFrame(dict(sample_id=ids, x=x, y=y)).to_csv(table, index=False)
    pd.DataFrame(dict(sample_id=ids, partition=["train"] * 4 + ["selection"] * 2 + ["final"] * 2)).to_csv(split, index=False)
    problem = dict(data=dict(local_path=str(table), feature_columns=["x"], target_column="y", units={"x": "1", "y": "1"},
                             domain={"x": [0, 2], "y": [0, 1]}), split=dict(file=str(split)), search=dict(engines=[]),
                   observation_model=dict(target_meaning="latent_relation_response", assumptions="Independent Gaussian errors",
                                          errors=dict(kind="gaussian_eiv", columns=["x", "y"], units={"x": "1", "y": "1"},
                                                      covariance=dict(kind="known", values=[[.04, 0], [0, .04]]))))
    study = create_study(dict(problem=problem, parameter_target="latent_relation",
                             sources=[{"manual": {"id": "line", "expression": "x"}}]), run_dir=tmp_path / "study")
    fits = []
    for index, start in enumerate((.5, 1.5)):
        output = fit_hypotheses(study, run_dir=tmp_path / f"fit{index}", ids=["line@manual"], estimator="eiv",
                                options={"initial_latent": [[start]] * 4, "tolerance": 1e-6})
        fits.append(read_eiv_fit(output / "fit_0.json")["eiv"])
    expected = (x[:4] + y[:4]) / 2
    assert fits[0]["real_problem_sha256"] == fits[1]["real_problem_sha256"]
    assert fits[0]["solver"]["initial_state"] != fits[1]["solver"]["initial_state"]
    assert fits[1]["real_problem"]["target_bounds"] == [0, 1]
    for evidence in fits:
        np.testing.assert_allclose(np.asarray(evidence["latent_X"])[:, 0], expected, rtol=0, atol=1e-5)
        np.testing.assert_allclose(evidence["prediction"], expected, rtol=0, atol=1e-5)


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
    assert not arrays["c0_train_valid"][0]
    np.testing.assert_array_equal(arrays["c0_train_valid"], arrays["train_input_observation_valid"])
    assert rows[0]["metrics"]["train"]["rmse"] is None
    np.testing.assert_allclose(arrays["train_source_X"], observed[:4], rtol=0, atol=2e-16)
    with pytest.raises(ValueError, match="projection"):
        fit_hypotheses(study, run_dir=directory / "ordinary-fit", ids=["composition@manual"])
    from ml_platform_symbolic import prepare_problem, run_discovery
    from ml_platform_symbolic.input_review import review_prepared

    problem["search"] = {"engines": ["linear"], "allow_partial_engines": True}
    prepared = prepare_problem(problem, run_dir=directory / "prepare-discovery")
    review = review_prepared(prepared)
    assert review["status"] == "blocked"
    assert "3 frozen Train measurements" in review["attempts"]["linear/42"]["declared_input_issues"][0]["reason"]
    attempt = run_discovery(prepared, "linear", 42, directory / "discovery")
    summary = read_json(attempt["summary"])
    assert summary["status"] == "unsupported" and summary["native_execution_status"] == "not_started"
    assert not (directory / "discovery/worker.log").exists()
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
    measured = read_measurement_result(result)
    rows = measured["results"]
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
        assert measured["real_fits"][item["candidate_id"]]["solver"]["termination"] == "No independent optimization coordinates"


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
    assert np.asarray(pa["statistical_support"]["components"]) == pytest.approx(
        1e6*np.asarray(mpa["statistical_support"]["components"]), abs=1e-10)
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


@pytest.mark.parametrize("kind,method", [("interval", "bootstrap"), ("interval", "profile"), ("measurement", None)])
def test_public_startup_timeout_keeps_complete_schedule_and_readonly_outputs(tmp_path, kind, method):
    from ml_platform_symbolic import export_outputs
    from ml_platform_symbolic.equation_evaluation.backends.replicate_uncertainty import read_replicate_result
    from ml_platform_symbolic.measurement_design import read_measurement_result

    protocol = dict(columns=["y"], units={"y": "1"}, covariance=dict(kind="known", values=[[.01]]))
    request = {"finite": dict(kind="rival_refit", ids=["line@manual", "quadratic@manual"],
                               points=[dict(id=name, at={"x": x}, cost=dict(value=1, unit="measurement")) for name, x in (("one", 1), ("two", 2))],
                               input_units={"x": "1"}, protocol=protocol)}
    study = eiv_study(tmp_path / "startup-data", replicates=method != "profile", questions=True, measurement_requests=request, question_confidence=.8)
    options = dict(max_wall_seconds=1e-9)
    if kind == "interval":
        options.update(questions=[dict(id="slope", range=[0, 4])])
        if method == "bootstrap":
            options.update(draws=10, seed=1)
    result = evaluate_equations(study, eiv_request(study, kind, method=method, **options), run_dir=tmp_path / "startup-timeout")
    saved = (read_replicate_result(result) if method == "bootstrap" else read_evaluation_result(result)
             if method == "profile" else read_measurement_result(result))
    if kind == "interval":
        assert [item["id"] for item in saved["results"]] == ["line@manual", "quadratic@manual"]
        assert all(item["questions"][0]["question_id"] == "slope" and item["questions"][0]["execution_status"] == "not_started"
                   for item in saved["results"])
        if method == "bootstrap":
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
    function = quantity_function(dict(definition={"expression": "a"}, X=[], ast={"param": "a"},
                                      coordinate_conversion=dict(scale="1/1000000", offset="0", basis="exact")), {})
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
    plan = {"prepared_run": context["prepared"]["run"],
            "sources": [*sources, {"relation": str(relation), "candidate_id": "relation"}]}

    def frozen_audit(directory, study_plan):
        study = create_study(study_plan, run_dir=directory / "study")
        ids = [record["id"] for record in load_study(study)[1]]
        comparison = compare_equations(study, run_dir=directory / "comparison", pair_ids=ids)
        choice = choose_hypothesis(comparison, audit_ids=ids, reason="Fixed observations and subjects, no adoption",
                                   run_dir=directory / "choice")
        return study, choice

    threshold = frozen_audit(tmp_path / "threshold", {**plan, "engineering_tolerance": {"metric": "rmse", "value": .5, "unit": "1"}})
    rejected = tmp_path / "unavailable-final"
    with pytest.raises(ValueError, match="No frozen predictor is valid"):
        audit_hypotheses(*threshold, run_dir=rejected)
    assert not rejected.exists()
    descriptive = frozen_audit(tmp_path / "descriptive", plan)
    external = frame.iloc[-2:].copy()
    external["sample_id"] = ["new1", "new2"]
    external.loc[external.index[-1], ["w", "y"]] = [.25, -.1]  # A valid input with noisy target outside the latent target domain.
    external.to_csv(tmp_path / "external.csv", index=False)
    request = write_json(tmp_path / "external.json", {"table": "external.csv", "source": "Independent Gaussian measurements",
        "units": {name: "1" for name in ("x", "z", "w", "y")}, "history": "known_exposed"})
    for name, fixed, options, expected in (
        ("final", descriptive, {}, [False, False]),
        ("external", threshold, {"external": request}, [False, True]),
    ):
        audit = audit_hypotheses(*fixed, run_dir=tmp_path / name, **options)
        saved = read_json(audit / "audit.json")
        with np.load(audit / "predictions.npz", allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["input_observation_valid"], expected)
            np.testing.assert_array_equal(arrays["c0_valid"], expected)
            assert np.isfinite(arrays["c0_prediction"]).all()  # The projection is numerically usable, but does not authorize the source rows.
            np.testing.assert_array_equal(arrays["public_inputs"], measured[-2:] if name == "final" else external[["x", "z", "w"]].to_numpy())
        assert saved["results"][0]["target_metrics"]["rmse"] is None
        assert saved["results"][0]["prediction_support"]["established"] is (False if name == "external" else None)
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
