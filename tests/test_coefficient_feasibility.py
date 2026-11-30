"""Coefficient acceptance and regular equality directions share the declared family."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import create_study, evaluate_equations, fit_hypotheses
from ml_platform_symbolic.data import read_json, write_json
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.equation_evaluation.numerical import local_parameter_evidence
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.fitting import constrained_minimum, fit_coefficients
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction
from ml_platform_symbolic.parameters import (
    free_parameter_bounds,
    free_parameter_names,
    normalization_groups,
    normalization_residuals,
    parameter_table,
    parameter_tangent,
    validate_coefficient_values,
    with_parameters,
)
from ml_platform_symbolic.question_results import conditional_request
from problem_fixtures import interval_request

VARIABLES = [{"id": "x", "column": "x", "unit": "1"}]
TARGET = {"column": "y", "unit": "1"}


def test_normalization_origin_is_descriptive_and_never_changes_the_radius():
    source = equation(a={"value": 3., "normalization_norm": 5.},
                      b={"value": 4., "normalization_norm": 5.})
    changed = deepcopy(source)
    changed["parameters"]["a"]["origin"] = "native_normalized_denominator_coordinate"
    changed["parameters"]["b"]["origin"] = "native_reduction_inactive_zero"
    assert normalization_groups(source) == normalization_groups(changed)
    assert validate_coefficient_values(changed)["circle"]["relative_norm"] == 1.


def test_measurement_information_uses_regular_coefficient_directions_after_nuisance_projection():
    from ml_platform_symbolic.measurement_design import _feasible_information

    record = {"equation": equation()}
    before = np.diag([2., 3.])
    added = np.array([[1., 2.]])
    evidence = _feasible_information(record, ["a", "b"], np.ones(2), before, added, (0., 0.))
    assert evidence["status"] == "computed" and evidence["dimension"] == 1
    basis = np.asarray(evidence["basis"])
    np.testing.assert_allclose(np.array([[.6, .8]]) @ basis, 0., atol=1e-15)
    np.testing.assert_allclose(evidence["before"]["matrix"], basis.T @ (before.T @ before) @ basis)
    np.testing.assert_allclose(evidence["after"]["matrix"], basis.T @ (before.T @ before + added.T @ added) @ basis)
    assert _feasible_information(record, ["a", "b"], np.ones(2), before, added, (0., 0.),
                                 extra_constraints=True)["status"] == "unavailable"
    at_bound = {"equation": equation(a={"bounds": [.6, 2.]})}
    withheld = _feasible_information(at_bound, ["a", "b"], np.ones(2), before, added, (0., 0.))
    assert withheld["status"] == "unavailable" and "cone" in withheld["reason"]


def test_public_measurement_quantity_proxy_preserves_normalized_family_and_saved_basis(tmp_path):
    from ml_platform_symbolic.measurement_design import read_measurement_result
    from test_eiv import eiv_request, eiv_study

    request = {"information": dict(kind="parameter_information", ids=["line@manual"], quantity_ids=["slope"],
        points=[dict(id="next", at={"x": 5.}, cost=dict(value=1., unit="measurement"))], input_units={"x": "1"},
        protocol=dict(columns=["y"], units={"y": "1"}, covariance=dict(kind="known", values=[[.01]])))}
    changes = {name: {"value": value, "normalization_group": "circle", "normalization_norm": 1.}
               for name, value in (("a", .6), ("b", .8))}
    study = eiv_study(tmp_path / "measurements", covariance=dict(kind="known", values=[[.01]]),
        target_only=True, measurement_requests=request, parameter_overrides=changes,
        quantity_expressions={"slope": "a"}, infer_quantities=False)
    run = evaluate_equations(study, eiv_request(study, 'measurement', **dict(max_wall_seconds=60, max_evaluations=20000, tolerance=1e-6)), run_dir=tmp_path / "information")
    data = read_measurement_result(run)
    row = data["results"][0]
    assert row["outcome"] == "ok", row
    saved = data["real_fits"][row["candidate_id"]]
    assert saved["normalization_validation"]["circle"]["independently_verified"]
    evidence = row["feasible_directions"]
    assert evidence["status"] == "computed", evidence
    basis = np.asarray(evidence["basis"])
    scales = np.diag(row["parameter_scales"])
    theta = np.array([saved["normalization_groups"]["circle"]["norm"]])
    assert theta[0] == 1.
    x = np.asarray(saved["latent_X"])[:, 0]
    design = np.column_stack([x, np.ones(len(x))]) @ scales
    expected = basis.T @ (design.T @ design / .01) @ basis
    np.testing.assert_allclose(evidence["before"]["matrix"], expected, rtol=1e-7, atol=1e-7)
    q = row["quantities"][0]
    gradient = np.array([row["parameter_scales"][0], 0.]) @ basis
    assert q["feasible"]["before"]["variance_proxy"] == pytest.approx(float(gradient @ np.linalg.solve(expected, gradient)), rel=1e-7)


def equation(text="a*x+b", **changes):
    parameters = {name: dict(value=value, trainable=True, unit="1", origin="user-declared",
                             normalization_group="circle", normalization_norm=1.)
                  for name, value in (("a", .6), ("b", .8))}
    for name, fields in changes.items():
        parameters.setdefault(name, {}).update(fields)
    return parse_expression(text, VARIABLES, trainable=False, parameters=parameters)


def public_study(tmp_path, **study_options):
    x = np.tile([-1., 1.], 6)
    frame = pd.DataFrame(dict(sample_id=[f"norm-{i}" for i in range(12)], x=x, y=2*x+1))
    frame.to_csv(tmp_path / "observations.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"]*8+["selection"]*4).to_csv(tmp_path / "split.csv", index=False)
    problem = dict(data=dict(local_path=str(tmp_path / "observations.csv"), feature_columns=["x"],
                             target_column="y", units={"x": "1", "y": "1"}),
                   split=dict(file=str(tmp_path / "split.csv")), search=dict(engines=[]),
                   evaluation=dict(mode="exploratory"))
    return create_study(dict(problem=problem, **study_options, sources=[{"manual": {
        "id": "line", "expression": "a*x+b", "parameters": equation()["parameters"],
    }}]),
                        run_dir=tmp_path / "study")


def test_public_norm_fit_matches_circle_oracle_and_reloads(tmp_path):
    study = public_study(tmp_path)
    context, records, _, _ = load_study(study)
    original = deepcopy(records)
    fitted = fit_hypotheses(study, ids=["line@manual"], run_dir=tmp_path / "fit")
    saved = read_json(fitted / "fit_0.json")
    theta = [saved["equation"]["parameters"][name]["value"] for name in ("a", "b")]
    # For balanced x=-1,+1 the squared loss is an isotropic distance to (2,1).
    np.testing.assert_allclose(theta, np.array([2., 1.])/np.sqrt(5), atol=2e-6)
    assert np.hypot(*theta) == pytest.approx(1., rel=1e-10, abs=0)
    assert saved["coefficient_validation"]["circle"]["independently_verified"]
    imported = create_study(dict(prepared_run=context["prepared"]["run"], sources=[{"derived": str(fitted / "fit_0.json")}]),
                            run_dir=tmp_path / "import")
    metadata, variants, _, _ = load_study(imported)
    predictor = Prediction(variants[0], metadata)
    destination = save_prediction(tmp_path / "prediction.json", predictor)
    points = pd.DataFrame({"x": [-1., 0., 1.]})
    np.testing.assert_array_equal(load_prediction(destination).predict(points), predictor.predict(points))
    assert load_study(study)[1] == original


def test_public_prediction_acceptance_rejects_infeasible_states_but_not_numeric_trials(tmp_path):
    from ml_platform_symbolic.eiv import trial_record
    from ml_platform_symbolic.hypotheses import evaluate_prediction

    source = Prediction.bind(dict(id="circle", kind="explicit", equation=equation()),
                             dict(variables=VARIABLES, target=TARGET, feature_ranges=[[-1, 1]]))
    trial = trial_record(source.record, ["a", "b"], [1.2, 1.6])
    values, valid = evaluate_prediction(trial, np.array([[-1.], [0.], [1.]]))
    assert valid.all()
    np.testing.assert_allclose(values, [.4, 1.6, 2.8])
    with pytest.raises(ValueError, match="normalization"):
        Prediction.bind(dict(id="invalid", kind="explicit", equation=trial["equation"]), source.schema)
    with pytest.raises(ValueError, match="normalization"):
        Prediction(trial, {})
    with pytest.raises(ValueError, match="normalization"):
        save_prediction(tmp_path / "bad.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": trial["equation"]}, source.schema, {}))
    invalid = write_json(tmp_path / "invalid.json", {
        "schema_version": 3, "kind": "evaluated_prediction", "record": trial, "metadata": {},
    })
    with pytest.raises(ValueError, match="normalization"):
        load_prediction(invalid)
    # Saving also verifies a mutable record even after its subject hash was rebound.
    source.record.update(trial)
    with pytest.raises(ValueError, match="normalization"):
        save_prediction(tmp_path / "bad-prediction.json", source)
    assert not (tmp_path / "bad.json").exists() and not (tmp_path / "bad-prediction.json").exists()


def test_response_fit_does_not_treat_comparison_weights_as_fit_weights(synthetic_problem, tmp_path, monkeypatch):
    from ml_platform_symbolic.estimation import compile_fit_response
    from test_likelihood_conditions import problem

    context, records, _, arrays = problem(synthetic_problem, tmp_path, monkeypatch)
    expected = compile_fit_response(records[0], context, arrays, context["variables"], context["target"])
    arrays = {**arrays, "train_weights": np.linspace(.1, 2., len(arrays["train_y"]))}
    actual = compile_fit_response(records[0], context, arrays, context["variables"], context["target"])
    assert actual == expected


def test_named_fit_reader_rejects_infeasible_saved_normalization(tmp_path):
    study = public_study(tmp_path)
    context, _, _, _ = load_study(study)
    fitted = fit_hypotheses(study, ids=["line@manual"], run_dir=tmp_path / "fit")
    saved = read_json(fitted / "fit_0.json")
    saved["equation"]["parameters"]["a"]["value"] = 2.
    changed = write_json(tmp_path / "infeasible-fit.json", saved)
    with pytest.raises(ValueError, match="normalization"):
        create_study(dict(prepared_run=context["prepared"]["run"], sources=[{"derived": str(changed)}]),
                     run_dir=tmp_path / "reject")


def test_closed_form_deming_rejects_a_constrained_family_before_fitting(tmp_path):
    study = public_study(tmp_path)
    with pytest.raises(ValueError, match="Closed-form linear Deming.*normalizations"):
        fit_hypotheses(study, ids=["line@manual"], estimator="linear_deming", run_dir=tmp_path / "deming",
                       options={"feature": "x", "slope": "a", "intercept": "b"})
    assert not (tmp_path / "deming").exists()


def test_public_profile_keeps_circle_and_matches_independent_profile(tmp_path):
    from scipy.optimize import brentq

    study = public_study(tmp_path)
    quantities = {"slope": {"definition": {"expression": "a"}, "unit": "1"}}
    inference = {"slope_interval": conditional_request("slope", confidence_level=.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": .1, "unit": "1"},
        scope={"extent": "local_numerical"})}
    result = evaluate_equations(study, interval_request(quantities, inference,
        [{"id": "slope_interval", "range": [.5, .999], "scan_tolerance": 1e-7}], maxiters=2000, max_wall_seconds=90),
        run_dir=tmp_path / "profile")
    item = read_json(result / "result.json")["results"][0]
    assert item["outcome"] == "ok", item
    [question] = item["questions"]
    assert question["status"] == "established", item
    center = 2/np.sqrt(5)
    def nll(a):
        return 8/(2*.1**2)*((a-2)**2+(np.sqrt(1-a*a)-1)**2)
    increment = 1.920729410347062
    expected = [brentq(lambda a: nll(a)-nll(center)-increment, .5, center),
                brentq(lambda a: nll(a)-nll(center)-increment, center, .999)]
    np.testing.assert_allclose(question["endpoints"], expected, atol=2e-6)
    saved = read_json(result / item["fit_artifact"])
    validate_coefficient_values(saved["equation"])
    assert saved["coefficient_validation"]["circle"]["independently_verified"]
    curves = item["native"]["profiles"] + item["native"]["quantities"]
    for curve in curves:
        for theta in curve["parameters"]:
            if theta is not None:
                assert np.hypot(*theta) == pytest.approx(1., rel=1e-10, abs=0)


def test_trials_and_acceptance_are_separate():
    original = equation()
    trial = with_parameters(original, ["a"], [2.])
    assert normalization_residuals(trial)[0] > 0
    with pytest.raises(ValueError, match="normalization"):
        validate_coefficient_values(trial)
    assert validate_coefficient_values(original)["circle"]["relative_norm"] == 1.
    assert original["parameters"]["a"]["value"] == .6


def test_norm_keeps_fixed_values_alias_bounds_and_unused_coupled_coordinates():
    fixed = equation("a*x+alias", b={"trainable": False},
                     alias=dict(value=.8, trainable=False, tied_to="b", unit="1", bounds=[.5, 1.]))
    x = np.tile([-1., 1.], 4)[:, None]
    fitted = fit_coefficients(fixed, x, 2*x[:, 0]+.8, VARIABLES)
    assert fitted["parameters"]["a"]["value"] == pytest.approx(.6, abs=1e-8)
    assert fitted["parameters"]["b"]["value"] == fitted["parameters"]["alias"]["value"] == .8
    coupled = equation("b*x")
    assert free_parameter_names(coupled) == ["a", "b"]
    table = {row["name"]: row for row in parameter_table(coupled)}
    assert not table["a"]["referenced_in_value"] and table["a"]["referenced_in_feasible_set"] and table["a"]["numeric_free"]
    fitted = fit_coefficients(coupled, x, .5*x[:, 0], VARIABLES)
    assert fitted["parameters"]["b"]["value"] == pytest.approx(.5, abs=2e-6)
    assert abs(fitted["parameters"]["a"]["value"]) == pytest.approx(np.sqrt(.75), abs=2e-6)


def test_fixed_invalid_norm_and_inconsistent_shared_values_are_rejected():
    fixed = equation(a={"trainable": False}, b={"value": .9, "trainable": False})
    with pytest.raises(ValueError, match="normalization"):
        fit_coefficients(fixed, np.array([[1.], [2.]]), np.array([1., 2.]), VARIABLES)
    shared = equation("a*x+alias", alias=dict(value=.6, trainable=False, unit="1", tied_to="a"))
    shared["parameters"]["alias"]["value"] = .4
    with pytest.raises(ValueError, match="shared"):
        validate_coefficient_values(shared)


def test_known_fixed_root_bounds_cover_alias_chains_even_when_only_other_roots_are_requested():
    parameters = {
        "a": dict(value=2., trainable=False, unit="1", bounds=[0, 3]),
        "middle": dict(trainable=False, tied_to="a", unit="1", bounds=[1, 3]),
        "alias": dict(trainable=False, tied_to="middle", unit="1", bounds=[0, 1]),
        "b": dict(trainable=True, unit="1", bounds=[0, 1]),
    }
    source = {"parameters": parameters}
    with pytest.raises(ValueError, match=r"a=2.0.*alias.*\[0, 1\]"):
        free_parameter_bounds(source, ["b"])
    parameters["alias"]["bounds"] = [1, 3]
    assert free_parameter_bounds(source, ["b"]) == [[0, 1]]
    parameters["a"].pop("value")
    assert free_parameter_bounds(source, ["b"]) == [[0, 1]], "An unvalued fixed root is not guessed or refuted"


def test_free_bound_resolution_does_not_validate_trainable_trial_values_or_normalization():
    source = {"parameters": {
        "a": dict(value=2., trainable=True, unit="1", bounds=[0, 3],
                  normalization_group="circle", normalization_norm=1.),
        "alias": dict(trainable=False, tied_to="a", unit="1", bounds=[0, 1]),
        "b": dict(trainable=True, unit="1", bounds=[0, 1]),
    }}
    assert free_parameter_bounds(source, ["a", "b"]) == [[0, 1], [0, 1]]
    assert free_parameter_bounds(source, ["b"]) == [[0, 1]]


def test_regular_scaled_tangent_matches_analytic_nullspace():
    eq = equation()
    scales = np.array([2., 3.])
    result = parameter_tangent(eq, ["a", "b"], scales)
    assert result["status"] == "computed" and result["dimension"] == 1
    basis = np.asarray(result["basis"])
    np.testing.assert_allclose(np.array([[2*.6, 2*.8]]) @ np.diag(scales) @ basis, 0., atol=1e-14)
    np.testing.assert_allclose(basis.T @ basis, np.eye(1), atol=1e-14)


def test_feasible_sensitivity_distinguishes_observed_information_and_declared_norm():
    eq = equation("(a*a+b*b)*x")
    record = Prediction.bind(dict(id="circle", kind="explicit", equation=eq), dict(variables=VARIABLES, target=TARGET)).record
    evidence = local_parameter_evidence(record, np.arange(1., 8.)[:, None], VARIABLES, TARGET)
    assert evidence["status"] == "computed" and evidence["rank"] == 1
    feasible = evidence["feasible_directions"]
    assert feasible["status"] == "computed", feasible
    assert feasible["tangent_dimension"] == 1 and feasible["rank"] == 0 and feasible["nullity"] == 1
    assert "not a CI" in feasible["meaning"]
    np.testing.assert_allclose(feasible["jacobian"], 0., atol=1e-8)


def test_active_bound_and_nonregular_equalities_do_not_claim_two_sided_identification():
    active = equation(a={"bounds": [.6, 1.]})
    result = parameter_tangent(active, ["a", "b"], [1., 1.])
    assert result["status"] == "unavailable" and "tangent-cone" in result["reason"]
    # a=0 is an isolated nonregular direction when the fixed b already exhausts the norm.
    nonregular = equation(a={"value": 0.}, b={"value": 1., "trainable": False})
    result = parameter_tangent(nonregular, ["a"], [1.])
    assert result["status"] == "unavailable" and "Nonregular" in result["reason"]


def test_equality_roundoff_tolerance_does_not_relax_inequalities():
    diagnostic = {}
    result = constrained_minimum(lambda z: float((z[0]-2)**2), np.array([1.]), (np.array([0.]), np.array([3.])),
                                 lambda z: np.array([z[0]-1, z[0]]), [0., 0.], [0., 1.], max_evaluations=100,
                                 equality_tolerance=[1e-10, 0.], diagnostics=diagnostic)
    assert result[0] <= 1. and abs(result[0]-1.) <= 1e-10
    with pytest.raises(ValueError, match="only.*equality"):
        constrained_minimum(lambda z: z[0]**2, np.array([1.]), ([0.], [2.]), lambda z: z,
                            [0.], [2.], max_evaluations=10, equality_tolerance=1e-3)
