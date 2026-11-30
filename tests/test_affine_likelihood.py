"""Full coefficient-domain evidence has explicit structural and numerical conditions."""
from copy import deepcopy

import numpy as np
import pytest
from scipy.stats import chi2
from ml_platform_symbolic.equation_evaluation.backends.likelihood import affine_intervals, profile_likelihood
from ml_platform_symbolic.question_results import conditional_request, question_signature, resolve_questions
from test_constrained_likelihood import job, quantity


def projected(request):
    request["sigma"] = request["likelihood"]["sigma"]
    native = profile_likelihood(request)
    assert native["outcome"] == "ok", native
    affine_intervals(request, native)
    return native


def test_nonlinear_input_bases_have_analytic_full_domain_intervals():
    x = np.linspace(.5, 2, 24)
    parameters = {n: {"value": v, "unit": "1", "trainable": True, "bounds": [-5, 5]}
                  for n, v in (("a", 1.), ("b", .5))}
    request = job("a*x0*x0+b*exp(-x0)", parameters, x=x, y=2*x*x+np.exp(-x))
    request["quantities"] = [quantity(request, "sum", {"op": "add", "args": [{"param": "a"}, {"param": "b"}]}, (-10, 10))]
    native = projected(request)
    profile = native["quantities"][0]
    matrix = np.c_[x*x, np.exp(-x)]/.2
    expected = np.sqrt(chi2.ppf(.95, 2)*np.ones(2)@np.linalg.inv(matrix.T@matrix)@np.ones(2))
    certificate = profile["affine_interval"]
    assert certificate["rounding_enclosure"]["confidence_degrees_of_freedom"] == 2
    endpoints = certificate["certified_endpoints"]
    np.testing.assert_allclose([endpoints["left"], endpoints["right"]], [3-expected, 3+expected], atol=1e-7)
    assert max(c["gap_upper_bound"] for c in profile["affine_interval"]["certificates"].values()) <= 1e-6


def test_active_response_boundary_keeps_native_optimum_and_separate_outer_bound():
    compiled = {"points": [[1.]], "terms": [{"indices": [0], "coefficients": [1.],
                "lower": 0., "upper": None, "scale": 1.}], "data_scale": 1.}
    request = job(y=-np.linspace(.5, 2, 24), compiled=compiled)
    request["quantities"] = [quantity(request)]
    native = projected(request)
    profile = native["quantities"][0]
    interval = profile["affine_interval"]
    assert native["optimum"][0] == pytest.approx(0, abs=1e-12)
    assert interval["native_endpoints"]["left"] == pytest.approx(0, abs=1e-12)
    assert interval["endpoint_kinds"]["left"] == "enclosure_witness"
    assert interval["rounding_enclosure"]["status"] == "bounded_original_float"
    assert interval["certificates"]["left"]["gap_upper_bound"] < 1e-6
    assert interval["certified_endpoints"]["left"] <= 0
    assert "affine_optimum" not in native


@pytest.mark.parametrize("center", [-.8, .8])
@pytest.mark.parametrize("conversion", [1., 1000.])
def test_box_truncation_has_tight_dual_and_preserves_the_exact_quantity_bound(center, conversion):
    x = np.linspace(.5, 2., 18)[:12]
    parameters = {"a": {"value": center, "unit": "1", "trainable": True, "bounds": [-1., 1.]}}
    request = job(parameters=parameters, x=x, y=center*x)
    request["likelihood"]["sigma"] = .5
    request["sigma"] = .5
    definition = quantity(request, "coefficient", {"param": "a"}, (-conversion, conversion))
    definition["coordinate_conversion"]["scale"] = conversion
    request["quantities"] = [definition]
    original = deepcopy(request)
    native = projected(request)
    interval = native["quantities"][0]["affine_interval"]
    radius = np.sqrt(2*request["threshold_increment"]*.5**2/(x@x))
    expected = conversion*np.array([max(-1., center-radius), min(1., center+radius)])
    actual = [interval["certified_endpoints"][side] for side in ("left", "right")]
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)
    assert interval["certified_endpoints"]["left" if center < 0 else "right"] == (-conversion if center < 0 else conversion)
    assert max(c["gap_upper_bound"] for c in interval["certificates"].values()) <= 1e-6
    assert native["optimum"][0] == pytest.approx(center, abs=1e-8)
    assert request == original


@pytest.mark.parametrize("bounds", [[-5, 5], [None, None]])
def test_full_interval_for_identified_sum_with_ambiguous_individual_coefficients(bounds):
    parameters = {n: {"value": 1., "unit": "1", "trainable": True, "bounds": bounds} for n in ("a", "b")}
    request = job("(a+b)*x0", parameters)
    request["quantities"] = [quantity(request, "sum", {"op": "add", "args": [{"param": "a"}, {"param": "b"}]}, (-10, 10)),
                             quantity(request, "a", limits=(-10, 10))]
    native = projected(request)
    profile = native["quantities"][0]
    individual = native["quantities"][1]
    assert "affine_interval" not in individual
    assert "not identified by the observed design" in individual["affine_interval_unavailable"]
    expected = np.sqrt(2*request["threshold_increment"]*.2**2/np.sum(np.asarray(request["X"])**2))
    endpoints = profile["affine_interval"]["native_endpoints"]
    np.testing.assert_allclose([endpoints["left"], endpoints["right"]], [2-expected, 2+expected], atol=1e-7)
    assert profile["affine_interval"]["certified_endpoints"]["left"] <= endpoints["left"]
    assert profile["affine_interval"]["certified_endpoints"]["right"] >= endpoints["right"]


def test_native_parameter_names_do_not_create_cross_structure_quantity_identity():
    from ml_platform_symbolic.hypotheses import Prediction
    from ml_platform_symbolic.question_results import quantity_binding

    first, second = job(), job("a*x0*x0")
    context = {"variables": [{"id": "x0", "column": "x", "unit": "1"}], "target": {"unit": "1"}}
    first_binding = quantity_binding({"equation": first["equation"]}, context, {"expression": "a"})
    assert first_binding != quantity_binding({"equation": second["equation"]}, context, {"expression": "a"})
    second = deepcopy(first)
    second["equation"]["parameters"]["a"]["value"] = 2.
    assert first_binding == quantity_binding({"equation": second["equation"]}, context, {"expression": "a"})
    first_record = Prediction.bind({"id": "first", "kind": "explicit", "equation": first["equation"]}, context).record
    second_record = Prediction.bind({"id": "second", "kind": "explicit", "equation": job("a*x0*x0")["equation"]}, context).record
    assert quantity_binding(first_record, context, {"prediction_at": {"x": 1.}}) == quantity_binding(
        second_record, context, {"prediction_at": {"x": 1.}})


def test_tiny_nonconstant_quantity_is_not_a_zero_width_fixed_quantity():
    request = job(x=np.zeros(24), y=np.zeros(24))
    request["equation"]["parameters"]["a"].update(value=0., bounds=[-1e200, 1e200])
    request.update(lower=[-1e200], upper=[1e200], parameter_scales=[1.])
    request["quantities"] = [quantity(request, "tiny", {"op": "mul", "args": [{"param": "a"}, {"const": 1e-200}]}, (-2, 2))]
    native = {"outcome": "ok", "optimum": [0.], "objective_min": 24*np.log(.2*np.sqrt(2*np.pi)),
              "profiles": [], "quantities": [{"name": "tiny"}]}
    request["sigma"] = .2
    affine_intervals(request, native)
    profile = native["quantities"][0]
    interval = profile.get("affine_interval", {})
    assert interval.get("endpoint_kinds") != {"left": "fixed_quantity", "right": "fixed_quantity"}
    if "native_endpoints" in interval:
        assert interval["native_endpoints"] != {"left": 0., "right": 0.}


def test_partial_quantity_scaling_underflow_does_not_erase_one_parameter():
    parameters = {"a": {"value": 0., "unit": "1", "trainable": True, "bounds": [-1e-100, 1e-100]},
                  "b": {"value": 0., "unit": "1", "trainable": True, "bounds": [-1, 1]}}
    request = job("(a+b)*x0", parameters, x=np.zeros(24), y=np.zeros(24))
    request.update(sigma=.2, parameter_scales=[1e-200, 1.])
    ast = {"op": "add", "args": [{"op": "mul", "args": [{"param": "a"}, {"const": 1e-200}]}, {"param": "b"}]}
    request["quantities"] = [quantity(request, "mixed", ast, (-2, 2))]
    native = {"outcome": "ok", "optimum": [0., 0.], "objective_min": 24*np.log(.2*np.sqrt(2*np.pi)),
              "profiles": [], "quantities": [{"name": "mixed"}]}
    affine_intervals(request, native)
    assert "affine_interval" not in native["quantities"][0]
    assert "no identifiable affine coefficient direction" in native["affine_interval_unavailable"]


def test_cancellation_keeps_exact_dependence_and_encloses_original_float_variation():
    from ml_platform_symbolic.equation_evaluation.backends.likelihood import _affine_model, _rounding_limits
    from ml_platform_symbolic.expressions import evaluate
    from ml_platform_symbolic.parameters import with_parameters

    parameters = {"a": {"value": 0., "unit": "1", "trainable": True, "bounds": [-100., 100.]}}
    request = job("(a*1e16+a)-a*1e16", parameters, x=np.ones(4), y=np.zeros(4))
    request["likelihood"]["sigma"] = 100.
    request["quantities"] = [quantity(request, "output", request["equation"]["ast"], (-2000., 2000.))]
    original = deepcopy(request["equation"])
    model = _affine_model(original, ["a"], np.ones((4, 1)), [{"id": "x0"}])
    np.testing.assert_array_equal(model["matrix"], np.ones((4, 1)))
    errors, _ = _rounding_limits([model], model["matrix"], model["center"], np.zeros(4), 100., [0.], [[-100., 100.]], 2.)
    for a in (-100., -50., -10., 0., 10., 50., 100.):
        actual = evaluate(with_parameters(original, ["a"], [a]), np.ones((4, 1)), [{"id": "x0"}])
        assert np.all(abs(actual-model["matrix"][:, 0]*a) <= errors[0])
    native = projected(request)
    interval = native["quantities"][0]["affine_interval"]
    assert request["equation"] == original
    assert interval["certified_endpoints"]["left"] < -16
    assert interval["certified_endpoints"]["right"] > 16
    assert interval["rounding_enclosure"]["quantity_error"] > 0
    assert interval["endpoint_kinds"] == {"left": "enclosure_witness", "right": "enclosure_witness"}


def test_true_cancelled_alias_and_fixed_parameters_do_not_become_independent():
    from ml_platform_symbolic.equation_evaluation.backends.likelihood import _affine_model

    parameters = {"a": {"value": 1., "unit": "1", "trainable": True, "bounds": [-5., 5.]},
                  "alias": {"value": 1., "unit": "1", "trainable": False, "tied_to": "a"},
                  "fixed": {"value": 2., "unit": "1", "trainable": False}}
    request = job("(a-alias)*x0+fixed", parameters, y=np.full(24, 2.))
    model = _affine_model(request["equation"], ["a"], np.asarray(request["X"]), [{"id": "x0"}])
    np.testing.assert_array_equal(model["matrix"], np.zeros((24, 1)))
    np.testing.assert_array_equal(model["center"], np.full(24, 2.))


@pytest.mark.parametrize("factor", [1e-9, 1., 1e9])
def test_original_response_units_and_quantity_conversion_have_the_same_outer_interval(factor):
    x = np.linspace(.5, 2, 24)
    parameters = {"a": {"value": factor, "unit": "1", "trainable": True, "bounds": [-5*factor, 5*factor]}}
    compiled = {"points": [[1.]], "terms": [{"indices": [0], "coefficients": [1.],
                "lower": 0., "upper": None, "scale": 17*factor}], "data_scale": factor}
    request = job("a*x0", parameters, x=x, y=2*factor*x, compiled=compiled)
    request["parameter_scales"] = [10*factor]
    request["likelihood"]["sigma"] = .2*factor
    definition = quantity(request, "normalized", {"param": "a"}, (-5, 5))
    definition["coordinate_conversion"] = {"scale": 1/factor, "offset": 0., "basis": "exact"}
    request["quantities"] = [definition]
    native = projected(request)
    interval = native["quantities"][0]["affine_interval"]
    width = np.sqrt(2*request["threshold_increment"]*.2**2/np.sum(x*x))
    actual = [interval["certified_endpoints"][side] for side in ("left", "right")]
    np.testing.assert_allclose(actual, [2-width, 2+width], atol=1e-7)
    assert all(np.isfinite(actual))


def test_tiny_unit_conversion_retains_a_useful_finite_box_enclosure():
    parameters = {"a": {"value": 0., "unit": "1", "trainable": True, "bounds": [-1e200, 1e200]}}
    inputs = np.linspace(.5, 2., 24)
    request = job("a*x0", parameters, x=inputs, y=np.zeros(len(inputs)))
    request["likelihood"]["sigma"] = .8e200
    request["parameter_scales"] = [2e200]
    definition = quantity(request, "scaled", {"param": "a"}, (-2, 2))
    definition["coordinate_conversion"] = {"scale": 1e-200, "offset": 0., "basis": "exact"}
    request["quantities"] = [definition]
    native = projected(request)
    interval = native["quantities"][0]["affine_interval"]
    width = .8 * np.sqrt(chi2.ppf(.95, 1) / (inputs @ inputs))
    np.testing.assert_allclose([interval["certified_endpoints"][s] for s in ("left", "right")], [-width, width], atol=1e-10)
    assert interval["rounding_enclosure"]["quantity_error"] > 0


def test_error_envelope_covers_independent_original_float_evaluations():
    from fractions import Fraction

    from ml_platform_symbolic.equation_evaluation.backends.likelihood import _affine_model, _rounding_limits
    from ml_platform_symbolic.expressions import evaluate
    from ml_platform_symbolic.parameters import with_parameters

    names = ["a", "b", "c"]
    parameters = {name: {"value": .5, "unit": "1", "trainable": True, "bounds": [-3., 4.]} for name in names}
    request = job("a*x0*x0+b*exp(-x0)+c", parameters, x=np.linspace(.1, 3., 17), y=np.zeros(17))
    X, variables = np.asarray(request["X"]), [{"id": "x0"}]
    model = _affine_model(request["equation"], names, X, variables)
    [errors], _ = _rounding_limits([model], model["matrix"], model["center"], np.zeros(17), 1., [.5]*3, [[-3., 4.]]*3, 2.)
    for theta in np.random.default_rng(731).uniform(-3., 4., (40, 3)):
        actual = evaluate(with_parameters(request["equation"], names, theta), X, variables)
        for row, center, value, bound in zip(model["matrix"], model["center"], actual, errors, strict=True):
            nominal = Fraction(float(center))+sum(Fraction(float(a))*(Fraction(float(t))-Fraction(.5)) for a, t in zip(row, theta, strict=True))
            assert abs(Fraction(float(value))-nominal) <= Fraction(float(bound))


def test_quantity_id_reference_resolves_once_and_conflicts_are_rejected():
    request = conditional_request("sum", confidence_level=.9,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": .2, "unit": "1"})
    context = {"quantities": {"sum": {"unit": "1", "definition": {"expression": "a+b"}}},
               "questions": {"sum_interval": request}}
    resolved = resolve_questions(context, {"questions": [{"id": "sum_interval", "range": [-5, 5]}]})
    expected = {**request, "definition": {"expression": "a+b"}}
    assert resolved[0]["expression"] == "a+b" and resolved[0]["_required_request"] == expected
    with pytest.raises(ValueError, match="accept question"):
        resolve_questions(context, {"questions": [{"id": "sum_interval", "expression": "a", "range": [-5, 5]}]})
    with pytest.raises(ValueError, match="accept question"):
        resolve_questions({}, {"questions": [{"id": "q", "expression": "a", "prediction_at": {"x": 1}, "range": [-5, 5]}]})
    invalid = deepcopy(expected)
    invalid["scope"] = {"extent": "global_by_label"}
    assert question_signature({"request": invalid}) is None
