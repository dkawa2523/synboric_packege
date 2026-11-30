"""Known-covariance EIV profiles, using the same explicit latent fit objective."""

from copy import deepcopy
from fractions import Fraction
from itertools import count
from math import inf, isfinite, nextafter
from pathlib import Path

import numpy as np
from numpy.linalg import LinAlgError
from scipy.optimize import brentq
from scipy.stats import chi2

from ...coordinates import prediction_schema
from ...data import digest, value_digest, write_json
from ...eiv import BASELINE_IMPROVEMENT, measurements, saved_fit, solve_eiv
from ...estimation import fit_binding, fit_prediction_record, write_fit
from ...question_results import (
    PROFILE_THRESHOLD_BASIS,
    QUESTION_SCHEMA_VERSION,
    coefficient_quantity_equation,
    compile_question,
    eiv_baseline_refuted,
    eiv_crossing_evidence,
    profile_questions,
    quantity_coordinate_map,
    unavailable_interval,
    quantity_function,
    resolve_questions,
)
from ...units import EVIDENCE_COORDINATE_POLICY


def _eiv_observation_compatibility(solution, evidence, level):
    from .likelihood import _affine_model, absolute_observation_compatibility, affine_observation_compatibility

    if evidence["covariance_kind"] != "known":
        return {"status": "unavailable", "level": level,
                "reason": "A known-covariance Gaussian reference cannot be used for covariance estimated from replicates"}
    schema = prediction_schema(solution["prediction_record"])
    variables = schema["variables"]
    if (evidence["measurement_columns"] == [schema["target"]["column"]]
            and not (schema.get("input_geometry") or {}).get("map")):
        try:
            observed = "likelihood_observation"
            while observed in {var["id"] for var in variables}:
                observed += "_"
            equation = solution["equation"]
            residual = {"op": "sub", "args": [equation["ast"], {"var": observed}]}
            model = _affine_model(equation, evidence["parameter_names"], np.c_[evidence["observed_X"], evidence["observed_y"]],
                                  [*variables, {"id": observed}], ast=residual)
            weights = np.array([1 / Fraction(matrix[0][0]) for matrix in evidence["covariance"]], dtype=object)
            return affine_observation_compatibility(model, level, weights=weights)
        except (ValueError, ArithmeticError):
            pass
    white = [Fraction(value) for row in evidence["whitened_residual"] for value in row]
    return absolute_observation_compatibility(sum(value**2 for value in white), len(white), level,
        scope=("Independent Gaussian measurement coordinates with known covariance and the fixed latent design in this fit. "
               "The feasible named mean is tested in the full whitened observation space. Failure does not rule out the family; "
               "use the saved fixed-slope residual inversion where available. This check does not establish the noise law or future coverage."))


def deming_observation_compatibility(equation, arrays, likelihood, level):
    from .likelihood import absolute_observation_compatibility

    slope, intercept = (Fraction(equation["parameters"][likelihood[name]]["value"]) for name in ("slope", "intercept"))
    variance = Fraction(likelihood["sigma_y"])**2 + slope**2 * Fraction(likelihood["sigma_x"])**2
    x = np.asarray(arrays["train_X"])[:, likelihood["feature_index"]]
    y = np.asarray(arrays["train_y"])
    squared = sum((Fraction(float(v)) - intercept - slope * Fraction(float(u)))**2 / variance
                  for u, v in zip(x, y, strict=True))
    return absolute_observation_compatibility(squared, len(y), level,
        scope=("Independent Gaussian measurement rows with known variances. At the named fixed slope and intercept "
               "the marginal measured contrast is Gaussian with known variance. A feasible named point inside the absolute "
               "set is a witness; failure does not rule out all slopes or imply coverage after screening."))


def fit_evidence(record, context, solution, directory, index):
    evidence = saved_fit(solution)
    binding = value_digest({"fit_binding": fit_binding(context), "measurement": evidence["observation_model_sha256"],
                            "source_equation": record["equation"], "real_problem_sha256": evidence["real_problem_sha256"]})
    validation = dict(status="verified", binding_sha256=binding, fit_feasible=True,
                      scope="Every latent row, frozen prediction guard, declared constraints and covariance factor checked")
    level = (context.get("coefficient_inference") or {}).get("compatibility_level", .95)
    try:
        compatibility = _eiv_observation_compatibility(solution, evidence, level)
    except (ValueError, ArithmeticError) as error:
        compatibility = {"status": "unavailable", "level": level, "reason": str(error)}
    path = write_fit(Path(directory) / f"fit_{index}.json", record, context, solution["equation"],
                     variant="eiv_likelihood_fit",
                     response=(solution["real_problem"]["response"], solution["real_problem"]["response_enforcement"]),
                     metadata={"method": "eiv", "eiv": evidence, "prediction_record": solution["prediction_record"],
                                                          "observational_compatibility": compatibility,
                                                          "observation_model": context["observation_model"], "inference_validation": validation})
    return path, validation, evidence, compatibility


def _curve_points(low, high, step):
    previous = None
    for index in count():
        value = low + index * step
        if value > high:
            return
        if previous is not None and value <= previous:
            raise ValueError("Curve step cannot advance in the declared quantity coordinates")
        yield float(value)
        previous = value


def _first_bracket(center, limit, ordered, sampled, failures, increment):
    outward = reversed(ordered) if limit < center else iter(ordered)
    low, high = sorted((center, limit))
    below = center
    for value in outward:
        if value == center or not low <= value <= high:
            continue
        if value in failures:
            raise ValueError(f"No verified likelihood-threshold bracket before failed quantity {value!r}: {failures[value]}")
        if sampled[value]["delta_nll"] >= increment:
            return sorted((below, value))
        below = value
    raise ValueError("Scan limit is reached below the likelihood threshold")


def _saved_point(fit, actual, delta):
    return {"actual_x": actual, "objective": fit["measurement_nll"], "delta_nll": delta,
            "parameters": [fit["equation"]["parameters"][name]["value"] for name in fit["parameter_names"]],
            "latent_states": fit["latent_sites"]}


def _intersect_bounds(*intervals):
    lower = max((pair[0] for pair in intervals if pair[0] is not None), default=None)
    upper = min((pair[1] for pair in intervals if pair[1] is not None), default=None)
    return None if lower is not None and upper is not None and lower > upper else (lower, upper)


def _affine_bounds(scale, offset, bounds):
    mapped = tuple(None if bound is None else scale * bound + offset for bound in bounds)
    return mapped if scale > 0 else mapped[::-1]


def _project_intercept(slope_bounds, conditions):
    """Project closed exact constraints on (slope, intercept) to the slope axis."""
    lower_lines, upper_lines = {}, {}

    def restrict(scale, lower, upper):
        nonlocal slope_bounds
        if scale == 0:
            if (lower is not None and lower > 0) or (upper is not None and upper < 0):
                slope_bounds = None
        else:
            slope_bounds = _intersect_bounds(slope_bounds, _affine_bounds(1 / scale, 0, (lower, upper)))

    for slope, intercept, lower, upper in conditions:
        if intercept == 0:
            restrict(slope, lower, upper)
            if slope_bounds is None:
                return None
            continue
        lower, upper = _affine_bounds(1 / intercept, 0, (lower, upper))
        coefficient = -slope / intercept
        if lower is not None:
            lower_lines[coefficient] = max(lower, lower_lines.get(coefficient, lower))
        if upper is not None:
            upper_lines[coefficient] = min(upper, upper_lines.get(coefficient, upper))
    # Every lower line must lie below every upper line. This eliminates the
    # intercept without assigning it the value from the optimum fit.
    for lower_scale, lower in lower_lines.items():
        for upper_scale, upper in upper_lines.items():
            restrict(lower_scale - upper_scale, None, upper - lower)
            if slope_bounds is None:
                return None
    return slope_bounds, lower_lines, upper_lines


def _finite_response_conditions(problem):
    """Use the fit's frozen hard-point, difference and support terms verbatim."""
    import sympy as sp

    from ...response_search import response_term

    def rational(value):
        return None if value is None else sp.Rational(value)

    compiled = problem["response"] or {}
    if problem["response_enforcement"] == "hard":
        inputs = np.asarray([sp.Rational(point[0]) for point in compiled["points"]], dtype=object)
        offsets = np.full(len(inputs), sp.S.One, dtype=object)
        pins = set(compiled.get("pinned_terms", []))
        for index, term in enumerate(compiled["terms"]):
            if index in pins or (term["lower"] is None and term["upper"] is None):
                continue
            exact = {**term}
            if "order" in term:
                exact.update(denominator=sp.Rational(term["denominator"]), multiplier=sp.Rational(term.get("multiplier", 1)))
            else:
                exact["coefficients"] = [sp.Rational(value) for value in term["coefficients"]]
            yield (response_term(inputs, exact), response_term(offsets, exact),
                   rational(term["lower"]), rational(term["upper"]))
    support = compiled.get("target_support")
    if support and support["points"]:
        inputs = [sp.Rational(point[0]) for point in support["points"]]
        for value in dict.fromkeys((min(inputs), max(inputs))):
            yield value, sp.S.One, *map(rational, support["bounds"])


def _latent_target_conditions(problem, schema, evidence, *, x_measured):
    """Get the exact-input rows or a bounded one-dimensional latent interval."""
    import sympy as sp

    target = tuple(None if value is None else sp.Rational(value) for value in problem["target_bounds"])
    if target == (None, None):
        return target, None, []
    if not x_measured:
        inputs = [sp.Rational(point[0]) for point in evidence["observed_X"]]
        return target, None, [(value, sp.S.One, *target) for value in dict.fromkeys((min(inputs), max(inputs)))]
    from ...formula import _working_axis_variables

    [bounds] = problem["source_bounds"]
    bounds = tuple(None if value is None else sp.Rational(value) for value in (bounds or [None, None]))
    axes = _working_axis_variables(schema)
    if axes is None:
        raise ValueError("Exact slope projection with latent target support requires a closed input box")
    [axis] = axes
    bounds = _intersect_bounds(bounds, tuple(None if v is None else sp.Rational(v) for v in (axis.get("domain") or [None, None])))
    if bounds is None or None in bounds:
        raise ValueError("Exact slope projection with latent target support requires finite latent input bounds")
    return target, bounds, []


def _affine_slope(record, evidence, definition):
    """Resolve a real affine slope and the declared quantity in saved coordinates."""
    import sympy as sp

    from ...expressions import evaluate
    from ...estimation import require_fit_feasible
    from ...formula import _sympy_context, formula_guards
    from ...numerical_fidelity import compare_replay, signal_scale
    from ...parameters import _parameter_root, free_parameter_bounds, free_parameter_names, normalization_groups, with_parameters
    from ...symbolic_analysis import bounded_property, guard_relation

    equation = record["equation"]
    schema = prediction_schema(record)
    variables = schema["variables"]
    if (len(variables) != 1 or (schema.get("input_geometry") or {}).get("map")
            or normalization_groups(equation) or any(guard["relation"] != "quantity" for guard in formula_guards(equation))):
        raise ValueError("This test requires one uncharted source input and an affine equation without operand guards or normalization")
    if "prediction_at" in definition["definition"] or definition.get("unit_status") != "pass" or definition.get("ast") is None:
        raise ValueError("The requested quantity has no known affine relation to the slope")
    symbol, = variables
    expression, symbols, _ = _sympy_context(equation, variables)
    input_symbol = symbols[symbol["id"]]
    parameters = equation["parameters"]
    free = free_parameter_names(equation)
    declared = [name for name, parameter in parameters.items() if parameter["trainable"] and not parameter.get("tied_to")]
    replacements = {}
    for name in parameters:
        root = _parameter_root(parameters, name)
        if root not in declared:
            replacements[symbols[name]] = sp.Rational(parameters[root]["value"])
        elif root != name:
            replacements[symbols[name]] = symbols[root]
    poly = sp.Poly(expression.xreplace(replacements), input_symbol)
    if poly.degree() != 1:
        raise ValueError("The frozen equation has no free affine slope in the measured input")
    slope, intercept = poly.all_coeffs()
    candidates = [name for name in free if symbols[name] in slope.free_symbols]
    if len(candidates) != 1:
        raise ValueError("The affine slope must depend on one independent free coefficient")
    name, = candidates
    parameter = symbols[name]
    q_equation = coefficient_quantity_equation(equation, definition)
    quantity, q_symbols, convert = _sympy_context(q_equation, [])
    bindings = {symbol: replacements.get(symbols[key], symbols[key]) for key, symbol in q_symbols.items()}
    bounds = {symbols[key]: tuple(None if value is None else sp.Rational(value) for value in limits)
              for key, limits in zip(declared, free_parameter_bounds(equation, declared), strict=True)}
    problem = evidence["real_problem"]
    response, enforcement = problem["response"], problem["response_enforcement"]
    pins = response.get("pinned_parameters", {}) if response and enforcement == "hard" else {}
    if pins:
        bounds.update({symbols[key]: (sp.Rational(value), sp.Rational(value)) for key, value in pins.items()})

    quantity = quantity.xreplace(bindings)
    polynomials = [sp.Poly(value, parameter) for value in (slope, quantity)]
    if any(poly.degree() != 1 or not all(value.is_Rational for value in poly.all_coeffs()) for poly in polynomials):
        raise ValueError("The requested quantity must be an affine, one-to-one function of the slope coefficient")
    (slope_scale, slope_offset), (quantity_scale, quantity_offset) = [poly.all_coeffs() for poly in polynomials]
    if not intercept.free_symbols and not intercept.is_Rational:
        raise ValueError("The fixed intercept must have a real rational value in the saved coordinates")
    slope_region = _affine_bounds(slope_scale, slope_offset, bounds[parameter])
    x_measured = symbol["column"] in evidence["measurement_columns"]
    target_bounds, latent_bounds, conditions = _latent_target_conditions(problem, schema, evidence, x_measured=x_measured)
    conditions.extend(_finite_response_conditions(problem))
    nuisance = {}
    families = []
    if conditions or latent_bounds is not None:
        stop = "Exact hard-response slope projection requires an affine intercept in the declared independent coefficients"
        try:
            intercept_poly = sp.Poly(intercept, *bounds)
        except sp.PolynomialError as error:
            raise ValueError(stop) from error
        if intercept_poly.total_degree() > 1 or not all(value.is_Rational for value in intercept_poly.coeffs()):
            raise ValueError(stop)
        intercept = intercept_poly.as_expr()
        slope_factor = intercept.coeff(parameter) / slope_scale
        nuisance = {key: intercept.coeff(key) for key in bounds if key != parameter and intercept.coeff(key) != 0}
        contributions = [_affine_bounds(value, 0, bounds[key]) for key, value in nuisance.items()]
        anchor = intercept.subs(dict.fromkeys(bounds, 0)) - slope_factor * slope_offset
        lower, upper = [None if None in edges else anchor + sum(edges)
                        for edges in zip(*contributions, strict=True)] if contributions else (anchor, anchor)
        conditions.append((-slope_factor, sp.S.One, lower, upper))
        if latent_bounds is None:
            regions = [(slope_region, ())]
        else:
            lo, hi = latent_bounds
            ymin, ymax = target_bounds
            regions = [(_intersect_bounds(slope_region, (None, sp.S.Zero)),
                        ((lo, sp.S.One, ymin, None), (hi, sp.S.One, None, ymax))),
                       (_intersect_bounds(slope_region, (sp.S.Zero, None)),
                        ((hi, sp.S.One, ymin, None), (lo, sp.S.One, None, ymax)))]
        for region, additional in regions:
            if region is not None and (family := _project_intercept(region, [*conditions, *additional])) is not None:
                families.append(family)
    else:
        families.append((slope_region, {}, {}))
    feasible_regions = _restrict_slope_set([(None, None)], [family[0] for family in families])
    coefficient_regions = [_affine_bounds(1 / slope_scale, -slope_offset / slope_scale, region) for region in feasible_regions]
    for guard in formula_guards(q_equation):
        if guard["relation"] == "quantity":
            continue
        operand = convert(guard["expression"]).xreplace(bindings)
        if guard_relation(guard, operand) is sp.true:
            continue
        box = {symbol: bounds[symbol] for symbol in operand.free_symbols}
        for region in coefficient_regions:
            if parameter in box:
                box[parameter] = region
            if bounded_property(sp.S.Zero, box=box, guards=[(guard, operand)], kind="defined")["status"] != "proved":
                raise ValueError("The original quantity is not established throughout the frozen fit's feasible coefficient regions")

    def reference(trial):
        value = sp.Rational(trial["parameters"][name]["value"])
        return float(quantity_scale * value + quantity_offset)

    evaluate_quantity = quantity_function(definition, real_reference=reference)
    latent = np.asarray(evidence["latent_X"], dtype=float)
    signal = signal_scale(evidence["observed_y"])
    coefficient_symbols = {symbols[key]: key for key in free if symbols[key] in slope.free_symbols | intercept.free_symbols}

    def verify(trial, location):
        trial_equation = trial["equation"]
        values = {symbol: sp.Rational(trial_equation["parameters"][key]["value"]) for symbol, key in coefficient_symbols.items()}
        with np.errstate(all="ignore"):
            expected = float(intercept.xreplace(values)) + float(slope.xreplace(values)) * latent[:, 0]
        actual = evaluate(trial_equation, latent, variables)
        if not compare_replay(actual, expected, scale=signal)["serialization_check_passed"]:
            raise ValueError(f"The original Float equation disagrees with the affine model at {location}")
        try:
            evaluate_quantity(trial)
        except (ValueError, TypeError, ArithmeticError) as error:
            raise ValueError(f"The original quantity cannot verify the affine map at {location}: {error}") from error

    verify(record, "the named EIV fit")

    def verify_endpoint(value):
        coefficient = (value - slope_offset) / slope_scale
        theta = {parameter: coefficient, **{key: sp.Rational(parameters[coefficient_symbols[key]]["value"]) for key in nuisance}}
        for key, fixed in pins.items():
            if symbols[key] in theta and symbols[key] != parameter:
                theta[symbols[key]] = sp.Rational(fixed)
        if nuisance:
            _, lower_lines, upper_lines = next(f for f in families if _intersect_bounds(f[0], (value, value)) is not None)
            current = intercept.xreplace(theta)
            lower = max((weight * value + edge for weight, edge in lower_lines.items()), default=-sp.oo)
            upper = min((weight * value + edge for weight, edge in upper_lines.items()), default=sp.oo)
            remaining = min(max(current, lower), upper) - current
            for key, weight in nuisance.items():
                move = remaining / weight
                low, high = bounds[key]
                if low is not None:
                    move = max(move, low - theta[key])
                if high is not None:
                    move = min(move, high - theta[key])
                theta[key] += move
                remaining -= move * weight
            if sp.expand(remaining) != 0:
                raise ValueError("The finite confidence-set endpoint lacks a feasible intercept witness")
        trial = {**record, "equation": with_parameters(equation, [coefficient_symbols[key] for key in theta], list(theta.values()))}
        verify(trial, "a finite confidence-set endpoint")
        require_fit_feasible(trial["equation"], variables, response, enforcement)
        if target_bounds != (None, None):
            from ...domains import region_mask, within_bounds

            if x_measured:
                offset = intercept.xreplace(theta)
                limits = latent_bounds if value == 0 else _intersect_bounds(
                    latent_bounds, _affine_bounds(1 / value, -offset / value, target_bounds),
                )
                if limits is None:
                    raise ValueError("The finite confidence-set endpoint lacks a feasible latent input witness")
                locations = np.clip(latent, *map(float, limits))
            else:
                locations = np.asarray(evidence["observed_X"], dtype=float)
            source_domain = (schema.get("input_geometry") or {}).get("domain")
            [source_limits] = problem["source_bounds"]
            if (not region_mask(locations, source_domain).all()
                    or not region_mask(locations, schema["execution_domain"]).all()
                    or not within_bounds(locations[:, 0], source_limits).all()):
                raise ValueError("The finite confidence-set endpoint cannot replay within the original input support")
            values = evaluate(trial["equation"], locations, variables)
            if not np.isfinite(values).all() or not within_bounds(values, problem["target_bounds"]).all():
                raise ValueError("The finite confidence-set endpoint cannot replay within the original target support")

    coordinates = quantity_coordinate_map(definition, require_exact=True)
    if not all(isinstance(value, Fraction) for value in coordinates):
        raise ValueError("An exact affine confidence certificate requires rational quantity coordinates")
    unit_scale, unit_offset = map(sp.Rational, coordinates)
    scale = unit_scale * quantity_scale / slope_scale
    return (symbol["column"], schema["target"]["column"], name, None if intercept.free_symbols else Fraction(intercept),
            slope_region, feasible_regions, scale,
            unit_scale * quantity_offset + unit_offset - scale * slope_offset,
            slope_scale * sp.Rational(parameters[name]["value"]) + slope_offset, verify_endpoint)


def _quadratic_sublevel(a, b, c):
    """Return all real components of a*q^2 + b*q + c <= 0; None is unbounded."""
    import sympy as sp

    if a == 0:
        if b == 0:
            return [] if c > 0 else [(None, None)]
        root = sp.Rational(-c / b)
        return [(None, root)] if b > 0 else [(root, None)]
    discriminant = b * b - 4 * a * c
    if discriminant < 0:
        return [] if a > 0 else [(None, None)]
    if discriminant == 0 and a < 0:
        return [(None, None)]
    center, radius = sp.Rational(-b / (2 * a)), sp.sqrt(sp.Rational(discriminant)) / abs(sp.Rational(2 * a))
    lower, upper = center - radius, center + radius
    return [(lower, upper)] if a > 0 else [(None, lower), (upper, None)]


def _outer_float(value, *, lower):
    import sympy as sp

    if value is None:
        return None
    rounded = float(value)
    if not isfinite(rounded):
        raise ValueError("A finite confidence-set boundary is outside representable quantity coordinates")
    if (lower and sp.Rational(rounded) > value) or (not lower and sp.Rational(rounded) < value):
        rounded = nextafter(rounded, -inf if lower else inf)
    if not isfinite(rounded) or (lower and sp.Rational(rounded) > value) or (not lower and sp.Rational(rounded) < value):
        raise ValueError("The reported Float boundary cannot enclose its calculated confidence set")
    return rounded


def _restrict_slope_set(intervals, regions):
    intersections = [part for region in regions for interval in intervals
                     if (part := _intersect_bounds(region, interval)) is not None]
    components = []
    for lower, upper in sorted(intersections, key=lambda pair: (pair[0] is not None, pair[0])):
        if components and (components[-1][1] is None or lower is None or lower <= components[-1][1]):
            previous_lower, previous_upper = components[-1]
            merged_upper = None if previous_upper is None or upper is None else max(previous_upper, upper)
            components[-1] = (previous_lower, merged_upper)
        else:
            components.append((lower, upper))
    return components


def deming_slope_support(record, observations, definition):
    """Resolve the named Deming fit to the same fixed-slope measurement test."""
    from ...domains import region_mask, within_bounds

    if record is None:
        return {"status": "unavailable", "reason": "No verified named Deming fit"}
    try:
        schema = prediction_schema(record)
        [variable], target = schema["variables"], schema["target"]
        model = observations["observation_model"]
        response = record["origin"]["fit_response"]
        parameters = record["equation"]["parameters"]
        slope, intercept = (Fraction(parameters[model[name]]["value"]) for name in ("slope", "intercept"))
        v_x, v_y = (Fraction(model[name]) ** 2 for name in ("sigma_x", "sigma_y"))
        if (model["family"] != "linear_deming_known_sigma" or model["feature"] != variable["column"]
                or model["feature_index"] != 0 or min(v_x, v_y) <= 0):
            raise ValueError("Expected the named one-input Deming fit and known independent measurement errors")
        X, y = observations["X"], observations["observed_y"]
        if not X or len(X) != len(y) or len(X) != len(observations["sample_ids"]):
            raise ValueError("The named Deming fit lacks its aligned Train observations")
        # The concentrated Deming objective eliminated each latent input
        # analytically; recover those coordinates for the same-fit replay.
        scale = slope * v_x / (v_y + slope**2 * v_x)
        latent = [[float(Fraction(x) + scale * (Fraction(value) - intercept - slope * Fraction(x)))]
                  for [x], value in zip(X, y, strict=True)]
        latent = np.asarray(latent)
        if (not np.isfinite(latent).all() or not within_bounds(latent[:, 0], variable.get("domain")).all()
                or not region_mask(latent, schema["execution_domain"]).all()
                or not within_bounds(float(intercept) + float(slope) * latent[:, 0], target.get("domain")).all()):
            raise ValueError("The named Deming fit's latent rows do not satisfy its declared input or target support")
        problem = {
            "observations_sha256": value_digest({key: observations[key] for key in ("sample_ids", "X", "observed_y")}),
            "model_sha256": value_digest(model),
            "inference_binding_sha256": observations["inference_binding_sha256"],
            "source_bounds": [variable.get("domain") or [None, None]],
            "target_bounds": target.get("domain") or [None, None],
            "response": response["compiled"],
            "response_enforcement": response["enforcement"],
        }
        evidence = {
            "real_problem": problem, "real_problem_sha256": value_digest(problem),
            "covariance_kind": "known", "covariance": [[[v_x, 0], [0, v_y]]],
            "measurement_columns": [variable["column"], target["column"]],
            "latent_input_columns": [variable["column"]],
            "observed_X": X, "observed_y": y, "latent_X": latent.tolist(),
        }
    except (ArithmeticError, KeyError, TypeError, ValueError) as error:
        return {"status": "unavailable", "reason": str(error)}
    return affine_slope_support(record, evidence, definition)


def affine_slope_support(record, evidence, definition):
    """Invert a fixed-slope Gaussian test, independent of the numerical profile.

    With both coordinates measured, at the true slope the response residual
    has known variance v_y - 2*s*v_xy + s^2*v_x and a row-constant mean.
    Removing a free intercept uses one degree of freedom. For exact X there
    is instead an exact one-df least-squares increment for the fixed slope.
    """
    import sympy as sp

    scope = {"extent": "full_parameter_domain"}
    try:
        (x_column, y_column, parameter, intercept, limits, feasible_regions, scale, offset,
         named_slope, verify_endpoint) = _affine_slope(record, evidence, definition)
        order = evidence["measurement_columns"]
        if (evidence["covariance_kind"] != "known" or set(order) not in ({y_column}, {x_column, y_column})
                or evidence["latent_input_columns"] != [x_column]):
            raise ValueError("This confidence set requires known covariance in the saved affine coordinates")
        matrices = evidence["covariance"]
        if not matrices or any(matrix != matrices[0] for matrix in matrices[1:]):
            raise ValueError("The affine confidence set currently requires one covariance shared by all rows")
        covariance = matrices[0]
        y_pos = order.index(y_column)
        x_measured = x_column in order
        x_pos = order.index(x_column) if x_measured else None
        x = [Fraction(row[0]) for row in evidence["observed_X"]]
        y = [Fraction(value) for value in evidence["observed_y"]]
        n_rows = len(x)
        removed = 0 if intercept is not None else 1
        if n_rows <= removed:
            raise ValueError("The fixed-slope test requires positive residual degrees of freedom")
        if intercept is None:
            x_mean, y_mean = sum(x) / n_rows, sum(y) / n_rows
            x, y = [value - x_mean for value in x], [value - y_mean for value in y]
        else:
            y = [value - intercept for value in y]
        xx = sum(value ** 2 for value in x)
        xy = sum(a * b for a, b in zip(x, y, strict=True))
        v_y = Fraction(covariance[y_pos][y_pos])
        level = definition["request"]["confidence_level"]
        degrees = n_rows - removed if x_measured else 1
        cutoff = float(chi2.ppf(level, degrees))
        if not isfinite(cutoff) or cutoff <= 0:
            raise ValueError("The chosen probability has no finite positive chi-square cutoff")
        threshold = Fraction(cutoff)
        if x_measured:
            yy = sum(value ** 2 for value in y)
            v_x, v_xy = Fraction(covariance[x_pos][x_pos]), Fraction(covariance[x_pos][y_pos])
            a, b, c = xx - threshold * v_x, -2 * (xy - threshold * v_xy), yy - threshold * v_y
            method = "known_covariance_affine_residual"
        else:
            if xx <= 0:
                raise ValueError("The exact-input design does not identify an affine slope")
            a, b, c = xx, -2 * xy, xy ** 2 / xx - threshold * v_y
            method = "known_variance_affine_increment"
        restricted = _restrict_slope_set(_quadratic_sublevel(a, b, c), feasible_regions)
        components = []
        for lower, upper in restricted:
            for endpoint in dict.fromkeys((lower, upper)):
                if endpoint is not None:
                    verify_endpoint(endpoint)
            mapped = [None if value is None else scale * value + offset for value in (lower, upper)]
            if scale < 0:
                mapped.reverse()
            components.append([_outer_float(mapped[0], lower=True), _outer_float(mapped[1], lower=False)])
        if scale < 0:
            components.reverse()
    except (ValueError, KeyError, OverflowError, TypeError, sp.PolynomialError) as error:
        return {"status": "unavailable", "reason": str(error)}
    reason = None
    if not components:
        reason = "No slope in the frozen fit's feasible family passes the fixed-slope test"
    elif len(components) > 1:
        reason = "The fixed-slope confidence set is disconnected"
    elif None in components[0]:
        reason = "The fixed-slope confidence set has an unbounded direction"
    elif _intersect_bounds(restricted[0], (named_slope, named_slope)) is None:
        reason = "The fixed-slope confidence set excludes the named EIV fit"
    return {"status": "established", "method": method, "confidence_level": level, "scope": scope,
            "components": components, "reason": reason, "n_rows": n_rows, "degrees_of_freedom": degrees, "cutoff": cutoff,
            "slope_parameter": parameter, "intercept": "fixed" if intercept is not None else "projected as an unrestricted nuisance",
            "source_bounds": [None if bound is None else str(bound) for bound in limits],
            "feasible_slope_regions": [[None if bound is None else str(bound) for bound in region] for region in feasible_regions],
            "feasible_quantity_regions": [[None if bound is None else str(bound)
                                            for bound in _affine_bounds(scale, offset, region)]
                                          for region in (feasible_regions if scale > 0 else reversed(feasible_regions))],
            "fit_problem_sha256": evidence["real_problem_sha256"],
            "test_quadratic": [str(value) for value in (a, b, c)],
            "observations_sha256": evidence["real_problem"]["observations_sha256"],
            "meaning": "Independent Gaussian measurement rows and common known covariance; valid at each fixed latent design under the "
                       "declared affine relation. The test removes an unrestricted nuisance intercept before intersecting its slope set "
                       "with the projection of the frozen fit's feasible coefficient family, including hard response and target bounds. "
                       "The original quantity's real-domain conditions hold on the coefficient regions enclosing that feasible family. "
                       "Its Float value and the "
                       "equation on the saved latent rows agree with their affine maps at the named fit and finite set endpoints; "
                       "finite endpoints also replay their original hard response and target conditions with feasible witnesses."}


def _profile(base, context, arrays, fit, selected, budget, *, save_support):
    import sympy as sp

    model = fit["model"]
    request = selected["_required_request"]
    noise = request["observation_model"]
    if noise.get("family") != "gaussian_eiv" or noise.get("measurement_model_sha256") != value_digest(model["errors"]):
        raise ValueError("EIV interval question differs from the frozen measurement model")
    confidence = request["confidence_level"]
    definition = compile_question(base, context, selected)
    definition["curve_sampling"] = {"kind": "scan" if "step" in selected else "endpoints",
                                    "range": list(selected["range"]), "step": selected.get("step")}
    quantity = quantity_function(definition, context)
    center, increment = quantity(base), float(chi2.ppf(confidence, 1) / 2)
    low, high = selected["range"]
    if not low <= center <= high:
        raise ValueError("The declared EIV quantity scan must contain the named optimum")
    sampled, failures = {center: _saved_point(fit, center, 0.)}, {}
    statistical = affine_slope_support(base, saved_fit(fit), definition)
    if statistical["status"] == "established":
        save_support(definition, center, statistical)
    feasible = statistical.get("feasible_quantity_regions")
    if feasible is not None:
        try:
            feasible = [(_outer_float(None if lower is None else sp.Rational(lower), lower=True),
                         _outer_float(None if upper is None else sp.Rational(upper), lower=False))
                        for lower, upper in feasible]
        except ValueError:
            feasible = None  # Do not turn an unrepresentable structural bound into a local rejection.
    objective_tolerance = 1e-5 * max(1, increment)
    numerical_scope = {"extent": "local_numerical",
                       "meaning": "Sampled local solves for a reference likelihood difference. The chi-square(1) reference does "
                                  "not calibrate this likelihood-difference set; unsampled connectivity and global optimality are unknown."}

    def point(value):
        value = float(value)
        if value in failures:
            raise ValueError(failures[value])
        if value not in sampled:
            try:
                if feasible is not None and not any(_intersect_bounds(region, (value, value)) is not None for region in feasible):
                    raise ValueError("Requested quantity is outside the projected feasible family of the frozen fit")
                result = solve_eiv(
                    base, context, arrays, reference=fit, likelihood_only=True,
                    options={**budget, "initial_latent": fit["latent_sites"]},
                    quantity=quantity, quantity_value=value,
                    quantity_scale=high - low, quantity_tolerance=definition["scan_tolerance"],
                )
            except (ValueError, TypeError, LinAlgError) as error:
                failures[value] = str(error)
                raise ValueError(str(error)) from error
            sampled[value] = _saved_point(result, result["profile_quantity"]["actual"], result["measurement_nll_increment"])
        delta = sampled[value]["delta_nll"]
        if delta < -BASELINE_IMPROVEMENT:
            raise ValueError("A feasible profile point improves the named EIV baseline")
        return delta - increment

    def probe(limit):
        # Find a coarse transition without inferring support across a failed solve.
        outward = iter((.125, .25, .5, .75, 1.))
        width = limit - center
        below, failed = 0., None
        for _ in range(50):
            if failed is None:
                trial = next(outward)
            else:
                if abs((failed - below) * width) <= definition["scan_tolerance"]:
                    return
                trial = (below + failed) / 2
            scan = limit if trial == 1. else center + trial * width
            try:
                excess = point(scan)
            except ValueError:
                if scan not in failures:  # A successful solve refuted the fit.
                    return
                failed = trial
            else:
                if excess >= 0 or trial == 1.:
                    return
                below = trial

    limits = {"left": low, "right": high}
    for limit in limits.values():
        probe(limit)
    if "step" in selected:
        for value in _curve_points(low, high, selected["step"]):
            try:
                point(value)
            except ValueError:
                continue

    # Both the directional probes and the requested curve support the same
    # decision about the first observed transition away from the baseline.
    ordered = sorted(sampled.keys() | failures.keys())
    accepted, reasons = {}, {}
    for side, limit in limits.items():
        try:
            bracket = _first_bracket(center, limit, ordered, sampled, failures, increment)
            endpoint, root = brentq(point, *bracket, xtol=definition["scan_tolerance"],
                                    maxiter=50, full_output=True, disp=False)
            if not root.converged:
                raise ValueError(f"EIV likelihood-threshold root did not converge: {root.flag}")
            endpoint = float(endpoint)
            if abs(point(endpoint)) > objective_tolerance:
                raise ValueError("EIV profile crossing fails the independent objective tolerance")
            accepted[side], reasons[side] = endpoint, None
        except ValueError as error:
            accepted[side], reasons[side] = None, str(error)
    ordered = sorted(sampled.keys() | failures.keys())
    return {"real_problem_sha256": fit["real_problem_sha256"], **definition, "compiled_definition": deepcopy(definition),
                     "name": selected.get("expression", selected["id"]),
                     "quantity_id": selected["quantity_id"], "kind": "latent EIV profile; covariance known, local numerical solves",
                     "confidence_level": confidence, "threshold_increment": increment,
                     "statistical_support": statistical,
                     "threshold_basis": PROFILE_THRESHOLD_BASIS,
                     "optimum_value": center,
                     "fit_parameters": {name: fit["equation"]["parameters"][name]["value"] for name in fit["parameter_names"]},
                     "x": ordered, "valid": [v in sampled for v in ordered],
                     **{field: [sampled[v][field] if v in sampled else None for v in ordered] for field in sampled[center]},
                     "invalid_reason": [failures.get(v) for v in ordered],
                     "parameter_names": fit["parameter_names"],
                     "accepted_endpoints": accepted, "native_endpoints": accepted,
                     "retcodes": {side: "ThresholdCrossing" if endpoint is not None else "Unavailable" for side, endpoint in accepted.items()},
                     "endpoint_validation": {"all_verified": all(v is not None for v in accepted.values()),
                                             "independent_feasibility": True, "reasons": reasons,
                                             "endpoint_kinds": {side: "likelihood_threshold" if endpoint is not None else "unavailable"
                                                                for side, endpoint in accepted.items()},
                                             "delta_nll": {side: sampled[endpoint]["delta_nll"]
                                                           if endpoint is not None else None for side, endpoint in accepted.items()},
                                             "threshold_increment": increment, "objective_tolerance": objective_tolerance,
                                             "scope": deepcopy(numerical_scope),
                                             "validation_scope": "Feasible local latent solves with the declared conditions and quantity equality. Each crossing uses the first bracket supported by sampled points outward from the named baseline, including any requested scan. The largest gap between sampled quantities is reported in quantity units. Unprobed connectivity and global optimality remain unknown"},
                     "crossing_status": "verified threshold crossings; local likelihood-difference set" if all(v is not None for v in accepted.values())
                                        else "threshold crossing not verified in all directions; interval unavailable, native coordinates retained",
                     "numerical_scope": numerical_scope}


def _withhold_crossings(profiles):
    baseline_reason = ("A feasible profile point improves the named EIV baseline; no interval established from this fit"
                       if eiv_baseline_refuted(profiles) else None)
    for profile in profiles:
        validation = profile["endpoint_validation"]
        gaps = validation.setdefault("maximum_unprobed_gap", {})
        for side, endpoint in profile["accepted_endpoints"].items():
            reason, gap = eiv_crossing_evidence(profile, endpoint)
            reason = baseline_reason or reason
            gaps[side] = None if reason else gap
            if reason is None:
                continue
            profile["accepted_endpoints"][side] = profile["native_endpoints"][side] = None
            profile["retcodes"][side] = "Unavailable"
            profile["crossing_status"] = "threshold crossing not verified in all directions; interval unavailable, native coordinates retained"
            validation["all_verified"] = False
            validation["reasons"][side] = reason
            validation["delta_nll"][side] = None
            validation["endpoint_kinds"][side] = "unavailable"


def scheduled_result(context, records, options):
    question_ids = [scan["id"] for scan in options["questions"]]
    results = []
    for record in records:
        if options.get("ids") and record["id"] not in options["ids"]:
            continue
        native = {
            "profiles": [], "quantities": [], "question_ids": question_ids,
            "unavailable_profiles": [unavailable_interval(context, record, scan, "Not started", execution_status="not_started")
                                     for scan in options["questions"]],
        }
        item = dict(id=record["id"], outcome="unavailable", native=native, estimand="latent_relation",
                    question_schema_version=QUESTION_SCHEMA_VERSION,
                    meaning="Known measurement covariance and fixed structure; local likelihood-difference evidence and separate "
                            "statistical support where the fixed-slope test applies")
        item["questions"] = profile_questions(item, coordinate_policy=EVIDENCE_COORDINATE_POLICY)
        results.append(item)
    return dict(result_kind="evidence.profile/v1", coordinate_policy=EVIDENCE_COORDINATE_POLICY, results=results,
                outcome="unavailable", method_variant="latent_eiv_known_covariance",
                assumptions="Independent Gaussian measurement rows, fixed covariance and explicit equation")


def finish_progress(result, directory, *, failure=None):
    """Materialize native evidence from the last atomically completed answers."""
    for index, item in enumerate(result["results"]):
        native = item["native"]
        if failure is not None:
            for question in native["unavailable_profiles"]:
                if question["execution_status"] == "running":
                    question.update(execution_status="interrupted", reason=failure)
                elif question["execution_status"] == "not_started":
                    question["reason"] = failure + "; question not started"
            item["questions"] = profile_questions(item, coordinate_policy=EVIDENCE_COORDINATE_POLICY)
        if "eiv" in native:
            raw_path = write_json(Path(directory) / f"eiv_profile_{index}.json", native)
            item.update(native_artifact=raw_path.name, native_sha256=digest(raw_path))
    result["outcome"] = ("failed" if failure is not None else
                         "ok" if any(item["outcome"] == "ok" for item in result["results"]) else "unavailable")
    if failure is not None:
        result["reason"] = failure
    return result


def run(context, records, rows, arrays, directory, options):
    from ...coordinates import measurement_projection
    from ..numerical import prerequisite_failure
    from .evidence import verify_fit_conditions
    from .interpretation import fit_requirement_evidence

    directory = Path(directory)
    result = scheduled_result(context, records, options)
    known = {record["id"]: record for record in records}
    prerequisites = {row["id"]: row for row in rows}
    budget = {key: options[key] for key in ("max_wall_seconds", "max_evaluations", "tolerance") if key in options}
    progress = directory / "progress.json"
    write_json(progress, result)
    for index, item in enumerate(result["results"]):
        record = known[item["id"]]
        native = item["native"]
        try:
            if failure := prerequisite_failure(record, prerequisites[record["id"]], for_refit=True):
                raise ValueError(failure)
            model = measurements(record, context, arrays)
            if model["covariance_kind"] != "known":
                raise ValueError("Estimated covariance is outside the known-covariance profile; bootstrap describes replicate-fit variability")
            fit = solve_eiv(record, context, arrays, options=budget, model=model, likelihood_only=True)
            base = fit["prediction_record"]
            latent = np.asarray(fit["latent_X"], dtype=float)
            if geometry := model["schema"].get("input_geometry"):
                latent, _ = measurement_projection(latent, geometry)
            verify_fit_conditions(base, fit["equation"], context, latent)
            path, validation, evidence, compatibility = fit_evidence(record, context, fit, directory, index)
            item.update(parent_id=record["id"], prediction_record=fit_prediction_record(record, path, artifact_reference=path.name),
                        fit_artifact=path.name, fit_sha256=digest(path), inference_validation=validation)
            item["fit_requirements"] = fit_requirement_evidence(item["prediction_record"], context)
            item["observational_compatibility"] = compatibility
            native.update(optimum=[fit["equation"]["parameters"][n]["value"] for n in fit["parameter_names"]],
                          objective_min=fit["measurement_nll"], solver=fit["solver"], parameter_names=fit["parameter_names"],
                          eiv=evidence)
        except (ValueError, TypeError, LinAlgError) as error:
            reason = str(error)
            item["reason"] = reason
            for question in native["unavailable_profiles"]:
                question.update(reason=reason, execution_status="blocked_by_fit")
            item["questions"] = profile_questions(item, coordinate_policy=EVIDENCE_COORDINATE_POLICY)
            write_json(progress, result)
            continue
        for scan, pending in zip(options["questions"], list(native["unavailable_profiles"]), strict=True):
            pending.update(execution_status="running", reason="Question running")
            item["questions"] = profile_questions(item, coordinate_policy=EVIDENCE_COORDINATE_POLICY)
            write_json(progress, result)

            def save_support(definition, center, statistical):
                pending.update(statistical_support=statistical, optimum_value=center, compiled_definition=definition,
                               coordinate_role=definition["coordinate_role"], quantity_binding=definition["quantity_binding"],
                               real_problem_sha256=evidence["real_problem_sha256"])
                item["questions"] = profile_questions(item, coordinate_policy=EVIDENCE_COORDINATE_POLICY)
                write_json(progress, result)

            try:
                # The EIV constrained solve scans a functional quantity directly.
                [selected] = resolve_questions(context, {"questions": [scan]}, record=record)
                profile = _profile(base, context, arrays, fit, selected, budget, save_support=save_support)
                native["profiles"].append(profile)
                _withhold_crossings(native["profiles"])
                native["unavailable_profiles"].remove(pending)
                item["outcome"] = "ok"
            except (ValueError, TypeError, OverflowError, FloatingPointError, LinAlgError) as error:
                pending.update(execution_status="failed", reason=str(error))
            item["questions"] = profile_questions(item, coordinate_policy=EVIDENCE_COORDINATE_POLICY)
            write_json(progress, result)
    return finish_progress(result, directory)
