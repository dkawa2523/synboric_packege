"""Compile declared finite response conditions for native search objectives.

This is the same finite-step meaning as constraints.response_check, not a
proof of a derivative sign between points. Only Train supplies objective scales.
"""
from fractions import Fraction

import numpy as np

from .domains import region_mask, validate_input_domain
from .numerical_fidelity import signal_scale
from .response_arithmetic import declared_response_number


class InvalidResponse(ValueError):
    """A prediction or its response difference is numerically undefined."""


def response_stencil(variables, check, *, domain=None):
    """Resolve low, center and high without changing the declared direction or step."""
    columns = [variable["column"] for variable in variables]
    if domain is not None and domain["columns"] != columns:
        raise ValueError("Response domain columns must match the declared input order")
    if "direction" in check:
        direction = np.asarray([check["direction"][column] for column in columns], dtype=float)
    else:
        direction = np.zeros(len(columns))
        direction[columns.index(check["feature"])] = 1.0
    center = np.asarray([[point[column] for column in columns] for point in check["points"]], dtype=float)
    if "working_stencil" in check:
        low, mapped_center, high = np.asarray(check["working_stencil"], dtype=float)
        if low.shape != center.shape or high.shape != center.shape or not np.array_equal(mapped_center, center):
            raise ValueError("Working response stencil does not match its declared centers")
        collapsed = np.all(low == center, axis=1) | np.all(high == center, axis=1)
    else:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            delta = check["step"] * direction
            low, high = center - delta, center + delta
        active = direction != 0
        collapsed = np.any((low[:, active] == center[:, active]) | (high[:, active] == center[:, active]), axis=1)
    if not np.any(direction) or collapsed.any():
        raise ValueError("Response stencil collapses at the declared step in this coordinate")
    stencil = (low, center, high)
    for points in stencil:
        validate_input_domain(points, variables)
        if not region_mask(points, domain).all():
            raise ValueError("Response stencil outside the declared original-coordinate domain")
    return stencil, direction


def scientific_stencil(variables, check):
    """The authored points and width in working coordinates before rounding."""
    from .units import _decimal_fraction, _read_coefficient

    if "exact_working_stencil" in check:
        return (tuple([[_read_coefficient(value) for value in row] for row in part]
                      for part in check["exact_working_stencil"]), _read_coefficient(check["exact_step"]))
    columns = [v["column"] for v in variables]
    direction = [int(column == check["feature"]) if "feature" in check else _decimal_fraction(check["direction"][column])
                 for column in columns]
    step = _decimal_fraction(check["step"])
    points = [[_decimal_fraction(point[column]) for column in columns] for point in check["points"]]
    return (tuple([[value + side * step * delta for value, delta in zip(row, direction, strict=True)] for row in points]
                  for side in (-1, 0, 1)), step)


def response_denominator(step, order):
    if order not in (1, 2) or not np.isfinite(step) or step <= 0:
        raise ValueError("Response stencil requires order 1 or 2 and a positive finite step")
    with np.errstate(over="ignore", under="ignore"):
        denominator = 2 * np.float64(step) if order == 1 else np.float64(step) ** 2
    if not np.isfinite(denominator) or denominator == 0:
        raise ValueError("Response stencil denominator is not representable at the declared step")
    return float(denominator)


def exact_response_denominator(step, order):
    from .units import _read_coefficient

    width = _read_coefficient(str(step)) if isinstance(step, (int, float, str)) else step
    return 2 * width if order == 1 else width**2


def stencil_difference(low, center, high, order, denominator):
    """Subtract before scaling to preserve small differences at large offsets."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        change = high - low if order == 1 else (high - center) - (center - low)
        return change / denominator


def response_term(values, term):
    """Apply a response to predictions or columns of a linear design."""
    selected = np.asarray(values)[term["indices"]]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if "order" in term:
            return stencil_difference(*selected, term["order"], term["denominator"]) * term.get("multiplier", 1.0)
        return np.asarray(term["coefficients"]) @ selected


def requested_response_constraints(limits):
    names = []
    if limits.get("probes"):
        names.append("probes")
    if limits.get("response_bounds", [None, None]) != [None, None]:
        names.append("response_bounds")
    if limits.get("response_checks"):
        names.append("response_checks")
    return names


def response_enforcement(limits, capabilities):
    """Resolve common intent against the adapter's declared default and supported stages."""
    requested = limits.get("response_enforcement")
    if requested is not None and (not isinstance(requested, str) or requested not in {"hard", "soft"}):
        raise ValueError("response_enforcement must be null, hard or soft")
    if limits.get("response_mode", "search") != "search":
        if requested is not None:
            raise ValueError("Explicit response_enforcement cannot be combined with filter mode")
        return {"requested": None, "effective": "post_filter", "stage": "after search"}
    if not requested_response_constraints(limits):
        return {"requested": requested, "effective": "not_requested", "stage": "none"}
    declaration = capabilities.get("response_enforcement", {})
    effective = requested if requested is not None else declaration.get("default")
    if requested is not None and requested not in declaration.get("supported", []):
        raise NotImplementedError(f"Requested {requested} response enforcement is unsupported by this adapter; no conversion or fallback")
    return {"requested": requested, "effective": effective or "adapter_default_not_declared",
            "stage": declaration.get("stage", "not declared"),
            "scope": "declared finite points only; different defaults are not equivalent enforcement"}


def response_intent(constraints, mode=None):
    """The resolved public intent used by common evaluation and explicit fitting."""
    if mode is None:
        mode = constraints.get("response_mode", "search")
    return "filter" if mode == "filter" else constraints.get("response_enforcement") or "hard"


def response_span(X, direction, step):
    """Train extent along the finite-response direction, in its path coordinate."""
    largest = max(abs(direction))
    unit_direction = direction / largest
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        projection = (X @ unit_direction) / float(unit_direction @ unit_direction)
        span = float(max(np.ptp(projection) / largest, step))
    if not np.isfinite(span) or span <= 0:
        raise ValueError("Train response scale is not representable in the declared path coordinate")
    return span


def response_input_domain(request):
    """Independent working bounds for observations and prepared authored probes."""
    from .coordinates import additional_execution_region

    return additional_execution_region({
        "variables": request.variables, "execution_domain": getattr(request, "domain", None),
        "input_geometry": getattr(request, "input_geometry", None),
    })


def compile_response_constraints(request):
    """Return points and bounded linear combinations of their predictions."""
    scale = float(signal_scale(request.y))
    if not np.isfinite(scale) or scale <= 0:
        scale = max(float(np.max(np.abs(request.y))), 1.0)
    columns = [v["column"] for v in request.variables]
    points, exact_points, terms, lookup = [], [], [], {}
    target_bounds = request.target.get("domain") or [None, None]
    exact_target = request.limits.get("exact_target_domain", target_bounds)
    target_points = {}
    generated_domain = getattr(request, "domain", None)
    authored_domain = response_input_domain(request)

    def point(values, domain, exact=None):
        values = tuple(float(x) for x in values)
        exact = tuple(str(Fraction(value)) for value in values) if exact is None else tuple(map(str, exact))
        key = (values, exact)
        matrix = np.asarray([values])
        validate_input_domain(matrix, request.variables)
        if not region_mask(matrix, domain).all():
            raise ValueError("Response point outside the declared input domain")
        if key not in lookup:
            lookup[key] = len(points)
            points.append(list(values))
            exact_points.append(list(exact))
        return lookup[key]

    def term(indices, bounds, name, term_scale=scale, *, role="response", exact_bounds=None, **stencil):
        if not np.isfinite(term_scale) or term_scale <= 0:
            raise ValueError("Response objective scale is not representable; revise coordinates or finite step")
        terms.append(dict(indices=indices, lower=bounds[0], upper=bounds[1], scale=float(term_scale),
                          exact_bounds=[None if bound is None else str(bound)
                                        for bound in (bounds if exact_bounds is None else exact_bounds)],
                          name=name, role=role, **(stencil or {"coefficients": [1.0]})))

    # Standalone support and response observations have distinct origins.
    for row in request.limits.get("domain_probes", []):
        i = point([row[c] for c in columns], authored_domain)
        target_points[i] = "target_domain_validity"
    probes = request.limits.get("probes", [])
    for row, exact in zip(probes, request.limits.get("exact_probes", [None] * len(probes)), strict=True):
        i = point([row[c] for c in columns], authored_domain, exact)
        bounds = request.limits.get("response_bounds", [None, None])
        role = "prediction_validity" if bounds == [None, None] else "response"
        term([i], bounds, "probe_response", role=role, exact_bounds=request.limits.get("exact_response_bounds"))
        target_points.setdefault(i, "target_domain")
    for check in request.limits.get("response_checks", []):
        domain = authored_domain if "working_stencil" in check else generated_domain
        stencil, direction = response_stencil(request.variables, check, domain=domain)
        exact_stencil, exact_step = scientific_stencil(request.variables, check)
        h, order = check["step"], check["order"]
        denominator = response_denominator(h, order)
        span = check.get("train_span")
        if span is None:
            if "source_direction" in check:
                raise ValueError("Mapped response requires the frozen original-coordinate Train span")
            span = response_span(np.asarray(request.X), direction, h)
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            response_scale = scale / span if order == 1 else (scale / span) / span
        bound = -float(check["tolerance"])
        exact_bound = -declared_response_number(check.get("exact_tolerance", check["tolerance"]))
        bounds = [bound, None] if check["sign"] == 1 else [None, -bound]
        exact_bounds = [exact_bound, None] if check["sign"] == 1 else [None, -exact_bound]
        for row, precise in zip(zip(*stencil, strict=True), zip(*exact_stencil, strict=True), strict=True):
            indices = [point(values, domain, exact) for values, exact in zip(row, precise, strict=True)]
            term(indices, bounds, check.get("name", "response"), response_scale,
                 order=order, step=str(exact_step), denominator=denominator, exact_bounds=exact_bounds)
            for i in indices:
                target_points.setdefault(i, "target_domain")
    if target_bounds != [None, None]:
        for i, name in target_points.items():
            term([i], target_bounds, name, role="target_support", exact_bounds=exact_target)
    return dict(points=points, exact_points=exact_points, terms=terms, data_scale=scale, target_domain=exact_target)


def point_excess(value, bounds):
    """Distance outside the executable bounds of an individual point value."""
    low, high = bounds
    with np.errstate(over="ignore", invalid="ignore"):
        return np.maximum(0., np.maximum(low - value if low is not None else 0.,
                                         value - high if high is not None else 0.))


def _response_values(predictions, compiled, equation, variables, *, hard=True, check_portable=False):
    values = np.asarray(predictions, dtype=float)
    if values.shape != (len(compiled["points"]),) or not np.isfinite(values).all():
        raise InvalidResponse("Invalid response constraint points; no rows may be discarded")
    result = np.asarray([response_term(values, term) for term in compiled["terms"]])
    evidence = {}
    if equation is not None:
        from .response_arithmetic import stencil_response

        columns = [variable["id"] for variable in variables]
        points = scientific_points(compiled)
        portable = {}
        if check_portable:
            from .expressions import evaluate

            indices = sorted({
                term["indices"][0] for term in compiled["terms"]
                if "order" not in term and term.get("coefficients") == [1.]
                and (term["lower"] is not None or term["upper"] is not None)
            })
            if indices:
                replay = evaluate(equation, np.asarray(compiled["points"])[indices], variables)
                if not np.isfinite(replay).all():
                    raise InvalidResponse("Invalid executable response constraint points")
                portable = dict(zip(indices, replay, strict=True))
        for index, term in enumerate(compiled["terms"]):
            if "order" not in term and term.get("coefficients") != [1.0]:
                continue
            low, high = term["lower"], term["upper"]
            order = term.get("order", 0)
            denominator = exact_response_denominator(term["step"], order) if order else 1.
            response, status, amount = stencil_response(
                [equation], columns, [points[i] for i in term["indices"]],
                order, denominator, term.get("exact_bounds", (low, high)),
                domain=compiled.get("target_domain"),
            )
            if status not in {"pass", "fail"}:
                raise InvalidResponse("Numerically unresolved response or guard at a declared point")
            if order == 0 and (hard or term["role"] != "response") and (low is not None or high is not None):
                actual = max((result[index], portable.get(term["indices"][0], result[index])),
                             key=lambda value: point_excess(value, (low, high)))
                excess = point_excess(actual, (low, high))
                if excess > 0:
                    response, status, amount = actual, "fail", max(excess, amount)
            evidence[index] = (status, amount)
            if status == "fail":
                if low is not None and response == low:
                    response = np.nextafter(low, -np.inf)
                if high is not None and response == high:
                    response = np.nextafter(high, np.inf)
            result[index] = response
    return result, evidence


def response_values(predictions, compiled, *, normalized=True, equation=None, variables=None, check_portable=False):
    """Signed term values for fitting; optionally enclose the current equation."""
    raw, certified = _response_values(predictions, compiled, equation, variables, check_portable=check_portable)
    result = raw
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if normalized:
            scales = np.asarray([term["scale"] for term in compiled["terms"]])
            result = raw / scales
            for index, (state, _) in certified.items():
                if state != "fail":
                    continue
                low, high = (compiled["terms"][index][name] for name in ("lower", "upper"))
                if low is not None and raw[index] < low and result[index] >= low / scales[index]:
                    result[index] = np.nextafter(low / scales[index], -np.inf)
                if high is not None and raw[index] > high and result[index] <= high / scales[index]:
                    result[index] = np.nextafter(high / scales[index], np.inf)
    if not np.isfinite(result).all():
        raise InvalidResponse("Nonfinite response combination")
    return result


def equation_response_steps(equations, variables, compiled, *, weights=None):
    """Rounded stencil entries of a linear design, before coefficient fitting."""
    from .response_arithmetic import stencil_response

    columns = [variable["id"] for variable in variables]
    points = scientific_points(compiled)
    result = {}
    for index, term in enumerate(compiled["terms"]):
        if "order" in term:
            value, _, _ = stencil_response(
                equations, columns, [points[i] for i in term["indices"]],
                term["order"], exact_response_denominator(term["step"], term["order"]),
                (None, None), weights=weights,
            )
            result[index] = np.nan if value is None else value
    return result


def scientific_points(compiled):
    from .units import _read_coefficient

    return ([[_read_coefficient(part) for part in point] for point in compiled["exact_points"]]
            if "exact_points" in compiled else compiled["points"])


def _raw_bounds(terms):
    lower = np.asarray([t["lower"] if t["lower"] is not None else -np.inf for t in terms])
    upper = np.asarray([t["upper"] if t["upper"] is not None else np.inf for t in terms])
    return lower, upper


def response_bounds(compiled, *, normalized=True):
    """Bounds in the same coordinate as response_values; no extra tolerance."""
    lower, upper = _raw_bounds(compiled["terms"])
    if np.any(lower > upper):
        raise ValueError("Contradictory response constraint bounds")
    # Independently declared hard bounds on the same output still have to
    # intersect. Keep their terms separate so the evidence retains each role.
    single_point = {}
    for term, low, high in zip(compiled["terms"], lower, upper, strict=True):
        if term.get("coefficients") == [1.0] and len(term["indices"]) == 1:
            [index] = term["indices"]
            previous_low, previous_high = single_point.get(index, (-np.inf, np.inf))
            intersection = max(low, previous_low), min(high, previous_high)
            if intersection[0] > intersection[1]:
                raise ValueError("Contradictory response constraint bounds")
            single_point[index] = intersection
    if normalized:
        scale = np.asarray([t["scale"] for t in compiled["terms"]])
        resolved = []
        for bound in (lower, upper):
            with np.errstate(over="ignore", under="ignore"):
                scaled = bound / scale
            if np.any(np.isfinite(bound) & ((~np.isfinite(scaled)) | ((scaled == 0) & (bound != 0)))):
                raise ValueError("Finite response bounds are not representable in the normalized objective")
            resolved.append(scaled)
        lower, upper = resolved
    return lower, upper


def response_feasible(predictions, compiled, *, equation=None, variables=None, hard=True, check_portable=False):
    """Finite declared conditions only, in original units without relaxation."""
    try:
        values, certified = _response_values(predictions, compiled, equation, variables,
                                             hard=hard, check_portable=check_portable)
    except InvalidResponse:
        return False
    lower, upper = _raw_bounds(compiled["terms"])
    feasible = np.isfinite(values) & (values >= lower) & (values <= upper)
    for index, (state, _) in certified.items():
        feasible[index] = state == "pass"
    return bool(feasible.all())


def response_residuals(predictions, compiled, *, equation=None, variables=None):
    """Normalized response residuals; hard target support never enters their mean."""
    values, certificates = _response_values(predictions, compiled, equation, variables, hard=False)
    if not np.isfinite(values).all():
        raise InvalidResponse("Nonfinite response combination")
    residuals = []
    for index, (value, item) in enumerate(zip(values, compiled["terms"], strict=True)):
        low, high = item["lower"], item["upper"]
        violation = certificates[index][1] if index in certificates else max(
            0.0, low-value if low is not None else 0.0, value-high if high is not None else 0.0,
        )
        if item["role"] != "response":
            if (certificates[index][0] == "fail" if index in certificates else violation > 0):
                raise InvalidResponse("Prediction violates hard target support at response points")
            continue
        residuals.append(violation/item["scale"])
    return np.asarray(residuals) / np.sqrt(len(residuals)) if residuals else np.empty(0)


def response_penalty(predictions, compiled):
    """Reference loss for parity checks; invalid values are never discarded."""
    try:
        residuals = response_residuals(predictions, compiled)
    except ValueError:
        return float("inf")
    return float(residuals @ residuals)


def inward_response_bounds(lower, upper):
    """Numerical solver retry bounds; never use these for acceptance tests.

    Inputs are normalized bounds. Tighten inequalities by 1e-9 of their scale,
    capped at a quarter interval width; equalities remain unchanged. This may
    make a boundary-only feasible set empty, so retain original feasible points.
    """
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if np.any(lower > upper):
        raise ValueError("Contradictory response constraint bounds")
    margin = 1e-9 * np.maximum(1.0, np.maximum(
        np.where(np.isfinite(lower), abs(lower), 0.0),
        np.where(np.isfinite(upper), abs(upper), 0.0)))
    margin = np.minimum(margin, (upper - lower) / 4)
    equal = lower == upper
    return np.where(equal, lower, lower + margin), np.where(equal, upper, upper - margin)
