"""Compile declared finite response conditions for native search objectives.

This is the same finite-step meaning as constraints.response_check, not a
proof of a derivative sign between points. Only Train supplies objective scales.
"""
import numpy as np

from .domains import region_mask, validate_input_domain
from .numerical_fidelity import signal_scale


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


def response_denominator(step, order):
    if order not in (1, 2) or not np.isfinite(step) or step <= 0:
        raise ValueError("Response stencil requires order 1 or 2 and a positive finite step")
    with np.errstate(over="ignore", under="ignore"):
        denominator = 2 * np.float64(step) if order == 1 else np.float64(step) ** 2
    if not np.isfinite(denominator) or denominator == 0:
        raise ValueError("Response stencil denominator is not representable at the declared step")
    return float(denominator)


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


def _response_train_span(request, check, direction):
    """Use pre-chart problem coordinates and Train only."""
    X = np.asarray(request.X)
    policy = check.get("response_scale_policy")
    if policy not in {None, "source-problem/v1"}:
        raise ValueError("Unknown frozen response-scale policy: " + str(policy))
    if "working_stencil" in check:
        if policy != "source-problem/v1":
            raise ValueError("Mapped responses require the frozen source response-scale policy")
        domain = getattr(request, "domain", None)
        if not domain or domain.get("kind") != "pullback":
            raise ValueError("Source response scale requires the frozen inverse input chart")
        columns = domain["source_domain"]["columns"]
        source_direction = check.get("source_direction", {})
        if set(source_direction) != set(columns):
            raise ValueError("Source response scale differs from the frozen source columns")
        inverse = domain["inverse"]
        X = X @ np.asarray(inverse["matrix"]).T + np.asarray(inverse["offset"])
        direction = np.asarray([source_direction[column] for column in columns], dtype=float)
    largest = max(abs(direction))
    unit_direction = direction / largest
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        projection = (X @ unit_direction) / float(unit_direction @ unit_direction)
        return max(np.ptp(projection) / largest, check["step"])


def compile_response_constraints(request):
    """Return points and bounded linear combinations of their predictions."""
    scale = float(signal_scale(request.y))
    if not np.isfinite(scale) or scale <= 0:
        scale = max(float(np.max(np.abs(request.y))), 1.0)
    columns = [v["column"] for v in request.variables]
    points, terms, lookup = [], [], {}
    target_bounds = request.target.get("domain") or [None, None]

    def point(values):
        values = tuple(float(x) for x in values)
        validate_input_domain(np.asarray([values]), request.variables)
        if values not in lookup:
            lookup[values] = len(points)
            points.append(list(values))
        return lookup[values]

    def term(indices, bounds, name, term_scale=scale, **stencil):
        if not np.isfinite(term_scale) or term_scale <= 0:
            raise ValueError("Response objective scale is not representable; revise coordinates or finite step")
        terms.append(dict(indices=indices, lower=bounds[0], upper=bounds[1], scale=float(term_scale),
                          name=name, **(stencil or {"coefficients": [1.0]})))

    # Internal validity points accompany an explicit response-search request.
    # They do not turn domain-only jobs into constrained-search requests, nor do
    # they inherit the response bounds supplied only for explicit probes.
    if requested_response_constraints(request.limits):
        for row in request.limits.get("domain_probes", []):
            i = point([row[c] for c in columns])
            if target_bounds != [None, None]:
                term([i], target_bounds, "target_domain_validity")
    for row in request.limits.get("probes", []):
        i = point([row[c] for c in columns])
        bounds = request.limits.get("response_bounds", [None, None])
        lower = [v for v in (bounds[0], target_bounds[0]) if v is not None]
        upper = [v for v in (bounds[1], target_bounds[1]) if v is not None]
        term([i], [max(lower) if lower else None, min(upper) if upper else None], "probe_response")
    for check in request.limits.get("response_checks", []):
        stencil, direction = response_stencil(request.variables, check, domain=getattr(request, "domain", None))
        h, order = check["step"], check["order"]
        denominator = response_denominator(h, order)
        span = _response_train_span(request, check, direction)
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            response_scale = scale / span if order == 1 else (scale / span) / span
        bound = -float(check["tolerance"])
        bounds = [bound, None] if check["sign"] == 1 else [None, -bound]
        for row in zip(*stencil, strict=True):
            indices = [point(values) for values in row]
            term(indices, bounds, check.get("name", "response"), response_scale,
                 order=order, denominator=denominator)
            if target_bounds != [None, None]:
                for i in indices:
                    term([i], target_bounds, "target_domain")
    return dict(points=points, terms=terms, data_scale=scale)


def response_values(predictions, compiled, *, normalized=True):
    """Signed term values for explicit constraints; retain every declared point."""
    values = np.asarray(predictions, dtype=float)
    if values.shape != (len(compiled["points"]),) or not np.isfinite(values).all():
        raise InvalidResponse("Invalid response constraint points; no rows may be discarded")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = np.asarray([
            response_term(values, term) / (term["scale"] if normalized else 1.0)
            for term in compiled["terms"]
        ])
    if not np.isfinite(result).all():
        raise InvalidResponse("Nonfinite response combination")
    return result


def response_bounds(compiled, *, normalized=True):
    """Bounds in the same coordinate as response_values; no extra tolerance."""
    lower = np.asarray([t["lower"] if t["lower"] is not None else -np.inf for t in compiled["terms"]])
    upper = np.asarray([t["upper"] if t["upper"] is not None else np.inf for t in compiled["terms"]])
    if np.any(lower > upper):
        raise ValueError("Contradictory response constraint bounds")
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


def response_feasible(predictions, compiled):
    """Finite declared conditions only, in original units without relaxation."""
    try:
        values = response_values(predictions, compiled, normalized=False)
        lower, upper = response_bounds(compiled, normalized=False)
    except ValueError:
        return False
    return bool(np.all(values >= lower) and np.all(values <= upper))


def response_residuals(predictions, compiled):
    """Normalized residual vector; squared norm equals the shared mean penalty."""
    values = response_values(predictions, compiled, normalized=False)
    residuals = []
    for value, item in zip(values, compiled["terms"], strict=True):
        low, high = item["lower"], item["upper"]
        violation = max(0.0, low-value if low is not None else 0.0, value-high if high is not None else 0.0)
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
