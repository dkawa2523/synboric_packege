"""Common unit-scaled numerical summaries and error/complexity dominance."""

import math
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction

import numpy as np


@dataclass(frozen=True)
class PointMetric:
    label: str
    latex: str
    difference_unit: bool
    minimize: bool
    roles: tuple
    absolute_quantile: float | None = None

    def rank(self, value):
        return value if self.minimize else -value

    def improvement(self, reference, candidate):
        return self.rank(reference) - self.rank(candidate)

    def heading(self, unit):
        return f"{self.label} [{unit if self.difference_unit else '1'}]"


_ERROR_ROLES = ("report", "selection", "threshold")
POINT_METRICS = {
    "rmse": PointMetric("RMSE", r"\mathrm{RMSE}", True, True, _ERROR_ROLES),
    "mae": PointMetric("MAE", r"\mathrm{MAE}", True, True, _ERROR_ROLES),
    "r2": PointMetric("R²", r"R^2", False, False, ("report",)),
    "abs_error_p95": PointMetric("P95 absolute error", r"Q_{0.95}(|e|)", True, True, _ERROR_ROLES, 0.95),
}
ERROR_METRICS = tuple(key for key, spec in POINT_METRICS.items() if spec.difference_unit)


def resolve_metric(metric, role):
    allowed = tuple(key for key, spec in POINT_METRICS.items() if role in spec.roles)
    if not isinstance(metric, str) or metric not in allowed:
        raise ValueError(f"Error metric for {role} must be one of {allowed}")
    return metric


def resolve_scoring(options):
    """Resolve point-prediction selection and reported metrics before labels are scored."""
    if not isinstance(options, dict) or set(options) - {"primary", "report"}:
        raise ValueError("scoring accepts primary and report")
    primary = resolve_metric(options.get("primary", "rmse"), "selection")
    report = options.get("report", list(dict.fromkeys(("rmse", "mae", "r2", primary))))
    if (not isinstance(report, list) or not all(isinstance(metric, str) and metric in POINT_METRICS for metric in report)
            or len(set(report)) != len(report) or primary not in report):
        raise ValueError("scoring.report must name unique supported metrics and include primary")
    return {"primary": primary, "report": list(report)}


def resolve_comparison_risk(options):
    """Freeze the observation weights shared by point metrics and paired contrasts."""
    if not isinstance(options, dict):
        raise ValueError("comparison_risk must be an object")
    risk = {"aggregation": "rows", **options}
    if (set(risk) - {"aggregation", "group_column"}
            or risk["aggregation"] not in ("rows", "equal_groups")):
        raise ValueError("comparison_risk accepts rows or equal_groups with a group_column")
    if risk["aggregation"] == "equal_groups":
        if not isinstance(risk.get("group_column"), str) or not risk["group_column"].strip():
            raise ValueError("Equal-group comparison_risk needs an explicit target-free group_column")
    elif "group_column" in risk:
        raise ValueError("Row comparison_risk does not use group_column; no setting is silently ignored")
    return risk


def empirical_tail_ranks(count, confidence):
    """Return the one-based equal-tail inverse-CDF ranks and expected tail count."""
    tail_count = count * (1 - Fraction(str(confidence))) / 2
    if tail_count < 1 or 2 * tail_count >= count:
        raise ValueError("Insufficient planned draws to resolve both requested percentile tails")
    return (math.ceil(tail_count), math.ceil(count - tail_count)), float(tail_count)


def empirical_endpoints(values, ranks):
    """Select the two observed draw values without interpolation."""
    indices = np.asarray(ranks) - 1
    return np.partition(values, indices)[indices].tolist()


def comparison_weights(risk, labels, n_rows):
    """Weights for a pre-fixed subset, before any candidate validity is known."""
    if risk["aggregation"] == "rows":
        return np.ones(n_rows)
    labels = np.asarray(labels)
    if labels.shape != (n_rows,):
        raise ValueError("Equal-group risk requires aligned frozen group labels")
    if not n_rows:
        return np.empty(0)
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse]


def comparison_risk_summary(risk, labels, n_rows, *, group_universe=None):
    result = {**risk, "n_rows": int(n_rows), "subset_policy": "IDs fixed before candidate validity; groups rebalanced within each subset"}
    if risk["aggregation"] == "equal_groups":
        values, counts = np.unique(np.asarray(labels), return_counts=True)
        result.update(n_groups=len(values), groups=[{"group": str(v), "n_rows": int(n)}
                                                   for v, n in zip(values, counts, strict=True)])
        parent = set(str(v) for v in np.unique(labels if group_universe is None else group_universe))
        result.update(parent_group_count=len(parent), missing_groups=sorted(parent - set(str(v) for v in values)))
    return result


def _inverse_cdf_indices(weights, probabilities, group_sizes=None):
    if np.all(weights == weights[0]):
        return [math.ceil(len(weights) * probability) - 1 for probability in probabilities]

    cdf = np.cumsum(weights / weights.max())
    total = cdf[-1]
    # Check exact mass only within the rounding envelope around a rank boundary.
    margin = 4 * len(weights) * np.finfo(float).eps * total
    exact_total = None

    def exact_mass(stop):
        if group_sizes is not None:
            sizes, counts = np.unique(group_sizes[:stop], return_counts=True)
            return sum(Fraction(int(count), int(size)) for size, count in zip(sizes, counts, strict=True))
        return sum(Fraction(float(weight)) for weight in weights[:stop])

    indices = []
    for probability in probabilities:
        target = float(probability) * total
        low = int(np.searchsorted(cdf, target - margin, side="left"))
        high = min(int(np.searchsorted(cdf, target + margin, side="left")), len(weights) - 1)
        if low < high:
            if exact_total is None:
                exact_total = exact_mass(len(weights))
            exact_target = probability * exact_total
            while low < high:
                middle = (low + high) // 2
                if exact_mass(middle + 1) >= exact_target:
                    high = middle
                else:
                    low = middle + 1
        indices.append(low)
    return indices


def residual_summary(y, prediction, *, valid, weights=None, tolerance=None, group_sizes=None):
    """Bias, absolute-error tails and declared exceedance on every target row."""
    y, prediction, valid = np.asarray(y), np.asarray(prediction), np.asarray(valid, dtype=bool)
    result = {"n_rows": int(len(y)), "n_valid": int(valid.sum()), "residual_definition": "observed minus predicted",
              "bias": None, "absolute_error_quantiles": [], "quantile_method": "weighted inverse empirical CDF",
              "tolerance": tolerance, "exceedance_fraction": None, "reason": None}
    if tolerance is not None and (not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError("Residual tolerance must be finite nonnegative in the target working unit")
    if (not len(y) or y.shape != prediction.shape or valid.shape != y.shape or not valid.all()
            or not np.isfinite(y).all() or not np.isfinite(prediction).all()):
        return {**result, "reason": "Incomplete/nonfinite coverage; no target rows removed"}
    roots, mass = _weight_roots(weights, y.shape)
    active = roots > 0
    with np.errstate(over="ignore", invalid="ignore"):
        residual = y[active] - prediction[active]
    direct = np.isfinite(residual).all()
    scale = (float(np.max(abs(residual))) if direct else
             max(float(np.max(abs(y[active]))), float(np.max(abs(prediction[active]))))) or 1.0
    error = residual / scale if direct else y[active] / scale - prediction[active] / scale
    bias = _mean(error, roots[active], mass) * scale
    result["bias"] = float(bias) if np.isfinite(bias) else None
    # Overflowed differences sort above every representable absolute error.
    absolute = abs(residual)
    order = np.argsort(absolute, kind="stable")
    probabilities = sorted({Fraction(percent, 100) for percent in (50, 90, 95, 99)} |
                           {Fraction(str(s.absolute_quantile)) for s in POINT_METRICS.values() if s.absolute_quantile is not None})
    masses = np.ones(len(order)) if weights is None else np.asarray(weights)[active][order]
    sizes = None if group_sizes is None else group_sizes[active][order]
    for probability, index in zip(probabilities, _inverse_cdf_indices(masses, probabilities, sizes), strict=True):
        value = absolute[order[index]]
        result["absolute_error_quantiles"].append({"probability": float(probability), "value": float(value) if np.isfinite(value) else None})
    if tolerance is not None:
        result["exceedance_fraction"] = _mean((absolute > tolerance).astype(float), roots[active], mass)
    if result["bias"] is None or any(q["value"] is None for q in result["absolute_error_quantiles"]):
        result["reason"] = "Some summaries are outside float64; unavailable values are retained"
    return result


def score_prediction(y, prediction, *, valid, risk, labels=None, tolerance=None, group_universe=None):
    weights = comparison_weights(risk, labels, len(y))
    sizes = None
    if risk["aggregation"] == "equal_groups":
        _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
        sizes = counts[inverse]
    residuals = residual_summary(y, prediction, valid=valid, weights=weights, tolerance=tolerance, group_sizes=sizes)
    tails = {q["probability"]: q["value"] for q in residuals["absolute_error_quantiles"]}
    scores = prediction_metrics(y, prediction, valid=valid, weights=weights)
    for key, spec in POINT_METRICS.items():
        if spec.absolute_quantile is None:
            continue
        scores[key] = tails.get(spec.absolute_quantile)
        if tails and scores[key] is None:
            scores["reason"] = "; ".join(filter(None, (scores["reason"], f"{spec.label} outside representable range")))
    return {**scores, "risk": comparison_risk_summary(risk, labels, len(y), group_universe=group_universe),
            "residual_summary": residuals}


def public_prediction_metrics(values, schema):
    """Convert saved errors, signed bias and tails to the public target coordinates."""
    from .data import public_unit
    from .units import output_difference, output_width

    def convert(value, operation):
        if value is None or not np.isfinite(value):
            return None
        try:
            mapped = float(operation(value, schema))
        except ValueError:
            return None
        return mapped if np.isfinite(mapped) else None

    if values is None:
        return None
    result = dict(values)
    for key in ERROR_METRICS:
        if values.get(key) is not None:
            result[key] = convert(values[key], output_width)
            if result[key] is None:
                result["reason"] = "Saved metric cannot be represented in the public unit"
    if values.get("residual_summary") is not None:
        summary = deepcopy(values["residual_summary"])
        unavailable = []
        summary["bias"] = convert(summary.get("bias"), output_difference)
        if values["residual_summary"].get("bias") is not None and summary["bias"] is None:
            unavailable.append("bias")
        for key in ("tolerance",):
            summary[key] = convert(summary.get(key), output_width)
            if values["residual_summary"].get(key) is not None and summary[key] is None:
                unavailable.append(key)
        for quantile in summary.get("absolute_error_quantiles", []):
            original = quantile.get("value")
            quantile["value"] = convert(quantile.get("value"), output_width)
            if original is not None and quantile["value"] is None:
                unavailable.append("absolute_error_quantile")
        summary["unit"] = public_unit(schema, schema["target"])
        if unavailable:
            summary["reason"] = "Saved working quantity cannot be represented in public units: " + ", ".join(unavailable)
        result["residual_summary"] = summary
    return result


def _weight_roots(weights, shape):
    weights = np.ones(shape) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != shape or not np.isfinite(weights).all() or (weights < 0).any() or not (weights > 0).any():
        raise ValueError("Metric weights must be finite nonnegative with positive total mass")
    # Root before normalization preserves tiny weight ratios and avoids an
    # overflowing sum of otherwise finite weights.
    roots = np.sqrt(weights) / np.sqrt(weights.max())
    return roots, float(np.sum(roots * roots))


def weighted_rms(values, *, weights=None):
    """Weighted norm without squaring dimensional tiny/huge values."""
    values = np.asarray(values, dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("RMS needs nonempty finite values")
    roots, mass = _weight_roots(weights, values.shape)
    return _rms_roots(values, roots, mass)


def _mean(values, roots, mass):
    return float(np.sum((roots * (roots * values)) / mass))


def prediction_metrics(y, prediction, *, valid=None, weights=None):
    """Incomplete coverage never becomes an intersection-only or zero score."""
    y, prediction = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    if (
        not len(y)
        or prediction.shape != y.shape
        or not np.isfinite(prediction).all()
        or not np.isfinite(y).all()
        or (valid is not None and not np.asarray(valid).all())
    ):
        return dict(rmse=None, mae=None, r2=None, reason="empty/nonfinite/invalid prediction; all rows retained")
    roots, mass = _weight_roots(weights, y.shape)
    # Validate ALL rows above, including zero-weight nonfinite/invalid values.
    # Only positive-weight rows may set arithmetic scale/centering afterwards.
    active = roots > 0
    y, prediction, roots = y[active], prediction[active], roots[active]
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        residual = y - prediction
        multiplier = 1.0
        if not np.isfinite(residual).all():
            multiplier = float(max(np.max(abs(y)), np.max(abs(prediction))))
            residual = y / multiplier - prediction / multiplier
        nonzero = np.any(residual != 0)
        try:
            rms = _rms_roots(residual, roots, mass)
        except FloatingPointError:
            rms = np.nan
        rmse = rms * multiplier
        mae = _mean(abs(residual), roots, mass) * multiplier
        rmse = float(rmse) if np.isfinite(rmse) and (rmse != 0 or not nonzero) else None
        mae = float(mae) if np.isfinite(mae) and (mae != 0 or not nonzero) else None
        centered = y - y.flat[0]
        center_multiplier = 1.0
        if not np.isfinite(centered).all():
            center_multiplier = float(np.max(abs(y)))
            centered = y / center_multiplier
        centered = centered - _mean(centered, roots, mass)
        try:
            deviation = _rms_roots(centered, roots, mass)
            r2 = None
            if deviation > 0 and np.isfinite(rms):
                # Divide before restoring dimensional scales. The ratio can fit
                # even when the error or target spread exceeds float64.
                mantissa, exponent = np.frexp([rms, multiplier, deviation, center_multiplier])
                ratio = np.ldexp(mantissa[0] * mantissa[1] / (mantissa[2] * mantissa[3]),
                                 int(exponent[0]) + int(exponent[1]) - int(exponent[2]) - int(exponent[3]))
                score = 1 - np.square(ratio)
                r2 = float(score) if np.isfinite(score) else None
        except FloatingPointError:
            r2 = None
    scores = {"rmse": rmse, "mae": mae, "r2": r2}
    missing = [name.upper() for name, value in scores.items() if value is None]
    reason = ", ".join(missing) + " undefined or outside representable range" if missing else None
    return {**scores, "reason": reason}


def squared_error_contrast(observed, left, right):
    """Represent left-minus-right squared errors as a significand and binary exponent."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        left_half, right_half = left * 0.5, right * 0.5
        midpoint = left_half + right_half
        right_part = midpoint - left_half
        rounding = (left_half - (midpoint - right_part)) + (right_half - right_part)
        center = (observed - midpoint) - rounding
        center_overflow = np.isinf(center)
        center = np.where(center_overflow, observed * 0.5 - midpoint * 0.5 - rounding * 0.5, center)
        center_scale = np.where(center_overflow, 2, 1)
        # Halving a subnormal prediction can lose a last bit. Recover that
        # contribution in the unhalved center where it can affect the result.
        subnormal_center = abs(center) < np.finfo(float).tiny
        half_loss = (left - left_half * 2) + (right - right_half * 2)
        center = np.where(subnormal_center, center * 2 - half_loss, center)
        center_scale = np.where(subnormal_center, 0, center_scale)

        delta = right - left
        delta_overflow = np.isinf(delta)
        delta = np.where(delta_overflow, right_half - left_half, delta)
        a, da = np.frexp(delta)
        b, db = np.frexp(center)
    return a * b, da + db + center_scale + delta_overflow


def mean_squared_error_contrast(significand, exponent, *, weights=None):
    """Reduce the same signed contrasts without requiring each row to fit float64."""
    if not significand.size or not np.isfinite(significand).all():
        return None, "Undefined squared-error contrast; no rows removed"
    roots, mass = _weight_roots(weights, significand.shape)
    active = (roots > 0) & (significand != 0)
    if not active.any():
        return 0.0, None
    scaled_weights, weight_exponent = np.frexp(roots[active])
    powers = exponent[active] + 2 * weight_exponent
    shift = int(powers.max())
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        terms = np.ldexp(significand[active] * scaled_weights**2, powers - shift)
        normalized = float(terms.sum()) / mass
        value = np.ldexp(normalized, shift)
    if normalized == 0:
        return None, "Squared-loss contrast unresolved by float64 cancellation/underflow"
    if not np.isfinite(value) or value == 0:
        return None, "Squared target-unit contrast outside the representable float64 range"
    return float(value), None


def _rms_roots(values, roots, mass):
    # Keep the same normalized weights: squaring roots and normalizing again
    # can lose representable contributions from extremely unequal weights.
    components = values * roots
    magnitude = float(np.max(abs(components)))
    if magnitude == 0:
        if np.any((values != 0) & (roots > 0)):
            raise FloatingPointError("RMS below representable range")
        return 0.0
    result = magnitude * float(np.sqrt(np.sum((components / magnitude) ** 2) / mass))
    if not np.isfinite(result) or result == 0:
        raise FloatingPointError("RMS outside representable range")
    return result


def _mark_pareto(rows, metric):
    from itertools import groupby

    for row in rows:
        row["pareto"] = False
    ranked = sorted((r for r in rows if r["eligible"] and all(
        r[key] is not None and np.isfinite(r[key]) for key in (metric, "n_nodes")
    )), key=lambda r: (POINT_METRICS[metric].rank(r[metric]), r["n_nodes"]))
    previous_nodes = float("inf")
    for _, group in groupby(ranked, key=lambda r: r[metric]):
        group = list(group)
        nodes = min(r["n_nodes"] for r in group)
        for row in group:
            row["pareto"] = row["n_nodes"] == nodes and nodes < previous_nodes
        previous_nodes = min(previous_nodes, nodes)
