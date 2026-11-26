"""Variance decomposition under a declared independent input distribution."""

from math import isfinite
from sys import float_info

import numpy as np

from ..data import input_variables, public_unit
from .numerical import public_points, public_prediction


def validate_sobol_request(request, schema):
    """Validate distribution ranges against the public coordinate declaration."""
    if not isinstance(request, dict) or set(request) != {"independent_uniform", "base_size", "seed"}:
        raise ValueError("Sobol requires independent_uniform bounds in public units, base_size, and seed")
    variables = input_variables(schema)
    columns = [variable["column"] for variable in variables]
    distributions = request["independent_uniform"]
    count, seed = request["base_size"], request["seed"]
    if (not columns or not isinstance(distributions, dict) or set(distributions) != set(columns)
            or type(count) is not int or not 64 <= count <= 8192 or count & (count - 1)
            or count * (len(columns) + 2) > 131072
            or type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError("Sobol needs every public input, a power-of-two base_size 64..8192 within the design limit, and a uint32 seed")
    lower, upper = [], []
    for variable in variables:
        entry = distributions[variable["column"]]
        if (not isinstance(entry, dict) or set(entry) != {"bounds", "unit"} or not entry["unit"]
                or entry["unit"] != public_unit(schema, variable)):
            raise ValueError("Sobol uniform bounds need the declared public input unit")
        bounds = entry["bounds"]
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(type(value) not in (int, float) or abs(value) > float_info.max or not isfinite(value) for value in bounds)
                or not bounds[0] < bounds[1]):
            raise ValueError("Sobol uniform lower and upper bounds must be finite and distinct")
        lower.append(bounds[0])
        upper.append(bounds[1])
    return columns, lower, upper


def sobol_indices(request, prediction, schema):
    """Jansen S1 and ST with a scrambled Sobol A/B design and no missing-row substitution."""
    from scipy import __version__ as scipy_version
    from scipy.stats import qmc

    columns, lower, upper = validate_sobol_request(request, schema)
    count, seed = request["base_size"], request["seed"]
    result = {"request": request, "columns": columns, "method": "Jansen first- and total-order",
              "design": "SciPy scrambled Sobol, independent uniform transform of 2d coordinates",
              "scipy_version": scipy_version, "base_size": count, "seed": seed, "rows": [],
              "scope": "Variance shares for the declared independent uniform inputs, conditional on the frozen equation and coefficients."}
    if prediction is None:
        return {**result, "outcome": "unavailable", "reason": "A bound numerical equation is required"}
    unit = qmc.Sobol(d=2 * len(columns), scramble=True, seed=seed).random_base2(count.bit_length() - 1)
    lower, upper = np.asarray(lower), np.asarray(upper)
    a, b = [sample * upper + (1.0 - sample) * lower for sample in np.split(unit, 2, axis=1)]
    evaluations = {}

    def evaluate(name, points):
        coordinates, _ = public_points(points, schema)
        values, valid, *_ = public_prediction(prediction.record, coordinates, schema)
        evaluations[name] = {"n_valid": int(valid.sum()), "invalid_indices": np.flatnonzero(~valid).tolist()}
        return values

    ya, yb = evaluate("A", a), evaluate("B", b)
    hybrids = []
    for index, column in enumerate(columns):
        hybrid = a.copy()
        hybrid[:, index] = b[:, index]
        hybrids.append(evaluate("AB:" + column, hybrid))
    result["evaluations"] = evaluations
    if any(entry["n_valid"] != count for entry in evaluations.values()):
        return {**result, "outcome": "unavailable", "reason": "At least one declared design point was not valid; the declared distribution was not truncated"}
    scale = max(float(np.max(np.abs(ya))), float(np.max(np.abs(yb))), *(float(np.max(np.abs(y))) for y in hybrids))
    if scale == 0:
        return {**result, "outcome": "unavailable", "reason": "Sample output variance is zero"}
    normalized = np.r_[ya / scale, yb / scale]
    variance = float(np.var(normalized))
    if variance <= 0:
        return {**result, "outcome": "unavailable", "reason": "Sample output variance is numerically unresolved"}
    result.update(outcome="ok", output_normalization=scale, normalized_variance=variance)
    for i, (column, y) in enumerate(zip(columns, hybrids, strict=True)):
        from_b = float(np.mean(np.square(yb / scale - y / scale)) / 2)
        from_a = float(np.mean(np.square(ya / scale - y / scale)) / 2)
        first, total = 1.0 - from_b / variance, from_a / variance
        if not isfinite(first) or not isfinite(total):
            return {**result, "outcome": "unavailable", "rows": [],
                    "reason": "At least one index is not numerically representable"}
        result["rows"].append({"column": column, "index": i, "first_order": first, "total_order": total,
                               "normalized_first_complement": from_b, "normalized_total_numerator": from_a})
    return result
