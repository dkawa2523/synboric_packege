"""Pure shared numerical evidence. No preparation, worker, Final or selection ownership."""

from copy import deepcopy
from fractions import Fraction

import numpy as np
import pandas as pd

from ..candidate_pool import response_fit_check
from ..constraints import check_constraints, equation_unit, prediction_constraints, response_evaluation
from ..coordinates import (
    additional_execution_region,
    authored_response_batches,
    authored_response_membership,
    displaced_readings,
    exact_probe_readings,
    execution_region,
    in_request_coordinates,
    observation_region_mask,
    prediction_schema,
    probe_coordinates,
    request_coordinates,
    source_axis_bounds,
    source_complexity,
    source_equation,
    source_input_values,
    stencil_resolution,
    working_direction,
)
from ..data import input_variables, model_output, observation_columns, public_unit, value_digest
from ..domains import region_mask, validation_constraints, within_bounds
from ..execution_views import bind_view
from ..expressions import equation_text, evaluate, inspect_equation
from ..hypotheses import (
    Prediction, _prediction_evaluation, evaluate_observed_prediction, evaluate_prediction, observed_residual_evidence,
    prediction_equations, prediction_response_view,
)
from ..metrics import prediction_metrics, score_prediction
from ..parameters import (
    free_parameter_bounds,
    free_parameter_names,
    parameter_table,
    parameter_tangent,
    with_parameters,
)
from ..profile_evidence import constraint_application
from ..units import UnresolvedUnitConversion, _decimal_fraction, coherent_unit_label, output_difference, public_to_working_coefficients, unit_policy


def input_membership(X, schema, *, original_domain_checked=False):
    """Candidate-independent input membership, separate from operand/output validity."""
    X = np.asarray(X, dtype=float)
    valid = np.isfinite(X).all(axis=1)
    for i, variable in enumerate(schema["variables"]):
        valid &= within_bounds(X[:, i], variable.get("domain"))
    if original_domain_checked:
        return valid & region_mask(X, additional_execution_region(schema))
    domain = schema.get("execution_domain")
    if domain is None and schema.get("input_geometry"):
        from ..coordinates import execution_region

        domain = execution_region(schema["input_geometry"], schema["variables"])
    return valid & region_mask(X, domain)


def public_points(points, schema):
    """Resolve explicit public points once, retaining failed conversion/domain rows."""
    columns = [v["column"] for v in input_variables(schema)]
    displayed = np.asarray(points, dtype=float)
    if displayed.ndim != 2 or displayed.shape[1] != len(columns) or not np.isfinite(displayed).all():
        raise ValueError("Explicit public input points must be finite in the declared source column order")
    X, _, source_reasons = probe_coordinates(points, schema)
    valid = np.equal(source_reasons, None)
    X[~valid] = np.nan
    descriptions = {
        "outside_declared_execution_input_domain": "Outside the separately declared working input domain",
        "outside_declared_input_domain": "Outside declared input domain in the original coordinates",
        "input_domain_membership_unresolved": "Original input domain membership is unresolved",
        "input_chart_cannot_preserve_source": "The input chart cannot preserve this original point",
        "input_coordinate_unrepresentable": "Input chart coordinate is not representable",
    }
    reasons = [None if accepted else descriptions[reason] for accepted, reason in zip(valid, source_reasons, strict=True)]
    return X, {
        "source_columns": columns, "source_points": displayed.tolist(),
        "input_units": {v["column"]: public_unit(schema, v) for v in input_variables(schema)},
        "input_valid": valid.tolist(), "input_invalid_reason": reasons,
        "input_coordinates": "source public units",
    }


def public_prediction(record, X, schema, *, source_points=None, source_units=None):
    """Use the frozen executor in the coordinate where the caller supplied the points."""
    if source_points is not None:
        variables = input_variables(schema)
        units = {v["column"]: public_unit(schema, v) for v in variables} if source_units is None else source_units
        frame = pd.DataFrame(source_points, columns=list(units))
        rows = Prediction(record, {}).evaluate_rows(frame, units=units, output_unit=public_unit(schema, schema["target"]))
        input_valid = rows["input_valid"].to_numpy(dtype=bool)
        view_valid = rows["prediction_view_valid"].to_numpy(dtype=bool, na_value=False)
        target_valid = rows["target_domain_valid"].to_numpy(dtype=bool, na_value=False)
        return (rows["prediction"].to_numpy(), rows["valid"].to_numpy(dtype=bool),
                rows["working_prediction"].to_numpy(), input_valid, input_valid & view_valid & target_valid)
    X = np.asarray(X, dtype=float)
    input_valid = input_membership(X, prediction_schema(record))
    working, valid = np.full(len(X), np.nan), np.zeros(len(X), dtype=bool)
    if input_valid.any():
        working[input_valid], valid[input_valid] = evaluate_prediction(record, X[input_valid])
    public = np.full(len(X), np.nan)
    for i in np.flatnonzero(valid):
        try:
            public[i] = model_output(working[i], schema)
        except ValueError:
            continue
    return public, valid & np.isfinite(public), working, input_valid, valid


def path_step_widths(steps):
    exact = [_decimal_fraction(step) for step in steps]
    widths = np.empty(max(len(exact) - 1, 0))
    for index, (left, right) in enumerate(zip(exact[:-1], exact[1:], strict=True)):
        try:
            widths[index] = float(right - left)
        except OverflowError:
            widths[index] = np.nan
    return widths


def path_secants(working_prediction, valid, steps, *, schema, unit):
    """Convert the working endpoint contrast before dividing; affine origins cancel."""
    prediction, valid = np.asarray(working_prediction), np.asarray(valid)
    dt = path_step_widths(steps)
    with np.errstate(all="ignore"):
        working_difference = np.diff(prediction)
    dy = np.full(len(dt), np.nan)
    for i in np.flatnonzero(valid[:-1] & valid[1:] & np.isfinite(working_difference)):
        try:
            dy[i] = output_difference(working_difference[i], schema)
        except ValueError:
            continue
    with np.errstate(all="ignore"):
        slopes = dy / dt
    keep = valid[:-1] & valid[1:] & np.isfinite(dt) & (dt != 0) & np.isfinite(dy) & np.isfinite(slopes)
    keep &= (dy == 0) | (slopes != 0)
    return {
        "values": [float(v) if ok else None for v, ok in zip(slopes, keep, strict=True)],
        "valid": keep.tolist(), "step_widths": [float(v) if np.isfinite(v) else None for v in dt],
        "left_index": list(range(len(dt))), "right_index": list(range(1, len(steps))), "unit": unit,
        "invalid_reason": [None if ok else "Invalid endpoint, zero/unrepresentable step or unrepresentable slope" for ok in keep],
        "calculation": "Working endpoint difference, signed output-coordinate increment conversion without origin, divided by the saved path-step difference",
        "meaning": "Endpoint secant slope; continuity and behavior between points are unverified. Not a derivative or monotonicity guarantee",
    }


def _central_estimate(estimates, noises, samples, valid, *, independent):
    """One h/h2 agreement and floating-resolution policy for both source axes and paths."""
    coarse, fine = estimates
    with np.errstate(all="ignore"):
        agreement = abs(coarse - fine) <= 1e-3 * np.maximum(abs(coarse), abs(fine))
        resolved = np.maximum(*noises) <= 1e-3 * abs(fine)
    flat = np.logical_and.reduce([sample == samples[0] for sample in samples[1:]])
    resolved |= (coarse == 0) & (fine == 0) & (independent | ~flat)
    keep = valid & agreement & resolved & np.isfinite(coarse) & np.isfinite(fine)
    return np.where(keep, fine, np.nan)


def path_local_exponent(spec, path):
    """Logarithmic slope of saved, positive differences from declared origins along one varying input."""
    from decimal import Decimal, localcontext

    column, = (name for name, direction in spec["direction"].items() if _decimal_fraction(direction) != 0)
    index = spec["source_columns"].index(column)
    request = spec["local_exponent"]
    x_origin, y_origin, speed = (Decimal.from_float(float(value)) for value in (
        request["input_origin"], request["output_origin"], spec["direction"][column]))
    analytic = next((record for record in path.get("analytic_derivatives", []) if record["order"] == 1), None)
    derivative = analytic if analytic is not None else path["derivative"]
    if analytic is not None:
        speed = Decimal(1)
    values, reasons = [], []
    with localcontext() as context:
        context.prec = 64
        for point, predicted, prediction_ok, slope, slope_ok in zip(
                spec["source_points"], path["prediction"], path["valid"], derivative["values"], derivative["valid"], strict=True):
            value, reason = None, None
            if not prediction_ok:
                reason = "The saved public prediction is invalid"
            elif not slope_ok:
                reason = derivative["invalid_reason"][len(values)] or "The required derivative is unavailable"
            else:
                x = Decimal.from_float(float(point[index])) - x_origin
                y = Decimal.from_float(float(predicted)) - y_origin
                if x <= 0 or y <= 0:
                    reason = "Both public differences from their declared origins must be positive"
                else:
                    exact = x * Decimal.from_float(float(slope)) / (y * speed)
                    result = float(exact)
                    if np.isfinite(result) and (result != 0.0 or not exact):
                        value = result
                    else:
                        reason = "The local exponent is not representable as a finite binary64 value"
            values.append(value)
            reasons.append(reason)
    return {"values": values, "valid": [reason is None for reason in reasons], "invalid_reason": reasons,
            "input": column, **request, "input_unit": spec["input_units"][column], "output_unit": path["unit"],
            "unit": "1", "definition": "d ln(y - output_origin) / d ln(x - input_origin)",
            "method": derivative["method"], "derivative_step": derivative.get("step"),
            **({"expression_latex": analytic["local_exponent_latex"]} if analytic and analytic.get("local_exponent_latex") else {})}


def _partial_smooth_mask(equation, variables, points, active):
    """Check open elementary branches of the original, unsimplified expression."""
    from ..operators import guard_mask, operand_guard

    keep = np.ones(len(points), dtype=bool)

    def check(node, relation, lower, upper):
        operand = {**equation, "ast": node, "guards": []}
        return guard_mask(evaluate(operand, points, variables), relation, lower, upper)

    def visit(node):
        args = node.get("args", [])
        dependencies = [visit(arg) for arg in args]
        varies = node.get("var") in active or any(dependencies)
        if varies:
            op, condition = node.get("op"), operand_guard(node)
            if op == "abs" and dependencies[0]:
                keep[:] &= check(args[0], "nonzero", 0, None)
            elif op == "rootn" and args[1]["const"] % 2:
                keep[:] &= check(args[0], "nonzero", 0, None)
            elif op == "pow":
                exponent = args[1].get("const")
                if exponent is None or not float(exponent).is_integer():
                    keep[:] &= check(args[0], "open", 0, None)
                elif exponent < 0:
                    keep[:] &= check(args[0], "nonzero", 0, None)
            elif condition is not None:
                index, relation, lower, upper = condition
                if relation == "closed" and dependencies[index]:
                    keep[:] &= check(args[index], "open", lower, upper)
        return varies

    visit(equation["ast"])
    for guard in equation.get("guards", []):
        if guard["relation"] == "closed" and visit(guard["expression"]):
            keep[:] &= check(guard["expression"], "open", guard.get("lower"), guard.get("upper"))
    return keep


def _partial_unit(output, inputs):
    if not all(isinstance(unit, str) and unit for unit in [output, *inputs]):
        return None

    def increment(label):
        source = label if label.isidentifier() else repr(label)
        return "1" if label == "1" else f"Δ({source})"

    numerator = increment(output)
    denominator = [increment(unit) for unit in inputs if unit != "1"]
    if not denominator:
        return numerator
    product = denominator[0] if len(denominator) == 1 else f"({'*'.join(denominator)})"
    return f"{numerator}/{product}"


def analytic_partials(record, X, evidence, requests, public_schema, *, exponent_origins=None):
    """Save public-coordinate analytic partials at the same original valid centers."""
    import sympy as sp
    from ..equation_output import latex_name
    from ..expression_graph import expanded_equation
    from ..formula import _exact_number, _sympy_context, _working_axis_variables
    from ..symbolic_analysis import rational
    from ..units import affine_reading_signs

    if not requests:
        return []
    schema = in_request_coordinates(prediction_schema(record), request_coordinates(public_schema))
    axes = _working_axis_variables(schema)
    points = np.asarray(evidence["source_points"], dtype=float)
    readings = np.asarray(evidence["input_readings"], dtype=object) if "input_readings" in evidence else None
    center = np.asarray(evidence["valid"], dtype=bool)
    out_unit = evidence["unit"]
    input_units = evidence["input_units"]
    target = schema["target"]["column"]
    available = record.get("kind") == "explicit" and axes is not None
    if available:
        public, variables = source_equation(record["equation"], schema)
        public = expanded_equation(public)
        expr, symbols, _ = _sympy_context(public, variables)
        by_column = {v["column"]: v["id"] for v in variables}
        bound = {symbols[name]: rational(parameter["value"]) for name, parameter in public["parameters"].items()
                 if not parameter.get("tied_to")}
        latex = {symbols[v["id"]]: latex_name(v["column"]) for v in variables}
        latex.update({symbols[name]: latex_name(name) for name in public["parameters"] if not public["parameters"][name].get("tied_to")})
        positions = {variable["column"]: index for index, variable in enumerate(axes)}
        if readings is not None:
            working = expanded_equation(record["equation"])
            working_expr, working_symbols, _ = _sympy_context(working, axes)
            working_parameters = {working_symbols[name]: bound[symbols[name]] for name, parameter in public["parameters"].items()
                                  if not parameter.get("tied_to")}
            read_to_work = []
            with unit_policy(schema):
                for variable in axes:
                    try:
                        read_to_work.append(public_to_working_coefficients(
                            schema, variable, source_unit=evidence["input_reading_units"][variable["column"]], require_exact=True,
                        ))
                    except UnresolvedUnitConversion:
                        read_to_work.append(None)
                public_to_work = [public_to_working_coefficients(schema, variable)[0] for variable in axes]
                target_scale = public_to_working_coefficients(schema, schema["target"])[0]

    results = []
    for columns in requests:
        inputs = [input_units[name] for name in columns]
        unit = _partial_unit(out_unit, inputs)
        order = len(columns)
        reasons = [None if ok else "The original frozen prediction is invalid at the center" for ok in center]
        values = np.full(len(X), np.nan)
        expression_latex = local_exponent_latex = None
        if not available:
            failure = ("An explicit scalar equation is required" if record.get("kind") != "explicit"
                       else "A classical public-axis approach is not established on this coupled or chart domain")
            reasons = [reason or failure for reason in reasons]
        else:
            branch_failure = "No open smooth branch of the original formula and declared domains at this point"
            if readings is None:
                active = {by_column[column] for column in columns}
                keep = center & _partial_smooth_mask(public, variables, points, active)
            else:
                active = {axes[positions[column]]["id"] for column in columns}
                keep = center & _partial_smooth_mask(working, axes, X, active)
            for column in set(columns):
                index = positions[column]
                lower, upper = axes[index].get("domain") or [None, None]
                for bound_value, sign in ((lower, 1), (upper, -1)):
                    if bound_value is None:
                        continue
                    if readings is None:
                        keep &= X[:, index] > bound_value if sign > 0 else X[:, index] < bound_value
                    elif read_to_work[index] is None:
                        keep[:] = False
                        branch_failure = "Exact open axis applicability is unresolved for this input unit conversion"
                    else:
                        scale, offset = read_to_work[index]
                        signs = affine_reading_signs(readings[:, index:index + 1], [scale], offset - bound_value)
                        keep &= signs == sign
            domain = schema["target"].get("domain")
            if domain is not None:
                working_prediction = np.asarray(evidence["working_prediction"], dtype=float)
                lower, upper = domain
                if lower is not None:
                    keep &= working_prediction > lower
                if upper is not None:
                    keep &= working_prediction < upper
            reasons = [reason or (None if ok else branch_failure) for reason, ok in zip(reasons, keep, strict=True)]
            try:
                derivative = expr
                for column in columns:
                    derivative = sp.diff(derivative, symbols[by_column[column]]).replace(sp.DiracDelta, lambda *_: sp.S.Zero)
                expression_latex = sp.latex(derivative, symbol_names=latex)
                if keep.any():
                    if readings is None:
                        args, function, sample = [symbols[v["id"]] for v in variables], derivative.subs(bound), points
                    else:
                        function = working_expr
                        scale = 1 / _exact_number(target_scale)
                        for column in columns:
                            index = positions[column]
                            function = sp.diff(function, working_symbols[axes[index]["id"]])
                            scale *= _exact_number(public_to_work[index])
                        function = scale * function.subs(working_parameters).replace(sp.DiracDelta, lambda *_: sp.S.Zero)
                        args, sample = [working_symbols[v["id"]] for v in axes], X
                    derive = sp.lambdify(args, function, "numpy", dummify=True, docstring_limit=0)
                    with np.errstate(all="ignore"):
                        computed = np.asarray(derive(*sample[keep].T))
                        if np.iscomplexobj(computed):
                            computed = np.where(computed.imag == 0, computed.real, np.nan)
                        values[keep] = computed
            except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError, NotImplementedError, NameError):
                pass
            if order == 1 and exponent_origins is not None and expression_latex is not None:
                axis = symbols[by_column[columns[0]]]
                shift_x = rational(exponent_origins["input_origin"])
                shift_y = rational(exponent_origins["output_origin"])
                if expr != shift_y:
                    logarithmic = (axis - shift_x) * derivative / (expr - shift_y)
                    try:
                        logarithmic = sp.cancel(logarithmic)
                    except (sp.PolynomialError, NotImplementedError, ValueError):
                        pass
                    local_exponent_latex = sp.latex(logarithmic, symbol_names=latex)
            reasons = [reason or (None if np.isfinite(value) else "The analytic derivative could not be represented as a finite real value")
                       for reason, value in zip(reasons, values, strict=True)]
        valid = np.isfinite(values)
        results.append({"columns": list(columns), "order": order, "method": "analytic_partial", "unit": unit,
                        "definition": f"Order {order} partial derivative of {target} with respect to " + ", ".join(columns),
                        "scope": "Symbolic public-coordinate partial derivative evaluated on the open smooth branches of the frozen formula at saved centers",
                        "expression_latex": expression_latex, "input_units": dict(zip(columns, inputs)), "output_unit": out_unit,
                        **({"local_exponent_latex": local_exponent_latex} if local_exponent_latex is not None else {}),
                        "values": [float(value) if ok else None for value, ok in zip(values, valid, strict=True)],
                        "valid": valid.tolist(), "invalid_reason": reasons})
    return results


def validate_analytic_samples(owner, request):
    """Bind detached derivative values to requested coordinates and saved valid centers."""
    for topic, option, field in (("paths", "analytic_orders", "analytic_derivatives"),
                                 ("surfaces", "derivatives", "derivatives")):
        declarations = {item["id"]: item for item in request.get(topic, []) if option in item}
        samples = owner.get(topic, [])
        if not declarations and not any(field in sample for sample in samples):
            continue
        if len({sample["id"] for sample in samples}) != len(samples) or any(
                field in sample and sample["id"] not in declarations for sample in samples):
            raise ValueError("Saved analytic partials differ from the requests")
        if owner.get("outcome", "ok") == "ok" and owner.get("numerical_outcome") != "unavailable" and (
                set(declarations) - {sample["id"] for sample in samples}):
            raise ValueError("Requested analytic partials lack their archived point sets")
        for sample in samples:
            declaration = declarations.get(sample["id"])
            if declaration is None or sample.get("outcome", "ok") == "unavailable":
                continue
            if topic == "paths":
                axis, = (column for column, direction in declaration["direction"].items() if _decimal_fraction(direction) != 0)
                expected = [[axis] * order for order in declaration[option]]
                if any(sample.get(key) != declaration[key] for key in ("direction", "at", "steps", "path_unit", option)):
                    raise ValueError("Saved analytic path coordinates differ from their request")
            else:
                expected = declaration[option]
                if sample.get("request") != declaration:
                    raise ValueError("Saved analytic surface coordinates differ from their request")
            records = sample.get(field)
            count = len(sample["source_points"])
            if not isinstance(records, list) or len(expected) != len(records) or len(sample["valid"]) != count:
                raise ValueError("Saved analytic partials lack complete row and order evidence")
            for columns, record in zip(expected, records, strict=True):
                inputs = [sample["input_units"][column] for column in columns]
                if (record.get("columns") != columns or record.get("order") != len(columns)
                        or record.get("method") != "analytic_partial" or record.get("output_unit") != sample["unit"]
                        or record.get("input_units") != dict(zip(columns, inputs))
                        or record.get("unit") != _partial_unit(sample["unit"], inputs)
                        or any(not isinstance(record.get(key), list) or len(record[key]) != count
                               for key in ("values", "valid", "invalid_reason"))):
                    raise ValueError("Saved analytic partial units, order or row count differ from the requested quantity")
                for value, valid, reason, center in zip(record["values"], record["valid"], record["invalid_reason"],
                                                        sample["valid"], strict=True):
                    if type(valid) is not bool or (valid and (center is not True or type(value) not in (int, float)
                            or not np.isfinite(value) or reason is not None or not record.get("expression_latex"))) or (
                            not valid and (value is not None or not isinstance(reason, str) or not reason.strip())):
                        raise ValueError("An archived analytic derivative disagrees with its validity or center")


def path_readings(spec, columns):
    """Build the frozen origin plus each requested path displacement."""
    steps = spec["steps"]
    origin = np.broadcast_to(np.asarray([spec["at"][c] for c in columns], dtype=object), (len(steps), len(columns)))
    return displaced_readings(origin, [spec["direction"][c] for c in columns], steps)


def slice_readings(spec, columns):
    return [[x if column == spec["feature"] else spec["at"][column] for column in columns] for x in spec["grid"]]


def _public_stencil(record, readings, center, valid, units, direction, projection, widths, *, adaptive=False,
                    certify=False):
    """Evaluate a finite displacement in its original input coordinates."""
    schema = prediction_schema(record)
    authored_low, authored_high = (displaced_readings(readings, direction, sign * widths) for sign in (-1, 1))
    lows, highs = (probe_coordinates(batch, schema, units) for batch in (authored_low, authored_high))
    authored_widths = widths
    widths = np.broadcast_to(np.asarray(widths, dtype=float), (len(readings),))
    low, _, low_reason = lows
    high, _, high_reason = highs
    resolved = stencil_resolution(low, center, high, projection, widths)
    usable = valid & resolved & np.equal(low_reason, None) & np.equal(high_reason, None)
    with np.errstate(all="ignore"):
        separation = 2 * widths
        if adaptive and np.any(projection):
            scale = max(abs(projection))
            axis = projection / scale
            separation = (((high - low) / scale) @ axis) / (axis @ axis)
    usable &= np.isfinite(separation) & (separation > 0)
    a, b = np.full(len(center), np.nan), np.full(len(center), np.nan)
    if usable.any():
        indexes = np.flatnonzero(usable)
        mapped = []
        for points in (low, high):
            values, _, view, target = _prediction_evaluation(record, points[usable], original_domain_checked=True)
            mapped.append(np.where(view & target, values, np.nan))
        a[indexes], b[indexes] = mapped
    with np.errstate(all="ignore"):
        estimate = (b - a) / separation
        noise = np.finfo(float).eps * 8 * (abs(a) / separation + abs(b) / separation)
    if certify:
        from ..response_arithmetic import stencil_response

        equations = prediction_equations(record)
        columns = [variable["id"] for variable in schema["variables"]]
        view = prediction_response_view(record)
        selected = np.flatnonzero(np.isfinite(a) & np.isfinite(b))
        exact = [exact_probe_readings(np.asarray(batch, dtype=object)[selected], schema, units)
                 for batch in (authored_low, readings, authored_high)]
        exact_widths = np.broadcast_to(authored_widths, widths.shape)
        for row, index in enumerate(selected):
            value, _, _ = stencil_response(
                equations, columns, tuple(batch[row] for batch in exact), 1,
                2 * _decimal_fraction(exact_widths[index]), (None, None),
                domain=schema["target"].get("domain"), **view,
            )
            estimate[index] = np.nan if value is None else value
            with np.errstate(all="ignore"):
                noise[index] = np.nan if value is None else abs(np.spacing(value))
    return estimate, noise, (a, b), resolved


def path_derivative(record, spec, schema):
    """Declared-direction central h/h2 estimate; never move a boundary."""
    h = _decimal_fraction(spec["derivative_step"])
    columns = spec["source_columns"]
    direction = [_decimal_fraction(spec["direction"][c]) for c in columns]
    center_points = path_readings(spec, columns)
    units = [spec["input_units"][c] for c in columns]
    bound_schema = prediction_schema(record)
    projection = working_direction(bound_schema, direction, units)
    center_X, _, _ = probe_coordinates(center_points, bound_schema, units)
    _, center_valid, _, _, _ = public_prediction(record, None, schema, source_points=center_points)
    estimates, noises, samples = [], [], []
    resolution_valid = np.ones(len(center_points), dtype=bool)
    for width in (h, h / 2):
        estimate, noise, endpoints, resolved = _public_stencil(
            record, center_points, center_X, center_valid, units, direction, projection,
            width, certify=True,
        )
        resolution_valid &= resolved
        estimates.append(estimate)
        noises.append(noise)
        samples.extend(endpoints)
    variables = bound_schema["variables"]
    used = set().union(*(inspect_equation(eq, variables)["variables"] for eq in prediction_equations(record)))
    independent = not any(delta and v["id"] in used for v, delta in zip(variables, projection, strict=True))
    estimate = _central_estimate(estimates, noises, samples, center_valid & resolution_valid, independent=True)
    keep = np.isfinite(estimate)
    result = np.full(len(center_points), np.nan)
    for i in np.flatnonzero(keep):
        try:
            result[i] = output_difference(estimate[i], schema)
        except ValueError:
            continue
    keep &= np.isfinite(result)
    return {
        "values": [float(v) if ok else None for v, ok in zip(result, keep, strict=True)], "valid": keep.tolist(),
        "step": spec["derivative_step"], "unit": (f"{public_unit(schema, schema['target'])}/{spec['path_unit']}"
                              if public_unit(schema, schema["target"]) is not None and spec["path_unit"] is not None else None),
        "method": "enclosed central differences at declared h and h/2; agreement checked; no one-sided substitution",
        "source_increment_valid": resolution_valid.tolist(),
        "source_increment_check": "At h and h/2, represented path-parameter and every source-coordinate displacement must match the declared direction/increment within relative 1e-3; zero-direction coordinates must remain unchanged",
        "independent_of_path": independent,
        "invalid_reason": [None if ok else "Declared path increment is not representable at these source coordinates"
                           if not aligned else "Invalid stencil or unresolved/unrepresentable central difference"
                           for ok, aligned in zip(keep, resolution_valid, strict=True)],
        "meaning": "Numerical derivative estimate along the explicit source path; not an analytic derivative or global guarantee",
    }


def source_public(X, schema, *, source=None, allow_invalid=False):
    """Use frozen source values when present and convert their units once."""
    if source is None:
        with np.errstate(over="ignore", invalid="ignore"):
            source = source_input_values(X, schema.get("input_geometry"))
    columns = []
    for i, variable in enumerate(input_variables(schema)):
        coordinate = {**schema, "target": variable}
        try:
            values = model_output(source[:, i], coordinate)
        except ValueError:
            if not allow_invalid:
                raise
            values = np.full(len(X), np.nan)
            for j in np.flatnonzero(np.isfinite(source[:, i])):
                try:
                    values[j] = model_output(source[j, i], coordinate)
                except ValueError:
                    continue
        columns.append(values)
    return np.column_stack(columns)


def input_reference_geometry(reference, points, columns, *, allow_invalid=False):
    """Descriptive input distances only, without targets, model calls or OOD cutoffs."""
    from scipy.spatial import cKDTree

    reference, points = np.asarray(reference, dtype=float), np.asarray(points, dtype=float)
    if (
        reference.ndim != 2 or points.ndim != 2 or not len(reference)
        or reference.shape[1] != len(columns) or points.shape[1] != len(columns)
        or not np.isfinite(reference).all() or (not allow_invalid and not np.isfinite(points).all())
    ):
        raise ValueError("Input geometry requires finite matrices in the same public column order")
    lower, upper = reference.min(axis=0), reference.max(axis=0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        span = upper - lower
        varying = span > 0
        scaled_reference = (reference[:, varying] - lower[varying]) / span[varying]
        scaled_points = (points[:, varying] - lower[varying]) / span[varying]
    finite_points = np.isfinite(points).all(axis=1)
    query = np.flatnonzero(finite_points & np.isfinite(scaled_points).all(axis=1))
    evidence = {
        "data_role": "train", "coordinates": "public source inputs", "n_reference_rows": len(reference),
        "ranges": [{"column": c, "min": float(lo), "max": float(hi), "constant": bool(lo == hi)}
                   for c, lo, hi in zip(columns, lower, upper, strict=True)],
        "outside_marginal_range": ((points < lower) | (points > upper)).any(axis=1).tolist(),
        "constant_feature_changed": (points[:, ~varying] != lower[~varying]).any(axis=1).tolist(),
        "method": "Euclidean nearest Train input distance after dividing each varying column by its Train range",
        "scope": (
            "Descriptive geometry, not a support, accuracy, safety or causal guarantee. "
            "Inside every marginal range can still leave the joint observed design. "
            "Distance depends on coordinates, feature count and sampling density; no OOD threshold is fitted. "
            "Constant columns are omitted from distances and changes are flagged separately. "
            "Identical input rows are counted once for reference neighbor spacing, not as independent observations."
        ),
    }
    if not np.isfinite(span).all() or not np.isfinite(scaled_reference).all() or (not allow_invalid and len(query) != len(points)):
        return {**evidence, "status": "unavailable", "reason": "Train-range scaling is not numerically representable"}
    designs = np.unique(scaled_reference, axis=0)
    originals = np.unique(reference, axis=0)
    evidence["n_distinct_designs"] = len(originals)
    if len(designs) != len(originals):
        return {**evidence, "status": "unavailable", "reason": "Train-range scaling collapses distinct input designs"}
    distances = np.full(len(points), np.nan)
    spacing = None
    if varying.any():
        tree = cKDTree(designs)
        values, indices = tree.query(scaled_points[query], k=1)
        # A computed zero must not conceal distinct representable input coordinates.
        collapsed = np.array(
            [distance == 0 and not np.array_equal(points[row, varying], originals[index, varying])
             for row, index, distance in zip(query, indices, values, strict=True)], dtype=bool,
        )
        if collapsed.any() and not allow_invalid:
            return {**evidence, "status": "unavailable", "reason": "Distance scaling loses a nonzero input displacement"}
        distances[query] = np.where(~collapsed & np.isfinite(values), values, np.nan)
        if len(designs) > 1:
            nearest_other = tree.query(designs, k=2)[0][:, 1]
            if (nearest_other <= 0).any():
                return {**evidence, "status": "unavailable", "reason": "Reference neighbor spacing loses a nonzero input displacement"}
            spacing = {"median": float(np.median(nearest_other)), "p95": float(np.quantile(nearest_other, 0.95))}
    else:
        distances[query] = 0.0
    finite_distances = np.isfinite(distances)
    if not allow_invalid and not finite_distances.all():
        return {**evidence, "status": "unavailable", "reason": "Nearest input distance is not numerically representable"}
    return {
        **evidence, "status": "computed", "nearest_distance": distances.tolist(),
        "reference_neighbor_spacing": spacing,
        "n_outside_marginal_range": sum(evidence["outside_marginal_range"]),
        "n_constant_feature_changed": sum(evidence["constant_feature_changed"]),
        "max_nearest_distance": float(distances[finite_distances].max()) if finite_distances.any() else None,
    }


def save_input_distance(context, frozen, arrays, X, *, source, prefix=""):
    """Save candidate-independent geometry on frozen observation rows."""
    variables = input_variables(context)
    columns = [v["column"] for v in variables]
    units = {v["column"]: public_unit(context, v) for v in variables}
    train_source = frozen["train_source_X"]
    train = source_public(frozen["train_X"], context, source=train_source, allow_invalid=True)
    points = source_public(X, context, source=source, allow_invalid=True)
    input_valid = np.isfinite(X).all(axis=1)
    public_valid = input_valid & np.isfinite(points).all(axis=1)
    if len(train) and np.isfinite(train).all():
        evidence = input_reference_geometry(train, points[public_valid], columns, allow_invalid=True)
        distinct = evidence.get("n_distinct_designs")
        if distinct is not None and distinct < len(train) and len(np.unique(train_source, axis=0)) != distinct:
            evidence.update(status="unavailable", reason="Public units collapse distinct Train input designs")
    else:
        evidence = {"data_role": "train", "coordinates": "public source inputs", "n_reference_rows": len(train),
                    "status": "unavailable", "reason": "Train public input coordinates are empty or unrepresentable"}
    distances = np.full(len(X), np.nan)
    marginal = np.full(len(X), -1, dtype=np.int8)
    constant = np.full(len(X), -1, dtype=np.int8)
    status = np.full(len(X), "invalid_inputs", dtype="U32")
    status[input_valid & ~public_valid] = "public_input_unrepresentable"
    if "outside_marginal_range" in evidence:
        marginal[public_valid] = evidence.pop("outside_marginal_range")
        constant[public_valid] = evidence.pop("constant_feature_changed")
    if evidence["status"] == "computed":
        distances[public_valid] = evidence.pop("nearest_distance")
        varying = [i for i, bounds in enumerate(evidence["ranges"]) if not bounds["constant"]]
        zeros = np.flatnonzero(distances == 0)
        if varying and len(zeros):
            signatures = set(map(tuple, train_source[:, varying]))
            for i in zeros:
                if tuple(source[i, varying]) not in signatures:
                    distances[i] = np.nan
        finite = np.isfinite(distances)
        evidence["max_nearest_distance"] = float(distances[finite].max()) if finite.any() else None
        status[public_valid] = "distance_unavailable"
        status[finite] = "computed"
    else:
        status[public_valid] = "reference_unavailable"
        evidence.pop("nearest_distance", None)
        evidence.pop("max_nearest_distance", None)
    arrays.update({
        f"{prefix}input_distance": distances, f"{prefix}input_distance_status": status,
        f"{prefix}input_distance_outside_marginal_range": marginal,
        f"{prefix}input_distance_constant_feature_changed": constant,
    })
    return {**evidence, "unit": "1", "input_units": units, "n_rows": len(X),
            "status_counts": {str(s): int((status == s).sum()) for s in np.unique(status)}}


def _template_readout(equation, variables, X):
    """Compute named representation evidence once; reporting only renders it."""
    from ..equation_templates import describe_template, slot_schema

    evidence = describe_template(equation, variables)
    specification = equation["template"]["specification"]

    def declared_text(ast):
        # Display-only labels: use the existing operator formatter, not a second parser.
        names = list(variables)

        def labels(node):
            if "ref" in node or "slot" in node:
                label = (
                    node["ref"]
                    if "ref" in node
                    else (node["slot"] + "(" + ", ".join(declared_text(a) for a in node["args"]) + ")")
                )
                key = f"__display_{len(names)}"
                names.append({"id": key, "column": label})
                return {"var": key}
            return {**node, "args": [labels(a) for a in node["args"]]} if "args" in node else node

        display = {"schema_version": 3, "ast": labels(ast), "parameters": {}}
        return equation_text(display, names, parameter_names=True)

    components = []
    for name, part in evidence["components"].items():
        values = evaluate(part, X, variables)
        unit, errors = equation_unit(part, variables)
        components.append(
            {
                "name": name,
                "description": specification["components"][name].get("description"),
                "declared_formula": declared_text(specification["components"][name]["ast"]),
                "formula": equation_text(part, variables, parameter_names=True),
                "unit": coherent_unit_label(unit) if unit is not None and not errors else None,
                "n_rows": len(X),
                "n_valid": int(np.isfinite(values).sum()),
                "min": float(values.min()) if len(X) and np.isfinite(values).all() else None,
                "max": float(values.max()) if len(X) and np.isfinite(values).all() else None,
            }
        )
    slots = []
    for name, part in evidence["raw_slot_equations"].items():
        slot = specification["slots"][name]
        formal, _ = slot_schema(slot)
        slots.append(
            {
                "name": name,
                "arguments": slot["arguments"],
                "unit": slot["unit"],
                "description": slot.get("description"),
                "formula": equation_text(part, formal, parameter_names=True),
                "parameters": parameter_table(part),
            }
        )
    return {
        "status": "computed",
        "knowledge": evidence["knowledge"],
        "declared_formula": declared_text(specification["ast"]),
        "sharing": "Every call with the same slot name shares one function and its coefficients. Different names denote separate functions, not proven identifiable components.",
        "components": components,
        "slots": slots,
        "dependent_parameters": [
            {
                "name": n,
                "value": value,
                "unit": specification["parameters"][n]["unit"],
                "formula": declared_text(specification["parameters"][n]["derived_from"]),
            }
            for n, value in evidence["dependent_values"].items()
        ],
        "coordinates": "canonical working; ranges on frozen Selection inputs only",
        "interpretation_limit": evidence["interpretation_limit"],
    }



def _feasible_parameter_evidence(equation, names, scales, jacobian, half_jacobian, roundoff_matrix, threshold):
    """Project the saved sensitivity onto regular coefficient-equality directions."""
    geometry = parameter_tangent(equation, names, scales)
    result = {**geometry, "tangent_dimension": geometry.get("dimension"),
              "meaning": "Local two-sided sensitivity within regular declared normalization equalities; not a CI, global uniqueness or an inequality-constrained identification result"}
    if geometry["status"] != "computed":
        return result
    basis = np.asarray(geometry["basis"], dtype=float).reshape(len(names), geometry["dimension"])
    projected, half = jacobian @ basis, half_jacobian @ basis
    result.update(jacobian=projected.tolist(), half_step_jacobian=half.tolist(), rank_threshold=threshold,
                  rank_threshold_rule="Same absolute RMS sensitivity discrimination as the ambient Jacobian; no rescaling of a near-zero projected matrix")
    if not basis.shape[1]:
        return {**result, "rank": 0, "nullity": 0, "singular_values": [], "directions": [],
                "coefficient_directions": [], "numerical_resolution": 0.,
                "meaning": "No regular equality-tangent directions at this point; constraint-imposed local restriction, not information learned from observations or global coefficient uniqueness"}
    _, singular, directions = np.linalg.svd(projected, full_matrices=False)
    if directions.shape[0] < basis.shape[1]:
        orthogonal, _ = np.linalg.qr(directions.T, mode="complete")
        directions = np.vstack([directions, orthogonal[:, directions.shape[0]:].T])
    resolution = float(np.hypot.reduce((roundoff_matrix @ abs(basis)).ravel())
                       + np.hypot.reduce(abs(projected - half).ravel()))
    result.update(singular_values=singular.tolist(), numerical_resolution=resolution,
                  directions=directions.tolist(), coefficient_directions=(directions @ basis.T).tolist(),
                  direction_coordinates="Rows expressed in delta(parameter)/parameter_scale coordinates, parameter_names order")
    if (not np.isfinite(singular).all() or not np.isfinite(resolution) or resolution > threshold
            or (resolution > 0 and np.any(abs(singular - threshold) <= resolution))):
        return {**result, "status": "unavailable", "reason": "Equality-tangent rank is unresolved at the recorded finite-difference resolution"}
    rank = int(np.sum(singular > threshold))
    return {**result, "rank": rank, "nullity": basis.shape[1] - rank, "reason": None}


def local_parameter_evidence(record, X, variables, target, *, data_role="selection", input_admitted=None):
    """Bounded coefficient sensitivity on the caller's fixed input rows."""
    from ..hypotheses import _prediction_evaluation

    partition = data_role.capitalize()
    evidence = {
        "status": "unavailable", "data_role": data_role, "n_samples": len(X),
        "method": "bounded finite-difference scaled coefficient Jacobian SVD",
        "scope": f"explicit point equation at saved coefficients; all {partition} inputs, unweighted",
        "interpretation_limit": (
            "Full local rank does not prove global or structural identifiability. "
            "Rank deficiency may reflect this design, coefficient point, finite-difference resolution, "
            "or redundant parameters. This is not an uncertainty interval or a refit. "
            "Active bounds restrict feasible directions; rank is not a constrained uniqueness test."
        ),
    }
    if record["kind"] != "explicit":
        return {**evidence, "reason": "Only explicit point-equation coefficients are supported"}
    equation = record["equation"]

    def at_coefficients(subject):
        values, inputs, expression, outputs = _prediction_evaluation(subject, X, input_admitted=input_admitted)
        return values, inputs & expression & outputs

    try:
        names = sorted(free_parameter_names(equation, require_origin=True))
        evidence.update(parameter_names=names, n_parameters=len(names))
        if not names:
            return {**evidence, "status": "not_applicable", "reason": "No independent free parameters"}
        bounds = free_parameter_bounds(equation, names)
        values = np.asarray([equation["parameters"][name]["value"] for name in names], dtype=float)
        center, valid = at_coefficients(record)
        evidence["n_valid_center"] = int(valid.sum())
        if not len(X) or not valid.all() or not np.isfinite(center).all():
            raise ValueError(f"All frozen {partition} rows must have valid finite center predictions")
        output_scale = float(np.max(abs(center))) or 1.0
        evidence.update(
            output_scale=output_scale,
            output_scale_rule="max absolute center prediction; 1 only when all predictions are zero",
            parameter_scale_rule="absolute nonzero value; otherwise finite bound width; otherwise 1 working-unit coordinate",
            relative_step=float(np.cbrt(np.finfo(float).eps)), relative_rank_tolerance=1e-7, parameters=[],
        )
        columns, half_columns, roundoff_columns = [], [], []
        evidence["resolution_check"] = (
            "Compare the coefficient Jacobian at recorded steps and half steps; combine "
            "their RMS Frobenius difference with an output-roundoff estimate. Withhold "
            "rank when this exceeds rank discrimination. This is an empirical local "
            "stability check, not a rigorous error bound for arbitrary arithmetic or nonsmooth models."
        )
        evidence["roundoff_assumption"] = (
            "8*float64 epsilon times the larger normalized endpoint magnitude, divided "
            "by the normalized parameter displacement; does not bound internal AST cancellation."
        )
        for index, (name, value, (lower, upper)) in enumerate(zip(names, values, bounds, strict=True)):
            scale = abs(value) or (upper - lower if lower is not None and upper is not None else 1.0)
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"No finite positive coefficient scale for {name}")
            desired = evidence["relative_step"] * scale
            plus = min(desired, upper - value) if upper is not None else desired
            minus = min(desired, value - lower) if lower is not None else desired
            if plus > 0 and minus > 0:
                plus = minus = min(plus, minus)
            high, low = float(value + plus), float(value - minus)
            if not np.isfinite([high, low]).all() or high <= low:
                raise ValueError(f"No representable finite-difference step for {name}")
            evidence["parameters"].append({
                "name": name, "value": float(value), "unit": equation["parameters"][name].get("unit"),
                "scale": float(scale), "bounds": [lower, upper],
                "step_plus": float(high - value), "step_minus": float(value - low),
                "difference": "central" if plus > 0 and minus > 0 else "forward" if plus > 0 else "backward",
                "active_bound": "lower" if lower is not None and value == lower else "upper" if upper is not None and value == upper else None,
            })

            def probe(proposed, value=value, index=index, name=name):
                if proposed == value:
                    return center
                trial_values = values.copy()
                trial_values[index] = proposed
                trial = {**record, "equation": with_parameters(equation, names, trial_values)}
                # This temporary perturbation is a distinct state, never a mutation
                # of the saved execution subject or a published fitted variant.
                if "subject" in record or "execution_view" in record:
                    trial = bind_view(trial, record.get("execution_view"))
                prediction, probe_valid = at_coefficients(trial)
                if not probe_valid.all() or not np.isfinite(prediction).all():
                    raise ValueError(f"Finite-difference probe invalid on frozen {partition} rows: {name}")
                return prediction

            def difference(hi, lo, scale=scale, name=name, probe=probe):
                delta = (hi - lo) / scale
                if not np.isfinite(delta) or delta <= 0:
                    raise ValueError(f"No representable finite-difference verification step for {name}")
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    a, b = probe(hi) / output_scale, probe(lo) / output_scale
                    derivative = (a - b) / delta
                    roundoff = 8 * np.finfo(float).eps * np.maximum(abs(a), abs(b)) / delta
                if not np.isfinite(derivative).all() or not np.isfinite(roundoff).all():
                    raise ValueError(f"Nonfinite scaled sensitivity or roundoff estimate for {name}")
                return derivative, roundoff

            half_high, half_low = float(value + (high - value) / 2), float(value - (value - low) / 2)
            if half_high == high and half_low == low:
                raise ValueError(f"Half-step verification has no distinct representable probe for {name}")
            evidence["parameters"][-1].update(
                verification_step_plus=float(half_high - value), verification_step_minus=float(value - half_low)
            )
            column, roundoff = difference(high, low)
            half_column, half_roundoff = difference(half_high, half_low)
            columns.append(column)
            half_columns.append(half_column)
            roundoff_columns.append(np.maximum(roundoff, half_roundoff))
        jacobian = np.column_stack(columns) / np.sqrt(len(X))
        half_jacobian = np.column_stack(half_columns) / np.sqrt(len(X))
        roundoff_matrix = np.column_stack(roundoff_columns) / np.sqrt(len(X))
        _, singular, directions = np.linalg.svd(jacobian, full_matrices=False)
        if directions.shape[0] < len(names):
            # Complete only the small coefficient space. A full SVD would also
            # allocate an n_samples-square left matrix for large observations.
            orthogonal, _ = np.linalg.qr(directions.T, mode="complete")
            directions = np.vstack([directions, orthogonal[:, directions.shape[0]:].T])
        if not np.isfinite(singular).all():
            raise ValueError("Scaled Jacobian singular values exceed finite representation")
        threshold = float(singular[0] * evidence["relative_rank_tolerance"])
        roundoff_floor = float(np.hypot.reduce(roundoff_matrix.ravel()))
        step_difference = float(np.hypot.reduce(abs(jacobian - half_jacobian).ravel()))
        resolution = roundoff_floor + step_difference
        if not np.isfinite(resolution):
            raise ValueError("Coefficient Jacobian resolution estimate exceeds finite representation")
        evidence.update(
            singular_values=singular.tolist(), rank_threshold=threshold,
            roundoff_resolution=roundoff_floor, half_step_difference=step_difference,
            numerical_resolution=resolution,
            jacobian=jacobian.tolist(), jacobian_valid=np.isfinite(jacobian).tolist(),
            half_step_jacobian=half_jacobian.tolist(),
            jacobian_coordinates="(d output / output_scale) / (d parameter / parameter_scale), divided by sqrt(n_samples)",
            right_singular_vectors=directions.tolist(),
            direction_singular_values=np.pad(singular, (0, len(names) - len(singular))).tolist(),
            direction_coordinates="Rows are unit vectors in parameter/parameter_scale coordinates, in parameter_names order",
            coordinate_scope="Ambient free-coefficient coordinates with declared box bounds; native normalization constraints are not a feasible tangent-space calculation",
        )
        evidence["feasible_directions"] = _feasible_parameter_evidence(
            equation, names, [item["scale"] for item in evidence["parameters"]],
            jacobian, half_jacobian, roundoff_matrix, threshold,
        )
        if resolution > threshold or (resolution > 0 and np.any(abs(singular - threshold) <= resolution)):
            raise ValueError(
                "Local coefficient rank is unresolved at the finite-difference numerical resolution; "
                "roundoff or step-size sensitivity prevents distinguishing rank deficiency from full rank"
            )
        rank = int(np.sum(singular > threshold))
        norms = np.hypot.reduce(abs(jacobian), axis=0)
        if not np.isfinite(norms).all():
            raise ValueError("Scaled coefficient sensitivity exceeds finite representation")
        evidence.update({
            "status": "computed", "rank": rank, "nullity": len(names) - rank,
            "singular_values": singular.tolist(), "rank_threshold": threshold,
            "sample_normalization": "Jacobian divided by sqrt(n_samples); singular values use RMS sensitivity",
            "column_rms_sensitivity": dict(zip(names, norms.tolist(), strict=True)),
            "insensitive_parameters": [name for name, norm in zip(names, norms, strict=True) if norm <= threshold],
            "full_column_rank": rank == len(names),
            "condition_number": float(singular[0] / singular[-1]) if rank == len(names) else None,
        })
    except (ValueError, np.linalg.LinAlgError) as error:
        evidence["reason"] = str(error)
    return evidence


def prerequisite_failure(record, row, *, for_refit=False):
    """Explain confirmed relation failure without conflating prediction/parameter evidence.

    An unfinished parameter audit does not erase supported mathematics.
    Each backend still checks its own capability
    (prediction availability, audited free parameters, finite required scores).
    """
    if record.get("kind") == "native_result":
        availability = record.get("numerical_availability", {})
        admission = record.get("native_admission", {})
        stage = availability.get("stage", admission.get("stage", "native_only"))
        reason = availability.get("reason", record.get("unavailable_reason", "No numerical execution subject supplied"))
        return f"Numerical execution unavailable [{stage}]: {reason}; original native admission: {admission.get('status', 'unverified')}"
    if row["requirements_eligible"] is False:
        failures = row.get("requirement_failures", [])
        fit_failures = {
            f"{item['name']}:{item['status']}" for item in row.get("constraint_application", {}).get("evaluation", [])
            if item.get("fit_dependent") and item["required"] and item["status"] != "pass"
        } if for_refit else set()
        remaining = [reason for reason in failures if reason not in fit_failures]
        if remaining or not failures:
            return "Confirmed relation prerequisite failure: " + (
                "; ".join(remaining) or row.get("reason") or "required constraints failed"
            )
    if record.get("native_check", {}).get("passed") is False:
        return "Confirmed relation prerequisite failure: native fidelity failed"
    return None


def default_derivative_step(values, bounds=None):
    """A representable local increment in the existing coordinate, without a unit floor."""
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        return None
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        step = float(np.ptp(values * 1e-5))
        if step == 0 and bounds is not None and all(v is not None for v in bounds):
            step = float(np.ptp(np.asarray(bounds, dtype=float) * 1e-5))
        if step == 0:
            step = float(np.max(np.abs(values)) * 1e-5)
        if step == 0:
            return None
        step = max(step, float(np.max(np.abs(np.spacing(values)))) * 8)
        if bounds is not None and all(v is not None for v in bounds):
            step = min(step, float((bounds[1] / 4) - (bounds[0] / 4)))
    return step if np.isfinite(step) and step > 0 else None


def default_source_derivative_step(readings):
    """Use the original Train extent before an affine origin can erase it."""
    exact = [_decimal_fraction(reading) for reading in readings]
    if not exact:
        return None
    anchor = exact[0]
    try:
        centered = np.asarray([float(value - anchor) for value in exact])
    except OverflowError:
        return None
    return default_derivative_step(centered)


def _checked_central_column(record, X, valid, variables, i, step, bounds=None):
    """Check h against h/2; invalid or numerically unresolved evidence stays NaN."""
    result = np.full(len(X), np.nan)
    if step is None:
        return result
    increments = np.full(len(X), step)
    if bounds is not None:
        for endpoint, sign in zip(bounds, (1, -1), strict=True):
            if endpoint is not None:
                with np.errstate(over="ignore", invalid="ignore"):
                    increments = np.minimum(increments, (X[:, i] - endpoint) * sign / 2)
    estimates, noises, samples = [], [], []
    for fraction in (1.0, 0.5):
        low, high = X.copy(), X.copy()
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            low[:, i] -= increments * fraction
            high[:, i] += increments * fraction
            denominator = high[:, i] - low[:, i]
        usable = valid & (low[:, i] < X[:, i]) & (high[:, i] > X[:, i])
        usable &= np.isfinite(denominator) & (denominator > 0)
        usable &= np.isfinite(low).all(axis=1) & np.isfinite(high).all(axis=1)
        usable &= np.any(low != X, axis=1) & np.any(high != X, axis=1)
        estimate, noise = np.full(len(X), np.nan), np.full(len(X), np.nan)
        a, b = np.full(len(X), np.nan), np.full(len(X), np.nan)
        if usable.any():
            a[usable], av = evaluate_prediction(record, low[usable])
            b[usable], bv = evaluate_prediction(record, high[usable])
            indices = np.flatnonzero(usable)[av & bv]
            with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
                estimate[indices] = (b[indices] - a[indices]) / denominator[indices]
                noise[indices] = np.finfo(float).eps * 8 * (
                    np.abs(a[indices]) / denominator[indices] + np.abs(b[indices]) / denominator[indices]
                )
        estimates.append(estimate)
        noises.append(noise)
        samples.extend((a, b))
    # Stable zero is meaningful for an independent/constant expression or when
    # the stencil still resolves curvature. Identical rounded values from an
    # input-dependent expression do not establish zero sensitivity.
    used = set().union(*(inspect_equation(eq, variables)["variables"] for eq in prediction_equations(record)))
    independent = variables[i]["id"] not in used
    return _central_estimate(estimates, noises, samples, valid, independent=independent)


def finite_jacobian(record, X, variables, target, steps, *, automatic):
    """Working-coordinate differences for the optional native-effects backend."""
    jacobian = np.empty_like(X)
    center, cv = evaluate_prediction(record, X)
    for i, step in enumerate(steps):
        if automatic[i]:
            jacobian[:, i] = _checked_central_column(
                record, X, cv, variables, i, step, bounds=variables[i].get("domain"),
            )
            continue
        if step is None:
            jacobian[:, i] = np.nan
            continue
        high, low = X.copy(), X.copy()
        high[:, i] += step
        low[:, i] -= step
        a, av = evaluate_prediction(record, high)
        b, bv = evaluate_prediction(record, low)
        jacobian[:, i] = np.where(
            av & bv,
            (a - b) / (2 * step),
            np.where(av & cv, (a - center) / step, np.where(bv & cv, (center - b) / step, np.nan)),
        )
    return jacobian


def _source_jacobian(record, readings, X, valid, context):
    """Resolve sensitivity around the actual saved readings in their original units."""
    if context["derivative_step_policy"] != "scale-aware-central/v1":
        raise ValueError("Unsupported derivative step policy")
    jacobian = np.full(readings.shape, np.nan)
    if not valid.any():
        return jacobian
    rows, center = readings[valid], X[valid]
    variables = input_variables(context)
    units = [public_unit(context, variable) for variable in variables]
    with unit_policy(context):
        try:
            axis_bounds = source_axis_bounds(context)
        except UnresolvedUnitConversion:
            axis_bounds = [None] * len(variables)
        maps = [public_to_working_coefficients(context, variable, source_unit=unit)
                for variable, unit in zip(variables, units, strict=True)]
    bound_schema = prediction_schema(record)
    working_variables = bound_schema["variables"]
    used = set().union(*(inspect_equation(eq, working_variables)["variables"] for eq in prediction_equations(record)))
    kept = np.ones(len(rows), dtype=bool)
    for i, (step, automatic) in enumerate(zip(context["derivative_steps"], context["automatic_derivative_steps"], strict=True)):
        if step is None:
            continue
        direction = [int(axis == i) for axis in range(len(variables))]
        projection = working_direction(bound_schema, direction, units)
        widths = np.full(len(rows), step) if automatic else _decimal_fraction(step)
        scale, offset = maps[i]
        if automatic and axis_bounds[i] is not None and isinstance(scale, Fraction) and isinstance(offset, Fraction):
            public = [None if bound is None else (bound - offset) / scale for bound in axis_bounds[i]]
            if scale < 0:
                public.reverse()
            center_axis = [_decimal_fraction(value) for value in rows[:, i]]
            for bound, sign in zip(public, (1, -1), strict=True):
                if bound is not None:
                    widths = np.minimum(widths, np.asarray([float((value - bound) * sign / 2) for value in center_axis]))
        if automatic:
            widths = np.maximum(widths, 0)
        independent = not any(delta and v["id"] in used for v, delta in zip(working_variables, projection, strict=True))
        estimate, noise, samples, resolved = _public_stencil(
            record, rows, center, kept, units, direction, projection, widths, adaptive=automatic,
            certify=not automatic,
        )
        if automatic:
            fine, fine_noise, endpoints, fine_resolved = _public_stencil(
                record, rows, center, kept, units, direction, projection, widths / 2, adaptive=True,
            )
            estimate = _central_estimate((estimate, fine), (noise, fine_noise), (*samples, *endpoints),
                                         resolved & fine_resolved, independent=independent)
        else:
            distinguishable = (noise <= 1e-3 * abs(estimate)) | (estimate == 0)
            estimate = np.where(distinguishable & np.isfinite(estimate), estimate, np.nan)
        jacobian[valid, i] = estimate
    return jacobian


def study_region_mask(context, arrays, partition, name, *, observed_units=None):
    """Named regions are source-coordinate predicates on the saved observations."""
    return observation_region_mask(arrays[partition + "_input_text"], context, context["regions"][name],
                                   supplied=observed_units)


def train_range_labels(X, feature_ranges):
    """Compare each working input with its frozen Train min/max."""
    limits = np.asarray(feature_ranges, dtype=float)
    in_range = ((X >= limits[:, 0]) & (X <= limits[:, 1])).all(axis=1)
    return np.where(np.isfinite(X).all(axis=1), np.where(in_range, "in_range", "out_of_range"), "invalid_inputs")


def group_metrics(y, prediction, valid, weights, groups, *, risk=None, risk_groups=None, tolerance=None):
    result = {}
    for group in np.unique(groups):
        mask = groups == group
        result[str(group)] = {
            "n_rows": int(mask.sum()),
            "coverage": float(valid[mask].mean()),
            **(prediction_metrics(y[mask], prediction[mask], valid=valid[mask], weights=weights[mask]) if risk is None else
               score_prediction(y[mask], prediction[mask], valid=valid[mask], risk=risk,
                                labels=None if risk_groups is None else risk_groups[mask], tolerance=tolerance,
                                group_universe=risk_groups)),
        }
    return result


def paired_response_evidence(request, ids, y, prediction, valid):
    """Compare stored paired responses, not absolute levels or causal effects."""
    lookup = {key: i for i, key in enumerate(ids)}
    a = np.asarray([lookup[pair[0]] for pair in request["pairs"]])
    b = np.asarray([lookup[pair[1]] for pair in request["pairs"]])
    with np.errstate(over="ignore", invalid="ignore"):
        observed, predicted = y[b] - y[a], prediction[b] - prediction[a]
    pair_valid = valid[a] & valid[b] & np.isfinite(observed) & np.isfinite(predicted)
    return {
        "request_sha256": value_digest(request),
        "data_role": "selection",
        "n_pairs": len(a),
        "n_valid_pairs": int(pair_valid.sum()),
        "n_observations": len(set(a) | set(b)),
        "unit": request["unit"],
        "metrics": prediction_metrics(observed, predicted, valid=pair_valid),
        "observed_difference": [float(v) if np.isfinite(v) else None for v in observed],
        "predicted_difference": [float(v) if np.isfinite(v) else None for v in predicted],
        "valid": pair_valid.tolist(),
        "scope": request["scope"],
        "meaning": "Second minus first at the frozen Selection observations. Shared rows are not independent replicates; no CI, causal or unobserved-path guarantee is inferred.",
    }


def _numerical(context, records, arrays):
    from ..problem import constraint_limits, working_limits

    variables, target = context["variables"], context["target"]
    geometry = context.get("input_geometry")
    requirements = context["requirements"]
    cfg = {
        **context["config"],
        "constraints": working_limits(requirements, context),
    }
    constraints = validation_constraints(
        cfg, variables, target, arrays["train_X"], domain=execution_region(geometry, variables), observed_train=True,
    )
    applications = context["constraint_application"]
    additional_responses = applications["additional_response_constraints"]
    authored_prepared, supplied = authored_response_batches(constraint_limits(requirements["declaration"]), context)
    authored_additional, _ = authored_response_batches(applications["additional"], context)
    response_mode = requirements["required_responses"]["mode"]
    arrays["domain_X"] = np.asarray(
        [[p[v["column"]] for v in variables] for p in constraints.get("domain_probes", [])], dtype=float
    ).reshape(-1, len(variables))
    rows = []
    selection_regions = {name: study_region_mask(context, arrays, "selection", name) for name in context["regions"]}
    columns = observation_columns(context)
    parameter_evidence_ids = set(context.get("parameter_evidence_ids", []))
    discovery_constraints = applications["discovery_constraints"]
    for index, record in enumerate(records):
        row = {"id": record["id"], "kind": record["kind"], "eligible": False, "reason": None}
        row["local_parameter_identifiability"] = {
            "status": "not_computed",
            "reason": "Not requested for this record via parameter_evidence_ids; prediction metrics and eligibility are independent.",
            "data_role": "selection",
        }
        equations = prediction_equations(record)
        if len(equations) == 1:
            row["coefficient_unit_inference"] = deepcopy(record["coefficient_unit_inference"])
        elif equations:
            row["component_coefficient_units"] = deepcopy(record["component_coefficient_units"])
        row["prediction_available"] = bool(equations)
        row["hypothesis"] = context.get("hypothesis_groups", {}).get(record["id"])
        if record["kind"] == "implicit":
            row["residual_evidence"] = {}
            for partition in ("train", "selection"):
                evidence, residual, valid = observed_residual_evidence(
                    record, arrays[partition + "_X"], arrays[partition + "_y"],
                    source=arrays[partition + "_source_X"], readings=arrays[partition + "_input_text"],
                    target_readings=arrays[partition + "_target_text"], columns=columns,
                    observation_valid=arrays.get(partition + "_input_observation_valid"),
                )
                row["residual_evidence"][partition] = evidence
                arrays[f"c{index}_{partition}_native_residual"] = residual
                arrays[f"c{index}_{partition}_native_residual_valid"] = valid
        if not equations:
            if record["id"] in parameter_evidence_ids:
                row["local_parameter_identifiability"] = {
                    "status": "unavailable", "reason": "No X-only prediction", "data_role": "selection",
                }
            row["requirements_eligible"] = None
            row["prediction_status"] = "unavailable"
            row["reason"] = record.get(
                "prediction_unavailable_reason", record.get("unavailable_reason", "No X-only prediction")
            )
            row["evaluation_scope"] = (
                "native relation retained; target-prediction question unavailable, not invalidated by that alone"
            )
            row["response_evaluation"] = [{
                "status": "not_evaluated", "reason": row["reason"],
                "point_origin": "current_study",
                "data_role": "response evaluation unavailable: no X-only prediction",
                "independence": "not_asserted",
            }]
            row["constraint_application"] = constraint_application(record, [], context)
            rows.append(row)
            continue
        stats = {
            key: sum(inspect_equation(eq, variables)[key] for eq in equations)
            for key in ("n_nodes", "n_parameters", "n_stored_nodes")
        }
        row["execution"] = {
            "native_arithmetic": sorted({eq.get("arithmetic", "strict_real") for eq in equations}),
            "prediction": "finite real-domain projection; invalid intermediate rows retained",
            "stored_nodes": stats["n_stored_nodes"],
            "expanded_nodes": stats["n_nodes"],
            "node_coordinate_system": "working",
        }
        checks = []
        for number, equation in enumerate(equations):
            component = check_constraints(
                equation,
                variables,
                target,
                requirements["allowed_operators"],
                constraints,
                include_response=False,
                context=context,
            )
            checks.extend([{**c, "member": number} for c in component])
            if record.get("source_constraints"):
                source_checks = check_constraints(
                    equation,
                    record["variables"],
                    record["target"],
                    record["source_operators"],
                    record["source_constraints"],
                    context=record["source_schema"],
                    response_mode=record["origin"].get("search_response_mode", "search"),
                )
                checks.extend([{**c, "member": number, "name": "source/" + c["name"]} for c in source_checks])

        def view_prediction(points, record=record):
            values, valid = evaluate_prediction(record, points)
            return np.where(valid, values, np.nan)

        def authored_prediction(points, readings, record=record):
            admitted = authored_response_membership(readings, points, context, prediction_schema(record), supplied)
            values, valid, view, output = _prediction_evaluation(record, points, input_admitted=admitted)
            return np.where(valid & view & output, values, np.nan)

        response_view = prediction_response_view(record)
        prepared = prediction_constraints(view_prediction, variables, target, constraints, response_mode=response_mode,
                                          predict_authored=authored_prediction, authored_batches=authored_prepared,
                                          equations=equations, response_view=response_view)
        additional = prediction_constraints(view_prediction, variables, target, additional_responses, response_mode="filter",
                                            predict_authored=authored_prediction, authored_batches=authored_additional,
                                            equations=equations, response_view=response_view)
        for origin, results in (("prepared_problem", prepared), ("additional_study", additional)):
            checks.extend({**{name: value for name, value in item.items() if name != "points"}, "point_origin": origin}
                          for item in results)
        row["response_evaluation"] = response_evaluation(variables, prepared, additional)
        fit_check = response_fit_check(record["native_check"], discovery_constraints, response_mode=response_mode)
        if fit_check is not None:
            checks.append(fit_check)
        row["constraint_application"] = constraint_application(record, checks, context)
        row["complexity_scope"] = (
            "sum of source-coordinate AST nodes over retained members; limits checked per member"
            if record["kind"] == "ensemble"
            else "expanded source-coordinate prediction AST"
        )
        failures = [c["name"] + ":" + c["status"] for c in checks if c["required"] and c["status"] != "pass"]
        if record["native_check"].get("passed") is False:
            failures.append("native fidelity failed")
        schema = prediction_schema(record)
        effective_variables = schema["variables"]
        for wanted, effective in zip(variables, effective_variables, strict=True):
            if wanted.get("domain") is not None and effective.get("domain") != wanted["domain"]:
                failures.append("Source input domain is narrower; explicitly restrict the requested study")
        # Required semantics/admissibility are distinct from point-prediction evidence.
        # A coefficient question does not inherit an engineering RMSE threshold.
        row["requirements_eligible"] = not failures
        row["requirement_failures"] = list(failures)
        if record["kind"] == "explicit" and record["equation"].get("template") is not None:
            row["template"] = (
                _template_readout(record["equation"], variables, arrays["selection_X"])
                if not failures
                else {"status": "unavailable", "reason": "; ".join(failures)}
            )
        if record["id"] in parameter_evidence_ids:
            if not np.asarray(arrays.get("selection_input_observation_valid", [True]), dtype=bool).all():
                row["local_parameter_identifiability"] = {
                    "status": "unavailable", "data_role": "selection",
                    "reason": "Source observations include invalid physical or chart coordinates; no row exclusion or projected-point sensitivity substituted",
                }
            elif failures:
                row["local_parameter_identifiability"] = {
                    "status": "unavailable", "reason": "; ".join(failures), "data_role": "selection",
                }
            else:
                from ..hypotheses import observed_input_valid

                selection = arrays["selection_X"]
                admitted = observed_input_valid(
                    schema, selection, arrays["selection_source_X"], arrays["selection_input_text"],
                    units=columns["input_units"],
                )
                row["local_parameter_identifiability"] = local_parameter_evidence(
                    record, selection, variables, target, input_admitted=admitted,
                )
        metrics = {}
        for partition in ("train", "selection"):
            X, y = arrays[partition + "_X"], arrays[partition + "_y"]
            prediction, valid = evaluate_observed_prediction(
                record, X, arrays[partition + "_source_X"], arrays[partition + "_input_text"],
                units=columns["input_units"],
            )
            observed_valid = arrays.get(partition + "_input_observation_valid")
            if observed_valid is not None:
                if np.asarray(observed_valid).shape != valid.shape:
                    raise ValueError("Saved input observation validity differs from the observation rows")
                valid = valid & np.asarray(observed_valid, dtype=bool)
            arrays[f"c{index}_{partition}_prediction"] = prediction
            arrays[f"c{index}_{partition}_valid"] = valid
            arrays[f"c{index}_{partition}_residual"] = y - prediction
            if context.get("compute_derivatives", False):
                arrays[f"c{index}_{partition}_jacobian"] = _source_jacobian(
                    record, arrays[partition + "_input_text"], X, valid, context,
                )
                arrays[f"c{index}_{partition}_jacobian_valid"] = np.isfinite(arrays[f"c{index}_{partition}_jacobian"])
            metrics[partition] = score_prediction(y, prediction, valid=valid, risk=context.get("comparison_risk", {}),
                labels=arrays.get(partition + "_risk_groups"), tolerance=context.get("engineering_tolerance"))
            if not valid.all() or metrics[partition]["rmse"] is None:
                failures.append(f"{partition}: invalid coverage")
        if context.get("response_validation") is not None:
            row["response_validation"] = paired_response_evidence(
                context["response_validation"],
                arrays["selection_ids"],
                arrays["selection_y"],
                arrays[f"c{index}_selection_prediction"],
                arrays[f"c{index}_selection_valid"],
            )
        probe_prediction, probe_valid = evaluate_prediction(record, arrays["domain_X"])
        arrays[f"c{index}_domain_prediction"], arrays[f"c{index}_domain_valid"] = probe_prediction, probe_valid
        for name, points in context["slices"].items():
            readings = slice_readings(points, points["source_columns"])
            _, _, prediction, _, valid = public_prediction(record, None, context, source_points=readings)
            arrays[f"c{index}_slice_{name}_prediction"] = prediction
            arrays[f"c{index}_slice_{name}_valid"] = valid
        regions = {}
        for name, mask in selection_regions.items():
            regions[name] = {
                "n_rows": int(mask.sum()),
                **score_prediction(
                    arrays["selection_y"][mask],
                    arrays[f"c{index}_selection_prediction"][mask],
                    valid=arrays[f"c{index}_selection_valid"][mask],
                    risk=context.get("comparison_risk", {}),
                    labels=arrays["selection_risk_groups"][mask] if "selection_risk_groups" in arrays else None,
                    group_universe=arrays.get("selection_risk_groups"),
                    tolerance=context.get("engineering_tolerance"),
                ),
            }
        row.update(
            {
                "eligible": not failures,
                "reason": "; ".join(failures) or None,
                "checks": checks,
                "metrics": metrics,
                "regions": regions,
                "n_nodes": sum(source_complexity(eq, context) for eq in equations),
                "working_n_nodes": stats["n_nodes"],
                "n_parameters": stats["n_parameters"],
                "formula": "Native ensemble view: " + str(record["execution_view"])
                if record["kind"] == "ensemble"
                else equation_text(equations[0], variables),
            }
        )
        row["applicable_schema"] = schema
        row["strata"] = {
            partition: group_metrics(
                arrays[partition + "_y"],
                arrays[f"c{index}_{partition}_prediction"],
                arrays[f"c{index}_{partition}_valid"],
                arrays[partition + "_weights"],
                arrays[partition + "_strata"],
                risk=context.get("comparison_risk", {}), risk_groups=arrays.get(partition + "_risk_groups"),
                tolerance=context.get("engineering_tolerance"),
            )
            for partition in ("train", "selection")
            if partition + "_strata" in arrays
        }
        row["groups"] = {}
        if "selection_groups" in arrays:
            for group in np.unique(arrays["selection_groups"]):
                mask = arrays["selection_groups"] == group
                row["groups"][str(group)] = {
                    "n_rows": int(mask.sum()),
                    **score_prediction(
                        arrays["selection_y"][mask],
                        arrays[f"c{index}_selection_prediction"][mask],
                        valid=arrays[f"c{index}_selection_valid"][mask],
                        risk=context.get("comparison_risk", {}),
                        labels=arrays["selection_risk_groups"][mask] if "selection_risk_groups" in arrays else None,
                        group_universe=arrays.get("selection_risk_groups"),
                        tolerance=context.get("engineering_tolerance"),
                    ),
                }
        row["native_fidelity"] = (
            "not applicable: user-declared equation"
            if record["origin"].get("engine") == "manual"
            else "not applicable: common evaluator reference, no independent native oracle"
            if "shared_evaluator_reference" in record["native_check"].get("kind", "")
            else "verified within recorded native checks"
            if record["native_check"].get("passed") is True
            else "unverified"
            if record["native_check"].get("passed") is None
            else "failed"
        )
        rows.append(row)
    return rows
