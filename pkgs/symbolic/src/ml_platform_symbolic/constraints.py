"""Finite, explicit checks; sampled response checks never imply global validity."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import numpy as np

from .domains import within_bounds
from .expression_graph import expanded_equation
from .expressions import evaluate, inspect_equation
from .operators import DIMENSION_RULES
from .parameters import fixed_scalar, free_parameter_names, parameter_coordinate_role
from .response_arithmetic import declared_response_number, stencil_response
from .response_search import exact_response_denominator, response_denominator, response_stencil, scientific_stencil
from .units import ONE, operation_role, quantity_role, same_coordinate, unit_spec


def _same_numeric_units(a, b):
    # Radians have no physical dimension; this is NOT a Hz/angular conversion.
    # Conversion and physical parameter aliases retain quantity-kind checks.
    return a.cycle == b.cycle and same_coordinate(a, b, quantity=False)


def _unknown_unit_errors(equation, variables, target):
    """Find contradictions without assigning a unit to any unknown declaration.

    Unit products are linear in rational exponents. Incremental elimination
    retains known numerical coordinates (including scale/cycle), using the same
    Unit arithmetic and comparison as the ordinary checker. No symbolic solver
    or unit guesses enter candidate prediction or known-unit fast paths.
    """
    parameters = equation["parameters"]
    inputs = {v["id"]: unit_spec(v.get("unit")) for v in variables}
    pivots, errors = {}, []
    opaque = 0

    def declaration(spec, identity):
        return ({identity: Fraction(1)}, ONE) if spec is None else ({}, spec)

    def product(left, right, sign=1):
        weights = dict(left[0])
        for name, value in right[0].items():
            weights[name] = weights.get(name, Fraction(0)) + sign * value
            if not weights[name]:
                del weights[name]
        return weights, left[1].product(right[1], sign)

    def power(term, exponent):
        return {name: value * exponent for name, value in term[0].items() if value * exponent}, term[1].power(exponent)

    def equal(left, right, origin):
        try:
            reversed_weights, rhs = product(right, left, -1)
            weights = {name: -value for name, value in reversed_weights.items()}
            origins = {origin}
            while weights:
                name = min(weights)
                factor = weights[name]
                if name not in pivots:
                    pivots[name] = (power((weights, rhs), 1 / factor), origins)
                    return
                (other, known), previous = pivots[name]
                origins |= previous
                weights, rhs = product((weights, rhs), power((other, known), factor), -1)
            if not _same_numeric_units(rhs, ONE):
                errors.append("Known unit-coordinate requirements conflict across unknown expressions: "
                              + "; ".join(sorted(origins)))
        except (ValueError, OverflowError, ZeroDivisionError, TypeError):
            # An unrepresentable coordinate calculation is not a proof of
            # inconsistency. The ordinary result remains unknown.
            return

    def parameter(name):
        return declaration(unit_spec(parameters[name].get("unit")), ("parameter", name))

    def visit(node):
        nonlocal opaque
        if "var" in node:
            return declaration(inputs[node["var"]], ("variable", node["var"]))
        if "param" in node:
            return parameter(node["param"])
        if "const" in node:
            return {}, ONE
        args = [visit(child) for child in node["args"]]
        op = node["op"]
        rule = DIMENSION_RULES[op]
        if any(term[1].offset for term in args):
            errors.append("Affine equation coordinates unsupported; convert absolute temperature inputs to K")
        try:
            if rule == "additive":
                equal(*args, "addition/subtraction")
                return args[0]
            if rule in {"product", "quotient"}:
                return product(*args, 1 if rule == "product" else -1)
            if rule == "preserve":
                return args[0]
            if rule == "sqrt":
                return power(args[0], Fraction(1, 2))
            if rule in {"power", "root"}:
                equal(args[1], ({}, ONE), "power/root index")
                exponent = fixed_scalar(node["args"][1], parameters)
                if exponent is not None:
                    return power(args[0], 1 / exponent if rule == "root" else exponent)
            elif rule in {"trigonometric", "inverse_trigonometric", "dimensionless"}:
                equal(args[0], ({}, ONE), op + " argument")
                return {}, ONE
        except (ValueError, OverflowError, ZeroDivisionError, TypeError):
            pass
        # General learned powers and unsupported operators have unknown output
        # units. Constraints already found inside their children remain active.
        opaque += 1
        return {("expression", str(opaque)): Fraction(1)}, ONE

    for name, spec in parameters.items():
        if spec.get("tied_to") is not None:
            equal(parameter(name), parameter(spec["tied_to"]), "shared coefficient identity")
    result = visit(equation["ast"])
    if target is not None:
        wanted = unit_spec(target.get("unit"))
        if wanted is not None:
            equal(result, ({}, wanted), "target unit coordinates")
    return list(dict.fromkeys(errors))


def equation_unit(equation, variables):
    """Infer coordinates without guessing unknown declarations or quantity kinds."""
    result, _, errors = _equation_quantity(equation, variables)
    return result, errors


def declared_quantity_kind(equation, variables):
    """Propagate explicit kind labels through operations that preserve them."""
    equation = expanded_equation(equation)
    kinds = {variable["id"]: variable.get("quantity_kind") for variable in variables}

    def untyped_scalar(node):
        if "const" in node:
            return True
        if "param" in node:
            parameter = equation["parameters"][node["param"]]
            return parameter.get("quantity_kind") is None and unit_spec(parameter.get("unit")) == ONE
        return False

    def visit(node):
        if "var" in node:
            return kinds[node["var"]]
        if "param" in node:
            return equation["parameters"][node["param"]].get("quantity_kind")
        if "const" in node:
            return None
        arguments = node["args"]
        rule = DIMENSION_RULES[node["op"]]
        if rule == "preserve":
            return visit(arguments[0])
        if rule == "additive":
            left, right = map(visit, arguments)
            return left if left == right else None
        if rule in {"product", "quotient"} and untyped_scalar(arguments[1]):
            return visit(arguments[0])
        if rule == "product" and untyped_scalar(arguments[0]):
            return visit(arguments[1])
        return None

    return visit(equation["ast"])


def _equation_quantity(equation, variables, *, target=None):
    """Compute numerical units and point/difference meaning in one postorder walk."""
    equation = expanded_equation(equation)
    errors = []
    declarations = {v["id"]: v for v in variables}

    def visit(node):
        if "var" in node:
            declaration = declarations[node["var"]]
            unit, role = unit_spec(declaration.get("unit")), quantity_role(declaration)
            return (replace(unit, role=role) if unit is not None else None), role
        if "const" in node:
            return ONE, None
        if "param" in node:
            unit = unit_spec(equation["parameters"][node["param"]].get("unit"))
            role = parameter_coordinate_role(equation["parameters"], node["param"])
            return (replace(unit, role=role) if unit is not None else None), role
        children = [visit(a) for a in node["args"]]
        args, roles = [child[0] for child in children], [child[1] for child in children]
        # A known output dimension (e.g. sin -> unit1) cannot establish the
        # meaning of an unresolved intermediate quantity used as its argument.
        kind_known = all(a is None or a.kind_known for a in args)
        op = node["op"]
        rule = DIMENSION_RULES[op]
        role = operation_role(op, args if not errors else [None] * len(args), roles)

        def result(unit):
            return (replace(unit, role=role, kind_known=unit.kind_known and kind_known)
                    if unit is not None else None), role

        if rule in {"power", "root"} and args[1] is not None and not _same_numeric_units(args[1], ONE):
            errors.append("power/root index requires dimensionless canonical input")
        if any(a is None for a in args):
            return result(None)
        if any(a.offset for a in args):
            errors.append("Affine equation coordinates unsupported; convert absolute temperature inputs to K")
            return result(None)
        try:
            if rule == "additive":
                if not _same_numeric_units(*args):
                    errors.append("addition/subtraction unit coordinates differ; explicit conversion required")
                # Compatible coherent numbers do not establish the same quantity
                # kind. In particular rad/1 arithmetic must not depend on which
                # summand happened to be on the left. Hz still fails above.
                if args[0].angle != args[1].angle or not all(a.kind_known for a in args):
                    return result(replace(args[0], angle=Fraction(0), kind_known=False))
                return result(args[0])
            if rule in {"product", "quotient"}:
                return result(args[0].product(args[1], 1 if rule == "product" else -1))
            if rule == "preserve":
                return result(args[0])
            if rule in {"power", "root"}:
                power = fixed_scalar(node["args"][1], equation["parameters"])
                if power is None:
                    return result(ONE if _same_numeric_units(args[0], ONE) else None)
                return result(args[0].power(1 / power if rule == "root" else power))
            if rule == "sqrt":
                return result(args[0].power(Fraction(1, 2)))
            if rule == "trigonometric":
                if args[0].cycle or not _same_numeric_units(args[0], ONE):
                    errors.append(f"{op} requires radians or canonical dimensionless input")
                return result(ONE)
            if args[0].cycle or not _same_numeric_units(args[0], ONE):
                errors.append(f"{op} requires dimensionless canonical input")
            return result(unit_spec("rad") if rule == "inverse_trigonometric" else ONE)
        except (ValueError, ZeroDivisionError, OverflowError):
            errors.append("Invalid dimensional power/unit coordinate")
            return result(None)

    result, role = visit(equation["ast"])
    for guard in equation.get("guards", []):
        guard_unit, guard_role = visit(guard["expression"])
        if guard.get("relation") == "quantity":
            expected = unit_spec(target.get("unit")) if target is not None else result
            if guard_unit is not None and expected is not None and not _same_numeric_units(guard_unit, expected):
                errors.append("Retained original expression output unit conflicts with the target quantity")
            expected_role = quantity_role(target) if target is not None else role
            if guard_role is not None and expected_role is not None and guard_role != expected_role:
                errors.append("Retained original expression value/difference meaning conflicts with the target quantity")
        if guard_unit is None:
            result = None
    if result is None and not errors:
        errors.extend(_unknown_unit_errors(equation, variables, target))
    return result, role, errors


def dimensions(equation, variables, target):
    result, produced_role, errors = _equation_quantity(equation, variables, target=target)
    wanted = unit_spec(target.get("unit"))
    wanted_role = quantity_role(target)
    if produced_role is not None and wanted_role is not None and produced_role != wanted_role:
        errors.append("point/value and difference output meanings conflict")
    if result is not None and wanted is not None and not _same_numeric_units(result, wanted):
        errors.append("target unit coordinates differ; compatible dimensions alone do not convert numbers")
    if errors:
        return "fail", errors
    if result is None or wanted is None:
        return "unknown", []
    if wanted_role is not None and produced_role is None:
        return "unknown", ["Point/value or difference output meaning is unresolved"]
    if not result.kind_known or not wanted.kind_known:
        return "unknown", ["Quantity kind is unresolved; numerical unit coordinates alone do not establish it"]
    return "pass", []


def response_check(equation, variables, target, request, *, predict=None, authored_readings=None,
                   equations=None, response_view=None, exact_target=None):
    """A declared finite-step response question, not a global derivative proof."""
    columns = [v["column"] for v in variables]
    feature = columns.index(request["feature"]) if "feature" in request else None
    stencil, _ = response_stencil(variables, request)
    step, order = request["step"], request["order"]
    predictor = predict if predict is not None else lambda points: evaluate(equation, points, variables)
    if authored_readings is None:
        a, center, b = (predictor(points) for points in stencil)
    else:
        a, center, b = (predictor(points, readings) for points, readings in zip(stencil, authored_readings, strict=True))
    valid = np.isfinite(a) & np.isfinite(center) & np.isfinite(b)
    for values in (a, center, b):
        valid &= within_bounds(values, target.get("domain"))
    response_denominator(step, order)
    exact_stencil, exact_step = scientific_stencil(variables, request)
    denominator = exact_response_denominator(exact_step, order)
    lower = -declared_response_number(request.get("exact_tolerance", request["tolerance"]))
    bounds = (lower, None) if request["sign"] == 1 else (None, -lower)
    equations = equations if equation is None else [equation]
    variable_ids = [variable["id"] for variable in variables]
    response = np.full(len(center), np.nan)
    violation = np.zeros(len(center))
    states = np.full(len(center), "invalid", dtype=object)
    for index in np.flatnonzero(valid):
        if not equations:
            states[index] = "unknown"
            continue
        value, states[index], amount = stencil_response(
            equations, variable_ids, tuple(batch[index] for batch in exact_stencil), order, denominator, bounds,
            domain=target.get("domain") if exact_target is None else exact_target, **(response_view or {}),
        )
        if value is not None:
            response[index] = value
        if states[index] == "fail":
            violation[index] = max(np.nextafter(0., 1.), amount)
    unresolved = states == "unknown"
    valid = (states == "pass") | (states == "fail")
    worst = int(np.argmax(np.where(valid, violation, np.inf)))
    status = ("fail" if np.any(valid & (violation > 0)) or not (valid | unresolved).all() else
              "unknown" if unresolved.any() else "pass")
    return {
        "name": request.get("name", f"response_{request.get('feature', 'declared_path')}_{request['order']}"),
        "status": status,
        "method": "central finite-step response with enclosed arithmetic; no global guarantee",
        "reason": (None if valid.all() else
                   "Arithmetic enclosure could not resolve the response or a guard" if unresolved.any()
                   else "Invalid response rows retained; none dropped"),
        "feature": request.get("feature"),
        "direction": request.get("source_direction", request.get("direction")),
        "working_direction": request.get("direction"),
        "path_unit": request.get("path_unit"),
        "order": request["order"],
        "sign": request["sign"],
        "step": step,
        "tolerance": request["tolerance"],
        "response_unit": f"({target.get('unit')})/({request.get('path_unit') if feature is None else variables[feature].get('unit')})^{request['order']}",
        "n_points": len(center),
        "n_valid": int(valid.sum()),
        "n_roundoff_unresolved": int(unresolved.sum()),
        **response_statistics(violation, valid),
        "worst_point": request["points"][worst],
        "worst_response": float(response[worst]) if valid[worst] else None,
        "knowledge": request.get("knowledge", "user-declared response assumption"),
    }


def check_constraints(equation, variables, target, operators, constraints, *, include_response=True, context=None,
                      response_mode=None):
    """Enforce source AST size; direct expressions without a map use their declared AST."""
    stats = inspect_equation(equation, variables)
    records = []

    def record(name, passed, required=True, method="structural", reason=None):
        records.append(
            {
                "name": name,
                "status": passed if isinstance(passed, str) else "pass" if passed else "fail",
                "required": required,
                "method": method,
                "reason": reason,
            }
        )

    record("operators", stats["operators"] <= set(operators))
    if context is None:
        size = stats["n_nodes"]
        method = "declared expression-coordinate AST; no source mapping supplied"
    else:
        from .coordinates import source_complexity
        size = source_complexity(equation, context)
        method = "expanded source-coordinate AST"
    record("max_nodes", size <= constraints["max_nodes"], method=method)
    records[-1].update(count=size, limit=constraints["max_nodes"])
    if constraints.get("max_free_parameters") is not None:
        count = len(free_parameter_names(equation))
        record("max_free_parameters", count <= constraints["max_free_parameters"])
        records[-1].update(count=count, limit=constraints["max_free_parameters"])
    allowed = constraints.get("allowed_variables")
    if allowed is not None:
        record("variables", stats["variables"] <= set(allowed))
    status, reasons = dimensions(equation, variables, target)
    record("units", status, constraints["require_units"] or status == "fail", reason="; ".join(reasons) or None)
    if constraints.get("equation_template") is not None or equation.get("template") is not None:
        from .equation_templates import template_checks

        records.extend(template_checks(equation, variables, target, constraints.get("equation_template")))
    if include_response:
        records.extend(
            prediction_constraints(lambda points: evaluate(equation, points, variables), variables, target, constraints,
                                   equations=[equation],
                                   response_mode=response_mode)
        )
    return records


def prediction_constraints(predict, variables, target, constraints, *, response_mode=None,
                           predict_authored=None, authored_batches=None, equations=None, response_view=None):
    """Checks of one prediction view, separate from component AST admissibility."""
    from .response_search import point_excess, response_intent

    records = []
    enforcement = response_intent(constraints, response_mode)

    def record(name, passed, method="structural"):
        records.append(
            {"name": name, "status": passed if isinstance(passed, str) else "pass" if passed else "fail",
             "required": True, "method": method, "reason": None}
        )

    def point_results(X, prediction, limits, *, domain=None, exact_domain=None, exact=None,
                      exact_limits=None, hard=True):
        values = np.asarray(prediction, dtype=float).copy()
        valid = within_bounds(values, domain)
        amounts = np.broadcast_to(point_excess(values, limits), values.shape).copy()
        states = np.where(valid, np.where(amounts > 0, "fail", "pass"), "invalid")
        if equations and (list(limits) != [None, None] or domain is not None):
            from .units import _read_coefficient

            variable_ids = [variable["id"] for variable in variables]
            for index in np.flatnonzero(valid):
                point = X[index] if exact is None else [_read_coefficient(part) for part in exact[index]]
                value, state, amount = stencil_response(
                    equations, variable_ids, [point], 0, 1., limits if exact_limits is None else exact_limits,
                    domain=domain if exact_domain is None else exact_domain, **(response_view or {}),
                )
                if hard and amounts[index] > 0 and state != "invalid":
                    state = "fail"
                    amount = max(amounts[index], amount or 0.)
                elif not hard:
                    values[index] = np.nan if value is None else value
                states[index] = state
                amounts[index] = 0. if amount is None else amount
        status = ("fail" if np.isin(states, ("fail", "invalid")).any() else
                  "unknown" if (states == "unknown").any() else "pass")
        amounts = np.where(states == "fail", np.maximum(amounts, np.nextafter(0., 1.)), 0.)
        return values, states, status, amounts

    def sampled(result, points):
        result.update(response_enforcement=enforcement, required=enforcement != "soft", points=points)
        if enforcement == "soft":
            # A finite violation is a soft preference. Undefined arithmetic or
            # a prediction outside physical support has no finite penalty.
            valid = result["n_points"] == result["n_valid"]
            record(result["name"] + "_validity", valid, method="finite response at declared points")
            records[-1].update(n_points=result["n_points"], n_valid=result["n_valid"], reason=result["reason"])

    exact_target = constraints.get("exact_target_domain")
    if constraints.get("domain_probes"):
        # Automatic validity coverage is NOT an expansion of explicit response bounds.
        X = np.asarray([[p[v["column"]] for v in variables] for p in constraints["domain_probes"]], dtype=float)
        prediction = predict(X)
        valid = np.isfinite(prediction)
        record("domain_prediction_validity", bool(valid.all()),
               method="automatic domain points; finite prediction only, no response-bound expansion")
        records[-1].update(n_points=len(X), n_valid=int(valid.sum()))
        if target.get("domain") is not None:
            _, _, status, _ = point_results(X, prediction, target["domain"], exact_limits=exact_target)
            record("target_domain_validity", status,
                   method="automatic domain points; declared target domain only")
    if constraints.get("probes"):
        X = np.asarray([[p[v["column"]] for v in variables] for p in constraints["probes"]], dtype=float)
        prediction = predict(X) if predict_authored is None else predict_authored(X, authored_batches["probes"])
        limits = constraints.get("response_bounds", [None, None])
        domain = target.get("domain")
        exact = constraints.get("exact_probes")
        checked, states, status, violation = point_results(
            X, prediction, limits, domain=domain, exact_domain=exact_target,
            exact=exact, exact_limits=constraints.get("exact_response_bounds"), hard=enforcement != "soft",
        )
        record(
            "probe_response",
            status,
            method=constraints.get("probe_method", "explicit sampled probes; no global guarantee"),
        )
        valid = np.isin(states, ("pass", "fail"))
        worst = int(np.argmax(np.where(valid, violation, np.inf)))
        reason = None
        if not valid.all():
            reason = ("Arithmetic enclosure could not resolve a probe or guard" if (states == "unknown").any()
                      else "Invalid probe rows retained; none dropped")
        elif enforcement != "soft" and states[worst] == "fail":
            reason = ("Executable prediction violates the sampled bound"
                      if point_excess(checked[worst], limits) > 0
                      else "Scientific enclosure places the point outside the sampled bound")
        records[-1].update(
            n_points=len(X), n_valid=int(valid.sum()),
            **response_statistics(violation, valid),
            response_unit=target.get("unit"), response_bounds=limits,
            worst_point=constraints["probes"][worst],
            worst_prediction=float(checked[worst]) if valid[worst] else None,
            reason=reason,
        )
        sampled(records[-1], constraints["probes"])
        if domain is not None:
            _, _, status, _ = point_results(X, prediction, domain, exact=exact, exact_limits=exact_target)
            record(
                "target_domain_probes",
                status,
                method="explicit sampled probes; no global guarantee",
            )
    checks = constraints.get("response_checks", [])
    for index, request in enumerate(checks):
        result = response_check(None, variables, target, request, predict=predict_authored or predict,
                                equations=equations, response_view=response_view, exact_target=exact_target,
                                authored_readings=None if authored_batches is None else authored_batches["response_checks"][index])
        records.append(result)
        sampled(result, request["points"])
    return [{**item, "fit_dependent": True} for item in records]


def artifact_size_coordinate(payload):
    """Native artifacts declare the common source-coordinate size limit."""
    if payload.get("complexity_coordinate") != "source":
        raise ValueError("Artifact requires source complexity_coordinate; rerun discovery")
    return "source"



def response_statistics(violation, valid):
    """Invalid points count as failed checks, never as measured finite violations."""
    valid = np.asarray(valid, dtype=bool)
    violation = np.asarray(violation, dtype=float)
    n = len(valid)
    n_bad = int(np.sum(valid & (violation > 0)))
    n_invalid = int(np.sum(~valid))
    finite = valid & np.isfinite(violation)
    return {
        "n_violating": n_bad, "n_invalid": n_invalid,
        "violation_rate": n_bad / n if n else None,
        "failure_rate": (n_bad + n_invalid) / n if n else None,
        "rate_denominator": "all declared points; invalid points separate from finite violations",
        "max_violation": float(violation.max()) if n and finite.all() else None,
        "max_finite_violation": float(violation[finite].max()) if finite.any() else None,
    }


def response_evaluation(variables, prepared, additional):
    """Describe existing study checks by point origin; no independent-Test claim.

    Additional study conditions participate in Selection eligibility. Their external
    history is not knowable here, and shared points are explicitly counted.
    """
    discovery_points = [p for result in prepared for p in result.get("points", [])]
    rows = []
    for name, checks in (("prepared_problem", prepared), ("additional_study", additional)):
        results = [result for result in checks if "response_enforcement" in result]
        if not results:
            results = [{"status": "not_evaluated", "reason": "No response evaluation points specified"}]
        for result in results:
            point_rows = result.get("points", [])
            rows.append({**result, "point_origin": name,
                "data_role": ("Selection response diagnostic; not independent Test" if result.get("response_enforcement") == "soft"
                              else "Selection eligibility; not independent Test"),
                "independence": "not_asserted; external reuse history unknown",
                "coordinates": "working; canonical units and frozen input geometry",
                "point_units": {v["column"]: v.get("unit") for v in variables},
                "bounds_scope": "bounds apply only to the points declared in this condition",
                "overlap_with_prepared_points": (sum(p in discovery_points for p in point_rows)
                                                 if name == "additional_study" else None),
                "points": point_rows})
    return rows
