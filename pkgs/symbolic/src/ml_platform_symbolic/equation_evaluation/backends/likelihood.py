"""Constrained profile likelihood using the existing scalar optimizer and equation semantics."""

from importlib.metadata import version

import numpy as np

from ...domains import within_bounds
from ...execution_views import bind_view
from ...expressions import evaluate
from ...fitting import constrained_minimum
from ...parameters import free_parameter_names, with_parameters
from ...question_results import coefficient_quantity_equation, quantity_coordinate_map, quantity_function
from ...response_search import response_bounds, response_feasible, response_values
from ...units import apply_quantity_map


def _norm(values):
    values = np.asarray(values, dtype=float)
    size = float(np.max(abs(values), initial=0))
    return size*float(np.linalg.norm(values/size)) if size else 0.0


def _upper_norm(values, squared_extra=0):
    from fractions import Fraction as F

    values = np.asarray(values, dtype=float)
    squared = sum(F(float(v))**2 for v in values.flat)+F(squared_extra)
    result = float(np.hypot(_norm(values), np.sqrt(float(squared_extra))))
    if not np.isfinite(result):
        raise ValueError("Unrepresentable inference norm")
    while F(result)**2 < squared:
        result = float(np.nextafter(result, np.inf))
    return float(np.nextafter(result, np.inf)) if squared else 0.


def _power_coordinate(value):
    from fractions import Fraction as F

    value = F(value)
    exponent = value.numerator.bit_length()-value.denominator.bit_length()
    if F(2)**exponent > value:
        exponent -= 1
    scale = float(F(2)**exponent)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Unrepresentable power-of-two inference coordinate")
    return scale, exponent


def _exact_scale(values, exponents):
    from fractions import Fraction as F

    values = np.asarray(values, dtype=float)
    exponents = np.broadcast_to(exponents, values.shape)
    with np.errstate(all="ignore"):
        mapped = np.ldexp(values, exponents)
    if not np.isfinite(mapped).all() or any(
        F(float(a))*F(2)**int(e) != F(float(b)) for a, e, b in zip(values.flat, exponents.flat, mapped.flat, strict=True)
    ):
        raise ValueError("Nominal inference conditioning is not exactly representable")
    return mapped


def _affine_model(equation, names, X, variables, *, ast=None, coordinates=(1, 0)):
    """Exact coefficient algebra and an error envelope for the ORIGINAL Float AST.

    Error forms are sums of absolute affine forms, in absolute parameter
    coordinates. They describe rounding; they never rewrite the executable AST.
    Parameter-free input bases use their actual frozen floating evaluation.
    """
    from fractions import Fraction as F

    X = np.asarray(X, dtype=float)
    count, width = len(X), len(names)
    parameters = equation["parameters"]
    one, rounding = F(1), F(1, 2**52)
    tiny = F(float(np.nextafter(0., 1.)))

    def exact(values):
        return np.asarray([F(float(v)) for v in np.broadcast_to(values, (count,))], dtype=object)

    def zeros():
        return np.full((count, width), F(0), dtype=object)

    def scaled(forms, factor):
        return [(c*factor, a*factor[:, None]) for c, a in forms]

    def visit(node):
        coefficients = zeros()
        if "param" in node:
            name, seen = node["param"], set()
            while parameters[name].get("tied_to"):
                if name in seen:
                    raise ValueError("Cyclic affine coefficient alias")
                seen.add(name)
                name = parameters[name]["tied_to"]
            if name in names:
                coefficients[:, names.index(name)] = one
                return exact(0), coefficients, [], True
            return exact(parameters[name]["value"]), coefficients, [], False
        if "var" in node or "const" in node:
            values = evaluate({**equation, "ast": node}, X, variables)
            return exact(values), coefficients, [], False
        args = [visit(child) for child in node["args"]]
        if not any(item[3] for item in args):
            values = evaluate({**equation, "ast": node}, X, variables)
            if not np.isfinite(values).all():
                raise ValueError("Invalid fixed input basis; no rows dropped")
            return exact(values), coefficients, [], False
        op = node["op"]
        if op == "neg":
            c, a, errors, active = args[0]
            return -c, -a, errors, active
        if op in {"add", "sub"}:
            sign = 1 if op == "add" else -1
            c, a = args[0][0]+sign*args[1][0], args[0][1]+sign*args[1][1]
            errors = args[0][2]+args[1][2]
            factor = exact(1+rounding)
        elif op == "mul" and sum(item[3] for item in args) == 1:
            active, fixed = args if args[0][3] else args[::-1]
            c, a = active[0]*fixed[0], active[1]*fixed[0][:, None]
            errors, factor = active[2], abs(fixed[0])*(1+rounding)
        elif op == "div" and args[0][3] and not args[1][3] and all(args[1][0]):
            c, a = args[0][0]/args[1][0], args[0][1]/args[1][0][:, None]
            errors, factor = args[0][2], (1+rounding)/abs(args[1][0])
        elif op in {"pow", "pow_int"} and not args[1][3] and all(v == 1 for v in args[1][0]):
            return args[0]
        else:
            raise ValueError("Not an affine arithmetic family in independent coefficients")
        errors = scaled(errors, factor)
        errors += [(rounding*c, rounding*a), (np.full(count, tiny, dtype=object), zeros())]
        return c, a, errors, True

    if any("derived_from" in value for value in parameters.values()):
        raise ValueError("Compile derived coefficients before affine inference")
    node = equation["ast"] if ast is None else ast
    c, a, errors, _ = visit(node)
    center = evaluate({**equation, "ast": node}, X, variables)
    scale, offset = coordinates
    if (scale, offset) != (1, 0):
        center = apply_quantity_map(center, scale, offset)
        # The round-trip decimal of the source Float and the final rounding
        # each differ from their real values by at most epsilon*abs(value)+tiny.
        magnitude = abs(scale) * (1 + rounding)
        errors = scaled(errors, exact(1) * magnitude * (1 + rounding))
        errors.append((c * (magnitude * rounding), a * (magnitude * rounding)))
        c, a = c * scale + offset, a * scale
        errors.extend([(rounding * c, rounding * a), (exact(1) * (magnitude + 1) * tiny, zeros())])
    matrix = np.asarray(a, dtype=float)
    if not np.isfinite(center).all() or not np.isfinite(matrix).all():
        raise ValueError("Nonfinite affine representation")
    if any(value and not mapped for value, mapped in zip(a.flat, matrix.flat, strict=True)):
        raise ValueError("Exact affine dependence has no representable numerical coefficient")
    # Align the nominal model to the original AST at the named state, while
    # enclosing the difference from the exact coefficient algebra everywhere.
    nominal = np.asarray([[F(float(v)) for v in row] for row in matrix], dtype=object)
    theta = np.asarray([F(float(parameters[n]["value"])) for n in names], dtype=object)
    errors.append((c-exact(center)+nominal@theta, a-nominal))
    return {"center": center, "matrix": matrix, "errors": errors,
            "exact_center": c + a @ theta, "exact_matrix": a}


def _row_basis(matrix):
    from fractions import Fraction as F

    basis, selected = {}, []
    for index, values in enumerate(matrix):
        row = [F(v) for v in values]
        for pivot, old in sorted(basis.items()):
            value = row[pivot]
            row = [a-value*b for a, b in zip(row, old, strict=True)]
        pivot = next((i for i, v in enumerate(row) if v), None)
        if pivot is not None:
            divisor = row[pivot]
            basis[pivot] = [v/divisor for v in row]
            selected.append(index)
            if len(basis) == matrix.shape[1]:
                break
    return selected


def affine_observation_compatibility(model, level, *, weights=None):
    """Check a fixed Gaussian affine mean and its named feasible coefficient point."""
    from fractions import Fraction as F

    from scipy.stats import chi2
    from sympy import Matrix

    matrix, residual = model["exact_matrix"], model["exact_center"]
    rows = len(residual)
    if weights is None:
        weights = np.ones(rows, dtype=object)
    independent = _row_basis(matrix.T)
    rank = len(independent)
    degrees = rows - rank
    if degrees <= 0:
        return {"status": "unavailable", "level": level,
                "reason": "The fixed design has no residual degrees of freedom to check the observation model"}
    fit_norm = residual @ (weights * residual)
    if rank:
        basis = matrix[:, independent]
        normal = Matrix(basis.T @ (weights[:, None] * basis))
        inner = Matrix(basis.T @ (weights * residual))
        reduction = (inner.T * normal.inv() * inner)[0]
        orthogonal = F(fit_norm) - F(int(reduction.p), int(reduction.q))
    else:
        orthogonal = F(fit_norm)
    cutoff, fit_cutoff = (float(chi2.ppf(level, df)) for df in (degrees, rows))
    if not np.isfinite([cutoff, fit_cutoff]).all() or min(cutoff, fit_cutoff) <= 0:
        raise ValueError("The observation compatibility level has no positive finite Gaussian reference cutoff")
    if orthogonal > F(cutoff):
        status, reason = "refuted", "Even the containing affine mean space has residuals incompatible with the declared errors"
    elif F(fit_norm) <= F(fit_cutoff):
        status, reason = "compatible", None
    else:
        status, reason = "unavailable", "The affine residual test does not reject the family, but the named feasible fit fails the absolute residual check"
    return {"status": status, "level": level, "reason": reason, "method": "known_gaussian_affine_residual",
            "statistic": float(orthogonal), "degrees_of_freedom": degrees, "cutoff": cutoff,
            "fit_statistic": float(fit_norm), "fit_degrees_of_freedom": rows, "fit_cutoff": fit_cutoff,
            "scope": ("Fixed design with independent known Gaussian variances. The residual outside the containing affine mean space "
                      "has chi-square(n−rank) reference. A named feasible fit inside the absolute chi-square(n) set supplies a witness "
                      "for constrained families. The check does not establish the noise law or coverage after screening.")}


def absolute_observation_compatibility(squared_norm, dimensions, level, *, scope):
    """A named mean inside a Gaussian acceptance set supplies a feasible witness."""
    from scipy.stats import chi2

    statistic, cutoff = float(squared_norm), float(chi2.ppf(level, dimensions))
    if not np.isfinite([statistic, cutoff]).all() or cutoff <= 0:
        raise ValueError("Absolute observation compatibility has no positive finite reference cutoff")
    accepted = statistic <= cutoff
    return {"status": "compatible" if accepted else "unavailable", "level": level,
            "reason": None if accepted else "The named feasible fit fails the absolute residual check; the full family was not tested",
            "method": "known_gaussian_absolute_residual", "statistic": statistic, "cutoff": cutoff,
            "degrees_of_freedom": dimensions, "scope": scope}


def _rounding_limits(models, design, center, y, sigma, theta, bounds, radius):
    """Bound error forms on a finite box or the observed affine rowspace.

    With unbounded individual coefficients, only observable error forms are
    admitted. Their error <= a+b*T gives T <= (radius+||a||)/(1-||b||).
    No numerical rank tolerance assigns a hidden null direction a bound.
    """
    from fractions import Fraction as F

    def up(value):
        result = float(value)
        if not np.isfinite(result):
            raise ValueError("Original Float rounding is not bounded in finite inference coordinates")
        if result == 0 and value == 0:
            return 0.
        return float(np.nextafter(result, np.inf))

    selected, system, cache = _row_basis(design), None, {}
    state = [F(float(v)) for v in theta]
    limits = [[None if v is None else F(float(v)) for v in pair] for pair in bounds]
    residual = [F(float(center[i]))-F(float(y[i])) for i in selected]

    def form(c, row):
        nonlocal system
        if all(not value or all(v is not None for v in limits[i]) for i, value in enumerate(row)):
            low = high = c
            for value, (left, right) in zip(row, limits, strict=True):
                if value:
                    low += value*(left if value > 0 else right)
                    high += value*(right if value > 0 else left)
            return up(max(abs(low), abs(high))), 0.
        key = tuple(row)
        if key not in cache:
            import sympy as sp

            if system is None:
                system = (sp.Matrix([[sp.Rational(float(v)) for v in design[i]] for i in selected]).T
                          if selected else sp.zeros(design.shape[1], 0))
            try:
                solution, symbols = system.gauss_jordan_solve(sp.Matrix([sp.Rational(v) for v in row]))
            except ValueError as error:
                raise ValueError("Unbounded rounding dependence outside the observed affine rowspace") from error
            cache[key] = [F(v) for v in solution.subs({s: 0 for s in symbols})]
        weights = cache[key]
        constant = c+sum(v*t for v, t in zip(row, state, strict=True))-sum(
            a*r for a, r in zip(weights, residual, strict=True))
        norm = up(_upper_norm([up(abs(v)) for v in weights]))
        return up(abs(constant)), up(F(float(norm))*F(float(sigma)))

    coefficients = []
    for model in models:
        count = len(model["center"])
        a, b = np.zeros(count), np.zeros(count)
        try:
            for constants, matrix in model["errors"]:
                for i, (c, row) in enumerate(zip(constants, matrix, strict=True)):
                    x, z = form(c, row)
                    a[i], b[i] = up(F(float(a[i]))+F(float(x))), up(F(float(b[i]))+F(float(z)))
        except ValueError:
            if not coefficients:
                raise
            coefficients.append(None)
            continue
        coefficients.append((a, b))
    a, b = coefficients[0]
    slope = up(_upper_norm([up(F(float(v))/F(float(sigma))) for v in b]))
    if slope >= 1:
        raise ValueError("Rounding amplification cannot bound the original Float likelihood set")
    constant = up(_upper_norm([up(F(float(v))/F(float(sigma))) for v in a]))
    nominal_radius = up((F(float(radius))+F(float(constant)))/(1-F(float(slope))))
    errors = [None if pair is None else np.asarray([
        up(F(float(x))+F(float(z))*F(float(nominal_radius))) for x, z in zip(*pair, strict=True)
    ]) for pair in coefficients]
    return errors, nominal_radius


def _response_model(equation, names, points, variables, term):
    """Use the same subtraction-before-scaling stencil as the original condition."""
    from copy import deepcopy

    def at(index):
        values = dict(zip((v["id"] for v in variables), points[index], strict=True))
        def replace(node):
            if "var" in node:
                return {"const": float(values[node["var"]])}
            return {**node, **({"args": [replace(a) for a in node["args"]]} if "args" in node else {})}
        return replace(equation["ast"])

    def op(name, *args):
        return {"op": name, "args": list(args)}

    nodes = [at(i) for i in term["indices"]]
    if "order" in term:
        low, middle, high = nodes
        change = op("sub", high, low) if term["order"] == 1 else op("sub", op("sub", high, middle), op("sub", middle, low))
        node = op("mul", op("div", change, {"const": term["denominator"]}), {"const": term.get("multiplier", 1.)})
    elif len(nodes) == 1:
        node = op("mul", {"const": term["coefficients"][0]}, nodes[0])
    else:
        raise ValueError("Full Float enclosure supports explicit probes and declared response stencils")
    model = _affine_model(deepcopy(equation), names, np.empty((1, 0)), [], ast=node)
    return model


def affine_intervals(job, native):
    """Outer coefficient-set bounds, including original Float execution error.

    The native optimum and raw profiles stay unchanged. Optimizers for the
    overapproximation are NOT represented as feasible original endpoints.
    """
    from fractions import Fraction as F

    from scipy.optimize import nnls
    from scipy.stats import chi2

    def outward(value, positive=True):
        result = float(value)
        if not np.isfinite(result):
            raise ValueError("Unrepresentable outer inference coordinate")
        return float(np.nextafter(result, np.inf if positive else -np.inf))

    if native.get("outcome") != "ok" or job["likelihood"]["family"] != "iid_gaussian_known_sigma":
        return
    level = job.get("compatibility_level", .95)
    names = job["free_names"]
    variables = [{"id": n, "column": n} for n in job["variable_ids"]]
    theta = np.asarray(native["optimum"], dtype=float)
    equation = with_parameters(job["equation"], names, theta)
    X, y = np.asarray(job["X"], dtype=float), np.asarray(job["y"], dtype=float)
    sigma, increment = float(job["sigma"]), float(job["threshold_increment"])
    definitions = [(job["parameter_profiles"][p["name"]], p) for p in native.get("profiles", [])]
    definitions += list(zip(job["quantities"], native.get("quantities", []), strict=True))
    if not definitions:
        return
    try:
        observed_id = "likelihood_observation"
        while observed_id in job["variable_ids"]:
            observed_id += "_"
        residual_ast = {"op": "div", "args": [
            {"op": "sub", "args": [equation["ast"], {"var": observed_id}]}, {"const": sigma},
        ]}
        train = _affine_model(equation, names, np.c_[X, y], [*variables, {"id": observed_id}], ast=residual_ast)
        native["observational_compatibility"] = affine_observation_compatibility(train, level)
        design_basis = train["exact_matrix"][_row_basis(train["exact_matrix"])]
        rank = len(design_basis)
        if not rank:
            raise ValueError("The fixed design has no identifiable affine coefficient direction")
        models, conditions = [train], []
        support = job.get("target_support")
        if support is None and job.get("target_domain") is not None:
            support = {"points": job["X"], "bounds": job["target_domain"]}
        if support is not None:
            model = _affine_model(equation, names, np.asarray(support["points"]), variables)
            models.append(model)
            conditions.append((len(models)-1, support["bounds"][0], support["bounds"][1]))
        compiled = job.get("compiled_constraints")
        if compiled is not None:
            for term in compiled["terms"]:
                models.append(_response_model(equation, names, np.asarray(compiled["points"]), variables, term))
                conditions.append((len(models)-1, term["lower"], term["upper"]))
        quantity_models = []
        for definition, profile in definitions:
            points = np.asarray([definition["X"]]) if definition["X"] else np.empty((1, 0))
            try:
                ast_node = coefficient_quantity_equation(equation, definition)["ast"]
                quantity_map = quantity_coordinate_map(definition, require_exact=True)
                if not all(isinstance(value, F) for value in quantity_map):
                    raise ValueError("An exact affine enclosure requires rational quantity coordinates")
                model = _affine_model(equation, names, points, variables if definition["X"] else [],
                                      ast=ast_node, coordinates=quantity_map)
                if len(_row_basis(np.vstack((design_basis, model["exact_matrix"])))) > rank:
                    raise ValueError("The requested affine quantity is not identified by the observed design")
                quantity_models.append(len(models))
                models.append(model)
            except ValueError as error:
                profile["affine_interval_unavailable"] = str(error)
                quantity_models.append(None)
        bounds = list(zip(job["lower"], job["upper"], strict=True))
        numerical_radius = _upper_norm(train["center"], 2*F(increment))
        # For known-variance Gaussian errors at fixed X, projecting the
        # observations onto the affine mean space gives chi-square rank
        # degrees of freedom. The exact residual at the named fit is an
        # upper bound on the unconstrained minimum, even with active bounds.
        cutoff = float(chi2.ppf(job["confidence_level"], rank))
        if not np.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("The requested confidence level has no finite affine Gaussian cutoff")
        squared_radius = sum(value**2 for value in train["exact_center"]) + F(cutoff)
        radius = _upper_norm([], squared_radius)
        errors, nominal_radius = _rounding_limits(models, train["matrix"], train["center"], np.zeros(len(y)), 1., theta, bounds, radius)
        largest = np.max(abs(train["matrix"]), axis=0)
        coordinates = [_power_coordinate(1/F(float(size)) if size else F(float(fallback)))
                       for size, fallback in zip(largest, job["parameter_scales"], strict=True)]
        steps = np.asarray([item[0] for item in coordinates])
        exponents = np.asarray([item[1] for item in coordinates])
        B, residual = _exact_scale(train["matrix"], exponents), train["center"]
        lower = np.asarray([-np.inf if bound is None else outward((F(float(bound))-F(float(value)))/F(float(step)), False)
                            for bound, value, step in zip(job["lower"], theta, steps, strict=True)])
        upper = np.asarray([np.inf if bound is None else outward((F(float(bound))-F(float(value)))/F(float(step)))
                            for bound, value, step in zip(job["upper"], theta, steps, strict=True)])
        rows, limits = [], []
        for index, low, high in conditions:
            model = models[index]
            if errors[index] is None:
                raise ValueError("Original condition rounding is unbounded outside the observed affine rowspace")
            for c, a, error in zip(model["center"], _exact_scale(model["matrix"], exponents), errors[index], strict=True):
                if high is not None:
                    rows.append(a)
                    limits.append(outward(F(float(high))-F(float(c))+F(float(error))))
                if low is not None:
                    rows.append(-a)
                    limits.append(outward(F(float(c))-F(float(low))+F(float(error))))
        G, h = np.asarray(rows).reshape(-1, len(names)), np.asarray(limits)
        if not all(np.isfinite(a).all() for a in (B, residual, G, h)):
            raise ValueError("Nonfinite outer affine set")
        threshold = outward(F(nominal_radius)**2/2)
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("Unrepresentable outer likelihood radius")
        # Box constraints participate in the same exact PSD dual. This avoids
        # separate numerical full-rank/finite-box/singular certificate branches.
        dual_rows, dual_limits = list(G), list(h)
        for i in range(len(names)):
            row = np.eye(len(names))[i]
            if np.isfinite(upper[i]):
                dual_rows.append(row)
                dual_limits.append(upper[i])
            if np.isfinite(lower[i]):
                dual_rows.append(-row)
                dual_limits.append(-lower[i])
        DG, DH = np.asarray(dual_rows).reshape(-1, len(names)), np.asarray(dual_limits)

        def dual_bound(u, direction):
            import sympy as sp

            slack = DH-DG@u
            selected = np.flatnonzero(slack <= 1e-7*np.maximum(1., abs(DH)))
            gradient = B.T@(B@u+residual)/threshold
            active = 1-_norm(B@u+residual)**2/(2*threshold) <= 1e-7
            columns = np.column_stack([gradient, DG[selected].T]) if active else DG[selected].T
            multipliers = nnls(columns, -direction, maxiter=2000)[0] if columns.shape[1] else np.empty(0)
            lam, mu = (multipliers[0], multipliers[1:]) if active else (0., multipliers)
            def rational(v):
                return sp.Rational(float(v))
            matrix = sp.Matrix([[rational(v) for v in row] for row in B])
            r = sp.Matrix([rational(v) for v in residual])
            weight = rational(lam)/rational(threshold)
            hessian = weight*matrix.T*matrix
            linear = sp.Matrix([rational(v) for v in direction])+weight*matrix.T*r
            constant = weight*r.dot(r)/2-rational(lam)
            for i, multiplier in zip(selected, mu, strict=True):
                linear += rational(multiplier)*sp.Matrix([rational(v) for v in DG[i]])
                constant -= rational(multiplier)*rational(DH[i])
            if np.isfinite(lower).all() and np.isfinite(upper).all():
                point = sp.Matrix([rational(v) for v in u])
                gradient = hessian*point+linear
                bound = point.dot(hessian*point)/2+linear.dot(point)+constant
                bound += sum(min(g*(rational(lo)-v), g*(rational(hi)-v))
                             for g, v, lo, hi in zip(gradient, point, lower, upper, strict=True))
            else:
                try:
                    optimum, symbols = hessian.gauss_jordan_solve(-linear)
                except ValueError:
                    return None
                optimum = optimum.subs({s: 0 for s in symbols})
                bound = constant+linear.dot(optimum)/2
            bound = float(np.nextafter(float(bound), -np.inf))
            primal = float(direction@u)
            padding = 128*np.finfo(float).eps*(1+abs(primal)+abs(bound))
            if not np.isfinite([bound, primal, padding]).all():
                return None
            return {"dual_lower_bound": bound-padding, "gap_upper_bound": max(0., primal-bound)+padding,
                    "bound": "PSD Lagrangian minimum in exact binary-rational nominal coordinates"}

        def original_feasible(values):
            try:
                current = with_parameters(equation, names, values)
            except ValueError:
                return False
            predictions = evaluate(current, X, variables)
            if not np.isfinite(predictions).all() or _norm((predictions-y)/sigma) > numerical_radius:
                return False
            if not within_bounds(predictions, job.get("target_domain")).all():
                return False
            if support is not None and not within_bounds(evaluate(current, np.asarray(support["points"]), variables), support["bounds"]).all():
                return False
            return compiled is None or response_feasible(evaluate(current, np.asarray(compiled["points"]), variables), compiled,
                                                         equation=current, variables=variables)

        for (definition, profile), index in zip(definitions, quantity_models, strict=True):
            if index is None:
                continue
            try:
                model, coordinates = models[index], quantity_coordinate_map(definition)
                quantity_value = quantity_function(definition)
                if errors[index] is None:
                    raise ValueError("Quantity rounding is unbounded outside the observed affine rowspace")
                q0 = float(model["center"][0])
                d = _exact_scale(model["matrix"][0], exponents)
                size, direction_exponent = _power_coordinate(F(float(np.max(abs(d))))) if np.any(d) else (0., 0)
                qerror = float(errors[index][0])
                candidate = {"name": profile["name"], "method": "Outer affine Gaussian enclosure of the original Float AST",
                    "x": [q0], "parameters": [theta.tolist()], "objective": [native["objective_min"]],
                    "native_endpoints": {}, "certified_endpoints": {}, "outer_parameters": {}, "outer_optimizer_coordinates": {}, "retcodes": {},
                    "endpoint_kinds": {}, "certificates": {}, "rounding_enclosure": {
                        "status": "bounded_original_float", "train_error": [outward(F(float(v))*F(sigma)) for v in errors[0]],
                        "train_residual_error": errors[0].tolist(), "quantity_error": qerror,
                        "likelihood_residual_radius": radius, "nominal_residual_radius": nominal_radius,
                        "numerical_residual_radius": numerical_radius, "confidence_cutoff": cutoff,
                        "confidence_degrees_of_freedom": rank,
                        "parameter_steps": steps.tolist(), "nominal_likelihood_threshold": threshold,
                        "condition_error": [errors[i].tolist() for i, _, _ in conditions],
                        "basis": "Exact coefficient dependence and forward Float error forms on the declared box or observed affine rowspace",
                        "meaning": "Inference overapproximation only; user conditions and original feasible witnesses unchanged; native optimum not replaced"}}
                for side, sign in (("left", 1.), ("right", -1.)):
                    direction = sign*_exact_scale(d, -direction_exponent) if size else d
                    if size:
                        inverse = np.linalg.pinv(B)
                        center = inverse@(-residual)
                        projection = inverse.T@direction
                        length = _norm(projection)
                        radius2 = 2*threshold-_norm(B@center+residual)**2
                        proposed = center-inverse@projection*np.sqrt(max(0., radius2))*(1-1e-12)/length if length else None
                        if (proposed is not None and np.all(proposed >= lower) and np.all(proposed <= upper)
                                and np.all(G@proposed <= h) and _norm(B@proposed+residual)**2 <= 2*threshold):
                            u = proposed  # Analytic proposal; only the independent dual certifies its extent.
                        else:
                            u = constrained_minimum(lambda z, direction=direction: float(direction@z), np.zeros(len(names)), (lower, upper),
                                lambda z: np.r_[G@z, _norm(B@z+residual)**2/(2*threshold)],
                                np.full(len(h)+1, -np.inf), np.r_[h, 1.], max_evaluations=job["maxiters"],
                                require_convergence=True, derivative_step=float(np.cbrt(np.finfo(float).eps)), ftol=1e-10)
                        proof = dual_bound(u, direction)
                        if proof is None or proof["gap_upper_bound"] > 1e-6:
                            raise ValueError("No sufficiently tight independent outer dual bound")
                        outer = outward(F(q0)+F(sign)*F(size)*F(proof["dual_lower_bound"])-F(sign)*F(qerror), sign < 0)
                    else:
                        u, outer = np.zeros(len(names)), outward(F(q0)-F(sign)*F(qerror), sign < 0)
                        proof = {"gap_upper_bound": 0., "bound": "Constant nominal quantity plus bounded original Float error"}
                    outer = float(np.nextafter(outer, -np.inf if side == "left" else np.inf))
                    if not definition.get("output_calibration") and set(definition["ast"]) == {"param"}:
                        targets = free_parameter_names({**equation, "ast": definition["ast"]})
                        if targets:
                            parameter_index = names.index(targets[0])
                            upper_side = (side == "right") == (coordinates[0] > 0)
                            bound = (job["upper"] if upper_side else job["lower"])[parameter_index]
                            if bound is not None:
                                limit = apply_quantity_map(bound, *coordinates)
                                outer = max(outer, limit) if side == "left" else min(outer, limit)
                                proof["declared_quantity_bound"] = {"parameter": targets[0], "value": limit}
                    outer_theta = theta+steps*u
                    witness = theta
                    for fraction in (1., .5, .25, .125, 0.):
                        trial = theta+fraction*(outer_theta-theta)
                        if original_feasible(trial):
                            witness = trial
                            break
                    current = with_parameters(equation, names, witness)
                    prediction = job["prediction"]
                    trial = bind_view({**prediction, "equation": current}, prediction.get("execution_view"))
                    q = quantity_value(trial)
                    if not np.isfinite(outer) or not definition["range"][0] <= outer <= definition["range"][1]:
                        raise ValueError("Certified enclosure exceeds the declared scan range")
                    objective = float(np.sum(((evaluate(current, X, variables)-y)/sigma)**2/2+np.log(sigma)+np.log(2*np.pi)/2))
                    candidate["x"].append(q)
                    candidate["parameters"].append(witness.tolist())
                    candidate["objective"].append(objective)
                    candidate["native_endpoints"][side] = q
                    candidate["certified_endpoints"][side] = min(outer, q) if side == "left" else max(outer, q)
                    candidate["outer_parameters"][side] = outer_theta.tolist()
                    candidate["outer_optimizer_coordinates"][side] = u.tolist()
                    candidate["retcodes"][side] = "Identifiable"
                    candidate["endpoint_kinds"][side] = "enclosure_witness"
                    proof["quantity_error_bound"] = abs(candidate["certified_endpoints"][side]-q)
                    candidate["certificates"][side] = proof
                profile["affine_interval"] = candidate
            except (ValueError, np.linalg.LinAlgError) as error:
                profile["affine_interval_unavailable"] = str(error)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError, OverflowError) as error:
        native["affine_interval_unavailable"] = str(error)
        native.setdefault("observational_compatibility", {"status": "unavailable", "level": level, "reason": str(error)})


def profile_likelihood(job):
    """One fixed route for hard finite-point conditions or the named latent affine likelihood."""
    from ...parameters import normalization_residuals, validate_coefficient_values
    from .evidence import _nll

    equation, names = job["equation"], job["free_names"]
    variables = [{"id": name, "column": name} for name in job["variable_ids"]]
    arrays = {"train_X": np.asarray(job["X"], dtype=float), "train_y": np.asarray(job["y"], dtype=float)}
    context = {"variables": variables}
    scales = np.asarray(job["parameter_scales"], dtype=float)
    lower = np.asarray([-np.inf if bound is None else bound for bound in job["lower"]]) / scales
    upper = np.asarray([np.inf if bound is None else bound for bound in job["upper"]]) / scales
    initial = np.asarray([equation["parameters"][name]["value"] for name in names]) / scales
    compiled = job.get("compiled_constraints")
    pinned = compiled.get("pinned_parameters", {}) if compiled else {}
    optimizable = np.asarray([name not in pinned for name in names])
    points = np.asarray(compiled["points"], dtype=float).reshape(-1, len(variables)) if compiled else None
    target_domain = job.get("target_domain")
    support = job.get("target_support")
    if support is None and target_domain is not None:
        support = {"points": job["X"], "bounds": target_domain}
    support_points = np.asarray(support["points"], dtype=float).reshape(-1, len(variables)) if support else None
    data_scale = float(job["data_scale"])

    def coefficients(z):
        return np.asarray([pinned.get(name, value) for name, value in zip(names, z * scales, strict=True)])

    def current(z):
        return with_parameters(equation, names, coefficients(z))

    def nll(z):
        return _nll(current(z), context, arrays, job["likelihood"])

    def prediction(z):
        values = evaluate(current(z), arrays["train_X"], variables)
        if not np.isfinite(values).all():
            raise ValueError("Likelihood prediction is invalid; no observations removed")
        return values

    base_lower, base_upper = response_bounds(compiled) if compiled else (np.empty(0), np.empty(0))
    response_rows = np.delete(np.arange(len(base_lower)), compiled.get("pinned_terms", [])) if compiled else []
    base_lower, base_upper = base_lower[response_rows], base_upper[response_rows]
    if support is not None:
        lo, hi = support["bounds"]
        count = len(support_points)
        base_lower = np.r_[base_lower, np.full(count, -np.inf if lo is None else lo / data_scale)]
        base_upper = np.r_[base_upper, np.full(count, np.inf if hi is None else hi / data_scale)]
    normalization = job.get("normalization_groups", {})
    norm_start = len(base_lower)
    if normalization:
        base_lower = np.r_[base_lower, np.zeros(len(normalization))]
        base_upper = np.r_[base_upper, np.zeros(len(normalization))]

    def condition_values(z):
        candidate = current(z)
        values = (response_values(evaluate(candidate, points, variables), compiled, equation=candidate,
                                  variables=variables)[response_rows] if len(response_rows) else np.empty(0))
        if support is not None:
            values = np.r_[values, evaluate(candidate, support_points, variables) / data_scale]
        if normalization:
            values = np.r_[values, normalization_residuals(candidate, groups=normalization) * 1e6]
        return values

    def feasible(z):
        try:
            validate_coefficient_values(current(z))
        except ValueError:
            return False
        values = prediction(z)
        if not within_bounds(values, target_domain).all():
            return False
        if support is not None and not within_bounds(evaluate(current(z), support_points, variables), support["bounds"]).all():
            return False
        if compiled is None:
            return True
        candidate = current(z)
        return response_feasible(evaluate(candidate, points, variables), compiled, equation=candidate, variables=variables)

    def solve(objective, start, callback=condition_values, lo=base_lower, hi=base_upper, *, coordinate_scale=None):
        diagnostic = {}
        coordinate_scale = np.ones_like(start) if coordinate_scale is None else coordinate_scale

        def restore(u):
            state = start.copy()
            state[optimizable] += u * coordinate_scale[optimizable]
            return state

        try:
            if not np.any(optimizable):
                values = callback(start)
                if not np.isfinite(values).all() or not ((values >= lo) & (values <= hi)).all() or not feasible(start):
                    raise ValueError("Fixed response coefficients violate the profile request")
                return start, {"status": 0, "success": True, "objective_tolerance": 1e-8,
                               "termination": "all coefficients fixed by response equalities"}, None
            equality_tolerance = np.zeros(len(lo))
            equality_tolerance[norm_start:norm_start + len(normalization)] = 1e-4
            u = constrained_minimum(
                lambda u: objective(restore(u)), np.zeros_like(start[optimizable]),
                (((lower-start)/coordinate_scale)[optimizable], ((upper-start)/coordinate_scale)[optimizable]),
                lambda u: callback(restore(u)), lo, hi,
                max_evaluations=job["maxiters"], diagnostics=diagnostic, require_convergence=True,
                derivative_step=float(np.cbrt(np.finfo(float).eps)),
                ftol=1e-8,
                equality_tolerance=equality_tolerance,
            )
            z = restore(u)
            if not feasible(z):
                raise ValueError("Returned profile state failed original finite-point feasibility")
            return z, diagnostic, None
        except ValueError as error:
            return None, diagnostic, str(error)

    result = {
        "version": "foundation-profile/v1", "solver": "scipy/SLSQP", "solver_version": version("scipy"),
        "method": "foundation constrained profile extension; common SciPy SLSQP, not official CICO",
        "inference_binding": job["inference_binding"], "source_predictions": evaluate(equation, arrays["train_X"], variables).tolist(),
        "threshold_increment": job["threshold_increment"], "profiles": [], "quantities": [],
        "optimizer_coordinates": {"scales": scales.tolist(), "meaning": "internal coefficient scaling; original NLL and exported coordinates"},
    }
    def probes(index, state):
        delta = np.cbrt(np.finfo(float).eps) * max(1.0, abs(state[index]))
        plus, minus = state.copy(), state.copy()
        plus[index] = min(state[index]+delta, upper[index])
        minus[index] = max(state[index]-delta, lower[index])
        if plus[index] == minus[index]:
            raise ValueError("No representable coefficient probe for profile conditioning")
        return plus, minus, plus[index]-minus[index]

    def sensitivity_scales(state):
        likelihood = job["likelihood"]
        if likelihood["family"] == "linear_deming_known_sigma":
            slope = current(state)["parameters"][likelihood["slope"]]["value"]
            width = np.hypot(likelihood["sigma_y"], slope * likelihood["sigma_x"])
        else:
            width = likelihood["sigma"]
        values = []
        for index in range(len(state)):
            if not optimizable[index]:
                values.append(1.)
                continue
            plus, minus, delta = probes(index, state)
            derivative = (prediction(plus)-prediction(minus)) / delta / width
            magnitude = float(np.max(abs(derivative)))
            candidate = 1/magnitude if magnitude > 0 else 1.0
            values.append(candidate if np.isfinite(candidate) and candidate > 0 else 1.0)
        return np.asarray(values)

    initial_scales = sensitivity_scales(initial)
    theta, diagnostic, failure = solve(nll, initial, coordinate_scale=initial_scales)
    result["optimizer"] = diagnostic
    result["optimum_retcode"] = str(diagnostic.get("status"))
    result["optimizer_coordinates"]["initial_step_scales"] = initial_scales.tolist()
    if theta is None:
        result.update(outcome="failed", reason=failure, optimum=None, objective_min=None)
        return result
    baseline = nll(theta)
    result.update(optimum=coefficients(theta).tolist(), objective_min=baseline)
    increment = float(job["threshold_increment"])
    coefficient_scales = sensitivity_scales(theta)
    result["optimizer_coordinates"]["profile_step_scales"] = coefficient_scales.tolist()
    result["optimizer_coordinates"]["profile_step_scale_rule"] = "inverse maximum coefficient sensitivity of prediction in known observation-error units; internal conditioning only"

    def endpoints(name, quantity, limits, *, parameter_index=None):
        low, high = map(float, limits)
        span = high - low
        if not np.isfinite(span) or span <= 0:
            raise ValueError("Profile scan width must be finite and positive")
        center = quantity(theta)
        if not low <= center <= high:
            raise ValueError("Profile scan interval excludes its fitted quantity")
        curve = {"name": name, "kind": "constrained likelihood endpoints; common SLSQP extension",
                 "optimum_value": center,
                 "x": [center], "objective": [baseline], "parameters": [coefficients(theta).tolist()],
                 "native_endpoints": {}, "retcodes": {}, "endpoint_kinds": {}, "endpoint_solvers": {},
                 "endpoint_scan_tolerance": span * 1e-10}
        derivative = []
        for index in range(len(theta)):
            if not optimizable[index]:
                derivative.append(0.)
                continue
            plus, minus, delta = probes(index, theta)
            derivative.append((quantity(plus)-quantity(minus))/delta)
        derivative = np.asarray(derivative)
        coordinate_scale = coefficient_scales.copy()
        active = derivative != 0
        coordinate_scale[active] = np.minimum(coordinate_scale[active], span / abs(derivative[active]))
        quantity_scale = float(np.hypot.reduce(derivative * coordinate_scale)) or span

        def values(z):
            return np.r_[condition_values(z), (nll(z) - baseline) / increment, (quantity(z) - center) / span]

        lo = np.r_[base_lower, -np.inf, (low - center) / span]
        hi = np.r_[base_upper, 1.0, (high - center) / span]
        for side, sign in (("left", 1.0), ("right", -1.0)):
            z, solver, failure = solve(lambda z, sign=sign: sign * (quantity(z) - center) / quantity_scale,
                                       theta, values, lo, hi, coordinate_scale=coordinate_scale)
            curve["endpoint_solvers"][side] = {**solver, "reason": failure}
            if z is None:
                curve["native_endpoints"][side] = None
                curve["retcodes"][side] = "MaxIters" if solver.get("status") == 9 else "Failure"
                curve["endpoint_kinds"][side] = "unavailable"
                continue
            q, objective = quantity(z), nll(z)
            scan_resolution = span * max(1e-8, 20 * solver["objective_tolerance"])
            scan = abs(q - (low if side == "left" else high)) <= scan_resolution
            curve["solver_scan_resolution"] = scan_resolution
            parameter_bound = parameter_index is not None and (
                z[parameter_index] == lower[parameter_index] or z[parameter_index] == upper[parameter_index]
            )
            threshold = abs(objective - baseline - increment) <= max(1e-4, increment * 1e-3)
            base_values = condition_values(z)
            boundary = np.any(np.isfinite(base_lower) & (abs(base_values - base_lower) <= 1e-7)) or np.any(
                np.isfinite(base_upper) & (abs(base_values - base_upper) <= 1e-7)
            )
            kind = "likelihood_threshold" if threshold else "parameter_bound" if parameter_bound else (
                "scan_limit" if scan else "feasible_boundary" if boundary else "stationary_unverified"
            )
            curve["x"].append(q)
            curve["objective"].append(objective)
            curve["parameters"].append(coefficients(z).tolist())
            curve["native_endpoints"][side] = q if kind not in {"scan_limit", "stationary_unverified"} else None
            curve["retcodes"][side] = "NonIdentifiable" if kind == "scan_limit" else (
                "UnverifiedStationary" if kind == "stationary_unverified" else "Identifiable"
            )
            curve["endpoint_kinds"][side] = kind
        return curve

    for name, limits in job["parameter_ranges"].items():
        index = names.index(name)

        def quantity(z, index=index):
            return float(coefficients(z)[index])

        curve = endpoints(name, quantity, limits, parameter_index=index)
        curve["kind"] = "parameter profile; common constrained SLSQP extension"
        curve["scan_failures"] = []
        lo, hi = limits
        span, step = hi - lo, job["parameter_steps"][name]
        if not np.isfinite(step) or step <= 0 or lo + step == lo:
            raise ValueError("Profile scan step is not positive and representable")
        q = lo
        while q <= hi:
            def fixed_value(z, q=q, quantity=quantity, span=span):
                return np.r_[condition_values(z), (quantity(z) - q) / span]

            z, solver, failure = solve(nll, theta, fixed_value, np.r_[base_lower, 0.0], np.r_[base_upper, 0.0],
                                       coordinate_scale=coefficient_scales)
            if z is not None:
                curve["x"].append(q)
                curve["objective"].append(nll(z))
                curve["parameters"].append(coefficients(z).tolist())
            else:
                curve["scan_failures"].append({"x": q, "reason": failure, "solver": solver})
            next_q = q + step
            if next_q == q:
                raise ValueError("Profile scan step no longer advances in its declared coordinate")
            q = next_q
        result["profiles"].append(curve)

    for definition in job["quantities"]:
        function = quantity_function(definition)

        def functional(z, function=function):
            record = job["prediction"]
            trial = bind_view({**record, "equation": current(z)}, record.get("execution_view"))
            return function(trial)

        parameter_index = names.index(definition["parameter_name"]) if definition["parameter_name"] in names else None
        result["quantities"].append(endpoints(definition["id"], functional, definition["range"], parameter_index=parameter_index))
    result["outcome"] = "ok"
    return result
