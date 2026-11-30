from collections import Counter
from copy import deepcopy

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, NonlinearConstraint, least_squares, minimize

from .expression_graph import expanded_equation
from .expressions import evaluate, inspect_equation
from .numerical_fidelity import local_coefficient_scale, local_difference, signal_scale
from .parameters import (
    free_parameter_bounds,
    free_parameter_names,
    normalization_groups,
    normalization_residuals,
    parameter_references,
    validate_coefficient_values,
    with_parameters,
)
from .response_search import inward_response_bounds, response_bounds, response_values


class AffineCombinations:
    """An affine mean in independent, surjective coefficient combinations."""

    def __init__(self, equation, basis, terms):
        self.equation = equation
        self.basis = basis
        self.terms = terms
        self.hidden = {name for _, names in terms if len(names) > 1 for name in names}

    def quantity_reference(self, quantity):
        """Prove an invariant quantity and return its real evaluation at the fitted point."""
        import sympy as sp

        from .formula import _sympy_context, formula_guards
        from .symbolic_analysis import exact_zero, rational

        expression, symbols, convert = _sympy_context(quantity, [])
        fixed = {symbols[name]: rational(parameter["value"]) for name, parameter in quantity["parameters"].items()
                 if not parameter["trainable"]}
        combinations = [convert(node) for node, _ in self.terms]
        representatives = {symbols[name]: sp.sympify(value) for name, value in self.lift(combinations).items()}

        def same(left, right):
            if left == right:
                return True
            if left.args and left.func == right.func and len(left.args) == len(right.args):
                if all(same(a, b) for a, b in zip(left.args, right.args, strict=True)):
                    return True
            if not isinstance(left, sp.Expr) or not isinstance(right, sp.Expr):
                return False
            difference = left - right
            return (sp.count_ops(difference) <= 128 and difference.is_polynomial(*difference.free_symbols)
                    and exact_zero(difference)[0] is True)

        def invariant(value):
            value = value.xreplace(fixed)
            return same(value, value.xreplace(representatives))

        if not invariant(expression):
            return None
        for guard in formula_guards(quantity):
            if guard["relation"] == "quantity":
                continue
            operand = guard["expression"]
            # For the original ordinary power, a symbolic power equality
            # alone can conceal variations of its real base/exponent domain.
            operands = operand["args"] if guard["relation"] == "finite" and operand.get("op") == "pow" else [operand]
            if not all(invariant(convert(node)) for node in operands):
                return None

        # Replay in exact fitted coordinates. The original evaluator still
        # owns Float validity and the value used in the analysis.
        projected = expression.xreplace(fixed).xreplace(representatives)
        names = {name: symbol for name, symbol in symbols.items() if symbol in projected.free_symbols}

        def reference(equation):
            bound = projected.xreplace({symbol: rational(equation["parameters"][name]["value"])
                                        for name, symbol in names.items()})
            return float(bound.evalf(34))

        return reference

    def design(self, X, variables):
        equation = {**self.equation, "guards": []}

        def column(node):
            if "coordinate" in node:
                return np.zeros(len(X)), {node["coordinate"]: np.ones(len(X))}
            if "fixed" in node:
                return evaluate({**equation, "ast": node["fixed"]}, X, variables), {}
            args = [column(child) for child in node["args"]]
            op = node["op"]
            a, left = args[0]
            if op == "neg":
                return -a, {key: -values for key, values in left.items()}
            b, right = args[1]
            if op in {"add", "sub"}:
                sign = 1 if op == "add" else -1
                columns = {**left}
                for key, values in right.items():
                    columns[key] = columns.get(key, 0) + sign * values
                return a + sign * b, columns
            if op == "mul":
                return a * b, ({key: b * values for key, values in left.items()}
                               if left else {key: a * values for key, values in right.items()})
            return a / b, {key: values / b for key, values in left.items()}

        with np.errstate(all="ignore"):
            offset, columns = column(self.basis)
        design = np.column_stack([columns[index] for index in range(len(self.terms))])
        if not np.isfinite(offset).all() or not np.isfinite(design).all():
            raise ValueError("A Train row is outside the finite affine basis")
        return offset, design

    def lift(self, values, *, group_parameters=()):
        """Choose one legal original point without identifying the hidden factors."""
        def assign(node, carrier, value):
            if "param" in node:
                return {node["param"]: value}
            if node["op"] == "neg":
                return assign(node["args"][0], carrier, -value)
            left, right = node["args"]
            left_names, right_names = names_in(left), names_in(right)
            op = node["op"]
            neutral = 1 if op == "mul" else 0
            if carrier in left_names:
                return assign(left, carrier, value) | assign(right, right_names[0], neutral)
            return assign(left, left_names[0], neutral) | assign(right, carrier, -value if op == "sub" else value)

        def names_in(node):
            if "param" in node:
                return (node["param"],)
            return tuple(name for child in node["args"] for name in names_in(child))

        result = {}
        for (node, names), value in zip(self.terms, values, strict=True):
            carrier = next((name for name in names if name in group_parameters), names[-1])
            result.update(assign(node, carrier, value))
        return result


def _combination_signature(op, left, right):
    """Identify read-once coefficient expressions under associative and signed arithmetic."""
    def factors(key, tag):
        return key[1] if key[0] == tag else (key,)

    left_key, left_sign = left
    right_key, right_sign = right
    if op == "mul":
        product = sorted((*factors(left_key, "mul"), *factors(right_key, "mul")))
        return ("mul", tuple(product)), left_sign * right_sign

    def summands(key, sign):
        if key[0] == "add":
            return [(term, sign * orientation) for term, orientation in key[1]]
        return [(key, sign)]

    if op == "sub":
        right_sign = -right_sign
    terms = sorted(summands(left_key, left_sign) + summands(right_key, right_sign))
    orientation = terms[0][1]
    return ("add", tuple((term, sign * orientation) for term, sign in terms)), orientation


def affine_combinations(equation, *, response=(None, "none")):
    """Reduce disjoint surjective combinations of unbounded coefficients."""
    compiled, enforcement = response
    if enforcement in {"hard", "soft"} or "target_support" in (compiled or {}):
        return None
    equation = expanded_equation(equation)
    names = free_parameter_names(equation)
    if (len(names) < 2 or equation.get("template") or normalization_groups(equation, free_only=True)
            or any(p.get("tied_to") or p.get("derived_from") for p in equation["parameters"].values())
            or any(lo is not None or hi is not None for lo, hi in free_parameter_bounds(equation, names))):
        return None
    free = set(names)
    references = parameter_references(equation)
    if free & (references["domain"] | references["quantity"]):
        return None
    candidates, occurrences = {}, Counter()

    def collect(node):
        children = [collect(child) for child in node.get("args", [])]
        op = node.get("op")
        if node.get("param") in free:
            result = ("param", node["param"]), 1, (node["param"],)
        elif op == "neg" and children[0] is not None:
            key, sign, members = children[0]
            # Negation wraps the same parameter occurrences as its operand.
            result = key, -sign, members
        elif op in {"add", "sub", "mul"} and all(children):
            left, right = children
            if not set(left[2]).isdisjoint(right[2]):
                return None
            key, sign = _combination_signature(op, left[:2], right[:2])
            result = key, sign, left[2] + right[2]
        else:
            return None
        candidates[id(node)] = result
        if op != "neg":
            occurrences[result[0]] += 1
        return result

    collect(equation["ast"])
    # Each member occurs once in a candidate. Equal counts therefore show that
    # every use of every member belongs to the same combination, up to sign.
    eligible = {key for key, _, members in candidates.values()
                if all(occurrences[key] == occurrences[("param", name)] for name in members)}
    coordinates, terms = {}, []

    def replace(node):
        item = candidates.get(id(node))
        if item is not None and item[0] in eligible:
            key, sign, members = item
            if key not in coordinates:
                coordinates[key] = len(terms), sign
                terms.append((node, members))
            index, orientation = coordinates[key]
            coordinate = {"coordinate": index}
            return (coordinate if sign == orientation else {"op": "neg", "args": [coordinate]}), True
        children = [replace(child) for child in node.get("args", [])]
        active = [depends for _, depends in children]
        if not any(active):
            return {"fixed": node}, False
        op = node["op"]
        if (op in {"add", "sub", "neg"} or (op == "mul" and sum(active) == 1)
                or (op == "div" and active == [True, False])):
            return {"op": op, "args": [tree for tree, _ in children]}, True
        raise ValueError("Nonlinear dependence on affine coefficient combinations")

    try:
        basis, _ = replace(equation["ast"])
    except ValueError:
        return None
    used = [name for _, members in terms for name in members]
    if set(used) == free and len(set(used)) == len(used) and len(terms) < len(used):
        return AffineCombinations(equation, basis, terms)
    return None


def solve_affine_combinations(design, target, weights=None, *, require_full_rank=True):
    """Fit in scaled physical directions, retaining the rank of the used rows."""
    if weights is not None:
        scale = np.sqrt(weights / np.max(weights))
        design, target = design * scale[:, None], target * scale
    columns = np.max(abs(design), axis=0)
    if not np.isfinite(target).all() or not np.isfinite(columns).all():
        raise ValueError("Train affine combinations or residuals are not representable")
    columns[columns == 0] = 1.
    basis = design / columns
    values, _, rank, singular = np.linalg.lstsq(basis, target, rcond=None)
    values = values / columns
    if not np.isfinite(values).all():
        raise ValueError("Train affine coefficient combinations are outside representable coordinates")
    if require_full_rank and rank < len(columns):
        raise ValueError("Train rows do not distinguish every affine coefficient combination")
    return values, int(rank), singular, float(singular[0] * max(basis.shape) * np.finfo(float).eps)


def verify_affine_replay(actual, offset, design, coordinates):
    """Confirm the lifted Float predictions on the same complete observations."""
    with np.errstate(all="ignore"):
        expected = offset + design @ coordinates
        magnitude = abs(offset) + abs(design) @ abs(coordinates)
        tolerance = 64 * np.finfo(float).eps * magnitude + 8 * abs(np.spacing(expected))
    if (not np.isfinite([actual, expected, tolerance]).all()
            or not np.all(abs(actual - expected) <= tolerance)):
        raise ValueError("Original equation and affine coefficient combinations differ on the fitted observations")


def fit_affine_equation(equation, reduction, X, y, variables, *, design=None, weights=None, diagnostics=None,
                        require_full_rank=True):
    """Fit the identifiable mean and keep a representative point in the original family."""
    offset, basis = reduction.design(X, variables) if design is None else design
    values, rank, singular, threshold = solve_affine_combinations(
        basis, y - offset, weights, require_full_rank=require_full_rank,
    )
    point = reduction.lift(values)
    fitted = with_parameters(equation, point, point.values())
    verify_affine_replay(evaluate(fitted, X, variables), offset, basis, values)
    if diagnostics is not None:
        diagnostics.update(
            method="weighted affine least squares in coefficient combinations",
            terms=[{"expression": expression, "value": float(value)}
                   for (expression, _), value in zip(reduction.terms, values, strict=True)],
            representative_factors=sorted(reduction.hidden if rank == len(values) else point),
            singular_values=singular.tolist(), rank_threshold=threshold, affine_design_rank=rank,
        )
    return fitted


def sparse_minimum(loss, initial, bounds, callback, lower, upper, *, max_evaluations=20000,
                   max_wall_seconds=120, tolerance=1e-7, linear=None, linear_keep_feasible=True,
                   objective_change=None, constraint_columns=None, initial_is_minimum=False):
    """Explicit trust-constr with sparse finite-difference constraints.

    This is the EIV route, never a replacement/fallback for LS or SLSQP.
    Objective and constraint Hessians are matrix-free numerical operators.
    """
    import time
    from importlib.metadata import version

    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import LinearOperator

    if version("scipy") != "1.14.1":
        raise ValueError("Sparse EIV fitting requires SciPy 1.14.1")
    if (type(max_evaluations) is not int or max_evaluations < 1
            or not isinstance(max_wall_seconds, (int, float)) or max_wall_seconds <= 0
            or not np.isfinite(max_wall_seconds) or not 0 < tolerance < 1):
        raise ValueError("Explicit finite EIV solve budgets and tolerance are required")
    started, calls, rejected_support = time.monotonic(), 0, 0
    initial, lower, upper = np.asarray(initial, float), np.asarray(lower, float), np.asarray(upper, float)
    if linear is not None:
        linear_matrix = csr_matrix(linear[0])
        linear_columns = linear_matrix.tocsc()
        linear_lower, linear_upper = np.asarray(linear[1]), np.asarray(linear[2])

    def probe_distances(state, direction, step):
        plus, minus = step, step
        for current, slope, lo, hi in zip(state, direction, *bounds, strict=True):
            if slope:
                plus = min(plus, max(0., ((hi if slope > 0 else lo) - current) / slope) * .5)
                minus = min(minus, max(0., (current - (lo if slope > 0 else hi)) / slope) * .5)
        if linear is not None and linear_keep_feasible:
            value, slope = linear_matrix @ state, linear_matrix @ direction
            for current, delta, lo, hi in zip(value, slope, linear_lower, linear_upper, strict=True):
                if delta:
                    plus = min(plus, max(0., ((hi if delta > 0 else lo) - current) / delta) * .5)
                    minus = min(minus, max(0., (current - (lo if delta > 0 else hi)) / delta) * .5)
        return plus, minus

    def budget(needed=1):
        if calls + needed > max_evaluations or time.monotonic() - started > max_wall_seconds:
            raise ValueError("EIV trust-constr solve budget exhausted; no converged fit published")

    def in_support(state):
        if np.any(state < bounds[0]) or np.any(state > bounds[1]) or not np.isfinite(state).all():
            return False
        if linear is not None and linear_keep_feasible:
            value = linear_matrix @ state
            return bool(np.all(value >= linear_lower) and np.all(value <= linear_upper))
        return True

    def satisfies_constraints(state, equality_tolerance):
        actual = np.asarray(callback(state))
        equality = lower == upper
        return (actual.shape == lower.shape and np.isfinite(actual).all()
                and np.all(abs(actual[equality] - lower[equality]) <= equality_tolerance)
                and np.all(actual[~equality] >= lower[~equality]) and np.all(actual[~equality] <= upper[~equality]))

    def objective(state):
        nonlocal calls, rejected_support
        budget()
        calls += 1
        if not in_support(state):
            # Trust-constr can inspect infeasible proposals before rejecting
            # them, even with keep_feasible. This extended-value barrier never
            # clips coefficients, changes bounds or fabricates finite losses.
            rejected_support += 1
            return np.inf
        value = float(loss(state))
        if not np.isfinite(value):
            raise ValueError("Invalid EIV objective; no observations dropped or finite penalty substituted")
        return value

    def jacobian(function, state, columns=None, incremental=None):
        nonlocal calls
        size = 1 if incremental is not None else len(np.atleast_1d(function(state)))
        changes = incremental(state) if incremental is not None else None
        result = np.zeros((size, len(state)))
        step = np.cbrt(np.finfo(float).eps)
        position = linear_matrix @ state if linear is not None and linear_keep_feasible else None
        for i in range(len(state)) if columns is None else columns:
            value = state[i]
            distance = step * max(1.0, abs(value))
            forward = min(distance, max(0., bounds[1][i] - value) * .5)
            backward = min(distance, max(0., value - bounds[0][i]) * .5)
            if position is not None:
                selected = slice(linear_columns.indptr[i], linear_columns.indptr[i + 1])
                rows, slopes = linear_columns.indices[selected], linear_columns.data[selected]
                for row, slope in zip(rows, slopes, strict=True):
                    if slope:
                        lo, hi = linear_lower[row], linear_upper[row]
                        current = position[row]
                        forward = min(forward, max(0., ((hi if slope > 0 else lo) - current) / slope) * .5)
                        backward = min(backward, max(0., (current - (lo if slope > 0 else hi)) / slope) * .5)
            high, low = value + forward, value - backward
            if high == low:
                continue
            if changes is not None:
                budget(2)
                calls += 2
                result[0, i] = changes(i, low, high) / (high - low)
            else:
                plus, minus = state.copy(), state.copy()
                plus[i], minus[i] = high, low
                result[:, i] = (np.atleast_1d(function(plus)) - np.atleast_1d(function(minus))) / (high - low)
        if not np.isfinite(result).all():
            raise ValueError("EIV objective or constraint sensitivity is unrepresentable")
        return result

    def hessian(function, state, multipliers=None):
        state = state.copy()
        def gradient(at):
            rows = (jacobian(function, at, incremental=objective_change) if multipliers is None
                    else jacobian(function, at, columns=constraint_columns))
            return rows[0] if multipliers is None else multipliers @ rows

        def product(direction):
            size = np.linalg.norm(direction)
            if size == 0:
                return np.zeros(len(state))
            step = np.cbrt(np.finfo(float).eps) * max(1., np.linalg.norm(state)) / size
            forward, backward = probe_distances(state, direction, step)
            if forward + backward == 0:
                raise ValueError("No representable feasible EIV Hessian probe")
            return (gradient(state + forward * direction) - gradient(state - backward * direction)) / (forward + backward)

        return LinearOperator((len(state), len(state)), matvec=product, dtype=float)

    fixed = not len(initial)
    proved = initial_is_minimum and in_support(initial) and satisfies_constraints(initial, 0.)
    if fixed or proved:
        if not np.isfinite(objective(initial)) or fixed and not satisfies_constraints(initial, tolerance):
            raise ValueError("Fixed EIV model violates its unchanged scientific constraints")
        return initial, dict(solver="fixed evaluation" if fixed else "direct minimum", solver_version=version("scipy"),
                             success=True, feasible=True, sparse_constraints=True, matrix_free_hessian=fixed, status=0,
                             termination=("No independent optimization coordinates" if fixed else
                                          "Feasible initial state attains the known residual lower bound"),
                             nfev=calls, optimality=0., constraint_violation=0., tolerance=tolerance,
                             rejected_out_of_support_trials=rejected_support, wall_seconds=time.monotonic() - started,
                             initial_state=initial.tolist(), initialization="Original state evaluated without a barrier step")

    initial = initial.copy()
    for index, (lo, hi) in enumerate(zip(*bounds, strict=True)):
        if lo < hi and initial[index] in (lo, hi):
            distance = min(1e-3 * max(1.0, abs(initial[index])), (hi - lo) * .01)
            initial[index] += distance if initial[index] == lo else -distance

    constraints = []
    if len(lower):
        initial_constraints = np.asarray(callback(initial))

        def constraint_values(state):
            # The objective is +inf outside physical support. A constant
            # extension there keeps the solver's rejected-trial bookkeeping
            # finite without executing an invalid scientific model.
            return callback(state) if in_support(state) else initial_constraints.copy()

        constraints = [NonlinearConstraint(constraint_values, lower, upper,
                                          jac=lambda state: csr_matrix(jacobian(constraint_values, state, columns=constraint_columns)),
                                          hess=lambda state, multipliers: hessian(constraint_values, state, multipliers))]
    if linear is not None:
        constraints.append(LinearConstraint(csr_matrix(linear_matrix), linear_lower, linear_upper,
                                            keep_feasible=linear_keep_feasible))
    result = minimize(objective, initial, method="trust-constr", bounds=Bounds(*bounds, keep_feasible=True),
                      jac=lambda state: jacobian(objective, state, incremental=objective_change)[0],
                      hess=lambda state: hessian(objective, state), constraints=constraints,
                      options={"maxiter": max_evaluations, "gtol": tolerance, "xtol": tolerance * .01,
                               "barrier_tol": tolerance * .01, "sparse_jacobian": True})
    feasible = (satisfies_constraints(result.x, tolerance)
                and np.all(result.x >= bounds[0]) and np.all(result.x <= bounds[1]))
    if linear is not None:
        actual = linear_matrix @ result.x
        feasible = feasible and np.all(actual >= linear_lower) and np.all(actual <= linear_upper)
    diagnostic = dict(solver="scipy/trust-constr", solver_version=version("scipy"),
                      sparse_constraints=True, matrix_free_hessian=True, success=bool(result.success),
                      status=int(result.status), termination=str(result.message), nfev=calls,
                      optimality=float(result.optimality), constraint_violation=float(result.constr_violation),
                      tolerance=tolerance, wall_seconds=time.monotonic() - started, feasible=bool(feasible),
                      rejected_out_of_support_trials=rejected_support,
                      initial_state=initial.tolist(),
                      initialization="Bound-active initial states moved strictly inside the unchanged box for the barrier solver")
    if not result.success or not feasible or not np.isfinite(result.fun) or result.optimality > tolerance:
        raise ValueError("EIV solve did not establish a converged feasible local optimum: " + str(diagnostic))
    return result.x, diagnostic


def fit_constraints(compiled, enforcement, variables, *, use_pins=False):
    """The hard part of one fit; soft response remains in its objective."""
    if compiled is None:
        return None
    callbacks, lower, upper = [], [], []
    if enforcement == "hard" and compiled["terms"]:
        points = np.asarray(compiled["points"], dtype=float)
        low, high = response_bounds(compiled)
        keep = np.delete(np.arange(len(low)), compiled.get("pinned_terms", [])) if use_pins else np.arange(len(low))
        if len(keep):
            callbacks.append(lambda eq, points=points: response_values(
                evaluate(eq, points, variables), compiled, equation=eq, variables=variables,
            )[keep])
            lower.extend(low[keep])
            upper.extend(high[keep])
    support = compiled.get("target_support")
    if support is not None:
        points = np.asarray(support["points"], dtype=float)
        scale = compiled["data_scale"]
        bounds = np.asarray([-np.inf if support["bounds"][0] is None else support["bounds"][0],
                             np.inf if support["bounds"][1] is None else support["bounds"][1]])
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            normalized = bounds / scale
        if np.any(np.isfinite(bounds) & (~np.isfinite(normalized) | ((normalized == 0) & (bounds != 0)))):
            raise ValueError("Target support is not representable in the fit coordinate")
        callbacks.append(lambda eq, points=points: evaluate(eq, points, variables) / scale)
        lower.extend(np.full(len(points), normalized[0]))
        upper.extend(np.full(len(points), normalized[1]))
    if not callbacks:
        return None
    return lambda eq: np.concatenate([callback(eq) for callback in callbacks]), np.asarray(lower), np.asarray(upper)


def fit_coefficients(
    equation, X, y, variables, *, max_nfev=1000, diagnostics=None,
    extra_residuals=None, data_scale=None, constraints=None, iterate_acceptance=None, weights=None, fixed_values=None,
):
    """Fit free parameters, optionally with explicit additional objective residuals.

    An explicit data_scale uses mean-square normalization; omitted arguments
    preserve the least-squares objective and stopping coordinates.
    Callbacks receive immutable fitted variants, never Selection/Final.
    constraints=(signed_values, lower, upper) enables explicit SLSQP constraints.
    iterate_acceptance(equation, stage) must return exactly True to retain an
    improving finite-point-feasible iterate and the final return (or fixed model).
    It does NOT alter the solver residual/Jacobian, and may reject all visited
    iterates. None selects the default objective. Only explicit SLSQP is supported.
    """
    # This hook admits retained iterates, not the smooth objective or proposal generator.
    # Keeping it SLSQP-only avoids silently changing least_squares.
    if data_scale is not None and (
        isinstance(data_scale, bool) or not np.isfinite(data_scale) or data_scale <= 0
    ):
        raise ValueError("data_scale must be positive and finite")
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(
            prediction_evaluations=0, max_nfev=max_nfev, free_parameters=[]
        )
    result = deepcopy(equation)
    inspect_equation(result, variables)
    keys = sorted(free_parameter_names(result))
    if fixed_values:
        if not set(fixed_values) <= set(keys):
            raise ValueError("An exact fit constraint can set only a declared free coefficient")
        result = with_parameters(result, list(fixed_values), list(fixed_values.values()))
        keys = [key for key in keys if key not in fixed_values]
        if diagnostics is not None:
            diagnostics["response_fixed_parameters"] = dict(fixed_values)
    normalization_ids = list(normalization_groups(result, free_only=True))
    equality_tolerance = 0.
    if normalization_ids:
        original = constraints
        def coefficient_values(eq):
            normalizations = 1e6 * normalization_residuals(eq, groups=normalization_ids)
            return normalizations if original is None else np.r_[original[0](eq), normalizations]
        count = len(original[1]) if original is not None else 0
        constraints = (
            coefficient_values,
            np.r_[original[1] if original is not None else [], np.zeros(len(normalization_ids))],
            np.r_[original[2] if original is not None else [], np.zeros(len(normalization_ids))],
        )
        equality_tolerance = np.r_[np.zeros(count), np.full(len(normalization_ids), 1e-4)]
    if iterate_acceptance is not None and constraints is None:
        raise NotImplementedError("Iterate acceptance requires explicit SLSQP constraints")
    if diagnostics is not None:
        diagnostics["free_parameters"] = keys
    if not keys:
        if constraints is not None:
            callback, lower, upper = constraints
            value = np.asarray(callback(result))
            if (not np.isfinite(value).all() or not np.all(value >= lower)
                    or not np.all(value <= upper)):
                raise ValueError("No feasible fixed-parameter equation; bounds unchanged")
        if iterate_acceptance is not None and iterate_acceptance(result, "fixed") is not True:
            raise ValueError("Fixed equation failed iterate admission; no unverified fallback")
        if diagnostics is not None:
            diagnostics["termination"] = "no_free_parameters"
            diagnostics["normalization_validation"] = validate_coefficient_values(result)
        else:
            validate_coefficient_values(result)
        return result
    initial = np.asarray([result["parameters"][k]["value"] for k in keys], dtype=float)
    limits = free_parameter_bounds(result, keys)
    lower = np.asarray([lo if lo is not None else -np.inf for lo, _ in limits])
    upper = np.asarray([hi if hi is not None else np.inf for _, hi in limits])
    y = np.asarray(y, dtype=float)

    def prediction(values):
        if diagnostics is not None:
            diagnostics["prediction_evaluations"] += 1
        current = with_parameters(result, keys, values)
        predicted = evaluate(current, X, variables)
        if predicted.shape != y.shape or not np.isfinite(predicted).all():
            raise ValueError(
                "Coefficient fit entered an invalid real domain or observation shape"
            )
        return predicted

    baseline, scale, factor, data_residual = _prediction_residuals(prediction, initial, y, data_scale, weights)

    def residual(values):
        errors = data_residual(values)
        if extra_residuals is None:
            return errors
        extra = np.asarray(extra_residuals(with_parameters(result, keys, values)), dtype=float)
        if extra.ndim != 1 or not np.isfinite(extra).all():
            raise ValueError("Additional coefficient residuals must be a finite vector; no rows dropped")
        return np.concatenate([errors, extra])

    if extra_residuals is None:
        def change(values, delta):
            return (prediction(values) - baseline) / scale / factor / delta
    else:
        initial_residual = residual(initial)

        def change(values, delta):
            return (residual(values) - initial_residual) / delta

    scales, bounds = _coefficient_scales(initial, lower, upper, change)
    if constraints is not None:
        fitted = _fit_constrained(
            result, keys, initial, scales, bounds, residual, constraints,
            max_nfev, diagnostics, scale, iterate_acceptance,
            equality_tolerance=equality_tolerance,
        )
        if diagnostics is not None:
            diagnostics["additional_objective_residuals"] = extra_residuals is not None
        return fitted
    found = _least_squares_values(residual, initial, scales, bounds, max_nfev, diagnostics, scale,
                                  extra_residuals=extra_residuals is not None) * scales
    fitted = with_parameters(result, keys, found)
    validation = validate_coefficient_values(fitted)
    if diagnostics is not None:
        diagnostics["normalization_validation"] = validation
    return fitted


def _prediction_residuals(prediction, initial, y, data_scale, weights):
    baseline = prediction(initial)
    scale = signal_scale(y) if data_scale is None else float(data_scale)
    if scale == 0:
        scale = float(np.max(abs(y))) or float(np.max(abs(baseline))) or 1.0
    factor = np.sqrt(len(y)) if data_scale is not None else 1.0
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != y.shape or not np.isfinite(weights).all() or not (weights > 0).all():
            raise ValueError("Train fit weights must be positive and finite on every row")
        factor = factor / np.sqrt(weights / np.mean(weights))

    def residual(values):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            errors = (prediction(values) - y) / scale
        if not np.isfinite(errors).all():
            raise ValueError("Coefficient fit residuals exceed the representable scaled coordinate")
        return errors / factor

    return baseline, scale, factor, residual


def _coefficient_scales(initial, lower, upper, change):
    # Normalize each coordinate by its local effect on the residual.
    scales = np.maximum(abs(initial), 1.0)
    for index, value in enumerate(initial):
        step = np.sqrt(np.finfo(float).eps) * max(abs(value), 1.0)
        trial = initial.copy()
        trial[index] = min(value + step, upper[index])
        if trial[index] == value:
            trial[index] = max(value - step, lower[index])
        delta = trial[index] - value
        if delta == 0:
            continue
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
                sensitivity = float(np.max(abs(change(trial, delta))))
                proposed = 1.0 / sensitivity if sensitivity > 0 else np.inf
            if np.isfinite(proposed) and proposed > 0:
                scales[index] = max(abs(value), proposed)
        except ValueError:
            # Keep a finite scale when the probe itself leaves the real domain.
            pass
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        bounds = (lower / scales, upper / scales)
    if any(np.any(np.isfinite(original) & ~np.isfinite(scaled))
           for original, scaled in zip((lower, upper), bounds, strict=True)):
        raise ValueError("Coefficient bounds exceed the representable scaled coordinate")
    return scales, bounds


def _least_squares_values(residual, initial, scales, bounds, max_nfev, diagnostics, scale, *, extra_residuals=False):
    fit = least_squares(
        lambda values: residual(values * scales), initial / scales, bounds=bounds, method="trf",
        loss="linear", ftol=None, max_nfev=max_nfev,
    )
    if diagnostics is not None:
        diagnostics.update(
            nfev=fit.nfev, njev=fit.njev, success=bool(fit.success),
            status=int(fit.status), termination=str(fit.message),
            parameter_scales=scales.tolist(), response_scale=scale,
            additional_objective_residuals=extra_residuals, objective_sum_squares=float(2 * fit.cost),
            nfev_scope="SciPy residual evaluations; prediction_evaluations also counts finite-difference and scaling probes",
        )
    if not fit.success or not np.isfinite([fit.cost, fit.optimality]).all():
        raise ValueError(f"Coefficient fit failed: {fit.message}")
    return fit.x


def fit_vector(prediction, y, initial, limits, *, weights=None, max_nfev=1000, diagnostics=None,
               data_scale=None, constraints=None, extra_residuals=None, acceptance=None):
    """Use the shared least-squares solver for a declared joint coefficient vector."""
    initial, y = np.asarray(initial, dtype=float), np.asarray(y, dtype=float)
    lower = np.asarray([lo if lo is not None else -np.inf for lo, _ in limits])
    upper = np.asarray([hi if hi is not None else np.inf for _, hi in limits])

    def checked(values):
        if diagnostics is not None:
            diagnostics["prediction_evaluations"] += 1
        predicted = np.asarray(prediction(values), dtype=float)
        if predicted.shape != y.shape or not np.isfinite(predicted).all():
            raise ValueError("Coefficient fit entered an invalid real domain or observation shape")
        return predicted

    if diagnostics is not None:
        diagnostics.clear()
        diagnostics["prediction_evaluations"] = 0
    baseline, scale, factor, data_residual = _prediction_residuals(checked, initial, y, data_scale, weights)

    def residual(values):
        observed = data_residual(values)
        return observed if extra_residuals is None else np.r_[observed, extra_residuals(values)]

    def change(values, delta):
        return (checked(values) - baseline) / scale / factor / delta

    scales, bounds = _coefficient_scales(initial, lower, upper, change)
    if constraints is None:
        fitted = _least_squares_values(residual, initial, scales, bounds, max_nfev, diagnostics, scale,
                                       extra_residuals=extra_residuals is not None)
    else:
        evaluate, lo, hi = constraints

        def callback(z):
            return evaluate(z * scales)

        def loss(z):
            errors = residual(z * scales)
            return float(errors @ errors)

        fitted = constrained_minimum(
            loss, initial / scales, bounds, callback, lo, hi, diagnostics=diagnostics,
            max_evaluations=max_nfev, require_convergence=True,
            acceptance=None if acceptance is None else lambda z, stage: acceptance(z * scales, stage),
            derivative_step=float(np.cbrt(np.finfo(float).eps)),
        )
    values = fitted * scales
    coordinate_scales = [local_coefficient_scale(value, bounds) for value, bounds in zip(values, limits, strict=True)]

    def derivatives(function):
        columns, errors = [], []
        for i, (value, coordinate, limit) in enumerate(zip(values, coordinate_scales, limits, strict=True)):
            def probe(point):
                trial = values.copy()
                trial[i] = point
                return function(trial)

            column, error = local_difference(probe, value, coordinate, limit)
            columns.append(column)
            errors.append(error)
        return np.column_stack(columns), np.column_stack(errors)

    tangent = np.eye(len(initial))
    if constraints is not None and np.any(equalities := (lo == hi)):
        matrix, uncertainty = derivatives(lambda state: evaluate(state)[equalities])
        _, singular, directions = np.linalg.svd(matrix, full_matrices=True)
        threshold = max(float(np.linalg.norm(uncertainty)), float(singular[0] * 1e-7))
        tangent = directions[int(np.sum(singular > threshold)):].T

    jacobian, uncertainty = derivatives(checked)
    jacobian = (jacobian / scale / np.asarray(factor)[..., None]) @ tangent
    uncertainty = uncertainty / scale / np.asarray(factor)[..., None]
    singular = np.linalg.svd(jacobian, compute_uv=False)
    resolution = float(np.hypot.reduce(uncertainty.ravel()))
    threshold = max(resolution, float(singular[0] * 1e-7) if len(singular) else 0.)
    if not np.isfinite(threshold):
        raise ValueError("Joint Train sensitivity is not numerically resolved")
    rank = int(np.sum(singular > threshold))
    if diagnostics is not None:
        diagnostics.update(
            parameter_scales=scales.tolist(), response_scale=scale, joint_jacobian_rank=rank,
            n_joint_parameters=len(fitted), joint_feasible_dimension=tangent.shape[1],
            joint_singular_values=singular.tolist(), joint_rank_threshold=threshold,
            joint_rank_scope="weighted Train predictions at the fitted physical coefficients and hard equality tangent",
            additional_objective_residuals=extra_residuals is not None,
        )
    return values


def _bounded_jacobian(function, z, bounds, derivative_step=None):
    # NonlinearConstraint's preparation does not know coefficient bounds.
    base = np.atleast_1d(function(z))
    jac = np.empty((len(base), len(z)))
    for i in range(len(z)):
        h = (np.sqrt(np.finfo(float).eps) if derivative_step is None else derivative_step) * max(1.0, abs(z[i]))
        plus, minus = z.copy(), z.copy()
        plus[i] = min(z[i] + h, bounds[1][i])
        minus[i] = max(z[i] - h, bounds[0][i])
        delta = plus[i] - minus[i]
        jac[:, i] = (np.atleast_1d(function(plus)) - np.atleast_1d(function(minus))) / delta if delta else 0.0
    return jac


def constrained_minimum(loss, initial, bounds, callback, lower, upper, *, max_evaluations,
                        diagnostics=None, acceptance=None, require_convergence=False, derivative_step=None, ftol=1e-12,
                        equality_tolerance=0.):
    """Shared bounded SLSQP; a feasible iterate and a converged optimum are distinct."""
    lower, upper = np.asarray(lower), np.asarray(upper)
    if np.any(lower > upper):
        raise ValueError("Contradictory coefficient-response constraints")
    equality = lower == upper
    tolerance = np.broadcast_to(np.asarray(equality_tolerance, dtype=float), lower.shape)
    if not np.isfinite(tolerance).all() or (tolerance < 0).any() or np.any(tolerance[~equality] != 0):
        raise ValueError("Equality acceptance tolerance applies only to declared equality rows")

    def feasible(value):
        return (np.all(abs(value[equality] - lower[equality]) <= tolerance[equality])
                and np.all(value[~equality] >= lower[~equality]) and np.all(value[~equality] <= upper[~equality]))
    evaluations, best, fit = 0, None, None
    retried = False

    class BudgetReached(Exception):
        pass

    def values(z):
        value = np.asarray(callback(z))
        if value.shape != lower.shape or not np.isfinite(value).all():
            raise ValueError("Invalid constrained coefficient evaluation; no rows dropped")
        return value

    def objective(z):
        nonlocal evaluations, best
        if evaluations >= max_evaluations:
            raise BudgetReached
        evaluations += 1
        objective_value = float(loss(z))
        if not np.isfinite(objective_value):
            raise ValueError("Nonfinite constrained fitting objective")
        value = values(z)
        if (feasible(value)
                and (best is None or objective_value < best[0])):
            if acceptance is None or acceptance(z, "iterate") is True:
                best = objective_value, np.array(z, copy=True)
        return objective_value

    def bounded_jacobian(function, z):
        return _bounded_jacobian(function, z, bounds, derivative_step)

    def solve(start, low, high):
        active = np.isfinite(low) | np.isfinite(high)
        constraint = ([NonlinearConstraint(lambda z: values(z)[active], low[active], high[active],
                                            jac=lambda z: bounded_jacobian(values, z)[active])]
                      if np.any(active) else [])
        return minimize(
            objective, start, method="SLSQP", bounds=Bounds(*bounds),
            jac=None if derivative_step is None else lambda z: bounded_jacobian(objective, z)[0],
            constraints=constraint, options={"maxiter": max_evaluations, "ftol": ftol},
        )

    budget_reached = False
    try:
        fit = solve(initial, lower, upper)
        value = values(fit.x)
        if not feasible(value):
            # A boundary optimum can terminate a few ulps outside feasibility.
            # Retry the optimization with inward inequality margins, not a
            # relaxed acceptance test or post-fit coefficient clipping.
            low, high = inward_response_bounds(lower, upper)
            if require_convergence:
                # SLSQP's aggregate stopping tolerance can exceed a fixed
                # inward margin. Keep the retry inside the ORIGINAL bounds by
                # using a larger numerical margin, never relaxed acceptance.
                size = np.maximum(1.0, np.maximum(np.where(np.isfinite(lower), abs(lower), 0.0),
                                                  np.where(np.isfinite(upper), abs(upper), 0.0)))
                margin = np.minimum(10 * ftol * size, (upper-lower)/4)
                equal = lower == upper
                low = np.where(equal, lower, np.maximum(low, lower+margin))
                high = np.where(equal, upper, np.minimum(high, upper-margin))
            retried = True
            # Restart from the declared initial coordinates. A point just
            # outside an active boundary can stall SLSQP's feasibility search.
            fit = solve(initial, low, high)
    except BudgetReached:
        budget_reached = True
    if diagnostics is not None:
        final_values = values(fit.x) if fit is not None else np.empty(0)
        diagnostics.update(
            solver="SLSQP", nfev=evaluations,
            success=bool(fit is not None and fit.success and not budget_reached),
            status=int(fit.status) if fit is not None else None,
            termination="objective evaluation budget" if budget_reached else str(fit.message),
            inward_constraint_retry=retried,
            objective_tolerance=ftol,
            derivative_relative_step=derivative_step,
            equality_acceptance_tolerance=tolerance.tolist(),
            solver_point=fit.x.tolist() if fit is not None else None,
            constraint_max_violation=float(max(0.0, np.max(lower-final_values, initial=0.0),
                                               np.max(final_values-upper, initial=0.0))) if fit is not None else None,
            nfev_scope="all constrained fitting objective evaluations including numerical gradient probes; scaling probes separately counted",
        )
    if best is None:
        raise ValueError("No feasible coefficient iterate found; no response tolerance relaxed")
    best_objective, best_values = best
    if require_convergence:
        value = values(fit.x) if fit is not None else None
        if (fit is None or not fit.success or budget_reached or value is None
                or not feasible(value)):
            raise ValueError("Constrained optimization did not converge to a verified feasible optimum")
        best_values = np.asarray(fit.x)
        best_objective = float(fit.fun)
    if diagnostics is not None:
        diagnostics.update(objective_value=best_objective,
                           result="converged_feasible_optimum" if require_convergence else
                           "feasible_candidate; solver convergence is reported separately")
    if acceptance is not None and acceptance(best_values, "final") is not True:
        raise ValueError("Returned coefficient iterate failed final admission; no unverified fallback")
    return best_values


def _fit_constrained(equation, keys, initial, scales, bounds, residual,
                     constraints, max_evaluations, diagnostics, response_scale, iterate_acceptance=None,
                     *, equality_tolerance=0.):
    """Explicit finite-point constraints inside joint fit, never output repair."""
    callback, lower, upper = constraints

    def loss(z):
        r = residual(z * scales)
        return float(r @ r)

    acceptance = None if iterate_acceptance is None else (
        lambda z, stage: iterate_acceptance(with_parameters(equation, keys, z * scales), stage)
    )
    fitted = constrained_minimum(
        loss, initial / scales, bounds,
        lambda z: callback(with_parameters(equation, keys, z * scales)), lower, upper,
        max_evaluations=max_evaluations, diagnostics=diagnostics, acceptance=acceptance,
        equality_tolerance=equality_tolerance,
    )
    if diagnostics is not None:
        diagnostics.update(parameter_scales=scales.tolist(), response_scale=response_scale,
                           objective_sum_squares=diagnostics.pop("objective_value"))
    result = with_parameters(equation, keys, fitted * scales)
    validation = validate_coefficient_values(result)
    if diagnostics is not None:
        diagnostics["normalization_validation"] = validation
    return result
