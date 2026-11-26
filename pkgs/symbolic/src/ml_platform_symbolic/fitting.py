from copy import deepcopy

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, NonlinearConstraint, least_squares, minimize

from .expressions import evaluate, inspect_equation
from .numerical_fidelity import signal_scale
from .parameters import (
    free_parameter_bounds,
    free_parameter_names,
    normalization_groups,
    normalization_residuals,
    validate_coefficient_values,
    with_parameters,
)
from .response_search import inward_response_bounds, response_bounds, response_values


def sparse_minimum(loss, initial, bounds, callback, lower, upper, *, max_evaluations=20000,
                   max_wall_seconds=120, tolerance=1e-7, linear=None, linear_keep_feasible=True):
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
    initial = initial.copy()
    for index, (lo, hi) in enumerate(zip(*bounds, strict=True)):
        if lo < hi and initial[index] in (lo, hi):
            distance = min(1e-3 * max(1.0, abs(initial[index])), (hi - lo) * .01)
            initial[index] += distance if initial[index] == lo else -distance
    if linear is not None:
        linear_matrix = csr_matrix(linear[0])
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

    def budget():
        if calls >= max_evaluations or time.monotonic() - started > max_wall_seconds:
            raise ValueError("EIV trust-constr solve budget exhausted; no converged fit published")

    def in_support(state):
        if np.any(state < bounds[0]) or np.any(state > bounds[1]) or not np.isfinite(state).all():
            return False
        if linear is not None and linear_keep_feasible:
            value = linear_matrix @ state
            return bool(np.all(value >= linear_lower) and np.all(value <= linear_upper))
        return True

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

    def jacobian(function, state):
        base = np.atleast_1d(function(state))
        result = np.empty((len(base), len(state)))
        for i in range(len(state)):
            step = np.cbrt(np.finfo(float).eps) * max(1.0, abs(state[i]))
            direction = np.eye(1, len(state), i)[0]
            forward, backward = probe_distances(state, direction, step)
            plus, minus = state.copy(), state.copy()
            plus[i], minus[i] = state[i] + forward, state[i] - backward
            delta = plus[i] - minus[i]
            result[:, i] = 0 if delta == 0 else (np.atleast_1d(function(plus)) - np.atleast_1d(function(minus))) / delta
        return result

    def hessian(function, state, multipliers=None):
        state = state.copy()
        def gradient(at):
            rows = jacobian(function, at)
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

    if not len(initial):
        value, actual = objective(initial), np.asarray(callback(initial))
        equality = lower == upper
        feasible = (actual.shape == lower.shape and np.isfinite(actual).all()
                    and np.all(abs(actual[equality] - lower[equality]) <= tolerance)
                    and np.all(actual[~equality] >= lower[~equality]) and np.all(actual[~equality] <= upper[~equality]))
        if not feasible or not np.isfinite(value):
            raise ValueError("Fixed EIV model violates its unchanged scientific constraints")
        return initial, dict(solver="fixed evaluation", solver_version=version("scipy"), success=True, feasible=True,
                             sparse_constraints=True, matrix_free_hessian=True, status=0, termination="No independent optimization coordinates",
                             nfev=calls, optimality=0., constraint_violation=0., tolerance=tolerance,
                             rejected_out_of_support_trials=rejected_support, wall_seconds=time.monotonic() - started,
                             initial_state=[], initialization="Fixed model evaluated without a solver or fallback")

    constraints = []
    if len(lower):
        initial_constraints = np.asarray(callback(initial))

        def constraint_values(state):
            # The objective is +inf outside physical support. A constant
            # extension there keeps the solver's rejected-trial bookkeeping
            # finite without executing an invalid scientific model.
            return callback(state) if in_support(state) else initial_constraints.copy()

        constraints = [NonlinearConstraint(constraint_values, lower, upper,
                                          jac=lambda state: csr_matrix(jacobian(constraint_values, state)),
                                          hess=lambda state, multipliers: hessian(constraint_values, state, multipliers))]
    if linear is not None:
        constraints.append(LinearConstraint(csr_matrix(linear_matrix), linear_lower, linear_upper,
                                            keep_feasible=linear_keep_feasible))
    result = minimize(objective, initial, method="trust-constr", bounds=Bounds(*bounds, keep_feasible=True),
                      jac=lambda state: jacobian(objective, state)[0], hess=lambda state: hessian(objective, state), constraints=constraints,
                      options={"maxiter": max_evaluations, "gtol": tolerance, "xtol": tolerance * .01,
                               "barrier_tol": tolerance * .01, "sparse_jacobian": True})
    values = np.asarray(callback(result.x))
    equality = lower == upper
    feasible = (values.shape == lower.shape and np.isfinite(values).all()
                and np.all(abs(values[equality] - lower[equality]) <= tolerance)
                and np.all(values[~equality] >= lower[~equality]) and np.all(values[~equality] <= upper[~equality])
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


def fit_constraints(compiled, enforcement, variables):
    """The hard part of one fit; soft response remains in its objective."""
    if compiled is None:
        return None
    callbacks, lower, upper = [], [], []
    if enforcement == "hard" and compiled["terms"]:
        points = np.asarray(compiled["points"], dtype=float)
        low, high = response_bounds(compiled)
        callbacks.append(lambda eq, points=points: response_values(evaluate(eq, points, variables), compiled))
        lower.extend(low)
        upper.extend(high)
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
    extra_residuals=None, data_scale=None, constraints=None, iterate_acceptance=None,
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

    baseline = prediction(initial)
    scale = signal_scale(y)
    if data_scale is not None:
        scale = float(data_scale)
    elif scale == 0:
        scale = float(np.max(abs(y))) or float(np.max(abs(baseline))) or 1.0
    mean_factor = np.sqrt(len(y)) if data_scale is not None else 1.0

    # The stopping conditions must not depend on the target's physical unit.
    # Constant/zero targets still use a nonzero scale without an SI-unit floor.
    def residual(values):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            errors = (prediction(values) - y) / scale
        if not np.isfinite(errors).all():
            raise ValueError(
                "Coefficient fit residuals exceed the representable scaled coordinate"
            )
        errors = errors / mean_factor
        if extra_residuals is not None:
            extra = np.asarray(extra_residuals(with_parameters(result, keys, values)), dtype=float)
            if extra.ndim != 1 or not np.isfinite(extra).all():
                raise ValueError("Additional coefficient residuals must be a finite vector; no rows dropped")
            errors = np.concatenate([errors, extra])
        return errors

    initial_residual = residual(initial) if extra_residuals is not None else None

    # Normalize each free coordinate by its local effect on the normalized
    # residual. x_scale alone does not normalize SciPy's gradient stopping test.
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
            with np.errstate(
                over="ignore", invalid="ignore", divide="ignore", under="ignore"
            ):
                difference = (
                    (residual(trial) - initial_residual) / delta
                    if extra_residuals is not None
                    else (prediction(trial) - baseline) / scale / mean_factor / delta
                )
                sensitivity = float(np.max(abs(difference)))
                proposed = 1.0 / sensitivity if sensitivity > 0 else np.inf
            if np.isfinite(proposed) and proposed > 0:
                scales[index] = max(abs(value), proposed)
        except ValueError:
            # A finite-difference probe is not permission to leave the model's
            # real domain. Retain a finite coordinate scale; the solver still
            # rejects invalid actual iterates through residual().
            pass
    with np.errstate(over="ignore", invalid="ignore"):
        bounds = (lower / scales, upper / scales)
    if any(
        np.any(np.isfinite(original) & ~np.isfinite(scaled))
        for original, scaled in zip((lower, upper), bounds, strict=True)
    ):
        raise ValueError(
            "Coefficient bounds exceed the representable scaled coordinate"
        )
    if constraints is not None:
        fitted = _fit_constrained(
            result, keys, initial, scales, bounds, residual, constraints,
            max_nfev, diagnostics, scale, iterate_acceptance,
            equality_tolerance=equality_tolerance,
        )
        if diagnostics is not None:
            diagnostics["additional_objective_residuals"] = extra_residuals is not None
        return fitted
    fit = least_squares(
        lambda values: residual(values * scales),
        initial / scales,
        bounds=bounds,
        method="trf",
        loss="linear",
        ftol=None,  # A tiny feasible step from a bound is not convergence.
        max_nfev=max_nfev,
    )
    if diagnostics is not None:
        diagnostics.update(
            nfev=fit.nfev,
            njev=fit.njev,
            success=bool(fit.success),
            status=int(fit.status),
            termination=str(fit.message),
            parameter_scales=scales.tolist(),
            response_scale=scale,
            additional_objective_residuals=extra_residuals is not None,
            objective_sum_squares=float(2 * fit.cost),
            nfev_scope="SciPy residual evaluations; prediction_evaluations also counts finite-difference and scaling probes",
        )
    if not fit.success or not np.isfinite([fit.cost, fit.optimality]).all():
        raise ValueError(f"Coefficient fit failed: {fit.message}")
    fitted = with_parameters(result, keys, fit.x * scales)
    validation = validate_coefficient_values(fitted)
    if diagnostics is not None:
        diagnostics["normalization_validation"] = validation
    return fitted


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
        # NonlinearConstraint's preparation does not know coefficient bounds.
        # Respect them explicitly rather than clipping actual solver iterates.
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
