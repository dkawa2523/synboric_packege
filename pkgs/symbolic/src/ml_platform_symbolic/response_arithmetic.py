"""Enclose a finite difference of the frozen expression, including its guards."""

from fractions import Fraction
from functools import lru_cache
from math import isfinite, isqrt
from operator import add, mul, neg, sub, truediv

import numpy as np
from sympy import Expr


class _Undetermined(ArithmeticError):
    pass


class _Undefined(ArithmeticError):
    pass


_ARITHMETIC = {"add": add, "mul": mul, "neg": neg, "sub": sub, "div": truediv, "abs": abs}
_FLOAT_LIMIT = Fraction.from_float(np.finfo(float).max)


def _fraction(value):
    if isinstance(value, Expr):
        raise _Undetermined
    return value if isinstance(value, Fraction) else Fraction(value if isinstance(value, (int, str)) else float(value))


def _as_interval(value, context):
    if isinstance(value, Expr):
        from .units import _interval_bounds

        return _interval_bounds(value, context)
    value = _fraction(value)
    return context.mpf(value.numerator) / value.denominator


def exact_value_bounds(value):
    """Finite rational endpoints for a frozen rational or algebraic coordinate."""
    if isinstance(value, Fraction):
        return value, value
    ctx = _interval_context(192)
    return _endpoints(_as_interval(value, ctx), ctx)


@lru_cache(maxsize=3)
def _interval_context(precision):
    from mpmath.ctx_iv import MPIntervalContext

    context = MPIntervalContext()
    context.prec = precision
    return context


def _endpoints(value, context):
    if context is None:
        return value, value
    from mpmath.libmp import to_rational

    if not isinstance(value, context._types[0]) or not all(
        not context.isinf(endpoint) and not context.isnan(endpoint) for endpoint in (value.a, value.b)
    ):
        raise _Undetermined
    if any(abs(endpoint[2]) > 16384 for endpoint in value._mpi_):
        raise _Undetermined
    return tuple(Fraction(*to_rational(endpoint)) for endpoint in value._mpi_)


def declared_response_number(value):
    """A declared threshold has its decimal or frozen unit-expression meaning."""
    from .units import _read_coefficient

    return _read_coefficient(str(value)) if isinstance(value, (int, float, str)) else value


def _bound_endpoints(value, context):
    exact = declared_response_number(value)
    if isinstance(exact, Expr):
        if context is None:
            raise _Undetermined
        return _endpoints(_as_interval(exact, context), context)
    return exact, exact


def _guard(value, context, relation, lower=None, upper=None):
    low, high = _endpoints(value, context)
    if relation == "finite":
        return
    if relation == "nonzero":
        if low > 0 or high < 0:
            return
        raise (_Undefined if low == high == 0 else _Undetermined)
    if lower is not None:
        least, greatest = _bound_endpoints(lower, context)
        if high < least or (relation == "open" and high == least):
            raise _Undefined
        if low < greatest or (relation == "open" and low == greatest):
            raise _Undetermined
    if upper is not None:
        least, greatest = _bound_endpoints(upper, context)
        if low > greatest or (relation == "open" and low == greatest):
            raise _Undefined
        if high > least or (relation == "open" and high == least):
            raise _Undetermined


def _power(base, exponent, context):
    e0, e1 = _endpoints(exponent, context)
    if e0 == e1 and e0.denominator == 1:
        if abs(e0) > 128 and context is None:
            raise _Undetermined
        if e0 < 0:
            _guard(base, context, "nonzero")
        return base ** int(e0)
    if context is None:
        raise _Undetermined
    _guard(base, context, "closed", 0)
    if e0 <= 0:
        _guard(base, context, "nonzero")
    return context.power(base, exponent)


def _unary(op, value, context):
    if op in {"asin", "acos", "atanh"}:
        _guard(value, context, "open" if op == "atanh" else "closed", -1, 1)
    if op in {"log", "sqrt", "acosh"}:
        _guard(value, context, "open" if op == "log" else "closed", int(op == "acosh"))
    if context is None:
        if op == "sqrt":
            numerator, denominator = isqrt(value.numerator), isqrt(value.denominator)
            if numerator**2 == value.numerator and denominator**2 == value.denominator:
                return Fraction(numerator, denominator)
        raise _Undetermined
    if op in {"sqrt", "log", "exp", "cos", "sin", "tan"}:
        return getattr(context, op)(value)
    if op == "atan":
        return context.atan2(value, 1)
    if op in {"asin", "acos"}:
        circle = context.sqrt(1 - value**2)
        return context.atan2(value, circle) if op == "asin" else context.atan2(circle, value)
    if op == "sinh":
        return (context.exp(value) - context.exp(-value)) / 2
    if op == "cosh":
        return (context.exp(value) + context.exp(-value)) / 2
    if op == "tanh":
        # This expression avoids overflow and never divides by a near-zero value.
        return 2 / (1 + context.exp(-2 * value)) - 1
    if op == "asinh":
        argument = abs(value)
        magnitude = context.log(argument + context.sqrt(1 + argument**2))
        if value.a >= 0:
            return magnitude
        if value.b <= 0:
            return -magnitude
        return context.mpf([-magnitude.b, magnitude.b])
    if op == "acosh":
        return context.log(value + context.sqrt(value**2 - 1))
    if op == "atanh":
        return context.log((1 + value) / (1 - value)) / 2
    raise _Undetermined


def _value(equation, point, context, target_domain):
    """Use the frozen AST and coefficients, without a simplifying rewrite."""
    number = _fraction if context is None else lambda value: _as_interval(value, context)
    cache = {}

    def visit(node):
        if "ref" in node:
            key = node["ref"]
            if key not in cache:
                cache[key] = visit(equation["definitions"][key])
            return cache[key]
        if "var" in node:
            return number(point[node["var"]])
        if "param" in node:
            return number(equation["parameters"][node["param"]]["value"])
        if "const" in node:
            return number(node.get("literal", node["const"]))
        if "poly" in node:
            from .expression_graph import polynomial_tree

            return visit(polynomial_tree(node))
        op = node["op"]
        values = [visit(child) for child in node["args"]]
        if op in _ARITHMETIC:
            if op == "div":
                _guard(values[1], context, "nonzero")
            result = _ARITHMETIC[op](*values)
        elif op in {"pow", "pow_int"}:
            result = _power(*values, context)
        elif op == "rootn":
            index = int(node["args"][1]["const"])
            argument = values[0]
            if index < 0:
                _guard(argument, context, "nonzero")
            if index % 2 == 0:
                _guard(argument, context, "closed", 0)
            if context is None:
                if argument not in {0, 1, -1}:
                    raise _Undetermined
                result = argument
            elif index % 2 and argument.b < 0:
                result = -_power(-argument, number(Fraction(1, index)), context)
            else:
                result = _power(argument, number(Fraction(1, index)), context)
        else:
            result = _unary(op, values[0], context)
        if context is None and max(result.numerator.bit_length(), result.denominator.bit_length()) > 8192:
            raise _Undetermined
        _guard(result, context, "closed", -_FLOAT_LIMIT, _FLOAT_LIMIT)
        return result

    result = visit(equation["ast"])
    for clause in equation.get("guards", ()):
        if clause["relation"] != "quantity":
            _guard(visit(clause["expression"]), context, clause["relation"], clause.get("lower"), clause.get("upper"))
    if target_domain is not None:
        _guard(result, context, "closed", *target_domain)
    return result


def _reads_moving_input(equation, moving):
    visited = set()

    def reads(node):
        if "var" in node:
            return node["var"] in moving
        if "ref" in node and node["ref"] not in visited:
            visited.add(node["ref"])
            return reads(equation["definitions"][node["ref"]])
        return any(reads(child) for child in node.get("args", ()))

    return reads(equation["ast"])


def stencil_response(equations, columns, points, order, denominator, bounds, *, weights=None,
                     probability=None, member_domain=None, domain=None):
    """One enclosed response and its threshold decision at fixed working points.

    Float predictions still determine executable row validity in the caller. A
    usable Float row need not resolve a mathematical threshold. Return
    a value, status, and the amount outside the declared bounds.
    """
    readings = [dict(zip(columns, point, strict=True)) for point in points]
    context = None

    def prediction(reading):
        values = [_value(equation, reading, context, member_domain) for equation in equations]
        if weights is None:
            value, = values
        elif probability is None:
            number = _fraction if context is None else lambda weight: _as_interval(weight, context)
            value = sum(number(weight) * value for weight, value in zip(weights, values, strict=True))
        else:
            from .ensemble import weighted_formula_quantiles

            # The inverse CDF is monotone in each input. Outward conversion is
            # unnecessary here when all ordering keys are resolved exactly.
            ranges = [_endpoints(value, context) for value in values]
            if any(low != high for low, high in ranges):
                raise _Undetermined
            value = _weighted_order_statistic([low for low, _ in ranges], weights, probability,
                                              weighted_formula_quantiles)
            value = value if context is None else _as_interval(value, context)
        if domain is not None:
            _guard(value, context, "closed", *domain)
        return value

    for precision in (None, 80, 192, 384):
        context = None if precision is None else _interval_context(precision)
        try:
            if order == 0:
                value = prediction(readings[0])
            else:
                a, center, b = map(prediction, readings)
                difference = b - a if order == 1 else (b - center) - (center - a)
                value = difference / (_fraction(denominator) if context is None else _as_interval(denominator, context))
            low, high = _endpoints(value, context)
            if order and low < 0 < high:
                moving = {column for column in columns if not all(
                    reading[column] == readings[0][column] for reading in readings[1:]
                )}
                if not any(_reads_moving_input(equation, moving) for equation in equations):
                    low = high = Fraction(0)
            minimum, maximum = (
                None if value is None else _bound_endpoints(value, context) for value in bounds
            )
            if (minimum is not None and high < minimum[0]) or (maximum is not None and low > maximum[1]):
                status = "fail"
            elif (minimum is None or low >= minimum[1]) and (maximum is None or high <= maximum[0]):
                status = "pass"
            else:
                continue
            middle = (low + high) / 2
            estimate = float(middle)
            if minimum is maximum is None and float(low) != float(high):
                continue  # Coefficient-design entries need one representable value.
            if isfinite(estimate) and (low == high == 0 or estimate != 0):
                amount = max(Fraction(0), (minimum[0] + minimum[1])/2 - middle if minimum is not None else 0,
                             middle - (maximum[0] + maximum[1])/2 if maximum is not None else 0)
                return estimate, status, float(amount)
        except _Undefined:
            return None, "invalid", None
        except (_Undetermined, OverflowError, ZeroDivisionError, ValueError):
            continue
    return None, "unknown", None


def _weighted_order_statistic(values, weights, probability, select_quantile):
    # The existing inverse CDF owns tie order, weight summation and terminal
    # rounding. Replacing each exact distinct value by its sorted rank preserves
    # those decisions without projecting a very close pair to the same Float64.
    ordered = sorted(set(values))
    ranks = {value: index for index, value in enumerate(ordered)}
    selected = select_quantile([[ranks[value] for value in values]], weights, [probability])
    return ordered[int(selected[0, 0])]
