"""Portable semantic IDs. Native command mappings stay in their adapters.

pow, pow_int and rootn intentionally differ on negative/zero bases. Protected
native arithmetic is represented explicitly; unknown operators never fall back.
"""

import numpy as np

# These describe the same dimension algebra in the ordinary unit checker and
# the coefficient relation solver. Numerical coordinates/kinds stay with Unit.
DIMENSION_RULES = {
    **dict.fromkeys(("add", "sub"), "additive"),
    "mul": "product", "div": "quotient",
    **dict.fromkeys(("neg", "abs"), "preserve"),
    "sqrt": "sqrt", "pow": "power", "pow_int": "power", "rootn": "root",
    **dict.fromkeys(("sin", "cos", "tan"), "trigonometric"),
    **dict.fromkeys(("asin", "acos", "atan"), "inverse_trigonometric"),
    **dict.fromkeys(("log", "exp", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh"), "dimensionless"),
}


def operand_guard(node):
    """Operand index, relation and bounds for a stored real-domain operator.

    A None operand means the operation's finite result itself is checked.
    This does not certify between-point validity or IEEE finiteness globally.
    """
    op = node.get("op")
    if op == "div":
        return 1, "nonzero", 0.0, None
    if op == "pow_int" and node["args"][1]["const"] < 0:
        return 0, "nonzero", 0.0, None
    if op == "rootn":
        index = node["args"][1]["const"]
        if index % 2 == 0:
            return 0, "open" if index < 0 else "closed", 0.0, None
        if index < 0:
            return 0, "nonzero", 0.0, None
    if op in {"log", "sqrt", "acosh"}:
        return 0, "open" if op == "log" else "closed", 1.0 if op == "acosh" else 0.0, None
    if op in {"asin", "acos", "atanh"}:
        return 0, "open" if op == "atanh" else "closed", -1.0, 1.0
    if op == "pow":
        return None, "finite", None, None
    return None


def guard_mask(values, relation, lower=None, upper=None):
    """One finite real operand rule for stored guards and sampled conditions."""
    values = np.asarray(values)
    valid = np.isfinite(values)
    if relation == "quantity":
        if lower is not None or upper is not None:
            raise ValueError("A quantity-only clause has no numerical bounds")
        return np.ones(values.shape, dtype=bool)
    if relation == "finite":
        if lower is not None or upper is not None:
            raise ValueError("A finite guard has no bounds")
    elif relation == "nonzero":
        if lower != 0 or upper is not None:
            raise ValueError("A nonzero guard compares with zero")
        valid &= values != 0
    elif relation in {"open", "closed"}:
        if lower is None and upper is None:
            raise ValueError("An interval guard needs a bound")
        if lower is not None and upper is not None and (lower > upper or (relation == "open" and lower == upper)):
            raise ValueError("An interval guard needs ordered nonempty bounds")
        if lower is not None:
            valid &= values > lower if relation == "open" else values >= lower
        if upper is not None:
            valid &= values < upper if relation == "open" else values <= upper
    else:
        raise ValueError("Unknown stored operand guard")
    return valid

ARITY = {"add": 2, "sub": 2, "mul": 2, "div": 2, "neg": 1, "pow_int": 2, "sqrt": 1, "log": 1, "exp": 1, "abs": 1}
ARITY.update(sin=1, cos=1, tanh=1, sinh=1, cosh=1)
UNARY_FUNCTIONS = {
    "neg": np.negative,
    "sqrt": np.sqrt,
    "log": np.log,
    "exp": np.exp,
    "abs": np.abs,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "asin": np.arcsin,
    "acos": np.arccos,
    "atan": np.arctan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "asinh": np.arcsinh,
    "acosh": np.arccosh,
    "atanh": np.arctanh,
}
ARITY.update({name: 1 for name in UNARY_FUNCTIONS}, pow=2, rootn=2)
