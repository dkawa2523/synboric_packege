"""Extend bounded native degree families and gate source size before fitting."""

import copy
import inspect
import itertools
from contextlib import contextmanager
from math import comb
from numbers import Integral


def bounded_monomials(n_input, degree, degrees_specific):
    """Pinned ParFam product order, omitting prefixes that cannot meet degree."""
    # The pinned function ignores n_input. Its output denominator can include
    # an exponent cap for each hidden function without increasing n_input.
    ranges = [range(cap + 1) for cap in degrees_specific]
    if not isinstance(degree, Integral):
        return [powers for powers in itertools.product(*ranges) if sum(powers) <= degree]
    caps = [values.stop - 1 for values in ranges]
    if degree < 0 or any(cap < 0 for cap in caps):
        return []
    result = []
    powers = [0] * len(caps)
    remaining = int(degree)
    reverse_order = range(len(caps) - 1, -1, -1)
    while True:
        result.append(tuple(powers))
        for index in reverse_order:
            if remaining and powers[index] < caps[index]:
                powers[index] += 1
                remaining -= 1
                break
            remaining += powers[index]
            powers[index] = 0
        else:
            return result


@contextmanager
def monomial_enumeration(model):
    """Keep native model construction, changing only exhaustive tuple traversal."""
    original = vars(model).get("list_monomials")
    if not isinstance(original, staticmethod) or list(inspect.signature(model.list_monomials).parameters) != [
        "n_input", "degree", "degrees_specific",
    ]:
        raise ValueError("Unsupported pinned ParFam monomial enumeration signature")
    model.list_monomials = staticmethod(bounded_monomials)
    try:
        yield
    finally:
        model.list_monomials = original


def sparse_polynomial_options(options, mode, degree, n_input, has_template):
    if "sparse_polynomial" not in options:
        return None
    spec = options["sparse_polynomial"]
    required = {"max_nonlinear_terms", "max_families"}
    if (not isinstance(spec, dict) or not required <= spec.keys()
            or spec.keys() - required - {"max_affine_terms", "include_intercept"}
            or any(type(spec[key]) is not int or spec[key] < 1 for key in required)):
        raise ValueError("ParFam sparse_polynomial requires positive integers max_nonlinear_terms and max_families")
    max_affine = spec.get("max_affine_terms", n_input)
    if type(max_affine) is not int or not 0 <= max_affine <= n_input:
        raise ValueError("ParFam sparse_polynomial max_affine_terms must lie between 0 and the native input count")
    if type(spec.get("include_intercept", True)) is not bool:
        raise ValueError("ParFam sparse_polynomial include_intercept must be boolean")
    if mode != "up_to" or degree < 2 or has_template:
        raise ValueError("ParFam sparse_polynomial requires up_to, degree >= 2, and no equation template")
    terms = [comb(n_input + order, order) - n_input - 1 for order in range(2, degree + 1)]
    maximum = spec["max_nonlinear_terms"]
    if maximum > terms[-1]:
        raise ValueError("ParFam sparse_polynomial max_nonlinear_terms exceeds all available nonlinear monomials")
    affine_sizes, nonlinear_sizes, intercept = sparse_support_sizes(spec, n_input)
    affine_count = sum(comb(n_input, size) for size in affine_sizes)
    count = 0
    for size in nonlinear_sizes:
        count += affine_count * comb(terms[-1], size)
        if intercept and n_input in affine_sizes and size in [0, *terms]:
            count -= 1  # The configured grid already includes this full support.
        if not intercept and 0 in affine_sizes and size == 0:
            count -= 1  # An empty support has no native coefficients.
        if count > spec["max_families"]:
            raise ValueError(f"ParFam sparse_polynomial exceeds max_families={spec['max_families']} before source-size filtering")
    if not count:
        raise ValueError("ParFam sparse_polynomial would only repeat the configured dense polynomial families")
    return dict(spec)


def sparse_support_sizes(spec, n_input):
    affine = range(spec["max_affine_terms"] + 1) if "max_affine_terms" in spec else (n_input,)
    intercept = spec.get("include_intercept", True)
    minimum = 0 if "max_affine_terms" in spec or not intercept else 1
    return affine, range(minimum, spec["max_nonlinear_terms"] + 1), intercept


def sparse_polynomial_families(families, degree, n_input, spec, repetitions):
    parent = next((parameters for parameters, _ in families
                   if not parameters["functions"] and not parameters["degree_output_denominator"]
                   and not parameters["degree_input_denominator"] and parameters["degree_output_polynomials"] == degree), None)
    if parent is None or parent["maximal_potence"] < degree:
        raise ValueError("Pinned ParFam polynomial topology does not cover the configured sparse monomials")
    zero = (0,) * n_input
    affine = [tuple(int(i == j) for i in range(n_input)) for j in range(n_input)]
    nonlinear = [tuple(indices.count(i) for i in range(n_input))
                 for order in range(2, degree + 1)
                 for indices in itertools.combinations_with_replacement(range(n_input), order)]
    result = []
    affine_sizes, nonlinear_sizes, intercept = sparse_support_sizes(spec, n_input)
    fixed = (zero,) if intercept else ()
    for size in nonlinear_sizes:
        for terms in itertools.combinations(nonlinear, size):
            highest_degree = max((sum(term) for term in terms), default=1)
            full_order = size == comb(n_input + highest_degree, highest_degree) - n_input - 1
            for affine_size in affine_sizes:
                if full_order and intercept and affine_size == n_input:
                    continue
                for affine_terms in itertools.combinations(affine, affine_size):
                    support = sorted((*fixed, *affine_terms, *terms))
                    if support:
                        result.append(({
                            **parent,
                            "degree_output_polynomials": highest_degree,
                            "output_monomial_support": support,
                        }, "sparse_polynomial_extension"))
    return result * repetitions


def restrict_polynomial(model, support):
    """Restrict the pinned model before it prepares features or sizes coefficients."""
    if model.functions or model.degree_input_denominator or model.degree_output_denominator:
        raise ValueError("ParFam sparse support requires an ordinary polynomial model")
    requested = set(support)
    powers = [term for term in model.monomial_list_output_numerator if term in requested]
    if powers != support:
        raise ValueError("Pinned ParFam monomial list does not match its configured sparse support")
    model.monomial_list_output_numerator = powers
    model.n_coefficients_last_layer_numerator = len(powers)
    model.n_coefficients_last_layer = len(powers)
    return model


def family_parameters(parameters):
    """Data-only identity of a pinned native family, including its function set."""
    return {
        key: [getattr(value, "__name__", str(value)) for value in values]
        if key in {"functions", "function_names"} else copy.deepcopy(values)
        for key, values in parameters.items()
    }


def started_family(audit, parameters):
    """Associate the actual fit with one admitted occurrence, not an inferred degree."""
    identity = family_parameters(parameters)
    # Pinned model_parameter_search adds this enforced adapter flag after the
    # size gate. It does not change family topology; retain the actual fit flag.
    before_runtime_flag = {key: value for key, value in identity.items()
                           if key != "stabilize_denominator" or value is not False}
    record = next((row for row in audit if row["included"] and row["fit_status"] == "not_started"
                   and row["parameters"] in (identity, before_runtime_flag)), None)
    if record is None:
        raise ValueError("ParFam fitted family is missing from its source-size gate")
    record["fit_status"] = "started"
    record["parameters"] = identity
    return record


def polynomial_cost(powers, features):
    if not powers:
        return 1
    return (
        2 * len(powers)
        - 1
        + sum(sum(int(exponent) * (1 + features[i]) for i, exponent in enumerate(term)) for term in powers)
    )


def dense_polynomial_cost(degree, features):
    """Cost of a complete polynomial in the same expanded coefficient-and-product AST."""
    n = len(features)
    monomials = comb(n + degree, degree)
    exponent_count = comb(n + degree, degree - 1) if degree else 0
    return 2 * monomials - 1 + exponent_count * sum(1 + cost for cost in features)


def family_cost(model, variable_costs, target_overhead=0):
    if len(variable_costs) != model.n_input:
        raise ValueError("ParFam variable complexity mapping mismatch")
    x = list(variable_costs)
    hidden = x[:]
    for _ in range(len(model.function_names) * model.width):
        argument = polynomial_cost(model.monomial_list_input_numerator, x)
        if model.degree_input_denominator:
            argument += 1 + polynomial_cost(model.monomial_list_input_denominator, x)
        hidden.append(1 + argument)
    result = polynomial_cost(model.monomial_list_output_numerator, hidden)
    if model.degree_output_denominator:
        result += 1 + polynomial_cost(model.monomial_list_output_denominator, hidden)
    return result + target_overhead


def lower_degree_families(parameters, mode, repetitions):
    """Append missing lower-degree topologies; never collapse native repetitions.

    Function sets, width, function-specific powers, enforce_function and maximal
    potence are unchanged. This is a finite degree-grid extension, not all formulas.
    Fixed-family mode No remains exact. Existing native order is retained first.
    """
    if mode == "No":
        return [(p, "native") for p in parameters]
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("ParFam repetitions must be a positive integer")
    if len(parameters) % repetitions:
        raise ValueError("Unexpected pinned ParFam repetition layout")
    base = parameters[: len(parameters) // repetitions]
    if parameters != base * repetitions:
        raise ValueError("Unexpected pinned ParFam repetition order")

    def key(value):
        if isinstance(value, dict):
            return tuple((k, key(v)) for k, v in sorted(value.items()))
        if isinstance(value, (list, tuple)):
            return tuple(key(v) for v in value)
        return value

    seen = {key(p) for p in base}
    extra = []
    fields = (
        "degree_input_polynomials",
        "degree_output_polynomials",
        "degree_input_denominator",
        "degree_output_denominator",
    )
    for parent in base:
        ranges = []
        for field in fields:
            maximum = parent[field]
            if type(maximum) is not int or maximum < 0:
                raise ValueError("Unsupported ParFam degree specification")
            # Positive numerator degrees match the pinned native search domain.
            minimum = 1 if field.endswith("polynomials") and maximum else 0
            ranges.append(range(minimum, maximum + 1))
        for degrees in itertools.product(*ranges):
            child = copy.deepcopy(parent)
            child.update(zip(fields, degrees, strict=True))
            identity = key(child)
            if identity not in seen:
                seen.add(identity)
                extra.append(child)
    return [(p, "native") for p in parameters] + [(p, "lower_degree_extension") for p in extra] * repetitions


@contextmanager
def family_budget(native_train, max_nodes, variable_costs, target_overhead, *, audit, sparse=None,
                  degree=None, ordinary=False, max_family_fits=None):
    """Isolated-worker scoped hook; preserve enumeration order/repetitions."""
    if type(max_nodes) is not int or max_nodes < 1:
        raise ValueError("max_nodes must be a positive integer")
    original = native_train.get_model_parameter_list
    setup = native_train.setup_model
    signature = inspect.signature(original)
    if list(signature.parameters) != ["model_parameters_max", "config", "training_parameters", "x", "y"]:
        raise ValueError("Unsupported pinned ParFam family enumeration signature")

    def setup_with_support(model_parameters, n_input, device, model):
        result = setup(model_parameters, n_input, device, model)
        support = model_parameters.get("output_monomial_support")
        return result if support is None else restrict_polynomial(result, support)

    def bounded(*args, **kwargs):
        bound = signature.bind(*args, **kwargs).arguments
        training = bound["training_parameters"]
        mode = bound["config"]["META"]["model_parameter_search"]
        if (
            training["model"] != "ParFamTorch"
            or training["normalization"]
            or mode not in {"No", "Complete", "Max"}
            or training["parallel"]
        ):
            raise ValueError("Unsupported native ParFam complexity pathway")
        n_input = bound["x"].shape[1]
        families = lower_degree_families(original(*args, **kwargs), mode, training["repetitions"])
        if sparse is not None:
            families += sparse_polynomial_families(families, degree, n_input, sparse,
                                                  training["repetitions"])
        retained = []
        for parameters, origin in families:
            details = {}
            support = parameters.get("output_monomial_support")
            if support is not None:
                count = polynomial_cost(support, variable_costs) + target_overhead
            elif (
                ordinary and not parameters["functions"] and not parameters.get("enforce_function")
                and not parameters["degree_output_denominator"]
                and parameters["maximal_potence"] >= parameters["degree_output_polynomials"]
            ):
                count = dense_polynomial_cost(parameters["degree_output_polynomials"], variable_costs) + target_overhead
            else:
                model = setup(copy.deepcopy(parameters), n_input, "cpu", "ParFamTorch")
                if hasattr(model, "source_complexity"):
                    count = (model.source_complexity(max_nodes, details=details)
                             if "details" in inspect.signature(model.source_complexity).parameters
                             else model.source_complexity(max_nodes))
                else:
                    count = family_cost(model, variable_costs, target_overhead)
            included = count <= max_nodes
            scheduled = included and (max_family_fits is None or len(retained) < max_family_fits)
            fit_status = "excluded_before_fit"
            if included:
                fit_status = "not_started" if scheduled else "outside_family_fit_limit"
            audit.append(
                {
                    "nodes": details.get("nodes", count),
                    "node_count_kind": "expanded_source_ast" if details.get("nodes", count) is not None else "not_computed",
                    "exclusion_reason": details.get("exclusion_reason", "source_node_limit" if count > max_nodes else None),
                    **{key: value for key, value in details.items() if key != "nodes"},
                    "included": included,
                    "parameters": family_parameters(parameters),
                    "fit_status": fit_status,
                    "origin": origin,
                    "degrees": {
                        k: parameters[k]
                        for k in (
                            "degree_input_polynomials",
                            "degree_output_polynomials",
                            "degree_input_denominator",
                            "degree_output_denominator",
                        )
                    },
                }
            )
            if scheduled:
                retained.append(parameters)
        if not retained:
            raise ValueError("No configured ParFam family fits max_nodes before coefficient fitting")
        return retained

    if sparse is not None:
        import parfam.parfamwrapper as wrapper

        if wrapper.setup_model is not setup:
            raise ValueError("Pinned ParFam wrapper has an unexpected model reconstruction function")
        native_train.setup_model = wrapper.setup_model = setup_with_support
    native_train.get_model_parameter_list = bounded
    try:
        yield
    finally:
        native_train.get_model_parameter_list = original
        if sparse is not None:
            native_train.setup_model = wrapper.setup_model = setup
