"""Compile shared finite-point constraints into the native PySR objective.

This changes native candidate scoring/selection and constant optimization, not only export.
Proposed intermediate structures may exceed slot limits; their native loss is infinite.
The declared finite stencils are not analytic derivatives or global guarantees.
"""

import json
import math
from pathlib import Path

from ..response_arithmetic import exact_value_bounds
from ..response_search import compile_response_constraints, response_bounds, response_enforcement, scientific_points
from ..units import _read_coefficient


def _number(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("PySR objective constants must be finite")
    return repr(value)


def _native_bounds(value):
    if value is None:
        return "nothing"
    low, high = exact_value_bounds(value)
    return "(" + ", ".join(f'big"{part.numerator}" // big"{part.denominator}"' for part in (low, high)) + ")"


def template_size_expression(template, variable_costs):
    """Compile the expanded known skeleton; each shared-slot call is charged."""
    slots = {name: f"slot{i}" for i, name in enumerate(template["slots"])}
    def count(node, active=()):
        if "ref" in node:
            key = ("component", node["ref"])
            if key in active:
                raise ValueError("Cyclic template size component")
            return count(template["components"][node["ref"]]["ast"], (*active, key))
        if "param" in node:
            name = node["param"]
            parameter = template.get("parameters", {})[name]
            if "derived_from" in parameter:
                key = ("parameter", name)
                if key in active:
                    raise ValueError("Cyclic template size parameter")
                return count(parameter["derived_from"], (*active, key))
            return "1"
        if "var" in node:
            return str(variable_costs[node["var"]])
        if "const" in node:
            return "1"
        children = [count(child, active) for child in node["args"]]
        if "slot" in node:
            native = slots[node["slot"]]
            return f"slot_size(SymbolicRegression.get_tree(SymbolicRegression.get_contents(tree).{native}), [{', '.join(children)}])"
        return "(1 + " + " + ".join(children) + ")"
    return count(template["ast"])


def _slot_operator_gates(slots, operators):
    from .pysr import native_operator_lists

    binary, unary = native_operator_lists(operators)
    gates = []
    for i, slot in enumerate(slots.values()):
        allowed = slot["allowed_operators"]
        if set(allowed) == set(operators):
            continue
        allowed_binary, allowed_unary = native_operator_lists(allowed)
        binary_indices = tuple(j for j, name in enumerate(binary, 1) if name in allowed_binary)
        unary_indices = tuple(j for j, name in enumerate(unary, 1) if name in allowed_unary)
        gates.append(f"    slot_operators(slot_tree{i}, {unary_indices}, {binary_indices}) || return L(Inf)")
    if not gates:
        return []
    return [
        "    function slot_operators(node, unary, binary)",
        "        node.degree == 0 && return true",
        "        allowed = node.degree == 1 ? unary : binary",
        "        Int(node.op) in allowed || return false",
        "        return slot_operators(node.l, unary, binary) && (node.degree == 1 || slot_operators(node.r, unary, binary))",
        "    end",
        *gates,
    ]


def native_response_objective(request, *, variable_costs=None, output_cost=0):
    """Return native options and evidence, without importing PySR/Julia."""
    from ml_platform_symbolic.engines.pysr import capabilities, unit_profile
    _, _, units = unit_profile(request)
    enforcement = response_enforcement(request.limits, capabilities())
    hard = enforcement["effective"] == "hard"
    if hard and "constraint_weight" in request.options:
        raise ValueError("constraint_weight applies only to soft response enforcement")
    weight = request.options.get("constraint_weight", 1.0)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
        raise ValueError("constraint_weight must be positive and finite")
    objective = request.options.get("objective")
    if objective not in {None, "mse"}:
        raise ValueError("PySR objective accepts only 'mse'; omit it to retain native defaults")
    mode = request.limits.get("response_mode", "search")
    has_points = bool(request.limits.get("probes") or request.limits.get("response_checks")
                      or request.limits.get("search_target_domain"))
    template = getattr(request, "equation_template", None)
    weighted = getattr(request, "weights", None) is not None
    scaled_objective = objective == "mse" or weighted or (mode == "search" and has_points)
    if not template and not scaled_objective:
        return {}, {"mode": mode, "search_response_constraints": False, "objective": "native"}
    compiled = (compile_response_constraints(request) if scaled_objective
                else {"points": [], "terms": [], "data_scale": 1.0})
    points, terms = (compiled["points"], compiled["terms"]) if mode == "search" else ([], [])
    hard_terms = [term for term in terms if hard or term["role"] != "response"]
    soft_terms = [term for term in terms if not hard and term["role"] == "response"]
    enclosed = any(term.get("lower") is not None or term.get("upper") is not None for term in terms)
    # A soft preference outside target support is legal and pays a penalty.
    # Only simultaneous hard conditions have to share a feasible interval.
    for group in (hard_terms, soft_terms):
        response_bounds({"terms": group})
    data_scale = compiled["data_scale"] if scaled_objective else 1.0
    # Compile/validate in the original coordinates first: coupled domains,
    # directional stencils and their Train-derived scales must not be projected.
    # Only the native input matrix follows the same column map as native fit.
    from .pysr import native_feature_indices

    feature_indices = native_feature_indices(request)
    domain = getattr(request, "domain", None)
    if points and domain is not None:
        if domain["columns"] != [v["column"] for v in request.variables]:
            raise ValueError("Response domain columns must match the full original input order")
    native_points = [[row[i] for i in feature_indices] for row in points]
    ordered_terms = [*hard_terms, *soft_terms]
    # Julia X uses features x samples. Retain duplicate projected points so
    # every original stencil index and coefficient keeps its exact meaning.
    matrix = ", ".join(_number(value) for row in native_points for value in row)
    source = []
    slot_units = units.get("slots", {})
    if slot_units or enclosed:
        # Construct canonical quantities once per objective, not per candidate.
        # A closure keeps simultaneous objectives independent of global names.
        source.append("let")
    if enclosed:
        precise = ", ".join(_native_bounds(row[i]) for row in scientific_points(compiled) for i in feature_indices)
        widths = ", ".join(_native_bounds(_read_coefficient(str(term.get("step", 1)))) for term in ordered_terms)
        limits = ", ".join("(" + ", ".join(
            _native_bounds(None if value is None else _read_coefficient(str(value)))
            for value in term.get("exact_bounds", (term["lower"], term["upper"]))
        ) + ")" for term in ordered_terms)
        source.extend([
            "    convert_probe_bounds(::Nothing, ::Type{S}) where {S} = nothing",
            "    function convert_probe_bounds((a, b), ::Type{S}) where {S}",
            "        low, high = S(a), S(b)",
            "        return (isfinite(low) && Rational{BigInt}(low) > a ? prevfloat(low) : low,",
            "                isfinite(high) && Rational{BigInt}(high) < b ? nextfloat(high) : high)",
            "    end",
            f"    precise_X = reshape([{precise}], {len(feature_indices)}, {len(points)})",
            f"    precise_widths = [{widths}]",
            f"    precise_limits = [{limits}]",
            "    float_X = map(a -> convert_probe_bounds(a, Float64), precise_X)",
            "    big_X = map(a -> convert_probe_bounds(a, BigFloat), precise_X)",
            "    float_widths = map(a -> convert_probe_bounds(a, Float64), precise_widths)",
            "    big_widths = map(a -> convert_probe_bounds(a, BigFloat), precise_widths)",
            "    float_limits = map(a -> map(b -> convert_probe_bounds(b, Float64), a), precise_limits)",
            "    big_limits = map(a -> map(b -> convert_probe_bounds(b, BigFloat), a), precise_limits)",
        ])
    if slot_units:
        for i, declaration in enumerate(slot_units.values()):
            source.append(
                f"    slot_unit_data{i} = SymbolicRegression.Dataset(ones(Float64, {len(declaration['X_units'])}, 1), "
                f"ones(Float64, 1); X_units={json.dumps(declaration['X_units'])}, "
                f"y_units={json.dumps(declaration['y_units'])})"
            )
    source.append("function constrained_loss(tree, dataset::Dataset{T,L}, options)::L where {T,L}")
    guard_gate = []
    if template:
        from ..equation_templates import check_fixed_template_guards, has_finite_template_guards
        from .pysr_template import native_guard_gate

        if has_finite_template_guards(template):
            guard_gate = native_guard_gate(template, request.variables)
            if guard_gate:
                check_fixed_template_guards(template, request.variables, request.X, points)
        # Match portable AST size, not native weighted complexity. square/cube
        # export as pow_int(base, exponent), including the exponent leaf.
        source.extend([
            "    function slot_size(node, argument_sizes)",
            "        if node.degree == 0",
            "            node.constant && return 1",
            "            index = Int(node.feature)",
            "            return checkbounds(Bool, argument_sizes, index) ? argument_sizes[index] : Inf",
            "        end",
            "        n = 1 + slot_size(node.l, argument_sizes)",
            "        if node.degree == 2",
            "            n += slot_size(node.r, argument_sizes)",
            "        elseif nameof(options.operators.unaops[Int(node.op)]) in (:square, :cube)",
            "            n += 1",
            "        end",
            "        return n",
            "    end",
        ])
        for i, slot in enumerate(template["slots"].values()):
            source.extend([
                f"    slot_tree{i} = SymbolicRegression.get_tree(SymbolicRegression.get_contents(tree).slot{i})",
                f"    slot_size(slot_tree{i}, ones(Int, {len(slot['arguments'])})) > {int(slot['max_nodes'])} && return L(Inf)",
            ])
        if template["slots"]:
            source.extend(_slot_operator_gates(template["slots"], request.operators))
    if template and "max_nodes" in request.limits:
        costs = variable_costs or {v["id"]: 1 for v in request.variables}
        size = template_size_expression(template, costs)
        source.append(f"    ({size}) + {int(output_cost)} > {int(request.limits['max_nodes'])} && return L(Inf)")
    if units["native_units"]:
        if slot_units:
            source.append("    unit_violation = false")
            for i in range(len(slot_units)):
                source.append(
                    "    unit_violation |= SymbolicRegression.DimensionalAnalysisModule.violates_dimensional_constraints("
                    f"slot_tree{i}, slot_unit_data{i}.X_units, slot_unit_data{i}.y_units, "
                    f"view(slot_unit_data{i}.X, :, 1), options)"
                )
        else:
            source.append("    unit_violation = SymbolicRegression.DimensionalAnalysisModule.violates_dimensional_constraints(tree, dataset, options)")
        if units["mode"] == "hard":
            source.append("    unit_violation && return L(Inf)")
    if guard_gate:
        source.extend(guard_gate)
        source.append("    template_guards_hold(tree, dataset.X) || return L(Inf)")
    errors = f"(prediction .- dataset.y) ./ T({_number(data_scale)})"
    data_loss = (f"sum(dataset.weights .* abs2.({errors})) / sum(dataset.weights)" if weighted else
                 f"sum(abs2, {errors}) / length(dataset.y)")
    source.extend([
        "    prediction, complete = eval_tree_array(tree, dataset.X, options.operators)",
        "    (!complete || !all(isfinite, prediction)) && return L(Inf)",
        f"    data_loss = {data_loss}",
        "    penalty = zero(L)",
    ])
    if points:
        source.append(f"    probe_X = reshape(T[{matrix}], {len(feature_indices)}, {len(points)})")
        if guard_gate:
            source.append("    template_guards_hold(tree, probe_X) || return L(Inf)")
        source.extend([
            "    probe_y, probe_complete = eval_tree_array(tree, probe_X, options.operators)",
            "    (!probe_complete || !all(isfinite, probe_y)) && return L(Inf)",
        ])
    if enclosed:
        source.append(Path(__file__).with_name("pysr_response.jl").read_text(encoding="utf-8").rstrip())
        source.extend([
            "    physical_tree = try",
            "        SymbolicRegression.get_tree(tree)",
            "    catch err",
            "        (err isa ArgumentError || err isa BoundsError) || rethrow()",
            "        return L(Inf)",
            "    end",
        ])
    for term_index, term in enumerate(ordered_terms, 1):
        samples = [f"probe_y[{i + 1}]" for i in term["indices"]]
        bounded = term.get("lower") is not None or term.get("upper") is not None
        if bounded and ("order" in term or term.get("coefficients") == [1.]):
            indices = ", ".join(str(index + 1) for index in term["indices"]) + ","
            source.extend([
                f"    certified, excess = probe_stencil(physical_tree, ({indices}), {term.get('order', 0)}, "
                f"{term_index})",
                "    excess === nothing && return L(Inf)",
            ])
            if hard or term["role"] != "response":
                source.append("    certified || return L(Inf)")
                if "order" not in term:
                    sample, = samples
                    if term["lower"] is not None:
                        source.append(f"    {sample} < {_number(term['lower'])} && return L(Inf)")
                    if term["upper"] is not None:
                        source.append(f"    {sample} > {_number(term['upper'])} && return L(Inf)")
            else:
                source.append(f"    penalty += abs2(T(excess / {_number(term['scale'])}))")
            continue
        else:
            linear = " + ".join(
                f"T({_number(c)}) * {sample}"
                for sample, c in zip(samples, term["coefficients"], strict=True)
            )
        source.extend([f"    response = {linear}", "    isfinite(response) || return L(Inf)"])
        if hard or term["role"] != "response":
            if term.get("lower") is not None:
                source.append(f"    response < T({_number(term['lower'])}) && return L(Inf)")
            if term.get("upper") is not None:
                source.append(f"    response > T({_number(term['upper'])}) && return L(Inf)")
            continue
        violations = ["zero(T)"]
        if term.get("lower") is not None:
            violations.append(f"T({_number(term['lower'])}) - response")
        if term.get("upper") is not None:
            violations.append(f"response - T({_number(term['upper'])})")
        source.append(
            f"    penalty += abs2(max({', '.join(violations)}) / T({_number(term['scale'])}))"
        )
    if units["native_units"] and units["mode"] == "soft":
        source.append(f"    data_loss += unit_violation ? L({_number(units['penalty'])}) : zero(L)")
    source.extend([
        f"    return L(data_loss + T({_number(weight)}) * penalty / {max(len(soft_terms), 1)})",
        "end",
    ])
    if slot_units or enclosed:
        source.append("end")
    key = "loss_function_expression" if template is not None else "loss_function"
    return {key: "\n".join(source)}, {
        "mode": mode,
        "search_response_constraints": bool(points),
        "objective": "train_equal_group_scaled_mse" if weighted else "train_scaled_mse" if scaled_objective else "native_mse",
        "slot_max_nodes": {name: slot["max_nodes"] for name, slot in template["slots"].items()} if template else {},
        "slot_allowed_operators": {name: slot["allowed_operators"] for name, slot in template["slots"].items()} if template else {},
        "slot_operator_enforcement": "native loss gate before full prediction" if template else None,
        "slot_size_enforcement": "native full-expression loss gate; portable AST node count includes exponent literals and out-of-arity proposals receive infinite loss" if template else None,
        **({"template_guards": {"enforcement": "hard", "stage": "native objective and constant optimization",
                               "scope": "Outer operands and each affected slot call on all Train rows and finite response points included in search",
                               "train_rows": len(request.X), "probe_points": len(points)}} if guard_gate else {}),
        "method": "native objective during structure search and constant optimization",
        "template_total_size_gate": bool(template and "max_nodes" in request.limits),
        "source_variable_costs": variable_costs, "source_output_cost": output_cost,
        "weight": None if hard else weight,
        "response_enforcement": enforcement,
        "unit_search": units,
        "points": points,
        "native_points": native_points,
        "native_variable_ids": [request.variables[i]["id"] for i in feature_indices],
        "terms": terms,
        "data_scale": data_scale,
        **({"response_arithmetic": "outward intervals of the actual native tree; exact rational fallback on algebraic thresholds"}
           if enclosed else {}),
        "scope": "declared finite points and finite-step responses; not a global guarantee",
    }
