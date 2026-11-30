"""Pinned PySR template lowering and lossless native slot extraction.

Only generated identifiers/operator syntax reach Julia. Outer structure is fixed
in native search; slot identity and native constants survive portable composition.
"""

import math

from ..expressions import inspect_equation

OUTER_BINARY = {"add": "+", "sub": "-", "mul": "*", "div": "/", "pow": "^", "pow_int": "^"}
OUTER_UNARY = {"sqrt", "log", "exp", "abs", "sin", "cos", "tanh", "sinh", "cosh"}


def _template_names(template, variables):
    free_parameters = {
        name: f"parameter{i}"
        for i, (name, p) in enumerate(template.get("parameters", {}).items())
        if p.get("trainable", False) and "derived_from" not in p and not p.get("tied_to")
    }
    return ({name: f"slot{i}" for i, name in enumerate(template["slots"])},
            {v["id"]: f"input{i}" for i, v in enumerate(variables)}, free_parameters)


def _template_renderer(template, slot_names, variable_names, free, *, guard=False):
    parameters = template.get("parameters", {})

    def scalar(value):
        # Preserve strict-real validity even for coefficient-only operands.
        return f"guard_argument({value}, input0)" if guard else value

    def render(node, active=frozenset()):
        if "const" in node:
            value = float(node["const"])
            if not math.isfinite(value):
                raise ValueError("Nonfinite template literal")
            return scalar(repr(value))
        if "var" in node:
            return variable_names[node["var"]]
        if "ref" in node:
            key = ("ref", node["ref"])
            if key in active:
                raise ValueError("Cyclic template component")
            return render(template["components"][node["ref"]]["ast"], active | {key})
        if "param" in node:
            name = node["param"]
            key = ("param", name)
            if key in active:
                raise ValueError("Cyclic template parameter")
            parameter = parameters[name]
            if "derived_from" in parameter:
                return render(parameter["derived_from"], active | {key})
            if parameter.get("tied_to"):
                source = render({"param": parameter["tied_to"]}, active | {key})
                scale, offset = parameter.get("scale", 1.0), parameter.get("offset", 0.0)
                return f"(({float(scale)!r} * {source}) + {float(offset)!r})"
            return scalar(f"{free[name]}[1]" if name in free else repr(float(parameter["value"])))
        args = [render(arg, active) for arg in node["args"]]
        if "slot" in node:
            return f"{slot_names[node['slot']]}({', '.join(args)})"
        op = node["op"]
        if guard and op == "pow_int":
            args[1] = repr(float(node["args"][1]["const"]))
        if op in OUTER_BINARY:
            return f"({args[0]} {OUTER_BINARY[op]} {args[1]})"
        if op == "neg":
            return f"(-{args[0]})"
        if op in OUTER_UNARY:
            return f"{op}({args[0]})"
        raise NotImplementedError(f"PySR template outer operator is unsupported: {op}")

    return render


def template_specification(template, variables, operators, *, parameter_initialization=None):
    """Lower validated data to a native spec; fail before search on unsupported intent."""
    slots = template["slots"]
    if not slots:
        raise NotImplementedError("PySR templates require unknown slots; use known_form for complete formulas")
    slot_names, variable_names, free = _template_names(template, variables)
    parameters = template.get("parameters", {})
    bounds = {
        native: tuple(parameters[name].get("bounds", (None, None)))
        for name, native in free.items()
        if any(bound is not None for bound in parameters[name].get("bounds", (None, None)))
    }
    if bounds and parameter_initialization == "native":
        raise NotImplementedError("PySR bounded outer parameters require declared initial values; omit native sampling")
    if any(low is not None and low == high for low, high in bounds.values()):
        raise NotImplementedError("PySR equal outer bounds specify a fixed coefficient; declare trainable: false")
    for name, slot in slots.items():
        if set(slot.get("allowed_operators", operators)) - set(operators):
            raise NotImplementedError(f"PySR slot {name}'s allowed_operators must be a subset of native search operators")

    render = _template_renderer(template, slot_names, variable_names, free)
    spec = {
        "combine": render(template["ast"]),
        "expressions": list(slot_names.values()),
        "variable_names": list(variable_names.values()),
        "parameters": {name: 1 for name in free.values()} or None,
    }
    if free and parameter_initialization is None:
        initial_values = {native_name: float(parameters[name]["value"]) for name, native_name in free.items()}
        if not all(math.isfinite(value) for value in initial_values.values()):
            raise ValueError("Nonfinite PySR template parameter initial value")
        for native, (low, high) in bounds.items():
            value = initial_values[native]
            if ((low is not None and (not math.isfinite(low) or value < low))
                    or (high is not None and (not math.isfinite(high) or value > high))):
                raise ValueError("PySR template parameter initial value must lie within finite declared bounds")
        spec["initial_values"] = initial_values
    if bounds:
        spec["parameter_bounds"] = bounds
    return spec, {"slots": slot_names, "parameters": free}


def native_guard_gate(template, variables):
    """Generated Julia checks for the same per-call operands stored in the portable formula."""
    from ..equation_templates import template_guards

    guards = [guard for guard in template_guards(template) if guard["relation"] != "quantity"]
    if not guards:
        return []
    slots, inputs, parameters = _template_names(template, variables)
    render = _template_renderer(template, slots, inputs, parameters, guard=True)
    source = [
        "    function guard_argument(value::Real, reference)",
        "        data = fill(value, length(reference.x))",
        "        return SymbolicRegression.ValidVector(data, isfinite(value))",
        "    end",
        "    guard_matches(value::SymbolicRegression.ValidVector, matches) = value.valid && all(x -> isfinite(x) && matches(x), value.x)",
        "    function template_guards_hold(tree, X)",
        f"        (; {', '.join(slots.values())},) = SymbolicRegression.get_contents(tree)",
        f"        ({', '.join(inputs.values())},) = map(x -> SymbolicRegression.ValidVector(copy(x), true), eachrow(X))",
    ]
    source.extend(f"        {name} = SymbolicRegression.get_metadata(tree).parameters.{name}" for name in parameters.values())
    for guard in guards:
        relation = guard["relation"]
        predicates = {"nonzero": ["x != 0"], "finite": []}.get(relation)
        if predicates is None:
            lower_op, upper_op = (">", "<") if relation == "open" else (">=", "<=")
            predicates = [f"x {op} {float(guard[key])!r}" for key, op in (("lower", lower_op), ("upper", upper_op))
                          if guard.get(key) is not None]
        source.append(f"        guard_matches({render(guard['expression'])}, x -> {' && '.join(predicates) or 'true'}) || return false")
    source.extend(["        return true", "    end"])
    return source


def export_slot_tree(tree, arguments, operator_names, *, output_unit=None):
    """Read actual Node values, never rounded equations or algebraic simplifications."""
    parameters = {}

    def visit(node, depth=0):
        if depth > 128:
            raise ValueError("Native slot tree exceeds export depth")
        degree = int(node.degree)
        if degree == 0:
            if bool(node.constant):
                name = f"c{len(parameters)}"
                value = float(node.val)
                if not math.isfinite(value):
                    raise ValueError("Native slot contains nonfinite constant")
                parameters[name] = {
                    "value": value,
                    "trainable": True,
                    "bounds": [None, None],
                    "unit": None,
                    "origin": "pysr_native_template_constant_node",
                }
                if output_unit == "1" and all(arg.get("unit") == "1" for arg in arguments):
                    parameters[name]["unit"] = "1"
                    parameters[name]["unit_origin"] = "declared_dimensionless_template_slot_convention"
                return {"param": name}
            feature = int(node.feature) - 1
            if not 0 <= feature < len(arguments):
                raise ValueError("Native slot feature exceeds formal arity")
            return {"var": arguments[feature]["name"]}
        if degree not in {1, 2}:
            raise ValueError("Unsupported native slot node arity")
        index = int(node.op) - 1
        names = operator_names[degree]
        if not 0 <= index < len(names):
            raise ValueError("Native slot operator index is out of range")
        name = names[index]
        children = [visit(node.l, depth + 1)]
        if degree == 2:
            children.append(visit(node.r, depth + 1))
        if name in {"square", "cube"}:
            return {"op": "pow_int", "args": [children[0], {"const": 2 if name == "square" else 3}]}
        inverse = {"+": "add", "-": "sub", "*": "mul", "/": "div", "^": "pow"}
        canonical = inverse.get(name, name)
        return {"op": canonical, "args": children}

    equation = {"schema_version": 3, "ast": visit(tree), "parameters": parameters}
    inspect_equation(equation, [{"id": arg["name"]} for arg in arguments])
    return equation


def export_template(expression, template, mapping, operator_names, *, variables=None, target=None,
                    dimensionless_constants_only=False):
    """Compose extracted slot bodies once per identity, preserving repeated-call ties."""
    from pysr.julia_import import jl

    from ..equation_templates import instantiate_template, slot_schema
    from ..parameters import infer_coefficient_units

    slots, unit_evidence = {}, {}
    for name, native_name in mapping["slots"].items():
        native_slot = getattr(expression.trees, native_name)
        tree = jl.SymbolicRegression.get_tree(native_slot)
        slots[name] = export_slot_tree(
            tree,
            template["slots"][name]["arguments"],
            operator_names,
            output_unit=template["slots"][name]["unit"],
        )
        if dimensionless_constants_only:
            for parameter in slots[name]["parameters"].values():
                parameter.update(unit="1", unit_origin="native_dimensionless_constant_assumption")
        formal, slot_target = slot_schema(template["slots"][name])
        evidence = infer_coefficient_units(slots[name], formal, slot_target)
        unit_evidence[name] = evidence
        if evidence.get("units"):
            for key, label in evidence["units"].items():
                slots[name]["parameters"][key].update(unit=label, unit_origin=evidence["basis"])
    values = {
        name: float(list(getattr(expression.metadata.parameters, native_name))[0])
        for name, native_name in mapping["parameters"].items()
    }
    equation, evidence = instantiate_template(template, slots, values, variables=variables, target=target)
    evidence["coefficient_unit_inference"] = unit_evidence
    return equation, evidence
