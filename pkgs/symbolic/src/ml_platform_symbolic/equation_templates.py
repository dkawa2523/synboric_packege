"""Compile declared scalar structure; names do not establish causal attribution."""

import json
import math
from copy import deepcopy

from .constraints import declared_quantity_kind, dimensions
from .coordinates import validate_quantity_kinds
from .expression_graph import MAX_DEPTH, MAX_EXPANDED_NODES, expanded_equation
from .expressions import equation_text, evaluate, inspect_equation
from .operators import ARITY, guard_mask
from .units import quantity_role, require_canonical

LIMITATION = "Named components describe this declared representation, not unique identification or causal effects."


def _equation(ast, parameters):
    return {"schema_version": 3, "ast": ast, "parameters": deepcopy(parameters)}


def _unit(record):
    if "unit" not in record or not isinstance(record["unit"], (str, type(None))) or record["unit"] == "":
        raise ValueError("Template units must be explicit strings or null (unknown)")
    require_canonical(record["unit"])
    quantity_role(record)
    if "quantity_kind" in record:
        validate_quantity_kinds({"quantity": record["quantity_kind"]}, ["quantity"], "Template quantity kind")


def slot_schema(slot):
    """Project the same declared argument/output quantities for every adapter."""
    def quantity(record):
        return {"unit": record["unit"], "coordinate_role": quantity_role(record),
                **({"quantity_kind": record["quantity_kind"]} if record.get("quantity_kind") is not None else {})}

    variables = [{"id": arg["name"], "column": arg["name"], **quantity(arg)} for arg in slot["arguments"]]
    target = quantity(slot)
    return variables, target


def has_finite_template_guards(template):
    return any(guard["relation"] != "quantity"
               for scope in (template, *template["slots"].values()) for guard in scope.get("guards", []))


def template_guards(template):
    """Bind declared slot guards at every call, using the same expression for native and saved equations."""
    guards = list(template.get("guards", []))
    slots = template["slots"]
    if not any(slot.get("guards") for slot in slots.values()):
        return guards

    def bind(node, arguments, output, depth=1):
        if not isinstance(node, dict):
            raise ValueError("Invalid slot guard expression")
        if depth > MAX_DEPTH:
            raise ValueError("Template guard calls exceed AST resources")
        if set(node) == {"output"} and node["output"] is True:
            return output
        if set(node) == {"var"} and node["var"] in arguments:
            return arguments[node["var"]]
        if set(node) == {"const"}:
            return node
        if set(node) == {"op", "args"} and isinstance(node["args"], list):
            return {**node, "args": [bind(arg, arguments, output, depth + 1) for arg in node["args"]]}
        raise ValueError("Slot guards use only their own formal arguments, output, literals and operators")

    operations = 0

    def visit(node, active=()):
        nonlocal operations
        operations += 1
        if not isinstance(node, dict) or len(active) > MAX_DEPTH or operations > MAX_EXPANDED_NODES:
            raise ValueError("Template guard calls exceed AST resources")
        if set(node) == {"ref"}:
            name = node["ref"]
            if name in active or name not in template["components"]:
                raise ValueError("Missing or cyclic template component")
            visit(template["components"][name]["ast"], (*active, name))
        if "slot" in node and node["slot"] in slots:
            slot = slots[node["slot"]]
            if slot.get("guards"):
                arguments = dict(zip([arg["name"] for arg in slot["arguments"]], node["args"], strict=True))
                for guard in slot["guards"]:
                    guards.append({**guard, "expression": bind(guard["expression"], arguments, node),
                                   "origin": guard.get("origin", f"template slot {node['slot']}")})
        for arg in node.get("args", []):
            visit(arg, (*active, None))

    for expression in [template["ast"], *(guard["expression"] for guard in tuple(guards))]:
        visit(expression)
    return guards


def _check_guard_bounds(guards):
    """Reject empty intersections for guards on the same declared operand."""
    bounds = {}
    for guard in guards:
        relation = guard["relation"]
        if relation in {"finite", "quantity"}:
            continue
        key = json.dumps(guard["expression"], sort_keys=True)
        lower, upper, excludes_zero = bounds.get(key, ((-math.inf, False), (math.inf, False), False))
        if relation == "nonzero":
            excludes_zero = True
        else:
            strict = relation == "open"
            if guard.get("lower") is not None:
                lower = max(lower, (guard["lower"], strict))
            if guard.get("upper") is not None:
                upper = min(upper, (guard["upper"], not strict))
        point_excluded = lower[1] or not upper[1] or (excludes_zero and lower[0] == 0)
        if lower[0] > upper[0] or (lower[0] == upper[0] and point_excluded):
            raise ValueError("Template guards have an empty intersection on the same operand")
        bounds[key] = lower, upper, excludes_zero


def check_fixed_template_guards(template, variables, train, probes):
    """Reject guards already violated irrespective of the candidate and its coefficients."""
    equation, *_ = _compile(template, {}, placeholders=True)
    parameters = equation["parameters"]
    unknown = set(parameters) - set(template["parameters"])
    unknown.update(name for name, parameter in parameters.items() if parameter["trainable"])
    for guard in equation.get("guards", []):
        if guard["relation"] == "quantity":
            continue
        operand = _equation(guard["expression"], parameters)
        if inspect_equation(operand, variables)["parameters"] & unknown:
            continue
        for name, points in (("Train rows", train), ("declared finite probe points", probes)):
            if len(points) and not guard_mask(evaluate(operand, points, variables), guard["relation"],
                                             guard.get("lower"), guard.get("upper")).all():
                raise ValueError(f"Fixed template guard cannot hold on required {name}")


def _kind_check(name, equation, variables, target):
    expected = target.get("quantity_kind")
    if expected is None:
        return []
    actual = declared_quantity_kind(equation, variables)
    if actual is None:
        status, reason = "unknown", f"Declared quantity kind {expected!r} cannot be established for this expression"
    elif actual != expected:
        status, reason = "fail", f"Quantity kinds differ: expected {expected!r}, received {actual!r}"
    else:
        status, reason = "pass", None
    return [{"name": name + ".quantity_kind", "status": status, "required": True, "reason": reason}]


def _names(mapping):
    if not isinstance(mapping, dict) or any(not isinstance(n, str) or not n.isidentifier() for n in mapping):
        raise ValueError("Template declaration names must be identifiers")


def _variables(ast):
    found = set()

    def visit(node):
        if "var" in node:
            found.add(node["var"])
        for child in node.get("args", []):
            visit(child)

    visit(ast)
    return [{"id": name, "column": name, "unit": None} for name in sorted(found)]


def _slot_parameter_name(slot, local, occupied):
    name = f"__slot_{slot}_{local}"
    while name in occupied:
        name += "_"
    return name


def _compile(template, slot_equations, parameter_values=None, *, placeholders=False):
    """One expansion path for validation, export and refit integrity checks."""
    parameters = deepcopy(template["parameters"])
    base = {n: p for n, p in parameters.items() if "derived_from" not in p}
    for name, value in (parameter_values or {}).items():
        if name not in base or not base[name]["trainable"]:
            raise ValueError(f"Only independent template parameters may be updated: {name}")
        base[name]["value"] = value
    used = {"components": set(), "parameters": set(), "slots": set()}
    calls, checks, expanded_slots = [], [], {}
    for name, slot in sorted(template["slots"].items()):
        if placeholders:
            key = f"__slot_output_{name}"
            while key in base:
                key += "_"
            base[key] = {"value": 1.0, "trainable": False, **slot_schema(slot)[1]}
            expanded_slots[name] = {"param": key}
            continue
        raw = slot_equations[name]
        formal, slot_target = slot_schema(slot)
        if "template" in raw:
            raise ValueError("Nested template metadata in slot equations is unsupported")
        clean = deepcopy(raw)
        if clean.get("guards"):
            raise NotImplementedError("Explicit guards on slot equations are unsupported; no guard may be discarded")
        _names(clean["parameters"])
        stats = inspect_equation(clean, formal)
        if clean.get("arithmetic", "strict_real") != "strict_real":
            raise ValueError("Template slots require strict_real arithmetic")
        if set(clean["parameters"]) != stats["parameters"]:
            raise ValueError("Slot parameters must all be used")
        status, reasons = dimensions(clean, formal, slot_target)
        checks.extend(
            [
                {
                    "name": f"template.slot.{name}.operators",
                    "status": "pass" if stats["operators"] <= set(slot["allowed_operators"]) else "fail",
                    "required": True,
                },
                {
                    "name": f"template.slot.{name}.nodes",
                    "status": "pass" if stats["n_nodes"] <= slot["max_nodes"] else "fail",
                    "required": True,
                },
                {
                    "name": f"template.slot.{name}.units",
                    "status": status,
                    "required": slot["unit"] is not None or status == "fail",
                    "reason": "; ".join(reasons) or None,
                },
            ]
        )
        checks.extend(_kind_check(f"template.slot.{name}", clean, formal, slot_target))
        renames = {}
        for local, record in sorted(clean["parameters"].items()):
            if record.get("tied_to") is not None:
                raise ValueError("Use template derived_from for parameter dependencies, not slot aliases")
            _unit(record)
            key = _slot_parameter_name(name, local, base)
            renames[local] = key
            base[key] = deepcopy(record)

        def rename(node, renames=renames):
            if "param" in node:
                return {"param": renames[node["param"]]}
            return {"op": node["op"], "args": [rename(a) for a in node["args"]]} if "op" in node else deepcopy(node)

        expanded_slots[name] = rename(expanded_equation(clean)["ast"])
    count = 0

    def expand(node, active=(), parameter_only=False):
        nonlocal count
        count += 1
        if count > MAX_EXPANDED_NODES or len(active) > MAX_DEPTH or not isinstance(node, dict):
            raise ValueError("Template exceeds AST resources")
        keys = set(node)
        if keys == {"param"}:
            name = node["param"]
            if name not in parameters:
                raise ValueError(f"Unknown template parameter: {name}")
            used["parameters"].add(name)
            if "derived_from" not in parameters[name]:
                return deepcopy(node)
            key = ("parameter", name)
            if key in active:
                raise ValueError("Cyclic dependent parameter")
            return expand(parameters[name]["derived_from"], (*active, key), True)
        if keys == {"const"} or (keys == {"var"} and not parameter_only):
            return deepcopy(node)
        if keys == {"ref"} and not parameter_only:
            name = node["ref"]
            if name not in template["components"] or ("component", name) in active:
                raise ValueError("Missing or cyclic template component")
            used["components"].add(name)
            return expand(template["components"][name]["ast"], (*active, ("component", name)))
        if keys == {"slot", "args"} and not parameter_only:
            name = node["slot"]
            if name not in template["slots"] or not isinstance(node["args"], list):
                raise ValueError("Unknown template slot")
            slot = template["slots"][name]
            if len(node["args"]) != len(slot["arguments"]):
                raise ValueError("Wrong template slot arity")
            used["slots"].add(name)
            args = [expand(a, active) for a in node["args"]]
            calls.extend(zip(args, slot["arguments"], strict=True))
            bindings = dict(zip([a["name"] for a in slot["arguments"]], args, strict=True))
            used_arguments = {v["id"] for v in _variables(expanded_slots[name])}
            if not placeholders and any(
                formal not in used_arguments and not set(argument) <= {"var", "param", "const"}
                for formal, argument in bindings.items()
            ):
                raise ValueError(
                    "Unused slot argument would discard a composed expression and its domain; unsupported composition"
                )

            def bind(ast):
                if "var" in ast:
                    return deepcopy(bindings[ast["var"]])
                return {"op": ast["op"], "args": [bind(a) for a in ast["args"]]} if "op" in ast else deepcopy(ast)

            return bind(expanded_slots[name])
        if (
            keys == {"op", "args"}
            and node["op"] in ARITY
            and isinstance(node["args"], list)
            and len(node["args"]) == ARITY[node["op"]]
        ):
            return {
                "op": node["op"],
                "args": [expand(a, (*active, ("op", count)), parameter_only) for a in node["args"]],
            }
        raise ValueError("Unsupported template AST node")

    ast = expand(template["ast"])
    if used["slots"] != set(template["slots"]):
        raise ValueError("Every unknown slot must be used in the value expression")
    guards = [{**deepcopy(guard), "expression": expand(guard["expression"])}
              for guard in template_guards(template)]
    if any(set(template[k]) != used[k] for k in used):
        raise ValueError("All template components, parameters and slots must be used")
    components = {name: _equation(expand(c["ast"]), base) for name, c in template["components"].items()}
    dependencies = {
        name: _equation(expand(p["derived_from"], parameter_only=True), base)
        for name, p in parameters.items()
        if "derived_from" in p
    }
    equation = _equation(ast, base)
    if guards:
        equation["guards"] = guards
    return equation, components, dependencies, calls, checks


def validate_template(template, variables, target, operators, fixed_constants):
    """Validate declarations once in canonical working coordinates; no soft claims."""
    result = deepcopy(template)
    allowed = {"coordinate_space", "ast", "components", "parameters", "slots", "knowledge", "guards"}
    if (
        not isinstance(result, dict)
        or set(result) - allowed
        or result.get("coordinate_space") != "working"
        or "ast" not in result
    ):
        raise ValueError("Template requires ast and coordinate_space='working'")
    for key in ("components", "parameters", "slots"):
        result.setdefault(key, {})
        _names(result[key])
    guards = result.setdefault("guards", [])
    if not isinstance(guards, list) or any(not isinstance(guard, dict) or "expression" not in guard for guard in guards):
        raise ValueError("Template guards require explicit guard records")
    referenced = set()

    def collect(node):
        if not isinstance(node, dict):
            return
        if "param" in node:
            referenced.add(node["param"])
        for child in node.get("args", []):
            collect(child)

    collect(result["ast"])
    for guard in guards:
        collect(guard["expression"])
    for component in result["components"].values():
        collect(component.get("ast"))
    for parameter in result["parameters"].values():
        collect(parameter.get("derived_from"))
    for name in sorted(referenced & set(fixed_constants) - set(result["parameters"])):
        result["parameters"][name] = {
            **deepcopy(fixed_constants[name]),
            "trainable": False,
            "origin": "requirements.fixed_constants",
        }
    names = [name for key in ("components", "parameters", "slots") for name in result[key]]
    if len(names) != len(set(names)) or set(names) & {v["id"] for v in variables}:
        raise ValueError("Template declaration names must be distinct from each other and variables")
    knowledge = result.get("knowledge")
    if (
        not isinstance(knowledge, dict)
        or set(knowledge) - {"kind", "statement", "source"}
        or knowledge.get("kind") not in {"requirement", "hypothesis", "established"}
        or not isinstance(knowledge.get("statement"), str)
        or not knowledge["statement"].strip()
    ):
        raise ValueError("Template requires explicit knowledge kind and statement")
    if "source" in knowledge and not isinstance(knowledge["source"], str):
        raise ValueError("Knowledge source must be a string")
    if knowledge["kind"] == "established" and not knowledge.get("source", "").strip():
        raise ValueError("Established knowledge requires an explicit user-supplied source")
    for component in result["components"].values():
        if not isinstance(component, dict) or set(component) - {"ast", "description"} or "ast" not in component:
            raise ValueError("Component requires ast and optional description")
    for name, p in result["parameters"].items():
        _unit(p)
        if "derived_from" in p:
            if set(p) - {"derived_from", "unit", "description"}:
                raise ValueError("Dependent parameters cannot have independent value, bounds or mutability")
        elif set(p) - {
            "value",
            "trainable",
            "unit",
            "bounds",
            "origin",
            "unit_origin",
            "coordinate_role",
            "description",
        } or not {"value", "trainable", "unit"} <= set(p):
            raise ValueError(
                "Base parameters need explicit value, trainable and unit; use derived_from for dependencies"
            )
        if name in fixed_constants:
            fixed = fixed_constants[name]
            if "derived_from" in p or p["trainable"] or p["value"] != fixed["value"] or p["unit"] != fixed["unit"]:
                raise ValueError("Template cannot change a declared fixed constant")
            role, declared_role = quantity_role(p), quantity_role(fixed)
            if role is not None and declared_role is not None and role != declared_role:
                raise ValueError("Template cannot change a declared fixed constant's value/difference meaning")
            if declared_role is not None:
                p["coordinate_role"] = declared_role
        if "derived_from" not in p:
            p.setdefault("origin", "user_declared_template")
    for slot in result["slots"].values():
        if (
            not isinstance(slot, dict)
            or set(slot) - {"arguments", "unit", "coordinate_role", "quantity_kind", "allowed_operators", "max_nodes", "description", "guards"}
            or not {"arguments", "unit", "allowed_operators", "max_nodes"} <= set(slot)
        ):
            raise ValueError("Slot requires arguments, unit, allowed_operators and max_nodes")
        _unit(slot)
        args = slot["arguments"]
        if not isinstance(args, list) or not args:
            raise ValueError("Slot needs at least one formal argument")
        seen = set()
        for arg in args:
            if (
                not isinstance(arg, dict)
                or not {"name", "unit"} <= set(arg) <= {"name", "unit", "coordinate_role", "quantity_kind"}
                or not isinstance(arg["name"], str)
                or not arg["name"].isidentifier()
                or arg["name"] in seen
            ):
                raise ValueError("Slot argument names must be unique identifiers")
            seen.add(arg["name"])
            _unit(arg)
        if (
            not isinstance(slot["allowed_operators"], list)
            or not set(slot["allowed_operators"]) <= set(operators)
            or not set(slot["allowed_operators"]) <= set(ARITY)
        ):
            raise ValueError("Slot operators must be a subset of overall operators")
        if type(slot["max_nodes"]) is not int or slot["max_nodes"] < 1:
            raise ValueError("Slot max_nodes must be a positive integer")
        if (not isinstance(slot.get("guards", []), list)
                or any(not isinstance(guard, dict) or "expression" not in guard for guard in slot.get("guards", []))):
            raise ValueError("Slot guards require explicit guard records")
    equation, components, dependencies, calls, _ = _compile(result, {}, placeholders=True)
    for eq in [
        equation,
        *components.values(),
        *dependencies.values(),
        *[_equation(a, equation["parameters"]) for a, _ in calls],
    ]:
        stats = inspect_equation(eq, variables)
        if not stats["operators"] <= set(operators):
            raise ValueError("Known template structure uses a forbidden operator")
    _check_guard_bounds(template_guards(result))
    for eq, wanted in [
        (equation, target),
        *[(e, result["parameters"][n]) for n, e in dependencies.items()],
        *[(_equation(a, equation["parameters"]), formal) for a, formal in calls],
    ]:
        status, reasons = dimensions(eq, variables, wanted)
        if status == "fail":
            raise ValueError("Template unit mismatch: " + "; ".join(reasons))
        for check in _kind_check("template", eq, variables, wanted):
            if check["status"] == "fail" or (check["status"] == "unknown" and "name" in wanted):
                raise ValueError(check["reason"])
    return result


def instantiate_template(template, slot_equations, parameter_values=None, *, variables=None, target=None):
    if set(slot_equations) != set(template["slots"]):
        raise ValueError("Supply exactly one equation for every declared slot")
    equation, components, dependencies, calls, checks = _compile(template, slot_equations, parameter_values)
    if variables is None:
        nodes = [equation["ast"], *[guard["expression"] for guard in equation.get("guards", [])]]
        variables = list({v["id"]: v for node in nodes for v in _variables(node)}.values())
    inspect_equation(equation, variables)
    for index, (ast, formal) in enumerate(calls):
        argument = _equation(ast, equation["parameters"])
        status, reasons = dimensions(argument, variables, formal)
        checks.append(
            {
                "name": f"template.argument.{index}.units",
                "status": status,
                "required": formal["unit"] is not None or status == "fail",
                "reason": "; ".join(reasons) or None,
            }
        )
        checks.extend(_kind_check(f"template.argument.{index}", argument, variables, formal))
    if target is not None:
        status, reasons = dimensions(equation, variables, target)
        checks.append(
            {
                "name": "template.output.units",
                "status": status,
                "required": status != "unknown",
                "reason": "; ".join(reasons) or None,
            }
        )
        checks.extend(_kind_check("template.output", equation, variables, target))
    equation["template"] = {"specification": deepcopy(template), "slots": deepcopy(slot_equations)}
    return equation, {
        "knowledge": deepcopy(template["knowledge"]),
        "components": components,
        "dependencies": dependencies,
        "checks": checks,
        "raw_slot_equations": deepcopy(slot_equations),
        "interpretation_limit": LIMITATION,
    }


def _reconstruct(equation, variables, target=None):
    metadata = equation["template"]
    if not isinstance(metadata, dict) or set(metadata) != {"specification", "slots"}:
        raise ValueError("Invalid template metadata")
    spec, slots = deepcopy(metadata["specification"]), deepcopy(metadata["slots"])
    validate_template(spec, variables, target or {"unit": None}, list(ARITY), {})
    initial, _ = instantiate_template(spec, slots, variables=variables, target=target)
    current = equation["parameters"]
    if set(current) != set(initial["parameters"]):
        raise ValueError("Template parameter identities changed")
    # Keep declarations immutable; only independently trainable values may differ.
    for name, original in initial["parameters"].items():
        observed = current[name]
        if {k: v for k, v in observed.items() if k != "value"} != {
            k: v for k, v in original.items() if k != "value"
        } or (not original["trainable"] and observed["value"] != original["value"]):
            raise ValueError("Template parameter declarations or fixed values changed")
    clean = {k: deepcopy(v) for k, v in equation.items() if k != "template"}
    inspect_equation(clean, variables)
    if (expanded_equation(clean)["ast"] != initial["ast"]
            or clean.get("guards", []) != initial.get("guards", [])
            or clean.get("arithmetic", "strict_real") != "strict_real"):
        raise ValueError("Equation no longer matches declared template structure")
    occupied = {n for n, p in spec["parameters"].items() if "derived_from" not in p}
    for name, p in spec["parameters"].items():
        if name in current and p.get("trainable"):
            p["value"] = current[name]["value"]
    for slot_name, slot in sorted(slots.items()):
        for local, p in sorted(slot["parameters"].items()):
            key = _slot_parameter_name(slot_name, local, occupied)
            occupied.add(key)
            p["value"] = current.get(key, p)["value"]
    _, evidence = instantiate_template(spec, slots, variables=variables, target=target)
    for eq in [*evidence["components"].values(), *evidence["dependencies"].values()]:
        eq["parameters"].update(deepcopy(current))
    return evidence


def validate_template_binding(equation, variables):
    """Reject tampered structure or fixed values on load without trusting saved checks."""
    if "template" in equation:
        _reconstruct(equation, variables)


def template_checks(equation, variables, target, required_template=None):
    try:
        if "template" not in equation:
            if required_template is None:
                return []
            raise ValueError("Required equation template is absent")
        if required_template is not None and equation["template"]["specification"] != required_template:
            raise ValueError("Candidate template differs from configured requirement")
        evidence = _reconstruct(equation, variables, target)
        return [{"name": "template.structure", "status": "pass", "required": True}, *evidence["checks"]]
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        return [{"name": "template.structure", "status": "fail", "required": True, "reason": str(exc)}]


def describe_template(equation, variables):
    if "template" not in equation:
        return None
    evidence = _reconstruct(equation, variables)
    import numpy as np

    values = {n: float(evaluate(eq, np.empty((1, 0)), [])[0]) for n, eq in evidence["dependencies"].items()}
    evidence["dependent_values"] = {n: value if np.isfinite(value) else None for n, value in values.items()}
    evidence["component_formulas"] = {
        name: equation_text(eq, variables, parameter_names=True) for name, eq in evidence["components"].items()
    }
    evidence["dependent_units"] = {
        name: equation["template"]["specification"]["parameters"][name]["unit"] for name in evidence["dependencies"]
    }
    evidence["slot_summaries"] = {
        name: {
            "formula": equation_text(
                eq,
                slot_schema(equation["template"]["specification"]["slots"][name])[0],
                parameter_names=True,
            ),
            "equation": eq,
            **deepcopy(equation["template"]["specification"]["slots"][name]),
        }
        for name, eq in evidence["raw_slot_equations"].items()
    }
    return evidence
