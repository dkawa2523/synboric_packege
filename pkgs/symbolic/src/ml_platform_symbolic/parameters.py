"""Parameter identity, mutability and exact structural dimension bookkeeping."""

from copy import deepcopy
from fractions import Fraction

import numpy as np

from .expression_graph import expanded_equation
from .operators import DIMENSION_RULES
from .units import Unit, coherent_unit_label, quantity_role, same_coordinate, unit_spec


def infer_coefficient_units(equation, variables, target):
    """Return each uniquely implied dimension without changing equation or values.

    This is an export consequence, never native unit guidance or physical
    identification. Coherent difference quantities retain their declared role;
    value roles, noncoherent coordinates, angle/cycle kinds and general/learned
    powers stay unsupported. Known parameter declarations
    and tied identities are constraints, not assumptions to overwrite.
    """
    return _infer_units(equation, variables, target)


def complete_coefficient_units(equation, variables, target):
    """Return a typed copy and exact dimension evidence, without caller policy.

    Native exporters may reject an inconsistent result; a new study may keep
    it as an ineligible hypothesis. Existing archives are never completed by
    their readers. Authoritative outer-template declarations remain unchanged.
    """
    evidence = infer_coefficient_units(equation, variables, target)
    if not evidence.get("units"):
        return deepcopy(equation), evidence
    result, applied = with_coefficient_units(
        equation, evidence["units"], evidence["basis"], variables, target,
    )
    evidence["applied_units"] = applied
    unapplied = sorted(evidence["units"].keys() - applied.keys())
    if unapplied:
        evidence["unmodified_authoritative_declarations"] = unapplied
    return result, evidence


def infer_quantity_unit(equation, variables, target, quantity_ast):
    """Dimension of a declared quantity implied by the original relation only.

    The query never supplies extra constraints on coefficient dimensions. Its
    dimension and its own additive/function requirements must hold for every
    solution of the original dimension system. Values/ASTs remain unchanged.
    """
    return _infer_units(equation, variables, target, quantity_ast=quantity_ast)


def _infer_units(equation, variables, target, *, quantity_ast=None):
    import sympy as sp

    equation = expanded_equation(equation)
    parameters = equation["parameters"]
    names = [name for name, spec in parameters.items() if spec.get("unit") is None]
    n = len(names)
    declarations = [*variables, target, *parameters.values()]
    specifications = [unit_spec(item.get("unit")) for item in declarations]
    basis = sorted({name for spec in specifications if spec is not None for name, _ in spec.dimensions})
    width = len(basis)
    rows = []

    def known(label):
        spec = unit_spec(label)
        if (spec is None or spec.scale != 1 or spec.offset or spec.angle or spec.cycle
                or spec.role not in {None, "difference"} or not spec.kind_known):
            raise ValueError("Unknown, noncoherent or physical-kind unit semantics")
        powers = dict(spec.dimensions)
        return sp.zeros(1, n), sp.Matrix(1, width, [powers.get(name, 0) for name in basis])

    def combine(left, right, sign=1):
        return left[0] + sign * right[0], left[1] + sign * right[1]

    def equal(left, right):
        weights, constant = combine(left, right, -1)
        rows.append((weights, -constant))

    def check_role(definition):
        # This is dimension inference, not a point/vector role inference. A
        # coherent difference has the same dimensions; its existing role is
        # retained and checked by the ordinary quantity checker after typing.
        if definition.get("quantity_role") or quantity_role(definition) not in {None, "difference"}:
            raise ValueError("Value quantity roles are not inferred")

    def parameter(name):
        check_role(parameters[name])
        if name not in names:
            return known(parameters[name].get("unit"))
        return sp.Matrix(1, n, [int(key == name) for key in names]), sp.zeros(1, width)

    try:
        check_role(target)
        one = known("1")
        inputs = {v["id"]: v for v in variables}

        def visit(node):
            if "var" in node:
                definition = inputs[node["var"]]
                check_role(definition)
                return known(definition.get("unit"))
            if "const" in node:
                return one
            if "param" in node:
                return parameter(node["param"])
            op = node["op"]
            args = [visit(child) for child in node["args"]]
            rule = DIMENSION_RULES[op]
            if rule == "additive":
                equal(*args)
                return args[0]
            if rule in {"product", "quotient"}:
                return combine(*args, 1 if rule == "product" else -1)
            if rule == "preserve":
                return args[0]
            if rule == "sqrt":
                return tuple(value / 2 for value in args[0])
            if rule in {"power", "root"}:
                exponent = fixed_scalar(node["args"][1], parameters)
                if exponent is None:
                    raise ValueError("Not a fixed structural exponent")
                equal(args[1], one)
                power = 1 / exponent if rule == "root" else exponent
                return tuple(power * value for value in args[0])
            if rule in {"trigonometric", "dimensionless", "inverse_trigonometric"}:
                equal(args[0], one)
                return known("rad") if rule == "inverse_trigonometric" else one
            raise ValueError("Unsupported dimensional inference operator: " + op)

        for name, spec in parameters.items():
            if spec.get("tied_to") is not None:
                equal(parameter(name), parameter(spec["tied_to"]))
        equal(visit(equation["ast"]), known(target.get("unit")))
        for guard in equation.get("guards", []):
            if guard["relation"] == "quantity":
                equal(visit(guard["expression"]), known(target.get("unit")))
            else:
                visit(guard["expression"])
        matrix = sp.Matrix.vstack(*(row[0] for row in rows))
        rhs = sp.Matrix.vstack(*(row[1] for row in rows))
        rank = matrix.rank()
        if rank != matrix.row_join(rhs).rank():
            return {"status": "inconsistent"}
        # A rank-deficient system can still determine some coefficients.  Test
        # the nullspace, rather than symbols in the particular solution: when
        # every declared unit is dimensionless, rhs has no columns at all but
        # products such as a*b still have unconstrained opposite dimensions.
        nullspace = matrix.nullspace() if rank < n else []
        determined = [i for i in range(n) if all(vector[i] == 0 for vector in nullspace)]
        solution = matrix.gauss_jordan_solve(rhs)[0] if width else sp.zeros(n, 0)
        if quantity_ast is not None:
            previous = len(rows)
            quantity = visit(quantity_ast)
            requirements = rows[previous:]
            basis_text = "unique consequence of the original exact structural dimension constraints; not physical parameter identification"
            for weights, value in requirements:
                if any(any(weights * vector) for vector in nullspace):
                    return {"status": "underdetermined", "reason": "Quantity expression dimensions are not established by the original relation"}
                if weights * solution != value:
                    return {"status": "inconsistent", "reason": "Quantity expression conflicts with the original dimensions"}
            weights, constant = quantity
            if any(any(weights * vector) for vector in nullspace):
                return {"status": "underdetermined", "reason": "Quantity dimension varies across solutions of the original relation"}
            dimension = weights * solution + constant
            label = coherent_unit_label(Unit(dict(zip(basis, dimension, strict=True))))
            if label is None or unit_spec(label) is None:
                raise ValueError("Inferred quantity dimensions exceed the portable unit grammar")
            return {"status": "unique", "unit": label, "basis": basis_text}
        labels = {
            name: coherent_unit_label(Unit(dict(zip(basis, solution.row(i), strict=True))))
            for i, name in enumerate(names) if i in determined
        }
        if any(label is None or unit_spec(label) is None for label in labels.values()):
            raise ValueError("Inferred dimensions exceed the portable unit grammar")
        if rank < n:
            # Keep the independent constraints on products/ratios as saved
            # inference evidence. They do not assign units to their ambiguous
            # factors, rewrite the AST, or make the whole expression eligible.
            reduced = matrix.row_join(rhs).rref()[0]
            relations = []
            for i in range(rank):
                powers = {name: str(reduced[i, j]) for j, name in enumerate(names) if reduced[i, j]}
                if len(powers) < 2:
                    continue
                label = coherent_unit_label(Unit(dict(zip(basis, reduced[i, n:], strict=True))))
                if label is None or unit_spec(label) is None:
                    raise ValueError("Inferred dimensions exceed the portable unit grammar")
                relations.append({"powers": powers, "unit": label})
            return {"status": "underdetermined", "units": labels,
                    "unknown_parameters": [name for i, name in enumerate(names) if i not in determined],
                    "unit_relations": relations,
                    "basis": "unique parts of exact structural dimension constraints; not physical parameter identification"}
        return {"status": "unique", "units": labels,
                "basis": "unique exact structural dimension solution; not physical parameter identification"}
    except (ValueError, KeyError, ZeroDivisionError, OverflowError) as exc:
        return {"status": "unsupported", "reason": str(exc)}


def with_coefficient_units(equation, units, basis, variables, target):
    """Copy exact native coefficient metadata while retaining template identity.

    Template outer declarations are authoritative. Native slot coefficients
    are mirrored through the existing compiler so flat and slot metadata stay
    consistent, including after a trainable value has been fitted again.
    """
    result = deepcopy(equation)
    if "template" not in result:
        for name, label in units.items():
            result["parameters"][name].update(unit=label, unit_origin=basis)
        return result, dict(units)

    from .equation_templates import _slot_parameter_name, instantiate_template, validate_template_binding

    validate_template_binding(equation, variables)
    metadata = result["template"]
    spec, slots = metadata["specification"], metadata["slots"]
    occupied = {name for name, item in spec["parameters"].items() if "derived_from" not in item}
    applied = {}
    for slot_name, slot in sorted(slots.items()):
        for local, parameter in sorted(slot["parameters"].items()):
            name = _slot_parameter_name(slot_name, local, occupied)
            occupied.add(name)
            if name in units:
                parameter.update(unit=units[name], unit_origin=basis)
                applied[name] = units[name]
    rebuilt, _ = instantiate_template(spec, slots, variables=variables, target=target)
    if rebuilt["ast"] != expanded_equation(equation)["ast"]:
        raise ValueError("Coefficient unit completion changed template structure")
    for name, parameter in rebuilt["parameters"].items():
        parameter["value"] = equation["parameters"][name]["value"]
    result["parameters"] = rebuilt["parameters"]
    result["template"] = rebuilt["template"]
    validate_template_binding(result, variables)
    return result, applied


def parameter_coordinate_role(parameters, name, active=frozenset()):
    if name in active or name not in parameters:
        raise ValueError("Cyclic coordinate-role alias")
    parameter = parameters[name]
    own = quantity_role(parameter)
    if parameter.get("tied_to"):
        source = parameter_coordinate_role(parameters, parameter["tied_to"], active | {name})
        if own is not None and source is not None and own != source:
            raise ValueError("Tied point/difference parameters denote different physical quantities")
        return own if own is not None else source
    return own


def expression_coordinate_role(equation, variables):
    """Project the same quantity analysis used by common unit eligibility."""
    from .constraints import _equation_quantity

    return _equation_quantity(equation, variables)[1]


def parameter_references(equation):
    """Separate numeric value/domain uses from retained quantity-only uses."""
    if "ast" in equation:
        equation = expanded_equation(equation)
    references = {"value": set(), "domain": set(), "quantity": set()}

    def visit(node, used):
        if "param" in node:
            used.add(node["param"])
        for child in node.get("args", []):
            visit(child, used)

    if "ast" in equation:
        visit(equation["ast"], references["value"])
        for guard in equation.get("guards", []):
            visit(guard["expression"], references["quantity" if guard["relation"] == "quantity" else "domain"])
    else:
        references["value"].update(equation["parameters"])
    for used in references.values():
        for _ in range(len(equation["parameters"])):
            used.update(equation["parameters"][name]["tied_to"] for name in list(used)
                        if name in equation["parameters"] and equation["parameters"][name].get("tied_to"))
    return references


def free_parameter_names(equation, *, require_origin=False):
    references = parameter_references(equation)
    used = references["value"] | references["domain"]
    used |= _feasible_references(equation, used)
    names = []
    for name, parameter in equation["parameters"].items():
        if name not in used:
            continue
        if parameter.get("tied_to") is not None:
            if parameter["trainable"]:
                raise ValueError(f"Tied parameter is not an independent free parameter: {name}")
        elif parameter["trainable"]:
            if require_origin and not parameter.get("origin"):
                raise ValueError(f"Parameter mutability provenance is unverified: {name}")
            names.append(name)
    return names


def normalization_groups(equation, *, free_only=False):
    """Declared coefficient spheres, separately from an export's raw source norm.

    ``normalization_target`` is the radius in the saved coefficient coordinates.
    When no coordinate rescaling is declared, ``normalization_norm`` is that
    radius too. Descriptive origin strings never change the feasible set.
    """
    groups = {}
    for name, parameter in equation["parameters"].items():
        group = parameter.get("normalization_group")
        if group is None:
            continue
        norm = parameter.get("normalization_norm")
        if not isinstance(group, str) or not group or type(norm) not in (int, float) or not np.isfinite(norm) or norm <= 0:
            raise ValueError("Declared native normalization needs a named group and positive finite norm")
        target = parameter.get("normalization_target", norm)
        if type(target) not in (int, float) or not np.isfinite(target) or target <= 0:
            raise ValueError("Native normalization feasible norm must be positive and finite")
        entry = groups.setdefault(group, {"names": [], "norm": target, "native_norm": norm})
        if entry["norm"] != target or entry["native_norm"] != norm:
            raise ValueError("Native normalization group has inconsistent norms")
        entry["names"].append(name)
    if free_only:
        names = set(free_parameter_names(equation))
        return {name: group for name, group in groups.items()
                if any(_parameter_root(equation["parameters"], key) in names for key in group["names"])}
    return groups


def coefficient_conditions(equation):
    """Readable declarations in saved coefficient coordinates, never a proof."""
    rows = []
    parameters = equation["parameters"]

    def number(value):
        return str(int(value)) if Fraction(value).denominator == 1 else repr(value)

    for name, parameter in parameters.items():
        common = {"scope": "declared_family", "coordinate_scope": "Frozen working coefficient coordinates",
                  "parameter_names": [name], "units": {name: parameter.get("unit")},
                  "coordinate_role": parameter_coordinate_role(parameters, name)}
        tied = parameter.get("tied_to")
        if tied:
            rows.append({**common, "kind": "shared_parameter", "text": name + " = " + tied, "tied_to": tied})
        elif parameter.get("trainable"):
            rows.append({**common, "kind": "free_parameter", "text": name + " is free",
                         "point_value": parameter.get("value"), "value_status": "specified" if "value" in parameter else "unspecified",
                         "meaning": "A stored trainable value is a coefficient point, not a fixed family equality"})
        else:
            value = parameter.get("value")
            rows.append({**common, "kind": "fixed_parameter", "value": value,
                         "value_exact": str(Fraction(value)) if value is not None else None,
                         "text": name + " = " + number(value) if value is not None else name + " is fixed; value unspecified"})
        low, high = parameter.get("bounds") or [None, None]
        if low is not None or high is not None:
            rows.append({**common, "kind": "coefficient_bounds", "bounds": [low, high],
                         "text": ((number(low) + " <= ") if low is not None else "") + name
                                 + ((" <= " + number(high)) if high is not None else "")})
    for name, group in normalization_groups(equation).items():
        norm = group["norm"]
        right = str(Fraction(norm) ** 2) if Fraction(norm).denominator == 1 else "(" + number(norm) + ")^2"
        rows.append({"kind": "normalization_equality", "text": " + ".join(key + "^2" for key in group["names"]) + " = " + right,
                     "scope": "declared_family", "coordinate_scope": "Frozen working coefficient coordinates",
                     "group_id": name, "parameter_names": deepcopy(group["names"]),
                     "units": {key: parameters[key].get("unit") for key in group["names"]},
                     "norm": norm, "norm_exact": str(Fraction(norm)), "squared_norm_exact": str(Fraction(norm) ** 2),
                     "native_norm": group["native_norm"],
                     "meaning": "Equality of numerical coefficient coordinates; norm is the saved radius. Native norm is provenance, not a second radius or a physical dimensional sum"})
    return rows


def _parameter_root(parameters, name):
    seen = set()
    while parameters[name].get("tied_to"):
        if name in seen:
            raise ValueError("Cyclic parameter alias")
        seen.add(name)
        name = parameters[name]["tied_to"]
        if name not in parameters:
            raise ValueError("Missing tied parameter")
    return name


def _feasible_references(equation, used):
    """A normalization can couple an unused coordinate to the numeric equation."""
    parameters, groups = equation["parameters"], normalization_groups(equation)
    active, used = set(), set(used)
    while True:
        previous = set(used)
        for group in groups.values():
            names = set(group["names"])
            roots = {_parameter_root(parameters, name) for name in names}
            if (names | roots) & used:
                active.update(names | roots)
                used.update(names | roots)
        if used == previous:
            return active


def normalization_residuals(equation, *, groups=None):
    """Dimensionless equality residuals; trials may leave the coefficient spheres."""
    residuals = []
    declared = normalization_groups(equation)
    if groups is not None and not set(groups) <= declared.keys():
        raise ValueError("Normalization residuals must refer to declared group IDs")
    for name, group in declared.items():
        if groups is not None and name not in groups:
            continue
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            values = np.asarray([equation["parameters"][name]["value"] for name in group["names"]]) / group["norm"]
            relative = float(np.hypot.reduce(values))
            residual = (relative - 1.) * (relative + 1.)
        if not np.isfinite(residual):
            raise ValueError("Coefficient normalization residual is unrepresentable")
        residuals.append(residual)
    return np.asarray(residuals, dtype=float)


def validate_coefficient_values(equation):
    """Accept numeric coefficients without repairing aliases, bounds or normalization.

    Construction of optimizer trials stays with ``with_parameters``. This is an
    independent acceptance check for fitted/saved states, not a trial barrier.
    """
    restored = with_parameters(equation, [], [])
    for name, parameter in equation["parameters"].items():
        if parameter["value"] != restored["parameters"][name]["value"]:
            raise ValueError(f"Stored shared coefficient disagrees with its root: {name}")
    evidence = {}
    for name, group in normalization_groups(equation).items():
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            relative = float(np.hypot.reduce(
                [equation["parameters"][key]["value"] / group["norm"] for key in group["names"]]
            ))
        if not np.isfinite(relative) or not np.isclose(relative, 1., rtol=1e-10, atol=0):
            raise ValueError(f"Coefficient normalization fails the declared feasible norm: {name}")
        evidence[name] = dict(relative_norm=relative, relative_tolerance=1e-10, independently_verified=True)
    return evidence


def parameter_tangent(equation, names, scales):
    """Nullspace of regular normalization equalities in scaled free coordinates.

    Active box bounds need a tangent cone, not this two-sided linear space.
    No confidence or global-identifiability statement follows from this basis.
    """
    validation = validate_coefficient_values(equation)
    scales = np.asarray(scales, dtype=float)
    if (len(set(names)) != len(names) or not set(names) <= set(free_parameter_names(equation))
            or scales.shape != (len(names),) or not np.isfinite(scales).all() or (scales <= 0).any()):
        raise ValueError("Tangent coordinates need independent free names and finite positive scales")
    parameters = equation["parameters"]
    rows, group_ids, fixed = [], [], []
    for group_id, group in normalization_groups(equation).items():
        row = np.zeros(len(names))
        variable = False
        for name in group["names"]:
            root = _parameter_root(parameters, name)
            if root in names:
                variable = True
                index = names.index(root)
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    row[index] += 2 * (parameters[name]["value"] / group["norm"]) * (scales[index] / group["norm"])
        if variable:
            rows.append(row)
            group_ids.append(group_id)
        else:
            fixed.append(group_id)
    matrix = np.asarray(rows, dtype=float).reshape(len(rows), len(names))
    bounds = free_parameter_bounds(equation, names)
    active = [{"name": name, "side": side, "value": parameters[name]["value"]}
              for name, (lo, hi) in zip(names, bounds, strict=True)
              for side, bound in (("lower", lo), ("upper", hi))
              if bound is not None and parameters[name]["value"] == bound]
    result = dict(status="unavailable", parameter_names=list(names), parameter_scales=scales.tolist(),
                  equality_groups=group_ids, fixed_normalization_groups=fixed,
                  equality_jacobian=matrix.tolist(), normalization_validation=validation, active_bounds=active,
                  basis_coordinates="Columns in delta(parameter)/parameter_scale coordinates",
                  scope="Regular declared coefficient-normalization equalities only; response/guard inequality cones, CI and global identification are not established")
    if not np.isfinite(matrix).all():
        return {**result, "reason": "Normalization Jacobian is unrepresentable"}
    if len(rows):
        norms = np.hypot.reduce(matrix, axis=1)
        if (norms == 0).any() or not np.isfinite(norms).all():
            return {**result, "reason": "Nonregular normalization equality at the saved coefficient point"}
        _, singular, directions = np.linalg.svd(matrix / norms[:, None], full_matrices=True)
        tolerance = float(np.finfo(float).eps * max(matrix.shape) * singular[0] * 64)
        rank = int(np.sum(singular > tolerance))
        result.update(equality_singular_values=singular.tolist(), equality_rank=rank, equality_rank_tolerance=tolerance)
        if rank != len(rows):
            return {**result, "reason": "Independent regular normalization equations are not established"}
        basis = directions[rank:].T
    else:
        basis = np.eye(len(names))
        result.update(equality_singular_values=[], equality_rank=0, equality_rank_tolerance=0.)
    result.update(basis=basis.tolist(), dimension=basis.shape[1])
    if active:
        return {**result, "reason": "Active coefficient bounds require one-sided tangent-cone analysis"}
    return {**result, "status": "computed", "reason": None}


def with_parameters(equation, names, values):
    """Copy the source; change only named free coordinates and restore explicit aliases."""
    result = deepcopy(equation)
    allowed = set(free_parameter_names(result))
    if not set(names) <= allowed or len(set(names)) != len(names):
        raise ValueError("Only independent free parameters may be changed")
    for name, value in zip(names, values, strict=True):
        result["parameters"][name]["value"] = float(value)
    parameters = result["parameters"]

    def resolve(name, active):
        if name in active or name not in parameters:
            raise ValueError("Missing/cyclic tied parameter")
        parameter = parameters[name]
        parameter_coordinate_role(parameters, name)
        if parameter.get("tied_to") is not None:
            source = parameters.get(parameter["tied_to"])
            if source is None:
                raise ValueError("Missing tied parameter")
            a, b = unit_spec(parameter.get("unit")), unit_spec(source.get("unit"))
            if (a is None or b is None) and parameter.get("unit") != source.get("unit"):
                raise ValueError(f"Tied parameters need consistent unknown/known unit declarations: {name}")
            if a is not None and b is not None and not same_coordinate(a, b):
                raise ValueError(f"Tied parameters require identical physical/unit coordinates: {name}")
            value = resolve(parameter["tied_to"], active | {name})
            parameter["value"] = value
        value = parameter["value"]
        low, high = parameter.get("bounds", [None, None])
        if not np.isfinite(value) or (low is not None and value < low) or (high is not None and value > high):
            raise ValueError(f"Parameter outside declared bounds: {name}")
        return value

    for name in parameters:
        resolve(name, set())
    return result


def fixed_scalar(node, parameters, active=frozenset()):
    """Exact scalar for dimension algebra only; never freeze a fitted exponent."""
    if "const" in node:
        return Fraction(str(node["const"]))
    if "param" in node:
        name = node["param"]
        p = parameters[name]
        if name in active:
            return None
        if p.get("tied_to"):
            return fixed_scalar({"param": p["tied_to"]}, parameters, active | {name})
        return None if p["trainable"] or "value" not in p else Fraction(str(p["value"]))
    args = [fixed_scalar(a, parameters, active) for a in node.get("args", [])]
    if any(a is None for a in args):
        return None
    try:
        op = node.get("op")
        if op == "neg":
            return -args[0]
        if op == "add":
            return args[0] + args[1]
        if op == "sub":
            return args[0] - args[1]
        if op == "mul":
            return args[0] * args[1]
        if op == "div":
            return args[0] / args[1]
    except ZeroDivisionError:
        return None
    return None


def free_parameter_bounds(equation, names):
    """Intersect free bounds and reject contradictory known fixed aliases.

    A stored value of a trainable root is a trial/initial point, not a fixed
    family constraint. Neither that value nor normalization is checked here.
    """
    bounds = {name: [None, None] for name in names}
    parameters = equation["parameters"]
    for name, parameter in parameters.items():
        root = _parameter_root(parameters, name)
        low, high = parameter.get("bounds", [None, None])
        fixed = parameters[root]
        if fixed.get("trainable") is False and "value" in fixed:
            value = fixed["value"]
            if (low is not None and value < low) or (high is not None and value > high):
                raise ValueError(
                    f"Known fixed coefficient {root}={value!r} violates declared bounds for {name}: {[low, high]}"
                )
        if root in bounds:
            old_low, old_high = bounds[root]
            bounds[root] = [
                max(v for v in (old_low, low) if v is not None) if old_low is not None or low is not None else None,
                min(v for v in (old_high, high) if v is not None) if old_high is not None or high is not None else None,
            ]
    for low, high in bounds.values():
        if low is not None and high is not None and low >= high:
            raise ValueError("Independent free parameter has empty/fixed bounds after alias intersection")
    return [bounds[name] for name in names]


def parameter_table(equation):
    references = parameter_references(equation)
    numeric_free = set(free_parameter_names(equation))
    feasible = _feasible_references(equation, references["value"] | references["domain"])
    return [
        {
            "name": name,
            "value": parameter.get("value"),
            "value_status": "specified" if "value" in parameter else "unspecified",
            "unit": parameter.get("unit"),
            "unit_origin": parameter.get("unit_origin", "unit provenance not separately recorded"),
            "role": "tied" if parameter.get("tied_to") else "free" if parameter["trainable"] else "fixed",
            "tied_to": parameter.get("tied_to"),
            "bounds": parameter.get("bounds", [None, None]),
            "origin": parameter.get("origin", "unverified provenance"),
            "coordinate_role": parameter_coordinate_role(equation["parameters"], name),
            "referenced_in_value": name in references["value"],
            "referenced_in_domain": name in references["domain"],
            "referenced_in_quantity": name in references["quantity"],
            "referenced_in_feasible_set": name in feasible,
            "numeric_free": name in numeric_free,
            **{key: parameter[key] for key in ("native_value", "normalization_group", "normalization_norm", "normalization_target")
               if key in parameter},
        }
        for name, parameter in equation["parameters"].items()
    ]
