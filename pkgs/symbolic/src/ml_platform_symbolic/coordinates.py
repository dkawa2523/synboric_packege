"""Freeze CSV/public units into coherent problem coordinates once, before search.

All changes are explicit affine maps. Native profiles and learned normalization
are untouched. Preparation retains the CSV units alongside working units.
"""

from copy import deepcopy
from fractions import Fraction

import numpy as np

from .units import (
    UnresolvedUnitConversion,
    _affine_readings,
    _decimal_fraction,
    affine_reading_signs,
    apply_quantity_map,
    authored_calibration,
    canonical_unit,
    conversion,
    convert_quantity,
    frozen_coordinate,
    public_unit,
    public_to_working_coefficients,
    project_affine_readings,
    quantity_coefficients,
    quantity_conversion,
    quantity_role,
    unit_policy,
    unit_spec,
)


def input_variables(schema):
    return (schema.get("input_geometry") or {}).get("source_variables", schema["variables"])


def check_quantity_meaning(left_role, left_kind, right_role, right_kind):
    if left_role != right_role:
        raise ValueError("Comparison quantity roles differ")
    if left_kind != right_kind:
        raise ValueError("Comparison quantity kinds differ")


def quantity_alignment(left, a, right, b, *, exact=True):
    """Map a declared right working quantity into the matching left coordinate."""
    def quantity(schema, definition):
        with unit_policy(schema):
            return unit_spec(definition.get("unit")), quantity_role(definition)

    def physical_conversion(schema, definition):
        saved = frozen_coordinate(schema, definition)
        if saved is None:
            return True
        with unit_policy(schema):
            return (saved["scale"], saved["offset"]) == quantity_conversion(
                public_unit(schema, definition), definition.get("unit"), quantity_role(definition))

    if a["column"] != b["column"]:
        raise ValueError("Comparison needs the same declared input/output quantities in the same order")
    if (frozen_coordinate(left, a) != frozen_coordinate(right, b)
            and not (physical_conversion(left, a) and physical_conversion(right, b))):
        raise ValueError("Different non-unit coordinate maps need an explicit shared physical declaration")
    left_spec, left_role = quantity(left, a)
    right_spec, right_role = quantity(right, b)
    check_quantity_meaning(left_role, a.get("quantity_kind"), right_role, b.get("quantity_kind"))
    if left_spec == right_spec and a.get("unit") == b.get("unit"):
        return Fraction(1), Fraction(0)
    if left_spec is None or right_spec is None:
        raise ValueError("Comparison requires compatible units with established meanings")
    return quantity_coefficients(right_spec, left_spec, left_role, require_exact=exact)


def validate_quantity_kinds(kinds, columns, setting):
    if (not isinstance(kinds, dict) or set(kinds) - set(columns)
            or any(kind is not None and (not isinstance(kind, str) or not kind.strip() or kind.strip() != kind)
                   for kind in kinds.values())):
        raise ValueError(f"{setting} must map declared columns to nonempty quantity kind labels or null")


def target_domain_declarations(schema):
    if "declared_target_domains" in schema:
        return schema["declared_target_domains"]
    target = schema.get("target", {})
    return ([{"unit": target.get("unit"), "bounds": target["domain"]}]
            if target.get("domain") is not None else [])


def target_axis_bounds(schema, *, require_exact=True):
    """Intersect the original target declarations without matching rounded edges."""
    from .domains import intersect_bounds

    target = schema["target"]
    bounds = [None, None]
    with unit_policy(schema):
        for source in target_domain_declarations(schema):
            scale, offset = quantity_coefficients(source["unit"], target.get("unit"), quantity_role(target),
                                                  require_exact=require_exact)
            projected = [None if value is None else Fraction(str(value)) * scale + offset for value in source["bounds"]]
            bounds = intersect_bounds(bounds, projected if scale > 0 else projected[::-1])
    return bounds


def target_prediction_membership(values, schema):
    """Resolve equality with a projected endpoint against its original target restriction."""
    from .domains import within_bounds

    bounds = schema["target"].get("domain")
    accepted = within_bounds(values, bounds)
    if not bounds or not schema.get("declared_target_domains"):
        return accepted
    for index, edge in enumerate(bounds):
        if edge is None or not np.any(values == edge):
            continue
        limit = target_axis_bounds(schema, require_exact=False)[index]
        if limit is not None:
            point = _decimal_fraction(edge)
            if (point < limit if index == 0 else point > limit):
                accepted &= values != edge
    return accepted


def source_axis_bounds(schema, *, unresolved=None):
    """Intersect original axis bounds in source working coordinates."""
    from .domains import intersect_bounds

    variables = input_variables(schema)
    geometry = schema.get("input_geometry") or {}
    has_original = "declared_domains" in geometry
    bounds = [None if has_original or variable.get("domain") is None else
              [None if value is None else Fraction(str(value)) for value in variable["domain"]]
              for variable in variables]

    def intersect(region):
        if region["kind"] == "intersection":
            for child in region["regions"]:
                intersect(child)
            return
        units = region.get("units", {})
        for i, (variable, limits) in enumerate(zip(variables, region.get("bounds", [None] * len(variables)), strict=True)):
            name = variable["column"]
            if limits is None or unresolved is not None and name in unresolved:
                continue
            unit = variable.get("unit")
            try:
                scale, offset = quantity_coefficients(units.get(name, unit), unit, quantity_role(variable), require_exact=True)
            except UnresolvedUnitConversion as error:
                if unresolved is None:
                    raise
                unresolved[name] = str(error)
                bounds[i] = None
                continue
            projected = [None if value is None else Fraction(str(value)) * scale + offset for value in limits]
            bounds[i] = intersect_bounds(bounds[i], projected if scale > 0 else projected[::-1])

    with unit_policy(schema):
        for region in geometry.get("declared_domains", [geometry["domain"]] if geometry.get("domain") else []):
            intersect(region)
    return bounds


def declared_axis_domains(schema):
    """Readable axis limits for the handoff and report, in working and public coordinates."""
    from decimal import Decimal, localcontext

    def display(value):
        if value is None:
            return None
        try:
            number = float(value)
        except OverflowError:
            number = None
        if number is not None and np.isfinite(number) and Fraction(str(number)) == value:
            return number
        if isinstance(value, Fraction):
            with localcontext() as context:
                context.prec = 512
                decimal = Decimal(value.numerator) / Decimal(value.denominator)
            if Fraction(decimal) == value:
                return str(decimal)
        return str(value)

    def pair(limits):
        return None if limits is None or all(x is None for x in limits) else [display(x) for x in limits]

    variables = input_variables(schema)
    unresolved = {}
    limits = source_axis_bounds(schema, unresolved=unresolved)
    result = {}
    target = schema.get("target")
    axes = list(zip(variables, limits, strict=True))
    if target:
        try:
            axes.append((target, target_axis_bounds(schema)))
        except UnresolvedUnitConversion as error:
            unresolved[target["column"]] = str(error)
            axes.append((target, None))
    for definition, working in axes:
        public = None
        if working is not None:
            try:
                scale, offset = public_to_working_coefficients(schema, definition, require_exact=True)
                public = [None if bound is None else (bound - offset) / scale for bound in working]
                if scale < 0:
                    public.reverse()
            except UnresolvedUnitConversion as error:
                unresolved[definition["column"]] = str(error)
        column = definition["column"]
        result[column] = {"declared_working_domain": pair(working), "declared_public_domain": pair(public)}
        if column in unresolved:
            result[column]["domain_conversion_unresolved"] = unresolved[column]
    return result


def canonical_problem(config):
    from .problem import declared_requirements

    cfg = deepcopy(config)
    cfg["_declared_requirements"] = declared_requirements(config)
    data = cfg["data"]
    for column in [*data["feature_columns"], data["target_column"]]:
        role = quantity_role({"unit": data["units"].get(column),
                              "coordinate_role": data["coordinate_roles"].get(column)})
        data["coordinate_roles"][column] = role
    public = dict(data["units"])
    working = {column: canonical_unit(label) for column, label in public.items()}
    data["source_units"] = public
    data["units"] = working
    if data["domain"]:
        data["source_domain"] = deepcopy(data["domain"])

    def value(column, x):
        if x is None:
            return None
        return convert_quantity(x, public.get(column), working.get(column), data["coordinate_roles"].get(column))

    def bounds(column, limits):
        values = [value(column, x) for x in limits]
        scale, _ = conversion(public.get(column), working.get(column))
        return values if scale > 0 else values[::-1]

    declared_domains = config.get("_declared_literals", {}).get("data", {}).get("domain", {})
    for column, limits in data["domain"].items():
        data["domain"][column] = bounds(column, declared_domains.get(column, limits))
    source_constants = cfg["_declared_requirements"]["fixed_constants"]
    for name, constant in data["fixed_constants"].items():
        unit = canonical_unit(constant["unit"])
        role = quantity_role(constant)
        constant["value"] = convert_quantity(source_constants[name]["value"], constant["unit"], unit, role)
        constant["coordinate_role"] = role
        constant["unit"] = unit
    return cfg


def _affine_array(mapping, inputs, outputs):
    if not isinstance(mapping, dict) or set(mapping) != {"matrix", "offset"}:
        raise ValueError("Input-map coefficients require matrix and offset")
    matrix, offset = np.asarray(mapping["matrix"], dtype=float), np.asarray(mapping["offset"], dtype=float)
    if matrix.shape != (outputs, inputs) or offset.shape != (outputs,):
        raise ValueError("Input-map matrix/offset differs from the declared source and target columns")
    if not np.isfinite(matrix).all() or not np.isfinite(offset).all():
        raise ValueError("Input-map coefficients must be finite")
    return matrix, offset


def _exact_region_rows(domain):
    """Only stated zero-tolerance equalities remove affine dimensions."""
    equations, targets = [], []

    def exact_rows(region):
        if region["kind"] == "intersection":
            for child in region["regions"]:
                exact_rows(child)
        rows = region.get("equalities")
        if rows:
            matrix, rhs = np.asarray(rows["matrix"], float), np.asarray(rows["rhs"], float)
            exact = np.broadcast_to(np.asarray(rows.get("atol", 0.)), rhs.shape) == 0
            equations.extend(matrix[exact])
            targets.extend(rhs[exact])

    exact_rows(domain)
    return equations, targets


def _check_chart(forward, shift, inverse, back, domain):
    """Verify a chart on the exact affine set, retaining tolerance bands as dimensions."""
    equations, targets = _exact_region_rows(domain)
    n = forward.shape[1]
    if equations:
        E, rhs = np.asarray(equations), np.asarray(targets)
        # Constraint row scaling is a choice of residual units, not its rank.
        scale = np.max(abs(E), axis=1)
        if np.any((scale == 0) & (rhs != 0)):
            raise ValueError("Input chart has an inconsistent exact affine source set")
        active = scale != 0
        E, rhs = E[active] / scale[active, None], rhs[active] / scale[active]
        _, singular, vh = np.linalg.svd(E, full_matrices=True)
        rank = int(np.sum(singular > np.finfo(float).eps * max(E.shape) * singular[0])) if len(singular) else 0
        tangent = vh[rank:].T
        anchor = np.linalg.lstsq(E, rhs, rcond=None)[0] if len(E) else np.zeros(n)
    else:
        E, rhs = np.empty((0, n)), np.empty(0)
        tangent, anchor = np.eye(n), np.zeros(n)

    def equal(actual, expected, magnitude, *, identity=False):
        # Every residual has its own arithmetic bound. A large unrelated axis
        # cannot make an incorrect inverse acceptable; overflow is unverified.
        with np.errstate(over="ignore", invalid="ignore"):
            tolerance = 128 * np.finfo(float).eps * magnitude
        if identity and np.any(tolerance > np.sqrt(np.finfo(float).eps) * np.maximum(1., abs(expected))):
            raise ValueError("Input chart reversibility is numerically unresolved; declare better-conditioned coordinates")
        if (not np.isfinite(actual).all() or not np.isfinite(tolerance).all()
                or not np.all(abs(actual - expected) <= tolerance)):
            raise ValueError("Input map is not invertible on the declared affine source set; it is not a chart")

    with np.errstate(over="ignore", invalid="ignore"):
        F, G, t, a = abs(forward), abs(inverse), abs(tangent), abs(anchor)
        identity = np.eye(forward.shape[0])
        equal(forward @ inverse, identity, F @ G + identity, identity=True)
        equal(forward @ back + shift, np.zeros_like(shift), F @ abs(back) + abs(shift))
        equal(inverse @ (forward @ tangent), tangent, G @ (F @ t) + t, identity=True)
        equal(inverse @ (forward @ anchor + shift) + back, anchor,
              G @ (F @ a + abs(shift)) + abs(back) + a)
        equal(E @ anchor, rhs, abs(E) @ a + abs(rhs))


def validate_input_geometry(geometry, variables):
    """One frozen geometry boundary for preparation and current saved predictions."""
    from .domains import check_region_definition, validate_bounds

    if geometry is None:
        return
    if not isinstance(geometry, dict) or geometry.get("schema_version") != 1:
        raise ValueError("Unsupported frozen input geometry")
    source = geometry["source_variables"]
    columns = [v["column"] for v in source]
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Frozen geometry source columns must be distinct and nonempty")
    for variable in [*source, *variables]:
        if variable.get("domain") is not None:
            validate_bounds(variable["domain"])
        quantity_role(variable)

    def same_quantities(declarations, units, roles=None):
        if not isinstance(units, dict) or set(units) != {v["column"] for v in declarations}:
            raise ValueError("Frozen geometry units differ from their declared columns")
        if roles is not None and (not isinstance(roles, dict) or set(roles) != set(units)):
            raise ValueError("Frozen geometry roles differ from their declared columns")
        for variable in declarations:
            role = quantity_role(variable)
            declared = quantity_role({"unit": units[variable["column"]],
                                      "coordinate_role": None if roles is None else roles[variable["column"]]})
            if roles is not None and role != declared:
                raise ValueError("Frozen geometry quantity roles differ")
            if quantity_coefficients(units[variable["column"]], variable.get("unit"), role, require_exact=True) != (1, 0):
                raise ValueError("Frozen geometry unit coordinates differ")

    def region_definition(region):
        if region.get("kind") == "intersection":
            if region.get("columns") != columns or not region.get("regions"):
                raise ValueError("Frozen source intersection has different columns or no regions")
            for child in region["regions"]:
                region_definition(child)
        else:
            check_region_definition(region, columns)
        if "units" in region:
            same_quantities(source, region["units"], region.get("coordinate_roles"))

    region_definition(geometry["domain"])
    mapping = geometry.get("map")
    if mapping is None:
        if [v["column"] for v in variables] != columns:
            raise ValueError("Unmapped frozen input columns differ")
        same_quantities(source, {v["column"]: v.get("unit") for v in variables},
                        {v["column"]: quantity_role(v) for v in variables})
        if any(a.get("quantity_kind") != b.get("quantity_kind") for a, b in zip(source, variables, strict=True)):
            raise ValueError("Unmapped frozen input quantity kinds differ")
        return
    if (mapping.get("kind") != "affine_chart" or mapping.get("source_columns") != columns
            or mapping.get("target_columns") != [v["column"] for v in variables]):
        raise ValueError("Frozen chart source/target columns or order differ")
    same_quantities(source, mapping["source_units"])
    same_quantities(variables, mapping["target_units"])
    forward, shift = _affine_array(mapping["forward"], len(source), len(variables))
    inverse, back = _affine_array(mapping["inverse"], len(variables), len(source))
    _check_chart(forward, shift, inverse, back, geometry["domain"])


def freeze_input_geometry(config, source_variables):
    """Resolve source units/domain once, then a declared reversible affine chart.

    Learned native normalization remains adapter-owned. A projection that is
    not invertible on the declared set is not silently accepted as a chart.
    """
    from .domains import check_region_definition, freeze_region, intersect_bounds

    source_variables = [dict(variable) for variable in source_variables]
    columns = [v["column"] for v in source_variables]
    data = config["data"]
    raw = deepcopy(config.get("domain") or {})
    expected = raw.get("columns", columns)
    if expected != columns:
        raise ValueError("Original domain columns must match the observed input order")
    raw["columns"] = columns
    raw.setdefault("space_id", "source_inputs")
    raw.setdefault("kind", "box" if any(v.get("domain") is not None for v in source_variables) else "observed")
    raw.setdefault("units", {c: data["source_units"].get(c, data["units"].get(c)) for c in columns})
    raw.setdefault("coordinate_roles", {c: data["coordinate_roles"].get(c) for c in columns})
    if set(raw["units"]) != set(columns) or set(raw["coordinate_roles"]) != set(columns):
        raise ValueError("Original domain units/roles must describe its exact columns")
    for v in source_variables:
        if raw["coordinate_roles"][v["column"]] != v.get("coordinate_role"):
            raise ValueError("Domain and input coordinates have different value/difference roles")
    maps = []
    for v in source_variables:
        maps.append(quantity_coefficients(raw["units"][v["column"]], v.get("unit"), v.get("coordinate_role")))
    if raw["kind"] == "extension" and any(pair != (1, 0) for pair in maps):
        raise ValueError(
            "Declare an extension domain in canonical coordinates; callback unit conversion is not inferred"
        )
    check_region_definition(raw, columns)
    raw = freeze_region(raw)
    literals = config.get("_declared_literals", {})
    declared_domains = [{**deepcopy(raw), **deepcopy(literals.get("domain") or {})}]
    source_bounds = data.get("source_domain", {})
    source_bounds = {**source_bounds, **literals.get("data", {}).get("domain", {})}
    axes = [deepcopy(source_bounds.get(variable["column"], variable.get("domain"))) for variable in source_variables]
    if any(bounds is not None for bounds in axes):
        declared_domains.append({
            "kind": "box", "columns": columns, "bounds": axes,
            "units": {
                column: (data["source_units"].get(column, data["units"].get(column))
                         if column in source_bounds else data["units"].get(column))
                for column in columns
            },
        })
    if "bounds" in raw:
        bounds = []
        for limits, variable, (scale, _) in zip(declared_domains[0]["bounds"], source_variables, maps, strict=True):
            values = None if limits is None else [
                None if x is None else convert_quantity(x, raw["units"][variable["column"]], variable.get("unit"),
                                                        variable.get("coordinate_role")) for x in limits
            ]
            bounds.append(values if values is None or scale > 0 else values[::-1])
        raw["bounds"] = bounds
    else:
        raw["bounds"] = [v.get("domain") for v in source_variables]
    for i, variable in enumerate(source_variables):
        raw["bounds"][i] = intersect_bounds(variable.get("domain"), raw["bounds"][i])
    for field in ("equalities", "inequalities"):
        if raw.get(field):
            rows = raw[field]
            authored = declared_domains[0][field]
            matrix = [[Fraction(str(value)) / scale for value, (scale, _) in zip(row, maps, strict=True)]
                      for row in authored["matrix"]]
            rows["matrix"] = [[float(value) for value in row] for row in matrix]
            rows["rhs"] = [float(Fraction(str(rhs)) + sum(value * origin for value, (_, origin) in zip(row, maps, strict=True)))
                           for rhs, row in zip(authored["rhs"], matrix, strict=True)]
    if raw.get("validation_points"):
        points = np.asarray(raw["validation_points"], dtype=float)
        if points.ndim != 2 or points.shape[1] != len(columns):
            raise ValueError("Provided domain points must use its original column order")
        raw["validation_points"] = np.column_stack([
            convert_quantity(points[:, index], raw["units"][variable["column"]], variable.get("unit"),
                             variable.get("coordinate_role"))
            for index, variable in enumerate(source_variables)
        ]).tolist()
    raw["units"] = {v["column"]: v.get("unit") for v in source_variables}
    geometry = {"schema_version": 1, "source_variables": source_variables, "domain": raw,
                "declared_domains": declared_domains, "map": None}
    mapping = deepcopy(config.get("input_map"))
    if mapping is None:
        validate_input_geometry(geometry, source_variables)
        return geometry, source_variables
    allowed = {
        "kind",
        "space_id",
        "source_columns",
        "source_units",
        "target_columns",
        "target_units",
        "target_roles",
        "target_quantity_kinds",
        "forward",
        "inverse",
    }
    if not isinstance(mapping, dict) or set(mapping) - allowed or mapping.get("kind") != "affine_chart":
        raise ValueError("Current portable input map is an explicitly declared affine_chart")
    if mapping.get("source_columns", columns) != columns:
        raise ValueError("Chart source columns differ from original inputs")
    target_columns = mapping["target_columns"]
    if not target_columns or len(set(target_columns)) != len(target_columns):
        raise ValueError("Chart target columns must be nonempty and unique")
    source_units = mapping.get("source_units", {c: data["source_units"].get(c, data["units"].get(c)) for c in columns})
    target_units = mapping["target_units"]
    if set(source_units) != set(columns) or set(target_units) != set(target_columns):
        raise ValueError("Chart source/target units need their exact column names")
    target_roles = mapping.get("target_roles", {})
    kinds = mapping.get("target_quantity_kinds", {})
    validate_quantity_kinds(kinds, target_columns, "input_map.target_quantity_kinds")
    if set(target_roles) - set(target_columns):
        raise ValueError("Chart roles refer to unknown target coordinates")
    variables = [
        {
            "id": f"x{i}",
            "column": c,
            "unit": canonical_unit(target_units[c]),
            "domain": None,
            "coordinate_role": quantity_role({"unit": target_units[c], "coordinate_role": target_roles.get(c)}),
            **({"quantity_kind": kinds[c]} if kinds.get(c) is not None else {}),
        }
        for i, c in enumerate(target_columns)
    ]
    _affine_array(mapping["forward"], len(columns), len(variables))
    _affine_array(mapping["inverse"], len(variables), len(columns))
    literal_map = literals.get("input_map") or {}
    geometry["declared_map"] = {"source_units": deepcopy(source_units), "target_units": deepcopy(target_units),
                                **{name: deepcopy(literal_map.get(name, mapping[name])) for name in ("forward", "inverse")}}
    chart_schema = {"input_geometry": geometry, "variables": variables,
                    "unit_coordinates": {"unit_definitions": data.get("unit_definitions", {})}}
    chart = {}
    for direction in ("forward", "inverse"):
        compiled = exact_chart(chart_schema, direction, require_exact=False)
        chart[direction] = {"matrix": [[float(value) for value in row] for row in compiled["matrix"]],
                            "offset": [float(value) for value in compiled["offset"]]}
    geometry["map"] = {
        "kind": "affine_chart",
        "source_space": raw["space_id"],
        "source_columns": columns,
        "source_units": raw["units"],
        "target_space": mapping.get("space_id", "execution_inputs"),
        "target_columns": target_columns,
        "target_units": {v["column"]: v["unit"] for v in variables},
        **chart,
    }
    validate_input_geometry(geometry, variables)
    return geometry, variables


def measurement_projection(X, geometry):
    """Project raw noisy source observations, preserving their applicability mask.

    Projection does not turn an out-of-domain observation into a valid normal
    prediction. Callers retain the original source values for the likelihood.
    """
    from .domains import region_mask, within_bounds

    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("Measurement source coordinates must be a finite row matrix")
    if geometry is None:
        return X.copy(), np.ones(len(X), dtype=bool)
    source = geometry["source_variables"]
    if X.shape[1] != len(source):
        raise ValueError("Measurement source coordinate shape differs")
    valid = region_mask(X, geometry["domain"])
    for i, variable in enumerate(source):
        valid &= within_bounds(X[:, i], variable.get("domain"))
    mapping = geometry.get("map")
    result = X.copy()
    if mapping is not None:
        targets = mapping["target_columns"]
        forward, shift = _affine_array(mapping["forward"], X.shape[1], len(targets))
        inverse, back = _affine_array(mapping["inverse"], len(targets), X.shape[1])
        with np.errstate(all="ignore"):
            result = X @ forward.T + shift
            recovered = result @ inverse.T + back
        if len(targets) < X.shape[1]:
            valid &= (recovered == X).all(axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Measurement coordinate projection is not representable")
    return result, valid


def latent_affine_support(schema, measured_inputs, centers, *, bounds=None):
    """Eliminate stated exact source equalities and non-stochastic site inputs.

    The initial point is an affine projection only. Bounds, nonzero-tolerance
    bands, inequalities, and all remaining physical conditions stay with the
    likelihood solver and the ordinary Prediction/domain boundary.
    """
    source = input_variables(schema)
    columns = [v["column"] for v in source]
    centers = np.asarray(centers, dtype=float)
    if centers.ndim != 2 or centers.shape[1] != len(source) or not np.isfinite(centers).all():
        raise ValueError("Latent centers must be finite source-coordinate rows")
    measured = [columns.index(c) if isinstance(c, str) and c in columns else c for c in measured_inputs]
    if len(set(measured)) != len(measured) or any(type(i) is not int or not 0 <= i < len(source) for i in measured):
        raise ValueError("Measured inputs must be distinct declared source columns/indices")
    geometry = schema.get("input_geometry")
    mapping = (geometry or {}).get("map")
    if mapping is not None:
        validate_input_geometry(geometry, schema["variables"])
        basis, anchor = _affine_array(mapping["inverse"], len(schema["variables"]), len(source))
    else:
        basis, anchor = np.eye(len(source)), np.zeros(len(source))
    equations, rhs = _exact_region_rows(geometry["domain"]) if geometry else ([], [])
    targets = [np.full(len(centers), value) for value in rhs]
    for i in set(range(len(source))) - set(measured):
        row = np.zeros(len(source))
        row[i] = 1.
        equations.append(row)
        targets.append(centers[:, i].copy())

    def fixed_bounds(region):
        if region.get("kind") == "intersection":
            for child in region["regions"]:
                fixed_bounds(child)
        for i, bounds in enumerate(region.get("bounds", [])):
            if bounds is not None and bounds[0] is not None and bounds[0] == bounds[1]:
                row = np.zeros(len(source))
                row[i] = 1.
                equations.append(row)
                targets.append(np.full(len(centers), bounds[0]))

    if geometry:
        fixed_bounds(geometry["domain"])
    fixed_bounds({"bounds": [v.get("domain") for v in source]})
    if bounds is not None:
        from .domains import validate_bounds

        if len(bounds) != len(source):
            raise ValueError("Latent source bounds differ from the source columns")
        for bound in bounds:
            if bound is not None:
                validate_bounds(bound)
        fixed_bounds({"bounds": bounds})
    origin = np.broadcast_to(anchor, centers.shape).copy()
    rank = 0
    if equations:
        matrix = np.asarray(equations, dtype=float)
        right = np.asarray(targets, dtype=float).T
        with np.errstate(all="ignore"):
            residual = right - origin @ matrix.T
            reduced = matrix @ basis
        scale = np.maximum(abs(reduced).max(axis=1, initial=0.), abs(matrix).max(axis=1, initial=0.))
        zero = scale == 0
        if np.any(residual[:, zero] != 0):
            raise ValueError("Exact latent source equalities are inconsistent")
        reduced, residual = reduced[~zero] / scale[~zero, None], residual[:, ~zero] / scale[~zero]
        if not np.isfinite(reduced).all() or not np.isfinite(residual).all():
            raise ValueError("Latent affine parameterization is not representable")
        _, singular, vh = np.linalg.svd(reduced, full_matrices=True)
        cutoff = np.finfo(float).eps * max(reduced.shape, default=0) * (singular[0] if len(singular) else 0.)
        rank = int(np.count_nonzero(singular > cutoff))
        particular = np.linalg.lstsq(reduced, residual.T, rcond=None)[0].T
        error = particular @ reduced.T - residual
        magnitude = abs(particular) @ abs(reduced).T + abs(residual)
        if not np.all(abs(error) <= 128 * np.finfo(float).eps * magnitude):
            raise ValueError("Exact latent source equalities cannot be satisfied for these site inputs")
        origin += particular @ basis.T
        basis = basis @ vh[rank:].T
    initial = np.linalg.lstsq(basis, (centers - origin).T, rcond=None)[0].T if basis.shape[1] else np.empty((len(centers), 0))
    if not np.isfinite(origin).all() or not np.isfinite(basis).all() or not np.isfinite(initial).all():
        raise ValueError("Latent affine support is not representable")
    return {"origin": origin, "basis": basis, "initial": initial, "source_columns": columns,
            "eliminated_rank": rank, "coordinates": "source working quantities; chart inverse then exact equality/nullspace coordinates",
            "initial_scope": "Least-squares projection onto exact affine support only; remaining physical feasibility is solver-checked"}


def map_input_values(X, geometry, *, allow_invalid=False, check_domain=True):
    """Map source working values, retaining finiteness and chart reversibility.

    Noisy observed EIV coordinates may explicitly skip physical membership;
    latent inputs and normal Prediction calls retain the default domain check.
    """
    from .domains import region_mask, validate_input_domain, within_bounds

    X = np.asarray(X, dtype=float)
    if allow_invalid:
        valid = np.isfinite(X).all(axis=1)
        if check_domain and valid.any():
            valid[valid] = region_mask(X[valid], geometry["domain"])
        if check_domain:
            for index, variable in enumerate(geometry["source_variables"]):
                valid &= within_bounds(X[:, index], variable.get("domain"))
    else:
        if not np.isfinite(X).all():
            raise ValueError("Input coordinates must be finite")
        if check_domain:
            validate_input_domain(X, geometry["source_variables"])
        if check_domain and not region_mask(X, geometry["domain"]).all():
            raise ValueError("Input is outside the declared original-coordinate domain")
    mapping = geometry.get("map")
    result = X
    if mapping is not None:
        forward = mapping["forward"]
        with np.errstate(over="ignore", invalid="ignore"):
            result = X @ np.asarray(forward["matrix"]).T + np.asarray(forward["offset"])
            if result.shape[1] < X.shape[1]:
                inverse = mapping["inverse"]
                recovered = result @ np.asarray(inverse["matrix"]).T + np.asarray(inverse["offset"])
                reversible = (recovered == X).all(axis=1)
                if allow_invalid:
                    valid &= reversible
                elif not reversible.all():
                    raise ValueError(
                        "Input chart cannot preserve these original-coordinate observations; "
                        "choose reversible coordinates or retain all input dimensions"
                    )
    if allow_invalid:
        return np.where((valid & np.isfinite(result).all(axis=1))[:, None], result, np.nan)
    if not np.isfinite(result).all():
        raise ValueError("Input coordinate map produced nonfinite values")
    return result


def _observation_maps(schema, variables, supplied, required, *, calibrate=True):
    """Resolve each observed value into the coordinate of a declaration."""
    maps, exact = [], []
    for variable, source, target in zip(variables, supplied, required, strict=True):
        role = quantity_role(variable)
        calibrated = calibrate and authored_calibration(schema, variable, role) is not None

        def resolve(strict):
            if not calibrated:
                return quantity_coefficients(source, target, role, require_exact=strict)
            scale, offset = public_to_working_coefficients(
                schema, variable, source_unit=source, require_exact=strict,
            )
            slope, origin = quantity_coefficients(variable.get("unit"), target, role, require_exact=strict)
            return slope * scale, slope * offset + origin

        try:
            coefficients = resolve(True)
        except UnresolvedUnitConversion:
            maps.append(resolve(False))
            exact.append(False)
        else:
            maps.append(coefficients)
            exact.append(True)
    return maps, exact


def _reading_bounds(readings, bounds, scale, offset, exact):
    from .domains import observation_bounds

    accepted = np.ones(len(readings), dtype=bool)
    decided = np.ones(len(readings), dtype=bool)
    for endpoint, direction in zip(observation_bounds(bounds), (1, -1), strict=True):
        if endpoint is None:
            continue
        signs = affine_reading_signs(readings, (scale,), offset - endpoint, exact=exact)
        decided &= np.isfinite(signs)
        accepted &= ~(signs * direction < 0)
    return accepted, decided


def target_observation_membership(readings, schema, target, supplied):
    """Check a rounded measurement against the originally declared target bounds."""
    accepted = np.ones(len(readings), dtype=bool)
    decided = np.ones(len(readings), dtype=bool)
    with unit_policy(schema):
        for declaration in target_domain_declarations({**schema, "target": target}):
            [(scale, offset)], [exact] = _observation_maps(schema, [target], [supplied], [declaration["unit"]])
            inside, known = _reading_bounds(readings[:, None], declaration["bounds"], scale, offset, exact)
            accepted &= inside
            decided &= known
    return accepted, decided


def observation_region_mask(readings, schema, bounds, *, supplied=None):
    """Classify literal observation rows in the Study's declared public region."""
    accepted = np.ones(len(readings), dtype=bool)
    if not bounds:
        return accepted
    variables = input_variables(schema)
    columns = [variable["column"] for variable in variables]
    if readings.shape != (len(readings), len(columns)):
        raise ValueError("Region readings do not align with the declared input columns")
    with unit_policy(schema):
        required = [public_unit(schema, variable) for variable in variables]
        source = required if supplied is None else [supplied[name] for name in columns]
        maps, exact = _observation_maps(schema, variables, source, required, calibrate=False)
        for i, (name, (scale, offset)) in enumerate(zip(columns, maps, strict=True)):
            if name not in bounds:
                continue
            inside, decided = _reading_bounds(readings[:, i:i+1], bounds[name], scale, offset, exact[i])
            if not decided.all():
                raise ValueError(f"Observation membership in the named region is unresolved for {name!r}")
            accepted &= inside
    return accepted


def _observed_region(readings, source, schema, variables, supplied, region):
    from .domains import region_mask

    accepted = np.ones(len(readings), dtype=bool)
    decided = np.ones(len(readings), dtype=bool)
    if region["kind"] == "intersection":
        for child in region["regions"]:
            inside, known = _observed_region(readings, source, schema, variables, supplied, child)
            accepted &= inside
            decided &= known
        return accepted, decided
    if region["kind"] == "extension":
        return region_mask(source, region), decided
    bounds = region.get("bounds", [None] * len(variables))
    if not any(value is not None for value in bounds) and not (region.get("equalities") or region.get("inequalities")):
        return accepted, decided
    units = region.get("units", {})
    required = [units.get(variable["column"], variable.get("unit")) for variable in variables]
    maps, exact = _observation_maps(schema, variables, supplied, required)
    for i, (limits, (scale, offset)) in enumerate(zip(bounds, maps, strict=True)):
        if limits is not None:
            inside, known = _reading_bounds(readings[:, i:i+1], limits, scale, offset, exact[i])
            accepted &= inside
            decided &= known
    for field in ("equalities", "inequalities"):
        rows = region.get(field, {})
        if not rows:
            continue
        inside, known = affine_row_membership(readings, rows, maps, exact, equality=field == "equalities")
        accepted &= inside
        decided &= known
    return accepted, decided


def affine_row_membership(readings, rows, maps, exact, *, equality):
    accepted = np.ones(len(readings), dtype=bool)
    decided = np.ones(len(readings), dtype=bool)
    tolerance = np.broadcast_to(rows.get("atol", 0), (len(rows["rhs"]),))
    for row, rhs, limit in zip(rows["matrix"], rows["rhs"], tolerance, strict=True):
        weights = [Fraction(str(value)) for value in row]
        coefficients = [weight * scale for weight, (scale, _) in zip(weights, maps, strict=True)]
        bias = sum(weight * offset for weight, (_, offset) in zip(weights, maps, strict=True)) - Fraction(str(rhs))
        precise = all(known or not weight for known, weight in zip(exact, weights, strict=True))
        directions = (1, -1) if equality else (1,)
        for direction in directions:
            signs = affine_reading_signs(readings, [direction * coefficient for coefficient in coefficients],
                                         direction * bias - Fraction(str(limit)), exact=precise)
            decided &= np.isfinite(signs)
            accepted &= ~(signs > 0)
    return accepted, decided


def observation_input_reasons(readings, source, schema, supplied):
    """Check original observed values against one candidate's frozen source restrictions."""
    geometry = schema.get("input_geometry") or {}
    originals = input_variables(schema)
    with unit_policy(schema):
        numeric = np.isfinite(source).all(axis=1)
        valid = np.flatnonzero(numeric)
        reasons = np.full(len(readings), None, dtype=object)
        reasons[~numeric] = "input_coordinate_unrepresentable"
        raw = readings[valid]
        authored = geometry.get("declared_domains")
        if authored is None:
            authored = [
                {"kind": "box", "bounds": [v.get("domain") for v in originals]},
                *([geometry["domain"]] if "domain" in geometry else []),
            ]
        accepted = np.ones(len(valid), dtype=bool)
        decided = np.ones(len(valid), dtype=bool)
        for region in authored:
            inside, known = _observed_region(raw, source[valid], schema, originals, supplied, region)
            accepted &= inside
            decided &= known
        reasons[valid[~decided & accepted]] = "input_domain_membership_unresolved"
        reasons[valid[~accepted]] = "outside_declared_input_domain"
    return reasons


def observation_coordinates(readings, schema, supplied, *, allow_invalid_numeric):
    """Keep original domain admission independent of the Float64 execution chart."""
    geometry = schema.get("input_geometry") or {}
    originals = input_variables(schema)
    with unit_policy(schema):
        source_maps = [public_to_working_coefficients(schema, variable, source_unit=unit)
                       for variable, unit in zip(originals, supplied, strict=True)]
        source = np.empty(readings.shape, dtype=float)
        for i, (variable, (scale, offset)) in enumerate(zip(originals, source_maps, strict=True)):
            try:
                source[:, i] = apply_quantity_map(readings[:, i], scale, offset, allow_invalid=allow_invalid_numeric)
            except ValueError as error:
                raise ValueError(f"Expected numeric columns {variable['column']!r} in the requested coordinate: {error}") from error
        reasons = observation_input_reasons(readings, source, schema, supplied)
        if not geometry.get("map"):
            return source, source, reasons
        chart = exact_chart(schema, "forward", require_exact=False)
        matrix = chart["matrix"]
        slopes, offsets = _compose_reading_map(chart, source_maps)
        working = np.column_stack([project_affine_readings(readings, row, bias)
                                   for row, bias in zip(slopes, offsets, strict=True)])
        if len(matrix) < len(originals):
            valid = np.flatnonzero(np.equal(reasons, None))
            raw = readings[valid]
            inverse = exact_chart(schema, "inverse", require_exact=False)
            reversible = np.ones(len(valid), dtype=bool)
            for i, (row, bias) in enumerate(zip(inverse["matrix"], inverse["offset"], strict=True)):
                coefficients = [sum(a * b for a, b in zip(row, column, strict=True))
                                for column in zip(*slopes, strict=True)]
                coefficients[i] -= source_maps[i][0]
                shift = bias + sum(a * b for a, b in zip(row, offsets, strict=True)) - source_maps[i][1]
                if any(coefficients) or shift:
                    reversible &= affine_reading_signs(raw, coefficients, shift) == 0
            reasons[valid[~reversible]] = "input_chart_cannot_preserve_source"
        reasons[~np.isfinite(working).all(axis=1)] = "input_coordinate_unrepresentable"
        return working, source, reasons


def _compose_reading_map(chart, source_maps):
    offsets = [bias + sum(slope * origin for slope, (_, origin) in zip(row, source_maps, strict=True))
               for bias, row in zip(chart["offset"], chart["matrix"], strict=True)]
    slopes = [[slope * scale for slope, (scale, _) in zip(row, source_maps, strict=True)] for row in chart["matrix"]]
    return slopes, offsets


def exact_probe_readings(readings, schema, supplied):
    """Resolve authored coordinates for arithmetic before the Float64 projection."""
    readings = np.asarray(readings, dtype=object)
    variables = input_variables(schema)
    with unit_policy(schema):
        maps = [public_to_working_coefficients(schema, variable, source_unit=unit)
                for variable, unit in zip(variables, supplied, strict=True)]
        if (schema.get("input_geometry") or {}).get("map"):
            slopes, offsets = _compose_reading_map(exact_chart(schema, "forward", require_exact=False), maps)
        else:
            slopes = [[scale if i == j else 0 for j in range(len(maps))] for i, (scale, _) in enumerate(maps)]
            offsets = [offset for _, offset in maps]
        return np.column_stack([
            np.asarray(list(_affine_readings(readings, row, bias)), dtype=object)
            for row, bias in zip(slopes, offsets, strict=True)
        ])


def displaced_readings(readings, direction, distance):
    """Construct the requested physical points before any coordinate rounding."""
    def exact(value):
        return value if isinstance(value, Fraction) else _decimal_fraction(value)

    rows = np.asarray(readings, dtype=object).copy()
    steps = [exact(step) for step in np.broadcast_to(distance, (len(rows),))]
    for i, amount in enumerate(direction):
        if amount:
            slope = exact(amount)
            rows[:, i] = [exact(value) + slope * step for value, step in zip(rows[:, i], steps, strict=True)]
    return rows


def working_direction(schema, direction, supplied):
    """Project a vector through unit scales and the linear part of the chart."""
    variables = input_variables(schema)
    with unit_policy(schema):
        scales = [public_to_working_coefficients(schema, variable, source_unit=unit)[0]
                  for variable, unit in zip(variables, supplied, strict=True)]
        if (schema.get("input_geometry") or {}).get("map"):
            matrix = exact_chart(schema, "forward", require_exact=False)["matrix"]
        else:
            matrix = np.eye(len(variables), dtype=int)
        values = np.asarray([direction], dtype=object)
        return np.asarray([project_affine_readings(values, [a * b for a, b in zip(row, scales, strict=True)], 0)[0]
                           for row in matrix])


def probe_coordinates(readings, schema, supplied=None):
    """Project points and apply a separately declared working region once."""
    if supplied is None:
        supplied = [public_unit(schema, variable) for variable in input_variables(schema)]
    working, source, reasons = observation_coordinates(np.asarray(readings, dtype=object), schema, supplied,
                                                        allow_invalid_numeric=True)
    admitted = input_membership(working, schema, original_domain_checked=True)
    reasons[~admitted & np.equal(reasons, None)] = "outside_declared_execution_input_domain"
    return working, source, reasons


def displacement_resolution(start, end, direction, distance):
    """Check that a represented displacement still resolves the intended working motion."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        expected = np.broadcast_to(distance, (len(start),))[:, None] * direction
        active = direction != 0
        if not active.any():
            return np.zeros(len(start), dtype=bool)
        actual = (end - start)[:, active]
        increment = expected[:, active]
        return (np.isfinite(increment) & (increment != 0) & np.isfinite(actual)
                & (abs(actual - increment) <= 1e-3 * abs(increment))).all(axis=1)


def stencil_resolution(low, center, high, direction, distance):
    return displacement_resolution(low, center, direction, distance) & displacement_resolution(center, high, direction, distance)


def source_input_values(X, geometry):
    """Recover source working coordinates only for a verified reversible chart."""
    if not geometry or not geometry.get("map"):
        return X
    inverse = geometry["map"]["inverse"]
    return np.asarray(X) @ np.asarray(inverse["matrix"]).T + np.asarray(inverse["offset"])


def execution_region(geometry, variables):
    if not geometry:
        return None
    if not geometry.get("map"):
        return geometry["domain"]
    mapping = geometry["map"]
    inverse = mapping["inverse"]
    F = mapping["forward"]
    original_points = np.asarray(geometry["domain"].get("validation_points", []), dtype=float)
    points = (
        (original_points @ np.asarray(F["matrix"]).T + np.asarray(F["offset"])).tolist() if len(original_points) else []
    )
    return {
        "kind": "pullback",
        "columns": [v["column"] for v in variables],
        "space_id": mapping["target_space"],
        "inverse": inverse,
        "source_domain": geometry["domain"],
        "validation_points": points,
    }


def additional_execution_region(schema):
    """After checking original readings, keep restrictions declared in execution coordinates."""
    region = schema.get("execution_domain")
    geometry = schema.get("input_geometry")
    if region is None or geometry is None:
        return region
    original = execution_region(geometry, schema["variables"])

    def remaining(item):
        if item == original:
            return None
        if item["kind"] != "intersection":
            return item
        regions = [restriction for child in item["regions"] if (restriction := remaining(child)) is not None]
        return {**item, "regions": regions} if regions else None

    return remaining(region)


def input_membership(X, schema, *, original_domain_checked=False):
    """Apply working input bounds and the part of the region that still needs checking."""
    from .domains import region_mask, within_bounds

    X = np.asarray(X, dtype=float)
    domain = additional_execution_region(schema) if original_domain_checked else schema["execution_domain"]
    valid = region_mask(X, domain)
    for i, variable in enumerate(schema["variables"]):
        valid &= within_bounds(X[:, i], variable.get("domain"))
    return valid


def mapped_allowed_variables(allowed, geometry, variables):
    """Project a source allow-list through independently usable chart axes."""
    source_ids = [v["id"] for v in geometry["source_variables"]]
    allowed = set(allowed)
    if not allowed <= set(source_ids):
        raise ValueError("Source variable-usage restrictions must use the frozen source axes")
    if allowed == set(source_ids):
        return None

    rows = geometry["map"]["forward"]["matrix"]
    dependencies = [
        {source_id for source_id, coefficient in zip(source_ids, row, strict=True) if coefficient != 0}
        for row in rows
    ]
    separable = {next(iter(dependency)) for dependency in dependencies if len(dependency) == 1}
    if not allowed <= separable:
        raise ValueError("Source variable-usage restrictions require an explicit mapped-expression audit when allowed axes lack independent working axes")
    return [variable["id"] for variable, dependency in zip(variables, dependencies, strict=True) if dependency <= allowed]


def _response_readings(points, columns):
    return np.asarray([[point[column] for column in columns] for point in points], dtype=object).reshape(-1, len(columns))


def _response_path(definition, variables, columns, source_scales):
    feature = columns.index(definition["feature"]) if "feature" in definition else None
    if feature is None:
        direction = [definition["direction"][column] for column in columns]
        path_unit = canonical_unit(definition["path_unit"])
        scale, _ = quantity_coefficients(definition["path_unit"], path_unit, "difference")
    else:
        direction = [int(i == feature) for i in range(len(columns))]
        path_unit, scale = variables[feature].get("unit"), source_scales[feature]
    step = _decimal_fraction(definition["step"])
    signed_step = step if scale > 0 else -step
    readings = _response_readings(definition["points"], columns)
    stencil = tuple(displaced_readings(readings, direction, signed_step * side) for side in (-1, 0, 1))
    return feature, direction, path_unit, scale, step, stencil


def authored_response_batches(constraints, schema):
    """Replay the source readings when applying fixed working probes to another candidate's scope."""
    variables = input_variables(schema)
    columns = [variable["column"] for variable in variables]
    supplied = [public_unit(schema, variable) for variable in variables]
    with unit_policy(schema):
        scales = [public_to_working_coefficients(schema, variable, source_unit=unit)[0]
                  for variable, unit in zip(variables, supplied, strict=True)]
        return {
            "probes": _response_readings(constraints.get("probes", []), columns),
            "response_checks": [_response_path(check, variables, columns, scales)[-1]
                                for check in constraints.get("response_checks", [])],
        }, supplied


def authored_response_membership(readings, working, source, target, supplied):
    """Validate source context changes while retaining the frozen working evaluation points."""
    if target.get("input_geometry") is not None and target["input_geometry"] == source.get("input_geometry"):
        return input_membership(working, target, original_domain_checked=True)
    projected, _, reasons = probe_coordinates(readings, target, supplied)
    return np.equal(reasons, None) & np.equal(projected, working).all(axis=1)


def execution_constraints(constraints, schema, *, train=None):
    """Resolve authored probes and finite displacements in their declared coordinates."""
    from .response_search import response_denominator, response_span, response_stencil

    variables, target = schema["variables"], schema["target"]
    originals = input_variables(schema)
    source = [v["column"] for v in originals]
    columns = [v["column"] for v in variables]
    mapped = bool((schema.get("input_geometry") or {}).get("map"))
    supplied = [public_unit(schema, variable) for variable in originals]
    domain = additional_execution_region(schema)

    def project(points):
        working, _, reasons = probe_coordinates(points, schema, supplied)
        if "outside_declared_input_domain" in reasons:
            raise ValueError("Response point or finite step is outside the declared original-coordinate domain")
        if any(reason is not None for reason in reasons):
            raise ValueError("Response coordinate could not be admitted: " + next(str(reason) for reason in reasons if reason is not None))
        return working

    def dictionaries(points):
        return [dict(zip(columns, values, strict=True)) for values in points.tolist()]

    result = {**constraints, "response_checks": []}
    with unit_policy(schema):
        source_scales = [public_to_working_coefficients(schema, variable, source_unit=unit)[0]
                         for variable, unit in zip(originals, supplied, strict=True)]
        target_scale, target_offset = public_to_working_coefficients(schema, target)
        bounds = [None if value is None else apply_quantity_map(value, target_scale, target_offset)
                  for value in constraints.get("response_bounds", [None, None])]
        result["response_bounds"] = bounds if target_scale > 0 else bounds[::-1]
        exact_bounds = [None if value is None else str(_decimal_fraction(value) * target_scale + target_offset)
                        for value in constraints.get("response_bounds", [None, None])]
        result["exact_response_bounds"] = exact_bounds if target_scale > 0 else exact_bounds[::-1]
        result["exact_target_domain"] = [None if value is None else str(value)
                                         for value in target_axis_bounds(schema, require_exact=False)]
        probes = _response_readings(constraints.get("probes", []), source)
        result["probes"] = dictionaries(project(probes)) if len(probes) else []
        if len(probes):
            result["exact_probes"] = [[str(value) for value in row] for row in exact_probe_readings(probes, schema, supplied)]
        centered = None
        if train is not None and constraints.get("response_checks"):
            centered = np.column_stack([apply_quantity_map(
                [_decimal_fraction(value) - _decimal_fraction(values[0]) for value in values], scale, 0,
            ) for values, scale in zip(np.asarray(train).T, source_scales, strict=True)])
        for definition in constraints.get("response_checks", []):
            request = dict(definition)
            feature, direction, path_unit, scale, step, stencil = _response_path(definition, originals, source, source_scales)
            low, center, high = map(project, stencil)
            request["step"] = apply_quantity_map(step, abs(scale), 0)
            response_denominator(request["step"], request["order"])
            projected = working_direction(schema, direction, supplied) / float(scale)
            if not stencil_resolution(low, center, high, projected, request["step"]).all():
                raise ValueError("Response stencil collapses or its displacement is unresolved at the declared step")
            factor = target_scale / scale ** request["order"]
            request["tolerance"] = apply_quantity_map(definition["tolerance"], abs(factor), 0)
            request["exact_tolerance"] = str(_decimal_fraction(definition["tolerance"]) * abs(factor))
            request["sign"] *= 1 if factor > 0 else -1
            request["points"] = dictionaries(center)
            request["working_stencil"] = [part.tolist() for part in (low, center, high)]
            request["exact_working_stencil"] = [
                [[str(value) for value in row] for row in exact_probe_readings(part, schema, supplied)]
                for part in stencil
            ]
            request["exact_step"] = str(abs(scale) * step)
            normalized = [float(_decimal_fraction(value) * coefficient / scale)
                          for value, coefficient in zip(direction, source_scales, strict=True)]
            if mapped or feature is None:
                request.pop("feature", None)
                request["direction"] = dict(zip(columns, projected.tolist(), strict=True))
                request["path_unit"] = path_unit
            if mapped:
                request["source_direction"] = dict(zip(source, normalized, strict=True))
            if centered is not None:
                request["train_span"] = response_span(centered, np.asarray(normalized), request["step"])
            response_stencil(variables, request, domain=domain)
            result["response_checks"].append(request)
    return result


def intersect_input_geometry(source, requested):
    """Retain source restrictions; incompatible charts need an explicit new view."""
    if source is None:
        return deepcopy(requested)
    if requested is None:
        return deepcopy(source)

    def signature(g):
        return [(v["column"], v.get("unit"), v.get("coordinate_role"), v.get("quantity_kind"))
                for v in g["source_variables"]]

    if source.get("map") != requested.get("map") or signature(source) != signature(requested):
        raise ValueError("Source and requested input maps differ; an explicit coordinate-composition view is required")
    result = dict(requested)
    if source["domain"] != requested["domain"]:
        result["domain"] = {
            "kind": "intersection",
            "columns": requested["domain"]["columns"],
            "space_id": requested["domain"]["space_id"],
            "regions": [deepcopy(source["domain"]), deepcopy(requested["domain"])],
        }
    declared = list(source.get("declared_domains", [source["domain"]]))
    for domain in requested.get("declared_domains", [requested["domain"]]):
        if domain not in declared:
            declared.append(domain)
    result["declared_domains"] = deepcopy(declared)
    return result


def check_source_coordinates(source, requested):
    """A saved working expression cannot acquire a different numeric calibration.

    Ordinary declared unit conversions may differ between observation tables.
    Compare the residual affine calibration after removing that conversion,
    not directory names, provenance fields or domain bounds. Source
    applicability is intersected separately. Return the compatible frozen
    unit definitions, including labels used only by saved coefficients.
    """
    original_units = (source.get("unit_coordinates") or {}).get("unit_definitions", {})
    receiving_units = (requested.get("unit_coordinates") or {}).get("unit_definitions", {})
    if not isinstance(original_units, dict) or not isinstance(receiving_units, dict):
        raise ValueError("Saved unit definitions must be a mapping")
    if any(original_units[name] != receiving_units[name] for name in original_units.keys() & receiving_units.keys()):
        raise ValueError("Saved and receiving unit definitions disagree")
    definitions = {**original_units, **receiving_units}
    if original_units and receiving_units and definitions != original_units and definitions != receiving_units:
        with unit_policy(requested, definitions=definitions):
            pass  # Check normalized aliases across declarations as well.

    def coordinates(schema):
        result = []
        with unit_policy(schema):
            for definition in [*input_variables(schema), schema["target"]]:
                role = quantity_role(definition)
                public = public_unit(schema, definition)
                frozen = frozen_coordinate(schema, definition)
                nominal_scale, nominal_offset = quantity_conversion(public, definition.get("unit"), role)
                scale, offset = (frozen["scale"], frozen["offset"]) if frozen is not None else \
                    (nominal_scale, nominal_offset)
                calibration_scale = Fraction(float(scale)) / Fraction(float(nominal_scale))
                calibration_offset = Fraction(float(offset)) - calibration_scale * Fraction(float(nominal_offset))
                label = definition.get("unit")
                result.append((definition["column"], label, unit_spec(label), role, definition.get("quantity_kind"),
                               calibration_scale, calibration_offset))
            working = [(v.get("unit"), unit_spec(v.get("unit"))) for v in schema["variables"]]
        return result, working

    if coordinates(source) != coordinates(requested):
        raise ValueError(
            "Frozen source numeric coordinate map differs from the requested Study; "
            "explicit coordinate conversion is required before import"
        )
    original = (source.get("input_geometry") or {}).get("map")
    current = (requested.get("input_geometry") or {}).get("map")
    if original != current:
        raise ValueError(
            "Frozen source input chart differs from the requested Study; "
            "explicit coordinate conversion is required before import"
        )
    return definitions


def request_coordinates(schema):
    """Freeze the public coordinate view of a request, independently of its domain."""
    def quantity(definition):
        return {"column": definition["column"], "unit": definition.get("unit"),
                "coordinate_role": quantity_role(definition),
                **({"quantity_kind": definition["quantity_kind"]} if definition.get("quantity_kind") is not None else {})}

    geometry = schema.get("input_geometry")
    return {
        "variables": [quantity(variable) for variable in schema["variables"]],
        "target": quantity(schema["target"]),
        "input_geometry": {"source_variables": [quantity(variable) for variable in input_variables(schema)],
                           "map": deepcopy(geometry.get("map"))} if geometry else None,
        "unit_coordinates": deepcopy(schema.get("unit_coordinates", {})),
        "public_units": {item["column"]: public_unit(schema, item)
                         for item in [*input_variables(schema), schema["target"]]},
    }


def in_request_coordinates(schema, source):
    """Keep the saved public values and increments over the current working quantities."""
    if source is None:
        return schema
    if (not isinstance(source, dict)
            or set(source) != {"variables", "target", "input_geometry", "unit_coordinates", "public_units"}):
        raise ValueError("An analysis needs its frozen public coordinate declaration")
    try:
        definitions = check_source_coordinates(source, schema)
        coordinates = source["unit_coordinates"]
        if (schema.get("unit_coordinates", {}) == coordinates
                and all(public_unit(schema, item) == source["public_units"].get(item["column"])
                        for item in [*input_variables(schema), schema["target"]])):
            return schema
        bound = {**schema, "public_units": source["public_units"],
                 "unit_coordinates": {**coordinates, "unit_definitions": definitions}}
        from .data import validate_model_coordinates
        validate_model_coordinates(bound)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("Invalid frozen analysis coordinates") from error
    return bound


def resolve_prediction_schema(record, context):
    """Compose source restrictions once, before binding an executable subject."""
    from .domains import intersect_bounds, validate_bounds

    frozen = record.get("applicable_schema", record.get("source_schema"))
    definitions = check_source_coordinates(frozen, context) if frozen is not None else {}
    source = record.get("applicable_schema", record)
    schema = {key: deepcopy(context[key]) for key in (
        "variables", "target", "unit_coordinates", "public_units", "feature_ranges",
        "equation_check_policy", "equation_check_subject_sha256",
    ) if key in context}
    coordinates = schema.get("unit_coordinates", {}) or {}
    if definitions and definitions != coordinates.get("unit_definitions", {}):
        schema["unit_coordinates"] = {**coordinates, "unit_definitions": deepcopy(definitions)}
    if "public_units" not in schema:
        schema["public_units"] = deepcopy(context.get("config", {}).get("data", {}).get("source_units", {}))
    schema["variables"] = [dict(variable) for variable in schema["variables"]]
    schema["target"] = dict(schema["target"])
    target_domains = list(target_domain_declarations(context))
    for declaration in target_domain_declarations(frozen if frozen is not None else source):
        if declaration not in target_domains:
            target_domains.append(declaration)
    schema["declared_target_domains"] = deepcopy(target_domains)
    for field in ("variables", "target"):
        original = source.get(field, schema[field])
        original = original if field == "variables" else [original]
        execution = schema[field] if field == "variables" else [schema[field]]
        if len(original) != len(execution) or any(
            a.get("column") != b.get("column") or (field == "variables" and a.get("id") != b.get("id"))
            for a, b in zip(original, execution, strict=True)
        ):
            raise ValueError("Prediction schema differs from its bound input/target order")
        for a, b in zip(original, execution, strict=True):
            role = quantity_role(a)
            if role != quantity_role(b):
                raise ValueError("Prediction schema differs from its bound quantity roles")
            if a.get("quantity_kind") != b.get("quantity_kind"):
                raise ValueError("Prediction schema differs from its bound quantity kinds")
            if quantity_coefficients(a.get("unit"), b.get("unit"), role, require_exact=True) != (1, 0):
                raise ValueError("Prediction schema differs from its bound unit coordinates")
            bounds = intersect_bounds(a.get("domain"), b.get("domain"))
            if bounds is not None:
                validate_bounds(bounds)
            b["domain"] = bounds
    geometry = source.get("input_geometry", record.get("source_schema", {}).get("input_geometry"))
    schema["input_geometry"] = intersect_input_geometry(geometry, context.get("input_geometry"))
    schema["execution_domain"] = execution_region(schema["input_geometry"], schema["variables"])
    if record.get("kind") == "ensemble":
        schema["member_target_domain"] = deepcopy(
            source.get("member_target_domain") if "applicable_schema" in record
            else record.get("target", {}).get("domain")
        )
    return schema


def prediction_schema(record):
    """Read the complete schema fixed when the prediction was bound."""
    if "applicable_schema" not in record:
        raise ValueError("Prediction requires a bound applicable_schema; bind the declaration before saving")
    return deepcopy(record["applicable_schema"])


def exact_chart(context, direction, *, require_exact=True):
    """Compose the original chart without intermediate rounding."""
    geometry = context["input_geometry"]
    declaration = geometry.get("declared_map")
    if declaration is None:
        raise NotImplementedError("Exact chart composition requires its original declaration")
    if direction == "forward":
        inputs, outputs = geometry["source_variables"], context["variables"]
        source_units, target_units = declaration["source_units"], declaration["target_units"]
    else:
        inputs, outputs = context["variables"], geometry["source_variables"]
        source_units, target_units = declaration["target_units"], declaration["source_units"]
    raw = declaration[direction]
    with unit_policy(context):
        input_maps = [quantity_coefficients(source_units[v["column"]], v.get("unit"), quantity_role(v),
                                            require_exact=require_exact) for v in inputs]
        output_maps = [quantity_coefficients(target_units[v["column"]], v.get("unit"), quantity_role(v),
                                             require_exact=require_exact) for v in outputs]
    matrix, offset = [], []
    for row, bias, (target_scale, target_offset) in zip(raw["matrix"], raw["offset"], output_maps, strict=True):
        coefficients = [Fraction(str(value)) / scale for value, (scale, _) in zip(row, input_maps, strict=True)]
        matrix.append([target_scale * value for value in coefficients])
        offset.append(target_scale * (Fraction(str(bias)) -
                                     sum(value * origin for value, (_, origin) in zip(coefficients, input_maps, strict=True)))
                      + target_offset)
    return {"matrix": matrix, "offset": offset}


def source_map(context, *, residual=False, exact=False):
    """Resolve the same source composition for numeric ASTs and real proofs.

    Exact substitutions contain internal literals and are compiled by the
    mathematical consumer without writing them as portable equation ASTs.
    """

    def op(name, *args):
        return {"op": name, "args": list(args)}

    def affine(tree, scale, offset):
        if scale != 1:
            tree = op("mul", {"const": scale}, tree)
        if offset != 0:
            tree = op("add", tree, {"const": offset})
        return tree

    def coordinate(definition):
        column = definition["column"]
        public = public_unit(context, definition)
        record = frozen_coordinate(context, definition)
        if record is None:
            if public != definition.get("unit"):
                raise ValueError("Source coordinate conversion is not frozen: " + column)
            return 1.0, 0.0, public
        if exact:
            scale, offset = public_to_working_coefficients(context, definition, require_exact=True)
            return scale, offset, public
        return record["scale"], record["offset"], public

    source = input_variables(context)
    columns = [v["column"] for v in source]
    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate source columns")
    variables, expressions = [], {}
    for i, definition in enumerate(source):
        scale, offset, unit = coordinate(definition)
        variable = {**deepcopy(definition), "id": f"source_{i}", "unit": unit, "domain": None}
        variables.append(variable)
        expressions[definition["column"]] = affine({"var": variable["id"]}, scale, offset)
    mapping = (context.get("input_geometry") or {}).get("map")
    if mapping is not None:
        if mapping.get("kind") != "affine_chart":
            raise NotImplementedError("Source expression supports frozen affine charts only")
        if mapping.get("source_columns") != columns:
            raise ValueError("Frozen chart source order differs")
        targets = mapping["target_columns"]
        if len(targets) != len(set(targets)):
            raise ValueError("Duplicate chart targets")
        if exact:
            composed = exact_chart(context, "forward")
            matrix, offset = composed["matrix"], composed["offset"]
        else:
            matrix, offset = _affine_array(mapping["forward"], len(source), len(targets))
        originals, expressions = expressions, {}
        literal = (lambda value: value) if exact else float
        for column, row, bias in zip(targets, matrix, offset, strict=True):
            terms = [affine(deepcopy(originals[v["column"]]), literal(c), 0)
                     for c, v in zip(row, source, strict=True) if c != 0]
            if bias != 0 or not terms:
                terms.append({"const": literal(bias)})
            tree = terms[0]
            for term in terms[1:]:
                tree = op("add", tree, term)
            expressions[column] = tree
    substitutions = {v["id"]: expressions[v["column"]] for v in context["variables"]}
    scale, offset, unit = coordinate(context["target"])
    if residual:
        variables.append({**deepcopy(context["target"]), "id": "source_target", "unit": unit, "domain": None})
        substitutions["target"] = affine({"var": "source_target"}, scale, offset)
    return substitutions, variables, scale, offset


def source_equation(equation, context, *, residual=False):
    return _source_equation(equation, context, residual=residual, symbolic=False)


def source_formula(equation, context, *, residual=False):
    """The same frozen coordinate substitution for an unvalued declaration."""
    return _source_equation(equation, context, residual=residual, symbolic=True)


def _source_equation(equation, context, *, residual, symbolic, exact=False):
    """Compose a saved working equation with frozen public coordinates.

    Coefficient identity/value/unit and arithmetic are retained. Returned source
    variables have no inferred domain. Unit-role validation remains separate.
    Template binding metadata applies to the working equation, not this derived AST.
    """
    from .expressions import inspect_equation, inspect_formula

    inspect = inspect_formula if symbolic else inspect_equation

    substitutions, variables, scale, offset = source_map(context, residual=residual, exact=exact)
    def replace(node):
        if "var" in node:
            return deepcopy(substitutions[node["var"]])
        result = deepcopy(node)
        if "args" in result:
            result["args"] = [replace(child) for child in node["args"]]
        return result
    working_variables = list(context["variables"])
    if residual:
        working_variables.append({**context["target"], "id": "target"})
    inspect(equation, working_variables)
    ast = replace(equation["ast"])
    if not residual:
        if offset != 0:
            ast = {"op": "sub", "args": [ast, {"const": offset}]}
        if scale != 1:
            ast = {"op": "div", "args": [ast, {"const": scale}]}
    result = {"schema_version": 3, "ast": ast, "parameters": deepcopy(equation["parameters"]),
              "arithmetic": equation.get("arithmetic", "strict_real")}
    if equation.get("guards"):
        result["guards"] = [{**deepcopy(guard), "expression": replace(guard["expression"])}
                            for guard in equation["guards"]]
    if equation.get("definitions"):
        result["definitions"] = {name: replace(node) for name, node in equation["definitions"].items()}
    if not exact:
        inspect(result, variables)
    return result, variables


def source_complexity_costs(context, *, residual=False):
    """Costs derived from exactly the same source AST substitution as rendering."""
    substitutions, _, scale, offset = source_map(context, residual=residual)
    def count(node):
        return 1 + sum(count(child) for child in node.get("args", []))
    return {key: count(value) for key, value in substitutions.items()}, (0 if residual else 2 * ((scale != 1) + (offset != 0)))


def source_complexity(equation, context, *, residual=False):
    """Expanded user-coordinate AST size; shared by checks, ranking and output."""
    from .expressions import inspect_equation
    source, variables = source_equation(equation, context, residual=residual)
    return inspect_equation(source, variables)["n_nodes"]
