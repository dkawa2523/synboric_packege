"""Freeze CSV/public units into coherent problem coordinates once, before search.

All changes are explicit affine maps. Native profiles and learned normalization
are untouched. Resolved source_units marks the already-frozen input mapping.
"""

from copy import deepcopy

import numpy as np

from .units import (
    apply_coordinate,
    canonical_unit,
    conversion,
    convert_width,
    frozen_coordinate,
    public_unit,
    quantity_conversion,
    quantity_role,
    unit_policy,
)


def input_variables(schema):
    return (schema.get("input_geometry") or {}).get("source_variables", schema["variables"])


def canonical_problem(config):
    cfg = deepcopy(config)
    data = cfg["data"]
    # Unit-encoded meanings apply equally to CSV-style and explicit working
    # coordinates. Resolve them before the idempotent numerical-conversion path.
    for column in [*data["feature_columns"], data["target_column"]]:
        role = quantity_role({"unit": data["units"].get(column),
                              "coordinate_role": data["coordinate_roles"].get(column)})
        if column in data["source_units"]:
            role = quantity_role({"unit": data["source_units"][column], "coordinate_role": role})
        data["coordinate_roles"][column] = role
    for constant in data["fixed_constants"].values():
        constant["coordinate_role"] = quantity_role(constant)
    if data["source_units"]:
        # Already resolved, or an explicit canonical-input workflow.
        for column, label in data["source_units"].items():
            quantity_conversion(label, data["units"].get(column), data["coordinate_roles"].get(column))
        return cfg
    public = dict(data["units"])
    working = {column: canonical_unit(label) for column, label in public.items()}
    data["source_units"] = public
    data["units"] = working

    def value(column, x):
        if x is None:
            return None
        a, b = quantity_conversion(public.get(column), working.get(column), data["coordinate_roles"].get(column))
        return apply_coordinate(x, a, b)

    def bounds(column, limits):
        values = [value(column, x) for x in limits]
        scale, _ = conversion(public.get(column), working.get(column))
        return values if scale > 0 else values[::-1]

    for column, limits in data["domain"].items():
        data["domain"][column] = bounds(column, limits)
    for constant in data["fixed_constants"].values():
        unit = canonical_unit(constant["unit"])
        role = quantity_role(constant)
        a, b = quantity_conversion(constant["unit"], unit, role)
        constant["value"] = apply_coordinate(constant["value"], a, b)
        constant["coordinate_role"] = role
        constant["unit"] = unit
    transforms = {column: quantity_conversion(public.get(column), working.get(column), data["coordinate_roles"].get(column))
                  for column in [*data["feature_columns"], data["target_column"]]}
    cfg["constraints"] = response_coordinates(cfg["constraints"], transforms, data["target_column"])
    return cfg


def response_coordinates(constraints, transforms, target):
    """Convert one public response declaration using already fixed column maps."""
    constraints = dict(constraints)
    constraints["response_checks"] = [dict(request) for request in constraints["response_checks"]]

    def value(column, x):
        return None if x is None else apply_coordinate(x, *transforms[column])

    def bounds(column, limits):
        values = [value(column, x) for x in limits]
        return values if transforms[column][0] > 0 else values[::-1]

    constraints["probes"] = [{c: value(c, x) for c, x in point.items()} for point in constraints["probes"]]
    constraints["response_bounds"] = bounds(target, constraints["response_bounds"])
    for request in constraints["response_checks"]:
        if "direction" in request:
            path_public = request["path_unit"]
            path_working = canonical_unit(path_public)
            path_scale = convert_width(1.0, path_public, path_working)
            request["direction"] = {
                c: apply_coordinate(d, transforms[c][0] / path_scale)
                for c, d in request["direction"].items()
            }
            request["step"] = apply_coordinate(request["step"], abs(path_scale))
            request["path_unit"] = path_working
            factor = transforms[target][0] / path_scale ** request["order"]
        else:
            column = request["feature"]
            feature_scale, _ = transforms[column]
            request["step"] = apply_coordinate(request["step"], abs(feature_scale))
            factor = transforms[target][0] / feature_scale ** request["order"]
        request["tolerance"] = apply_coordinate(request["tolerance"], abs(factor))
        request["sign"] *= 1 if factor > 0 else -1
        request["points"] = [{c: value(c, x) for c, x in point.items()} for point in request["points"]]
    return constraints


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
            scale, offset = quantity_conversion(units[variable["column"]], variable.get("unit"), role)
            if not np.isclose(scale, 1., rtol=1e-14, atol=0) or offset != 0:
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
    scales, offsets = [], []
    for v in source_variables:
        a, b = quantity_conversion(raw["units"][v["column"]], v.get("unit"), v.get("coordinate_role"))
        scales.append(a)
        offsets.append(b)
    scales, offsets = np.asarray(scales), np.asarray(offsets)
    if raw["kind"] == "extension" and (np.any(scales != 1) or np.any(offsets != 0)):
        raise ValueError(
            "Declare an extension domain in canonical coordinates; callback unit conversion is not inferred"
        )
    check_region_definition(raw, columns)
    raw = freeze_region(raw)
    if "bounds" in raw:
        bounds = []
        for limits, a, b in zip(raw["bounds"], scales, offsets, strict=True):
            values = None if limits is None else [None if x is None else apply_coordinate(x, a, b) for x in limits]
            bounds.append(values if values is None or a > 0 else values[::-1])
        raw["bounds"] = bounds
    else:
        raw["bounds"] = [v.get("domain") for v in source_variables]
    for i, variable in enumerate(source_variables):
        raw["bounds"][i] = intersect_bounds(variable.get("domain"), raw["bounds"][i])
    for field in ("equalities", "inequalities"):
        if raw.get(field):
            rows = raw[field]
            matrix = np.asarray(rows["matrix"], dtype=float)
            rows["matrix"] = (matrix / scales).tolist()
            rows["rhs"] = (np.asarray(rows["rhs"]) + matrix @ (offsets / scales)).tolist()
    if raw.get("validation_points"):
        points = np.asarray(raw["validation_points"], dtype=float)
        if points.ndim != 2 or points.shape[1] != len(columns):
            raise ValueError("Provided domain points must use its original column order")
        raw["validation_points"] = apply_coordinate(points, scales, offsets).tolist()
    raw["units"] = {v["column"]: v.get("unit") for v in source_variables}
    geometry = {"schema_version": 1, "source_variables": source_variables, "domain": raw, "map": None,
                "response_scale_policy": "source-problem/v1"}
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
    if set(target_roles) - set(target_columns):
        raise ValueError("Chart roles refer to unknown target coordinates")
    variables = [
        {
            "id": f"x{i}",
            "column": c,
            "unit": canonical_unit(target_units[c]),
            "domain": None,
            "coordinate_role": quantity_role({"unit": target_units[c], "coordinate_role": target_roles.get(c)}),
        }
        for i, c in enumerate(target_columns)
    ]
    sx, bx, sz, bz = [], [], [], []
    for v in source_variables:
        a, b = quantity_conversion(source_units[v["column"]], v["unit"], v.get("coordinate_role"))
        sx.append(a)
        bx.append(b)
    for v in variables:
        a, b = quantity_conversion(target_units[v["column"]], v["unit"], v.get("coordinate_role"))
        sz.append(a)
        bz.append(b)
    sx, bx, sz, bz = map(np.asarray, (sx, bx, sz, bz))
    F, f = _affine_array(mapping["forward"], len(columns), len(variables))
    G, g = _affine_array(mapping["inverse"], len(variables), len(columns))
    forward, shift = sz[:, None] * F / sx, sz * (f - F @ (bx / sx)) + bz
    inverse, back = sx[:, None] * G / sz, sx * (g - G @ (bz / sz)) + bx
    geometry["map"] = {
        "kind": "affine_chart",
        "source_space": raw["space_id"],
        "source_columns": columns,
        "source_units": raw["units"],
        "target_space": mapping.get("space_id", "execution_inputs"),
        "target_columns": target_columns,
        "target_units": {v["column"]: v["unit"] for v in variables},
        "forward": {"matrix": forward.tolist(), "offset": shift.tolist()},
        "inverse": {"matrix": inverse.tolist(), "offset": back.tolist()},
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


def execution_constraints(constraints, geometry, variables):
    """Materialize source requests once; finite paths must remain feasible before mapping."""
    from .response_search import response_denominator, response_stencil

    result = dict(constraints)
    result["response_checks"] = [dict(request) for request in result.get("response_checks", [])]
    if not geometry:
        return result
    source_columns = [v["column"] for v in geometry["source_variables"]]
    target_columns = [v["column"] for v in variables]
    mapping = geometry.get("map")
    if mapping and result.get("allowed_variables") is not None:
        raise ValueError(
            "Source variable-usage restrictions require an explicit mapped-expression audit; not silently weakened"
        )
    points = result.get("probes", [])
    if points:
        original = np.asarray([[p[c] for c in source_columns] for p in points], dtype=float)
        mapped = map_input_values(original, geometry)
        result["probes"] = [dict(zip(target_columns, row, strict=True)) for row in mapped]
    for request in result.get("response_checks", []):
        response_denominator(request["step"], request["order"])
        stencil, direction = response_stencil(geometry["source_variables"], request, domain=geometry["domain"])
        # The policy belongs to the prepared geometry, not the installed reader:
        request["response_scale_policy"] = geometry["response_scale_policy"]
        if mapping:
            if "feature" in request:
                request["path_unit"] = next(
                    v.get("unit") for v in geometry["source_variables"] if v["column"] == request["feature"]
                )
            request["source_direction"] = dict(zip(source_columns, direction.tolist(), strict=True))
            direction = np.asarray(mapping["forward"]["matrix"]) @ direction
            low, center, high = (map_input_values(points, geometry) for points in stencil)
            request["points"] = [dict(zip(target_columns, row, strict=True)) for row in center]
            request["working_stencil"] = [part.tolist() for part in (low, center, high)]
            request["direction"] = dict(zip(target_columns, direction.tolist(), strict=True))
            request.pop("feature", None)
            response_stencil(variables, request, domain=execution_region(geometry, variables))
    return result


def intersect_input_geometry(source, requested):
    """Retain source restrictions; incompatible charts need an explicit new view."""
    if source is None:
        return deepcopy(requested)
    if requested is None:
        return deepcopy(source)

    def signature(g):
        return [(v["column"], v.get("unit"), v.get("coordinate_role")) for v in g["source_variables"]]

    if source.get("map") != requested.get("map") or signature(source) != signature(requested):
        raise ValueError("Source and requested input maps differ; an explicit coordinate-composition view is required")
    if source["domain"] == requested["domain"]:
        return deepcopy(requested)
    result = dict(requested)
    result["domain"] = {
        "kind": "intersection",
        "columns": requested["domain"]["columns"],
        "space_id": requested["domain"]["space_id"],
        "regions": [deepcopy(source["domain"]), deepcopy(requested["domain"])],
    }
    return result


def check_source_coordinates(source, requested):
    """A saved working expression cannot acquire a different numeric calibration.

    Ordinary declared unit conversions may differ between observation tables.
    Compare the residual affine calibration after removing that conversion,
    not directory names, provenance fields or domain bounds. Source
    applicability is intersected separately.
    """
    from fractions import Fraction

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
                result.append((definition["column"], definition.get("unit"), role,
                               calibration_scale, calibration_offset))
        return result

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


def resolve_prediction_schema(record, context):
    """Compose source restrictions once, before binding an executable subject."""
    from .domains import intersect_bounds, validate_bounds

    frozen = record.get("applicable_schema", record.get("source_schema"))
    if frozen is not None:
        check_source_coordinates(frozen, context)
    source = record.get("applicable_schema", record)
    schema = {key: deepcopy(context[key]) for key in (
        "variables", "target", "unit_coordinates", "public_units", "feature_ranges",
        "equation_check_policy", "equation_check_subject_sha256",
    ) if key in context}
    if "public_units" not in schema:
        schema["public_units"] = deepcopy(context.get("config", {}).get("data", {}).get("source_units", {}))
    schema["variables"] = [dict(variable) for variable in schema["variables"]]
    schema["target"] = dict(schema["target"])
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
            scale, offset = quantity_conversion(a.get("unit"), b.get("unit"), role)
            if not np.isclose(scale, 1., rtol=1e-14, atol=0) or offset != 0:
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

def _source_expression_map(context, residual=False):
    """Frozen numerical coordinate composition, not a dimensional proof.

    Used by equation presentation and search node budgets. Identity operations
    are omitted here only; no fitted expression simplification is performed.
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
        matrix, offset = _affine_array(mapping["forward"], len(source), len(targets))
        originals, expressions = expressions, {}
        for column, row, bias in zip(targets, matrix, offset, strict=True):
            terms = [affine(deepcopy(originals[v["column"]]), float(c), 0)
                     for c, v in zip(row, source, strict=True) if c != 0]
            if bias != 0 or not terms:
                terms.append({"const": float(bias)})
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


def _source_equation(equation, context, *, residual, symbolic):
    """Compose a saved working equation with frozen public coordinates.

    Coefficient identity/value/unit and arithmetic are retained. Returned source
    variables have no inferred domain. Unit-role validation remains separate.
    Template binding metadata applies to the working equation, not this derived AST.
    """
    from .expressions import inspect_equation, inspect_formula

    inspect = inspect_formula if symbolic else inspect_equation

    substitutions, variables, scale, offset = _source_expression_map(context, residual)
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
    inspect(result, variables)
    return result, variables


def source_complexity_costs(context, *, residual=False):
    """Costs derived from exactly the same source AST substitution as rendering."""
    substitutions, _, scale, offset = _source_expression_map(context, residual)
    def count(node):
        return 1 + sum(count(child) for child in node.get("args", []))
    return {key: count(value) for key, value in substitutions.items()}, (0 if residual else 2 * ((scale != 1) + (offset != 0)))


def source_complexity(equation, context, *, residual=False):
    """Expanded user-coordinate AST size; shared by checks, ranking and output."""
    from .expressions import inspect_equation
    source, variables = source_equation(equation, context, residual=residual)
    return inspect_equation(source, variables)["n_nodes"]
