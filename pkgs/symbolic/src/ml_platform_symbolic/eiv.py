"""Explicit Gaussian measurement-error fits in the frozen source coordinates.

Rows are independent; covariance can couple every measured input and output
within one row. Estimated covariance comes only from declared repeat contrasts.
"""

from copy import deepcopy
from importlib.metadata import version

import numpy as np

from .coordinates import input_variables, latent_affine_support, measurement_projection, prediction_schema
from .data import public_unit, value_digest
from .domains import region_mask, validate_input_domain
from .execution_views import bind_view
from .expression_graph import expanded_equation
from .hypotheses import evaluate_prediction
from .parameters import (
    free_parameter_bounds,
    free_parameter_names,
    normalization_groups,
    normalization_residuals,
    validate_coefficient_values,
    with_parameters,
)
from .units import quantity_conversion

FAMILY = "gaussian_eiv"


def validate_eiv_observations(X, y, variables, target, config):
    """Measured values may leave latent domains; never truncate Gaussian errors."""
    validate_errors(config["observation_model"]["errors"], [v["column"] for v in variables], target["column"])
    X, y = np.asarray(X, float), np.asarray(y, float)
    if X.ndim != 2 or X.shape != (len(y), len(variables)) or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Every EIV measurement must be finite and aligned; latent domain is a separate fit condition")


def validate_errors(errors, features, target):
    """Validate the public shape without reading data or importing a solver."""
    if not isinstance(errors, dict) or set(errors) - {"kind", "columns", "units", "covariance", "latent_bounds"}:
        raise ValueError("EIV errors declare kind, columns, units, covariance and optional latent_bounds")
    columns = errors.get("columns")
    if (errors.get("kind") != FAMILY or not isinstance(columns, list) or not columns
            or len(set(columns)) != len(columns) or target not in columns
            or not set(columns) <= {*features, target}):
        raise ValueError("EIV columns must uniquely name measured original inputs and the target")
    units = errors.get("units")
    if not isinstance(units, dict) or set(units) != set(columns) or any(not isinstance(v, str) or not v for v in units.values()):
        raise ValueError("EIV units must declare every measurement-vector column")
    covariance = errors.get("covariance")
    if not isinstance(covariance, dict):
        raise ValueError("EIV covariance is an explicit known matrix or replicate estimate")
    if covariance.get("kind") == "known":
        if set(covariance) - {"replicate_site_column"} not in ({"kind", "values"}, {"kind", "by_sample"}):
            raise ValueError("Known EIV covariance declares values or by_sample, never both")
        if "replicate_site_column" in covariance and (not isinstance(covariance["replicate_site_column"], str) or not covariance["replicate_site_column"]):
            raise ValueError("Known repeated measurements need an explicit replicate_site_column")
        matrices = [covariance["values"]] if "values" in covariance else covariance["by_sample"]
        if isinstance(matrices, dict):
            if not matrices or any(not isinstance(k, str) or not k for k in matrices):
                raise ValueError("Known row covariance requires nonempty sample IDs")
            matrices = list(matrices.values())
        elif "by_sample" in covariance:
            raise ValueError("Known row covariance must map sample IDs to matrices")
        for matrix in matrices:
            if np.asarray(matrix).shape != (len(columns), len(columns)):
                raise ValueError("Declared covariance shape differs from the measurement-vector order")
            covariance_factor(matrix)
    elif covariance.get("kind") == "replicates":
        if (set(covariance) != {"kind", "structure", "replicate_site_column", "error_group_column"}
                or covariance["structure"] not in {"diagonal", "full"}
                or any(not isinstance(covariance[k], str) or not covariance[k]
                       for k in ("replicate_site_column", "error_group_column"))):
            raise ValueError("Replicate covariance declares diagonal/full, replicate_site_column and error_group_column")
    else:
        raise ValueError("Unknown EIV covariance kind")
    bounds = errors.get("latent_bounds", {})
    if not isinstance(bounds, dict) or not set(bounds) <= set(features):
        raise ValueError("Latent bounds use original input columns")
    for limits in bounds.values():
        if (not isinstance(limits, list) or len(limits) != 2
                or any(v is not None and (type(v) not in (int, float) or not np.isfinite(v)) for v in limits)
                or all(v is not None for v in limits) and limits[0] > limits[1]):
            raise ValueError("Latent bounds must be finite ordered bounds or null endpoints")
    return deepcopy(errors)


def covariance_factor(matrix):
    """Equilibrate before Cholesky; never ridge, clip eigenvalues or use pinv."""
    matrix = np.asarray(matrix, dtype=float)
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all()
            or not np.array_equal(matrix, matrix.T)):
        raise ValueError("Measurement covariance must be finite, square and exactly symmetric")
    diagonal = np.diag(matrix)
    if np.any(diagonal <= 0):
        raise ValueError("Every stochastic measurement needs positive variance; declare exact inputs as fixed")
    scales = np.sqrt(diagonal)
    correlation = matrix / scales[:, None] / scales[None, :]
    try:
        factor = np.linalg.cholesky(correlation)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Measurement covariance is not positive definite; no ridge or pseudoinverse") from exc
    return scales[:, None] * factor


def pooled_covariance(observed, sites, groups, *, structure):
    """Unbiased within-(site,error_group) scatter; no fitted mean residuals."""
    observed, sites, groups = np.asarray(observed, float), np.asarray(sites, str), np.asarray(groups, str)
    if observed.ndim != 2 or len(sites) != len(observed) or len(groups) != len(observed) or not np.isfinite(observed).all():
        raise ValueError("Replicate measurements, site IDs and error groups must align")
    result, evidence = {}, []
    for group in dict.fromkeys(groups.tolist()):
        scatter = np.zeros((observed.shape[1], observed.shape[1]))
        degrees, counts = 0, []
        for site in dict.fromkeys(sites[groups == group].tolist()):
            rows = observed[(sites == site) & (groups == group)]
            centered = rows - rows.mean(axis=0)
            scatter += centered.T @ centered
            degrees += len(rows) - 1
            counts.append(dict(site=site, n_rows=len(rows)))
        if degrees <= 0:
            raise ValueError(f"Error group {group}: no within-site replicate degrees of freedom")
        covariance = scatter / degrees
        if structure == "diagonal":
            covariance = np.diag(np.diag(covariance))
        elif structure != "full":
            raise ValueError("Replicate covariance structure is diagonal or full")
        covariance_factor(covariance)
        result[group] = covariance
        evidence.append(dict(error_group=group, degrees_of_freedom=degrees, sites=counts,
                             scatter=scatter.tolist(), covariance=covariance.tolist(), structure=structure))
    return result, evidence


def measurements(record, context, arrays, *, replacement=None):
    """Resolve the declared measurement model to canonical source coordinates."""
    schema = prediction_schema(record)
    variables, target = input_variables(schema), schema["target"]
    columns = [v["column"] for v in variables]
    errors = validate_errors((context.get("observation_model") or {}).get("errors"), columns, target["column"])
    X = np.asarray(arrays.get("train_source_X", arrays["train_X"]), float)
    if X.shape != (len(arrays["train_y"]), len(columns)):
        raise ValueError("EIV requires frozen source Train coordinates, not a reconstructed mixed chart")
    y = np.asarray(arrays["train_y"], float)
    ids = np.asarray(arrays["train_ids"], str)
    if replacement is not None:
        X, y = np.asarray(replacement["X"], float), np.asarray(replacement["y"], float)
    if not len(y) or X.shape[0] != len(y) or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("EIV needs every finite Train measurement; no rows removed")
    definitions = {v["column"]: v for v in [*variables, target]}
    vector = np.column_stack([y if c == target["column"] else X[:, columns.index(c)] for c in errors["columns"]])
    scales = np.array([quantity_conversion(errors["units"][c], definitions[c].get("unit"), "difference")[0]
                       for c in errors["columns"]])
    covariance = errors["covariance"]
    if covariance["kind"] == "known":
        if "values" in covariance:
            matrices = np.broadcast_to(np.asarray(covariance["values"], float), (len(y), len(scales), len(scales))).copy()
        else:
            by_sample = covariance["by_sample"]
            if not isinstance(by_sample, dict) or set(ids) - by_sample.keys():
                raise ValueError("Known row covariance must cover every Train sample ID")
            matrices = np.asarray([by_sample[name] for name in ids], float)
        matrices = matrices * np.outer(scales, scales)[None, :, :]
        if "replicate_site_column" in covariance:
            if "train_replicate_site" not in arrays:
                raise ValueError("Known repeated site labels must be frozen with Train IDs")
            sites = np.asarray(arrays["train_replicate_site"], str)
        else:
            sites = ids
        groups, evidence = np.repeat("known", len(y)), []
    else:
        if "train_replicate_site" not in arrays or "train_error_group" not in arrays:
            raise ValueError("Replicate site/error-group labels must be frozen with the Study Train IDs")
        sites, groups = np.asarray(arrays["train_replicate_site"], str), np.asarray(arrays["train_error_group"], str)
        pooled, evidence = pooled_covariance(vector, sites, groups, structure=covariance["structure"])
        matrices = np.asarray([pooled[group] for group in groups])
    if matrices.shape != (len(y), len(scales), len(scales)):
        raise ValueError("Measurement covariance shape does not match row and measurement-vector order")
    factors = np.asarray([covariance_factor(matrix) for matrix in matrices])
    site_ids = list(dict.fromkeys(sites.tolist()))
    row_sites = np.asarray([site_ids.index(site) for site in sites])
    measured_inputs = [i for i, c in enumerate(columns) if c in errors["columns"]]
    centers = np.asarray([X[row_sites == i].mean(axis=0) for i in range(len(site_ids))])
    for i in range(len(site_ids)):
        for j in set(range(len(columns))) - set(measured_inputs):
            values = X[row_sites == i, j]
            if not np.all(values == values[0]):
                raise ValueError("One replicate site has inconsistent exact input values")
            centers[i, j] = values[0]
    bounds = []
    for j in range(len(columns)):
        definition = variables[j]
        limits = definition.get("domain") or [None, None]
        if columns[j] in errors.get("latent_bounds", {}):
            conversion = quantity_conversion(public_unit(schema, definition), definition.get("unit"), definition.get("coordinate_role"))
            requested = [None if v is None else v * conversion[0] + conversion[1] for v in errors["latent_bounds"][columns[j]]]
            if conversion[0] < 0:
                requested.reverse()
            limits = [max(v for v in (limits[0], requested[0]) if v is not None) if limits[0] is not None or requested[0] is not None else None,
                      min(v for v in (limits[1], requested[1]) if v is not None) if limits[1] is not None or requested[1] is not None else None]
        if None not in limits and limits[0] > limits[1]:
            raise ValueError("Latent bounds contradict the frozen input domain")
        bounds.append(limits)
    return dict(X=X, y=y, ids=ids, vector=vector, covariance=matrices, factors=factors,
                sites=sites, groups=groups, site_ids=site_ids, row_sites=row_sites, centers=centers,
                measured_inputs=measured_inputs, latent_bounds=[bounds[j] for j in measured_inputs], source_bounds=bounds, source_variables=variables,
                columns=columns, measurement_columns=errors["columns"], errors=errors, covariance_evidence=evidence,
                covariance_kind=covariance["kind"], schema=schema)


def trial_record(record, names, values):
    result = {**record, "equation": with_parameters(record["equation"], names, values)}
    return bind_view(result, record.get("execution_view")) if "subject" in record or "execution_view" in record else result


def predict_source(record, source_X, model, *, allow_target_violation=False):
    source_X = np.asarray(source_X, float)
    validate_input_domain(source_X, model["source_variables"])
    geometry = model["schema"].get("input_geometry")
    if geometry and not region_mask(source_X, geometry["domain"]).all():
        raise ValueError("EIV latent source state violates its declared affine/physical domain")
    working = measurement_projection(source_X, geometry)[0] if geometry else source_X
    values, valid = evaluate_prediction(record, working)
    if allow_target_violation:
        # Optimizer trials may violate the separate hard target inequality.
        # Raw finite Prediction values/guards and the full input domain remain
        # authoritative; accepted fits use the ordinary complete mask below.
        validate_input_domain(working, model["schema"]["variables"])
        valid = np.isfinite(values) & region_mask(working, model["schema"]["execution_domain"])
    if not np.all(valid) or not np.isfinite(values).all():
        raise ValueError("EIV latent state is outside the frozen prediction/guard/target domain")
    return values


def residuals(record, source_X, model, *, allow_target_violation=False):
    prediction = predict_source(record, source_X, model, allow_target_violation=allow_target_violation)
    mean = np.column_stack([prediction if c == model["schema"]["target"]["column"] else source_X[:, model["columns"].index(c)]
                            for c in model["measurement_columns"]])
    raw = model["vector"] - mean
    whitened = np.asarray([np.linalg.solve(factor, row) for factor, row in zip(model["factors"], raw, strict=True)])
    if not np.isfinite(whitened).all():
        raise ValueError("EIV whitened residual is unrepresentable")
    return whitened, prediction, raw


def _latent_constraints(model, support, scales, parameter_count=0):
    """Linear physical source constraints in independent latent coordinates."""
    from scipy.sparse import block_diag, csr_matrix, hstack

    p, rows, lows, highs = len(model["columns"]), [], [], []

    def bounds(values):
        for j, limits in enumerate(values):
            lo, hi = limits or [None, None]
            if lo == hi or lo is None and hi is None:
                continue
            rows.append(np.eye(1, p, j)[0])
            lows.append(-np.inf if lo is None else lo)
            highs.append(np.inf if hi is None else hi)

    def domain(region):
        if region["kind"] == "intersection":
            for child in region["regions"]:
                domain(child)
            return
        if region["kind"] not in {"box", "affine", "observed"}:
            raise ValueError("EIV latent constraints require an explicit affine/box domain; no extension-domain approximation")
        bounds(region.get("bounds", []))
        for name in ("equalities", "inequalities"):
            spec = region.get(name)
            if not spec:
                continue
            for row, right, tolerance in zip(spec["matrix"], spec["rhs"], np.broadcast_to(spec.get("atol", 0), len(spec["rhs"])), strict=True):
                if name == "equalities" and tolerance == 0:
                    continue  # Already eliminated by latent_affine_support.
                rows.append(row)
                lows.append(right - tolerance if name == "equalities" else -np.inf)
                highs.append(right + tolerance)

    geometry = model["schema"].get("input_geometry")
    if geometry:
        domain(geometry["domain"])
    bounds(model["source_bounds"])
    if not rows:
        return None
    original = np.asarray(rows)
    matrix = original @ support["basis"] * scales[None, :]
    shifts = support["origin"] @ original.T
    # Constraints constant on the exact support must hold without creating
    # a fake optimizable direction or an equality with a zero Jacobian.
    active = np.any(matrix != 0, axis=1)
    if np.any(shifts[:, ~active] < np.asarray(lows)[~active]) or np.any(shifts[:, ~active] > np.asarray(highs)[~active]):
        raise ValueError("Fixed/exact latent inputs contradict the declared physical source bounds")
    if not active.any():
        return None
    block = csr_matrix(matrix[active])
    combined = block_diag([block] * len(shifts), format="csr")
    if parameter_count:
        combined = hstack([csr_matrix((combined.shape[0], parameter_count)), combined], format="csr")
    return combined, (np.asarray(lows)[None, active] - shifts[:, active]).ravel(), (np.asarray(highs)[None, active] - shifts[:, active]).ravel()


def latent_coordinates(model, centers=None):
    """Independent physical nuisance directions and their measurement scales."""
    support = latent_affine_support(model["schema"], model["measured_inputs"], model["centers"] if centers is None else centers,
                                    bounds=model["source_bounds"])
    basis = support["basis"]
    if basis.shape[1]:
        measured = model["measured_inputs"]
        positions = [model["measurement_columns"].index(model["columns"][j]) for j in measured]
        inverse = np.linalg.lstsq(basis, np.eye(len(model["columns"])), rcond=None)[0][:, measured]
        cov = model["covariance"][:, positions][:, :, positions].mean(axis=0)
        scales = np.sqrt(np.diag(inverse @ cov @ inverse.T))
        if not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("Independent latent coordinates have unresolved positive measurement scales")
    else:
        scales = np.empty(0)
    return {**support, "coordinate_scales": scales}


def _initial_latent(model, latent, options):
    from .fitting import sparse_minimum

    support = latent_coordinates(model)
    basis, origin, scales = support["basis"], support["origin"], support["coordinate_scales"]
    coordinate = np.linalg.lstsq(basis, (latent - origin).T, rcond=None)[0].T if basis.shape[1] else np.empty((len(latent), 0))
    if "initial_latent" in options and not np.allclose(origin + coordinate @ basis.T, latent, rtol=1e-12, atol=0):
        raise ValueError("initial_latent does not lie in the declared exact source/chart support")
    state = (coordinate / scales).ravel()
    linear = _latent_constraints(model, support, scales)
    initialization = None
    if len(state) and linear is not None:
        values = linear[0] @ state
        if not np.all(values > linear[1]) or not np.all(values < linear[2]):
            start = state.copy()
            state, initialization = sparse_minimum(
                lambda state: .5 * float(np.sum((state - start)**2)), start,
                (np.full(len(start), -np.inf), np.full(len(start), np.inf)), lambda state: np.empty(0), np.empty(0), np.empty(0),
                linear=linear, linear_keep_feasible=False,
                max_evaluations=options.get("max_evaluations", 20000), max_wall_seconds=options.get("max_wall_seconds", 120),
                tolerance=options.get("tolerance", 1e-7),
            )
    return dict(support=support, state=state, linear=linear, initialization=initialization)


def _combined_linear(blocks, parameter_count):
    from scipy.sparse import block_diag, csr_matrix, hstack

    if not any(block["linear"] is not None for block in blocks):
        return None
    matrices, lower, upper = [], [], []
    for block in blocks:
        if block["linear"] is None:
            matrices.append(csr_matrix((0, len(block["state"]))))
        else:
            matrix, lo, hi = block["linear"]
            matrices.append(matrix)
            lower.extend(lo)
            upper.extend(hi)
    combined = block_diag(matrices, format="csr")
    return hstack([csr_matrix((combined.shape[0], parameter_count)), combined], format="csr"), np.asarray(lower), np.asarray(upper)


def solve_eiv(record, context, arrays, *, options=None, model=None, quantity=None, quantity_value=None,
              quantity_scale=None, quantity_tolerance=None, virtual=None):
    """Solve only the explicitly requested fixed structure; never change sources."""
    from .estimation import compile_fit_response
    from .fitting import fit_constraints, sparse_minimum
    from .response_search import response_feasible, response_residuals

    options = dict(options or {})
    if set(options) - {"max_evaluations", "max_wall_seconds", "tolerance", "initial_latent"}:
        raise ValueError("EIV options are numerical budgets, tolerance and explicit initial_latent")
    if version("scipy") != "1.14.1":
        raise ValueError("EIV requires the fixed SciPy 1.14.1 solver")
    if record.get("kind") != "explicit":
        raise ValueError("EIV supports explicit scalar equations only; no implicit/ensemble substitution")
    model = measurements(record, context, arrays) if model is None else model
    record = {**record, "equation": expanded_equation(record["equation"])}
    names = free_parameter_names(record["equation"], require_origin=True)
    theta = np.asarray([record["equation"]["parameters"][name]["value"] for name in names])
    theta_bounds = free_parameter_bounds(record["equation"], names)
    theta_scales = np.asarray([abs(value) or (hi - lo if hi is not None and lo is not None else 1.0)
                               for value, (lo, hi) in zip(theta, theta_bounds, strict=True)])
    latent = np.asarray(options.get("initial_latent", model["centers"]), float)
    if latent.shape != model["centers"].shape or not np.isfinite(latent).all():
        raise ValueError("initial_latent must supply every site in the frozen source-column order")
    virtual_source = np.asarray(virtual["X"], float) if virtual is not None else np.empty((0, len(model["columns"])))
    blocks = [_initial_latent(model, latent, options)]
    if virtual is not None:
        virtual_columns = virtual.get("measurement_columns", model["measurement_columns"])
        virtual_model = {**model, "measurement_columns": virtual_columns,
                         "measured_inputs": [i for i, c in enumerate(model["columns"]) if c in virtual_columns],
                         "centers": virtual_source,
                         "covariance": np.asarray([np.asarray(f) @ np.asarray(f).T for f in virtual["factors"]])}
        blocks.append(_initial_latent(virtual_model, virtual_source, {k: v for k, v in options.items() if k != "initial_latent"}))
    latent_state = np.concatenate([block["state"] for block in blocks])

    def site_values(block, state):
        support = block["support"]
        origin, basis, scales = support["origin"], support["basis"], support["coordinate_scales"]
        return origin + (state.reshape(len(origin), basis.shape[1]) * scales) @ basis.T

    latent = site_values(blocks[0], blocks[0]["state"])
    lower = [(-np.inf if lo is None else lo) / scale for (lo, _), scale in zip(theta_bounds, theta_scales, strict=True)]
    upper = [(np.inf if hi is None else hi) / scale for (_, hi), scale in zip(theta_bounds, theta_scales, strict=True)]
    for j, ((lo, hi), scale) in enumerate(zip(theta_bounds, theta_scales, strict=True)):
        # A scaled endpoint must map inside the ORIGINAL floating bound.
        # Division followed by multiplication can otherwise overshoot by 1 ulp.
        while lo is not None and lower[j] * scale < lo:
            lower[j] = np.nextafter(lower[j], np.inf)
        while hi is not None and upper[j] * scale > hi:
            upper[j] = np.nextafter(upper[j], -np.inf)
    lower.extend([-np.inf] * len(latent_state))
    upper.extend([np.inf] * len(latent_state))
    initial = np.r_[theta / theta_scales, latent_state]
    if np.any(initial < lower) or np.any(initial > upper):
        raise ValueError("EIV initial state violates declared coefficient/latent bounds")
    working_variables = model["schema"]["variables"]
    target = model["schema"]["target"]
    fitting_arrays = {**arrays, "train_X": measurement_projection(latent[model["row_sites"]], model["schema"].get("input_geometry"))[0]}
    compiled, enforcement = compile_fit_response(record, context, fitting_arrays, working_variables, target)
    hard = fit_constraints(compiled, enforcement, working_variables)
    native_groups = normalization_groups(record["equation"])
    normalization_ids = list(normalization_groups(record["equation"], free_only=True))

    def restore(state):
        candidate = trial_record(record, names, state[:len(names)] * theta_scales)
        sites, offset = [], len(names)
        for block in blocks:
            size = len(block["state"])
            sites.append(site_values(block, state[offset:offset + size]))
            offset += size
        return candidate, sites[0][model["row_sites"]], sites

    constant = float(np.sum([np.log(np.diag(factor)).sum() + len(factor) * np.log(2 * np.pi) / 2 for factor in model["factors"]]))

    def loss(state):
        candidate, X, all_sites = restore(state)
        white, _, _ = residuals(candidate, X, model, allow_target_violation=True)
        value = .5 * float(np.sum(white**2)) + constant
        if enforcement == "soft" and compiled and compiled["terms"]:
            from .expressions import evaluate
            penalty = response_residuals(evaluate(candidate["equation"], np.asarray(compiled["points"]), working_variables), compiled)
            value += .5 * float(np.sum(penalty**2))
        if virtual is not None:
            virtual_X = all_sites[1]
            prediction = predict_source(candidate, virtual_X, model, allow_target_violation=True)
            raw = np.column_stack([prediction if c == target["column"] else virtual_X[:, model["columns"].index(c)]
                                   for c in virtual_columns]) - np.asarray(virtual["mean"])
            value += .5 * sum(float(np.linalg.solve(f, r) @ np.linalg.solve(f, r))
                              for f, r in zip(virtual["factors"], raw, strict=True))
        return value

    lows = list(hard[1]) if hard else []
    highs = list(hard[2]) if hard else []
    target_bounds = target.get("domain") or [None, None]
    target_scale = np.sqrt(model["covariance"][:, model["measurement_columns"].index(target["column"]),
                                               model["measurement_columns"].index(target["column"])].mean())
    if target_bounds != [None, None]:
        lows.extend([(-np.inf if target_bounds[0] is None else target_bounds[0] / target_scale)] * (len(model["y"]) + len(virtual_source)))
        highs.extend([(np.inf if target_bounds[1] is None else target_bounds[1] / target_scale)] * (len(model["y"]) + len(virtual_source)))
    lows.extend([0.] * len(normalization_ids))
    highs.extend([0.] * len(normalization_ids))
    if quantity is not None:
        if (quantity_scale is None or quantity_tolerance is None or not np.isfinite([quantity_scale, quantity_tolerance]).all()
                or quantity_scale <= 0 or quantity_tolerance <= 0):
            raise ValueError("Profile quantity equality requires an explicit positive scale and physical scan tolerance")
        lows.append(0.)
        highs.append(0.)

    def constraints(state):
        candidate, X, all_sites = restore(state)
        _, prediction, _ = residuals(candidate, X, model, allow_target_violation=True)
        values = list(hard[0](candidate["equation"])) if hard else []
        if target_bounds != [None, None]:
            values.extend(prediction / target_scale)
            if virtual is not None:
                values.extend(predict_source(candidate, all_sites[1], model, allow_target_violation=True) / target_scale)
        values.extend(1e6 * normalization_residuals(candidate["equation"], groups=normalization_ids))
        if quantity is not None:
            values.append((quantity(candidate) - quantity_value) / quantity_scale)
        return np.asarray(values)

    solution, diagnostic = sparse_minimum(loss, initial, (np.asarray(lower), np.asarray(upper)), constraints,
                                         np.asarray(lows), np.asarray(highs),
                                         max_evaluations=options.get("max_evaluations", 20000),
                                         max_wall_seconds=options.get("max_wall_seconds", 120),
                                         tolerance=options.get("tolerance", 1e-7),
                                         linear=_combined_linear(blocks, len(names)))
    candidate, X, sites = restore(solution)
    normalization_validation = validate_coefficient_values(candidate["equation"])
    quantity_check = None
    if quantity is not None:
        actual = quantity(candidate)
        if not np.isfinite(actual) or abs(actual - quantity_value) > quantity_tolerance:
            raise ValueError("Profile quantity equality fails its declared physical scan tolerance")
        quantity_check = dict(requested=quantity_value, actual=actual, scale=quantity_scale,
                              physical_tolerance=quantity_tolerance, independently_verified=True)
    white, prediction, raw = residuals(candidate, X, model)
    virtual_evidence = None
    if virtual is not None:
        virtual_X = sites[1]
        virtual_prediction = predict_source(candidate, virtual_X, model)
        virtual_mean = np.column_stack([virtual_prediction if c == target["column"] else virtual_X[:, model["columns"].index(c)]
                                       for c in virtual_columns])
        discrepancy = virtual_mean - np.asarray(virtual["mean"])
        whitened = np.asarray([np.linalg.solve(f, r) for f, r in zip(virtual["factors"], discrepancy, strict=True)])
        virtual_evidence = dict(observed_source_X=virtual_source.tolist(), observed_mean=np.asarray(virtual["mean"]).tolist(),
                                measurement_columns=virtual_columns,
                                covariance=[(np.asarray(f) @ np.asarray(f).T).tolist() for f in virtual["factors"]],
                                latent_X=virtual_X.tolist(), prediction=virtual_prediction.tolist(), residual=discrepancy.tolist(),
                                whitened_residual=whitened.tolist(), mahalanobis_objective=.5 * float(np.sum(whitened**2)),
                                meaning="Fixed virtual mean/measurement covariance; independent latent candidate sites reoptimized; Gaussian normalizers omitted")
    filter_feasible = True
    if compiled and compiled["terms"]:
        from .expressions import evaluate
        filter_feasible = response_feasible(evaluate(candidate["equation"], np.asarray(compiled["points"]), working_variables), compiled)
    return dict(equation=candidate["equation"], prediction_record=candidate, model=model, objective=loss(solution),
                measurement_nll=.5 * float(np.sum(white**2)) + constant,
                latent_X=X.tolist(), latent_sites=sites[0].tolist(), prediction=prediction.tolist(), virtual=virtual_evidence,
                residual=raw.tolist(), whitened_residual=white.tolist(),
                solver=diagnostic, parameter_names=names, normalization_groups=native_groups,
                normalization_validation=normalization_validation,
                profile_quantity=quantity_check,
                latent_parameterization={**{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in blocks[0]["support"].items()},
                                         "initialization": blocks[0]["initialization"]},
                virtual_parameterization=({**{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in blocks[1]["support"].items()},
                                           "initialization": blocks[1]["initialization"]} if virtual is not None else None),
                response_enforcement=enforcement, response_feasible=bool(filter_feasible),
                observation_model_sha256=value_digest(model["errors"]),
                estimand="latent_relation", meaning="Function of supplied true/latent inputs; not E[y_observed|x_observed]")


def saved_fit(solution):
    """Complete data-only fit evidence, excluding callable/runtime objects."""
    model = solution["model"]
    return {**{key: value for key, value in solution.items() if key not in {"model", "equation", "prediction_record"}},
            "family": FAMILY, "covariance_kind": model["covariance_kind"],
            "measurement_columns": model["measurement_columns"],
            "measurement_units": {v["column"]: v.get("unit") for v in [*model["source_variables"], model["schema"]["target"]]
                                  if v["column"] in model["measurement_columns"]},
            "sample_ids": model["ids"].tolist(), "replicate_sites": model["sites"].tolist(),
            "observed_X": model["X"].tolist(), "observed_y": model["y"].tolist(),
            "error_groups": model["groups"].tolist(), "covariance": model["covariance"].tolist(),
            "covariance_evidence": model["covariance_evidence"], "errors": model["errors"],
            "latent_input_columns": model["columns"], "latent_bounds": model["latent_bounds"],
            "coordinates": "canonical source inputs before chart; canonical working target",
            "inference_scope": "local numerical fixed-structure measurement fit; estimated covariance is contrast-based, not joint-profile MLE"}


def read_eiv_fit(path):
    """Validate a self-contained fit readout without reopening source datasets."""
    from .data import read_json
    from .estimation import _validate_fit_observations

    item = read_json(path)
    if item.get("kind") != "derived_equation" or item.get("fit_schema_version") != 2 or not isinstance(item.get("eiv"), dict):
        raise ValueError("Expected a current named EIV derived fit")
    observations = _validate_fit_observations(item)
    train = observations["available_rows"]["train"]
    if item["eiv"].get("sample_ids") != train["sample_ids"]:
        raise ValueError("EIV fit rows differ from its frozen Train observation context")
    for label, saved in (("replicate_site", "replicate_sites"), ("error_group", "error_groups")):
        if train[label] is not None and item["eiv"].get(saved) != train[label]:
            raise ValueError("EIV fit " + label + " labels differ from its frozen Train observation context")
    record = item.get("prediction_record")
    if not isinstance(record, dict) or record.get("kind") != "explicit" or record.get("equation") != item.get("equation"):
        raise ValueError("EIV fitted prediction and authoritative equation disagree")
    validate_saved_fit(record, item["eiv"])
    return item


def validate_saved_fit(record, evidence):
    """Validate frozen EIV evidence without source files or model execution."""
    from .execution_views import verify_subject
    from .model import _frozen_units, validate_prediction

    if record.get("kind") != "explicit":
        raise ValueError("EIV saved evidence requires its explicit fitted Prediction")
    verify_subject(record)
    schema = prediction_schema(record)
    _frozen_units(schema, {"equations": [record["equation"]]}, reading=True)
    validate_prediction(schema, [record["equation"]], subject={"prediction": record}, reading=True)
    n, q = len(evidence["sample_ids"]), len(evidence["measurement_columns"])
    variables, target = input_variables(schema), schema["target"]
    columns = [v["column"] for v in variables]
    errors = validate_errors(evidence["errors"], columns, target["column"])
    groups = normalization_groups(record["equation"])
    if evidence["normalization_groups"] != groups:
        raise ValueError("EIV saved normalization declarations changed")
    validate_coefficient_values(record["equation"])
    if (not n or len(set(evidence["sample_ids"])) != n or evidence["latent_input_columns"] != columns
            or evidence["measurement_columns"] != errors["columns"]
            or evidence["observation_model_sha256"] != value_digest(errors)):
        raise ValueError("EIV row identity, source columns or frozen measurement declaration changed")
    dimensions = {"observed_X": (n, len(columns)), "latent_X": (n, len(columns)),
                  "observed_y": (n,), "prediction": (n,), "residual": (n, q), "whitened_residual": (n, q)}
    numeric = {key: np.asarray(evidence[key], float) for key in dimensions}
    if any(value.shape != dimensions[key] or not np.isfinite(value).all() for key, value in numeric.items()):
        raise ValueError("EIV complete numeric row evidence is missing, invalid or misaligned")
    matrices = np.asarray(evidence["covariance"], float)
    if matrices.shape != (n, q, q) or np.asarray(evidence["residual"]).shape != (n, q):
        raise ValueError("EIV saved measurements, covariance and residual masks are not aligned")
    factors = np.asarray([covariance_factor(matrix) for matrix in matrices])
    observed = np.column_stack([numeric["observed_y"] if c == target["column"] else numeric["observed_X"][:, columns.index(c)]
                                for c in errors["columns"]])
    mean = np.column_stack([numeric["prediction"] if c == target["column"] else numeric["latent_X"][:, columns.index(c)]
                            for c in errors["columns"]])
    if (not np.array_equal(observed - mean, numeric["residual"])
            or not np.allclose(np.einsum("nij,nj->ni", factors, numeric["whitened_residual"]), numeric["residual"], rtol=1e-12, atol=1e-14)):
        raise ValueError("EIV saved raw/whitened residuals contradict its measurements and covariance")
    if (not evidence.get("solver", {}).get("success") or not evidence["solver"].get("feasible")
            or any(len(evidence[key]) != n for key in ("observed_X", "observed_y", "latent_X", "prediction", "replicate_sites", "error_groups"))):
        raise ValueError("EIV fit lacks converged feasible complete row evidence")
    return evidence
