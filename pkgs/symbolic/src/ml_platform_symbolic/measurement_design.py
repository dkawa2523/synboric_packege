"""Finite, declared measurement candidates; never an automatic experiment."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from .data import column_to_working, digest, new_directory, read_json, value_digest, verify_inventory, write_json
from .eiv import (
    BASELINE_IMPROVEMENT,
    _latent_constraints,
    covariance_factor,
    latent_coordinates,
    predict_source,
    saved_fit,
    solve_eiv,
    trial_record,
    validate_saved_fit,
    working_covariance,
)
from .numerical_fidelity import local_difference
from .parameters import free_parameter_bounds, free_parameter_names, parameter_tangent


def validate_measurement_requests(requests):
    if not isinstance(requests, dict):
        raise ValueError("measurement_requests must map names to finite measurement protocols")
    for name, request in requests.items():
        if (not isinstance(name, str) or not name or ":" in name or not isinstance(request, dict)
                or not {"kind", "ids", "points", "input_units", "protocol"} <= set(request)
                or set(request) - {"kind", "ids", "points", "input_units", "protocol", "quantity_ids"}
                or request["kind"] not in {"parameter_information", "rival_refit"}):
            raise ValueError("Each measurement request declares kind, ids, points, input_units and protocol")
        ids, points = request["ids"], request["points"]
        if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids) or any(not isinstance(v, str) or not v for v in ids):
            raise ValueError("Measurement requests need explicit unique candidate IDs")
        if request["kind"] == "rival_refit" and len(ids) < 2:
            raise ValueError("Rival refitting requires at least two fixed structures")
        if "quantity_ids" in request:
            quantities = request["quantity_ids"]
            if (request["kind"] != "parameter_information" or not isinstance(quantities, list) or not quantities
                    or any(not isinstance(q, str) or not q for q in quantities) or len(set(quantities)) != len(quantities)):
                raise ValueError("parameter_information quantity_ids select unique predeclared Study quantities")
        if not isinstance(points, list) or not points:
            raise ValueError("Declare a nonempty finite candidate point table")
        seen = set()
        for point in points:
            if (not isinstance(point, dict) or set(point) != {"id", "at", "cost"}
                    or not isinstance(point["id"], str) or not point["id"] or ":" in point["id"] or point["id"] in seen
                    or not isinstance(point["at"], dict) or not point["at"]
                    or any(type(v) not in (int, float) or not np.isfinite(v) for v in point["at"].values())):
                raise ValueError("Each measurement point needs a unique id, every input coordinate and cost")
            seen.add(point["id"])
            cost = point["cost"]
            if (not isinstance(cost, dict) or set(cost) != {"value", "unit"}
                    or type(cost["value"]) not in (int, float) or not np.isfinite(cost["value"]) or cost["value"] < 0
                    or not isinstance(cost["unit"], str) or not cost["unit"]):
                raise ValueError("Measurement cost needs a finite nonnegative value and declared unit")
        protocol = request["protocol"]
        if (not isinstance(protocol, dict) or set(protocol) != {"columns", "units", "covariance"}
                or protocol["covariance"].get("kind") != "known"):
            raise ValueError("Virtual measurement covariance must be fixed, never estimated from virtual means")
    return deepcopy(requests)


def _protocol(request, point, model):
    definitions = {v["column"]: v for v in [*model["source_variables"], model["schema"]["target"]]}
    if set(point["at"]) != set(model["columns"]) or set(request["input_units"]) != set(model["columns"]):
        raise ValueError("Measurement conditions and input units must name every original input")
    X = []
    for column in model["columns"]:
        definition = definitions[column]
        X.append(column_to_working(point["at"][column], model["schema"], definition, request["input_units"][column]))
    protocol = request["protocol"]
    columns = protocol["columns"]
    if (not isinstance(columns, list) or not columns or len(set(columns)) != len(columns)
            or model["schema"]["target"]["column"] not in columns or not set(columns) <= set(definitions)
            or set(protocol["units"]) != set(columns)):
        raise ValueError("Virtual protocol independently declares its stochastic inputs and target, exact order and units")
    covariance = protocol["covariance"]
    if set(covariance) == {"kind", "values"}:
        matrix = np.asarray(covariance["values"], float)
    elif set(covariance) == {"kind", "by_sample"} and point["id"] in covariance["by_sample"]:
        matrix = np.asarray(covariance["by_sample"][point["id"]], float)
    else:
        raise ValueError("Fixed virtual covariance must cover each declared measurement point")
    if matrix.shape != (len(columns), len(columns)):
        raise ValueError("Virtual covariance shape differs from the measurement vector")
    matrix = working_covariance(matrix, model["schema"], definitions, columns, protocol["units"])
    return np.asarray([X]), covariance_factor(matrix), matrix


def _effective_information(record, X, factors, row_sites, model, names, scales):
    parameters = record["equation"]["parameters"]
    theta = np.asarray([parameters[name]["value"] for name in names])
    bounds = free_parameter_bounds(record["equation"], names)
    q = len(model["measurement_columns"])
    y_index = model["measurement_columns"].index(model["schema"]["target"]["column"])
    support = latent_coordinates(model, X)
    basis, latent_scales = support["basis"], support["coordinate_scales"]
    width = basis.shape[1]
    design = np.zeros((len(X), q, len(names)))
    latent = np.zeros((len(X), q, width))
    design_error = np.zeros_like(design)
    latent_error = np.zeros_like(latent)
    for row, source in enumerate(X):
        for j, (scale, limit) in enumerate(zip(scales, bounds, strict=True)):
            def prediction(value, j=j, source=source):
                values = theta.copy()
                values[j] = value
                return predict_source(trial_record(record, names, values), source[None, :], model)[0]
            design[row, y_index, j], design_error[row, y_index, j] = local_difference(prediction, theta[j], scale, limit)
        local_support = {**support, "origin": source[None, :]}
        limits = _latent_constraints(model, local_support, latent_scales)
        for j in range(width):
            direction = basis[:, j] * latent_scales[j]
            lower, upper = -np.inf, np.inf
            if limits is not None:
                for slope, low, high in zip(limits[0].toarray()[:, j], limits[1], limits[2], strict=True):
                    if slope > 0:
                        lower, upper = max(lower, low / slope), min(upper, high / slope)
                    elif slope < 0:
                        lower, upper = max(lower, high / slope), min(upper, low / slope)
            def prediction(value, direction=direction, source=source):
                return predict_source(record, (source + value * direction)[None, :], model)[0]
            for feature in model["measured_inputs"]:
                position = model["measurement_columns"].index(model["columns"][feature])
                latent[row, position, j] = direction[feature]
            latent[row, y_index, j], latent_error[row, y_index, j] = local_difference(prediction, 0., 1., [lower, upper])
        design[row] = np.linalg.solve(factors[row], design[row])
        latent[row] = np.linalg.solve(factors[row], latent[row])
        multiplier = abs(np.linalg.solve(factors[row], np.eye(q)))
        design_error[row] = multiplier @ design_error[row]
        latent_error[row] = multiplier @ latent_error[row]
    error = float(np.hypot.reduce(design_error.ravel(), initial=0.))
    row_sites = np.asarray(row_sites)
    counts = np.unique(row_sites, return_counts=True)[1]
    reduced = []
    for site in np.split(np.argsort(row_sites, kind="stable"), np.cumsum(counts)[:-1]):
        A = design[site].reshape(len(site) * q, len(names))
        B = latent[site].reshape(len(A), width)
        if B.shape[1]:
            U, singular, _ = np.linalg.svd(B, full_matrices=False)
            uncertainty = float(np.hypot.reduce(latent_error[site].ravel(), initial=0.))
            if singular[-1] <= max(uncertainty, singular[0] * 1e-12):
                raise ValueError("Latent measurement sensitivity is numerically unresolved")
            error += 2 * uncertainty / singular[-1] * float(np.linalg.norm(A))
            A = A - U @ (U.T @ A)
        reduced.append(A)
    return np.vstack(reduced), error


def _spectrum(factor, resolution):
    _, singular, directions = np.linalg.svd(factor, full_matrices=False)
    if len(directions) < factor.shape[1]:
        basis, _ = np.linalg.qr(directions.T, mode="complete")
        directions = np.vstack((directions, basis[:, len(directions):].T))
        singular = np.pad(singular, (0, len(directions) - len(singular)))
    threshold = max(resolution, float(singular[0]) * np.finfo(float).eps * max(factor.shape)) if len(singular) else 0.
    if not np.isfinite(threshold):
        raise ValueError("Measurement sensitivity is numerically unresolved")
    return singular, directions, threshold


def _summary(factor, spectrum):
    singular, _, threshold = spectrum
    rank = int(np.sum(singular > threshold))
    with np.errstate(over="ignore", invalid="ignore"):
        matrix, information_singular = factor.T @ factor, singular**2
        information_threshold = threshold * threshold
    if (not np.isfinite(matrix).all() or not np.isfinite(information_singular).all()
            or not np.isfinite(information_threshold) or np.any((singular > threshold) & (information_singular == 0))):
        raise ValueError("Measurement information is unrepresentable")
    return dict(matrix=matrix.tolist(), singular_values=information_singular.tolist(), rank=rank, rank_threshold=information_threshold,
                log_determinant=float(2 * np.sum(np.log(singular))) if len(matrix) and rank == len(matrix) else None)


def _feasible_information(record, names, scales, before, addition, thresholds, *, extra_constraints=False):
    """Restrict the nuisance-projected information to regular coefficient directions."""
    geometry = parameter_tangent(record["equation"], names, scales)
    result = {**geometry, "scope": (
        "Local information on regular coefficient-normalization equalities and inactive coefficient bounds; "
        "latent-input nuisance directions have already been projected out. "
        "Not a confidence interval, global identification or active-inequality-cone result")}
    if geometry["status"] != "computed":
        return result
    if extra_constraints:
        return {**result, "status": "unavailable", "reason": (
            "Hard response, target support or latent-input inequalities may restrict joint coefficient and latent directions; "
            "their tangent or active cone has not been established")}
    basis = np.asarray(geometry["basis"]).reshape(len(names), geometry["dimension"])
    projected_before = before @ basis
    projected_addition = addition @ basis
    projected_after = np.vstack((projected_before, projected_addition))
    before_summary = _summary(projected_before, _spectrum(projected_before, thresholds[0]))
    after_summary = _summary(projected_after, _spectrum(projected_after, thresholds[1]))
    if after_summary["rank"] < before_summary["rank"]:
        return {**result, "status": "unavailable", "reason": "Joint sensitivity after the measurement is numerically unresolved"}
    return {**result, "before": before_summary, "after": after_summary,
            "increment": (projected_addition.T @ projected_addition).tolist(),
            "rank_threshold_rule": "Same absolute information threshold as the ambient matrix; tiny projection residuals do not create an identified direction",
            "direction_coordinates": "Columns of basis in delta(parameter)/parameter_scale coordinates"}


def _quantity_variance(spectrum, gradient):
    """Solve only on an explicitly estimable rowspace, without ridge repair."""
    singular, directions, threshold = spectrum
    active = singular > threshold
    norm = np.hypot.reduce(gradient, initial=0.)
    unresolved = np.hypot.reduce(directions[~active] @ gradient, initial=0.)
    common = dict(gradient_norm=float(norm), unresolved_component=float(unresolved),
                  rowspace_tolerance=float(norm * 1e-7), information_rank=int(active.sum()))
    if not np.isfinite(norm) or norm == 0:
        return {**common, "status": "unavailable", "variance_proxy": None,
                "reason": "Zero/unresolved first derivative does not establish quantity identification"}
    if unresolved > norm * 1e-7:
        return {**common, "status": "unavailable", "variance_proxy": None,
                "reason": "Quantity gradient has a component outside the information rowspace"}
    with np.errstate(over="ignore", invalid="ignore"):
        variance = float(np.sum(((directions[active] @ gradient) / singular[active]) ** 2))
    if not np.isfinite(variance):
        return {**common, "status": "unavailable", "variance_proxy": None,
                "reason": "Local quantity variance is unrepresentable"}
    return {**common, "status": "ok", "variance_proxy": variance,
            "reason": None}


def _quantities(request, record, context, names, scales, before, after, spectra, feasible):
    from .question_results import compile_quantity, get_quantity, quantity_function, require_inference_quantity

    result, unresolved = [], []
    bounds = free_parameter_bounds(record["equation"], names)
    theta = np.asarray([record["equation"]["parameters"][n]["value"] for n in names])
    scope = ("First-order local variance proxy in the ambient coefficient family for the reused definition and unit. "
             "The regular coefficient family is evaluated separately. No inference request or confidence is used.")
    if feasible["status"] == "computed":
        basis = np.asarray(feasible["basis"]).reshape(len(names), feasible["dimension"])
        projected_spectra = (_spectrum(before @ basis, spectra[0][2]), _spectrum(after @ basis, spectra[1][2]))
    for name in request.get("quantity_ids", []):
        selected = get_quantity(context, name)
        detail = dict(quantity_id=name, definition=selected.get("definition") or selected.get("definitions"),
                      unit=selected["unit"], scope=scope)
        try:
            definition = compile_quantity(record, context, selected)
            detail["definition"] = definition
            require_inference_quantity(definition, record["equation"])
            function = quantity_function(definition, context)
            detail["value"] = function(record)
            gradient, errors = [], []
            for i, (scale, bound) in enumerate(zip(scales, bounds, strict=True)):
                def at(value, i=i):
                    values = theta.copy()
                    values[i] = value
                    return function(trial_record(record, names, values))
                column, error = local_difference(at, theta[i], scale, bound)
                gradient.append(column)
                errors.append(error)
            gradient = np.asarray(gradient)
            if np.hypot.reduce(errors, initial=0.) > 1e-7 * np.hypot.reduce(gradient, initial=0.):
                raise ValueError("First-order sensitivity of the quantity is numerically unresolved")
            restricted = {"status": feasible["status"], "reason": feasible["reason"],
                          "scope": "First-order quantity variance proxy on the saved regular coefficient directions"}
            if feasible["status"] == "computed":
                projected = gradient @ basis
                restricted.update(gradient_scaled=projected.tolist(),
                                  before=_quantity_variance(projected_spectra[0], projected),
                                  after=_quantity_variance(projected_spectra[1], projected))
            detail.update(gradient_scaled=gradient.tolist(), before=_quantity_variance(spectra[0], gradient),
                          after=_quantity_variance(spectra[1], gradient), feasible=restricted)
        except (ValueError, TypeError, KeyError, ArithmeticError, np.linalg.LinAlgError) as error:
            failure = {"status": "unavailable", "variance_proxy": None, "reason": str(error)}
            detail.update(before=failure, after=deepcopy(failure))
            unresolved.append(name)
        result.append(detail)
    return result, unresolved


def scheduled_result(context, records, options):
    """Freeze every finite condition/model row before launching any solver."""
    requests = validate_measurement_requests(context.get("measurement_requests", {}))
    selected = options.get("requests", list(requests))
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= requests.keys():
        raise ValueError("Select unique frozen measurement request IDs")
    known = {record["id"]: record for record in records}
    if options.get("ids") and any(not set(requests[name]["ids"]) <= set(options["ids"]) for name in selected):
        raise ValueError("Selected immutable measurement requests must retain every declared model ID")
    results = []
    for name in selected:
        request = requests[name]
        if not set(request["ids"]) <= known.keys():
            raise ValueError("Measurement request refers to unknown immutable candidate IDs")
        for point in request["points"]:
            for candidate in request["ids"]:
                results.append(dict(id=candidate, candidate_id=candidate, measurement_id=name + ":" + point["id"],
                                    request_id=name, kind=request["kind"], point=point, input_units=request["input_units"],
                                    protocol=request["protocol"], outcome="unavailable", status="not_started", reason="Criterion not started"))
    return dict(result_kind="measurement.design/v2", results=results, outcome="unavailable",
                requests={name: requests[name] for name in selected}, subjects={}, real_fits={},
                scope="Finite candidate evaluation only; no observation fabricated, experiment executed, candidate adopted or source fit modified")


def _baseline_information(base, fit):
    names, model = fit["parameter_names"], fit["model"]
    if not names:
        raise ValueError("This fixed structure has no independent coefficients for parameter information")
    scales = np.asarray([abs(fit["equation"]["parameters"][n]["value"]) or 1.0 for n in names])
    centers = np.asarray(fit["latent_X"])
    before, resolution = _effective_information(base, centers, model["factors"], model["row_sites"], model, names, scales)
    problem = fit["real_problem"]
    compiled, enforcement = problem["response"], problem["response_enforcement"]
    restricted = problem["target_bounds"] != [None, None] or bool(compiled and enforcement == "hard" and compiled["terms"])
    nuisance = latent_coordinates(model, centers)
    restricted |= _latent_constraints(model, nuisance, nuisance["coordinate_scales"]) is not None
    return names, scales, before, _spectrum(before, resolution), restricted


def run(context, records, rows, arrays, directory, options):
    result = scheduled_result(context, records, options)
    requests, results = result["requests"], result["results"]
    known, fits = {record["id"]: record for record in records}, {}
    bases, information = {}, {}
    entries = {(row["request_id"], row["point"]["id"], row["id"]): row for row in results}
    directory = Path(directory)
    write_json(directory / "progress.json", result)
    budget = {key: options[key] for key in ("max_evaluations", "max_wall_seconds", "tolerance") if key in options}
    for name, request in requests.items():
        for candidate in request["ids"]:
            if candidate not in fits:
                try:
                    fits[candidate] = solve_eiv(known[candidate], context, arrays, options=budget, likelihood_only=True)
                except (ValueError, TypeError, np.linalg.LinAlgError) as error:
                    fits[candidate] = str(error)
                if isinstance(fits[candidate], dict):
                    fit = fits[candidate]
                    result["subjects"][candidate] = fit["prediction_record"]
                    result["real_fits"][candidate] = saved_fit(fit)
                    names = fit["parameter_names"]
                    bases[candidate] = trial_record(known[candidate], names, [fit["equation"]["parameters"][n]["value"] for n in names])
                write_json(directory / "progress.json", result)
        for point in request["points"]:
            for candidate in request["ids"]:
                entry = entries[name, point["id"], candidate]
                entry.update(status="running", reason=None)
                write_json(directory / "progress.json", result)
                try:
                    fit = fits[candidate]
                    if isinstance(fit, str):
                        raise ValueError(fit)
                    model = fit["model"]
                    X, factor, covariance = _protocol(request, point, model)
                    base = bases[candidate]
                    prediction = predict_source(base, X, model)[0]
                    entry.update(covariance=covariance.tolist(), source_X=X.tolist(), prediction=float(prediction))
                    if request["kind"] == "parameter_information":
                        if candidate not in information:
                            information[candidate] = _baseline_information(base, fit)
                        names, scales, before, baseline_spectrum, restricted = information[candidate]
                        prospective = {**model, "measurement_columns": request["protocol"]["columns"],
                                       "measured_inputs": [i for i, c in enumerate(model["columns"]) if c in request["protocol"]["columns"]],
                                       "covariance": np.asarray([covariance]), "centers": X}
                        addition, resolution = _effective_information(base, X, np.asarray([factor]), np.asarray([0]),
                                                                      prospective, names, scales)
                        after = np.vstack((before, addition))
                        after_spectrum = _spectrum(after, np.hypot(baseline_spectrum[2], resolution))
                        spectra = (baseline_spectrum, after_spectrum)
                        prior, updated = _summary(before, baseline_spectrum), _summary(after, after_spectrum)
                        entry.update(parameter_names=names, parameter_scales=scales.tolist(), before=prior)
                        if updated["rank"] < prior["rank"]:
                            raise ValueError("Joint sensitivity after the measurement is numerically unresolved")
                        nuisance = latent_coordinates(prospective, X)
                        restricted |= _latent_constraints(prospective, nuisance, nuisance["coordinate_scales"]) is not None
                        feasible = _feasible_information(base, names, scales, before, addition,
                                                         (baseline_spectrum[2], after_spectrum[2]), extra_constraints=restricted)
                        quantities, unresolved = _quantities(request, base, context, names, scales, before, after, spectra, feasible)
                        entry.update(outcome="unavailable" if unresolved else "ok",
                                     reason="Unresolved quantities: " + ", ".join(unresolved) if unresolved else None,
                                     after=updated, increment=(addition.T @ addition).tolist(),
                                     feasible_directions=feasible,
                                     quantities=quantities,
                                     scope="Local scaled ambient coefficient information with latent inputs projected out; covariance fixed at real-Train estimate. Active bounds/normalization restrict feasible directions; no CI or global identification claim")
                    else:
                        rivals = []
                        mean = np.column_stack([np.asarray([prediction]) if c == model["schema"]["target"]["column"] else X[:, model["columns"].index(c)]
                                                for c in request["protocol"]["columns"]])
                        for rival in request["ids"]:
                            if rival == candidate:
                                continue
                            value = dict(rival=rival, outcome="unavailable")
                            rivals.append(value)
                            try:
                                rival_fit = fits[rival]
                                if isinstance(rival_fit, str):
                                    raise ValueError(rival_fit)
                                rival_record = bases[rival]
                                augmented = solve_eiv(rival_record, context, arrays, reference=rival_fit, likelihood_only=True,
                                                      options={**budget, "initial_latent": rival_fit["latent_sites"]},
                                                      virtual={"X": X, "mean": mean, "factors": [factor],
                                                               "measurement_columns": request["protocol"]["columns"]})
                                real_increment = augmented["measurement_nll_increment"]
                                change = real_increment + augmented["virtual"]["mahalanobis_objective"]
                                value.update(minimum_objective_increment=float(change), refit=saved_fit(augmented),
                                             real_train_objective_increment=real_increment,
                                             virtual_mahalanobis_objective=augmented["virtual"]["mahalanobis_objective"],
                                             equation=augmented["equation"], scope="Real Train NLL deterioration plus virtual-mean Mahalanobis discrepancy after coefficient and all real/virtual latent-site refitting; fixed covariance, no Gaussian normalizers, no power/expected-utility claim")
                                if real_increment < -BASELINE_IMPROVEMENT:
                                    value["reason"] = "A feasible rival refit improves the named real-Train baseline"
                                else:
                                    value["outcome"] = "ok"
                            except (ValueError, TypeError, np.linalg.LinAlgError) as error:
                                value["reason"] = str(error)
                        entry.update(rivals=rivals, outcome="ok" if all(r["outcome"] == "ok" for r in rivals) else "unavailable")
                except (ValueError, TypeError, np.linalg.LinAlgError) as error:
                    entry["reason"] = str(error)
                entry["status"] = entry["outcome"]
                result["outcome"] = "ok" if any(r["outcome"] == "ok" for r in results) else "unavailable"
                write_json(directory / "progress.json", result)
    write_json(directory / "measurement_results.json", result)
    return result


def save_measurement_plan(result, ids, *, reason, run_dir):
    from .equation_evaluation.api import _pack_evaluation

    source = Path(result)
    source = source / "result.json" if source.is_dir() else source
    data = read_measurement_result(source)
    job = read_json(source.parent / "job.json")
    if data.get("result_kind") != "measurement.design/v2" or not isinstance(reason, str) or not reason.strip():
        raise ValueError("A measurement plan needs a saved measurement result and explicit reason")
    known = {row["measurement_id"] for row in data["results"]}
    if not isinstance(ids, (list, tuple)) or not ids or len(set(ids)) != len(ids) or not set(ids) <= known:
        raise ValueError("Choose explicit unique request_id:point_id measurement IDs")
    selected = [row for row in data["results"] if row["measurement_id"] in ids]
    if any(row["outcome"] != "ok" for row in selected):
        raise ValueError("Selected measurement has unavailable criteria; no plan published")
    plan = dict(
        schema_version=3, kind="finite_measurement_plan", analysis_path=str(source.resolve()),
        analysis_sha256=digest(source), study_sha256=data.get("study_sha256"), ids=list(ids), reason=reason,
        selected=deepcopy(selected), request=deepcopy(data["request"]), request_sha256=data["request_sha256"],
        requests=deepcopy(data["requests"]), declarations=deepcopy(job["declarations"]),
        observation_context=deepcopy(data["observation_context"]),
        **{name: data["observation_context"][name] for name in ("data_sha256", "split_sha256", "prepared_sha256")},
        subjects=deepcopy(data["subjects"]), request_subjects=deepcopy(data["request_subjects"]),
        real_fits=deepcopy(data["real_fits"]),
        constraint_application=deepcopy(data["constraint_application"]),
        selection_scope="Only selected measurement IDs and their declared model rows form this plan; the complete original request is retained as context, not as additional answered or selected conditions",
        scope="Explicit user choice of saved finite candidate conditions; no experiment, adoption or observations")
    _validate_measurement_plan(plan)
    directory = new_directory(run_dir)
    write_json(directory / "measurement_plan.json", _pack_evaluation(plan, list(plan["request_subjects"].values())))
    write_json(directory / "manifest.json", dict(schema_version=1, kind="finite_measurement_plan",
        files={"measurement_plan.json": digest(directory / "measurement_plan.json")}))
    return directory


def read_measurement_result(path):
    """Read the current self-contained evaluation through its shared data-only boundary."""
    from .equation_evaluation.api import read_evaluation_result

    result = read_evaluation_result(path)
    if result.get("result_kind") != "measurement.design/v2":
        raise ValueError("Unexpected saved evaluation kind")
    return result


def _validate_measurement_result(result):
    """Keep the analysis owner's saved scientific evidence checks."""
    from .execution_views import verify_subject

    if result.get("result_kind") != "measurement.design/v2":
        raise ValueError("Expected a saved finite measurement-candidate result")
    validate_measurement_requests(result["requests"])
    subjects, fits = result.get("subjects"), result.get("real_fits")
    if not isinstance(subjects, dict) or not isinstance(fits, dict) or subjects.keys() != fits.keys():
        raise ValueError("Measurement readout requires its frozen fitted subjects")
    for identifier, record in subjects.items():
        if record.get("kind") != "explicit":
            raise ValueError("Measurement criteria require explicit frozen subjects")
        verify_subject(record)
        validate_saved_fit(record, fits[identifier])
    for row in result["results"]:
        if row["measurement_id"] != row["request_id"] + ":" + row["point"]["id"]:
            raise ValueError("Measurement row identity differs from its frozen conditions")
        if row["outcome"] == "ok":
            if row["candidate_id"] not in subjects:
                raise ValueError("Measurement row lost its fitted subject")
            covariance_factor(row["covariance"])
            if row["kind"] == "parameter_information":
                n = len(row["parameter_names"])
                if any(np.asarray(row[key]["matrix"]).shape != (n, n) for key in ("before", "after")):
                    raise ValueError("Measurement information and coefficient order disagree")
                feasible = row["feasible_directions"]
                if feasible["parameter_names"] != row["parameter_names"] or feasible["parameter_scales"] != row["parameter_scales"]:
                    raise ValueError("Feasible information differs from its coefficient coordinates")
                if feasible["status"] == "computed":
                    k = feasible["dimension"]
                    if (np.asarray(feasible["basis"]).shape != (n, k)
                            or any(np.asarray(feasible[key]["matrix"]).size != k*k for key in ("before", "after"))):
                        raise ValueError("Feasible information and regular direction dimensions disagree")
            else:
                for rival in row["rivals"]:
                    if rival["outcome"] == "ok" and (not np.isfinite(rival["minimum_objective_increment"])
                                                     or rival["minimum_objective_increment"] < -BASELINE_IMPROVEMENT):
                        raise ValueError("Invalid saved rival objective increment")
                    if rival["outcome"] == "ok":
                        record = subjects[rival["rival"]]
                        names = free_parameter_names(record["equation"])
                        fitted = trial_record(record, names, [rival["equation"]["parameters"][n]["value"] for n in names])
                        if fitted["equation"] != rival["equation"]:
                            raise ValueError("Rival refit changed its frozen equation structure or coefficient meanings")
                        validate_saved_fit(fitted, rival["refit"])
                        if rival["refit"]["real_problem_sha256"] != fits[rival["rival"]]["real_problem_sha256"]:
                            raise ValueError("Rival refit changed the real measurement problem")
    return result


def read_measurement_plan(path):
    from .equation_evaluation.api import _unpack_evaluation

    source = Path(path)
    source = source / "measurement_plan.json" if source.is_dir() else source
    verify_inventory(source.parent, "finite_measurement_plan", required=(source.name,))
    result, _ = _unpack_evaluation(read_json(source))
    return _validate_measurement_plan(result)


def _validate_measurement_plan(result):
    from .coordinates import prediction_schema
    from .equation_evaluation.api import _validate_evaluation_subject, _validate_observation_context
    from .expression_graph import expanded_equation
    from .question_results import declared_quantities
    from .units import unit_policy

    if (result.get("kind") != "finite_measurement_plan" or result.get("schema_version") != 3
            or not isinstance(result.get("reason"), str) or not result["reason"].strip()
            or not isinstance(result.get("ids"), list) or not result["ids"] or len(set(result["ids"])) != len(result["ids"])
            or not isinstance(result.get("selected"), list)
            or set(result["ids"]) != {row["measurement_id"] for row in result["selected"]}):
        raise ValueError("Expected an explicit saved finite measurement plan")
    _validate_observation_context(result.get("observation_context"))
    if any(result.get(name) != result["observation_context"][name]
           for name in ("data_sha256", "split_sha256", "prepared_sha256")):
        raise ValueError("Measurement plan observation context differs from its data/split/prepared identity")
    request, declarations = result.get("request"), result.get("declarations")
    if (not isinstance(request, dict) or request.get("kind") != "measurement"
            or value_digest(request) != result.get("request_sha256") or not isinstance(declarations, dict)
            or set(declarations) != {"quantities", "questions", "measurement_requests"}
            or declarations["quantities"] != request.get("quantities", {}) or declarations["questions"]
            or declarations["measurement_requests"] != request.get("requests")):
        raise ValueError("Measurement plan lost its complete original request/declarations")
    declared_quantities(declarations["quantities"])
    validate_measurement_requests(declarations["measurement_requests"])
    requests = result.get("requests")
    if (not isinstance(requests, dict) or not requests
            or any(name not in declarations["measurement_requests"] or entry != declarations["measurement_requests"][name]
                   for name, entry in requests.items())):
        raise ValueError("Measurement plan evaluated requests differ from its original declarations")
    originals, fitted = result.get("request_subjects"), result.get("subjects")
    if not isinstance(originals, dict) or not isinstance(fitted, dict) or not fitted.keys() <= originals.keys():
        raise ValueError("Measurement plan lost original-to-fitted subject relationships")
    for record in [*originals.values(), *fitted.values()]:
        _validate_evaluation_subject(record)
    for name, record in fitted.items():
        original = {**originals[name], "equation": expanded_equation(originals[name]["equation"])}
        names = free_parameter_names(original["equation"])
        with unit_policy(prediction_schema(record)):
            expected = trial_record(original, names, [record["equation"]["parameters"][n]["value"] for n in names])
        if expected != record:
            raise ValueError("Measurement fitted subject differs from its original structure, coordinates or conditions")
    expected_rows = set()
    for name, entry in requests.items():
        for point in entry["points"]:
            if name + ":" + point["id"] in result["ids"]:
                expected_rows.update((name, point["id"], candidate) for candidate in entry["ids"])
    actual_rows = [(row["request_id"], row["point"]["id"], row["candidate_id"]) for row in result["selected"]]
    if len(set(actual_rows)) != len(actual_rows) or set(actual_rows) != expected_rows:
        raise ValueError("Measurement plan must retain every declared model at each selected condition")
    for row in result["selected"]:
        entry = requests[row["request_id"]]
        point = next(point for point in entry["points"] if point["id"] == row["point"]["id"])
        if (row["outcome"] != "ok" or row["id"] != row["candidate_id"] or row["point"] != point
                or row["kind"] != entry["kind"] or row["protocol"] != entry["protocol"] or row["input_units"] != entry["input_units"]):
            raise ValueError("Measurement plan criterion differs from its declared condition/protocol")
    _validate_measurement_result({"result_kind": "measurement.design/v2", "requests": requests,
                                  "subjects": fitted, "results": result["selected"], "real_fits": result.get("real_fits")})
    train = result["observation_context"]["available_rows"]["train"]["sample_ids"]
    if any(fit.get("sample_ids") != train for fit in result["real_fits"].values()):
        raise ValueError("Measurement plan real fit differs from its frozen Train observation context")
    return result
