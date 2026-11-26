"""Finite, declared measurement candidates; never an automatic experiment."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from .data import digest, read_json, value_digest, verify_inventory, write_json
from .eiv import (
    _latent_constraints,
    covariance_factor,
    latent_coordinates,
    predict_source,
    saved_fit,
    solve_eiv,
    trial_record,
    validate_saved_fit,
)
from .parameters import free_parameter_bounds, free_parameter_names, parameter_tangent
from .units import apply_coordinate, quantity_conversion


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
        scale, offset = quantity_conversion(request["input_units"][column], definition.get("unit"), definition.get("coordinate_role"))
        X.append(float(apply_coordinate(point["at"][column], scale, offset)))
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
    scales = np.asarray([quantity_conversion(protocol["units"][c], definitions[c].get("unit"), "difference")[0]
                         for c in protocol["columns"]])
    if matrix.shape != (len(scales), len(scales)):
        raise ValueError("Virtual covariance shape differs from the measurement vector")
    matrix = matrix * np.outer(scales, scales)
    return np.asarray([X]), covariance_factor(matrix), matrix


def _column(function, value, scale, bounds):
    h = np.cbrt(np.finfo(float).eps) * scale
    lo, hi = bounds
    minus, plus = max(value - h, lo) if lo is not None else value - h, min(value + h, hi) if hi is not None else value + h
    if not minus < plus:
        raise ValueError("No representable local measurement-information probe")
    coarse = (function(plus) - function(minus)) / (plus - minus)
    half_minus, half_plus = value + (minus - value) / 2, value + (plus - value) / 2
    fine = (function(half_plus) - function(half_minus)) / (half_plus - half_minus)
    if not np.isfinite([coarse, fine]).all() or abs(coarse - fine) > 1e-3 * max(abs(coarse), abs(fine), np.finfo(float).tiny):
        raise ValueError("Local information is unresolved at the declared numerical probe")
    return fine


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
    for row, source in enumerate(X):
        for j, (scale, limit) in enumerate(zip(scales, bounds, strict=True)):
            def prediction(value, j=j, source=source):
                values = theta.copy()
                values[j] = value
                return predict_source(trial_record(record, names, values), source[None, :], model)[0]
            design[row, y_index, j] = _column(prediction, theta[j], scale, limit) * scale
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
            latent[row, y_index, j] = _column(prediction, 0., 1., [lower, upper])
        design[row] = np.linalg.solve(factors[row], design[row])
        latent[row] = np.linalg.solve(factors[row], latent[row])
    information = np.zeros((len(names), len(names)))
    for site in dict.fromkeys(np.asarray(row_sites).tolist()):
        A = design[np.asarray(row_sites) == site].reshape(-1, len(names))
        B = latent[np.asarray(row_sites) == site].reshape(-1, width) if width else np.empty((len(A), 0))
        if B.shape[1]:
            U, singular, _ = np.linalg.svd(B, full_matrices=False)
            rank = int(np.sum(singular > (singular[0] * 1e-7 if len(singular) else 0)))
            A = A - U[:, :rank] @ (U[:, :rank].T @ A)
        information += A.T @ A
    return information


def _summary(matrix, *, threshold=None):
    singular = np.linalg.svd(matrix, compute_uv=False)
    if threshold is None:
        threshold = float(singular[0] * 1e-7) if len(singular) else 0.0
    rank = int(np.sum(singular > threshold))
    sign, logdet = np.linalg.slogdet(matrix)
    return dict(matrix=matrix.tolist(), singular_values=singular.tolist(), rank=rank, rank_threshold=threshold,
                log_determinant=float(logdet) if len(matrix) and rank == len(matrix) and sign > 0 else None)


def _feasible_information(record, names, scales, before, after, *, extra_constraints=False):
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
    before_threshold = _summary(before)["rank_threshold"]
    after_threshold = _summary(after)["rank_threshold"]
    projected_before = basis.T @ before @ basis
    projected_after = basis.T @ after @ basis
    return {**result, "before": _summary(projected_before, threshold=before_threshold),
            "after": _summary(projected_after, threshold=after_threshold),
            "increment": (projected_after - projected_before).tolist(),
            "rank_threshold_rule": "Same absolute information threshold as the ambient matrix; tiny projection residuals do not create an identified direction",
            "direction_coordinates": "Columns of basis in delta(parameter)/parameter_scale coordinates"}


def _quantity_variance(matrix, gradient, *, threshold=None):
    """Solve only on an explicitly estimable rowspace, without ridge repair."""
    _, singular, directions = np.linalg.svd(matrix)
    if threshold is None:
        threshold = singular[0] * 1e-7 if len(singular) else 0.0
    active = singular > threshold
    norm = np.linalg.norm(gradient)
    unresolved = np.linalg.norm(directions[~active] @ gradient)
    common = dict(gradient_norm=float(norm), unresolved_component=float(unresolved),
                  rowspace_tolerance=float(norm * 1e-7), information_rank=int(active.sum()))
    if not np.isfinite(norm) or norm == 0:
        return {**common, "status": "unavailable", "variance_proxy": None,
                "reason": "Zero/unresolved first derivative does not establish quantity identification"}
    if unresolved > norm * 1e-7:
        return {**common, "status": "unavailable", "variance_proxy": None,
                "reason": "Quantity gradient has a component outside the information rowspace"}
    variance = float(np.sum((directions[active] @ gradient) ** 2 / singular[active]))
    return {**common, "status": "ok", "variance_proxy": variance,
            "reason": None}


def _quantities(request, record, context, names, scales, before, after, feasible):
    from .question_results import compile_quantity, get_quantity, quantity_function, require_inference_quantity

    result = []
    bounds = free_parameter_bounds(record["equation"], names)
    theta = np.asarray([record["equation"]["parameters"][n]["value"] for n in names])
    for name in request.get("quantity_ids", []):
        selected = get_quantity(context, name)
        definition = compile_quantity(record, context, selected)
        require_inference_quantity(definition)
        function = quantity_function(definition, context)
        gradient = []
        for i, (scale, bound) in enumerate(zip(scales, bounds, strict=True)):
            def at(value, i=i, function=function):
                values = theta.copy()
                values[i] = value
                return function(trial_record(record, names, values))
            gradient.append(_column(at, theta[i], scale, bound) * scale)
        gradient = np.asarray(gradient)
        restricted = {"status": feasible["status"], "reason": feasible["reason"],
                      "scope": "First-order quantity variance proxy on the saved regular coefficient directions; not a CI or a constant-quantity proof"}
        if feasible["status"] == "computed":
            basis = np.asarray(feasible["basis"]).reshape(len(names), feasible["dimension"])
            projected = gradient @ basis
            restricted.update(gradient_scaled=projected.tolist(),
                              before=_quantity_variance(np.asarray(feasible["before"]["matrix"]).reshape(basis.shape[1], basis.shape[1]),
                                                        projected, threshold=feasible["before"]["rank_threshold"]),
                              after=_quantity_variance(np.asarray(feasible["after"]["matrix"]).reshape(basis.shape[1], basis.shape[1]),
                                                       projected, threshold=feasible["after"]["rank_threshold"]))
        result.append(dict(quantity_id=name, definition=definition, value=function(record),
                           unit=definition["unit"], gradient_scaled=gradient.tolist(),
                           before=_quantity_variance(before, gradient), after=_quantity_variance(after, gradient),
                           feasible=restricted,
                           scope="First-order local variance proxy in the ambient coefficient family for the reused definition and unit; not the variance of the native normalization-constrained family. No inference request or confidence is used; not a CI, coverage or precision approval"))
    return result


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
    return dict(result_kind="measurement.design/v1", results=results, outcome="unavailable",
                requests={name: requests[name] for name in selected}, subjects={},
                scope="Finite candidate evaluation only; no observation fabricated, experiment executed, candidate adopted or source fit modified")


def run(context, records, rows, arrays, directory, options):
    result = scheduled_result(context, records, options)
    requests, results = result["requests"], result["results"]
    known, fits = {record["id"]: record for record in records}, {}
    entries = {(row["request_id"], row["point"]["id"], row["id"]): row for row in results}
    directory = Path(directory)
    write_json(directory / "progress.json", result)
    budget = {key: options[key] for key in ("max_evaluations", "max_wall_seconds", "tolerance") if key in options}
    for name, request in requests.items():
        for candidate in request["ids"]:
            if candidate not in fits:
                try:
                    fits[candidate] = solve_eiv(known[candidate], context, arrays, options=budget)
                    if fits[candidate]["response_enforcement"] == "soft":
                        raise ValueError("Measurement NLL criteria do not treat soft penalties as an observation likelihood")
                    if not fits[candidate]["response_feasible"]:
                        raise ValueError("Real Train fit failed the saved response checks")
                except (ValueError, TypeError, np.linalg.LinAlgError) as error:
                    fits[candidate] = str(error)
                if isinstance(fits[candidate], dict):
                    result["subjects"][candidate] = fits[candidate]["prediction_record"]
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
                    base = trial_record(known[candidate], fit["parameter_names"], [fit["equation"]["parameters"][n]["value"] for n in fit["parameter_names"]])
                    prediction = predict_source(base, X, model)[0]
                    entry.update(real_fit=saved_fit(fit), covariance=covariance.tolist(), source_X=X.tolist(), prediction=float(prediction))
                    if request["kind"] == "parameter_information":
                        names = fit["parameter_names"]
                        if not names:
                            raise ValueError("This fixed structure has no independent coefficients for parameter information")
                        scales = np.asarray([abs(fit["equation"]["parameters"][n]["value"]) or 1.0 for n in names])
                        before = _effective_information(base, np.asarray(fit["latent_X"]), model["factors"], model["row_sites"], model, names, scales)
                        prospective = {**model, "measurement_columns": request["protocol"]["columns"],
                                       "measured_inputs": [i for i, c in enumerate(model["columns"]) if c in request["protocol"]["columns"]],
                                       "covariance": np.asarray([covariance]), "centers": X}
                        addition = _effective_information(base, X, np.asarray([factor]), np.asarray([0]), prospective, names, scales)
                        from .estimation import compile_fit_response

                        compiled, enforcement = compile_fit_response(base, context, arrays, model["schema"]["variables"], model["schema"]["target"])
                        restricted = bool(compiled and (compiled.get("target_support") or enforcement == "hard" and compiled["terms"]))
                        for nuisance_model, centers in ((model, np.asarray(fit["latent_X"])), (prospective, X)):
                            nuisance = latent_coordinates(nuisance_model, centers)
                            restricted |= _latent_constraints(nuisance_model, nuisance, nuisance["coordinate_scales"]) is not None
                        feasible = _feasible_information(base, names, scales, before, before + addition, extra_constraints=restricted)
                        entry.update(outcome="ok", parameter_names=names, parameter_scales=scales.tolist(),
                                     before=_summary(before), after=_summary(before + addition), increment=addition.tolist(),
                                     feasible_directions=feasible,
                                     quantities=_quantities(request, base, context, names, scales, before, before + addition, feasible),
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
                                rival_record = trial_record(known[rival], rival_fit["parameter_names"], [rival_fit["equation"]["parameters"][n]["value"] for n in rival_fit["parameter_names"]])
                                augmented = solve_eiv(rival_record, context, arrays, model=rival_fit["model"],
                                                      options={**budget, "initial_latent": rival_fit["latent_sites"]},
                                                      virtual={"X": X, "mean": mean, "factors": [factor],
                                                               "measurement_columns": request["protocol"]["columns"]})
                                change = augmented["objective"] - rival_fit["measurement_nll"]
                                if change < -1e-6:
                                    raise ValueError("Rival refit improved its named real-Train baseline; comparison unavailable")
                                value.update(outcome="ok", minimum_objective_increment=float(change), refit=saved_fit(augmented),
                                             real_train_objective_increment=augmented["measurement_nll"] - rival_fit["measurement_nll"],
                                             virtual_mahalanobis_objective=augmented["virtual"]["mahalanobis_objective"],
                                             equation=augmented["equation"], scope="Real Train NLL deterioration plus virtual-mean Mahalanobis discrepancy after coefficient and all real/virtual latent-site refitting; fixed covariance, no Gaussian normalizers, no power/expected-utility claim")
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
    if data.get("result_kind") != "measurement.design/v1" or not isinstance(reason, str) or not reason.strip():
        raise ValueError("A measurement plan needs a saved measurement result and explicit reason")
    known = {row["measurement_id"] for row in data["results"]}
    if not isinstance(ids, (list, tuple)) or not ids or len(set(ids)) != len(ids) or not set(ids) <= known:
        raise ValueError("Choose explicit unique request_id:point_id measurement IDs")
    selected = [row for row in data["results"] if row["measurement_id"] in ids]
    if any(row["outcome"] != "ok" for row in selected):
        raise ValueError("Selected measurement has unavailable criteria; no plan published")
    directory = Path(run_dir)
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Measurement-plan output must be new/empty")
    directory.mkdir(parents=True, exist_ok=True)
    plan = dict(
        schema_version=2, kind="finite_measurement_plan", analysis_path=str(source.resolve()),
        analysis_sha256=digest(source), study_sha256=data.get("study_sha256"), ids=list(ids), reason=reason,
        selected=deepcopy(selected), request=deepcopy(data["request"]), request_sha256=data["request_sha256"],
        requests=deepcopy(data["requests"]), declarations=deepcopy(job["declarations"]),
        observation_context=deepcopy(data["observation_context"]),
        **{name: data["observation_context"][name] for name in ("data_sha256", "split_sha256", "prepared_sha256")},
        subjects=deepcopy(data["subjects"]), request_subjects=deepcopy(data["request_subjects"]),
        constraint_application=deepcopy(data["constraint_application"]),
        selection_scope="Only selected measurement IDs and their declared model rows form this plan; the complete original request is retained as context, not as additional answered or selected conditions",
        scope="Explicit user choice of saved finite candidate conditions; no experiment, adoption or observations")
    _validate_measurement_plan(plan)
    write_json(directory / "measurement_plan.json", _pack_evaluation(plan, list(plan["request_subjects"].values())))
    write_json(directory / "manifest.json", dict(schema_version=1, kind="finite_measurement_plan",
        files={"measurement_plan.json": digest(directory / "measurement_plan.json")}))
    return directory


def read_measurement_result(path):
    """Read the current self-contained evaluation through its shared data-only boundary."""
    from .equation_evaluation.api import read_evaluation_result

    result = read_evaluation_result(path)
    if result.get("result_kind") != "measurement.design/v1":
        raise ValueError("Unexpected saved evaluation kind")
    return result


def _validate_measurement_result(result):
    """Keep the analysis owner's saved scientific evidence checks."""
    from .execution_views import verify_subject

    if result.get("result_kind") != "measurement.design/v1":
        raise ValueError("Expected a saved finite measurement-candidate result")
    validate_measurement_requests(result["requests"])
    subjects = result.get("subjects")
    if not isinstance(subjects, dict):
        raise ValueError("Measurement readout requires its frozen fitted subjects")
    for record in subjects.values():
        if record.get("kind") != "explicit":
            raise ValueError("Measurement criteria require explicit frozen subjects")
        verify_subject(record)
    for row in result["results"]:
        if row["measurement_id"] != row["request_id"] + ":" + row["point"]["id"]:
            raise ValueError("Measurement row identity differs from its frozen conditions")
        if row["outcome"] == "ok":
            if row["candidate_id"] not in subjects:
                raise ValueError("Measurement row lost its fitted subject")
            validate_saved_fit(subjects[row["candidate_id"]], row["real_fit"])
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
                                                     or rival["minimum_objective_increment"] < -1e-6):
                        raise ValueError("Invalid saved rival objective increment")
                    if rival["outcome"] == "ok":
                        record = subjects[rival["rival"]]
                        names = free_parameter_names(record["equation"])
                        fitted = trial_record(record, names, [rival["equation"]["parameters"][n]["value"] for n in names])
                        if fitted["equation"] != rival["equation"]:
                            raise ValueError("Rival refit changed its frozen equation structure or coefficient meanings")
                        validate_saved_fit(fitted, rival["refit"])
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

    if (result.get("kind") != "finite_measurement_plan" or result.get("schema_version") != 2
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
        if row["real_fit"].get("sample_ids") != result["observation_context"]["available_rows"]["train"]["sample_ids"]:
            raise ValueError("Measurement plan real fit differs from its frozen Train observation context")
    _validate_measurement_result({"result_kind": "measurement.design/v1", "requests": requests,
                                  "subjects": fitted, "results": result["selected"]})
    return result
