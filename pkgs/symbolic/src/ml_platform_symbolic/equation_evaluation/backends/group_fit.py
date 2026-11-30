"""One joint Train fit with shared coefficients and known-group coefficients."""

from pathlib import Path

import numpy as np

from ...coordinates import prediction_schema
from ...data import value_digest, write_json
from ...estimation import (
    _fit_condition_metadata, compile_fit_response, fit_observation_use, fit_response_on_rows, fit_soft_residuals,
    require_fit_feasible, response_point_dependencies, validate_fit_observation_use,
)
from ...execution_views import bind_view, execution_group, fitted_record
from ...expressions import evaluate
from ...fitting import affine_combinations, fit_constraints, fit_vector, solve_affine_combinations, verify_affine_replay
from ...hypotheses import _prediction_evaluation, evaluate_observed_prediction, observed_input_valid
from ...metrics import prediction_metrics
from ...parameters import free_parameter_bounds, free_parameter_names, normalization_groups, validate_coefficient_values, with_parameters


KIND = "group.fit/v1"
SCOPE = ("One fixed explicit equation jointly fit on all Train groups. A shared coefficient has one value "
         "across those groups. Each named fitted prediction requires its frozen literal group label. "
         "Independent affine combinations can determine the group predictions while their individual factors "
         "remain representative. Other feasible points with unresolved predictions retain the aligned Train values.")


def validate_request(context, records, options):
    known = {item["id"]: item for item in records}
    identifier = options.get("id")
    if not isinstance(identifier, str) or identifier not in known or known[identifier]["kind"] != "explicit":
        raise ValueError("Group fit requires one explicit frozen Study equation ID")
    record = known[identifier]
    if execution_group(record):
        raise ValueError("Group fit requires a common source equation before any group-specific binding")
    group = context.get("group_column")
    schema = prediction_schema(record)
    from ...coordinates import input_variables

    if group is None or group in {"sample_id", schema["target"]["column"], *(item["column"] for item in input_variables(schema))}:
        raise ValueError("Declare an independent split.group_column distinct from sample ID and measured quantities")
    if ((context.get("observation_model") or {}).get("errors") or context.get("parameter_target") == "latent_relation"):
        raise ValueError("Grouped least squares needs observed inputs without latent measurement errors")
    equation = record["equation"]
    if normalization_groups(equation, free_only=True):
        raise ValueError("Group fit does not support coefficient equality constraints")
    shared, by_group = options.get("shared_parameters"), options.get("group_parameters")
    if any(not isinstance(names, list) or not names or any(not isinstance(name, str) for name in names) for names in (shared, by_group)):
        raise ValueError("Declare nonempty shared_parameters and group_parameters")
    names = shared + by_group
    if len(set(names)) != len(names) or set(names) != set(free_parameter_names(equation, require_origin=True)):
        raise ValueError("Each independent free coefficient must be assigned exactly once")
    budget = options.get("max_evaluations", 1000)
    if type(budget) is not int or budget <= 0:
        raise ValueError("Coefficient fit evaluation budget must be a positive integer")


def scheduled_result(context, options):
    train = context["observation_context"]["available_rows"]["train"]
    groups = {}
    for index, name in enumerate(train["groups"]):
        groups.setdefault(name, []).append(index)
    if len(groups) < 2:
        raise ValueError("Joint group fit requires at least two Train groups")
    declaration = {"id": options["id"], "group_column": context["group_column"],
                   "shared_parameters": options["shared_parameters"], "group_parameters": options["group_parameters"],
                   "fit_risk": context["config"].get("fit_risk", "rows")}
    return {"result_kind": KIND, "outcome": "unavailable", "scope": SCOPE, "declaration": declaration,
            "results": [{"id": options["id"], "group": name, "row_indices": indices,
                         "sample_ids": [train["sample_ids"][i] for i in indices],
                         "outcome": "unavailable", "reason": "Joint fit not started"} for name, indices in groups.items()]}


def finish_progress(result, reason):
    if result["outcome"] != "ok":
        result.pop("fit", None)
        for row in result["results"]:
            for key in ("prediction_record", "observed", "predicted", "metrics"):
                row.pop(key, None)
            row.update(outcome="unavailable", reason=reason)
        result.update(outcome="failed", reason=reason)
    return result


def _groups(record, result, fitted):
    req = result["declaration"]
    names = req["shared_parameters"] + req["group_parameters"]
    for row in result["results"]:
        coefficients = [fitted["shared"][name] for name in req["shared_parameters"]] + [
            fitted["by_group"][row["group"]][name] for name in req["group_parameters"]]
        eq = with_parameters(record["equation"], names, coefficients)
        validate_coefficient_values(eq)
        identifier = record["id"] + "/group/" + value_digest([row["group"], fitted["problem_sha256"], coefficients])[:16]
        group = {"column": req["group_column"], "value": row["group"]}
        parent = {"id": record["id"], "subject": record["subject"]}
        origin = {"kind": "group_fit", "parent": parent, "experiment": group, "problem_sha256": fitted["problem_sha256"],
                  "metadata": fitted["condition_metadata"],
                  "fit_response": {**fitted["fit_response"],
                                   "compiled": _group_response(fitted["fit_response"]["compiled"], row["group"])},
                  "observation_use": fitted["observation_use"]}
        basis = fitted.get("affine_combinations")
        if basis is not None:
            origin["coefficient_identification"] = {
                "representative_factors": basis["representative_factors"],
                "terms": [{"expression": term["expression"], "value": term["groups"][row["group"]]}
                          if "groups" in term else term for term in basis["terms"]],
            }
        yield bind_view(fitted_record(record, id=identifier, variant="joint_group_fit", candidate_id=record["id"],
                                     equation=eq, origin=origin, native_check={"passed": None, "kind": "joint Train fit"}),
                        {"name": "value", "settings": {"group": group}})


def _group_response(compiled, group):
    if compiled is None or "target_support_by_group" not in compiled:
        return compiled
    scoped = {key: value for key, value in compiled.items() if key != "target_support_by_group"}
    return fit_response_on_rows(scoped, compiled["target_support_by_group"][group])


def _shared_equalities(equation, variables, compiled, group_parameters):
    """Retain one solver row for a Float equality independent of group parameters."""
    free, group_parameters = set(free_parameter_names(equation)), set(group_parameters)
    cache, indices = {}, []
    remaining = [term for index, term in enumerate(compiled["terms"]) if index not in compiled.get("pinned_terms", [])]
    for index, term in enumerate(remaining):
        if term["lower"] is None or term["lower"] != term["upper"]:
            continue
        for point in term["indices"]:
            if point not in cache:
                cache[point], _ = response_point_dependencies(equation, variables, compiled["points"][point], free)
        if all(cache[point].isdisjoint(group_parameters) for point in term["indices"]):
            indices.append(index)
    return indices


def _group_affine_fit(reduction, result, X, y, variables, weights, prediction, diagnostics):
    rows = result["results"]
    shared, by_group = (result["declaration"][key] for key in ("shared_parameters", "group_parameters"))
    offset, source_design = reduction.design(X, variables)
    columns, scopes = [], []
    for index, (expression, names) in enumerate(reduction.terms):
        keyed = {}
        if any(name in by_group for name in names):
            for row in rows:
                selected = row["row_indices"]
                values = np.zeros(len(X))
                values[selected] = source_design[selected, index]
                keyed[row["group"]] = len(columns)
                columns.append(values)
        else:
            keyed[None] = len(columns)
            columns.append(source_design[:, index])
        scopes.append((expression, keyed))
    design = np.column_stack(columns)
    state, rank, singular, threshold = solve_affine_combinations(design, y - offset, weights)
    points = [
        reduction.lift([state[keyed[None] if None in keyed else keyed[row["group"]]] for _, keyed in scopes],
                       group_parameters=by_group)
        for row in rows
    ]
    original = np.asarray([points[0][name] for name in shared] + [point[name] for point in points for name in by_group])
    verify_affine_replay(prediction(original), offset, design, state)
    terms = [{"expression": expression,
              **({"value": float(state[keyed[None]])} if None in keyed
                 else {"groups": {group: float(state[index]) for group, index in keyed.items()}})}
             for expression, keyed in scopes]
    diagnostics.update(success=True, termination="weighted affine least squares in coefficient combinations",
                       n_joint_parameters=len(original), joint_feasible_dimension=len(original),
                       joint_jacobian_rank=rank, joint_rank_threshold=threshold,
                       joint_singular_values=singular.tolist(), joint_rank_scope="scaled weighted Train affine combinations")
    return original, {"terms": terms, "representative_factors": sorted(reduction.hidden)}


def run(context, records, rows, arrays, directory, options):
    result = scheduled_result(context, options)
    record = next(item for item in records if item["id"] == options["id"])
    shared, by_group = (options[key] for key in ("shared_parameters", "group_parameters"))
    names = shared + by_group
    equation, X, y = record["equation"], arrays["train_X"], arrays["train_y"]
    source, readings = arrays["train_source_X"], arrays["train_input_text"]
    cells = shared + by_group * len(result["results"])
    n_shared, n_group = len(shared), len(by_group)
    selections = [np.r_[np.arange(n_shared), np.arange(n_shared + i * n_group, n_shared + (i + 1) * n_group)]
                  for i in range(len(result["results"]))]
    subsets = [(row["row_indices"], X[row["row_indices"]]) for row in result["results"]]
    schema = prediction_schema(record)
    variables = schema["variables"]
    initial = [equation["parameters"][name]["value"] for name in cells]
    limits = dict(zip(names, free_parameter_bounds(equation, names), strict=True))
    weights = np.empty(len(y)) if result["declaration"]["fit_risk"] == "equal_groups" else None
    for row in result["results"]:
        if weights is not None:
            weights[row["row_indices"]] = 1 / len(row["row_indices"])
    progress = Path(directory) / "progress.json"
    write_json(progress, result)

    def prediction(values):
        all_values = np.empty(len(y))
        for (selected, inputs), indices in zip(subsets, selections, strict=True):
            candidate = with_parameters(equation, names, values[indices])
            all_values[selected] = evaluate(candidate, inputs, variables)
        return all_values

    diagnostics = {}
    try:
        compiled, enforcement = compile_fit_response(
            record, context, arrays, variables, schema["target"], support_observations=False,
        )
        if compiled and "target_support" in compiled:
            compiled["target_support_by_group"] = {row["group"]: inputs.tolist()
                                                    for row, (_, inputs) in zip(result["results"], subsets, strict=True)}
        scopes = [_group_response(compiled, row["group"]) for row in result["results"]]
        admitted = observed_input_valid(schema, X, source, readings)
        _, input_valid, expression_valid, _ = _prediction_evaluation(record, X, input_admitted=admitted)
        if not (input_valid & expression_valid).all():
            raise ValueError("The original equation does not execute on every Train group row")
        hard = [fit_constraints(scope, enforcement, variables, use_pins=True) for scope in scopes]
        soft = fit_soft_residuals(compiled, enforcement, variables)
        pinned = compiled.get("pinned_parameters", {}) if compiled else {}
        active = [i for i, name in enumerate(cells) if name not in pinned]
        anchor = np.asarray([pinned.get(name, value) for name, value in zip(cells, initial, strict=True)], dtype=float)

        def restore(values):
            full = anchor.copy()
            full[active] = values
            return full

        constraints = None
        if hard[0] is not None:
            shared_equalities = _shared_equalities(equation, variables, compiled, by_group) if enforcement == "hard" else []
            indices = [np.delete(np.arange(len(low)), shared_equalities if i else [])
                       for i, (_, low, _) in enumerate(hard)]

            def vector_response(values):
                full = restore(values)
                return np.concatenate([callback(with_parameters(equation, names, full[select]))[use]
                                       for (callback, _, _), select, use in zip(hard, selections, indices, strict=True)])

            constraints = (vector_response, np.concatenate([item[1][use] for item, use in zip(hard, indices, strict=True)]),
                           np.concatenate([item[2][use] for item, use in zip(hard, indices, strict=True)]))

        def verify(values, stage):
            try:
                full = restore(values)
                for select, scope in zip(selections, scopes, strict=True):
                    require_fit_feasible(with_parameters(equation, names, full[select]), variables, scope, enforcement)
            except ValueError:
                return False
            return True

        def soft_residuals(values):
            full = restore(values)
            return np.concatenate([soft(with_parameters(equation, names, full[select]))
                                   for select in selections]) / np.sqrt(len(selections))

        reduction = affine_combinations(equation, response=(compiled, enforcement))
        affine = None
        if reduction is not None:
            free, affine = _group_affine_fit(reduction, result, X, y, variables, weights, prediction, diagnostics)
        elif active:
            free = fit_vector(lambda state: prediction(restore(state)), y, anchor[active],
                              [limits[cells[index]] for index in active], weights=weights,
                              data_scale=compiled["data_scale"] if compiled else None, constraints=constraints,
                              acceptance=verify, extra_residuals=None if soft is None else soft_residuals,
                              max_nfev=options.get("max_evaluations", 1000), diagnostics=diagnostics)
        else:
            free = []
            diagnostics.update(success=True, termination="all coefficients fixed by response equalities",
                               joint_jacobian_rank=0, joint_singular_values=[], joint_rank_threshold=0.)
        if not verify(free, "final"):
            raise ValueError("Group fit violates an original hard response condition")
        values = restore(free)
        if pinned:
            diagnostics.update(n_joint_parameters=len(cells), response_fixed_parameters=pinned,
                               joint_feasible_dimension=diagnostics.get("joint_feasible_dimension", len(active)))
        predicted = prediction(values)
        if not np.isfinite(predicted).all():
            raise ValueError("Jointly fitted Train predictions are invalid")
        fitted = {"shared": dict(zip(shared, values[:len(shared)].tolist(), strict=True)),
                  "by_group": {row["group"]: dict(zip(by_group, values[indices[len(shared):]].tolist(), strict=True))
                               for row, indices in zip(result["results"], selections, strict=True)},
                  "fit_response": {"compiled": compiled, "enforcement": enforcement},
                  "condition_metadata": _fit_condition_metadata(record, context),
                  "observation_use": fit_observation_use(record, context),
                  "problem_sha256": value_digest({"study_sha256": context["study_sha256"], "subject": record["subject"],
                                                 "declaration": result["declaration"], "response": [compiled, enforcement]}),
                  "solver": diagnostics}
        if affine is not None:
            fitted["affine_combinations"] = affine
        identified = affine is not None or diagnostics["joint_jacobian_rank"] == diagnostics["joint_feasible_dimension"]
        reason = None if identified else "The joint Train design does not establish full local coefficient rank along the hard equality tangent"
        for row, subject in zip(result["results"], _groups(record, result, fitted), strict=True):
            selected = row["row_indices"]
            replay, valid = evaluate_observed_prediction(
                subject, X[selected], source[selected], readings[selected], groups=[row["group"]] * len(selected),
            )
            if not valid.all() or not np.array_equal(replay, predicted[selected]):
                raise ValueError("Frozen group Prediction differs from the jointly fitted Train values")
            summary = prediction_metrics(y[selected], predicted[selected])
            row.update(outcome="ok" if identified else "unavailable", reason=reason, observed=y[selected].tolist(),
                       predicted=predicted[selected].tolist(), metrics=summary)
            if identified:
                row["prediction_record"] = subject
        result.update(outcome="ok" if identified else "unavailable", fit=fitted)
        if reason:
            result["reason"] = reason
    except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as error:
        reason = str(error)
        for row in result["results"]:
            for key in ("prediction_record", "observed", "predicted", "metrics"):
                row.pop(key, None)
            row.update(outcome="unavailable", reason=reason)
        result["reason"] = reason
        result["solver"] = diagnostics
    write_json(progress, result)
    return result


def validate_saved(result, job):
    options = job["options"]
    expected = scheduled_result({"observation_context": job["observation_context"],
                                 "group_column": job["observation_context"]["group_column"],
                                 "config": {"fit_risk": job["request"]["fit_risk"]}}, options)
    if (result.get("result_kind") != KIND or result.get("declaration") != expected["declaration"]
            or len(result["results"]) != len(expected["results"])):
        raise ValueError("Group fit differs from its frozen request and Train grouping")
    for row, plan in zip(result["results"], expected["results"], strict=True):
        if any(row.get(key) != plan[key] for key in ("id", "group", "row_indices", "sample_ids")):
            raise ValueError("Group fit changed the group or its Train rows")
    identified = result["outcome"] == "ok"
    if not identified:
        if any(row.get("outcome") != "unavailable" or not row.get("reason") or "prediction_record" in row for row in result["results"]):
            raise ValueError("Unavailable joint fit cannot expose any group Prediction")
        if "fit" not in result:
            return
    record = result["request_subjects"][options["id"]]
    fit = result["fit"]
    validate_fit_observation_use(fit.get("observation_use"), job["observation_context"],
                                 prediction_schema(record)["target"]["column"])
    solver = fit["solver"]
    response = fit["fit_response"]
    identity = value_digest({"study_sha256": job["study_sha256"], "subject": record["subject"],
                             "declaration": result["declaration"], "response": [response["compiled"], response["enforcement"]]})
    n_parameters = len(options["shared_parameters"]) + len(expected["results"]) * len(options["group_parameters"])
    singular = np.asarray(solver.get("joint_singular_values", []), float)
    rank = solver.get("joint_jacobian_rank")
    dimension = solver.get("joint_feasible_dimension", n_parameters)
    threshold = solver.get("joint_rank_threshold")
    basis_size = dimension
    if "affine_combinations" in fit:
        basis_size = _validate_affine_fit(record, fit, expected["results"], options)
    if (fit.get("problem_sha256") != identity or set(fit["shared"]) != set(options["shared_parameters"])
            or set(fit["by_group"]) != {row["group"] for row in expected["results"]}
            or any(set(parameter) != set(options["group_parameters"]) for parameter in fit["by_group"].values())
            or not solver.get("success") or solver.get("n_joint_parameters") != n_parameters
            or type(dimension) is not int or not 0 <= dimension <= n_parameters
            or singular.shape != (min(len(job["observation_context"]["available_rows"]["train"]["sample_ids"]), basis_size),)
            or not np.isfinite(singular).all() or identified != (rank == basis_size)
            or type(threshold) not in (int, float) or not np.isfinite(threshold) or threshold < 0
            or rank != int(np.sum(singular > threshold))):
        raise ValueError("Group fit lost its converged joint coefficient, observation or solver binding")
    for row, subject in zip(result["results"], _groups(record, result, fit), strict=True):
        variables = prediction_schema(subject)["variables"]
        require_fit_feasible(subject["equation"], variables, _group_response(response["compiled"], row["group"]), response["enforcement"])
        if identified and (row.get("outcome") != "ok" or row.get("prediction_record") != subject):
            raise ValueError("Group fit lost the shared coefficient or frozen group Prediction")
        _validate_train_predictions(row)


def _validate_affine_fit(record, fit, groups, options):
    response = fit["fit_response"]
    reduction = affine_combinations(record["equation"], response=(response["compiled"], response["enforcement"]))
    by_group = options["group_parameters"]
    keys = [row["group"] for row in groups]
    basis = fit["affine_combinations"]
    if reduction is None or basis["representative_factors"] != sorted(reduction.hidden):
        raise ValueError("Group fit lost its proved independent affine family")
    columns = 0
    for (expression, names), term in zip(reduction.terms, basis["terms"], strict=True):
        grouped = any(name in by_group for name in names)
        if term["expression"] != expression or set(term) != {"expression", "groups" if grouped else "value"}:
            raise ValueError("Group fit changed an identified affine quantity or its group scope")
        if grouped and set(term["groups"]) != set(keys):
            raise ValueError("Group fit lost the group membership of an affine quantity")
        columns += len(keys) if grouped else 1
        for group in keys:
            fitted = {**fit["shared"], **fit["by_group"][group]}
            parameters = {name: {**record["equation"]["parameters"][name], "value": fitted[name]} for name in names}
            actual = evaluate({"schema_version": 3, "ast": expression, "parameters": parameters}, np.empty((1, 0)), [])[0]
            saved = term["groups"][group] if grouped else term["value"]
            if actual != saved:
                raise ValueError("Group fit affine value differs from its frozen representative coefficients")
    return columns


def _validate_train_predictions(row):
    observed, predicted = [np.asarray(row[field], dtype=float) for field in ("observed", "predicted")]
    if (observed.shape != (len(row["sample_ids"]),) or predicted.shape != observed.shape
            or not np.isfinite(observed).all() or not np.isfinite(predicted).all()
            or row.get("metrics") != prediction_metrics(observed, predicted)):
        raise ValueError("Group fit lost its aligned Train observations and fitted point predictions")
