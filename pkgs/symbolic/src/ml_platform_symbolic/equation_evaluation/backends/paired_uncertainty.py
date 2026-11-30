"""Paired random-design bootstrap for fixed explicit least-squares structures."""

from pathlib import Path

import numpy as np

from ...coordinates import prediction_schema
from ...data import digest, independent_group_column, read_json, value_digest, write_json
from ...estimation import (
    compile_fit_response, fit_binding, fit_prediction_record, fit_response_on_rows,
    fit_soft_residuals, require_fit_feasible, write_fit,
)
from ...execution_views import bind_view
from ...fitting import affine_combinations, fit_affine_equation, fit_coefficients, fit_constraints
from ...hypotheses import _prediction_evaluation, observed_input_valid
from ...metrics import empirical_endpoints, empirical_tail_ranks
from ...parameters import free_parameter_names, normalization_groups, with_parameters
from ...question_results import (
    coefficient_quantity_equation, compile_quantity, get_quantity, quantity_binding, quantity_correspondence, quantity_function,
    quantity_signature, require_inference_quantity, validate_quantity_correspondence,
)
from ...units import unit_policy
from ..numerical import local_parameter_evidence


KIND = "quantity.difference/v1"
MEANING = ("Ordered left minus right for the same declared quantity. Each random-design replicate refits both "
           "fixed structures on the same complete sampled Train rows. Percentile uncertainty is local to "
           "that fitting procedure and sampling declaration. Independently varying affine coefficient combinations "
           "can support quantities even when their individual factors are undetermined. "
           "No discovery, prediction-coverage or causal guarantee.")


def validate_request(context, records, quantities, options):
    pair = options.get("pair")
    known = {record["id"]: record for record in records}
    if not isinstance(pair, list) or len(pair) != 2 or any(not isinstance(name, str) for name in pair) or pair[0] == pair[1] or not set(pair) <= known.keys():
        raise ValueError("Quantity difference needs an ordered pair of distinct frozen Study IDs")
    if any(known[name]["kind"] != "explicit" for name in pair):
        raise ValueError("Quantity difference refits explicit scalar equations only")
    if not quantities:
        raise ValueError("Quantity difference needs one or more shared quantities")
    for declaration in quantities.values():
        if "definitions" in declaration and set(declaration["definitions"]) != set(pair):
            raise ValueError("Each subject-specific quantity needs a definition for both ordered subjects")
    observations = context.get("observation_model") or {}
    if observations.get("errors") or context.get("parameter_target") == "latent_relation":
        raise ValueError("Paired least squares requires observed-input prediction without a declared measurement-error model")
    unit = options.get("sampling_unit")
    if unit not in {"rows", "groups"} or (unit == "groups") != bool(independent_group_column(context["config"])):
        raise ValueError("Declare independent rows or use the prepared independent groups or sites as the resampling unit")
    assumptions = options.get("assumptions")
    if not isinstance(assumptions, str) or not assumptions.strip():
        raise ValueError("State why the sampled rows or groups represent independent exchangeable units")
    draws, seed, confidence = (options.get(key) for key in ("draws", "seed", "confidence_level"))
    if (type(draws) is not int or draws < 2 or type(seed) is not int or seed < 0
            or type(confidence) not in (int, float) or not np.isfinite(confidence) or not 0 < confidence < 1):
        raise ValueError("Specify positive draw count, nonnegative integer seed and confidence in (0,1)")
    empirical_tail_ranks(draws, confidence)
    budget = options.get("max_evaluations", 1000)
    if type(budget) is not int or budget <= 0:
        raise ValueError("Coefficient fit evaluation budget must be a positive integer")
    for name in pair:
        if normalization_groups(known[name]["equation"], free_only=True):
            raise ValueError("Quantity difference requires regular free fits; coefficient equality constraints are unsupported")
    validate_quantity_correspondence(context, [known[name] for name in pair], quantities)


def _units(observations, options):
    train = observations["available_rows"]["train"]
    labels = (train["groups"] or train["replicate_site"]) if options["sampling_unit"] == "groups" else train["sample_ids"]
    mapping = {}
    for index, label in enumerate(labels):
        mapping.setdefault(label, []).append(index)
    if len(mapping) < 2:
        raise ValueError("Need at least two independent Train sampling units")
    return [{"id": name, "row_indices": indices} for name, indices in mapping.items()]


def _draws(units, options):
    random = np.random.default_rng(options["seed"])
    return [{"index": index, "unit_indices": random.integers(len(units), size=len(units)).tolist(),
             "status": "not_started"} for index in range(options["draws"])]


def scheduled_result(context, options):
    units = _units(context["observation_context"], options)
    return {"result_kind": KIND, "outcome": "unavailable", "results": [], "pair": options["pair"], "units": units,
            "draws": _draws(units, options), "fit_risk": context["config"].get("fit_risk", "rows"),
            "definitions": context["quantities"],
            "scope": MEANING, "assumptions": options["assumptions"]}


def _fit(record, X, y, budget, weights, response, reduction, affine_design, input_admitted):
    schema = prediction_schema(record)
    variables, target = schema["variables"], schema["target"]
    diagnostics = {}
    compiled, enforcement = response
    if reduction is None:
        equation = fit_coefficients(
            record["equation"], X, y, variables, max_nfev=budget, diagnostics=diagnostics, weights=weights,
            constraints=fit_constraints(compiled, enforcement, variables, use_pins=True),
            extra_residuals=fit_soft_residuals(compiled, enforcement, variables),
            data_scale=compiled["data_scale"] if compiled else None,
            fixed_values=compiled.get("pinned_parameters") if compiled else None,
        )
    else:
        equation = fit_affine_equation(record["equation"], reduction, X, y, variables, weights=weights,
                                       design=affine_design, diagnostics=diagnostics)
    require_fit_feasible(equation, variables, compiled, enforcement)
    fitted = bind_view({**record, "equation": equation}, record.get("execution_view"))
    _, input_valid, view_valid, target_valid = _prediction_evaluation(fitted, X, input_admitted=input_admitted)
    if not (input_valid & view_valid & target_valid).all():
        raise ValueError("Fitted equation failed a sampled row's domain or guard")
    names = free_parameter_names(equation, require_origin=True)
    local = None
    if names and reduction is None and not _conditional_fit(compiled, enforcement):
        local = local_parameter_evidence(
            fitted, X, variables, target, data_role="train", input_admitted=input_admitted,
        )
        if (local.get("status") != "computed" or
                any(parameter.get("active_bound") is not None for parameter in local.get("parameters", []))):
            raise ValueError("Sample does not establish a regular local coefficient fit: " +
                             (local.get("reason") or "rank deficient or active coefficient bound"))
    return fitted, diagnostics, local


def _conditional_fit(compiled, enforcement):
    return enforcement in {"hard", "soft"} or bool(compiled and "target_support" in compiled)


def _sampled_response(row, indices):
    response = row["prediction_record"]["origin"]["fit_response"]
    compiled = response["compiled"]
    if "target_support_rows" not in row:
        return compiled, response["enforcement"]
    scope = row["target_support_rows"]
    ids = [scope["observations"][index] for index in indices] + scope["probes"]
    support = compiled["target_support"]
    compiled = {**compiled, "target_support": {**support, "points": [support["points"][i] for i in dict.fromkeys(ids)]}}
    return compiled, response["enforcement"]


def _values(fitted, functions, local):
    values, failures = {}, {}
    for name, (function, reason) in functions.items():
        try:
            if reason:
                raise ValueError(reason)
            if local is not None and not local["full_column_rank"]:
                raise ValueError("Sample does not establish regular coefficient combinations for this quantity")
            values[name] = function(fitted)
        except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as error:
            failures[name] = str(error)
    return values, failures


def _difference(left, right):
    if left is None or right is None:
        return None
    value = left - right
    return value if np.isfinite(value) else None


def _correspondence_failure(name, left, right):
    definitions = [row.get("compiled_quantities", {}).get(name, {}) for row in (left, right)]
    _, reason = quantity_correspondence(*definitions)
    return reason


def _answers(result, options):
    baselines = {row["id"]: row for row in result["results"]}
    left, right = [baselines.get(name, {}) for name in result["pair"]]
    answers = []
    ranks, _ = empirical_tail_ranks(options["draws"], options["confidence_level"])
    for name, definition in result["definitions"].items():
        a, b = [side.get("baseline_quantities", {}).get(name) for side in (left, right)]
        correspondence_failure = _correspondence_failure(name, left, right)
        delta = _difference(a, b) if correspondence_failure is None else None
        values = [d["differences"][name] for d in result["draws"] if name in d.get("differences", {})]
        size = len(values)
        reason = None
        if a is None or b is None:
            reason = "An operand lacks a finite baseline quantity: " + "; ".join(
                side.get("baseline_quantity_failures", {}).get(name) or side.get("reason") or "baseline not completed"
                for side, value in ((left, a), (right, b)) if value is None)
        elif correspondence_failure is not None:
            reason = correspondence_failure
        elif delta is None:
            reason = "Baseline difference is outside float64"
        elif any(side.get("conditional_fit") for side in (left, right)):
            reason = "A constrained or penalized baseline has no verified percentile interval under this resampling method"
        elif size != options["draws"]:
            reason = "A paired quantity is unavailable in one or more scheduled draws"
        answers.append({"quantity_id": name, "unit": definition["unit"], "coordinate_role": "difference",
                        "left": result["pair"][0], "right": result["pair"][1], "left_baseline": a, "right_baseline": b,
                        "left_fit_id": left.get("prediction_record", {}).get("id"),
                        "right_fit_id": right.get("prediction_record", {}).get("id"),
                        "baseline_difference": delta, "confidence_level": options["confidence_level"],
                        "successful_draws": size, "planned_draws": options["draws"],
                        "endpoints": empirical_endpoints(values, ranks) if reason is None else None,
                        "status": "established" if reason is None else "unavailable", "reason": reason})
    return answers


def finish_progress(result, options, *, failure=None):
    for draw in result["draws"]:
        if draw["status"] == "running":
            draw.update(status="interrupted", reason=failure)
    for row in result["results"]:
        if row["outcome"] == "running":
            row.update(outcome="unavailable", reason=failure)
    result["answers"] = _answers(result, options)
    if failure is not None:
        result.update(outcome="failed", reason=failure)
    else:
        result["outcome"] = "ok" if any(row["status"] == "established" for row in result["answers"]) else "unavailable"
    return result


def run(context, records, rows, arrays, directory, options):
    directory = Path(directory)
    result = scheduled_result(context, options)
    progress = directory / "progress.json"
    X, y = arrays["train_X"], arrays["train_y"]
    source, readings = arrays["train_source_X"], arrays["train_input_text"]
    known = {record["id"]: record for record in records}
    budget, functions, starts = options.get("max_evaluations", 1000), {}, {}
    reductions, designs, admissions = {}, {}, {}
    weights = None
    if result["fit_risk"] == "equal_groups":
        weights = np.empty(len(y))
        for unit in result["units"]:
            rows = unit["row_indices"]
            weights[rows] = 1 / len(rows)
    for index, name in enumerate(result["pair"]):
        record = known[name]
        row = {"id": name, "outcome": "running"}
        result["results"].append(row)
        write_json(progress, result)
        try:
            schema = prediction_schema(record)
            probes, enforcement = compile_fit_response(
                record, context, arrays, schema["variables"], schema["target"], support_observations=False,
            )
            response = fit_response_on_rows(probes, X), enforcement
            reduction = affine_combinations(record["equation"], response=response)
            reductions[name] = reduction
            design = None if reduction is None else reduction.design(X, schema["variables"])
            designs[name] = design
            admitted = observed_input_valid(schema, X, source, readings)
            admissions[name] = admitted
            fitted, diagnostics, local = _fit(record, X, y, budget, weights, response, reduction, design, admitted)
            binding = value_digest({"fit_binding": fit_binding(context), "parent": record["subject"],
                                    "pair": result["pair"], "response": response})
            validation = {"status": "verified", "fit_feasible": True, "binding_sha256": binding}
            if reduction is not None:
                validation["representative_factors"] = sorted(reduction.hidden)
            path = write_fit(directory / f"fit_{index}.json", record, context, fitted["equation"], variant="paired_train_fit",
                             response=response,
                             metadata={"method": "least_squares", "fit_risk": result["fit_risk"],
                                       "solver": diagnostics, "inference_validation": validation})
            starts[name] = fit_prediction_record(record, path, artifact_reference=path.name)
            compiled_quantities, failures = {}, {}
            functions[name] = {}
            for quantity_id in result["definitions"]:
                try:
                    definition = compile_quantity(record, context, get_quantity(context, quantity_id, subject_id=name))
                    require_inference_quantity(definition, record["equation"])
                    reason, reference = None, None
                    if reduction is not None and "prediction_at" not in definition["definition"]:
                        quantity = coefficient_quantity_equation(record["equation"], definition)
                        reference = reduction.quantity_reference(quantity)
                        if reference is None:
                            reason = "The quantity and its real-domain conditions are not established in the identified coefficient combinations"
                    compiled_quantities[quantity_id] = definition
                    functions[name][quantity_id] = quantity_function(definition, context, real_reference=reference), reason
                except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as error:
                    failures[quantity_id] = str(error)
            quantities, value_failures = _values(starts[name], functions[name], local)
            row.update(outcome="ok", parent_id=name, prediction_record=starts[name], fit_sha256=digest(path),
                       conditional_fit=_conditional_fit(*response),
                       fit_artifact=path.name, baseline_quantities=quantities, baseline_quantity_failures={**failures, **value_failures},
                       compiled_quantities=compiled_quantities)
            if probes and "target_support" in probes:
                lookup = {tuple(point): i for i, point in enumerate(response[0]["target_support"]["points"])}
                row["target_support_rows"] = {"observations": [lookup[tuple(point)] for point in X],
                                              "probes": [lookup[tuple(point)] for point in probes["target_support"]["points"]]}
        except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as error:
            row.update(outcome="unavailable", reason=str(error))
        write_json(progress, result)
    if len(starts) != 2:
        return finish_progress(result, options)

    left, right = result["results"]
    baselines = {row["id"]: row for row in result["results"]}
    matched = [name for name in result["definitions"] if _correspondence_failure(name, left, right) is None]
    if not matched:
        return finish_progress(result, options)
    for draw in result["draws"]:
        draw.update(status="running", operands={})
        write_json(progress, result)
        indices = [row for index in draw["unit_indices"] for row in result["units"][index]["row_indices"]]
        sampled_X, sampled_y = X[indices], y[indices]
        # Each occurrence gets its own full group mass, even if a group ID
        # appears more than once in the same bootstrap sample.
        sampled_weights = None if weights is None else weights[indices]
        for name in result["pair"]:
            try:
                reduction = reductions[name]
                design = None if reduction is None else tuple(column[indices] for column in designs[name])
                fit, _, local = _fit(starts[name], sampled_X, sampled_y, budget, sampled_weights,
                                     _sampled_response(baselines[name], indices), reduction, design, admissions[name][indices])
                values, failures = _values(fit, functions[name], local)
                if not values and failures and local is not None and not local["full_column_rank"]:
                    raise ValueError(next(iter(failures.values())))
                draw["operands"][name] = {"status": "ok", "quantities": values, "quantity_failures": failures,
                    "coefficients": {key: coefficient["value"] for key, coefficient in fit["equation"]["parameters"].items()}}
                if reduction is not None:
                    draw["operands"][name]["representative_factors"] = sorted(reduction.hidden)
            except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as error:
                draw["operands"][name] = {"status": "unavailable", "reason": str(error)}
        a, b = (draw["operands"][name] for name in result["pair"])
        draw["differences"] = {}
        for name in matched:
            difference = _difference(a.get("quantities", {}).get(name), b.get("quantities", {}).get(name))
            if difference is not None:
                draw["differences"][name] = difference
        draw["status"] = "completed"
        write_json(progress, result)
    return finish_progress(result, options)


def validate_saved(result, job, directory):
    """Verify row-draw correspondence, immutable fits and every saved contrast."""
    options = job["options"]
    if (result.get("result_kind") != KIND or result.get("pair") != options["pair"]
            or result.get("definitions") != job["declarations"]["quantities"]
            or result.get("units") != _units(job["observation_context"], options)
            or result.get("fit_risk") != job["request"]["fit_risk"]):
        raise ValueError("Quantity difference differs from its frozen sampling and question declaration")
    choices = _draws(result["units"], options)
    if len(result["draws"]) != len(choices):
        raise ValueError("Paired bootstrap must retain every scheduled draw")
    ids = [row["id"] for row in result["results"]]
    if ids != options["pair"][:len(ids)]:
        raise ValueError("Paired baseline subjects are missing or unordered")
    baselines = {row["id"]: row for row in result["results"]}
    left, right = [baselines.get(name, {}) for name in options["pair"]]
    for row in result["results"]:
        if row["outcome"] != "ok":
            if not row.get("reason"):
                raise ValueError("Unavailable paired baseline needs its reason")
            continue
        parent_id = row["id"]
        record = result["request_subjects"][parent_id]
        artifact = row["fit_artifact"]
        if not isinstance(artifact, str) or not artifact or Path(artifact).name != artifact:
            raise ValueError("Paired baseline lost its named fit artifact")
        path = Path(directory) / artifact
        expected = fit_prediction_record(record, path, artifact_reference=artifact)
        fit = read_json(path)
        response = fit["fit_response"]
        if (digest(path) != row["fit_sha256"] or expected != row["prediction_record"] or
                row["conditional_fit"] != _conditional_fit(response["compiled"], response["enforcement"]) or
                fit["observation_context"] != job["observation_context"] or fit.get("fit_risk") != result["fit_risk"]):
            raise ValueError("Paired baseline changed its fitted state or real Train observations")
        support = (response["compiled"] or {}).get("target_support")
        scope = row.get("target_support_rows")
        n_train = len(job["observation_context"]["available_rows"]["train"]["sample_ids"])
        if (scope is None) != (support is None) or (scope is not None and (
            set(scope) != {"observations", "probes"} or len(scope["observations"]) != n_train or
            list(dict.fromkeys(scope["observations"] + scope["probes"])) != list(range(len(support["points"])))
        )):
            raise ValueError("Paired target support lost its Train and common probe alignment")
        definitions = row["compiled_quantities"]
        _validate_values(row["baseline_quantities"], row["baseline_quantity_failures"], result["definitions"], definitions)
        with unit_policy(prediction_schema(record)):
            for name, compiled in definitions.items():
                quantity = get_quantity({"quantities": result["definitions"]}, name, subject_id=parent_id)
                binding = quantity_binding(record, job["quantity_context"],
                    {**quantity, **quantity["definition"], "ast": compiled.get("ast")})
                if (compiled.get("definition") != quantity["definition"] or compiled.get("unit") != quantity["unit"]
                        or compiled.get("definition_sha256") != quantity_signature(quantity)
                        or compiled.get("quantity_binding") != binding):
                    raise ValueError("Paired quantity changed its declared definition, units or frozen source subject")
    matched = [name for name in result["definitions"] if _correspondence_failure(name, left, right) is None]
    for draw, planned in zip(result["draws"], choices, strict=True):
        if any(draw.get(key) != planned[key] for key in ("index", "unit_indices")):
            raise ValueError("Saved contrast changed the common random draw")
        if draw.get("status") != "completed":
            if draw.get("status") not in {"not_started", "interrupted"} or draw.get("differences"):
                raise ValueError("Incomplete paired draw cannot claim a difference")
            continue
        operands = draw["operands"]
        if set(operands) != set(options["pair"]):
            raise ValueError("Completed draw requires both declared operands")
        indices = [row for index in draw["unit_indices"] for row in result["units"][index]["row_indices"]]
        for subject_id, operand in operands.items():
            if operand.get("status") == "ok":
                source = result["request_subjects"][subject_id]
                names = free_parameter_names(source["equation"], require_origin=True)
                values = operand["coefficients"]
                equation = with_parameters(source["equation"], names, [values[name] for name in names])
                if values != {name: value["value"] for name, value in equation["parameters"].items()}:
                    raise ValueError("Paired replicate changed a fixed or shared coefficient")
                variables = prediction_schema(source)["variables"]
                compiled, enforcement = _sampled_response(baselines[subject_id], indices)
                require_fit_feasible(equation, variables, compiled, enforcement)
                definitions = baselines[subject_id]["compiled_quantities"]
                _validate_values(operand["quantities"], operand["quantity_failures"], definitions, definitions)
            elif operand.get("status") != "unavailable" or not operand.get("reason"):
                raise ValueError("Paired draw operand lost its failure")
        a, b = [operands[name].get("quantities", {}) for name in options["pair"]]
        expected = {}
        for name in matched:
            difference = _difference(a.get(name), b.get(name))
            if difference is not None:
                expected[name] = difference
        if expected != draw["differences"]:
            raise ValueError("Paired draw difference does not equal its ordered operands")
    if result.get("answers") != _answers(result, options):
        raise ValueError("Saved paired answer does not match its complete draw and baseline evidence")


def _validate_values(values, failures, expected, compiled):
    if (set(values) & set(failures) or (set(values) | set(failures)) != set(expected)
            or not set(values) <= set(compiled) or not set(compiled) <= set(expected)
            or any(type(value) not in (int, float) or not np.isfinite(value) for value in values.values())
            or any(not isinstance(reason, str) or not reason for reason in failures.values())):
        raise ValueError("Paired quantity must retain each finite value or its own reason")
