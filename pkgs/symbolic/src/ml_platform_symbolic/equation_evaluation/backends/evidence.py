"""Declared likelihoods: official CICO or common constrained coefficient profiles."""

import os
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import chi2

from ...constraints import check_constraints, prediction_constraints
from ...coordinates import authored_response_batches, authored_response_membership, prediction_schema
from ...data import digest, read_json, write_json
from ...data import value_digest as identity
from ...domains import validation_constraints, within_bounds
from ...estimation import _linear_deming, compile_fit_response, fit_binding, fit_prediction_record, fit_soft_response, require_fit_feasible, write_fit
from ...execution_views import bind_view
from ...expression_graph import expanded_equation
from ...expressions import evaluate
from ...hypotheses import evaluate_observed_prediction
from ...metrics import prediction_metrics
from ...numerical_fidelity import compare_predictions, signal_scale
from ...parameters import (
    free_parameter_bounds,
    free_parameter_names,
    normalization_groups,
    validate_coefficient_values,
    with_parameters,
)
from ...question_results import (
    PROFILE_THRESHOLD_BASIS,
    QUESTION_SCHEMA_VERSION,
    coefficient_quantity_equation,
    compile_question,
    conditional_request,
    profile_questions,
    quantity_coordinate_map,
    quantity_function,
    resolve_questions,
)
from ...units import (
    EVIDENCE_COORDINATE_POLICY,
    apply_quantity_map,
    unit_spec,
)
from ..numerical import prerequisite_failure

PROFILE_SCIPY_VERSION = "1.14.1"




def _likelihood(record, context, request):
    """Materialize the fixed Study question; no evaluator-side assumption fallback."""
    target_unit = context["target"].get("unit")
    target = unit_spec(target_unit)
    noise = request["observation_model"]
    if target is None:
        raise ValueError("Known-error likelihood requires the frozen target unit")
    if noise["family"] == "linear_deming_known_sigma":
        if context.get("parameter_target") != "latent_relation":
            raise ValueError("Deming questions require an explicit latent_relation Study target")
        fit = record.get("origin", {}).get("fit", {})
        saved = fit.get("likelihood") or fit.get("observation_model") or {}
        if saved.get("family") == "linear_deming_known_sigma" and saved.get("estimand") == "latent_relation":
            mapping = {key: saved[key] for key in ("feature", "slope", "intercept")}
        elif fit.get("method") == "linear_deming":
            mapping = {key: fit.get("options", {})[key] for key in ("feature", "slope", "intercept")}
        else:
            raise ValueError("Latent intervals require the saved affine measurement-error family and parameter mapping")
        if any(noise.get(key) != value for key, value in mapping.items()):
            raise ValueError("Question mapping must preserve the named Deming fit")
        variable = next(v for v in context["variables"] if v["column"] == mapping["feature"])
        input_unit = unit_spec(variable.get("unit"))
        if input_unit is None:
            raise ValueError("Known-error likelihood requires the frozen input unit")
        resolved = {**mapping, "sigma_x": noise["sigma_x_canonical"] / abs(input_unit.scale),
                    "sigma_x_unit": variable["unit"], "sigma_y": noise["sigma_y_canonical"] / abs(target.scale),
                    "sigma_y_unit": target_unit}
        index, sigma_x = _linear_deming(record["equation"], context["variables"], resolved)
        sigma_y = resolved["sigma_y"]
        if not np.isfinite([sigma_x, sigma_y]).all() or min(sigma_x, sigma_y) <= 0:
            raise ValueError("Latent affine intervals require positive finite known measurement errors")
        if (prediction_schema(record).get("input_geometry") or {}).get("map"):
            raise ValueError("Latent affine intervals do not replace a chart's full measurement error model")
        model = {"family": "linear_deming_known_sigma", **mapping, "feature_index": index,
                "sigma_x": sigma_x, "sigma_y": sigma_y, "unit": target_unit,
                "input_unit": context["variables"][index].get("unit"), "estimand": "latent_relation"}
        if saved.get("family") == model["family"]:
            if conditional_request("saved_relation", confidence_level=.95, observation_model=saved) != conditional_request(
                    "saved_relation", confidence_level=.95, observation_model=model):
                raise ValueError("Saved latent family must preserve the same known measurement errors and mapping")
        elif (saved.get("family") != "linear_deming_known_error_ratio"
              or not np.isclose(saved.get("sigma_x_working", np.nan), sigma_x, rtol=1e-14, atol=0)
              or not np.isclose(saved.get("sigma_y_working", np.nan), sigma_y, rtol=1e-14, atol=0)):
            raise ValueError("Latent questions must preserve the named Deming fit's known measurement errors")
    elif noise["family"] == "iid_gaussian_known_sigma":
        if context.get("parameter_target") == "latent_relation":
            raise ValueError("Fixed-X Gaussian questions do not identify latent-relation coefficients")
        sigma = noise["sigma_canonical"] / abs(target.scale)
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Known Gaussian sigma must be positive and representable")
        model = {"family": "iid_gaussian_known_sigma", "sigma": sigma, "unit": target_unit,
                 "estimand": "conditional_model"}
    else:
        raise ValueError("Unsupported frozen observation likelihood")
    actual = conditional_request(request["quantity"], confidence_level=request["confidence_level"],
        observation_model={k: v for k, v in model.items() if k not in {"estimand", "feature_index"}}, scope=request["scope"])
    actual["definition"] = request["definition"]
    if actual != request:
        raise ValueError("Question observation coordinates conflict with the frozen Study schema")
    return model


def _nll(equation, context, arrays, likelihood):
    """Independent Python likelihood check in the saved coordinates, without fitting."""
    y = arrays["train_y"]
    if likelihood["family"] == "linear_deming_known_sigma":
        values = equation["parameters"]
        slope, intercept = (values[likelihood[name]]["value"] for name in ("slope", "intercept"))
        error = y - intercept - slope * arrays["train_X"][:, likelihood["feature_index"]]
        width = np.hypot(likelihood["sigma_y"], slope * likelihood["sigma_x"])
        constant = np.log(likelihood["sigma_x"]) + np.log(likelihood["sigma_y"]) + np.log(2 * np.pi)
    else:
        error = y - evaluate(equation, arrays["train_X"], context["variables"])
        width = likelihood["sigma"]
        constant = np.log(width) + np.log(2 * np.pi) / 2
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        value = float(np.sum((error / width) ** 2 / 2 + constant))
    if not np.isfinite(value):
        raise ValueError("Likelihood is not finite; no observations removed")
    return value


def _verify_fit(record, names, values, context, arrays, likelihood, response):
    equation = with_parameters(record["equation"], names, values)
    require_fit_feasible(equation, prediction_schema(record)["variables"], *response)
    verify_fit_conditions(record, equation, context, arrays["train_X"])
    return equation, _nll(equation, context, arrays, likelihood)


def verify_fit_conditions(record, equation, context, fit_X):
    """Recheck inherited and Study acceptance conditions on the fitted Equation."""
    from ...problem import working_limits

    validate_coefficient_values(equation)
    schema = prediction_schema(record)
    variables, target = schema["variables"], schema["target"]
    requirements = context["requirements"]
    limits = working_limits(requirements, schema)
    limits = validation_constraints(
        {**context["config"], "constraints": limits}, variables, target, fit_X,
        domain=schema["execution_domain"], observed_train=True,
    )
    checks = check_constraints(equation, variables, target, requirements["allowed_operators"], limits, context=context,
                               response_mode=requirements["required_responses"]["mode"])
    application = context["constraint_application"]
    additional = application["additional_response_constraints"]
    if additional:
        batches, supplied = authored_response_batches(application["additional"], context)

        def predict_authored(points, readings):
            admitted = authored_response_membership(readings, points, context, schema, supplied)
            return np.where(admitted, evaluate(equation, points, variables), np.nan)

        checks.extend(prediction_constraints(lambda X: evaluate(equation, X, variables), variables, target, additional,
                                             response_mode="filter", predict_authored=predict_authored, authored_batches=batches,
                                             equations=[equation]))
    if record.get("source_constraints"):
        checks.extend(check_constraints(
            equation, record["variables"], record["target"], record["source_operators"],
            record["source_constraints"], context=record["source_schema"],
            response_mode=record["origin"].get("search_response_mode", "search"),
        ))
    prediction = evaluate(equation, fit_X, variables)
    if not np.isfinite(prediction).all() or not within_bounds(prediction, target.get("domain")).all():
        raise ValueError("Derived likelihood fit is invalid on Train or outside the declared target domain")
    failed = [c["name"] for c in checks if c["required"] and c["status"] != "pass"]
    if failed:
        raise ValueError("Derived likelihood fit violates required conditions: " + ", ".join(failed))


def _verify_endpoints(profile, record, names, context, arrays, likelihood, baseline, increment, *, quantity=None, optimum=None,
                      response=(None, "none"), enclosure=False):
    """Validate saved endpoint parameters and feasibility; never optimize during adoption."""
    annotate_crossings(profile, baseline, increment)
    source = profile["affine_interval"] if enclosure else profile.get("endpoint_refinement", profile)
    kinds = source.setdefault("endpoint_kinds", {})
    enclosed = source.get("rounding_enclosure", {}).get("status") == "bounded_original_float"
    accepted, reasons = {}, {}

    def quantity_value(equation):
        if quantity is None:
            return equation["parameters"][profile["name"]]["value"]
        trial = bind_view({**record, "equation": equation}, record.get("execution_view"))
        return quantity_function(quantity, context)(trial)

    center = quantity_value(with_parameters(record["equation"], names, optimum)) if optimum is not None else None
    profile["optimum_value"] = center
    parameter = quantity.get("parameter_name") if quantity is not None else profile["name"] if profile["name"] in names else None
    parameter_bounds = dict(zip(names, free_parameter_bounds(record["equation"], names), strict=True))
    for side in ("left", "right"):
        endpoint = source.get("native_endpoints", {}).get(side)
        indices = [i for i, x in enumerate(source.get("x", [])) if endpoint is not None and x == endpoint]
        reason = "Endpoint parameters or successful solve unavailable"
        for index in indices:
            try:
                if source.get("retcodes", {}).get(side) != "Identifiable":
                    break
                equation, objective = _verify_fit(record, names, source["parameters"][index], context, arrays, likelihood, response)
                actual = quantity_value(equation)
                if not np.isfinite(actual) or not np.isclose(actual, endpoint, rtol=1e-9, atol=0):
                    raise ValueError("Endpoint quantity disagrees with its saved coefficients and frozen conversion")
                delta = objective - baseline
                kind = kinds.get(side, "likelihood_threshold")
                tolerance = profile["endpoint_validation"]["objective_tolerance"]
                if enclosed:
                    gap = source.get("certificates", {}).get(side, {}).get("gap_upper_bound", np.inf)
                    if kind != "enclosure_witness" or not np.isfinite(gap) or not 0 <= gap <= 1e-6:
                        raise ValueError("Original-feasible witness lacks its separate certified outer bound")
                    if delta > increment + tolerance:
                        raise ValueError("Witness is outside the original named likelihood set")
                else:
                    if delta < -tolerance:
                        raise ValueError("Endpoint improves the named optimum; likelihood baseline is not established")
                    bound = None
                    if parameter is not None:
                        scale = quantity_coordinate_map(quantity)[0] if quantity is not None else 1
                        direction = (side == "right") == (scale > 0)
                        bound = parameter_bounds[parameter][int(direction)]
                        if bound is not None and equation["parameters"][parameter]["value"] == bound:
                            kind = "parameter_bound"
                    if kind == "parameter_bound" and (bound is None or equation["parameters"][parameter]["value"] != bound):
                        raise ValueError("Parameter endpoint does not attain its declared directional bound")
                    threshold = abs(delta - increment) <= tolerance
                    physical = kind in {"parameter_bound", "feasible_boundary"} and delta <= increment + tolerance
                    if (kind == "feasible_boundary" and physical and quantity is not None and center is not None
                            and abs(actual - center) <= max(abs(actual), abs(center), 1e-300) * 1e-9 + source.get("endpoint_scan_tolerance", 0)):
                        raise ValueError("Functional endpoint remains at the optimum below threshold; directional extent is not established")
                    if kind == "scan_limit" or not (threshold or physical):
                        raise ValueError("Endpoint is a scan limit or does not establish a feasible likelihood boundary")
                    kinds[side] = kind
                accepted[side], reason = endpoint, None
                break
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                reason = str(exc)
        accepted.setdefault(side, None)
        reasons[side] = reason
    profile["accepted_endpoints"] = accepted
    profile["endpoint_validation"].update(
        all_verified=all(v is not None for v in accepted.values()), independent_feasibility=True,
        reasons=reasons, endpoint_kinds=kinds,
        scope=profile.get("numerical_scope", {"extent": "local_numerical"}),
    )
    profile["crossing_status"] = (
        "verified original-feasible witnesses; separate certified outer bounds"
        if profile["endpoint_validation"]["all_verified"] and enclosed
        else
        "verified feasible endpoints; declared bounds or conditions may truncate the numerical range"
        if profile["endpoint_validation"]["all_verified"] and any(
            kind in {"parameter_bound", "feasible_boundary"} for kind in kinds.values()
        )
        else "verified threshold crossings; conditional interval"
        if profile["endpoint_validation"]["all_verified"]
        else "feasible likelihood endpoints not verified in all directions; interval unavailable, native coordinates retained"
    )


def _parameter_scale(value, bounds):
    if all(v is not None for v in bounds):
        span = bounds[1] - bounds[0]
        if np.isfinite(span) and span > 0:
            return span
        span = max(abs(v) for v in bounds)  # Overflow-safe coordinate for extreme finite bounds.
        if np.isfinite(span) and span > 0:
            return span
    if np.isfinite(value) and value != 0:
        return abs(value)
    return 1.0  # A numerical coordinate is not a new physical coefficient bound.


def _parameter_scales(equation, names, bounds, X, variables, likelihood):
    """Condition zero, unbounded coordinates from Train only, keeping their declared state."""
    from fractions import Fraction

    scales = [_parameter_scale(equation["parameters"][name]["value"], bounds[name]) for name in names]
    missing = [i for i, name in enumerate(names) if equation["parameters"][name]["value"] == 0
               and any(value is None for value in bounds[name])]
    if not missing:
        return scales
    baseline = evaluate(equation, X, variables)
    if not np.isfinite(baseline).all():
        raise ValueError("Likelihood initial prediction is invalid; no observations removed")
    width = likelihood.get("sigma")
    if width is None:
        width = float(np.hypot(likelihood["sigma_y"], equation["parameters"][likelihood["slope"]]["value"]*likelihood["sigma_x"]))
    for index in missing:
        name, changes = names[index], []
        for sign in (1., -1.):
            delta = sign*float(np.sqrt(np.finfo(float).eps))
            low, high = bounds[name]
            delta = max(delta, low) if low is not None else delta
            delta = min(delta, high) if high is not None else delta
            if not delta:
                continue
            try:
                probe = evaluate(with_parameters(equation, [name], [delta]), X, variables)
                with np.errstate(over="ignore", invalid="ignore"):
                    difference = probe-baseline
                if not np.isfinite(difference).all():
                    continue  # An invalid probe supplies no scale; no observation is removed.
                change = float(np.max(abs(difference), initial=0.))
                if change:
                    candidate = float(Fraction(float(width))*abs(Fraction(delta))/Fraction(change))
                    if np.isfinite(candidate) and candidate > 0:
                        changes.append(candidate)
            except (ValueError, OverflowError):
                continue
        if changes:
            scales[index] = min(changes)
    return scales


def annotate_crossings(profile, baseline, increment):
    """Native Identifiable can stop at a coarse scan tolerance, short of the NLL level."""
    endpoint_source = profile.get("affine_interval", profile.get("endpoint_refinement", profile))
    tolerance = max(1e-4, increment * 1e-3)
    accepted, deltas = {}, {}
    for side in ("left", "right"):
        value = endpoint_source.get("native_endpoints", {}).get(side)
        candidates = [i for i, x in enumerate(endpoint_source.get("x", [])) if value is not None and x == value]
        objective = endpoint_source.get("objective", [])
        delta = next(
            (objective[i] - baseline for i in candidates if i < len(objective) and objective[i] is not None), None
        )
        verified = (
            endpoint_source.get("retcodes", {}).get(side) == "Identifiable"
            and delta is not None
            and np.isfinite(delta)
            and abs(delta - increment) <= tolerance
        )
        accepted[side] = value if verified else None
        deltas[side] = delta
    profile["accepted_endpoints"] = accepted
    profile["endpoint_validation"] = {
        "all_verified": all(value is not None for value in accepted.values()),
        "delta_nll": deltas,
        "threshold_increment": increment,
        "objective_tolerance": tolerance,
    }
    profile["crossing_status"] = (
        "verified threshold crossings; numerical likelihood difference"
        if profile["endpoint_validation"]["all_verified"]
        else "threshold crossing not verified in all directions; interval unavailable, native coordinates retained"
    )


def _require_scipy():
    if scipy.__version__ != PROFILE_SCIPY_VERSION:
        raise ImportError(f"likelihood_profiler requires SciPy {PROFILE_SCIPY_VERSION}; found {scipy.__version__}. No profile calculation started")
    return scipy.__version__




def _native_quantity_scan(definition, equation):
    """Resolve the CICO quantity and range in its executable source coordinates."""
    scale, offset = quantity_coordinate_map(definition)
    limits = sorted(apply_quantity_map(definition["range"], 1 / scale, -offset / scale).tolist())
    if limits[0] >= limits[1]:
        raise ValueError("CICO functional scan range collapses in its source quantity coordinates")
    return {"id": definition["id"], "X": definition["X"], "range": limits,
            "ast": coefficient_quantity_equation(equation, definition)["ast"],
            "scan_tolerance": apply_quantity_map(definition["scan_tolerance"], 1 / abs(scale), 0)}


def _profile_job(context, record, arrays, options, unavailable):
    """Compile usable questions into one native likelihood job and retain individual refusals."""
    if set(options) - {"ids", "questions", "maxiters", "max_wall_seconds"}:
        raise ValueError("Likelihood options select Study question IDs and numerical budgets only")
    source_record = record
    record = bind_view({**record, "equation": expanded_equation(record["equation"])}, record.get("execution_view"))
    resolved_quantities = resolve_questions(context, options, parameters=record["equation"]["parameters"], record=record)
    parameter_requests = {q["_parameter_profile"]: q for q in resolved_quantities if q.get("_parameter_profile")}
    if len(parameter_requests) != sum("_parameter_profile" in q for q in resolved_quantities):
        raise ValueError("One native job cannot repeat a parameter profile; dispatch each fixed question separately")
    required_requests = [q["_required_request"] for q in resolved_quantities]
    first = required_requests[0]
    if any((q["confidence_level"], q["observation_model"]) != (first["confidence_level"], first["observation_model"])
           for q in required_requests):
        raise ValueError("One native job uses the same fixed confidence and observation model")
    confidence = first["confidence_level"]
    likelihood = _likelihood(record, context, first)
    increment = float(chi2.ppf(confidence, 1) / 2)  # NLL, not -2logL.
    sigma = likelihood.get("sigma", likelihood.get("sigma_y"))
    schema = prediction_schema(record)
    variables, target_definition = schema["variables"], schema["target"]
    compiled, enforcement = compile_fit_response(record, context, arrays, variables, target_definition)
    if fit_soft_response(compiled, enforcement) is not None:
        raise ValueError("Soft response penalties are not a declared observation likelihood; coefficient intervals require an explicit statistical model")
    names = free_parameter_names(record["equation"], require_origin=True)
    if not names:
        raise ValueError("Profiles require audited free parameters")
    bounds = dict(zip(names, free_parameter_bounds(record["equation"], names), strict=True))
    hard_constraints = compiled if enforcement == "hard" and compiled and compiled["terms"] else None
    target_support = compiled.get("target_support") if compiled else None
    normalized = normalization_groups(record["equation"], free_only=True)
    constrained = (hard_constraints is not None or target_support is not None
                   or likelihood["estimand"] == "latent_relation" or bool(normalized))
    ranges, steps, parameter_definitions, quantities = {}, {}, {}, []
    native_quantities = None if constrained else []
    for question in resolved_quantities:
        try:
            definition = compile_question(record, context, question)
            name = question.get("_parameter_profile")
            if name is None:
                definition["curve_sampling"] = {"kind": "endpoints", "range": list(definition["range"]), "step": None}
                if native_quantities is not None:
                    native_quantities.append(_native_quantity_scan(definition, record["equation"]))
                quantities.append(definition)
                continue
            if name not in bounds:
                raise ValueError("Profile scan needs an audited independent free coefficient")
            scale, offset = quantity_coordinate_map(definition)
            left, right = apply_quantity_map(question["range"], 1 / scale, -offset / scale).tolist()
            low, high = bounds[name]
            if (not np.isfinite([left, right]).all() or left >= right
                    or (low is not None and left < low) or (high is not None and right > high)):
                raise ValueError("Profile scan must be finite, ordered and within physical parameter bounds")
            step = apply_quantity_map(question["step"], 1 / abs(scale), 0)
            definition["curve_sampling"] = {"kind": "scan", "range": list(question["range"]), "step": question["step"]}
            ranges[name] = [left, right]
            steps[name] = step
            parameter_definitions[name] = definition
        except ValueError as exc:
            unavailable.append({"id": record["id"], "outcome": "unavailable", "reason": str(exc),
                                "question_ids": [question["question_id"]]})
    if not ranges and not quantities:
        return None
    job = {
        "equation": record["equation"],
        "prediction": record,
        "free_names": names,
        "variable_ids": [v["id"] for v in context["variables"]],
        "X": arrays["train_X"].tolist(),
        "y": arrays["train_y"].tolist(),
        "sigma": sigma,
        "target_domain": target_definition.get("domain"),
        "target_support": target_support,
        "lower": [bounds[name][0] for name in names],
        "upper": [bounds[name][1] for name in names],
        "parameter_scales": _parameter_scales(record["equation"], names, bounds, arrays["train_X"], variables, likelihood),
        "parameter_ranges": ranges,
        "parameter_steps": steps,
        "quantities": quantities,
        "native_quantities": native_quantities,
        "threshold_increment": increment,
        "maxiters": options.get("maxiters", 500),
        "data_scale": float(compiled["data_scale"]) if compiled else float(signal_scale(arrays["train_y"])) or 1.0,
        "likelihood": likelihood,
        "compatibility_level": (context.get("coefficient_inference") or {}).get("compatibility_level", .95),
        "compiled_constraints": hard_constraints,
        "fit_response": [compiled, enforcement],
        "normalization_groups": normalized,
    }
    binding = identity({"fit_binding": fit_binding(context), "equation": source_record["equation"],
                        "likelihood": likelihood, "constraints": compiled, "enforcement": enforcement})
    job["inference_binding"] = binding
    job["confidence_level"] = confidence
    job["parameter_profiles"] = parameter_definitions
    return job


def _execute_profile(job, directory, index):
    """Run the selected native route and retain its raw output before enrichment."""
    executable = shutil.which("julia") or os.getenv("PYTHON_JULIAPKG_EXE")
    project = os.getenv("SYMBOLIC_LIKELIHOOD_PROJECT")
    raw_path = directory / f"native_{index}.json"
    payload = dict(job)
    native_quantities = payload.pop("native_quantities")
    constrained = native_quantities is None
    if constrained:
        from .likelihood import profile_likelihood

        write_json(directory / f"job_{index}.json", payload)
        native = profile_likelihood(job)
        write_json(raw_path, native)
    else:
        if not executable or not project:
            raise ValueError("Official unconstrained CICO requires the equation-evidence Julia profile")
        job_path = write_json(directory / f"job_{index}.json", {**payload, "quantities": native_quantities})
        subprocess.run(
            [executable, "--startup-file=no", f"--project={project}",
             str(Path(__file__).with_name("likelihood_worker.jl")), str(job_path), str(raw_path)],
            check=True,
        )
        native = read_json(raw_path)
    verified_version = (
        native.get("version") == "foundation-profile/v1" and native.get("solver_version") == PROFILE_SCIPY_VERSION
        and native.get("solver") == "scipy/SLSQP"
        if constrained else native.get("version") == "1.6.1"
    )
    if not verified_version:
        raise ValueError("Unverified coefficient profile solver version")
    return native, raw_path


def _fit_diagnostics(record, context, arrays, likelihood, nll, binding):
    """Save observations of the same frozen fit, without refitting or dropping rows."""
    schema = prediction_schema(record) if record is not None else context
    target = schema["target"]
    X, y = np.asarray(arrays["train_X"], dtype=float), np.asarray(arrays["train_y"], dtype=float)
    available = context["observation_context"]["available_rows"]["train"]
    sample_ids = arrays["train_ids"].tolist() if "train_ids" in arrays else deepcopy(available["sample_ids"])
    groups = arrays["train_groups"].tolist() if "train_groups" in arrays else deepcopy(available["groups"])
    result = {
        "status": "unavailable", "reason": None, "fit_subject_id": record["id"] if record is not None else None,
        "fit_subject": deepcopy(record["subject"]) if record is not None else None,
        "data_role": "train", "fit_role": "train", "n_rows": len(y), "sample_ids": sample_ids, "groups": groups,
        "X": [[float(value) if np.isfinite(value) else None for value in row] for row in X],
        "input_columns": [variable["column"] for variable in schema["variables"]],
        "input_units": {variable["column"]: variable.get("unit") for variable in schema["variables"]},
        "observed_y": [float(value) if np.isfinite(value) else None for value in y],
        "prediction": [None] * len(y), "residual": [None] * len(y), "valid": [False] * len(y),
        "invalid_reason": ["fit_execution_unavailable"] * len(y),
        "observed_prediction_metrics": None,
        "target_unit": target.get("unit"), "target_coordinate_role": target.get("coordinate_role"),
        "residual_coordinate_role": "difference", "observation_model": deepcopy(likelihood), "nll": float(nll),
        "nll_meaning": "Same-fit observation NLL including the declared model's normalizing terms; do not interpret it as half chi-square, an automatic goodness-of-fit test or a cross-unit/cross-model score",
        "inference_binding_sha256": binding, "data_sha256": context["data_sha256"], "split_sha256": context["split_sha256"],
        "coordinates": "Frozen working inputs and target; residual is observed_y minus fitted prediction, without an output-origin offset",
        "scope": ("Observed-X descriptive discrepancy for the same Train Deming fit; not a latent measurement residual or a whitened EIV diagnostic"
                  if likelihood["family"] == "linear_deming_known_sigma" else
                  "Same Train fit conditional on fixed observed X and declared noise; descriptive fit evidence, not support for the model/noise law, independence or future accuracy"),
    }
    if record is None:
        result["reason"] = "The baseline fit lacks a verified frozen subject binding"
        return result
    if len(sample_ids) != len(y) or (groups is not None and len(groups) != len(y)):
        result["reason"] = "Train row identities do not align with the fitted observations"
        return result
    try:
        values, mask = evaluate_observed_prediction(
            record, X, arrays["train_source_X"], arrays["train_input_text"],
        )
        with np.errstate(over="ignore", invalid="ignore"):
            residual = y - values
        valid = np.asarray(mask, dtype=bool) & np.isfinite(y) & np.isfinite(residual)
    except (ValueError, FloatingPointError, OverflowError) as error:
        result["reason"] = "Frozen baseline fit observation execution unavailable: " + str(error)
        return result
    result.update(
        status="computed" if valid.all() else "unavailable",
        reason=None if valid.all() else "Invalid same-fit Train rows retained; none removed",
        prediction=[float(value) if keep and np.isfinite(value) else None for value, keep in zip(values, mask, strict=True)],
        residual=[float(value) if keep else None for value, keep in zip(residual, valid, strict=True)],
        valid=valid.tolist(),
        invalid_reason=[None if keep else "frozen_fit_invalid_or_residual_unrepresentable" for keep in valid],
        observed_prediction_metrics=prediction_metrics(y, values, valid=valid),
    )
    return result


def _convert_native_profile(profile, definition):
    scale, offset = quantity_coordinate_map(definition)
    for part in (profile, profile.get("endpoint_refinement", {})):
        if "x" in part:
            part["x"] = [None if v is None else apply_quantity_map(v, scale, offset) for v in part["x"]]
        if "native_endpoints" in part:
            part["native_endpoints"] = {side: None if v is None else apply_quantity_map(v, scale, offset)
                                         for side, v in part["native_endpoints"].items()}
        if "endpoint_scan_tolerance" in part:
            part["endpoint_scan_tolerance"] = apply_quantity_map(part["endpoint_scan_tolerance"], abs(scale), 0)
        if scale < 0:
            opposite = {"left": "right", "right": "left"}
            for key in ("native_endpoints", "retcodes"):
                if key in part:
                    part[key] = {opposite[side]: value for side, value in part[key].items()}


def _save_evidence(context, source_record, arrays, job, native, raw_path, directory, index, *, source_index=None):
    """Verify original values and conditions, then save the fit and question evidence."""
    from .interpretation import fit_requirement_evidence

    record = {**source_record, "equation": job["equation"]}
    names, likelihood = job["free_names"], job["likelihood"]
    quantities, binding = job["quantities"], job["inference_binding"]
    confidence, increment = job["confidence_level"], job["threshold_increment"]
    source_prediction = np.asarray(native["source_predictions"], dtype=float)
    fidelity = compare_predictions(
        source_prediction,
        arrays[f"c{index if source_index is None else source_index}_train_prediction"],
        scale=signal_scale(arrays["train_y"]),
        relative_tolerance=1e-9,
    )
    if not fidelity["passed"]:
        raise ValueError("Profile/source signal-scaled numerical fidelity failed")
    native["source_fidelity"] = fidelity
    if native["outcome"] != "ok":
        return {"id": record["id"], "outcome": "failed", "native": native}
    response = job["fit_response"]
    derived, verified_nll = _verify_fit(record, names, native["optimum"], context, arrays, likelihood, response)
    verified = native.get("inference_binding") == binding
    if verified and not np.isclose(verified_nll, native["objective_min"], rtol=1e-9, atol=1e-7):
        raise ValueError("Independent observation likelihood mismatch")
    for profile in native["profiles"]:
        name = profile["name"]
        definition = job["parameter_profiles"][name]
        profile["source_unit"] = record["equation"]["parameters"][name].get("unit")
        profile["quantity_id"] = definition["id"]
        _convert_native_profile(profile, definition)
    if native["version"] == "1.6.1":
        # The Julia artifact stays in source quantity coordinates. Endpoint
        # verification and publication consume the requested physical units.
        for profile, definition in zip(native["quantities"], quantities, strict=True):
            _convert_native_profile(profile, definition)
    profiles = ([(p, job["parameter_profiles"][p["name"]]) for p in native["profiles"]]
                + list(zip(native["quantities"], quantities, strict=True)))
    for profile, definition in profiles:
        profile.update(parameter_names=names, confidence_level=confidence, threshold_increment=increment,
                       fit_parameters=dict(zip(names, native["optimum"], strict=True)))
        profile["compiled_definition"] = deepcopy(definition)
        profile["curve_sampling"] = deepcopy(definition["curve_sampling"])
        for key in ("unit_status", "coordinate_role", "unit", "definition", "label", "quantity_binding",
                    "request", "coordinate_conversion", "unit_inference", "question_id", "quantity_id", "definition_sha256"):
            profile[key] = definition[key]
        for key in ("response_quantity", "coefficient_family"):
            if key in definition:
                profile[key] = deepcopy(definition[key])
        profile["numerical_scope"] = {"extent": "local_numerical",
            "parameter_domain": list(zip(names, job["lower"], job["upper"], strict=True)),
            "meaning": "Local numerical solves; scan bounds and initial state do not prove all components or extrema"}
    if verified and not job["normalization_groups"]:
        from .likelihood import affine_intervals

        named_fit = (list(native["optimum"]), native["objective_min"])
        affine_intervals(job, native)
        if (native["optimum"], native["objective_min"]) != named_fit:
            raise ValueError("Affine enclosure must preserve the named native likelihood fit")
    for profile, definition in profiles:
        if "objective" in profile or "affine_interval" in profile:
            profile["delta_nll"] = [
                None if v is None else float(v - native["objective_min"]) for v in profile.get("objective", [])
            ]
            if verified:
                if "affine_interval" in profile:
                    _verify_endpoints(profile, record, names, context, arrays, likelihood,
                                      native["objective_min"], increment, quantity=definition, optimum=native["optimum"],
                                      response=response, enclosure=True)
                    profile["affine_interval"]["endpoint_validation"] = deepcopy(profile["endpoint_validation"])
                _verify_endpoints(profile, record, names, context, arrays, likelihood,
                                  native["objective_min"], increment, quantity=definition, optimum=native["optimum"], response=response)
            else:
                annotate_crossings(profile, native["objective_min"], increment)
    validation = {"status": "verified" if verified else "unverified",
                  "binding_sha256": binding, "fit_feasible": True,
                  "scope": "Independent Train NLL, required conditions, and saved endpoint parameter checks"}
    level = job.get("compatibility_level", .95)
    compatibility = native.get("observational_compatibility", {"status": "unavailable", "level": level,
        "reason": "No supported absolute observation-model check for this verified fixed-design profile"})
    if verified and likelihood["family"] == "linear_deming_known_sigma":
        from .eiv_profiles import deming_observation_compatibility

        compatibility = deming_observation_compatibility(derived, arrays, likelihood, level)
    fit_path = write_fit(directory / f"fit_{index}.json", source_record, context, derived,
                        variant="likelihood_fit", response=response, metadata={
        "native_artifact": raw_path.name,
        "native_sha256": digest(raw_path),
        "likelihood": likelihood, "observation_model": likelihood,
        "observational_compatibility": compatibility,
        "inference_validation": validation,
    })
    fit_record = (fit_prediction_record(source_record, fit_path, artifact_reference=fit_path.name)
                  if validation["status"] == "verified" and validation.get("fit_feasible") is True else None)
    diagnostics = _fit_diagnostics(fit_record, context, arrays, likelihood, native["objective_min"], binding)
    for profile, _ in profiles:
        profile["threshold_basis"] = PROFILE_THRESHOLD_BASIS
    if likelihood["family"] == "linear_deming_known_sigma":
        from .eiv_profiles import deming_slope_support

        for profile, definition in profiles:
            profile["statistical_support"] = deming_slope_support(fit_record, diagnostics, definition)
    return (
        {
            "id": record["id"],
            "outcome": "ok"
            if any("objective" in p or "affine_interval" in p for p in native["profiles"] + native["quantities"])
            else "unavailable",
            "reason": None
            if any("objective" in p or "affine_interval" in p for p in native["profiles"] + native["quantities"])
            else "Native fit completed, but requested profiles/endpoints are unavailable",
            "native": native,
            **({"prediction_record": fit_record, "parent_id": source_record["id"]} if fit_record is not None else {}),
            "fit_requirements": fit_requirement_evidence(fit_record, context) if fit_record is not None else [],
            "observational_compatibility": compatibility,
            "fit_diagnostics": diagnostics,
            "fit_artifact": fit_path.name,
            "fit_sha256": digest(fit_path),
            "confidence_level": confidence,
            "threshold_increment": increment,
            "unit": context["target"]["unit"],
            "estimand": likelihood["estimand"],
            "inference_validation": validation,
            "question_schema_version": QUESTION_SCHEMA_VERSION,
            "meaning": "conditional on this structure, declared noise, bounds and Train data; not structure probability",
        }
    )


def run(context, records, rows, arrays, directory, options):
    if ((context.get("observation_model") or {}).get("errors") or {}).get("kind") == "gaussian_eiv":
        from .eiv_profiles import run as run_eiv

        return run_eiv(context, records, rows, arrays, directory, options)
    scipy_version = _require_scipy()
    project = os.getenv("SYMBOLIC_LIKELIHOOD_PROJECT")
    results, directory = [], Path(directory)
    job_index = 0
    for index, (record, row) in enumerate(zip(records, rows, strict=True)):
        if options.get("ids") and record["id"] not in options["ids"]:
            continue
        reason = ("This evaluator requires an explicit parameterized equation; native output remains available to prediction/behavior comparison"
                  if record["kind"] != "explicit" else prerequisite_failure(record, row, for_refit=True))
        if reason:
            results.append({"id": record["id"], "outcome": "unavailable", "reason": reason})
            continue
        try:
            resolved = resolve_questions(context, options, parameters=record["equation"]["parameters"], record=record)
            groups = []
            for quantity in resolved:
                request = quantity["_required_request"]
                key = identity({"confidence": request["confidence_level"], "noise": request["observation_model"]})
                name = quantity.get("_parameter_profile")
                group = next((g for g in groups if g["key"] == key and (not name or name not in g["parameters"])), None)
                if group is None:
                    group = {"key": key, "parameters": set(), "quantities": []}
                    groups.append(group)
                if name:
                    group["parameters"].add(name)
                group["quantities"].append({k: quantity[k] for k in ("id", "range", "scan_tolerance", "step") if k in quantity})
            for group in groups:
                unavailable = []
                try:
                    job = _profile_job(context, record, arrays, {**options, "questions": group["quantities"]}, unavailable)
                    if job is not None:
                        native, raw_path = _execute_profile(job, directory, job_index)
                        results.append(_save_evidence(context, record, arrays, job, native, raw_path, directory, job_index, source_index=index))
                except (subprocess.CalledProcessError, ValueError) as exc:
                    refused = {item["question_ids"][0] for item in unavailable}
                    remaining = [q["id"] for q in group["quantities"] if q["id"] not in refused]
                    outcome = "failed" if isinstance(exc, subprocess.CalledProcessError) else "unavailable"
                    results.append({"id": record["id"], "outcome": outcome, "reason": str(exc), "question_ids": remaining})
                finally:
                    results.extend(unavailable)
                    job_index += 1
        except subprocess.CalledProcessError as exc:
            results.append({"id": record["id"], "outcome": "failed", "reason": str(exc)})
        except ValueError as exc:
            results.append({"id": record["id"], "outcome": "unavailable", "reason": str(exc)})
    for item in results:
        item["questions"] = profile_questions(item, coordinate_policy=EVIDENCE_COORDINATE_POLICY)
    return {
        "outcome": "ok"
        if any(r["outcome"] == "ok" for r in results)
        else "failed"
        if any(r["outcome"] == "failed" for r in results)
        else "unavailable",
        "result_kind": "evidence.profile/v1",
        "coordinate_policy": EVIDENCE_COORDINATE_POLICY,
        "results": results,
        "assumptions": "declared known Gaussian errors and a fixed model family; calibrated coverage requires separate statistical support",
        "interval_policy": "native endpoints and feasible numerical crossings are separate from supported confidence sets",
        "license": "MIT",
        "scipy_version": scipy_version,
        "julia_worker_sha256": digest(Path(__file__).with_name("likelihood_worker.jl")),
        "profile_worker_sha256": digest(Path(__file__).with_name("likelihood.py")),
        "julia_manifest_sha256": digest(Path(project) / "Manifest.toml")
        if project and (Path(project) / "Manifest.toml").is_file()
        else None,
    }
