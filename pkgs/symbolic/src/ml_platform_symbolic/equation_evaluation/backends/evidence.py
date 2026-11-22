"""Declared likelihoods: official CICO or common constrained coefficient profiles."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import chi2

from ...constraints import check_constraints, equation_unit
from ...coordinates import execution_constraints, prediction_schema
from ...data import digest, model_matrix, read_json, write_json
from ...data import value_digest as identity
from ...domains import region_mask, validation_constraints, within_bounds
from ...estimation import _linear_deming, compile_fit_response, fit_binding, write_fit
from ...expression_graph import expanded_equation
from ...expressions import evaluate, parse_expression
from ...numerical_fidelity import compare_predictions, signal_scale
from ...parameters import (
    expression_coordinate_role,
    free_parameter_bounds,
    free_parameter_names,
    infer_quantity_unit,
    with_parameters,
)
from ...question_results import QUESTION_SCHEMA_VERSION, conditional_request, profile_questions, resolve_quantities
from ...units import (
    EVIDENCE_COORDINATE_POLICY,
    quantity_conversion,
    quantity_role,
    unit_spec,
)
from ..numerical import prerequisite_failure

PROFILE_SCIPY_VERSION = "1.14.1"


def quantity_binding(record, context, definition):
    """Bind coefficient meanings to their declared structure, excluding fitted values."""
    equation = record["equation"]
    if "prediction_at" in definition:
        return {"kind": "common_target_prediction", "sha256": identity({"variables": context["variables"], "target": context["target"]})}
    ast_node = definition.get("ast") or parse_expression(definition["expression"], [], trainable=False, parameters=equation["parameters"])["ast"]
    def names(node):
        return ({node["param"]} if "param" in node else set()).union(*(names(child) for child in node.get("args", [])))
    specification = (equation.get("template") or {}).get("specification")
    if specification and names(ast_node) <= set(specification["parameters"]):
        source, kind = {**specification}, "declared_template_parameter"
    else:
        source, kind = {"ast": expanded_equation(equation)["ast"], "parameters": equation["parameters"]}, "structure_coefficient"
    source["parameters"] = {name: {key: value for key, value in item.items() if key not in {"origin", "description"}
        and not (key == "value" and (item.get("trainable") or item.get("tied_to")))}
        for name, item in source["parameters"].items()}
    return {"kind": kind, "sha256": identity({"source": source, "quantity_ast": ast_node,
        "variables": context["variables"], "target": context["target"]})}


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
            definition = {"expression": mapping["slope"]}
            if conditional_request(definition, confidence_level=.95, observation_model=saved) != conditional_request(
                    definition, confidence_level=.95, observation_model=model):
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
    actual = conditional_request(request["definition"], confidence_level=request["confidence_level"],
        observation_model={k: v for k, v in model.items() if k not in {"estimand", "feature_index"}}, scope=request["scope"])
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


def _verify_fit(record, names, values, context, arrays, likelihood):
    equation = with_parameters(record["equation"], names, values)
    schema = prediction_schema(record)
    variables, target = schema["variables"], schema["target"]
    limits = execution_constraints(context["config"]["constraints"], schema.get("input_geometry"), variables)
    limits = validation_constraints(
        {**context["config"], "constraints": limits}, variables, target, arrays["train_X"],
        domain=schema["execution_domain"],
    )
    checks = check_constraints(equation, variables, target, context["config"]["search"]["operators"],
                               limits, context=context)
    if record.get("source_constraints"):
        checks.extend(check_constraints(
            equation, record["variables"], record["target"], record["source_operators"],
            record["source_constraints"], context=record["source_schema"],

        ))
    prediction = evaluate(equation, arrays["train_X"], variables)
    if not np.isfinite(prediction).all() or not within_bounds(prediction, target.get("domain")).all():
        raise ValueError("Derived likelihood fit is invalid on Train or outside the declared target domain")
    failed = [c["name"] for c in checks if c["required"] and c["status"] != "pass"]
    if failed:
        raise ValueError("Derived likelihood fit violates required conditions: " + ", ".join(failed))
    return equation, _nll(equation, context, arrays, likelihood)


def _verify_endpoints(profile, record, names, context, arrays, likelihood, baseline, increment, *, quantity=None, optimum=None):
    """Validate saved endpoint parameters and feasibility; never optimize during adoption."""
    annotate_crossings(profile, baseline, increment)
    source = profile.get("affine_interval", profile.get("endpoint_refinement", profile))
    kinds = source.setdefault("endpoint_kinds", {})
    enclosed = source.get("rounding_enclosure", {}).get("status") == "bounded_original_float"
    accepted, reasons = {}, {}

    def quantity_value(equation):
        if quantity is None:
            return equation["parameters"][profile["name"]]["value"]
        point = quantity["X"]
        variables = context["variables"] if point else []
        values = np.asarray([point], dtype=float) if point else np.empty((1, 0))
        operand = evaluate({**equation, "ast": quantity["ast"]}, values, variables)[0]
        conversion = quantity["coordinate_conversion"]
        return operand * conversion["scale"] + conversion["offset"]

    center = quantity_value(with_parameters(record["equation"], names, optimum)) if optimum is not None else None
    parameter_names = (free_parameter_names({**record["equation"], "ast": quantity["ast"]})
                       if quantity is not None and set(quantity["ast"]) == {"param"} else [])
    parameter = parameter_names[0] if parameter_names else profile["name"] if quantity is None and profile["name"] in names else None
    parameter_bounds = dict(zip(names, free_parameter_bounds(record["equation"], names), strict=True))
    for side in ("left", "right"):
        endpoint = source.get("native_endpoints", {}).get(side)
        indices = [i for i, x in enumerate(source.get("x", [])) if endpoint is not None and x == endpoint]
        reason = "Endpoint parameters or successful solve unavailable"
        for index in indices:
            try:
                if source.get("retcodes", {}).get(side) != "Identifiable":
                    break
                equation, objective = _verify_fit(record, names, source["parameters"][index], context, arrays, likelihood)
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
                        scale = quantity["coordinate_conversion"]["scale"] if quantity is not None else 1.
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
        "verified feasible endpoints; declared bounds or conditions may truncate the conditional interval"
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
        "verified threshold crossings; conditional interval"
        if profile["endpoint_validation"]["all_verified"]
        else "threshold crossing not verified in all directions; interval unavailable, native coordinates retained"
    )


def _require_scipy():
    if scipy.__version__ != PROFILE_SCIPY_VERSION:
        raise ImportError(f"likelihood_profiler requires SciPy {PROFILE_SCIPY_VERSION}; found {scipy.__version__}. No profile calculation started")
    return scipy.__version__


def _compile_quantity(record, context, quantity, likelihood, confidence):
    """Compile one resolved quantity once in its declared coordinates."""
    parameters = record["equation"]["parameters"]
    low, high = quantity["range"]
    scan_tolerance = quantity.get("scan_tolerance", (high - low) * 1e-10)
    if not np.isfinite(scan_tolerance) or not 0 < scan_tolerance < high - low:
        raise ValueError(
            "Functional scan_tolerance is positive in quantity units and smaller than its range"
        )
    if "prediction_at" in quantity:
        from ...coordinates import input_variables
        source = input_variables(context)
        columns = [v["column"] for v in source]
        if set(quantity["prediction_at"]) != set(columns):
            raise ValueError("Question prediction_at must name all public input columns")
        point = model_matrix(pd.DataFrame([quantity["prediction_at"]], columns=columns), context)[0].tolist()
        schema = prediction_schema(record)
        variables = schema["variables"]
        if (
            not np.isfinite(point).all()
            or not region_mask(np.asarray([point]), schema["execution_domain"])[0]
            or any(
                not within_bounds(np.asarray([x]), v.get("domain"))[0]
                for x, v in zip(point, variables, strict=True)
            )
        ):
            raise ValueError("Functional prediction point is outside the common/source input domain")
        ast_node = record["equation"]["ast"]
    else:
        point = []
        ast_node = ({"param": quantity["_parameter_profile"]} if quantity.get("_parameter_profile") else
                    parse_expression(quantity["expression"], [], trainable=False, parameters=parameters)["ast"])
    source_unit, errors = equation_unit(
        {"schema_version": 1, "ast": ast_node, "parameters": parameters},
        context["variables"] if point else [],
    )
    unit_inference = None
    if source_unit is None and not errors and not point:
        unit_inference = infer_quantity_unit(record["equation"], context["variables"], context["target"], ast_node)
        if unit_inference["status"] == "unique":
            source_unit = unit_spec(unit_inference["unit"])
    if point:
        # A prediction is in its declared saved target coordinates.
        # Arithmetic dimension inference is not a second quantity
        # authority (e.g. coherent angular factors need not infer
        # a unique physical output kind). Eligibility already owns
        # unit constraints; do not relabel an arbitrary functional AST.
        source_unit = unit_spec(context["target"].get("unit"))
    inferred_role = (
        quantity_role(context["target"])
        or expression_coordinate_role(record["equation"], context["variables"])
        if point
        else expression_coordinate_role({"ast": ast_node, "parameters": parameters}, [])
    )
    requested_role = quantity.get("coordinate_role")
    if requested_role is not None and requested_role not in {"value", "difference"}:
        raise ValueError("Functional coordinate_role must be value or difference")
    if requested_role is not None and inferred_role is not None and requested_role != inferred_role:
        raise ValueError("Functional role conflicts with known point/difference arithmetic")
    effective_role = requested_role if requested_role is not None else inferred_role
    wanted = unit_spec(quantity.get("unit"))
    if effective_role is None and wanted is not None and wanted.role is not None:
        effective_role = wanted.role
    if errors:
        raise ValueError("Functional quantity has invalid unit coordinates: " + "; ".join(errors))
    status = "unknown" if source_unit is None or wanted is None else "pass"
    if status == "unknown":
        # No conversion can be established. Numerical result is explicitly untyped.
        if quantity.get("unit") is not None:
            raise ValueError("Functional quantity unit conversion is unknown; no relabeling allowed")
        transform = (1.0, 0.0)
    else:
        transform = quantity_conversion(source_unit, wanted, effective_role)
    definition = (
        {
            "id": quantity["id"],
            "request": conditional_request(
                quantity["_required_request"]["definition"],
                confidence_level=confidence,
                observation_model={k: v for k, v in likelihood.items() if k not in {"estimand", "feature_index"}},
                scope=quantity["scope"],
            ),
            "ast": ast_node,
            "X": point,
            "range": quantity["range"],
            "scan_tolerance": scan_tolerance,
            "unit": quantity.get("unit"),
            "unit_status": status,
            "unit_inference": unit_inference,
            "coordinate_role": effective_role,
            "coordinate_conversion": {
                "scale": transform[0],
                "offset": transform[1],
                "meaning": "requested quantity = source AST quantity * scale + role-dependent offset; range and endpoints in requested unit",
            },
            "definition": quantity.get("definition", "user-defined functional; no physical characteristic certified"),
            "label": quantity.get("label", quantity.get("description", quantity.get("definition"))),
            "quantity_binding": quantity_binding(record, context, {**quantity, "ast": ast_node}),
        }
    )
    if quantity.get("_required_request") and definition["request"] != quantity["_required_request"]:
        raise ValueError("Profile quantity must preserve the predeclared definition, confidence and observation model")
    return definition


def _profile_job(context, record, arrays, options):
    """Compile fixed questions and numeric scans into one native likelihood job."""
    if set(options) - {"ids", "quantities", "maxiters", "max_wall_seconds"}:
        raise ValueError("Likelihood options select Study question IDs and numerical budgets only")
    source_record = record
    record = {**record, "equation": expanded_equation(record["equation"])}
    resolved_quantities = resolve_quantities(context, options, parameters=record["equation"]["parameters"])
    parameter_requests = {q["_parameter_profile"]: q for q in resolved_quantities if q.get("_parameter_profile")}
    if len(parameter_requests) != sum("_parameter_profile" in q for q in resolved_quantities):
        raise ValueError("One native job cannot repeat a parameter profile; dispatch each fixed question separately")
    requested_ranges = {name: q["range"] for name, q in parameter_requests.items()}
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
    if enforcement == "soft":
        raise ValueError("Soft response penalties are not a declared observation likelihood; coefficient intervals require an explicit statistical model")
    names = free_parameter_names(record["equation"], require_origin=True)
    if not names or not set(requested_ranges) <= set(names):
        raise ValueError("Profiles require audited free parameters and explicit compatible scan ranges")
    bounds = dict(zip(names, free_parameter_bounds(record["equation"], names), strict=True))
    parameter_definitions = {name: _compile_quantity(record, context, q, likelihood, confidence)
                             for name, q in parameter_requests.items()}
    transforms = {
        name: tuple(definition["coordinate_conversion"][key] for key in ("scale", "offset"))
        for name, definition in parameter_definitions.items()
    }
    ranges = {
        name: [(v - transforms[name][1]) / transforms[name][0] for v in limits]
        for name, limits in requested_ranges.items()
    }
    for name, limits in ranges.items():
        low, high = bounds[name]
        if (
            len(limits) != 2
            or not np.isfinite(limits).all()
            or limits[0] >= limits[1]
            or low is not None
            and limits[0] < low
            or high is not None
            and limits[1] > high
        ):
            raise ValueError("Profile scan must be finite, ordered and within physical parameter bounds")
    quantities = [_compile_quantity(record, context, q, likelihood, confidence)
                  for q in resolved_quantities if not q.get("_parameter_profile")]
    if not ranges and not quantities:
        raise ValueError("Request named parameter ranges or functional quantities explicitly")
    job = {
        "equation": record["equation"],
        "free_names": names,
        "variable_ids": [v["id"] for v in context["variables"]],
        "X": arrays["train_X"].tolist(),
        "y": arrays["train_y"].tolist(),
        "sigma": sigma,
        "target_domain": target_definition.get("domain"),
        "target_support": compiled.get("target_support") if compiled else None,
        "lower": [bounds[name][0] for name in names],
        "upper": [bounds[name][1] for name in names],
        "parameter_scales": _parameter_scales(record["equation"], names, bounds, arrays["train_X"], variables, likelihood),
        "parameter_ranges": ranges,
        "parameter_steps": {name: parameter_requests[name]["step"] / abs(transforms[name][0]) for name in ranges},
        "quantities": quantities,
        "threshold_increment": increment,
        "maxiters": options.get("maxiters", 500),
        "data_scale": float(compiled["data_scale"]) if compiled else float(signal_scale(arrays["train_y"])) or 1.0,
        "likelihood": likelihood,
        "compiled_constraints": compiled if enforcement == "hard" and compiled and compiled["terms"] else None,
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
    job_path = write_json(directory / f"job_{index}.json", job)
    raw_path = directory / f"native_{index}.json"
    constrained = job["compiled_constraints"] is not None or job["target_support"] is not None or job["likelihood"]["estimand"] == "latent_relation"
    if constrained:
        from .likelihood import profile_likelihood

        native = profile_likelihood(job)
        write_json(raw_path, native)
    else:
        if not executable or not project:
            raise ValueError("Official unconstrained CICO requires the equation-evidence Julia profile")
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


def _save_evidence(context, source_record, arrays, job, native, raw_path, directory, index, *, source_index=None):
    """Verify original values and conditions, then save the fit and question evidence."""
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
    derived, verified_nll = _verify_fit(record, names, native["optimum"], context, arrays, likelihood)
    verified = native.get("inference_binding") == binding
    if verified and not np.isclose(verified_nll, native["objective_min"], rtol=1e-9, atol=1e-7):
        raise ValueError("Independent observation likelihood mismatch")
    for profile in native["profiles"]:
        name = profile["name"]
        definition = job["parameter_profiles"][name]
        scale, offset = (definition["coordinate_conversion"][key] for key in ("scale", "offset"))
        profile["source_unit"] = record["equation"]["parameters"][name].get("unit")
        profile["quantity_id"] = definition["id"]
        # The raw native artifact stays in coefficient coordinates. Every
        # enriched quantity thereafter uses its one compiled Study definition.
        for part in (profile, profile.get("endpoint_refinement", {})):
            if "x" in part:
                part["x"] = [None if v is None else v*scale+offset for v in part["x"]]
            if "native_endpoints" in part:
                part["native_endpoints"] = {side: None if v is None else v*scale+offset
                                             for side, v in part["native_endpoints"].items()}
            if "endpoint_scan_tolerance" in part:
                part["endpoint_scan_tolerance"] *= abs(scale)
    profiles = ([(p, job["parameter_profiles"][p["name"]]) for p in native["profiles"]]
                + list(zip(native["quantities"], quantities, strict=True)))
    for profile, definition in profiles:
        for key in ("unit_status", "coordinate_role", "unit", "definition", "label", "quantity_binding",
                    "request", "coordinate_conversion", "unit_inference"):
            profile[key] = definition[key]
        profile["numerical_scope"] = {"extent": "local_numerical",
            "parameter_domain": list(zip(names, job["lower"], job["upper"], strict=True)),
            "meaning": "Local numerical solves; scan bounds and initial state do not prove all components or extrema"}
    if verified:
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
                _verify_endpoints(profile, record, names, context, arrays, likelihood,
                                  native["objective_min"], increment, quantity=definition, optimum=native["optimum"])
            else:
                annotate_crossings(profile, native["objective_min"], increment)
    validation = {"status": "verified" if verified else "unverified",
                  "binding_sha256": binding, "fit_feasible": True,
                  "scope": "Independent Train NLL, required conditions, and saved endpoint parameter checks"}
    fit_path = write_fit(directory / f"fit_{index}.json", source_record, context, derived,
                        variant="likelihood_fit", metadata={
        "native_artifact": str(raw_path),
        "native_sha256": digest(raw_path),
        "likelihood": likelihood, "observation_model": likelihood,
        "inference_validation": validation,
    })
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
            "fit_artifact": str(fit_path),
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
    scipy_version = _require_scipy()
    project = os.getenv("SYMBOLIC_LIKELIHOOD_PROJECT")
    results, directory = [], Path(directory)
    job_index = 0
    for index, (record, row) in enumerate(zip(records, rows, strict=True)):
        if options.get("ids") and record["id"] not in options["ids"]:
            continue
        reason = ("This evaluator requires an explicit parameterized equation; native output remains available to prediction/behavior comparison"
                  if record["kind"] != "explicit" else prerequisite_failure(record, row))
        if reason:
            results.append({"id": record["id"], "outcome": "unavailable", "reason": reason})
            continue
        try:
            resolved = resolve_quantities(context, options, parameters=record["equation"]["parameters"])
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
                try:
                    job = _profile_job(context, record, arrays, {**options, "quantities": group["quantities"]})
                    native, raw_path = _execute_profile(job, directory, job_index)
                    results.append(_save_evidence(context, record, arrays, job, native, raw_path, directory, job_index, source_index=index))
                except subprocess.CalledProcessError as exc:
                    results.append({"id": record["id"], "outcome": "failed", "reason": str(exc),
                                    "question_ids": [q["id"] for q in group["quantities"]]})
                except ValueError as exc:
                    results.append({"id": record["id"], "outcome": "unavailable", "reason": str(exc),
                                    "question_ids": [q["id"] for q in group["quantities"]]})
                finally:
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
        "assumptions": "declared independent known Gaussian errors; fixed-structure intervals are conditional/asymptotic unless analytically justified",
        "interval_policy": "native endpoints/statuses preserved; absent crossing is not a proof of unboundedness",
        "license": "MIT",
        "scipy_version": scipy_version,
        "julia_worker_sha256": digest(Path(__file__).with_name("likelihood_worker.jl")),
        "profile_worker_sha256": digest(Path(__file__).with_name("likelihood.py")),
        "julia_manifest_sha256": digest(Path(project) / "Manifest.toml")
        if project and (Path(project) / "Manifest.toml").is_file()
        else None,
    }
