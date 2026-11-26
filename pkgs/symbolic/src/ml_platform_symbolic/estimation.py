"""Explicit Train estimators. Search, comparison and reporting never call these implicitly."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .data import digest, read_json, value_digest, write_json
from .expressions import evaluate, inspect_equation
from .fitting import fit_coefficients, fit_constraints
from .parameters import (
    free_parameter_bounds,
    free_parameter_names,
    normalization_groups,
    validate_coefficient_values,
    with_parameters,
)
from .units import convert_width


def fit_binding(context):
    """Frozen training problem, independent of its directory and metadata paths."""
    from .problem import problem_config, requirement_reference

    provenance = read_json(context["prepared"]["run"])
    binding = {
        "train_sha256": provenance["partition_hashes"]["train"],
        "variables": provenance["variables"],
        "target": provenance["target"],
        "unit_coordinates": provenance.get("unit_coordinates"),
        "input_geometry": provenance.get("input_geometry"),
        "requirements_ref": requirement_reference(provenance),
        "response_mode": problem_config(provenance)["search"].get("response_mode", "filter"),
    }
    observation = context.get("observation_model") or provenance["config"].get("observation_model") or {}
    if (observation.get("errors") or {}).get("kind") == "gaussian_eiv":
        binding["observation_model"] = observation
    return binding


def _validate_fit_observations(item):
    """Keep a named fit's frozen observation meaning independent of live paths."""
    from .equation_evaluation.api import _validate_observation_context

    saved = item.get("observation_context")
    _validate_observation_context(saved)
    if any(item.get(name) != saved[name] for name in ("data_sha256", "split_sha256", "prepared_sha256")):
        raise ValueError("Derived fit observation context differs from its data/split/prepared identity")
    return saved


def read_fit(path, *, binding, data_sha256, split_sha256, sha256=None, parent=None, inference_validation=None):
    """Read a named Train fit against its problem and optional adoption evidence.

    Import requires the same Train problem, but may take place in another Study.
    Adoption also supplies the particular parent and saved inference validation.
    Questions, solver feasibility and interval scope remain with their owners.
    """
    from .units import quantity_role

    path = Path(path)
    if not path.is_file() or (sha256 is not None and digest(path) != sha256):
        raise ValueError("Named coefficient fit is missing or changed")
    item = read_json(path)
    if (not isinstance(item, dict) or item.get("kind") != "derived_equation"
            or item.get("data_sha256") != data_sha256 or item.get("split_sha256") != split_sha256):
        raise ValueError(
            "Derived fit must bind the same data/split; use a provenance-preserving bundle for a new problem"
        )
    if item.get("fit_schema_version") != 2 or item.get("fit_role") != "train":
        raise ValueError(
            "Unsupported derived fit schema or missing frozen Train/coordinate evidence"
        )
    _validate_fit_observations(item)
    if item.get("fit_binding") != binding:
        raise ValueError("Derived fit needs the same prepared Train, coordinates and requirements")
    validate_coefficient_values(item["equation"])
    coordinate_keys = ("id", "column", "unit")
    actual_variables, expected_variables = item.get("variables", []), binding["variables"]
    if len(actual_variables) != len(expected_variables) or any(
        tuple(actual.get(key) for key in coordinate_keys) != tuple(wanted.get(key) for key in coordinate_keys)
        or quantity_role(actual) != quantity_role(wanted)
        for actual, wanted in zip(actual_variables, expected_variables, strict=True)
    ):
        raise ValueError("Derived fit input columns/order/quantity coordinates differ")
    actual_target, expected_target = item.get("target", {}), binding["target"]
    if any(actual_target.get(key) != expected_target.get(key) for key in ("column", "unit")) or (
        quantity_role(actual_target) != quantity_role(expected_target)
    ):
        raise ValueError("Derived fit target quantity coordinates differ")
    saved_parent = item.get("parent", {})
    if "input_geometry" not in item or not item.get("prepared_sha256") or not saved_parent.get("subject"):
        raise ValueError("Derived fit lacks its source geometry, prepared identity or parent subject")
    actual_coordinates = {key: value for key, value in (item.get("unit_coordinates") or {}).items()
                          if key != "unit_definitions"}
    expected_coordinates = {key: value for key, value in (binding.get("unit_coordinates") or {}).items()
                            if key != "unit_definitions"}
    if actual_coordinates != expected_coordinates:
        raise ValueError("Derived fit frozen public unit conversion differs")
    if (parent is not None and any(saved_parent.get(key) != value for key, value in parent.items())) or (
        inference_validation is not None and item.get("inference_validation") != inference_validation
    ):
        raise ValueError("Coefficient precision belongs to a different fitted problem, subject or requirements")
    return item


def write_fit(path, record, context, equation, *, variant, metadata=None):
    """One data-only writer for named Train fits and their authoritative coordinates."""
    from .coordinates import prediction_schema

    schema = prediction_schema(record)
    variables, target = schema["variables"], schema["target"]
    inspect_equation(equation, variables)
    coefficient_validation = validate_coefficient_values(equation)
    if digest(context["prepared"]["run"]) != context["prepared_sha256"]:
        raise ValueError("Prepared fitting context changed")
    item = {
        **(metadata or {}),
        "kind": "derived_equation", "fit_schema_version": 2, "variant": variant,
        "equation": equation, "variables": variables, "target": target,
        "input_geometry": schema.get("input_geometry"),
        "unit_coordinates": schema.get("unit_coordinates"),
        "parent": {
            "id": record["id"], "equation_sha256": value_digest(record["equation"]),
            "study_sha256": context["study_sha256"], "subject": record.get("subject"),
        },
        "data_sha256": context["data_sha256"], "split_sha256": context["split_sha256"],
        "prepared_sha256": context["prepared_sha256"], "fit_binding": fit_binding(context),
        "observation_context": deepcopy(context["observation_context"]),
        "fit_role": "train",
        **({"constraint_application": deepcopy(context["constraint_application"])} if "constraint_application" in context else {}),
        "coefficient_validation": coefficient_validation,
        "fit_source_sha256": {
            name: digest(Path(__file__).with_name(name))
            for name in ("estimation.py", "fitting.py", "parameters.py", "eiv.py")
        },
    }
    _validate_fit_observations(item)
    return write_json(path, item)



def fit_prediction_record(parent, path, *, artifact_reference=None):
    """Freeze one named, verified Train fit as a separate executable subject."""
    from .coordinates import prediction_schema
    from .execution_views import bind_view, verify_subject
    from .expression_graph import expanded_equation
    from .formula import coefficient_condition_metadata

    verify_subject(parent)
    path = Path(path)
    item, checksum = read_json(path), digest(path)
    schema = prediction_schema(parent)
    expected_parent = {"id": parent["id"], "equation_sha256": value_digest(parent["equation"]),
                       "subject": parent.get("subject")}
    validation = item.get("inference_validation", {})
    if (item.get("kind") != "derived_equation" or item.get("fit_schema_version") != 2 or item.get("fit_role") != "train"
            or any(item.get("parent", {}).get(key) != value for key, value in expected_parent.items())
            or validation.get("status") != "verified" or validation.get("fit_feasible") is not True
            or not validation.get("binding_sha256")):
        raise ValueError("Named fitted subject lacks its verified Train fit and exact parent binding")
    _validate_fit_observations(item)
    if (item.get("variables") != schema["variables"] or item.get("target") != schema["target"]
            or item.get("input_geometry") != schema.get("input_geometry")
            or item.get("unit_coordinates") != schema.get("unit_coordinates")):
        raise ValueError("Named fitted subject changed its parent's frozen coordinates")
    equation = item["equation"]
    validate_coefficient_values(equation)
    matches = False
    for original in (parent["equation"], expanded_equation(parent["equation"])):
        names = free_parameter_names(original)
        if all(name in equation["parameters"] for name in names):
            expected = with_parameters(original, names, [equation["parameters"][name]["value"] for name in names])
            matches |= expected == equation
    if not matches:
        raise ValueError("Named fitted subject changed its source structure, guards or coefficient feasible declarations")
    record = {**deepcopy(parent), "id": parent["id"] + "/fit/" + checksum[:12],
              "candidate_id": parent["id"], "variant": item["variant"], "equation": deepcopy(equation),
              "native_check": {"passed": None, "kind": "named Train point fit; parent native parity does not apply"},
              "origin": {"kind": "derived_fit", "parent": deepcopy(item["parent"]),
                         "fit_artifact": str(path) if artifact_reference is None else artifact_reference,
                         "fit_sha256": checksum, "fit_role": "train", "variant": item["variant"],
                         "inference_validation": deepcopy(validation),
                         "metadata": coefficient_condition_metadata(parent, {
                             "constraint_application": deepcopy(item["constraint_application"])} if "constraint_application" in item else {})}}
    return bind_view(record, parent.get("execution_view"))


def _scaled_ratio(numerator, denominator, source_scale, target_scale):
    """(numerator/denominator)*(target_scale/source_scale), without intermediate range loss."""
    if numerator == 0:
        return 0.0
    a, ae = np.frexp(numerator)
    b, be = np.frexp(denominator)
    c, ce = np.frexp(target_scale)
    d, de = np.frexp(source_scale)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = float(np.ldexp((a * c) / (b * d), int(ae + ce - be - de)))
    if not np.isfinite(result) or result == 0:
        raise ValueError("Deming coefficient is outside the representable source coordinate")
    return result


def _linear_deming(equation, variables, options):
    """Known-error-ratio homoscedastic independent additive EIV, with an intercept."""
    if set(options) != {"feature", "slope", "intercept", "sigma_x", "sigma_y", "sigma_x_unit", "sigma_y_unit"}:
        raise ValueError("Deming needs explicit feature/parameter mapping and known x/y standard deviations with units")
    columns = [v["column"] for v in variables]
    index = columns.index(options["feature"])
    slope, intercept = options["slope"], options["intercept"]
    names = free_parameter_names(equation, require_origin=True)
    if set(names) != {slope, intercept} or slope == intercept:
        raise ValueError(
            "Linear Deming supports exactly two independent audited free parameters; fixed/tied restrictions are not discarded"
        )
    # A bounded, declared model family, not a numerical guess that an arbitrary
    # expression is affine. Commuted sums/products are accepted without rewriting.
    node = equation["ast"]
    if node.get("op") != "add":
        raise ValueError("Linear Deming requires the declared slope*x + intercept expression")
    terms = node["args"]
    product = next((n for n in terms if n.get("op") == "mul"), None)
    if (
        len(terms) != 2
        or {"param": intercept} not in terms
        or product is None
        or len(product["args"]) != 2
        or {"param": slope} not in product["args"]
        or {"var": variables[index]["id"]} not in product["args"]
    ):
        raise ValueError("Deming model mapping differs from the source expression; no silent structure substitution")
    sx = float(convert_width(options["sigma_x"], options["sigma_x_unit"], variables[index].get("unit")))
    return index, sx


def deming_line(equation, X, y, variables, target, options):
    # Keep target units outside the user option mapping: they are authoritative
    # prepared coordinates, not a second editable noise target.
    index, sx = _linear_deming(equation, variables, options)
    sy = float(convert_width(options["sigma_y"], options["sigma_y_unit"], target.get("unit")))
    if not np.isfinite([sx, sy]).all() or min(sx, sy) <= 0:
        raise ValueError("Deming requires strictly positive finite known standard deviations")
    x = np.asarray(X[:, index], float)
    y = np.asarray(y, float)
    if len(x) < 3 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Deming needs at least three finite paired observations")
    # Center only after scaling. Squaring the original observations can overflow
    # or erase nonzero variation even when the fitted coefficients are finite.
    x_scale, y_scale = float(np.max(abs(x))) or sx, float(np.max(abs(y))) or sy
    xn, yn = x / x_scale, y / y_scale
    x_mean, y_mean = float(xn.mean()), float(yn.mean())
    dx, dy = xn - x_mean, yn - y_mean
    xx, xy, yy = np.mean(dx * dx), np.mean(dx * dy), np.mean(dy * dy)
    log_ratio = float(np.log2(sy) - np.log2(y_scale) - np.log2(sx) + np.log2(x_scale))
    # Use the smaller standard-deviation ratio. No raw variance ratio or
    # whitened observation ever needs to be representable as a huge float.
    small = float(np.exp2(-abs(log_ratio)))
    squared = small * small
    difference = yy * squared - xx if log_ratio >= 0 else yy - squared * xx
    root = np.hypot(difference, 2 * small * xy)
    if xx <= 0:
        raise ValueError("No observed x variation for a finite y-on-x Deming slope")
    if xy == 0:
        if yy > 0 and np.log2(yy) - np.log2(xx) >= 2 * log_ratio:
            raise ValueError("Vertical or orientation-undetermined Deming optimum; finite y-on-x form unavailable")
        b = 0.0
    else:
        if log_ratio >= 0:
            numerator, denominator = ((difference + root), 2 * squared * xy) if difference >= 0 else (2 * xy, root - difference)
        else:
            numerator, denominator = ((difference + root), 2 * xy) if difference >= 0 else (2 * squared * xy, root - difference)
        if denominator == 0:
            raise ValueError("Deming slope is outside the representable normalized coordinate")
        b = _scaled_ratio(numerator, denominator, x_scale, y_scale)
    normalized_slope = _scaled_ratio(b, 1.0, y_scale, x_scale) if b else 0.0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        normalized_intercept = y_mean - normalized_slope * x_mean
        a = float(normalized_intercept * y_scale)
        ratio = float(np.exp2(2 * (np.log2(sy) - np.log2(sx))))
    if not np.isfinite(a) or (a == 0 and normalized_intercept != 0):
        raise ValueError("Deming intercept is outside the representable source coordinate")
    values = {options["slope"]: float(b), options["intercept"]: a}
    names = free_parameter_names(equation, require_origin=True)
    bounds = free_parameter_bounds(equation, names)
    if any(
        (lo is not None and values[n] < lo) or (hi is not None and values[n] > hi)
        for n, (lo, hi) in zip(names, bounds, strict=True)
    ):
        raise ValueError(
            "Unconstrained Deming optimum violates physical bounds; bounded EIV estimator is not implemented, no clipping"
        )
    result = with_parameters(equation, names, [values[n] for n in names])
    return result, {
        "family": "linear_deming_known_error_ratio",
        "sigma_x_working": sx,
        "sigma_y_working": sy,
        "variance_ratio": ratio if np.isfinite(ratio) and ratio > 0 else None,
        "variance_ratio_reason": None if np.isfinite(ratio) and ratio > 0 else "Ratio outside float64; positive input standard deviations retained",
        "conditioning": {"input_scale": x_scale, "target_scale": y_scale,
                         "normalized_error_log2_ratio": log_ratio},
        "solver": {"method": "analytic linear Deming", "success": True,
                   "result": "finite bounded closed-form solution; no iterative convergence claim"},
        "assumptions": "independent additive homoscedastic x/y errors, known variance ratio, affine latent relation with intercept",
        "estimation_target": "latent affine relation parameters under declared observation assumptions; not general EIV or conditional E[y_observed|x_observed]",
    }


def compile_fit_response(record, context, arrays, variables, target):
    """Resolve Train support and response separately; study-only checks stay separate."""
    from .coordinates import execution_constraints, prediction_schema
    from .domains import region_mask, validate_input_domain, validation_constraints
    from .response_search import compile_response_constraints, requested_response_constraints

    cfg = context["config"]
    constraints = context.get("constraint_application", {}).get("discovery_constraints", cfg["constraints"])
    mode = cfg["search"].get("response_mode", "filter")
    enforcement = "filter" if mode == "filter" else constraints.get("response_enforcement") or "hard"
    requested = bool(requested_response_constraints(constraints))
    support = target.get("domain") or [None, None]
    if not requested and support == [None, None]:
        return None, "none"
    if not requested:
        enforcement = "none"
    X, y = arrays["train_X"], arrays["train_y"]
    # Fit objectives give every Train row equal weight. Comparison-risk weights
    # are not fit weights and do not enter response-constraint compilation.
    schema = prediction_schema(record)
    domain = schema.get("execution_domain")
    validate_input_domain(X, variables)
    if not region_mask(X, domain).all():
        raise ValueError("Source domain excludes Train observations; no rows dropped")
    limits = execution_constraints(constraints, context.get("input_geometry"), variables)
    limits = validation_constraints({**cfg, "constraints": limits}, variables, target, X, domain=domain)
    # Target support is always hard. Do not fold it into soft response terms.
    compiled = compile_response_constraints(SimpleNamespace(
        X=X, y=y, variables=variables, target={**target, "domain": None}, limits=limits, domain=domain,
    ))
    points = np.asarray(compiled["points"], dtype=float).reshape(-1, len(variables))
    if requested and (not len(points) or not compiled["terms"] or not region_mask(points, domain).all()):
        raise ValueError("Response fitting needs named bounds or comparisons inside the source domain")
    if support != [None, None]:
        all_points = np.concatenate([X, points])
        compiled["target_support"] = {
            "points": [list(row) for row in dict.fromkeys(map(tuple, all_points))],
            "bounds": support,
        }
    return compiled, enforcement


def _response_fit_evidence(equation, variables, compiled, enforcement):
    from .expressions import evaluate
    from .response_search import response_feasible

    return {
        "enforcement": enforcement,
        "stage": "after_fit" if enforcement == "filter" else "coefficient_optimization",
        "finite_point_feasible": response_feasible(evaluate(equation, np.asarray(compiled["points"]), variables), compiled),
        "points": len(compiled["points"]), "terms": len(compiled["terms"]), "compiled_sha256": value_digest(compiled),
    }


def fit_hypotheses(study_dir, *, run_dir, ids, estimator="least_squares", options=None):
    """Create named immutable fit variants, using Train only; never update native particles."""
    from .coordinates import prediction_schema
    from .equation_evaluation.api import _observation_context, load_study, new_directory
    from .units import unit_policy

    context, records, _, arrays = load_study(study_dir)
    context = {**context, "study_sha256": digest(Path(study_dir) / "study.json"),
               "observation_context": _observation_context(context, arrays)}
    known = {r["id"]: r for r in records}
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= known.keys():
        raise ValueError("Fit requires explicit IDs from this immutable study")
    if estimator not in {"least_squares", "linear_deming", "eiv"}:
        raise ValueError("Unsupported estimator; no automatic fallback")
    if estimator != "eiv" and not np.all(arrays.get("train_input_observation_valid", np.ones(len(arrays["train_y"]), bool))):
        raise ValueError("Observed Train inputs leave the latent source domain/chart; use explicit EIV, never ordinary fitting on a projection")
    options = {} if options is None else options
    if not isinstance(options, dict):
        raise ValueError("Estimator options must be a mapping")
    if estimator == "least_squares" and options:
        raise ValueError("Least-squares fitting inherits the frozen Study conditions; it accepts no condition overrides")
    if estimator == "linear_deming" and any(normalization_groups(known[name]["equation"], free_only=True) for name in ids
                                             if known[name]["kind"] == "explicit"):
        raise ValueError("Closed-form linear Deming does not support declared coefficient normalizations; no unconstrained substitute")
    with unit_policy(context):
        directory = new_directory(run_dir)
        artifacts = []
        for index, name in enumerate(ids):
            record = known[name]
            if record["kind"] != "explicit" or (estimator != "eiv" and not free_parameter_names(record["equation"], require_origin=True)):
                raise ValueError("Point fitting requires an explicit equation with audited free parameters")
            if estimator == "eiv":
                from .eiv import saved_fit, solve_eiv

                solution = solve_eiv(record, context, arrays, options=options)
                path = write_fit(directory / f"fit_{index}.json", record, context, solution["equation"],
                                 variant="train_eiv_fit", metadata={
                                     "method": estimator, "observation_model": saved_fit(solution),
                                     "prediction_record": solution["prediction_record"],
                                     "solver": solution["solver"], "eiv": saved_fit(solution), "options": options,
                                     "meaning": solution["meaning"],
                                 })
                artifacts.append(str(path))
                continue
            schema = prediction_schema(record)
            variables, target = schema["variables"], schema["target"]
            compiled, enforcement = compile_fit_response(record, context, arrays, variables, target)
            response_fit = None
            solver = {}
            variant = f"train_{estimator}_fit"
            if estimator == "least_squares":
                from .response_search import response_residuals

                soft = None
                if enforcement == "soft":
                    points = np.asarray(compiled["points"])

                    def soft(eq, points=points, variables=variables, compiled=compiled):
                        return response_residuals(evaluate(eq, points, variables), compiled)
                equation = fit_coefficients(
                    record["equation"], arrays["train_X"], arrays["train_y"], variables,
                    diagnostics=solver, constraints=fit_constraints(compiled, enforcement, variables),
                    data_scale=compiled["data_scale"] if compiled else None, extra_residuals=soft,
                )
                variant = {"hard": "train_response_fit", "soft": "train_soft_response_fit"}.get(
                    enforcement, "train_point_fit"
                )
                assumptions = {
                    "family": "least_squares",
                    "estimation_target": "best fixed-observed-X squared-error approximation; not latent physical coefficients with input error",
                    "objective": "normalized mean squared prediction error plus shared mean squared response violations"
                    if enforcement == "soft" else "squared prediction error on every frozen Train row",
                }
            else:
                if enforcement == "soft":
                    raise NotImplementedError("A soft-response Deming objective is not implemented; no loss substitution")
                mapping = options or {}
                if set(mapping) != {"feature", "slope", "intercept"}:
                    raise ValueError(
                        "Deming estimator options map feature/slope/intercept; known errors belong to Problem.observation_model"
                    )
                observation = context["config"].get("observation_model") or {}
                errors = observation.get("errors", {})
                if errors.get("kind") != "independent_additive_known_sigma" or mapping["feature"] not in errors.get(
                    "inputs", {}
                ):
                    raise ValueError("Deming needs explicit known independent input and target errors in the problem")
                if (schema.get("input_geometry") or {}).get("map"):
                    raise ValueError(
                        "Deming on mixed chart coordinates needs the transformed full error model; scalar-error substitution is unsupported"
                    )
                x_error, y_error = errors["inputs"][mapping["feature"]], errors["target"]
                resolved = {
                    **mapping,
                    "sigma_x": x_error["value"],
                    "sigma_x_unit": x_error["unit"],
                    "sigma_y": y_error["value"],
                    "sigma_y_unit": y_error["unit"],
                }
                equation, assumptions = deming_line(
                    record["equation"], arrays["train_X"], arrays["train_y"], variables, target, resolved
                )
                assumptions["declared_observation_model"] = observation
                solver = assumptions["solver"]
            if compiled is not None and compiled["terms"]:
                response_fit = _response_fit_evidence(equation, variables, compiled, enforcement)
                if enforcement == "hard" and not response_fit["finite_point_feasible"]:
                    raise ValueError("Fit violates required response conditions; original bounds unchanged")
            target_support = None
            if compiled is not None and "target_support" in compiled:
                from .domains import within_bounds

                support = compiled["target_support"]
                valid = within_bounds(evaluate(equation, np.asarray(support["points"]), variables), support["bounds"])
                if not valid.all():
                    raise ValueError("Fit violates target support; no post-fit clipping or rows removed")
                target_support = {"bounds": support["bounds"], "n_points": len(valid), "finite_point_feasible": True,
                                  "stage": "coefficient_optimization" if estimator == "least_squares" else "after_fit",
                                  "compiled_sha256": value_digest(support)}
            inspect_equation(equation, variables)
            path = write_fit(
                directory / f"fit_{index}.json", record, context, equation, variant=variant,
                metadata={
                    "method": estimator,
                    "observation_model": assumptions,
                    "options": options,
                    "solver": solver,
                    **({"target_support": target_support} if target_support is not None else {}),
                    **({"response_fit": response_fit} if response_fit is not None else {}),
                    "meaning": "named estimator variant, not native search, posterior update, or source mutation",
                },
            )
            artifacts.append(str(path))
        write_json(directory / "fits.json", {"artifacts": artifacts, "estimator": estimator})
        return directory
