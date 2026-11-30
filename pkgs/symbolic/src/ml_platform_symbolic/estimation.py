"""Explicit Train estimators. Search, comparison and reporting never call these implicitly."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .data import (
    digest, independent_group_column, load_prepared_run, new_directory, observation_access, observation_cohort,
    overlapping_observations, prepared_cohorts, read_json, validate_observation_cohort, value_digest, write_json,
)
from .expressions import evaluate, inspect_equation
from .fitting import affine_combinations, fit_affine_equation, fit_coefficients, fit_constraints
from .parameters import (
    free_parameter_bounds,
    free_parameter_names,
    normalization_groups,
    validate_coefficient_values,
    with_parameters,
)
from .units import convert_width


FIT_SCHEMA = 7


def _fit_condition_metadata(record, context):
    from .formula import coefficient_condition_metadata

    metadata = coefficient_condition_metadata(
        record, {"constraint_application": deepcopy(context["constraint_application"])}
        if "constraint_application" in context else {},
    )
    return {key: metadata[key] for key in (
        "declared_response_premise", "constraint_application", "inherited_constraint_applications", "requirements",
    ) if key in metadata}


def _validate_fit_response(item):
    if not isinstance(item.get("condition_metadata"), dict) or not isinstance(item.get("source_conditions"), dict):
        raise ValueError("Derived fit lacks its frozen coefficient declarations")
    if set(item["source_conditions"]) - {"source_constraints"}:
        raise ValueError("Derived fit contains unrecognized source conditions")
    saved = item.get("fit_response")
    if not isinstance(saved, dict) or set(saved) != {"compiled", "enforcement", "sha256", "checks"}:
        raise ValueError("Derived fit lacks its resolved response conditions")
    compiled, enforcement = saved["compiled"], saved["enforcement"]
    if value_digest([compiled, enforcement]) != saved["sha256"]:
        raise ValueError("Derived fit response condition identity changed")
    premise = item["condition_metadata"].get("declared_response_premise")
    if premise and _response_requested(_source_limits(premise)):
        if enforcement != "hard" or not compiled or compiled.get("source_premise_sha256") != value_digest(premise):
            raise ValueError("Derived fit lost its original hard response conditions")
    require_fit_feasible(item["equation"], item["variables"], compiled, enforcement)
    if saved["checks"] != fit_response_checks(item["equation"], item["variables"], compiled, enforcement):
        raise ValueError("Derived fit finite response outcomes differ from their frozen equation and conditions")


def fit_binding(context, *, provenance=None):
    """Frozen training problem, independent of its directory and metadata paths."""
    from .problem import requirement_reference

    if provenance is None:
        provenance = read_json(context["prepared"]["run"])
    binding = {
        "train_sha256": provenance["partition_hashes"]["train"],
        "variables": provenance["variables"],
        "target": provenance["target"],
        "unit_coordinates": provenance.get("unit_coordinates"),
        "input_geometry": provenance.get("input_geometry"),
        "requirements_ref": requirement_reference(provenance),
    }
    observation = context.get("observation_model") or provenance["config"].get("observation_model") or {}
    if provenance["config"].get("fit_risk") == "equal_groups":
        binding["fit_risk"] = {"aggregation": "equal_groups", "group_column": provenance["config"]["split"]["group_column"],
                               "observation_index_sha256": provenance["observation_index"]["sha256"]}
    if (observation.get("errors") or {}).get("kind") == "gaussian_eiv":
        binding["observation_model"] = observation
    return binding


def coefficient_inference(plan, provenance, records, *, source_sha256):
    """Bind the structural selection history before using observations for inference."""
    if plan.get("purpose") != "parameter_interpretation":
        return None
    declaration = plan.get("coefficient_inference")
    basis = declaration["basis"] if declaration else "unspecified"
    level = float((declaration or {}).get("compatibility_level", .95))
    result = {"basis": basis, "status": "unverified", "rationale": None if declaration is None else declaration["reason"],
              "compatibility_level": level}

    def unverified(reason):
        return {**result, "reason": reason}

    if declaration is None:
        return unverified("A fixed-structure inference design was not declared before using the observations")
    if len(records) != 1 or records[0]["kind"] != "explicit":
        return unverified("Coefficient inference requires one frozen explicit equation")
    record = records[0]
    if not plan.get("quantity_tolerances"):
        return unverified("No quantity and inferential use criterion were frozen before fitting")
    if basis == "prespecified" and set(plan["sources"][0]) != {"manual"}:
        return unverified("Prespecified inference requires one authored equation; use independent observations for a received equation")

    cohort = observation_cohort(provenance, "train")
    result["train_cohort_sha256"] = value_digest(cohort)
    if basis == "independent":
        if source_sha256 is None:
            return unverified("Independent inference requires a frozen Prediction as the single Study source")
        inherited = record.get("origin", {}).get("observation_use", [])
        if not any(previous["partition"] == "train" for previous in inherited) or not any(
            previous["partition"] == "selection" for previous in inherited
        ):
            return unverified("The received equation must carry its source Train and Selection observation identities")
        result["source_sha256"] = source_sha256
        if cohort["identity"] is None or any(previous.get("identity") != cohort["identity"] for previous in inherited):
            return unverified("The source and inference cohorts require the same stable observation namespace and row/group/site meanings")
        if any(any(overlapping_observations(cohort, previous).values()) for previous in inherited):
            return unverified("The inference cohort overlaps source observations, groups or sites, or their identity is unresolved")

    design = value_digest({
        "basis": basis,
        "compatibility_level": level,
        "source_sha256": source_sha256,
        "equation": record["equation"],
        "train": result["train_cohort_sha256"],
        "fit": fit_binding(provenance["config"], provenance=provenance),
        "observation_model": provenance["config"].get("observation_model"),
        "fit_risk": provenance["config"].get("fit_risk"),
        "plan": {key: plan.get(key) for key in (
            "parameter_target", "quantity_tolerances", "execution_views", "additional_constraints", "required_answers",
        )},
    })
    result["design_sha256"] = design
    binding = {"coefficient_inference_sha256": design}
    access = observation_access(cohort, reserve=True, binding=binding, inspect_prior=True)
    if access["reservation"] is None:
        return unverified("The observation history could not reserve the inference cohort")
    if any(previous.get("binding") != binding for previous in access["prior_use"]):
        return unverified("The inference cohort was already examined under a different or unspecified design")
    return {**result, "status": "eligible", "reason": None}


def _validate_fit_observations(item):
    """Keep a named fit's frozen observation meaning independent of live paths."""
    from .equation_evaluation.api import _validate_observation_context

    saved = item.get("observation_context")
    _validate_observation_context(saved)
    if any(item.get(name) != saved[name] for name in ("data_sha256", "split_sha256", "prepared_sha256")):
        raise ValueError("Derived fit observation context differs from its data/split/prepared identity")
    validate_fit_observation_use(item.get("observation_use"), saved, item["target"]["column"])
    return saved


def validate_fit_observation_use(cohorts, saved, target):
    if not isinstance(cohorts, list) or not cohorts:
        raise ValueError("Derived fit lost its observation lineage")
    try:
        for cohort in cohorts:
            validate_observation_cohort(cohort)
    except ValueError as exc:
        raise ValueError("Derived fit has invalid observation lineage") from exc
    independent_group = independent_group_column({"split": saved["split_definition"],
                                                  "observation_model": saved["observation_model"]})
    used_train = {"partition": "train", "data_sha256": saved["data_sha256"], "split_sha256": saved["split_sha256"],
                  "identity": saved["observation_identity"], "group_column": independent_group,
                  "target": target}
    if not any(all(cohort[name] == value for name, value in used_train.items()) and cohort["sample_ids"]
               for cohort in cohorts):
        raise ValueError("Derived fit lost its actual Train observation lineage")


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
    if item.get("fit_schema_version") != FIT_SCHEMA or item.get("fit_role") != "train":
        raise ValueError(
            "Unsupported derived fit schema or missing frozen Train/coordinate evidence"
        )
    observations = _validate_fit_observations(item)
    if item.get("fit_binding") != binding:
        raise ValueError("Derived fit needs the same prepared Train, coordinates and requirements")
    validate_coefficient_values(item["equation"])
    _validate_fit_response(item)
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
    if "eiv" in item:
        from .eiv import validate_eiv_fit

        validate_eiv_fit(item, observations)
    return item


def fit_observation_use(record, context):
    """All Train observations used by a fit plus the parent's saved lineage."""
    prepared = context["prepared"]["run"]
    if digest(prepared) != context["prepared_sha256"]:
        raise ValueError("Prepared fitting context changed")
    inherited = record.get("origin", {}).get("observation_use", [])
    train = prepared_cohorts(load_prepared_run(prepared)[1], ("train",))
    return list({value_digest(cohort): cohort for cohort in [*inherited, *train]}.values())


def write_fit(path, record, context, equation, *, variant, metadata=None, response=(None, "none")):
    """One data-only writer for named Train fits and their authoritative coordinates."""
    from .coordinates import prediction_schema

    schema = prediction_schema(record)
    variables, target = schema["variables"], schema["target"]
    inspect_equation(equation, variables)
    coefficient_validation = validate_coefficient_values(equation)
    observation_use = fit_observation_use(record, context)
    compiled, enforcement = response
    item = {
        **(metadata or {}),
        "kind": "derived_equation", "fit_schema_version": FIT_SCHEMA, "variant": variant,
        "equation": equation, "variables": variables, "target": target,
        "input_geometry": schema.get("input_geometry"),
        "execution_domain": schema.get("execution_domain"),
        "public_units": schema.get("public_units", {}),
        "unit_coordinates": schema.get("unit_coordinates"),
        "parent": {
            "id": record["id"], "equation_sha256": value_digest(record["equation"]),
            "study_sha256": context["study_sha256"], "subject": record.get("subject"),
        },
        "data_sha256": context["data_sha256"], "split_sha256": context["split_sha256"],
        "prepared_sha256": context["prepared_sha256"], "fit_binding": fit_binding(context),
        "observation_context": deepcopy(context["observation_context"]),
        "observation_use": observation_use,
        "fit_role": "train",
        "condition_metadata": _fit_condition_metadata(record, context),
        "source_conditions": {key: deepcopy(record[key]) for key in ("source_constraints",) if key in record},
        "fit_response": {"compiled": compiled, "enforcement": enforcement, "sha256": value_digest([compiled, enforcement]),
                         "checks": fit_response_checks(equation, variables, compiled, enforcement)},
        "coefficient_validation": coefficient_validation,
        "fit_source_sha256": {
            name: digest(Path(__file__).with_name(name))
            for name in ("estimation.py", "fitting.py", "parameters.py", "eiv.py")
        },
    }
    if "prediction_record" in item:
        fitted = item["prediction_record"]
        item["prediction_record"] = {**fitted, "origin": {**fitted.get("origin", {}), "observation_use": observation_use}}
    _validate_fit_observations(item)
    _validate_fit_response(item)
    return write_json(path, item)



def fit_family_preserved(original, fitted):
    """Check that the fit changed only the original free coefficient values."""
    from .expression_graph import expanded_equation

    for equation in (original, expanded_equation(original)):
        names = free_parameter_names(equation)
        if all(name in fitted["parameters"] for name in names):
            values = [fitted["parameters"][name]["value"] for name in names]
            if with_parameters(equation, names, values) == fitted:
                return True
    return False


def fit_prediction_record(parent, path, *, artifact_reference=None):
    """Freeze one named, verified Train fit as a separate executable subject."""
    from .coordinates import prediction_schema
    from .execution_views import bind_view, verify_subject
    from .formula import coefficient_condition_metadata

    verify_subject(parent)
    path = Path(path)
    item, checksum = read_json(path), digest(path)
    schema = prediction_schema(parent)
    expected_parent = {"id": parent["id"], "equation_sha256": value_digest(parent["equation"]),
                       "subject": parent.get("subject")}
    validation = item.get("inference_validation", {})
    if (item.get("kind") != "derived_equation" or item.get("fit_schema_version") != FIT_SCHEMA or item.get("fit_role") != "train"
            or any(item.get("parent", {}).get(key) != value for key, value in expected_parent.items())
            or validation.get("status") != "verified" or validation.get("fit_feasible") is not True
            or not validation.get("binding_sha256")):
        raise ValueError("Named fitted subject lacks its verified Train fit and exact parent binding")
    _validate_fit_observations(item)
    _validate_fit_response(item)
    if (item["condition_metadata"].get("declared_response_premise")
            != coefficient_condition_metadata(parent).get("declared_response_premise")):
        raise ValueError("Named fitted subject changed its parent's original coefficient premise")
    if (item.get("variables") != schema["variables"] or item.get("target") != schema["target"]
            or item.get("input_geometry") != schema.get("input_geometry")
            or item.get("execution_domain") != schema.get("execution_domain")
            or item.get("public_units") != schema.get("public_units", {})
            or item.get("unit_coordinates") != schema.get("unit_coordinates")):
        raise ValueError("Named fitted subject changed its parent's frozen coordinates")
    equation = item["equation"]
    validate_coefficient_values(equation)
    if not fit_family_preserved(parent["equation"], equation):
        raise ValueError("Named fitted subject changed its source structure, guards or coefficient feasible declarations")
    if "eiv" in item:
        from .eiv import validate_eiv_fit

        validate_eiv_fit(item, item["observation_context"])
    observation_use = item["observation_use"]
    if any(cohort not in observation_use for cohort in parent.get("origin", {}).get("observation_use", [])):
        raise ValueError("Named fitted subject lost observation lineage from its parent")
    from .execution_views import fitted_record

    record = fitted_record(parent, id=parent["id"] + "/fit/" + checksum[:12],
              candidate_id=parent["id"], variant=item["variant"], equation=equation,
              native_check={"passed": None, "kind": "named Train point fit; parent native parity does not apply"},
              origin={"kind": "derived_fit", "parent": item["parent"],
                         "fit_artifact": str(path) if artifact_reference is None else artifact_reference,
                         "fit_sha256": checksum, "fit_role": "train", "variant": item["variant"],
                         "fit_response": deepcopy(item["fit_response"]),
                         "inference_validation": deepcopy(validation),
                         "observation_use": observation_use,
                         "metadata": item["condition_metadata"]})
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


def _source_limits(premise):
    return {"probes": premise["points"], "response_bounds": premise["bounds"], "response_checks": premise["checks"],
            **{key: premise[key] for key in ("exact_probes", "exact_response_bounds", "exact_target_domain") if key in premise}}


def _response_requested(limits):
    from .response_search import requested_response_constraints

    return bool(requested_response_constraints(limits))


def _merge_hard_response(left, right):
    points, exact_points, terms, lookup, seen = [], [], [], {}, {}
    for compiled, stage in ((left, "source_coefficient_premise"), (right, "study_coefficient_requirement")):
        if compiled is None:
            continue
        coordinates = []
        for point, exact in zip(compiled["points"], compiled["exact_points"], strict=True):
            if (not isinstance(exact, list) or len(point) != len(exact)
                    or any(not isinstance(value, str) for value in exact)):
                raise ValueError("Compiled response requires one exact reading per working coordinate")
            coordinates.append((tuple(point), tuple(exact)))
        for term in compiled["terms"]:
            indices = []
            for index in term["indices"]:
                key = coordinates[index]
                if key not in lookup:
                    lookup[key] = len(points)
                    points.append(list(key[0]))
                    exact_points.append(list(key[1]))
                indices.append(lookup[key])
            row = {**term, "indices": indices}
            identity = value_digest({key: value for key, value in row.items() if key not in {"name", "role", "scale"}})
            if identity in seen:
                if stage not in seen[identity]["origins"]:
                    seen[identity]["origins"].append(stage)
            else:
                row["origins"] = [stage]
                seen[identity] = row
                terms.append(row)
    return {"points": points, "exact_points": exact_points, "terms": terms, "data_scale": left["data_scale"]}


def fit_soft_residuals(compiled, enforcement, variables):
    from .response_search import response_residuals

    soft = fit_soft_response(compiled, enforcement)
    if soft is None:
        return None
    points = np.asarray(soft["points"])
    return lambda equation: response_residuals(evaluate(equation, points, variables), soft,
                                               equation=equation, variables=variables)


def fit_soft_response(compiled, enforcement):
    if compiled is not None:
        soft = compiled if enforcement == "soft" else compiled.get("soft_response")
        if soft is not None and soft["terms"]:
            return soft
    return None


def fit_response_checks(equation, variables, compiled, enforcement):
    from .response_search import response_feasible

    if compiled is None:
        return {}
    scopes = {enforcement: compiled, **({"soft": compiled["soft_response"]} if "soft_response" in compiled else {}),
              **({"filter": compiled["post_response"]} if "post_response" in compiled else {})}
    return {intent: response_feasible(evaluate(equation, np.asarray(scope["points"]), variables), scope,
                                      equation=equation, variables=variables, hard=intent != "soft")
            for intent, scope in scopes.items() if scope["terms"]}


def require_fit_feasible(equation, variables, compiled, enforcement):
    from .domains import within_bounds
    from .response_search import response_feasible

    if compiled is None:
        return
    if enforcement == "hard" and compiled["terms"] and not response_feasible(
        evaluate(equation, np.asarray(compiled["points"]), variables), compiled,
        equation=equation, variables=variables,
    ):
        raise ValueError("Fit violates required conditions on response; original bounds unchanged")
    support = compiled.get("target_support")
    if support and not within_bounds(
        evaluate(equation, np.asarray(support["points"]), variables), support["bounds"],
    ).all():
        raise ValueError("Fit violates target support; no post-fit clipping or rows removed")


def response_point_dependencies(equation, variables, point, free):
    """Specialize one Float response without rearranging operations.

    Return a finite constant, an exactly scaled coefficient, or the remaining
    dependencies. The original expression and guards still determine validity.
    """
    from .parameters import _parameter_root

    coordinates = dict(zip((item["id"] for item in variables), point, strict=True))
    parameters, cache = equation["parameters"], {}

    def dependencies(value):
        if isinstance(value, tuple):
            return frozenset([value[0]])
        return value if isinstance(value, frozenset) else frozenset()

    def operation(op, *args):
        if all(isinstance(arg, float) for arg in args):
            tree = {"op": op, "args": [{"const": arg} for arg in args]}
            if not np.isfinite(args).all():
                return float("nan")
            constant = {"schema_version": 3, "ast": tree, "parameters": {}}
            return float(evaluate(constant, np.empty((1, 0)), [])[0])
        if op == "neg" and isinstance(args[0], tuple):
            name, factor = args[0]
            return name, -factor
        if len(args) == 2:
            left, right = args
            if (op == "add" and left == 0.) or (op == "mul" and left == 1.):
                return right
            if (op in ("add", "sub") and right == 0.) or (op in ("mul", "div") and right == 1.):
                return left
            if op == "mul" and isinstance(right, tuple):
                left, right = right, left
            if isinstance(left, tuple) and isinstance(right, float):
                name, factor = left
                if op == "mul" and right == 0. and abs(factor) == 1.:
                    return 0.
                if ((op == "mul" and np.isfinite(right) and abs(right) >= 1. and np.frexp(right)[0] in (-.5, .5))
                        or (op == "div" and right == -1.)):
                    product = factor * right
                    if np.isfinite(product):
                        return name, product
            if op == "sub" and left == 0. and isinstance(right, tuple):
                return right[0], -right[1]
        return frozenset().union(*(dependencies(arg) for arg in args))

    def visit(node):
        if "ref" in node:
            name = node["ref"]
            if name not in cache:
                cache[name] = visit(equation["definitions"][name])
            return cache[name]
        if "var" in node:
            return float(coordinates[node["var"]])
        if "const" in node:
            return float(node["const"])
        if "param" in node:
            name = _parameter_root(parameters, node["param"])
            return (name, 1.) if name in free else float(parameters[name]["value"])
        args = [visit(child) for child in node["args"]]
        if "poly" not in node:
            return operation(node["op"], *args)
        total = None
        for term in node["poly"]:
            value = visit(term["coefficient"])
            for index, power in term["powers"]:
                for _ in range(power):
                    value = operation("mul", value, args[index])
            total = value if total is None else operation("add", total, value)
        return total

    relation = visit(equation["ast"])
    return dependencies(relation), relation if isinstance(relation, tuple) else None


def _exact_response_pins(equation, variables, compiled):
    """Eliminate a hard point equality only when its finite preimage is unique."""
    free = free_parameter_names(equation)
    bounds = dict(zip(free, free_parameter_bounds(equation, free), strict=True))
    pinned, resolved = {}, []
    for index, term in enumerate(compiled["terms"]):
        if term.get("coefficients") != [1.] or term["lower"] is None or term["lower"] != term["upper"]:
            continue
        point = compiled["points"][term["indices"][0]]
        _, relation = response_point_dependencies(equation, variables, point, free)
        if relation is None:
            continue
        name, factor = relation
        numeric = term["lower"] / factor
        if numeric * factor != term["lower"]:
            continue
        lo, hi = bounds[name]
        if (lo is not None and numeric < lo) or (hi is not None and numeric > hi) or pinned.get(name, numeric) != numeric:
            raise ValueError(f"Contradictory hard response conditions for coefficient {name!r} and its declared bounds")
        pinned[name] = numeric
        resolved.append(index)
    if pinned:
        compiled.update(pinned_parameters=pinned, pinned_terms=resolved)


def compile_fit_response(record, context, arrays, variables, target, *, latent_rows=False, support_observations=True):
    """Resolve source family conditions and the current Study in their own scopes."""
    from .coordinates import check_source_coordinates, prediction_schema
    from .formula import coefficient_condition_metadata
    from .response_search import compile_response_constraints, response_bounds

    current, enforcement = _compile_study_response(
        record, context, arrays, variables, target, latent_rows=latent_rows, support_observations=support_observations,
    )
    premise = coefficient_condition_metadata(record).get("declared_response_premise")
    if premise is None or not _response_requested(_source_limits(premise)):
        if current is not None and enforcement == "hard":
            response_bounds(current)
            _exact_response_pins(record["equation"], variables, current)
        return current, enforcement
    if premise["mode"] != "search" or premise["enforcement"] != "hard" or premise.get("coordinates") != "working":
        raise ValueError("The inherited coefficient response premise needs hard intent and frozen canonical coordinates")
    source = premise.get("schema")
    if not isinstance(source, dict):
        raise ValueError("Inherited hard response conditions lack their original coordinate scope")
    check_source_coordinates(source, prediction_schema(record))
    source_variables, domain = source["variables"], source.get("execution_domain")
    inherited = compile_response_constraints(SimpleNamespace(
        X=arrays["train_X"], y=arrays["train_y"], variables=source_variables,
        target=source["target"], limits=_source_limits(premise), domain=domain,
        input_geometry=source.get("input_geometry"),
    ))
    if not inherited["terms"]:
        raise ValueError("Inherited hard response conditions need named points or comparisons inside their original domain")
    compiled = _merge_hard_response(inherited, current if enforcement == "hard" else None)
    compiled["source_premise_sha256"] = value_digest(premise)
    if current and "target_support" in current:
        compiled["target_support"] = current["target_support"]
    if current and enforcement in ("soft", "filter"):
        compiled["soft_response" if enforcement == "soft" else "post_response"] = {
            key: current[key] for key in ("points", "exact_points", "terms", "data_scale", "target_domain")
        }
    response_bounds(compiled)
    _exact_response_pins(record["equation"], variables, compiled)
    return compiled, "hard"


def _compile_study_response(record, context, arrays, variables, target, *, latent_rows, support_observations):
    from .coordinates import authored_response_batches, authored_response_membership, input_membership, prediction_schema
    from .domains import validation_constraints
    from .hypotheses import observed_input_valid
    from .problem import constraint_limits, working_limits
    from .response_search import compile_response_constraints, response_intent, response_stencil

    cfg = context["config"]
    requirements = context["requirements"]
    constraints = working_limits(requirements, context)
    enforcement = response_intent(constraints, requirements["required_responses"]["mode"])
    requested = _response_requested(constraints)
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
    limits = constraints
    if requested and schema.get("input_geometry") != context.get("input_geometry"):
        authored, supplied = authored_response_batches(constraint_limits(requirements["declaration"]), context)
        columns = [variable["column"] for variable in variables]
        probes = np.asarray([[point[column] for column in columns] for point in limits.get("probes", [])], dtype=float)
        batches = [(authored["probes"], probes)] if len(probes) else []
        for check, readings in zip(limits.get("response_checks", []), authored["response_checks"], strict=True):
            stencil, _ = response_stencil(variables, check)
            batches.extend(zip(readings, stencil, strict=True))
        if any(not authored_response_membership(readings, working, context, schema, supplied).all()
               for readings, working in batches):
            raise ValueError("A Study response point is outside this candidate's original applicability")
    if "train_input_text" in arrays:
        from .data import observation_columns

        admitted = observed_input_valid(schema, X, arrays["train_source_X"], arrays["train_input_text"],
                                        units=observation_columns(context)["input_units"])
        validity = arrays.get("train_input_observation_valid")
        if validity is not None:
            admitted &= validity
    else:
        admitted = input_membership(X, schema)
    if latent_rows:
        # Measured rows contribute to the scale and likelihood even outside
        # latent support. Only source-admissible coordinates seed fixed probes.
        if requested and np.any(admitted):
            limits = validation_constraints({**cfg, "constraints": limits}, variables, target, X[admitted],
                                            domain=domain, observed_train=True)
    else:
        if not admitted.all():
            raise ValueError("Source domain excludes Train observations; no rows dropped")
        if support_observations:
            limits = validation_constraints({**cfg, "constraints": limits}, variables, target, X, domain=domain,
                                            observed_train=True)
    # Target support is always hard. Do not fold it into soft response terms.
    compiled = compile_response_constraints(SimpleNamespace(
        X=X, y=y, variables=variables, target={**target, "domain": None},
        limits={**limits, "exact_target_domain": [None, None]}, domain=domain,
        input_geometry=schema.get("input_geometry"),
    ))
    points = np.asarray(compiled["points"], dtype=float).reshape(-1, len(variables))
    if requested and (not len(points) or not compiled["terms"]):
        raise ValueError("Response fitting needs named bounds or comparisons inside the source domain")
    if support != [None, None] and (not latent_rows or len(points)):
        all_points = points if latent_rows or not support_observations else np.concatenate([X, points])
        compiled["target_support"] = {
            "points": [list(row) for row in dict.fromkeys(map(tuple, all_points))],
            "bounds": support,
        }
    return compiled, enforcement


def fit_response_on_rows(compiled, rows):
    """Apply target support to these observation rows and the frozen probes."""
    if compiled is None or "target_support" not in compiled:
        return compiled
    support = compiled["target_support"]
    points = dict.fromkeys(tuple(row) for group in (rows, support["points"]) for row in group)
    return {**compiled, "target_support": {"bounds": support["bounds"], "points": [list(row) for row in points]}}


def _response_fit_evidence(equation, variables, compiled, enforcement, *, optimized):
    return {
        "enforcement": enforcement,
        "stage": "coefficient_optimization" if optimized else "after_fit",
        "finite_point_feasible": fit_response_checks(equation, variables, compiled, enforcement).get(enforcement, True),
        "points": len(compiled["points"]), "terms": len(compiled["terms"]), "compiled_sha256": value_digest(compiled),
    }


def fit_hypotheses(study_dir, *, run_dir, ids, estimator="least_squares", options=None):
    """Create named immutable fit variants, using Train only; never update native particles."""
    from .equation_evaluation.api import _observation_context, open_study_evidence

    with open_study_evidence(study_dir, verify_sources=True) as (context, records, _, arrays):
        context = {**context, "study_sha256": digest(Path(study_dir) / "study.json"),
                   "observation_context": _observation_context(context, arrays)}
        return _fit_hypotheses(context, records, arrays, run_dir, ids, estimator, options)


def _fit_hypotheses(context, records, arrays, run_dir, ids, estimator, options):
    from .coordinates import prediction_schema
    from .units import unit_policy

    known = {r["id"]: r for r in records}
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= known.keys():
        raise ValueError("Fit requires explicit IDs from this immutable study")
    if estimator not in {"least_squares", "linear_deming", "eiv"}:
        raise ValueError("Unsupported estimator; no automatic fallback")
    fit_risk = context["config"].get("fit_risk", "rows")
    if fit_risk == "equal_groups" and estimator != "least_squares":
        raise ValueError("Only least_squares supports the declared fit_risk=equal_groups for explicit fit")
    weights = None
    if fit_risk == "equal_groups":
        from .metrics import comparison_weights

        weights = comparison_weights({"aggregation": fit_risk}, arrays["train_groups"], len(arrays["train_y"]))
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
        if estimator == "eiv":
            from .equation_evaluation.api import _fit_observations

            original = _fit_observations(context, arrays)
        for index, name in enumerate(ids):
            record = known[name]
            if record["kind"] != "explicit" or (estimator != "eiv" and not free_parameter_names(record["equation"], require_origin=True)):
                raise ValueError("Point fitting requires an explicit equation with audited free parameters")
            if estimator == "eiv":
                from .eiv import saved_fit, solve_eiv

                solution = solve_eiv(record, context, arrays, options=options)
                evidence = saved_fit(solution)
                path = write_fit(directory / f"fit_{index}.json", record, context, solution["equation"],
                                 variant="train_eiv_fit",
                                 response=(solution["real_problem"]["response"], solution["real_problem"]["response_enforcement"]),
                                 metadata={
                                     "method": estimator, "observation_model": context["observation_model"],
                                     "prediction_record": solution["prediction_record"],
                                     "solver": solution["solver"], "eiv": evidence, "options": options,
                                     "meaning": solution["meaning"], "fit_observations": original,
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
                soft = fit_soft_residuals(compiled, enforcement, variables)
                source = record["equation"]
                reduction = affine_combinations(source, response=(compiled, enforcement))
                if reduction is not None:
                    equation = fit_affine_equation(source, reduction, arrays["train_X"], arrays["train_y"], variables,
                                                   weights=weights, diagnostics=solver, require_full_rank=False)
                else:
                    equation = fit_coefficients(
                        source, arrays["train_X"], arrays["train_y"], variables,
                        diagnostics=solver, constraints=fit_constraints(compiled, enforcement, variables, use_pins=True),
                        data_scale=compiled["data_scale"] if compiled else None, extra_residuals=soft, weights=weights,
                        fixed_values=compiled.get("pinned_parameters") if compiled else None,
                    )
                variant = {"hard": "train_response_fit", "soft": "train_soft_response_fit"}.get(
                    enforcement, "train_point_fit"
                )
                assumptions = {
                    "family": "least_squares",
                    "fit_risk": fit_risk,
                    "estimation_target": "best fixed-observed-X squared-error approximation; not latent physical coefficients with input error",
                    "objective": "normalized mean squared prediction error plus shared mean squared response violations"
                    if soft is not None else "squared prediction error on every frozen Train row",
                }
            else:
                if enforcement == "hard":
                    raise NotImplementedError("Closed-form Deming does not optimize hard response conditions, including inherited coefficient premises")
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
                response_fit = _response_fit_evidence(
                    equation, variables, compiled, enforcement,
                    optimized=estimator == "least_squares" and enforcement != "filter",
                )
                if enforcement == "hard":
                    if not response_fit["finite_point_feasible"]:
                        raise ValueError("Fit violates required response conditions; original bounds unchanged")
                    response_fit["source_point_feasible"] = fit_response_checks(
                        record["equation"], variables, compiled, enforcement,
                    )["hard"]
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
                directory / f"fit_{index}.json", record, context, equation, variant=variant, response=(compiled, enforcement),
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
