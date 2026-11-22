"""Small semantic results consumed by criteria, independent of analysis library.

Raw native profiles stay in their evaluator artifact. A validated conditional
interval is not a predictive interval or evidence of structural correctness.
"""

import math
from copy import deepcopy

from .data import value_digest
from .units import EVIDENCE_COORDINATE_POLICY, apply_coordinate, dimension_record, unit_spec

QUESTION_SCHEMA_VERSION = 3


def _scan_range(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or not all(type(v) in (int, float) and math.isfinite(v) for v in value) or value[0] >= value[1]):
        raise ValueError("Quantity scan range must be finite and ordered")
    return list(value)


def _scope(value):
    value = {"extent": "full_parameter_domain"} if value is None else deepcopy(value)
    if not isinstance(value, dict) or set(value) != {"extent"} or value["extent"] not in {
        "full_parameter_domain", "local_numerical",
    }:
        raise ValueError("Interval scope declares full_parameter_domain or local_numerical extent")
    return value


def _canonical_sigma(value, unit):
    """A positive error width stays nonzero and finite in canonical coordinates."""
    if (unit is None or isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError("Observation error needs positive finite sigma and a known unit")
    return apply_coordinate(value, abs(unit.scale))


def conditional_request(definition, *, confidence_level, observation_model, scope=None):
    """Frozen meaning of a conditional interval, independent of its library.

    Budgets/scan ranges are not quantity definitions. Known Gaussian sigma is
    canonicalized as a difference, never an absolute-coordinate value.
    """
    if not isinstance(definition, dict) or not definition or not 0 < confidence_level < 1:
        raise ValueError("Interval request needs an explicit quantity definition and confidence in(0,1)")
    noise = deepcopy(observation_model)
    if not isinstance(noise, dict) or not noise.get("family"):
        raise ValueError("Interval request needs explicit observation/noise assumptions")
    if noise["family"] == "iid_gaussian_known_sigma":
        spec = unit_spec(noise.get("unit"))
        sigma = _canonical_sigma(noise.get("sigma"), spec)
        noise = {
            "family": noise["family"],
            "sigma_canonical": sigma,
            "dimensions": dimension_record(spec),
            "angle": str(spec.angle),
            "cycle": str(spec.cycle),
            "conditioning": "fixed_observed_X",
            "independent_unit": "row",
            "data_role": "train",
        }
    elif noise["family"] == "linear_deming_known_sigma":
        x_unit, y_unit = unit_spec(noise.get("input_unit")), unit_spec(noise.get("unit"))
        sx, sy = _canonical_sigma(noise.get("sigma_x"), x_unit), _canonical_sigma(noise.get("sigma_y"), y_unit)
        noise = {
            "family": noise["family"], "feature": noise["feature"],
            "slope": noise["slope"], "intercept": noise["intercept"],
            "sigma_x_canonical": sx,
            "sigma_y_canonical": sy,
            "input_dimensions": dimension_record(x_unit), "target_dimensions": dimension_record(y_unit),
            "input_angle": str(x_unit.angle), "input_cycle": str(x_unit.cycle),
            "target_angle": str(y_unit.angle), "target_cycle": str(y_unit.cycle),
            "conditioning": "fixed_latent_design_profiled", "independent_unit": "row", "data_role": "train",
        }
    scope = _scope(scope)
    return {"definition": deepcopy(definition), "confidence_level": float(confidence_level),
            "observation_model": noise, "scope": scope}


def declared_questions(questions):
    """Freeze question meanings before any evaluator is selected or executed."""
    if not isinstance(questions, dict):
        raise ValueError("Study questions must map unique IDs to declared quantities")
    result = deepcopy(questions)
    for name, question in result.items():
        if (not isinstance(name, str) or not name.strip() or not isinstance(question, dict)
                or not {"unit", "request"} <= question.keys()
                or set(question) - {"unit", "coordinate_role", "request", "label", "description"}):
            raise ValueError("Each Study question needs unit and a frozen request")
        request = question["request"]
        if (not isinstance(request, dict) or set(request) != {"definition", "confidence_level", "observation_model", "scope"}
                or type(request["confidence_level"]) not in (int, float)
                or not math.isfinite(request["confidence_level"]) or not 0 < request["confidence_level"] < 1
                or not isinstance(request["scope"], dict)
                or question_signature({"request": request}) is None):
            raise ValueError("Question request must fix definition, confidence, observation model and scope")
        definition = request["definition"]
        if (not isinstance(definition, dict) or ("expression" in definition) == ("prediction_at" in definition)
                or set(definition) - {"expression", "prediction_at", "input_units"}):
            raise ValueError("Question definition is one expression or one public prediction_at point")
        if "expression" in definition and (not isinstance(definition["expression"], str) or not definition["expression"].strip()):
            raise ValueError("Question expression must be nonempty")
        if "expression" in definition and "input_units" in definition:
            raise ValueError("Coefficient expressions do not declare input coordinates")
        if "prediction_at" in definition and not isinstance(definition["prediction_at"], dict):
            raise ValueError("Question prediction_at must map public columns to fixed values")
        if question.get("coordinate_role") not in {None, "value", "difference"}:
            raise ValueError("Question coordinate_role is value or difference")
        if question["unit"] is not None and (not isinstance(question["unit"], str) or not question["unit"].strip()):
            raise ValueError("Question unit is an explicit label or null for unknown")
        noise = request["observation_model"]
        fields = {"iid_gaussian_known_sigma": ("sigma_canonical",),
                  "linear_deming_known_sigma": ("sigma_x_canonical", "sigma_y_canonical")}
        if not isinstance(noise, dict) or not isinstance(noise.get("family"), str) or noise["family"] not in fields or any(
                type(noise.get(key)) not in (int, float) or not math.isfinite(noise[key]) or noise[key] <= 0
                for key in fields[noise["family"]]):
            raise ValueError("Question needs positive finite canonical known error widths")
    return result


def precision_requirements(context):
    """Project fixed questions and use criteria."""
    requirements = context.get("quantity_tolerances", {})
    return {name: {**context["questions"][name], **criterion} for name, criterion in requirements.items()}


def resolve_quantities(context, options, *, parameters=None):
    """Select fixed Study questions and numerical scan settings, never redefine their meaning."""
    quantities = options.get("quantities", [])
    if not isinstance(quantities, list) or not quantities:
        raise ValueError("Select declared Study questions with quantities=[{id, range}]")
    questions = context.get("questions", {})
    result, ids = [], set()
    for item in quantities:
        if not isinstance(item, dict) or set(item) - {"id", "range", "scan_tolerance", "step"}:
            raise ValueError("Evaluator quantities accept only a Study question id, range, scan_tolerance and optional curve step")
        name = item.get("id")
        if not isinstance(name, str) or name not in questions or name in ids:
            raise ValueError("Select unique declared Study question IDs")
        ids.add(name)
        declared = questions[name]
        request = declared["request"]
        quantity = {**deepcopy(declared), **deepcopy(request["definition"]), **deepcopy(item),
                    "scope": deepcopy(request["scope"]), "_required_request": deepcopy(request)}
        quantity.pop("request")
        quantity["range"] = _scan_range(item.get("range"))
        if "step" in item and (type(item["step"]) not in (int, float) or not math.isfinite(item["step"])
                               or not 0 < item["step"] <= quantity["range"][1] - quantity["range"][0]):
            raise ValueError("Curve step must be positive, finite and no larger than the quantity scan range")
        name = quantity.get("expression")
        if parameters is not None and "step" in item:
            if name not in parameters or not parameters[name].get("trainable") or parameters[name].get("tied_to") is not None:
                raise ValueError("Curve step requires a question about one independent free coefficient; no functional or fixed/shared curve substitution")
            quantity["_parameter_profile"] = name
        result.append(quantity)
    return result


def question_signature(question):
    """Shared comparison/adoption identity. Missing meaning is not equality."""
    request = question.get("request")
    if not isinstance(request, dict) or set(request) != {"definition", "confidence_level", "observation_model", "scope"}:
        return None
    if not request["definition"] or not request["observation_model"] or not 0 < request["confidence_level"] < 1:
        return None
    if "scope" in request:
        try:
            _scope(request["scope"])
        except ValueError:
            return None
    return value_digest(
        {key: question.get(key) for key in ("kind", "estimand", "unit", "coordinate_role")} | {"request": request}
    )


def same_question(left, right):
    signature = question_signature(left)
    return signature is not None and signature == question_signature(right)


def profile_questions(item, *, coordinate_policy):
    """Project verified native profiles into the shared conditional-interval questions."""
    if coordinate_policy != EVIDENCE_COORDINATE_POLICY or item.get("outcome") != "ok":
        return []
    if item.get("question_schema_version") != QUESTION_SCHEMA_VERSION:
        raise ValueError("Unsupported conditional question schema")
    questions = []
    native = item.get("native", {})
    for profile in [*native.get("quantities", []), *[p for p in native.get("profiles", []) if p.get("request")]]:
        endpoints = profile.get("accepted_endpoints", {})
        values = [endpoints.get(side) for side in ("left", "right")]
        requested_extent = (profile.get("request", {}).get("scope") or {}).get("extent")
        computed_extent = profile.get("numerical_scope", {}).get("extent")
        certified = profile.get("affine_interval", {}).get("certified_endpoints", {})
        enclosure = [certified.get(side) for side in ("left", "right")]
        enclosed = (
            profile.get("affine_interval", {}).get("rounding_enclosure", {}).get("status") == "bounded_original_float"
            and all(v is not None and math.isfinite(v) for v in enclosure)
            and enclosure[0] <= enclosure[1]
            and all(v is not None for v in values)
            and enclosure[0] <= min(values) <= max(values) <= enclosure[1]
        )
        verified = (
            item.get("inference_validation", {}).get("status") == "verified"
            and bool(item.get("inference_validation", {}).get("binding_sha256"))
            and profile.get("unit_status") == "pass"
            and profile.get("endpoint_validation", {}).get("all_verified") is True
            and all(v is not None for v in values)
            and set(profile.get("affine_interval", profile).get("retcodes", {}).values()) == {"Identifiable"}
            and requested_extent is not None and requested_extent == computed_extent
            and (computed_extent != "full_parameter_domain" or enclosed)
        )
        questions.append(
            {
                "kind": "conditional_interval",
                "estimand": item.get("estimand", "conditional_model"),
                "quantity": profile.get("quantity_id", profile["name"]),
                "definition": profile["request"]["definition"],
                "quantity_binding": profile.get("quantity_binding"),
                "label": profile.get("label"),
                "request": profile.get("request"),
                "unit": profile.get("unit"),
                "coordinate_role": profile.get("coordinate_role"),
                "status": "established" if verified else "undetermined",
                "endpoints": (enclosure if all(v is not None for v in enclosure) else values) if verified else None,
                "numerical_endpoints": values if all(v is not None for v in values) else None,
                "endpoint_error_bounds": {side: certificate.get("quantity_error_bound") for side, certificate in
                    profile.get("affine_interval", {}).get("certificates", {}).items()},
                "confidence_level": item.get("confidence_level"),
                "assumptions": item.get("meaning"),
                "fit_artifact": item.get("fit_artifact"),
                "fit_sha256": item.get("fit_sha256"),
                "inference_validation": item.get("inference_validation"),
                "endpoint_kinds": profile.get("endpoint_validation", {}).get("endpoint_kinds", {}),
                "scope": profile["numerical_scope"],
                "meaning": "conditional on the named fitted structure, noise model, bounds and Train; not source-candidate or structure uncertainty",
            }
        )
    return questions


def resolved_questions(result):
    """Read saved common results without reconstructing missing questions."""
    profile = result.get("result_kind") == "evidence.profile/v1"
    if profile and result.get("coordinate_policy") != EVIDENCE_COORDINATE_POLICY:
        raise ValueError("Unsupported conditional evidence coordinates")
    output = []
    for item in result.get("results", []):
        questions = item["questions"] if profile else item.get("questions", [])
        if profile and item["outcome"] == "ok" and item.get("question_schema_version") != QUESTION_SCHEMA_VERSION:
            raise ValueError("Unsupported conditional question schema")
        policy = ({"inference_policy_version": item["question_schema_version"]}
                  if "question_schema_version" in item else {})
        output.extend({"candidate_id": item["id"], **question, **policy} for question in questions or [])
    return output


def precision_questions(result, candidate_id, requirements, *, estimand="conditional_model"):
    """Return only saved questions that actually meet the frozen precision criteria."""
    verified = {
        item["id"] for item in result.get("results", [])
        if item.get("inference_validation", {}).get("status") == "verified"
        and item.get("inference_validation", {}).get("binding_sha256")
        and item.get("question_schema_version") == QUESTION_SCHEMA_VERSION
    }
    return [
        q for q in resolved_questions(result)
        for name, requirement in requirements.items()
        if (result.get("result_kind") != "evidence.profile/v1" or q["candidate_id"] in verified)
        and (
            q["candidate_id"] == candidate_id
            and q.get("kind") == "conditional_interval"
            and q.get("estimand") == estimand
            and q.get("status") == "established"
            and q.get("quantity") == name
            and same_question(
                q,
                {
                    "kind": "conditional_interval",
                    "estimand": estimand,
                    "unit": requirement["unit"],
                    "coordinate_role": requirement.get("coordinate_role"),
                    "request": requirement.get("request"),
                },
            )
            and q.get("endpoints") is not None
            and 0 <= q["endpoints"][1] - q["endpoints"][0] <= requirement["max_width"]
        )
    ]


def missing_precision(analyses, candidate_id, requirements, *, estimand="conditional_model"):
    """Criteria matching only. Does not evaluate, refit, or infer interval meaning."""
    supported = {
        q["quantity"] for analysis in analyses
        for q in precision_questions(analysis["result"], candidate_id, requirements, estimand=estimand)
    }
    return [f"Conditional precision/quantity definition/confidence/noise not established: {name}"
            for name in requirements if name not in supported]
