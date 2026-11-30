"""Common requirements, their source meaning, and execution projections."""

import hashlib
import json
from copy import deepcopy

_LIMITS = ("max_nodes", "max_free_parameters", "require_units", "allowed_variables", "equation_template", "search_target_domain")
_RESPONSES = {"points": "probes", "bounds": "response_bounds", "checks": "response_checks", "enforcement": "response_enforcement"}
_EXACT_RESPONSES = ("exact_probes", "exact_response_bounds", "exact_target_domain")
PROBLEM_SCHEMA_VERSION = 7


def requirement_identity(requirements):
    return hashlib.sha256(json.dumps(requirements, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _require_single_authority(config):
    if ({"constraints", "requirements"} & config.keys()
            or "operators" in config.get("search", {}) or "fixed_constants" in config.get("data", {})):
        raise ValueError(
            "Declare common requirements under requirements only. "
            "Exclude constraints, search.operators and data.fixed_constants from the configuration."
        )


def unpack_requirements(config):
    """Resolve new public input once; reject two editable sources for one request."""
    config = deepcopy(dict(config))
    requested = config.pop("requirements", {})
    _require_single_authority(config)
    allowed = {"allowed_operators", "fixed_constants", "required_responses", "unit_search", *_LIMITS}
    if not isinstance(requested, dict) or set(requested) - allowed:
        raise ValueError("Unknown common requirements; use semantic operators, fixed constants and response requests")

    if "allowed_operators" in requested:
        config.setdefault("search", {})["operators"] = deepcopy(requested["allowed_operators"])
    if "fixed_constants" in requested:
        config.setdefault("data", {})["fixed_constants"] = deepcopy(requested["fixed_constants"])
    constraints = {key: deepcopy(requested[key]) for key in (*_LIMITS, "unit_search") if key in requested}
    responses = requested.get("required_responses", {})
    if not isinstance(responses, dict) or set(responses) - {*_RESPONSES, "sampling"}:
        raise ValueError("required_responses accepts points, bounds, checks, enforcement and sampling")
    responses = dict(responses)
    # Resolve new common input once, before per-engine defaults can diverge.
    # Preparation preserves the resolved declaration with its execution projection.
    has_response = bool(responses.get("points") or responses.get("checks")) or responses.get("bounds", [None, None]) != [None, None]
    if has_response and config.get("search", {}).get("response_mode", "search") == "search":
        if responses.get("enforcement") is None:
            responses["enforcement"] = "hard"
    for key, value in responses.items():
        constraints["probe_sampling" if key == "sampling" else _RESPONSES[key]] = deepcopy(value)
    if constraints:
        config["constraints"] = constraints
    return config


def requirements_from_config(config):
    constraints = config["constraints"]
    return {
        "allowed_operators": deepcopy(config["search"]["operators"]),
        "fixed_constants": deepcopy(config["data"]["fixed_constants"]),
        **{key: deepcopy(constraints[key]) for key in _LIMITS},
        **({"unit_search": True} if constraints.get("unit_search") else {}),
        "required_responses": {"mode": config["search"]["response_mode"],
                               **{key: deepcopy(constraints[value]) for key, value in _RESPONSES.items()},
                               **{key: deepcopy(constraints[key]) for key in _EXACT_RESPONSES if key in constraints}},
    }


def declared_requirements(config):
    """Keep authored quantities before preparing a working-coordinate projection."""
    def restore(value, raw, *, generated_points=False):
        if isinstance(value, dict) and isinstance(raw, dict):
            return {key: restore(item, raw.get(key), generated_points=key == "points") for key, item in value.items()}
        if (isinstance(value, list) and isinstance(raw, list)
                and (len(value) == len(raw) or generated_points and len(value) > len(raw))):
            authored = [restore(item, declaration) for item, declaration in zip(value[:len(raw)], raw, strict=True)]
            return [*authored, *value[len(raw):]]
        if type(value) is float and isinstance(raw, str):
            return raw
        return value

    return restore(requirements_from_config(config), config.get("_declared_literals", {}).get("requirements"))


def problem_document(config):
    """Store canonical working-coordinate requirements once."""
    config = deepcopy(config)
    requirements = requirements_from_config(config)
    requirements["declaration"] = config.pop("_declared_requirements")
    config.pop("_declared_literals", None)
    del config["search"]["operators"]
    del config["search"]["response_mode"]
    del config["data"]["fixed_constants"]
    del config["constraints"]
    return bind_problem(config, requirements)


def bind_problem(config, requirements):
    checksum = requirement_identity(requirements)
    return {
        "problem_schema_version": PROBLEM_SCHEMA_VERSION,
        "config": {**config, "_prepared_requirements_ref": checksum},
        "requirements": requirements,
        "requirements_sha256": checksum,
    }


def problem_requirements(document):
    if (type(document.get("problem_schema_version")) is not int
            or document["problem_schema_version"] != PROBLEM_SCHEMA_VERSION):
        raise ValueError("Unsupported problem schema")
    requirements = document["requirements"]
    fields = {"allowed_operators", "fixed_constants", "required_responses", *_LIMITS}
    response_fields = {*_RESPONSES, "mode"}
    if (not isinstance(requirements, dict)
            or not fields | {"declaration"} <= requirements.keys() <= fields | {"unit_search", "declaration"}
            or not isinstance(requirements["required_responses"], dict)
            or not response_fields <= requirements["required_responses"].keys() <= response_fields | set(_EXACT_RESPONSES)
            or type(requirements["search_target_domain"]) is not bool
            or ("unit_search" in requirements and requirements["unit_search"] is not True)):
        raise ValueError("Stored common requirements must contain the complete current declaration")
    if requirement_identity(requirements) != document["requirements_sha256"]:
        raise ValueError("Common requirements changed after problem preparation")
    source = requirements["declaration"]
    if (not isinstance(source, dict) or set(source) != set(requirements) - {"declaration"}
            or not isinstance(source["required_responses"], dict)
            or source["required_responses"].keys() != response_fields
            or any(source["required_responses"][key] != requirements["required_responses"][key]
                   for key in ("mode", "enforcement"))):
        raise ValueError("Working constraints differ from their source declaration")
    config = document["config"]
    _require_single_authority(config)
    if config.get("_prepared_requirements_ref") != document["requirements_sha256"]:
        raise ValueError("Prepared configuration lost its authoritative requirement reference")
    if "response_mode" in config["search"]:
        raise ValueError("Stored response mode belongs to the common requirements")
    responses = requirements["required_responses"]
    if (responses["mode"] not in ("search", "filter") or responses["enforcement"] not in (None, "hard", "soft")
            or (responses["mode"] == "filter" and responses["enforcement"] is not None)):
        raise ValueError("Stored response requirements have invalid mode or enforcement")
    return deepcopy(requirements)


def requirement_reference(document):
    return {
        "requirements_sha256": document["requirements_sha256"],
        "scope": "canonical common request; native settings/checks are derived evidence",
    }


def constraint_limits(requirements):
    """Working limits for constraint evaluation and adapter jobs."""
    return {
        **{key: requirements[key] for key in _LIMITS},
        **({"unit_search": True} if requirements.get("unit_search") else {}),
        **{name: requirements["required_responses"][key] for key, name in _RESPONSES.items()},
    }


def working_limits(requirements, schema):
    """Use stored response projections and map structural source-axis restrictions."""
    limits = constraint_limits(requirements)
    responses = requirements["required_responses"]
    limits.update({key: responses[key] for key in _EXACT_RESPONSES if key in responses})
    geometry = schema.get("input_geometry") or {}
    allowed = limits["allowed_variables"]
    if geometry.get("map") and allowed is not None:
        from .coordinates import mapped_allowed_variables

        limits["allowed_variables"] = mapped_allowed_variables(allowed, geometry, schema["variables"])
        limits["source_allowed_variables"] = list(allowed)
    return limits


def load_problem(path):
    """Public prepared-document reader; validates requirements without adding defaults."""
    from .data import read_json

    document = read_json(path)
    problem_requirements(document)
    return document
