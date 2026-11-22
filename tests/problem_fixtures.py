"""Publish numerical test definitions as the current public problem syntax.

This is fixture construction, never a product compatibility reader. Tests of
rejected public input call resolve_config directly without this publisher.
"""
from copy import deepcopy


def public_input(config):
    result = deepcopy(config)
    result.pop("_sampling_provenance", None)
    data = result.setdefault("data", {})
    if data.get("source_units"):
        raise ValueError("A working-coordinate fixture must explicitly declare its public input")
    data.pop("source_units", None)
    search = result.setdefault("search", {})
    requirements = result.pop("constraints", {})
    responses = {}
    for old, new in (("probes", "points"), ("response_bounds", "bounds"), ("response_checks", "checks"),
                     ("response_enforcement", "enforcement"), ("probe_sampling", "sampling")):
        if old in requirements:
            responses[new] = requirements.pop(old)
    if responses:
        requirements["required_responses"] = responses
    if "operators" in search:
        requirements["allowed_operators"] = search.pop("operators")
    if "fixed_constants" in data:
        requirements["fixed_constants"] = data.pop("fixed_constants")
    requirements.update(result.get("requirements", {}))
    result["requirements"] = requirements
    return result


def public_study_input(plan):
    """Write numerical Study fixtures in the current public syntax before calling the API."""
    from ml_platform_symbolic.data import read_json
    from ml_platform_symbolic.units import canonical_unit

    if not isinstance(plan, dict):
        return plan
    result = deepcopy(plan)
    value = result.get("engineering_tolerance")
    if isinstance(result.get("problem"), dict):
        data = result["problem"].get("data", {})
        unit = canonical_unit(data.get("units", {}).get(data.get("target_column")))
        result["problem"] = public_input(result["problem"])
    elif "prepared_run" in result and type(value) in (int, float):
        unit = read_json(result["prepared_run"])["target"].get("unit")
    else:
        unit = None
    if type(value) in (int, float):
        result["engineering_tolerance"] = {"value": value, "unit": unit}
    for name, criterion in result.get("quantity_tolerances", {}).items():
        if "request" in criterion:
            question = {key: criterion.pop(key) for key in ("request", "coordinate_role") if key in criterion}
            question["unit"] = criterion["unit"]
            questions = result.setdefault("questions", {})
            if name in questions and questions[name] != question:
                raise ValueError("Fixture declares conflicting meanings for one question")
            questions[name] = question
    return result


def gaussian_question(definition, *, sigma=1.0, unit="1", noise_unit="1", extent="full_parameter_domain", confidence=.95):
    """An explicit dimensionless-or-typed known-noise question for numerical fixtures."""
    from ml_platform_symbolic.question_results import conditional_request

    return {"unit": unit, "request": conditional_request(definition, confidence_level=confidence,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": sigma, "unit": noise_unit},
        scope={"extent": extent})}
