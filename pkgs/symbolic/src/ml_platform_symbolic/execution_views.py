"""Named data-only execution views. Never invent predictions for residual-only relations."""

from copy import deepcopy

from .data import value_digest as _identity


def fitted_record(parent, **state):
    """Keep the frozen premises and give the new coefficient point its own evidence."""
    original_evidence = {
        "discovery_origin", "discovery_parent", "discovery_fit",
        "discovery_details", "domain_certificate", "native_check",
    }
    return deepcopy({key: value for key, value in parent.items() if key not in original_evidence} | state)


def execution_group(record):
    """Literal experiment identity required for a bound group-specific view."""
    return record.get("execution_view", {}).get("settings", {}).get("group")


def bind_view(record, specification=None):
    result = deepcopy(record)
    kind = record["kind"]
    defaults = {
        "explicit": "value",
        "ensemble": "weighted_mean",
        "implicit": "projection" if record.get("predictor") else "residual",
        "native_result": "native_only",
    }
    specification = deepcopy(specification or {"name": defaults[kind], "settings": {}})
    if set(specification) != {"name", "settings"} or not isinstance(specification["settings"], dict):
        raise ValueError("An execution view has name and explicit settings")
    name, settings = specification["name"], specification["settings"]
    allowed = {
        "explicit": {"value"},
        "ensemble": {"weighted_mean", "weighted_quantile"},
        "implicit": {"projection", "residual"},
        "native_result": {"native_only"},
    }
    if name not in allowed[kind]:
        raise ValueError("Execution view is unavailable for this native output kind")
    if name == "weighted_quantile":
        if set(settings) != {"q"} or not 0 < settings["q"] < 1:
            raise ValueError("Weighted structural quantile needs q in (0,1); not an observation interval")
    elif name == "value" and "group" in settings:
        group = settings["group"]
        if (set(settings) != {"group"} or not isinstance(group, dict) or set(group) != {"column", "value"}
                or any(not isinstance(value, str) or not value.strip() for value in group.values())):
            raise ValueError("A group-specific prediction needs one frozen literal group column and value")
    elif settings:
        raise ValueError("This view has no configurable numerical settings")
    if name == "projection" and record.get("predictor") is None:
        raise ValueError("Implicit relation has no declared target-free branch projection")
    state = {
        key: record[key]
        for key in (
            "equation",
            "members",
            "residual",
            "predictor",
            "target",
            "variables",
            "input_geometry",
            "native_output_id",
            "formal_declaration",
            "native_admission",
            "numerical_availability",
        )
        if key in record
    }
    if kind == "native_result" and not record.get("native_output_id"):
        state["run_summary"] = record["origin"]["summary"]
    result["execution_view"] = specification
    result["subject"] = {
        "relation_ref": record["id"],
        "relation_state_sha256": _identity(state),
        "view": name,
        "settings_ref": _identity(settings),
    }
    if "applicable_schema" in record:
        result["subject"]["schema_sha256"] = _identity(record["applicable_schema"])
    return result


def verify_subject(record):
    if "applicable_schema" in record and "schema_sha256" not in record.get("subject", {}):
        raise ValueError("Frozen applicable_schema lost its recorded execution subject")
    if "subject" in record or "execution_view" in record:
        expected = bind_view(record, record.get("execution_view"))["subject"]
        if "subject" in record and expected != record["subject"]:
            raise ValueError("Frozen relation/view/settings differ from the recorded execution subject")
