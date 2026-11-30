"""Run-scoped profile evidence. A completed call is not a scientific readiness verdict."""

from copy import deepcopy
from pathlib import Path

from .data import digest, read_json, value_digest
from .problem import constraint_limits, requirement_reference
from .response_search import requested_response_constraints, response_enforcement


def _native_probe_table_ids(output):
    admission = output.get("admission", {})
    details = admission.get("details", {})
    return {check["probe_table_id"] for check in (
        admission.get("check", {}), details, details.get("check", {}))
        if check.get("probe_table_id") is not None}


def native_output_evidence(record):
    """Return the closed original/check evidence for one native-only subject."""
    identifier = record.get("native_output_id")
    existing = record.get("native_evidence")
    if existing is not None:
        evidence = deepcopy(existing)
    else:
        summary = record.get("origin", {}).get("summary", {})
        outputs = [item for item in summary.get("native_outputs", []) if item["native_output_id"] == identifier]
        if len(outputs) != 1:
            raise ValueError("Native output reference must resolve to exactly one original returned state")
        output = outputs[0]
        probes = summary.get("native_probe_tables", {})
        table_ids = _native_probe_table_ids(output)
        if table_ids - probes.keys():
            raise ValueError("Native check lost its probe coordinates and row provenance")
        evidence = {"output": deepcopy(output), "input_context": deepcopy(summary.get("native_output_context", {})),
                    "probe_tables": {table_id: deepcopy(probes[table_id]) for table_id in sorted(table_ids)}}
    output = evidence["output"]
    if output.get("native_output_id") != identifier or value_digest(output["native"]) != output.get("native_snapshot_sha256"):
        raise ValueError("Native original snapshot differs from its saved identity")
    if (not isinstance(output.get("native_context_sha256"), str)
            or value_digest(evidence.get("input_context", {})) != output["native_context_sha256"]):
        raise ValueError("Native input coordinates differ from their saved identity")
    if _native_probe_table_ids(output) - evidence["probe_tables"].keys():
        raise ValueError("Native check lost its probe coordinates and row provenance")
    source = (record.get("formal_declaration") or {}).get("source", {})
    if source and any(source.get(key) != output.get(key) for key in (
        "native_output_id", "native_snapshot_sha256", "native_context_sha256"
    )):
        raise ValueError("Formal native interpretation differs from its original snapshot/input binding")
    for identity, table in evidence["probe_tables"].items():
        if value_digest(table) != identity:
            raise ValueError("Native probe coordinates differ from their saved identity")
    return evidence


def profile_evidence(summary_path):
    path = Path(summary_path)
    summary = read_json(path)
    job = read_json(path.with_name("job.json"))
    if digest(path.with_name("job.json")) != summary["job_sha256"]:
        raise ValueError("Resolved native job changed after execution")
    return {
        "runtime_image_id": summary.get("runtime_image_id"),
        "native_effective_work": summary.get("native_work"),
        "engine": summary["engine"],
        "seed": summary["seed"],
        "fit_risk": job["fit_risk"],
        "summary_path": str(path.resolve()),
        "summary_sha256": digest(path),
        "profile": {**{key: job[key] for key in ("options", "operators", "limits", "device")},
                    "max_wall_seconds": job["limits"]["max_wall_seconds"],
                    "constraint_plan": (summary.get("resolved_native_profile") or {}).get("constraint_application")},
        "native_execution_status": summary["native_execution_status"],
        "status": summary["status"],
        "reason": summary.get("reason"),
        "wall_seconds": summary.get("wall_seconds"),
        "hard_wall_budget": job["limits"]["max_wall_seconds"],
        "exported_candidates": summary.get("exported_candidates"),
        "retained_candidates": summary.get("selection_candidates"),
        "candidate_pool": summary.get("candidate_pool"),
        "rejected_output_ids": [item["native_output_id"] for item in summary.get("rejected_exports", [])
                                if "native_output_id" in item],
        "rejected_count": len(summary.get("rejected_exports") or []),
        "native_output_ids": [item["native_output_id"] for item in summary.get("native_outputs", [])],
        "native_output_scope": "Actual returned native states; formal readings and numerical admissions are separate",
        "native_probe_table_ids": list(summary.get("native_probe_tables", {})),
        "constraint_application": summary["constraint_application"],
        "capability_declaration": summary["capability_declaration"],
        "response_enforcement": summary["response_enforcement"],
        "search_response_evidence": summary.get("response_search", summary.get("response_fit")),
        "constraint_support": summary.get("constraint_support", "native enforcement not established by this artifact"),
        "native_artifacts": summary.get("native_artifacts", {}),
        "assets": summary.get("assets"),
        "runtime": summary.get("python"),
        "scope": "evidence for this resolved profile and run; not all-library readiness or adequacy on other problems",
    }


def constraint_application(record, checks, context):
    origin = record.get("origin", {})
    summary = origin.get("summary", {})
    native = summary.get("constraint_support") or summary.get("capability_declaration", {}).get("constraints", {})
    actual_response = summary.get("response_enforcement")
    candidate_response = ({"response_enforcement": actual_response}
                          if actual_response and actual_response["effective"] != "not_requested" else {})
    fit_applied = record.get("native_check", {}).get("response_fit_applied")
    if fit_applied is not None:
        planned = (summary.get("resolved_native_profile", {}).get("constraint_application", {})
                   .get("response_enforcement") or summary.get("response_enforcement") or {})
        candidate_response["response_enforcement"] = {
            "requested": planned.get("requested"),
            **({"effective": planned.get("effective"), "stage": "response evaluation in this coefficient variant",
                "execution": {"evaluated": True, "unit": "returned response-constrained coefficient variant"}} if fit_applied else {
                "effective": "not_applied",
                "stage": None, "reason": "Native candidate saved before response-constrained coefficient fitting",
            }),
        }
    return {
        "requirements_ref": requirement_reference(context),
        "search_requirements_ref": origin.get("search_requirements_ref", summary.get("requirements_ref")),
        "search_response_mode": origin.get("search_response_mode", summary.get("response_mode")),
        "search_conditions_match": origin.get("search_conditions_match"),
        "requested": constraint_limits(context["requirements"]),
        "search_plan": (summary.get("resolved_native_profile") or {}).get("constraint_application"),
        "search_application": summary.get("constraint_application"),
        "additional_evaluation_conditions": context.get("constraint_application", {}).get("additional", {}),
        "evaluation_scope": "Selection-stage checks; additions do not establish independent final validation if used to choose candidates",
        "native_declaration": native or "not established; do not infer enforcement from a common pass",
        **candidate_response,
        "evaluation": checks,
        "meaning": "common checks are postchecks on the retained output; sampled passes are not global enforcement",
    }



def observed_search_application(planned, summary):
    """Describe search activity supported by the saved adapter result."""
    status = summary.get("native_execution_status")
    observed = {"native_execution_status": status}
    activity = summary.get("constraint_activity", {})
    work = activity.get("required_responses")
    response = planned.get("response_enforcement")
    if response:
        effective = response["effective"]
        if effective == "post_filter":
            observed["response_enforcement"] = {
                "requested": None, "effective": "not_applied", "stage": None,
                "reason": "Postcheck requested; actual checks are recorded by Study",
            }
        elif work is not None and work["evaluated"] is True:
            observed["response_enforcement"] = {
                "requested": response.get("requested"), "effective": effective,
                "stage": work.get("stage", work["unit"]), "execution": work,
                "scope": "Observed finite-point activity; candidate feasibility and convergence are separate",
            }
        else:
            not_applied = status == "not_started" or (status == "completed" and work is not None and work["evaluated"] is False)
            observed["response_enforcement"] = {
                "requested": response.get("requested"),
                "effective": "not_applied" if not_applied else "not_established",
                "stage": None,
                "reason": (summary.get("reason") if status == "not_started" else
                           "No response evaluation in the reported complete attempt" if not_applied else
                           "No saved evidence establishes execution of the response condition"),
                **({"execution": work} if work is not None else {}),
            }
    if "search_target_domain" in planned:
        support = activity.get("search_target_domain")
        applied = support is not None and support["evaluated"] is True
        observed["search_target_domain"] = {
            "stage": "finite target-support objective" if applied else None,
            "status": "observed" if applied else "not_applied" if status == "not_started" else "not_established",
            **({"execution": support} if support is not None else {}),
        }
    if "template_guards" in planned:
        support = activity.get("template_guards")
        observed["template_guards"] = {
            "status": "observed" if support and support["evaluated"] is True else
                      "not_applied" if status == "not_started" else "not_established",
            **({"execution": support} if support is not None else {}),
        }
    return observed


def search_application(job, capabilities):
    """Resolve planned applicability before any native search activity."""
    limits = job["limits"]
    declared = capabilities.get("constraints", {})
    result = {"operators": declared.get("operators", "not declared"),
              "max_nodes": declared.get("max_nodes", "post-filtered")}
    if job.get("fit_risk") == "equal_groups":
        result["fit_risk"] = ("Equal total Train squared-error mass per frozen group"
                              if "equal_groups" in capabilities.get("fit_risks", []) else "unsupported; execution blocked")
    if limits.get("search_target_domain"):
        result["search_target_domain"] = {
            "stage": "search", "enforcement": "hard", "n_points": len(limits.get("domain_probes", [])),
            "supported": "search_target_domain" in capabilities.get("search_constraints", []),
            "scope": "Finite support points generated from the frozen Train problem",
        }
    if requested_response_constraints(limits):
        try:
            result["response_enforcement"] = response_enforcement(limits, capabilities)
        except (ValueError, NotImplementedError) as error:
            result["response_enforcement"] = {"requested": limits.get("response_enforcement"), "effective": "blocked", "reason": str(error)}
    options = job.get("options", {})
    for key in ("max_free_parameters", "allowed_variables", "equation_template"):
        if limits.get(key) is not None:
            result[key] = declared.get(key, "post-filtered only; no declared native variable restriction"
                                       if key == "allowed_variables" else "post-filtered")
    if (template := limits.get("equation_template")) and template.get("slots"):
        from .equation_templates import has_finite_template_guards

        if has_finite_template_guards(template):
            result["template_guards"] = capabilities.get("template_guards", "unsupported during search; execution blocked")
    if limits.get("require_units") or limits.get("unit_search"):
        result["units"] = declared.get("units", "post-filtered")
    if limits.get("unit_search"):
        support = capabilities.get("unit_search")
        from .engines.base import effective_input_variables
        from .units import quantity_role, unit_spec
        definitions = [*effective_input_variables(job, capabilities), job.get("target", {})]
        specs = [unit_spec(item.get("unit")) for item in definitions]
        quantity_definitions = [*definitions, *job.get("fixed_constants", {}).values()]
        quantities = [unit_spec(item.get("unit")) for item in quantity_definitions]
        kinds_ignored = (any(spec is not None and (spec.angle or spec.cycle) for spec in quantities)
                         or any(quantity_role(item) is not None or item.get("quantity_kind") is not None
                                for item in quantity_definitions))
        dimensionless = all(not any(spec.dimensions) for spec in specs) if all(spec is not None for spec in specs) else None
        result["unit_search"] = {
            "requested": True, "supported": support is not None,
            "all_input_target_basic_dimensions_dimensionless": dimensionless,
            "warning": ("Native basic dimensions do not enforce declared quantity kinds, angle/cycle semantics or value/difference roles. Portable checks have their own scope. "
                        + ("All input/target basic dimensions are zero; native dimensions cannot distinguish these quantities." if dimensionless else "")) if kinds_ignored else None,
            "native_options": {key: options.get(key) for key in (support or {}).get("defaults", {})},
            "scope": "SI7 basic dimensions (m/kg/s/K/mol/A/cd) are projected into the selected native search stage. Declared quantity kinds, angle/cycle semantics and value/difference roles remain in the common equation and decision records.",
        }
    if job.get("fixed_constants"):
        result["fixed_constants"] = str(capabilities.get("fixed_constants", "unsupported"))
    for key in requested_response_constraints(limits):
        if limits.get("response_mode", "search") == "filter":
            result[key] = "post-filtered only (explicit control; not constrained search)"
        elif key in capabilities.get("search_constraints", []):
            result[key] = (declared.get(key, "search objective") +
                           "; declared response points reused unchanged in post-check; automatic domain points check validity only; "
                           "separate evaluation points required for independent verification; no global guarantee")
        else:
            result[key] = "unsupported during search; execution blocked"
    return result


