"""Run-scoped profile evidence. A completed call is not a scientific readiness verdict."""

from copy import deepcopy
import hashlib
from pathlib import Path
import re

from .data import _snapshot, decode_json, digest, value_digest
from .problem import constraint_limits, requirement_reference
from .response_search import requested_response_constraints, response_enforcement


def native_admission(output):
    """Identify the returned state and the stage at which its conversion was judged."""
    admission = output["admission"]
    return {key: admission[key] for key in ("status", "stage", "reason", "origin") if key in admission}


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


def validate_discovery_outcome(status, candidate_count, summary):
    """Only an explicitly completed or partial result can publish executable candidates."""
    if status not in {"ok", "partial", "failed", "timeout", "blocked", "unsupported"}:
        raise ValueError(f"Unknown discovery outcome: {status!r}")
    if candidate_count and status not in {"ok", "partial"}:
        raise ValueError("Publishing executable candidates requires an ok or partial discovery outcome")
    if summary.get("native_execution_status") == "not_started" and (candidate_count or summary.get("native_outputs")):
        raise ValueError("An unstarted discovery cannot report returned outputs or candidates")


def discovery_profile(job):
    """Settings certified by the job and echoed for a standalone publication."""
    decision = job["preflight"]["decision"]
    return {
        "capability_declaration": decision["capabilities"],
        "requested_constraints": job["limits"], "requirements_ref": job["requirements_ref"],
        "fit_risk": job["fit_risk"], "response_mode": job["limits"]["response_mode"],
        "resolved_native_profile": {
            **{key: job[key] for key in ("options", "operators", "device", "candidate_pool_policy")},
            "constraint_application": decision["constraint_application"],
        },
    }


def read_discovery_publication(summary_path, *, expected=None, expected_job_sha256=None,
                               expected_summary_sha256=None, load_candidates=False):
    """Verify one published attempt. Candidate equations are decoded only for import."""
    path = Path(summary_path).resolve()
    if path.name != "engine_summary.json":
        raise ValueError("A published discovery must name its engine_summary.json")
    raw = path.read_bytes()
    identity = hashlib.sha256(raw).hexdigest()
    if expected_summary_sha256 is not None and identity != expected_summary_sha256:
        raise ValueError(f"Published discovery summary differs from the frozen study: {path}")
    bindings = {str(path): identity}

    def member(reference):
        if not isinstance(reference, str) or not reference or Path(reference).is_absolute():
            raise ValueError("Discovery files require a path relative to the attempt")
        target = (path.parent / reference).resolve()
        if not target.is_relative_to(path.parent) or not target.is_file():
            raise ValueError(f"Missing or nonlocal published discovery file: {reference}")
        return target

    def verify(reference, checksum, label, *, candidates=False):
        target = member(reference)
        if not isinstance(checksum, str) or len(checksum) != 64:
            raise ValueError(f"Missing {label} checksum")
        if candidates and load_candidates:
            from .engines.base import Candidate
            with _snapshot(target, checksum, name=label) as (stream, _):
                rows = [Candidate(**decode_json(line)) for line in stream]
            count = len(rows)
        elif candidates:
            measured = hashlib.sha256()
            count, last = 0, b""
            with target.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    measured.update(chunk)
                    count += chunk.count(b"\n")
                    last = chunk[-1:]
            if measured.hexdigest() != checksum:
                raise ValueError(f"{label} checksum mismatch")
            count += bool(last and last != b"\n")
            rows = None
        else:
            if digest(target) != checksum:
                raise ValueError(f"{label} checksum mismatch")
            rows, count = None, None
        bindings[str(target)] = checksum
        return rows, count

    try:
        summary = decode_json(raw.decode("utf-8-sig"))
        job_path = member("job.json")
        with _snapshot(job_path, summary["job_sha256"], name="Resolved native job") as (stream, job_hash):
            job = decode_json(stream.read().decode("utf-8-sig"))
        if expected_job_sha256 is not None and job_hash != expected_job_sha256:
            raise ValueError("Published discovery job differs from the scheduled attempt")
        bindings[str(job_path)] = job_hash
        validate_discovery_outcome(summary["status"], summary.get("exported_candidates"), summary)
        if (not {"native_execution_status", "capability_declaration", "constraint_application",
                        "response_enforcement"} <= summary.keys()
                or type(summary["seed"]) is not int or type(job["seed"]) is not int
                or any(job[key] != summary[key] for key in ("engine", "seed", "prepared_sha256"))
                or any(job[key] != value for key, value in (expected or {}).items())):
            raise ValueError("Discovery summary and job differ from the expected published attempt")
        if not {"implementation", "preflight"} <= job.keys() or not job["preflight"]["review_sha256"]:
            raise ValueError("Discovery job lacks its reviewed implementation")
        if not isinstance(job.get("attempt_id"), str) or not re.fullmatch(r"[0-9a-f]{32}", job["attempt_id"]):
            raise ValueError("Discovery job lacks its attempt identity")
        profile = discovery_profile(job)
        if value_digest({key: summary[key] for key in profile}) != value_digest(profile):
            raise ValueError("Discovery profile differs from its committed job")
        plan = profile["resolved_native_profile"]["constraint_application"]
        observed = observed_search_application(plan, summary)
        response = observed.get("response_enforcement", {"effective": "not_requested"})
        if (value_digest(summary["constraint_application"]) != value_digest(observed)
                or value_digest(summary["response_enforcement"]) != value_digest(response)):
            raise ValueError("Discovery constraint claims differ from the job and its execution evidence")
        retained = [] if load_candidates else None
        archive = retained
        pool = summary.get("candidate_pool")
        if pool is None and (summary.get("exported_candidates") not in (0, None)
                             or summary.get("selection_candidates") not in (0, None)
                             or summary.get("portable_status") not in (None, "unavailable")):
            raise ValueError("Discovery claims executable candidates without a published pool")
        if summary["status"] in {"ok", "partial"} or pool is not None:
            retained, retained_count = verify("candidates.jsonl", summary["candidates_sha256"], "Discovery candidates", candidates=True)
            archive = retained
            emitted = retained_count
            if pool is not None:
                policy = pool["policy"]
                if policy not in {"all", "pareto_diverse"} or policy != job["candidate_pool_policy"]:
                    raise ValueError("Published candidate pool differs from the requested policy")
                name = "candidates.jsonl" if policy == "all" else "portable_candidates.jsonl"
                if summary["portable_candidates"] != name:
                    raise ValueError("Discovery portable archive path differs from the published pool")
                if policy == "all":
                    if summary["portable_candidates_sha256"] != summary["candidates_sha256"]:
                        raise ValueError("Discovery portable archive checksum mismatch")
                else:
                    archive, emitted = verify(name, summary["portable_candidates_sha256"], "Discovery portable archive", candidates=True)
                if (summary["selection_candidates"] != pool["retained"]
                        or summary["exported_candidates"] != pool["emitted"]
                        or retained_count != pool["retained"] or emitted != pool["emitted"]
                        or len(pool["discarded_from_comparison_ids"]) != emitted - retained_count
                        or summary["portable_status"] != ("candidates" if pool["retained"] else "unavailable")):
                    raise ValueError("Discovery candidate counts and availability differ from the published pool")
            elif summary.get("portable_status") != "unavailable" or retained_count:
                raise ValueError("A nonempty discovery requires its complete candidate pool")
        elif {"candidates_sha256", "portable_candidates", "portable_candidates_sha256"} & summary.keys():
            raise ValueError("Unexpected candidate files without a published pool")
        artifacts = summary.get("native_artifacts", {})
        hashes = summary.get("native_artifact_sha256", {})
        if artifacts.keys() != hashes.keys():
            raise ValueError("Native artifact references differ from the published checksums")
        for name, reference in artifacts.items():
            verify(reference, hashes[name], f"Native artifact {name}")
        if original := summary.get("original_execution"):
            verify(original["artifact"], original["sha256"], "Original interrupted execution")
        if interrupted := (original or summary).get("interrupted_worker_result"):
            verify(interrupted["artifact"], interrupted["sha256"], "Interrupted worker result")
        if load_candidates:
            from .engines.base import validate_result_evidence
            from .units import unit_policy
            if archive is not retained:
                states = {item.candidate_id: item for item in archive}
                ids = {item.candidate_id for item in retained}
                if (len(ids) != len(retained) or any(item != states.get(item.candidate_id) for item in retained)
                        or sorted(states.keys() - ids) != pool["discarded_from_comparison_ids"]):
                    raise ValueError("Comparison pool differs from the checked portable archive")
            if pool is not None or summary.get("native_outputs"):
                with unit_policy(job):
                    validate_result_evidence(archive, summary, job["variables"])
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        raise ValueError(f"Unpublished or invalid discovery evidence at {path}: {error}") from error
    return {"summary_path": str(path), "summary": summary, "job": job, "job_sha256": job_hash, "summary_sha256": identity,
            "bindings": bindings, "candidates": retained}


def profile_evidence(publication):
    """Project the already verified attempt into a Study's profile evidence."""
    summary, job = publication["summary"], publication["job"]
    return {
        "runtime_image_id": summary.get("runtime_image_id"),
        "reviewed_implementation": job["implementation"],
        "input_review_sha256": job["preflight"]["review_sha256"],
        "job_sha256": publication["job_sha256"],
        "execution_id": job["attempt_id"],
        "native_effective_work": summary.get("native_work"),
        "engine": summary["engine"],
        "seed": summary["seed"],
        "fit_risk": job["fit_risk"],
        "summary_path": publication["summary_path"],
        "summary_sha256": publication["summary_sha256"],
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


def portable_search_evidence(job, summary):
    """Keep the measured search claims and their scope when exporting one equation."""
    scoped_fields = ("probes", "exact_probes", "response_bounds", "exact_response_bounds", "response_checks",
                     "response_enforcement", "response_mode", "equation_template", "search_target_domain",
                     "domain_probes", "exact_target_domain")
    planned = summary["resolved_native_profile"]["constraint_application"]
    return {
        "train_sha256": job["train_sha256"], "fit_risk": job.get("fit_risk", "rows"),
        "requested_constraints": {key: job["limits"][key] for key in scoped_fields if key in job["limits"]},
        "plan": {key: planned[key] for key in ("response_enforcement", "template_guards", "search_target_domain")
                 if key in planned},
        "status": summary["status"], "native_execution_status": summary["native_execution_status"],
        "constraint_activity": summary.get("constraint_activity", {}),
    }


def constraint_application(record, checks, context, *, search_application=None):
    origin = record.get("origin", {})
    summary = origin.get("summary", {})
    evidence = origin.get("search_evidence", {})
    if search_application is None:
        search_application = (observed_search_application(evidence["plan"], evidence) if evidence else
                              summary.get("constraint_application"))
    native = summary.get("constraint_support") or summary.get("capability_declaration", {}).get("constraints", {})
    actual_response = (search_application or {}).get("response_enforcement", summary.get("response_enforcement"))
    candidate_response = ({"response_enforcement": actual_response}
                          if actual_response and actual_response["effective"] != "not_requested" else {})
    fit_applied = record.get("discovery_fit", {}).get("response_fit_applied")
    if fit_applied is False:
        candidate_response["response_enforcement"] = {
            "requested": (actual_response or {}).get("requested"), "effective": "not_applied",
            "stage": None, "reason": "Native candidate saved before response-constrained coefficient fitting",
        }
    elif fit_applied is True and actual_response and actual_response.get("effective") in {"hard", "soft"}:
        candidate_response["response_enforcement"] = {
            **actual_response, "candidate_stage": "response-constrained coefficient fit of this equation state",
        }
    return {
        "requirements_ref": requirement_reference(context),
        "search_requirements_ref": origin.get("search_requirements_ref", summary.get("requirements_ref")),
        "search_response_mode": origin.get("search_response_mode", summary.get("response_mode")),
        "search_conditions_match": origin.get("search_conditions_match"),
        "requested": constraint_limits(context["requirements"]),
        "search_plan": (summary.get("resolved_native_profile") or {}).get("constraint_application", evidence.get("plan")),
        "search_application": search_application,
        "additional_evaluation_conditions": context.get("constraint_application", {}).get("additional", {}),
        "evaluation_scope": "Selection-stage checks; additions do not establish independent final validation if used to choose candidates",
        "native_declaration": native or "not established; do not infer enforcement from a common pass",
        **candidate_response,
        "evaluation": checks,
        "meaning": "common checks are postchecks on the retained output; sampled passes are not global enforcement",
    }



def _activity_status(work, execution_status, outcome):
    if execution_status == "not_started":
        return "not_applied"
    if work is not None and work["evaluated"] is True:
        return "observed"
    if (execution_status == "completed" and outcome not in {"partial", "timeout"}
            and work is not None and work["evaluated"] is False):
        return "not_applied"
    return "not_established"


def observed_search_application(planned, summary):
    """Describe search activity supported by the saved adapter result."""
    from .engines.base import validate_constraint_activity

    status = summary.get("native_execution_status")
    outcome = summary.get("status")
    observed = {"native_execution_status": status}
    activity = summary.get("constraint_activity", {})
    validate_constraint_activity(activity, native_execution_status=status)
    work = activity.get("required_responses")
    response = planned.get("response_enforcement")
    if response:
        effective = response["effective"]
        if effective == "post_filter":
            observed["response_enforcement"] = {
                "requested": None, "effective": "not_applied", "stage": None,
                "reason": "Postcheck requested; actual checks are recorded by Study",
            }
        elif effective in {"hard", "soft"} and _activity_status(work, status, outcome) == "observed":
            observed["response_enforcement"] = {
                "requested": response.get("requested"), "effective": effective,
                "stage": work["stage"], "execution": work,
                "scope": "Observed finite-point activity; candidate feasibility and convergence are separate",
            }
        else:
            state = _activity_status(work, status, outcome)
            observed["response_enforcement"] = {
                "requested": response.get("requested"),
                "effective": "not_applied" if state == "not_applied" else "not_established",
                "stage": None,
                "reason": (summary.get("reason") if status == "not_started" else
                           "No response evaluation in the reported complete attempt" if state == "not_applied" else
                           "No saved evidence establishes execution of the response condition"),
                **({"execution": work} if work is not None else {}),
            }
    for requirement in ("search_target_domain", "template_guards"):
        if requirement in planned:
            support = activity.get(requirement)
            state = _activity_status(support, status, outcome)
            observed[requirement] = {
                "stage": support["stage"] if state == "observed" else None,
                "status": state,
                **({"reason": "The completed attempt recorded no activity in this stage"}
                   if state == "not_applied" and status == "completed" else {}),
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


