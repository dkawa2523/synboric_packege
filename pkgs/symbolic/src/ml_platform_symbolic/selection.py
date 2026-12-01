"""Freeze purpose-specific Selection decisions and audit saved predictors on Final."""

import math
from contextlib import ExitStack
from pathlib import Path

from .metrics import POINT_METRICS, resolve_metric
from .coordinates import prediction_schema
from .data import (
    confirmed_observation_overlap,
    digest,
    external_audit_inputs,
    external_observation_identity,
    final_label_request,
    independent_group_column,
    inherited_observation_use,
    load_prepared_run,
    measured_collection_digest,
    new_directory,
    observation_access,
    observation_cohort,
    observation_columns,
    observation_identity,
    observation_index,
    observation_source_scope,
    open_final_partition,
    read_external_targets,
    read_final_release,
    read_final_targets,
    read_json,
    record_observation_read,
    replicate_site_column,
    relative_reference,
    validate_observation_labels,
    value_digest,
    write_json,
)
from .equation_evaluation.api import final_exposure, final_exposure_state, open_study_evidence
from .problem import bind_problem
from .question_results import missing_precision, precision_questions, precision_requirements

SELECTION_REPRESENTATIVE_RULE = "Minimum eligible finite primary Selection metric per discovery attempt and applicability conditions; exact ties by ID"
COMPARISON_SCHEMA = 11
AUDIT_SCHEMA = 9
FINAL_HOLDOUT = "holdout under explicit user declaration"
FINAL_AUDIT = "post-selection audit; prior exposure not excluded"
EXTERNAL_HOLDOUT = "External audit under explicit unused-observation declaration"
EXTERNAL_EXPOSED = "External observation audit; prior exposure recorded"
AUDIT_SCOPE = {
    "pool": "All frozen Selection hypotheses evaluated on the stored observations",
    "explicit": "Explicit Selection hypotheses evaluated on the stored observations",
    "representatives": "Frozen Selection representatives evaluated on the stored observations",
    "adopted": "Frozen adopted predictor evaluated on stored Final observations",
}


def read_comparison(path):
    import numpy as np

    path = Path(path)
    comparison = read_json(path)
    if comparison.get("schema_version") != COMPARISON_SCHEMA:
        raise ValueError("Unsupported comparison format; create a fresh comparison")
    arrays_path = path.with_name("pair_arrays.npz")
    if digest(arrays_path) != comparison["pair_arrays_sha256"]:
        raise ValueError("Pair evidence changed")
    body = {key: value for key, value in comparison.items() if key != "pair_arrays_sha256"}
    with np.load(arrays_path, allow_pickle=False) as arrays:
        if ("comparison_sha256" not in arrays.files or arrays["comparison_sha256"].shape != ()
                or arrays["comparison_sha256"].item() != value_digest(body)):
            raise ValueError("Stored comparison evidence changed")
    comparison["study"] = str((path.parent / comparison["study"]).resolve())
    for analysis in comparison["analyses"]:
        analysis["path"] = str((path.parent / analysis["path"]).resolve())
    return comparison


def _final_access_role(context, provenance, records, **binding):
    """Reserve the Final cohort before reading it and bind the audit to that decision."""
    history = context["final_history"]
    evidence = final_exposure(provenance, records, history=history, reservation=binding)
    access = evidence.pop("observation_history")
    role = (
        FINAL_HOLDOUT
        if (history == "declared_unseen" and access["reservation"] is not None and not evidence["evidence"]
            and (provenance["config"].get("observation_model") or {}).get("site_scope") != "existing_sites")
        else FINAL_AUDIT
    )
    access["prior_exposure"] = evidence
    return role, access


def _external_audit_role(external, access):
    prior = [*access.get("prior_use", []), *access.get("subject_observation_use", [])]
    if external["history"] == "known_exposed" or any(
        item.get("same_observed_target") and item["state"] != "reserved"
        and confirmed_observation_overlap(item)
        for item in prior
    ):
        return EXTERNAL_EXPOSED
    if external.get("site_scope") == "existing_sites" and external.get("overlaps_prepared_sites"):
        return "External existing-site observation audit"
    if prior or external.get("site_scope") == "existing_sites":
        return "External observation audit; relevant observation history or site applicability unresolved"
    if external["history"] == "declared_unseen" and access.get("reservation") and access["status"] == "read":
        return EXTERNAL_HOLDOUT
    return "External observation audit"


def selection_conditions(row):
    application = row.get("constraint_application") or {}
    return {key: application.get(key) for key in (
        "requirements_ref", "requested", "additional_evaluation_conditions", "search_requirements_ref",
        "search_response_mode", "search_plan",
    )}


def selection_groups(records, rows):
    """Group the fixed observations by attempt and scientific applicability."""
    keys, evaluated = [], {}
    for record, row in zip(records, rows, strict=True):
        origin = record.get("origin", {})
        attempt = origin.get("attempt_id")
        schema = row.get("applicable_schema")
        prefix = (origin.get("engine"), origin.get("seed"), attempt)
        condition = value_digest([schema, selection_conditions(row)]) if schema is not None else None
        keys.append((*prefix, condition))
        if attempt is not None and condition is not None:
            evaluated.setdefault(prefix, set()).add(condition)
    groups = {}
    for index, key in enumerate(keys):
        if key[-1] is None and len(matches := evaluated.get(key[:3], ())) == 1:
            # A native-only ledger entry belongs to its attempt's unique evaluated group.
            key = (*key[:3], next(iter(matches)))
        groups.setdefault(key, []).append(index)
    return groups


def select_representatives(records, rows, *, metric, groups=None):
    """Choose the finite eligible minimum for each frozen comparison group."""
    spec = POINT_METRICS[resolve_metric(metric, "selection")]
    selected = {}
    for key, indices in (selection_groups(records, rows) if groups is None else groups).items():
        eligible = []
        for index in indices:
            row = rows[index]
            value = row.get("metrics", {}).get("selection", {}).get(metric)
            if row.get("eligible") and value is not None and math.isfinite(value):
                eligible.append((spec.rank(value), records[index]["id"], index))
        if eligible:
            index = min(eligible)[-1]
            selected[key] = records[index], rows[index]
    return selected


def reference_group(groups, selector):
    attempts = [key for key in groups if key[:2] == (selector["engine"], selector["seed"])
                and ("attempt_id" not in selector or key[2] == selector["attempt_id"])
                and ("condition_sha256" not in selector or key[3] == selector["condition_sha256"])]
    if len(attempts) == 1:
        return attempts[0], None
    if attempts:
        return None, "Reference identifies multiple discovery attempts or applicability conditions"
    return None, "Reference identifies no supplied comparison group"


def frozen_prediction_comparison(context, representatives, groups):
    """Bind the reference to one supplied group and its fixed representative."""
    request = context.get("prediction_comparison")
    if request is None:
        return None
    group, reason = reference_group(groups, request["reference"])
    representative = representatives.get(group)
    return {**request, "reference_id": representative[0]["id"] if representative is not None else None,
            "reference_unavailable_reason": None if representative is not None else
            reason or "Reference group has no eligible Selection representative"}


def missing_reference_answers(subject_ids, reason):
    """One saved unavailable answer for each requested subject (or the empty cohort)."""
    return [
        {"id": identifier, "status": "not_assessable",
         "reason": reason,
         "n_joint_valid": None, "reference_score": None, "candidate_score": None, "improvement": None}
        for identifier in subject_ids or [None]
    ]


def matched_error_improvement(reference, candidate, *, metric, n_rows, n_joint_valid):
    """Compare the two saved error values only on the same, wholly valid nonempty cohort."""
    if not n_rows:
        return None, "No observations in the frozen comparison region"
    if n_joint_valid != n_rows or reference is None or candidate is None:
        return None, "Both predictions and the error metric must be valid on every row of the frozen region"
    return POINT_METRICS[metric].improvement(reference, candidate), None


def prediction_support(metrics, *, tolerance, metric, coverage=1.0):
    """Match a predeclared prediction criterion, never select/refit on audit data."""
    if tolerance is None or metrics is None:
        established, reason = (
            None,
            "No predeclared prediction tolerance or no audit; independent support not established",
        )
    elif metrics.get(metric) is None or coverage < 1:
        established, reason = False, "Incomplete/invalid predictions do not satisfy the frozen prediction criterion"
    else:
        established = POINT_METRICS[metric].improvement(tolerance, metrics[metric]) >= 0
        reason = (
            "Frozen prediction error criterion met on these rows"
            if established
            else f"Evaluated {POINT_METRICS[metric].label} exceeds the predeclared prediction tolerance"
        )
    return {
        "established": established,
        "reason": reason,
        "criteria": {"metric": metric, "maximum_error": tolerance, "minimum_valid_coverage": 1.0},
        "observed_score": None if metrics is None else metrics.get(metric),
        "valid_coverage": coverage,
        "scope": (
            "This frozen target predictor and evaluated rows only; not coefficient/structure identification, future shift "
            "or interval coverage. The criterion check does not establish selection history or observation independence."
        ),
    }


def response_support(evidence, request):
    """Match paired-response evidence to its frozen purpose; no prediction calls."""
    if request is None:
        established, reason = None, "No predeclared observed-pair response validation"
    elif not evidence or evidence.get("request_sha256") != value_digest(request):
        established, reason = None, "Matching observed-pair response evidence is unavailable"
    elif evidence.get("n_valid_pairs") != evidence.get("n_pairs") or evidence["metrics"]["rmse"] is None:
        established, reason = False, "Incomplete/invalid paired responses"
    else:
        established = evidence["metrics"]["rmse"] <= request["max_rmse"]
        reason = (
            "Frozen paired-response error criterion met"
            if established
            else "Paired-response RMSE exceeds the frozen tolerance"
        )
    return {
        "established": established,
        "reason": reason,
        "scope": "Specified Selection observation pairs only. Not absolute prediction accuracy, causality, a confidence interval or an unobserved response path.",
    }


def load_audit(directory):
    """Read a completed observation audit and verify its saved pool and predictions."""
    directory = Path(directory)
    audit = read_json(directory / "audit.json")
    pool_path = directory / "frozen_pool.json"
    if digest(pool_path) != audit["frozen_pool_sha256"]:
        raise ValueError("Frozen audit pool changed")
    pool = read_json(pool_path)
    if pool.get("audit_result_schema") != AUDIT_SCHEMA:
        raise ValueError("Unsupported audit results schema")
    if audit.get("selection_changed") is not False or audit.get("refit") is not False:
        raise ValueError("A completed audit must retain the fixed selection and fits")
    if pool["study_sha256"] != audit["study_sha256"]:
        raise ValueError("Final audit study differs from the frozen pool")
    ids, indices, scope = pool["ids"], pool["scored_indices"], pool["scope"]
    if (scope not in AUDIT_SCOPE or (pool["decision_sha256"] is None) != (scope == "representatives")
            or not pool["comparison_sha256"] or not indices or len(ids) != len(set(ids))
            or len(indices) != len(set(indices))
            or any(type(index) is not int or not 0 <= index < len(ids) for index in indices)
            or pool["scored_ids"] != [ids[index] for index in indices]
            or pool["scored_ids"] != [row["id"] for row in audit["results"]]
            or (scope == "pool" and indices != list(range(len(ids))))
            or (scope == "adopted" and (len(indices) != 1 or pool.get("external_observations") is not None))):
        raise ValueError("Audit scope or scored subjects differ from the frozen pool")
    external = pool.get("external_observations")
    if audit.get("external_observations") != external or (
        external and audit["final_history"] != external["history"]
    ):
        raise ValueError("External audit observations differ from the frozen pool")
    requested_labels, released_labels = pool.get("deferred_final_labels"), audit.get("deferred_final_labels")
    if (requested_labels is None) != (released_labels is None) or (
        requested_labels is not None and (external or not isinstance(released_labels, dict)
            or {key: value for key, value in released_labels.items() if key not in {"sha256", "collection_sha256"}} != requested_labels
            or not isinstance(released_labels.get("sha256"), str) or len(released_labels["sha256"]) != 64
            or "collection_sha256" not in released_labels
            or (released_labels["collection_sha256"] is not None
                and (not isinstance(released_labels["collection_sha256"], str) or len(released_labels["collection_sha256"]) != 64)))
    ):
        raise ValueError("Released Final label evidence differs from the frozen audit request")
    access = audit.get("exposure")
    if (not isinstance(access, dict) or access.get("partition") != ("external" if external else "final")
            or access.get("status") not in {"read", "read_only_or_missing"}):
        raise ValueError("Audit lacks its frozen observation use evidence")
    release_access = access.get("released_labels")
    if (release_access is None) != (released_labels is None) or (
        release_access is not None and (release_access.get("partition") != "final"
                                       or release_access.get("status") not in {"read", "read_only_or_missing"})
    ):
        raise ValueError("Audit lacks the released label use evidence")
    use = audit.get("observation_use")
    access_records = [access] if release_access is None else [access, release_access]
    if (not isinstance(use, list) or [value_digest(cohort) for cohort in use]
            != [entry["cohort_sha256"] for entry in access_records]):
        raise ValueError("Audit observation cohorts differ from the saved read evidence")
    if audit.get("final_evidence_role") == FINAL_HOLDOUT and (
        external or audit.get("final_history") != "declared_unseen" or access["status"] != "read"
        or not access.get("reservation") or access.get("prior_exposure", {}).get("evidence") != []
        or access.get("prior_use")
        or (release_access is not None and (not release_access.get("reservation") or release_access.get("prior_use")))
    ):
        raise ValueError("Audit evidence role differs from the declared history and recorded observation use")
    if (external and audit.get("final_evidence_role") != _external_audit_role(external, access)
            or not external and audit.get("final_evidence_role") == EXTERNAL_HOLDOUT):
        raise ValueError("External audit role differs from the declared history and recorded observation use")
    comparison = pool.get("prediction_comparison")
    evidence = audit.get("prediction_comparison")
    if (comparison is None) != (evidence is None) or (
        comparison is not None and (
            any(evidence.get(key) != value for key, value in comparison.items())
            or evidence["history"] != audit["final_history"]
            or evidence.get("evidence_role") != audit["final_evidence_role"]
            or [row.get("id") for row in evidence.get("results", [])] != pool.get("scored_ids")
        )
    ):
        raise ValueError("Prediction comparison differs from the frozen audit pool")
    if ("pair_ids" in pool) != ("pairs" in audit) or (
        "pair_ids" in pool and pool["pair_ids"] != [[row["left"], row["right"]] for row in audit["pairs"]]
    ):
        raise ValueError("Candidate pairs differ from the frozen audit pool")
    predictions = directory / "predictions.npz"
    if digest(predictions) != audit["predictions_sha256"]:
        raise ValueError("Final audit predictions changed")
    import numpy as np

    body = {key: value for key, value in audit.items() if key != "predictions_sha256"}
    columns = audit.get("observation_columns")
    with np.load(predictions, allow_pickle=False) as arrays:
        if "public_inputs" not in arrays.files:
            raise ValueError("Audit requires frozen public source input coordinates")
        if (not isinstance(columns, dict) or set(columns) != {"input_columns", "input_units", "target_column", "target_unit"}
                or not {"input_text", "target_text"} <= set(arrays.files)):
            raise ValueError("Audit requires its original observations and input units")
        if ("audit_result_sha256" not in arrays.files
                or arrays["audit_result_sha256"].shape != ()
                or arrays["audit_result_sha256"].item() != value_digest(body)):
            raise ValueError("Completed audit results changed")
    return audit, pool


def load_comparison_audit(directory, comparison, records, *, comparison_hash, decision=None, decision_hash=None):
    """Read a completed audit bound to the comparison and its frozen subjects."""
    audit, pool = load_audit(directory)
    if audit["study_sha256"] != comparison["study_sha256"] or pool["comparison_sha256"] != comparison_hash:
        raise ValueError("Audit belongs to a different frozen study/comparison")
    ids = [record["id"] for record in records]
    scope = pool["scope"]
    if scope == "representatives":
        if (comparison["display_rule"] != SELECTION_REPRESENTATIVE_RULE
                or (audit.get("prediction_comparison") or {}).get("protocol") != comparison.get("prediction_comparison")):
            raise ValueError("Audit differs from the frozen representative comparison")
        expected_ids = comparison["display_ids"]
    else:
        if decision is None or pool["decision_sha256"] not in {decision_hash, decision.get("frozen_choice_sha256")}:
            raise ValueError("Audit belongs to a different frozen decision")
        expected_ids = {
            "explicit": decision.get("audit_ids"),
            "adopted": [decision["selected_id"]],
            "pool": ids,
        }[scope]
    if pool["ids"] != ids or pool["scored_ids"] != expected_ids:
        raise ValueError("Audit subjects differ from the frozen choice")
    return audit, pool


def _required_answer_support(comparison, record, context, *, fitted=None):
    """Match frozen use criteria against the same answers used by readouts."""
    from .coordinates import request_coordinates
    from .equation_evaluation.api import read_evaluation_result

    requirements = (context["required_answers"] if fitted is None else fitted["analysis"]["result"]["fit_requirement_requests"])
    if fitted is None:
        requirements = [item for item in requirements if item.get("subject", "source") == "source"]
    if not requirements:
        return []
    units = request_coordinates(context)["public_units"]
    verified = {}
    support = []
    for index, requirement in enumerate(requirements):
        matches, changed = [], False
        for analysis in comparison["analyses"] if fitted is None else [fitted["analysis"]]:
            result = analysis["result"]
            if (result.get("study_sha256") != comparison["study_sha256"]
                    or fitted is None and result.get("request", {}).get("coordinates", {}).get("public_units") != units):
                continue
            for answer in result.get("answers", []):
                if (answer["subject_id"] != record["id"] or answer["subject"] != record["subject"]
                        or any(answer[key] != requirement[key] for key in ("kind", "request"))):
                    continue
                if fitted is not None and answer["request_item"] != f"required_fit_answers/{index}":
                    continue
                path = Path(analysis["path"])
                key = (path, analysis["sha256"])
                if key not in verified:
                    try:
                        verified[key] = digest(path) == analysis["sha256"] and read_evaluation_result(path) == result
                    except (OSError, ValueError, KeyError, TypeError):
                        verified[key] = False
                if not verified[key]:
                    changed = True
                    continue
                matches.append({"analysis_sha256": analysis["sha256"],
                                "answer_id": answer["id"], "status": answer["status"], "reason": answer["reason"],
                                "evidence_kind": answer["evidence_kind"], "evidence_ref": answer["evidence_ref"]})
        states = {match["status"] for match in matches}
        if {"established", "refuted"} <= states:
            status, reason = "conflicting", "Saved answers disagree for the same required request and subject"
        elif matches:
            priorities = ("established", "refuted", "undetermined", "unavailable")
            status = next(state for state in priorities if state in states)
            reason = next(match["reason"] for match in matches if match["status"] == status)
        else:
            status = "unavailable"
            reason = ("Saved required analysis changed or is unavailable" if changed else
                      f"No matching answer for the frozen subject and required {requirement['kind']} request")
        support.append({"requirement": requirement, "subject": record["subject"], "matches": matches,
                        **({"fit_sha256": fitted["fit_sha256"]} if fitted is not None else {}),
                        "status": status, "reason": reason})
    return support


def _audit_pairs(comparison, scored_ids):
    """Keep the saved comparison direction and only pairs in the frozen scoring cohort."""
    scored = set(scored_ids)
    pairs = [pair for pair in comparison["pair_scope"]["pairs"] if set(pair) <= scored]
    if any(left == right for left, right in pairs) or len(pairs) != len({frozenset(pair) for pair in pairs}):
        raise ValueError("Frozen comparison contains self or duplicate candidate pairs")
    return pairs


def _verify_coefficient_fits(comparison, context, record):
    """Check stored fit identity before adoption; never refit or rescore its observations."""
    from .estimation import fit_binding, read_fit

    expected = fit_binding(context)
    fits = {}
    for analysis in comparison["analyses"]:
        result = analysis["result"]
        if result.get("result_kind") != "evidence.profile/v1":
            continue
        if result.get("observation_context", {}).get("coefficient_inference") != context["coefficient_inference"]:
            raise ValueError("Coefficient evidence differs from the frozen inference design")
        for item in result.get("results", []):
            if item.get("id") != record["id"] or item.get("inference_validation", {}).get("status") != "verified":
                continue
            path = item.get("fit_artifact")
            if not path or not item.get("fit_sha256"):
                raise ValueError("Named coefficient fit is missing or changed")
            read_fit(
                Path(analysis["path"]).parent / path, binding=expected,
                data_sha256=context["data_sha256"], split_sha256=context["split_sha256"],
                sha256=item["fit_sha256"],
                parent={"subject": record.get("subject"), "equation_sha256": value_digest(record["equation"]),
                        "study_sha256": comparison["study_sha256"]},
                inference_validation=item["inference_validation"],
            )
            fits.setdefault(item["fit_sha256"], {"analysis": analysis, "fit_sha256": item["fit_sha256"],
                                                 "item": item})
    return fits


def _precision_evidence(comparison, context, subject):
    return [
        {"analysis_sha256": analysis["sha256"], "question": question}
        for analysis in comparison["analyses"]
        for question in precision_questions(
            analysis["result"], subject, precision_requirements(context),
            estimand=context.get("parameter_target", "conditional_model"),
        )
    ]


def _coefficient_adoption(comparison, context, record):
    fits = _verify_coefficient_fits(comparison, context, record)
    design = context["coefficient_inference"]
    failures = [design["reason"]] if design["status"] != "eligible" else []
    requirements = precision_requirements(context)
    precision = _precision_evidence(comparison, context, record["id"])
    source_support = _required_answer_support(comparison, record, context)
    failures.extend(answer["reason"] for answer in source_support if answer["status"] != "established")
    if not requirements:
        failures.append("No predeclared physical-quantity precision requirement")
        return {"failures": failures, "fit": None, "quantity_evidence": precision, "required_answers": source_support}
    estimand = context.get("parameter_target", "conditional_model")
    analyses = comparison["analyses"]
    failures.extend(missing_precision(analyses, record["id"], requirements, estimand=estimand))
    eligible, assessed = [], []
    required_fit = [item for item in context["required_answers"] if item.get("subject") in ("fit", "family")]
    for fingerprint, fit in fits.items():
        item = fit["item"]
        fitted = item.get("prediction_record")
        if fitted is None:
            continue
        if fit["analysis"]["result"].get("fit_requirement_requests", []) != required_fit:
            raise ValueError("Required fitted-subject answers differ from the frozen Study")
        evidence = [entry for entry in precision if entry["question"]["fit_sha256"] == fingerprint]
        if not evidence:
            continue
        support = _required_answer_support(comparison, fitted, context, fitted=fit)
        compatibility = item["observational_compatibility"]
        reasons = missing_precision(analyses, record["id"], requirements, estimand=estimand, fit_sha256=fingerprint)
        if compatibility["status"] != "compatible":
            reasons.append(compatibility["reason"])
        reasons.extend(answer["reason"] for answer in support if answer["status"] != "established")
        named = {"analysis_sha256": fit["analysis"]["sha256"], "fit_sha256": fingerprint, "subject_id": fitted["id"],
                 "subject": fitted["subject"], "observational_compatibility": compatibility}
        assessment = (named, evidence, support, reasons)
        assessed.append(assessment)
        if not reasons:
            eligible.append(assessment)
    selected = eligible[0] if len(eligible) == 1 else assessed[0] if len(assessed) == 1 else None
    if selected is not None:
        named, precision, support, reasons = selected
        failures.extend(reason for reason in reasons if reason not in failures)
        source_support.extend(support)
    else:
        named = None
        if not failures:
            failures.append("More than one exact fit meets the use criteria" if eligible else
                            "No one exact fit establishes all declared quantity, observation and applicability requirements")
    return {"failures": failures, "fit": named, "quantity_evidence": precision, "required_answers": source_support}


def choose_hypothesis(comparison_dir, *, run_dir, candidate_id=None, reason, retain=(), calibration_plan=None,
                      audit_ids=None):
    from .equation_evaluation.numerical import prerequisite_failure

    comparison_path = Path(comparison_dir) / "comparison.json"
    comparison = read_comparison(comparison_path)
    with open_study_evidence(comparison["study"], verify_sources=True) as (context, records, rows, _):
        candidates = {record["id"]: row for record, row in zip(records, rows, strict=True)}
    if digest(Path(comparison["study"]) / "study.json") != comparison["study_sha256"]:
        raise ValueError("Comparison evidence changed")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("A scientific/user rationale is required")
    if not set(retain) <= candidates.keys() or (candidate_id is not None and candidate_id not in candidates):
        raise ValueError("Choice/retained IDs must belong to the compared pool")
    if audit_ids is not None and (
        not isinstance(audit_ids, (list, tuple)) or not audit_ids
        or any(not isinstance(name, str) for name in audit_ids)
        or len(set(audit_ids)) != len(audit_ids) or not set(audit_ids) <= candidates.keys()
    ):
        raise ValueError("Audit IDs must be nonempty, unique and belong to the compared pool")
    selected, missing, required_support, selection_support, coefficient = None, [], [], None, None
    if candidate_id is not None:
        selected = candidates[candidate_id]
        record = next(r for r in records if r["id"] == candidate_id)
        purpose = context["purpose"]
        if purpose not in {"local_prediction", "response_comparison", "parameter_interpretation"}:
            raise ValueError("Purpose must be an explicit supported scientific use")
        if purpose == "parameter_interpretation":
            if failure := prerequisite_failure(record, selected, for_refit=True):
                raise ValueError(failure)
            if selected["requirements_eligible"] is None:
                missing.append("Required relation admissibility has not been evaluated for this purpose")
        elif purpose == "local_prediction":
            if not selected["eligible"]:
                raise ValueError("Cannot adopt a computationally invalid or required-constraint-ineligible predictor")
            tolerance = context["engineering_tolerance"]
            selection_support = prediction_support(selected["metrics"]["selection"], tolerance=tolerance, metric=context["tolerance_metric"])
            if tolerance is None:
                missing.append("No predeclared original-unit engineering tolerance")
            elif not selection_support["established"]:
                missing.append(selection_support["reason"])
        elif purpose == "response_comparison":
            if selected["requirements_eligible"] is False:
                raise ValueError("Required semantics/constraints exclude this response interpretation")
            if selected["requirements_eligible"] is None:
                missing.append("Required relation admissibility has not been evaluated for response use")
            support = response_support(selected.get("response_validation"), context.get("response_validation"))
            if support["established"] is not True:
                missing.append(support["reason"])
        if purpose == "parameter_interpretation":
            coefficient = _coefficient_adoption(comparison, context, record)
            required_support = coefficient["required_answers"]
            missing.extend(coefficient["failures"])
        else:
            required_support = _required_answer_support(comparison, record, context)
            missing.extend(answer["reason"] for answer in required_support if answer["status"] != "established")
    if calibration_plan is not None:
        if context["purpose"] != "local_prediction":
            raise ValueError("Predictive calibration is a separate local_prediction-purpose choice")
        required = {
            "alpha",
            "exchangeability",
            "group_column",
            "observation_model",
            "max_width",
            "unit",
        }
        if (selected is None or not isinstance(calibration_plan, dict) or not required <= calibration_plan.keys()
                or set(calibration_plan) - {*required, "observation_identity"}):
            raise ValueError(
                "Calibration plan fixes a predictor, alpha, independent sampling unit, assumptions and allowed full width/unit"
            )
        group = calibration_plan["group_column"]
        validate_observation_labels(context["target"]["column"], group)
        independent = independent_group_column(context["config"])
        if independent and group != independent:
            raise ValueError(f"Calibration must follow the prepared independent group {independent!r}")
        if (context["config"].get("observation_model") or {}).get("site_scope") == "existing_sites":
            raise ValueError("Calibration requires independent sites; existing_sites describes repeated site observations")
        if "observation_identity" in calibration_plan:
            calibration_plan = {**calibration_plan, "observation_identity": observation_identity(
                calibration_plan["observation_identity"], context["target"]["column"],
                calibration_plan["group_column"], replicate_site_column(context["config"]))}
        if (
            not 0 < calibration_plan["alpha"] < 1
            or not math.isfinite(calibration_plan["max_width"])
            or calibration_plan["max_width"] <= 0
        ):
            raise ValueError("Calibration alpha and full-width criterion must be positive and finite")
    # The Study snapshot predates later audits. Read current target-free access
    # records when freezing a choice, without reopening any Final observations.
    _, provenance = load_prepared_run(context["prepared"])
    exposure = final_exposure(provenance, records, history=context["final_history"])
    if (
        selected is not None and context["purpose"] == "local_prediction"
        and context["config"]["evaluation"]["mode"] == "holdout"
        and exposure["evidence"]
        and not context["final_exposure"]["evidence"]
        and calibration_plan is None
    ):
        history_change = ("Final was exposed after this holdout Study was frozen" if exposure["same_data_exposed"]
                          else "Final use became unresolved after this holdout Study was frozen")
        missing.append(
            history_change + "; the new choice is exploratory. "
            "Freeze an independent calibration policy before local-prediction adoption."
        )
    decision = {
        "schema_version": 1,
        "status": "frozen_prediction"
        if calibration_plan is not None
        else "adopt"
        if selected is not None and not missing
        else "defer",
        "calibration_plan": calibration_plan,
        "purpose": context["purpose"],
        "parameter_target": context.get("parameter_target", "conditional_model"),
        "reason": reason,
        "missing_support": missing,
        "selected_id": candidate_id,
        "retain": list(retain),
        **({"audit_ids": list(audit_ids), "audit_pairs": _audit_pairs(comparison, audit_ids)}
           if audit_ids is not None else {}),
        "comparison_sha256": digest(comparison_path),
        "comparison_path": relative_reference(Path(run_dir).resolve(), comparison_path),
        "study_sha256": comparison["study_sha256"],
        "data_role": "train" if context["purpose"] == "parameter_interpretation" else "selection",
        "final_exposure_at_choice": exposure,
        "declared_final_history": context["final_history"],
    }
    if selected is not None:
        record = next(r for r in records if r["id"] == candidate_id)
        decision["subject"] = record.get("subject")
        decision["output_kind"] = record["kind"]
        decision["applicability_schema"] = selected.get("applicable_schema")
        decision["criteria"] = {
            key: context[key]
            for key in ("engineering_tolerance", "purpose", "required_answers", "quantity_tolerances")
        }
        if context["purpose"] == "local_prediction":
            decision["criteria"]["tolerance_metric"] = context["tolerance_metric"]
        if required_support:
            decision["required_answer_support"] = required_support
        if context["purpose"] == "response_comparison":
            decision["criteria"]["response_checks"] = context["requirements"]["required_responses"]["checks"]
            decision["criteria"].pop("engineering_tolerance")
            decision["criteria"]["response_validation"] = context.get("response_validation")
            decision["response_evidence"] = selected.get("response_validation")
            decision["response_support"] = response_support(
                selected.get("response_validation"), context.get("response_validation")
            )
            decision["use_scope"] = (
                "Paired-response analysis for the frozen observations/criterion only. Absolute level prediction and Final support were not adopted."
            )
        if context["purpose"] == "parameter_interpretation":
            decision["criteria"].pop("engineering_tolerance")
            decision["criteria"]["parameter_target"] = context.get("parameter_target", "conditional_model")
            decision["coefficient_inference"] = context["coefficient_inference"]
            decision["use_scope"] = (
                "Coefficient inference for the named fitted equation, observation model and " + context["coefficient_inference"]["basis"] + " design"
                if not missing else "Exploratory fixed-equation results; the declared coefficient use remains unresolved"
            )
            decision["quantity_evidence"] = coefficient["quantity_evidence"]
            decision["coefficient_fit"] = coefficient["fit"]
        if record["kind"] == "explicit":
            decision["equation"] = record["equation"]
        if context["purpose"] == "local_prediction":
            decision["selection_support"] = selection_support
            decision["use_scope"] = (
                "Exploratory use judgment with prior Final exposure recorded or unresolved on these data. "
                "Saved Selection criteria describe these observations; this choice has no unused Final evidence. "
                "Any later independent calibration or audit must use separately identified observations."
                if exposure["evidence"] else
                "Use judgment against saved Selection criteria and the recorded Final history at choice. "
                "Audit support and observation independence are assessed separately."
            )
    directory = new_directory(run_dir)
    write_json(directory / "decision.json", decision)
    return directory


def finalize_hypothesis(study_dir, decision_dir, *, run_dir, final_labels=None):
    """Audit one frozen prediction view; never choose, refit, or flatten native outputs."""
    with open_study_evidence(study_dir, verify_sources=True) as evidence:
        return _finalize_hypothesis(study_dir, decision_dir, run_dir, final_labels, evidence)


def _finalize_hypothesis(study_dir, decision_dir, run_dir, final_labels, evidence):
    from ml_platform_core.result import RunResult

    from .hypotheses import Prediction, save_prediction

    context, records, rows, frozen_arrays = evidence
    decision_path = Path(decision_dir) / "decision.json"
    decision = read_json(decision_path)
    if decision["status"] != "adopt" or decision["study_sha256"] != digest(Path(study_dir) / "study.json"):
        raise ValueError("Final requires an adopted choice bound to this study")
    if decision["purpose"] != context["purpose"]:
        raise ValueError("Decision purpose differs from the frozen Study")
    if final_labels is not None and decision["purpose"] != "local_prediction":
        raise ValueError("Released Final labels are for observation audits of point predictions")
    comparison_path = decision_path.parent / decision["comparison_path"]
    if digest(comparison_path) != decision["comparison_sha256"]:
        raise ValueError("Decision comparison evidence changed")
    if decision.get("interval_sha256"):
        from .prediction_intervals import read_interval_evidence

        if not decision.get("interval_path"):
            raise ValueError("Provide the calibration artifact assessed by this use decision")
        read_interval_evidence(decision_path.parent / decision["interval_path"], decision=decision,
                               decision_sha256=digest(decision_path))
    index = next(i for i, r in enumerate(records) if r["id"] == decision["selected_id"])
    record, row = records[index], rows[index]
    if decision.get("subject") != record.get("subject"):
        raise ValueError("Decision execution view/state differs from its evaluated subject")
    if (requirements := context["required_answers"]) and decision["purpose"] != "parameter_interpretation":
        comparison = read_comparison(comparison_path)
        support = _required_answer_support(comparison, record, context)
        if (decision["criteria"].get("required_answers") != requirements
                or any(answer["status"] != "established" for answer in support)
                or support != decision.get("required_answer_support")):
            raise ValueError("Adopted use lacks its frozen required answer evidence")
    if decision["purpose"] == "response_comparison":
        if (
            row.get("requirements_eligible") is not True
            or not decision.get("response_support", {}).get("established")
            or decision.get("response_evidence") != row.get("response_validation")
        ):
            raise ValueError(
                "Response decision lacks its frozen matching response evidence"
            )
        directory = new_directory(run_dir)
        result = write_json(
            directory / "response_result.json",
            {
                "schema_version": 1,
                "kind": "paired_response_analysis",
                "record": record,
                "decision": decision,
                "decision_sha256": digest(decision_path),
                "response_evidence": row["response_validation"],
                "final_accessed": False,
                "scope": decision["use_scope"],
            },
        )
        return RunResult(
            directory,
            {},
            {"response_result": result},
            {},
            extra={"purpose": decision["purpose"], "final_accessed": False},
        )
    if decision["purpose"] == "parameter_interpretation":
        from .equation_evaluation.numerical import prerequisite_failure

        # A coefficient-analysis deliverable is not a deployment predictor. It
        # preserves the exact fit/question references and never opens Final.
        if (row.get("requirements_eligible") is None or prerequisite_failure(record, row, for_refit=True)
                or not decision.get("quantity_evidence")
                or decision.get("data_role") != "train"):
            raise ValueError("Adopted coefficient use lacks its evaluated prerequisites/questions")
        comparison = read_comparison(comparison_path)
        assessment = _coefficient_adoption(comparison, context, record)
        if (comparison["study_sha256"] != decision["study_sha256"]
                or decision["criteria"].get("quantity_tolerances") != context["quantity_tolerances"]
                or decision["criteria"].get("required_answers") != context["required_answers"]
                or decision["criteria"].get("parameter_target") != context.get("parameter_target", "conditional_model")
                or decision.get("coefficient_inference") != context["coefficient_inference"]
                or assessment["failures"] or decision.get("coefficient_fit") != assessment["fit"]
                or decision.get("required_answer_support", []) != assessment["required_answers"]
                or decision["quantity_evidence"] != assessment["quantity_evidence"]):
            raise ValueError("Adopted coefficient quantities differ from their frozen comparison")
        analyses = {analysis["sha256"]: analysis["path"] for analysis in comparison["analyses"]}
        for evidence in decision["quantity_evidence"]:
            fingerprint = evidence["analysis_sha256"]
            if fingerprint not in analyses or digest(analyses[fingerprint]) != fingerprint:
                raise ValueError("Coefficient evidence changed")
            question = evidence["question"]
            if (question.get("fit_artifact")
                    and digest(Path(analyses[fingerprint]).parent / question["fit_artifact"]) != question.get("fit_sha256")):
                raise ValueError("Named coefficient fit changed")
        directory = new_directory(run_dir)
        result = write_json(
            directory / "coefficient_result.json",
            {
                "schema_version": 2,
                "kind": "coefficient_analysis",
                "record": record,
                "decision": decision,
                "decision_sha256": digest(decision_path),
                "quantities": decision["quantity_evidence"],
                "fit": decision["coefficient_fit"],
                "final_accessed": False,
                "scope": "Named conditional/latent estimand only as established by its evidence; not a saved prediction or universal physical identification",
            },
        )
        return RunResult(
            directory,
            {},
            {"coefficient_result": result},
            {},
            extra={"purpose": decision["purpose"], "final_accessed": False},
        )
    if not row["eligible"] or (record["kind"] == "explicit" and decision["equation"] != record["equation"]):
        raise ValueError("Frozen choice differs from its evaluated hypothesis")
    tolerance = context["engineering_tolerance"]
    selection_support = prediction_support(row["metrics"]["selection"], tolerance=tolerance, metric=context["tolerance_metric"])
    if (selection_support != decision.get("selection_support") or selection_support["established"] is not True
            or context["tolerance_metric"] != decision["criteria"]["tolerance_metric"]
            or tolerance != decision["criteria"]["engineering_tolerance"]):
        raise ValueError("Adopted use lacks its frozen Selection prediction criterion")
    schema = prediction_schema(record)
    if decision["applicability_schema"] != schema:
        raise ValueError("Decision applicability differs from evaluated source/context intersection")
    _, provenance = load_prepared_run(context["prepared"])
    if "final" not in context["prepared"] and final_labels is not None:
        raise ValueError("The prepared split has no Final rows for these labels")
    provenance.update(bind_problem(context["config"], context["requirements"]))
    provenance["evaluation_constraint_application"] = context["constraint_application"]
    directory = new_directory(run_dir)
    metrics, audit_artifacts, audit_reference = None, {}, {}
    final_support = prediction_support(None, tolerance=tolerance, metric=context["tolerance_metric"])
    role = "No Final partition in the prepared problem"
    if "final" in context["prepared"]:
        try:
            audit_directory = _score_frozen_pool(
                study_dir, directory / "audit", context, records, rows, frozen_arrays,
                [index], scope="adopted", decision_hash=digest(decision_path),
                comparison_hash=decision["comparison_sha256"], final_labels=final_labels,
            )
        except AuditUnavailable as error:
            role = str(error)
            final_support["reason"] = role
        else:
            audit, _ = load_audit(audit_directory)
            scored, = audit["results"]
            metrics = {**scored["target_metrics"], "coverage": scored["coverage"]}
            final_support = scored["prediction_support"]
            role = audit["final_evidence_role"]
            audit_path = audit_directory / "audit.json"
            audit_reference = {"audit_path": "audit/audit.json", "audit_sha256": digest(audit_path)}
            audit_artifacts = {
                "final_audit": audit_path,
                "final_predictions": audit_directory / "predictions.npz",
                "frozen_audit_pool": audit_directory / "frozen_pool.json",
            }
            origin = record.get("origin", {})
            receipt = [*origin.get("observation_use", []), *audit["observation_use"]]
            record = {**record, "origin": {**origin, "observation_use": list({
                value_digest(cohort): cohort for cohort in receipt}.values())}}
    metadata = {
        "selected_id": record["id"],
        "output_kind": record["kind"],
        "decision": decision,
        "provenance": provenance,
        "final_metrics": metrics,
        "prediction_support": final_support,
        "decision_scope": (
            "The embedded choice preserves its recorded Final exposure and named Selection/calibration criteria. "
            "Each audit's evidence role is separate; an adopt flag does not establish independent confirmation "
            "or universal deployment approval."
        ),
        "final_evidence_role": role,
        "evaluation_constraint_application": context["constraint_application"],
        **audit_reference,
    }
    bundle = save_prediction(directory / "prediction.json", Prediction(record, metadata))
    metadata = {**metadata, "prediction_sha256": digest(bundle)}
    summary = write_json(directory / "result_summary.json", metadata)
    return RunResult(
        directory,
        {"final_" + k: v for k, v in (metrics or {}).items() if isinstance(v, (float, int))},
        {"model_bundle": bundle, "result_summary": summary, **audit_artifacts},
        {},
        extra=metadata,
    )


def audit_hypotheses(study_dir, decision_dir, *, run_dir, external=None, final_labels=None):
    """Audit predeclared subjects (the whole pool by default) without ranking or refit."""
    with open_study_evidence(study_dir, verify_sources=True) as evidence:
        return _audit_hypotheses(study_dir, decision_dir, run_dir, external, final_labels, evidence)


def _audit_hypotheses(study_dir, decision_dir, run_dir, external, final_labels, evidence):
    context, records, rows, frozen_arrays = evidence
    decision_path = Path(decision_dir) / "decision.json"
    decision = read_json(decision_path)
    comparison_path = decision_path.parent / decision["comparison_path"]
    comparison = read_comparison(comparison_path)
    if (
        decision["study_sha256"] != digest(Path(study_dir) / "study.json")
        or decision["study_sha256"] != comparison["study_sha256"]
        or digest(comparison_path) != decision["comparison_sha256"]
    ):
        raise ValueError("Frozen decision/evidence differs from this study")
    lookup = {record["id"]: i for i, record in enumerate(records)}
    indices = list(range(len(records)))
    scope = "pool"
    pair_ids = None
    if "audit_ids" in decision:
        scope = "explicit"
        audit_ids = decision["audit_ids"]
        if not audit_ids or len(set(audit_ids)) != len(audit_ids) or not set(audit_ids) <= lookup.keys():
            raise ValueError("Decision audit IDs differ from the frozen study")
        indices = [lookup[name] for name in audit_ids]
        if "audit_pairs" in decision:
            pair_ids = _audit_pairs(comparison, audit_ids)
            if decision["audit_pairs"] != pair_ids:
                raise ValueError("Decision audit pairs differ from the frozen comparison")
    protocol = comparison.get("prediction_comparison")
    if protocol is not None:
        fixed_comparison_subjects(comparison, context, lookup)
        reference = protocol["reference_id"]
        if reference is not None and lookup[reference] not in indices:
            protocol = {**protocol, "reference_id": None,
                        "reference_unavailable_reason": f"The fixed reference {reference!r} is outside the frozen audit subjects"}
    elif context.get("prediction_comparison") is not None:
        protocol = {**context["prediction_comparison"], "reference_id": None,
                    "reference_unavailable_reason": "The audit choice has no frozen by-method Selection reference"}
    if reason := _audit_blocker(
        (records[index] for index in indices), protocol, context["engineering_tolerance"], scope=scope,
    ):
        raise AuditUnavailable(reason)
    return _score_frozen_pool(
        study_dir, run_dir, context, records, rows, frozen_arrays, indices,
        scope=scope, decision_hash=digest(decision_path), comparison_hash=decision["comparison_sha256"],
        external=external, final_labels=final_labels, prediction_comparison=protocol, pair_ids=pair_ids,
    )


def _residual_view(record):
    return record["kind"] == "implicit" and record["execution_view"]["name"] == "residual"


def _audit_blocker(subjects, protocol, tolerance, *, scope):
    """Determine whether the declared audit can answer anything before opening observations."""
    from .hypotheses import prediction_equations

    subjects = tuple(subjects)
    predictors = {record["id"] for record in subjects if prediction_equations(record)}
    if not predictors and not any(record["kind"] == "implicit" for record in subjects):
        return "No frozen audit subjects are available"
    if scope == "explicit" and any(_residual_view(record) for record in subjects):
        return None
    return _prediction_audit_blocker(predictors, protocol, tolerance)


def _prediction_audit_blocker(predictors, protocol, tolerance, *, region=None, validity=None):
    """Check whether a requested prediction criterion can use the frozen inputs."""
    if tolerance is not None:
        if not predictors or (validity is not None and not any(mask.any() for mask in validity.values())):
            return "No frozen predictor is valid on any audit row"
        return None
    if protocol is None:
        return None
    reference = protocol["reference_id"]
    if reference is None:
        return protocol["reference_unavailable_reason"]
    if reference not in predictors or not predictors - {reference}:
        return "The relative audit needs its fixed reference and a distinct frozen prediction subject"
    if region is not None and not region.any():
        return "No observations in the frozen comparison region"
    if validity is not None:
        fully_valid = {identity for identity, mask in validity.items() if mask[region].all()}
        if reference not in fully_valid or not fully_valid - {reference}:
            return "No frozen prediction pair covers every comparison row"
    return None


def score_representatives(study_dir, *, run_dir, comparison_dir, external=None, final_labels=None):
    """Score the representatives in a saved Selection comparison on audit observations.

    Report exposure from the resolved observation evidence and keep Selection frozen.
    Raises AuditUnavailable before reading audit labels when the frozen subjects
    and available inputs cannot answer any requested criterion.
    """
    comparison_path = Path(comparison_dir) / "comparison.json"
    comparison = read_comparison(comparison_path)
    with open_study_evidence(study_dir, verify_sources=True) as (context, records, rows, arrays):
        lookup = {record["id"]: i for i, record in enumerate(records)}
        selected = comparison.get("display_ids")
        prediction_comparison = comparison.get("prediction_comparison")
        if comparison["study_sha256"] != digest(Path(study_dir) / "study.json"):
            raise ValueError("Frozen comparison differs from this study")
        if comparison.get("display_rule") != SELECTION_REPRESENTATIVE_RULE:
            raise ValueError("Representative audit needs fixed discovery-attempt and condition subjects")
        fixed_comparison_subjects(comparison, context, lookup)
        indices = [lookup[cid] for cid in selected]
        if reason := _audit_blocker((records[index] for index in indices), prediction_comparison,
                                    context["engineering_tolerance"], scope="representatives"):
            raise AuditUnavailable(reason)
        return _score_frozen_pool(
            study_dir, run_dir, context, records, rows, arrays, indices,
            scope="representatives", decision_hash=None, comparison_hash=digest(comparison_path),
            external=external, final_labels=final_labels,
            prediction_comparison=prediction_comparison, pair_ids=_audit_pairs(comparison, selected),
        )


def fixed_comparison_subjects(comparison, context, subject_ids):
    """Verify frozen membership and reference without repeating Selection."""
    fixed = [group["representative_id"] for group in comparison["method_summaries"] if group["representative_id"] is not None]
    if (comparison["display_ids"] != fixed or len(set(fixed)) != len(fixed)
            or any(identifier not in subject_ids for identifier in fixed)):
        raise ValueError("Frozen comparison display subjects differ from the saved comparison groups")
    protocol = comparison.get("prediction_comparison")
    if protocol is not None:
        reference = protocol["reference_id"]
        if reference is not None and reference not in fixed:
            raise ValueError("Frozen prediction reference is not a comparison representative")
        protocol = {k: v for k, v in protocol.items() if k not in {"reference_id", "reference_unavailable_reason"}}
    if protocol != context.get("prediction_comparison"):
        raise ValueError("Frozen prediction comparison differs from the saved study plan")
    return fixed


def _prediction_comparison_metrics(row, protocol):
    if protocol["region"] == "all" and not protocol["bounds"]:
        return row.get("target_metrics", {})
    return row.get("regions", {}).get(protocol["region"], {})


def _prediction_comparison_rows(protocol, scored_rows, arrays, region):
    reference_id = protocol["reference_id"]
    minimum = protocol["minimum_improvement"]["value"]
    n_rows = int(region.sum())
    score_by_id = {row["id"]: _prediction_comparison_metrics(row, protocol).get(protocol["metric"]) for row in scored_rows}
    if reference_id is None:
        return [{**result, "candidate_score": score_by_id[result["id"]]}
                for result in missing_reference_answers(list(score_by_id), protocol["reference_unavailable_reason"])]
    reference = next(row for row in scored_rows if row["id"] == reference_id)
    valid_reference = arrays[f"c{reference['source_index']}_valid"][region]
    reference_score = score_by_id[reference_id]
    results = []
    for row in scored_rows:
        candidate_id = row["id"]
        valid = arrays.get(f"c{row['source_index']}_valid")
        score = score_by_id[candidate_id]
        joint_count = int((valid[region] & valid_reference).sum()) if valid is not None else None
        improvement = None
        reason = None
        if candidate_id == reference_id:
            status = "reference"
            if reference_score is None:
                reason = "Reference error unavailable in the frozen region"
        elif valid is None:
            status, reason = "not_assessable", "Frozen audit subject has no target prediction"
        else:
            improvement, reason = matched_error_improvement(reference_score, score, metric=protocol["metric"], n_rows=n_rows, n_joint_valid=joint_count)
            status = ("not_assessable" if reason else "threshold_met" if improvement >= minimum else "threshold_not_met")
        results.append({
            "id": candidate_id, "status": status, "reason": reason, "n_joint_valid": joint_count,
            "reference_score": reference_score, "candidate_score": score, "improvement": improvement,
        })
    return results


def _score_audit_pairs(pair_ids, scored_rows, arrays, regions, region_masks, *, risk):
    from .equation_comparison import _labeled_members, observation_pair, observation_segments

    lookup = {row["id"]: f"c{row['source_index']}" for row in scored_rows}
    labels = arrays.get("group")
    groups = _labeled_members(labels) if labels is not None else []
    segments = observation_segments(
        strata=arrays.get("strata"), regions={name: region_masks[name] for name in regions}, train_range=arrays["train_range"],
    )
    results = []
    for index, (left, right) in enumerate(pair_ids):
        prefixes = lookup[left], lookup[right]
        row = {"left": left, "right": right, "n_rows": len(arrays["sample_id"]), "array_key": None}
        if any(f"{key}_prediction" not in arrays for key in prefixes):
            row["reason"] = "At least one native output has no X-only prediction; residuals are not target losses"
        else:
            summary, values = observation_pair(
                tuple(arrays[f"{key}_prediction"] for key in prefixes),
                tuple(arrays[f"{key}_valid"] for key in prefixes),
                observed=arrays["observed"], sample_ids=arrays["sample_id"], group_labels=labels,
                groups=groups, segments=segments,
                risk=risk, risk_groups=arrays.get("risk_groups"),
            )
            pair_key = f"pair_{index}"
            row.update(summary, array_key=pair_key)
            arrays.update({f"{pair_key}_{key}": value for key, value in values.items()})
        results.append(row)
    return results


class AuditUnavailable(ValueError):
    """Frozen input evidence leaves no assessable criterion before any target read."""

    def __init__(self, reason):
        super().__init__(f"{reason}. Audit labels were not opened")


def _score_frozen_pool(study_dir, run_dir, context, records, rows, frozen_arrays, indices,
                       *, scope, decision_hash, comparison_hash, external=None, final_labels=None,
                       prediction_comparison=None, pair_ids=None):
    import numpy as np

    from .equation_evaluation.numerical import (
        group_metrics,
        save_input_distance,
        source_public,
        study_region_mask,
        train_range_labels,
    )
    from .hypotheses import (
        evaluate_observed_prediction, observed_input_valid, observed_residual_evidence, prediction_equations,
    )
    from .implicit import residual_quantity
    from .metrics import comparison_risk_summary, comparison_weights, score_prediction

    if external is None and "final" not in context["prepared"]:
        raise AuditUnavailable("The prepared split has no Final partition; Selection is not a substitute")
    if external is not None and final_labels is not None:
        raise ValueError("Choose separate Final labels or external observations for this audit")
    named_regions = [name for name, bounds in context.get("regions", {}).items() if name != "all" or bounds]
    evaluated_regions = dict.fromkeys(named_regions)
    if prediction_comparison:
        evaluated_regions[prediction_comparison["region"]] = None
    _, provenance = load_prepared_run(context["prepared"])
    final_groups = None
    if (external is None and (context.get("input_distance") or pair_ids)
            and context.get("group_column")):
        identities = observation_index(provenance)
        final_groups = dict(zip(identities["sample_id"], identities["group"], strict=True))
    study_hash = digest(Path(study_dir) / "study.json")
    strata = None
    gaussian_eiv = ((provenance["config"].get("observation_model") or {}).get("errors") or {}).get("kind") == "gaussian_eiv"
    label_evidence = {}
    predictors = {i: records[i]["id"] for i in indices if prediction_equations(records[i])}

    def evaluate_pool(X, source, input_text, units, observation_valid, unit_definitions):
        predictions = {}
        for i in predictors:
            values, valid = evaluate_observed_prediction(
                records[i], X, source, input_text, units=units, unit_definitions=unit_definitions,
            )
            if observation_valid is not None:
                valid &= observation_valid
            predictions[i] = values, valid
        return predictions

    def can_audit_selected_residual(X, source, input_text, units, observation_valid, unit_definitions):
        if scope != "explicit":
            return False
        for i in indices:
            record = records[i]
            if _residual_view(record):
                schema = prediction_schema(record)
                valid = observed_input_valid(
                    schema, X, source, input_text, units=units, unit_definitions=unit_definitions,
                )
                if observation_valid is not None:
                    valid &= observation_valid
                if valid.any():
                    return True
        return False

    with ExitStack() as sources:
        external_details, comparison_evidence = {}, {}
        if external is not None:
            external, identity, cohort, snapshot = external_observation_identity(
                external, provenance, context.get("strata_column"), sources=sources,
                comparison_group_column=context["comparison_risk"].get("group_column"))
            external_details = {"external_observations": external}
        history = external["history"] if external else context["final_history"]
        if prediction_comparison:
            comparison_evidence["prediction_comparison"] = {
                "protocol": prediction_comparison, "history": history,
                "partition": "External" if external else "Final",
            }
        if external is None:
            final = sources.enter_context(open_final_partition(context["prepared"], provenance))
            X, source_X, ids = (final[name] for name in ("X", "source_X", "row_ids"))
            input_text = final["input_text"]
            columns = observation_columns(provenance)
            observation_valid = final["input_observation_valid"] if gaussian_eiv else None
            input_reasons = final["input_invalid_reason"] if gaussian_eiv else np.full(len(ids), "", dtype=str)
            if gaussian_eiv and (observation_valid.dtype.kind != "b" or observation_valid.shape != (len(ids),)
                                 or input_reasons.dtype.kind != "U" or input_reasons.shape != (len(ids),)
                                 or not np.array_equal(observation_valid, input_reasons == "")):
                raise ValueError("EIV preparation requires aligned source-observation validity and reasons")
        else:
            X, source_X, observation_valid, input_reasons = external_audit_inputs(
                external, identity, provenance, gaussian_eiv=gaussian_eiv,
            )
            ids = identity.sample_id.to_numpy(dtype=str)
            columns = observation_columns(provenance, external["units"])
            input_text = identity.loc[:, columns["input_columns"]].to_numpy(dtype=str)
            if external["strata_column"]:
                strata = identity[external["strata_column"]].to_numpy(dtype=str)
        inputs = {"audit_input_text": input_text}
        region_context = context
        if external is not None and external["unit_definitions"]:
            scoped = context["unit_coordinates"]
            region_context = {**context, "unit_coordinates": {
                **scoped, "unit_definitions": {**scoped["unit_definitions"], **external["unit_definitions"]},
            }}
        region_masks = {name: study_region_mask(region_context, inputs, "audit", name, observed_units=columns["input_units"])
                        for name in evaluated_regions}
        tolerance = context["engineering_tolerance"]
        predictions = None
        if tolerance is not None or prediction_comparison is not None:
            region = None if prediction_comparison is None else region_masks[prediction_comparison["region"]]
            predictor_ids = set(predictors.values())
            blocker = _prediction_audit_blocker(predictor_ids, prediction_comparison, tolerance, region=region)
            if blocker is None:
                predictions = evaluate_pool(
                    X, source_X, input_text, columns["input_units"], observation_valid,
                    external["unit_definitions"] if external else None,
                )
                validity = {predictors[i]: valid for i, (_, valid) in predictions.items()}
                blocker = _prediction_audit_blocker(
                    predictor_ids, prediction_comparison, tolerance, region=region, validity=validity,
                )
            if blocker and not can_audit_selected_residual(
                    X, source_X, input_text, columns["input_units"], observation_valid,
                    external["unit_definitions"] if external else None):
                raise AuditUnavailable(blocker)

        label_request = final_label_request(provenance, final_labels) if external is None else None
        directory = new_directory(run_dir)
        frozen = write_json(
            directory / "frozen_pool.json",
            {
                "study_sha256": study_hash,
                "decision_sha256": decision_hash,
                "comparison_sha256": comparison_hash,
                "audit_result_schema": AUDIT_SCHEMA,
                "scope": scope,
                "ids": [r["id"] for r in records],
                "scored_indices": indices,
                "scored_ids": [records[i]["id"] for i in indices],
                **({"pair_ids": pair_ids} if pair_ids is not None else {}),
                **({"deferred_final_labels": label_request} if label_request else {}),
                "purpose": "External observation audit only" if external else "Final audit only; not selection or adoption",
                **external_details,
                **comparison_evidence,
            },
        )
        frozen_sha256 = digest(frozen)
        binding = {"decision_sha256": decision_hash, "frozen_pool_sha256": frozen_sha256}
        if external is None:
            cohort = observation_cohort(provenance, "final")
            role, access = _final_access_role(context, provenance, records, **binding)
        else:
            access = observation_access(cohort, reserve=True, binding=binding, scope_source=provenance["observation_source"])
        history_scope = ("Shared local observation history and declarations; uses outside this scope are unknown"
                         if access["reservation"] is not None else
                         "Shared observation history could not be reserved; this audit cannot establish local first use")
        if external is not None:
            history_scope = "Checked against prepared IDs. " + history_scope
        observation_use = [cohort]
        if external is not None:
            y = read_external_targets(external, identity, provenance, cohort, access,
                                      gaussian_eiv=gaussian_eiv, snapshot=snapshot)
            target_text = identity[columns["target_column"]].to_numpy(dtype=str)
            access["subject_observation_use"] = inherited_observation_use((records[index] for index in indices), cohort)
            role = _external_audit_role(external, access)
        elif label_request:
            release, checksum = read_final_release(label_request, cohort["sample_ids"])
            released_cohort = {**cohort, "source": label_request["table"], "data_sha256": checksum,
                               "collection_sha256": None,
                               "source_scope_sha256": observation_source_scope(provenance, target_only=True)}
            released_cohort.pop("source_collection_sha256", None)
            release_access = observation_access(
                released_cohort, reserve=True, binding=binding, scope_source=provenance["observation_source"],
                exclude=(access["reservation"],))
            y, target_digest, target_text = read_final_targets(final, provenance, ids, release, gaussian_eiv=gaussian_eiv,
                                                               accesses=(access, release_access))
            released_cohort["collection_sha256"] = target_digest["sha256"]
            released_cohort["collection_scope_sha256"] = target_digest["scope_sha256"]
            record_observation_read(release_access, cohort=released_cohort, exclude=(access["reservation"],))
            label_evidence["deferred_final_labels"] = {
                **label_request, "sha256": checksum, "collection_sha256": target_digest["sha256"],
            }
            observation_use.append(released_cohort)
            access["released_labels"] = release_access
            if not release_access["reservation"] or release_access["prior_use"]:
                role = FINAL_AUDIT
        else:
            y, target_digest, target_text = read_final_targets(final, provenance, ids, gaussian_eiv=gaussian_eiv,
                                                               accesses=(access,))
        if external is None:
            inputs_digest = provenance.get("observation_partitions", {}).get("final", {}).get("inputs")
            cohort.update(measured_collection_digest(inputs_digest, target_digest))
            released = access.get("released_labels", {})
            record_observation_read(access, cohort=cohort, exclude=(released.get("reservation"),))
            prior_use = {}
            for event in (*access["prior_use"], *released.get("prior_use", [])):
                if event["access_id"] not in prior_use or confirmed_observation_overlap(event):
                    prior_use[event["access_id"]] = event
            exposure = final_exposure_state(provenance, records, context["final_history"], cohort, prior_use.values())
            access["prior_exposure"] = exposure
            if exposure["evidence"]:
                role = FINAL_AUDIT
        history_events = [*access.get("prior_use", []), *access.get("subject_observation_use", []),
                          *access.get("released_labels", {}).get("prior_use", []),
                          *access.get("prior_exposure", {}).get("evidence", [])]
        if any(event.get("measurement_history_unresolved") for event in history_events):
            history_scope += ". Matching source bytes or row IDs did not establish the same physical observations"
    if predictions is None:
        predictions = evaluate_pool(
            X, source_X, input_text, columns["input_units"], observation_valid,
            external["unit_definitions"] if external else None,
        )
    if external is None and context.get("strata_column"):
        label_ids, labels = frozen_arrays["strata_ids"], frozen_arrays["frozen_strata"]
        lookup = dict(zip(label_ids, labels, strict=True))
        strata = np.asarray([lookup[key] for key in ids], dtype=str)
    result = []
    arrays = {"sample_id": ids, "observed": y, "input_text": input_text, "target_text": target_text,
              "public_inputs": source_public(X, context, source=source_X, allow_invalid=True)}
    arrays["input_invalid_reason"] = np.asarray(["" if reason is None else reason for reason in input_reasons], dtype=str)
    if observation_valid is not None:
        arrays["input_observation_valid"] = observation_valid
    distance_evidence = {}
    if context.get("input_distance"):
        distance_evidence["input_distance"] = save_input_distance(
            context, frozen_arrays, arrays, X, source=source_X,
        )
    risk = context["comparison_risk"]
    risk_groups = None
    if risk.get("aggregation") == "equal_groups":
        if external is not None:
            risk_groups = identity[risk["group_column"]].to_numpy(dtype=str)
        else:
            lookup = dict(zip(frozen_arrays["risk_label_ids"], frozen_arrays["frozen_risk_labels"], strict=True))
            risk_groups = np.asarray([lookup[key] for key in ids], dtype=str)
        arrays["risk_groups"] = risk_groups
    weights = comparison_weights(risk, risk_groups, len(y))
    arrays["weights"] = weights
    region_keys = {name: f"audit_region_{i}" for i, name in enumerate(named_regions)}
    arrays.update({key: region_masks[name] for name, key in region_keys.items()})
    range_labels = train_range_labels(X, context["feature_ranges"])
    arrays["train_range"] = range_labels
    train_ranges = {
        "coordinates": "working inputs",
        "bounds": [
            {"column": variable["column"], "unit": variable.get("unit"), "min": lo, "max": hi}
            for variable, (lo, hi) in zip(context["variables"], context["feature_ranges"], strict=True)
        ],
        "n_rows": {key: int((range_labels == key).sum()) for key in ("in_range", "out_of_range", "invalid_inputs")},
        "scope": "Each input compared to its frozen Train min/max; joint support is unknown",
    }
    if external and external["group_column"]:
        arrays["group"] = identity[external["group_column"]].to_numpy(dtype=str)
    elif final_groups is not None:
        arrays["group"] = np.asarray([final_groups[sid] for sid in ids], dtype=str)
    if strata is not None:
        arrays["strata"] = strata
    for i in indices:
        record = records[i]
        row = {"id": record["id"], "source_index": i, "kind": record["kind"], "selection_eligible": rows[i]["eligible"]}
        if i in predictions:
            prediction, valid = predictions[i]
            row["target_metrics"] = score_prediction(y, prediction, valid=valid, risk=risk, labels=risk_groups,
                                                     tolerance=context.get("engineering_tolerance"))
            row["coverage"] = float(valid.mean())
            row["prediction_support"] = prediction_support(
                row["target_metrics"], tolerance=context["engineering_tolerance"], metric=context["tolerance_metric"], coverage=row["coverage"]
            )
            for name, labels in (("strata", strata), ("train_range", range_labels)):
                if labels is None:
                    continue
                groups = group_metrics(y, prediction, valid, labels, risk=risk, risk_groups=risk_groups,
                                       tolerance=context.get("engineering_tolerance"))
                row[name] = groups
                row[f"{name}_prediction_support"] = {
                    name: prediction_support(values, tolerance=context["engineering_tolerance"], metric=context["tolerance_metric"], coverage=values["coverage"])
                    for name, values in groups.items()
                }
            if named_regions:
                row["regions"], row["regions_prediction_support"] = {}, {}
                for name in named_regions:
                    mask = region_masks[name]
                    n_rows = int(mask.sum())
                    subset_valid = valid[mask]
                    n_valid = int(subset_valid.sum())
                    coverage = n_valid / n_rows if n_rows else None
                    metrics = score_prediction(y[mask], prediction[mask], valid=subset_valid, risk=risk,
                        labels=None if risk_groups is None else risk_groups[mask], group_universe=risk_groups,
                        tolerance=context.get("engineering_tolerance"))
                    support = prediction_support(
                        metrics if n_rows else None, tolerance=context["engineering_tolerance"], metric=context["tolerance_metric"], coverage=coverage,
                    )
                    if not n_rows:
                        metrics["reason"] = support["reason"] = "No observations in the frozen region"
                    row["regions"][name] = {"n_rows": n_rows, "n_valid": n_valid, "coverage": coverage, **metrics}
                    row["regions_prediction_support"][name] = support
            arrays[f"c{i}_prediction"] = prediction
            arrays[f"c{i}_residual"] = y - prediction
            arrays[f"c{i}_valid"] = valid
        if record["kind"] == "implicit":
            evidence, residual, valid = observed_residual_evidence(
                record, X, y, source=source_X, readings=input_text, target_readings=target_text, columns=columns,
                unit_definitions=external["unit_definitions"] if external else None,
                observation_valid=observation_valid,
            )
            evidence["quantity"] = residual_quantity(record["residual"], prediction_schema(record))
            row["native_residual_evidence"] = evidence
            arrays[f"c{i}_native_residual"] = residual
            arrays[f"c{i}_native_residual_valid"] = valid
        result.append(row)
    if prediction_comparison:
        region = region_masks[prediction_comparison["region"]]
        arrays["prediction_comparison_region"] = region
        comparison_evidence["prediction_comparison"].update({
            "n_rows": int(region.sum()),
            "evidence_role": role,
            "history_scope": history_scope,
            "risk": comparison_risk_summary(risk, None if risk_groups is None else risk_groups[region], int(region.sum()),
                                            group_universe=risk_groups),
            "scope": "Descriptive threshold comparison for fixed predictors on the observed audit rows",
            "results": _prediction_comparison_rows(prediction_comparison, result, arrays, region),
        })
    pairs = _score_audit_pairs(pair_ids, result, arrays, named_regions, region_masks, risk=risk) if pair_ids else []
    audit = {
        "study_sha256": study_hash,
        "frozen_pool_sha256": frozen_sha256,
        "final_evidence_role": role,
        "error_unit": context["target"].get("unit"),
        "comparison_risk": risk,
        "results": result,
        "selection_changed": False,
        "refit": False,
        "final_history": history,
        "history_scope": history_scope,
        "exposure": access,
        "observation_use": observation_use,
        "observation_columns": columns,
        "train_ranges": train_ranges,
        **({"pairs": pairs} if pair_ids is not None else {}),
        **({"region_masks": region_keys} if region_keys else {}),
        **external_details,
        **label_evidence,
        **comparison_evidence,
        **distance_evidence,
    }
    # Seal JSON metadata and numerical arrays together. The NPZ checksum itself
    # is added after writing to avoid a recursive digest.
    arrays["audit_result_sha256"] = np.asarray(value_digest(audit))
    predictions = directory / "predictions.npz"
    np.savez_compressed(predictions, **arrays)
    write_json(directory / "audit.json", {**audit, "predictions_sha256": digest(predictions)})
    return directory


def assess_prediction_use(decision_dir, interval_dir, *, run_dir):
    """Decide use of the SAME frozen predictor after independent calibration."""
    from .prediction_intervals import load_prediction_interval
    from .units import convert_width, unit_policy

    path = Path(decision_dir) / "decision.json"
    decision = read_json(path)
    plan = decision.get("calibration_plan")
    if decision["status"] != "frozen_prediction" or plan is None:
        raise ValueError("Use assessment requires a frozen predictor and predeclared calibration/width policy")
    interval = load_prediction_interval(interval_dir, decision=decision, decision_sha256=digest(path))
    meta = interval.metadata
    missing = list(decision["missing_support"])
    calibration_support = meta["calibration_support"]
    if calibration_support["status"] != "supported_by_declaration":
        missing.append(calibration_support["reason"])
    with unit_policy(interval.model.schema):
        width = float(convert_width(2 * meta["quantile"], meta["unit"], plan["unit"]))
    if not math.isfinite(width):
        width = None
        missing.append("Calibrated full width is not representable in the criterion coordinate")
    elif width > plan["max_width"]:
        missing.append("Independent calibrated observation interval exceeds predeclared full-width criterion")
    directory = new_directory(run_dir)
    decision.update(
        status="defer" if missing else "adopt",
        missing_support=missing,
        frozen_choice_sha256=digest(path),
        interval_sha256=digest(Path(interval_dir) / "interval.json"),
        comparison_path=relative_reference(directory, path.parent / decision["comparison_path"]),
        interval_path=relative_reference(directory, interval_dir),
        calibrated_full_width=width,
        calibration_support=calibration_support,
        calibration_observation_use=meta["observation_cohort"],
        use_scope=decision.get("use_scope", "") + (
            " " if decision.get("use_scope") else ""
        ) + (
            "Use assessment checks the frozen prediction-error criterion, calibration eligibility and interval width. "
            "Nominal split-conformal coverage is marginal over independent calibration and future sampling under exchangeability. "
            "Conditioning on acceptance by the observed calibration width does not preserve nominal coverage; "
            "adoption is not a coverage guarantee for accepted deployments."
        ),
    )
    write_json(directory / "decision.json", decision)
    return directory

