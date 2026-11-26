"""Freeze purpose-specific Selection decisions and audit saved predictors on Final."""

import json
import math
from pathlib import Path

from .coordinates import prediction_schema, source_input_values
from .data import (
    digest,
    external_observation_identity,
    load_external_observations,
    observation_index,
    read_json,
    value_digest,
    write_json,
)
from .equation_evaluation.api import final_exposure, load_study, new_directory
from .problem import problem_document
from .question_results import missing_precision, precision_questions, precision_requirements

SELECTION_REPRESENTATIVE_RULE = "Minimum eligible finite Selection RMSE per method/seed; exact ties by ID"
COMPARISON_SCHEMA = 3


def _read_comparison(path):
    comparison = read_json(path)
    if comparison.get("schema_version") != COMPARISON_SCHEMA:
        raise ValueError("Unsupported comparison format; create a fresh comparison")
    return comparison


def _final_access_role(context, provenance, records, **binding):
    """Record a claim before loading Final. Only the exclusive first claim can be a local holdout."""
    history = context["final_history"]
    evidence = final_exposure(context["prepared"], provenance, records, history=history)
    audit = "post-selection audit; prior exposure not excluded"
    role = (
        "holdout under explicit user declaration"
        if history == "declared_unseen" and not evidence["same_data_exposed"]
        else audit
    )
    marker = Path(context["prepared"]["run"]).parent.parent / "final_access.json"
    try:
        with marker.open("x", encoding="utf-8") as stream:
            json.dump({"data_sha256": context["data_sha256"], "split_sha256": context["split_sha256"],
                       **binding, "role": role}, stream, indent=2)
    except FileExistsError:
        return audit
    return role


def select_representatives(records, rows):
    """Minimum eligible finite Selection RMSE per method/seed; exact ties use ID.

    This is a comparison representative, not deployment adoption or Final evidence.
    Input records, invalid predictions and failed runs remain unchanged.
    """
    selected = {}
    for record, row in zip(records, rows, strict=True):
        rmse = row.get("metrics", {}).get("selection", {}).get("rmse")
        if not row.get("eligible") or rmse is None or not math.isfinite(rmse):
            continue
        origin = record.get("origin", {})
        key = (origin.get("engine"), origin.get("seed"))
        previous = selected.get(key)
        if previous is None or (rmse, record["id"]) < (previous[1]["metrics"]["selection"]["rmse"], previous[0]["id"]):
            selected[key] = (record, row)
    return selected


def frozen_prediction_comparison(context, representatives):
    """Bind a declared reference to the existing per-method Selection representative."""
    request = context.get("prediction_comparison")
    if request is None:
        return None
    reference = request["reference"]
    representative = representatives.get((reference["engine"], reference["seed"]))
    return {**request, "reference_id": representative[0]["id"] if representative is not None else None}


def prediction_support(metrics, *, tolerance, coverage=1.0):
    """Match a predeclared prediction criterion, never select/refit on audit data."""
    if tolerance is None or metrics is None:
        established, reason = (
            None,
            "No predeclared prediction tolerance or no audit; independent support not established",
        )
    elif metrics.get("rmse") is None or coverage < 1:
        established, reason = False, "Incomplete/invalid predictions do not satisfy the frozen prediction criterion"
    else:
        established = metrics["rmse"] <= tolerance
        reason = (
            "Frozen prediction error criterion met on these rows"
            if established
            else "Audit error exceeds the already predeclared prediction tolerance"
        )
    return {
        "established": established,
        "reason": reason,
        "criteria": {"rmse_max": tolerance, "minimum_valid_coverage": 1.0},
        "observed_rmse": None if metrics is None else metrics.get("rmse"),
        "valid_coverage": coverage,
        "scope": (
            "This frozen target predictor and audit rows only; not coefficient/structure identification, future shift "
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
    if pool["study_sha256"] != audit["study_sha256"]:
        raise ValueError("Final audit study differs from the frozen pool")
    external = pool.get("external_observations")
    if audit.get("external_observations") != external or (
        external and audit["final_history"] != external["history"]
    ):
        raise ValueError("External audit observations differ from the frozen pool")
    if (audit.get("final_evidence_role") == "holdout under explicit user declaration"
            and audit.get("final_history") != "declared_unseen"):
        raise ValueError("Audit evidence role differs from the declared history")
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

    if pool.get("audit_result_schema") != 1:
        raise ValueError("Unsupported audit results schema")
    body = {key: value for key, value in audit.items() if key != "predictions_sha256"}
    with np.load(predictions, allow_pickle=False) as arrays:
        if ("audit_result_sha256" not in arrays.files
                or arrays["audit_result_sha256"].shape != ()
                or arrays["audit_result_sha256"].item() != value_digest(body)):
            raise ValueError("Completed audit results changed")
    return audit, pool


def assess_audit_support(audit_dir, decision_dir, *, run_dir):
    """Apply already frozen criteria to STORED audit results; never reopen Final.

    This records audit support separately from the unchanged Selection/use choice.
    It cannot choose another candidate or create new predictions.
    """
    path = Path(audit_dir) / "audit.json"
    audit, pool = load_audit(audit_dir)
    decision_path = Path(decision_dir) / "decision.json"
    decision = read_json(decision_path)
    if audit["study_sha256"] != decision["study_sha256"]:
        raise ValueError("Audit pool/study differs from the displayed choice")
    if pool["decision_sha256"] not in {digest(decision_path), decision.get("frozen_choice_sha256")}:
        raise ValueError("Audit was authorized by a different frozen decision")
    tolerance = decision.get("criteria", {}).get("engineering_tolerance")
    results = []
    for row in audit["results"]:
        results.append(
            {
                **row,
                "prediction_support": prediction_support(
                    row.get("target_metrics"), tolerance=tolerance, coverage=row.get("coverage", 0)
                )
                if decision["purpose"] != "parameter_interpretation"
                else None,
            }
        )
    directory = new_directory(run_dir)
    write_json(
        directory / "audit_support.json",
        {
            "schema_version": 1,
            "study_sha256": decision["study_sha256"],
            "decision_sha256": digest(decision_path),
            "subject": decision.get("subject"),
            "audit_path": str(path.resolve()),
            "audit_sha256": digest(path),
            "results": results,
            "selection_changed": False,
            "scope": "Stored Final audit matched to predeclared criteria; exposed-data review, not reselection or new independent confirmation",
        },
    )
    return directory


def _same_interval(actual, expected):
    return isinstance(actual, dict) and {"at": {}, **actual} == {"at": {}, **expected}


def _rational_use_support(comparison, record, request):
    from .hypotheses import prediction_equations

    evidence = {"established": False, "reason": "No matching rational interval evidence for the frozen subject"}
    equations = prediction_equations(record)
    subject = record.get("subject")
    if len(equations) != 1 or not subject or subject["view"] not in {"value", "projection"}:
        return {**evidence, "reason": "Required rational interval evidence applies to one explicit prediction equation"}
    equation_hash = value_digest(equations[0])
    for analysis in comparison["analyses"]:
        result = analysis["result"]
        if (
            result.get("method") != "interpretation"
            or result.get("study_sha256") != comparison["study_sha256"]
            or result.get("outcome") != "ok"
            or not _same_interval(result.get("options", {}).get("rational_interval"), request)
        ):
            continue
        matching = [row for row in result.get("results", []) if row.get("id") == record["id"]]
        if len(matching) != 1 or matching[0].get("outcome") != "ok":
            continue
        proofs = matching[0].get("rational_interval", [])
        if len(proofs) != 1:
            continue
        proof = proofs[0]
        if (
            proof.get("equation_index") != 0
            or proof.get("subject") != subject
            or proof.get("working_equation_sha256") != equation_hash
            or not _same_interval(proof.get("request"), request)
        ):
            continue
        path = Path(analysis["path"])
        from .equation_evaluation.api import read_evaluation_result
        try:
            unchanged = path.is_file() and digest(path) == analysis["sha256"] and read_evaluation_result(path) == result
        except (OSError, ValueError, KeyError, TypeError):
            unchanged = False
        if not unchanged:
            evidence["reason"] = "Saved rational interval analysis changed or is unavailable"
            continue
        status, monotonicity = proof.get("status"), proof.get("monotonicity", {})
        established = status == "safe" and bool(proof.get("source_slice_equation_sha256"))
        reason = f"Required rational interval safety was not established: {status}"
        if established and "monotonicity" in request:
            established = (monotonicity.get("direction") == request["monotonicity"]
                           and monotonicity.get("status") == "proven")
            reason = f"Required rational interval monotonicity was not established: {monotonicity.get('status')}"
        evidence = {
            "established": established,
            "reason": "Required exact rational interval evidence established" if established else reason,
            "analysis_path": str(path.resolve()), "analysis_sha256": analysis["sha256"], "proof": proof,
        }
        if established:
            break
    return evidence


def _audit_pairs(comparison, scored_ids):
    """Keep the saved comparison direction and only pairs in the frozen scoring cohort."""
    scored = set(scored_ids)
    pairs = [[row["left"], row["right"]]
             for key in ("pairs", "unavailable_prediction_comparisons") for row in comparison.get(key, [])
             if {row["left"], row["right"]} <= scored]
    if any(left == right for left, right in pairs) or len(pairs) != len({frozenset(pair) for pair in pairs}):
        raise ValueError("Frozen comparison contains self or duplicate candidate pairs")
    return pairs


def _verify_coefficient_fits(comparison, context, record):
    """Check stored fit identity before adoption; never refit or rescore its observations."""
    from .estimation import fit_binding, read_fit

    expected = fit_binding(context)
    for analysis in comparison["analyses"]:
        result = analysis["result"]
        if result.get("result_kind") != "evidence.profile/v1":
            continue
        for item in result.get("results", []):
            if item.get("id") != record["id"] or item.get("inference_validation", {}).get("status") != "verified":
                continue
            path = item.get("fit_artifact")
            if not path or not item.get("fit_sha256"):
                raise ValueError("Named coefficient fit is missing or changed")
            read_fit(
                path, binding=expected, data_sha256=context["data_sha256"], split_sha256=context["split_sha256"],
                sha256=item["fit_sha256"],
                parent={"subject": record.get("subject"), "equation_sha256": value_digest(record["equation"]),
                        "study_sha256": comparison["study_sha256"]},
                inference_validation=item["inference_validation"],
            )


def choose_hypothesis(comparison_dir, *, run_dir, candidate_id=None, reason, retain=(), calibration_plan=None,
                      audit_ids=None):
    directory = new_directory(run_dir)
    comparison_path = Path(comparison_dir) / "comparison.json"
    comparison = _read_comparison(comparison_path)
    context, records, _, _ = load_study(comparison["study"])
    if digest(Path(comparison["study"]) / "study.json") != comparison["study_sha256"]:
        raise ValueError("Comparison evidence changed")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("A scientific/user rationale is required")
    candidates = {r["id"]: r for r in comparison["candidates"]}
    if not set(retain) <= candidates.keys() or (candidate_id is not None and candidate_id not in candidates):
        raise ValueError("Choice/retained IDs must belong to the compared pool")
    if audit_ids is not None and (
        not isinstance(audit_ids, (list, tuple)) or not audit_ids
        or any(not isinstance(name, str) for name in audit_ids)
        or len(set(audit_ids)) != len(audit_ids) or not set(audit_ids) <= candidates.keys()
    ):
        raise ValueError("Audit IDs must be nonempty, unique and belong to the compared pool")
    selected, missing, rational_evidence = None, [], None
    if candidate_id is not None:
        selected = candidates[candidate_id]
        purpose = context["purpose"]
        if purpose not in {"local_prediction", "response_comparison", "parameter_interpretation"}:
            raise ValueError("Purpose must be an explicit supported scientific use")
        if purpose == "parameter_interpretation":
            admissible = selected["requirements_eligible"]
            if admissible is False:
                raise ValueError("Required semantics/constraints exclude this coefficient interpretation")
            if admissible is None:
                missing.append("Required relation admissibility has not been evaluated for this purpose")
        elif purpose == "local_prediction":
            if not selected["eligible"]:
                raise ValueError("Cannot adopt a computationally invalid or required-constraint-ineligible predictor")
            tolerance = context["engineering_tolerance"]
            if tolerance is None:
                missing.append("No predeclared original-unit engineering tolerance")
            elif prediction_support({"rmse": selected["rmse"]}, tolerance=tolerance)["established"] is False:
                missing.append("Validation RMSE exceeds predeclared engineering tolerance")
        elif purpose == "response_comparison":
            if selected["requirements_eligible"] is False:
                raise ValueError("Required semantics/constraints exclude this response interpretation")
            if selected["requirements_eligible"] is None:
                missing.append("Required relation admissibility has not been evaluated for response use")
            support = response_support(selected.get("response_validation"), context.get("response_validation"))
            if support["established"] is not True:
                missing.append(support["reason"])
        for method in context["required_analyses"]:
            available = any(
                a["result"].get("request", {}).get("kind") == method
                and a["result"]["outcome"] == "ok"
                and any(
                    r.get("id") == candidate_id and r.get("outcome") == "ok" for r in a["result"].get("results", [])
                )
                for a in comparison["analyses"]
            )
            if not available:
                missing.append(f"Required analysis did not complete successfully: {method}")
        if request := context.get("required_rational_interval"):
            record = next(r for r in records if r["id"] == candidate_id)
            rational_evidence = _rational_use_support(comparison, record, request)
            if not rational_evidence["established"]:
                missing.append(rational_evidence["reason"])
        if context["purpose"] == "parameter_interpretation":
            _verify_coefficient_fits(comparison, context, next(r for r in records if r["id"] == candidate_id))
            quantities = precision_requirements(context)
            if not quantities:
                missing.append("No predeclared physical-quantity precision requirement")
            missing.extend(
                missing_precision(
                    comparison["analyses"],
                    candidate_id,
                    quantities,
                    estimand=context.get("parameter_target", "conditional_model"),
                )
            )
    if calibration_plan is not None:
        if context["purpose"] != "local_prediction":
            raise ValueError("Predictive calibration is a separate local_prediction-purpose choice")
        if selected is None or set(calibration_plan) != {
            "alpha",
            "exchangeability",
            "group_column",
            "observation_model",
            "max_width",
            "unit",
        }:
            raise ValueError(
                "Calibration plan fixes a predictor, alpha, independent sampling unit, assumptions and allowed full width/unit"
            )
        if (
            not 0 < calibration_plan["alpha"] < 1
            or not math.isfinite(calibration_plan["max_width"])
            or calibration_plan["max_width"] <= 0
        ):
            raise ValueError("Calibration alpha and full-width criterion must be positive and finite")
    # The Study snapshot predates later audits. Read current target-free access
    # records when freezing a choice, without reopening any Final observations.
    exposure = final_exposure(
        context["prepared"], read_json(context["prepared"]["run"]), records,
        history=context["final_history"],
    )
    if (
        selected is not None and context["purpose"] == "local_prediction"
        and context["config"]["evaluation"]["mode"] == "holdout"
        and exposure["same_data_exposed"]
        and not context["final_exposure"]["same_data_exposed"]
        and calibration_plan is None
    ):
        missing.append(
            "Final was exposed after this holdout Study was frozen; the new choice is exploratory. "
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
        "comparison_path": str(comparison_path.resolve()),
        "study_sha256": comparison["study_sha256"],
        "data_role": "selection",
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
            for key in ("engineering_tolerance", "purpose", "required_analyses", "quantity_tolerances")
        }
        if rational_evidence is not None:
            decision["criteria"]["required_rational_interval"] = context["required_rational_interval"]
            decision["rational_interval_support"] = rational_evidence
        if context["purpose"] == "response_comparison":
            decision["criteria"]["response_checks"] = context["config"]["constraints"]["response_checks"]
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
            decision["quantity_evidence"] = [
                {"analysis_path": a["path"], "analysis_sha256": a["sha256"], "question": q}
                for a in comparison["analyses"]
                for q in precision_questions(
                    a["result"], candidate_id, precision_requirements(context),
                    estimand=context.get("parameter_target", "conditional_model"),
                )
            ]
        if record["kind"] == "explicit":
            decision["equation"] = record["equation"]
        if context["purpose"] == "local_prediction":
            decision["use_scope"] = (
                "Exploratory use judgment after recorded prior Final exposure on these data. "
                "Saved Selection criteria describe these observations; this choice has no unused Final evidence. "
                "Any later independent calibration or audit must use separately identified observations."
                if exposure["same_data_exposed"] else
                "Use judgment against saved Selection criteria and the recorded Final history at choice. "
                "Audit support and observation independence are assessed separately."
            )
    write_json(directory / "decision.json", decision)
    return directory


def finalize_hypothesis(study_dir, decision_dir, *, run_dir):
    """Audit one frozen prediction view; never choose, refit, or flatten native outputs."""

    from ml_platform_core.result import RunResult

    from .hypotheses import Prediction, save_prediction

    context, records, rows, frozen_arrays = load_study(study_dir)
    decision_path = Path(decision_dir) / "decision.json"
    decision = read_json(decision_path)
    if decision["status"] != "adopt" or decision["study_sha256"] != digest(Path(study_dir) / "study.json"):
        raise ValueError("Final requires an adopted choice bound to this study")
    if digest(decision["comparison_path"]) != decision["comparison_sha256"]:
        raise ValueError("Decision comparison evidence changed")
    if decision.get("interval_sha256"):
        from .prediction_intervals import read_interval_evidence

        if not decision.get("interval_path"):
            raise ValueError("Provide the calibration artifact assessed by this use decision")
        read_interval_evidence(decision["interval_path"], decision=decision, decision_sha256=digest(decision_path))
    index = next(i for i, r in enumerate(records) if r["id"] == decision["selected_id"])
    record, row = records[index], rows[index]
    if decision.get("subject") != record.get("subject"):
        raise ValueError("Decision execution view/state differs from its evaluated subject")
    if request := context.get("required_rational_interval"):
        comparison = _read_comparison(decision["comparison_path"])
        support = _rational_use_support(comparison, record, request)
        if (decision["criteria"].get("required_rational_interval") != request or not support["established"]
                or support != decision.get("rational_interval_support")):
            raise ValueError("Adopted use lacks its frozen rational interval evidence")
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
        # A coefficient-analysis deliverable is not a deployment predictor. It
        # preserves the exact fit/question references and never opens Final.
        if row.get("requirements_eligible") is not True or not decision.get("quantity_evidence"):
            raise ValueError("Adopted coefficient use lacks its evaluated prerequisites/questions")
        for evidence in decision["quantity_evidence"]:
            if digest(evidence["analysis_path"]) != evidence["analysis_sha256"]:
                raise ValueError("Coefficient evidence changed")
            question = evidence["question"]
            if question.get("fit_artifact") and digest(question["fit_artifact"]) != question.get("fit_sha256"):
                raise ValueError("Named coefficient fit changed")
        directory = new_directory(run_dir)
        result = write_json(
            directory / "coefficient_result.json",
            {
                "schema_version": 1,
                "kind": "coefficient_analysis",
                "record": record,
                "decision": decision,
                "decision_sha256": digest(decision_path),
                "quantities": decision["quantity_evidence"],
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
    directory = new_directory(run_dir)
    schema = prediction_schema(record)
    if decision["applicability_schema"] != schema:
        raise ValueError("Decision applicability differs from evaluated source/context intersection")
    provenance = read_json(context["prepared"]["run"])
    provenance.update(problem_document(context["config"]))
    provenance["evaluation_constraint_application"] = context["constraint_application"]
    frozen = write_json(
        directory / "frozen_prediction.json",
        {"record": record, "schema": schema, "decision": decision, "decision_sha256": digest(decision_path)},
    )
    metrics, audit_artifacts, audit_reference = None, {}, {}
    role = "No Final partition in the prepared problem"
    if "final" in context["prepared"]:
        audit_directory = _score_frozen_pool(
            study_dir, directory / "audit", context, records, rows, frozen_arrays,
            [index], digest(decision_path),
        )
        audit, _ = load_audit(audit_directory)
        scored, = audit["results"]
        metrics = {**scored["target_metrics"], "coverage": scored["coverage"]}
        role = audit["final_evidence_role"]
        audit_path = audit_directory / "audit.json"
        audit_reference = {"audit_path": "audit/audit.json", "audit_sha256": digest(audit_path)}
        audit_artifacts = {
            "final_audit": audit_path,
            "final_predictions": audit_directory / "predictions.npz",
            "frozen_audit_pool": audit_directory / "frozen_pool.json",
        }
    metadata = {
        "selected_id": record["id"],
        "origin": record.get("origin", {}),
        "output_kind": record["kind"],
        "decision": decision,
        "provenance": provenance,
        "final_metrics": metrics,
        "prediction_support": prediction_support(
            metrics,
            tolerance=decision["criteria"]["engineering_tolerance"],
            coverage=metrics.get("coverage", 1.0) if metrics else 1.0,
        ),
        "decision_scope": (
            "The embedded choice preserves its recorded Final exposure and named Selection/calibration criteria. "
            "Each audit's evidence role is separate; an adopt flag does not establish independent confirmation "
            "or universal deployment approval."
        ),
        "final_evidence_role": role,
        "selected_native_check": record["native_check"],
        "frozen_prediction_sha256": digest(frozen),
        "evaluation_constraint_application": context["constraint_application"],
        **audit_reference,
    }
    bundle = save_prediction(directory / "prediction.json", Prediction(record, metadata))
    summary = write_json(directory / "result_summary.json", metadata)
    return RunResult(
        directory,
        {"final_" + k: v for k, v in (metrics or {}).items() if isinstance(v, (float, int))},
        {"model_bundle": bundle, "result_summary": summary, "frozen_model": frozen, **audit_artifacts},
        {},
        extra=metadata,
    )


def audit_hypotheses(study_dir, decision_dir, *, run_dir, external=None):
    """Audit predeclared subjects (the whole pool by default) without ranking or refit."""
    context, records, rows, frozen_arrays = load_study(study_dir)
    decision_path = Path(decision_dir) / "decision.json"
    decision = read_json(decision_path)
    comparison_path = Path(decision["comparison_path"])
    comparison = _read_comparison(comparison_path)
    if (
        decision["study_sha256"] != digest(Path(study_dir) / "study.json")
        or decision["study_sha256"] != comparison["study_sha256"]
        or digest(comparison_path) != decision["comparison_sha256"]
    ):
        raise ValueError("Frozen decision/evidence differs from this study")
    indices = list(range(len(records)))
    pair_ids = None
    if "audit_ids" in decision:
        lookup = {record["id"]: i for i, record in enumerate(records)}
        audit_ids = decision["audit_ids"]
        if not audit_ids or len(set(audit_ids)) != len(audit_ids) or not set(audit_ids) <= lookup.keys():
            raise ValueError("Decision audit IDs differ from the frozen study")
        indices = [lookup[name] for name in audit_ids]
        if "audit_pairs" in decision:
            pair_ids = _audit_pairs(comparison, audit_ids)
            if decision["audit_pairs"] != pair_ids:
                raise ValueError("Decision audit pairs differ from the frozen comparison")
    return _score_frozen_pool(
        study_dir, run_dir, context, records, rows, frozen_arrays, indices, digest(decision_path), external=external,
        comparison_hash=decision["comparison_sha256"] if pair_ids is not None else None, pair_ids=pair_ids,
    )


def score_representatives(study_dir, *, run_dir, comparison_dir=None, external=None):
    """Score fixed Selection representatives on Final or a separate observation table.

    No refit, deployment decision, or ranking by Final. Prior external exposure
    cannot be established by this function; see the recorded evidence role.
    Returns None without reading Final when no eligible representative exists.
    """
    if external is not None and comparison_dir is None:
        raise ValueError("External audit needs the original frozen comparison")
    context, records, rows, arrays = load_study(study_dir)
    lookup = {record["id"]: i for i, record in enumerate(records)}
    representatives = select_representatives(records, rows)
    selected = [record["id"] for record, _ in representatives.values()]
    prediction_comparison = frozen_prediction_comparison(context, representatives)
    if prediction_comparison and comparison_dir is None:
        raise ValueError("A declared prediction comparison needs the original frozen method comparison")
    comparison_hash, pair_ids = None, None
    if comparison_dir is not None:
        comparison_path = Path(comparison_dir) / "comparison.json"
        comparison = _read_comparison(comparison_path)
        if comparison["study_sha256"] != digest(Path(study_dir) / "study.json"):
            raise ValueError("Frozen comparison differs from this study")
        if comparison.get("display_rule") != SELECTION_REPRESENTATIVE_RULE:
            raise ValueError("Final representative audit needs a comparison with fixed method/seed subjects")
        if comparison.get("display_ids") != selected:
            raise ValueError("Frozen comparison display subjects differ from the saved Selection rule")
        if comparison.get("prediction_comparison") != prediction_comparison:
            raise ValueError("Frozen prediction comparison differs from the saved study plan")
        comparison_hash = digest(comparison_path)
        pair_ids = _audit_pairs(comparison, selected)
    if prediction_comparison and prediction_comparison["reference_id"] is None:
        raise ValueError("The declared prediction reference has no eligible Selection representative")
    if not selected:
        return None
    indices = [lookup[cid] for cid in selected]
    return _score_frozen_pool(
        study_dir, run_dir, context, records, rows, arrays, indices, None,
        comparison_hash=comparison_hash, external=external, prediction_comparison=prediction_comparison, pair_ids=pair_ids,
    )


def _prediction_comparison_rows(protocol, scored_rows, arrays, region):
    reference_id = protocol["reference_id"]
    minimum = protocol["minimum_rmse_improvement"]["value"]
    name = protocol["region"]
    n_rows = int(region.sum())
    rmse_by_id = {
        row["id"]: row.get("regions", {}).get(name, row["target_metrics"])["rmse"] for row in scored_rows
    }
    reference = next(row for row in scored_rows if row["id"] == reference_id)
    valid_reference = arrays[f"c{reference['source_index']}_valid"][region]
    reference_rmse = rmse_by_id[reference_id]
    results = []
    for row in scored_rows:
        candidate_id = row["id"]
        valid = arrays[f"c{row['source_index']}_valid"][region]
        rmse = rmse_by_id[candidate_id]
        joint_count = int((valid & valid_reference).sum())
        improvement = None
        reason = None
        if candidate_id == reference_id:
            status = "reference"
            if reference_rmse is None:
                reason = "Reference RMSE unavailable in the frozen region"
        elif not n_rows:
            status, reason = "not_assessable", "No observations in the frozen comparison region"
        elif joint_count != n_rows or rmse is None or reference_rmse is None:
            status, reason = "not_assessable", "Both predictions and RMSE must be valid on every row of the frozen region"
        else:
            improvement = reference_rmse - rmse
            status = "threshold_met" if improvement >= minimum else "threshold_not_met"
        results.append({
            "id": candidate_id, "status": status, "reason": reason, "n_joint_valid": joint_count,
            "reference_rmse": reference_rmse, "candidate_rmse": rmse, "rmse_improvement": improvement,
        })
    return results


def _score_audit_pairs(pair_ids, scored_rows, arrays, weights, regions, region_masks, *, risk=None):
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
        row = {"left": left, "right": right, "n_rows": len(weights), "array_key": None}
        if any(f"{key}_prediction" not in arrays for key in prefixes):
            row["reason"] = "At least one native output has no X-only prediction; residuals are not target losses"
        else:
            summary, values = observation_pair(
                tuple(arrays[f"{key}_prediction"] for key in prefixes),
                tuple(arrays[f"{key}_valid"] for key in prefixes),
                observed=arrays["observed"], weights=weights, sample_ids=arrays["sample_id"], group_labels=labels,
                groups=groups, segments=segments,
                risk=risk, risk_groups=arrays.get("risk_groups"),
            )
            pair_key = f"pair_{index}"
            row.update(summary, array_key=pair_key)
            arrays.update({f"{pair_key}_{key}": value for key, value in values.items()})
        results.append(row)
    return results


def _score_frozen_pool(study_dir, run_dir, context, records, rows, frozen_arrays, indices, decision_hash,
                       *, comparison_hash=None, external=None, prediction_comparison=None, pair_ids=None):
    import numpy as np

    from .data import load_prepared
    from .equation_evaluation.numerical import (
        group_metrics,
        save_input_distance,
        source_public,
        study_region_mask,
        train_range_labels,
    )
    from .hypotheses import evaluate_prediction, prediction_equations, residual_evidence
    from .metrics import comparison_weights, score_prediction

    if external is None and "final" not in context["prepared"]:
        raise ValueError("The prepared split has no Final partition; Selection is not a substitute")
    named_regions = [name for name, bounds in context.get("regions", {}).items() if name != "all" or bounds]
    evaluated_regions = dict.fromkeys(named_regions)
    if prediction_comparison:
        evaluated_regions[prediction_comparison["region"]] = None
    provenance = read_json(context["prepared"]["run"])
    external_details = {}
    if external is not None:
        external, identity = external_observation_identity(external, provenance, context.get("strata_column"),
            comparison_group_column=context.get("comparison_risk", {}).get("group_column"))
        external_details = {"external_observations": external}
    final_groups = None
    if (external is None and (context.get("input_distance") or pair_ids)
            and context.get("group_column")):
        identities = observation_index(provenance)
        final_groups = dict(zip(identities["sample_id"], identities["group"], strict=True))
    history = external["history"] if external else context["final_history"]
    comparison_evidence = {}
    if prediction_comparison:
        comparison_evidence["prediction_comparison"] = {
            "protocol": prediction_comparison,
            "history": history,
            "partition": "External" if external else "Final",
        }
    study_hash = digest(Path(study_dir) / "study.json")
    directory = new_directory(run_dir)
    frozen = write_json(
        directory / "frozen_pool.json",
        {
            "study_sha256": study_hash,
            "decision_sha256": decision_hash,
            "comparison_sha256": comparison_hash,
            "audit_result_schema": 1,
            "ids": [r["id"] for r in records],
            "scored_indices": indices,
            "scored_ids": [records[i]["id"] for i in indices],
            **({"pair_ids": pair_ids} if pair_ids is not None else {}),
            "purpose": "External observation audit only" if external else "Final audit only; not selection or adoption",
            **external_details,
            **comparison_evidence,
        },
    )
    frozen_sha256 = digest(frozen)
    strata = None
    need_source = True  # Preserve public audit inputs for output without re-reading observations.
    gaussian_eiv = ((provenance["config"].get("observation_model") or {}).get("errors") or {}).get("kind") == "gaussian_eiv"
    if external is None:
        role = _final_access_role(context, provenance, records, decision_sha256=decision_hash,
                                  frozen_pool_sha256=frozen_sha256)
        history_scope = "Local recorded history and declarations only; external prior exposure cannot be verified"
        X, y, ids, *source = load_prepared(
            context["prepared"], provenance, "final", include_source=need_source, include_observation_valid=gaussian_eiv,
        )
    else:
        role = "External observation audit"
        history_scope = "Checked IDs against the prepared observations; prior use and independence require source evidence"
        X, y, ids, strata, *source = load_external_observations(
            external, identity, provenance, include_source=need_source, include_observation_valid=gaussian_eiv,
        )
    observation_valid = source.pop() if gaussian_eiv else None
    if external is None and context.get("strata_column"):
        label_ids, labels = frozen_arrays["strata_ids"], frozen_arrays["frozen_strata"]
        lookup = dict(zip(label_ids, labels, strict=True))
        strata = np.asarray([lookup[key] for key in ids], dtype=str)
    result = []
    arrays = {"sample_id": ids, "observed": y,
              "public_inputs": source_public(X, context, source=source[0] if source else None, allow_invalid=True)}
    if observation_valid is not None:
        arrays["input_observation_valid"] = observation_valid
    if pair_ids:
        arrays["pair_inputs"] = source_public(X, context, source=source[0] if source else None, allow_invalid=True)
    distance_evidence = {}
    if context.get("input_distance"):
        distance_evidence["input_distance"] = save_input_distance(
            context, frozen_arrays, arrays, X, source=source[0] if source else None,
        )
    risk = context.get("comparison_risk", {})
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
    region_masks = {}
    if evaluated_regions:
        source_X = source[0] if source and source[0] is not None else source_input_values(X, context.get("input_geometry"))
        inputs = {"audit_X": X, "audit_source_X": source_X}
        region_masks = {name: study_region_mask(context, inputs, "audit", name) for name in evaluated_regions}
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
        if prediction_equations(record):
            prediction, valid = evaluate_prediction(record, X)
            if observation_valid is not None:
                valid &= observation_valid
            row["target_metrics"] = score_prediction(y, prediction, valid=valid, risk=risk, labels=risk_groups,
                                                     tolerance=context.get("engineering_tolerance"))
            row["coverage"] = float(valid.mean())
            row["prediction_support"] = prediction_support(
                row["target_metrics"], tolerance=context["engineering_tolerance"], coverage=row["coverage"]
            )
            for name, labels in (("strata", strata), ("train_range", range_labels)):
                if labels is None:
                    continue
                groups = group_metrics(y, prediction, valid, weights, labels, risk=risk, risk_groups=risk_groups,
                                       tolerance=context.get("engineering_tolerance"))
                row[name] = groups
                row[f"{name}_prediction_support"] = {
                    name: prediction_support(values, tolerance=context["engineering_tolerance"], coverage=values["coverage"])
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
                        metrics if n_rows else None, tolerance=context["engineering_tolerance"], coverage=coverage,
                    )
                    if not n_rows:
                        metrics["reason"] = support["reason"] = "No observations in the frozen region"
                    row["regions"][name] = {"n_rows": n_rows, "n_valid": n_valid, "coverage": coverage, **metrics}
                    row["regions_prediction_support"][name] = support
            arrays[f"c{i}_prediction"] = prediction
            arrays[f"c{i}_residual"] = y - prediction
            arrays[f"c{i}_valid"] = valid
        if record["kind"] == "implicit":
            evidence, residual, valid = residual_evidence(record, X, y, context["variables"], context["target"])
            if observation_valid is not None:
                valid &= observation_valid
                if not valid.all():
                    evidence.update(n_finite=int(valid.sum()), residual_rms=None,
                                    residual_rms_reason="Invalid source-observation or residual coverage; all rows retained")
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
            "scope": "Descriptive threshold comparison for fixed predictors on the observed audit rows",
            "results": _prediction_comparison_rows(prediction_comparison, result, arrays, region),
        })
    pairs = _score_audit_pairs(pair_ids, result, arrays, weights, named_regions, region_masks, risk=risk) if pair_ids else []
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
        "train_ranges": train_ranges,
        **({"pairs": pairs} if pair_ids is not None else {}),
        **({"region_masks": region_keys} if region_keys else {}),
        **external_details,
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
        interval_path=str(Path(interval_dir).resolve()),
        calibrated_full_width=width,
        use_scope=decision.get("use_scope", "") + (
            " " if decision.get("use_scope") else ""
        ) + (
            "Use assessment applies the frozen prediction-error and interval-width criteria only. "
            "Split-conformal coverage is marginal over calibration and future sampling under exchangeability. "
            "Conditioning on acceptance by the observed calibration width does not preserve nominal coverage; "
            "adoption is not a coverage guarantee for accepted deployments."
        ),
    )
    write_json(directory / "decision.json", decision)
    return directory

