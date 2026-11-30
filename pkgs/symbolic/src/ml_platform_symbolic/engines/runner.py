"""One subprocess per engine/seed, with a hard wall limit and validated completed-iteration progress on interruption."""

from __future__ import annotations

import errno
import os
import platform
import re
import signal
import subprocess
import sys
import time
import traceback
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4

import numpy as np

from .._version import runtime_identity
from ..assets import verify_assets
from ..candidate_pool import allocate_candidates, search_activity_checks
from ..constraints import check_constraints
from ..coordinates import execution_region
from ..data import (_snapshot, atomic_open, decode_json, digest, load_partition, load_prepared,
                    load_prepared_run, new_directory, observation_index, read_json,
                    relative_reference, value_digest, write_json, write_jsonl)
from ..domains import validation_constraints, within_bounds
from ..expressions import evaluate, inspect_equation
from ..metrics import comparison_weights, prediction_metrics
from ..problem import problem_requirements, requirement_reference, working_limits
from ..profile_evidence import discovery_profile, observed_search_application, read_discovery_publication, search_application
from ..response_search import requested_response_constraints, response_enforcement
from ..units import unit_policy
from ..worker_process import stop_worker, worker_process
from .base import (DiscoveryContext, DiscoveryRequest, archive_native_outputs, effective_input_variables,
                   result_evidence)
from .progress import load_progress, save_progress
from .registry import engine_capabilities, engine_implementation, get_engine


def _projected_observation_issue(job):
    count = job.get("train_observation_projection_count", 0)
    if count:
        return (f"{count} frozen Train measurements leave the declared latent input domain or chart. "
                "Ordinary discovery requires their original coordinates; use an explicit EIV fit of a declared equation.")
    return None


def engine_input_issues(job, capabilities):
    """Check declared adapter compatibility without starting native code or loading assets."""
    with unit_policy(job):
        if reason := _projected_observation_issue(job):
            return [{"status": "unsupported", "reason": reason}]
        issues = []
        if job.get("fit_risk", "rows") not in capabilities.get("fit_risks", ["rows"]):
            issues.append({"status": "unsupported", "reason":
                f"Adapter cannot optimize the declared Train fit_risk={job['fit_risk']}; no row-weight substitution"})
        if job["limits"].get("search_target_domain") and "search_target_domain" not in capabilities.get("search_constraints", []):
            issues.append({"status": "unsupported", "reason": "Requested target-domain bounds cannot act in this adapter's search"})
        if job["limits"].get("unit_search", False):
            support = capabilities.get("unit_search")
            reason = None
            if support is None:
                reason = "Requested unit_search is unsupported; post-check-only units do not satisfy search-time use"
            elif job["limits"].get("equation_template") is not None and not support.get("templates", False):
                reason = "Requested unit_search does not support this equation template"
            else:
                from ..units import unit_dimensions
                definitions = [*effective_input_variables(job, capabilities), job["target"]]
                if any(unit_dimensions(item.get("unit")) is None for item in definitions):
                    reason = "Requested unit_search needs known input and target dimensions; unknown is not dimensionless"
                for key, allowed in support.get("choices", {}).items():
                    value = job["options"].get(key)
                    if not any(type(value) is type(item) and value == item for item in allowed):
                        reason = f"Requested unit_search conflicts with {key}={value!r}; expected {allowed}"
            if reason:
                issues.append({"status": "unsupported", "reason": reason + "; no native execution or fallback"})
        requested = requested_response_constraints(job["limits"])
        if job["limits"].get("response_mode", "search") == "search":
            missing = set(requested) - set(capabilities.get("search_constraints", []))
            if missing:
                issues.append({"status": "unsupported", "reason":
                    f"Constraints are not used during this adapter's search: {sorted(missing)}. "
                    "No filter-only fallback; use response_mode=filter only for an explicit control experiment."})
        try:
            response_enforcement(job["limits"], capabilities)
        except (ValueError, NotImplementedError) as error:
            issues.append({"status": "unsupported", "reason": str(error)})
        template = job["limits"].get("equation_template")
        if template is not None and not capabilities.get("equation_template", False):
            issues.append(
                {
                    "status": "unsupported",
                    "reason": "Required equation template is unsupported by this adapter; no native execution or unconstrained fallback",
                }
            )
        if template and template.get("slots"):
            from ..equation_templates import has_finite_template_guards

            if has_finite_template_guards(template) and not capabilities.get("template_guards"):
                issues.append({"status": "unsupported", "reason":
                               "Explicit guards on unknown template slots require hard native objective and constant fitting support"})
        device = job.get("device", "cpu")
        if device.split(":")[0] not in capabilities.get("devices", ["cpu"]):
            issues.append({"status": "failed", "reason": f"Unsupported device {device} for {job['engine']}"})
        if not set(job["operators"]) & set(capabilities["operators"]):
            issues.append({"status": "failed", "reason": "Engine supports none of the allowed operators"})
        fixed_support = capabilities.get("fixed_constants")
        if job.get("fixed_constants") and not (
            fixed_support is True or (fixed_support == "template_only" and template is not None)
        ):
            issues.append(
                {
                    "status": "unsupported",
                    "reason": "Required fixed constants are unsupported by this adapter; no native execution",
                }
            )
        if job.get("asset_manifest") and not capabilities["requires_assets"]:
            issues.append({"status": "failed", "reason": "This engine does not consume model assets"})
        if capabilities["requires_assets"] and not job.get("asset_manifest"):
            issues.append({"status": "failed", "reason": "This engine requires a fixed local model_assets manifest"})
        return issues


def discovery_request(job, *, record_use=True, capabilities=None, review_cache=None):
    """Build the Train-only request and native operator subset for every entry point."""
    if reason := _projected_observation_issue(job):
        raise ValueError(reason)
    if digest(job["prepared_run"]) != job["prepared_sha256"]:
        raise ValueError("Discovery prepared evidence changed")
    if record_use and review_cache is not None:
        raise ValueError("Execution must read its own verified Train partition")
    key = ("train", job["prepared_sha256"], job.get("fit_risk", "rows"))
    if review_cache is not None and key in review_cache:
        X, y, ids, weights = review_cache[key]
    else:
        _, provenance = load_prepared_run(job["prepared_run"])
        X, y, ids = load_prepared({"train": job["train"]}, provenance, "train", record_use=record_use)
        weights = None
        if job.get("fit_risk") == "equal_groups":
            index = observation_index(provenance)
            by_id = dict(zip(index["sample_id"], index["group"], strict=True))
            weights = comparison_weights({"aggregation": "equal_groups"}, [by_id[sample] for sample in ids], len(ids))
            weights.setflags(write=False)
        if review_cache is not None:
            review_cache[key] = X, y, ids, weights
    if capabilities is None:
        capabilities = engine_capabilities(get_engine(job["engine"]))
    supported = capabilities["operators"]
    limits = deepcopy(job["limits"])
    template = limits.pop("equation_template")
    request = DiscoveryRequest(
        X,
        y,
        ids,
        deepcopy(job["variables"]),
        deepcopy(job["target"]),
        [op for op in job["operators"] if op in supported],
        limits,
        job["seed"],
        deepcopy(job["options"]),
        deepcopy(job.get("fixed_constants", {})),
        domain=deepcopy(job.get("execution_domain")),
        equation_template=template,
        weights=weights,
        input_geometry=deepcopy(job.get("input_geometry")),
    )
    request._frozen_inputs = X, y, ids
    for array in request._frozen_inputs:
        array.setflags(write=False)
    return request


def _adapter_request(request):
    """Isolate the original Train from ordinary adapter and native work buffers."""
    copied = {}
    for name in ("X", "y", "row_ids", "weights"):
        value = getattr(request, name)
        if value is not None:
            copied[name] = value.copy()
            copied[name].setflags(write=False)
    metadata = {name: deepcopy(getattr(request, name)) for name in (
        "variables", "target", "operators", "limits", "options", "fixed_constants", "domain",
        "equation_template", "input_geometry",
    )}
    adapter = replace(request, **copied, **metadata)
    adapter._comparison_request = request
    return adapter


def discovery_context(job, directory, assets_dir=None, asset_info=None):
    """Carry the frozen coordinate and execution provenance into an adapter."""
    return DiscoveryContext(
        Path(directory), job.get("device", "cpu"), assets_dir,
        {
            "prepared_sha256": job.get("prepared_sha256"),
            "split_seed": job.get("split_seed"),
            "public_units": deepcopy(job.get("public_units", {})),
            "unit_coordinates": deepcopy(job.get("unit_coordinates")),
            "input_geometry": deepcopy(job.get("input_geometry")),
            "runtime_image_id": os.environ.get("SYMBOLIC_CONTAINER_IMAGE_ID"),
            "assets": asset_info,
            "engine": job["engine"],
        },
    )


def _review_assets(manifest, source):
    manifest_sha256 = None
    try:
        manifest_sha256 = digest(manifest)
        directory, info = verify_assets(manifest, source, expected_manifest_sha256=manifest_sha256)
        return directory, info, {"status": "passed", "manifest_sha256": manifest_sha256,
                                 "files_verified": len(info["files"])}, []
    except (ValueError, OSError) as exc:
        return None, None, {"status": "blocked", "manifest_sha256": manifest_sha256, "files_verified": None}, [
            {"status": "failed", "reason": str(exc)}]


def resolve_discovery_inputs(job, directory, *, execute=False, review_cache=None):
    """Resolve the Train request and reuse its adapter lowering in this process."""
    module = get_engine(job["engine"])
    name = job["engine"]
    capability_key = ("capabilities", name)
    if review_cache is not None and capability_key in review_cache:
        capabilities = review_cache[capability_key]
    else:
        capabilities = engine_capabilities(module)
        if review_cache is not None:
            review_cache[capability_key] = capabilities
    declared_issues = engine_input_issues(job, capabilities)
    asset_issues, adapter_issues = [], []
    assets_dir = asset_info = None
    asset_verification = {"status": "not_requested", "manifest_sha256": None, "files_verified": 0}
    manifest = job.get("asset_manifest")
    if manifest and (not execute or not declared_issues):
        source = capabilities.get("asset_engine", name)
        asset_key = ("assets", manifest, source)
        checked = review_cache.get(asset_key) if review_cache is not None else None
        if checked is None:
            checked = _review_assets(manifest, source)
            if review_cache is not None:
                review_cache[asset_key] = checked
        assets_dir, asset_info, asset_verification, asset_issues = checked
    context = discovery_context(job, directory, assets_dir, deepcopy(asset_info))
    plan = search_application(job, capabilities)
    context.constraint_plan = plan
    validator = getattr(module, "validate_request", None)
    request = None
    if _projected_observation_issue(job) or (execute and (declared_issues or asset_issues)):
        validation = "blocked"
    else:
        validation = "not_available"
        if execute or callable(validator):
            try:
                request = discovery_request(job, record_use=execute, capabilities=capabilities, review_cache=review_cache)
                if execute or review_cache is not None:
                    request = _adapter_request(request)
                    if not execute:
                        del request._comparison_request
                if callable(validator):
                    context._validation = request, validator, validator(request, context)
                    validation = "passed"
            except (ValueError, TypeError, NotImplementedError) as exc:
                validation = "blocked"
                adapter_issues.append({
                    "status": "unsupported" if isinstance(exc, NotImplementedError) else "failed",
                    "reason": str(exc),
                })
    plan["adapter_validation"] = validation
    plan["admission"] = "blocked" if declared_issues or asset_issues or adapter_issues else "accepted"
    review = {
        "declared_input_issues": declared_issues,
        "adapter_input_issues": adapter_issues,
        "adapter_validation": validation,
        "asset_input_issues": asset_issues,
        "asset_verification": asset_verification,
        "capabilities": capabilities,
        "constraint_application": plan,
        "effective_operator_subset": [op for op in job["operators"] if op in capabilities["operators"]],
        "native_input_columns": [v["column"] for v in effective_input_variables(job, capabilities)],
        "input_projection": capabilities.get("input_projection", False),
    }
    return module, request, context, review


def _review_result(job, resolved):
    unsupported = any(issue["status"] == "unsupported" for issues in (
        resolved["declared_input_issues"], resolved["adapter_input_issues"],
    ) for issue in issues)
    return {"engine": job["engine"], "seed": job["seed"], "implementation": job["implementation"],
            "prepared_sha256": job["prepared_sha256"],
            "status": ("unsupported" if unsupported else
                       "blocked" if review_reason(resolved) else "inputs_valid"),
            "input_sha256": job["review_input_sha256"], "options": job["declared_options"],
            "resolved_options": job["options"], "runtime": job["runtime"],
            "assets": job["asset_manifest"], "response_mode": job["limits"]["response_mode"], **resolved}


def review_attempt(job, directory, *, cache=None):
    """One static decision on a prepared Train partition, without recording a data use."""
    _, _, _, resolved = resolve_discovery_inputs(job, directory, review_cache=cache)
    return _review_result(job, resolved)


def review_reason(review):
    reasons = (issue["reason"] for key in ("declared_input_issues", "asset_input_issues", "adapter_input_issues")
               for issue in review[key])
    return " | ".join(dict.fromkeys(reasons))


def bind_attempt_review(job, review):
    if (review["engine"] != job["engine"] or review["seed"] != job["seed"]
            or review["prepared_sha256"] != job["prepared_sha256"]
            or review["input_sha256"] != job["review_input_sha256"] or review["implementation"] != job["implementation"]):
        raise ValueError("Static review belongs to a different implementation or discovery request")
    job["preflight"] = {"review_sha256": value_digest(review), "status": review["status"], "reason": review_reason(review),
                        "decision": {key: review[key] for key in (
                            "adapter_validation", "capabilities", "constraint_application", "effective_operator_subset",
                            "native_input_columns", "input_projection", "declared_input_issues", "adapter_input_issues",
                            "asset_input_issues", "asset_verification")}}


def verify_review_runtime(job, assets, *, resolved=None):
    from ..domains import initialize_runtime_extensions

    # A long-lived SDK process can still have the old hook objects after an
    # installed helper has changed on disk. Check their explicitly bound bytes.
    initialize_runtime_extensions(job["runtime_extensions"])
    if engine_implementation(job["engine"], runtime_identity()) != job["implementation"]:
        raise ValueError("Discovery implementation differs from this reviewed attempt")
    if assets != job["preflight"]["decision"]["asset_verification"]:
        reason = review_reason(resolved) if resolved else ""
        raise ValueError("Model asset integrity differs from this reviewed attempt" + (f": {reason}" if reason else ""))
    if resolved is not None and value_digest(_review_result(job, resolved)) != job["preflight"]["review_sha256"]:
        raise ValueError("Worker static input decision differs from this reviewed attempt")


def verify_recovery_runtime(job):
    manifest = job.get("asset_manifest")
    verification = {"status": "not_requested", "manifest_sha256": None, "files_verified": 0}
    if manifest:
        caps = engine_capabilities(get_engine(job["engine"]))
        _, _, verification, issues = _review_assets(manifest, caps.get("asset_engine", job["engine"]))
        if issues:
            raise ValueError(issues[0]["reason"])
    verify_review_runtime(job, verification)


def _worker(job_path, *, recover=False, expected_job_sha256=None):
    from .base import validate_constraint_activity

    with _snapshot(job_path, expected_job_sha256, name="Committed discovery job") as (stream, job_sha256):
        job = decode_json(stream.read())
    with unit_policy(job):
        from ..domains import initialize_runtime_extensions

        start = time.monotonic()
        summary_path = Path(job_path).with_name("native_recovery_status.json" if recover else "worker_result.json")
        result = None
        stage = "initialization"
        resolved = None
        checkpoint_errors = {"count": 0}
        try:
            initialize_runtime_extensions(job["runtime_extensions"])
            module, request, context, resolved = resolve_discovery_inputs(
                job, Path(job_path).parent, execute=not job["preflight"]["reason"])
            issues = resolved["declared_input_issues"] or resolved["asset_input_issues"] or resolved["adapter_input_issues"]
            verify_review_runtime(job, resolved["asset_verification"], resolved=resolved)
            if issues:
                write_json(
                    summary_path,
                    {"status": job["preflight"]["status"], "reason": job["preflight"]["reason"],
                     "native_execution_status": "not_started", "engine": job["engine"], "seed": job["seed"],
                     "failure_stage": stage, "capability_declaration": resolved["capabilities"]},
                )
                return
            comparison_request = request._comparison_request
            context.deadline = (
                start + request.limits["max_wall_seconds"] - min(5.0, request.limits["max_wall_seconds"] * 0.1)
            )
            def checkpoint(completed):
                try:
                    return save_progress(job_path, completed, execution_provenance,
                                         comparison_request._probe_tables, job_sha256)
                except OSError as exc:
                    checkpoint_errors.update(
                        count=checkpoint_errors["count"] + 1,
                        errno=exc.errno, reason=_failure_reason(exc),
                    )
                    # Existing adapters distinguish OSError from False (the size cap).
                    # Retain that contract and the previous readable snapshot.
                    raise

            context.checkpoint = checkpoint
            execution_provenance = {
                **deepcopy(context.provenance),
                "worker_train_rows": len(comparison_request.X),
                "supplied_train_rows": None if recover else len(request.X),
            }
            stage = "native_search"
            if recover:
                recover_native = getattr(module, "recover", None)
                if not callable(recover_native):
                    raise NotImplementedError("This adapter does not provide native recovery")
                result = recover_native(request, context)
                validate_constraint_activity(result.summary.get("constraint_activity", {}),
                                             native_execution_status=result.summary.get("native_execution_status"))
                recovered_work = bool(result.candidates or result.summary.get("native_outputs"))
                if recovered_work:
                    context.checkpoint(result)
                summary = {"status": "partial" if recovered_work else "failed",
                           "recovered_candidates": len(result.candidates), "details": result.summary}
            else:
                result = module.discover(request, context)
                stage = "candidate_persistence"
                summary = _persist_result(result, job_path, job, comparison_request, execution_provenance)
        except Exception as exc:
            traceback.print_exc()
            summary = {
                "status": "unsupported" if result is None and isinstance(exc, NotImplementedError) else "failed",
                "native_execution_status": result.summary.get("native_execution_status",
                    "completed" if result.status == "ok" else "unknown")
                if result is not None else "not_started" if stage == "initialization" or isinstance(exc, NotImplementedError) else "failed",
                "reason": _failure_reason(exc),
                "engine": job["engine"],
                "seed": job["seed"],
                "failure_stage": stage,
            }
            if result is not None:
                summary["converted_candidates"] = len(result.candidates)
                activity = result.summary.get("constraint_activity", {})
                try:
                    validate_constraint_activity(activity, native_execution_status=summary["native_execution_status"])
                except (TypeError, ValueError):
                    pass  # The rejected observation cannot establish that a constraint was applied.
                else:
                    summary["constraint_activity"] = activity
                    if isinstance(exc, OSError):
                        summary["details"] = result.summary
                summary["native_work"] = result.summary.get("native_work")
                # A partial multi-file publication has no confirmed portable count.
                summary["exported_candidates"] = None
            if isinstance(exc, OSError) and (
                result is not None or exc.errno in {errno.ENOSPC, getattr(errno, "EDQUOT", -1), errno.EROFS}
            ):
                summary["storage_error"] = {"stage": stage, "errno": exc.errno, "reason": _failure_reason(exc)}
        if resolved is not None:
            summary["capability_declaration"] = resolved["capabilities"]
        if checkpoint_errors["count"]:
            summary["checkpoint_io_error"] = checkpoint_errors
        summary["wall_seconds"] = time.monotonic() - start
        try:
            write_json(summary_path, summary)
        except OSError as exc:
            print(
                "Engine summary publication failed after "
                f"native_execution_status={summary.get('native_execution_status', 'unknown')}: {_failure_reason(exc)}",
                file=sys.stderr, flush=True,
            )
            raise


def _persist_result(result, job_path, job, request, provenance):
    X, y = request.X, request.y
    evidence = result_evidence(result, request._probe_tables, request.variables)
    decision = job["preflight"]["decision"]
    native_status = evidence.get("native_execution_status", "completed" if result.status == "ok" else "unknown")
    evidence.update(status=result.status, native_execution_status=native_status)
    search_application = observed_search_application(decision["constraint_application"], evidence)
    requested_operators = job["operators"]
    records = [asdict(c) for c in result.candidates]
    policy = job["candidate_pool_policy"]
    path = Path(job_path).with_name("candidates.jsonl")
    archive = path if policy == "all" else path.with_name("portable_candidates.jsonl")
    if policy != "all":
        write_jsonl(archive, records)
    # Apply the SAME required task checks before allocating the finite
    # comparison pool. An invalid low-loss formula must not crowd out every
    # valid one. No Selection/Final data or coefficient refit is used here;
    # compare still owns final eligibility and all selection decisions.
    constraints = validation_constraints(
        {"constraints": job["limits"], "split": {"seed": job["split_seed"]}},
        request.variables,
        request.target,
        X,
        domain=request.domain,
        observed_train=True,
    )
    qualities = {}

    def rank(candidate):
        equation = candidate["equation"]
        prediction = evaluate(equation, X, request.variables)
        metrics = prediction_metrics(y, prediction, weights=request.weights)
        checks = check_constraints(equation, request.variables, request.target, requested_operators, constraints,
                                   context={**provenance, "variables": request.variables, "target": request.target})
        checks.extend(search_activity_checks(candidate["fit"], request.limits, search_application))
        eligible = (
            all(c["status"] == "pass" for c in checks if c["required"])
            and np.isfinite(prediction).all()
            and within_bounds(prediction, request.target.get("domain")).all()
        )
        stats = inspect_equation(equation, request.variables)
        qualities[candidate["candidate_id"]] = {
            "train_checks_pass": bool(eligible),
            "train_rmse": metrics["rmse"] if metrics["rmse"] is not None else float("inf"),
            "nodes": next(check["count"] for check in checks if check["name"] == "max_nodes"),
            "working_nodes": stats["n_nodes"],
            "free_parameters": stats["n_parameters"],
        }

    if policy != "all":
        for record in records:
            rank(record)
    all_records = {record["candidate_id"]: record for record in records}
    records = allocate_candidates(records, qualities, job["max_export_candidates"], policy)
    retained_ids = {record["candidate_id"] for record in records}
    archive_native_outputs(evidence.get("native_outputs", []),
        {identifier: record["equation"] for identifier, record in all_records.items()}, retained_ids,
        stage="comparison_pool_allocation",
        reason="Accepted native output archived outside the allocated comparison pool; not selected for execution")
    write_jsonl(path, records)
    summary = {
        **evidence,
        "supplied_train_rows": provenance.get("supplied_train_rows"),
        "worker_train_rows": provenance.get("worker_train_rows"),
        "assets": provenance.get("assets"),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "device": job["device"],
        "allowed_operators": requested_operators,
        "native_operators": request.operators,
        "unavailable_search_operators": sorted(set(requested_operators) - set(request.operators)),
        "operator_policy": "unavailable_search_operators is the requested/export-capability difference, not decoder reachability; generation enforcement and context-dependent routes are specified by constraint_support and native metadata",
        "native_artifacts": {k: Path(v).resolve().relative_to(path.parent.resolve()).as_posix()
                             for k, v in result.native_artifacts.items()},
        "native_artifact_sha256": {k: digest(v) for k, v in result.native_artifacts.items()},
        "portable_status": "candidates" if records else "unavailable",
        "fixed_constants_native_support": decision["capabilities"].get("fixed_constants", "unsupported"),
        "exported_candidates": len(result.candidates),
        "selection_candidates": len(records),
        "prelimit_constraint_eligible": sum(q["train_checks_pass"] for q in qualities.values()) if qualities else None,
        "portable_candidates": archive.name,
        "portable_candidates_sha256": digest(archive),
        "candidate_pool": {
            "policy": policy,
            "emitted": len(result.candidates),
            "retained": len(records),
            "limit": None if policy == "all" else job["max_export_candidates"],
            "discarded_from_comparison_ids": sorted(
                {c.candidate_id for c in result.candidates} - {r["candidate_id"] for r in records}
            ),
            "archive_scope": "all faithfully exported native candidates, not all internal search states",
            "quality_scope": "Train/shared probes only when explicit bounded allocation is requested; compare owns final eligibility",
        },
        "truncation": "none; all faithfully emitted candidates reach common evaluation" if policy == "all" else policy,
        "engine": job["engine"],
        "seed": job["seed"],
    }
    return summary


def _recover_completed(job_path, job, directory, original, termination, *, validate=None, allow_native_recovery=True,
                       expected_job_sha256=None):
    """One recovery boundary for a timeout, crash or explicit native failure."""
    with unit_policy(job):
        completed = load_progress(job_path, job["variables"], validate=validate, expected_job_sha256=expected_job_sha256)
        recovery_available = False
        if completed is None and allow_native_recovery:
            adapter = get_engine(job["engine"])
            can_recover = getattr(adapter, "can_recover", None)
            recovery_available = callable(getattr(adapter, "recover", None)) and (
                not callable(can_recover) or can_recover(discovery_context(job, directory))
            )
        if completed is not None or recovery_available:
            verify_recovery_runtime(job)
        if recovery_available:
            # The caller has stopped/reaped the writer before this boundary. Native
            # imports run in their own bounded process, never in the orchestrator.
            recovery_limit = 60
            with (directory / "native_recovery.log").open("w", encoding="utf-8") as log:
                with worker_process([sys.executable, "-m",
                                     f"{__package__}.worker", "--recover", "--job-sha256",
                                     expected_job_sha256 or digest(job_path), str(Path(job_path).resolve())],
                                    stdout=log, stderr=subprocess.STDOUT) as recovery:
                    try:
                        recovery.wait(timeout=recovery_limit)
                    except subprocess.TimeoutExpired:
                        stop_worker(recovery)
                        original["native_recovery"] = {"status": "timeout", "wall_limit": recovery_limit}
                        return None
            recovery_status = directory / "native_recovery_status.json"
            original["native_recovery"] = read_json(recovery_status) if recovery_status.is_file() else {
                "status": "failed", "reason": f"Recovery worker exited {recovery.returncode}"}
            completed = load_progress(job_path, job["variables"], validate=validate, expected_job_sha256=expected_job_sha256)
        if completed is None or completed[0].status != "partial":
            return None
        native, native_provenance, checkpoint_sha256 = completed
        request = discovery_request(job, record_use=False)
        request._probe_tables.update(native.summary["native_probe_tables"])
        original_path = write_json(directory / "interrupted_execution.json", original)
        summary = _persist_result(native, job_path, job, request, native_provenance)
        storage_failure = termination == "storage_failure"
        storage_capacity = termination == "storage_capacity"
        summary.update(
            native_execution_status=original.get("native_execution_status", "interrupted") if storage_failure or storage_capacity
            else "failed" if termination == "native_failure" else "interrupted",
            termination_reason=termination,
            reason=("Validated saved native hypotheses; result publication failed: " if storage_failure
                    else "Validated saved native hypotheses; storage capacity stopped this attempt: " if storage_capacity
                    else "Validated saved native hypotheses; search did not complete: ")
            + original.get("reason", "unknown exit"),
            completed_progress_sha256=checkpoint_sha256,
            original_execution={**original, "artifact": original_path.name, "sha256": digest(original_path)},
            checkpoint_scope="data-only hypotheses; no optimizer/RNG resume guarantee",
            work_scope="Counts stop at the validated snapshot; in-flight work and optimizer state are not reconstructed",
        )
        if storage_failure or storage_capacity:
            summary["storage_error"] = original["storage_error"]
        return summary


def _container_oom_kills():
    """Read the attempt's private Docker cgroup v2 counter when available."""
    if not os.environ.get("SYMBOLIC_CONTAINER_IMAGE_ID") or not Path("/.dockerenv").is_file():
        return None
    try:
        if Path("/proc/self/cgroup").read_text(encoding="ascii").strip() != "0::/":
            return None
        counters = dict(line.split() for line in
                        Path("/sys/fs/cgroup/memory.events.local").read_text(encoding="ascii").splitlines())
        return int(counters["oom_kill"])
    except (OSError, KeyError, ValueError):
        return None


def planned_job(refs, provenance, engine, seed, *, common_identity=None):
    """One canonical prepared job for input review and the actual worker."""
    with unit_policy(provenance):
        cfg = provenance["config"]
        requirements = problem_requirements(provenance)
        get_engine(engine)  # Configuration error, not a partial engine failure.
        runtime = cfg["search"].get("runtimes", {}).get(engine, {})
        asset = cfg.get("model_assets", {}).get(engine, {})
        from ..domains import freeze_region, runtime_extensions

        job = {
            "runtime_extensions": runtime_extensions(),
            "prepared_run": refs["run"],
            "prepared_sha256": digest(refs["run"]),
            "split_seed": cfg["split"]["seed"],
            "public_units": cfg["data"].get("source_units", {}),
            "unit_coordinates": provenance.get("unit_coordinates"),
            "input_geometry": provenance.get("input_geometry"),
            "execution_domain": execution_region(provenance.get("input_geometry"), provenance["variables"]),
            "fixed_constants": requirements["fixed_constants"],
            "requirements_ref": requirement_reference(provenance),
            "train": refs["train"],
            "variables": provenance["variables"],
            "target": provenance["target"],
            "operators": requirements["allowed_operators"],
            "limits": {
                **working_limits(requirements, provenance),
                "max_wall_seconds": cfg["search"]["max_wall_seconds"],
                "response_mode": requirements["required_responses"]["mode"],
            },
            "seed": seed,
            "engine": engine,
            "runtime": runtime,
            "declared_options": cfg["search"]["engine_options"].get(engine, {}),
            "implementation": engine_implementation(engine, common_identity or runtime_identity()),
            "train_sha256": provenance["partition_hashes"]["train"],
            "observation_index_sha256": provenance["observation_index"]["sha256"],
            "options": cfg["search"]["engine_options"].get(engine, {}),
            "max_export_candidates": cfg["search"]["max_export_candidates"],
            "fit_risk": cfg["fit_risk"],
            "candidate_pool_policy": cfg["search"]["candidate_pool_policy"],
            "device": runtime.get("device", "cpu"),
            "asset_manifest": str(Path(asset["manifest_file"]).resolve()) if asset else None,
        }
        if job["execution_domain"]:
            freeze_region(job["execution_domain"])
        if job["limits"].get("unit_search", False):
            # Derive native settings only for a new explicit common request. Never
            # alter a stored request's options, or silently override explicit choices.
            support = engine_capabilities(get_engine(engine)).get("unit_search", {})
            job["options"] = {**support.get("defaults", {}), **job["options"]}
        train_X = None
        if ((cfg.get("observation_model") or {}).get("errors") or {}).get("kind") == "gaussian_eiv":
            train_X, _, _, valid = load_prepared(refs, provenance, "train", include_observation_valid=True, record_use=False)
            job["train_observation_projection_count"] = int(np.count_nonzero(~valid))
            job["observation_scope"] = "Frozen measured input rows, conditional prediction. A latent relation requires a named EIV fit."
        # The standalone target support has a Train-derived finite scope.
        # Response points and derivative stencils retain their own conditions.
        if job["limits"].get("search_target_domain"):
            if train_X is None:
                train_X, _, _ = load_partition(refs["train"])
            job["limits"] = validation_constraints(
                {"constraints": job["limits"], "split": cfg["split"]},
                job["variables"], job["target"], train_X, domain=job["execution_domain"],
                observed_train=True,
            )
        job["review_input_sha256"] = value_digest({
            key: value for key, value in job.items()
            if key not in {"prepared_run", "prepared_sha256", "train", "runtime_extensions", "implementation"}
        })
        return job


def discovery_job(refs, provenance, engine, seed, *, review=None, directory=None, common_identity=None):
    """Commit a new attempt identity after checking this engine, seed and implementation."""
    job = planned_job(refs, provenance, engine, seed, common_identity=common_identity)
    if review is None:
        review = review_attempt(job, Path(refs["run"]).parent if directory is None else directory)
    bind_attempt_review(job, review)
    job["attempt_id"] = uuid4().hex
    return job


def task_job_reference(root, state, engine, seed):
    """Resolve a planned job relative to the task, independent of the result directory."""
    if not isinstance(engine, str) or type(seed) is not int or f"{engine}/{seed}" not in state["jobs"]:
        raise ValueError("Discovery engine/seed is not in the committed task schedule")
    name = f"jobs/{engine}/{seed}/job.json"
    reference = state["jobs"][f"{engine}/{seed}"]
    if (reference["file"] != name or Path(engine).name != engine or engine in {".", ".."}
            or not isinstance(reference["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", reference["sha256"])):
        raise ValueError("Invalid committed discovery job reference")
    return Path(root) / name, reference["sha256"]


def _read_task_job(reference, prepared_sha256, engine, seed, *, install=None):
    """Use the exact bytes committed by the task, also in the portable result directory."""
    path, identity = reference
    with _snapshot(path, identity, name="Committed discovery job") as (stream, _):
        raw = stream.read()
    job = decode_json(raw)
    if ((job["prepared_sha256"], job["engine"], job["seed"]) != (prepared_sha256, engine, seed)
            or not isinstance(job.get("attempt_id"), str) or not re.fullmatch(r"[0-9a-f]{32}", job["attempt_id"])):
        raise ValueError("Committed discovery job differs from the planned attempt")
    if install is not None:
        if install.exists():
            if digest(install) != identity:
                raise ValueError("Discovery job differs from the committed task job")
        else:
            with atomic_open(install, mode="wb") as output:
                output.write(raw)
    return job


def archive_interrupted_worker(directory):
    worker_path = directory / "worker_result.json"
    if worker_path.is_file():
        archive = directory / "interrupted_worker_result.json"
        number = 1
        while archive.exists() or archive.is_symlink():
            archive = directory / f"interrupted_worker_result-{number}.json"
            number += 1
        worker_path.replace(archive)
        return {"artifact": archive.name, "sha256": digest(archive)}
    return None


def recover_container_discovery(run_dir, engine, seed, original):
    """Publish data-only candidates after the host confirmed its discovery writer has stopped."""
    root = Path(run_dir)
    schedule, prepared = read_discovery_task(root)
    planned = task_job_reference(root, schedule, engine, seed)
    original = container_failure(original)
    directory = root / "discover" / engine / str(seed)
    summary_path = directory / "engine_summary.json"
    job_path = directory / "job.json"
    image = os.environ.get("SYMBOLIC_CONTAINER_IMAGE_ID")
    cleanup, state = original.get("container_cleanup") or {}, original.get("container_exit") or {}
    cid = cleanup.get("container_id")
    capacity_stop = original.get("termination_reason") == "storage_capacity"
    returncode = original.get("container_returncode")
    if not (image and original.get("runtime_image_id") == image
            and cleanup.get("attempted") is True and cleanup.get("confirmed") is True
            and isinstance(cid, str) and re.fullmatch(r"[a-f0-9]{64}", cid) and cid == state.get("container_id")
            and original.get("status") == "failed" and (type(returncode) is int or capacity_stop and returncode is None)
            and (not capacity_stop or cleanup.get("stopped_confirmed") is True)
            and original.get("termination_reason") in {"container_oom_kill", "container_exit", "storage_capacity"}):
        raise ValueError("Container progress recovery requires the pinned image and confirmed stopped writer")
    prepared_sha256 = schedule["prepared_sha256"]
    job_sha256 = planned[1]
    if summary_path.exists():
        _read_task_job(planned, prepared_sha256, engine, seed)
        read_discovery_publication(summary_path, expected_job_sha256=job_sha256,
                                   expected={"prepared_sha256": prepared_sha256, "engine": engine, "seed": seed})
        return None

    start = time.monotonic()
    recovered = None
    failure = dict(original)
    had_job = job_path.exists()
    job = _read_task_job(planned, prepared_sha256, engine, seed, install=job_path)
    if archived := archive_interrupted_worker(directory):
        failure["interrupted_worker_result"] = archived
    try:
        refs, provenance = load_prepared_run(prepared, expected_sha256=prepared_sha256)
        if digest(refs["train"]) != provenance["partition_hashes"]["train"]:
            raise ValueError("Prepared train partition checksum mismatch")
        if not had_job:
            raise ValueError("No worker job was available to bind container progress")
        expected = {key: job[key] for key in (
            "prepared_sha256", "split_seed", "public_units", "unit_coordinates", "input_geometry",
        )}
        expected["runtime_image_id"] = image

        def validate(candidates, saved):
            if not isinstance(saved, dict) or any(saved.get(key) != value for key, value in expected.items()):
                raise ValueError("Container progress prepared or image provenance mismatch")

        recovered = _recover_completed(job_path, job, directory, failure, failure["termination_reason"],
                                       validate=validate, allow_native_recovery=False, expected_job_sha256=job_sha256)
        if recovered is None:
            failure["progress_error"] = "No completed candidates or original returns in the saved snapshot"
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
        failure["progress_error"] = _failure_reason(exc)
    recovery_seconds = time.monotonic() - start
    if recovered is None:
        _finalize_discovery({
            **failure, "engine": engine, "seed": seed, "exported_candidates": 0,
            "recovery_seconds": recovery_seconds,
        }, job_path, job, expected_job_sha256=job_sha256)
        return None
    recovered.update(container_returncode=returncode, container_exit=state, recovery_seconds=recovery_seconds)
    return _finalize_discovery(recovered, job_path, job, expected_job_sha256=job_sha256)


def run_discovery(prepared, engine, seed, directory):
    """Run one independent attempt to import explicitly into a Study."""
    return _run_discovery(prepared, engine, seed, directory, None)


def run_task_discovery(run_dir, engine, seed):
    """Run the exact attempt committed by this task in its owned output directory."""
    root = Path(run_dir)
    state, prepared = read_discovery_task(root)
    reference = task_job_reference(root, state, engine, seed)
    return _run_discovery(prepared, engine, seed, root / "discover" / engine / str(seed), reference)


def _run_discovery(prepared, engine, seed, directory, planned):
    if not isinstance(engine, str) or type(seed) is not int:
        raise ValueError("Discovery needs an engine name and an integer seed from the prepared plan")
    refs, provenance = load_prepared_run(prepared)
    directory = Path(directory)
    cfg = provenance["config"]
    if engine not in cfg["search"]["engines"] or seed not in cfg["search"]["seeds"]:
        raise ValueError("Discovery engine/seed is not in the prepared plan")
    if digest(refs["train"]) != provenance["partition_hashes"]["train"]:
        raise ValueError("Prepared train partition checksum mismatch")
    directory.mkdir(parents=True)
    job_path = directory / "job.json"
    if planned is None:
        job = discovery_job(refs, provenance, engine, seed, directory=directory)
        write_json(job_path, job)
        job_sha256 = digest(job_path)
    else:
        job = _read_task_job(planned, digest(refs["run"]), engine, seed, install=job_path)
        job_sha256 = planned[1]
    blocked = job["preflight"]["reason"]
    if blocked:
        reason = blocked
        status = job["preflight"]["status"]
        result = _finalize_discovery({
            "status": status, "native_execution_status": "not_started",
            "failure_stage": "initialization", "engine": engine, "seed": seed,
            "reason": reason, "exported_candidates": 0,
        }, job_path, job, expected_job_sha256=job_sha256)
        if not cfg["search"]["allow_partial_engines"]:
            raise RuntimeError(f"{engine}/{seed} {status}: {reason}; {result['summary']}")
        return result
    oom_before = _container_oom_kills()
    timed_out = False
    start = time.monotonic()
    with (directory / "worker.log").open("w", encoding="utf-8") as log:
        with worker_process(  # noqa: S603 -- fixed worker module and prepared local JSON, shell=False.
            [
                sys.executable,
                "-m",
                f"{__package__}.worker",
                "--job-sha256", job_sha256,
                str(job_path.resolve()),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as process:
            try:
                process.wait(timeout=cfg["search"]["max_wall_seconds"])
            except subprocess.TimeoutExpired:
                timed_out = True
                stop_worker(process)
    oom_after = _container_oom_kills()
    evidence = {}
    if oom_before is not None and oom_after is not None and oom_after >= oom_before:
        evidence = {"cgroup_v2_local_oom_kills": oom_after - oom_before}
    killed_with_oom = (
        evidence.get("cgroup_v2_local_oom_kills", 0) > 0 and process.returncode == -getattr(signal, "SIGKILL", 9)
    )
    worker_path = directory / "worker_result.json"
    termination = None
    if timed_out:
        termination = "hard_wall_limit"
        summary = {"status": "timeout", "native_execution_status": "interrupted",
                   "reason": "Hard wall limit; no complete native progress snapshot"}
    elif worker_path.is_file():
        summary = read_json(worker_path)
        if summary["status"] == "failed":
            if summary.get("storage_error"):
                termination = "storage_failure"
            elif summary.get("native_execution_status") not in {"completed", "not_started"}:
                termination = "native_failure"
    else:
        termination = "cgroup_oom_kill" if killed_with_oom else "native_failure"
        summary = {"status": "failed", "native_execution_status": "interrupted" if killed_with_oom else "failed",
                   "reason": "Worker terminated by SIGKILL during a recorded container OOM kill"
                   if killed_with_oom else f"Worker exited {process.returncode}; see worker.log"}
    details = {"worker_returncode": process.returncode, **evidence}
    summary.update(engine=engine, seed=seed, **details)
    if termination is not None:
        summary["termination_reason"] = termination
        recovery_started = time.monotonic()
        try:
            recovered = _recover_completed(job_path, job, directory, summary, termination,
                                           expected_job_sha256=job_sha256)
            if recovered is not None:
                summary = {**recovered, **details}
        except (ValueError, KeyError, TypeError, OSError) as exc:
            summary["progress_error"] = _failure_reason(exc)
        summary["recovery_seconds"] = time.monotonic() - recovery_started
    summary["wall_seconds"] = time.monotonic() - start
    result = _finalize_discovery(summary, job_path, job, expected_job_sha256=job_sha256)
    if summary["status"] != "ok" and not cfg["search"]["allow_partial_engines"]:
        raise RuntimeError(
            f"{engine}/{seed} {summary['status']}: {summary.get('reason', 'no portable candidates')}; {result['summary']}"
        )
    return result


def _finalize_discovery(summary, job_path, job, *, expected_job_sha256=None):
    job_path = Path(job_path)
    with _snapshot(job_path, expected_job_sha256, name="Committed discovery job") as (stream, job_sha256):
        if value_digest(decode_json(stream.read())) != value_digest(job):
            raise ValueError("Stored discovery job differs from its prepared request")
    directory = job_path.parent
    summary_path = directory / "engine_summary.json"
    summary.setdefault("runtime_image_id", os.environ.get("SYMBOLIC_CONTAINER_IMAGE_ID"))
    if summary["status"] == "failed" and summary.get("native_execution_status") == "completed":
        reason = ("Native execution returned no candidates" if summary.get("native_candidates") == 0 else
                  "Native execution completed without a confirmed portable candidate")
        summary.setdefault("reason", reason)
    summary["prepared_sha256"] = job["prepared_sha256"]
    summary["job_sha256"] = job_sha256
    summary.update(discovery_profile(job))
    if "observation_scope" in job:
        summary["observation_scope"] = job["observation_scope"]
    planned = summary["resolved_native_profile"]["constraint_application"]
    summary["constraint_application"] = observed_search_application(planned, summary)
    summary["response_enforcement"] = summary["constraint_application"].get("response_enforcement", {"effective": "not_requested"})
    summary["readiness_scope"] = (
        "this profile/run only; execution, fidelity, common admissibility and scientific adequacy are distinct"
    )
    if summary["status"] in {"ok", "partial"} or "candidate_pool" in summary:
        summary["candidates_sha256"] = digest(directory / "candidates.jsonl")
    worker_path = directory / "worker_result.json"
    if worker_path.is_file():
        write_json(worker_path, summary).replace(summary_path)
    else:
        write_json(summary_path, summary)
    result = {"summary": str(summary_path.resolve())}
    if summary["status"] in {"ok", "partial"}:
        result["candidates"] = str((directory / "candidates.jsonl").resolve())
    return result


def _failure_reason(exc):
    try:
        return f"{type(exc).__name__}: {exc}"
    except Exception:
        return f"{type(exc).__name__}: exception message unavailable (native runtime); inspect worker.log"


def prepare_discovery_task(prepared, *, run_dir, fresh_review=True):
    """Review the current environment and publish a complete schedule for this preparation."""
    from ..domains import runtime_extensions

    refs, provenance = load_prepared_run(prepared)
    root = Path(run_dir)
    if (root / "state.json").exists():
        raise ValueError("Discovery task already has a committed plan")
    jobs_directory = new_directory(root / "jobs")
    if fresh_review or "review" not in refs:
        from ..input_review import review_prepared

        review_path = write_json(jobs_directory / "input_review.json", review_prepared(refs))
    else:
        review_path = Path(refs["review"])
    review = read_json(review_path)
    prepared_sha256 = digest(refs["run"])
    if review["prepared_sha256"] != prepared_sha256:
        raise ValueError("Task input review refers to a different preparation")
    attempts = review["attempts"]
    search = provenance["config"]["search"]
    jobs = {}
    common = runtime_identity()
    for engine in search["engines"]:
        if Path(engine).name != engine or engine in {".", ".."}:
            raise ValueError("Discovery engine must name a single task path component")
        for seed in search["seeds"]:
            key = f"{engine}/{seed}"
            job = discovery_job(refs, provenance, engine, seed, review=attempts[key], common_identity=common)
            path = write_json(jobs_directory / engine / str(seed) / "job.json", job)
            jobs[key] = {"file": relative_reference(root, path), "sha256": digest(path)}
    state = {"prepare": relative_reference(root, refs["run"]), "prepared_sha256": prepared_sha256,
            "search": search, "review": relative_reference(root, review_path), "review_sha256": digest(review_path),
            "blocked": {key: reason for key, attempt in attempts.items() if (reason := review_reason(attempt))},
            "runtime_extensions": runtime_extensions(), "jobs": jobs}
    write_json(root / "state.json", state)
    return state


def read_discovery_task(root, *, expected_prepared_sha256=None):
    """Verify the scheduled preparation and search grid without reading observation rows."""
    root = Path(root)
    state_path = root / "state.json"
    if not state_path.is_file():
        raise ValueError("Discovery task is missing its committed plan")
    state = read_json(state_path)
    reference = state["prepare"]
    if not isinstance(reference, str) or not reference:
        raise ValueError("Expected the current preparation reference in the task state")
    prepared = (root / reference).resolve()
    if (not isinstance(state.get("prepared_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", state["prepared_sha256"])
            or not prepared.is_file() or (expected_prepared_sha256 is not None
                                         and expected_prepared_sha256 != state["prepared_sha256"])):
        raise ValueError("Task preparation changed or is missing")
    _, provenance = load_prepared_run(prepared, expected_sha256=state["prepared_sha256"])
    search = provenance["config"]["search"]
    keys = {f"{engine}/{seed}" for engine in search["engines"] for seed in search["seeds"]}
    if state["search"] != search or not isinstance(state.get("jobs"), dict) or state["jobs"].keys() != keys:
        raise ValueError("Discovery task plan differs from its frozen preparation or scheduled attempts")
    return state, prepared


def discovery_records(root, *, expected_prepared_sha256=None, expected_summary_hashes=None):
    """Collect scheduled attempts, retaining a record for work that never ran."""
    root = Path(root)
    state, _ = read_discovery_task(root, expected_prepared_sha256=expected_prepared_sha256)
    search = state["search"]
    execution_path = root / "container_execution.json"
    execution = read_json(execution_path) if execution_path.is_file() else {}
    preflight_not_run = set(execution.get("preflight_not_run", []))
    discoveries, summaries = [], {}
    for engine in search["engines"]:
        summaries[engine] = []
        for seed in search["seeds"]:
            reference = task_job_reference(root, state, engine, seed)
            job = _read_task_job(reference, state["prepared_sha256"], engine, seed)
            directory = root / "discover" / engine / str(seed)
            summary_file = directory / "engine_summary.json"
            bound = (expected_summary_hashes or {}).get(str(summary_file.resolve()))
            if bound is not None and not summary_file.is_file():
                raise ValueError(f"Missing published discovery evidence: {summary_file}")
            if summary_file.exists():
                publication = read_discovery_publication(summary_file, expected={
                    "prepared_sha256": state["prepared_sha256"], "engine": engine, "seed": seed},
                    expected_job_sha256=reference[1], expected_summary_sha256=bound)
                record = {**publication["summary"], "summary_path": str(summary_file),
                          "summary_sha256": publication["summary_sha256"]}
                files = {"summary": str(summary_file), "summary_sha256": publication["summary_sha256"]}
                if record["status"] in {"ok", "partial"}:
                    files["candidates"] = str(directory / "candidates.jsonl")
                discoveries.append(files)
            else:
                key = f"{engine}/{seed}"
                facts = execution.get("attempt_failures", {}).get(key)
                failure = container_failure(facts) if facts is not None else None
                if (directory.exists() and any(directory.iterdir()) or summary_file.is_symlink()
                        or failure and failure["native_execution_status"] != "not_started"
                        or not failure and execution.get("phase") == f"discover:{key}"):
                    raise ValueError(f"Discovery {key} has unpublished execution evidence; finish or recover the attempt")
                reason = (failure["reason"] if failure else job["preflight"]["reason"] or
                          ("Plan stopped before discovery because another attempt failed preflight and allow_partial_engines is false"
                           if key in preflight_not_run else "No discovery execution was recorded"))
                record = {"seed": seed, "status": "not_run", "reason": reason}
            record.update(planned_job=relative_reference(root, reference[0]), planned_job_sha256=reference[1],
                          planned_attempt_id=job["attempt_id"])
            summaries[engine].append(record)
    return discoveries, summaries


def container_failure(facts):
    """Translate transport facts to discovery status at the scientific result boundary."""
    failure = dict(facts)
    if "runtime_unavailable" in facts:
        return {**failure, "status": "blocked", "native_execution_status": "not_started",
                "reason": facts["runtime_unavailable"]}
    state = facts.get("container_exit") or {}
    storage = facts.get("storage_error")
    capacity_stop = (storage or {}).get("capacity_stop")
    oom = state.get("status") == "exited" and state.get("running") is False and state.get("oom_killed") is True
    native_status = "interrupted" if oom or capacity_stop else "unknown"
    if storage:
        native_status = "not_started" if capacity_stop and capacity_stop.get("boundary") == "before" else "unknown"
    return {**failure, "status": "failed", "native_execution_status": native_status,
            "termination_reason": "storage_capacity" if storage else "container_oom_kill" if oom else "container_exit",
            "reason": (
                f"Storage capacity interrupted this attempt: {storage.get('reason', facts.get('transport_error', 'capacity stop'))}"
                if storage else
                f"Docker reported OOMKilled for the discovery container (exit {state.get('exit_code')})" if oom else
                f"Discovery container exited with code {facts.get('container_returncode')}; inspect run and worker logs"
            )}


def summarize_discoveries(root):
    """Persist failures and returned work without scoring, selecting or reading Final."""
    import pandas as pd

    root = Path(root)
    state, _ = read_discovery_task(root)
    search = state["search"]
    prepared_sha256 = state["prepared_sha256"]
    execution = root / "container_execution.json"
    host_failures = read_json(execution).get("attempt_failures", {}) if execution.is_file() else {}
    for engine in search["engines"]:
        for seed in search["seeds"]:
            key = f"{engine}/{seed}"
            facts = host_failures.get(key)
            cleanup = (facts or {}).get("container_cleanup", {})
            if (cleanup.get("attempted") or cleanup.get("error")) and cleanup.get("confirmed") is not True:
                raise ValueError(f"Cannot summarize {engine}/{seed} while the discovery writer may still be active")
            summary = root / "discover" / engine / str(seed) / "engine_summary.json"
            if summary.is_file():
                continue
            reference = task_job_reference(root, state, engine, seed)
            job = _read_task_job(reference, prepared_sha256, engine, seed)
            failure = container_failure(facts) if facts is not None else None
            if failure is None and (reason := job["preflight"]["reason"]):
                failure = {"status": job["preflight"]["status"], "native_execution_status": "not_started",
                           "reason": reason}
            if failure is None:
                continue
            summary.parent.mkdir(parents=True, exist_ok=True)
            job_path = summary.with_name("job.json")
            _read_task_job(reference, prepared_sha256, engine, seed, install=job_path)
            if archived := archive_interrupted_worker(summary.parent):
                failure["interrupted_worker_result"] = archived
            _finalize_discovery({
                **failure, "engine": engine, "seed": seed, "exported_candidates": 0,
                "runtime_image_id": failure.get("runtime_image_id"),
            }, job_path, job, expected_job_sha256=reference[1])
    _, summaries = discovery_records(root)
    fields = ("seed", "status", "native_execution_status", "termination_reason", "worker_returncode",
              "container_returncode", "cgroup_v2_local_oom_kills", "reason", "wall_seconds",
              "exported_candidates")
    references = ("summary_path", "summary_sha256", "planned_job", "planned_job_sha256", "planned_attempt_id")
    rows = [{"engine": engine, **{key: record.get(key) for key in fields},
             **{key: record[key] for key in references if key in record}}
            for engine, records in summaries.items() for record in records]
    with atomic_open(root / "discovery_results.csv", mode="w") as stream:
        pd.DataFrame(rows).to_csv(stream, index=False)
