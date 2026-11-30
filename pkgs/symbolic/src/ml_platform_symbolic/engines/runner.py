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
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..assets import verify_assets
from ..candidate_pool import allocate_candidates, response_fit_check
from ..constraints import check_constraints
from ..coordinates import execution_region
from ..data import (digest, load_partition, load_prepared, load_prepared_run, observation_index,
                    read_json, relative_reference, value_digest, write_json, write_jsonl)
from ..domains import validation_constraints, within_bounds
from ..expressions import evaluate, inspect_equation
from ..metrics import comparison_weights, prediction_metrics
from ..problem import problem_requirements, requirement_reference, working_limits
from ..profile_evidence import observed_search_application, search_application
from ..response_search import requested_response_constraints, response_enforcement
from ..units import unit_policy
from ..worker_process import stop_worker, worker_process
from .base import DiscoveryContext, DiscoveryRequest, effective_input_variables, archive_native_outputs
from .progress import load_progress, save_progress
from .registry import get_engine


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


def discovery_request(job, *, record_use=True, capabilities=None):
    """Build the Train-only request and native operator subset for every entry point."""
    if reason := _projected_observation_issue(job):
        raise ValueError(reason)
    if digest(job["prepared_run"]) != job["prepared_sha256"]:
        raise ValueError("Discovery prepared evidence changed")
    _, provenance = load_prepared_run(job["prepared_run"])
    X, y, ids = load_prepared({"train": job["train"]}, provenance, "train", record_use=record_use)
    weights = None
    if job.get("fit_risk") == "equal_groups":
        index = observation_index(provenance)
        by_id = dict(zip(index["sample_id"], index["group"], strict=True))
        weights = comparison_weights({"aggregation": "equal_groups"}, [by_id[sample] for sample in ids], len(ids))
        weights.setflags(write=False)
    # Standard adapters consume the owned frozen observations. Native calls
    # that need a writable array must receive their own working copy.
    if capabilities is None:
        capabilities = get_engine(job["engine"]).capabilities()
    supported = capabilities["operators"]
    request = DiscoveryRequest(
        X,
        y,
        ids,
        job["variables"],
        job["target"],
        [op for op in job["operators"] if op in supported],
        job["limits"],
        job["seed"],
        job["options"],
        job.get("fixed_constants", {}),
        domain=job.get("execution_domain"),
        equation_template=job["limits"].get("equation_template"),
        weights=weights,
        input_geometry=job.get("input_geometry"),
    )
    if job["engine"] in {"pysr", "parfam", "torchsisso", "e2e", "physo"}:
        request._frozen_inputs = X, y, ids
        for array in request._frozen_inputs:
            array.setflags(write=False)
    return request


def discovery_context(job, directory, assets_dir=None, asset_info=None):
    """Carry the frozen coordinate and execution provenance into an adapter."""
    return DiscoveryContext(
        Path(directory), job.get("device", "cpu"), assets_dir,
        {
            "prepared_sha256": job.get("prepared_sha256"),
            "split_seed": job.get("split_seed"),
            "public_units": job.get("public_units", {}),
            "unit_coordinates": job.get("unit_coordinates"),
            "input_geometry": job.get("input_geometry"),
            "runtime_image_id": os.environ.get("SYMBOLIC_CONTAINER_IMAGE_ID"),
            "assets": asset_info,
            "engine": job["engine"],
        },
    )


def resolve_discovery_inputs(job, directory, *, execute=False):
    """Resolve the Train request and reuse its adapter lowering in this process."""
    module = get_engine(job["engine"])
    capabilities = module.capabilities()
    declared_issues = engine_input_issues(job, capabilities)
    asset_issues, adapter_issues = [], []
    assets_dir = asset_info = None
    manifest = job.get("asset_manifest")
    if manifest and (not execute or not declared_issues):
        try:
            assets_dir, asset_info = verify_assets(manifest, capabilities.get("asset_engine", job["engine"]))
        except (ValueError, OSError) as exc:
            asset_issues.append({"status": "failed", "reason": str(exc)})
    context = discovery_context(job, directory, assets_dir, asset_info)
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
                request = discovery_request(job, record_use=execute, capabilities=capabilities)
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
    context.provenance["constraint_plan"] = plan
    review = {
        "declared_input_issues": declared_issues,
        "adapter_input_issues": adapter_issues,
        "adapter_validation": validation,
        "asset_input_issues": asset_issues,
        "asset_verification": {
            "status": "blocked" if asset_issues else "passed" if asset_info else "not_requested",
            "manifest_sha256": asset_info["manifest_sha256"] if asset_info else None,
            "files_verified": len(asset_info["files"]) if asset_info else 0,
        },
        "capabilities": capabilities,
        "constraint_application": plan,
        "effective_operator_subset": [op for op in job["operators"] if op in capabilities["operators"]],
        "native_input_columns": [v["column"] for v in effective_input_variables(job, capabilities)],
        "input_projection": capabilities.get("input_projection", False),
    }
    return module, request, context, review


def _worker(job_path, *, recover=False):
    job = read_json(job_path)
    with unit_policy(job):
        from ..domains import initialize_runtime_extensions

        start = time.monotonic()
        summary_path = Path(job_path).with_name("native_recovery_status.json" if recover else "engine_summary.json")
        result = None
        stage = "initialization"
        resolved = None
        checkpoint_errors = {"count": 0}
        try:
            initialize_runtime_extensions(job["runtime_extensions"])
            module, request, context, resolved = resolve_discovery_inputs(job, Path(job_path).parent, execute=True)
            issues = resolved["declared_input_issues"] or resolved["asset_input_issues"] or resolved["adapter_input_issues"]
            if issues:
                write_json(
                    summary_path,
                    {**issues[0], "native_execution_status": "not_started", "engine": job["engine"], "seed": job["seed"],
                     "failure_stage": stage, "capability_declaration": resolved["capabilities"],
                     "constraint_plan": resolved["constraint_application"],
                     **({"status": "blocked"} if issues is resolved["adapter_input_issues"] else {})},
                )
                return
            requested_operators = job["operators"]
            asset_info = context.provenance["assets"]
            context.deadline = (
                start + request.limits["max_wall_seconds"] - min(5.0, request.limits["max_wall_seconds"] * 0.1)
            )
            def checkpoint(completed):
                try:
                    return save_progress(job_path, completed, context.provenance)
                except OSError as exc:
                    checkpoint_errors.update(
                        count=checkpoint_errors["count"] + 1,
                        errno=exc.errno, reason=_failure_reason(exc),
                    )
                    # Existing adapters distinguish OSError from False (the size cap).
                    # Retain that contract and the previous readable snapshot.
                    raise

            context.checkpoint = checkpoint
            stage = "native_search"
            if recover:
                recover_native = getattr(module, "recover", None)
                if not callable(recover_native):
                    raise NotImplementedError("This adapter does not provide native recovery")
                result = recover_native(request, context)
                if result.candidates:
                    context.checkpoint(result)
                summary = {"status": "partial" if result.candidates else "failed",
                           "recovered_candidates": len(result.candidates), "details": result.summary}
            else:
                result = module.discover(request, context)
                stage = "candidate_persistence"
                summary = _persist_result(result, job_path, job, request, context, asset_info, requested_operators)
        except Exception as exc:
            traceback.print_exc()
            summary = {
                "status": "unsupported" if result is None and isinstance(exc, NotImplementedError) else "failed",
                "native_execution_status": result.summary.get("native_execution_status", "completed")
                if result is not None else "not_started" if stage == "initialization" or isinstance(exc, NotImplementedError) else "failed",
                "reason": _failure_reason(exc),
                "engine": job["engine"],
                "seed": job["seed"],
                "failure_stage": stage,
            }
            if result is not None:
                summary["converted_candidates"] = len(result.candidates)
                summary["details"] = result.summary
                summary["constraint_activity"] = result.summary.get("constraint_activity", {})
                summary["native_work"] = result.summary.get("native_work")
                # A partial multi-file publication has no confirmed portable count.
                summary["exported_candidates"] = None
            if isinstance(exc, OSError) and (
                result is not None or exc.errno in {errno.ENOSPC, getattr(errno, "EDQUOT", -1), errno.EROFS}
            ):
                summary["storage_error"] = {"stage": stage, "errno": exc.errno, "reason": _failure_reason(exc)}
        if resolved is not None:
            summary["capability_declaration"] = resolved["capabilities"]
            summary["constraint_plan"] = resolved["constraint_application"]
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


def _persist_result(result, job_path, job, request, context, asset_info, requested_operators):
    X, y = request.X, request.y
    if result.summary.get("native_outputs"):
        native_context = result.summary.get("native_output_context")
        if not isinstance(native_context, dict):
            raise ValueError("Returned native records require their actual native input context")
        identity = value_digest(native_context)
        for output in result.summary["native_outputs"]:
            output["native_context_sha256"] = identity
    module = get_engine(job["engine"])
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
        {"constraints": request.limits, "split": {"seed": job.get("split_seed", request.seed)}},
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
        checks = check_constraints(equation, request.variables, request.target, requested_operators, constraints, context={**(context.provenance or {}), "variables": request.variables, "target": request.target})
        fit_check = response_fit_check(candidate["native_check"], request.limits)
        if fit_check is not None:
            checks.append(fit_check)
        eligible = (
            all(c["status"] == "pass" for c in checks if c["required"])
            and candidate["native_check"].get("passed") is not False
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
    archive_native_outputs(result.summary.get("native_outputs", []),
        {identifier: record["equation"] for identifier, record in all_records.items()}, retained_ids,
        stage="comparison_pool_allocation",
        reason="Accepted native output archived outside the allocated comparison pool; not selected for execution")
    write_jsonl(path, records)
    summary = {
        **result.summary,
        "constraint_plan": context.provenance.get("constraint_plan"),
        "assets": asset_info,
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "device": context.device,
        "allowed_operators": requested_operators,
        "native_operators": request.operators,
        "unavailable_search_operators": sorted(set(requested_operators) - set(request.operators)),
        "operator_policy": "unavailable_search_operators is the requested/export-capability difference, not decoder reachability; generation enforcement and context-dependent routes are specified by constraint_support and native metadata",
        "status": result.status,
        "native_execution_status": result.summary.get("native_execution_status", "completed"),
        "native_artifacts": {k: str(v) for k, v in result.native_artifacts.items()},
        "native_artifact_sha256": {k: digest(v) for k, v in result.native_artifacts.items()},
        "portable_status": result.summary.get("portable_status", "candidates" if records else "unavailable"),
        "fixed_constants_native_support": module.capabilities().get("fixed_constants", "unsupported"),
        "exported_candidates": len(result.candidates),
        "selection_candidates": len(records),
        "prelimit_constraint_eligible": sum(q["train_checks_pass"] for q in qualities.values()) if qualities else None,
        "portable_candidates": str(archive),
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


def _recover_completed(job_path, job, directory, original, termination, *, validate=None, allow_native_recovery=True):
    """One recovery boundary for a timeout, crash or explicit native failure."""
    with unit_policy(job):
        completed = load_progress(job_path, job["variables"], validate=validate)
        recovery_available = False
        if completed is None and allow_native_recovery:
            adapter = get_engine(job["engine"])
            can_recover = getattr(adapter, "can_recover", None)
            recovery_available = callable(getattr(adapter, "recover", None)) and (
                not callable(can_recover) or can_recover(discovery_context(job, directory))
            )
        if recovery_available:
            # The caller has stopped/reaped the writer before this boundary. Native
            # imports run in their own bounded process, never in the orchestrator.
            recovery_limit = 60
            with (directory / "native_recovery.log").open("w", encoding="utf-8") as log:
                with worker_process([sys.executable, "-m",
                                     f"{__package__}.worker", str(Path(job_path).resolve()), "--recover"],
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
            completed = load_progress(job_path, job["variables"], validate=validate)
        if completed is None or not completed[0].candidates:
            return None
        native, native_provenance, checkpoint_sha256 = completed
        request = discovery_request(job)
        context = DiscoveryContext(directory, job["device"], provenance=native_provenance)
        original_path = write_json(directory / "interrupted_execution.json", original)
        summary = _persist_result(
            native, job_path, job, request, context, native_provenance.get("assets"), job["operators"]
        )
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
            original_execution={"artifact": str(original_path), "sha256": digest(original_path), **original},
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


def discovery_job(refs, provenance, engine, seed):
    """One canonical prepared job for input review and the actual worker."""
    with unit_policy(provenance):
        cfg = provenance["config"]
        requirements = problem_requirements(provenance)
        get_engine(engine)  # Configuration error, not a partial engine failure.
        runtime = cfg["search"].get("runtimes", {}).get(engine, {})
        asset = cfg.get("model_assets", {}).get(engine, {})
        from ..domains import runtime_extensions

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
            "options": cfg["search"]["engine_options"].get(engine, {}),
            "max_export_candidates": cfg["search"]["max_export_candidates"],
            "fit_risk": cfg["fit_risk"],
            "candidate_pool_policy": cfg["search"]["candidate_pool_policy"],
            "device": runtime.get("device", "cpu"),
            "asset_manifest": str(Path(asset["manifest_file"]).resolve()) if asset else None,
        }
        if job["limits"].get("unit_search", False):
            # Derive native settings only for a new explicit common request. Never
            # alter a stored request's options, or silently override explicit choices.
            support = get_engine(engine).capabilities().get("unit_search", {})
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
        return job


def published_discovery(summary_path, prepared_sha256, engine, seed):
    """A worker-only or truncated summary has not reached the publication boundary."""
    try:
        summary = read_json(summary_path)
        return (summary.get("prepared_sha256") == prepared_sha256
                and summary.get("engine") == engine and summary.get("seed") == seed
                and summary.get("status") in {"ok", "partial", "failed", "timeout", "blocked", "unsupported"}
                and {"job_sha256", "native_execution_status", "capability_declaration",
                     "constraint_application", "response_enforcement"} <= summary.keys()
                and summary["job_sha256"] == digest(Path(summary_path).with_name("job.json"))
                and (summary["status"] not in {"ok", "partial"}
                     or summary.get("candidates_sha256") == digest(Path(summary_path).with_name("candidates.jsonl"))))
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def archive_unpublished_summary(summary_path):
    if summary_path.is_file():
        archive = summary_path.with_name("unpublished_engine_summary.json")
        number = 1
        while archive.exists() or archive.is_symlink():
            archive = summary_path.with_name(f"unpublished_engine_summary-{number}.json")
            number += 1
        summary_path.replace(archive)


def recover_container_discovery(prepared, engine, seed, directory, original):
    """Publish data-only candidates after the host confirmed its discovery writer has stopped."""
    refs, provenance = load_prepared_run(prepared)
    original = container_failure(original)
    directory = Path(directory)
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
    cfg = provenance["config"]
    if engine not in cfg["search"]["engines"] or seed not in cfg["search"]["seeds"]:
        raise ValueError("Recovery engine/seed is not in the prepared plan")
    prepared_sha256 = digest(refs["run"])
    if published_discovery(summary_path, prepared_sha256, engine, seed):
        return None
    archive_unpublished_summary(summary_path)

    start = time.monotonic()
    job = discovery_job(refs, provenance, engine, seed)
    recovered = None
    failure = dict(original)
    try:
        if digest(refs["train"]) != provenance["partition_hashes"]["train"]:
            raise ValueError("Prepared train partition checksum mismatch")
        if value_digest(read_json(job_path)) != value_digest(job):
            raise ValueError("Container progress job does not match the prepared attempt")
        expected = {key: job[key] for key in (
            "prepared_sha256", "split_seed", "public_units", "unit_coordinates", "input_geometry",
        )}
        expected["runtime_image_id"] = image

        def validate(candidates, saved):
            if not isinstance(saved, dict) or any(saved.get(key) != value for key, value in expected.items()):
                raise ValueError("Container progress prepared or image provenance mismatch")
            ids = [candidate.candidate_id for candidate in candidates]
            if (any(candidate.engine != engine or type(candidate.seed) is not int or candidate.seed != seed
                    for candidate in candidates)
                    or any(not isinstance(candidate_id, str) or not candidate_id for candidate_id in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError("Container progress candidate identity mismatch")

        recovered = _recover_completed(job_path, job, directory, failure, failure["termination_reason"],
                                       validate=validate, allow_native_recovery=False)
        if recovered is None:
            failure["progress_error"] = "No completed portable candidates in the saved snapshot"
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
        failure["progress_error"] = _failure_reason(exc)
    recovery_seconds = time.monotonic() - start
    if recovered is None:
        _finalize_discovery({
            **failure, "engine": engine, "seed": seed, "exported_candidates": 0,
            "recovery_seconds": recovery_seconds,
        }, job_path, job)
        return None
    recovered.update(container_returncode=returncode, container_exit=state, recovery_seconds=recovery_seconds)
    return _finalize_discovery(recovered, job_path, job)


def run_discovery(prepared, engine, seed, directory):
    """Search one frozen problem in the calling environment; no problem overrides."""
    if not isinstance(engine, str) or type(seed) is not int:
        raise ValueError("Discovery needs an engine name and an integer seed from the prepared plan")
    refs, provenance = load_prepared_run(prepared)
    directory = Path(directory)
    cfg = provenance["config"]
    if engine not in cfg["search"]["engines"] or seed not in cfg["search"]["seeds"]:
        raise ValueError("Discovery engine/seed is not in the prepared plan")
    if digest(refs["train"]) != provenance["partition_hashes"]["train"]:
        raise ValueError("Prepared train partition checksum mismatch")
    job = discovery_job(refs, provenance, engine, seed)
    directory.mkdir(parents=True)
    job_path = write_json(directory / "job.json", job)
    projection_issue = _projected_observation_issue(job)
    blocked = _blocked_discoveries(refs, (engine,)).get(engine)
    if blocked or projection_issue:
        reason = projection_issue or blocked
        status = "unsupported" if projection_issue else "blocked"
        result = _finalize_discovery({
            "status": status, "native_execution_status": "not_started",
            "failure_stage": "initialization", "engine": engine, "seed": seed,
            "reason": reason, "exported_candidates": 0,
        }, job_path, job)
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
    summary_path = directory / "engine_summary.json"
    termination = None
    if timed_out:
        termination = "hard_wall_limit"
        summary = {"status": "timeout", "native_execution_status": "interrupted",
                   "reason": "Hard wall limit; no complete native progress snapshot"}
    elif summary_path.is_file():
        summary = read_json(summary_path)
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
            recovered = _recover_completed(job_path, job, directory, summary, termination)
            if recovered is not None:
                summary = {**recovered, **details}
        except (ValueError, KeyError, TypeError, OSError) as exc:
            summary["progress_error"] = _failure_reason(exc)
        summary["recovery_seconds"] = time.monotonic() - recovery_started
    summary["wall_seconds"] = time.monotonic() - start
    result = _finalize_discovery(summary, job_path, job)
    if summary["status"] != "ok" and not cfg["search"]["allow_partial_engines"]:
        raise RuntimeError(
            f"{engine}/{seed} {summary['status']}: {summary.get('reason', 'no portable candidates')}; {summary_path}"
        )
    return result


def _finalize_discovery(summary, job_path, job):
    job_path = Path(job_path)
    if job_path.exists():
        if value_digest(read_json(job_path)) != value_digest(job):
            raise ValueError("Stored discovery job differs from its prepared request")
    else:
        write_json(job_path, job)
    directory = job_path.parent
    summary_path = directory / "engine_summary.json"
    summary.setdefault("runtime_image_id", os.environ.get("SYMBOLIC_CONTAINER_IMAGE_ID"))
    if summary["status"] == "failed" and summary.get("native_execution_status") == "completed":
        reason = ("Native execution returned no candidates" if summary.get("native_candidates") == 0 else
                  "Native execution completed without a confirmed portable candidate")
        summary.setdefault("reason", reason)
    summary["prepared_sha256"] = job["prepared_sha256"]
    summary["job_sha256"] = digest(job_path)
    summary["requested_constraints"] = job["limits"]
    summary["requirements_ref"] = job["requirements_ref"]
    summary["resolved_native_profile"] = {
        key: job[key] for key in ("options", "operators", "device", "candidate_pool_policy")
    }
    summary["response_mode"] = job["limits"]["response_mode"]
    summary["fit_risk"] = job["fit_risk"]
    if "observation_scope" in job:
        summary["observation_scope"] = job["observation_scope"]
    if "capability_declaration" not in summary:
        summary["capability_declaration"] = get_engine(job["engine"]).capabilities()
    planned = summary.pop("constraint_plan", None)
    if planned is None:
        planned = search_application(job, summary["capability_declaration"]) | {"admission": "not_established"}
    summary["resolved_native_profile"]["constraint_application"] = planned
    summary["constraint_application"] = observed_search_application(planned, summary)
    summary["response_enforcement"] = summary["constraint_application"].get("response_enforcement", {"effective": "not_requested"})
    summary["readiness_scope"] = (
        "this profile/run only; execution, fidelity, common admissibility and scientific adequacy are distinct"
    )
    if summary["status"] in {"ok", "partial"}:
        summary["candidates_sha256"] = digest(directory / "candidates.jsonl")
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


def _blocked_discoveries(refs, engines):
    review = read_json(refs["review"])["engines"] if "review" in refs else {}
    blocked = {}
    for engine in engines:
        reasons = [issue["reason"]
                   for key in ("declared_input_issues", "adapter_input_issues", "asset_input_issues")
                   for issue in review.get(engine, {}).get(key, [])]
        if reasons:
            blocked[engine] = " | ".join(dict.fromkeys(reasons))
    return blocked


def discovery_state(prepared, *, root):
    """Project one prepared problem and its saved review into the execution schedule."""
    from ..domains import runtime_extensions

    refs, provenance = load_prepared_run(prepared)
    search = provenance["config"]["search"]
    plan = read_json(refs["study_plan"]) if "study_plan" in refs else {}
    return {"prepare": relative_reference(root, refs["run"]), "prepared_sha256": digest(refs["run"]),
            "search": search, "blocked": _blocked_discoveries(refs, search["engines"]),
            "study_plan": plan, "study_plan_sha256": value_digest(plan),
            "runtime_extensions": runtime_extensions()}


def discovery_records(prepared, root):
    """Collect scheduled attempts, retaining a record for work that never ran."""
    from ..data import load_prepared_run

    _, provenance = load_prepared_run(prepared)
    cfg = provenance["config"]
    root = Path(root)
    discoveries, summaries = [], {}
    for engine in cfg["search"]["engines"]:
        summaries[engine] = []
        for seed in cfg["search"]["seeds"]:
            directory = root / "discover" / engine / str(seed)
            summary_file = directory / "engine_summary.json"
            if summary_file.exists():
                record = read_json(summary_file)
                discoveries.append({"summary": str(summary_file), "candidates": str(directory / "candidates.jsonl")})
            else:
                record = {"seed": seed, "status": "not_run", "reason": "Discovery did not complete"}
            summaries[engine].append({**record, "summary_path": str(summary_file)})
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


def summarize_discoveries(prepared, root):
    """Persist failures and returned work without scoring, selecting or reading Final."""
    import pandas as pd

    from ..data import load_prepared_run

    refs, provenance = load_prepared_run(prepared)
    root = Path(root)
    search = provenance["config"]["search"]
    blocked = _blocked_discoveries(refs, search["engines"])
    execution = root / "container_execution.json"
    host_failures = read_json(execution).get("attempt_failures", {}) if execution.is_file() else {}
    prepared_sha256 = digest(refs["run"])
    for engine in search["engines"]:
        for seed in search["seeds"]:
            facts = host_failures.get(f"{engine}/{seed}")
            cleanup = (facts or {}).get("container_cleanup", {})
            if (cleanup.get("attempted") or cleanup.get("error")) and cleanup.get("confirmed") is not True:
                raise ValueError(f"Cannot summarize {engine}/{seed} while the discovery writer may still be active")
            failure = container_failure(facts) if facts is not None else None
            if failure is None and engine in blocked:
                failure = {"status": "blocked", "native_execution_status": "not_started",
                           "reason": blocked[engine]}
            summary = root / "discover" / engine / str(seed) / "engine_summary.json"
            if failure is None or published_discovery(summary, prepared_sha256, engine, seed):
                continue
            summary.parent.mkdir(parents=True, exist_ok=True)
            archive_unpublished_summary(summary)
            _finalize_discovery({
                **failure, "engine": engine, "seed": seed, "exported_candidates": 0,
                "runtime_image_id": failure.get("runtime_image_id"),
            }, summary.with_name("job.json"), discovery_job(refs, provenance, engine, seed))
    _, summaries = discovery_records(refs, root)
    fields = ("seed", "status", "native_execution_status", "termination_reason", "worker_returncode",
              "container_returncode", "cgroup_v2_local_oom_kills", "reason", "wall_seconds",
              "exported_candidates", "summary_path")
    rows = [{"engine": engine, **{key: record.get(key) for key in fields}}
            for engine, records in summaries.items() for record in records]
    pd.DataFrame(rows).to_csv(root / "discovery_results.csv", index=False)
    write_json(root / "discovery_results.json", {"results": rows, "selection_performed": False, "final_accessed": False})
