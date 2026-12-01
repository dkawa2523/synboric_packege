"""Read saved standard runs listed in JSON and write a case-level comparison table."""

import argparse
import csv
import math
from pathlib import Path

from ml_platform_symbolic.config import load_config
from ml_platform_symbolic.data import (
    digest, input_variables, load_prepared_run, public_unit, read_json, relative_reference, write_json,
)
from ml_platform_symbolic.engines.runner import discovery_records, read_discovery_task
from ml_platform_symbolic.equation_evaluation.api import open_study_evidence
from ml_platform_symbolic.selection import (
    fixed_comparison_subjects,
    load_comparison_audit,
    read_comparison,
    selection_groups,
)
from score import read_reference_metrics, read_scored_formula


def attempt_rows(context, records, rows, audit, *, discovery=None, representative_ids=()):
    """Join saved evaluations to committed attempts and explicitly supplied subjects."""
    audit = audit or {}
    scored = {row["id"]: row for row in audit.get("results", [])}
    displayed = set(representative_ids) | scored.keys()
    reported = {}
    for entry in discovery or ():
        key = (entry["engine"], entry["seed"], entry.get("summary_sha256"))
        if key in reported:
            raise ValueError("Duplicate committed attempt in the discovery inventory")
        reported[key] = entry
    observed, subjects = {}, {}
    for key, indices in selection_groups(records, rows).items():
        group = observed[key] = [(records[index], rows[index]) for index in indices]
        for record, row in group:
            if record["id"] in displayed:
                if key in subjects:
                    raise ValueError("Multiple frozen subjects for one comparison group")
                subjects[key] = record, row
    observed_attempts = {key[:3] for key in observed}
    keys = [(*key, None) for key in reported if key not in observed_attempts]
    keys.extend(observed)
    comparison = audit.get("prediction_comparison") or {}
    compared = {row["id"]: row for row in comparison.get("results", []) if row["id"] is not None}
    attempts = []
    for key in keys:
        group = observed.get(key, ())
        subject = subjects.get(key)
        summary = (subject[0].get("origin", {}).get("summary") if subject else None) or next(
            (record["origin"]["summary"] for record, _ in group if record.get("origin", {}).get("summary")), None
        )
        planned = reported.get(key[:3])
        source = planned if planned is not None else (summary or {})
        candidates = [row for record, row in group if record.get("kind") != "native_result"]
        eligible = 0
        for row in candidates:
            score = row.get("metrics", {}).get("selection", {}).get(context["scoring"]["primary"])
            eligible += bool(row.get("eligible") and score is not None and math.isfinite(score))
        run_status = source.get("status")
        exported = source.get("exported_candidates")
        if run_status == "not_run":
            status, candidate_status, default_reason = "not_run", "unknown", "Discovery did not complete"
        elif not group and ((exported or 0) > 0 or (exported is None and run_status in {"ok", "partial"})):
            status, candidate_status, default_reason = (
                "not_evaluated", "not_evaluated", "No saved candidate evaluation for the discovery result",
            )
        elif not candidates:
            status, candidate_status, default_reason = (
                "no_eligible_candidate", "no_candidates", "No portable candidates retained",
            )
        elif not eligible or run_status in {"failed", "timeout", "blocked", "unsupported"}:
            status, candidate_status, default_reason = (
                "no_eligible_candidate", "ineligible", "No eligible finite Selection candidate",
            )
            failures = dict.fromkeys(row["reason"] for row in candidates if row.get("reason"))
            if failures:
                default_reason += ": " + "; ".join(failures)
        else:
            status, candidate_status, default_reason = (
                "representative_missing", "eligible", "No representative saved for these candidates",
            )
        candidate_id = subject[0]["id"] if subject else None
        observed_counts = candidate_status not in {"unknown", "not_evaluated"}
        entry = {
            "method": key[0], "seed": key[1], "attempt_id": key[2], "condition_sha256": key[3],
            "planned": planned is not None, "status": status,
            "planned_attempt_id": source.get("planned_attempt_id"),
            "planned_job": source.get("planned_job"), "planned_job_sha256": source.get("planned_job_sha256"),
            "run_status": run_status, "native_execution_status": source.get("native_execution_status"),
            "termination_reason": source.get("termination_reason"), "portable_status": source.get("portable_status"),
            "wall_seconds": source.get("wall_seconds"),
            "native_effective_rows": source.get("native_effective_rows"),
            "supplied_train_rows": source.get("supplied_train_rows"),
            "worker_train_rows": source.get("worker_train_rows"),
            "candidate_status": candidate_status, "candidate_count": len(candidates) if observed_counts else None,
            "eligible_candidates": eligible if observed_counts else None, "exported_candidates": exported,
            "reason": source.get("reason") or default_reason,
        }
        if subject:
            entry.update(status="audit_not_supplied", candidate_id=candidate_id, candidate_status="representative",
                         reason=source.get("reason") or "No audit supplied to this collection",
                         selection_metric=context["scoring"]["primary"],
                         selection_score=subject[1]["metrics"]["selection"][context["scoring"]["primary"]])
        if candidate_id in scored:
            result = scored[candidate_id]
            support = result.get("prediction_support", {})
            metrics = result.get("target_metrics") or {}
            metric_reason = metrics.get("reason")
            entry.update(status="scored", reason=source.get("reason") or metric_reason, coverage=result.get("coverage"),
                         metric_reason=metric_reason,
                         prediction_support=support.get("established"), criterion_metric=context["tolerance_metric"],
                         observed_score=support.get("observed_score"), maximum_error=context["engineering_tolerance"],
                         error_unit=audit["error_unit"], **{key: metrics.get(key) for key in context["scoring"]["report"]})
            entry.update({key: metrics[key] for key in ("risk", "residual_summary") if key in metrics})
        if evidence := compared.get(candidate_id):
            protocol = comparison["protocol"]
            entry.update(
                comparison_reference_id=protocol["reference_id"], comparison_region=protocol["region"],
                comparison_n_rows=comparison["n_rows"], comparison_metric=protocol["metric"],
                minimum_improvement=protocol["minimum_improvement"]["value"],
                **{f"comparison_{field}": value for field, value in evidence.items() if field != "id"},
            )
        attempts.append(entry)
    return attempts


def _subset_metrics(results, key):
    support_key = f"{key}_prediction_support"
    return {
        row["id"]: {name: {**values, "n_valid": values["residual_summary"]["n_valid"],
                          "prediction_support": row[support_key][name]}
                    for name, values in row[key].items()}
        for row in results if support_key in row
    }


def _read_case(name, spec, base, output):
    if (not isinstance(spec, dict) or "run" not in spec or set(spec) - {"run", "comparison", "audit", "reference"}
            or ("reference" in spec and "audit" not in spec)
            or any(not isinstance(value, str) or not value.strip() for value in spec.values())):
        raise ValueError(f"Case {name} needs a run path; an independent reference needs its saved audit")
    run = (base / spec["run"]).resolve()
    if not run.is_dir():
        raise ValueError(f"Run directory does not exist: {run}")
    execution_path = run / "container_execution.json"
    execution = read_json(execution_path) if execution_path.is_file() else {}
    if execution.get("status") == "running" or (execution.get("started_at") and not execution.get("finished_at")):
        raise ValueError(f"Run is still writing evidence: {run}")
    meta = {"case": name, "run": spec["run"], "execution_status": execution.get("status"),
            "execution_phase": execution.get("phase"), "execution_reason": execution.get("error")}
    comparison = (base / spec["comparison"]).resolve() if "comparison" in spec else run / "comparison"
    audit_path = (base / spec["audit"]).resolve() if "audit" in spec else None
    reference_path = (base / spec["reference"]).resolve() if "reference" in spec else None
    comparison_file = comparison / "comparison.json"
    state_path = run / "state.json"
    task = (state_path.is_file() or (run / "jobs").exists()
            or (execution.get("invocation") == "task" and comparison_file.is_file()))
    context, records, rows, representative_ids, audit = {}, [], [], [], None
    if comparison_file.is_file():
        saved = read_comparison(comparison_file)
        comparison_hash = digest(comparison_file)
        study = Path(saved["study"])
        if digest(study / "study.json") != saved["study_sha256"]:
            raise ValueError(f"Comparison study differs from the saved binding: {comparison}")
        with open_study_evidence(study) as (context, records, rows, _):
            representative_ids = fixed_comparison_subjects(saved, context, {record["id"] for record in records})
            audit = load_comparison_audit(audit_path, saved, records, comparison_hash=comparison_hash)[0] if audit_path else None
        meta.update(
            comparison_sha256=comparison_hash, study_sha256=saved["study_sha256"],
            purpose=context["purpose"], question=context["question"], data_kind=context.get("data_kind"),
            engineering_tolerance=context["engineering_tolerance"], tolerance_metric=context["tolerance_metric"], scoring=context["scoring"],
            prediction_comparison=saved.get("prediction_comparison"),
            prediction_comparison_unavailable=saved.get("prediction_comparison_unavailable"),
        )
    else:
        if ({"comparison", "audit", "reference"} & spec.keys() or execution.get("comparison_complete")
                or execution.get("status") == "comparison_finished"):
            raise ValueError(f"Requested comparison has not been published: {comparison}")
        if not task:
            return {**meta, "prepared": False, "planned_attempts": None}, [], []

    discovery = None
    prepared = context
    prepared_hash = context.get("prepared_sha256")
    if task:
        state, prepared_path = read_discovery_task(run, expected_prepared_sha256=prepared_hash)
        refs, prepared = load_prepared_run(prepared_path)
        prepared_hash = state["prepared_sha256"]
        publications, scheduled = discovery_records(run, expected_prepared_sha256=prepared_hash,
                                                    expected_summary_hashes=context.get("source_bindings"))
        if context:
            bound_attempts = {name: checksum for name, checksum in context["source_bindings"].items()
                              if Path(name).name == "engine_summary.json"}
            published_attempts = {str(Path(item["summary"]).resolve()): item["summary_sha256"] for item in publications}
            if bound_attempts != published_attempts:
                raise ValueError(f"Frozen comparison Study differs from the committed task's published attempts: {comparison}")
        discovery = [{**attempt, "engine": engine} for engine, attempts in scheduled.items() for attempt in attempts]
        if not context and "study_plan" in refs:
            plan = read_json(refs["study_plan"])
            meta.update(purpose=plan.get("purpose"), question=plan.get("question"), data_kind=plan.get("data_kind"))
    search = prepared["config"]["search"]
    meta.update(
        prepared=True, prepared_sha256=prepared_hash, planned_attempts=len(discovery) if discovery is not None else None,
        data_sha256=prepared["data_sha256"], split_sha256=prepared["split_sha256"],
        requirements_sha256=prepared.get("requirements_sha256"), partitions=prepared["partitions"],
        target_unit=prepared["target"].get("unit"), candidate_pool_policy=search.get("candidate_pool_policy"),
        wall_seconds_limit=search.get("max_wall_seconds"), images=execution.get("images"),
    )
    attempts = attempt_rows(context, records, rows, audit, discovery=discovery, representative_ids=representative_ids)
    meta.update(
        representatives=len(representative_ids),
        audit_partition=("External" if audit.get("external_observations") else "Final") if audit else None,
        audit_history=audit.get("final_history") if audit else None,
        audit_role=audit.get("final_evidence_role") if audit else None,
    )
    subsets = []
    if audit:
        meta["audit_sha256"] = digest(audit_path / "audit.json")
        meta["external_observations"] = audit.get("external_observations")
        if "deferred_final_labels" in audit:
            meta["deferred_final_labels"] = audit["deferred_final_labels"]
        if audit.get("region_masks"):
            meta["audit_regions"] = list(audit["region_masks"])
            meta["audit_region_definitions"] = {
                name: context["regions"][name] for name in meta["audit_regions"]
            }
            columns = {column for region in meta["audit_region_definitions"].values() for column in region}
            meta["audit_region_units"] = {
                v["column"]: public_unit(context, v) for v in input_variables(context) if v["column"] in columns
            }
            meta["audit_region_coordinates"] = "public inputs"
        for scope in ("strata", "train_range", "regions"):
            for candidate_id, groups in _subset_metrics(audit["results"], scope).items():
                for subset, values in groups.items():
                    subsets.append({
                        "case": name, "id": candidate_id, "scope": scope, "subset": subset,
                        "error_unit": audit.get("error_unit"), "audit_partition": meta["audit_partition"],
                        "audit_history": meta["audit_history"], "audit_role": meta["audit_role"], **values,
                    })
    if reference_path is not None:
        reference = read_json(reference_path / "reference.json")
        if (reference.get("comparison_sha256") != meta["comparison_sha256"]
                or reference.get("audit_sha256") != meta["audit_sha256"] or reference.get("scoring") != context["scoring"]
                or [row["id"] for row in reference["results"]] != [row["id"] for row in audit["results"]]):
            raise ValueError(f"Independent reference differs from the frozen comparison or audit: {reference_path}")
        metrics = read_reference_metrics(reference_path, reference, audit, audit_path)
        results = []
        for row in reference["results"]:
            if row.get("metrics") != metrics.get(row["id"]):
                raise ValueError(f"Independent reference metrics differ from the saved observations: {reference_path}")
            if reference.get("kind") == "formula" and "analysis" in row:
                directory = (reference_path / row["analysis"]).resolve()
                formula = {key: value for key, value in row.items() if key != "metrics"}
                if not directory.is_relative_to(reference_path) or read_scored_formula(directory, reference_path, row["id"]) != formula:
                    raise ValueError(f"Independent formula analysis differs from the saved score: {reference_path}")
                row = {**row, "analysis": relative_reference(output, directory)}
            results.append(row)
        meta["independent_reference"] = {**reference, "results": results}
    return meta, attempts, subsets


def collect(plan, output):
    plan = Path(plan).resolve()
    cases = load_config(plan)
    if not isinstance(cases, dict) or not cases or any(not name.strip() for name in cases):
        raise ValueError("List at least one named case in a JSON object")
    output = Path(output).resolve()
    metadata, attempts, subsets = [], [], []
    for name, spec in cases.items():
        case, rows, case_subsets = _read_case(name, spec, plan.parent, output)
        metadata.append(case)
        subsets.extend(case_subsets)
        for row in rows:
            attempts.append({
                "case": name, "purpose": case.get("purpose"), "target_unit": case.get("target_unit"),
                "audit_partition": case.get("audit_partition"), "audit_history": case.get("audit_history"),
                "audit_role": case.get("audit_role"), **row,
            })

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "summary.json", {
        "plan_sha256": digest(plan), "cases": metadata, "attempts": attempts, "audit_subsets": subsets,
    })
    heads = ["case", "method", "seed", "planned", "run_status", "candidate_status", "status",
             "purpose", "target_unit", "audit_partition", "audit_history", "audit_role"]
    case_metrics = {case["case"]: case["scoring"]["report"] for case in metadata if "scoring" in case}
    reported_metrics = dict.fromkeys(metric for metrics in case_metrics.values() for metric in metrics)
    fields = [*heads, *reported_metrics, *sorted({key for r in attempts for key in r} - set(heads) - reported_metrics.keys())]
    with (output / "attempts.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(attempts)
    subset_fields = [
        "case", "id", "scope", "subset", "error_unit", "audit_partition", "audit_history", "audit_role",
        "n_rows", "n_valid", "coverage", *reported_metrics, "criterion_metric", "observed_score",
        "maximum_error", "prediction_support", "reason", "metric_reason",
    ]
    with (output / "audit_subsets.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=subset_fields, extrasaction="ignore")
        writer.writeheader()
        for row in subsets:
            support = row["prediction_support"]
            writer.writerow({**row, **{key: None for key in reported_metrics if key not in case_metrics[row["case"]]},
                             "criterion_metric": support["criteria"]["metric"],
                             "observed_score": support["observed_score"], "maximum_error": support["criteria"]["maximum_error"],
                             "prediction_support": support["established"], "reason": support["reason"],
                             "metric_reason": row.get("reason")})
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(collect(args.plan, args.output))
