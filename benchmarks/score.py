"""Score frozen Selection representatives on Final or a separate observation table.

No discovery, refit, calibration, deployment choice or Final-based selection.
Study history must describe actual prior exposure; this entry never upgrades it.
"""
import argparse
import csv
import math
from itertools import product
from pathlib import Path

from ml_platform_symbolic import compare_equations, export_outputs, score_representatives
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.equation_evaluation.api import open_study_evidence
from ml_platform_symbolic.selection import SELECTION_REPRESENTATIVE_RULE, load_audit


def read_saved_audit(study, comparison, audit_dir, records, *, saved=None):
    """Verify saved audit subjects and hashes without opening the observation source."""
    path = Path(comparison) / "comparison.json"
    if saved is None:
        saved = read_json(path)
    audit, pool = load_audit(audit_dir)
    ids = {record["id"]: index for index, record in enumerate(records)}
    scoped = saved.get("display_ids")
    if (
        saved.get("display_rule") != SELECTION_REPRESENTATIVE_RULE
        or not isinstance(scoped, list)
        or any(not isinstance(item, str) or item not in ids for item in scoped)
        or len(set(scoped)) != len(scoped)
        or pool.get("decision_sha256") is not None
        or pool.get("comparison_sha256") != digest(path)
        or audit["study_sha256"] != saved["study_sha256"]
        or audit["study_sha256"] != digest(Path(study) / "study.json")
        or pool["ids"] != list(ids)
        or pool.get("scored_ids") != scoped
        or pool.get("scored_indices") != [ids.get(item) for item in scoped]
        or [row["id"] for row in audit["results"]] != scoped
        or (audit.get("prediction_comparison") or {}).get("protocol") != saved.get("prediction_comparison")
        or audit.get("selection_changed") is not False
        or audit.get("refit") is not False
    ):
        raise ValueError("Stored audit differs from the frozen representative comparison")
    return audit, pool


def attempt_rows(context, records, rows, audit, *, discovery=None, representative_ids=()):
    """Join saved observations to the configured method/seed grid for native studies."""
    audit = audit or {}
    scored = {row["id"]: row for row in audit.get("results", [])}
    displayed = set(representative_ids) | scored.keys()
    reported = {}
    for entry in discovery or ():
        key = (entry["engine"], entry["seed"])
        if key in reported:
            raise ValueError("Duplicate method/seed in the discovery inventory")
        reported[key] = entry
    observed, subjects = {}, {}
    native_study = discovery is not None
    for record, row in zip(records, rows, strict=True):
        origin = record.get("origin", {})
        key = (origin.get("engine"), origin.get("seed"))
        observed.setdefault(key, []).append((record, row))
        native_study |= bool(origin.get("prepared_run") and origin.get("summary"))
        if record["id"] in displayed:
            if key in subjects:
                raise ValueError("Multiple frozen subjects for one method/seed")
            subjects[key] = record, row
    search = context.get("config", {}).get("search", {})
    planned = dict.fromkeys(product(search.get("engines", ()), search.get("seeds", ()))) if native_study else {}
    keys = dict.fromkeys([*planned, *reported, *observed])
    comparison = audit.get("prediction_comparison") or {}
    compared = {row["id"]: row for row in comparison.get("results", [])}
    attempts = []
    for key in keys:
        group = observed.get(key, ())
        subject = subjects.get(key)
        summary = (subject[0].get("origin", {}).get("summary") if subject else None) or next(
            (record["origin"]["summary"] for record, _ in group if record.get("origin", {}).get("summary")), None
        )
        source = summary or reported.get(key, {})
        candidates = [row for record, row in group if record.get("kind") != "native_result"]
        eligible = 0
        for row in candidates:
            rmse = row.get("metrics", {}).get("selection", {}).get("rmse")
            eligible += bool(row.get("eligible") and rmse is not None and math.isfinite(rmse))
        run_status = source.get("status")
        exported = source.get("exported_candidates")
        if not group and not source:
            status, candidate_status, default_reason = "missing_attempt", "unknown", "No saved discovery result"
        elif run_status == "not_run":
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
            "method": key[0], "seed": key[1], "planned": key in planned, "status": status,
            "run_status": run_status, "native_execution_status": source.get("native_execution_status"),
            "termination_reason": source.get("termination_reason"), "portable_status": source.get("portable_status"),
            "wall_seconds": source.get("wall_seconds"),
            "candidate_status": candidate_status, "candidate_count": len(candidates) if observed_counts else None,
            "eligible_candidates": eligible if observed_counts else None, "exported_candidates": exported,
            "reason": source.get("reason") or default_reason,
        }
        if subject:
            entry.update(status="representative_unscored", candidate_id=candidate_id, candidate_status="representative",
                         reason=source.get("reason") or "No saved audit for the frozen representative",
                         selection_rmse=subject[1]["metrics"]["selection"]["rmse"])
        if candidate_id in scored:
            result = scored[candidate_id]
            support = result.get("prediction_support", {})
            tolerance_field = "external_rmse_max" if audit.get("external_observations") else "final_rmse_max"
            metrics = dict(result.get("target_metrics") or {})
            metric_reason = metrics.pop("reason", None)
            entry.update(status="scored", reason=source.get("reason") or metric_reason, coverage=result.get("coverage"),
                         metric_reason=metric_reason,
                         prediction_support=support.get("established"),
                         error_unit=audit.get("error_unit", context.get("target", {}).get("unit")),
                         **{tolerance_field: context.get("engineering_tolerance")}, **metrics)
        if evidence := compared.get(candidate_id):
            protocol = comparison["protocol"]
            entry.update(
                comparison_reference_id=protocol["reference_id"], comparison_region=protocol["region"],
                comparison_n_rows=comparison["n_rows"], minimum_rmse_improvement=protocol["minimum_rmse_improvement"]["value"],
                **{f"comparison_{field}": value for field, value in evidence.items() if field != "id"},
            )
        attempts.append(entry)
    return attempts


def _subset_metrics(results, key):
    support_key = f"{key}_prediction_support"
    return {
        row["id"]: {name: {**values, "prediction_support": row[support_key][name]}
                    for name, values in row[key].items()}
        for row in results if support_key in row
    }


def main(study, output, *, evaluations=(), comparison=None, saved_audit=None, external=None):
    if saved_audit is not None and comparison is None:
        raise ValueError("Reusing an audit requires its original frozen comparison")
    if external is not None and (comparison is None or saved_audit is not None):
        raise ValueError("External scoring requires the original comparison and a new audit")
    output.mkdir(parents=True, exist_ok=False)
    supplement = None
    if comparison is None:
        comparison = compare_equations(study, run_dir=output / "comparison", by_method=True, evaluations=evaluations)
        saved = read_json(comparison / "comparison.json")
    else:
        saved = read_json(comparison / "comparison.json")
        study = Path(saved["study"])
        if evaluations:
            supplement = compare_equations(study, run_dir=output / "comparison", pair_ids=saved["display_ids"],
                                           evaluations=evaluations)
    if saved_audit is None:
        audit_dir = score_representatives(study, run_dir=output / "test", comparison_dir=comparison, external=external)
        context, records, rows, _ = load_study(study)
    else:
        audit_dir = saved_audit
        with open_study_evidence(study) as evidence:
            context, records, rows = evidence[:3]
    if audit_dir is None:
        audit = {"results": [], "final_evidence_role": "Not scored: no eligible Selection representative",
                 "final_history": context.get("final_history", "unknown"), "history_scope": "Final was not accessed"}
    else:
        audit, _ = read_saved_audit(study, comparison, audit_dir, records, saved=saved)
    external_details = audit.get("external_observations")
    partition = "External" if external_details else "Final" if audit_dir is not None else None
    prediction_comparison = audit.get("prediction_comparison")
    study_path = Path(study)
    inventory = study_path.parent / "discovery_results.json"
    discovery = read_json(inventory)["results"] if study_path.parent.name == "calculation" and inventory.is_file() else None
    attempts = attempt_rows(context, records, rows, audit, discovery=discovery, representative_ids=saved["display_ids"])
    summary = {"partition": partition, "role": audit["final_evidence_role"],
               "history": audit["final_history"], "history_scope": audit["history_scope"],
               "final_accessed": partition == "Final",
               "final_read_in_this_run": partition == "Final" and saved_audit is None,
               "group_column": context.get("group_column"), "partitions": context.get("partitions"),
               "selection_changed": False, "refit": False, "attempts": attempts,
               "strata": _subset_metrics(audit["results"], "strata")}
    if external_details:
        summary.update(external_observations=external_details, external_read_in_this_run=saved_audit is None)
    if prediction_comparison:
        summary["prediction_comparison"] = prediction_comparison
    if "train_ranges" in audit:
        summary["train_ranges"] = audit["train_ranges"]
        summary["train_range_metrics"] = _subset_metrics(audit["results"], "train_range")
    if "region_masks" in audit:
        summary["region_masks"] = audit["region_masks"]
        summary["regions"] = _subset_metrics(audit["results"], "regions")
    write_json(output / "summary.json", summary)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({k for row in summary["attempts"] for k in row}))
        writer.writeheader()
        writer.writerows(summary["attempts"])
    export_outputs(comparison, output_dir=output / "output", audit_dir=audit_dir,
                   supplemental_comparison=supplement, representatives_only=True)
    print(f"Test results: {output}; {summary['role']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--study", type=Path, help="Freeze from a saved Selection study before reading Final")
    source.add_argument("--comparison", type=Path, help="Use the method/seed representatives of a saved comparison")
    parser.add_argument("--output", type=Path, required=True)
    audit = parser.add_mutually_exclusive_group()
    audit.add_argument("--audit", type=Path, help="Reuse a completed test/ audit with its original --comparison")
    audit.add_argument("--external", type=Path, help="Separate observation plan JSON with the original --comparison")
    parser.add_argument("--evaluation", type=Path, action="append", default=[],
                        help="Existing same-study interpretation result with fixed shared paths; repeatable")
    args = parser.parse_args()
    main(args.study, args.output, evaluations=args.evaluation, comparison=args.comparison,
         saved_audit=args.audit, external=args.external)
