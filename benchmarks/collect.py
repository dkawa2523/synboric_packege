"""Read saved standard runs listed in JSON and write a case-level comparison table."""

import argparse
import csv
from pathlib import Path

from ml_platform_symbolic.config import load_config
from ml_platform_symbolic.data import digest, input_variables, public_unit, read_json, relative_reference, value_digest, write_json
from ml_platform_symbolic.equation_evaluation.api import open_study_evidence
from ml_platform_symbolic.problem import load_problem
from ml_platform_symbolic.selection import (
    SELECTION_REPRESENTATIVE_RULE,
    fixed_comparison_subjects,
    load_comparison_audit,
    read_comparison,
)
from score import _subset_metrics, attempt_rows, read_discovery, read_reference_metrics, read_scored_formula


def _read_case(name, spec, base, output):
    if (not isinstance(spec, dict) or "run" not in spec or set(spec) - {"run", "comparison", "audit", "score"}
            or {"audit", "score"} <= spec.keys()
            or any(not isinstance(value, str) or not value.strip() for value in spec.values())):
        raise ValueError(f"Case {name} needs a run path, optional comparison, and at most one audit or score path")
    run = (base / spec["run"]).resolve()
    if not run.is_dir():
        raise ValueError(f"Run directory does not exist: {run}")
    execution_path = run / "container_execution.json"
    execution = read_json(execution_path) if execution_path.is_file() else {}
    if execution.get("status") == "running":
        raise ValueError(f"Run is still writing evidence: {run}")
    meta = {"case": name, "run": spec["run"], "execution_status": execution.get("status"),
            "execution_phase": execution.get("phase"), "execution_reason": execution.get("error")}
    comparison = (base / spec["comparison"]).resolve() if "comparison" in spec else run / "comparison"
    audit_path = (base / spec["audit"]).resolve() if "audit" in spec else None
    score_path = (base / spec["score"]).resolve() if "score" in spec else None
    score = read_json(score_path / "summary.json") if score_path is not None else None
    if score is not None and score.get("audit_sha256"):
        audit_path = score_path / "test"
    comparison_file = comparison / "comparison.json"
    state_path = run / "state.json"
    state = read_json(state_path) if state_path.is_file() else None
    context, records, rows, representative_ids, audit = {}, [], [], [], None
    if comparison_file.is_file():
        saved = read_comparison(comparison_file)
        comparison_hash = digest(comparison_file)
        study = Path(saved["study"])
        if digest(study / "study.json") != saved["study_sha256"]:
            raise ValueError(f"Comparison study differs from the saved binding: {comparison}")
        with open_study_evidence(study) as (context, records, rows, _):
            prepared_path = Path(context["prepared"]["run"])
            representative_ids = fixed_comparison_subjects(saved, context, {record["id"] for record in records})
            audit = load_comparison_audit(audit_path, saved, records, comparison_hash=comparison_hash)[0] if audit_path else None
        meta.update(
            comparison_sha256=comparison_hash, study_sha256=saved["study_sha256"],
            purpose=context["purpose"], question=context["question"], data_kind=context.get("data_kind"),
            engineering_tolerance=context.get("engineering_tolerance"),
            prediction_comparison=saved.get("prediction_comparison"),
        )
    else:
        if ({"comparison", "audit", "score"} & spec.keys() or execution.get("comparison_complete")
                or execution.get("status") == "comparison_finished"):
            raise ValueError(f"Requested comparison has not been published: {comparison}")
        prepared_path = (run / state["prepare"]).resolve() if state is not None else run / "prepare/run.json"
        if state is not None:
            plan = state["study_plan"]
            if state["study_plan_sha256"] != value_digest(plan):
                raise ValueError(f"Saved study plan differs from its checksum: {state_path}")
            meta.update(purpose=plan.get("purpose"), question=plan.get("question"), data_kind=plan.get("data_kind"))
    if not prepared_path.is_file():
        if comparison_file.is_file() or state is not None:
            raise ValueError(f"No frozen preparation for the requested comparison: {run}")
        return {**meta, "prepared": False, "planned_attempts": None}, [], []

    prepared = load_problem(prepared_path)
    prepared_hash = digest(prepared_path)
    if state is not None and prepared_hash != state["prepared_sha256"]:
        raise ValueError(f"Frozen preparation differs from the launcher state: {state_path}")
    if context and (context["prepared_sha256"] != prepared_hash
                    or saved.get("display_rule") != SELECTION_REPRESENTATIVE_RULE):
        raise ValueError(f"Comparison does not match the frozen preparation or method representatives: {comparison}")
    cfg = prepared["config"]
    search = cfg["search"]
    meta.update(
        prepared=True, prepared_sha256=prepared_hash, planned_attempts=len(search["engines"]) * len(search["seeds"]),
        data_sha256=prepared["data_sha256"], split_sha256=prepared["split_sha256"],
        requirements_sha256=prepared.get("requirements_sha256"), partitions=prepared["partitions"],
        target_unit=prepared["target"].get("unit"), candidate_pool_policy=search.get("candidate_pool_policy"),
        wall_seconds_limit=search.get("max_wall_seconds"), images=execution.get("images"),
    )
    discovery = read_discovery(run, prepared_hash, search, context, records)
    attempts = attempt_rows(
        {**context, "config": cfg}, records, rows, audit, discovery=discovery, representative_ids=representative_ids,
    )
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
    if score is not None:
        if (score.get("comparison_sha256") != meta["comparison_sha256"]
                or score.get("audit_sha256") != meta.get("audit_sha256")):
            raise ValueError(f"Saved score differs from the frozen comparison or audit: {score_path}")
        if audit is None:
            meta["audit_role"] = score["role"]
            meta["audit_history"] = score["history"]
        if (reference := score.get("independent_reference")) is not None:
            if (reference.get("audit_sha256") != meta.get("audit_sha256")
                    or [row["id"] for row in reference["results"]] != [row["id"] for row in (audit or {}).get("results", [])]):
                raise ValueError(f"Independent reference differs from the scored audit subjects: {score_path}")
            metrics = read_reference_metrics(score_path, reference, audit, audit_path)
            results = []
            for row in reference["results"]:
                if row.get("metrics") != metrics.get(row["id"]):
                    raise ValueError(f"Independent reference metrics differ from the saved observations: {score_path}")
                if reference.get("kind") == "formula" and "analysis" in row:
                    directory = (score_path / row["analysis"]).resolve()
                    formula = {key: value for key, value in row.items() if key != "metrics"}
                    if not directory.is_relative_to(score_path) or read_scored_formula(directory, score_path, row["id"]) != formula:
                        raise ValueError(f"Independent formula analysis differs from the saved score: {score_path}")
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
                "audit_partition": case.get("audit_partition"), "audit_history": case.get("audit_history"), **row,
            })

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "summary.json", {
        "plan_sha256": digest(plan), "cases": metadata, "attempts": attempts, "audit_subsets": subsets,
    })
    heads = ["case", "method", "seed", "planned", "run_status", "candidate_status", "status",
             "purpose", "target_unit", "audit_partition", "audit_history"]
    fields = [*heads, *sorted({key for r in attempts for key in r} - set(heads))]
    with (output / "attempts.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(attempts)
    subset_fields = [
        "case", "id", "scope", "subset", "error_unit", "audit_partition", "audit_history", "audit_role",
        "n_rows", "n_valid", "coverage", "rmse", "mae", "prediction_support", "reason",
    ]
    with (output / "audit_subsets.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=subset_fields, extrasaction="ignore")
        writer.writeheader()
        for row in subsets:
            support = row["prediction_support"]
            writer.writerow({**row, "prediction_support": support["established"], "reason": support["reason"]})
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(collect(args.plan, args.output))
