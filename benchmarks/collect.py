"""Read saved standard runs listed in JSON and write a case-level comparison table."""

import argparse
import csv
from pathlib import Path

from ml_platform_symbolic.config import load_config
from ml_platform_symbolic.data import digest, input_variables, public_unit, read_json, value_digest, write_json
from ml_platform_symbolic.engines.runner import published_discovery
from ml_platform_symbolic.equation_evaluation.api import open_study_evidence
from ml_platform_symbolic.problem import problem_config
from ml_platform_symbolic.selection import (
    SELECTION_REPRESENTATIVE_RULE,
    frozen_prediction_comparison,
    select_representatives,
)
from score import _subset_metrics, attempt_rows, read_saved_audit


def _read_discovery(run, prepared, search, context, records):
    expected = {(engine, seed) for engine in search["engines"] for seed in search["seeds"]}
    dispatch = run / "discovery_results.json"
    dispatch_rows = read_json(dispatch)["results"] if dispatch.is_file() else []
    results = {}
    for row in dispatch_rows:
        key = row["engine"], row["seed"]
        if type(row["seed"]) is not int or key not in expected or key in results:
            raise ValueError(f"Invalid or duplicated dispatch attempt {key}: {run}")
        results[key] = row

    source_hashes = context.get("source_bindings", {})
    frozen = {}
    for record in records:
        origin = record["origin"]
        summary = origin.get("summary") or {}
        key = origin.get("engine"), origin.get("seed")
        if summary.get("prepared_sha256") == prepared and key in expected:
            if key in frozen and frozen[key] != summary:
                raise ValueError(f"Conflicting frozen discovery summaries for {key}: {run}")
            frozen[key] = summary
    published = []
    for engine, seed in sorted(expected):
        key = engine, seed
        path = run / "discover" / engine / str(seed) / "engine_summary.json"
        dispatch_row = results.get(key)
        if path.is_file():
            if not published_discovery(path, prepared, engine, seed):
                raise ValueError(f"Discovery evidence fails its publication checks: {path}")
            summary = read_json(path)
            bound = source_hashes.get(str(path.resolve()))
            if (bound is not None and digest(path) != bound) or (key in frozen and frozen[key] != summary):
                raise ValueError(f"Discovery summary differs from the frozen study: {path}")
        elif key in frozen:
            summary = frozen[key]
        else:
            if dispatch_row and dispatch_row["status"] == "not_run":
                published.append(dispatch_row)
            elif dispatch_row:
                raise ValueError(f"Missing published discovery evidence: {path}")
            continue
        if dispatch_row and any(
            dispatch_row.get(key) != summary.get(key)
            for key in ("status", "native_execution_status", "exported_candidates")
        ):
            raise ValueError(f"Dispatch disagrees with published discovery: {path}")
        published.append(summary)
    return published


def _read_case(name, spec, base):
    if (not isinstance(spec, dict) or "run" not in spec or set(spec) - {"run", "comparison", "audit"}
            or any(not isinstance(value, str) or not value.strip() for value in spec.values())):
        raise ValueError(f"Case {name} needs a run path and optional comparison/audit paths")
    run = (base / spec["run"]).resolve()
    if not run.is_dir():
        raise ValueError(f"Run directory does not exist: {run}")
    execution_path = run / "container_execution.json"
    execution = read_json(execution_path) if execution_path.is_file() else {}
    if execution.get("status") == "running":
        raise ValueError(f"Run is still writing evidence: {run}")
    meta = {"case": name, "run": spec["run"], "execution_status": execution.get("status"),
            "execution_phase": execution.get("phase"), "execution_reason": execution.get("error")}
    prepared_path = run / "prepare/run.json"
    comparison = (base / spec["comparison"]).resolve() if "comparison" in spec else run / "comparison"
    audit_path = (base / spec["audit"]).resolve() if "audit" in spec else None
    comparison_file = comparison / "comparison.json"
    if not prepared_path.is_file():
        if comparison_file.is_file() or "comparison" in spec or audit_path is not None:
            raise ValueError(f"No frozen preparation for the requested comparison: {run}")
        return {**meta, "prepared": False, "planned_attempts": None}, [], []

    prepared = read_json(prepared_path)
    prepared_hash = digest(prepared_path)
    cfg = problem_config(prepared)
    search = cfg["search"]
    meta.update(
        prepared=True, prepared_sha256=prepared_hash, planned_attempts=len(search["engines"]) * len(search["seeds"]),
        data_sha256=prepared["data_sha256"], split_sha256=prepared["split_sha256"],
        requirements_sha256=prepared.get("requirements_sha256"), partitions=prepared["partitions"],
        target_unit=prepared["target"].get("unit"), candidate_pool_policy=search.get("candidate_pool_policy"),
        wall_seconds_limit=search.get("max_wall_seconds"), images=execution.get("images"),
    )
    if not comparison_file.is_file():
        if "comparison" in spec or audit_path is not None or execution.get("status") == "comparison_finished":
            raise ValueError(f"Requested comparison has not been published: {comparison}")
        context, records, rows, representative_ids, audit = {"config": cfg}, [], [], [], None
        state_path = run / "state.json"
        if state_path.is_file():
            state = read_json(state_path)
            plan = state.get("study_plan", {})
            if state.get("study_plan_sha256", value_digest(plan)) != value_digest(plan):
                raise ValueError(f"Saved study plan differs from its checksum: {state_path}")
            meta.update(purpose=plan.get("purpose"), question=plan.get("question"), data_kind=plan.get("data_kind"))
    else:
        saved = read_json(comparison_file)
        study = next(
            (path for path in (comparison.parent / "study", run / "study", Path(saved["study"]))
             if (path / "study.json").is_file() and digest(path / "study.json") == saved["study_sha256"]),
            None,
        )
        if study is None:
            raise ValueError(f"Comparison study is missing or does not match its checksum: {comparison}")
        with open_study_evidence(study) as (context, records, rows, _):
            representatives = select_representatives(records, rows)
            representative_ids = [record["id"] for record, _ in representatives.values()]
            if (context["prepared_sha256"] != prepared_hash
                    or saved.get("display_rule") != SELECTION_REPRESENTATIVE_RULE
                    or saved.get("display_ids") != representative_ids
                    or saved.get("prediction_comparison") != frozen_prediction_comparison(context, representatives)):
                raise ValueError(f"Comparison does not match the frozen preparation or method representatives: {comparison}")
            audit = read_saved_audit(study, comparison, audit_path, records, saved=saved)[0] if audit_path else None
        meta.update(
            comparison_sha256=digest(comparison_file), study_sha256=saved["study_sha256"],
            purpose=context["purpose"], question=context["question"], data_kind=context.get("data_kind"),
            engineering_tolerance=context.get("engineering_tolerance"),
            prediction_comparison=saved.get("prediction_comparison"),
        )
    discovery = _read_discovery(run, prepared_hash, search, context, records)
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
        if audit.get("region_masks"):
            meta["audit_regions"] = list(audit["region_masks"])
            meta["audit_region_definitions"] = {
                name: context["regions"][name] for name in meta["audit_regions"]
            }
            public = "region_bounds" in context
            columns = {column for region in meta["audit_region_definitions"].values() for column in region}
            meta["audit_region_units"] = {
                v["column"]: public_unit(context, v) if public else v.get("unit")
                for v in (input_variables(context) if public else context["variables"]) if v["column"] in columns
            }
            meta["audit_region_coordinates"] = "public inputs" if public else "working inputs"
        for scope in ("strata", "train_range", "regions"):
            for candidate_id, groups in _subset_metrics(audit["results"], scope).items():
                for subset, values in groups.items():
                    subsets.append({
                        "case": name, "id": candidate_id, "scope": scope, "subset": subset,
                        "error_unit": audit.get("error_unit"), "audit_partition": meta["audit_partition"],
                        "audit_history": meta["audit_history"], "audit_role": meta["audit_role"], **values,
                    })
    return meta, attempts, subsets


def collect(plan, output):
    plan = Path(plan).resolve()
    cases = load_config(plan)
    if not isinstance(cases, dict) or not cases or any(not name.strip() for name in cases):
        raise ValueError("List at least one named case in a JSON object")
    metadata, attempts, subsets = [], [], []
    for name, spec in cases.items():
        case, rows, case_subsets = _read_case(name, spec, plan.parent)
        metadata.append(case)
        subsets.extend(case_subsets)
        for row in rows:
            attempts.append({
                "case": name, "purpose": case.get("purpose"), "target_unit": case.get("target_unit"),
                "audit_partition": case.get("audit_partition"), "audit_history": case.get("audit_history"), **row,
            })

    output = Path(output)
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
