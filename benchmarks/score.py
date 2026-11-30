"""Score frozen Selection representatives on Final or a separate observation table.

No discovery, refit, calibration, deployment choice or Final-based selection.
Study history must describe actual prior exposure; this entry never upgrades it.
"""
import argparse
import csv
import hashlib
import math
from itertools import product
from pathlib import Path

from ml_platform_symbolic import export_outputs, score_representatives
from ml_platform_symbolic.data import (
    atomic_open, column_to_working, decode_json, digest, input_variables, load_prepared_run, model_output, numeric_matrix,
    observation_index, public_unit, read_json, read_observations, write_json,
)
from ml_platform_symbolic.domains import within_bounds
from ml_platform_symbolic.engines.runner import published_discovery
from ml_platform_symbolic.equation_evaluation.api import open_study_evidence
from ml_platform_symbolic.metrics import score_prediction
from ml_platform_symbolic.selection import (
    AuditUnavailable, load_comparison_audit, missing_reference_answers, read_comparison, selection_groups,
)
from ml_platform_symbolic.units import convert_quantity, quantity_role, unit_policy, unit_spec


REFERENCE_VALUES = "reference-values.npz"


def read_discovery(run, prepared, search, context, records):
    """Bind dispatch and published worker statuses to the preparation and study."""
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
            profile = origin.get("profile_evidence") or {}
            identifier = profile.get("summary_sha256")
            if identifier is not None:
                frozen.setdefault(key, {})[identifier] = summary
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
            expected_summary = frozen.get(key, {}).get(digest(path))
            if (bound is not None and digest(path) != bound) or (expected_summary is not None and expected_summary != summary):
                raise ValueError(f"Discovery summary differs from the frozen study: {path}")
        elif len(frozen.get(key, {})) == 1:
            summary = next(iter(frozen[key].values()))
        else:
            if dispatch_row and dispatch_row["status"] == "not_run":
                published.append(dispatch_row)
            elif dispatch_row:
                raise ValueError(f"Missing published discovery evidence: {path}")
            continue
        if dispatch_row and any(
            dispatch_row.get(field) != summary.get(field)
            for field in ("status", "native_execution_status", "exported_candidates")
        ):
            raise ValueError(f"Dispatch disagrees with published discovery: {path}")
        published.append(summary)
    return published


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
    for key, indices in selection_groups(records, rows).items():
        group = observed[key] = [(records[index], rows[index]) for index in indices]
        for record, row in group:
            origin = record.get("origin", {})
            native_study |= bool(origin.get("prepared_run") and origin.get("summary"))
            if record["id"] in displayed:
                if key in subjects:
                    raise ValueError("Multiple frozen subjects for one comparison group")
                subjects[key] = record, row
    search = context.get("config", {}).get("search", {})
    planned = dict.fromkeys(product(search.get("engines", ()), search.get("seeds", ()))) if native_study else {}
    unobserved = dict.fromkeys([*planned, *reported]).keys() - {key[:2] for key in observed}
    keys = [(*key, None, None) for key in dict.fromkeys([*planned, *reported]) if key in unobserved]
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
        source = summary or reported.get(key[:2], {})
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
        in_prepared_plan = key[:2] in planned and (
            not source.get("prepared_sha256") or source["prepared_sha256"] == context.get("prepared_sha256")
        )
        entry = {
            "method": key[0], "seed": key[1], "attempt_id": key[2], "condition_sha256": key[3],
            "planned": in_prepared_plan, "status": status,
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


def _reference_domain(bounds, source, destination):
    """Express the reference's declared public limits in the receiving public coordinates."""
    def quantities(schema):
        with unit_policy(schema):
            return {v["column"]: (unit := public_unit(schema, v), unit_spec(unit), quantity_role(v))
                    for v in input_variables(schema)}

    original = quantities(source)
    receiving = quantities(destination)
    converted = {}
    for column, limits in bounds.items():
        if column not in receiving:
            raise ValueError(f"Reference domain applies to undeclared input {column!r}")
        source_name, source_unit, source_role = original[column]
        target_name, target_unit, target_role = receiving[column]
        if source_role != target_role:
            raise ValueError(f"Reference domain quantity role differs for input {column!r}")
        if (source_name, source_unit) == (target_name, target_unit):
            converted[column] = limits
            continue
        if source_unit is None or target_unit is None:
            raise ValueError(f"Cannot resolve reference domain units for input {column!r}")
        converted[column] = [None if value is None else convert_quantity(value, source_unit, target_unit, source_role)
                             for value in limits]
    return converted


def _read_reference(path, context):
    path = Path(path).resolve()
    raw = path.read_bytes()
    spec = decode_json(raw.decode("utf-8-sig"))
    if (not isinstance(spec, dict)
            or spec.get("source_table_sha256") != context["data_sha256"]
            or spec.get("source_split_sha256") != context["split_sha256"]):
        raise ValueError("Scorer reference differs from the frozen observation table or split")
    if ("values" in spec) == ("equation" in spec):
        raise ValueError("Scorer reference requires exactly one of values or an equation")
    evidence = None
    if "values" in spec:
        values = spec["values"]
        fields = {"table", "sha256", "column", "unit"}
        if (not isinstance(values, dict) or not fields <= values.keys() <= fields | {"region_column"}
                or any(not isinstance(value, str) or not value for value in values.values())):
            raise ValueError("Reference values require table, sha256, column and unit, with an optional region column")
        value_column, region_column = values["column"], values.get("region_column")
        columns = ["sample_id", value_column, *([region_column] if region_column else [])]
        if len(set(columns)) != len(columns):
            raise ValueError("Reference ID, value and region columns must differ")
        column_to_working([], context, context["target"], values["unit"])
        frame = read_observations(path.parent / values["table"], columns=columns,
                                  literal_columns=(region_column,) if region_column else (), expected=values["sha256"])
        if not frame.sample_id.is_unique:
            raise ValueError("Scorer reference IDs must be unique")
        _, prepared = load_prepared_run(context["prepared"]["run"])
        index = observation_index(prepared)
        final_ids = index["sample_id"][index["partition"] == "final"]
        if not set(final_ids) <= set(frame.sample_id):
            raise ValueError("Scorer reference must cover the frozen Final row IDs")
        evidence = frame.set_index("sample_id").loc[final_ids].copy()
        evidence[value_column] = column_to_working(numeric_matrix(evidence, [value_column])[:, 0], context,
                                                   context["target"], values["unit"])
        if region_column and any(not item.strip() for item in evidence[region_column]):
            raise ValueError("Scorer reference region labels must be nonempty")
    elif not isinstance(spec["equation"], str) or not spec["equation"].strip() or not isinstance(spec.get("schema"), dict):
        raise ValueError("Reference formula requires an expression and its declared schema")
    else:
        from ml_platform_symbolic.formula import _declaration, _prediction, _validate_comparison_settings

        declaration = _declaration({"id": "independent_reference", "expression": spec["equation"], "schema": spec["schema"]})
        domain = None
        if "domain" in spec:
            _validate_comparison_settings({"domain": spec["domain"]}, declaration["schema"])
            domain = _reference_domain(spec["domain"], declaration["schema"], context)
        predictor = _prediction(declaration)
        source = {variable["column"]: variable for variable in input_variables(context)}
        for variable in input_variables(predictor.schema):
            column = variable["column"]
            if column not in source:
                raise ValueError(f"Reference formula uses an input outside the frozen observation schema: {column}")
            column_to_working([], predictor.schema, variable, public_unit(context, source[column]))
        if predictor.schema["target"]["column"] != context["target"]["column"]:
            raise ValueError("Reference formula and audit must describe the same target column")
        model_output([], predictor.schema, context["target"]["unit"])
        evidence = declaration, predictor, domain
    return spec, hashlib.sha256(raw).hexdigest(), evidence


def _aligned_reference(arrays, context, spec, evidence):
    import numpy as np

    ids = arrays["sample_id"]
    aligned = {"sample_id": ids}
    if "values" in spec:
        if set(ids) != set(evidence.index) or len(set(ids)) != len(ids):
            raise ValueError("Scorer reference must cover the saved audit row IDs exactly once")
        evidence = evidence.loc[ids]
        aligned["target"] = evidence[spec["values"]["column"]].to_numpy(dtype=float)
        aligned["valid"] = np.ones(len(ids), dtype=bool)
        if region_column := spec["values"].get("region_column"):
            aligned["region"] = evidence[region_column].to_numpy(dtype=str)
    else:
        from pandas import DataFrame

        _, predictor, domain = evidence
        variables = input_variables(context)
        columns = [entry["column"] for entry in variables]
        inputs = DataFrame(arrays["public_inputs"], columns=columns)
        units = {entry["column"]: public_unit(context, entry) for entry in variables}
        needed = [entry["column"] for entry in input_variables(predictor.schema)]
        aligned["target"], aligned["valid"] = predictor.evaluate(
            inputs[needed], units={name: units[name] for name in needed}, output_unit=context["target"]["unit"])
        if domain is not None:
            in_domain = np.ones(len(ids), dtype=bool)
            for column, bounds in domain.items():
                in_domain &= within_bounds(inputs[column].to_numpy(), bounds)
            aligned["in_domain"] = in_domain
    return aligned


def _reference_metrics(arrays, audit, reference):
    import numpy as np

    ids = arrays["sample_id"]
    if not np.array_equal(ids, reference["sample_id"]):
        raise ValueError("Independent reference row IDs differ from the saved audit order")
    scope = reference["in_domain"] if "in_domain" in reference else np.ones(len(ids), dtype=bool)
    scopes = [(None, scope)]
    target, reference_valid = reference["target"], reference["valid"]
    if "region" in reference:
        labels = reference["region"]
        scopes.extend((label, labels == label) for label in sorted(set(labels)))
    risk_groups = arrays["risk_groups"] if "risk_groups" in arrays.files else None
    results = {}
    for subject in audit["results"]:
        if "target_metrics" not in subject:
            continue
        index = subject["source_index"]
        prediction = arrays[f"c{index}_prediction"]
        valid = arrays[f"c{index}_valid"] & reference_valid
        results[subject["id"]] = [{
            "region": region, "n_rows": int(mask.sum()), "n_valid": int(valid[mask].sum()),
            **score_prediction(target[mask], prediction[mask], valid=valid[mask], risk=audit["comparison_risk"],
                labels=None if risk_groups is None else risk_groups[mask], group_universe=risk_groups),
        } for region, mask in scopes]
    return results


def read_reference_metrics(directory, reference, audit, audit_dir):
    """Recompute the saved numeric scores without opening Final or the reference source."""
    import numpy as np

    if audit_dir is None:
        return {}
    path = directory / REFERENCE_VALUES
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != reference.get("aligned_values_sha256"):
            raise ValueError(f"Independent reference values differ from the saved score: {directory}")
        stream.seek(0)
        with (np.load(audit_dir / "predictions.npz", allow_pickle=False) as arrays,
              np.load(stream, allow_pickle=False) as aligned):
            return _reference_metrics(arrays, audit, aligned)


def _score_reference(reference, context, records, audit, audit_dir, output):
    import numpy as np

    spec, checksum, evidence = reference
    result = {"reference_sha256": checksum, "source": spec.get("source"), "scope": spec.get("scope"),
              "audit_sha256": digest(audit_dir / "audit.json") if audit_dir else None, "results": []}
    if audit_dir is None:
        return {**result, "status": "unavailable", "reason": audit["final_evidence_role"]}
    with np.load(audit_dir / "predictions.npz", allow_pickle=False) as arrays:
        aligned = _aligned_reference(arrays, context, spec, evidence)
        metrics = _reference_metrics(arrays, audit, aligned)
    aligned_path = output / REFERENCE_VALUES
    with atomic_open(aligned_path, mode="wb") as stream:
        np.savez_compressed(stream, **aligned)
    result["aligned_values_sha256"] = digest(aligned_path)
    result["unit"] = audit["error_unit"]
    if "values" in spec:
        values = spec["values"]
        for subject in audit["results"]:
            identifier = subject["id"]
            result["results"].append({"id": identifier, **(
                {"status": "evaluated", "metrics": metrics[identifier]} if identifier in metrics else
                {"status": "unavailable", "reason": "Frozen subject has no target prediction"})})
        return {**result, "kind": "values", "status": "evaluated", "values_sha256": values["sha256"],
                "region_column": values.get("region_column")}

    from ml_platform_symbolic.formula import _validate_comparison_settings, analyze_formula, mathematical_declaration

    reference_declaration, _, domain = evidence
    if domain is not None:
        result["domain"] = {"bounds": spec["domain"], "units": {
            v["column"]: public_unit(reference_declaration["schema"], v)
            for v in input_variables(reference_declaration["schema"])},
            "n_audit_rows": len(aligned["sample_id"]), "n_in_domain": int(aligned["in_domain"].sum())}
    for i, subject in enumerate(audit["results"]):
        identifier = subject["id"]
        numeric = {"metrics": metrics[identifier]} if identifier in metrics else {}
        try:
            declaration = mathematical_declaration(records[subject["source_index"]], context)
            comparison = {"source": reference_declaration, "coefficients": "fixed"}
            if domain is not None:
                comparison["domain"] = _reference_domain(spec["domain"], reference_declaration["schema"], declaration["schema"])
                _validate_comparison_settings(comparison, declaration["schema"])
        except (ValueError, NotImplementedError) as error:
            result["results"].append({"id": identifier, "status": "unavailable", "reason": str(error), **numeric})
            continue
        directory = output / "reference-formulas" / str(i)
        analyze_formula({"source": declaration, "options": {"forms": [], "compare": [comparison]}}, run_dir=directory)
        result["results"].append({**read_scored_formula(directory, output, identifier), **numeric})
    return {**result, "kind": "formula", "status": "evaluated"}


def read_scored_formula(directory, owner, identifier):
    from ml_platform_symbolic.data import relative_reference
    from ml_platform_symbolic.formula import read_formula_analysis

    declaration, saved = read_formula_analysis(directory)
    [answer] = saved["equivalence"]
    if declaration["id"] != identifier or answer["right"] != "independent_reference":
        raise ValueError("Reference formula analysis differs from the fixed benchmark subject")
    return {"id": identifier, "status": answer["outcome"],
        "equality_status": answer.get("equality_status"), "same_bound_domain_conditions": answer.get("same_bound_domain_conditions"),
        "whole_domain_status": (answer.get("whole_domain_substitution") or {}).get("status"),
        "reason": answer.get("reason") or (answer.get("equality_evidence") or {}).get("reason"),
        "analysis": relative_reference(owner, directory), "result_sha256": digest(directory / "result.json")}


def _write_reference_table(path, reference):
    fields = ["id", "status", "region", "n_rows", "n_valid", "rmse", "mae", "unit",
              "equality_status", "same_bound_domain_conditions", "whole_domain_status", "reason"]
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in reference["results"]:
            for metrics in row.get("metrics", [{}]):
                writer.writerow({**row, **metrics, "unit": reference.get("unit")})


def main(comparison, output, *, external=None, final_labels=None, reference=None):
    if external is not None and final_labels is not None:
        raise ValueError("Choose external observations or released Final labels")
    comparison = Path(comparison)
    comparison_file = comparison / "comparison.json"
    saved = read_comparison(comparison_file)
    comparison_hash = digest(comparison_file)
    study = Path(saved["study"])
    with open_study_evidence(study) as evidence:
        context, records, rows = evidence[:3]
    if reference is not None and external is not None:
        raise ValueError("A fixed-split scorer reference applies to internal Final rows")
    reference = _read_reference(reference, context) if reference is not None else None
    run = study.parent
    inventory = run / "discovery_results.json"
    discovery = (read_discovery(run, context["prepared_sha256"], context["config"]["search"], context, records)
                 if inventory.is_file() else None)
    output.mkdir(parents=True, exist_ok=False)
    blocked = None
    try:
        audit_dir = score_representatives(study, run_dir=output / "test", comparison_dir=comparison,
                                          external=external, final_labels=final_labels)
    except AuditUnavailable as error:
        audit_dir, blocked = None, str(error)
    if audit_dir is None:
        audit = {"results": [], "final_evidence_role": "Not scored: no eligible Selection representative",
                 "final_history": context.get("final_history", "unknown"), "history_scope": "Final was not accessed"}
        if blocked:
            audit["final_evidence_role"] = blocked
            audit["history_scope"] = "Requested observation targets were not opened"
            if external is not None:
                audit["final_history"] = "unknown"
            if protocol := saved.get("prediction_comparison"):
                audit["prediction_comparison"] = {
                    "protocol": protocol, "n_rows": None,
                    "results": missing_reference_answers(saved["display_ids"], blocked),
                }
        elif unavailable := saved.get("prediction_comparison_unavailable"):
            audit["prediction_comparison"] = unavailable
            if saved["display_ids"]:
                audit["final_evidence_role"] = "Not scored: no eligible reference for the requested comparison"
    else:
        audit, _ = load_comparison_audit(audit_dir, saved, records, comparison_hash=comparison_hash)
    external_details = audit.get("external_observations")
    partition = "External" if external_details else "Final" if audit_dir is not None else None
    prediction_comparison = audit.get("prediction_comparison")
    attempts = attempt_rows(context, records, rows, audit, discovery=discovery, representative_ids=saved["display_ids"])
    summary = {"comparison_sha256": comparison_hash,
               "audit_sha256": digest(audit_dir / "audit.json") if audit_dir else None,
               "partition": partition, "role": audit["final_evidence_role"],
               "history": audit["final_history"], "history_scope": audit["history_scope"],
               "final_accessed": partition == "Final",
               "group_column": context.get("group_column"), "partitions": context.get("partitions"),
               "selection_changed": False, "refit": False, "attempts": attempts,
               "strata": _subset_metrics(audit["results"], "strata")}
    if external_details:
        summary["external_observations"] = external_details
    if "deferred_final_labels" in audit:
        summary["deferred_final_labels"] = audit["deferred_final_labels"]
    if prediction_comparison:
        summary["prediction_comparison"] = prediction_comparison
    if "train_ranges" in audit:
        summary["train_ranges"] = audit["train_ranges"]
        summary["train_range_metrics"] = _subset_metrics(audit["results"], "train_range")
    if "region_masks" in audit:
        summary["region_masks"] = audit["region_masks"]
        summary["regions"] = _subset_metrics(audit["results"], "regions")
    if reference is not None:
        summary["independent_reference"] = _score_reference(reference, context, records, audit, audit_dir, output)
        _write_reference_table(output / "reference_metrics.csv", summary["independent_reference"])
    write_json(output / "summary.json", summary)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({k for row in summary["attempts"] for k in row}))
        writer.writeheader()
        writer.writerows(summary["attempts"])
    export_outputs(comparison, output_dir=output / "output", audit_dir=audit_dir)
    print(f"Test results: {output}; {summary['role']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True,
                        help="Use the method/seed representatives of a saved comparison")
    parser.add_argument("--output", type=Path, required=True)
    audit = parser.add_mutually_exclusive_group()
    audit.add_argument("--external", type=Path, help="Separate observation plan JSON with the original --comparison")
    audit.add_argument("--final-labels", type=Path, help="Released CSV for the fixed, deferred Final partition")
    parser.add_argument("--reference", type=Path, help="Independent reference plan for fixed Final after Selection")
    args = parser.parse_args()
    main(args.comparison, args.output, external=args.external, final_labels=args.final_labels, reference=args.reference)
