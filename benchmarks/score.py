"""Compare a completed fixed Final audit with its independent benchmark reference."""
import argparse
import csv
import hashlib
import json
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

from ml_platform_symbolic.coordinates import check_quantity_meaning, observation_region_mask, quantity_alignment
from ml_platform_symbolic.data import (
    _snapshot,
    atomic_open,
    column_to_working,
    decode_json,
    digest,
    input_variables,
    new_directory,
    public_unit,
    read_json,
    read_observations,
    value_digest,
    write_json,
)
from ml_platform_symbolic.domains import initialize_runtime_extensions
from ml_platform_symbolic.equation_evaluation.api import open_study_evidence
from ml_platform_symbolic.metrics import score_prediction
from ml_platform_symbolic.selection import load_comparison_audit, read_comparison
from ml_platform_symbolic.units import (
    _coefficient, _decimal_fraction, apply_quantity_map, quantity_coefficients, quantity_role, unit_policy, unit_spec,
)

REFERENCE_VALUES = "reference-values.npz"


def _reference_domain(bounds, source, destination):
    """Express the reference's declared public limits in the receiving public coordinates."""
    from ml_platform_symbolic.formula import _decimal_data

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
        scale, offset = quantity_coefficients(source_unit, target_unit, source_role, require_exact=True)
        converted[column] = []
        for value in limits:
            if value is None:
                converted[column].append(None)
                continue
            exact = _coefficient(scale * _decimal_fraction(value) + offset)
            if not isinstance(exact, Fraction):
                raise ValueError(f"Reference bound for {column!r} has no exact decimal in the receiving unit")
            with localcontext() as arithmetic:
                arithmetic.prec = 512
                decimal = Decimal(exact.numerator) / Decimal(exact.denominator)
            if Fraction(decimal) != exact or len(str(decimal)) > 512:
                raise ValueError(f"Reference bound for {column!r} has no exact decimal in the receiving unit")
            converted[column].append(_decimal_data(decimal, exact=True))
    return converted


def _read_reference(path, context):
    from ml_platform_symbolic.domains import observation_bounds
    from ml_platform_symbolic.formula import _decimal_data, formula_schema_data

    path = Path(path).resolve()
    raw = path.read_bytes()
    declared = decode_json(raw.decode("utf-8-sig"), parse_float=Decimal)
    spec = _decimal_data(declared)
    if (not isinstance(spec, dict)
            or spec.get("source_table_sha256") != context["data_sha256"]
            or spec.get("source_split_sha256") != context["split_sha256"]):
        raise ValueError("Scorer reference differs from the frozen observation table or split")
    if ("values" in spec) == ("equation" in spec):
        raise ValueError("Scorer reference requires exactly one of values or an equation")
    shared = {"dataset_id", "source", "scope", "source_table_sha256", "source_split_sha256", "domain"}
    unexpected = spec.keys() - shared - ({"values"} if "values" in spec else {"equation", "schema"})
    if unexpected:
        raise ValueError(f"Unknown settings for this reference: {sorted(unexpected)}")
    if "domain" in spec:
        spec["domain"] = _decimal_data(declared["domain"], exact=True)
    evidence = None
    if "values" in spec:
        if "domain" in spec:
            bounds = spec["domain"]
            columns = {item["column"] for item in input_variables(context)}
            if not isinstance(bounds, dict) or not bounds or bounds.keys() - columns:
                raise ValueError("Reference values domain must name frozen public input columns")
            for limits in bounds.values():
                observation_bounds(limits)
        values = spec["values"]
        fields = {"table", "sha256", "column", "unit"}
        if (not isinstance(values, dict) or not fields <= values.keys() <= fields | {"region_column", "coordinate_role", "quantity_kind"}
                or any(not isinstance(value, str) or not value for value in values.values())):
            raise ValueError("Reference values require table, sha256, column and unit, with an optional region column")
        value_column, region_column = values["column"], values.get("region_column")
        columns = ["sample_id", value_column, *([region_column] if region_column else [])]
        if len(set(columns)) != len(columns):
            raise ValueError("Reference ID, value and region columns must differ")
        target = context["target"]
        with unit_policy(context):
            definition = {"unit": values["unit"], "coordinate_role": values.get("coordinate_role", quantity_role(target))}
            check_quantity_meaning(quantity_role(target), target.get("quantity_kind"), quantity_role(definition),
                                   values.get("quantity_kind", target.get("quantity_kind")))
        column_to_working([], context, target, values["unit"])
        frame = read_observations(path.parent / values["table"], columns=columns,
                                  literal_columns=columns[1:], expected=values["sha256"])
        if not frame.sample_id.is_unique:
            raise ValueError("Scorer reference IDs must be unique")
        evidence = frame.set_index("sample_id")
    elif not isinstance(spec["equation"], str) or not spec["equation"].strip() or not isinstance(spec.get("schema"), dict):
        raise ValueError("Reference formula requires an expression and its declared schema")
    else:
        from ml_platform_symbolic.formula import _declaration, _prediction, _validate_comparison_settings

        declaration = _declaration({"id": "independent_reference", "expression": spec["equation"],
                                    "schema": formula_schema_data(declared["schema"])})
        if "domain" in spec:
            _validate_comparison_settings({"domain": spec["domain"]}, declaration["schema"])
        predictor = _prediction(declaration)
        source = {variable["column"]: variable for variable in input_variables(context)}
        for variable in input_variables(predictor.schema):
            column = variable["column"]
            if column not in source:
                raise ValueError(f"Reference formula uses an input outside the frozen observation schema: {column}")
            quantity_alignment(context, source[column], predictor.schema, variable, exact=False)
            supplied = public_unit(context, source[column])
            with unit_policy(context):
                source_unit = unit_spec(supplied)
            with unit_policy(predictor.schema):
                if unit_spec(supplied) != source_unit:
                    raise ValueError(f"Reference and audit disagree on the supplied unit {supplied!r}")
            column_to_working([], predictor.schema, variable, supplied)
        output_map = quantity_alignment(context, context["target"], predictor.schema, predictor.schema["target"], exact=False)
        evidence = declaration, predictor, output_map
    return spec, hashlib.sha256(raw).hexdigest(), evidence


def _aligned_reference(arrays, audit, context, spec, evidence):
    import numpy as np

    ids = arrays["sample_id"]
    aligned = {"sample_id": ids}
    columns = audit["observation_columns"]
    units = columns["input_units"]
    if "values" in spec:
        if not set(ids) <= set(evidence.index) or len(set(ids)) != len(ids):
            raise ValueError("Scorer reference must cover the saved audit row IDs exactly once")
        evidence = evidence.loc[ids]
        values = spec["values"]
        column = values["column"]
        aligned["target"] = column_to_working(evidence[column].to_numpy(), context, context["target"], values["unit"])
        aligned["valid"] = np.ones(len(ids), dtype=bool)
        if region_column := values.get("region_column"):
            if any(not item.strip() for item in evidence[region_column]):
                raise ValueError("Scorer reference region labels must be nonempty")
            aligned["region"] = evidence[region_column].to_numpy(dtype=str)
    else:
        from pandas import DataFrame

        _, predictor, output_map = evidence
        inputs = DataFrame(arrays["input_text"], columns=columns["input_columns"])
        needed = [item["column"] for item in input_variables(predictor.schema)]
        rows = predictor.evaluate_rows(inputs[needed], units={name: units[name] for name in needed})
        target = apply_quantity_map(rows["working_prediction"].to_numpy(), *output_map, allow_invalid=True)
        aligned["target"] = target
        aligned["valid"] = rows["valid"].to_numpy(dtype=bool) & np.isfinite(target)
    if "domain" in spec:
        schema = context if "values" in spec else evidence[1].schema
        indices = [columns["input_columns"].index(item["column"]) for item in input_variables(schema)]
        aligned["in_domain"] = observation_region_mask(
            arrays["input_text"][:, indices], schema, spec["domain"], supplied=units)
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
        scopes.extend((label, scope & (labels == label)) for label in sorted(set(labels)))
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

    with (_snapshot(directory / REFERENCE_VALUES, reference["aligned_values_sha256"],
                    name="Independent reference values") as (values, _),
          _snapshot(audit_dir / "predictions.npz", audit["predictions_sha256"],
                    name="Audit predictions") as (predictions, _),
          np.load(values, allow_pickle=False) as aligned,
          np.load(predictions, allow_pickle=False) as arrays):
        if aligned["scope_sha256"].item() != value_digest([reference.get("domain"), reference["quantity"]]):
            raise ValueError("Reference domain or quantity differs from the saved numeric score")
        return _reference_metrics(arrays, audit, aligned)


def _score_reference(reference, context, records, audit, audit_dir, output):
    import numpy as np

    spec, checksum, evidence = reference
    result = {"reference_sha256": checksum, "source": spec.get("source"), "scope": spec.get("scope"),
              "scoring": context["scoring"], "results": []}
    with (_snapshot(audit_dir / "predictions.npz", audit["predictions_sha256"],
                    name="Audit predictions") as (predictions, _),
          np.load(predictions, allow_pickle=False) as arrays):
        aligned = _aligned_reference(arrays, audit, context, spec, evidence)
        metrics = _reference_metrics(arrays, audit, aligned)
    if "domain" in spec:
        domain_schema = context if "values" in spec else evidence[1].schema
        result["domain"] = {"bounds": spec["domain"], "units": {
            v["column"]: public_unit(domain_schema, v)
            for v in input_variables(domain_schema)},
            "n_audit_rows": len(aligned["sample_id"]), "n_in_domain": int(aligned["in_domain"].sum())}
    target = context["target"]
    with unit_policy(context):
        result["quantity"] = {"target_column": target["column"], "working_unit": target.get("unit"),
                              "coordinate_role": quantity_role(target), "quantity_kind": target.get("quantity_kind")}
    if "values" in spec:
        result["quantity"].update(reference_column=spec["values"]["column"], reference_unit=spec["values"]["unit"])
    else:
        result["quantity"].update(reference_column=evidence[1].schema["target"]["column"],
                                  reference_unit=evidence[1].schema["target"].get("unit"))
    aligned["scope_sha256"] = np.asarray(value_digest([result.get("domain"), result["quantity"]]))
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

    reference_declaration = evidence[0]
    for i, subject in enumerate(audit["results"]):
        identifier = subject["id"]
        numeric = {"metrics": metrics[identifier]} if identifier in metrics else {}
        try:
            declaration = mathematical_declaration(records[subject["source_index"]], context)
            comparison = {"source": reference_declaration, "coefficients": "fixed"}
            if "domain" in spec:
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
    fields = ["id", "status", "region", "n_rows", "n_valid", *reference["scoring"]["report"], "error_unit", "quantity",
              "domain", "domain_units", "equality_status", "same_bound_domain_conditions", "whole_domain_status",
              "reason", "metric_reason"]
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in reference["results"]:
            for metrics in row.get("metrics", [{}]):
                domain = reference.get("domain")
                writer.writerow({**row, **metrics, "error_unit": reference["unit"],
                                 "reason": row.get("reason"), "metric_reason": metrics.get("reason"),
                                 "quantity": json.dumps(reference["quantity"], ensure_ascii=False),
                                 "domain": json.dumps(domain["bounds"], ensure_ascii=False) if domain else None,
                                 "domain_units": json.dumps(domain["units"], ensure_ascii=False) if domain else None})


def main(comparison, audit, reference, output):
    comparison_file = Path(comparison) / "comparison.json"
    saved = read_comparison(comparison_file)
    comparison_hash = digest(comparison_file)
    audit_dir = Path(audit)
    audit_file = audit_dir / "audit.json"
    audit_hash = digest(audit_file)
    study = Path(saved["study"])
    if digest(study / "study.json") != saved["study_sha256"]:
        raise ValueError("Comparison differs from its frozen Study")
    with open_study_evidence(study) as (context, records, _, _):
        audit, _ = load_comparison_audit(audit_dir, saved, records, comparison_hash=comparison_hash)
        if audit.get("external_observations") is not None:
            raise ValueError("Independent reference applies to the frozen internal Final rows")
        if digest(audit_file) != audit_hash:
            raise ValueError("Saved audit changed during verification")
        bound_reference = _read_reference(reference, context)
        output = new_directory(output)
        result = _score_reference(bound_reference, context, records, audit, audit_dir, output)
    _write_reference_table(output / "reference_metrics.csv", result)
    write_json(output / "reference.json", {
        "comparison_sha256": comparison_hash, "audit_sha256": audit_hash, **result,
    })
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True, help="Saved Selection comparison")
    parser.add_argument("--audit", type=Path, required=True, help="Saved fixed-representative Final audit")
    parser.add_argument("--reference", type=Path, required=True, help="Independent reference plan for the same Final rows")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-extensions", type=Path, help="Explicit trusted module/version JSON list")
    args = parser.parse_args()
    if args.runtime_extensions is not None:
        initialize_runtime_extensions(read_json(args.runtime_extensions))
    print(main(args.comparison, args.audit, args.reference, args.output))
