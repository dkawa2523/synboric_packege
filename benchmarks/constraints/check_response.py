"""Check the separate finite-response grid after common frozen-representative audit."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from ml_platform_symbolic.constraints import prediction_constraints
from ml_platform_symbolic.data import decode_json, digest, write_json
from ml_platform_symbolic.equation_evaluation.api import open_study_evidence
from ml_platform_symbolic.hypotheses import evaluate_prediction, prediction_equations, prediction_response_view
from ml_platform_symbolic.selection import load_comparison_audit, read_comparison


def check_response(comparison, audit_dir, request, output):
    comparison, audit_dir, request = Path(comparison), Path(audit_dir), Path(request)
    comparison_file = comparison / "comparison.json"
    saved = read_comparison(comparison_file)
    comparison_hash = digest(comparison_file)
    study = Path(saved["study"])
    if digest(study / "study.json") != saved["study_sha256"]:
        raise ValueError("Comparison Study changed")
    with open_study_evidence(study) as evidence:
        context, records = evidence[:2]
        audit, _ = load_comparison_audit(audit_dir, saved, records, comparison_hash=comparison_hash)
        raw = request.read_bytes()
        protocol = decode_json(raw.decode("utf-8-sig"))
        if (protocol.get("source_table_sha256") != context["data_sha256"]
                or protocol.get("source_split_sha256") != context["split_sha256"]):
            raise ValueError("Response-check grid differs from the frozen observation table or split")
        conditions = protocol["conditions"]
        by_id = {record["id"]: record for record in records}
        results = []
        for row in audit["results"]:
            record = by_id[row["id"]]

            def predict(points):
                values, valid = evaluate_prediction(record, points)
                return np.where(valid, values, np.nan)

            checks = prediction_constraints(
                predict, context["variables"], context["target"], conditions,
                equations=prediction_equations(record), response_view=prediction_response_view(record),
            )
            results.append({"id": row["id"], "checks": checks,
                            "passed": all(check["status"] == "pass" for check in checks)})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    return write_json(output / "response-checks.json", {
        "comparison_sha256": comparison_hash, "study_sha256": saved["study_sha256"],
        "audit_sha256": digest(audit_dir / "audit.json"), "request_sha256": hashlib.sha256(raw).hexdigest(), "results": results,
        "scope": "Separate declared finite points, not a global response proof; no selection, fitting or precision rescoring",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--checks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(check_response(args.comparison, args.audit, args.checks, args.output))
