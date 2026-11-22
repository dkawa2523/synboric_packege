"""Check the separate finite-response grid after common frozen-representative audit."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
from ml_platform_symbolic.constraints import prediction_constraints
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.equation_evaluation.api import open_study_evidence
from ml_platform_symbolic.hypotheses import evaluate_prediction

_spec = spec_from_file_location("common_benchmark_score", Path(__file__).resolve().parents[1] / "score.py")
_score = module_from_spec(_spec)
_spec.loader.exec_module(_score)


def check_response(comparison, audit_dir, request, output):
    comparison, audit_dir, request = Path(comparison), Path(audit_dir), Path(request)
    saved = read_json(comparison / "comparison.json")
    study = Path(saved["study"])
    with open_study_evidence(study) as evidence:
        context, records = evidence[:2]
        audit, _ = _score.read_saved_audit(study, comparison, audit_dir, records, saved=saved)
        if digest(request) != context["source_metadata"]["response_checks_sha256"]:
            raise ValueError("Response-check grid differs from the frozen input metadata")
        conditions = read_json(request)
        by_id = {record["id"]: record for record in records}
        results = []
        for row in audit["results"]:
            record = by_id[row["id"]]

            def predict(points):
                values, valid = evaluate_prediction(record, points)
                return np.where(valid, values, np.nan)

            checks = prediction_constraints(predict, context["variables"], context["target"], conditions)
            results.append({"id": row["id"], "checks": checks,
                            "passed": all(check["status"] == "pass" for check in checks)})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    return write_json(output / "response-checks.json", {
        "comparison_sha256": digest(comparison / "comparison.json"), "study_sha256": digest(study / "study.json"),
        "audit_sha256": digest(audit_dir / "audit.json"), "request_sha256": digest(request), "results": results,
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
