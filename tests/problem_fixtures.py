"""Explicit current quantity declarations and saved-evidence test projections."""
from copy import deepcopy


def gaussian_quantity(definition, *, unit="1", coordinate_role=None):
    """Declare a reusable scientific quantity, without inference assumptions."""
    result = {"unit": unit, "definition": deepcopy(definition)}
    if coordinate_role is not None:
        result["coordinate_role"] = coordinate_role
    return result


def gaussian_question(quantity_id, *, sigma=1.0, noise_unit="1", extent="full_parameter_domain", confidence=.95):
    """Declare known-noise inference conditions for an existing quantity ID."""
    from ml_platform_symbolic.question_results import conditional_request

    return conditional_request(quantity_id, confidence_level=confidence,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": sigma, "unit": noise_unit},
        scope={"extent": extent})


def interval_request(quantities, questions, scans, *, method="profile", **settings):
    """Construct the current public request from explicit fixture declarations."""
    return {"kind": "interval", "method": method, "quantities": deepcopy(quantities),
            "questions": {scan["id"]: {**deepcopy(questions[scan["id"]]),
                          **{key: deepcopy(value) for key, value in scan.items() if key != "id"}}
                          for scan in scans}, **settings}


def report_subject_evidence(view, identifier):
    """Read the current report catalog's complete saved subject evidence."""
    subject = next(item for item in view["subjects"] if item["id"] == identifier)
    attachments = {item["id"]: item["result"] for item in view["attachments"]}
    result = deepcopy(attachments.get(subject.get("evidence_id"), {}))
    if subject.get("interpretation_refs"):
        result["interpretations"] = []
        for reference in subject["interpretation_refs"]:
            owner = attachments[reference["attachment_id"]]
            for key in reference["evidence_path"]:
                owner = owner[key]
            result["interpretations"].append({**deepcopy(owner), "analysis_sha256": reference["analysis_sha256"]})
    return result


def report_projection_input(comparison):
    """Materialize current private projector input for saved-data serialization fixtures."""
    from pathlib import Path

    from ml_platform_symbolic.data import read_json
    from ml_platform_symbolic.equation_evaluation.api import open_study_evidence
    from ml_platform_symbolic.report_data import _assemble_report_view

    path = Path(comparison) / "comparison.json"
    value = read_json(path)
    with open_study_evidence(value["study"]) as evidence:
        return _assemble_report_view(path, value, evidence, decision_dir=None, show_ids=None,
            prediction_interval=None, coverage=None, audit_dir=None, supplemental_comparison=None, display_units=None)
