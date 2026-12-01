"""Freeze a prediction purpose, audit later observations, and transfer the equation.

Independent arithmetic here checks two synthetic workflows. Their fixed laws and
thresholds illustrate the operations on data whose observation history is known.
"""

import argparse
import csv
import json
import math
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

from ml_platform_symbolic import prepare_problem, read_report_evidence, run_discovery


def csv_file(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    return path


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cli(*arguments):
    return json.loads(subprocess.check_output([
        sys.executable, "-m", "ml_platform_symbolic", *map(str, arguments),
    ], text=True, encoding="utf-8"))


def audit_case(directory, *, deferred):
    sender = directory / "sender"
    receiver = directory / "receiver"
    sender.mkdir(parents=True, exist_ok=False)
    receiver.mkdir()
    x_unit = "m"

    def reference(x):
        return 0.5 + 2 * x if deferred else 2.4 - 2 / (1 + x)

    train_x = (0.5, 1, 1.5, 2, 3, 4)
    selection_x = (0.75, 1.25, 2.5)
    audit_x = (0.65, 1.6, 3.5) if deferred else (0.65, 0.98, 1.4)
    rows = [(f"{part}-{i}", part, x, reference(x))
            for part, values in (("train", train_x), ("selection", selection_x))
            for i, x in enumerate(values)]
    if deferred:
        rows.extend((f"audit-{i}", "final", x, "") for i, x in enumerate(audit_x))
    table = csv_file(sender / "observations.csv", ("sample_id", "x", "y"),
                     [(identifier, x, y) for identifier, _, x, y in rows])
    split = csv_file(sender / "split.csv", ("sample_id", "partition"),
                     [(identifier, part) for identifier, part, _, _ in rows])
    engines = ["mean", "linear"] if deferred else ["mean"]
    # Stable identities keep copied or rerun examples recognizable to the ledger.
    series = "deferred-linear" if deferred else "external-saturation"
    identity = {"namespace": f"synthetic-audit-example:{series}", "target": "reading"}
    problem = {
        "data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                 "units": {"x": x_unit, "y": "m"}, "observation_identity": identity},
        "split": {"file": str(split), **({"final_labels": "deferred"} if deferred else {})},
        "search": {"engines": engines, "seeds": [7]},
        "evaluation": {"mode": "holdout" if deferred else "exploratory"},
    }
    prepared = prepare_problem(problem, run_dir=sender / "prepared")
    sources = [{"discovery": str(run_discovery(prepared, engine, 7, sender / engine)["summary"])}
               for engine in engines]
    if not deferred:
        sources.append({"manual": {"id": "saturation", "expression": "a+b*x/(length+x)", "parameters": {
            "a": {"value": 0.4, "unit": "m", "trainable": False},
            "b": {"value": 2.0, "unit": "m", "trainable": False},
            "length": {"value": 1.0, "unit": "m", "trainable": False},
        }, "knowledge": "Specified saturation equation for this synthetic demonstration"}})
    absolute, relative = 0.02, 0.15
    plan = json_file(sender / "study-plan.json", {
        "prepared_run": str(prepared["run"]), "sources": sources, "purpose": "local_prediction",
        "question": "Do the frozen predictions satisfy the use criteria on the later observations?",
        **({"final_history": "declared_unseen"} if deferred else {}),
        "engineering_tolerance": {"metric": "rmse", "value": absolute, "unit": "m"},
        "regions": {"operating": {"x": [0.6, audit_x[-1]]}},
        "prediction_comparison": {"reference": {"engine": "mean", "seed": 7}, "region": "operating",
                                  "metric": "rmse", "minimum_improvement": {"value": relative, "unit": "m"}},
    })
    study = sender / "study"
    comparison = sender / "comparison"
    cli("study", plan, "--run-dir", study)
    cli("compare", study, "--by-method", "--run-dir", comparison)
    frozen = read(comparison / "comparison.json")
    baseline = frozen["prediction_comparison"]["reference_id"]
    candidate, = [identifier for identifier in frozen["display_ids"] if identifier != baseline]
    choice = sender / "choice"
    audit_subjects = ("--audit-id", candidate, "--audit-id", baseline) if deferred else ()
    cli("choose", comparison, "--id", candidate, *audit_subjects,
        "--reason", "Freeze the eligible response and the declared baseline before observing audit labels",
        "--run-dir", choice)

    # Give the auditor measurements only after the comparison and choice exist.
    offsets = (0.004, -0.007, 0.006) if deferred else (0.08, -0.04, 0.05)
    observed = [reference(x) + error for x, error in zip(audit_x, offsets, strict=True)]
    ids = [f"audit-{i}" for i in range(len(audit_x))]
    if deferred:
        release = csv_file(sender / "released.csv", ("sample_id", "y"), reversed(list(zip(ids, observed, strict=True))))
        request = ("--final-labels", release)
    else:
        centimetres = [Decimal(str(value)).scaleb(2) for value in audit_x]
        # Publish an exact decimal unit change so the same measurements can be audited again.
        millimetres = [Decimal(str(y)).scaleb(3) for y in observed]
        separate = csv_file(sender / "separate.csv", ("sample_id", "x", "y"),
                            zip(ids, centimetres, millimetres, strict=True))
        request = ("--external", json_file(sender / "external.json", {
            "table": separate.name, "source": "Separate synthetic measurements in centimetres and millimetres",
            "units": {"x": "cm", "y": "mm"}, "history": "declared_unseen", "observation_identity": identity,
        }))
    audit = sender / "audit"
    cli("audit", study, "--decision", choice, *request, "--run-dir", audit)
    saved = read(audit / "audit.json")
    measured, = [item for item in saved["results"] if item["id"] == candidate]
    contrast, = [item for item in saved["prediction_comparison"]["results"] if item["id"] == candidate]
    reference_rmse = math.sqrt(math.fsum(error**2 for error in offsets) / len(offsets))
    mean = math.fsum(map(reference, train_x)) / len(train_x)
    improvement = math.sqrt(math.fsum((y - mean)**2 for y in observed) / len(observed)) - reference_rmse
    assert math.isclose(measured["target_metrics"]["rmse"], reference_rmse, abs_tol=5e-7)
    assert measured["prediction_support"]["established"] == (reference_rmse <= absolute)
    assert math.isclose(contrast["improvement"], improvement, abs_tol=5e-7)
    assert contrast["status"] == ("threshold_met" if improvement >= relative else "threshold_not_met")
    assert saved["prediction_comparison"]["n_rows"] == len(ids)
    assert saved["selection_changed"] is saved["refit"] is False
    if not deferred:
        metres = [y.scaleb(-3) for y in millimetres]
        reissued_rows = list(zip(ids, audit_x, metres, strict=True))
        reissued = csv_file(sender / "reissued.csv", ("sample_id", "x", "y"), reversed(reissued_rows))
        repeat_request = json_file(sender / "reissued.json", {
            "table": reissued.name, "source": "Same separate measurements reissued in metres",
            "units": {"x": x_unit, "y": "m"}, "history": "declared_unseen",
        })
        repeat = sender / "repeat"
        cli("audit", study, "--decision", choice, "--external", repeat_request, "--run-dir", repeat)
        repeated = read(repeat / "audit.json")
        repeated_measure, = [item for item in repeated["results"] if item["id"] == candidate]
        assert math.isclose(repeated_measure["target_metrics"]["rmse"], reference_rmse, abs_tol=5e-7)
        repeated_contrast, = [item for item in repeated["prediction_comparison"]["results"] if item["id"] == candidate]
        assert repeated["prediction_comparison"]["n_rows"] == len(ids)
        assert repeated_contrast["status"] == contrast["status"]
        assert math.isclose(repeated_contrast["improvement"], improvement, abs_tol=5e-7)
        original_cohort, = saved["observation_use"]
        reissued_cohort, = repeated["observation_use"]
        assert original_cohort["data_sha256"] != reissued_cohort["data_sha256"]
        assert original_cohort["collection_sha256"] == reissued_cohort["collection_sha256"] is not None
        assert repeated["final_evidence_role"] == "External observation audit; prior exposure recorded"
        readout = sender / "readout"
        cli("outputs", comparison, "--decision", choice, "--audit", audit,
            "--no-figures", "--output", readout)
        for name, value_column, value in (("audit_metrics", "prediction_support", str(reference_rmse <= absolute)),
                                            ("audit_prediction_comparison", "status", contrast["status"])):
            with (readout / "tables" / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
                row = next(item for item in csv.DictReader(stream) if item["subject_id"] == candidate)
                assert row[value_column] == value and row["role"] == saved["final_evidence_role"]
        assert (readout / "report.html").is_file()

    subjects = json_file(sender / "subjects.json", {"chosen": candidate})
    cli("export", comparison, "--decision", choice, "--audit", audit, "--subjects", subjects,
        "--no-figures", "--run-dir", receiver / "result")
    original_table = "original_observations_final" if deferred else "original_observations_external"
    reading = read_report_evidence(receiver / "result", subjects=[candidate, baseline],
                                   tables=["audit_metrics", "audit_prediction_comparison", original_table])
    assert set(reading["subjects"]) == {candidate, baseline}
    [criterion] = [row for row in reading["tables"]["audit_prediction_comparison"]["rows"] if row["subject_id"] == candidate]
    assert criterion["status"] == contrast["status"] and criterion["reference_id"] == baseline
    labels = release if deferred else separate
    with labels.open(encoding="utf-8", newline="") as stream:
        original_labels = {row["sample_id"]: row["y"] for row in csv.DictReader(stream)}
    original_rows = reading["tables"][original_table]["rows"]
    assert [row["sample_id"] for row in original_rows] == ids
    assert all(row["original_target"] == original_labels[row["sample_id"]]
               and row["original_target_unit"] == ("m" if deferred else "mm") for row in original_rows)
    assert all(row["original_input_units"] == {"x": "m" if deferred else "cm"} for row in original_rows)
    x = (0.9, 2.1)
    received_unit = "cm" if deferred else x_unit
    inputs = csv_file(receiver / "new-input.csv", ("x",),
                      [(Decimal(str(value)).scaleb(2) if deferred else value,) for value in x])
    units = json_file(receiver / "units.json", {"x": received_unit})
    prediction = receiver / "new-calculation"
    cli("predict", receiver / "result", "--subject", "chosen", "--data", inputs, "--units", units,
        "--output-unit", "mm", "--run-dir", prediction)
    expected = [1000 * reference(value) for value in x]
    with (prediction / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        for row, value in zip(csv.DictReader(stream), expected, strict=True):
            assert row["valid"] == "True" and math.isclose(float(row["prediction"]), value, abs_tol=5e-4)
    json_file(receiver / "expected.json", {"prediction_mm": expected, "reference_rmse_m": reference_rmse,
                "reference_improvement_m": improvement, "observation_role": saved["final_evidence_role"],
                "original_observations_table": original_table})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    root = parser.parse_args().run_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    audit_case(root / "deferred-linear", deferred=True)
    audit_case(root / "external-saturation", deferred=False)
    print(root)


if __name__ == "__main__":
    main()
