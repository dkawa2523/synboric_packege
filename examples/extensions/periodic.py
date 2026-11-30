"""Compare a grid-selected period with an affine fit, then send both fixed equations."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ml_platform_symbolic import (
    export_result, freeze_discovery_comparison, load_result, prepare_discovery_task, prepare_problem,
    run_task_discovery, score_representatives,
)
from ml_platform_symbolic.data import read_json, write_json
from ml_platform_symbolic.domains import register_runtime_extension


def check_receiver(calculation, receiver):
    times = np.array([.5, 6., 9.])
    ids = ["early", "late", "outside"]
    pd.DataFrame({"sample_id": ids, "time": times}).to_csv(receiver / "new-input.csv", index=False)
    write_json(receiver / "units.json", {"time": "s"})
    records = load_result(receiver / "result", load_predictors=False)["records"]
    verified = {}
    for engine, record in records.items():
        output = receiver / f"check-{engine}"
        subprocess.run([sys.executable, "-m", "ml_platform_symbolic", "predict", "result", "--subject", engine,
                        "--data", "new-input.csv", "--units", "units.json", "--run-dir", output.name],
                       cwd=receiver, check=True)
        actual = pd.read_csv(output / "predictions.csv")
        assert actual.sample_id.tolist() == ids and actual.valid.tolist() == [True, True, False]
        assert pd.isna(actual.prediction.iloc[2]) and actual.invalid_reason.iloc[2] == "outside_declared_input_domain"
        summary = read_json(calculation / "discover" / engine / "0/engine_summary.json")
        original, = [row["native"] for row in summary["native_outputs"] if row["candidate_id"] == record["candidate_id"]]
        if engine == "lomb_scargle":
            phase = 2 * np.pi * original["frequency_hz"] * times[:2]
            basis = [np.ones(2), np.sin(phase), np.cos(phase)]
        else:
            assert all(term in ({"const": 1.}, {"var": "x0"}) for term in original["basis"])
            basis = [times[:2] if "var" in term else np.ones(2) for term in original["basis"]]
        reference = np.column_stack(basis) @ original["coefficients"]
        observed = actual.prediction.iloc[:2].to_numpy()
        np.testing.assert_allclose(observed, reference, rtol=1e-12, atol=1e-12)
        verified[engine] = dict(reference_m=reference.tolist(), predictions_m=observed.tolist(),
                                max_absolute_error_m=float(np.max(np.abs(observed - reference))),
                                invalid_sample=ids[2], invalid_reason=actual.invalid_reason.iloc[2])
    write_json(receiver / "verification.json", verified)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    register_runtime_extension("workbench_lomb_scargle", "1.0.0")

    # An ascending grid fixed for both cases; the synthetic frequency lies between grid points.
    frequencies_hz = [i / 100 for i in range(20, 141, 2)]
    rng = np.random.default_rng(1953)
    seconds = rng.uniform(0, 8, 120)
    angle = 2 * np.pi * .733 * seconds
    observed = {"oscillation": 1.1 + .6 * np.sin(angle) - .25 * np.cos(angle),
                "trend": 1.1 + .35 * seconds}
    for case, displacement in observed.items():
        calculation = root / case
        calculation.mkdir()
        frame = pd.DataFrame({"sample_id": [f"obs{i}" for i in range(len(seconds))],
                              "time": 1000 * seconds, "displacement": displacement})
        frame.to_csv(calculation / "data.csv", index=False)
        frame[["sample_id"]].assign(partition=["train"] * 60 + ["selection"] * 30 + ["final"] * 30).to_csv(
            calculation / "split.csv", index=False)
        config = {
            "data": {"local_path": str(calculation / "data.csv"), "feature_columns": ["time"],
                     "target_column": "displacement", "units": {"time": "ms", "displacement": "m"},
                     "domain": {"time": [0, 8000]}},
            "split": {"file": str(calculation / "split.csv")},
            "evaluation": {"mode": "holdout"},
            "search": {"engines": ["linear", "lomb_scargle"], "seeds": [0], "max_wall_seconds": 60,
                       "engine_options": {"linear": {"max_terms": 2, "ridge": 0},
                                          "lomb_scargle": {"frequencies_hz": frequencies_hz}}},
            "requirements": {"allowed_operators": ["add", "mul", "sin", "cos"], "max_nodes": 40,
                             "require_units": True},
        }
        write_json(calculation / "problem.json", config)
        refs = prepare_problem(config, run_dir=calculation / "prepare", study_plan={
            "purpose": "local_prediction", "data_kind": f"Constructed {case} on irregular sample times",
            "final_history": "known_exposed",
            "question": "How do a single sinusoid and the linear baseline predict the same held-out observations?",
        })
        prepare_discovery_task(refs, run_dir=calculation)
        for engine in config["search"]["engines"]:
            run_task_discovery(calculation, engine, 0)
        comparison = freeze_discovery_comparison(calculation)
        rows = read_json(comparison / "comparison.json")["method_summaries"]
        subjects = {row["engine"]: row["representative_id"] for row in rows}
        audit = score_representatives(calculation / "study", comparison_dir=comparison, run_dir=calculation / "audit")
        assert {r["id"] for r in read_json(audit / "audit.json")["results"]} == set(subjects.values())
        package = export_result(comparison, subjects=subjects, audit_dir=audit, run_dir=calculation / "package")
        receiver = root / "receiver" / case
        receiver.mkdir(parents=True)
        package.rename(receiver / "result")
        check_receiver(calculation, receiver)
        print(receiver / "result/report.html")


if __name__ == "__main__":
    main()
