"""Refit a received equation with a shared slope and one offset per experiment."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ml_platform_symbolic import (
    compare_equations, create_study, evaluate_equations, export_result, load_result, predict_csv,
)
from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    root = parser.parse_args().run_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)

    labels = np.repeat(["001", "002", "003", "held-back-a", "held-back-b"], 4)
    x = np.tile(np.arange(1., 5.), 5)
    observed = np.repeat([2.5, 3., 4., 2., 2.], 4) * x + np.repeat([1., 5., 7., 3., 9.], 4)
    frame = pd.DataFrame({"sample_id": [f"p{i}" for i in range(len(x))], "experiment": labels,
                          "x": 100 * x, "z": np.ones(len(x)), "y": 1000 * observed})
    table, split = root / "observations.csv", root / "split.csv"
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train"] * 12 + ["selection"] * 4 + ["final"] * 4).to_csv(split, index=False)
    data = {"local_path": str(table), "feature_columns": ["x", "z"], "target_column": "y",
            "units": {"x": "cm", "z": "1", "y": "mm"}}
    problem = {"split": {"file": str(split), "group_column": "experiment"}, "search": {"engines": []}}
    original = create_study({
        "problem": {**problem, "data": {**data, "domain": {"x": [100, 400], "z": [0, 1]}},
                    "requirements": {"required_responses": {"points": [{"x": 100, "z": 0}],
                                                           "bounds": [2000, 2000], "enforcement": "hard"}}},
        "sources": [{"manual": {"id": "common", "expression": "slope*x+offset*z", "parameters": {
            "slope": {"value": 2., "unit": "1", "trainable": True},
            "offset": {"value": 1., "unit": "m", "trainable": True},
        }}}],
    }, run_dir=root / "original-study")
    comparison = compare_equations(original, run_dir=root / "original-comparison", pair_ids=[])
    transfer = export_result(comparison, run_dir=root / "original-result", figures=False,
                             subjects={"shared-equation": "common@manual"})
    received = load_result(transfer, load_predictors=False)
    study = create_study({
        "problem": {**problem, "data": {**data, "domain": {"x": [100, 400], "z": [0.5, 1]}}},
        "sources": received["sources"],
    }, run_dir=root / "study")
    result = evaluate_equations(study, {"kind": "group_fit", "id": received["subject_ids"]["shared-equation"],
        "shared_parameters": ["slope"], "group_parameters": ["offset"]}, run_dir=root / "joint-fit")
    saved = read_evaluation_result(result)
    if saved["outcome"] != "ok":
        raise RuntimeError(saved["reason"])
    subjects = {row["group"]: row["prediction_record"]["id"] for row in saved["results"]}
    package = export_result(result, run_dir=root / "result",
                            subjects={"input_equation": received["subject_ids"]["shared-equation"], **subjects},
                            figures=False)
    new_data = root / "new-input.csv"
    new_data.write_text("sample_id,x,z,experiment\nknown,200,1,001\nother,200,1,002\nnew,200,1,unknown\n",
                        encoding="utf-8")
    predict_csv(package, new_data, run_dir=root / "receive-001", subject="001")
    transferred = load_result(package, load_predictors=False)
    [request] = transferred["request_templates"].values()
    receiving_problem = {**problem, "data": {**data, "domain": {"x": [100, 400], "z": [0.5, 1]}}}
    receiver = create_study({"problem": receiving_problem, "sources": transferred["sources"]}, run_dir=root / "receiver")
    evaluate_equations(receiver, request, run_dir=root / "joint-fit-replayed")
    print(package / "report.html")


if __name__ == "__main__":
    main()
