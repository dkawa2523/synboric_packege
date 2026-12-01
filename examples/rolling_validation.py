"""Estimate the upper tail of prediction error after fitting on the most recent measurements."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ml_platform_symbolic import export_outputs, prepare_problem, run_validation
from ml_platform_symbolic.data import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    root = parser.parse_args().run_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    day = np.repeat(np.arange(32), 2)
    length = np.tile([1., 3.], 32)
    data = pd.DataFrame({"sample_id": [f"r{i}" for i in range(len(day))], "day": day,
                         "length": length, "response": (1. + 0.01 * day**2) * length})
    data.to_csv(root / "table.csv", index=False)
    data[["sample_id"]].assign(partition=np.repeat(["train", "selection", "final"], [48, 8, 8])).to_csv(
        root / "split.csv", index=False)
    problem = {"data": {"local_path": str(root / "table.csv"), "feature_columns": ["length"],
                        "target_column": "response", "units": {"length": "cm", "response": "cm"}},
               "split": {"file": str(root / "split.csv")}, "search": {"engines": []}}
    plan = {"question": "What is the 95th percentile of absolute prediction error after fitting on the previous six days?",
            "data_kind": "synthetic", "final_history": "known_exposed",
            "scoring": {"primary": "abs_error_p95", "report": ["abs_error_p95", "mae", "r2"]},
            "validation": {"method": "rolling", "time_column": "day", "train_size": 6, "gap": 1,
                           "test_size": 4, "target": "fixed_structure_fit",
                           "structures": [{"id": "slope", "expression": "a*length", "parameters": {
                               "a": {"value": 1., "unit": "1", "trainable": True}}}]}}
    write_json(root / "problem.json", problem)
    write_json(root / "plan.json", plan)
    prepared = prepare_problem(problem, study_plan=plan, run_dir=root / "parent")
    result = run_validation(prepared, run_dir=root / "validation")
    report = export_outputs(result, output_dir=root / "report")
    print(report / "report.html")


if __name__ == "__main__":
    main()
