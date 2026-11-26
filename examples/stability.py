"""Prepare an explicit structural-stability experiment without running it.

First run this example in core. Then invoke scripts/run_stability.py on the
host with --prepared RUN/parent --plan RUN/stability-plan.json --run-dir NEW.
Each draw uses the ordinary native launcher; Final is not copied or accessed.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ml_platform_symbolic import prepare_problem
from ml_platform_symbolic.data import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    x = np.repeat(np.linspace(.3, 3, 12), 2)
    noise = np.random.default_rng(15).normal(0, .03, len(x))
    frame = pd.DataFrame({"sample_id": [f"s{i}" for i in range(len(x))], "trial": np.repeat(np.arange(12), 2),
                          "x": x, "y": 1+2*x+noise})
    frame.to_csv(root / "observations.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"]*16+["selection"]*4+["final"]*4).to_csv(root / "split.csv", index=False)
    config = {"data": {"local_path": str(root / "observations.csv"), "feature_columns": ["x"], "target_column": "y",
                       "units": {"x": "1", "y": "1"}},
              "split": {"file": str(root / "split.csv"), "group_column": "trial"},
              "search": {"engines": ["dictionary"], "seeds": [11], "max_wall_seconds": 300},
              "requirements": {"max_nodes": 20, "max_free_parameters": 5}}
    prepare_problem(config, run_dir=root / "parent")
    write_json(root / "stability-plan.json", {"mode": "resample", "unit": "group",
        "resample_seeds": [21, 22, 23], "search_seeds": [11], "engines": ["dictionary"],
        "structure_patterns": [{"id": "input_x", "label": "Input x", "pattern": {"var": "x"}}],
        "operation": "discover", "study_plan": {"final_history": "unknown",
            "data_kind": "Constructed repeated linear response with Gaussian noise; group bootstrap, fixed original Selection"}})
    print({"prepared": str(root / "parent"), "plan": str(root / "stability-plan.json")})


if __name__ == "__main__":
    main()
