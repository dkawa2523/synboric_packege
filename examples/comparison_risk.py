"""Compare the same formulas under row and experimental-group weighting.

This deliberately simple synthetic example illustrates the evaluation target,
not a search method's performance. The zero reference fits every observation.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ml_platform_symbolic import compare_equations, create_study, export_outputs
from ml_platform_symbolic.data import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    root = parser.parse_args().run_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    x = np.tile([0.] * 100 + [1.], 3)
    data = pd.DataFrame({"sample_id": [f"s{i}" for i in range(len(x))],
                         "site": [f"site{i}" for i in range(len(x))],
                         "regime": np.tile(["A"] * 100 + ["B"], 3), "x": x, "y": 0.})
    data.to_csv(root / "data.csv", index=False)
    data[["sample_id"]].assign(partition=np.repeat(["train", "selection", "final"], 101)).to_csv(root / "split.csv", index=False)
    problem = {"data": {"local_path": str(root / "data.csv"), "feature_columns": ["x"], "target_column": "y",
                        "units": {"x": "1", "y": "1"}},
               "split": {"file": str(root / "split.csv"), "group_column": "site"},
               "search": {"engines": []}, "evaluation": {"mode": "holdout"}, "requirements": {"max_nodes": 30}}
    sources = [{"manual": {"id": name, "expression": expression}}
               for name, expression in (("zero_reference", "0"), ("f", "1-x"), ("g", "5*x"))]
    reports = []
    for aggregation in ("rows", "equal_groups"):
        policy = {"aggregation": aggregation}
        if aggregation == "equal_groups":
            policy["group_column"] = "regime"
        plan = {"problem": problem, "sources": sources, "comparison_risk": policy,
                "question": "Do f and g change order when groups replace rows as the equally weighted target?",
                "data_kind": "synthetic", "engineering_tolerance": {"value": 1., "unit": "1"},
                "strata_column": "regime"}
        write_json(root / f"study-{aggregation}.json", plan)
        study = create_study(plan, run_dir=root / aggregation / "study")
        comparison = compare_equations(study, run_dir=root / aggregation / "comparison",
            pair_ids=["zero_reference@manual", "f@manual", "g@manual"])
        output = export_outputs(comparison, output_dir=root / aggregation / "output")
        reports.append(str(output / "report.html"))
    write_json(root / "reading.json", {
        "reports": reports,
        "row_mse": {"f": 100 / 101, "g": 25 / 101},
        "equal_group_mse": {"f": .5, "g": 12.5},
        "meaning": "The same observations give a different f/g order for different evaluation targets. The zero reference remains best. No fit, discovery or Final scoring occurs.",
    })
    print({"reports": reports, "plans": str(root / "study-rows.json")})


if __name__ == "__main__":
    main()
