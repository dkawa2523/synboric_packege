"""Compare one response across independently sampled experiments and fixed formulas."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ml_platform_symbolic import create_study, evaluate_equations, export_result, load_result
from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    root = parser.parse_args().run_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)

    x = np.tile([1., 2., 3.], 8)
    groups = np.repeat(np.arange(8), 3)
    frame = pd.DataFrame({"sample_id": [f"row{i}" for i in range(len(x))], "experiment": [f"g{i}" for i in groups],
                          "x": x, "y": (1 + .13 * groups) * x * x + 2 * x + groups / 7})
    table, split = root / "observations.csv", root / "split.csv"
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train"] * 18 + ["selection"] * 3 + ["final"] * 3).to_csv(split, index=False)

    coefficient = {"value": 1., "unit": "1", "trainable": True}
    problem = {"data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y", "units": {"x": "1", "y": "1"}},
               "split": {"file": str(split), "group_column": "experiment"}, "search": {"engines": []}}
    left, right = "line@manual", "quadratic@manual"
    study = create_study({
        "problem": problem,
        "sources": [
            # The two products use the same identifiable coefficient combination.
            # The separate a and b values describe a representative factorization.
            {"manual": {"id": "line", "expression": "(a*b)*x+((b*a)+d)",
                        "parameters": {name: coefficient for name in ("a", "b", "d")}}},
            {"manual": {"id": "quadratic", "expression": "c*x*x+d*x+e", "parameters": {name: coefficient for name in ("c", "d", "e")}}},
        ],
    }, run_dir=root / "study")
    result = evaluate_equations(study, {
        "kind": "quantity_difference",
        "pair": [left, right],
        # Two explicit coefficient expressions for the same response at x=2.
        # The left expression writes the identified product in reverse order.
        "quantities": {"response_at_two": {"unit": "1", "definitions": {
            left: {"expression": "3*(b*a)+d"},
            right: {"expression": "4*c+2*d+e"},
        }}},
        "sampling_unit": "groups",
        "assumptions": "The experimental runs are independent samples. Each joint draw preserves all measurements within a run.",
        "confidence_level": .8,
        "draws": 24,
        "seed": 222,
    }, run_dir=root / "contrast")
    [answer] = read_evaluation_result(result)["answers"]
    targets = {alias: answer[key] for alias, key in (("left_fit", "left_fit_id"), ("right_fit", "right_fit_id")) if answer[key]}
    output = export_result(result, run_dir=root / "result", subjects={"line": left, "quadratic": right, **targets})
    received = load_result(output, load_predictors=False)
    [request] = received["request_templates"].values()
    recipient = create_study({"problem": problem, "sources": received["sources"]}, run_dir=root / "receiver")
    evaluate_equations(recipient, request, run_dir=root / "contrast-replayed")
    print(output / "report.html")


if __name__ == "__main__":
    main()
