"""Compare the same formulas under row and experimental-group weighting.

This deliberately simple synthetic example illustrates the evaluation target,
not a search method's performance. The zero reference fits every observation.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ml_platform_symbolic import audit_hypotheses, choose_hypothesis, compare_equations, create_study, export_outputs, fit_hypotheses
from ml_platform_symbolic.data import read_json, write_json
from ml_platform_symbolic.equation_evaluation import load_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--metric", default="rmse", help="Study selection and audit metric, e.g. abs_error_p95")
    parser.add_argument("--fit-demo", action="store_true", help="Also fit a constant under the two Train populations")
    args = parser.parse_args()
    root = args.run_dir.resolve()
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
                "data_kind": "synthetic", "final_history": "known_exposed",
                "scoring": {"primary": args.metric},
                "engineering_tolerance": {"metric": args.metric, "value": 1., "unit": "1"},
                "strata_column": "regime"}
        write_json(root / f"study-{aggregation}.json", plan)
        study = create_study(plan, run_dir=root / aggregation / "study")
        subjects = ["zero_reference@manual", "f@manual", "g@manual"]
        comparison = compare_equations(study, run_dir=root / aggregation / "comparison", pair_ids=subjects)
        decision = choose_hypothesis(comparison, audit_ids=subjects, reason="Audit all three prespecified formulas",
                                     run_dir=root / aggregation / "decision")
        audit = audit_hypotheses(study, decision, run_dir=root / aggregation / "audit")
        output = export_outputs(comparison, decision_dir=decision, audit_dir=audit, output_dir=root / aggregation / "output")
        reports.append(str(output / "report.html"))
    write_json(root / "reading.json", {
        "reports": reports,
        "row_mse": {"f": 100 / 101, "g": 25 / 101},
        "equal_group_mse": {"f": .5, "g": 12.5},
        "row_abs_error_p95": {"f": 1., "g": 0.},
        "equal_group_abs_error_p95": {"f": 1., "g": 5.},
        "meaning": "Row and equal-group weights reverse the f/g ordering. The zero reference remains best. The Final audit scores all three prespecified formulas with their frozen coefficients.",
    })
    if args.fit_demo:
        observations = data.assign(y=10 * data.x,
                                   batch=np.char.add(np.repeat(["T-", "S-", "F-"], 101), data.regime.to_numpy(dtype=str)))
        observations.to_csv(root / "fit-data.csv", index=False)
        fits = {}
        for aggregation, expected in (("rows", 10 / 101), ("equal_groups", 5.)):
            directory = root / ("fit-" + aggregation)
            fit_problem = {**problem, "fit_risk": aggregation,
                           "data": {**problem["data"], "local_path": str(root / "fit-data.csv")},
                           "split": {**problem["split"], "group_column": "batch"}}
            plan = {"problem": fit_problem, "sources": [{"manual": {"id": "constant", "expression": "a",
                    "parameters": {"a": {"value": 1., "unit": "1", "trainable": True}}}}],
                    "comparison_risk": {"aggregation": "rows"}}
            study = create_study(plan, run_dir=directory / "study")
            fit_dir = fit_hypotheses(study, run_dir=directory / "fit", ids=["constant@manual"])
            fit = read_json(fit_dir / "fit_0.json")
            fitted = fit["equation"]["parameters"]["a"]["value"]
            np.testing.assert_allclose(fitted, expected, rtol=1e-7)
            context, _, _, _ = load_study(study)
            derived = create_study({"prepared_run": context["prepared"]["run"],
                                    "sources": [{"derived": str(fit_dir / "fit_0.json")}],
                                    "comparison_risk": {"aggregation": "rows"}}, run_dir=directory / "derived")
            compared = compare_equations(derived, run_dir=directory / "comparison")
            published = export_outputs(compared, output_dir=directory / "output", figures=False)
            fits[aggregation] = {"constant": fitted, "analytic_reference": expected, "fit": str(fit_dir / "fit_0.json"),
                                 "report": str(published / "report.html")}
        write_json(root / "fit-reading.json", {"fit_policies": fits, "comparison_risk": "rows"})
    print({"reports": reports, "plans": str(root / "study-rows.json")})


if __name__ == "__main__":
    main()
