"""Choose a structure on one acquisition and estimate its coefficient on another."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from ml_platform_symbolic import (
    choose_hypothesis,
    compare_equations,
    create_study,
    evaluate_equations,
    export_result,
    finalize_hypothesis,
)
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.equation_evaluation.api import load_study, read_evaluation_result
from ml_platform_symbolic.question_results import conditional_request


def acquisition(root, seed, phase, random):
    x = np.arange(1., 13.)
    specimens = [f"series-{seed}-{phase}-{index}" for index in range(len(x))]
    table = root / f"{phase}.csv"
    split = root / f"{phase}-split.csv"
    frame = pd.DataFrame({"sample_id": specimens, "specimen": specimens, "x": x,
                          "y": 2 * x + random.normal(0, .15, len(x))})
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train"] * 8 + ["selection"] * 2 + ["final"] * 2).to_csv(split, index=False)
    return {"data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                     "units": {"x": "1", "y": "1"}, "observation_identity": {
                         "namespace": "example.coefficient-inference", "group": "specimen"}},
            "split": {"file": str(split), "group_column": "specimen"}, "search": {"engines": []}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=428, help="Seed identifying both synthetic acquisitions")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    root.mkdir(parents=True)
    search_seed, inference_seed = np.random.SeedSequence(args.seed).spawn(2)
    search_problem = acquisition(root, args.seed, "structure-selection", np.random.default_rng(search_seed))
    inference_problem = acquisition(root, args.seed, "coefficient-estimation", np.random.default_rng(inference_seed))

    study = create_study({"problem": search_problem, "sources": [
        {"manual": {"id": "proportional", "expression": "slope*x", "parameters": {
            "slope": {"value": 2., "unit": "1", "bounds": [0., 4.], "trainable": True}}}},
        {"manual": {"id": "constant", "expression": "10"}},
    ]}, run_dir=root / "structures")
    pair = ("proportional@manual", "constant@manual")
    comparison = compare_equations(study, run_dir=root / "structure-comparison", pairs=[pair])
    _, _, rows, _ = load_study(study)
    selected = min(rows, key=lambda row: row["metrics"]["selection"]["rmse"])["id"]
    assert selected == pair[0]
    frozen = export_result(comparison, run_dir=root / "frozen-structure", subjects={"selected": selected}, figures=False)
    bundle = frozen / read_json(frozen / "result_manifest.json")["subjects"]["selected"]["file"]

    quantity = {"unit": "1", "definition": {"expression": "slope"}}
    question = conditional_request("slope", confidence_level=.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": .15, "unit": "1"})
    inference = create_study({"problem": inference_problem, "sources": [{"bundle": str(bundle)}],
        "purpose": "parameter_interpretation", "coefficient_inference": {
            "basis": "independent", "compatibility_level": .95,
            "reason": "Fixed structure. Independent synthetic measurement errors and distinct specimens."},
        "required_answers": [{"subject": "fit", "kind": "rational_interval",
            "request": {"column": "x", "unit": "1", "interval": [1., 8.], "at": {},
                        "monotonicity": "nondecreasing"}}],
        "quantity_tolerances": {"slope": {"unit": "1", "max_width": .2, "quantity": quantity, "request": question}},
    }, run_dir=root / "inference")
    context, [record], _, arrays = load_study(inference)
    evaluated = evaluate_equations(inference, {"kind": "interval", "method": "profile", "quantities": {"slope": quantity},
        "questions": {"slope": {**question, "range": [0., 4.]}},
    }, run_dir=root / "profile")
    [result] = read_evaluation_result(evaluated)["results"]
    x, y = arrays["train_X"][:, 0], arrays["train_y"]
    slope = x @ y / (x @ x)
    assert np.isclose(result["questions"][0]["optimum_value"], slope)
    assert context["coefficient_inference"]["status"] == "eligible"

    comparison = compare_equations(inference, run_dir=root / "inference-comparison", evaluations=[evaluated])
    decision = choose_hypothesis(comparison, run_dir=root / "decision", candidate_id=record["id"],
                                 reason="Check the slope, its direction and the known measurement noise on distinct specimens")
    status = read_json(decision / "decision.json")["status"]
    compatible = np.sum(((y - slope * x) / .15)**2) <= chi2.ppf(.95, len(x) - 1)
    if status == "adopt":
        assert compatible and slope >= 0
        finalize_hypothesis(inference, decision, run_dir=root / "coefficient-result")
    elif not compatible:
        assert status == "defer"
    output = export_result(comparison, decision_dir=decision, run_dir=root / "result",
        subjects={"structure": record["id"], "coefficient_fit": result["prediction_record"]["id"]}, figures=False)
    print(output / "report.html")


if __name__ == "__main__":
    main()
