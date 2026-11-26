"""Two disclosed hypotheses agree on a confounded design and differ elsewhere.

This is a model-interpretation example, not blind discovery or a causal result.
Input support, fixed subjects and external scoring use the common Study APIs.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ml_platform_symbolic import (
    audit_hypotheses,
    choose_hypothesis,
    compare_equations,
    create_study,
    evaluate_equations,
    export_result,
)
from ml_platform_symbolic.data import write_json


def run_example(directory, *, effects=None):
    output = Path(directory).resolve()
    output.mkdir(parents=True, exist_ok=False)
    calculation = output / "calculation"
    calculation.mkdir()
    x = np.linspace(-1, 1, 32)
    frame = pd.DataFrame({"sample_id": [f"observed-{i}" for i in range(len(x))],
                          "x": x, "z": x, "y": 2*x+x*x})
    frame.to_csv(calculation / "table.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"]*16+["selection"]*16).to_csv(
        calculation / "split.csv", index=False,
    )
    compared_ids = ["given_relation@manual", "confounded_alias@manual"]
    study = create_study({
        "problem": {
            "data": {"local_path": str(calculation / "table.csv"), "feature_columns": ["x", "z"],
                     "target_column": "y", "units": {"x": "1", "z": "1", "y": "1"}},
            "split": {"file": str(calculation / "split.csv")},
            "search": {"engines": ["linear"]},
            "requirements": {"allowed_operators": ["add", "mul"], "require_units": True},
            "evaluation": {"mode": "exploratory"},
        },
        "sources": [{"manual": {"id": name, "expression": expression,
                                 "knowledge": "Supplied counterexample hypothesis, not a discovered law"}}
                    for name, expression in [("given_relation", "2*x+z*z"), ("confounded_alias", "2*z+x*x")]] + [
                        {"manual": {"id": "coefficient_family", "expression": "a*x+b*z+z*z", "parameters": {
                            name: {"value": 1., "trainable": True, "unit": "1", "bounds": [-4, 4]}
                            for name in ("a", "b")},
                            "knowledge": "Declared unfitted point a=b=1. On the observed x=z design, only a+b changes the response; local directions are not a CI or global identification proof."}}],
        "parameter_evidence_ids": ["coefficient_family@manual"],
        "question": "Does agreement on x=z establish the response away from that observed design?",
        "data_kind": "Disclosed deterministic synthetic example",
        "final_history": "known_exposed",
        "input_distance": True,
    }, run_dir=calculation / "study")
    analysis = evaluate_equations(study, {'kind': 'interpretation', 'ids': compared_ids,
        'reference': {"x": 0, "z": 0}, 'paths': [
            {"id": "vary_x_at_fixed_z", "at": {"x": 0, "z": .2}, "direction": {"x": 1, "z": 0},
             "steps": np.linspace(-.8, .8, 21).tolist(), "path_unit": "1",
             "derivative_step": .001,
             "scope": "Leaves the observed x=z design; a model response, not an observed causal effect."},
            {"id": "along_observed_design", "at": {"x": 0, "z": 0}, "direction": {"x": 1, "z": 1},
             "steps": np.linspace(-.8, 2, 29).tolist(), "path_unit": "1",
             "derivative_step": .001,
             "scope": "Hypotheses agree along x=z, including unobserved values; no accuracy guarantee follows."},
        ]}, run_dir=calculation / "interpretation")
    evaluations = [analysis]
    if effects is not None:
        evaluations.append(evaluate_equations(study, {
            "kind": "effects", "ids": compared_ids, "method": effects, "bins": 4, "centering": "zero_integral",
        }, run_dir=calculation / "effects"))
    comparison = compare_equations(study, run_dir=calculation / "comparison", evaluations=evaluations,
                                   pair_ids=compared_ids)
    decision = choose_hypothesis(
        comparison, run_dir=calculation / "choice", candidate_id=None,
        audit_ids=compared_ids,
        reason="Freeze both supplied hypotheses for descriptive external audit; no deployment adoption.",
    )
    # Create separately identified observations only after freezing the subjects.
    X = np.random.default_rng(106458).uniform(-1, 1, (64, 2))
    external = pd.DataFrame({"sample_id": [f"external-{i}" for i in range(len(X))],
                             "x": X[:, 0], "z": X[:, 1], "y": 2*X[:, 0]+X[:, 1]**2})
    external.to_csv(calculation / "external.csv", index=False)
    request = write_json(calculation / "external.json", {
        "table": "external.csv", "units": {"x": "1", "z": "1", "y": "1"},
        "source": "Disclosed synthetic independent input draw; technical counterexample, not equipment observations",
        "history": "known_exposed",
    })
    audit = audit_hypotheses(study, decision, run_dir=calculation / "audit", external=request)
    package = export_result(comparison, run_dir=output / "result", decision_dir=decision, audit_dir=audit,
                            subjects={"given_relation": "given_relation@manual", "alternative": "confounded_alias@manual",
                                      "coefficient_family": "coefficient_family@manual"})
    print(package / "report.html")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--effects", choices=("ale", "rhale"),
                        help="Add conditional effects of the Train reference; requires equation-analysis profile")
    args = parser.parse_args()
    print(run_example(args.output, effects=args.effects))
