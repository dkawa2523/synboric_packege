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
    export_outputs,
)
from ml_platform_symbolic.data import write_json


def run_example(directory):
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
                    for name, expression in [("given_relation", "2*x+z*z"), ("confounded_alias", "2*z+x*x")]],
        "question": "Does agreement on x=z establish the response away from that observed design?",
        "data_kind": "Disclosed deterministic synthetic example",
        "final_history": "known_exposed",
        "input_distance": True,
    }, run_dir=calculation / "study")
    analysis = evaluate_equations(study, "interpretation", run_dir=calculation / "interpretation", options={
        "paths": [
            {"id": "vary_x_at_fixed_z", "at": {"x": 0, "z": .2}, "direction": {"x": 1, "z": 0},
             "steps": np.linspace(-.8, .8, 21).tolist(), "path_unit": "1",
             "scope": "Leaves the observed x=z design; a model response, not an observed causal effect."},
            {"id": "along_observed_design", "at": {"x": 0, "z": 0}, "direction": {"x": 1, "z": 1},
             "steps": np.linspace(-.8, 2, 29).tolist(), "path_unit": "1",
             "scope": "Hypotheses agree along x=z, including unobserved values; no accuracy guarantee follows."},
        ],
    })
    comparison = compare_equations(study, run_dir=calculation / "comparison", evaluations=[analysis])
    decision = choose_hypothesis(
        comparison, run_dir=calculation / "choice", candidate_id=None,
        audit_ids=["given_relation@manual", "confounded_alias@manual"],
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
    export_outputs(comparison, output_dir=output, decision_dir=decision, audit_dir=audit)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    print(run_example(parser.parse_args().output))
