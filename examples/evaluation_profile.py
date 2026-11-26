"""Compute a saved likelihood scan with a coefficient fixed at each grid point."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ml_platform_symbolic import create_study, evaluate_equations, export_outputs, fit_hypotheses
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.equation_evaluation.api import load_study
from ml_platform_symbolic.question_results import conditional_request


def profile_figure(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    seed = np.random.default_rng(16)
    p = np.linspace(.2, 2., 45)
    sigma = .12
    frame = pd.DataFrame({"sample_id": [f"row{i:02d}" for i in range(len(p))],
                          "P": p, "R": 1.2*p + .4 + sigma*seed.standard_normal(len(p))})
    frame.to_csv(root / "observations.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"]*31 + ["selection"]*7 + ["final"]*7).to_csv(
        root / "split.csv", index=False)
    parameters = {name: {"value": value, "trainable": True, "unit": "1", "bounds": [-10, 10]}
                  for name, value in (("a", 1.), ("b", 0.))}
    study = create_study({"problem": {"data": {"local_path": str(root / "observations.csv"),
                            "feature_columns": ["P"], "target_column": "R", "units": {"P": "1", "R": "1"},
                            "domain": {"P": [0., 3.]}}, "split": {"file": str(root / "split.csv")},
                            "search": {"engines": []}, "requirements": {"max_nodes": 20}},
                          "sources": [{"manual": {"id": "linear_response", "expression": "a*P+b", "parameters": parameters}}],
                          "data_kind": "Constructed Gaussian observations with declared standard deviation",
                          "final_history": "known_exposed"}, run_dir=root / "study")
    fit = fit_hypotheses(study, run_dir=root / "fit", ids=["linear_response@manual"])
    context, _, _, _ = load_study(study)
    artifact, = read_json(fit / "fits.json")["artifacts"]
    fitted = create_study({"prepared_run": context["prepared"]["run"], "sources": [{"derived": artifact}]},
                          run_dir=root / "fitted")
    _, records, _, _ = load_study(fitted)
    fitted_id, = [record["id"] for record in records]
    request = {"kind": "interval", "method": "profile", "ids": [fitted_id],
               "quantities": {"slope": {"unit": "1", "label": "Slope a", "definition": {"expression": "a"}}},
               "questions": {"slope95": {**conditional_request("slope", confidence_level=.95,
                   observation_model={"family": "iid_gaussian_known_sigma", "sigma": sigma, "unit": "1"},
                   scope={"extent": "local_numerical"}), "range": [.85, 1.55], "step": .025}}}
    evaluation = evaluate_equations(fitted, request, run_dir=root / "profile")
    return export_outputs(evaluation, output_dir=root / "output") / "report.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    print(profile_figure(parser.parse_args().run_dir))
