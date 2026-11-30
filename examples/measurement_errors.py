"""Fit a nonlinear relation with declared measurement errors; evaluate measurements.

Use --estimate-errors for within-site covariance estimation. Bootstrap only runs
when --bootstrap-draws is explicitly supplied. Synthetic observations are an
illustration, not an independent claim of physical mechanism.

The nonlinear known-error profile exposes local likelihood differences. The
requested confidence level does not give those crossings statistical coverage.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ml_platform_symbolic import (
    compare_equations,
    create_study,
    evaluate_equations,
    export_outputs,
    export_result,
    fit_hypotheses,
)
from ml_platform_symbolic.data import read_json, write_json
from ml_platform_symbolic.equation_evaluation.api import load_study, read_evaluation_result
from ml_platform_symbolic.measurement_design import save_measurement_plan
from ml_platform_symbolic.question_results import conditional_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--estimate-errors", action="store_true")
    parser.add_argument("--bootstrap-draws", type=int)
    args = parser.parse_args()
    if args.bootstrap_draws is not None and not args.estimate_errors:
        parser.error("--bootstrap-draws requires --estimate-errors")
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    random = np.random.default_rng(71)
    sites = np.repeat(np.arange(6), 4)
    x = np.repeat([.4, .9, 1.4, 1.9, 2.4, 2.9], 4)
    covariance = np.array([[.03**2, .0003], [.0003, .05**2]])
    measured = np.column_stack([x, 2*x*x+1]) + random.multivariate_normal([0, 0], covariance, len(x))
    frame = pd.DataFrame({"sample_id": [f"r{i}" for i in range(len(x))], "site": sites.astype(str),
                          "instrument": "one", "x": measured[:, 0], "y": measured[:, 1]})
    frame.to_csv(root / "measurements.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"]*16+["selection"]*4+["final"]*4).to_csv(root / "split.csv", index=False)
    cov = ({"kind": "replicates", "structure": "full", "replicate_site_column": "site", "error_group_column": "instrument"}
           if args.estimate_errors else {"kind": "known", "values": covariance.tolist(), "replicate_site_column": "site"})
    errors = {"kind": "gaussian_eiv", "columns": ["x", "y"], "units": {"x": "1", "y": "1"}, "covariance": cov}
    config = {"data": {"local_path": str(root / "measurements.csv"), "feature_columns": ["x"], "target_column": "y",
                        "id_columns": ["instrument"], "units": {"x": "1", "y": "1"}, "domain": {"x": [0, 5]}},
              "split": {"file": str(root / "split.csv"), "group_column": "site"},
              "search": {"engines": []}, "requirements": {"max_nodes": 30},
              "observation_model": {"target_meaning": "latent_relation_response", "errors": errors,
                  "assumptions": "Independent Gaussian measurement rows; site replicates share one latent condition"}}
    parameters = {"a": {"value": 1.5, "trainable": True, "unit": "1", "bounds": [0, 5]},
                  "b": {"value": .5, "trainable": True, "unit": "1", "bounds": [-2, 5]}}
    study = create_study({"problem": config, "parameter_target": "latent_relation", "sources": [
        {"manual": {"id": "quadratic", "expression": "a*x*x+b", "parameters": parameters}},
        {"manual": {"id": "linear", "expression": "a*x+b", "parameters": parameters}}]}, run_dir=root / "study")
    fits = fit_hypotheses(study, run_dir=root / "fits", ids=["quadratic@manual", "linear@manual"],
                         estimator="eiv", options={"max_wall_seconds": 300, "max_evaluations": 100000, "tolerance": 1e-6})
    artifacts = read_json(fits / "fits.json")["artifacts"]
    context, _, _, _ = load_study(study)
    fitted = create_study({"prepared_run": context["prepared"]["run"], "parameter_target": "latent_relation",
                          "sources": [{"derived": p} for p in artifacts]}, run_dir=root / "fitted")
    _, records, _, _ = load_study(fitted)
    ids = [r["id"] for r in records]
    comparison = compare_equations(fitted, run_dir=root / "comparison", pair_ids=ids)
    export_outputs(comparison, output_dir=root / "comparison-output")
    export_outputs(artifacts[0], output_dir=root / "fit-output")
    requests = {"separate_models": {"kind": "rival_refit", "ids": ids,
        "points": [{"id": "lower", "at": {"x": .7}, "cost": {"value": 1, "unit": "1"}},
                   {"id": "upper", "at": {"x": 3.2}, "cost": {"value": 2, "unit": "1"}}],
        "input_units": {"x": "1"}, "protocol": {"columns": ["x", "y"], "units": {"x": "1", "y": "1"},
            "covariance": {"kind": "known", "values": covariance.tolist()}}}}
    requests["coefficient_information"] = {
        "kind": "parameter_information", "ids": [ids[0]], "quantity_ids": ["quadratic_coefficient"],
        "points": requests["separate_models"]["points"], "input_units": {"x": "1"},
        "protocol": {"columns": ["y"], "units": {"y": "1"},
                     "covariance": {"kind": "known", "values": [[.05**2]]}}}
    quantity = {"unit": "1", "definitions": {ids[0]: {"expression": "a"}}}
    response = {"unit": "1", "label": "Latent response at x=1", "definitions": {
        identifier: {"expression": "a+b"} for identifier in ids}}
    # Additional quantities and inference requests keep the same frozen fitted Study.
    values = evaluate_equations(fitted, {"kind": "quantity", "ids": [ids[0]],
        "quantities": {"quadratic_coefficient": quantity}}, run_dir=root / "quantity-values")
    responses = evaluate_equations(fitted, {"kind": "quantity", "quantities": {"response_at_one": response}},
                                  run_dir=root / "response-values")
    response_comparison = compare_equations(fitted, run_dir=root / "response-comparison",
                                           pair_ids=ids, evaluations=[responses])
    export_outputs(response_comparison, output_dir=root / "response-output")
    export_outputs(values, output_dir=root / "quantity-output")
    interval = {"kind": "interval", "method": "profile", "ids": [ids[0]],
        "quantities": {"quadratic_coefficient": quantity},
        "questions": {"coefficient80": {**conditional_request("quadratic_coefficient", confidence_level=.8,
            observation_model={"family": "gaussian_eiv", "errors": errors}, scope={"extent": "local_numerical"}),
            "range": [0, 5]}}, "max_wall_seconds": 600, "max_evaluations": 100000, "tolerance": 1e-5}
    profile_report = None
    profile_fit_included = None
    profile_answers = None
    if not args.estimate_errors:
        profile_request = {**interval, "quantities": {**interval["quantities"], "response_at_one": response},
            "questions": {**interval["questions"], "response80": {
                **conditional_request("response_at_one", confidence_level=.8,
                    observation_model={"family": "gaussian_eiv", "errors": errors}, scope={"extent": "local_numerical"}),
                "range": [2.7, 3.3], "step": .05}}}
        profile = evaluate_equations(fitted, profile_request, run_dir=root / "profile")
        profiled = compare_equations(fitted, run_dir=root / "profile-comparison", pair_ids=ids, evaluations=[profile])
        export_outputs(profile, output_dir=root / "profile-output")
        export_outputs(profiled, output_dir=root / "profile-comparison-output")
        answer = next(item for item in read_evaluation_result(profile)["results"] if item["id"] == ids[0])
        profile_answers = [{key: question.get(key) for key in (
            "question_id", "status", "reason", "endpoints", "numerical_endpoints", "statistical_support",
        )} for question in answer["questions"]]
        subjects = {"requested_equation": ids[0]}
        profile_fit_included = "prediction_record" in answer
        if profile_fit_included:
            subjects["profile_fit"] = answer["prediction_record"]["id"]
        # Explicitly carry the state used for Q; this does not adopt it or rerun inference.
        export_result(profile, subjects=subjects, run_dir=root / "profile-result")
        profile_report = "profile-output/report.html"
    design = evaluate_equations(fitted, {"kind": "measurement", "requests": requests,
        "quantities": {"quadratic_coefficient": quantity}, "max_wall_seconds": 600,
        "max_evaluations": 200000, "tolerance": 1e-5}, run_dir=root / "design")
    export_outputs(design, output_dir=root / "design-output")
    measurement_plan = save_measurement_plan(design, ["separate_models:upper"],
        reason="Illustrative feasible higher-input condition", run_dir=root / "measurement-plan")
    export_outputs(measurement_plan, output_dir=root / "plan-output")
    reports = ["quantity-output/report.html", "response-output/report.html", "comparison-output/report.html", "fit-output/report.html", "design-output/report.html", "plan-output/report.html"]
    if profile_report:
        reports.extend([profile_report, "profile-comparison-output/report.html", "profile-result/report.html"])
    if args.bootstrap_draws is not None:
        uncertainty = evaluate_equations(fitted, {**interval, "method": "bootstrap", "draws": args.bootstrap_draws,
            "seed": 23, "max_wall_seconds": 1800}, run_dir=root / "uncertainty")
        export_outputs(uncertainty, output_dir=root / "uncertainty-output")
        reports.append("uncertainty-output/report.html")
    write_json(root / "example.json", {"observations": "synthetic Gaussian repeated measurements", "final_accessed": False,
               "errors": errors, "reports": reports, "profile_fit_included": profile_fit_included, "profile_answers": profile_answers})
    print(root / "example.json")


if __name__ == "__main__":
    main()
