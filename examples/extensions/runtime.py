"""Installed-package extension check, not a blind-discovery scientific benchmark."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ml_platform_symbolic import (
    choose_hypothesis,
    compare_equations,
    create_study,
    evaluate_equations,
    export_result,
    finalize_hypothesis,
    load_prediction,
    prepare_problem,
)
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.domains import register_runtime_extension
from ml_platform_symbolic.engines.runner import run_discovery


def receive(receiver, runtime):
    """Run public prediction commands from a receiving directory with the package and new inputs."""
    write_json(receiver / "extensions.json", [{"module": runtime["module"], "version": runtime["version"]}])
    write_json(receiver / "units.json", {"x": "1"})
    write_json(receiver / "pairs.json", [["left", "right"]])
    pd.DataFrame({"sample_id": ["left", "gap", "right"], "x": [0.5, 1.1, 1.5]}).to_csv(
        receiver / "new-input.csv", index=False,
    )
    differences = {}
    for subject in ("f", "g"):
        predict = [sys.executable, "-m", "ml_platform_symbolic", "predict", "result", "--subject", subject,
                   "--runtime-extensions", "extensions.json", "--data", "new-input.csv", "--units", "units.json"]
        subprocess.run([*predict, "--run-dir", f"{subject}-points"], cwd=receiver, check=True)
        subprocess.run([*predict, "--pairs", "pairs.json", "--run-dir", f"{subject}-difference"], cwd=receiver, check=True)
        pair = pd.read_csv(receiver / f"{subject}-difference/predictions.csv").iloc[0]
        assert pair.valid and pair.left_sample_id == "left" and pair.right_sample_id == "right"
        differences[subject] = float(pair.difference)
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    runtime = register_runtime_extension("workbench_demo_extension", "1.0.0")
    x = np.concatenate([np.linspace(0.2, 0.9, 40), np.linspace(1.3, 2.7, 40)])
    rng = np.random.default_rng(541901)
    rng.shuffle(x)
    frame = pd.DataFrame(dict(sample_id=[f"e{i}" for i in range(len(x))], x=x, y=1 + 2 * x + 0.4 * x * x))
    frame.to_csv(root / "data.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"] * 48 + ["selection"] * 16 + ["final"] * 16).to_csv(
        root / "split.csv", index=False
    )
    config = dict(
        data=dict(
            local_path=str(root / "data.csv"), feature_columns=["x"], target_column="y", units={"x": "1", "y": "1"}
        ),
        split=dict(file=str(root / "split.csv")),
        search=dict(
            engines=["numpy_polynomial_demo"],
            seeds=[0],
            max_wall_seconds=30,
            engine_options={"numpy_polynomial_demo": {"degree": 2}},
        ),
        requirements=dict(allowed_operators=["add", "mul", "pow_int"], max_nodes=40, require_units=True),
        domain=dict(
            kind="extension",
            name="demo_disconnected",
            version="1.0.0",
            space_id="disconnected_input",
            columns=["x"],
            settings={"intervals": [[0.2, 0.9], [1.3, 2.7]]},
        ),
    )
    refs = prepare_problem(config, run_dir=root / "prepared")
    job = run_discovery(refs, "numpy_polynomial_demo", 0, root / "discovery")
    summary = read_json(job["summary"])
    assert summary["status"] == "ok", summary
    study = create_study(
        dict(
            prepared_run=refs["run"],
            sources=[{"discovery": job["summary"]}, {"manual": {"id": "line", "expression": "1+2*x"}}],
            engineering_tolerance={"metric": "rmse", "value": 1e-6, "unit": "1"},
            final_history="known_exposed",
        ),
        run_dir=root / "study",
    )
    evaluation = evaluate_equations(
        study, {"kind": "region_membership_demo", "points": [0.5, 1.1, 1.5]}, run_dir=root / "analysis",
    )
    result = read_json(evaluation / "result.json")
    assert result["outcome"] == "ok" and all(r["all_feasible"] for r in result["results"]), result
    quantities = {
        name: {"unit": "1", "definitions": {
            record["id"]: {"prediction_at": {"x": x}, "input_units": {"x": "1"}} for record in result["results"]
        }}
        for name, x in (("left_response", 0.5), ("right_response", 1.5))
    }
    endpoints = evaluate_equations(study, {"kind": "quantity", "quantities": quantities}, run_dir=root / "endpoints")
    comparison = compare_equations(study, run_dir=root / "comparison", evaluations=[evaluation, endpoints], by_method=True)
    compared = read_json(comparison / "comparison.json")
    polynomial, = [row["representative_id"] for row in compared["method_summaries"] if row["engine"] == "numpy_polynomial_demo"]
    subjects = {"f": polynomial, "g": "line@manual"}
    assert set(subjects.values()) == set(compared["display_ids"])
    choice = choose_hypothesis(
        comparison,
        run_dir=root / "choice",
        candidate_id=polynomial,
        reason="Technical polynomial/extension acceptance; not an unknown-family claim",
    )
    final = finalize_hypothesis(study, choice, run_dir=root / "final")
    prediction = load_prediction(final.artifacts["model_bundle"]).predict(frame)
    np.testing.assert_allclose(prediction, frame.y, rtol=2e-14, atol=0)
    receiver = root / "receiver"
    output = export_result(comparison, subjects=subjects, decision_dir=choice, run_dir=receiver / "result", figures=False)
    differences = receive(receiver, runtime)
    np.testing.assert_allclose([differences["f"], differences["g"]], [2.8, 2.0], atol=1e-13, rtol=0)
    write_json(
        root / "verification.json",
        dict(
            outcome="ok",
            runtime=runtime,
            native_status=summary["native_execution_status"],
            native_check="See candidate archive",
            evaluation=result,
            output=str(output),
            subjects=subjects,
            endpoint_differences=differences,
            difference_between_responses=differences["f"] - differences["g"],
            model=str(final.artifacts["model_bundle"]),
            model_sha256=digest(final.artifacts["model_bundle"]),
            max_absolute_error=float(max(abs(prediction - frame.y))),
            scope="Installed third-party polynomial adapter and explicit region initialized in separate native and evaluator workers. Declared degree family; no general SR or optimizer uncertainty claim. Synthetic known-exposed Final is a technical replay check, not unseen validation.",
        ),
    )
    print(final.artifacts["model_bundle"])


if __name__ == "__main__":
    main()
