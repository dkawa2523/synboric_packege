"""Official installed Julia/CICO acceptance for quantity scope; no search or Final audit."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import sys
from copy import deepcopy
from pathlib import Path

import ml_platform_symbolic
import numpy as np
import pandas as pd
from ml_platform_symbolic import (
    choose_hypothesis,
    compare_equations,
    create_study,
    evaluate_equations,
    export_outputs,
    finalize_hypothesis,
)
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result
from ml_platform_symbolic.expressions import evaluate
from ml_platform_symbolic.question_results import QUESTION_SCHEMA_VERSION, answer_evidence, conditional_request
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]


def source_hash(path):
    return hashlib.sha256(
        b"".join(p.read_bytes() for p in sorted(path.rglob("*.py")))
    ).hexdigest()


def identities(project):
    checkout = ROOT / "pkgs/symbolic/src/ml_platform_symbolic"
    installed = Path(ml_platform_symbolic.__file__).parent
    canonical = ROOT / "containers/julia/equation-evidence"
    assert sys.flags.isolated and not os.environ.get("PYTHONPATH"), "Use the isolated native test child"
    assert str(installed).startswith("/opt/equation-symbolic/src/"), installed
    assert source_hash(installed) == source_hash(checkout), (
        "Rebuild the standard image after source freeze"
    )
    worker = "equation_evaluation/backends/likelihood_worker.jl"
    assert digest(installed / worker) == digest(checkout / worker), "Installed Julia worker differs from checkout"
    for name in ("Project.toml", "Manifest.toml"):
        assert digest(project / name) == digest(canonical / name), name
    return {
        "source_sha256": source_hash(checkout),
        "container_image_id": os.environ.get("SYMBOLIC_CONTAINER_IMAGE_ID"),
        "installed_package": str(installed),
        "isolated_interpreter": bool(sys.flags.isolated),
        "child_worker_pythonpath": os.environ.get("PYTHONPATH"),
        "normal_installed_source_matches_checkout": source_hash(installed)
        == source_hash(checkout),
        "worker_sha256": digest(installed / worker),
        "harness_sha256": digest(Path(__file__)),
        "project_sha256": digest(project / "Project.toml"),
        "manifest_sha256": digest(project / "Manifest.toml"),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "sympy", "astropy")
        },
    }


def prepare_case(directory, name):
    directory.mkdir(parents=True)
    n_train, sigma = 12, 0.1
    extent = "local_numerical" if name in {
        "sin-local", "coefficient-curve", "coefficient-zero", "coefficient-bound-local"
    } else "full_parameter_domain"
    if name.startswith("sin"):
        x = np.ones(18)
        y = np.zeros_like(x)
        expression = "sin(a*x)"
        parameters = {
            "a": {"value": 0.0, "unit": "1", "trainable": True, "bounds": [-10.0, 10.0]}
        }
        quantity, unit, scan, width = "a", "1", [-0.3, 0.3], 0.2
        radius = float(np.arcsin(np.sqrt(chi2.ppf(0.95, 1) * sigma * sigma / n_train)))
        oracle = {
            "local_endpoints": [-radius, radius],
            "other_equal_nll_parameters": [-3 * np.pi, 3 * np.pi],
        }
    elif name.startswith("coefficient-"):
        x = np.linspace(0.5, 2.0, 18)
        bounded = name.startswith("coefficient-bound-")
        center, sigma = (0.8, 0.5) if bounded else (1.0, 0.1)
        bounds = [-1.0, 1.0] if bounded else [None, None] if name == "coefficient-zero" else [-3.0, 3.0]
        y = center * x
        expression = "a*x"
        parameters = {"a": {"value": 0.0 if name == "coefficient-zero" else center,
                            "unit": "1", "trainable": True, "bounds": bounds}}
        quantity, unit, scan, width = "a", "1", [-2.0, 2.0] if bounded else [0.5, 1.5], 1.0
        variance = float(sigma*sigma / np.sum(x[:n_train]**2))
        radius = float(np.sqrt(chi2.ppf(0.95, 1)*variance))
        oracle = {"quantity_endpoints": [center-radius, min(1.0, center+radius) if bounded else center+radius],
                  "center": center, "variance": variance, "design": x[:n_train, None].tolist(),
                  "parameter_names": ["a"], "bounds": bounds, "design_rank": 1}
    else:
        x = (
            np.linspace(0.1, 2.0, 18)
            if name == "curved-basis"
            else np.linspace(-1.5, 1.5, 18)
        )
        design = (
            np.column_stack([x * x, np.exp(-x)])
            if name == "curved-basis"
            else np.column_stack([x, np.ones_like(x)])
        )
        y = design @ np.array([1.2, 0.7])
        expression = (
            "alias*x**2+b*exp(-x)+fixed"
            if name == "curved-basis"
            else "alias*x+b+fixed"
        )
        parameters = {
            "a": {
                "value": 0.8,
                "unit": "m",
                "trainable": True,
                "bounds": [-10.0, 10.0],
            },
            "b": {
                "value": 0.4,
                "unit": "m",
                "trainable": True,
                "bounds": [-10.0, 10.0],
            },
            "alias": {
                "value": 0.8,
                "unit": "m",
                "trainable": False,
                "tied_to": "a",
                "bounds": [-10.0, 10.0],
            },
            "fixed": {
                "value": 0.0,
                "unit": "m",
                "trainable": False,
                "bounds": [0.0, 0.0],
            },
        }
        quantity, unit, scan, width = "a+b", "m", [-4.0, 4.0], 2.0
        gram = design[:n_train].T @ design[:n_train]
        variance = float(sigma * sigma * np.ones(2) @ np.linalg.solve(gram, np.ones(2)))
        radius = float(np.sqrt(chi2.ppf(0.95, 2) * variance))
        oracle = {
            "parameters": {"a": 1.2, "b": 0.7},
            "quantity_endpoints": [1.9 - radius, 1.9 + radius],
            "variance": variance,
            "design_rank": 2,
            "design": design[:n_train].tolist(),
        }
    frame = pd.DataFrame(
        {"sample_id": [f"{name}-{i}" for i in range(len(x))], "x": x, "y": y}
    )
    frame.to_csv(directory / "table.csv", index=False)
    frame[["sample_id"]].assign(
        partition=["train"] * n_train + ["selection"] * 4 + ["final"] * 2
    ).to_csv(directory / "split.csv", index=False)
    problem = {
        "data": {
            "local_path": str(directory / "table.csv"),
            "feature_columns": ["x"],
            "target_column": "y",
            "units": {"x": "1", "y": unit},
        },
        "split": {"file": str(directory / "split.csv")},
        "search": {
            "engines": ["mean"],
        },
        "requirements": {"require_units": True, "max_nodes": 50,
                         "allowed_operators": ["add", "mul", "pow_int", "sin", "exp", "neg"]},
    }
    request = conditional_request(
        "q",
        confidence_level=0.95,
        observation_model={
            "family": "iid_gaussian_known_sigma",
            "sigma": sigma,
            "unit": unit,
        },
        scope={"extent": extent},
    )
    plan = {
        "problem": problem,
        "purpose": "parameter_interpretation",
        "coefficient_inference": {"basis": "prespecified", "reason": "The reference formula and quantity were fixed in the synthetic design."},
        "parameter_target": "conditional_model",
        "quantity_tolerances": {
            "q_interval": {"unit": unit, "max_width": width,
                "quantity": {"unit": unit, "definition": {"expression": quantity}}, "request": request}
        },
        "sources": [
            {"manual": {"id": name, "expression": expression, "parameters": parameters}}
        ],
    }
    study = create_study(plan, run_dir=directory / "study")
    # Definition/unit/scope come from the frozen qid request. No duplicate definition.
    options = {
        "maxiters": 500,
        "max_wall_seconds": 900,
        "questions": [{"id": "q_interval", "range": scan, "scan_tolerance": 1e-8}],
    }
    if name in {"coefficient-curve", "coefficient-bound-full"}:
        options["questions"][0]["step"] = 0.1
        if name == "coefficient-bound-full":
            options["questions"][0]["range"] = [-1.0, 1.0]
    evaluation = {"kind": "interval", "method": "profile",
        "quantities": {"q": {"unit": unit, "definition": {"expression": quantity}}},
        "questions": {"q_interval": {**request, **{key: value for key, value in options["questions"][0].items() if key != "id"}}},
        **{key: value for key, value in options.items() if key != "questions"}}
    return {
        "name": name,
        "study": str(study),
        "candidate_id": name + "@manual",
        "extent": extent,
        "n_train": n_train,
        "sigma": sigma,
        "request": evaluation,
        "oracle": oracle,
    }


def choose(study, analysis, directory, candidate):
    comparison = compare_equations(
        study, run_dir=directory / "comparison", evaluations=[analysis]
    )
    choice = choose_hypothesis(
        comparison,
        run_dir=directory / "choice",
        candidate_id=candidate,
        reason="Predeclared quantity, observation model and interval extent; no Final audit",
    )
    return choice, read_json(choice / "decision.json")


def verify_native_states(case, native, job):
    def nll(theta):
        values = dict(zip(job["free_names"], theta, strict=True))
        if case["name"].startswith("sin"):
            return case["n_train"] * np.sin(values["a"]) ** 2 / (2 * case["sigma"] ** 2)
        expected = np.asarray(case["oracle"]["design"]) @ np.array(
            [values[name] for name in case["oracle"].get("parameter_names", ["a", "b"])]
        )
        observed = np.asarray(job["y"])
        return float(np.sum((expected - observed) ** 2) / (2 * case["sigma"] ** 2))

    baseline = nll(native["optimum"])
    samples, maximum = 0, 0.0
    for curve in [*native.get("profiles", []), *native.get("quantities", [])]:
        for part in (
            curve,
            curve.get("endpoint_refinement", {}),
            curve.get("affine_interval", {}),
        ):
            for loss, theta in zip(
                part.get("objective", []), part.get("parameters", []), strict=True
            ):
                if loss is None or theta is None or any(v is None for v in theta):
                    continue
                error = abs((loss - native["objective_min"]) - (nll(theta) - baseline))
                assert error < 1e-5, (case["name"], error)
                maximum = max(maximum, error)
                samples += 1
    return {"samples": samples, "maximum_independent_delta_nll_error": maximum}


def run_case(case):
    study = Path(case["study"])
    directory = study.parent
    context, records, _, arrays = load_study(study)
    original = {
        name: digest(study / name)
        for name in (
            "study.json",
            "resolved.json",
            "evidence.zip",
        )
    }
    analysis = evaluate_equations(
        study,
        case["request"],
        run_dir=directory / "analysis",
    )
    result = read_evaluation_result(analysis)
    assert result["outcome"] == "ok", result
    (item,) = result["results"]
    native = item["native"]
    assert native["version"] == "1.6.1" and native["julia"] == "1.11.7"
    assert item["question_schema_version"] == QUESTION_SCHEMA_VERSION
    assert item["inference_validation"]["status"] == "verified"
    raw_path = analysis / "native_0.json"
    raw_hash = digest(raw_path)
    raw = read_json(raw_path)
    assert all("affine_interval" not in p for p in raw.get("quantities", []))
    job = read_json(analysis / "job_0.json")
    assert job["compiled_constraints"] is None and job["target_support"] is None
    np.testing.assert_array_equal(job["X"], arrays["train_X"])
    np.testing.assert_array_equal(job["y"], arrays["train_y"])
    state_checks = verify_native_states(case, native, job)
    (question,) = item["questions"]
    assert question["request"]["scope"]["extent"] == case["extent"]
    nonlinear = case["name"].startswith("sin-")
    if nonlinear:
        assert question["status"] == "undetermined" and question["endpoints"] is None
        assert question["statistical_support"]["status"] == "unavailable"
        assert question["scope"]["extent"] == "local_numerical"
        np.testing.assert_allclose(
            question["numerical_endpoints"],
            case["oracle"]["local_endpoints"],
            atol=3e-5,
        )
    else:
        assert question["status"] == "established", question
        assert question["scope"]["extent"] == "full_parameter_domain"
        assert question["numerical_scope"]["extent"] == "local_numerical"
        assert question["statistical_support"]["degrees_of_freedom"] == case["oracle"]["design_rank"]
        np.testing.assert_allclose(question["endpoints"], case["oracle"]["quantity_endpoints"], atol=3e-5, rtol=0)
        proof = (native["profiles"] + native["quantities"])[0]["affine_interval"]
        assert all(p["gap_upper_bound"] <= 1e-6 for p in proof["certificates"].values())
        if case["name"] == "coefficient-bound-local":
            assert question["endpoint_kinds"]["right"] == "parameter_bound"
    choice, decision = choose(study, analysis, directory, case["candidate_id"])
    expected_decision = "defer" if nonlinear else "adopt"
    assert decision["status"] == expected_decision, decision
    fit_path = analysis / item["fit_artifact"]
    fit = read_json(fit_path)
    replay = create_study(
        {
            "prepared_run": context["prepared"]["run"],
            "sources": [{"derived": str(fit_path)}],
        },
        run_dir=directory / "reloaded-fit",
    )
    _, restored, _, saved = load_study(replay)
    assert restored[0]["equation"] == fit["equation"]
    for partition in ("train", "selection"):
        expected = evaluate(
            fit["equation"], arrays[partition + "_X"], context["variables"]
        )
        assert saved["c0_" + partition + "_prediction"].tobytes() == expected.tobytes()
    if expected_decision == "adopt":
        delivered = finalize_hypothesis(
            study, choice, run_dir=directory / "coefficient-result"
        )
        assert delivered.extra["final_accessed"] is False
        payload = read_json(delivered.artifacts["coefficient_result"])
        assert payload["quantities"] == decision["quantity_evidence"]
    for name, spec in records[0]["equation"]["parameters"].items():
        if spec.get("tied_to"):
            assert (
                fit["equation"]["parameters"][name]["value"]
                == fit["equation"]["parameters"][spec["tied_to"]]["value"]
            )
        elif not spec["trainable"]:
            assert fit["equation"]["parameters"][name] == spec
    assert digest(raw_path) == raw_hash
    assert all(digest(study / name) == sha for name, sha in original.items())
    return {
        "name": case["name"],
        "analysis": str(analysis),
        "native_version": native["version"],
        "question": question,
        "decision": expected_decision,
        "native_raw_sha256": raw_hash,
        "native_raw_unchanged": True,
        "fit_save_reload_prediction_bytes_equal": True,
        "source_arrays_unchanged": True,
        "final_accessed": False,
        "independent_checks": state_checks,
    }


def negatives(linear, local):
    study = Path(local["study"])
    request = deepcopy(local["request"])
    request["questions"]["q_interval"]["range"] = [-0.01, 0.01]
    analysis = evaluate_equations(
        study,
        request,
        run_dir=study.parent / "scan-limit",
    )
    (item,) = read_json(analysis / "result.json")["results"]
    assert item["native"]["version"] == "1.6.1"
    assert not any(q["status"] == "established" for q in item["questions"])
    assert not (item["native"]["profiles"] + item["native"]["quantities"])[0]["endpoint_validation"]["all_verified"]
    _, decision = choose(
        study, analysis, study.parent / "scan-decision", local["candidate_id"]
    )
    assert decision["status"] == "defer"
    request = deepcopy(linear["request"])
    request["maxiters"] = 1
    directory = Path(linear["study"]).parent / "budget-failure"
    exhausted = evaluate_equations(
        linear["study"], request, run_dir=directory
    )
    result = read_json(exhausted / "result.json")
    assert read_json(exhausted / "job_0.json")["maxiters"] == 1
    assert (
        result["outcome"] == "failed" and result["results"][0]["outcome"] == "failed"
    ), result
    assert not result["results"][0].get("questions")

    request = deepcopy(linear["request"])
    request["quantities"]["outside"] = {"unit": "m", "definition": {"expression": "a"}}
    request["questions"]["outside_scan"] = {**request["questions"]["q_interval"], "quantity": "outside",
                                             "range": [-20.0, 20.0], "step": 0.5}
    mixed = evaluate_equations(linear["study"], request, run_dir=directory.with_name("mixed-questions"))
    result = read_evaluation_result(mixed)
    valid, = [item for item in result["results"] if item["outcome"] == "ok"]
    refused, = [item for item in result["results"] if item["outcome"] == "unavailable"]
    question, = valid["questions"]
    assert question["question_id"] == "q_interval" and question["status"] == "established"
    assert refused["question_ids"] == ["outside_scan"] and "physical parameter bounds" in refused["reason"]
    np.testing.assert_allclose(question["endpoints"], linear["oracle"]["quantity_endpoints"], rtol=0, atol=3e-5)
    for answer in result["answers"]:
        if answer["request_item"] == "questions/q_interval":
            assert answer["status"] == "established" and answer_evidence(result, answer) == question
        else:
            assert answer["request_item"] == "questions/outside_scan"
            assert answer["status"] == "unavailable" and answer["reason"] == refused["reason"]
    assert len(result["answers"]) == 2
    choice, decision = choose(linear["study"], mixed, mixed.with_name("mixed-questions-use"), linear["candidate_id"])
    assert decision["status"] == "adopt"
    output = export_outputs(choice.parent / "comparison", decision_dir=choice,
                            output_dir=mixed.with_name("mixed-questions-output"), figures=False)
    intervals, = (output / "tables").glob("*_intervals.csv")
    with intervals.open(encoding="utf-8", newline="") as stream:
        rows = {row["question_id"]: row for row in csv.DictReader(stream)}
    assert rows["q_interval"]["answer_status"] == "established"
    assert rows["outside_scan"]["answer_reason"] == refused["reason"]
    return {
        "scan_analysis": str(analysis),
        "scan_limit_not_accepted": True,
        "budget_analysis": str(exhausted),
        "budget_failure_preserved": True,
        "mixed_questions_analysis": str(mixed),
        "valid_question_preserved": True,
        "scan_case_reason": "Non-affine local case isolates native scan semantics from the independent affine projection capability",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--project", type=Path, default=Path(os.environ["SYMBOLIC_LIKELIHOOD_PROJECT"])
    )
    args = parser.parse_args()
    before = identities(args.project.resolve())
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(
            "Use a new empty acceptance output; prior evidence is preserved"
        )
    output.mkdir(parents=True, exist_ok=True)
    cases = [
        prepare_case(output / name, name)
        for name in ("linear-basis", "curved-basis", "sin-full", "sin-local",
                     "coefficient-curve", "coefficient-zero", "coefficient-bound-local", "coefficient-bound-full")
    ]
    write_json(
        output / "plan.json",
        {"status": "prepared", "identities": before, "cases": cases},
    )
    results = []
    for case in cases:
        print("Starting official CICO case: " + case["name"], flush=True)
        results.append(run_case(case))
        write_json(output / "completed-cases.json", results)
    negative = negatives(cases[0], cases[3])
    write_json(output / "negative-controls.json", negative)
    assert before == identities(args.project.resolve())
    write_json(
        output / "verification.json",
        {
            "status": "completed",
            "identities": before,
            "native_executed": True,
            "cases": results,
            "negative_controls": negative,
            "scope": "Fixed-design known-variance joint Gaussian support for certified affine cases; nonlinear profile crossings remain numerical",
        },
    )
    print(
        json.dumps(
            {
                "status": "completed",
                "cases": len(results),
                "negative_controls": negative,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
