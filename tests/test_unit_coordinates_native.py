"""Real optional-library coordinate checks; retained with --basetemp in the task output."""
import importlib.util
import json
import os
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from current_flow import explicit_choice, study_flow
from ml_platform_symbolic import choose_hypothesis, compare_equations, finalize_hypothesis, render_report
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.engines.runner import run_discovery
from ml_platform_symbolic.equation_evaluation import create_study, evaluate_equations, load_study
from ml_platform_symbolic.hypotheses import load_prediction
from ml_platform_symbolic.question_results import conditional_request
from ml_platform_symbolic.units import canonical_unit
from problem_fixtures import gaussian_quantity, gaussian_question, interval_request

pytestmark = pytest.mark.native


@pytest.mark.skipif(not os.getenv("SYMBOLIC_LIKELIHOOD_PROJECT"), reason="equation-evidence image only")
def test_real_pressure_interval_conversion_and_precision_choice(tmp_path):
    x = np.linspace(-1, 1, 40)
    rng = np.random.default_rng(321)
    acquisitions = {}
    for acquisition in ("narrow", "wide"):
        y = 1 + 0.2 * x + rng.normal(0, 0.01, len(x))
        acquisitions[acquisition] = y
        frame = pd.DataFrame({"sample_id": [f"{acquisition}-{i}" for i in range(len(x))], "x": x, "pressure": y})
        frame.to_csv(tmp_path / f"{acquisition}-MPa.csv", index=False)
        frame.assign(pressure=y * 1e6).to_csv(tmp_path / f"{acquisition}-Pa.csv", index=False)
        frame[["sample_id"]].assign(partition=["train"] * 30 + ["selection"] * 10).to_csv(
            tmp_path / f"{acquisition}-split.csv", index=False)
    parameters = {
        k: {"value": v, "trainable": True, "bounds": bounds, "unit": "Pa", "origin": "user_declared"}
        for k, v, bounds in [("p", 1e6, [0.5e6, 1.5e6]), ("q", 0.2e6, [-1e6, 1e6])]
    }
    common = {'evaluation': {'mode': 'exploratory'}, 'search': {'engines': ['mean']},
              'requirements': {'require_units': True, 'allowed_operators': ['add', 'mul']}}
    plans = []
    cases = [("narrow", "Pa", 1), ("narrow", "MPa", 1e-6), ("wide", "MPa", .02), ("wide", "Pa", 20000)]
    for acquisition, unit, width in cases:
        problem = deepcopy(common)
        problem["split"] = {"file": str(tmp_path / f"{acquisition}-split.csv")}
        problem["data"] = {
            "local_path": str(tmp_path / f"{acquisition}-{unit}.csv"),
            "feature_columns": ["x"],
            "target_column": "pressure",
            "units": {"x": "1", "pressure": unit},
            "domain": {"x": [-1, 1]},
            "observation_identity": {"namespace": "synthetic-pressure-campaigns"},
        }
        analysis_1_quantities = {"p": gaussian_quantity({"expression": "p"}, unit="MPa"),
                               "at_zero": gaussian_quantity({"prediction_at": {"x": 0}, "input_units": {"x": "1"}}, unit=unit)}
        analysis_1_inference = {"p": gaussian_question("p", sigma=.01, noise_unit="MPa"),
                              "at_zero": conditional_request("at_zero", confidence_level=.95,
                                  observation_model={"family": "iid_gaussian_known_sigma", "sigma": .01, "unit": "MPa"})}

        plans.append(
            {"problem": problem, "purpose": "parameter_interpretation",
             "coefficient_inference": {"basis": "prespecified", "reason": "Fixed formula and tolerance for this synthetic acquisition."},
             "engineering_tolerance": {"metric": "rmse", "value": 1e5, "unit": canonical_unit(unit)}, "quantity_tolerances": {
                    "at_zero": {
                        "unit": unit,
                        "max_width": width,
                        "quantity": analysis_1_quantities["at_zero"],
                        "request": analysis_1_inference["at_zero"],
                    }
                }, "sources": [{"manual": {"id": "pressure", "expression": "p+q*x", "parameters": parameters}}]}
        )
        plans[-1] = (plans[-1], deepcopy(analysis_1_quantities), deepcopy(analysis_1_inference), acquisitions[acquisition])
    outcomes = []
    intervals = []
    for index, (plan, analysis_1_quantities, analysis_1_inference, y) in enumerate(plans):
        unit = next(iter(plan["quantity_tolerances"].values()))["unit"]
        factor = 1e6 if unit == "Pa" else 1
        study = create_study(plan, run_dir=tmp_path / f"study{index}")
        before = load_study(study)[1]
        result = evaluate_equations(study, interval_request(analysis_1_quantities, analysis_1_inference, [
                    {"id": "p", "range": [.8, 1.2], "step": .1},
                    {"id": "at_zero", "range": [0.8 * factor, 1.2 * factor]}
                ], max_wall_seconds=180, maxiters=500), run_dir=tmp_path / f"profile{index}")
        data = read_json(result / "result.json")
        assert data["outcome"] == "ok", data
        native = data["results"][0]["native"]
        design = np.column_stack([np.ones(30), x[:30]])
        least_squares = np.linalg.lstsq(design, y[:30] * 1e6, rcond=None)[0]
        np.testing.assert_allclose(native["optimum"], least_squares, rtol=1e-6, atol=0.1)
        quantity = native["quantities"][0]
        assert quantity["endpoint_validation"]["all_verified"], quantity
        interval = np.array(list(quantity["accepted_endpoints"].values()))
        intervals.append(interval / factor)
        assert 0.003 < abs(interval[1] - interval[0]) / factor < 0.02
        profile = native["profiles"][0]
        assert profile["unit"] == "MPa"
        assert max(profile["x"]) < 2
        comparison = compare_equations(study, evaluations=[result], run_dir=tmp_path / f"comparison{index}")
        decision = choose_hypothesis(
            comparison,
            run_dir=tmp_path / f"decision{index}",
            candidate_id="pressure@manual",
            reason="Predetermined conditional pressure precision, not mechanism discovery",
        )
        saved_decision = read_json(decision / "decision.json")
        outcomes.append(saved_decision["status"])
        assert saved_decision["coefficient_inference"]["status"] == ("eligible" if index % 2 == 0 else "unverified")
        report = render_report(comparison, output=tmp_path / f"report{index}.html", decision_dir=decision)
        published = json.loads(report.read_text(encoding="utf-8").split(
            '<script id="report-data" type="application/json">', 1)[1].split("</script>", 1)[0])
        assert published["unit"] == unit and published["working_unit"] == "Pa"
        coordinate = published["context"]["unit_coordinates"]["columns"]["pressure"]
        assert coordinate["source_unit"] == unit and coordinate["problem_unit"] == "Pa"
        assert load_study(study)[1] == before
    assert outcomes == ["defer", "defer", "adopt", "defer"]
    np.testing.assert_allclose(intervals[::2], intervals[1::2], atol=2e-5)


@pytest.mark.skipif(not os.getenv("SYMBOLIC_LIKELIHOOD_PROJECT"), reason="equation-evidence image only")
def test_real_absolute_temperature_functional_and_difference_sigma(tmp_path):
    x = np.linspace(-1, 1, 30)
    frame = pd.DataFrame(
        {
            "sample_id": [f"t{i}" for i in range(30)],
            "x": x,
            "temperature": 26.85 + 2 * x + np.random.default_rng(9).normal(0, 0.1, 30),
        }
    )
    frame.to_csv(tmp_path / "data.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"] * 20 + ["selection"] * 10).to_csv(
        tmp_path / "split.csv", index=False
    )
    parameters = {
        name: {
            "value": value,
            "trainable": True,
            "bounds": bounds,
            "unit": "K",
            "coordinate_role": "value" if name == "p" else "difference",
        }
        for name, value, bounds in [("p", 300, [280, 330]), ("q", 2, [-10, 10])]
    }
    analysis_2_quantities = {
                "p": gaussian_quantity({"expression": "p"}, unit="degC"),
                "q": gaussian_quantity({"expression": "q"}, unit="degC"),
                "at_zero": gaussian_quantity({"prediction_at": {"x": 0}}, unit="degC"),
                "difference": gaussian_quantity({"expression": "p-(p-q)"}, unit="degC"),
            }
    analysis_2_inference = {key: gaussian_question(key, sigma=.1, noise_unit="degC")
                          for key in ("p", "q", "at_zero", "difference")}

    study = create_study(
        {"problem": {'data': {'local_path': str(tmp_path / 'data.csv'), 'feature_columns': ['x'], 'target_column': 'temperature', 'units': {'x': '1', 'temperature': 'degC'}, 'coordinate_roles': {'temperature': 'value'}}, 'split': {'file': str(tmp_path / 'split.csv')}, 'evaluation': {'mode': 'exploratory'}, 'search': {'engines': ['mean']}, 'requirements': {'require_units': True, 'allowed_operators': ['add', 'mul']}}, "sources": [{"manual": {"id": "temperature", "expression": "p+q*x", "parameters": parameters}}]},
        run_dir=tmp_path / "study",
    )
    result = evaluate_equations(study, interval_request(analysis_2_quantities, analysis_2_inference, [
                {"id": "p", "range": [20, 35], "step": 1.}, {"id": "q", "range": [0, 5], "step": .5},
                {"id": "at_zero", "range": [20, 35]},
                {"id": "difference", "range": [0, 5]},
            ], max_wall_seconds=180), run_dir=tmp_path / "profiles")
    data = read_json(result / "result.json")
    assert data["outcome"] == "ok", data
    native = data["results"][0]["native"]
    profile, quantity = native["profiles"][0], native["quantities"][0]
    assert profile["endpoint_validation"]["all_verified"] and quantity["endpoint_validation"]["all_verified"]
    assert read_json(result / "job_0.json")["sigma"] == 0.1
    for entry in (profile, quantity):
        low, high = entry["accepted_endpoints"].values()
        assert 25 < low < high < 28
        assert high - low < 0.3
    difference = native["quantities"][1]
    assert difference["coordinate_role"] == "difference"
    assert difference["endpoint_validation"]["all_verified"]
    assert all(1 < value < 3 for value in difference["accepted_endpoints"].values())
    assert native["profiles"][1]["coordinate_role"] == "difference"
    assert all(1 < value < 3 for value in native["profiles"][1]["accepted_endpoints"].values())


@pytest.mark.skipif(importlib.util.find_spec("TorchSisso") is None, reason="classic image only")
def test_real_torchsisso_composite_target_after_cm_boundary(tmp_path):
    x = np.linspace(0.2, 2, 45)
    frame = pd.DataFrame(
        {"sample_id": [f"a{i}" for i in range(45)], "length": x * 100, "area": (1.23456789 * x * x + 0.37) * 1e4}
    )
    frame.to_csv(tmp_path / "data.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"] * 30 + ["selection"] * 15).to_csv(
        tmp_path / "split.csv", index=False
    )
    _, _, study = study_flow(
        {'data': {'local_path': str(tmp_path / 'data.csv'), 'feature_columns': ['length'], 'target_column': 'area', 'units': {'length': 'cm', 'area': 'cm^2'}, 'domain': {'length': [10, 220], 'area': [0, 100000.0]}}, 'split': {'file': str(tmp_path / 'split.csv')}, 'evaluation': {'mode': 'exploratory'}, 'search': {'engines': ['torchsisso'], 'max_wall_seconds': 60, 'engine_options': {'torchsisso': {'dimensional': True, 'n_expansion': 2, 'n_term': 1, 'k': 4}}}, 'requirements': {'require_units': True, 'allowed_operators': ['add', 'mul', 'pow_int']}},
        root=tmp_path / "run", purpose="local_prediction", engineering_tolerance={"metric": "rmse", "value": 100, "unit": "m^2"},
    )
    _, decision = explicit_choice(study, tmp_path / "run")
    result = finalize_hypothesis(study, decision, run_dir=tmp_path / "run/final-audit")
    model = load_prediction(result.artifacts["model_bundle"])
    assert model.schema["target"]["unit"] == "m^(2)"
    assert model.record["native_check"]["passed"]
    probe = np.array([25.0, 55.0, 175.0])
    expected = (1.23456789 * (probe / 100) ** 2 + 0.37) * 1e4
    np.testing.assert_allclose(model.predict(pd.DataFrame({"length": probe})), expected, rtol=1e-10)
    np.testing.assert_allclose(
        model.predict(pd.DataFrame({"length": probe / 100}), units={"length": "m"}, output_unit="m^2"),
        expected / 1e4,
        rtol=1e-10,
    )


@pytest.mark.skipif(importlib.util.find_spec("physo") is None, reason="classic image only")
def test_real_physo_nested_alias_catalog_is_executable(tmp_path):
    from ml_platform_symbolic import export_outputs, prepare_problem, select_representatives
    from ml_platform_symbolic.hypotheses import Prediction, save_prediction

    rng = np.random.default_rng(223)
    a = rng.uniform(0.2, 2, 32)
    t = rng.uniform(0.3, 1.7, 32)
    frame = pd.DataFrame(
        {"sample_id": [f"r{i}" for i in range(32)], "acceleration": a, "time": t, "height": 0.37 + 0.71 * a * t * t}
    )
    frame.to_csv(tmp_path / "data.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"] * 24 + ["selection"] * 8).to_csv(
        tmp_path / "split.csv", index=False
    )
    cfg = {
        "data": {
            "local_path": str(tmp_path / "data.csv"),
            "feature_columns": ["acceleration", "time"],
            "target_column": "height",
            "units": {"acceleration": "m/s2", "time": "s", "height": "m"},
        },
        "split": {"file": str(tmp_path / "split.csv")},
        "evaluation": {"mode": "exploratory"},
        "requirements": {"require_units": True, "allowed_operators": ["add", "mul", "pow_int"]},
        "search": {
            "engines": ["physo"],
            "seeds": [7],
            "max_wall_seconds": 90,
            "engine_options": {
                "physo": {"epochs": 2, "batch_size": 32, "max_n_evaluations": 64, "constants_per_unit": 1}
            },
        },
    }
    refs = prepare_problem(cfg, run_dir=tmp_path / "prepared")
    discovery = run_discovery(refs, "physo", 7, tmp_path / "discover")
    summary = read_json(discovery["summary"])
    assert summary["native_execution_status"] == "completed", summary
    assert summary["status"] == "ok", summary
    assert summary["native_candidates"] > 0
    assert summary["parameter_units"]
    assert summary["worker_returncode"] == 0 and summary["input_rows"] == 24
    assert summary["native_input_columns"] == cfg["data"]["feature_columns"]
    job = read_json(tmp_path / "discover/job.json")
    assert job["engine"] == "physo" and job["seed"] == 7 and job["train"] == refs["train"]
    assert job["options"] == summary["resolved_native_profile"]["options"] == cfg["search"]["engine_options"]["physo"]
    assert job["limits"]["max_wall_seconds"] == 90
    assert job["candidate_pool_policy"] == "all"
    assert summary["candidate_pool"]["limit"] is None
    assert not summary["candidate_pool"]["discarded_from_comparison_ids"]
    with np.load(job["train"]) as train:
        np.testing.assert_array_equal(train["row_ids"], frame.sample_id.iloc[:24])
        np.testing.assert_array_equal(train["X"], frame[cfg["data"]["feature_columns"]].iloc[:24])
        np.testing.assert_array_equal(train["y"], frame.height.iloc[:24])

    study = create_study({"prepared_run": refs["run"], "sources": [{"discovery": discovery["summary"]}],
                          "purpose": "local_prediction"}, run_dir=tmp_path / "study")
    context, records, rows, arrays = load_study(study)
    assert len(records) == summary["exported_candidates"] == summary["candidate_pool"]["emitted"] == summary["candidate_pool"]["retained"]
    np.testing.assert_array_equal(arrays["train_ids"], frame.sample_id.iloc[:24])
    np.testing.assert_array_equal(arrays["selection_ids"], frame.sample_id.iloc[24:])
    assert "final" not in context["prepared"] and not any(key.startswith("final_") for key in arrays)
    representatives = select_representatives(records, rows, metric="rmse")
    [key] = representatives
    assert key[:2] == ("physo", 7)
    selected, _ = representatives[key]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    assert read_json(comparison / "comparison.json")["display_ids"] == [selected["id"]]
    output = export_outputs(comparison, output_dir=tmp_path / "output", figures=False)
    assert len(pd.read_csv(output / "tables/subjects.csv")) == len(records)
    index = next(index for index, record in enumerate(records) if record["id"] == selected["id"])
    saved = save_prediction(tmp_path / "prediction.json", Prediction(selected, selected["origin"]))
    predictor = load_prediction(saved)
    for partition in ("train", "selection"):
        values, valid = predictor.evaluate_working(arrays[partition + "_X"])
        np.testing.assert_array_equal(values, arrays[f"c{index}_{partition}_prediction"])
        np.testing.assert_array_equal(valid, arrays[f"c{index}_{partition}_valid"])
