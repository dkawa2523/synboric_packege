"""Small real-library oracles. Run only in the named local Docker evaluator image."""
import csv
import importlib.util
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.equation_evaluation import (
    create_study,
    evaluate_equations,
    load_study,
)
from ml_platform_symbolic.units import canonical_unit
from ml_platform_symbolic.worker_process import worker_process
from problem_fixtures import gaussian_quantity, gaussian_question, interval_request

pytestmark = pytest.mark.native


@pytest.mark.skipif(
    not os.getenv("SYMBOLIC_LIKELIHOOD_PROJECT"), reason="equation-evidence Docker only"
)
def test_official_installed_cico_scope_and_saved_fit_roundtrip(tmp_path):
    """The child ignores pytest's checkout pythonpath and tests the installed image."""
    output = tmp_path / "installed-cico"
    log = tmp_path / "installed-cico.log"
    harness = Path(__file__).with_name("cico_acceptance.py")
    environment = dict(os.environ)
    for name in ("PYTHONPATH", "PYTHONHOME"):
        environment.pop(name, None)
    with (
        log.open("w", encoding="utf-8") as stream,
        worker_process(
            [sys.executable, "-I", str(harness), "--output", str(output)],
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=environment,
        ) as process,
    ):
        process.wait(timeout=1200)
    assert process.returncode == 0, log.read_text(encoding="utf-8")
    result = read_json(output / "verification.json")
    assert result["status"] == "completed" and result["native_executed"]
    assert result["identities"]["normal_installed_source_matches_checkout"]
    assert {case["name"]: case["decision"] for case in result["cases"]} == {
        "linear-basis": "adopt",
        "curved-basis": "adopt",
        "sin-full": "defer",
        "sin-local": "defer",
        "coefficient-curve": "adopt",
        "coefficient-zero": "adopt",
        "coefficient-bound-local": "adopt",
        "coefficient-bound-full": "adopt",
    }
    assert result["negative_controls"]["scan_limit_not_accepted"]
    assert result["negative_controls"]["budget_failure_preserved"]


def offset_plan(config):
    config = deepcopy(config)
    config["requirements"]["allowed_operators"] = ["add", "mul", "neg", "sin", "exp"]
    return {
        "problem": config,
        "engineering_tolerance": {"metric": "rmse", "value": 0.1, "unit": canonical_unit(config["data"]["units"][config["data"]["target_column"]])},
        "sources": [
            {"manual": {"id": "first", "expression": "x"}},
            {"manual": {"id": "offset", "expression": "x+10"}},
        ],
    }


@pytest.mark.skipif(
    importlib.util.find_spec("effector") is None, reason="equation-analysis Docker only"
)
@pytest.mark.parametrize("kind", ["ale", "rhale"])
def test_real_effector_center_does_not_remove_prediction_offset(
    synthetic_problem, tmp_path, kind
):
    study = create_study(offset_plan(synthetic_problem), run_dir=tmp_path / "study")
    centering = False if kind == "ale" else "zero_start"
    result = evaluate_equations(study, {'kind': 'effects', 'bins': 4, 'method': kind, 'centering': centering}, run_dir=tmp_path / "effects")
    data = read_json(result / "result.json")
    assert data["outcome"] == "ok", data
    first, second = data["results"]
    np.testing.assert_allclose(
        first["curves"][0]["effect"], second["curves"][0]["effect"], atol=1e-8
    )
    assert second["mean_prediction"] - first["mean_prediction"] == pytest.approx(10)
    assert first["curves"][0]["points_per_bin"] == second["curves"][0]["points_per_bin"]
    assert "not coefficient CI" in first["curves"][0]["heterogeneity_meaning"]
    from ml_platform_symbolic.reporting import load_report_view
    view = load_report_view(result)
    effects = [table for section in view["sections"] for table in section["tables"]
               if table["id"].endswith("_effects")]
    assert len(effects) == 2 and all(curve["centering"] == centering for item in data["results"] for curve in item["curves"])
    owners = {item["id"]: item["curves"][0] for item in data["results"]}
    for table in effects:
        rows = table["rows"]
        curve = owners[rows[0]["subject_id"]]
        assert table["role"] == "evidence" and {row["unit"] for row in rows} == {"1"}
        assert [row["x"] for row in rows] == curve["x"]
        assert [row["value"] for row in rows] == curve["effect"]
        assert all(row["centering"] == centering and row["reference_role"] == "train"
                   and row["n_reference_rows"] == 36 and row["method_variant"] == kind for row in rows)
        condition = rows[0]["condition_summary"]
        assert ("効果の中心化=なし" if centering is False else "効果の中心化=zero_start") in condition
        if centering == "zero_start":
            assert "対象範囲の下端で効果を0へ調整" in condition
        assert "Train" in condition and "n=36" in condition
    assert read_json(result / "result.json") == data


@pytest.mark.skipif(
    importlib.util.find_spec("reggression") is None,
    reason="equation-analysis Docker only",
)
def test_real_reggression_preserves_frozen_sources(synthetic_problem, tmp_path):
    config = offset_plan(synthetic_problem)
    config["sources"] = [
        {"manual": {"id": "sine", "expression": "sin(x)"}},
        {"manual": {"id": "exponential", "expression": "exp(x)"}},
        {
            "manual": {
                "id": "decay",
                "expression": "exp(-a*x)",
                "parameters": {
                    "a": {
                        "value": 1.27,
                        "trainable": True,
                        "bounds": [0, 10],
                        "unit": "1",
                    }
                },
            }
        },
    ]
    study = create_study(config, run_dir=tmp_path / "study")
    before = (study / "evidence.zip").read_bytes()
    result = evaluate_equations(study, {'kind': 'structure'}, run_dir=tmp_path / "structure")
    data = read_json(result / "result.json")
    assert data["outcome"] == "ok", data
    assert (
        len({r["native_eclass"] for r in data["results"] if r["outcome"] == "ok"}) == 3
    )
    assert data["native_pattern_queries"].startswith("unsupported")
    assert (study / "evidence.zip").read_bytes() == before


@pytest.mark.skipif(
    importlib.util.find_spec("effector") is None, reason="equation-analysis Docker only"
)
def test_real_effector_interaction_regions_and_centering(tmp_path):
    x = np.linspace(0.2, 2.2, 90)
    z = 0.5 * x + 0.2 * np.sin(11 * x)
    frame = pd.DataFrame(
        {"sample_id": [f"r{i}" for i in range(len(x))], "x": x, "z": z, "y": x * z}
    )
    frame.to_csv(tmp_path / "data.csv", index=False)
    frame[["sample_id"]].assign(
        partition=np.tile(["train", "selection", "final"], 30)
    ).to_csv(tmp_path / "split.csv", index=False)
    study = create_study(
        {
            "problem": {'data': {'local_path': str(tmp_path / 'data.csv'), 'feature_columns': ['x', 'z'], 'target_column': 'y', 'units': {'x': '1', 'z': '1', 'y': '1'}}, 'split': {'file': str(tmp_path / 'split.csv')}, 'search': {'engines': ['mean']}, 'requirements': {'allowed_operators': ['add', 'mul']}},
            "sources": [
                {"manual": {"id": "interaction", "expression": "x*z"}},
                {"manual": {"id": "offset", "expression": "x*z+10"}},
            ],
            "regions": {"all": {}, "low": {"x": [0.2, 1.1]}},
        },
        run_dir=tmp_path / "study",
    )
    result = evaluate_equations(study, {'kind': 'effects', 'bins': 4, 'centering': "zero_integral"}, run_dir=tmp_path / "effects")
    data = read_json(result / "result.json")
    assert data["outcome"] == "ok", data
    assert data["method_variant"] == "ale" and data["request"]["method"] == "ale"
    first, second = data["results"]
    assert len(first["curves"]) == 4
    assert any(np.max(c["heterogeneity"]) > 1e-5 for c in first["curves"])
    for left, right in zip(first["curves"], second["curves"], strict=True):
        assert left["centering"] == "zero_integral"
        np.testing.assert_allclose(left["effect"], right["effect"], atol=1e-7)
        assert sum(left["points_per_bin"]) == left["n_reference_rows"]
    assert second["mean_prediction"] - first["mean_prediction"] == pytest.approx(10)
    # Ordinary evidence preserves the real curves, including their reference conditions and masks.
    from ml_platform_symbolic.reporting import export_output_data, load_report_view
    view = load_report_view(result)
    tables = [table for section in view["sections"] for table in section["tables"]]
    curves = [table for table in tables if table["id"].endswith(("_effects", "_heterogeneity", "_support"))]
    owners = {(item["id"], curve["feature"], curve["region"]): curve for item in data["results"] for curve in item["curves"]}
    assert len(curves) == 3 * len(owners)
    figures = {figure["source_table"]: figure for figure in view["plots"]["figures"] if figure.get("detail_kind")}
    assert set(figures) == {table["id"] for table in curves}
    assert {figure["detail_kind"] for figure in figures.values()} == {"effect", "effect_variance", "effect_support"}
    for table in curves:
        figure = figures[table["id"]]
        assert figure["geometry"] == "line"
        if figure["detail_kind"] == "effect_support":
            assert [(row["x"], row["x_end"], row["y"]) for row in figure["rows"]] == [
                (row["left"], row["right"], row["count"]) for row in table["rows"]]
        else:
            assert [row["plotted"] for row in figure["rows"]] == [
                row["valid"] and row["supported"] for row in table["rows"]]
    conditions = [table for table in tables
                  if table["id"].endswith("_conditions") and any("mean_prediction" in row for row in table["rows"])]
    assert len(conditions) == len(owners)
    for table in conditions:
        [condition] = table["rows"]
        owner = next(item for item in data["results"] if item["id"] == condition["subject_id"])
        assert condition["mean_prediction"] == owner["mean_prediction"]
        assert "元参照区画全体" in table["scope"] and "各regionの平均ではありません" in table["scope"]
        assert next(column["label"] for column in table["columns"] if column["key"] == "mean_prediction") == "元参照区画全体の予測平均（region別ではない）"
    output = export_output_data(view, output_dir=tmp_path / "output", figures=False, include_html=False)
    for table in curves:
        rows = table["rows"]
        row = rows[0]
        curve = owners[row["subject_id"], row["feature"], row["region"]]
        expected_n = 30 if row["region"] == "all" else int(((x[::3] >= .2) & (x[::3] <= 1.1)).sum())
        assert curve["n_reference_rows"] == expected_n
        assert table["role"] == "evidence"
        assert all(point["feature"] == curve["feature"] and point["reference_role"] == "train"
                   and point["region"] == curve["region"] and point["n_reference_rows"] == expected_n
                   and point["input_unit"] == curve["input_unit"]
                   and point["centering"] == "zero_integral" for point in rows)
        summary = row["condition_summary"]
        assert all(text in summary for text in ("ALE", "Train", "入力=" + curve["feature"], "region=" + curve["region"],
                                                "n=" + str(expected_n), "zero_integral", "因果/全域物理保証なし", "重み条件は未記録"))
        assert "unweighted" not in summary
        assert "対象範囲内の等間隔点での効果平均を0へ調整" in summary
        assert "標本平均" not in summary
        if table["id"].endswith("_support"):
            assert [point["left"] for point in rows] == curve["native_bin_limits"][:-1]
            assert [point["right"] for point in rows] == curve["native_bin_limits"][1:]
            assert [point["count"] for point in rows] == curve["points_per_bin"]
        else:
            field, validity = ("effect", "valid") if table["id"].endswith("_effects") else ("heterogeneity", "heterogeneity_valid")
            assert [point["x"] for point in rows] == curve["x"]
            assert [point["value"] for point in rows] == curve[field]
            assert [point["valid"] for point in rows] == curve[validity]
            assert [point["supported"] for point in rows] == curve["supported"]
            assert {point["unit"] for point in rows} == {curve[field + "_unit"]}
            if field == "heterogeneity":
                assert "条件付き傾きの分散・係数CI/予測不確かさではない" in summary
        with (output / "tables" / (table["id"] + ".csv")).open(encoding="utf-8", newline="") as stream:
            exported = list(csv.DictReader(stream))
        assert len(exported) == len(rows)
        assert all(point["feature"] == curve["feature"] and point["reference_role"] == "train"
                   and point["n_reference_rows"] == str(expected_n) and point["condition_summary"] == summary for point in exported)
        if table["id"].endswith("_support"):
            assert [int(point["count"]) for point in exported] == curve["points_per_bin"]
        else:
            assert [point["valid"] for point in exported] == [str(point["valid"]) for point in rows]
            assert [point["supported"] for point in exported] == [str(point["supported"]) for point in rows]
        assert summary in (output / "metadata" / (table["id"] + ".txt")).read_text(encoding="utf-8")
    assert read_json(result / "result.json") == data


@pytest.mark.skipif(
    not os.getenv("SYMBOLIC_LIKELIHOOD_PROJECT"), reason="equation-evidence Docker only"
)
def test_real_likelihood_parameter_and_functional_oracle(tmp_path):
    frame = pd.DataFrame(
        {
            "sample_id": [f"r{i}" for i in range(6)],
            "x": [1.0, 0.0] * 3,
            "y": [3.0, 1.0] * 3,
        }
    )
    table, split = tmp_path / "table.csv", tmp_path / "split.csv"
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(
        partition=["train"] * 2 + ["selection"] * 2 + ["final"] * 2
    ).to_csv(split, index=False)
    params = {
        k: {"value": v, "trainable": True, "bounds": [-20, 20], "unit": "1"}
        for k, v in {"a": 3.0, "b": 4.0}.items()
    }
    analysis_1_quantities = {"a": gaussian_quantity({"expression": "a"}), "sum": gaussian_quantity({"expression": "a+b"})}
    analysis_1_inference = {"a": gaussian_question("a"), "sum": gaussian_question("sum")}

    config = {"problem": {'data': {'local_path': str(table), 'feature_columns': ['x'], 'target_column': 'y', 'units': {'x': '1', 'y': '1'}}, 'split': {'file': str(split)}, 'search': {'engines': ['mean']}, 'requirements': {'max_nodes': 40, 'allowed_operators': ['add', 'sub', 'mul']}}, "sources": [
            {
                "manual": {
                    "id": "linear_system",
                    "expression": "a*x+(b-a)*(1-x)",
                    "parameters": params,
                }
            }
        ]}
    study = create_study(config, run_dir=tmp_path / "study")
    before = load_study(study)[1]
    result = evaluate_equations(study, interval_request(analysis_1_quantities, analysis_1_inference, [
                {"id": "a", "range": [-1, 7], "step": .2}, {"id": "sum", "range": [-1, 15]}
            ], maxiters=500, max_wall_seconds=180), run_dir=tmp_path / "profiles")
    data = read_json(result / "result.json")
    assert data["outcome"] == "ok", data
    native = data["results"][0]["native"]
    profile = native["profiles"][0]
    x = np.array(profile["x"])
    np.testing.assert_allclose(
        np.array(profile["objective"]) - native["objective_min"],
        (x - 3) ** 2 / 2,
        atol=1e-5,
    )
    fitted = np.array(profile["parameters"])
    np.testing.assert_allclose(fitted[:, 1], fitted[:, 0] + 1, atol=1e-4)
    quantity = native["quantities"][0]
    q = np.array(quantity["x"])
    np.testing.assert_allclose(
        np.array(quantity["objective"]) - native["objective_min"],
        (q - 7) ** 2 / 10,
        atol=1e-3,
    )
    assert "endpoints only" in quantity["kind"]
    from scipy.stats import chi2

    quantile = chi2.ppf(0.95, 1)
    assert native["threshold_increment"] == pytest.approx(quantile / 2)
    np.testing.assert_allclose(
        list(profile["native_endpoints"].values()),
        [3 - np.sqrt(quantile), 3 + np.sqrt(quantile)],
        atol=0.003,
    )
    np.testing.assert_allclose(
        list(quantity["native_endpoints"].values()),
        [7 - np.sqrt(5 * quantile), 7 + np.sqrt(5 * quantile)],
        atol=0.001,
    )
    assert set(profile["retcodes"].values()) == {"Identifiable"}
    assert set(quantity["retcodes"].values()) == {"Identifiable"}
    assert load_study(study)[1] == before


@pytest.mark.skipif(
    not os.getenv("SYMBOLIC_LIKELIHOOD_PROJECT"), reason="equation-evidence Docker only"
)
def test_real_likelihood_tied_bound_and_failed_optimization(synthetic_problem, tmp_path):
    tied = {
        "a": {"value": 0.5, "trainable": True, "bounds": [0, 10], "unit": "1"},
        "b": {
            "value": 0.5,
            "trainable": False,
            "bounds": [0, 1],
            "unit": "1",
            "tied_to": "a",
        },
    }
    analysis_2_quantities = {"response": gaussian_quantity({"prediction_at": {"x": 1}})}
    analysis_2_inference = {"response": gaussian_question("response")}

    study = create_study(
        {"problem": synthetic_problem, "sources": [
                {"manual": {"id": "tied", "expression": "a*x+b", "parameters": tied}}
            ]},
        run_dir=tmp_path / "tied",
    )
    result = evaluate_equations(study, interval_request(analysis_2_quantities, analysis_2_inference, [
                {
                    "id": "response",
                    "range": [0, 30],
                }
            ]), run_dir=tmp_path / "bound")
    data = read_json(result / "result.json")
    assert data["outcome"] == "ok", data
    item = data["results"][0]
    # Native CICO does not claim an endpoint at a boundary optimum. The
    # independent affine enclosure may still establish this declared question.
    raw = read_json(result / "native_0.json")
    assert raw["outcome"] == "ok"
    assert raw["quantities"][0]["outcome"] == "unavailable"
    assert "strictly inside" in raw["quantities"][0]["reason"]
    assert "affine_interval" not in raw["quantities"][0]
    assert item["native"]["optimum"][0] == pytest.approx(1, abs=1e-7)
    assert "strictly inside" in item["native"]["quantities"][0]["reason"]
    [question] = item["questions"]
    assert question["status"] == "established"
    assert question["scope"]["extent"] == "full_parameter_domain"
    assert question["statistical_support"]["method"] == "known_variance_affine_joint_enclosure"
    assert question["numerical_endpoints"] is None
    job = read_json(result / "job_0.json")
    design, observed = np.asarray(job["X"])[:, 0] + 1., np.asarray(job["y"])
    information = float(design @ design) / job["sigma"] ** 2
    center = float(design @ observed / (design @ design))
    assert center > 1  # The declared shared upper bound fixes the constrained MLE.
    from scipy.stats import chi2
    radius = np.sqrt((center - 1.) ** 2 + chi2.ppf(.95, 1) / information)
    expected = [2 * max(0., center-radius), 2.]
    np.testing.assert_allclose(question["endpoints"], expected, rtol=0, atol=1e-8)
    enclosure = item["native"]["quantities"][0]["affine_interval"]
    assert enclosure["endpoint_validation"]["all_verified"]
    assert enclosure["native_endpoints"]["right"] == 2.
    assert enclosure["certified_endpoints"]["right"] >= 2.
    fit = read_json(result / item["fit_artifact"])
    assert fit["equation"]["parameters"]["a"]["value"] <= 1
    assert fit["equation"]["parameters"]["b"]["value"] <= 1
    assert read_json(result / "job_0.json")["upper"] == [1]

    parameters = {
        k: {"value": v, "trainable": True, "bounds": [-10, 10], "unit": "1"}
        for k, v in {"a": 0.01, "b": -4.0}.items()
    }
    analysis_3_quantities = {"a": gaussian_quantity({"expression": "a"})}
    analysis_3_inference = {"a": gaussian_question("a")}

    failed = create_study(
        {"prepared_run": load_study(study)[0]["prepared"]["run"], "sources": [
                {
                    "manual": {
                        "id": "early",
                        "expression": "a*x*x+b",
                        "parameters": parameters,
                    }
                }
            ]},
        run_dir=tmp_path / "unconverged",
    )
    result = evaluate_equations(failed, interval_request(analysis_3_quantities, analysis_3_inference, [{"id": "a", "range": [-5, 5]}], maxiters=1), run_dir=tmp_path / "failure")
    data = read_json(result / "result.json")
    assert data["outcome"] == "failed", data
    assert data["results"][0]["native"]["outcome"] == "failed"
    assert "did not converge" in data["results"][0]["native"]["reason"]


@pytest.mark.skipif(
    not os.getenv("SYMBOLIC_LIKELIHOOD_PROJECT"), reason="equation-evidence Docker only"
)
def test_real_redundant_coefficients_do_not_gain_evidence_from_prediction_fit(
    synthetic_problem, tmp_path
):
    params = {
        name: {"value": value, "trainable": True, "bounds": [0.1, 10], "unit": "1"}
        for name, value in {"a": 1.0, "b": 2.0}.items()
    }
    analysis_4_quantities = {"a": gaussian_quantity({"expression": "a"})}
    analysis_4_inference = {"a": gaussian_question("a")}

    study = create_study(
        {"problem": synthetic_problem, "sources": [
                {
                    "manual": {
                        "id": "product",
                        "expression": "a*b*x*x+1",
                        "parameters": params,
                    }
                }
            ]},
        run_dir=tmp_path / "study",
    )
    assert load_study(study)[2][0]["metrics"]["selection"]["rmse"] < 1e-10
    result = evaluate_equations(study, interval_request(analysis_4_quantities, analysis_4_inference, [{"id": "a", "range": [0.5, 4.0], "step": .25}]), run_dir=tmp_path / "profile")
    data = read_json(result / "result.json")
    assert data["outcome"] == "ok", data
    profile = data["results"][0]["native"]["profiles"][0]
    # Compensation b=2/a preserves the same equation. This finite scan does not
    # claim global non-identifiability from an optimizer status alone.
    values = [v for v in profile["delta_nll"] if v is not None]
    assert len(values) > 4 and max(values) < 1e-4
    assert set(profile["retcodes"].values()) != {"Identifiable"}
