from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import (
    assess_prediction_use,
    audit_prediction_interval,
    calibrate_prediction,
    choose_hypothesis,
    compare_equations,
    create_study,
    export_outputs,
    finalize_hypothesis,
    load_prediction,
    load_prediction_interval,
    load_relation,
    render_report,
)
from ml_platform_symbolic.data import read_json, write_json
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.implicit import ImplicitRelation
from ml_platform_symbolic.model import _frozen_units
from ml_platform_symbolic.report_data import resolve_report_view
from ml_platform_symbolic.units import canonical_unit


def outputs(tmp_path):
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    target = {"column": "y", "unit": "1"}
    eq = parse_expression("2*x0*x0+1", variables, trainable=False)
    other = parse_expression("2*x0*x0+3", variables, trainable=False)
    schema = _frozen_units({"variables": variables, "target": target}, [eq, other])
    members = [{"equation": eq, "weight": 0.75}, {"equation": other, "weight": 0.25}]
    ensemble = write_json(
        tmp_path / "ensemble.json",
        {
            "schema_version": 2,
            "kind": "structural_point_ensemble",
            "complexity_coordinate": "source",
            "schema": schema,
            "members": members,
            "metadata": {},
        },
    )
    residual = parse_expression("target*target-x0", [*variables, {"id": "target", **target}], trainable=False)
    relation = ImplicitRelation.bind({"id": "ambiguous", "kind": "implicit", 'residual': residual, 'predictor': None, 'prediction_unavailable_reason': "Two branches; no target-domain branch was declared"}, schema, {}).save(tmp_path / "relation.json")
    return ensemble, relation, eq


def test_implicit_residual_keeps_the_bound_source_geometry(tmp_path):
    _, relation, _ = outputs(tmp_path)
    source = load_relation(relation)
    # Add a restriction to a new declaration; the loaded schema remains frozen.
    schema = dict(source.schema)
    schema["input_geometry"] = {
        "schema_version": 1, "source_variables": deepcopy(schema["variables"]), "map": None,
        "domain": {"kind": "box", "columns": ["x"], "space_id": "source_inputs", "bounds": [[0., 1.]],
                   "units": {"x": "1"}, "coordinate_roles": {"x": None}},
    }
    ImplicitRelation.bind({"id": "ambiguous", "kind": "implicit", "residual": source.equation,
                           "prediction_unavailable_reason": source.prediction_unavailable_reason}, schema).save(relation)
    frame = pd.DataFrame({"sample_id": ["r0", "r1", "r2"], "x": [.5, 1.5, 2.5]})
    frame["y"] = np.sqrt(frame.x)
    frame.to_csv(tmp_path / "table.csv", index=False)
    frame[["sample_id"]].assign(partition=["train", "train", "selection"]).to_csv(tmp_path / "split.csv", index=False)
    study = create_study({"problem": {
        "data": {"local_path": str(tmp_path / "table.csv"), "feature_columns": ["x"], "target_column": "y",
                 "units": {"x": "1", "y": "1"}},
        "split": {"file": str(tmp_path / "split.csv")}, "evaluation": {"mode": "exploratory"},
        "search": {"engines": ["mean"]},
    }, "sources": [{"relation": str(relation), "candidate_id": "ambiguous"}]}, run_dir=tmp_path / "study")
    context, records, rows, arrays = load_study(study)
    assert "execution_domain" not in records[0] and "final" not in context["prepared"]
    assert arrays["c0_train_native_residual_valid"].tolist() == [True, False]
    assert arrays["c0_selection_native_residual_valid"].tolist() == [False]
    assert rows[0]["residual_evidence"]["train"]["n_finite"] == 1
    assert rows[0]["residual_evidence"]["selection"]["n_finite"] == 0
    assert rows[0]["residual_evidence"]["train"]["residual_rms"] is None
    assert rows[0]["residual_evidence"]["selection"]["residual_rms"] is None


def test_native_outputs_prediction_comparison_and_residual_are_separate(synthetic_problem, tmp_path):
    ensemble, relation, eq = outputs(tmp_path)
    plan = {
        "problem": synthetic_problem,
        "engineering_tolerance": {"value": 1.0, "unit": canonical_unit(synthetic_problem["data"]["units"][synthetic_problem["data"]["target_column"]])},
        "sources": [
            {"manual": {"id": "point", "equation": eq}},
            {"ensemble": str(ensemble)},
            {"relation": str(relation), "candidate_id": "ambiguous"},
        ],
    }
    original = deepcopy(plan)
    study = create_study(plan, run_dir=tmp_path / "study")
    assert plan == original
    context, records, rows, arrays = load_study(study)
    ensemble_id = records[1]["id"]
    np.testing.assert_allclose(arrays["c1_selection_prediction"], arrays["selection_y"] + 0.5)
    assert rows[1]["eligible"] and not rows[2]["prediction_available"]
    assert rows[2]["residual_evidence"]["selection"]["n_finite"] > 0
    response = rows[2]["response_evaluation"][0]
    assert response["status"] == "not_evaluated" and response["point_origin"] == "current_study"
    assert response["reason"] == "Two branches; no target-domain branch was declared"

    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=[record["id"] for record in records])
    import csv

    from ml_platform_symbolic.reporting import export_outputs

    export_outputs(comparison, output_dir=tmp_path / "output", figures=False)
    with (tmp_path / "output/tables/response_checks.csv").open() as handle:
        response_rows = list(csv.DictReader(handle))
    unavailable = [r for r in response_rows if r["subject_id"] == records[2]["id"]]
    assert len(unavailable) == 1 and unavailable[0]["reason"] == response["reason"]
    assert unavailable[0]["point_origin"] == "current_study"
    result = read_json(comparison / "comparison.json")
    assert len(result["pairs"]) == 1 and len(result["unavailable_prediction_comparisons"]) == 2
    assert result["pairs"][0]["equivalence"] == "inconclusive"
    decision = choose_hypothesis(
        comparison,
        run_dir=tmp_path / "decision",
        candidate_id=ensemble_id,
        reason="Frozen weighted mean; conditional structural spread is not an observation interval",
    )
    final = finalize_hypothesis(study, decision, run_dir=tmp_path / "final")
    model = load_prediction(final.artifacts["model_bundle"])
    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    np.testing.assert_allclose(model.predict(frame), frame.y + 0.5)
    assert [m["weight"] for m in model.record["members"]] == [0.75, 0.25]
    render_report(comparison, output=tmp_path / "report.html")


def test_group_calibration_is_frozen_separate_and_reloadable(synthetic_problem, tmp_path):
    import csv
    import json
    from contextlib import chdir

    _, _, eq = outputs(tmp_path)
    study = create_study(
        {
            "problem": synthetic_problem,
            "engineering_tolerance": {"value": 0.1, "unit": canonical_unit(synthetic_problem["data"]["units"][synthetic_problem["data"]["target_column"]])},
            "final_history": "known_exposed",
            "sources": [{"manual": {"id": "point", "equation": eq}}],
        },
        run_dir=tmp_path / "study",
    )
    comparison = compare_equations(study, run_dir=tmp_path / "comparison")
    decision = choose_hypothesis(
        comparison,
        run_dir=tmp_path / "decision",
        candidate_id="point@manual",
        reason="Fixed reference before calibration",
        calibration_plan={
            "alpha": 0.1, "exchangeability": "exchangeable_groups", "group_column": "group",
            "observation_model": "Independent Gaussian observations in independent groups",
            "max_width": 0.2, "unit": "1",
        },
    )
    rng = np.random.default_rng(29)

    def data(prefix):
        x = rng.uniform(0.5, 3, 120)
        frame = pd.DataFrame(
            {
                "sample_id": [f"{prefix}{i}" for i in range(120)],
                "group": np.repeat([f"{prefix}g{i}" for i in range(40)], 3),
                "x": x,
                "y": 2 * x * x + 1 + rng.normal(0, 0.02, len(x)),
            }
        )
        path = tmp_path / (prefix + ".csv")
        frame.to_csv(path, index=False)
        return path, frame

    calibration, _ = data("cal")
    before = (decision / "decision.json").read_bytes()
    interval = calibrate_prediction(
        study,
        decision,
        calibration,
        run_dir=tmp_path / "interval-output/calculation/interval",
        alpha=0.1,
        exchangeability="exchangeable_groups",
        observation_model="Independent Gaussian observations in independent groups",
        group_column="group",
    )
    audit, frame = data("audit")
    frame.loc[0, "y"] = np.nan
    frame.to_csv(audit, index=False, na_rep="nan")
    scored = audit_prediction_interval(interval, audit, output=tmp_path / "coverage.json",
                                      conditions={"strata": ["group"], "regions": {"lower_x": {"x": [0.5, 1.5]}}})
    assert read_json(scored)["n_independent_units"] == 40
    saved = read_json(scored)
    assert saved["schema_version"] == 2
    np.testing.assert_array_equal(saved["rows"]["sample_id"], frame.sample_id)
    np.testing.assert_array_equal(saved["rows"]["inputs"]["x"], frame.x)
    low = next(subset for subset in saved["subsets"] if subset["kind"] == "region")
    selected = (frame.x >= 0.5) & (frame.x <= 1.5)
    assert low["sample_ids"] == frame.loc[selected, "sample_id"].tolist()
    assert low["n_rows"] == int(selected.sum())
    assert low["row_coverage"] == pytest.approx(np.mean(np.asarray(saved["rows"]["covered"])[selected]))
    assert "no conditional" in low["meaning"]
    model = load_prediction_interval(interval)
    point, low, high = model.predict(frame)
    assert np.all(high >= low) and np.all((low <= point) & (point <= high))
    valid = np.isfinite(frame.y.to_numpy())
    covered = valid & (low <= frame.y.to_numpy()) & (frame.y.to_numpy() <= high)
    np.testing.assert_array_equal(saved["rows"]["valid"], valid)
    np.testing.assert_array_equal(saved["rows"]["covered"], covered)
    assert saved["n_rows"] == 120 and saved["n_valid"] == 119
    assert saved["invalid_ids"] == ["audit0"] and "audit0" in saved["uncovered_ids"]
    assert saved["row_coverage"] == pytest.approx(covered.mean())
    assert saved["unit_coverage"] == pytest.approx(np.mean(covered.reshape(40, 3).all(axis=1)))

    use = assess_prediction_use(decision, interval, run_dir=tmp_path / "use")
    final = finalize_hypothesis(study, use, run_dir=tmp_path / "final")
    audit_before = scored.read_bytes()
    output = export_outputs(
        comparison, output_dir=tmp_path / "interval-output", decision_dir=use,
        prediction_interval=interval, coverage=scored, audit_dir=tmp_path / "final", figures=False,
    )
    assert scored.read_bytes() == audit_before
    report = resolve_report_view(read_json(output / "metadata/report.json"))
    tables = {table["id"]: table for section in report["sections"] for table in section["tables"]}
    main_tables = {reference["table_id"] for section in report["sections"] for item in section["answer_items"]
                   for reference in item["answer_refs"]}
    assert {"calibration_summary", "interval_audit_summary"} <= main_tables
    calibration_saved = read_json(interval / "interval.json")
    calibration_row, = tables["calibration_summary"]["rows"]
    for key in ("candidate_id", "alpha", "quantile", "unit", "n_calibration_units", "coverage_scope",
                "exchangeability", "observation_model", "group_column", "selection_status", "limits"):
        assert calibration_row[key] == calibration_saved[key]
    summary, = tables["interval_audit_summary"]["rows"]
    for key in ("n_rows", "n_valid", "n_independent_units", "row_coverage", "unit_coverage", "mean_width", "unit",
                "coverage_scope", "limits", "conditions", "invalid_ids", "uncovered_ids", "evaluation_sha256"):
        assert summary[key] == saved[key]
    subset_rows = tables["interval_coverage"]["rows"]
    assert len(subset_rows) == len(saved["subsets"])
    for row, subset in zip(subset_rows, saved["subsets"], strict=True):
        assert row["subject_id"] == "point@manual"
        for key, value in subset.items():
            assert row[key] == value
    points = tables["interval_audit_points"]["rows"]
    assert len(points) == 120
    for index, row in enumerate(points):
        for key in ("sample_id", "group", "observed", "prediction", "lower", "upper", "valid", "covered"):
            assert row[key] == saved["rows"][key][index]
        assert row["inputs"] == {"x": saved["rows"]["inputs"]["x"][index]}
        assert row["input_units"] == {"x": "1"}
        assert row["unit"] == saved["rows"]["unit"]
        assert row["coordinates"] == saved["rows"]["coordinates"]
    [interval_plot] = [figure for figure in report["plots"]["figures"] if figure.get("evaluation_quantity") == "prediction_interval_audit"]
    assert interval_plot["kind"] == "observed_prediction" and not interval_plot["supplementary"]
    assert interval_plot["source_table"] == "interval_audit_points" and len(interval_plot["rows"]) == 120
    for index, row in enumerate(interval_plot["rows"]):
        assert (row["sample_id"], row["x"], row["y"], row["y_lower"], row["y_upper"], row["valid"], row["covered"]) == (
            saved["rows"]["sample_id"][index], saved["rows"]["observed"][index], saved["rows"]["prediction"][index],
            saved["rows"]["lower"][index], saved["rows"]["upper"][index], saved["rows"]["valid"][index], saved["rows"]["covered"][index])
    assert interval_plot["interval_context"]["alpha"] == .1 and interval_plot["interval_context"]["n_calibration_units"] == 40
    assert interval_plot["interval_context"]["exchangeability"] == "exchangeable_groups"
    assert interval_plot["interval_context"]["coordinates"] == "public target"
    assert "係数CIとは別" in interval_plot["interval_summary_label"] and "校正 40群" in interval_plot["interval_summary_label"]
    assert not any(figure["kind"] == "coverage" for figure in report["plots"]["figures"])
    assert "群の全観測の同時被覆" in interval_plot["interval_summary_label"]
    assert "行被覆率をその保証としない" in interval_plot["interval_summary_label"]
    assert any(interval_plot["id"] in item["figure_ids"] for section in report["sections"] for item in section["answer_items"]
               if any(ref["table_id"] == "interval_audit_summary" for ref in item["answer_refs"]))
    final_plots = [figure for figure in report["plots"]["figures"] if figure.get("partition") == "Final"]
    assert final_plots and all("y_lower" not in row and "y_upper" not in row
                               for figure in final_plots for row in figure["rows"])
    final_summary = read_json(final.artifacts["result_summary"])
    final_row = next(row for row in tables["audit_metrics"]["rows"] if row["scope"] == "all")
    assert final_row["subject_id"] == "point@manual" and final_row["partition"] == "Final"
    assert final_row["history"] == "known_exposed"
    assert final_row["role"] == final_summary["final_evidence_role"] == "post-selection audit; prior exposure not excluded"
    assert (final_row["n_rows"], final_row["n_valid"]) == (12, 12)
    assert final_row["aggregation"] == "rows" and final_row["n_groups"] is None
    assert final_row["rmse"] == final_summary["final_metrics"]["rmse"]
    with (output / "tables/interval_audit_points.csv").open(encoding="utf-8-sig", newline="") as stream:
        point_rows = list(csv.DictReader(stream))
    assert [row["sample_id"] for row in point_rows] == saved["rows"]["sample_id"]
    assert [row["valid"] for row in point_rows] == [str(value) for value in saved["rows"]["valid"]]
    assert [row["covered"] for row in point_rows] == [str(value) for value in saved["rows"]["covered"]]
    assert point_rows[0]["observed"] == "" and json.loads(point_rows[0]["inputs"]) == {"x": frame.x.iloc[0]}
    with (output / "tables/interval_audit_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        summary_row, = csv.DictReader(stream)
    assert (int(summary_row["n_rows"]), int(summary_row["n_valid"]), int(summary_row["n_independent_units"])) == (120, 119, 40)
    assert json.loads(summary_row["conditions"]) == saved["conditions"]
    assert float(summary_row["row_coverage"]) == saved["row_coverage"]
    assert float(summary_row["unit_coverage"]) == saved["unit_coverage"]
    audit_text = (output / "metadata/interval_audit_summary.txt").read_text(encoding="utf-8")
    assert "n_rows: 120" in audit_text and "n_valid: 119" in audit_text and "n_independent_units: 40" in audit_text
    assert saved["coverage_scope"] in audit_text and saved["limits"] in audit_text
    assert (output / "report.html").is_file()
    readme = (output / "README.txt").read_text(encoding="utf-8")
    guide = readme.split("保存と次の利用:", 1)[1].split("全保存表:", 1)[0]
    assert "この出力は読解資料です" in guide and "calculation/interval" in guide
    assert "interval.jsonとprediction.json" in guide and "公開入力と実単位" in guide
    assert "SAVED_COMPARISON" in guide and "ASSESSED_DECISION" in guide and "/work/" not in guide
    assert not (output / "result_manifest.json").exists()
    instruction, = [line for line in guide.splitlines() if line.startswith("predict_csv(")]
    (output / "new-input.csv").write_bytes(audit.read_bytes())
    with chdir(output):
        exec("from ml_platform_symbolic import predict_csv\n" + instruction, {})
    reused = pd.read_csv(output / "new-interval-predictions/predictions.csv", dtype={"sample_id": str})
    assert reused.sample_id.tolist() == frame.sample_id.tolist() and reused.valid.all()
    np.testing.assert_allclose(reused[["prediction", "lower", "upper"]], np.column_stack([point, low, high]))
    assert {path.name for path in (output / "new-interval-predictions").iterdir()} == {
        "README.txt", "inputs.csv", "predictions.csv", "prediction_info.json"}
    assert (decision / "decision.json").read_bytes() == before
    with pytest.raises(ValueError, match="independent"):
        audit_prediction_interval(interval, calibration, output=tmp_path / "bad.json")
    with pytest.raises(ValueError, match="overlaps"):
        calibrate_prediction(
            study,
            decision,
            synthetic_problem["data"]["local_path"],
            run_dir=tmp_path / "bad-cal",
            exchangeability="exchangeable_groups",
            observation_model="Independent Gaussian observations in independent groups",
            group_column="group",
        )
    with pytest.raises(ValueError, match="group"):
        calibrate_prediction(
            study,
            decision,
            calibration,
            run_dir=tmp_path / "bad-row",
            exchangeability="independent_rows",
            observation_model="test",
        )


def test_scientific_annotation_is_not_syntax_family(synthetic_problem, tmp_path):
    _, _, eq = outputs(tmp_path)
    study = create_study(
        {
            "problem": synthetic_problem,
            "sources": [{"manual": {"id": "point", "equation": eq}}],
            "hypothesis_groups": {
                "point@manual": {
                    "label": "local empirical quadratic",
                    "rationale": "user hypothesis, not a mechanism claim",
                }
            },
        },
        run_dir=tmp_path / "study",
    )
    compared = compare_equations(study, run_dir=tmp_path / "comparison")
    result = read_json(compared / "comparison.json")
    assert result["scientific_hypotheses"]["point@manual"]["label"] == "local empirical quadratic"
    assert result["candidates"][0]["family"].startswith("syntax-")


def test_confirmed_member_fidelity_failure_is_not_missing_evidence(synthetic_problem, tmp_path):
    ensemble, _, _ = outputs(tmp_path)
    payload = read_json(ensemble)
    payload["members"][0]["native_check"] = {"passed": False}
    write_json(ensemble, payload)
    study = create_study(
        {"problem": synthetic_problem, "sources": [{"ensemble": str(ensemble)}]}, run_dir=tmp_path / "study"
    )
    _, records, rows, _ = load_study(study)
    assert records[0]["native_check"]["passed"] is False
    assert not rows[0]["eligible"] and "fidelity failed" in rows[0]["reason"]


def test_calibration_public_coordinates_group_identity_and_display_binding(synthetic_problem, tmp_path):
    cfg = deepcopy(synthetic_problem)
    cfg["data"]["units"] = {"x": "cm", "y": "mm"}
    definition = {
        "id": "reference",
        "expression": "a*x*x+b",
        "parameters": {
            "a": {"value": 20, "unit": "1/m", "trainable": False},
            "b": {"value": 0.001, "unit": "m", "trainable": False},
        },
    }
    study = create_study(
        {"problem": cfg, "engineering_tolerance": {"value": 0.01, "unit": canonical_unit(cfg["data"]["units"][cfg["data"]["target_column"]])}, "sources": [{"manual": definition}]}, run_dir=tmp_path / "study"
    )
    comparison = compare_equations(study, run_dir=tmp_path / "comparison")
    decision = choose_hypothesis(
        comparison, run_dir=tmp_path / "choice", candidate_id="reference@manual", reason="public coordinate regression"
    )
    rng = np.random.default_rng(30)

    def frame(prefix):
        x = rng.uniform(0.5, 3, 120)
        data = pd.DataFrame(
            {
                "sample_id": [f"{prefix}-{i}" for i in range(120)],
                "group": np.repeat([f"{prefix}-g{i}" for i in range(40)], 3),
                "x": x,
                "y": 2 * x * x + 1 + rng.normal(0, 0.02, len(x)),
            }
        )
        path = tmp_path / (prefix + ".csv")
        data.to_csv(path, index=False)
        return path, data

    calibration, _ = frame("cal")
    kwargs = {
        "exchangeability": "exchangeable_groups",
        "observation_model": "synthetic independent repeated experiments",
        "group_column": "group",
    }
    default = calibrate_prediction(study, decision, calibration, run_dir=tmp_path / "default", **kwargs)
    explicit = calibrate_prediction(
        study, decision, calibration, run_dir=tmp_path / "explicit", units={"x": "cm", "y": "mm"}, **kwargs
    )
    assert read_json(default / "interval.json")["quantile"] == read_json(explicit / "interval.json")["quantile"]
    audit, data = frame("audit")
    left = read_json(audit_prediction_interval(default, audit, output=tmp_path / "left.json"))
    right = read_json(
        audit_prediction_interval(explicit, audit, output=tmp_path / "right.json", units={"x": "cm", "y": "mm"})
    )
    assert left["mean_width"] == right["mean_width"] and left["unit_coverage"] == right["unit_coverage"]
    model = load_prediction_interval(default)
    _, low, high = model.predict(data)
    np.testing.assert_allclose(high - low, 2000 * model.metadata["quantile"])
    with pytest.raises(ValueError, match="preserve.*group"):
        calibrate_prediction(
            study,
            decision,
            calibration,
            run_dir=tmp_path / "row-groups",
            exchangeability="exchangeable_groups",
            group_column="sample_id",
            observation_model="invalid weakening",
        )
    wrong = choose_hypothesis(
        comparison,
        run_dir=tmp_path / "other-choice",
        candidate_id="reference@manual",
        reason="a genuinely different choice artifact",
    )
    with pytest.raises(ValueError, match="different candidates/choices"):
        render_report(comparison, output=tmp_path / "bad.html", decision_dir=wrong, prediction_interval=default)


def test_csv_scope_projection_preserves_checks_and_candidate_evidence(synthetic_problem, tmp_path):
    import csv
    import json

    from ml_platform_symbolic.reporting import export_output_data

    _, _, eq = outputs(tmp_path)
    study = create_study({"problem": synthetic_problem, "engineering_tolerance": {"value": 1.0, "unit": canonical_unit(synthetic_problem["data"]["units"][synthetic_problem["data"]["target_column"]])},
                          "sources": [{"manual": {"id": "point", "equation": eq}}]}, run_dir=tmp_path / "scope-study")
    comparison = compare_equations(study, run_dir=tmp_path / "scope-comparison")
    from ml_platform_symbolic.report_data import project_report_view
    from problem_fixtures import report_projection_input

    base = report_projection_input(comparison)
    for number, status in enumerate([None, "unknown", "unsafe", "safe", ["safe", "unknown"]]):
        view = deepcopy(base)
        card = view["candidates"][0]
        checks = [{"name": "a", "status": "fail", "required": False, "method": "finite"},
                  {"name": "b", "status": "unknown", "required": True}, {}]
        card["checks"] = checks
        card["native_check"] = {} if status is None else {"rational_domain_admission":
            {"proof": {"status": status}, "stage": "final", "statuses": {"unsafe": 99}}}
        view = project_report_view(view)
        original = deepcopy(view)
        out = tmp_path / f"scope-output-{number}"
        export_output_data(view, output_dir=out, figures=False)
        assert view == original
        with (out / "tables/constraints.csv").open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames[:3] == ["subject_id", "check_index", "evidence"]
            rows = list(reader)
        assert len(rows) == 3
        for i, row in enumerate(rows):
            assert row["subject_id"] == card["id"] and row["check_index"] == str(i)
            assert json.loads(row["evidence"]) == checks[i]
        assert rows[0]["required"] == "False" and rows[1]["status"] == "unknown"
        assert rows[2]["status"] == rows[2]["required"] == ""
        assert all(row["native_domain_status"] == (status if isinstance(status, str) else "") for row in rows)
        assert all(json.loads(row["native_domain_evidence"]) == card["native_check"] for row in rows)
        with (out / "tables/subjects.csv").open(encoding="utf-8-sig", newline="") as f:
            candidate = next(csv.DictReader(f))
        assert candidate["id"] == card["id"]
        stored = next(subject for subject in read_json(out / "metadata/report.json")["subjects"] if subject["id"] == card["id"])
        assert stored["native_check"] == card["native_check"]
        assert candidate["eligible"] == str(card["eligible"])
