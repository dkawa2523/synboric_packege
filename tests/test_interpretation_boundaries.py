import csv
import json
from copy import deepcopy

import numpy as np
import pandas as pd
from ml_platform_symbolic import (
    assess_audit_support,
    audit_hypotheses,
    choose_hypothesis,
    compare_equations,
    create_study,
    evaluate_equations,
    export_outputs,
    load_prediction,
    render_report,
)
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.ensemble import FormulaEnsemble, weighted_formula_quantiles
from ml_platform_symbolic.equation_evaluation.api import load_study
from ml_platform_symbolic.execution_views import bind_view
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.hypotheses import Prediction, predict_working, save_prediction
from ml_platform_symbolic.question_results import conditional_request, missing_precision, same_question
from problem_fixtures import report_subject_evidence


def test_quantity_identity_does_not_substitute_definition_confidence_or_noise():
    request = conditional_request(
        "plateau",
        confidence_level=0.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": 0.01, "unit": "MPa"},
    )
    same_units = conditional_request(
        "plateau",
        confidence_level=0.95,
        observation_model={"family": "iid_gaussian_known_sigma", "sigma": 10000.0, "unit": "Pa"},
    )
    assert request == same_units
    request = {**request, "definition": {"expression": "plateau"}}
    question = dict(
        candidate_id="law",
        kind="conditional_interval",
        estimand="conditional_model",
        quantity="plateau",
        question_id="plateau",
        unit="MPa",
        coordinate_role=None,
        status="established",
        endpoints=[1.0, 1.01],
        request=request,
    )
    required = {"plateau": dict(unit="MPa", max_width=0.1, request=request)}
    analyses = [{"result": {"method": "replacement_evaluator", "results": [{"id": "law", "questions": [question]}]}}]
    assert not missing_precision(analyses, "law", required)
    for definition, confidence, sigma in [
        ({"prediction_at": {"x": 1}}, 0.95, 0.01),
        ({"expression": "plateau"}, 0.5, 0.01),
        ({"expression": "plateau"}, 0.95, 0.02),
    ]:
        other = deepcopy(question)
        other["request"] = conditional_request(
            "plateau",
            confidence_level=confidence,
            observation_model={"family": "iid_gaussian_known_sigma", "sigma": sigma, "unit": "MPa"},
        ) | {"definition": definition}
        assert not same_question(question, other)
        assert missing_precision([{"result": {"results": [{"id": "law", "questions": [other]}]}}], "law", required)


def test_quantile_roundoff_and_zero_mass_share_saved_execution(tmp_path):
    variables = [dict(id="x0", column="x", unit="1", domain=None)]
    members = [
        dict(candidate_id=str(i), equation=parse_expression(str(y), variables, trainable=False), weight=w)
        for i, (y, w) in enumerate([(0.0, 0.5), (10.0, 0.49999999999)])
    ]
    record = bind_view(
        dict(
            id="ensemble",
            kind="ensemble",
            members=members,
            native_check={"passed": True, "kind": "constant-expression oracle"},
            target={"column": "y", "unit": "1"},
        ),
        dict(name="weighted_quantile", settings={"q": 0.999999999999}),
    )
    X = np.array([[1.0]])
    before = deepcopy(record)
    expected = FormulaEnsemble({"variables": variables, "target": record["target"]}, members, {}).structural_quantiles(
        pd.DataFrame({"x": [1.0]}), [0.999999999999]
    )[:, 0]
    np.testing.assert_array_equal(expected, [10.0])
    np.testing.assert_array_equal(predict_working(record, X, variables)[0], expected)
    path = save_prediction(tmp_path / "prediction.json", Prediction.bind(record, {"variables": variables, "target": record["target"], "feature_ranges": [[0, 2]]}, {}))
    np.testing.assert_array_equal(load_prediction(path).predict(pd.DataFrame({"x": [1.0]})), expected)
    assert record == before
    np.testing.assert_array_equal(
        weighted_formula_quantiles(np.array([[-100.0, 0.0, 10.0]]), [0, 0.5, 0.5], [0, 1]), [[0.0, 10.0]]
    )


def test_report_binds_actual_selected_id_and_stored_final_without_predicting(synthetic_problem, tmp_path, monkeypatch):
    synthetic_problem = deepcopy(synthetic_problem)
    synthetic_problem["data"]["units"]["y"] = "mm"
    study = create_study(
        dict(
            problem=synthetic_problem,
            engineering_tolerance={"value": 0.01, "unit": "m"},
            sources=[
                {
                    "manual": dict(
                        id="good",
                        expression="a*x*x+b",
                        parameters={
                            "a": dict(value=0.002, unit="m", trainable=False),
                            "b": dict(value=0.0012, unit="m", trainable=False),
                        },
                    )
                },
                {"manual": dict(id="bad", expression="0")},
            ],
        ),
        run_dir=tmp_path / "study",
    )
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=[r["id"] for r in load_study(study)[1]])
    choice = choose_hypothesis(
        comparison, run_dir=tmp_path / "choice", candidate_id="good@manual", reason="Technical fixture only"
    )
    audit = audit_hypotheses(study, choice, run_dir=tmp_path / "audit")
    support = assess_audit_support(audit, choice, run_dir=tmp_path / "support")
    from ml_platform_symbolic import hypotheses
    from ml_platform_symbolic.equation_evaluation.backends import interpretation

    # Load the analysis owner before patching rendering boundaries; do not
    # cache the temporary sentinel in another module through a lazy import.
    assert interpretation.evaluate_prediction is hypotheses.evaluate_prediction

    monkeypatch.setattr(
        hypotheses, "evaluate_prediction", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("renderer must not predict"))
    )
    report = render_report(
        comparison,
        output=tmp_path / "report.html",
        decision_dir=choice,
        audit_dir=support,
        show_ids=["bad@manual"],
    )
    from ml_platform_symbolic.report_data import build_report_view

    view = build_report_view(comparison, decision_dir=choice, audit_dir=support, show_ids=["bad@manual"])
    assert "good@manual" in view["display_ids"]
    assert view["audit"]["rows"]["good@manual"]["prediction_support"]["established"] is True
    chosen = next(c for c in view["subjects"] if c["id"] == "good@manual")
    chosen_evidence = report_subject_evidence(view, chosen["id"])
    np.testing.assert_allclose(view["audit"]["rows"][chosen["id"]]["target_metrics"]["rmse"], 0.2)
    np.testing.assert_allclose(chosen_evidence["final"]["target_metrics"]["rmse"], 0.2)
    np.testing.assert_allclose(chosen_evidence["selection"]["rmse"], 0.2)
    np.testing.assert_allclose(chosen_evidence["final"]["prediction_support"]["observed_rmse"], 0.2)
    np.testing.assert_allclose(chosen_evidence["final"]["prediction_support"]["criteria"]["rmse_max"], 10)
    assert view["audit"]["unit"] == "mm"
    assert len(view["subjects"]) == 2 and report.exists()


def test_interpretation_keeps_representation_dependent_parts_separate_from_total(synthetic_problem, tmp_path):
    parameters = {name: dict(value=v, unit="1", trainable=True) for name, v in [("a", 2.0), ("b", 3.0)]}
    study = create_study(
        dict(
            problem=synthetic_problem,
            sources=[
                {"manual": dict(id="expanded", expression="a*x+b*x", parameters=parameters)},
                {"manual": dict(id="factored", expression="(a+b)*x", parameters=parameters)},
                {"manual": dict(id="poor", expression="0")},
            ],
        ),
        run_dir=tmp_path / "study",
    )
    result = evaluate_equations(study, {'kind': 'interpretation', 'paths': [dict(id="x", at={"x": 1.0}, direction={"x": 1.0}, steps=[-0.1, 0, 0.1], path_unit="1")], 'max_wall_seconds': 30}, run_dir=tmp_path / "analysis")
    from ml_platform_symbolic.data import read_json

    data = read_json(result / "result.json")
    assert data["outcome"] == "ok", data
    left, right, poor = data["results"]
    assert len(left["terms"]) == 2 and len(right["terms"]) == 1
    np.testing.assert_allclose(left["paths"][0]["prediction"], right["paths"][0]["prediction"])
    assert left["term_sum_check"]["max_roundoff_difference"] < 1e-12
    assert "Whole nested expression" in right["decomposition_scope"]
    assert len(load_study(study)[1]) == 3
    assert poor["paths"][0]["prediction"] == [0.0, 0.0, 0.0]
    geometry = left["paths"][0]["reference_geometry"]
    assert geometry == poor["paths"][0]["reference_geometry"]
    assert geometry["data_role"] == "train" and geometry["n_reference_rows"] == 36
    assert geometry["status"] == "computed"
    comparison = compare_equations(
        study, run_dir=tmp_path / "comparison", evaluations=[result], pair_ids=[left["id"], right["id"]]
    )
    paired = read_json(comparison / "comparison.json")["analysis_comparisons"]
    assert len(paired) == 1 and paired[0]["maximum_difference"] == 0
    assert "poor@manual" not in (paired[0]["left"], paired[0]["right"])

    from ml_platform_symbolic.report_data import build_report_view

    supplement = compare_equations(study, run_dir=tmp_path / "supplement", pair_ids=[r["id"] for r in load_study(study)[1]])
    view = build_report_view(comparison, supplemental_comparison=supplement)
    assert all(report_subject_evidence(view, c["id"])["interpretations"] for c in view["subjects"])
    assert all(report_subject_evidence(view, c["id"])["interpretations"][0]["paths"][0]["reference_geometry"] == geometry for c in view["subjects"])
    assert len(view["analysis_comparisons"]) == 1
    assert len(view["pairs"]) == 3  # Supplemental stored pairs remain visible too.


def test_nested_formula_conditions_survive_saved_comparison_and_text_export(synthetic_problem, tmp_path):
    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    frame["x"] = np.arange(len(frame))
    frame.to_csv(synthetic_problem["data"]["local_path"], index=False)
    synthetic_problem['requirements']['allowed_operators'] = ["add", "sub", "mul", "div", "log"]
    study = create_study(
        dict(problem=synthetic_problem, sources=[
            {"manual": dict(
                id="nested", expression="(1/(1/(x-40)) + log(x+100)) + 2/a",
                parameters={"a": {"value": 2.0, "trainable": True, "bounds": [-5, 5], "unit": "1"}},
            )},
            {"manual": {"id": "other", "expression": "2*x"}},
        ]),
        run_dir=tmp_path / "study",
    )
    selected = "nested@manual"
    result = evaluate_equations(study, {'kind': 'interpretation', 'ids': [selected]}, run_dir=tmp_path / "analysis")
    data = read_json(result / "result.json")
    assert data["outcome"] == "ok", data["results"][0].get("reason")
    readout, = data["results"]
    assert readout["id"] == selected and not readout["paths"] and "reference" not in readout
    assert readout["structure"]
    conditions = {tuple(item["operator_path"]): item for item in readout["conditions"]}
    assert len(conditions) == 4
    inner, outer = conditions[(0, 0, 1)], conditions[(0, 0)]
    hole = inner["sample"]["selection"]
    assert hole["n_operand_finite"] == 12 and hole["n_guard_pass"] == hole["n_prediction_valid"] == 11
    assert hole["nearest_boundary"] == {"sample_id": "r40", "value": 0.0, "distance": 0.0}
    assert hole["guard_violation_sample_id"] == "r40"
    assert outer["sample"]["selection"]["nonfinite_operand_sample_id"] == "r40"
    assert conditions[(0, 1)]["operator"] == "log" and conditions[(0, 1)]["relation"] == "open"
    assert conditions[(1,)]["dependency"] == "free coefficients"
    assert conditions[(1,)]["free_parameters"] == ["a"]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[result], pair_ids=[r["id"] for r in load_study(study)[1]])
    output = export_outputs(
        comparison, output_dir=tmp_path / "output", figures=False, show_ids=[selected],
    )
    saved = read_json(output / "metadata/report.json")
    assert report_subject_evidence(saved, saved["subjects"][0]["id"])["interpretations"][0]["conditions"] == readout["conditions"]
    with (output / "tables/domain_conditions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(readout["conditions"]) and {row["subject_id"] for row in rows} == {selected}
    stored_conditions = {tuple(json.loads(row["operator_path"])): row for row in rows}
    for path, source in conditions.items():
        assert json.loads(stored_conditions[path]["sample"]) == source["sample"]
    assert json.loads(stored_conditions[(0, 0, 1)]["sample"])["selection"]["nearest_boundary"] == hole["nearest_boundary"]
    text = (output / "metadata/domain_conditions.txt").read_text(encoding="utf-8")
    assert "nearest_boundary" in text and "r40" in text


def test_conditions_keep_open_closed_bounds_and_frozen_input_operand_without_target_offset():
    from ml_platform_symbolic.coordinates import source_equation
    from ml_platform_symbolic.equation_evaluation.backends.interpretation import _conditions
    from ml_platform_symbolic.equation_output import condition_text
    from ml_platform_symbolic.expressions import evaluate

    variables = [{"id": "x0", "column": "fraction", "unit": "1"}]
    X = np.array([[0.2], [0.5], [0.8]])
    arrays = {f"{partition}_{field}": value for partition in ("train", "selection")
              for field, value in (("X", X), ("ids", np.array(["a", "b", "c"])))}
    arrays.update({f"c0_{partition}_valid": np.ones(3, dtype=bool) for partition in ("train", "selection")})
    schema = {"variables": variables, "target": {"column": "temperature", "unit": "K"},
              "unit_coordinates": {"columns": {
                  "fraction": {"scale": .01, "offset": 0., "source_unit": "pct", "problem_unit": "1"},
                  "temperature": {"scale": 1., "offset": 273.15, "source_unit": "degC", "problem_unit": "K"},
              }}}
    for function, sign in (("asin", "<="), ("atanh", "<")):
        equation = parse_expression(f"{function}(x0)", variables, trainable=False)
        item, = _conditions(equation, 0, variables, arrays, schema)
        assert item["condition_text"] == f"-1.0 {sign} (fraction_work) {sign} 1.0"
        assert item["source_condition_text"] == f"-1.0 {sign} (0.01 * fraction) {sign} 1.0"
        assert "273.15" not in item["source_formula"]
        assert condition_text(item, source=True) == item["source_condition_text"]
    operand = parse_expression("x0", variables, trainable=False)
    source, source_variables = source_equation(operand, schema, residual=True)
    source_X = np.column_stack((100 * X[:, 0], np.zeros(len(X))))
    assert evaluate(operand, X, variables).tobytes() == evaluate(source, source_X, source_variables).tobytes()


def test_affine_temperature_guard_renders_its_input_origin_once():
    from ml_platform_symbolic.equation_evaluation.backends.interpretation import _conditions

    variables = [{"id": "x0", "column": "temperature", "unit": "K"}]
    X = np.array([[273.15], [300.0]])
    arrays = {f"{partition}_{field}": value for partition in ("train", "selection")
              for field, value in (("X", X), ("ids", np.array(["a", "b"])))}
    arrays.update({f"c0_{partition}_valid": np.ones(2, dtype=bool) for partition in ("train", "selection")})
    schema = {"variables": variables, "target": {"column": "root_temperature", "unit": "K^(1/2)"},
              "unit_coordinates": {"columns": {"temperature": {
                  "scale": 1., "offset": 273.15, "source_unit": "degC", "problem_unit": "K",
              }}}}
    equation = parse_expression("sqrt(x0)", variables, trainable=False)
    item, = _conditions(equation, 0, variables, arrays, schema)
    assert item["source_condition_text"] == "0.0 <= (temperature + 273.15)"
    assert item["formula"] == "temperature_work" and item["unit"] == "K"


def test_frozen_rational_interval_keeps_public_units_and_fixed_input_scope(synthetic_problem, tmp_path):
    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    frame["z"] = 1.5
    frame.to_csv(synthetic_problem["data"]["local_path"], index=False)
    synthetic_problem["data"].update(
        feature_columns=["x", "z"], units={"x": "cm", "z": "1", "y": "m"},
    )
    synthetic_problem["domain"] = {"kind": "box", "bounds": [[0, 4], [1, 2]]}
    synthetic_problem['requirements']['allowed_operators'] = ["add", "sub", "mul", "div"]
    study = create_study({
        "problem": synthetic_problem,
        "sources": [
            {"manual": {"id": "safe", "expression": "x/(z+1)"}},
            {"manual": {"id": "hole", "expression": "x*(x-a*z)/(x-a*z)",
                        "parameters": {"a": {"value": 0.02, "unit": "m", "trainable": False}}}},
        ],
    }, run_dir=tmp_path / "study")
    options = {"rational_interval": {
        "column": "x", "unit": "cm", "interval": [1, 4], "at": {"z": 2}, "monotonicity": "nondecreasing",
    }}
    evidence = evaluate_equations(study, {'kind': 'interpretation', **options}, run_dir=tmp_path / "evidence")
    readout = read_json(evidence / "result.json")
    assert readout["outcome"] == "ok", [row.get("reason", row) for row in readout["results"]]
    safe, hole = [result["rational_interval"][0] for result in readout["results"]]
    assert safe["status"] == "safe" and safe["monotonicity"]["status"] == "proven"
    assert safe["request"] == options["rational_interval"] and safe["fixed_input_units"] == {"z": "1"}
    assert hole["status"] == "unsafe" and hole["witness"]["zero_set"]["kind"] == "endpoint"
    assert hole["witness"]["zero_set"]["endpoint"] == "upper"
    assert hole["monotonicity"]["status"] == "unavailable"
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[evidence], pair_ids=[r["id"] for r in load_study(study)[1]])
    output = export_outputs(
        comparison, output_dir=tmp_path / "output", figures=False, show_ids=["safe@manual", "hole@manual"],
    )
    saved = read_json(output / "metadata/report.json")
    assert report_subject_evidence(saved, saved["subjects"][1]["id"])["interpretations"][0]["rational_interval"] == [hole]
    assert "unsafe" in (output / "metadata/domain_intervals.txt").read_text(encoding="utf-8")
    with (output / "tables/domain_intervals.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["status"] for row in rows} == {"safe", "unsafe"}
    methods = {card["id"]: card["method"] for card in saved["subjects"]}
    assert all(row["method"] == methods[row["subject_id"]] for row in rows)
    assert {row["proof_method"] for row in rows} == {safe["method"], hole["method"]}

    options["rational_interval"]["at"]["z"] = 3
    out = evaluate_equations(study, {'kind': 'interpretation', **options}, run_dir=tmp_path / "outside")
    assert {item["rational_interval"][0]["status"] for item in read_json(out / "result.json")["results"]} == {"out_of_scope"}


def test_input_distance_separates_joint_design_marginal_range_and_constant_columns():
    from ml_platform_symbolic.equation_evaluation.backends.interpretation import input_reference_geometry

    x = np.linspace(0, 1, 5)
    reference = np.column_stack([x, x, np.full(len(x), 4)])
    points = np.array([[0.25, 0.25, 4], [0.25, 0.75, 4], [1.5, 1.5, 5]])
    evidence = input_reference_geometry(np.repeat(reference, 3, axis=0), points, ["x", "z", "fixed"])
    assert evidence["outside_marginal_range"] == [False, False, True]
    assert evidence["constant_feature_changed"] == [False, False, True]
    np.testing.assert_allclose(evidence["nearest_distance"], [0, np.sqrt(0.125), np.sqrt(0.5)])
    assert evidence["n_reference_rows"] == 15 and evidence["n_distinct_designs"] == 5
    assert evidence["reference_neighbor_spacing"] == input_reference_geometry(
        reference, points, ["x", "z", "fixed"]
    )["reference_neighbor_spacing"]
    # Independent affine unit conversions do not alter normalized varying-column distances.
    scale, offset = np.array([1000, 0.001, -2]), np.array([273.15, 0, 20])
    converted = input_reference_geometry(reference * scale + offset, points * scale + offset, ["x", "z", "fixed"])
    np.testing.assert_allclose(converted["nearest_distance"], evidence["nearest_distance"])
    constant = input_reference_geometry(np.array([[4], [4]]), np.array([[4], [5]]), ["fixed"])
    assert constant["nearest_distance"] == [0, 0] and constant["constant_feature_changed"] == [False, True]
    assert constant["reference_neighbor_spacing"] is None
    unresolved = input_reference_geometry(np.array([[0.0], [1e-300], [1e300]]), np.array([[0.0]]), ["x"])
    assert unresolved["status"] == "unavailable"


def test_observation_distances_align_selection_and_both_audits(synthetic_problem, tmp_path):
    from ml_platform_symbolic import audit_hypotheses, choose_hypothesis
    from ml_platform_symbolic.data import write_json

    data = synthetic_problem["data"]
    frame = pd.read_csv(data["local_path"])
    frame["x"] = frame["z"] = np.tile([0, 25, 50, 75, 100], 12)
    frame["w"] = 5
    frame.loc[[36, 37, 48], ["x", "z"]] = [[25, 25], [25, 75], [25, 75]]
    frame.loc[38, "w"] = 6
    frame.to_csv(data["local_path"], index=False)
    data.update(
        feature_columns=["x", "z", "w"], units={"x": "cm", "z": "cm", "w": "1", "y": "m"},
        domain={"x": [0, 100], "z": [0, 100]},
    )
    synthetic_problem["input_map"] = {
        "kind": "affine_chart", "source_units": {"x": "m", "z": "m", "w": "1"},
        "target_columns": ["u", "v", "w"], "target_units": {"u": "m", "v": "m", "w": "1"},
        "forward": {"matrix": [[1, 1, 0], [1, -1, 0], [0, 0, 1]], "offset": [0, 0, 0]},
        "inverse": {"matrix": [[.5, .5, 0], [.5, -.5, 0], [0, 0, 1]], "offset": [0, 0, 0]},
    }
    study = create_study({
        "problem": synthetic_problem, "input_distance": True,
        "sources": [{"manual": {"id": column, "expression": column}} for column in ("u", "v")],
    }, run_dir=tmp_path / "study")
    context, _, _, arrays = load_study(study)
    evidence = context["selection_input_distance"]
    assert evidence["n_distinct_designs"] == 5 and evidence["n_reference_rows"] == 36
    assert evidence["input_units"] == {"x": "cm", "z": "cm", "w": "1"}
    assert all(not evidence[key] for key in ("train_recovered_from_chart", "observations_recovered_from_chart"))
    assert evidence["ranges"][0]["max"] == 100
    np.testing.assert_allclose(arrays["selection_input_distance"][:2], [0, np.sqrt(.125)])
    assert arrays["selection_input_distance_outside_marginal_range"][:2].tolist() == [0, 0]
    assert arrays["selection_input_distance_constant_feature_changed"][2] == 1

    ids = ["u@manual", "v@manual"]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=ids)
    decision = choose_hypothesis(comparison, run_dir=tmp_path / "choice", candidate_id=None,
                                 audit_ids=ids, reason="Freeze both supplied hypotheses for input-distance audit")
    external_csv = tmp_path / "external.csv"
    pd.DataFrame({
        "sample_id": ["ex-enabled", "ex-disabled"], "group": ["new", "new"],
        "x": [.25, 2], "z": [.75, .75], "w": [5, 5], "y": [1, 1],
    }).to_csv(external_csv, index=False)
    external_request = write_json(tmp_path / "external.json", {
        "table": external_csv.name, "source": "New test design", "units": {"x": "m", "z": "m", "w": "1", "y": "m"},
    })
    for partition, request, row_id in (("Final", None, "r48"), ("External", external_request, "ex-enabled")):
        audit = audit_hypotheses(
            study, decision, run_dir=tmp_path / partition, external=request,
        )
        output = export_outputs(comparison, output_dir=tmp_path / f"output-{partition}", figures=False,
                                decision_dir=decision, audit_dir=audit, show_ids=ids)
        with (output / "tables/input_reference_distance.csv").open(encoding="utf-8", newline="") as stream:
            rows = {(row["partition"], row["sample_id"]): row for row in csv.DictReader(stream)}
        assert float(rows[partition, row_id]["input_distance"]) == np.sqrt(.125)
        assert rows[partition, row_id]["group"]
        if partition == "External":
            excluded = rows[partition, "ex-disabled"]
            assert excluded["input_distance"] == "" and excluded["input_distance_status"] == "invalid_inputs"
            assert excluded["outside_train_marginal_range"] == ""
        with (output / "tables/observation_pair_points.csv").open(encoding="utf-8", newline="") as stream:
            pair_rows = {row["sample_id"]: row for row in csv.DictReader(stream)}
        assert float(pair_rows["r37"]["input_distance"]) == float(rows["Selection", "r37"]["input_distance"])
        assert pair_rows["r37"]["outside_train_marginal_range"] == "False"


def test_observation_distance_retains_unrepresentable_and_empty_rows():
    from ml_platform_symbolic.equation_evaluation.numerical import save_input_distance

    schema = {"variables": [{"id": "x", "column": "x", "unit": "m"}],
              "unit_coordinates": {"columns": {"x": {
                  "scale": .001, "offset": 0, "source_unit": "mm", "problem_unit": "m",
              }}}}
    reference = {"train_X": np.array([[0.0], [1.0], [1.0]])}
    arrays = {}
    evidence = save_input_distance(schema, reference, arrays, np.array([[.5], [1e306], [np.nan]]))
    assert evidence["status_counts"] == {"computed": 1, "invalid_inputs": 1, "public_input_unrepresentable": 1}
    assert arrays["input_distance"][0] == .5 and np.isnan(arrays["input_distance"][1:]).all()
    assert evidence["n_distinct_designs"] == 2 and evidence["n_reference_rows"] == 3
    empty = save_input_distance(schema, reference, {}, np.empty((0, 1)))
    assert empty["n_rows"] == 0 and empty["max_nearest_distance"] is None
    constant = save_input_distance(schema, {"train_X": np.array([[1.0], [1.0]])}, arrays, np.array([[2.0]]))
    assert constant["reference_neighbor_spacing"] is None and arrays["input_distance"].tolist() == [0]
    assert arrays["input_distance_constant_feature_changed"].tolist() == [1]
    temperature = {"variables": [{"id": "t", "column": "t", "unit": "K", "coordinate_role": "value"}],
                   "unit_coordinates": {"columns": {"t": {
                       "scale": 1, "offset": 273.15, "source_unit": "degC", "problem_unit": "K",
                   }}}}
    collapsed = save_input_distance(temperature, {"train_X": np.array([[0.0], [1e-15]])}, arrays, np.array([[0.0]]))
    assert collapsed["status_counts"] == {"reference_unavailable": 1} and np.isnan(arrays["input_distance"][0])
    rounded = save_input_distance(temperature, {"train_X": np.array([[0.0], [1.0]])}, arrays, np.array([[1e-15]]))
    assert rounded["status_counts"] == {"distance_unavailable": 1} and rounded["max_nearest_distance"] is None


def test_whole_output_and_additive_parts_use_generic_coordinate_roles(synthetic_config, tmp_path, monkeypatch):
    from ml_platform_symbolic.config import _resolve_config as resolve_config
    from ml_platform_symbolic.data import load_prepared, prepare, read_json
    from ml_platform_symbolic.equation_evaluation.backends.interpretation import _term_values
    from ml_platform_symbolic.units import ATOMS, ZERO, Unit

    monkeypatch.setitem(ATOMS, "sensor_readout", Unit(ZERO, scale=3.0, offset=-7.0))
    cfg = deepcopy(synthetic_config)
    cfg["data"]["units"] = {"x": "1", "y": "sensor_readout"}
    cfg["data"]["coordinate_roles"] = {"y": "value"}
    refs = prepare(resolve_config(cfg), tmp_path / "prepare")
    context = read_json(refs["run"])
    X, _, ids = load_prepared(refs, context, "selection")
    schema = {k: context[k] for k in ("variables", "target", "unit_coordinates")}
    arrays = {"selection_X": X, "selection_ids": ids}
    terms = []
    for expression in ("15*x0-7", "(15*x0-7)*1"):
        equation = parse_expression(expression, context["variables"], trainable=False)
        record = Prediction.bind(dict(id="parts", kind="explicit", equation=equation, target=context["target"]), schema).record
        values, _, _ = _term_values(equation, record, context, arrays, schema, np.array([[1.0]]))
        terms.append(values)
    assert len(terms[0]) == 2 and len(terms[1]) == 1
    # Both syntactic decompositions retain working values; public offset is not
    # assigned to every summand. The whole public prediction would be (8+7)/3=5.
    assert terms[1][0]["reference_value"] == 8.0
    assert sum(v["reference_value"] for v in terms[0]) == 8.0
    assert all(v["coordinates"] == "working" for group in terms for v in group)

    restricted = Prediction.bind(
        dict(id="restricted", kind="explicit", equation=equation, target={**context["target"], "domain": [100, 200]}), schema,
    ).record
    values, _, _ = _term_values(equation, restricted, context, arrays, schema, np.array([[1.0]]))
    assert values[0]["reference_value"] == 8.0  # Operand diagnostics remain available.
    assert values[0]["reference_valid"] is True
    assert values[0]["n_valid"] == len(X)
    assert values[0]["reference_whole_prediction_valid"] is False
    assert values[0]["reference_comparison_valid"] is False
    assert not any(values[0]["comparison_valid"])  # Finite operands do not override the saved relation domain.


def test_interpretation_withholds_confirmed_failures_not_pending_parameter_audits(synthetic_problem, tmp_path):
    from ml_platform_symbolic.equation_evaluation.backends.interpretation import run

    study = create_study(
        dict(problem=synthetic_problem, sources=[{"manual": {"id": "law", "expression": "2*x*x+1"}}]),
        run_dir=tmp_path / "study",
    )
    context, records, rows, arrays = load_study(study)
    original = deepcopy(records)
    options = {"paths": [dict(id="observed", at={"x": 1}, direction={"x": 1}, steps=[0, 0.1], path_unit="1")]}
    baseline = run(context, records, rows, arrays, tmp_path, options)["results"][0]
    assert baseline["outcome"] == "ok" and baseline["terms"] and baseline["paths"]
    for required_failure, native_failure in [(True, False), (False, True)]:
        candidate, evidence = deepcopy(records), deepcopy(rows)
        if required_failure:
            evidence[0].update(requirements_eligible=False, requirement_failures=["units:fail"])
        if native_failure:
            candidate[0]["native_check"]["passed"] = False
        result = run(context, candidate, evidence, arrays, tmp_path, options)["results"][0]
        assert result["outcome"] == "unavailable"
        assert not result["terms"] and not result["paths"]
        assert result["structure"]  # Raw AST structure is descriptive, not valid response evidence.
        assert "prerequisite failure" in result["reason"]
    # Neither low predictive accuracy nor an unfinished coefficient audit alone
    # invalidates already-supported mathematical/response evidence.
    pending = deepcopy(rows)
    pending[0].update(eligible=False, reason="parameter provenance audit pending")
    result = run(context, records, pending, arrays, tmp_path, options)["results"][0]
    assert result["outcome"] == "ok" and result["paths"] == baseline["paths"]
    assert "does not establish" in result["identifiability"]
    assert records == original
