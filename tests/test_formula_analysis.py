"""Public formula analyses retain domains, coefficients and frozen execution."""

import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.data import read_json, write_json
from ml_platform_symbolic.expressions import inspect_equation
from ml_platform_symbolic.formula import analyze_formula, bind_formula, read_formula_analysis, read_formula_request
from ml_platform_symbolic.hypotheses import load_prediction
from ml_platform_symbolic.hypothesis_storage import unpack_hypotheses


def plan(expression, parameters=None, **options):
    return {"id": "law", "expression": expression, "parameters": parameters or {},
            "schema": {"variables": [{"id": "x0", "column": "x", "unit": "1", "domain": None}],
                       "target": {"column": "y", "unit": "1", "domain": None}}, "options": options}


def path(steps):
    return {"id": "response", "at": {"x": 0}, "direction": {"x": 1}, "steps": steps,
            "path_unit": "1", "derivative_step": 0.001}


def test_formula_file_preserves_distinct_decimal_path_points_at_comparison_boundary(tmp_path):
    right = write_json(tmp_path / "right.json", plan("1"))
    source = plan("1", paths=[{**path([0, -2e-18]), "at": {"x": .3}}],
                  compare=[{"source": str(right), "domain": {"x": [.3, 1]},
                            "tolerance": {"absolute": 0, "relative": 0, "unit": "1"}}])
    request = tmp_path / "plan.json"
    request.write_text(json.dumps(source).replace("0.3", "0.300000000000000001"), encoding="utf-8")
    analysis = analyze_formula(request, run_dir=tmp_path / "comparison")
    _, result = read_formula_analysis(analysis)
    [comparison] = result["equivalence"][0]["sampled_comparisons"]
    assert result["paths"][0]["source_points"] == [[.3], [.3]]
    assert comparison["comparison_domain_valid"] == [True, False]
    assert comparison["numerical_agreement"]["within_tolerance"] == [True, None]


def test_unvalued_declaration_and_strict_bind_are_separate(tmp_path):
    source = plan("a*x+b", {"a": {"role": "free", "unit": "1", "bounds": [0, 3]},
                             "b": {"role": "shared", "tied_to": "a", "unit": "1"}}, forms=["factor"])
    run = analyze_formula(source, run_dir=tmp_path / "symbolic")
    declaration, result = read_formula_analysis(run)
    assert result["missing_parameters"] == ["a", "b"] and "prediction" not in result
    assert "value" not in declaration["equation"]["parameters"]["a"]
    with pytest.raises(ValueError, match="parameter|Parameter|coefficient|Coefficient"):
        inspect_equation(declaration["equation"], declaration["schema"]["variables"])
    with pytest.raises(ValueError, match="Missing coefficient"):
        bind_formula(run, {}, run_dir=tmp_path / "missing")
    with pytest.raises(ValueError, match="bounds"):
        bind_formula(run, {"a": 4}, run_dir=tmp_path / "outside")
    bound = bind_formula(run, {"a": 2}, run_dir=tmp_path / "bound")
    saved = load_prediction(bound / "prediction.json")
    values, valid = saved.evaluate_working(np.array([[0.], [2.]]))
    np.testing.assert_array_equal(values, [2, 6])
    assert valid.all()
    _, binding = read_formula_analysis(bound)
    assert binding["bound_equation"]["parameters"]["b"]["value"] == 2
    with pytest.raises(ValueError, match="valued"):
        bind_formula(saved, {"a": 1}, run_dir=tmp_path / "overwrite")


def test_cancelled_hole_survives_executable_form_and_saved_parts(tmp_path):
    run = analyze_formula(plan("(x*x-1)/(x-1)", forms=["cancel"], paths=[path([0, 1, 2])]), run_dir=tmp_path / "cancel")
    _, result = read_formula_analysis(run)
    derived = result["transformations"][0]
    assert derived["outcome"] == "ok"
    saved = load_prediction(run / derived["prediction"])
    values, valid = saved.evaluate_working(np.array([[0.], [1.], [2.]]))
    assert valid.tolist() == [True, False, True]
    np.testing.assert_allclose(values[[0, 2]], [1, 3])
    assert derived["paths"][0]["valid"] == [True, False, True]
    assert derived["equation"]["guards"]
    assert result["parts"][0]["id"] != result["parts"][1]["id"]
    assert result["paths"][0]["term_sum_check"] is None
    assert [term["role"] for term in result["paths"][0]["terms"]] == ["numerator", "denominator"]


def test_real_algebra_and_float_stability_are_distinct(tmp_path):
    run = analyze_formula(plan("(10000000000000000+x)-10000000000000000", forms=["expand"],
                               paths=[path([1])], stability={"precision": 80}), run_dir=tmp_path / "float")
    _, result = read_formula_analysis(run)
    assert result["paths"][0]["prediction"] == [0.]
    assert result["transformations"][0]["paths"][0]["prediction"] == [1.]
    assert result["stability"][0]["reference"] == ["1.0"]
    assert result["stability"][0]["signed_error"] == ["-1.0"]


def test_reparameterized_execution_keeps_original_feasible_coordinates(tmp_path):
    params = {name: {"role": "free", "unit": "1", "value": value, "bounds": [1, 2]}
              for name, value in {"a": 2, "b": 1, "c": 2}.items()}
    request = {"definitions": {"Q": "a/c", "K": "c/b"}, "expression": "Q*K*x/(1+K*x)"}
    run = analyze_formula(plan("a*x/(b+c*x)", params, reparameterize=request, paths=[path([0, 1, 2])]),
                          run_dir=tmp_path / "map")
    _, result = read_formula_analysis(run)
    transformed = result["transformations"][0]
    assert transformed["outcome"] == "ok"
    assert transformed["domain_preservation"]["status"] == "proved"
    assert set(transformed["equation"]["parameters"]) == {"a", "b", "c"}
    assert all(p["bounds"] == [1, 2] for p in transformed["equation"]["parameters"].values())
    np.testing.assert_allclose(result["paths"][0]["prediction"], transformed["paths"][0]["prediction"])
    # The original denominator hole remains even though the new expression
    # introduced two other denominators with nonzero declared bounds.
    original = load_prediction(run / result["prediction"])
    derivative = load_prediction(run / transformed["prediction"])
    points = np.array([[-.5], [.5]])
    assert original.evaluate_working(points)[1].tolist() == derivative.evaluate_working(points)[1].tolist() == [False, True]
    from ml_platform_symbolic.reporting import load_report_view

    view = load_report_view(run)
    [answer] = next(table["rows"] for section in view["sections"] for table in section["tables"] if table["id"].endswith("_transformations"))
    assert answer["kind"] == "reparameterize" and answer["source_subject_id"] == "law"
    assert answer["subject_role"] == "保存された派生式" and "v0" not in answer["equation"] and "p0" not in answer["equation"]


@pytest.mark.parametrize("point", [0., .5])
def test_reparameterization_cannot_exclude_a_member_of_the_original_family(tmp_path, point):
    source = plan("x+a", {"a": {"role": "free", "unit": "1", "bounds": [-1, 1], "value": point}},
                  reparameterize={"definitions": {"r": "1/a"}, "expression": "((x+a)+r)-r"},
                  paths=[path([-1, 0, 1])])
    run = analyze_formula(source, run_dir=tmp_path / "mapped")
    _, result = read_formula_analysis(run)
    assert result["paths"][0]["valid"] == [True, True, True]
    [answer] = result["transformations"]
    assert answer["outcome"] == "unavailable" and "prediction" not in answer and "formula" not in answer
    assert not (run / "derived").exists()
    evidence = answer["domain_preservation"]
    assert evidence["status"] == "refuted"
    witness = evidence["counterexample"]
    assert witness["violated_guard"]["expression"] == {"param": "a"}
    [coefficient] = witness["bindings"]["coefficients"]["left"]
    assert coefficient["value_exact"] == "0"
    assert witness["bindings"]["feasibility"]["original_guards"] == {"left": "satisfied"}
    from ml_platform_symbolic.reporting import export_outputs, load_report_view

    output = export_outputs(run, output_dir=tmp_path / "output", figures=False, include_html=False)
    view = load_report_view(output)
    [row] = next(table["rows"] for section in view["sections"] for table in section["tables"] if table["id"].endswith("_transformations"))
    assert row["domain_preservation"] == evidence
    assert row["domain_preservation_display"] == "元の有効点を除く反例あり"


def test_reparameterization_reuses_a_stronger_original_interval_guard(tmp_path):
    source = plan("log(x)", reparameterize={"definitions": {"r": "sqrt(x)"}, "expression": "(log(x)+r)-r"},
                  paths=[path([-1, 0, 1, 4])])
    run = analyze_formula(source, run_dir=tmp_path / "mapped")
    _, result = read_formula_analysis(run)
    [answer] = result["transformations"]
    assert answer["domain_preservation"]["status"] == "proved"
    assert result["paths"][0]["valid"] == answer["paths"][0]["valid"] == [False, False, True, True]


def test_boundaries_distinguish_limit_hole_and_closed_interval_evidence(tmp_path):
    run = analyze_formula(plan("(x*x-1)/(x-1)", boundaries=[
        {"kind": "limit", "variable": "x", "point": 1},
        {"kind": "extrema", "variable": "x", "interval": [0, 2]},
        {"kind": "integral", "variable": "x", "interval": [0, 2]},
        {"kind": "integral", "variable": "x", "interval": [2, 3]},
    ]), run_dir=tmp_path / "boundaries")
    _, result = read_formula_analysis(run)
    assert result["boundaries"][0]["expression"] == "2"
    assert [b["outcome"] for b in result["boundaries"]] == ["ok", "unavailable", "unavailable", "ok"]
    assert result["boundaries"][3]["expression"] == "7/2"


def test_exact_temperature_properties_and_root_use_the_declared_zero(tmp_path):
    source = plan("x", properties=[
        {"kind": "sign", "relation": "nonpositive", "domain": {"x": [32, 32]}},
        {"kind": "range", "at": {"x": 32}, "bounds": [{"value": 32, "unit": "degF"}, {"value": 0, "unit": "degC"}]},
        {"kind": "sign", "relation": "positive", "at": {"x": 32}},
    ], boundaries=[
        {"kind": "roots", "variable": "x", "interval": [31, 33], "value": {"value": 32, "unit": "degF"}},
    ])
    source["schema"]["variables"][0].update(unit="K", coordinate_role="value")
    source["schema"]["target"].update(unit="K", coordinate_role="value")
    source["schema"]["public_units"] = {"x": "degF", "y": "degC"}
    run = analyze_formula(source, run_dir=tmp_path / "freezing-point")
    _, result = read_formula_analysis(run)
    assert [row["status"] for row in result["properties"]] == ["proved", "proved", "refuted"]
    assert result["properties"][2]["counterexample"]["value_exact"] == "0"
    assert result["properties"][2]["counterexample"]["bindings"]["values"]["left"]["working_exact"] == "5463/20"
    [roots] = result["boundaries"]
    assert roots["expression"] == "{32}"
    assert roots["threshold_public_exact"] == "0"
    values, valid = load_prediction(run / "prediction.json").evaluate(pd.DataFrame({"x": [32.0]}))
    np.testing.assert_array_equal(values, [0])
    assert valid.tolist() == [True]


def test_formula_only_unit_declaration_is_available_to_proofs_and_saved_prediction(tmp_path):
    source = plan("x", properties=[{"kind": "range", "at": {"x": 2},
        "bounds": [{"value": 2, "unit": "benchspan"}, {"value": 0.3, "unit": "m"}]}])
    source["schema"]["variables"][0].update(unit="m", domain=[0, 0.3])
    source["schema"]["target"]["unit"] = "m"
    source["schema"]["public_units"] = {"x": "benchspan"}
    source["schema"]["unit_definitions"] = [
        {"id": "lab:bench_span", "symbols": ["benchspan"], "reference": "m", "multiplier": "3/20",
         "source": "Fixed calibration dimension of the reference fixture"},
    ]
    run = analyze_formula(source, run_dir=tmp_path / "declared-unit")
    declaration, result = read_formula_analysis(run)
    assert result["properties"][0]["status"] == "proved"
    frozen = declaration["schema"]["unit_coordinates"]["unit_definitions"]["benchspan"]
    assert frozen["definition_id"] == "lab:bench_span"
    assert frozen["source"] == "Fixed calibration dimension of the reference fixture"
    values, valid = load_prediction(run / "prediction.json").evaluate(pd.DataFrame({"x": [2.0]}))
    np.testing.assert_array_equal(values, [0.3])
    assert valid.tolist() == [True]

    replay = analyze_formula({"source": str(run), "options": source["options"]}, run_dir=tmp_path / "replayed-unit")
    _, replayed = read_formula_analysis(replay)
    assert replayed["properties"][0]["status"] == "proved"

    source["schema"].pop("unit_definitions")
    source["schema"]["unit_coordinates"] = deepcopy(declaration["schema"]["unit_coordinates"])
    with pytest.raises(ValueError, match=r"schema\.unit_definitions"):
        analyze_formula(source, run_dir=tmp_path / "attempted-direct-frozen-unit")


def test_formula_request_files_keep_distinct_decimals_with_the_same_float(synthetic_problem, tmp_path):
    import subprocess
    import sys

    from ml_platform_symbolic import create_study

    properties = [{"kind": "sign", "relation": "positive", "at": {"x": 0.1}},
                  {"kind": "sign", "relation": "positive", "at": {"x": "exact-point"}}]
    literal = "0.100000000000000001"
    source = plan("x-0.1", properties=properties)
    source_path = tmp_path / "formula-input.json"
    source_path.write_text(json.dumps(source).replace('"exact-point"', literal), encoding="utf-8")
    destination = tmp_path / "formula-result"
    subprocess.run([sys.executable, "-m", "ml_platform_symbolic", "formula", str(source_path),
                    "--run-dir", str(destination)], check=True, capture_output=True)
    _, formula = read_formula_analysis(destination)
    assert [answer["status"] for answer in formula["properties"]] == ["refuted", "proved"]
    assert formula["properties"][1]["request"]["at"] == {"x": literal}
    prediction = load_prediction(destination / "prediction.json")
    values, valid = prediction.evaluate(pd.DataFrame({"x": ["0.1", literal]}))
    np.testing.assert_array_equal(values, [0, 0])
    assert valid.tolist() == [True, True]

    study = create_study({"problem": synthetic_problem,
                          "sources": [{"manual": {"id": "law", "expression": source["expression"]}}]},
                         run_dir=tmp_path / "study")
    request = tmp_path / "study-request.json"
    query = {"kind": "interpretation", "math": {"properties": properties}}
    request.write_text(json.dumps(query).replace('"exact-point"', literal), encoding="utf-8")
    analysis = tmp_path / "study-result"
    subprocess.run([sys.executable, "-m", "ml_platform_symbolic", "evaluate", str(study), "--request", str(request),
                    "--run-dir", str(analysis)], check=True, capture_output=True)
    [result] = read_json(analysis / "result.json")["results"]
    assert [answer["status"] for answer in result["math"]["properties"]] == ["refuted", "proved"]
    assert result["math"]["properties"][1]["request"]["at"] == {"x": literal}


def test_approximate_public_map_can_execute_without_a_real_property_certificate(tmp_path):
    source = plan("x", properties=[{"kind": "sign", "relation": "positive", "at": {"x": 1}}])
    source["schema"]["variables"][0]["unit"] = source["schema"]["target"]["unit"] = "Pa"
    source["schema"]["public_units"] = {"x": "Torr"}
    run = analyze_formula(source, run_dir=tmp_path / "approximate-map")
    _, result = read_formula_analysis(run)
    [property_] = result["properties"]
    assert property_["status"] == "unknown" and "approximate reference" in property_["reason"]
    values, valid = load_prediction(run / "prediction.json").evaluate(pd.DataFrame({"x": [1.0]}))
    assert valid.tolist() == [True] and 133 < values[0] < 134


def test_degree_derivative_retains_exact_symbolic_scale_in_a_usable_quantity(tmp_path):
    derivative = {"derivative_at": {"column": "x", "point": {"x": 0}, "side": "both"}}
    source = plan("sin(x)", quantities={
        "slope": {"unit": "deg**-1", "definition": derivative},
        "radian_slope": {"unit": "rad**-1", "definition": derivative},
    })
    source["schema"]["variables"][0]["unit"] = "rad"
    source["schema"]["public_units"] = {"x": "deg"}
    run = analyze_formula(source, run_dir=tmp_path / "angular-derivative")
    _, result = read_formula_analysis(run)
    slope, radian_slope = result["quantities"]
    assert slope["valid"] and slope["value"] == pytest.approx(np.pi / 180)
    assert slope["compiled_definition"]["response_quantity"]["expression"] == "pi/180"
    assert radian_slope["valid"] and radian_slope["value"] == pytest.approx(1)


def test_nominal_quantity_conversion_keeps_exact_source_constancy(tmp_path):
    source = plan("b", {"b": {"role": "fixed", "unit": "Torr", "value": 1}},
                  quantities={"pressure": {"unit": "Pa", "definition": {"expression": "b"}}})
    source["schema"]["target"]["unit"] = "Torr"
    run = analyze_formula(source, run_dir=tmp_path / "nominal-pressure")
    [quantity] = read_formula_analysis(run)[1]["quantities"]
    assert quantity["valid"] and 133 < quantity["value"] < 134
    family = quantity["coefficient_family"]
    assert family["status"] == "proved" and family["constant_source_expression"] == "1"
    assert family["constant_expression"] is None and family["constant_value"] is None
    assert quantity["compiled_definition"]["coordinate_conversion"]["basis"] == "nominal"


def test_response_point_in_another_angular_unit_is_exact(tmp_path):
    source = plan("sin(x)", quantities={"slope": {"unit": "rad**-1",
        "definition": {"derivative_at": {"column": "x", "point": {"x": 180}, "side": "both"},
                       "input_units": {"x": "deg"}}}})
    source["schema"]["variables"][0]["unit"] = "rad"
    run = analyze_formula(source, run_dir=tmp_path / "slope-at-pi")
    [slope] = read_formula_analysis(run)[1]["quantities"]
    assert slope["valid"] and slope["value"] == -1
    assert slope["compiled_definition"]["response_quantity"]["expression"] == "-1"


def test_coefficient_names_do_not_make_frozen_laws_equivalent(tmp_path):
    left = plan("a*x", {"a": {"value": 1, "role": "free", "unit": "1"}}, paths=[path([1, 2])])
    right = deepcopy(left)
    right["parameters"]["a"]["value"] = 2
    left["options"]["compare"] = [right]
    run = analyze_formula(left, run_dir=tmp_path / "comparison")
    _, result = read_formula_analysis(run)
    assert result["equivalence"][0]["mathematical_equality"] is False
    assert result["equivalence"][0]["sampled_comparisons"][0]["difference"] == [-1, -2]


def test_comparison_freezes_same_id_states_and_replays_without_original_sources(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    valued = plan("a*x", {"a": {"role": "free", "unit": "1", "value": 2., "bounds": [0, 3]}})
    unvalued = deepcopy(valued)
    unvalued["parameters"]["a"].pop("value")
    unvalued["parameters"]["a"].update(normalization_group="native-sphere", normalization_target=1., normalization_norm=5.)
    guarded = plan("(x-a)/(x-a)", {"a": {"role": "fixed", "unit": "1", "value": 1.}})
    narrowed = deepcopy(valued)
    narrowed["schema"]["variables"][0]["domain"] = [0., 2.]
    sources = [valued, unvalued, guarded, narrowed]
    paths = [original / f"right-{i}.json" for i in range(len(sources))]
    for filename, source in zip(paths, sources, strict=True):
        write_json(filename, source)
    tolerance = {"absolute": .01, "relative": 0., "unit": "1"}
    source = plan("x", paths=[path([-1., 0., 1.])], compare=[
        str(paths[0]), {"source": str(paths[0]), "tolerance": tolerance},
        *map(str, paths[1:]),
    ])
    analysis = analyze_formula(source, run_dir=tmp_path / "analysis")
    original.rename(tmp_path / "hidden-original")
    left, result = read_formula_analysis(analysis)
    rights = unpack_hypotheses(result["comparison_formulas"])
    assert result["result_kind"] == "formula.analysis/v2"
    assert [item["id"] for item in rights] == ["law"] * 4
    assert [entry["right_index"] for entry in result["equivalence"]] == [0, 0, 1, 2, 3]
    assert rights[0]["equation"]["parameters"]["a"]["value"] == 2.
    assert "value" not in rights[1]["equation"]["parameters"]["a"]
    assert rights[1]["equation"]["parameters"]["a"]["normalization_norm"] == 5.
    assert result["equivalence"][3]["domain_evidence"]["right_conditions"]
    narrower = result["equivalence"][4]
    assert narrower["equality_status"] == "unknown"
    [sampled] = narrower["sampled_comparisons"]
    assert sampled["right_valid"] == sampled["valid"] == [False, True, True]
    assert sampled["difference"] == [None, 0.0, -1.0]
    assert result["equivalence"][0]["sampled_comparisons"][0]["difference"] == [1., 0., -1.]
    assert result["equivalence"][1]["sampled_comparisons"][0]["numerical_agreement"]["request"] == tolerance
    assert [entry["outcome"] for entry in result["comparison_predictions"]] == ["ok", "unavailable", "ok", "ok"]
    assert len(list((analysis / "comparisons").rglob("prediction.json"))) == 3
    right_prediction = load_prediction(analysis / result["comparison_predictions"][0]["prediction"])
    values, valid = right_prediction.evaluate_working(np.array([[-1.], [0.], [1.]]))
    assert values.tolist() == [-2., 0., 2.] and valid.all()
    guarded_prediction = load_prediction(analysis / result["comparison_predictions"][2]["prediction"])
    _, valid = guarded_prediction.evaluate_working(np.array([[0.], [1.], [2.]]))
    assert valid.tolist() == [True, False, True]
    request = read_formula_request(analysis)
    assert [item["source"] for item in request["compare"]] == [rights[i] for i in (0, 0, 1, 2, 3)]
    replay = analyze_formula({"source": left, "options": request}, run_dir=tmp_path / "replay")
    _, repeated = read_formula_analysis(replay)
    assert repeated["equivalence"] == result["equivalence"]
    assert repeated["comparison_predictions"] == result["comparison_predictions"]
    assert read_formula_request(replay) == request


@pytest.mark.parametrize("execution_bounds", [None, [.5, 2.]])
def test_declaration_and_prediction_keep_the_same_schema_on_replay(tmp_path, execution_bounds):
    schema = {"variables": [{"id": "x", "column": "x", "unit": "1"}],
              "target": {"column": "y", "unit": "1"}}
    if execution_bounds is not None:
        schema["execution_domain"] = {"kind": "box", "columns": ["x"], "bounds": [execution_bounds]}
    parameters = {"a": {"role": "free", "unit": "1", "value": 1., "bounds": [.5, 2.]}}
    right = {"id": "right", "schema": deepcopy(schema), "parameters": deepcopy(parameters),
             "expression": "(x-a)/(x-a)+1"}
    source = {"id": "left", "schema": schema, "parameters": parameters,
              "expression": "(x-a)/(x-a)", "options": {"compare": [right]}}
    analysis = analyze_formula(source, run_dir=tmp_path / "analysis")
    declaration, result = read_formula_analysis(analysis)
    prediction = load_prediction(analysis / "prediction.json")
    assert prediction.schema == declaration["schema"]
    assert declaration["schema"]["variables"][0]["domain"] is None
    assert declaration["schema"]["target"]["domain"] is None
    assert declaration["schema"]["public_units"] == {}
    assert declaration["schema"]["input_geometry"] is None
    assert declaration["schema"]["execution_domain"] == schema.get("execution_domain")
    _, valid = prediction.evaluate_working(np.array([[0.], [1.], [2.], [3.]]))
    assert valid.tolist() == ([True, False, True, True] if execution_bounds is None else [False, False, True, False])
    options = read_formula_request(analysis)
    replay = analyze_formula({"source": prediction, "options": options}, run_dir=tmp_path / "replay")
    rebound, repeated = read_formula_analysis(replay)
    assert rebound["schema"] == declaration["schema"]
    before, after = result["equivalence"][0], repeated["equivalence"][0]
    assert before["outcome"] == after["outcome"] == "ok"
    assert before["equality_status"] == after["equality_status"] == "refuted"
    for field in ("equality_evidence", "coefficient_scope", "same_bound_domain_conditions", "domain_evidence", "scope"):
        assert after[field] == before[field]
    assert after["right_binding"] == before["right_binding"]
    for field in ("equation_sha256", "schema_sha256"):
        assert after["left_binding"][field] == before["left_binding"][field]


def test_declaration_does_not_replace_an_explicit_different_equation_policy(tmp_path):
    source = plan("x")
    source["schema"]["equation_check_policy"] = "different-policy"
    with pytest.raises(ValueError, match="Unsupported saved equation check policy"):
        analyze_formula(source, run_dir=tmp_path / "different-policy")


def test_unvalued_numerical_requests_keep_each_terminal_without_fake_predictions(tmp_path):
    source = plan("a*x+b*z", {"a": {"role": "free", "unit": "1", "bounds": [0, 3]},
                                "b": {"role": "shared", "tied_to": "a", "unit": "1"}})
    source["schema"]["variables"].append({"id": "x1", "column": "z", "unit": "1", "domain": None})
    first = {"id": "x-path", "at": {"x": 0., "z": 0.}, "direction": {"x": 1., "z": 0.},
             "steps": [0., 1.], "path_unit": "1"}
    second = {**deepcopy(first), "id": "z-path", "direction": {"x": 0., "z": 1.}}
    surface = {"id": "plane", "at": {"x": 0., "z": 0.},
               "axes": [{"column": column, "values": [0., 1.], "unit": "1"} for column in ("x", "z")],
               "reference": {"x": 0., "z": 0.}}
    source["options"] = {"paths": [first, second], "surfaces": [surface], "reference": {"x": 0., "z": 0.},
                         "stability": {"precision": 60, "input_steps": {"x": {"value": .1, "unit": "1"}},
                                       "parameter_states": [{"id": "a-one", "values": {"a": 1.}},
                                                            {"id": "a-two", "values": {"a": 2.}}]}}
    run = analyze_formula(source, run_dir=tmp_path / "unvalued-queries")
    _, result = read_formula_analysis(run)
    assert result["stability"] == result["perturbations"] == []
    for field in ("paths", "surfaces"):
        assert len(result[field]) == len(source["options"][field])
        for index, entry in enumerate(result[field]):
            assert entry["outcome"] == "unavailable" and entry["missing_parameters"] == ["a", "b"]
            assert entry["request_index"] == index and entry["request"] == source["options"][field][index]
            assert "prediction" not in entry and "valid" not in entry
    assert [entry["request_item"] for entry in result["stability_components"]] == [
        "stability/precision", "stability/input_steps/x", "stability/parameter_states/0", "stability/parameter_states/1"]
    assert all(entry["outcome"] == "unavailable" and entry["missing_parameters"] == ["a", "b"]
               for entry in result["stability_components"])
    assert read_formula_request(run) == source["options"]
    bound = bind_formula(run, {"a": 2.}, run_dir=tmp_path / "bound-queries")
    evaluated = analyze_formula({"source": bound, "options": read_formula_request(run)}, run_dir=tmp_path / "numeric-queries")
    _, numeric = read_formula_analysis(evaluated)
    assert numeric["paths"][0]["prediction"] == numeric["paths"][1]["prediction"] == [0., 2.]
    assert numeric["surfaces"][0]["prediction"] == [0., 2., 2., 4.]
    assert len(numeric["stability"]) == 2
    assert all(entry["outcome"] == "ok" for entry in numeric["stability_components"])


def test_frozen_right_prediction_retains_its_own_units_and_shared_coefficients(tmp_path):
    right = plan("a*x+b*x", {"a": {"role": "free", "unit": "1", "value": 2., "bounds": [0., 3.]},
                                "b": {"role": "shared", "unit": "1", "tied_to": "a"}})
    right["schema"]["variables"][0]["unit"] = "m"
    right["schema"]["target"]["unit"] = "m"
    right["schema"]["public_units"] = {"x": "cm", "y": "cm"}
    analysis = analyze_formula(plan("x", compare=[right]), run_dir=tmp_path / "different-context")
    _, result = read_formula_analysis(analysis)
    assert result["equivalence"][0]["outcome"] == "unavailable", "Unlike contexts are not silently mathematically compared"
    saved, = result["comparison_predictions"]
    assert saved["outcome"] == "ok", "Its independently declared predictor is still usable"
    prediction = load_prediction(analysis / saved["prediction"])
    assert prediction.equation["parameters"]["b"]["value"] == 2.
    assert prediction.equation["parameters"]["b"]["tied_to"] == "a"
    values, valid = prediction.evaluate(pd.DataFrame({"x": [100.]}), units={"x": "cm"}, output_unit="cm")
    assert valid.tolist() == [True] and values.tolist() == [400.]


def test_public_units_are_used_for_paths_and_boundary_questions(tmp_path):
    source = plan("x")
    source["schema"] = {"variables": [{"id": "x0", "column": "x", "unit": "Pa", "domain": None}],
                         "target": {"column": "y", "unit": "Pa", "domain": None},
                         "public_units": {"x": "kPa", "y": "kPa"}}
    source["options"] = {"paths": [path([1, 2])], "boundaries": [{"kind": "integral", "variable": "x", "interval": [1, 2]}]}
    source["options"]["paths"][0]["path_unit"] = "kPa"
    run = analyze_formula(source, run_dir=tmp_path / "units")
    _, result = read_formula_analysis(run)
    assert result["paths"][0]["prediction"] == [1, 2]
    assert result["paths"][0]["working_prediction"] == [1000, 2000]
    assert result["boundaries"][0]["expression"] == "3/2"
    prediction = load_prediction(run / "prediction.json")
    values = prediction.predict(pd.DataFrame({"x": [1, 2]}))
    np.testing.assert_allclose(values, [1, 2])
    assert read_json(run / "result.json")["bound_equation"]["schema_version"] == 3


def test_surface_four_point_contrast_keeps_masks_and_signed_output_map(tmp_path):
    source = plan("x*z")
    source["schema"]["variables"].append({"id": "x1", "column": "z", "unit": "1", "domain": [0, 3]})
    source["schema"]["unit_coordinates"] = {"columns": {
        "y": {"source_unit": "1", "problem_unit": "1", "scale": -2., "offset": 7., "origin": "calibration"},
    }}
    source["options"] = {"surfaces": [{"id": "xz", "axes": [
        {"column": "x", "values": [1, 2], "unit": "1"}, {"column": "z", "values": [1, 4], "unit": "1"}],
        "at": {"x": 0, "z": 0}, "reference": {"x": 0, "z": 0}}]}
    run = analyze_formula(source, run_dir=tmp_path / "surface")
    _, result = read_formula_analysis(run)
    surface = result["surfaces"][0]
    assert surface["grid_shape"] == [2, 2]
    assert surface["valid"] == [True, True, False, False]
    assert surface["interaction"]["valid"] == [True, True, False, False]
    assert surface["interaction"]["values"] == [-0.5, -1., None, None]
    assert len(surface["interaction"]["operands"]) == 4
    from ml_platform_symbolic.reporting import export_outputs, load_report_view
    view = load_report_view(run)
    section, = [section for section in view["sections"] if section.get("request_kind") == "formula"]
    table, = [table for table in section["tables"] if table["id"].endswith("_surface_points_0")]
    rows = table["rows"]
    assert [row["prediction"] for row in rows] == surface["prediction"]
    assert [row["contrast"] for row in rows] == [-0.5, -1., None, None]
    assert [row["valid"] for row in rows] == [row["contrast_valid"] for row in rows] == [True, True, False, False]
    assert [list(row["point"].values()) for row in rows] == surface["source_points"]
    assert all(row["condition"]["grid_shape"] == [2, 2] and row["unit"] == row["contrast_unit"] == "1" for row in rows)
    assert [item["label"] for item in rows[-1]["operands"]] == [item["label"] for item in surface["interaction"]["operands"]]
    assert any(ref["table_id"] == table["id"] and ref["row_indices"] == [0, 1, 2, 3]
               for item in section["answer_items"] for ref in item["answer_refs"])
    output = export_outputs(run, output_dir=tmp_path / "surface-output", figures=False, include_html=False)
    saved = (output / "tables" / (table["id"] + ".csv")).read_text(encoding="utf-8")
    assert "contrast_valid" in saved and "-0.5" in saved
    assert load_report_view(output) == view
    assert read_formula_analysis(run)[1] == result


def test_surface_input_domain_and_partial_use_authored_axis_units(tmp_path):
    source = plan("temperature")
    source["schema"] = {
        "variables": [
            {"id": "x0", "column": "temperature", "unit": "K", "coordinate_role": "value", "domain": [273.15, None]},
            {"id": "x1", "column": "z", "unit": "1"},
        ],
        "target": {"column": "y", "unit": "K", "coordinate_role": "value"},
    }
    celsius = [-1e-15, 0, 1e-15]
    source["options"]["surfaces"] = [{
        "id": "boundary", "at": {"temperature": 273.15, "z": 0},
        "axes": [{"column": "temperature", "values": celsius, "unit": "degC"},
                 {"column": "z", "values": [0, 1], "unit": "1"}],
        "reference": {"temperature": 273.15, "z": .5},
        "derivatives": [["temperature"]],
    }]
    run = analyze_formula(source, run_dir=tmp_path / "boundary")
    _, result = read_formula_analysis(run)
    [surface] = result["surfaces"]
    original = load_prediction(run / "prediction.json").evaluate_rows(
        pd.DataFrame({"temperature": celsius * 2, "z": [0] * 3 + [1] * 3}),
        units={"temperature": "degC", "z": "1"},
    )
    expected = [False, True, True, False, True, True]
    assert surface["input_valid"] == original.input_valid.tolist() == expected
    assert surface["valid"] == original.valid.tolist() == expected
    assert surface["source_points"][0] == surface["source_points"][1]
    assert surface["input_readings"] == [[t, z] for z in (0, 1) for t in celsius]
    [partial] = surface["derivatives"]
    assert partial["values"] == [None, None, 1., None, None, 1.]
    a, b, c, d = surface["interaction"]["operands"]
    assert a["input_valid"] == c["input_valid"] == expected
    assert b["input_valid"] == d["input_valid"] == [True] * 6
    assert a["input_reading_units"]["temperature"] == c["input_reading_units"]["temperature"] == "degC"
    assert b["input_reading_units"]["temperature"] == d["input_reading_units"]["temperature"] == "K"

    from ml_platform_symbolic.reporting import export_outputs, load_report_view

    saved = load_report_view(export_outputs(run, output_dir=tmp_path / "output"))
    [table] = [table for section in saved["sections"] for table in section["tables"]
               if table["id"].endswith("_surface_points_0")]
    assert [row["input_reading"]["temperature"] for row in table["rows"]] == celsius * 2
    assert table["rows"][0]["condition"]["input_reading_units"]["temperature"] == "degC"
    assert table["rows"][0]["input_invalid_reason"] == "outside_declared_input_domain"


def test_json_surface_grid_retains_decimals_that_share_a_display_position(tmp_path):
    source = plan("x*z")
    source["schema"]["variables"].append({"id": "x1", "column": "z", "unit": "1"})
    source["options"]["surfaces"] = [{
        "id": "grid", "at": {"x": 0, "z": 0},
        "axes": [{"column": "x", "values": [.3, .4], "unit": "1"},
                 {"column": "z", "values": [0, 1], "unit": "1"}],
    }]
    path = tmp_path / "decimal-grid.json"
    path.write_text(json.dumps(source).replace("[0.3, 0.4]", "[0.300000000000000001, 0.300000000000000002]"),
                    encoding="utf-8")
    _, result = read_formula_analysis(analyze_formula(path, run_dir=tmp_path / "grid"))
    [surface] = result["surfaces"]
    assert surface["valid"] == [True] * 4
    assert surface["source_points"] == [[.3, 0.], [.3, 0.], [.3, 1.], [.3, 1.]]
    assert surface["input_readings"][:2] == [["0.300000000000000001", 0], ["0.300000000000000002", 0]]


def test_surface_contrast_uses_the_same_affine_projection_as_prediction(tmp_path):
    from ml_platform_symbolic import create_study
    from ml_platform_symbolic.equation_evaluation.api import load_study
    from ml_platform_symbolic.hypotheses import Prediction

    table, split = tmp_path / "grid-observations.csv", tmp_path / "grid-split.csv"
    table.write_text("sample_id,temperature,z,y\na,273.15,.25,0\nb,273.25,.5,.05\nc,273.35,.75,.15\nd,273.45,1,.3\n",
                     encoding="utf-8")
    split.write_text("sample_id,partition\na,train\nb,train\nc,selection\nd,final\n", encoding="utf-8")
    problem = {
        "data": {"local_path": str(table), "feature_columns": ["temperature", "z"], "target_column": "y",
                 "units": {"temperature": "K", "z": "m", "y": "K*m"}, "coordinate_roles": {"temperature": "value"},
                 "domain": {"temperature": [273.15, None]}},
        "split": {"file": str(split)}, "search": {"engines": ["linear"]},
        "input_map": {"kind": "affine_chart", "source_units": {"temperature": "K", "z": "m"}, "target_columns": ["u", "v"],
                      "target_units": {"u": "K", "v": "m"}, "target_roles": {"u": "difference"},
                      "forward": {"matrix": [[1, 0], [0, 1]], "offset": [-273.15, 0]},
                      "inverse": {"matrix": [[1, 0], [0, 1]], "offset": [273.15, 0]}},
    }
    study = create_study({"problem": problem, "sources": [{"manual": {"id": "bilinear", "expression": "u*v"}}]},
                         run_dir=tmp_path / "study")
    [record] = load_study(study)[1]
    model = Prediction(record, {})
    celsius = [-1e-15, 0., 1e-15]
    surfaces = [{"id": "mixed-unit", "at": {"temperature": 273.15, "z": 0},
                 "axes": [{"column": "temperature", "values": celsius, "unit": "degC"},
                          {"column": "z", "values": [50., 100.], "unit": "cm"}],
                 "reference": {"temperature": 273.15, "z": .25}}]
    result = analyze_formula({"source": model, "options": {"surfaces": surfaces}}, run_dir=tmp_path / "grid")
    [surface] = read_formula_analysis(result)[1]["surfaces"]
    direct = model.evaluate_rows(pd.DataFrame({"temperature": celsius * 2, "z": [50.] * 3 + [100.] * 3}),
                                 units={"temperature": "degC", "z": "cm"})
    expected = [False, True, True, False, True, True]
    assert surface["valid"] == direct.valid.tolist() == expected
    np.testing.assert_allclose(np.asarray(surface["prediction"], dtype=float), [np.nan, 0., 5e-16, np.nan, 0., 1e-15], atol=0.)
    np.testing.assert_allclose(np.asarray(surface["interaction"]["values"], dtype=float),
                               [np.nan, 0., 2.5e-16, np.nan, 0., 7.5e-16], atol=0.)


def test_roots_and_limits_respect_retained_real_guards(tmp_path):
    run = analyze_formula(plan("(x-1)*(x-1)/(x-1)", boundaries=[
        {"kind": "roots", "variable": "x", "interval": [0, 2]},
    ]), run_dir=tmp_path / "roots")
    _, result = read_formula_analysis(run)
    assert result["boundaries"][0]["expression"] == "EmptySet"
    run = analyze_formula(plan("sqrt(x)", boundaries=[
        {"kind": "limit", "variable": "x", "point": 0, "side": "-"},
        {"kind": "limit", "variable": "x", "point": 0, "side": "+"},
    ]), run_dir=tmp_path / "limit")
    _, result = read_formula_analysis(run)
    assert [x["outcome"] for x in result["boundaries"]] == ["unavailable", "ok"]


def test_improper_integral_does_not_become_a_principal_value(tmp_path):
    run = analyze_formula(plan("1/x", boundaries=[
        {"kind": "integral", "variable": "x", "interval": [-1, 1], "improper": True},
    ]), run_dir=tmp_path / "integral")
    _, result = read_formula_analysis(run)
    assert result["boundaries"][0]["outcome"] == "unavailable"


def test_native_normalization_is_a_feasible_set_not_a_new_free_scale(tmp_path):
    from ml_platform_symbolic.data import digest, write_json
    from ml_platform_symbolic.formula import coefficient_condition_metadata

    params = {name: {"role": "free", "unit": "1", "normalization_group": "denominator", "normalization_norm": 9., "normalization_target": 1.,
                     "origin": "native_normalized_denominator_coordinate"} for name in ("a", "b")}
    run = analyze_formula(plan("a+b*x", params, quantities={"norm_squared": {
        "unit": "1", "definition": {"expression": "a*a+b*b"}}}), run_dir=tmp_path / "native")
    declaration, result = read_formula_analysis(run)
    conditions = result["coefficient_condition_rows"]
    assert conditions == coefficient_condition_metadata(declaration)["coefficient_condition_rows"]
    equality, = [row for row in conditions if row["kind"] == "normalization_equality"]
    assert equality["text"] == "a^2 + b^2 = 1" and equality["squared_norm_exact"] == "1"
    assert equality["norm"] == 1. and equality["native_norm"] == 9.
    assert equality["parameter_names"] == ["a", "b"] and equality["units"] == {"a": "1", "b": "1"}
    assert equality["scope"] == "declared_family"
    assert result["quantities"][0]["coefficient_family"]["constant_value"] == 1.
    with pytest.raises(ValueError, match="normalization"):
        bind_formula(run, {"a": 1., "b": 1.}, run_dir=tmp_path / "bad")
    bound = bind_formula(run, {"a": 0.6, "b": 0.8}, run_dir=tmp_path / "good")
    assert load_prediction(bound / "prediction.json").equation["parameters"]["a"]["normalization_norm"] == 9.
    analysis = analyze_formula({"source": str(bound), "options": {"properties": [{"kind": "defined"}]}},
                               run_dir=tmp_path / "exact-state")
    evidence = read_formula_analysis(analysis)[1]["properties"][0]["coefficient_admissibility"]
    assert evidence["status"] == evidence["nonempty_status"] == "unknown"
    assert evidence["normalization_groups"] == {"denominator": {"names": ["a", "b"], "norm": 1., "native_norm": 9.}}
    from ml_platform_symbolic.reporting import load_report_view

    view = load_report_view(run)
    family_table, = [table for section in view["sections"] for table in section["tables"] if table["id"].endswith("_quantity_family")]
    [family_answer] = family_table["rows"]
    assert family_answer["constant_value"] == 1. and family_answer["status"] == "proved"
    assert "family_conditions_display" in family_table["primary_columns"]
    assert equality in family_answer["family_conditions"] and "a^2 + b^2 = 1" in family_answer["family_conditions_display"]
    assert "= 81" not in family_answer["family_conditions_display"]
    assert any(ref["table_id"] == family_table["id"] for section in view["sections"] for item in section["answer_items"] for ref in item["answer_refs"])
    saved = read_json(run / "result.json")
    saved["coefficient_condition_rows"][-1]["text"] = "a^2 + b^2 = 81"
    write_json(run / "result.json", saved)
    manifest = read_json(run / "manifest.json")
    manifest["files"]["result.json"] = digest(run / "result.json")
    write_json(run / "manifest.json", manifest)
    with pytest.raises(ValueError, match="coefficient conditions"):
        read_formula_analysis(run)


def test_numeric_agreement_is_explicit_and_not_a_global_equivalence(tmp_path):
    left = plan("x", paths=[path([1, 2])])
    right = plan("x+0.01")
    left["options"]["compare"] = [{"source": right, "tolerance": {"absolute": 0.02, "relative": 0., "unit": "1"}}]
    run = analyze_formula(left, run_dir=tmp_path / "tolerance")
    _, result = read_formula_analysis(run)
    entry = result["equivalence"][0]
    assert entry["mathematical_equality"] is False
    assert entry["sampled_comparisons"][0]["numerical_agreement"]["all_requested_points_agree"]
    from ml_platform_symbolic.reporting import export_outputs, load_report_view

    sample = entry["sampled_comparisons"][0]
    assert "comparison_domain_valid" not in sample and "comparison_domain" not in entry
    view = load_report_view(run)
    points, = [table for section in view["sections"] for table in section["tables"]
                if table["id"].endswith("_equivalence_points_0_0")]
    assert points["role"] == "evidence"
    for side in ("left", "right"):
        assert [row[side] for row in points["rows"]] == sample[side]
        assert [row[side + "_valid"] for row in points["rows"]] == sample[side + "_valid"]
    assert [row["difference"] for row in points["rows"]] == sample["difference"]
    assert [row["valid"] for row in points["rows"]] == sample["valid"]
    assert [row["within_tolerance"] for row in points["rows"]] == [True, True]
    assert [row["working_allowance"] for row in points["rows"]] == [.02, .02]
    assert all(row["comparison_domain_valid"] is None for row in points["rows"])
    output = export_outputs(run, output_dir=tmp_path / "tolerance-output", figures=False, include_html=False)
    assert load_report_view(output) == view
    assert "全点が許容内" in (output / "README.txt").read_text(encoding="utf-8")
    assert entry["mathematical_equality"] is False and sample["numerical_agreement"]["all_requested_points_agree"]


@pytest.mark.parametrize("reference_unit, expected", [("K", True), ("degC", False)])
def test_relative_comparison_uses_the_tolerance_origin_across_temperature_display_units(tmp_path, reference_unit, expected):
    saved = []
    for output_unit in ("K", "degC"):
        def temperature(value):
            source = plan("t", {"t": {"role": "fixed", "value": value, "unit": "K", "coordinate_role": "value"}})
            source["schema"]["target"].update(unit="K", coordinate_role="value")
            source["schema"]["public_units"] = {"y": output_unit}
            return source

        left = temperature(273.15)
        left["options"] = {"paths": [path([0., 1.])], "compare": [{"source": temperature(274.15),
                          "tolerance": {"absolute": 0., "relative": .01, "unit": reference_unit}}]}
        run = analyze_formula(left, run_dir=tmp_path / output_unit)
        [comparison] = read_formula_analysis(run)[1]["equivalence"]
        [sample] = comparison["sampled_comparisons"]
        assert sample["difference"] == [-1., -1.]
        assert sample["numerical_agreement"]["within_tolerance"] == [expected, expected]
        saved.append(sample)
    assert saved[0]["left"] != saved[1]["left"]
    assert saved[0]["numerical_agreement"] == saved[1]["numerical_agreement"]


def test_explicit_wall_budget_and_manifest_integrity(tmp_path):
    run = analyze_formula(plan("x", max_wall_seconds=30), run_dir=tmp_path / "worker")
    assert read_formula_analysis(run)[1]["outcome"] == "ok"
    (run / "prediction.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        read_formula_analysis(run)


def test_noisy_observation_chart_can_skip_only_domain_membership():
    from ml_platform_symbolic.coordinates import map_input_values

    geometry = {"source_variables": [{"id": "x0", "column": "x", "domain": [0, 1]}],
                "domain": {"kind": "box", "columns": ["x"], "bounds": {"x": [0, 1]}}}
    with pytest.raises(ValueError, match="domain"):
        map_input_values([[-0.1]], geometry)
    np.testing.assert_array_equal(map_input_values([[-0.1]], geometry, check_domain=False), [[-0.1]])
    with pytest.raises(ValueError, match="finite"):
        map_input_values([[np.nan]], geometry, check_domain=False)


def test_declared_reduction_uses_part_identity_and_retains_removed_log_guard(tmp_path):
    source = plan("a*x+0*log(x)", {"a": {"role": "free", "value": 1, "unit": "1", "bounds": [0, 3]}}, paths=[path([-1, 1, 2])])
    first = analyze_formula(source, run_dir=tmp_path / "first")
    declaration, result = read_formula_analysis(first)
    second = analyze_formula({"source": declaration, "options": {"paths": [path([-1, 1, 2])], "reductions": [
        {"id": "drop-log", "remove_parts": [result["parts"][1]["id"]], "fix_parameters": {"a": 2}},
        {"id": "bad-fix", "fix_parameters": {"a": 4}},
        {"id": "bad-id", "remove_parts": ["part-fabricated"]},
    ]}}, run_dir=tmp_path / "second")
    _, result = read_formula_analysis(second)
    assert [t["outcome"] for t in result["transformations"]] == ["ok", "unavailable", "unavailable"]
    reduced = result["transformations"][0]
    assert reduced["equation"]["parameters"]["a"]["trainable"] is False
    assert reduced["paths"][0]["valid"] == [False, True, True]
    assert reduced["paths"][0]["prediction"] == [None, 2, 4]
    from ml_platform_symbolic.reporting import load_report_view

    view = load_report_view(second)
    answers = next(table["rows"] for section in view["sections"] for table in section["tables"] if table["id"].endswith("_transformations"))
    assert answers[0]["conditions"] == "0.0 < (x)" and "x" in answers[0]["equation"]
    assert answers[0]["source_subject_id"] == "law" and answers[0]["subject_role"] == "保存された派生式"
    assert all(answer["status"] == "unavailable" and answer["reason"] and answer["equation"] is None for answer in answers[1:])

    from ml_platform_symbolic.figure_output import write_figures

    subjects = {card["id"]: card for card in view["subjects"]}
    original, derived = "law", answers[0]["subject_id"]
    origin = subjects[derived]["figure_origin"]
    [removed] = origin["removed_parts"]
    assert origin["subject_id"] == original and origin["fixed_parameters"] == {"a": 2}
    assert removed["id"] == reduced["removed_parts"][0]["id"] and removed["ast_path"] == [1]
    plots = view["plots"]
    assert plots["equation_symbols"] == {original: 1, derived: 2}
    [figure] = [figure for figure in plots["figures"]
                if figure.get("detail_kind") == "path" and figure["subject_ids"] == [derived]]
    assert figure["equation_symbols"] == {derived: 2}
    assert not any(row["plotted"] for row in figure["rows"] if row["x"] == -1)
    output = tmp_path / "reduced_figure"
    [entry] = write_figures({"figures": [figure], "equation_symbols": plots["equation_symbols"]},
                            output, display_ids=[derived], images=True, subjects=subjects).values()
    files = entry["files"]
    assert (output / files["png"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    svg = (output / files["svg"]).read_text(encoding="utf-8")
    assert 'data-original-equation="law"' in svg and f'data-derived-equation="{derived}"' in svg
    text = (output / files["txt"]).read_text(encoding="utf-8")
    [reference] = json.loads(text[text.index("\n{") + 1:])["equation_references"]
    assert reference["figure_symbol"] == "f2"
    saved_origin = reference["original_equation"]
    assert saved_origin["figure_symbol"] == "f1"
    assert saved_origin["public_equation"] == subjects[original]["equation_output"]["public_text"]
    assert saved_origin["removed_parts"] == [removed]


def test_explicit_scales_restore_physical_output_and_do_not_invent_origin(tmp_path):
    source = plan("x", paths=[path([1, 2])], scales={"inputs": {"x": {"value": 10, "unit": "cm"}},
                                                   "target": {"value": 20, "unit": "cm"}}, dimensionless=True)
    source["schema"]["variables"][0]["unit"] = "m"
    source["schema"]["target"]["unit"] = "m"
    source["options"]["paths"][0]["path_unit"] = "m"
    run = analyze_formula(source, run_dir=tmp_path / "scales")
    _, result = read_formula_analysis(run)
    assert result["transformations"][0]["outcome"] == "ok"
    assert result["transformations"][0]["paths"][0]["prediction"] == [1, 2]
    assert result["dimensionless"]["quantities"] == ["x0", "output:y"]
    assert len(result["dimensionless"]["powers"]) == 1
    from ml_platform_symbolic.reporting import load_report_view

    view = load_report_view(run)
    [answer] = next(table["rows"] for section in view["sections"] for table in section["tables"] if table["id"].endswith("_transformations"))
    assert answer["kind"] == "scales" and answer["source_subject_id"] == "law"
    assert answer["subject_role"] == "保存された派生式" and "x" in answer["equation"] and answer["conditions"]


def test_finite_perturbations_and_cancellation_are_not_probability_intervals(tmp_path):
    source = plan("a*x+1-x", {"a": {"role": "free", "value": 2., "unit": "1", "bounds": [0, 3]}},
                  paths=[path([1, 2])], stability={"input_steps": {"x": {"value": .25, "unit": "1"}},
                                                  "parameter_states": [{"id": "a-more", "values": {"a": 3.}}]})
    run = analyze_formula(source, run_dir=tmp_path / "perturb")
    _, result = read_formula_analysis(run)
    perturbations = result["perturbations"]
    assert [p["kind"] for p in perturbations] == ["input_finite_change", "coefficient_finite_change", "syntactic_cancellation"]
    assert perturbations[0]["changes"]["plus"]["values"] == [.25, .25]
    assert perturbations[1]["paths"][0]["values"] == [1., 2.]
    np.testing.assert_allclose(perturbations[2]["values"], [2., 7 / 3])


def test_study_math_saves_the_same_analysis_artifacts(synthetic_problem, tmp_path):
    from ml_platform_symbolic import create_study, evaluate_equations

    study = create_study({"problem": synthetic_problem, "sources": [
        {"manual": {"id": "line", "expression": "2*x+1"}},
    ]}, run_dir=tmp_path / "study")
    analyzed = evaluate_equations(study, {"kind": "interpretation",
        "math": {"forms": ["factor"], "paths": [path([1, 2])], "boundaries": [{"kind": "integral", "variable": "x", "interval": [1, 2]}]},
    }, run_dir=tmp_path / "math")
    saved = read_json(analyzed / "result.json")
    assert saved.get("result_kind") == "interpretation.readout/v3", saved
    math = saved["results"][0]["math"]
    assert math["boundaries"][0]["expression"] == "4"
    _, standalone = read_formula_analysis(analyzed / saved["results"][0]["math_artifacts"])
    assert standalone == math


def affine_schema():
    source = [{"id": "source0", "column": "x", "unit": "1", "domain": [0, 1]},
              {"id": "source1", "column": "z", "unit": "1", "domain": [0, 1]}]
    return {"variables": [{"id": "x0", "column": "t", "unit": "1", "domain": [0, 1]}],
            "target": {"column": "y", "unit": "1"}, "input_geometry": {
                "schema_version": 1, "source_variables": source,
                "domain": {"kind": "affine", "columns": ["x", "z"], "bounds": [[0, 1], [0, 1]],
                           "equalities": {"matrix": [[1, 1]], "rhs": [1]}},
                "map": {"kind": "affine_chart", "source_columns": ["x", "z"], "target_columns": ["t"],
                        "source_units": {"x": "1", "z": "1"}, "target_units": {"t": "1"},
                        "forward": {"matrix": [[1, 0]], "offset": [0]},
                        "inverse": {"matrix": [[1], [-1]], "offset": [0, 1]}}}}


def test_measurement_projection_keeps_raw_source_validity_separate():
    from ml_platform_symbolic.coordinates import map_input_values, measurement_projection

    geometry = affine_schema()["input_geometry"]
    raw = np.array([[.5, .5], [.5, .6], [-.1, 1.1]])
    projected, valid = measurement_projection(raw, geometry)
    np.testing.assert_array_equal(projected, [[.5], [.5], [-.1]])
    assert valid.tolist() == [True, False, False]
    np.testing.assert_array_equal(raw, [[.5, .5], [.5, .6], [-.1, 1.1]])
    assert np.isnan(map_input_values(raw, geometry, allow_invalid=True)[1:]).all()


def test_latent_support_preserves_affine_chart_and_fixed_site_input():
    from ml_platform_symbolic.coordinates import latent_affine_support

    schema = affine_schema()
    centers = np.array([[.4, .65], [.7, .2]])
    free = latent_affine_support(schema, [0, 1], centers)
    assert free["basis"].shape == (2, 1)
    projected = free["origin"] + free["initial"] @ free["basis"].T
    np.testing.assert_allclose(projected.sum(axis=1), 1.)
    fixed = latent_affine_support(schema, [0], centers)
    assert fixed["basis"].shape == (2, 0)
    np.testing.assert_allclose(fixed["origin"][:, 1], centers[:, 1])
    np.testing.assert_allclose(fixed["origin"].sum(axis=1), 1.)
    locked = latent_affine_support(schema, [0, 1], centers, bounds=[[.25, .25], [0, 1]])
    assert locked["basis"].shape == (2, 0)
    np.testing.assert_allclose(locked["origin"], [[.25, .75], [.25, .75]])
    with pytest.raises(ValueError, match="equalities"):
        latent_affine_support(schema, [], centers)


def test_tolerance_bands_are_not_removed_as_exact_latent_equalities():
    from ml_platform_symbolic.coordinates import latent_affine_support

    schema = affine_schema()
    schema["variables"] = deepcopy(schema["input_geometry"]["source_variables"])
    del schema["input_geometry"]["map"]
    schema["input_geometry"]["domain"]["equalities"]["atol"] = .01
    support = latent_affine_support(schema, [0, 1], [[.4, .6]])
    assert support["basis"].shape == (2, 2)


def test_quantity_clause_keeps_units_without_executing_old_float_overflow(tmp_path):
    run = analyze_formula(plan("0*exp(x)", forms=["cancel", {"kind": "cancel", "preserve_float_mask": True}],
                               paths=[path([1000])]), run_dir=tmp_path / "quantity")
    _, result = read_formula_analysis(run)
    assert result["paths"][0]["valid"] == [False]
    assert result["transformations"][0]["paths"][0]["valid"] == [True]
    assert result["transformations"][1]["paths"][0]["valid"] == [False]
    clauses = result["transformations"][0]["equation"]["guards"]
    assert sum(c["relation"] == "quantity" for c in clauses) == 1


def test_quantity_only_coefficient_is_preserved_but_not_a_numeric_fit_axis(tmp_path):
    from ml_platform_symbolic.parameters import free_parameter_names, infer_coefficient_units, parameter_table

    run = analyze_formula(plan("a-a", {"a": {"role": "free", "unit": None}}, forms=["cancel"]), run_dir=tmp_path / "qty-coef")
    declaration, result = read_formula_analysis(run)
    changed = result["transformations"][0]["equation"]
    assert free_parameter_names(changed) == []
    row = parameter_table(changed)[0]
    assert row["role"] == "free" and row["referenced_in_quantity"] and not row["numeric_free"]
    assert not row["referenced_in_value"] and not row["referenced_in_domain"]
    inferred = infer_coefficient_units(changed, declaration["schema"]["variables"], declaration["schema"]["target"])
    assert inferred["units"] == {"a": "1"}


def test_removed_operator_quantity_requirement_is_not_lost(tmp_path):
    from ml_platform_symbolic.parameters import infer_coefficient_units

    source = plan("0*log(a)", {"a": {"role": "fixed", "unit": "m"}}, forms=["cancel"])
    run = analyze_formula(source, run_dir=tmp_path / "bad-unit")
    declaration, result = read_formula_analysis(run)
    changed = result["transformations"][0]["equation"]
    assert infer_coefficient_units(changed, declaration["schema"]["variables"], declaration["schema"]["target"])["status"] == "inconsistent"


def test_family_identity_requires_symbolic_equality_not_frozen_coincidence(tmp_path):
    parameters = {"a": {"role": "free", "value": 1., "unit": "1", "bounds": [0, 2]}}
    source = plan("a*x+a*x", parameters)
    source["options"]["compare"] = [plan("2*a*x", parameters), plan("2*a*a*x", parameters)]
    run = analyze_formula(source, run_dir=tmp_path / "family")
    _, result = read_formula_analysis(run)
    assert all(e["mathematical_equality"] for e in result["equivalence"])
    assert "Identity coefficient map" in result["equivalence"][0]["family_equivalence"]
    assert result["equivalence"][1]["family_equivalence"] == "not established"


def test_compare_distinguishes_explicit_family_from_different_saved_points(tmp_path):
    def linear(value):
        return plan("a*x", {"a": {"role": "free", "unit": "1", "bounds": [1, 2], "value": value}})

    left, right = linear(1), linear(2)
    left["options"]["compare"] = [right, {"source": right, "coefficients": "family"},
                                  {"source": right, "coefficients": "fixed"}]
    run = analyze_formula(left, run_dir=tmp_path / "comparison")
    default, family, fixed = read_formula_analysis(run)[1]["equivalence"]
    assert default["coefficient_scope"] == fixed["coefficient_scope"] == "fixed"
    assert default["equality_status"] == fixed["equality_status"] == "refuted"
    assert family["coefficient_scope"] == "family" and family["equality_status"] == "proved_equal"
    assert family["same_parameter_declarations"] and not family["same_saved_state"]
    assert "Identity coefficient map" in family["family_equivalence"]
    assert default["family_equivalence"] == family["family_equivalence"]
    options = read_formula_request(run)
    assert [query.get("coefficients") for query in options["compare"]] == [None, "family", "fixed"]


def test_real_identity_unknown_and_refutation_are_distinct(tmp_path, monkeypatch):
    source = plan("sin(x)**2+cos(x)**2", compare=[plan("1")])
    identity = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "identity"))[1]["equivalence"][0]
    assert identity["mathematical_equality"] is True and identity["equality_status"] == "proved_equal"
    unknown = read_formula_analysis(analyze_formula(plan("sin(x)", compare=[plan("x")]),
                                                    run_dir=tmp_path / "unknown"))[1]["equivalence"][0]
    assert unknown["mathematical_equality"] is None and unknown["equality_status"] == "unknown"
    different = read_formula_analysis(analyze_formula(plan("x", compare=[plan("x+0.01")]),
                                                      run_dir=tmp_path / "different"))[1]["equivalence"][0]
    assert different["mathematical_equality"] is False
    assert different["equality_evidence"]["method"] == "exact_rational_counterexample"
    # The real values contain an irrational term. Preserve their exact affine
    # images as expressions; the signed contrast converts without the origin.
    calibrated = plan("sqrt(2)+x", compare=[plan("sqrt(2)+x+1")])
    for source in (calibrated, calibrated["options"]["compare"][0]):
        source["schema"]["unit_coordinates"] = {"columns": {
            "y": {"source_unit": "1", "problem_unit": "1", "scale": -3., "offset": 7., "origin": "calibration"}}}
    exact_run = analyze_formula(calibrated, run_dir=tmp_path / "exact-conversion")

    def forbidden(*args, **kwargs):
        raise AssertionError("Reading exact witness bindings must not execute a predictor or repeat symbolic analysis")

    monkeypatch.setattr("ml_platform_symbolic.formula._sympy_context", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.hypotheses.Prediction.evaluate_working", forbidden)
    row = read_formula_analysis(exact_run)[1]["equivalence"][0]
    counter = row["equality_evidence"]["counterexample"]
    values = counter["bindings"]["values"]
    assert row["equality_status"] == "refuted" and counter["difference_exact"] == "-1"
    assert "sqrt(2)" in counter["left_exact"] and values["left"]["working_exact"] == counter["left_exact"]
    import sympy as sp

    exact_left = sp.sympify(values["left"]["public_exact"])
    exact_right = sp.sympify(values["right"]["public_exact"])
    assert not exact_left.atoms(sp.Float) and values["left"]["conversion_reason"] is None
    assert sp.simplify(-3 * exact_left + 7 - sp.sympify(counter["left_exact"])) == 0
    assert sp.simplify(exact_left - exact_right) == sp.Rational(1, 3)
    assert values["difference"]["public_exact"] == "1/3" and values["difference"]["coordinate_role"] == "difference"
    assert counter["bindings"]["values_role"] == {"left": "left_formula", "right": "right_formula", "difference": "left_minus_right"}
    assert counter["bindings"]["difference_definition"] == "left_minus_right"


def test_empty_common_domain_is_not_usable_equality(tmp_path):
    left = plan("1/x")
    left["schema"]["variables"][0]["domain"] = [0, 0]
    left["options"]["compare"] = [deepcopy(left)]
    comparison = read_formula_analysis(analyze_formula(left, run_dir=tmp_path / "empty"))[1]["equivalence"][0]
    assert comparison["mathematical_equality"] is None and comparison["equality_status"] == "inapplicable"


def test_declared_real_properties_use_quantifiers_and_original_guards(tmp_path):
    properties = [{"id": "positive", "kind": "sign", "relation": "positive", "domain": {"x": [-1, 1]}},
                  {"id": "nonnegative", "kind": "sign", "relation": "nonnegative", "domain": {"x": [-1, 1]}}]
    result = read_formula_analysis(analyze_formula(plan("x*x", properties=properties), run_dir=tmp_path / "signs"))[1]
    positive, nonnegative = result["properties"]
    assert positive["truth"] is False and positive["counterexample"]["value_exact"] == "0"
    positive_binding = positive["counterexample"]["bindings"]
    assert positive_binding["coordinates"] == "public" and positive_binding["inputs"][0]["column"] == "x"
    assert positive_binding["values"]["left"]["public_exact"] == "0"
    assert positive_binding["values_role"] == {"left": "formula_value"} and positive_binding["difference_definition"] is None
    assert positive_binding["feasibility"]["original_guards"] == {"left": "satisfied"}
    assert nonnegative["truth"] is True and nonnegative["status"] == "proved"
    hole = read_formula_analysis(analyze_formula(plan("1/x", properties=[
        {"kind": "defined", "domain": {"x": [-1, 1]}}]), run_dir=tmp_path / "hole-property"))[1]["properties"][0]
    assert hole["truth"] is False and hole["counterexample"]["guards"]
    assert hole["counterexample"]["bindings"]["feasibility"]["original_guards"] == {"left": "violated"}


def test_unvalued_coefficient_family_property_is_not_a_fitted_point(tmp_path):
    coefficients = {"a": {"role": "free", "unit": "1", "bounds": [1, 3]},
                    "b": {"role": "free", "unit": "1", "bounds": [1, 2]}}
    requests = [{"kind": "monotonicity", "variable": "x", "direction": "nondecreasing",
                 "coefficients": "family", "domain": {"x": [0, 10]}},
                {"kind": "sign", "relation": "positive", "coefficients": "family", "domain": {"x": [0, 10]}}]
    result = read_formula_analysis(analyze_formula(plan("a*x/(b+x)", coefficients, properties=requests),
                                                  run_dir=tmp_path / "family-property"))[1]
    assert "prediction" not in result
    assert result["properties"][0]["truth"] is True
    assert result["properties"][1]["truth"] is False, "At x=0 saturation is nonnegative, not positive"
    assert all(p["coefficient_scope"] == "family" for p in result["properties"])


def test_property_settings_are_not_silently_ignored(tmp_path):
    with pytest.raises(ValueError, match="Unsupported setting"):
        analyze_formula(plan("x", properties=[{"kind": "defined", "relation": "positive"}]), run_dir=tmp_path / "invalid")
    source = plan("x", properties=[{"kind": "sign", "relation": "positive", "domain": {"x": [-2, 2]}}])
    source["schema"]["variables"][0]["domain"] = [0, 1]
    with pytest.raises(ValueError, match="exceeds"):
        analyze_formula(source, run_dir=tmp_path / "outside")


def test_threshold_roots_and_all_point_extrema_are_explicit(tmp_path):
    source = plan("2*x", boundaries=[{"kind": "roots", "variable": "x", "interval": [0, 3], "value": {"value": 4, "unit": "1"}}])
    run = analyze_formula(source, run_dir=tmp_path / "threshold")
    assert read_formula_analysis(run)[1]["boundaries"][0]["expression"] == "{2}"
    run = analyze_formula(plan("1", boundaries=[{"kind": "extrema", "variable": "x", "interval": [0, 3]}]),
                          run_dir=tmp_path / "constant")
    result = read_formula_analysis(run)[1]["boundaries"][0]
    assert result["outcome"] == "ok" and result["locations"] == "Interval(0, 3)"
    assert result["minimum"] == result["maximum"] == "1"


@pytest.mark.parametrize("expression", ["a*x", "a*x*x", "a*sin(x)", "a"])
def test_root_answers_retain_zero_coefficient_fibers(tmp_path, expression):
    import sympy as sp

    source = plan(expression, {"a": {"role": "free", "unit": "1", "bounds": [-1, 1]}},
                  boundaries=[{"kind": "roots", "variable": "x", "interval": [-1, 1]}])
    answer = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "roots"))[1]["boundaries"][0]
    a, x = sp.symbols("a x", real=True)
    roots = sp.sympify(answer["display_expression"], locals={"a": a, "x": x})
    assert answer["outcome"] == "ok" and answer["coefficient_cases_complete"] is True
    # ConditionSet.subs intentionally leaves numeric replacements in its
    # condition unchanged in SymPy; xreplace binds the saved free coefficients.
    assert roots.xreplace({a: sp.S.Zero}) == sp.Interval(-1, 1)
    assert roots.xreplace({a: sp.S.One}) == (sp.S.EmptySet if expression == "a" else sp.FiniteSet(0))
    assert answer["conditional"] is True
    assert "a = 0" in [case["condition"] for case in answer["display_coefficient_cases"]]


def test_root_answers_cover_polynomial_degree_changes_and_nonzero_bounds(tmp_path):
    import sympy as sp

    for index, expression in enumerate(("a*x+b", "a*x*x+b*x+c")):
        names = ("a", "b") if index == 0 else ("a", "b", "c")
        parameters = {name: {"role": "free", "unit": "1", "bounds": [-2, 2]} for name in names}
        source = plan(expression, parameters,
                      boundaries=[{"kind": "roots", "variable": "x", "interval": [-2, 2]}])
        answer = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / str(index)))[1]["boundaries"][0]
        a, b, c, x = sp.symbols("a b c x", real=True)
        roots = sp.sympify(answer["display_expression"], locals={"a": a, "b": b, "c": c, "x": x})
        assert answer["outcome"] == "ok" and answer["coefficient_cases_complete"] is True
        assert roots.xreplace({a: sp.S.Zero, b: sp.S.Zero, c: sp.S.Zero}) == sp.Interval(-2, 2)
        assert roots.xreplace({a: sp.S.Zero, b: sp.S.One, c: sp.S.One}) == (sp.S.EmptySet if index == 0 else sp.FiniteSet(-1))
    source = plan("a*x", {"a": {"role": "free", "unit": "1", "bounds": [1, 2]}},
                  boundaries=[{"kind": "roots", "variable": "x", "interval": [-1, 1]}])
    answer = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "nonzero"))[1]["boundaries"][0]
    assert answer["outcome"] == "ok" and answer["expression"] == "{0}"
    assert answer["coefficient_cases_complete"] is True


def test_unsolved_coefficient_roots_preserve_original_equation(tmp_path):
    source = plan("x**3+a*x+1", {"a": {"role": "free", "unit": "1", "bounds": [-1, 1]}},
                  boundaries=[{"kind": "roots", "variable": "x", "interval": [-2, 2]}])
    answer = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "unsolved"))[1]["boundaries"][0]
    assert answer["outcome"] == "unavailable" and answer["coefficient_cases_complete"] is False
    assert "ConditionSet" in answer["expression"] and "p0" in answer["expression"]


@pytest.mark.parametrize("expression", ["x**(1/3)", "x**(2/3)", "0*x**(1/3)", "(x**(1/3))**0"])
def test_ordinary_power_retains_original_real_domain_before_cancellation(tmp_path, expression):
    import sympy as sp

    source = plan(expression, boundaries=[
        {"kind": "integral", "variable": "x", "interval": [-1, 1]},
        {"kind": "roots", "variable": "x", "value": -1, "interval": [-1, 1]},
    ])
    source["schema"]["variables"][0]["domain"] = [-2, 2]
    run = analyze_formula(source, run_dir=tmp_path / "powers")
    result = read_formula_analysis(run)[1]
    integral, roots = result["boundaries"]
    x = sp.Symbol("x", real=True)
    domain = sp.sympify(roots["display_admissible_domain"], locals={"x": x})
    assert domain.contains(-1) is sp.false and domain.contains(0) is sp.true
    assert integral["outcome"] == "unavailable" and "missing_interval_set" in integral
    assert sp.sympify(roots["display_expression"], locals={"x": x}).contains(-1) is sp.false
    _, valid = load_prediction(run / "prediction.json").evaluate_working(np.array([[-1.], [0.], [1.]]))
    assert valid.tolist() == [False, True, True]


@pytest.mark.parametrize(("expression", "interval", "integral"), [
    ("rootn(x,3)", [-1, 1], "0"), ("x**3", [-1, 1], "0"),
    ("x**(1/3)", [0, 1], "3/4"), ("sqrt(x)", [0, 1], "2/3"),
])
def test_real_root_integer_power_and_nonnegative_power_domains(tmp_path, expression, interval, integral):
    source = plan(expression, boundaries=[{"kind": "integral", "variable": "x", "interval": interval}])
    if expression == "rootn(x,3)":
        source.pop("expression")
        source["equation"] = {"schema_version": 3, "arithmetic": "strict_real", "parameters": {},
                              "ast": {"op": "rootn", "args": [{"var": "x0"}, {"const": 3}]}}
    answer = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "valid"))[1]["boundaries"][0]
    assert answer["outcome"] == "ok" and answer["expression"] == integral


def test_variable_power_preserves_valid_negative_integer_fiber(tmp_path):
    import sympy as sp

    source = plan("x**x", boundaries=[{"kind": "roots", "variable": "x", "value": -1, "interval": [-2, -.5]}])
    source["schema"]["variables"][0]["domain"] = [-2, 2]
    run = analyze_formula(source, run_dir=tmp_path / "discrete")
    answer = read_formula_analysis(run)[1]["boundaries"][0]
    x = sp.Symbol("x", real=True)
    domain = sp.sympify(answer["display_admissible_domain"], locals={"x": x})
    roots = sp.sympify(answer["display_expression"], locals={"x": x})
    assert domain.contains(-1) is sp.true and roots.contains(-1) is sp.true
    assert domain.contains(sp.Rational(-3, 2)) is sp.false
    values, valid = load_prediction(run / "prediction.json").evaluate_working(np.array([[-1.], [-1.5]]))
    assert valid.tolist() == [True, False] and values[0] == -1


def test_monotonicity_answers_order_not_strict_derivative_sign(tmp_path):
    for index, expression in enumerate(("x*x*x", "sqrt(x)")):
        query = {"kind": "monotonicity", "variable": "x", "direction": "increasing", "domain": {"x": [0, 1]}}
        result = read_formula_analysis(analyze_formula(plan(expression, properties=[query]),
                                                       run_dir=tmp_path / str(index)))[1]
        assert result["properties"][0]["truth"] is True
        assert "counterexample" not in result["properties"][0]


def test_monotonicity_across_holes_has_an_ordered_pair_counterexample(tmp_path):
    from fractions import Fraction

    query = {"kind": "monotonicity", "variable": "x", "direction": "nonincreasing",
             "domain": {"x": [-1, 1]}, "domain_policy": "admissible"}
    result = read_formula_analysis(analyze_formula(plan("1/x", properties=[query]), run_dir=tmp_path / "hole"))[1]
    value = result["properties"][0]
    assert value["truth"] is False
    witness = value["counterexample"]
    a, b = witness["left"], witness["right"]
    assert Fraction(a["coordinates"]["v0"]) < Fraction(b["coordinates"]["v0"])
    assert Fraction(a["value_exact"]) < Fraction(b["value_exact"])
    assert [point["point"] for point in witness["bindings"]["inputs"]] == ["left", "right"]
    assert [point["public_exact"] for point in witness["bindings"]["inputs"]] == [
        a["coordinates"]["v0"], b["coordinates"]["v0"]]
    assert witness["bindings"]["feasibility"]["original_guards"] == {"left": "satisfied"}
    assert witness["bindings"]["values_role"] == {"left": "first_point", "right": "second_point", "difference": "second_minus_first"}
    assert witness["bindings"]["difference_definition"] == "second_minus_first"
    assert Fraction(witness["difference_exact"]) == Fraction(b["value_exact"]) - Fraction(a["value_exact"])


def test_whole_domain_property_does_not_silently_remove_a_hole(tmp_path):
    query = {"kind": "sign", "relation": "nonnegative", "domain": {"x": [0, 1]}}
    whole = read_formula_analysis(analyze_formula(plan("1/x", properties=[query]), run_dir=tmp_path / "whole"))[1]
    admissible = read_formula_analysis(analyze_formula(plan("1/x", properties=[{**query, "domain_policy": "admissible"}]),
                                                      run_dir=tmp_path / "admissible"))[1]
    assert whole["properties"][0]["truth"] is False
    assert whole["properties"][0]["declared_domain_defined"] is False
    assert admissible["properties"][0]["truth"] is True
