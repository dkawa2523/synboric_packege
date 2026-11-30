"""Real claims retain frozen coordinates, original holes and shared feasible bounds."""

from copy import deepcopy
from fractions import Fraction

import numpy as np
import pytest
from ml_platform_symbolic.formula import analyze_formula, read_formula_analysis
from test_formula_analysis import plan


def analyze(source, directory):
    return read_formula_analysis(analyze_formula(source, run_dir=directory))[1]


@pytest.mark.parametrize("changed", ["right_state", "right_index", "right_binding", "request_tolerance", "request_domain", "right_prediction", "counterexample_binding"])
def test_frozen_comparison_reader_rejects_rehashed_binding_mismatch(tmp_path, changed):
    from ml_platform_symbolic.data import digest, read_json, write_json
    from ml_platform_symbolic.formula import read_formula_request

    tolerance = {"absolute": .1, "relative": 0., "unit": "1"}
    run = analyze_formula(plan("x", compare=[{"source": plan("2*x"), "tolerance": tolerance}, plan("3*x")]),
                          run_dir=tmp_path / "comparison")
    result = read_json(run / "result.json")
    request = read_json(run / "request.json")
    if changed == "right_state":
        # A rehashed pool must still match the exact original right declaration.
        from ml_platform_symbolic.hypothesis_storage import pack_hypotheses, unpack_hypotheses

        formulas = unpack_hypotheses(result["comparison_formulas"])
        formulas[0]["equation"]["ast"] = {"const": 7.}
        result["comparison_formulas"] = pack_hypotheses(formulas)
    elif changed == "right_index":
        request["compare"][0]["right_index"] = 1
    elif changed == "right_binding":
        result["equivalence"][0]["right_binding"] = deepcopy(result["equivalence"][0]["left_binding"])
    elif changed == "request_tolerance":
        request["compare"][0]["tolerance"]["absolute"] = 100.
    elif changed == "request_domain":
        request["compare"][0]["domain"] = {"x": [-1, 1]}
    elif changed == "counterexample_binding":
        result["equivalence"][0]["equality_evidence"]["counterexample"]["bindings"]["inputs"][0]["public_exact"] = "123"
    else:
        prediction_path = run / result["comparison_predictions"][0]["prediction"]
        prediction = read_json(prediction_path)
        prediction["metadata"]["formula_declaration_sha256"] = "0" * 64
        write_json(prediction_path, prediction)
    write_json(run / "result.json", result)
    write_json(run / "request.json", request)
    manifest = read_json(run / "manifest.json")
    for filename in ("result.json", "request.json"):
        manifest["files"][filename] = digest(run / filename)
    if changed == "right_prediction":
        manifest["files"][prediction_path.relative_to(run).as_posix()] = digest(prediction_path)
    write_json(run / "manifest.json", manifest)
    with pytest.raises(ValueError, match="binding"):
        read_formula_analysis(run)
    with pytest.raises(ValueError, match="binding"):
        read_formula_request(run)


@pytest.mark.parametrize("options, message", [
    ({"paths": [{"id": "bad", "at": {"x": 0.}, "direction": {"x": 0.}, "steps": [0.], "path_unit": "1"}]}, "direction"),
    ({"surfaces": [{"id": "bad", "at": {"x": 0.}, "axes": []}]}, "two distinct"),
    ({"stability": {"precision": 2}}, "precision"),
    ({"stability": {"input_steps": {"x": {"value": .1, "unit": "m"}}}}, "[Uu]nit|dimension|incompatible"),
    ({"stability": {"parameter_states": [{"id": "bad", "values": {"a": 4.}}]}}, "bounds"),
])
def test_unvalued_formula_validates_requests_without_dummy_coefficients(tmp_path, options, message):
    source = plan("a*x", {"a": {"role": "free", "unit": "1", "bounds": [0., 3.]}}, **options)
    with pytest.raises(ValueError, match=message):
        analyze_formula(source, run_dir=tmp_path / "invalid-request")


def test_misplaced_requests_and_competing_formula_inputs_are_rejected(tmp_path):
    source = plan("x")
    with pytest.raises(ValueError, match="Unknown formula input setting"):
        analyze({**source, "quantities": {"Q": {"unit": "1", "definition": {"prediction_at": {"x": 0}}}}},
                tmp_path / "misplaced")
    with pytest.raises(ValueError, match="exactly one"):
        analyze({**source, "equation": {"schema_version": 3, "ast": {"const": 2}, "parameters": {}}},
                tmp_path / "competing")


def test_identical_guard_text_with_different_bound_coefficients_is_not_same_domain(tmp_path):
    def source(value):
        return plan("(x-a)/(x-a)", {"a": {"role": "fixed", "unit": "1", "value": value}})

    left = source(1.)
    left["options"]["compare"] = [source(2.)]
    row = analyze(left, tmp_path / "holes")["equivalence"][0]
    assert row["mathematical_equality"] is True, "Both equal one on their common real domain"
    assert row["same_guard_descriptions"] is True
    assert row["same_bound_domain_conditions"] is False
    assert row["domain_equivalence"] == "Not established"
    assert row["domain_evidence"]["left_conditions"] != row["domain_evidence"]["right_conditions"]


def test_cancelled_tangent_retains_its_original_real_poles(tmp_path):
    query = {"kind": "defined", "domain": {"x": [-2, 2]}}
    row = analyze(plan("tan(x)-tan(x)+1", properties=[query], forms=["cancel"], compare=[plan("1")]),
                  tmp_path / "tangent")
    property_ = row["properties"][0]
    # The original real function is undefined at +/-pi/2. Fixed SymPy may
    # leave the finite-interval/ImageSet inclusion unresolved; it must not prove
    # the entire interval defined or erase that unresolved pole set.
    assert property_["status"] in {"refuted", "unknown"}
    assert property_["declared_domain_defined"] is not True
    assert "pi/2" in property_["admissible_real_domain"]
    assert any(g["expression"].get("op") == "cos" and g["relation"] == "nonzero" for g in row["conditions"])
    comparison = row["equivalence"][0]
    assert comparison["mathematical_equality"] is True
    assert comparison["same_bound_domain_conditions"] is False
    assert comparison["domain_equivalence"] == "Not established"
    derived = row["transformations"][0]["equation"]
    assert any(g["expression"].get("op") == "cos" for g in derived["guards"])


def test_family_property_and_comparison_use_shared_alias_bounds(tmp_path):
    parameters = {"a": {"role": "free", "unit": "1", "bounds": [-2, 2]},
                  "alias": {"role": "shared", "tied_to": "a", "unit": "1", "bounds": [0, 1]}}
    left = plan("a*x", parameters, properties=[{
        "kind": "sign", "relation": "nonnegative", "coefficients": "family", "domain": {"x": [0, 1]}}])
    left["schema"]["variables"][0]["domain"] = [0, 1]
    right = deepcopy(left)
    right["expression"] = "0"
    right["options"] = {}
    left["options"]["compare"] = [right]
    result = analyze(left, tmp_path / "alias")
    assert result["properties"][0]["truth"] is True
    admissibility = result["properties"][0]["coefficient_admissibility"]
    assert admissibility["coefficient_bounds"] == {"a": [0, 1]}
    assert admissibility["coefficient_units"] == {"a": "1", "alias": "1"}
    counterexample = result["equivalence"][0]["equality_evidence"]["counterexample"]
    witness = counterexample["coordinates"]
    assert 0 <= Fraction(witness["p0"]) <= 1
    for coefficients in counterexample["bindings"]["coefficients"].values():
        bound = {item["name"]: item for item in coefficients}
        assert bound["a"]["value_exact"] == bound["alias"]["value_exact"] == witness["p0"]
        assert bound["alias"]["symbol"] == "p0" and bound["alias"]["tied_to"] == "a"
        assert bound["alias"]["role"] == "shared" and bound["a"]["unit"] == "1"


@pytest.mark.parametrize("alias_bounds", [[1, 2], [2, 3]])
def test_fixed_or_empty_shared_bound_intersection_is_not_a_false_family_witness(tmp_path, alias_bounds):
    parameters = {"a": {"role": "free", "unit": "1", "bounds": [0, 1]},
                  "alias": {"role": "shared", "tied_to": "a", "unit": "1", "bounds": alias_bounds}}
    left = plan("a*x", parameters, properties=[{
        "kind": "sign", "relation": "negative", "coefficients": "family", "domain": {"x": [0, 1]}}])
    right = deepcopy(left)
    right["expression"], right["options"] = "0", {}
    left["options"]["compare"] = [right]
    result = analyze(left, tmp_path / "unresolved")
    assert result["properties"][0]["status"] == "unknown"
    assert result["equivalence"][0]["equality_status"] == "unknown"
    assert "counterexample" not in result["properties"][0]
    unresolved = result["properties"][0]["coefficient_admissibility"]
    assert "coefficient_bounds" not in unresolved
    assert unresolved["declared_bounds"] == {
        "a": {"bounds": [0, 1], "tied_to": None, "unit": "1"},
        "alias": {"bounds": alias_bounds, "tied_to": "a", "unit": "1"}}


@pytest.mark.parametrize("alias_bounds", [[0, 1], [1, 3]])
def test_known_fixed_alias_bounds_constrain_a_family_with_unvalued_free_coefficients(tmp_path, alias_bounds):
    source = plan("alias*x+b", {
        "a": {"role": "fixed", "value": 2., "unit": "1", "bounds": [0, 3]},
        "alias": {"role": "shared", "tied_to": "a", "unit": "1", "bounds": alias_bounds},
        "b": {"role": "free", "unit": "1", "bounds": [0, 1]}},
        properties=[{"kind": "sign", "relation": "negative", "coefficients": "family"}],
        quantities={"fixed_a": {"unit": "1", "definition": {"expression": "a"}}})
    source["schema"]["variables"][0]["domain"] = [0, 1]
    right = deepcopy(source)
    right["expression"], right["options"] = "0", {}
    source["options"]["compare"] = [right]
    result = analyze(source, tmp_path / "fixed-alias")
    assert result["missing_parameters"] == ["b"] and "prediction" not in result
    property_, pair, quantity = result["properties"][0], result["equivalence"][0], result["quantities"][0]
    if alias_bounds == [0, 1]:
        assert property_["status"] == "unknown" and property_["truth"] is None
        assert property_["coefficient_admissibility"]["nonempty_status"] == "unknown"
        assert property_["coefficient_admissibility"]["declared_bounds"]["alias"]["bounds"] == alias_bounds
        assert pair["equality_status"] == "unknown"
        assert "counterexample" not in property_ and "counterexample" not in pair["equality_evidence"]
        assert quantity["status"] == "unavailable" and quantity["valid"] is False
        assert "compiled_definition" not in quantity and "coefficient_family" not in quantity
        assert "a=2.0" in quantity["reason"] and "alias" in quantity["reason"] and "[0, 1]" in quantity["reason"]
    else:
        assert property_["status"] == "refuted" and property_["truth"] is False
        assert pair["equality_status"] == "refuted"
        assert quantity["valid"] and quantity["value"] == 2.
        family = quantity["coefficient_family"]
        assert family["status"] == family["nonempty_status"] == "proved" and family["constant_value"] == 2.


@pytest.mark.parametrize(("scale", "offset"), [(2., 0.), (-2., 2.)])
def test_public_property_and_boundary_bounds_use_saved_calibration(tmp_path, scale, offset):
    source = plan("x-3", properties=[{"kind": "sign", "relation": "nonpositive"}], boundaries=[
        {"kind": "roots", "variable": "x", "interval": [0, 1]}])
    source["schema"]["variables"][0]["domain"] = [0, 2]
    source["schema"]["unit_coordinates"] = {"columns": {
        "x": {"source_unit": "1", "problem_unit": "1", "scale": scale, "offset": offset, "origin": "calibration"}}}
    result = analyze(source, tmp_path / "calibration")
    assert result["properties"][0]["truth"] is True
    assert result["properties"][0]["declared_input_domains"]["x"] == ["0", "1"]
    assert result["boundaries"][0]["declared_input_domains"]["x"] == ["0", "1"]
    outside = deepcopy(source)
    outside["options"]["properties"][0]["domain"] = {"x": [0, 2]}
    with pytest.raises(ValueError, match="exceeds"):
        analyze(outside, tmp_path / "outside")


def test_source_geometry_box_is_part_of_the_property_domain(tmp_path):
    source = plan("x", properties=[{"kind": "sign", "relation": "nonnegative"}])
    source["schema"]["input_geometry"] = {
        "schema_version": 1, "source_variables": deepcopy(source["schema"]["variables"]),
        "domain": {"kind": "box", "columns": ["x"], "bounds": [[0, 1]]}}
    result = analyze(source, tmp_path / "box")
    assert result["properties"][0]["truth"] is True
    assert result["properties"][0]["declared_input_domains"]["x"] == ["0", "1"]


def test_nested_axis_regions_and_execution_bounds_are_exact_for_properties_and_comparison(tmp_path):
    source = plan("x", properties=[{"kind": "sign", "relation": "positive"}])
    source["schema"]["variables"][0]["domain"] = [-10, 10]
    source["schema"]["input_geometry"] = {
        "schema_version": 1, "source_variables": deepcopy(source["schema"]["variables"]),
        "domain": {"kind": "intersection", "columns": ["x"], "regions": [
            {"kind": "box", "columns": ["x"], "bounds": [[-3, 3]]},
            {"kind": "intersection", "columns": ["x"], "regions": [
                {"kind": "observed", "columns": ["x"], "bounds": [[-2, 2]]},
                {"kind": "box", "columns": ["x"], "bounds": [[1, 2]]}]}]}}
    source["schema"]["execution_domain"] = {"kind": "box", "columns": ["x"], "bounds": [[1.25, 1.5]]}
    right = deepcopy(source)
    right.update(expression="0", options={})
    source["options"]["compare"] = [right]
    result = analyze(source, tmp_path / "axis-intersection")
    property_ = result["properties"][0]
    assert property_["status"] == "proved" and property_["truth"] is True
    assert property_["declared_input_domains"]["x"] == ["5/4", "3/2"]
    comparison = result["equivalence"][0]
    assert comparison["equality_status"] == "refuted"
    witness = Fraction(comparison["equality_evidence"]["counterexample"]["coordinates"]["v0"])
    assert Fraction(5, 4) <= witness <= Fraction(3, 2)
    from ml_platform_symbolic.hypotheses import load_prediction

    declaration, _ = read_formula_analysis(tmp_path / "axis-intersection")
    prediction = load_prediction(tmp_path / "axis-intersection" / "prediction.json")
    assert prediction.schema == declaration["schema"]
    values, valid = prediction.evaluate_working(np.array([[1.], [1.25], [1.5], [2.]]))
    assert valid.tolist() == [False, True, True, False]
    np.testing.assert_array_equal(values[valid], [1.25, 1.5])


@pytest.mark.parametrize(("scale", "offset", "public_exact"), [(-2., 10., "4"), (-3., 10., "8/3")])
def test_negative_calibration_keeps_comparison_working_and_property_public_bounds_once(tmp_path, scale, offset, public_exact):
    source = plan("x-4", properties=[{"kind": "sign", "relation": "negative"}])
    source["schema"]["variables"][0]["domain"] = [2, 2]
    source["schema"]["input_geometry"] = {
        "schema_version": 1, "source_variables": deepcopy(source["schema"]["variables"]),
        "domain": {"kind": "observed", "columns": ["x"], "bounds": [[2, 2]]}}
    source["schema"]["execution_domain"] = {"kind": "observed", "columns": ["x"], "bounds": [[2, 2]]}
    source["schema"]["unit_coordinates"] = {"columns": {
        "x": {"source_unit": "1", "problem_unit": "1", "scale": scale, "offset": offset, "origin": "calibration"}}}
    right = deepcopy(source)
    right.update(expression="0", options={})
    source["options"]["compare"] = [right]
    result = analyze(source, tmp_path / "negative-calibration")
    assert result["properties"][0]["truth"] is True
    assert result["properties"][0]["declared_input_domains"]["x"] == [public_exact, public_exact]
    comparison = result["equivalence"][0]
    assert comparison["equality_status"] == "refuted"
    witness = comparison["equality_evidence"]["counterexample"]
    assert witness["coordinates"] == {"v0": "2"} and witness["left_exact"] == "-2"
    [point] = witness["bindings"]["inputs"]
    assert point["symbol"] == "v0" and point["variable_id"] == "x0" and point["column"] == "x"
    assert point["working_exact"] == "2" and point["public_exact"] == public_exact
    assert point["working_unit"] == point["public_unit"] == "1" and point["conversion_reason"] is None
    assert Fraction(point["public_exact"]) * Fraction(scale) + Fraction(offset) == 2
    assert witness["bindings"]["feasibility"]["original_guards"] == {"left": "satisfied", "right": "satisfied"}


def test_rational_interior_witness_survives_boundary_midpoint_agreement_and_original_hole(tmp_path):
    source = plan("(x-0.25)*(x-0.5)*(x-0.75)*(x-7/20)/(x-7/20)")
    source["schema"]["variables"][0]["domain"] = [-2, 2]
    source["schema"]["input_geometry"] = {
        "schema_version": 1, "source_variables": deepcopy(source["schema"]["variables"]),
        "domain": {"kind": "observed", "columns": ["x"], "bounds": [[0, 1]]}}
    source["schema"]["execution_domain"] = {"kind": "box", "columns": ["x"], "bounds": [[.25, .75]]}
    right = deepcopy(source)
    right["expression"] = "0"
    source["options"] = {"compare": [right]}
    row = analyze(source, tmp_path / "interior-witness")["equivalence"][0]
    assert row["equality_status"] == "refuted" and row["mathematical_equality"] is False
    witness = row["equality_evidence"]["counterexample"]
    value = Fraction(witness["coordinates"]["v0"])
    assert Fraction(1, 4) < value < Fraction(3, 4)
    assert value not in {Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(7, 20)}
    expected = (value - Fraction(1, 4)) * (value - Fraction(1, 2)) * (value - Fraction(3, 4))
    assert expected != 0 and Fraction(witness["left_exact"]) == expected
    assert Fraction(witness["right_exact"]) == 0 and Fraction(witness["difference_exact"]) == expected
    assert row["equality_evidence"]["method"] == "exact_rational_counterexample"


def test_row_bearing_observed_region_is_not_replaced_by_its_axis_bounds(tmp_path):
    source = plan("x-z", properties=[{"kind": "defined"}])
    source["schema"]["variables"] = [{"id": name, "column": name, "unit": "1", "domain": [-1, 1]}
                                       for name in ("x", "z")]
    source["schema"]["input_geometry"] = {
        "schema_version": 1, "source_variables": deepcopy(source["schema"]["variables"]),
        "domain": {"kind": "observed", "columns": ["x", "z"], "bounds": [[-1, 1], [-1, 1]],
                   "equalities": {"matrix": [[1., -1.]], "rhs": [0.], "atol": [0.]}}}
    right = deepcopy(source)
    right.update(expression="0", options={})
    source["options"]["compare"] = [right]
    result = analyze(source, tmp_path / "coupled")
    assert result["properties"][0]["status"] == "proved"
    assert result["properties"][0]["reduced_expression_exact"] == "0"
    assert result["equivalence"][0]["equality_status"] == "proved_equal"
    assert result["equivalence"][0]["domain_evidence"]["joint_input_premises"]["equalities"] == ["v0 - v1 = 0"]
    assert "counterexample" not in result["equivalence"][0]["equality_evidence"]


def test_working_comparison_does_not_use_an_unrelated_source_box_for_a_chart(tmp_path):
    source = plan("u", properties=[{"kind": "defined"}])
    source["schema"]["variables"] = [{"id": "u", "column": "u", "unit": "1"},
                                       {"id": "v", "column": "v", "unit": "1"}]
    source["schema"]["input_geometry"] = {
        "schema_version": 1,
        "source_variables": [{"id": "x", "column": "x", "unit": "1"}, {"id": "z", "column": "z", "unit": "1"}],
        "domain": {"kind": "box", "columns": ["x", "z"], "bounds": [[0, 1], [0, 1]]},
        "map": {"kind": "affine_chart", "source_columns": ["x", "z"], "target_columns": ["u", "v"],
                "source_space": "source", "target_space": "working",
                "source_units": {"x": "1", "z": "1"}, "target_units": {"u": "1", "v": "1"},
                "forward": {"matrix": [[1, 1], [1, -1]], "offset": [0, 0]},
                "inverse": {"matrix": [[.5, .5], [.5, -.5]], "offset": [0, 0]}}}
    right = deepcopy(source)
    right["expression"] = "0"
    source["options"]["compare"] = [right]
    result = analyze(source, tmp_path / "chart")
    assert result["properties"][0]["status"] == "proved"
    row = result["equivalence"][0]
    assert row["equality_status"] == "refuted"
    counterexample = row["equality_evidence"]["counterexample"]
    u, v = [Fraction(counterexample["coordinates"][f"v{i}"]) for i in range(2)]
    x, z = (u + v) / 2, (u - v) / 2
    assert 0 <= x <= 1 and 0 <= z <= 1 and u != 0
    assert Fraction(counterexample["left_exact"]) == x + z
    source["options"]["compare"] = [{"source": right, "domain": {"x": [0, 1], "z": [0, 1]}}]
    explicit = analyze(source, tmp_path / "explicit-chart")["equivalence"][0]
    assert explicit["outcome"] == "unavailable" and "chart-free" in explicit["reason"]
    assert "mathematical_equality" not in explicit


def test_common_affine_domain_controls_properties_and_quantities(tmp_path):
    constant = {"kind": "range", "bounds": [{"value": 1, "unit": "1"}, {"value": 1, "unit": "1"}]}
    source = plan("x+z", properties=[constant, {"kind": "defined"}])
    variables = [{"id": name, "column": name, "unit": "1", "domain": [0, 1]} for name in ("x", "z")]
    source["schema"]["variables"] = variables
    source["schema"]["input_geometry"] = {"schema_version": 1, "source_variables": deepcopy(variables),
        "domain": {"kind": "affine", "columns": ["x", "z"], "bounds": [[0, 1], [0, 1]],
                   "equalities": {"matrix": [[1, 1]], "rhs": [1], "atol": [0]}}}
    source["options"]["quantities"] = {"response": {"definition": {"prediction_at": {"x": .25, "z": .75}}, "unit": "1"}}
    result = analyze(source, tmp_path / "joint")
    value, defined = result["properties"]
    assert value["status"] == defined["status"] == "proved" and value["enclosure"] == ["1", "1"]
    assert sum(Fraction(coordinate) for coordinate in value["nonempty_witness"].values()) == 1
    [quantity] = result["quantities"]
    assert quantity["value"] == 1.0 and quantity["coefficient_family"]["constant_expression"] == "1"
    assert quantity["coefficient_family"]["model_real_input_existence"]["point_working_exact"] == {"x": "1/4", "z": "3/4"}

    hole = deepcopy(source)
    hole["expression"] = "(x+z-1)/(x+z-1)"
    property = analyze(hole, tmp_path / "hole")["properties"][1]
    assert property["status"] == "refuted"
    assert sum(Fraction(value) for value in property["counterexample"]["coordinates"].values()) == 1

    band = deepcopy(source)
    band["schema"]["input_geometry"]["domain"]["equalities"]["atol"] = [0.125]
    band["options"]["properties"] = [{**constant, "at": {"x": .5}}]
    [value] = analyze(band, tmp_path / "physical-band")["properties"]
    assert value["status"] == "refuted"
    assert value["counterexample"]["value_exact"] == "7/8"

    empty = deepcopy(source)
    empty["options"]["properties"] = [{**constant, "at": {"x": 0, "z": 0}}]
    [value] = analyze(empty, tmp_path / "empty")["properties"]
    assert value["status"] == "inapplicable" and value["truth"] is None


@pytest.mark.parametrize("expression", ["1/(x-x)", "1/0"])
@pytest.mark.parametrize(("kind", "policy"), [
    ("defined", "whole"), ("sign", "whole"), ("monotonicity", "whole"),
    ("sign", "admissible"), ("monotonicity", "admissible"),
])
def test_nowhere_defined_expression_is_a_mathematical_result_not_a_setting_error(tmp_path, kind, policy, expression):
    request = {"kind": kind, "domain": {"x": [-1, 1]}, "domain_policy": policy}
    if kind == "sign":
        request["relation"] = "positive"
    elif kind == "monotonicity":
        request.update(variable="x", direction="increasing")
    row = analyze(plan(expression, properties=[request]), tmp_path / "undefined")["properties"][0]
    assert row["status"] == ("refuted" if policy == "whole" else "inapplicable")
    if policy == "whole":
        assert row["truth"] is False
    assert row["coefficient_admissibility"]["status"] == "proved"


def _frozen_source(tmp_path, *, valued=False, condition=None, target_domain=None):
    parameters = {"a": {"role": "free", "unit": "1", "bounds": [-1, 1]}}
    if valued:
        parameters["a"]["value"] = 0.
    source = plan("a*x", parameters)
    source["schema"]["variables"][0]["domain"] = [0, 1]
    if target_domain is not None:
        source["schema"]["target"]["domain"] = target_domain
    declaration, _ = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "declaration"))
    declaration["source"] = {"subject": {"id": "original", "state_sha256": "a" * 64},
                             "source_constraints": {} if condition is None else condition}
    return declaration


@pytest.mark.parametrize("wrapped", [False, True])
def test_complete_comparison_declaration_keeps_source_provenance_distinct_from_settings(tmp_path, wrapped):
    from ml_platform_symbolic.data import value_digest
    from ml_platform_symbolic.formula import read_formula_request

    left = _frozen_source(tmp_path, valued=True)
    right = deepcopy(left)
    right["id"] = "other"
    right["source"]["subject"] = {"id": "other", "state_sha256": "b" * 64}
    right["source"]["metadata"] = {"origin": "independent frozen declaration"}
    expected = deepcopy(right)
    comparison = {"source": right, "domain": {"x": [0, 1]}} if wrapped else right
    left["options"] = {"compare": [comparison]}
    directory = analyze_formula(left, run_dir=tmp_path / "comparison")
    _, result = read_formula_analysis(directory)
    row, = result["equivalence"]
    # Both independently bound a=0 give the zero function. The RHS source is
    # declaration provenance; only the explicit wrapper restricts comparison D.
    assert row["equality_status"] == "proved_equal"
    assert row["right_binding"]["declaration_sha256"] == value_digest(expected)
    replay, = read_formula_request(directory)["compare"]
    assert replay["source"] == expected and right == expected
    if wrapped:
        assert replay["domain"] == {"x": [0, 1]}
        assert row["whole_domain_substitution"]["status"] == "proved"
    else:
        assert "domain" not in replay and "comparison_domain" not in row


@pytest.mark.parametrize("scope", ["fixed", "family"])
def test_source_response_condition_does_not_license_an_outer_box_counterexample(tmp_path, scope):
    condition = {"points": [{"x": 1.}], "bounds": [0., None], "enforcement": "hard"}
    source = _frozen_source(tmp_path, valued=scope == "fixed", condition=condition)
    source["options"] = {"properties": [{"kind": "sign", "relation": "nonnegative",
                                          "coefficients": scope}]}
    row = analyze(source, tmp_path / "property")["properties"][0]
    assert row["status"] == "unknown" and row["truth"] is None
    assert "counterexample" not in row
    assert condition in row["coefficient_admissibility"]["conditions"]
    if scope == "family":
        # a=-1 refutes only the larger box. The original hard condition
        # excludes it, so this is explicitly not a witness against that family.
        proxy = row["outer_box_evidence"]["counterexample"]["coordinates"]
        assert Fraction(proxy["p0"]) < 0
        assert not row["conditional_sufficient_proof"]
    else:
        assert row["conditional_sufficient_proof"]


def test_box_proof_is_preserved_conditionally_without_asserting_nonempty_source_family(tmp_path):
    source = _frozen_source(tmp_path, condition={"checks": [{"kind": "nonnegative"}], "enforcement": "hard"})
    source["equation"]["ast"] = {"op": "mul", "args": [{"param": "a"}, {"param": "a"}]}
    source["options"] = {"properties": [{"kind": "sign", "relation": "nonnegative", "coefficients": "family"}]}
    row = analyze(source, tmp_path / "sufficient")["properties"][0]
    assert row["status"] == "unknown" and row["coefficient_admissibility"]["nonempty_status"] == "unknown"
    assert row["conditional_sufficient_proof"] and row["outer_box_evidence"]["truth"] is True


def test_coefficient_guard_is_not_a_domain_violation_at_an_inadmissible_state(tmp_path):
    source = plan("a*x", {"a": {"role": "free", "unit": "1", "bounds": [-1, 1]}})
    source["schema"]["variables"][0]["domain"] = [0, 1]
    source.pop("expression")
    source["equation"] = {"schema_version": 3, "ast": {"op": "mul", "args": [{"param": "a"}, {"var": "x0"}]},
                          "guards": [{"relation": "closed", "expression": {"param": "a"}, "lower": 0., "upper": 1.}]}
    source["options"] = {"properties": [{"kind": "sign", "relation": "nonnegative", "coefficients": "family"}]}
    result = analyze(source, tmp_path / "guard")
    guard, = [item for item in result["coefficient_condition_rows"] if item["kind"] == "coefficient_guard"]
    assert guard["text"] == "0.0 <= (a) <= 1.0" and guard["scope"] == "declared_family"
    assert guard["guard"] == source["equation"]["guards"][0] and guard["units"] == {"a": "1"}
    row = result["properties"][0]
    assert row["status"] == "unknown" and "counterexample" not in row
    assert row["outer_box_evidence"]["status"] == "refuted"
    assert row["coefficient_admissibility"]["coefficient_conditions"] == source["equation"]["guards"]
    assert row["coefficient_admissibility"]["coefficient_bounds"] == {"a": [-1, 1]}


def test_family_identity_needs_admissibility_and_preserves_both_frozen_bindings(tmp_path):
    from ml_platform_symbolic.data import value_digest

    source = _frozen_source(tmp_path, condition={"points": [{"x": 1.}], "bounds": [0., None]})
    right = deepcopy(source)
    right["id"] = "other"
    right["source"]["subject"] = {"id": "other", "state_sha256": "b" * 64}
    source["options"] = {"compare": [right]}
    row = analyze(source, tmp_path / "pair")["equivalence"][0]
    assert row["equality_status"] == "unknown" and row["mathematical_equality"] is None
    assert row["family_equivalence"] == "not established"
    assert row["equality_evidence"]["outer_box_evidence"]["mathematical_equality"] is True
    assert row["coefficient_scope"] == "family"
    assert row["left_binding"]["subject"] != row["right_binding"]["subject"]
    assert row["left_binding"]["equation_sha256"] == row["right_binding"]["equation_sha256"]
    assert row["right_binding"]["declaration_sha256"] == value_digest(right)
    unavailable = deepcopy(right)
    unavailable["schema"]["variables"][0]["domain"] = [0, .5]
    source["options"]["compare"] = [unavailable]
    absent = analyze(source, tmp_path / "different-domain")["equivalence"][0]
    assert absent["outcome"] == "unavailable" and absent["left_binding"] and absent["right_binding"]


def test_saved_ast_identity_does_not_establish_empty_normalized_family(tmp_path):
    source = plan("a*x", {"a": {"role": "free", "unit": "1", "bounds": [2, 3],
                                "normalization_group": "sphere", "normalization_norm": 9., "normalization_target": 1.}})
    source["options"] = {"compare": [deepcopy(source)]}
    row = analyze(source, tmp_path / "empty-family")["equivalence"][0]
    assert row["equality_status"] == "unknown" and row["family_equivalence"] == "not established"
    assert row["family_admissibility"]["left"]["nonempty_status"] == "unknown"
    assert row["family_admissibility"]["left"]["normalization_groups"] == {
        "sphere": {"names": ["a"], "norm": 1., "native_norm": 9.}}
    assert row["family_admissibility"]["left"]["coefficient_bounds"] == {"a": [2, 3]}


def test_target_support_and_unknown_provenance_remain_original_family_conditions(tmp_path):
    source = _frozen_source(tmp_path, target_domain=[0., None])
    options = {"properties": [{"kind": "sign", "relation": "nonnegative", "coefficients": "family"}]}
    source["options"] = deepcopy(options)
    row = analyze(source, tmp_path / "target")["properties"][0]
    assert row["status"] == "unknown" and "counterexample" not in row
    assert row["coefficient_admissibility"]["target_support"] == [0., None]
    source = _frozen_source(tmp_path / "unspecified-target")
    source["source"]["source_constraints"] = None
    source["options"] = {**options, "compare": [deepcopy(source)]}
    answer = analyze(source, tmp_path / "unknown-source")
    assert answer["properties"][0]["status"] == "unknown"
    assert answer["equivalence"][0]["family_equivalence"] == "not established"
    assert "provenance" in answer["properties"][0]["reason"]


@pytest.mark.parametrize("answer", [None, "unevaluated"])
def test_an_undecided_exact_coefficient_guard_is_not_an_infeasibility_proof(monkeypatch, answer):
    import sympy as sp
    from ml_platform_symbolic import symbolic_analysis
    from ml_platform_symbolic.formula import _coefficient_admissibility, _declaration

    source = plan("a*x", {"a": {"role": "fixed", "value": 0., "unit": "1"}})
    source.pop("expression")
    source["equation"] = {"schema_version": 3, "ast": {"op": "mul", "args": [{"param": "a"}, {"var": "x0"}]},
                          "guards": [{"relation": "closed", "expression": {"param": "a"}, "lower": 0.}]}
    declaration = _declaration(source)
    # Control only the symbolic decision boundary: neither an unavailable
    # decision nor a still-symbolic relation is the Boolean false certificate.
    unresolved = None if answer is None else sp.Ge(sp.Symbol("undecided", real=True), 0)
    monkeypatch.setattr(symbolic_analysis, "guard_relation", lambda guard, operand: unresolved)
    evidence = _coefficient_admissibility(declaration, family=False)
    assert evidence["status"] == evidence["nonempty_status"] == "unknown"
    assert "unresolved" in evidence["reason"]
    assert evidence["coefficient_conditions"] == declaration["equation"]["guards"]


def test_current_study_response_conditions_are_frozen_with_the_formula_subject(tmp_path):
    from ml_platform_symbolic import bind_formula
    from ml_platform_symbolic.hypotheses import load_prediction

    source = _frozen_source(tmp_path)
    requirement = {"points": [{"x": 1.}], "bounds": [0., None], "enforcement": "hard"}
    application = {"additional": requirement}
    source["source"]["metadata"] = {"constraint_application": application}
    right = deepcopy(source)
    source["options"] = {"properties": [{"kind": "sign", "relation": "nonnegative", "coefficients": "family"}],
                         "compare": [right],
                         "quantities": {"slope": {"unit": "1", "definition": {"expression": "a"}}}}
    answer = analyze(source, tmp_path / "study-condition")
    assert answer["properties"][0]["status"] == "refuted"
    postcheck = {"condition": requirement, "stage": "study_postcheck"}
    assert postcheck in answer["properties"][0]["coefficient_admissibility"]["evaluation_conditions"]
    assert answer["equivalence"][0]["equality_status"] == "proved_equal"
    family = answer["quantities"][0]["coefficient_family"]
    assert family["status"] == "refuted", "Q=a varies on its original declared coefficient interval"
    assert any(Fraction(side["coefficients_exact"]["a"]) < 0 for side in family["counterexample"].values())
    assert postcheck in family["coefficient_admissibility"]["evaluation_conditions"]
    binding = bind_formula(source, {"a": 1.}, run_dir=tmp_path / "bound")
    prediction = load_prediction(binding / "prediction.json")
    assert prediction.metadata["constraint_application"] == application
    rebound = analyze({"source": prediction, "options": {key: source["options"][key] for key in ("properties", "quantities")}},
                      tmp_path / "reloaded")
    assert rebound["properties"][0]["status"] == "refuted"
    quantity = rebound["quantities"][0]
    assert quantity["valid"] and quantity["value"] == 1.
    assert quantity["coefficient_family"]["status"] == "refuted"
    assert postcheck in quantity["coefficient_family"]["coefficient_admissibility"]["evaluation_conditions"]


@pytest.mark.parametrize("original_mode", ["hard", "soft", "filter"])
def test_common_study_conditions_retain_their_stage_through_formula_handoff(synthetic_problem, tmp_path, original_mode):
    from ml_platform_symbolic import (
        compare_equations,
        create_study,
        evaluate_equations,
        export_result,
        load_result,
    )
    from ml_platform_symbolic.equation_evaluation import load_study
    from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result
    from ml_platform_symbolic.formula import _declaration
    from ml_platform_symbolic.question_results import read_quantity_result
    from test_quantity_definitions import quantity_plan

    source, _ = quantity_plan(synthetic_problem)
    source["sources"] = [{"manual": {"id": "line", "expression": "a*x", "parameters": {
        "a": {"value": 1., "unit": "m/s", "trainable": True, "bounds": [-1, 1]}}}}]
    source["problem"]["data"].update(units={"x": "ms", "y": "cm"}, domain={"x": [0, 5000]})
    if original_mode == "filter":
        source["problem"]["search"]["response_mode"] = "filter"
    source["problem"]["requirements"]["required_responses"] = {
        "points": [{"x": 2000.}], "bounds": [200., 200.],
        **({"enforcement": original_mode} if original_mode != "filter" else {})}
    original = tmp_path / "original"
    study = create_study(source, run_dir=original / "study")
    original_context, [original_record], _, _ = load_study(study)
    original_application = original_context["constraint_application"]
    premise = original_record["origin"].get("metadata", {}).get("declared_response_premise")
    if original_mode == "hard":
        assert premise["schema"]["variables"][0]["domain"] == [0., 5.]
        assert premise["coordinates"] == "working"
        assert premise["requirements_ref"] == original_application["discovery_requirements_ref"]
        assert premise["points"] == [{"x": 2.}] and premise["bounds"] == [2., 2.]
    else:
        assert premise is None
    compared = compare_equations(study, run_dir=original / "comparison", pair_ids=[])
    package = export_result(compared, subjects={"line": "line@manual"}, figures=False, run_dir=tmp_path / "package")
    original.rename(tmp_path / "hidden-original")
    received = load_result(package)
    next_plan = deepcopy(source)
    next_plan["problem"]["search"]["response_mode"] = "search"
    next_plan["problem"]["requirements"]["required_responses"] = {
        "points": [{"x": 2000.}], "bounds": [0., 0.], "enforcement": "hard"}
    next_plan["additional_constraints"] = {"probes": [{"x": 2000.}], "response_bounds": [-200., -200.]}
    next_plan["sources"] = received["sources"]
    next_study = create_study(next_plan, run_dir=tmp_path / "new-study")
    next_context, [record], _, _ = load_study(next_study)
    quantity_result = evaluate_equations(next_study, {"kind": "quantity", "quantities": {
        "slope": {"unit": "m/s", "definition": {"expression": "a"}}}}, run_dir=tmp_path / "new-quantity")
    [quantity] = read_quantity_result(quantity_result)["results"][0]["quantities"]
    assert quantity["valid"] and quantity["value"] == 1.
    family = quantity["coefficient_family"]
    if original_mode == "hard":
        assert family["status"] == "proved" and family["constant_value"] == 1.
        assert family["feasible_witness"]["coefficients_exact"] == {"a": "1"}
        assert family["coefficient_admissibility"]["conditions"] == [premise]
    else:
        assert family["status"] == "refuted"
        witnesses = [Fraction(side["coefficients_exact"]["a"]) for side in family["counterexample"].values()]
        assert len(set(witnesses)) == 2 and any(value != 1 for value in witnesses)
        assert not family["coefficient_admissibility"]["conditions"]
    next_application = next_context["constraint_application"]
    expected_conditions = [
        {"condition": original_application["discovery_constraints"], "stage": "prepared_request"},
        {"condition": next_application["discovery_constraints"], "stage": "prepared_request"},
        {"condition": next_application["additional"], "stage": "study_postcheck"},
    ]
    assert all(condition in family["coefficient_admissibility"]["evaluation_conditions"] for condition in expected_conditions)
    mathematical = evaluate_equations(next_study, {"kind": "interpretation", "ids": [record["id"]], "math": {
        "properties": [{"kind": "sign", "relation": "nonnegative", "coefficients": "family"}]}},
        run_dir=tmp_path / "new-property")
    [property_] = read_evaluation_result(mathematical)["results"][0]["math"]["properties"]
    if original_mode == "hard":
        assert property_["coefficient_admissibility"]["conditions"] == [premise]
        assert property_["status"] in {"proved", "unknown"} and "counterexample" not in property_
    else:
        assert property_["status"] == "refuted" and "counterexample" in property_
    assert all(condition in property_["coefficient_admissibility"]["evaluation_conditions"] for condition in expected_conditions)
    compared_again = compare_equations(next_study, run_dir=tmp_path / "new-comparison", pair_ids=[])
    second_package = export_result(compared_again, subjects={"line": record["id"]}, figures=False,
                                   run_dir=tmp_path / "second-package")
    package.rename(tmp_path / "hidden-first-package")
    second = load_result(second_package)
    declaration = _declaration(second["predictions"]["line"])
    assert original_application in declaration["source"]["metadata"]["inherited_constraint_applications"]
    assert declaration["source"]["metadata"].get("declared_response_premise") == premise


def test_flat_inherited_conditions_are_deduplicated_without_completing_unknowns():
    from ml_platform_symbolic.formula import coefficient_condition_metadata

    old = {"additional": {"bounds": [0., None]}}
    new = {"additional": {}}
    record = {"origin": {"metadata": {"constraint_application": old,
                                      "inherited_constraint_applications": [old, None]}}}
    combined = coefficient_condition_metadata(record, {"constraint_application": new})
    assert combined == {"constraint_application": new, "inherited_constraint_applications": [old, None]}
    assert coefficient_condition_metadata({"origin": {"metadata": combined}}, combined) == combined


def test_finite_hard_values_preserve_shared_fixed_coefficients_and_exact_family_witness(tmp_path):
    source = plan("(a+b)*x+c", {
        "a": {"role": "free", "unit": "1", "bounds": [-2, 2]},
        "b": {"role": "shared", "unit": "1", "tied_to": "a"},
        "c": {"role": "fixed", "unit": "1", "value": 1.}})
    declaration, _ = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "declaration"))
    condition = {"points": [{"x": 1.}], "bounds": [0., 0.], "enforcement": "hard"}
    declaration["source"] = {"source_constraints": condition}
    declaration["options"] = {"quantities": {"Q": {"unit": "1", "definition": {"expression": "a+b"}}}}
    result = analyze(declaration, tmp_path / "family")
    conditions = result["coefficient_condition_rows"]
    shared, = [row for row in conditions if row["kind"] == "shared_parameter"]
    fixed, = [row for row in conditions if row["kind"] == "fixed_parameter"]
    assert shared["text"] == "b = a" and shared["tied_to"] == "a"
    assert fixed["text"] == "c = 1" and fixed["value_exact"] == "1"
    assert all(row["scope"] == "declared_family" for row in (shared, fixed))
    quantity, = result["quantities"]
    assert not quantity["valid"] and quantity["value"] is None, "No numerical coefficient state was supplied"
    family = quantity["coefficient_family"]
    # Independent algebra: b=a, c=1, f(1)=0 => 2a+1=0 => a+b=-1.
    assert family["status"] == family["nonempty_status"] == family["definition_status"] == "proved"
    assert family["constant_expression"] == "-1" and family["constant_value"] == -1.
    assert family["feasible_witness"]["coefficients_exact"] == {"a": "-1/2"}
    assert condition in family["coefficient_admissibility"]["conditions"]
    assert family["model_real_input_existence"]["status"] == "proved"


def test_explicit_family_value_conditions_use_frozen_input_and_response_units(tmp_path):
    source = plan("a*x", {"a": {"role": "free", "unit": "Pa/m", "bounds": [0., 10.]}})
    source["schema"] = {"variables": [{"id": "x0", "column": "x", "unit": "m", "domain": [0, 2000]}],
                        "target": {"column": "y", "unit": "Pa"}, "public_units": {"x": "km", "y": "kPa"}}
    declaration, _ = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "declaration"))
    additional = {"probes": [{"x": 1.}], "response_bounds": [3., 3.], "coordinates": "public"}
    declaration["source"] = {"source_constraints": additional}
    declaration["options"] = {"quantities": {"Q": {"unit": "Pa/m", "definition": {"expression": "a"}}}}
    family = analyze(declaration, tmp_path / "family")["quantities"][0]["coefficient_family"]
    # 1 km=1000 m, 3 kPa=3000 Pa, so a=3 Pa/m, without an observed fit.
    assert family["status"] == "proved" and family["constant_value"] == 3.
    assert family["feasible_witness"]["coefficients_exact"] == {"a": "3"}
    assert additional in family["coefficient_admissibility"]["conditions"]


@pytest.mark.parametrize("restriction", ["check", "missing_points", "target", "unknown_origin"])
def test_finite_value_support_does_not_complete_other_coefficient_conditions(tmp_path, restriction):
    declaration = _frozen_source(tmp_path, condition={"points": [{"x": 1.}], "bounds": [0., 0.]},
                                 target_domain=[0., None] if restriction == "target" else None)
    if restriction == "check":
        declaration["source"]["source_constraints"]["checks"] = [{"kind": "derivative"}]
    elif restriction == "missing_points":
        declaration["source"]["source_constraints"].pop("points")
    elif restriction == "unknown_origin":
        declaration["source"]["source_constraints"] = None
    declaration["options"] = {"quantities": {"Q": {"unit": "1", "definition": {"expression": "a"}}}}
    family = analyze(declaration, tmp_path / "unknown")["quantities"][0]["coefficient_family"]
    assert family["status"] == "unknown" and family["nonempty_status"] == "unknown"
    assert "counterexample" not in family and "constant_value" not in family


def test_finite_value_conditions_do_not_erase_original_coefficient_guards(tmp_path):
    source = plan("(a/a)*x", {"a": {"role": "free", "unit": "1", "bounds": [-1, 1]}})
    declaration, _ = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "declaration"))
    declaration["source"] = {"source_constraints": {"points": [{"x": 1.}], "bounds": [1., 1.]}}
    declaration["options"] = {"quantities": {"Q": {"unit": "1", "definition": {"expression": "a"}}}}
    family = analyze(declaration, tmp_path / "guarded")["quantities"][0]["coefficient_family"]
    assert family["status"] == "refuted"
    witnesses = [Fraction(side["coefficients_exact"]["a"]) for side in family["counterexample"].values()]
    assert len(set(witnesses)) == 2 and all(-1 <= value <= 1 and value != 0 for value in witnesses)


def test_finite_value_equality_does_not_prove_a_quantity_on_an_empty_bounded_family(tmp_path):
    source = plan("a*x", {"a": {"role": "free", "unit": "1", "bounds": [.1, 1.]}})
    declaration, _ = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "declaration"))
    declaration["source"] = {"source_constraints": {"points": [{"x": 1.}], "bounds": [0., 0.]}}
    declaration["options"] = {"quantities": {"Q": {"unit": "1", "definition": {"expression": "a"}}}}
    family = analyze(declaration, tmp_path / "empty")["quantities"][0]["coefficient_family"]
    # a=0 is excluded by a>=0.1. Equality reduction alone is not a witness.
    assert family["status"] != "proved" and family["nonempty_status"] != "proved"
    assert "constant_value" not in family and "counterexample" not in family and "feasible_witness" not in family


@pytest.mark.parametrize("rule,stage", [({"enforcement": "soft"}, "source_soft_objective"),
                                      ({"response_mode": "filter"}, "source_postcheck")])
def test_value_objective_and_postfilter_preserve_the_declared_coefficient_family(tmp_path, rule, stage):
    condition = {"points": [{"x": 1.}], "bounds": [0., 0.], **rule}
    declaration = _frozen_source(tmp_path, condition=condition)
    declaration["options"] = {"quantities": {"Q": {"unit": "1", "definition": {"expression": "a"}}}}
    family = analyze(declaration, tmp_path / "soft")["quantities"][0]["coefficient_family"]
    assert family["status"] == "refuted" and not family["equality_constraints"]
    assert any(Fraction(side["coefficients_exact"]["a"]) != 0 for side in family["counterexample"].values())
    assert family["coefficient_admissibility"]["evaluation_conditions"] == [{"condition": condition, "stage": stage}]


def test_finite_value_witnesses_obey_original_input_dependent_guards(tmp_path):
    source = plan("(x-a)/(x-a)", {"a": {"role": "free", "unit": "1", "bounds": [-1, 1]}})
    declaration, _ = read_formula_analysis(analyze_formula(source, run_dir=tmp_path / "declaration"))
    declaration["source"] = {"source_constraints": {"points": [{"x": 1.}], "bounds": [1., 1.]}}
    declaration["options"] = {"quantities": {"Q": {"unit": "1", "definition": {"expression": "a"}}}}
    family = analyze(declaration, tmp_path / "guarded-input")["quantities"][0]["coefficient_family"]
    assert family["status"] == "refuted" and family["model_real_input_existence"]["status"] == "proved"
    assert family["model_real_input_existence"]["point_working_exact"] == {"x": "1"}
    witnesses = [Fraction(side["coefficients_exact"]["a"]) for side in family["counterexample"].values()]
    assert len(set(witnesses)) == 2 and all(-1 <= value < 1 for value in witnesses)


def test_explicit_comparison_domain_retains_holes_and_replays_without_sender(tmp_path):
    from ml_platform_symbolic import export_result, load_result
    from ml_platform_symbolic.formula import read_formula_request

    left, right = plan("x/x"), plan("1")
    left["id"], right["id"] = "left", "right"
    left["schema"]["variables"][0]["domain"] = [-2, 2]
    right["schema"]["variables"][0]["domain"] = [-1, 1]
    domain = {"x": [-1, 1]}
    second_domain = {"x": [0, 1]}
    left["options"] = {"compare": [{"source": right, "domain": domain, "coefficients": "fixed"},
                                   {"source": right, "domain": second_domain}], "paths": [{
        "id": "path", "at": {"x": 0}, "direction": {"x": 1}, "steps": [-1.5, -1., 0., 1., 1.5], "path_unit": "1"}]}
    sender = tmp_path / "sender"
    sender.mkdir()
    analysis = analyze_formula(left, run_dir=sender / "analysis")
    declaration, original = read_formula_analysis(analysis)
    comparison, second_comparison = original["equivalence"]
    assert declaration["schema"]["variables"][0]["domain"] == [-2, 2]
    assert comparison["equality_status"] == "proved_equal", "Both real functions are one on D minus zero"
    assert comparison["whole_domain_definition"]["left"]["status"] == "refuted"
    assert comparison["whole_domain_definition"]["right"]["status"] == "proved"
    assert comparison["whole_domain_substitution"]["status"] == "refuted", "x/x is not defined throughout D"
    hole = comparison["whole_domain_definition"]["left"]["counterexample"]
    assert hole["bindings"]["inputs"][0]["public_exact"] == "0"
    assert hole["bindings"]["feasibility"]["original_guards"] == {"left": "violated"}
    assert hole["bindings"]["values"] == {}, "Undefined original values are not fabricated"
    sampled, = comparison["sampled_comparisons"]
    assert sampled["comparison_domain_valid"] == [False, True, True, True, False]
    assert sampled["left_valid"] == [True, True, False, True, True]
    assert sampled["right_valid"] == [False, True, True, True, False]
    assert sampled["right"] == [None, 1., 1., 1., None]
    assert sampled["left"] == [1., 1., None, 1., 1.]
    assert sampled["path_id"] == original["paths"][0]["id"]
    assert sampled["path_identity"] == original["paths"][0]["path_identity"]
    assert sampled["valid"] == [False, True, False, True, False]
    [second_sample] = second_comparison["sampled_comparisons"]
    assert second_sample["comparison_domain_valid"] == [False, False, True, True, False]
    assert second_sample["valid"] == [False, False, False, True, False]
    assert second_comparison["right_index"] == comparison["right_index"]
    assert read_formula_request(analysis)["compare"][0]["domain"] == domain
    package = export_result(analysis, subjects={"left": "left", "right": "right"}, figures=False,
                            run_dir=tmp_path / "handoff")
    sender.rename(tmp_path / "hidden-sender")
    received = load_result(package)
    template, = received["formula_templates"].values()
    assert template["options"]["compare"][0]["domain"] == domain
    assert template["options"]["compare"][0]["coefficients"] == "fixed"
    replay = analyze_formula({"source": template["source"], "options": template["options"]}, run_dir=tmp_path / "replay")
    _, saved = read_formula_analysis(replay)
    repeated, repeated_second = saved["equivalence"]
    for key in ("equality_status", "comparison_domain", "whole_domain_definition", "whole_domain_substitution", "right_binding"):
        assert repeated[key] == comparison[key]
    assert repeated["sampled_comparisons"] == comparison["sampled_comparisons"]
    assert repeated_second["comparison_domain"] == second_comparison["comparison_domain"]
    assert repeated_second["sampled_comparisons"] == second_comparison["sampled_comparisons"]
    view = received["view"]
    sections = view["sections"]
    tables = {table["id"]: table for section in sections for table in section["tables"]}
    for index, owner in enumerate(original["equivalence"]):
        [values] = owner["sampled_comparisons"]
        [table] = [table for identifier, table in tables.items()
                   if identifier.endswith(f"equivalence_points_{index}_0")]
        points = table["rows"]
        for key in ("left", "right", "difference", "left_valid", "right_valid", "valid", "comparison_domain_valid"):
            assert [point[key] for point in points] == values[key]
        assert [point["point"] for point in points] == original["paths"][0]["source_points"]
        [answer] = [item for section in sections for item in section["answer_items"]
                    if item["request_item"] == f"compare/{index}"]
        refs = {ref["table_id"] for ref in [*answer["answer_refs"], *answer["detail_refs"]]}
        assert table["id"] in refs
        assert (package / "tables" / f"{table['id']}.csv").is_file()


@pytest.mark.parametrize(("expression", "expected"), [("x", "proved"), ("2*x", "refuted")])
def test_explicit_comparison_domain_has_an_independent_whole_domain_or_counterexample_oracle(tmp_path, expression, expected):
    left, right = plan("x"), plan(expression)
    left["schema"]["variables"][0]["domain"] = [0, 3]
    right["schema"]["variables"][0]["domain"] = [1, 4]
    left["options"] = {"compare": [{"source": right, "domain": {"x": [1, 2]}}]}
    row = analyze(left, tmp_path / "comparison")["equivalence"][0]
    assert row["whole_domain_substitution"]["status"] == expected
    assert all(item["status"] == "proved" for item in row["whole_domain_definition"].values())
    if expected == "refuted":
        counter = row["equality_evidence"]["counterexample"]
        x = Fraction(counter["coordinates"]["v0"])
        assert 1 <= x <= 2 and Fraction(counter["left_exact"]) == x and Fraction(counter["right_exact"]) == 2*x


@pytest.mark.parametrize("domain", [{"x": [0, 2]}, {"x": [None, 2]}, {"x": [2, 1]}, {"missing": [1, 2]}])
def test_comparison_domain_cannot_relax_original_applicability_or_infer_missing_axes(tmp_path, domain):
    left, right = plan("x"), plan("x")
    left["schema"]["variables"][0]["domain"] = [0, 3]
    right["schema"]["variables"][0]["domain"] = [1, 3]
    left["options"] = {"compare": [{"source": right, "domain": domain}]}
    with pytest.raises(ValueError, match="[Cc]omparison domain"):
        analyze(left, tmp_path / "rejected")


def test_comparison_domain_preserves_the_right_declared_public_units(tmp_path):
    left, right = plan("x"), plan("x")
    for source in (left, right):
        source["schema"]["variables"][0]["unit"] = "m"
        source["schema"]["target"]["unit"] = "m"
    right["schema"]["public_units"] = {"x": "cm", "y": "m"}
    left["options"] = {"compare": [{"source": right, "domain": {"x": [1, 2]}}]}
    row = analyze(left, tmp_path / "separate-public-units")["equivalence"][0]
    assert row["whole_domain_substitution"]["status"] == "proved"
    assert row["comparison_domain"]["input_units"] == {"x": "m"}


@pytest.mark.parametrize("expression", ["1/(x-0.35)", "1/(x-7/20)"])
def test_declared_decimal_and_equal_rational_preserve_the_same_singularity(tmp_path, expression):
    request = {"kind": "defined", "domain": {"x": [0.35, 0.35]}}
    [answer] = analyze(plan(expression, properties=[request]), tmp_path / "declared-pole")["properties"]
    assert answer["status"] == "refuted"
    assert Fraction(answer["counterexample"]["coordinates"]["v0"]) == Fraction(7, 20)


@pytest.mark.parametrize(("unit", "upper"), [("degC", 0), ("degF", 32)])
def test_study_affine_temperature_region_keeps_the_original_boundary(synthetic_problem, tmp_path, unit, upper):
    import pandas as pd
    from ml_platform_symbolic import create_study, load_prediction
    from ml_platform_symbolic.equation_evaluation import load_study
    from ml_platform_symbolic.formula import mathematical_declaration

    problem = deepcopy(synthetic_problem)
    original = pd.read_csv(problem["data"]["local_path"])
    celsius = -original.x
    original["x"] = celsius if unit == "degC" else 32 + 1.8 * celsius
    original["y"] = celsius
    original.to_csv(problem["data"]["local_path"], index=False)
    problem["data"].update(units={"x": unit, "y": "degC"}, coordinate_roles={"x": "value", "y": "value"})
    problem["domain"] = {"kind": "affine", "columns": ["x"], "inequalities": {"matrix": [[1]], "rhs": [upper]}}
    study = create_study({"problem": problem, "sources": [{"manual": {"id": "identity", "expression": "x"}}]},
                         run_dir=tmp_path / "study")
    context, [record], *_ = load_study(study)
    source = {"source": mathematical_declaration(record, context),
              "options": {"properties": [{"kind": "sign", "relation": "nonpositive"}]}}
    run = analyze_formula(source, run_dir=tmp_path / "formula")
    [answer] = read_formula_analysis(run)[1]["properties"]
    assert answer["status"] == "proved"
    endpoint = load_prediction(run / "prediction.json").evaluate_rows(pd.DataFrame({"x": [upper]}))
    assert endpoint.valid.tolist() == [True] and endpoint.prediction.tolist() == [0]


def test_comparison_includes_the_same_closed_endpoint_in_metres_and_centimetres(tmp_path):
    left, right = plan("x"), plan("x")
    for source in (left, right):
        source["schema"]["variables"][0].update(unit="m", domain=[0, 0.35])
        source["schema"]["target"]["unit"] = "m"
    left["schema"]["public_units"] = {"x": "cm"}
    left["options"]["compare"] = [{"source": right, "domain": {"x": [0, 35]}}]
    row = analyze(left, tmp_path / "endpoint")["equivalence"][0]
    assert row["whole_domain_substitution"]["status"] == "proved"
    assert Fraction(row["comparison_domain"]["working_domain_exact"]["x"][1]) == Fraction(35, 100)

    left["options"]["compare"][0]["domain"]["x"][1] = float(np.nextafter(35.0, np.inf))
    with pytest.raises(ValueError, match="Comparison domain exceeds"):
        analyze(left, tmp_path / "outside")


def test_comparison_samples_with_one_physical_conversion_in_each_direction(tmp_path):
    left, right = plan("x"), plan("x")
    for source, unit, upper in ((left, "m", 0.5), (right, "cm", 50)):
        source["schema"]["variables"][0].update(unit=unit, domain=[0, upper])
        source["schema"]["target"]["unit"] = unit
    left["options"] = {
        "paths": [{"id": "line", "at": {"x": 0}, "direction": {"x": 1}, "steps": [0.35], "path_unit": "m"}],
        "compare": [{"source": right, "tolerance": {"absolute": 0, "relative": 0, "unit": "m"}}],
    }
    [row] = analyze(left, tmp_path / "one-conversion")["equivalence"]
    assert row["equality_status"] == "proved_equal"
    [values] = row["sampled_comparisons"]
    assert values["left"] == values["right"] == [0.35]
    assert values["difference"] == [0]
    assert values["numerical_agreement"]["within_tolerance"] == [True]


def test_comparison_retains_exact_angle_scale_and_right_witness(tmp_path):
    left, right, different = plan("x"), plan("x"), plan("2*x")
    for source, unit in ((left, "rad"), (right, "deg"), (different, "deg")):
        source["schema"]["variables"][0]["unit"] = source["schema"]["target"]["unit"] = unit
    left["options"]["compare"] = [{"source": right}, {"source": different, "domain": {"x": [1, 1]}}]
    equal, unequal = analyze(left, tmp_path / "angle-scale")["equivalence"]
    assert equal["equality_status"] == "proved_equal"
    assert equal["coordinate_alignment"]["inputs"][0]["right_to_left_scale_exact"] == "pi/180"
    assert unequal["whole_domain_substitution"]["status"] == "refuted"
    witness = unequal["equality_evidence"]["counterexample"]
    assert witness["right_input_working_exact"]["x"] == "180/pi"
    assert witness["right_exact"] == "360/pi"
    assert witness["difference_exact"] == "-1"


def test_nominal_unit_comparison_retains_finite_samples_and_original_masks(tmp_path):
    from ml_platform_symbolic.reporting import load_report_view

    left, right = plan("x"), plan("x")
    for source, unit, bound in ((left, "Torr", 2), (right, "Pa", 70)):
        source["schema"]["variables"][0].update(unit=unit, domain=[0, bound])
        source["schema"]["target"]["unit"] = unit
    left["options"] = {
        "paths": [{"id": "line", "at": {"x": 0}, "direction": {"x": 1}, "steps": [0.25, 0.75], "path_unit": "Torr"}],
        "compare": [{"source": right, "domain": {"x": [0, 1]},
                     "tolerance": {"absolute": 1e-12, "relative": 0, "unit": "Torr"}}],
    }
    run = analyze_formula(left, run_dir=tmp_path / "nominal")
    [row] = read_formula_analysis(run)[1]["equivalence"]
    assert row["coordinate_alignment"]["basis"] == "nominal"
    assert "approximate reference" in row["coordinate_alignment"]["reason"]
    assert row["equality_status"] == row["whole_domain_substitution"]["status"] == "unknown"
    assert "working_domain_exact" not in row["comparison_domain"]
    [values] = row["sampled_comparisons"]
    assert values["left_valid"] == [True, True]
    assert values["right_valid"] == [True, False]
    assert values["numerical_agreement"]["within_tolerance"] == [True, None]
    view = load_report_view(run)
    [finite_table] = [table for section in view["sections"] for table in section["tables"]
                      if table["id"].endswith("_equivalence_points_0_0")]
    assert "nominal scales" in finite_table["scope"]

    left["options"]["compare"][0]["domain"]["x"][1] = 3
    with pytest.raises(ValueError, match="Comparison domain exceeds"):
        analyze(left, tmp_path / "outside-nominal")


def test_comparison_aligns_distinct_physical_working_units_without_changing_either_prediction(tmp_path):
    left, right, different = plan("x"), plan("x"), plan("2*x")
    for source, unit, upper in ((left, "m", 2000), (right, "km", 2), (different, "km", 2)):
        source["schema"]["variables"][0].update(unit=unit, domain=[0, upper])
        source["schema"]["target"]["unit"] = unit
    left["options"] = {"paths": [{"id": "line", "at": {"x": 0}, "direction": {"x": 1},
                        "steps": [0, 1000, 2000], "path_unit": "m"}],
        "compare": [{"source": right, "tolerance": {"absolute": 0, "relative": 0, "unit": "m"}},
                    {"source": different, "domain": {"x": [250, 1500]}}]}
    equal, unequal = analyze(left, tmp_path / "aligned")["equivalence"]
    assert equal["equality_status"] == "proved_equal" and not equal["same_saved_state"]
    assert equal["coordinate_alignment"]["inputs"][0]["right_to_left_scale_exact"] == "1000"
    [values] = equal["sampled_comparisons"]
    assert values["left"] == values["right"] == [0, 1000, 2000] and values["difference"] == [0, 0, 0]
    assert unequal["whole_domain_substitution"]["status"] == "refuted"
    counter = unequal["equality_evidence"]["counterexample"]
    left_x = Fraction(counter["coordinates"]["v0"])
    assert Fraction(counter["right_input_working_exact"]["x"]) == left_x / 1000
    assert Fraction(counter["right_exact"]) == 2 * left_x / 1000
    assert Fraction(counter["difference_exact"]) == -left_x


@pytest.mark.parametrize(("atol", "chart"), [(0, False), (0, True), (0.125, False)])
def test_study_mathematics_checks_a_frozen_affine_domain(synthetic_problem, tmp_path, atol, chart):
    import pandas as pd
    from ml_platform_symbolic import create_study, evaluate_equations
    from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result

    table, split = tmp_path / "geometry.csv", tmp_path / "split.csv"
    points = [index / 8 for index in range(8)]
    frame = pd.DataFrame({"sample_id": [f"s{index}" for index in range(8)],
                          "x": points, "z": [1 - x for x in points], "y": points})
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train"] * 4 + ["selection"] * 2 + ["final"] * 2).to_csv(split, index=False)
    problem = {**synthetic_problem, "data": {"local_path": str(table), "feature_columns": ["x", "z"],
                      "target_column": "y", "units": {name: "1" for name in ("x", "z", "y")}},
        "split": {"file": str(split)}, "search": {"engines": []},
        "domain": {"kind": "affine", "space_id": "mixture", "columns": ["x", "z"], "bounds": [[0, 1], [0, 1]],
                   "equalities": {"matrix": [[1, 1]], "rhs": [1], "atol": atol}}}
    if chart:
        problem["input_map"] = {"kind": "affine_chart", "space_id": "chart", "target_columns": ["u"], "target_units": {"u": "1"},
                                "forward": {"matrix": [[1, 0]], "offset": [0]},
                                "inverse": {"matrix": [[1.], [-1.]], "offset": [0, 1]}}
    sources = [{"manual": {"id": name, "expression": expression, "parameters": {}}}
               for name, expression in zip(("left", "right"), ("u", "u*u/u") if chart else ("x", "1-z"), strict=True)]
    study = create_study({"problem": problem, "sources": sources}, run_dir=tmp_path / "geometry-study")
    interpretation = evaluate_equations(study, {"kind": "interpretation", "ids": ["left@manual"],
        "math": {"compare": [{"subject": "right@manual", "coefficients": "fixed"}]}}, run_dir=tmp_path / "geometry-interpretation")
    [entry] = read_evaluation_result(interpretation)["results"]
    [comparison] = entry["math"]["equivalence"]
    assert (comparison["equality_status"] == "proved_equal") is (atol == 0)
    assert "joint_input_premises" in comparison["domain_evidence"]
    if chart:
        assert not comparison["same_bound_domain_conditions"], "The right equation retains the hole at u=0"


def test_value_conditions_bind_both_coefficient_questions_without_box_counterexamples(synthetic_problem, tmp_path):
    from ml_platform_symbolic import create_study
    from ml_platform_symbolic.equation_evaluation.api import load_study
    from ml_platform_symbolic.formula import mathematical_declaration

    problem = deepcopy(synthetic_problem)
    problem["requirements"]["required_responses"] = {"points": [{"x": 1}], "bounds": [0, 0], "enforcement": "hard"}
    sources = [{"manual": {"id": "line", "expression": "a*x", "parameters": {
        "a": {"value": 0, "unit": "1", "trainable": True, "bounds": [-1, 1]}}}}]
    study = create_study({"problem": problem, "sources": sources}, run_dir=tmp_path / "hard-study")
    context, [record], _, _ = load_study(study)
    declaration = mathematical_declaration(record, context)
    saved = analyze({"source": declaration, "options": {
        "compare": [{"source": declaration, "coefficients": scope} for scope in ("fixed", "family")],
        "properties": [{"kind": "sign", "domain": {"x": [0, 1]}, "relation": "nonnegative", "coefficients": "family"}]}},
        tmp_path / "hard-mathematics")
    assert all(row["equality_status"] == "proved_equal" for row in saved["equivalence"])
    assert saved["equivalence"][1]["coefficient_admissibility"]["left"]["finite_feasible_witness"] == {"a": "0"}
    assert saved["properties"][0]["status"] == "proved"
    violating = deepcopy(declaration)
    violating["equation"]["parameters"]["a"]["value"] = 1
    [comparison] = analyze({"source": declaration, "options": {"compare": [{"source": violating, "coefficients": "fixed"}]}},
                           tmp_path / "violated")["equivalence"]
    assert comparison["coefficient_admissibility"]["right"]["status"] == "refuted"
    assert comparison["equality_status"] == "unknown" and "counterexample" not in comparison["equality_evidence"]


@pytest.mark.parametrize(("scale", "offset", "domain"), [(2., 0., [0., .5]), (-2., 2., [.5, 1.])])
def test_comparison_domain_uses_the_same_frozen_public_affine_map_on_both_sides(tmp_path, scale, offset, domain):
    left, right = plan("x"), plan("x")
    for source, bounds in ((left, [0, 2]), (right, [0, 1])):
        source["schema"]["variables"][0]["domain"] = bounds
        source["schema"]["unit_coordinates"] = {"columns": {
            "x": {"source_unit": "1", "problem_unit": "1", "scale": scale, "offset": offset, "origin": "calibration"}}}
    left["options"] = {"compare": [{"source": right, "domain": {"x": domain}}]}
    row = analyze(left, tmp_path / "calibrated-domain")["equivalence"][0]
    assert row["comparison_domain"]["working_domain_exact"] == {"x": ["0", "1"]}
    assert row["whole_domain_substitution"]["status"] == "proved"


def test_study_interpretation_preserves_comparison_domain_through_child_and_reader(synthetic_problem, tmp_path):
    from ml_platform_symbolic import create_study, evaluate_equations
    from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result
    from ml_platform_symbolic.formula import read_formula_request
    from test_quantity_definitions import quantity_plan

    study_plan, _ = quantity_plan(synthetic_problem)
    study_plan["sources"] = [{"manual": {"id": name, "expression": "a*x", "parameters": {
        "a": {"value": coefficient, "trainable": True, "unit": "1", "bounds": [1, 2]}}}}
                             for name, coefficient in (("left", 1), ("right", 2))]
    study = create_study(study_plan, run_dir=tmp_path / "study")
    domain = {"x": [1, 2]}
    analysis = evaluate_equations(study, {"kind": "interpretation", "ids": ["left@manual"], "math": {
        "compare": [{"subject": "right@manual", "domain": domain},
                    {"subject": "right@manual", "domain": domain, "coefficients": "family"}]}}, run_dir=tmp_path / "interpretation")
    result = read_evaluation_result(analysis)
    assert result["outcome"] == "ok", result.get("reason")
    row, = result["results"]
    comparison, family = row["math"]["equivalence"]
    assert comparison["comparison_domain"]["public_domain"] == domain
    assert comparison["equality_status"] == comparison["whole_domain_substitution"]["status"] == "refuted"
    assert family["coefficient_scope"] == "family" and family["equality_status"] == "proved_equal"
    assert family["whole_domain_substitution"]["status"] == "proved"
    fixed_request, family_request = read_formula_request(analysis / row["math_artifacts"])["compare"]
    assert fixed_request["domain"] == family_request["domain"] == domain
    assert family_request["coefficients"] == "family"

def test_authored_decimal_domain_survives_analysis_comparison_and_prediction(tmp_path):
    import json
    from fractions import Fraction

    import pandas as pd
    from ml_platform_symbolic import analyze_formula, bind_formula, load_prediction
    from ml_platform_symbolic.coordinates import source_axis_bounds, target_axis_bounds
    from ml_platform_symbolic.formula import read_formula_analysis, unpack_hypotheses

    endpoint = "1.00000000000000001"
    declaration = {"id": "original", "expression": "x", "schema": {
        "variables": [{"id": "x0", "column": "x", "unit": "1", "domain": ["LOW", 2]}],
        "target": {"column": "y", "unit": "1"}}}
    partner = {"id": "limited_output", "expression": "x", "schema": {
        "variables": [{"id": "x0", "column": "x", "unit": "1"}],
        "target": {"column": "y", "unit": "1", "domain": ["LOW", 2]}}}
    plan = {**declaration, "options": {"forms": [], "compare": [{"source": partner}]}}
    path = tmp_path / "formula.json"
    path.write_text(json.dumps(plan).replace('"LOW"', endpoint), encoding="utf8")
    result = analyze_formula(path, run_dir=tmp_path / "analysis")
    path.unlink()
    left, saved = read_formula_analysis(result)
    [right] = unpack_hypotheses(saved["comparison_formulas"])
    assert source_axis_bounds(left["schema"])[0][0] == target_axis_bounds(right["schema"])[0] == Fraction(endpoint)
    frame = pd.DataFrame({"x": ["1", endpoint, "1.5"]})
    for formula, validity, reason in [(left, [False, True, True], "outside_declared_input_domain"),
                                      (right, [False, False, True], "outside_declared_target_domain")]:
        bound = bind_formula(formula, {}, run_dir=tmp_path / formula["id"])
        rows = load_prediction(bound / "prediction.json").evaluate_rows(frame)
        assert rows.valid.tolist() == validity
        assert rows.invalid_reason[0] == reason

def test_decimal_execution_region_and_chart_axes_survive_binding(tmp_path):
    import json
    import pandas as pd
    from ml_platform_symbolic import bind_formula, load_prediction

    schema = {"variables": [{"id": "u", "column": "u", "unit": "1", "domain": ["LOW", 3]}],
              "target": {"column": "y", "unit": "1"},
              "input_geometry": {"schema_version": 1, "source_variables": [{"id": "x", "column": "x", "unit": "1"}],
                  "domain": {"kind": "box", "columns": ["x"], "bounds": [[0, 2]]},
                  "map": {"kind": "affine_chart", "source_columns": ["x"], "target_columns": ["u"],
                          "source_space": "source", "target_space": "working",
                          "source_units": {"x": "1"}, "target_units": {"u": "1"},
                          "forward": {"matrix": [[1]], "offset": [1]}, "inverse": {"matrix": [[1]], "offset": [-1]}}},
              "execution_domain": {"kind": "affine", "columns": ["u"],
                                   "inequalities": {"matrix": [[1]], "rhs": ["HIGH"]}}}
    file = tmp_path / "input.json"
    text = json.dumps({"id": "charted", "expression": "u", "schema": schema})
    file.write_text(text.replace('"LOW"', "1.00000000000000001").replace('"HIGH"', "1.99999999999999999"), encoding="utf8")
    bound = bind_formula(file, {}, run_dir=tmp_path / "bound")
    rows = load_prediction(bound / "prediction.json").evaluate_rows(pd.DataFrame({"x": ["0", ".5", "1"]}))
    assert rows.valid.tolist() == [False, True, False]
    assert rows.prediction.iloc[1] == 1.5
