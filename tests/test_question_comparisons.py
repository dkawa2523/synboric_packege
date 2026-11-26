"""Stored quantity comparisons do not depend on how evaluation runs are partitioned."""
from copy import deepcopy

import pytest
from ml_platform_symbolic.equation_comparison import _analysis_comparisons
from ml_platform_symbolic.question_results import QUESTION_SCHEMA_VERSION, conditional_request
from ml_platform_symbolic.units import EVIDENCE_COORDINATE_POLICY


def question():
    return {"kind": "conditional_interval", "estimand": "conditional_model", "quantity": "prediction", "question_id": "prediction95",
            "unit": "m", "coordinate_role": None, "status": "established", "endpoints": [1., 2.],
            "request": conditional_request("prediction",
                confidence_level=.95, observation_model={"family": "iid_gaussian_known_sigma", "sigma": .2, "unit": "m"}) | {"definition": {"prediction_at": {"x": 1.}, "input_units": {"x": "1"}}},
            "quantity_binding": {"kind": "common_target_prediction", "sha256": "shared-target"},
            "fit_artifact": "frozen-fit.json", "fit_sha256": "frozen-fit"}


def analysis(name, items, version=QUESTION_SCHEMA_VERSION):
    return {"path": name+"/result.json", "sha256": name, "result": {"outcome": "ok",
            "result_kind": "evidence.profile/v1", "coordinate_policy": EVIDENCE_COORDINATE_POLICY,
            "results": [{"id": candidate, "outcome": "ok", "question_schema_version": version, "questions": [q]}
                        for candidate, q in items]}}


def test_matching_questions_compare_across_analysis_files_with_source_references():
    q = question()
    combined = _analysis_comparisons([analysis("both", [("a", q), ("b", q)])], {"a", "b"})
    split = _analysis_comparisons([analysis("one", [("a", q)]), analysis("two", [("b", q)])], {"a", "b"})
    assert len(combined) == len(split) == 1
    for key in ("axis", "left", "right", "quantity", "left_endpoints", "right_endpoints", "quantity_binding"):
        assert combined[0][key] == split[0][key]
    assert split[0]["left_sources"] == [{"analysis_path": "one/result.json", "analysis_sha256": "one", "question_index": 0,
        "inference_policy_version": QUESTION_SCHEMA_VERSION, "inference_policy": "current"}]
    assert split[0]["right_sources"][0]["analysis_path"] == "two/result.json"
    assert split[0]["left_fit_sha256"] == "frozen-fit"


def test_exact_copies_preserve_references_without_duplicate_pairs():
    q = question()
    results = _analysis_comparisons([analysis("one", [("a", q)]), analysis("copy", [("a", q)]),
                                     analysis("two", [("b", q)])], {"a", "b"})
    assert len(results) == 1
    assert [source["analysis_path"] for source in results[0]["left_sources"]] == ["one/result.json", "copy/result.json"]


def test_distinct_fit_results_are_not_overwritten_or_selected_by_width():
    first, changed = question(), question()
    changed.update(endpoints=[1.4, 1.6], fit_artifact="other-fit.json", fit_sha256="other-fit")
    results = _analysis_comparisons([analysis("one", [("a", first)]), analysis("other", [("a", changed)]),
                                     analysis("two", [("b", first)])], {"a", "b"})
    assert len(results) == 2
    assert {tuple(row["left_endpoints"]) for row in results} == {(1., 2.), (1.4, 1.6)}
    assert {row["left_fit_sha256"] for row in results} == {"frozen-fit", "other-fit"}
    assert len({row["left_question_sha256"] for row in results}) == 2


def test_external_evaluator_is_not_labelled_as_current_builtin_policy():
    q = question()
    external = analysis("extension", [("a", q)])
    external["result"]["result_kind"] = "custom.evidence/v1"
    [pair] = _analysis_comparisons([external, analysis("builtin", [("b", q)])], {"a", "b"})
    assert pair["left_sources"][0]["inference_policy"] == "external"
    assert pair["right_sources"][0]["inference_policy"] == "current"


@pytest.mark.parametrize("difference", ["noise", "scope", "definition", "binding", "missing_binding"])
def test_different_meanings_do_not_become_comparable_across_files(difference):
    left, right = question(), deepcopy(question())
    if difference == "noise":
        right["request"]["observation_model"]["sigma_canonical"] *= 2
    elif difference == "scope":
        right["request"]["scope"] = {"extent": "local_numerical"}
    elif difference == "definition":
        right["request"]["definition"]["prediction_at"]["x"] = 2.
    elif difference == "binding":
        right["quantity_binding"]["sha256"] = "different-structure"
    else:
        right.pop("quantity_binding")
    [pair] = _analysis_comparisons([analysis("one", [("a", left)]), analysis("two", [("b", right)])], {"a", "b"})
    assert pair["comparable"] is False and pair["reason"]
    assert "difference" not in pair and "rms_difference" not in pair
    assert pair["left_request"] == left["request"] and pair["right_request"] == right["request"]


def test_finite_path_points_bind_their_public_input_units():
    left = {"kind": "finite_path_response", "status": "established", "points": [{"x": 1.}],
            "direction": {"x": 1.}, "input_units": {"x": "m"}, "step": .1, "path_unit": "m",
            "output_unit": "N", "unit": "N/m", "values": [2.]}
    def saved(name, candidate, question):
        return {"path": name, "sha256": name, "result": {"outcome": "ok", "result_kind": "behavior.feasible_path/v1",
                "results": [{"id": candidate, "outcome": "ok", "questions": [question]}]}}
    one = saved("one", "a", left)
    assert len(_analysis_comparisons([one, saved("two", "b", deepcopy(left))], {"a", "b"})) == 1
    for units in ({"x": "cm"}, None):
        other = {**left, "input_units": units}
        assert _analysis_comparisons([one, saved("two", "b", other)], {"a", "b"}) == []


def test_explicit_subject_map_changes_only_definition_not_inference_conditions():
    from ml_platform_symbolic.question_results import same_quantity_binding, same_question

    left, right = question(), question()
    left["request"]["definition"] = {"expression": "a+b"}
    right["request"]["definition"] = {"expression": "2*c"}
    for item, local in ((left, "line"), (right, "proportional")):
        item["quantity_binding"] = {"kind": "structure_coefficient", "sha256": local,
            "common_quantity_sha256": "explicit-common-Q", "correspondence": "explicit_subject_definitions"}
    assert same_quantity_binding(left["quantity_binding"], right["quantity_binding"])
    assert same_question(left, right)
    [pair] = _analysis_comparisons([analysis("one", [("a", left)]), analysis("two", [("b", right)])], {"a", "b"})
    assert pair["comparable"] and pair["left_quantity_binding"] != pair["right_quantity_binding"]
    changed = deepcopy(right)
    changed["request"]["confidence_level"] = .8
    assert not same_question(left, changed)
    for invalid in (None, [], {}, {"kind": "coefficient", "sha256": None}, {"kind": "coefficient", "sha256": ""}):
        assert not same_quantity_binding(invalid, invalid)
        assert not same_question({**left, "quantity_binding": invalid}, {**right, "quantity_binding": invalid})
