from copy import deepcopy

import pandas as pd
import pytest
from ml_platform_symbolic.config import resolve_config
from ml_platform_symbolic.input_review import review_inputs


@pytest.mark.parametrize(
    "engine,expected", [("pysr", {"unit_mode": "hard"}), ("torchsisso", {"dimensional": True}), ("physo", {})]
)
def test_common_request_resolves_native_options_without_mutating_input(synthetic_problem, engine, expected):
    synthetic_problem["search"] = {"engines": [engine]}
    synthetic_problem["requirements"] = {"unit_search": True}
    original = deepcopy(synthetic_problem)
    review = review_inputs(deepcopy(synthetic_problem))
    item = review["attempts"][f"{engine}/42"]
    assert not item["declared_input_issues"]
    assert item["constraint_application"]["unit_search"]["native_options"] == expected
    assert review["requirements"]["unit_search"] is True
    assert synthetic_problem == original


@pytest.mark.parametrize("engine", ["e2e", "parfam", "dictionary"])
def test_postcheck_adapter_does_not_start_as_unit_search(synthetic_problem, engine):
    synthetic_problem["search"] = {"engines": [engine]}
    synthetic_problem["requirements"] = {"unit_search": True}
    r = review_inputs(deepcopy(synthetic_problem))
    assert r["status"] == "blocked"
    assert any("unit_search is unsupported" in i["reason"] for i in r["attempts"][f"{engine}/42"]["declared_input_issues"])


@pytest.mark.parametrize(
    "engine,options",
    [("pysr", {"unit_mode": None}), ("torchsisso", {"dimensional": False}), ("torchsisso", {"dimensional": 1})],
)
def test_explicit_native_off_is_not_silently_overridden(synthetic_problem, engine, options):
    synthetic_problem["search"] = {"engines": [engine], "engine_options": {engine: options}}
    synthetic_problem["requirements"] = {"unit_search": True}
    r = review_inputs(deepcopy(synthetic_problem))
    assert any("conflicts" in i["reason"] for i in r["attempts"][f"{engine}/42"]["declared_input_issues"])


def test_soft_native_use_is_retained_not_called_hard(synthetic_problem):
    synthetic_problem["search"] = {"engines": ["pysr"], "engine_options": {"pysr": {"unit_mode": "soft"}}}
    synthetic_problem["requirements"] = {"unit_search": True}
    r = review_inputs(deepcopy(synthetic_problem))
    assert r["attempts"]["pysr/42"]["constraint_application"]["unit_search"]["native_options"] == {"unit_mode": "soft"}


@pytest.mark.parametrize("value", [1, None, "true"])
def test_invalid_common_flag_rejected(synthetic_problem, value):
    synthetic_problem["requirements"] = {"unit_search": value}
    with pytest.raises(ValueError, match="unit_search"):
        resolve_config(deepcopy(synthetic_problem))


def test_unknown_unit_is_not_dimensionless(synthetic_problem):
    synthetic_problem["search"] = {"engines": ["pysr"]}
    synthetic_problem["requirements"] = {"unit_search": True}
    synthetic_problem["data"]["units"]["x"] = None
    r = review_inputs(deepcopy(synthetic_problem))
    assert any("known input" in i["reason"] for i in r["attempts"]["pysr/42"]["declared_input_issues"])


def test_native_units_use_projected_columns_but_common_schema_is_unchanged(synthetic_problem):
    table = pd.read_csv(synthetic_problem["data"]["local_path"])
    table["unknown"] = table["x"] ** 2
    table.to_csv(synthetic_problem["data"]["local_path"], index=False)
    synthetic_problem["data"].update(feature_columns=["x", "unknown"], units={"x": "m", "y": "m", "unknown": None})
    synthetic_problem["search"] = {"engines": ["pysr", "torchsisso", "physo"]}
    synthetic_problem["requirements"] = {"unit_search": True, "allowed_variables": ["x"]}
    review = review_inputs(deepcopy(synthetic_problem))
    assert review["status"] == "inputs_valid"
    assert review["feature_columns"] == ["x", "unknown"]
    for engine in review["attempts"].values():
        assert engine["native_input_columns"] == ["x"]
        assert (
            engine["constraint_application"]["unit_search"]["all_input_target_basic_dimensions_dimensionless"] is False
        )


def test_physical_template_unit_search_passes_common_native_preflight(synthetic_problem):
    synthetic_problem["data"]["units"] = {"x": "m", "y": "m"}
    synthetic_problem["search"] = {"engines": ["pysr"]}
    synthetic_problem["requirements"] = {
        "unit_search": True,
        "equation_template": {
            "coordinate_space": "working",
            "ast": {"slot": "h", "args": [{"var": "x0"}]},
            "slots": {
                "h": {
                    "arguments": [{"name": "u", "unit": "m"}],
                    "unit": "m",
                    "allowed_operators": ["add", "mul"],
                    "max_nodes": 5,
                }
            },
            "knowledge": {"kind": "hypothesis", "statement": "Declared physical unknown response"},
        },
    }
    review = review_inputs(deepcopy(synthetic_problem))
    assert review["status"] == "inputs_valid"
    assert review["attempts"]["pysr/42"]["resolved_options"]["unit_mode"] == "hard"
    assert review["attempts"]["pysr/42"]["adapter_validation"] == "passed"
    application = review["attempts"]["pysr/42"]["constraint_application"]
    assert "mol/A/cd" in application["unit_search"]["scope"]


@pytest.mark.parametrize("engine", ["pysr", "torchsisso", "physo"])
@pytest.mark.parametrize(("label", "expects_warning"), [("rad", True), ("Hz*s", True), ("1", False)])
def test_angle_cycle_only_warns_native_dimensions_cannot_distinguish(synthetic_problem, engine, label, expects_warning):
    synthetic_problem["search"] = {"engines": [engine]}
    synthetic_problem["requirements"] = {"unit_search": True}
    synthetic_problem["data"]["units"] = {"x": label, "y": label}
    r = review_inputs(deepcopy(synthetic_problem))
    assert r["status"] == "inputs_valid"
    application = r["attempts"][f"{engine}/42"]["constraint_application"]["unit_search"]
    assert application["requested"] is True
    assert application["supported"] is True
    assert application["all_input_target_basic_dimensions_dimensionless"] is True
    warning = application["warning"]
    if expects_warning:
        assert isinstance(warning, str) and warning.strip()
    else:
        assert warning is None


def test_dimensional_units_do_not_get_angle_warning(synthetic_problem):
    synthetic_problem["search"] = {"engines": ["pysr"]}
    synthetic_problem["requirements"] = {"unit_search": True}
    synthetic_problem["data"]["units"] = {"x": "m", "y": "m"}
    a = review_inputs(deepcopy(synthetic_problem))["attempts"]["pysr/42"]["constraint_application"]["unit_search"]
    assert a["all_input_target_basic_dimensions_dimensionless"] is False
    assert a["warning"] is None
