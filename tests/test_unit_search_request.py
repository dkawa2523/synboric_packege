from copy import deepcopy

import pandas as pd
import pytest
from ml_platform_symbolic.config import resolve_config
from ml_platform_symbolic.input_review import review_inputs
from problem_fixtures import public_input




@pytest.mark.parametrize(
    "engine,expected", [("pysr", {"unit_mode": "hard"}), ("torchsisso", {"dimensional": True}), ("physo", {})]
)
def test_common_request_resolves_native_options_without_mutating_input(synthetic_config, engine, expected):
    synthetic_config["search"] = {"engines": [engine]}
    synthetic_config["requirements"] = {"unit_search": True}
    original = deepcopy(synthetic_config)
    review = review_inputs(public_input(synthetic_config))
    item = review["engines"][engine]
    assert not item["declared_input_issues"]
    assert item["constraint_application"]["unit_search"]["native_options"] == expected
    assert review["requirements"]["unit_search"] is True
    assert synthetic_config == original


@pytest.mark.parametrize("engine", ["e2e", "parfam", "dictionary"])
def test_postcheck_adapter_does_not_start_as_unit_search(synthetic_config, engine):
    synthetic_config["search"] = {"engines": [engine]}
    synthetic_config["requirements"] = {"unit_search": True}
    r = review_inputs(public_input(synthetic_config))
    assert r["status"] == "blocked"
    assert any("unit_search is unsupported" in i["reason"] for i in r["engines"][engine]["declared_input_issues"])


@pytest.mark.parametrize(
    "engine,options",
    [("pysr", {"unit_mode": None}), ("torchsisso", {"dimensional": False}), ("torchsisso", {"dimensional": 1})],
)
def test_explicit_native_off_is_not_silently_overridden(synthetic_config, engine, options):
    synthetic_config["search"] = {"engines": [engine], "engine_options": {engine: options}}
    synthetic_config["requirements"] = {"unit_search": True}
    r = review_inputs(public_input(synthetic_config))
    assert any("conflicts" in i["reason"] for i in r["engines"][engine]["declared_input_issues"])


def test_soft_native_use_is_retained_not_called_hard(synthetic_config):
    synthetic_config["search"] = {"engines": ["pysr"], "engine_options": {"pysr": {"unit_mode": "soft"}}}
    synthetic_config["requirements"] = {"unit_search": True}
    r = review_inputs(public_input(synthetic_config))
    assert r["engines"]["pysr"]["constraint_application"]["unit_search"]["native_options"] == {"unit_mode": "soft"}


@pytest.mark.parametrize("value", [1, None, "true"])
def test_invalid_common_flag_rejected(synthetic_config, value):
    synthetic_config["requirements"] = {"unit_search": value}
    with pytest.raises(ValueError, match="unit_search"):
        resolve_config(public_input(synthetic_config))


def test_unknown_unit_is_not_dimensionless(synthetic_config):
    synthetic_config["search"] = {"engines": ["pysr"]}
    synthetic_config["requirements"] = {"unit_search": True}
    synthetic_config["data"]["units"]["x"] = None
    r = review_inputs(public_input(synthetic_config))
    assert any("known input" in i["reason"] for i in r["engines"]["pysr"]["declared_input_issues"])


def test_native_units_use_projected_columns_but_common_schema_is_unchanged(synthetic_config):
    table = pd.read_csv(synthetic_config["data"]["local_path"])
    table["unknown"] = table["x"] ** 2
    table.to_csv(synthetic_config["data"]["local_path"], index=False)
    synthetic_config["data"].update(feature_columns=["x", "unknown"], units={"x": "m", "y": "m", "unknown": None})
    synthetic_config["search"] = {"engines": ["pysr", "torchsisso", "physo"]}
    synthetic_config["requirements"] = {"unit_search": True, "allowed_variables": ["x"]}
    review = review_inputs(public_input(synthetic_config))
    assert review["status"] == "inputs_valid"
    assert review["feature_columns"] == ["x", "unknown"]
    for engine in review["engines"].values():
        assert engine["native_input_columns"] == ["x"]
        assert (
            engine["constraint_application"]["unit_search"]["all_input_target_basic_dimensions_dimensionless"] is False
        )


def test_physical_template_unit_search_passes_common_native_preflight(synthetic_config):
    synthetic_config["data"]["units"] = {"x": "m", "y": "m"}
    synthetic_config["search"] = {"engines": ["pysr"]}
    synthetic_config["requirements"] = {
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
    review = review_inputs(public_input(synthetic_config))
    assert review["status"] == "inputs_valid"
    assert review["engines"]["pysr"]["resolved_options"]["unit_mode"] == "hard"
    assert review["engines"]["pysr"]["adapter_validation"] == "passed"
    application = review["engines"]["pysr"]["constraint_application"]
    assert "mol/A/cd" in application["unit_search"]["scope"]


@pytest.mark.parametrize("engine", ["pysr", "torchsisso", "physo"])
@pytest.mark.parametrize("label", ["rad", "Hz*s"])
def test_angle_cycle_only_warns_native_dimensions_cannot_distinguish(synthetic_config, engine, label):
    synthetic_config["search"] = {"engines": [engine]}
    synthetic_config["requirements"] = {"unit_search": True}
    synthetic_config["data"]["units"] = {"x": label, "y": label}
    r = review_inputs(public_input(synthetic_config))
    application = r["engines"][engine]["constraint_application"]["unit_search"]
    assert application["supported"] is True
    assert application["all_input_target_basic_dimensions_dimensionless"] is True
    assert "not enforced" in application["warning"] and "cannot distinguish" in application["warning"]


def test_dimensional_units_do_not_get_angle_warning(synthetic_config):
    synthetic_config["search"] = {"engines": ["pysr"]}
    synthetic_config["requirements"] = {"unit_search": True}
    synthetic_config["data"]["units"] = {"x": "m", "y": "m"}
    a = review_inputs(public_input(synthetic_config))["engines"]["pysr"]["constraint_application"]["unit_search"]
    assert a["all_input_target_basic_dimensions_dimensionless"] is False
    assert a["warning"] is None
