"""Necessary dimensional reachability at the native TorchSISSO input boundary."""
from problem_fixtures import public_input

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryRequest
from ml_platform_symbolic.engines.torchsisso import validate_request
from ml_platform_symbolic.equation_templates import validate_template
from ml_platform_symbolic.input_review import review_inputs


def request(tmp_path, inputs, target):
    x = np.linspace(0.3, 3.0, 20)
    variables = [
        {"id": f"x{i}", "column": f"x{i}", "unit": unit, "domain": [0.1, 10.0]}
        for i, unit in enumerate(inputs)
    ]
    X = np.column_stack([x ** (i + 1) for i in range(len(variables))])
    return DiscoveryRequest(
        X, 0.37 + x, np.arange(len(x)), variables, {"unit": target}, ["add", "mul"],
        {"max_nodes": 40}, 17, {"dimensional": True, "n_expansion": 1},
    ), DiscoveryContext(tmp_path)


@pytest.mark.parametrize(
    ("inputs", "target", "reachable"),
    [
        (["m/s", "s"], "m", True),
        (["s", "m/s"], "m", True),
        (["m/s", "K"], "m", False),
        (["m**(1/3)/s**(1/6)"], "m**(1/2)/s**(1/4)", True),
        (["m**(1/3)/s**(1/6)"], "m**(1/2)/s**(1/6)", False),
        (["rad"], "1", True),
        (["1"], "rad", True),
        (["Hz"], "1/s", True),
        (["delta_K"], "K", True),
        (["rad", "Hz"], "m", False),
    ],
)
def test_native_basic_dimensions_are_a_necessary_condition(tmp_path, inputs, target, reachable):
    search, context = request(tmp_path, inputs, target)
    if reachable:
        # Expansion depth 1 does not create a speed × time descriptor.
        # A passing span check authorizes actual native search only.
        assert validate_request(search, context)[0] is True
    else:
        with pytest.raises(ValueError, match="outside the rational span"):
            validate_request(search, context)


def test_unknown_labels_are_separate_and_nondimensional_is_unchanged(tmp_path):
    search, context = request(tmp_path, ["s", None], "m")
    with pytest.raises(ValueError, match="requires known feature and target unit labels"):
        validate_request(search, context)
    search.options["dimensional"] = False
    assert validate_request(search, context)[0] is False


@pytest.mark.parametrize("reachable", [True, False])
def test_slot_uses_formal_target_and_arguments_without_outer_basis(tmp_path, reachable):
    search, context = request(tmp_path, ["m", "s"], "m*s" if reachable else "m")
    search.fixed_constants = {"known": {"value": 2.0, "unit": "s" if reachable else "m"}}
    template = {
        "coordinate_space": "working",
        "knowledge": {"kind": "hypothesis", "statement": "A known outer coefficient is not a slot input."},
        "ast": {
            "op": "mul" if reachable else "add",
            "args": [{"param": "known"}, {"slot": "f", "args": [{"var": "x0" if reachable else "x1"}]}],
        },
        "slots": {"f": {
            "arguments": [{"name": "u", "unit": "m" if reachable else "s"}],
            "unit": "m", "max_nodes": 10, "allowed_operators": ["add", "mul"],
        }},
    }
    search.equation_template = validate_template(template, search.variables, search.target,
                                                 search.operators, search.fixed_constants)
    if reachable:
        assert validate_request(search, context)[0] is True
    else:
        with pytest.raises(ValueError, match=r"slot formal inputs \(u \[s\]\)"):
            validate_request(search, context)


def test_shared_preflight_uses_the_frozen_projection(synthetic_config):
    cfg = deepcopy(synthetic_config)
    table_path = cfg["data"]["local_path"]
    frame = pd.read_csv(table_path)
    frame["duration"] = 0.37 + frame["x"] ** 2
    frame.to_csv(table_path, index=False)
    cfg["data"].update(feature_columns=["x", "duration"], units={"x": "m/s", "duration": "s", "y": "m"})
    cfg["search"] = {"engines": ["torchsisso"], "operators": ["add", "mul"]}
    cfg["requirements"] = {"unit_search": True, "allowed_variables": ["x"]}
    excluded = review_inputs(public_input(cfg))
    torchsisso = excluded["engines"]["torchsisso"]
    assert excluded["feature_columns"] == ["x", "duration"]
    assert torchsisso["native_input_columns"] == ["x"]
    assert torchsisso["adapter_validation"] == "blocked"
    assert "effective inputs (x [m/s])" in torchsisso["adapter_input_issues"][0]["reason"]
    cfg["requirements"]["allowed_variables"].append("duration")
    assert review_inputs(public_input(cfg))["engines"]["torchsisso"]["adapter_validation"] == "passed"
