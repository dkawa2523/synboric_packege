"""Public-unit response conditions resolve once through the frozen input map."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from ml_platform_symbolic import create_study
from ml_platform_symbolic.equation_evaluation import load_study
from problem_fixtures import public_input


def test_additional_conditions_share_public_coordinates_and_frozen_conversion(synthetic_config, tmp_path, monkeypatch):
    from ml_platform_symbolic.equation_evaluation import api

    source = deepcopy(synthetic_config)
    source["data"].update(units={"x": "ms", "y": "cm"}, domain={"x": [0, 5000]})
    source["constraints"].update(require_units=True)
    formula = {"manual": {"id": "line", "expression": "a*x", "parameters": {
        "a": {"value": 2., "unit": "m/s", "trainable": False}}}}
    additional = {"probes": [{"x": 2000.}], "response_bounds": [300., 500.], "response_checks": [{
        "feature": "x", "order": 1, "sign": 1, "step": 10., "tolerance": .01, "points": [{"x": 2000.}]}]}
    first = create_study({"problem": public_input(source), "sources": [formula], "additional_constraints": additional},
                         run_dir=tmp_path / "public")
    context, _, rows, _ = load_study(first)
    values = context["response_point_origin"]["additional_value_checks"]
    assert values == {"probes": [{"x": 2.}], "response_bounds": [3., 5.]}
    assert context["response_point_origin"]["additional_input_units"] == {"x": "s", "y": "m"}
    [check] = context["config"]["constraints"]["response_checks"]
    assert check["step"] == pytest.approx(.01)
    assert check["tolerance"] == pytest.approx(.1)
    assert rows[0]["eligible"]

    # Constructing a second Study from prepared data cannot return to raw config resolution.
    monkeypatch.setattr(api, "resolve_config", lambda *a, **k: pytest.fail("No raw config resolution for Study additions"))
    equivalent = {"probes": [{"x": 2000.}], "response_bounds": [300., 500.], "response_checks": additional["response_checks"]}
    second = create_study({"prepared_run": context["prepared"]["run"], "sources": [formula], "additional_constraints": equivalent},
                          run_dir=tmp_path / "prepared")
    again, _, again_rows, arrays = load_study(second)
    assert again["response_point_origin"] == context["response_point_origin"]
    assert again_rows[0]["eligible"] == rows[0]["eligible"]
    np.testing.assert_array_equal(arrays["c0_train_prediction"], load_study(first)[3]["c0_train_prediction"])


def test_new_study_rejects_naked_working_unit_tolerance(synthetic_config, tmp_path):
    with pytest.raises(ValueError, match="value and unit"):
        create_study({"problem": public_input(synthetic_config), "sources": [], "engineering_tolerance": .1},
                     run_dir=tmp_path / "naked")
