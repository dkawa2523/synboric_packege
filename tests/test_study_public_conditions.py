"""Public-unit response conditions resolve once through the frozen input map."""
from copy import deepcopy

import numpy as np
import pytest
from ml_platform_symbolic import compare_equations, create_study
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.report_data import build_report_view


def test_additional_conditions_share_public_coordinates_and_frozen_conversion(synthetic_problem, tmp_path, monkeypatch):
    from ml_platform_symbolic.equation_evaluation import api

    source = deepcopy(synthetic_problem)
    source["data"].update(units={"x": "ms", "y": "cm"}, domain={"x": [0, 5000]})
    source['requirements'].update(require_units=True)
    formula = {"manual": {"id": "line", "expression": "a*x", "parameters": {
        "a": {"value": 2., "unit": "m/s", "trainable": False}}}}
    additional = {"probes": [{"x": 2000.}], "response_bounds": [300., 500.], "response_checks": [{
        "feature": "x", "order": 1, "sign": 1, "step": 10., "tolerance": .01, "points": [{"x": 2000.}]}]}
    first = create_study({"problem": deepcopy(source), "sources": [formula], "additional_constraints": additional},
                         run_dir=tmp_path / "public")
    context, _, rows, _ = load_study(first)
    application = context["constraint_application"]
    values = application["additional_response_constraints"]
    assert values["probes"] == [{"x": 2.}] and values["response_bounds"] == [3., 5.]
    assert application["condition_coordinates"]["input_units"] == {"x": "s"}
    assert application["condition_coordinates"]["response_unit"] == "m"
    assert application["additional_condition_coordinates"]["input_units"] == {"x": "ms"}
    assert application["additional_condition_coordinates"]["response_unit"] == "cm"
    assert context["requirements"]["required_responses"]["checks"] == []
    [check] = values["response_checks"]
    assert check["step"] == pytest.approx(.01)
    assert check["tolerance"] == pytest.approx(.1)
    assert rows[0]["eligible"]
    comparison = compare_equations(first, run_dir=tmp_path / "compare")
    view = build_report_view(comparison)
    table = next(table for section in view["sections"] for table in section["tables"] if table["id"] == "subject_conditions")
    reported = [row for row in table["rows"] if row.get("application_stage") == "additional_postcheck"]
    assert reported and all(row["condition_coordinates"]["input_units"] == {"x": "ms"}
                            and row["condition_coordinates"]["response_unit"] == "cm" for row in reported)

    # Constructing a second Study from prepared data cannot return to raw config resolution.
    monkeypatch.setattr(api, "resolve_config", lambda *a, **k: pytest.fail("No raw config resolution for Study additions"))
    equivalent = {"probes": [{"x": 2000.}], "response_bounds": [300., 500.], "response_checks": additional["response_checks"]}
    second = create_study({"prepared_run": context["prepared"]["run"], "sources": [formula], "additional_constraints": equivalent},
                          run_dir=tmp_path / "prepared")
    again, _, again_rows, arrays = load_study(second)
    assert again["constraint_application"] == application
    assert again_rows[0]["eligible"] == rows[0]["eligible"]
    np.testing.assert_array_equal(arrays["c0_train_prediction"], load_study(first)[3]["c0_train_prediction"])


def test_study_threshold_requires_a_declared_unit(synthetic_problem, tmp_path):
    with pytest.raises(ValueError, match="value and unit"):
        create_study({"problem": deepcopy(synthetic_problem),
                      "sources": [{"manual": {"id": "candidate", "expression": "1"}}],
                      "engineering_tolerance": {"metric": "mae", "value": .1}},
                     run_dir=tmp_path / "missing-unit")
