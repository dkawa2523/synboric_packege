"""A supplied physical family is an explicit baseline, not symbolic discovery."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from current_flow import explicit_choice, study_flow
from ml_platform_symbolic import finalize_hypothesis
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.hypotheses import load_prediction


def test_supplied_dimensional_family_fits_only_free_parameters(synthetic_config, tmp_path):
    options = {
        "equation": {
            "schema_version": 1,
            "ast": {
                "op": "add",
                "args": [
                    {"op": "add", "args": [
                        {"param": "offset"},
                        {"op": "mul", "args": [{"param": "velocity"}, {"var": "x0"}]},
                    ]},
                    {"op": "mul", "args": [
                        {"param": "scale"},
                        {"op": "mul", "args": [
                            {"param": "g"},
                            {"op": "pow_int", "args": [{"var": "x0"}, {"const": 2}]},
                        ]},
                    ]},
                ],
            },
            "parameters": {
                "offset": {"value": 0, "unit": "m", "trainable": True, "bounds": [None, None]},
                "velocity": {"value": 0, "unit": "m/s", "trainable": True, "bounds": [None, None]},
                "scale": {"value": 1, "unit": "1", "trainable": True, "bounds": [None, None]},
            },
        },
    }
    options["equation"]["parameters"]["scale"]["bounds"] = [0, 1]
    cfg = deepcopy(synthetic_config)
    cfg["data"].update(units={"x": "s", "y": "m"}, fixed_constants={"g": {"value": 9.80665, "unit": "m/s2"}})
    cfg["search"].update(
        engines=["known_form"], operators=["add", "mul", "pow_int"], engine_options={"known_form": options}
    )
    cfg["constraints"]["require_units"] = True
    _, _, study = study_flow(cfg, tmp_path / "known-family", purpose="local_prediction", engineering_tolerance=1e-7)
    _, decision = explicit_choice(study, tmp_path / "known-family")
    result = finalize_hypothesis(study, decision, run_dir=tmp_path / "known-family/final-audit")
    _, records, rows, _ = load_study(study)
    selected = next(i for i, record in enumerate(records) if record["id"] == result.extra["selected_id"])
    assert result.metrics["final_rmse"] < 1e-7
    model = load_prediction(result.artifacts["model_bundle"])
    assert model.equation["parameters"]["g"] == {
        "value": 9.80665,
        "unit": "m/s2",
        "trainable": False,
        "bounds": [9.80665, 9.80665],
        "origin": "declared_fixed_constant",
    }
    assert 0 <= model.equation["parameters"]["scale"]["value"] <= 1
    assert model.metadata["origin"]["summary"]["method_kind"] == "user_supplied_family_reference"
    diagnostic = model.metadata["origin"]["summary"]["coefficient_fit"]
    assert diagnostic["success"] and diagnostic["nfev"] > 0
    assert "g" not in diagnostic["free_parameters"]
    assert all(check["status"] == "pass" for check in rows[selected]["checks"] if check["required"])


@pytest.mark.parametrize("mode,expected,eligible", [("search", 2.9, True), ("filter", 2.0, False)])
def test_known_form_response_changes_the_fit_only_in_search_mode(synthetic_config, tmp_path, mode, expected, eligible):
    cfg = synthetic_config
    table = pd.read_csv(cfg["data"]["local_path"])
    table["y"] = 2 * table["x"]
    table.to_csv(cfg["data"]["local_path"], index=False)
    equation = {"schema_version": 1,
                "ast": {"op": "mul", "args": [{"param": "a"}, {"var": "x0"}]},
                "parameters": {"a": {"value": 2., "unit": "1", "trainable": True}}}
    cfg["search"].update(engines=["known_form"], response_mode=mode,
                         engine_options={"known_form": {"equation": equation}})
    cfg["constraints"].update(probes=[{"x": 1}], response_bounds=[2.9, 3.1])
    _, _, study = study_flow(cfg, tmp_path / mode)
    _, [record], [row], _ = load_study(study)
    assert row["eligible"] is eligible
    np.testing.assert_allclose(record["equation"]["parameters"]["a"]["value"], expected, atol=1e-6)
    assert ("response_fit" in record["origin"]["summary"]) is (mode == "search")
