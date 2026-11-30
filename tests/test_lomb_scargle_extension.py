"""Verify the external period search against independent weighted least squares."""

from pathlib import Path

import numpy as np
import pytest

from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryRequest


def test_weighted_grid_score_native_model_and_invalid_frequency(tmp_path, monkeypatch):
    extension_dir = Path(__file__).resolve().parents[1] / "examples/extensions/installed_extension"
    monkeypatch.syspath_prepend(str(extension_dir))
    import workbench_lomb_scargle as extension

    t = np.array([0., .13, .48, .94, 1.27, 2.1, 2.27, 3.04, 4.19])
    y = 7 + .9 * np.sin(2 * np.pi * .43 * t) - .4 * np.cos(2 * np.pi * .43 * t)
    y[-1] += 1.8
    weights = np.array([.1, 2.5, .4, .9, .05, .5, 1., .3, .2])
    grid = [.25, .39, .43, .47, .8]
    variable = {"id": "x0", "column": "time", "unit": "s"}
    request = DiscoveryRequest(t[:, None], y, np.arange(len(y)), [variable], {"unit": "m"},
                               ["add", "mul", "sin", "cos"], {}, 0, {"frequencies_hz": grid}, weights=weights)
    context = DiscoveryContext(tmp_path)
    result = extension.discover(request, context)
    candidate, = result.candidates
    survey = read_json(result.native_artifacts["periodogram"])
    errors = []
    for frequency in grid:
        angle = 2 * np.pi * frequency * t
        matrix = np.column_stack([np.ones_like(t), np.sin(angle), np.cos(angle)])
        coef = np.linalg.lstsq(matrix * np.sqrt(weights[:, None]), y * np.sqrt(weights), rcond=None)[0]
        errors.append(np.dot(weights, (y - matrix @ coef) ** 2))
    reference = np.dot(weights, (y - np.average(y, weights=weights)) ** 2)
    np.testing.assert_allclose([row["power"] for row in survey["scores"]], 1 - np.asarray(errors) / reference)
    assert survey["selected"]["frequency_hz"] == grid[np.argmin(errors)]
    assert candidate.native_check["passed"] and candidate.equation["parameters"]["omega"]["unit"] == "rad/s"
    assert candidate.equation["parameters"]["omega"]["trainable"] is False
    request.y = np.full(len(t), 5.)
    constant = extension.discover(request, context)
    assert constant.status == "ok" and not constant.candidates and "Constant Train target" in constant.summary["reason"]
    request.y = y
    request.X = np.zeros((len(t), 1))
    singular = extension.discover(request, context)
    assert singular.status == "ok" and not singular.candidates
    assert all("rank" in row["reason"] for row in read_json(singular.native_artifacts["periodogram"])["scores"])

    request.options = {"frequencies_hz": [.5, .5]}
    with pytest.raises(ValueError, match="strictly increasing"):
        extension.validate_request(request, context)
    request.options = {"frequencies_hz": grid}
    request.limits["allowed_variables"] = []
    with pytest.raises(ValueError, match="allowed variable"):
        extension.validate_request(request, context)
    request.limits = {}
    request.operators.remove("cos")
    with pytest.raises(ValueError, match="cos"):
        extension.validate_request(request, context)
    request.variables[0]["unit"] = "m"
    with pytest.raises(ValueError, match="time input"):
        extension.validate_request(request, context)


def test_period_search_deadline_preserves_scores_without_a_grid_winner(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/extensions/installed_extension"))
    import workbench_lomb_scargle as extension

    times = np.array([0., .13, .49, .94, 1.37, 2.06])
    variable = {"id": "x0", "column": "time", "unit": "s"}
    request = DiscoveryRequest(times[:, None], np.sin(times), np.arange(len(times)), [variable], {"unit": "m"},
                               ["add", "mul", "sin", "cos"], {}, 0, {"frequencies_hz": [.22, .33, .44]})
    clock = iter([0., 2.])
    monkeypatch.setattr(extension, "monotonic", lambda: next(clock))
    result = extension.discover(request, DiscoveryContext(tmp_path, deadline=1.))
    survey = read_json(result.native_artifacts["periodogram"])
    assert result.status == "partial" and not result.candidates and not result.summary["native_outputs"]
    assert result.summary["native_execution_status"] == "interrupted"
    assert not survey["evaluated_entire_grid"] and survey["selected"] is None
    assert [row["frequency_hz"] for row in survey["scores"]] == [.22]
    assert np.isfinite(survey["scores"][0]["power"])
    work = result.summary["native_work"]
    assert work["declared_frequencies"] == 3 and work["periodogram_scores_attempted"] == 1
    assert work["selected_coefficient_fits_attempted"] == 0
