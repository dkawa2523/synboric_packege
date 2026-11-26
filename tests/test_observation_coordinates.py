"""CSV identity and representability at shared public coordinate boundaries."""

import gzip
import sys

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.config import _resolve_config as resolve_config
from ml_platform_symbolic.data import model_matrix, model_output, prepare, read_observations
from ml_platform_symbolic.units import apply_coordinate, output_difference, output_width, quantity_conversion


@pytest.mark.parametrize("name", ["x", "y", "sample_id", "group"])
def test_duplicate_csv_headers_reject_read_prepare_and_cli(name, synthetic_config, tmp_path, monkeypatch):
    from ml_platform_symbolic.__main__ import main
    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.hypotheses import Prediction, save_prediction

    source = tmp_path / "ambiguous.csv"
    source.write_text(f"sample_id,x,y,group,{name}\na,1,2,g,3\n")
    with pytest.raises(ValueError, match="Duplicate CSV"):
        read_observations(source)
    synthetic_config["data"]["local_path"] = str(source)
    with pytest.raises(ValueError, match="Duplicate CSV"):
        prepare(resolve_config(synthetic_config), tmp_path / "prepared")
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    predictor = Prediction.bind({"id": "line", "kind": "explicit",
        "equation": parse_expression("x0", variables, trainable=False)},
        {"variables": variables, "target": {"column": "y", "unit": "1"}})
    saved = save_prediction(tmp_path / "prediction.json", predictor)
    monkeypatch.setattr(
        sys,
        "argv",
        ["symbolic", "predict", str(saved), "--data", str(source), "--run-dir", str(tmp_path / "prediction")],
    )
    with pytest.raises(ValueError, match="Duplicate CSV"):
        main()
    assert not (tmp_path / "prediction").exists()


@pytest.mark.parametrize("header", ["sample_id,,x", "sample_id, ,x", 'sample_id,"x', "sample_id,x\x00"])
def test_empty_or_malformed_csv_headers_reject(header, tmp_path):
    source = tmp_path / "bad.csv"
    source.write_text(header + "\na,1,2\n")
    with pytest.raises(ValueError, match="header"):
        read_observations(source)


def test_quoted_unique_names_bom_and_extra_columns_remain_literal(tmp_path):
    source = tmp_path / "quoted.csv"
    source.write_text('\ufeffsample_id,"x,one","x""two",extra\n001,1,2,notes\n', encoding="utf-8")
    frame = read_observations(source)
    assert list(frame.columns) == ["sample_id", "x,one", 'x"two', "extra"]
    assert frame.sample_id.tolist() == ["001"]
    assert frame.extra.tolist() == ["notes"]


def test_row_evaluation_keeps_missing_numeric_but_rejects_malformed_inputs(tmp_path):
    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.hypotheses import Prediction

    source = tmp_path / "rows.csv"
    source.write_text("sample_id,x\n001,1\n002,\n003,inf\n", encoding="utf-8")
    frame = read_observations(source)
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    predictor = Prediction.bind({"id": "identity", "kind": "explicit",
        "equation": parse_expression("x0", variables, trainable=False)},
        {"variables": variables, "target": {"column": "y", "unit": "1"}})
    rows = predictor.evaluate_rows(frame)
    assert frame.sample_id.tolist() == ["001", "002", "003"] and frame.x.iloc[1] == ""
    assert rows.valid.tolist() == [True, False, False]
    assert rows.prediction.iloc[0] == 1. and rows.prediction.iloc[1:].isna().all()
    assert rows.prediction_view_valid.iloc[1:].isna().all() and rows.output_coordinate_valid.iloc[1:].isna().all()
    with pytest.raises(ValueError, match="Expected numeric columns"):
        model_matrix(frame, predictor.schema)
    with pytest.raises(ValueError, match="Expected numeric columns"):
        model_matrix(frame, predictor.schema, allow_invalid=True)
    with pytest.raises(ValueError, match="Nonfinite input"):
        model_matrix(pd.DataFrame({"x": [1., np.nan]}), predictor.schema)
    malformed = frame.copy()
    malformed.loc[1, "x"] = "not-a-number"
    with pytest.raises(ValueError, match="Expected numeric columns"):
        predictor.evaluate_rows(malformed)
    source.write_text("sample_id,x\n,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing/empty identifier"):
        read_observations(source)


def schema():
    return {"variables": [{"id": "x0", "column": "x", "unit": "s"}], "target": {"column": "y", "unit": "s"}}


@pytest.mark.parametrize("frozen", [False, True])
def test_inference_input_output_and_widths_reject_loss_to_zero(frozen):
    saved = schema()
    if frozen:
        saved["unit_coordinates"] = {
            "columns": {
                "x": {"source_unit": "ms", "problem_unit": "s", "scale": 0.001, "offset": 0},
                "y": {"source_unit": "h", "problem_unit": "s", "scale": 3600, "offset": 0},
            }
        }
    with pytest.raises(ValueError, match="underflow"):
        model_matrix(pd.DataFrame({"x": [1e-322]}), saved, units={"x": "ms"})
    rows = model_matrix(pd.DataFrame({"x": [1000., 1e-322]}), saved, units={"x": "ms"},
                        allow_invalid=True, allow_invalid_numeric=True)
    assert rows[0, 0] == 1. and np.isnan(rows[1, 0])
    for difference in (False, True):
        with pytest.raises(ValueError, match="underflow"):
            model_output([1e-322], saved, "h", difference=difference)


@pytest.mark.parametrize("column", ["x", "y"])
def test_prepare_checks_feature_and_target_conversion(column, synthetic_config, tmp_path):
    source = synthetic_config["data"]["local_path"]
    frame = pd.read_csv(source)
    frame[column] = 1e-322
    frame.to_csv(source, index=False)
    synthetic_config["data"].update(units={"x": "s", "y": "s"}, source_units={column: "ms"})
    with pytest.raises(ValueError, match="underflow"):
        prepare(resolve_config(synthetic_config), tmp_path / "prepared")
    frame[column] = np.nan
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError, match="Expected numeric columns"):
        prepare(resolve_config(synthetic_config), tmp_path / "missing-observation")


def test_subnormal_affine_zero_cancellation_and_invalid_masks():
    assert apply_coordinate(1e-310, *quantity_conversion("ms", "s", "value")) > 0
    assert apply_coordinate(-273.15, *quantity_conversion("degC", "K", "value")) == 0
    assert apply_coordinate(273.15, *quantity_conversion("K", "degC", "value")) == 0
    assert apply_coordinate(273.15, 1, 273.15, inverse=True) == 0
    assert apply_coordinate(-2.0, 0.5, 1.0) == 0
    result = model_output([0, np.nan, np.inf, -np.inf], schema(), "h")
    assert result[0] == 0 and np.isnan(result[1]) and np.isposinf(result[2]) and np.isneginf(result[3])
    with pytest.raises(ValueError, match="nonfinite"):
        apply_coordinate(1e308, *quantity_conversion("h", "s", "value"))


def test_signed_contrasts_widths_and_squared_losses_keep_reversed_coordinate_meaning():
    saved = schema()
    saved["unit_coordinates"] = {"columns": {"y": {
        "source_unit": "s", "problem_unit": "s", "scale": -2., "offset": 100.,
    }}}
    np.testing.assert_array_equal(output_difference([-4., 4.], saved), [2., -2.])
    np.testing.assert_array_equal(output_width([4.], saved), [2.])
    np.testing.assert_array_equal(output_difference([-16., 16.], saved, squared=True), [-4., 4.])
    assert output_difference(0., saved) == 0.
    assert np.isnan(output_difference(np.nan, saved))


def test_squared_loss_conversion_does_not_form_an_unrepresentable_squared_scale():
    saved = schema()
    saved["unit_coordinates"] = {"columns": {"y": {
        "source_unit": "s", "problem_unit": "s", "scale": 1e-200, "offset": 0.,
    }}}
    assert output_difference(1e-300, saved, squared=True) == pytest.approx(1e100)
    with pytest.raises(ValueError, match="nonfinite"):
        output_difference(1e200, saved)
    with pytest.raises(ValueError, match="underflow"):
        output_difference(1e-322, schema(), "h")


def test_canonical_bounds_use_checked_conversion(synthetic_config):
    synthetic_config["data"].update(units={"x": "ms", "y": "s"}, domain={"x": [1e-322, 1]})
    with pytest.raises(ValueError, match="underflow"):
        resolve_config(synthetic_config)


def test_calibration_target_uses_the_same_coordinate_boundary():
    from types import SimpleNamespace

    from ml_platform_symbolic.prediction_intervals import _prediction_observations

    model = SimpleNamespace(schema=schema(), working_prediction=lambda frame, units: np.zeros(len(frame)))
    frame = pd.DataFrame({"x": [1.0], "y": [1e-322]})
    with pytest.raises(ValueError, match="underflow"):
        _prediction_observations(model, frame, {"y": "ms"})


def test_compressed_csv_preserves_unique_headers_and_rejects_duplicates(tmp_path):
    source = tmp_path / "observations.csv.gz"
    with gzip.open(source, "wt", encoding="utf-8") as stream:
        stream.write('   \nsample_id,"x,one",extra\n001,1,notes\n')
    frame = read_observations(source)
    assert list(frame.columns) == ["sample_id", "x,one", "extra"]
    assert frame.sample_id.tolist() == ["001"]
    with gzip.open(source, "wt", encoding="utf-8") as stream:
        stream.write("sample_id,x,x\n001,1,2\n")
    with pytest.raises(ValueError, match="Duplicate CSV"):
        read_observations(source)
