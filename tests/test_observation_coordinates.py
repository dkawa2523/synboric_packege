"""CSV identity and representability at shared public coordinate boundaries."""

import gzip
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.config import resolve_config
from ml_platform_symbolic.data import model_matrix, model_output, prepare, read_observations
from ml_platform_symbolic.units import apply_coordinate, convert_quantity, output_difference, output_width


@pytest.mark.parametrize("name", ["x", "y", "sample_id", "group"])
def test_duplicate_csv_headers_reject_read_prepare_and_cli(name, synthetic_problem, tmp_path, monkeypatch):
    from ml_platform_symbolic.__main__ import main
    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.hypotheses import Prediction, save_prediction

    source = tmp_path / "ambiguous.csv"
    source.write_text(f"sample_id,x,y,group,{name}\na,1,2,g,3\n")
    with pytest.raises(ValueError, match="Duplicate CSV"):
        read_observations(source)
    synthetic_problem["data"]["local_path"] = str(source)
    with pytest.raises(ValueError, match="Duplicate CSV"):
        prepare(resolve_config(synthetic_problem), tmp_path / "prepared")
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


@pytest.mark.parametrize("header", ['""', '" "'])
def test_a_quoted_empty_header_is_not_a_whitespace_line(header, tmp_path):
    source = tmp_path / "bad.csv"
    source.write_text(f"   \n{header}\nlegitimate_data\n", encoding="utf-8-sig")
    with pytest.raises(ValueError, match="CSV header names must be nonempty"):
        read_observations(source, identifiers=())


@pytest.mark.parametrize(("record", "error"), [
    ("001,1,2,extra", "header width"),
    ("001,1", "header width"),
    ("001\x00suffix,1,2", "NUL"),
    ("001,1\x00suffix,2", "NUL"),
    ("001,1,2\x00suffix", "NUL"),
])
def test_csv_structure_is_independent_of_the_columns_read(record, error, tmp_path):
    source = tmp_path / "observations.csv"
    source.write_text(f"sample_id,x,y\n{record}\n", encoding="utf-8")
    for columns in (None, ["sample_id"]):
        with pytest.raises(ValueError, match=error):
            read_observations(source, columns=columns)


@pytest.mark.parametrize(("covariance", "column"), [
    ({"kind": "known", "values": [[1]], "replicate_site_column": "y"}, "site"),
    ({"kind": "replicates", "structure": "full", "replicate_site_column": "site", "error_group_column": "y"}, "group"),
])
def test_gaussian_error_roles_cannot_read_the_target(covariance, column, synthetic_problem):
    synthetic_problem["observation_model"] = {
        "target_meaning": "observed_response",
        "errors": {"kind": "gaussian_eiv", "columns": ["y"], "units": {"y": "1"}, "covariance": covariance},
    }
    with pytest.raises(ValueError, match=f"target cannot act as .*{column}"):
        resolve_config(synthetic_problem)


def test_nested_repeat_sites_retain_their_identity_across_tables(synthetic_problem, tmp_path):
    from contextlib import ExitStack

    from ml_platform_symbolic.data import external_observation_identity, load_prepared_run, write_json

    source = synthetic_problem["data"]["local_path"]
    observations = read_observations(source)
    observations["site"] = "site-" + observations["group"].astype(str)
    observations.to_csv(source, index=False)
    synthetic_problem["observation_model"] = {
        "target_meaning": "observed_response", "replicate_site_column": "site",
    }
    cfg = resolve_config(synthetic_problem)
    refs = prepare(cfg, tmp_path / "prepared")
    _, provenance = load_prepared_run(refs)
    external = tmp_path / "external.csv"
    observations.iloc[:2].assign(sample_id=["a", "b"], group="new-group").to_csv(external, index=False)
    plan = write_json(tmp_path / "external.json", {
        "table": external.name, "units": {"x": "1", "y": "1"}, "source": "New rows at a previously used site",
    })

    def resolve(provenance):
        with ExitStack() as sources:
            return external_observation_identity(plan, provenance, None, sources=sources)[0]

    with pytest.raises(ValueError, match="replicate site IDs overlap"):
        resolve(provenance)
    cfg["observation_model"]["site_scope"] = "existing_sites"
    _, existing = load_prepared_run(prepare(cfg, tmp_path / "existing"))
    assert resolve(existing)["overlaps_prepared_sites"] is True
    observations.iloc[:2].assign(sample_id=["a", "b"], site="unseen-site").to_csv(external, index=False)
    with pytest.raises(ValueError, match="group IDs overlap"):
        resolve(existing)
    observations.loc[observations.index[-1], "site"] = "site-0"
    observations.to_csv(source, index=False)
    with pytest.raises(ValueError, match="Each replicate site must belong to one independent split group"):
        prepare(cfg, tmp_path / "crossed-groups")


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
    malformed_rows = predictor.evaluate_rows(malformed)
    assert malformed_rows.valid.tolist() == [True, False, False]
    assert malformed_rows.prediction.iloc[0] == 1. and malformed_rows.prediction.iloc[1:].isna().all()
    assert all(malformed_rows.invalid_reason.iloc[1:])
    with pytest.raises(ValueError, match="Expected numeric columns"):
        model_matrix(malformed, predictor.schema)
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
def test_prepare_checks_feature_and_target_conversion(column, synthetic_problem, tmp_path):
    source = synthetic_problem["data"]["local_path"]
    frame = pd.read_csv(source)
    frame[column] = 1e-322
    frame.to_csv(source, index=False)
    synthetic_problem["data"]["units"] = {**dict.fromkeys(("x", "y"), "s"), column: "ms"}
    with pytest.raises(ValueError, match="underflow"):
        prepare(resolve_config(synthetic_problem), tmp_path / "prepared")
    frame[column] = np.nan
    frame.to_csv(source, index=False)
    reason = "Expected numeric columns" if column == "x" else "observed target 'y'.*nonfinite"
    with pytest.raises(ValueError, match=reason) as rejected:
        prepare(resolve_config(synthetic_problem), tmp_path / "missing-observation")
    if column == "y":
        message = str(rejected.value)
        assert "'r0'" in message and "source values: [''," in message and "[ms]" in message


def test_csv_aliases_round_once_from_the_published_decimal(synthetic_problem, tmp_path):
    from decimal import Decimal, localcontext

    centimetres = "100.0000000000000111022302462516"
    metres = "1.000000000000000111022302462516"
    with localcontext() as context:
        context.prec = 55
        assert Decimal(centimetres) / 100 == Decimal(metres)
    expected = np.nextafter(1.0, np.inf)
    assert float(Decimal(metres)) == expected
    assert float(Decimal(str(float(centimetres))) / 100) != expected
    table = Path(synthetic_problem["data"]["local_path"])
    frame = pd.read_csv(table).assign(x=centimetres, y=metres)
    frame.to_csv(table, index=False)
    synthetic_problem["data"]["units"] = {"x": "cm", "y": "m"}
    refs = prepare(resolve_config(synthetic_problem), tmp_path / "prepared")
    with np.load(refs["train"], allow_pickle=False) as saved:
        assert (saved["source_X"][:, 0] == expected).all()
        assert (saved["y"] == expected).all()


def test_predict_records_the_projection_of_the_bytes_it_read(tmp_path, monkeypatch):
    from ml_platform_symbolic import predict_csv
    from ml_platform_symbolic.data import read_json
    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.hypotheses import Prediction, save_prediction

    saved = schema()
    model = save_prediction(tmp_path / "identity.json", Prediction.bind(
        {"id": "identity", "kind": "explicit", "equation": parse_expression("x0", saved["variables"], trainable=False)},
        saved))
    source = tmp_path / "input.csv"
    original = b"sample_id,x,unused\n001,1,data\n"
    replacement = b"sample_id,x,unused\n001,2,different\n"
    source.write_bytes(original)

    def read_during_update(path, **options):
        next_file = tmp_path / "next.csv"
        next_file.write_bytes(replacement)
        next_file.replace(path)
        try:
            frame, checksum = read_observations(path, **options)
            assert frame.columns.tolist() == ["sample_id", "x"]
            return frame, checksum
        finally:
            next_file.write_bytes(original)
            next_file.replace(path)

    monkeypatch.setattr("ml_platform_symbolic.data.read_observations", read_during_update)
    output = predict_csv(model, source, run_dir=tmp_path / "prediction")
    assert read_json(output / "prediction_info.json")["input_observations"]["sha256"] == hashlib.sha256(replacement).hexdigest()
    assert pd.read_csv(output / "inputs.csv", dtype=str).to_dict("records") == [{"sample_id": "001", "x": "2"}]
    assert pd.read_csv(output / "predictions.csv")["prediction"].tolist() == [2]


def test_public_csv_rounding_checks_the_working_value_after_conversion(tmp_path):
    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.hypotheses import Prediction, save_prediction
    from ml_platform_symbolic.model import predict_csv

    variables = [{"id": "x0", "column": "x", "unit": "m"}]
    prediction = Prediction.bind({"id": "identity", "kind": "explicit",
        "equation": parse_expression("x0", variables, trainable=False)},
        {"variables": variables, "target": {"column": "y", "unit": "m"}})
    path = save_prediction(tmp_path / "identity.json", prediction)
    for unit, text in (("m", "1e307\n1e-325\n2_0"), ("cm", "1e309\n1e-323\n2_000")):
        csv = tmp_path / f"{unit}.csv"
        csv.write_text("x\n" + text + "\n", encoding="utf-8")
        output = predict_csv(path, csv, run_dir=tmp_path / f"prediction-{unit}", units={"x": unit})
        rows = pd.read_csv(output / "predictions.csv")
        assert rows.valid.tolist() == [True, False, False]
        assert rows.prediction.iloc[0] == 1e307
        assert rows.prediction.iloc[1:].isna().all()


def test_subnormal_affine_zero_cancellation_and_invalid_masks():
    from ml_platform_symbolic.units import Unit

    assert convert_quantity(1e-310, "ms", "s", "value") > 0
    assert convert_quantity(-273.15, "degC", "K", "value") == 0
    assert convert_quantity(273.15, "K", "degC", "value") == 0
    assert apply_coordinate(273.15, 1, 273.15, inverse=True) == 0
    assert apply_coordinate(-2.0, 0.5, 1.0) == 0
    assert np.signbit(convert_quantity([-0.0, 0.0], "cm", "m")).tolist() == [True, False]
    assert np.signbit(convert_quantity([-0.0, 0.0], Unit({}, scale_exact=-2), "1")).tolist() == [False, True]
    result = model_output([0, np.nan, np.inf, -np.inf], schema(), "h")
    assert result[0] == 0 and np.isnan(result[1]) and np.isposinf(result[2]) and np.isneginf(result[3])
    with pytest.raises(ValueError, match="nonfinite"):
        convert_quantity(1e308, "h", "s", "value")


def test_temperature_coordinate_definition_reloads_value_and_difference():
    from ml_platform_symbolic.units import freeze_unit_definitions, unit_policy

    definitions = freeze_unit_definitions(["degF", "delta_degF", "K"])
    with unit_policy({"unit_coordinates": {"unit_definitions": definitions}}):
        np.testing.assert_array_equal(convert_quantity([32, 212], "degF", "K", "value"), [273.15, 373.15])
        np.testing.assert_array_equal(convert_quantity([273.15, 373.15], "K", "degF", "value"), [32, 212])
        np.testing.assert_array_equal(convert_quantity([0, 180], "delta_degF", "K", "difference"), [0, 100])
        with pytest.raises(ValueError, match="difference-unit role"):
            convert_quantity(32, "delta_degF", "K", "value")

    assert convert_quantity(35, "(cm^3)^(1/3)", "m") == .35


def test_signed_contrasts_widths_and_squared_losses_keep_reversed_coordinate_meaning():
    saved = schema()
    saved["unit_coordinates"] = {"columns": {"y": {"origin": "calibration",
        "source_unit": "s", "problem_unit": "s", "scale": -2., "offset": 100.,
    }}}
    np.testing.assert_array_equal(output_difference([-4., 4.], saved), [2., -2.])
    np.testing.assert_array_equal(output_width([4.], saved), [2.])
    np.testing.assert_array_equal(output_difference([-16., 16.], saved, squared=True), [-4., 4.])
    np.testing.assert_array_equal(output_difference([-4., 4.], saved, "ms"), [2000., -2000.])
    np.testing.assert_array_equal(output_width([4.], saved, "ms"), [2000.])
    assert output_difference(0., saved) == 0.
    assert np.isnan(output_difference(np.nan, saved))


def test_squared_loss_conversion_does_not_form_an_unrepresentable_squared_scale():
    saved = schema()
    saved["unit_coordinates"] = {"columns": {"y": {"origin": "calibration",
        "source_unit": "s", "problem_unit": "s", "scale": 1e-200, "offset": 0.,
    }}}
    assert output_difference(1e-300, saved, squared=True) == pytest.approx(1e100)
    with pytest.raises(ValueError, match="nonfinite"):
        output_difference(1e200, saved)
    with pytest.raises(ValueError, match="underflow"):
        output_difference(1e-322, schema(), "h")


def test_canonical_bounds_use_checked_conversion(synthetic_problem):
    synthetic_problem["data"].update(units={"x": "ms", "y": "s"}, domain={"x": [1e-322, 1]})
    with pytest.raises(ValueError, match="underflow"):
        resolve_config(synthetic_problem)


def test_calibration_target_uses_the_same_coordinate_boundary():
    from ml_platform_symbolic.data import observed_target

    context = schema()
    frame = pd.DataFrame({"sample_id": ["tiny-target"], "y": [1e-322]})
    with pytest.raises(ValueError, match="underflow.*tiny-target"):
        observed_target(frame, context, context["target"], "ms", scope="Calibration")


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
