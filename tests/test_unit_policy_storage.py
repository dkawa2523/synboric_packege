from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import create_study, load_prediction_interval
from ml_platform_symbolic.config import _resolve_config as resolve_config
from ml_platform_symbolic.config import resolve_config as resolve_public_config
from ml_platform_symbolic.data import digest, prepare, read_json, write_json
from ml_platform_symbolic.equation_evaluation.api import open_study_evidence
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction
from ml_platform_symbolic.selection import assess_prediction_use
from ml_platform_symbolic.units import UNIT_RESOLVER, unit_policy, unit_spec


def test_current_prepare_study_and_model_freeze_unit_definitions(synthetic_problem, tmp_path):
    config = deepcopy(synthetic_problem)
    config["data"]["units"] = {"x": "J", "y": "J"}
    refs = prepare(resolve_public_config(config), tmp_path / "prepare")
    provenance = read_json(refs["run"])
    coordinates = provenance["unit_coordinates"]
    assert coordinates["unit_resolver"] == UNIT_RESOLVER
    assert coordinates["unit_definitions"]["J"]["dimensions"] == {"length": "2", "mass": "1", "time": "-2"}
    plan = {
        "prepared_run": refs["run"],
        "sources": [{"manual": {"id": "identity", "expression": "x"}}],
    }
    study = create_study(plan, run_dir=tmp_path / "study")
    with open_study_evidence(study) as (context, records, rows, _):
        assert context["unit_coordinates"]["unit_definitions"]["J"] == coordinates["unit_definitions"]["J"]
        assert rows[0]["requirements_eligible"]
        schema = {key: context[key] for key in ("variables", "target", "feature_ranges", "unit_coordinates")}
        equation = records[0]["equation"]
    model = load_prediction(save_prediction(tmp_path / "current.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {})))
    assert model.schema["unit_coordinates"]["unit_resolver"] == UNIT_RESOLVER
    np.testing.assert_allclose(model.predict(pd.DataFrame({"x": [1000, 2000]}), units={"x": "mJ"}), [1, 2])


def test_current_unknown_label_survives_later_resolver_recognition(tmp_path, monkeypatch):
    import ml_platform_symbolic.units as units

    variables = [{"id": "x0", "column": "signal", "unit": "unregistered_signal"}]
    equation = parse_expression("x0+1", variables, trainable=False)
    schema = {"variables": variables, "target": {"unit": "unregistered_signal"}, "feature_ranges": [[0, 3]]}
    path = save_prediction(tmp_path / "signal.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {}))
    model = load_prediction(path)
    assert model.schema["unit_coordinates"]["unit_definitions"]["unregistered_signal"] is None
    original = units._astropy_atom
    monkeypatch.setattr(units, "_astropy_atom", lambda label: unit_spec("J") if label == "unregistered_signal" else original(label))
    assert unit_spec("unregistered_signal") == unit_spec("J")
    loaded = load_prediction(path)
    np.testing.assert_array_equal(loaded.predict(pd.DataFrame({"signal": [1, 2]})), [2, 3])


def _interval_file(directory, schema, quantile, unit):
    frozen = Prediction.bind({"id": "f", "kind": "explicit", "equation":
        parse_expression("x0", schema["variables"], trainable=False)}, schema)
    choice = {"status": "frozen_prediction", "purpose": "local_prediction", "selected_id": "f",
        "study_sha256": "unit-policy-fixture", "subject": frozen.record["subject"],
        "equation": deepcopy(frozen.equation), "applicability_schema": deepcopy(frozen.schema)}
    decision = write_json(directory / "choice.json", choice)
    point = save_prediction(directory / "prediction.json", Prediction(frozen.record, {
        "decision": choice, "decision_sha256": digest(decision)}))
    return write_json(directory / "interval.json", {
        "schema_version": 1, "kind": "split_conformal_observation_interval", "prediction_sha256": digest(point),
        "quantile": quantile, "unit": unit, "alpha": .1, "candidate_id": "f",
        "decision_sha256": digest(decision), "study_sha256": choice["study_sha256"],
    })


def test_prediction_interval_width_uses_frozen_custom_definitions(tmp_path, monkeypatch):
    from ml_platform_symbolic.units import ATOMS, Unit

    monkeypatch.setitem(ATOMS, "saved_work", Unit({"length": 1}))
    monkeypatch.setitem(ATOMS, "saved_width", Unit({"length": 1}, scale=.5))
    schema = {
        "variables": [{"id": "x0", "column": "x", "unit": "saved_work"}],
        "target": {"column": "y", "unit": "saved_work"},
        "public_units": {"x": "saved_work", "y": "saved_width"},
        "unit_coordinates": {"columns": {"y": {"source_unit": "saved_width", "problem_unit": "saved_work",
                                                  "scale": .5, "offset": 0., "dimension_status": "known"}}},
    }
    _interval_file(tmp_path, schema, 2, "saved_width")
    monkeypatch.delitem(ATOMS, "saved_work")
    monkeypatch.delitem(ATOMS, "saved_width")
    interval = load_prediction_interval(tmp_path)
    assert interval.working_width == 1
    point, low, high = interval.predict(pd.DataFrame({"x": [2., 3.]}))
    np.testing.assert_array_equal(point, [4, 6])
    np.testing.assert_array_equal(low, [2, 4])
    np.testing.assert_array_equal(high, [6, 8])


def test_prediction_interval_cannot_reinterpret_frozen_unknown_width(tmp_path, monkeypatch):
    from ml_platform_symbolic.units import ATOMS, Unit

    schema = {
        "variables": [{"id": "x0", "column": "x", "unit": "later_signal"}],
        "target": {"column": "y", "unit": "later_signal"},
    }
    _interval_file(tmp_path, schema, 1, "m")
    monkeypatch.setitem(ATOMS, "later_signal", Unit({"length": 1}))
    assert unit_spec("later_signal") == unit_spec("m")
    with pytest.raises(ValueError, match="unknown units"):
        load_prediction_interval(tmp_path)


def test_prediction_use_width_criterion_uses_the_frozen_point_units(tmp_path, monkeypatch):
    from ml_platform_symbolic.units import ATOMS, Unit

    monkeypatch.setitem(ATOMS, "saved_work", Unit({"length": 1}))
    monkeypatch.setitem(ATOMS, "saved_width", Unit({"length": 1}, scale=.5))
    settings = {"alpha": .1, "exchangeability": "independent_rows", "group_column": None,
                "observation_model": "Independent calibration observations"}
    decision_path = write_json(tmp_path / "choice" / "decision.json", {
        "status": "frozen_prediction", "purpose": "local_prediction", "selected_id": "f",
        "study_sha256": "same-study", "missing_support": [],
        "calibration_plan": {**settings, "max_width": 5, "unit": "saved_width"},
    })
    schema = {
        "variables": [{"id": "x0", "column": "x", "unit": "saved_work"}],
        "target": {"column": "y", "unit": "saved_work"},
        "public_units": {"x": "saved_work", "y": "saved_work"},
    }
    directory = tmp_path / "interval"
    point = save_prediction(directory / "prediction.json", Prediction.bind({"id": "f", "kind": "explicit", "equation": parse_expression("x0", schema["variables"], trainable=False)}, schema, {"decision": read_json(decision_path), "decision_sha256": digest(decision_path)}))
    frozen = load_prediction(point)
    decision = {**read_json(decision_path), "subject": frozen.record["subject"],
                "equation": deepcopy(frozen.equation), "applicability_schema": deepcopy(frozen.schema)}
    write_json(decision_path, decision)
    point = save_prediction(point, Prediction(frozen.record, {"decision": decision, "decision_sha256": digest(decision_path)}))
    assert load_prediction(point).schema["unit_coordinates"]["unit_definitions"]["saved_width"]["scale"] == .5
    bundle = save_prediction(tmp_path / "point.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": parse_expression("x0", schema["variables"], trainable=False)}, {**schema, "feature_ranges": [[0, 5]]}, {"decision": read_json(decision_path)}))
    write_json(directory / "interval.json", {
        "schema_version": 1, "kind": "split_conformal_observation_interval", "prediction_sha256": digest(point),
        "quantile": 1, "unit": "saved_work", **settings,
        "decision_sha256": digest(decision_path), "candidate_id": "f", "study_sha256": "same-study",
    })
    monkeypatch.delitem(ATOMS, "saved_work")
    monkeypatch.delitem(ATOMS, "saved_width")
    assert load_prediction(bundle).schema["unit_coordinates"]["unit_definitions"]["saved_width"]["scale"] == .5
    accepted = assess_prediction_use(decision_path.parent, directory, run_dir=tmp_path / "accepted")
    result = read_json(accepted / "decision.json")
    assert result["status"] == "adopt" and result["calibrated_full_width"] == 4


def test_prepared_noise_quantities_retain_their_independent_unit_labels(synthetic_config, tmp_path, monkeypatch):
    from ml_platform_symbolic.units import ATOMS, Unit, convert_width

    monkeypatch.setitem(ATOMS, "small_energy", Unit({"mass": 1, "length": 2, "time": -2}, scale=.001))
    config = deepcopy(synthetic_config)
    config["data"]["units"] = {"x": "J", "y": "J"}
    sigma = {"value": 1, "unit": "small_energy"}
    config["observation_model"] = {
        "target_meaning": "observed_response",
        "errors": {"kind": "independent_additive_known_sigma", "inputs": {"x": sigma}, "target": sigma},
    }
    refs = prepare(resolve_config(config), tmp_path / "prepare")
    provenance = read_json(refs["run"])
    monkeypatch.delitem(ATOMS, "small_energy")
    assert unit_spec("small_energy") is None
    with unit_policy(provenance):
        assert convert_width(1, "small_energy", "J") == .001


def test_template_only_unit_is_frozen_before_worker_execution(synthetic_config, tmp_path, monkeypatch):
    from ml_platform_symbolic.engines.runner import discovery_job
    from ml_platform_symbolic.units import ATOMS, Unit

    monkeypatch.setitem(ATOMS, "slot_length", Unit({"length": 1}))
    config = deepcopy(synthetic_config)
    config["search"]["engines"] = ["template_enumeration"]
    config["constraints"]["equation_template"] = {
        "coordinate_space": "working",
        "ast": {"op": "mul", "args": [{"param": "gain"}, {"slot": "h", "args": [{"var": "x0"}]}]},
        "parameters": {"gain": {"value": 1., "trainable": True, "unit": "1/m"}},
        "slots": {"h": {"arguments": [{"name": "u", "unit": "1"}], "unit": "slot_length",
                         "allowed_operators": ["mul"], "max_nodes": 3}},
        "knowledge": {"kind": "hypothesis", "statement": "Dimensionful intermediate and inverse-length gain"},
    }
    resolved = resolve_config(config)
    refs = prepare(resolved, tmp_path / "prepare")
    provenance = read_json(refs["run"])
    monkeypatch.delitem(ATOMS, "slot_length")
    assert unit_spec("slot_length") is None
    job = discovery_job(refs, provenance, "template_enumeration", resolved["search"]["seeds"][0])
    with unit_policy(job):
        assert unit_spec("slot_length") == unit_spec("m")
