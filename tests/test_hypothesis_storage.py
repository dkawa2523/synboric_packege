from problem_fixtures import public_study_input
import json
from copy import deepcopy

import numpy as np
import pytest
from ml_platform_symbolic.data import read_json, write_json
from ml_platform_symbolic.equation_evaluation import create_study, load_study
from ml_platform_symbolic.hypotheses import predict_working
from ml_platform_symbolic.hypothesis_storage import read_hypotheses, write_hypotheses


def test_shared_evidence_is_immutable_and_candidate_coefficients_are_independent(tmp_path):
    origin = {"engine": "arbitrary_engine", "summary": {"ledger": ["record" * 100] * 20}}
    records = [
        {
            "id": "point",
            "kind": "explicit",
            "origin": origin,
            "equation": {"parameters": {"c": {"value": 1.0000000000000002, "trainable": True}}},
        },
        {
            "id": "ensemble",
            "kind": "ensemble",
            "origin": deepcopy(origin),
            "members": [{"weight": 0.125, "equation": {}}, {"weight": 0.875, "equation": {}}],
        },
        {
            "id": "implicit",
            "kind": "implicit",
            "origin": deepcopy(origin),
            "residual": {"const": -0.0},
            "predictor": None,
            "prediction_unavailable_reason": "two branches",
        },
        {
            "id": "failed",
            "kind": "native_result",
            "origin": {"engine": "other", "seed": 7},
            "unavailable_reason": "native failure",
            "native_payload": {"retained": [1, 2]},
        },
    ]
    before = deepcopy(records)
    path = write_hypotheses(tmp_path / "pool.json", records)
    assert records == before
    assert len(read_json(path)["contexts"]) == 2
    assert path.stat().st_size < len(json.dumps(records).encode()) / 2
    restored = read_hypotheses(path)
    assert restored == before
    assert np.signbit(restored[2]["residual"]["const"])
    assert restored[0]["origin"] is restored[1]["origin"]
    assert deepcopy(restored)[0]["origin"] is restored[0]["origin"]
    with pytest.raises(TypeError, match="immutable"):
        restored[0]["origin"]["summary"]["ledger"][0] = "changed by caller"
    with pytest.raises(TypeError, match="immutable"):
        restored[0]["origin"].update(engine="other")
    copy = deepcopy(restored[0])
    copy["equation"]["parameters"]["c"]["value"] = 9.0
    assert restored[0]["equation"]["parameters"]["c"]["value"] == 1.0000000000000002
    assert restored[1]["origin"] == origin
    assert read_hypotheses(path) == before


def test_context_numeric_types_and_empty_pool(tmp_path):
    records = [{"id": str(i), "origin": {"value": value}} for i, value in enumerate([True, 1, 1.0, -0.0, 0.0])]
    path = write_hypotheses(tmp_path / "pool.json", records)
    assert len(read_json(path)["contexts"]) == 5
    restored = read_hypotheses(path)
    assert [type(r["origin"]["value"]) for r in restored] == [bool, int, float, float, float]
    assert np.signbit(restored[3]["origin"]["value"])
    assert read_hypotheses(write_hypotheses(tmp_path / "empty.json", [])) == []


@pytest.mark.parametrize("corruption", ["missing", "negative", "boolean", "override", "extra", "unused", "duplicate"])
def test_bad_references_fail_closed(tmp_path, corruption):
    path = write_hypotheses(tmp_path / "pool.json", [{"id": "one", "origin": {"engine": "test"}}])
    payload = read_json(path)
    if corruption in {"missing", "negative", "boolean"}:
        payload["records"][0]["context"] = {"missing": 9, "negative": -1, "boolean": True}[corruption]
    elif corruption == "override":
        payload["records"][0]["record"]["origin"] = {"engine": "wrong"}
    elif corruption == "extra":
        payload["contexts"][0]["equation"] = {}
    elif corruption == "unused":
        payload["contexts"].append({})
    else:
        payload["records"].append(deepcopy(payload["records"][0]))
    write_json(path, payload)
    with pytest.raises(ValueError):
        read_hypotheses(path)


@pytest.mark.parametrize("failure", ["encoding", "flush", "replace"])
def test_interrupted_write_preserves_previous_file_and_allows_retry(tmp_path, monkeypatch, failure):
    from ml_platform_symbolic import data

    old = [{"id": "old", "origin": {"engine": "test"}}]
    new = [{"id": "new", "origin": {"engine": "test"}, "candidate_value": float("nan") if failure == "encoding" else 1}]
    path = write_hypotheses(tmp_path / "pool.json", old)
    before = path.read_bytes()

    def fail(*args):
        raise OSError("simulated interrupted persistence")

    with monkeypatch.context() as patch:
        if failure != "encoding":
            patch.setattr(data.os, "fsync" if failure == "flush" else "replace", fail)
        with pytest.raises((OSError, ValueError)):
            write_hypotheses(path, new)
    assert path.read_bytes() == before
    assert read_hypotheses(path) == old
    assert not list(tmp_path.glob("*.pending"))
    new[0]["candidate_value"] = 1
    write_hypotheses(path, new)
    assert read_hypotheses(path) == new


def test_checksum_binds_shared_hypothesis_context(tmp_path, synthetic_config):
    study = create_study(
        public_study_input({"problem": synthetic_config, "sources": [{"manual": {"id": "one", "expression": "x"}}]}),
        run_dir=tmp_path / "study",
    )
    payload = read_json(study / "hypotheses.json")
    payload["contexts"][0]["origin"]["knowledge"] = "tampered"
    write_json(study / "hypotheses.json", payload)
    with pytest.raises(ValueError, match="Study evidence changed"):
        load_study(study)


def test_saved_ast_origin_is_data_only_without_importing_discovery(tmp_path, monkeypatch):
    engine = "independent_reference"
    from ml_platform_symbolic.engines import registry

    def forbidden(*args, **kwargs):
        pytest.fail("Saved AST prediction must not import a discovery adapter")

    monkeypatch.setattr(registry, "get_engine", forbidden)
    monkeypatch.setattr(registry, "import_module", forbidden)
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    records = [{
        "id": f"{engine}/7/0@native",
        "kind": "explicit",
        "origin": {"engine": engine, "seed": 7, "summary": {"method_kind": "external symbolic equation"}},
        "equation": {
            "schema_version": 2,
            "ast": {"op": "mul", "args": [{"param": "a"}, {"var": "x0"}]},
            "parameters": {"a": {"value": 2.3, "trainable": True, "unit": "1"}},
        },
    }]
    X = np.array([[0.0], [1.0], [np.nan]])
    expected, expected_valid = predict_working(records[0], X, variables)
    path = write_hypotheses(tmp_path / "saved.json", records)
    before = path.read_bytes()
    restored = read_hypotheses(path)
    assert restored == records
    actual, valid = predict_working(restored[0], X, variables)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(valid, expected_valid)
    assert valid.tolist() == [True, True, False]
    assert path.read_bytes() == before
