import json
from copy import deepcopy

import numpy as np
import pytest
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.equation_evaluation import create_study, load_study
from ml_platform_symbolic.hypothesis_storage import (
    pack_hypotheses,
    read_hypotheses,
    unpack_hypotheses,
    write_hypotheses,
)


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
            "origin": {"engine": "other", "seed": 7, "summary": {"status": "failed", "reason": "native failure"}},
            "unavailable_reason": "native failure",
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


def test_report_storage_keeps_all_rows_types_and_shared_owners():
    from ml_platform_symbolic.report_data import REPORT_SCHEMA, pack_report_view, resolve_report_view

    rows = [{"sample_id": str(i), "value": [True, 1, 1.0, -0.0, 0.0, None][i % 6],
             "valid": i % 4 != 0, "condition": {"stage": "saved", "text": "condition" * 120}}
            for i in range(1027)]
    rows[0].pop("value")  # Missing field is not a recorded null.
    source = {"profile_evidence": {"ledger": ["retained" * 200] * 10}}
    records = [{"id": str(i), "equation": {"ast": {"const": float(i)}, "parameters": {}}} for i in range(2)]
    hypotheses = pack_hypotheses(records)
    cards = [{"id": str(i), "kind": "explicit", "record_index": i, "record_sha256": hypotheses["records"][i]["sha256"],
              "label": "S" + str(i), "source": deepcopy(source),
              "parameters": [{"name": "a", "value": float(i)}],
              "equation_output": {"equation": deepcopy(records[i]["equation"]),
                                  "parameters": [{"name": "a", "value": float(i)}]}}
             for i in range(2)]
    model = {"candidate_id": "0", "parameters": cards[0]["equation_output"]["parameters"]}
    condition = rows[0]["condition"]
    other_condition = dict(reversed(list(condition.items())))
    view = {"schema_version": REPORT_SCHEMA, "subjects": cards, "requests": [], "hypotheses": hypotheses,
            "sections": [{"id": "saved", "tables": [{"id": "observations", "rows": rows},
                {"id": "conditions", "rows": [{"condition": condition}]},
                {"id": "condition_fields", "rows": [{"condition": other_condition}]}]}],
            "plots": {"models": [model], "figures": [{"id": "all", "kind": "residual",
                "source_table": "observations", "rows": rows, "models": [model]}]}}
    before = deepcopy(view)
    packed = pack_report_view(view)
    assert view == before
    assert len(packed["sources"]) == 1
    assert packed["subjects"][0]["output_fields"]["parameters"] == "parameters"
    assert packed["subjects"][0]["equation_output"]["equation_record_path"] == [0, "equation"]
    assert "rows" not in packed["plots"]["figures"][0]
    assert len(packed["sections"][0]["tables"][0]["row_storage"]["chunks"]) == 3
    assert packed["shared_table_values"] == [condition]
    assert packed["sections"][0]["tables"][1]["row_storage"]["chunks"][0]["shared_values"] == [[0, 0]]
    assert "shared_values" not in packed["sections"][0]["tables"][2]["row_storage"]["chunks"][0]
    assert len(json.dumps(packed).encode()) < len(json.dumps(view).encode()) / 2
    restored = resolve_report_view(json.loads(json.dumps(packed)))
    assert restored == view
    assert list(restored["sections"][0]["tables"][2]["rows"][0]["condition"]) == list(other_condition)
    restored_rows = restored["sections"][0]["tables"][0]["rows"]
    assert "value" not in restored_rows[0]
    assert [type(restored_rows[i]["value"]) for i in (1, 2, 3, 4, 5, 6)] == [int, float, float, float, type(None), bool]
    assert np.signbit(restored_rows[3]["value"]) and not np.signbit(restored_rows[4]["value"])
    with pytest.raises(TypeError, match="immutable"):
        restored_rows[1]["condition"]["stage"] = "another fit"
    wrong_state = deepcopy(packed)
    wrong_state["subjects"][0]["equation_output"]["equation_record_path"] = [1, "equation"]
    with pytest.raises(ValueError, match="record reference"):
        resolve_report_view(wrong_state)
    invalid_shared = deepcopy(packed)
    invalid_shared["sections"][0]["tables"][1]["row_storage"]["chunks"][0]["shared_values"][0][1] = 1
    with pytest.raises(ValueError, match="shared scientific table"):
        resolve_report_view(invalid_shared)
    invalid_value = deepcopy(packed)
    invalid_value["shared_table_values"][0]["stage"] = "another fit"
    with pytest.raises(ValueError, match="checksum"):
        resolve_report_view(invalid_value)
    packed["sections"][0]["tables"][0]["row_storage"]["chunks"][1]["offset"] = 0
    with pytest.raises(ValueError, match="chunk"):
        resolve_report_view(packed)


def test_json_write_budget_is_atomic_and_counts_utf8(tmp_path):
    path = write_json(tmp_path / "bounded.json", {"old": True})
    before = path.read_bytes()
    with pytest.raises(ValueError, match="exceeds 20 bytes while writing"):
        write_json(path, {"text": "large" * 10}, max_bytes=20)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.pending"))


def test_execution_artifact_writers_preserve_previous_files_on_reader_budget_failure(tmp_path, monkeypatch):
    from ml_platform_symbolic import hypotheses
    from ml_platform_symbolic.expressions import parse_expression

    variables = [{"id": "x", "column": "x", "unit": "1"}]
    equation = parse_expression("x", variables, trainable=False)
    prediction = hypotheses.Prediction.bind({"id": "point", "kind": "explicit", "equation": equation},
        {"variables": variables, "target": {"column": "y", "unit": "1"}})
    point = hypotheses.save_prediction(tmp_path / "point.json", prediction)
    before = point.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(hypotheses, "MAX_PREDICTION_BYTES", 1024)
        oversized = hypotheses.Prediction(prediction.record, {"description": "retained" * 1000})
        with pytest.raises(ValueError, match="1024 bytes"):
            hypotheses.save_prediction(point, oversized)
    assert point.read_bytes() == before
    assert hypotheses.load_prediction(point).equation == prediction.equation
    assert not list(tmp_path.glob("*.pending"))


def test_indexed_report_states_keep_original_ids_but_study_ids_stay_unique(tmp_path):
    records = [{"id": "same/native/id", "origin": {"engine": "example"},
                "equation": {"parameters": {"a": {"value": value}}}} for value in (1., 2.)]
    payload = pack_hypotheses(records)
    restored = unpack_hypotheses(payload)
    assert restored == records and restored[0]["origin"] is restored[1]["origin"]
    assert [item["equation"]["parameters"]["a"]["value"] for item in restored] == [1., 2.]
    with pytest.raises(ValueError, match="Duplicate hypothesis id"):
        write_hypotheses(tmp_path / "invalid-study.json", records)
    with pytest.raises(ValueError, match="Duplicate hypothesis id"):
        read_hypotheses(write_json(tmp_path / "report-is-not-study.json", payload))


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


def test_quantity_reads_its_frozen_subject_and_full_audit_detects_other_damage(tmp_path, synthetic_problem, monkeypatch):
    from zipfile import ZIP_DEFLATED, ZipFile

    from ml_platform_symbolic import evaluate_equations
    from ml_platform_symbolic.equation_evaluation import study_storage
    from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result

    study = create_study(
        {"problem": synthetic_problem, "sources": [
            {"manual": {"id": "one", "expression": "x"}},
            {"manual": {"id": "two", "expression": "2*x"}},
        ]},
        run_dir=tmp_path / "study",
    )
    original = study / "evidence.zip"
    changed = tmp_path / "changed.zip"
    with ZipFile(original) as source, ZipFile(changed, "w", ZIP_DEFLATED) as target:
        for name in source.namelist():
            raw = source.read(name)
            target.writestr(name, raw + b"\n" if name == "subject/0/record.json" else raw)
    changed.replace(original)

    read_members, read_arrays = [], []
    member, array = study_storage._member, study_storage._Arrays.__getitem__

    def track_member(archive, name, checksum):
        read_members.append(name)
        return member(archive, name, checksum)

    def track_array(arrays, name):
        read_arrays.append(name)
        return array(arrays, name)

    monkeypatch.setattr(study_storage, "_member", track_member)
    monkeypatch.setattr(study_storage._Arrays, "__getitem__", track_array)
    request = {"kind": "quantity", "ids": ["two@manual"],
               "quantities": {"one": {"unit": "1", "definition": {"expression": "1"}}}}
    result = read_evaluation_result(evaluate_equations(study, request, run_dir=tmp_path / "quantity"))
    [row] = result["results"]
    assert row["id"] == "two@manual" and row["quantities"][0]["value"] == 1
    assert [name for name in read_members if name.startswith("subject/")] == ["subject/1/record.json"]
    assert not any(name.endswith(("_X", "_y", "prediction")) for name in read_arrays)
    with pytest.raises(ValueError, match="Study evidence changed"):
        evaluate_equations(study, {**request, "ids": ["one@manual"]}, run_dir=tmp_path / "damaged")
    with pytest.raises(ValueError, match="Study evidence changed"):
        load_study(study)


def test_scoped_quantity_rejects_inconsistent_observation_array_shape(tmp_path, synthetic_problem):
    from hashlib import sha256
    from io import BytesIO
    from zipfile import ZIP_DEFLATED, ZipFile

    from ml_platform_symbolic import evaluate_equations

    study = create_study({"problem": synthetic_problem, "sources": [
        {"manual": {"id": "line", "expression": "x"}},
    ]}, run_dir=tmp_path / "study")
    manifest = read_json(study / "study.json")
    entry = manifest["arrays"]["train_ids"]
    member = f"array/{entry['index']}.npy"
    evidence, changed = study / "evidence.zip", tmp_path / "changed.zip"
    with ZipFile(evidence) as original, ZipFile(changed, "w", ZIP_DEFLATED) as modified:
        for name in original.namelist():
            content = original.read(name)
            if name == member:
                ids = np.load(BytesIO(content), allow_pickle=False)
                encoded = BytesIO()
                np.lib.format.write_array_header_1_0(encoded, {
                    "descr": np.lib.format.dtype_to_descr(ids.dtype), "fortran_order": False,
                    "shape": (len(ids) + 1,),
                })
                encoded.write(ids.tobytes())
                content = encoded.getvalue()
                changed_sha256 = sha256(content).hexdigest()
            modified.writestr(name, content)
    changed.replace(evidence)
    request = {"kind": "quantity", "ids": ["line@manual"], "quantities": {
        "one": {"unit": "1", "definition": {"expression": "1"}},
    }}
    with pytest.raises(ValueError, match="Study numerical evidence changed: train_ids"):
        evaluate_equations(study, request, run_dir=tmp_path / "bad_checksum")
    entry["sha256"] = changed_sha256
    write_json(study / "study.json", manifest)
    with pytest.raises(ValueError, match="Invalid Study numerical array shape or dtype: train_ids"):
        evaluate_equations(study, request, run_dir=tmp_path / "bad_shape")


def test_empty_partial_discovery_binds_its_candidate_file_before_study(synthetic_problem, tmp_path):
    from ml_platform_symbolic import prepare_problem
    from ml_platform_symbolic.engines.base import DiscoveryResult
    from ml_platform_symbolic.engines.runner import _finalize_discovery, _persist_result, discovery_job, discovery_request
    from ml_platform_symbolic.equation_evaluation.api import open_study_evidence

    synthetic_problem["search"].update(engines=["linear"], candidate_pool_policy="all")
    refs = prepare_problem(synthetic_problem, run_dir=tmp_path / "prepared")
    discovery = tmp_path / "discovery"
    discovery.mkdir()
    provenance = read_json(refs["run"])
    job = discovery_job(refs, provenance, "linear", 42, directory=discovery)
    job_path = write_json(discovery / "job.json", job)
    result = DiscoveryResult([], "partial", {"native_execution_status": "interrupted",
                                             "reason": "Interrupted before a candidate was saved"})
    summary = _persist_result(result, job_path, job, discovery_request(job), {})
    publication = _finalize_discovery(summary, job_path, job)
    candidate_path = discovery / "candidates.jsonl"
    assert candidate_path.read_bytes() == b""
    plan = {"prepared_run": refs["run"], "sources": [{"discovery": publication["summary"]}]}
    study = create_study(plan, run_dir=tmp_path / "study")
    context, [record], [row], _ = load_study(study)
    assert context["source_bindings"][str(candidate_path)] == digest(candidate_path)
    assert record["kind"] == "native_result" and record["unavailable_reason"] == result.summary["reason"]
    assert row["prediction_available"] is False

    candidate_path.unlink()
    with pytest.raises(ValueError):
        create_study(plan, run_dir=tmp_path / "missing-file-study")
    with open_study_evidence(study) as (_, [frozen_record], _, _):
        assert frozen_record == record


def test_saved_ast_origin_is_data_only_without_importing_discovery(synthetic_problem, tmp_path, monkeypatch):
    import pandas as pd
    from ml_platform_symbolic import Prediction, load_prediction, prepare_problem, run_discovery, select_representatives
    from ml_platform_symbolic.engines import registry
    from ml_platform_symbolic.hypotheses import save_prediction

    synthetic_problem["search"].update(engines=["linear"], seeds=[7], engine_options={"linear": {"ridge": 0}})
    refs = prepare_problem(synthetic_problem, run_dir=tmp_path / "prepare")
    run = run_discovery(refs, "linear", 7, tmp_path / "discovery")
    study = create_study({"prepared_run": refs["run"], "sources": [{"discovery": run["summary"]}]},
                         run_dir=tmp_path / "study")
    _, records, rows, arrays = load_study(study)
    (record, _), = select_representatives(records, rows, metric="rmse").values()
    slope, intercept = np.polyfit(arrays["train_X"][:, 0], arrays["train_y"], 1)
    frame = pd.DataFrame({"x": [1.0, 1.5, np.nan]})
    path = save_prediction(tmp_path / "prediction.json", Prediction(record, {}))
    before = path.read_bytes()

    def forbidden(*args, **kwargs):
        pytest.fail("Saved AST prediction must not import a discovery adapter")

    monkeypatch.setattr(registry, "get_engine", forbidden)
    monkeypatch.setattr(registry, "import_module", forbidden)
    restored = load_prediction(path)
    assert restored.record["subject"] == record["subject"]
    actual, valid = restored.evaluate(frame)
    np.testing.assert_allclose(actual, slope * frame["x"].to_numpy() + intercept)
    assert valid.tolist() == [True, True, False]
    assert path.read_bytes() == before


def test_large_embedded_evidence_owner_is_lossless_and_deterministic():
    import base64
    import gzip

    from ml_platform_symbolic.reporting import _write_html_chunk

    content = {"evidence": "観測値 </script> & 変数 " * 12_000, "signed_zero": -0.0, "invalid": None}
    encoded = []
    _write_html_chunk("saved-owner-0", content, encoded.append, json.JSONEncoder())
    assert 'data-saved-encoding="gzip"' in encoded[0]
    assert len("".join(encoded).encode("utf-8")) < 10_000
    original = json.loads(gzip.decompress(base64.b64decode(encoded[1], validate=True)))
    assert original == content
    assert np.signbit(original["signed_zero"])

    repeated = []
    _write_html_chunk("saved-owner-0", content, repeated.append, json.JSONEncoder())
    assert repeated == encoded
