"""Release boundary counterexamples: one coordinate authority and data-only failure summaries."""
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from current_flow import frozen_interval_fixture
from ml_platform_symbolic import audit_prediction_interval, load_prediction_interval, predict_csv
from ml_platform_symbolic.data import digest, model_output, public_unit, read_json, write_json
from ml_platform_symbolic.hypotheses import Prediction, save_prediction
from ml_platform_symbolic.implicit import ImplicitRelation


@pytest.mark.parametrize("case", ["scale_map", "affine", "difference", "affine_numeric"])
def test_interval_observation_and_summary_share_saved_coordinates(tmp_path, case):
    working, source_x, source_y, role = "m", "cm", "mm", "value"
    x, y, scale_x, scale_y, offset_x, offset_y, width = 100.0, 1000.0, 0.01, 0.001, 0.0, 0.0, 0.1
    if case in {"affine", "difference"}:
        working, source_x, source_y = "K", "degC", "degC"
        x = y = 20.0
        scale_x = scale_y = 1.0
        offset_x = offset_y = 273.15
        width = 2.0
        if case == "difference":
            role, source_x, source_y = "difference", "delta_degC", "delta_degC"
            offset_x = offset_y = 0.0
    elif case == "affine_numeric":
        # An explicitly authored calibration in the same physical unit.
        working = source_x = source_y = "1"
        x, y, scale_x, scale_y, offset_x, offset_y, width = 3.0, -1.0, 2.0, 4.0, 10.0, 20.0, 8.0
    origin = "calibration" if case == "affine_numeric" else "unit"
    variables = [{"id": "x0", "column": "x", "unit": working, "coordinate_role": role, "domain": [0, 1000]}]
    target = {"column": "y", "unit": working, "coordinate_role": role, "domain": [0, 1000]}
    schema = {"variables": variables, "target": target, "feature_ranges": [[0, 1000]]}
    schema["unit_coordinates"] = {
        "columns": {
            "x": {"source_unit": source_x, "problem_unit": working, "scale": scale_x, "offset": offset_x, "origin": origin},
            "y": {"source_unit": source_y, "problem_unit": working, "scale": scale_y, "offset": offset_y, "origin": origin},
        }
    }
    equation = {"schema_version": 3, "ast": {"var": "x0"}, "parameters": {}, "definitions": {}}
    record = {"id": "point", "kind": "explicit", "equation": equation, "native_check": {"passed": True}}
    directory = tmp_path / "interval"
    original_schema = deepcopy(schema)
    bound = Prediction.bind(record, schema, {})
    decision = write_json(tmp_path / "decision.json", {
        "purpose": "local_prediction", "selected_id": record["id"],
        "study_sha256": "coordinate-boundary-fixture", "subject": bound.record["subject"],
        "equation": deepcopy(bound.record["equation"]), "applicability_schema": deepcopy(bound.schema),
    })
    point = save_prediction(directory / "prediction.json", Prediction(bound.record, {
        "decision": read_json(decision), "decision_sha256": digest(decision),
    }))
    assert schema == original_schema
    frozen_interval_fixture(point, decision, quantile=width, unit=working)
    saved_point = deepcopy(read_json(point))
    model = load_prediction_interval(directory)
    frame = pd.DataFrame({"sample_id": ["new"], "y": [y], "unused": [99], "x": [x]})
    values = model.predict(frame)
    expected_width = width / abs(scale_y)
    np.testing.assert_allclose([a[0] for a in values], [y, y - expected_width, y + expected_width], atol=1e-10)
    explicit = model.predict(frame, units={"x": source_x}, output_unit=source_y)
    np.testing.assert_allclose(values, explicit, atol=1e-10)
    csv = tmp_path / "observed.csv"
    frame.to_csv(csv, index=False)
    audit = read_json(audit_prediction_interval(directory, csv, run_dir=tmp_path / "audit"))
    assert audit["rmse"] == pytest.approx(0, abs=1e-10) and audit["unit_coverage"] == 1
    bundle = save_prediction(tmp_path / "model.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": equation}, schema, {}))
    result = predict_csv(bundle, csv, run_dir=tmp_path / "infer")
    info = read_json(result / "prediction_info.json")
    assert info["output_unit"] == source_y
    assert info["consumed_inputs"]["input_units"] == {"x": source_x}
    np.testing.assert_allclose(pd.read_csv(result / "predictions.csv").prediction, [y], atol=1e-10)
    residual = {**equation, "ast": {"op": "sub", "args": [{"var": "target"}, {"var": "x0"}]}}
    relation = ImplicitRelation.bind({"id": "identity", "kind": "implicit", "residual": residual, "predictor": equation}, model.model.schema)
    np.testing.assert_allclose(relation.residual(frame), [0], atol=1e-10)
    assert model_output(width, schema, difference=True) == pytest.approx(expected_width)
    # Secondary consumers preserve both the writer's snapshot and the caller's schema.
    assert read_json(point) == saved_point
    assert schema == original_schema


def test_public_unit_compatibility_is_one_boundary():
    definition = {"column": "y", "unit": "m"}
    assert public_unit({}, definition) == "m"
    assert public_unit({}, {"column": "unknown"}) is None
    assert public_unit({"public_units": {"y": "mm"}}, definition) == "mm"
    schema = {"unit_coordinates": {"columns": {"y": {"source_unit": "mm"}}}, "public_units": {"y": "m"}}
    with pytest.raises(ValueError, match="conflicts"):
        public_unit(schema, definition)


def test_discovery_summary_preserves_partial_and_timeout_without_final(synthetic_problem, tmp_path):
    from ml_platform_symbolic.config import resolve_config
    from ml_platform_symbolic.data import prepare, write_jsonl
    from ml_platform_symbolic.engines.runner import _finalize_discovery, prepare_discovery_task, summarize_discoveries

    cfg = resolve_config(synthetic_problem)
    cfg["search"].update(engines=["mean", "physo", "pysr"], seeds=[0])
    refs = prepare(cfg, tmp_path / "prepare")
    prepared = refs["run"]
    provenance = read_json(prepared)
    state = prepare_discovery_task(refs, run_dir=tmp_path)
    partial = tmp_path / "discover/mean/0"
    write_json(partial / "engine_summary.json", {"engine": "mean", "status": "partial", "seed": 0})
    with pytest.raises(ValueError, match="Unpublished or invalid discovery evidence"):
        summarize_discoveries(tmp_path)
    assert not (tmp_path / "discovery_results.csv").exists()
    # Publishing a completed original without an executable candidate still ends
    # with an empty but bound candidate file.
    write_jsonl(partial / "candidates.jsonl", [])
    for name, status in [("mean", "partial"), ("physo", "timeout")]:
        job = read_json(tmp_path / state["jobs"][f"{name}/0"]["file"])
        path = write_json(tmp_path / "discover" / name / "0/job.json", job)
        _finalize_discovery(
            {"engine": name, "status": status, "seed": 0, "reason": status,
             "native_execution_status": "interrupted", "portable_status": "unavailable",
             "exported_candidates": 0},
            path, job,
        )
    before = deepcopy(provenance)
    summarize_discoveries(tmp_path)
    table = pd.read_csv(tmp_path / "discovery_results.csv", keep_default_na=False).set_index("status")
    assert set(table.index) == {"partial", "timeout", "not_run"}
    missing = table.loc["not_run"]
    assert not missing["summary_path"] and digest(tmp_path / missing["planned_job"]) == missing["planned_job_sha256"]
    assert not (tmp_path / "finalize").exists() and before == provenance


@pytest.mark.parametrize("mutation", ["missing", "extra", "changed", "duplicate", "source_drift", "matching"])
def test_release_wheel_requires_complete_runtime_payload(tmp_path, mutation):
    import zipfile

    from scripts.build_internal_release import validate_wheel_payload

    source = tmp_path / "ml_platform_symbolic"
    source.mkdir()
    payload = {"__init__.py": b"", "__main__.py": b"print('ready')\n", "report_template.html": b"<html></html>", "backend.jl": b"nothing\n",
               "_version.py": (Path(__file__).parents[1] / "pkgs/symbolic/src/ml_platform_symbolic/_version.py").read_bytes(),
               "math_render/renderer.mjs": b"export const render = 'current';\n",
               "math_render/vendor/manifest.json": b'{"runtime":"pinned"}\n'}
    for name, content in payload.items():
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_bytes(content)
    members = dict(payload)
    if mutation == "missing":
        members.pop("__main__.py")
    elif mutation == "extra":
        members["obsolete.py"] = b"pass\n"
    elif mutation == "changed":
        members["__main__.py"] = b"print('stale')\n"
    wheel = tmp_path / "test.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, content in members.items():
            archive.writestr("ml_platform_symbolic/" + name, content)
        if mutation == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate name"):
                archive.writestr("ml_platform_symbolic/__main__.py", payload["__main__.py"])
    with zipfile.ZipFile(wheel) as archive:
        if mutation == "source_drift":
            read_member = archive.read

            def change_already_compared_source(name, *args, **kwargs):
                content = read_member(name, *args, **kwargs)
                if name.endswith("math_render/vendor/manifest.json"):
                    (source / "__main__.py").write_bytes(b"print('changed during verification')\n")
                return content

            archive.read = change_already_compared_source
        if mutation == "matching":
            validate_wheel_payload(archive, source)
        else:
            message = "changed during wheel validation" if mutation == "source_drift" else "Candidate wheel"
            with pytest.raises(ValueError, match=message):
                validate_wheel_payload(archive, source)


def test_source_export_excludes_local_assets(tmp_path):
    path = Path(__file__).parents[1] / "scripts/export_source.py"
    spec = spec_from_file_location("source_export_test", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    fixtures = [
        "docs/user_manual.md", "scripts/run_linux.py", "tests/test_example.py", "containers/Dockerfile",
        "examples/input/demo.csv", "pkgs/symbolic/src/ml_platform_symbolic/model.py",
        "data/partial_equations/synthetic/multiplicative/1729/table.csv", "data/private.csv", "data/unlisted.json",
        "data/partial_equations/abalone/table.csv", "data/partial_equations/synthetic/additive/1729/table.csv",
        "results/run/secrets.json", "build/private.py", "runtime/source/private.py",
        "pretrained/model.pt", "scripts/__pycache__/cached.py", "scripts/temporary.egg-info/file.py",
    ]
    for name in fixtures:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")
    package = tmp_path / "pkgs/symbolic/src/ml_platform_symbolic"
    (package / "_version.py").write_bytes(
        (Path(__file__).parents[1] / "pkgs/symbolic/src/ml_platform_symbolic/_version.py").read_bytes())
    renderer = package / "math_render/vendor"
    renderer.mkdir(parents=True)
    (renderer.parent / "renderer.mjs").write_text("export const renderer = 'current';\n", encoding="utf-8")
    (renderer / "mathjax.mjs").write_text("export const mathjax = 'pinned';\n", encoding="utf-8")
    (renderer / "manifest.json").write_text('{"runtime":"pinned"}\n', encoding="utf-8")
    paths = module.source_paths(tmp_path)
    names = {p.relative_to(tmp_path).as_posix() for p in paths}
    assert {
        "docs/figures/workflow.svg", "docs/figures/architecture.svg", "docs/figures/constraints.svg",
        "docs/figures/graph_detail_behavior.png", "docs/figures/graph_detail_structure_effects.png",
        "docs/figures/graph_detail_evidence.png",
    } <= names
    assert set(fixtures[:7]) <= names
    assert not set(fixtures[7:]) & names
    assert {"pkgs/symbolic/src/ml_platform_symbolic/math_render/renderer.mjs",
            "pkgs/symbolic/src/ml_platform_symbolic/math_render/vendor/mathjax.mjs",
            "pkgs/symbolic/src/ml_platform_symbolic/math_render/vendor/manifest.json"} <= names


def test_lean_release_readme_keeps_node_prerequisite_before_install_and_example():
    from scripts.build_internal_release import release_readme

    manual = (Path(__file__).parents[1] / "docs/user_manual.md").read_text(encoding="utf-8")
    readme = release_readme(manual)
    assert "lean wheelはNode本体を含みません" in readme
    assert "Node 24.18.0" in readme
    assert readme.index("Node 24.18.0") < readme.index("pip install") < readme.index("native-source/examples/basic.py")
    assert "TXT/CSVのみの出力にはNodeは不要" in readme
    assert "完成HTMLの閲覧" in readme
    assert "(native-source/docs/user_manual.md#オフライン配布と権利)" in readme
    after_offline = "\n\n## 後続の解析手順\n\n解析の説明。\n"
    assert release_readme(manual + after_offline) == readme
