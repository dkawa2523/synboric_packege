"""A few public-workflow counterexamples across the repaired authorities."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import calibrate_prediction, choose_hypothesis, compare_equations, create_study
from ml_platform_symbolic.config import resolve_config as resolve_public_config
from ml_platform_symbolic.data import digest, model_output, read_json, write_json
from ml_platform_symbolic.domains import region_mask, region_points
from ml_platform_symbolic.equation_evaluation.api import load_study
from ml_platform_symbolic.metrics import prediction_metrics
from ml_platform_symbolic.problem import load_problem, problem_config
from ml_platform_symbolic.selection import audit_hypotheses
from ml_platform_symbolic.units import canonical_unit


def problem(tmp_path, *, grouped=False, tiny=False):
    x = np.linspace(0.1, 0.9, 60)
    frame = pd.DataFrame(
        {
            "sample_id": [f"{i:03d}" for i in range(60)],
            "group": [f"{i // 3:03d}" for i in range(60)],
            "stratum": np.where(np.arange(60) % 2, "first", "second"),
            "x": x,
            "y": x * (1e-200 if tiny else 1.0),
        }
    )
    source, split = tmp_path / "data.csv", tmp_path / "split.csv"
    frame.to_csv(source, index=False)
    frame[["sample_id"]].assign(partition=["train"] * 36 + ["selection"] * 12 + ["final"] * 12).to_csv(
        split, index=False
    )
    cfg = {'data': {'local_path': str(source), 'feature_columns': ['x'], 'target_column': 'y', 'units': {'x': '1', 'y': '1'}}, 'domain': {'kind': 'box', 'columns': ['x'], 'bounds': [[0, 1]]}, 'split': {'file': str(split), 'group_column': 'group' if grouped else None}, 'search': {'engines': ['dictionary']}, 'requirements': {'allowed_operators': ['add', 'sub', 'mul', 'div', 'sqrt', 'log']}}
    return cfg, frame


def choice(tmp_path, *, grouped=False, tiny=False, strata=False, sources=None):
    cfg, frame = problem(tmp_path, grouped=grouped, tiny=tiny)
    plan = {
        "problem": cfg,
        "sources": sources or [{"manual": {"id": "point", "expression": "0" if tiny else "x"}}],
        "engineering_tolerance": {"value": 1e-201 if tiny else 1e-8, "unit": "1"},
        "final_history": "known_exposed",
    }
    if strata:
        plan["strata_column"] = "stratum"
    study = create_study(plan, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=[])
    decision = (
        choose_hypothesis(
            comparison, run_dir=tmp_path / "choice", candidate_id="point@manual", reason="Controlled boundary fixture"
        )
        if sources is None
        else None
    )
    return cfg, frame, study, comparison, decision


def test_box_only_problem_and_direction_request_use_the_declared_coordinates(tmp_path):
    from ml_platform_symbolic.config import resolve_config as public_resolve_config

    cfg, frame = problem(tmp_path)
    cfg['requirements']['required_responses'] = {'checks': [{'direction': {'x': 1}, 'path_unit': '1', 'step': 0.01, 'points': [{'x': 0.4}], 'order': 1, 'sign': 1, 'tolerance': 0}]}
    resolved = resolve_public_config(cfg)
    study = create_study(
        {"problem": cfg, "sources": [{"manual": {"id": "sqrt", "expression": "sqrt(x)"}}]},
        run_dir=tmp_path / "study",
    )
    context, records, rows, arrays = load_study(study)
    assert rows[0]["eligible"]
    assert region_mask(arrays["domain_X"], records[0]["applicable_schema"]["execution_domain"]).all()
    assert arrays["domain_X"].min() >= 0
    document = load_problem(context["prepared"]["run"])
    assert problem_config(document)["search"]["operators"] == resolved["search"]["operators"]
    with pytest.raises(ValueError):
        public_resolve_config(document["config"])
    variables = [{"id": "x0", "column": "x", "domain": None}]
    region = {"kind": "box", "columns": ["x"], "bounds": [[0, 1]]}
    assert region_mask(region_points(frame[["x"]].to_numpy(), variables, 0, region), region).all()


@pytest.mark.parametrize("kind", ["row", "group", "changed_source"])
def test_calibration_cannot_reuse_frozen_observations_via_csv_inference(tmp_path, kind):
    grouped = kind == "group"
    cfg, frame, study, _, decision = choice(tmp_path, grouped=grouped)
    reused = frame.iloc[: 36 if grouped else 12].copy()
    if grouped:
        reused["sample_id"] = [f"new_{i}" for i in range(len(reused))]
    if kind == "changed_source":
        changed = frame.copy()
        changed["sample_id"] = [f"replacement_{v}" for v in changed.sample_id]
        changed.to_csv(cfg["data"]["local_path"], index=False)
    calibration = tmp_path / "calibration.csv"
    reused.to_csv(calibration, index=False)
    with pytest.raises(ValueError, match="overlap"):
        calibrate_prediction(
            study,
            decision,
            calibration,
            run_dir=tmp_path / "interval",
            exchangeability="exchangeable_groups" if grouped else "independent_rows",
            group_column="group" if grouped else None,
            observation_model="Controlled duplicate fixture",
        )


def test_metric_scale_changes_do_not_turn_threshold_failure_into_adoption(tmp_path):
    for scale in (1e-200, 1.0, 1e200):
        metrics = prediction_metrics(np.array([scale, 2 * scale]), np.zeros(2))
        assert metrics["rmse"] / scale == pytest.approx(np.sqrt(2.5))
        assert metrics["r2"] == pytest.approx(-9)
    _, _, study, _, decision = choice(tmp_path, tiny=True)
    assert read_json(decision / "decision.json")["status"] == "defer"
    assert not list(study.parent.rglob("final_access.json"))


def test_final_strata_and_known_exposure_are_frozen_before_raw_changes(tmp_path):
    cfg, frame, study, _, decision = choice(tmp_path, strata=True)
    frame["stratum"] = "changed-after-choice"
    frame.to_csv(cfg["data"]["local_path"], index=False)
    audit = audit_hypotheses(study, decision, run_dir=tmp_path / "audit")
    result = read_json(audit / "audit.json")
    with np.load(audit / "predictions.npz") as saved:
        np.testing.assert_allclose(saved["c0_residual"], saved["observed"] - saved["c0_prediction"])
        assert len(saved["observed"]) == len(saved["sample_id"])
    assert set(result["results"][0]["strata"]) == {"first", "second"}
    assert all(item["established"] is True for item in result["results"][0]["strata_prediction_support"].values())
    assert result["error_unit"] == "1"
    context, _, _, _ = load_study(study)
    assert context["final_exposure"]["same_data_exposed"]
    assert read_json(decision / "decision.json")["declared_final_history"] == "known_exposed"


@pytest.mark.parametrize("declared", [None, "declared_unseen"])
def test_source_metadata_exposure_survives_fresh_preparation_and_plan_declaration(tmp_path, declared):
    from ml_platform_symbolic import score_representatives

    cfg, _ = problem(tmp_path)
    metadata = write_json(tmp_path / "metadata.json", {"final_history": "known_exposed"})
    plan = {"problem": cfg, "sources": [{"manual": {"id": "given", "expression": "x"}}]}
    if declared is not None:
        plan["final_history"] = declared
    study = create_study(plan, run_dir=tmp_path / "study")
    context, _, _, _ = load_study(study)
    assert context["source_metadata"]["final_history"] == "known_exposed"
    assert context["final_exposure"]["same_data_exposed"]
    metadata.unlink()
    audit = score_representatives(study, run_dir=tmp_path / "audit")
    assert read_json(audit / "audit.json")["final_evidence_role"].startswith("post-selection audit")


@pytest.mark.parametrize("source_history", ["known_exposed", "unknown"])
def test_same_data_discovery_import_preserves_only_known_source_exposure(tmp_path, source_history):
    import shutil

    from ml_platform_symbolic import score_representatives
    from ml_platform_symbolic.data import prepare
    from ml_platform_symbolic.engines.runner import run_discovery

    cfg, _ = problem(tmp_path)
    cfg["search"]["engines"] = ["mean"]
    write_json(tmp_path / "metadata.json", {"final_history": source_history, "unrelated": "not copied"})
    native = prepare(resolve_public_config(cfg), tmp_path / "native/prepare")
    discovery = run_discovery(native, "mean", 42, tmp_path / "native/discover")
    fresh_raw = tmp_path / "fresh-raw"
    fresh_raw.mkdir()
    copied = deepcopy(cfg)
    for section, key in (("data", "local_path"), ("split", "file")):
        original = Path(cfg[section][key])
        destination = fresh_raw / original.name
        shutil.copyfile(original, destination)
        copied[section][key] = str(destination)
    fresh = prepare(resolve_public_config(copied), tmp_path / "fresh/prepare")
    assert "source_metadata" not in read_json(fresh["run"])
    study = create_study({
        "prepared_run": fresh["run"], "final_history": "declared_unseen",
        "sources": [{"discovery": discovery["summary"], "prepared_run": native["run"]}],
    }, run_dir=tmp_path / "study")
    context, records, _, _ = load_study(study)
    known = source_history == "known_exposed"
    assert context["final_exposure"]["same_data_exposed"] is known
    if known:
        assert records[0]["origin"]["metadata"]["provenance"] == {
            "data_sha256": context["data_sha256"], "split_sha256": context["split_sha256"],
            "source_metadata": {"final_history": "known_exposed"},
        }
    else:
        assert "metadata" not in records[0]["origin"]
    assert not list(tmp_path.rglob("final_access.json"))
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    audit = score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison)
    role = read_json(audit / "audit.json")["final_evidence_role"]
    assert role.startswith("post-selection audit") if known else role == "holdout under explicit user declaration"


def test_new_observations_without_history_remain_unknown(tmp_path):
    cfg, _ = problem(tmp_path)
    study = create_study({"problem": cfg, "sources": [
        {"manual": {"id": "given", "expression": "x"}},
    ]}, run_dir=tmp_path / "study")
    context, _, _, _ = load_study(study)
    assert context["final_history"] == "unknown"
    assert context["final_exposure"]["same_data_exposed"] is False
    assert context["final_exposure"]["status"] == "prior exposure unknown"


@pytest.mark.parametrize("field", ["unit_resolver", "unit_definitions"])
def test_saved_study_requires_its_frozen_unit_meaning(tmp_path, field):
    cfg, _ = problem(tmp_path)
    study = create_study({"problem": cfg, "sources": [
        {"manual": {"id": "given", "expression": "x"}},
    ]}, run_dir=tmp_path / "study")
    resolved = read_json(study / "resolved.json")
    resolved["unit_coordinates"].pop(field)
    write_json(study / "resolved.json", resolved)
    manifest = read_json(study / "study.json")
    manifest["files"]["resolved.json"] = digest(study / "resolved.json")
    write_json(study / "study.json", manifest)
    with pytest.raises(ValueError, match="current frozen unit resolver and definitions"):
        load_study(study)


def test_frozen_final_audit_keeps_a_stratum_failure_visible(tmp_path):
    from ml_platform_symbolic import score_representatives

    cfg, frame = problem(tmp_path)
    frame.loc[48:, "stratum"] = "reference"
    frame.loc[59, ["stratum", "y"]] = ["changed_condition", frame.loc[59, "y"] + 0.2]
    frame.to_csv(cfg["data"]["local_path"], index=False)
    plan = {"problem": cfg, "sources": [{"manual": {"id": "given", "expression": "x"}}],
            "engineering_tolerance": {"value": 0.1, "unit": canonical_unit(cfg["data"]["units"][cfg["data"]["target_column"]])}, "strata_column": "stratum", "final_history": "declared_unseen"}
    study = create_study(plan, run_dir=tmp_path / "study")
    audit_dir = score_representatives(study, run_dir=tmp_path / "audit")
    audit = read_json(audit_dir / "audit.json")
    [row] = audit["results"]
    assert row["prediction_support"]["established"] is True
    assert row["strata_prediction_support"]["reference"]["established"] is True
    assert row["strata_prediction_support"]["changed_condition"]["established"] is False
    assert row["strata"]["changed_condition"]["rmse"] == pytest.approx(0.2)
    assert audit["final_evidence_role"] == "holdout under explicit user declaration"


def test_pending_final_claim_cannot_be_reported_as_first_exposure(tmp_path):
    from ml_platform_symbolic import compare_equations, export_outputs, score_representatives
    from ml_platform_symbolic.reporting import load_report_view

    cfg, _ = problem(tmp_path)
    study = create_study({"problem": cfg, "sources": [{"manual": {"id": "given", "expression": "x"}}],
                          "final_history": "declared_unseen"}, run_dir=tmp_path / "study")
    context, _, _, _ = load_study(study)
    marker = Path(context["prepared"]["run"]).parent.parent / "final_access.json"
    with marker.open("x", encoding="utf-8"):
        audit = score_representatives(study, run_dir=tmp_path / "audit")
    assert read_json(audit / "audit.json")["final_evidence_role"].startswith("post-selection audit")
    comparison = compare_equations(study, run_dir=tmp_path / "compare", by_method=True)
    output = export_outputs(comparison, output_dir=tmp_path / "output", audit_dir=audit, figures=False)
    exposure = load_report_view(output)["exposure"]
    assert exposure["current_access_record"] and exposure["current_record"] == {}
    assert marker.read_bytes() == b""


@pytest.mark.parametrize("mode, representative", [("search", "b-fitted@manual"), ("filter", "a-original@manual")])
def test_response_original_keeps_numerical_evidence_but_cannot_satisfy_required_fit(
    tmp_path, monkeypatch, mode, representative,
):
    from ml_platform_symbolic.equation_evaluation import api

    cfg, _ = problem(tmp_path)
    cfg["search"]["response_mode"] = mode
    cfg['requirements']['required_responses'] = {'points': [{'x': 0.4}], 'bounds': [0.35, 0.45]}
    collect = api._collect

    def annotated_sources(*args):
        records, bindings = collect(*args)
        for record in records:
            record["native_check"]["response_fit_applied"] = record["id"].startswith("b-fitted")
        return records, bindings

    monkeypatch.setattr(api, "_collect", annotated_sources)
    study = create_study({"problem": cfg, "sources": [
        {"manual": {"id": "a-original", "expression": "x"}},
        {"manual": {"id": "b-fitted", "expression": "x"}},
    ]}, run_dir=tmp_path / "study")
    _, _, [original, fitted], saved = load_study(study)
    np.testing.assert_array_equal(saved["c0_selection_prediction"], saved["c1_selection_prediction"])
    assert original["metrics"] == fitted["metrics"]
    assert original["eligible"] is (mode == "filter")
    assert fitted["eligible"]
    assert original["constraint_application"]["response_enforcement"]["effective"] == "not_applied"
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    assert read_json(comparison / "comparison.json")["display_ids"] == [representative]
    from ml_platform_symbolic.reporting import load_report_view

    view = load_report_view(comparison)
    assert view["subjects"][0]["source"]["response_enforcement"]["effective"] == "not_applied"


def test_bundle_sources_keep_method_seed_and_do_not_become_one_imported_run(tmp_path):
    from ml_platform_symbolic import export_result, load_result, prepare_problem, run_discovery


    cfg, _ = problem(tmp_path)
    cfg["search"]["engines"] = ["mean", "linear"]
    write_json(tmp_path / "metadata.json", {"final_history": "known_exposed"})
    prepared = prepare_problem(deepcopy(cfg), run_dir=tmp_path / "prepare")
    sources = []
    for engine in ("mean", "linear"):
        discovery = run_discovery(prepared, engine, 42, tmp_path / "discover" / engine)
        assert read_json(discovery["summary"])["status"] == "ok"
        sources.append({"discovery": discovery["summary"], "prepared_run": prepared["run"]})
    study = create_study({"prepared_run": prepared["run"], "sources": sources, "final_history": "known_exposed"},
                         run_dir=tmp_path / "study")
    _, original_records, original_rows, original_arrays = load_study(study)
    compared = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    before = read_json(compared / "comparison.json")
    subjects = {item["engine"]: item["representative_id"] for item in before["method_summaries"]}
    assert set(subjects) == {"mean", "linear"}
    package = export_result(compared, run_dir=tmp_path / "package", subjects=subjects, figures=False)
    received = load_result(package)
    original_indices = {record["id"]: index for index, record in enumerate(original_records)}
    # Exercise the current writer: origin is on the record, not hand-written into metadata.
    for engine, record in received["records"].items():
        assert (record["origin"]["engine"], record["origin"]["seed"]) == (engine, 42)
        assert "engine" not in received["predictions"][engine].metadata
        assert "seed" not in received["predictions"][engine].metadata
    reused = create_study({"prepared_run": prepared["run"], "sources": received["sources"],
                           "final_history": "known_exposed"}, run_dir=tmp_path / "reused-study")
    _, records, rows, arrays = load_study(reused)
    by_id = {record["id"]: index for index, record in enumerate(records)}
    for engine, identifier in received["subject_ids"].items():
        index = by_id[identifier]
        record = records[index]
        frozen_origin = received["records"][engine]["origin"]
        assert frozen_origin["metadata"]["provenance"]["source_metadata"] == {"final_history": "known_exposed"}
        assert record["origin"] == {
            **frozen_origin,
            "bundle": str(package / received["manifest"]["subjects"][engine]["file"]),
            "metadata": {**frozen_origin["metadata"], **received["predictions"][engine].metadata},
        }
        original_index = original_indices[subjects[engine]]
        assert rows[index]["metrics"]["selection"] == original_rows[original_index]["metrics"]["selection"]
        for field in ("prediction", "valid"):
            np.testing.assert_array_equal(arrays[f"c{index}_selection_{field}"],
                                          original_arrays[f"c{original_index}_selection_{field}"])
    repeated = compare_equations(reused, run_dir=tmp_path / "reused-comparison", by_method=True)
    after = read_json(repeated / "comparison.json")
    assert set(after["display_ids"]) == set(received["subject_ids"].values())
    assert len(after["pairs"]) == len(before["pairs"]) == 1
    assert {(item["engine"], item["seed"]) for item in after["method_summaries"]} == {("mean", 42), ("linear", 42)}
    assert not list(tmp_path.rglob("final_access.json"))


def test_output_coordinate_overflow_is_rejected_without_an_absolute_floor():
    schema = {"target": {"column": "y", "unit": "m"}}
    with pytest.raises(ValueError, match="nonfinite"):
        model_output(np.array([1e308]), schema, "mm")
    np.testing.assert_allclose(model_output(np.array([1e-200]), schema, "mm"), [1e-197], rtol=1e-14, atol=0)


def test_requested_derivatives_and_pair_scope_preserve_every_candidate(tmp_path):
    cfg, _ = problem(tmp_path)
    sources = [{"manual": {"id": f"point{i}", "expression": f"x+{i}"}} for i in range(24)]
    study = create_study({"problem": cfg, "sources": sources}, run_dir=tmp_path / "study")
    _, _, _, arrays = load_study(study)
    assert not any("jacobian" in name for name in arrays)
    with pytest.raises(ValueError, match="point0@manual.*point23@manual"):
        compare_equations(study, run_dir=tmp_path / "unspecified")
    comparison = compare_equations(study, run_dir=tmp_path / "individual", pair_ids=[])
    saved = read_json(comparison / "comparison.json")
    assert len(saved["candidates"]) == 24
    assert saved["display_ids"] == saved["pair_scope"]["ids"] == saved["pairs"] == []
    assert "individual reading" in saved["pair_scope"]["mode"]
    explicit = compare_equations(study, run_dir=tmp_path / "explicit", pair_ids=["point0@manual", "point23@manual"])
    explicit_result = read_json(explicit / "comparison.json")
    assert len(explicit_result["candidates"]) == 24 and len(explicit_result["pairs"]) == 1
    assert "uncomputed" in explicit_result["pair_scope"]["mode"]
    pair = explicit_result["pairs"][0]
    assert pair["prediction_rms_difference"] == pytest.approx(23)
    assert pair["sensitivity_difference"] == []
    with pytest.raises(ValueError, match="unique IDs"):
        compare_equations(study, run_dir=tmp_path / "bad_pair", pair_ids=["missing"])
    requested = create_study(
        {"problem": cfg, "sources": sources[:2], "derivatives": True}, run_dir=tmp_path / "derivatives"
    )
    assert "c0_selection_jacobian" in load_study(requested)[3]


def test_frozen_evidence_readout_does_not_require_live_training_sources(tmp_path):
    from ml_platform_symbolic import render_report

    _, _, study, comparison, decision = choice(tmp_path)
    context, _, _, _ = load_study(study)
    # Only the fixture's prepared metadata is moved; saved evidence is unchanged.
    original = Path(context["prepared"]["run"])
    original.rename(original.with_suffix(".kept"))
    with pytest.raises(FileNotFoundError):
        load_study(study)  # New analysis/selection still checks live provenance.
    output = render_report(comparison, decision_dir=decision, output=tmp_path / "readout.html")
    assert "point@manual" in output.read_text(encoding="utf-8")


def test_extension_identity_includes_package_helper_files(tmp_path):
    import subprocess
    import sys
    import uuid

    name = "boundary_extension_" + uuid.uuid4().hex
    package = tmp_path / name
    package.mkdir()
    (package / "__init__.py").write_text('__version__ = "1"\ndef initialize():\n    pass\n', encoding="utf-8")
    helper = package / "helper.py"
    helper.write_text("meaning = 1\n", encoding="utf-8")
    # Runtime initialization is process-lifetime state. Exercise it in a real
    # child so a deliberately changed temporary module cannot poison later jobs.
    script = (
        "import sys\nfrom pathlib import Path\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        "from ml_platform_symbolic.domains import register_runtime_extension\n"
        f"frozen = register_runtime_extension({name!r}, '1')\n"
        f"Path({str(helper)!r}).write_text('meaning = 2\\n', encoding='utf-8')\n"
        "try:\n"
        f"    register_runtime_extension({name!r}, '1', expected_sha256=frozen['sha256'], expected_implementation_sha256=frozen['implementation_sha256'])\n"
        "except ValueError as error:\n"
        "    assert 'implementation files changed' in str(error)\n"
        "else:\n    raise AssertionError('Changed helper accepted')\n"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-c", script], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr


def test_engineering_tolerance_has_an_explicit_quantity_coordinate(tmp_path):
    cfg, _ = problem(tmp_path)
    cfg["data"]["units"]["y"] = "m"
    parameters = {
        name: {
            "value": value,
            "unit": "m",
            "trainable": False,
            "bounds": [value, value],
            "origin": "controlled_reference",
        }
        for name, value in {"gain": 1.0, "offset": 0.0005}.items()
    }
    study = create_study(
        {
            "problem": cfg,
            "sources": [{"manual": {"id": "point", "expression": "gain*x+offset", "parameters": parameters}}],
            "engineering_tolerance": {"value": 1.0, "unit": "mm"},
        },
        run_dir=tmp_path / "study",
    )
    context, _, _, _ = load_study(study)
    assert context["engineering_tolerance"] == pytest.approx(0.001)
    compared = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=[r["id"] for r in load_study(study)[1]])
    chosen = choose_hypothesis(
        compared,
        run_dir=tmp_path / "choice",
        candidate_id="point@manual",
        reason="Error0.5mm is below the frozen1mm criterion",
    )
    assert read_json(chosen / "decision.json")["status"] == "adopt"


def test_interval_endpoints_do_not_turn_finite_inputs_into_infinite_predictions():
    from types import SimpleNamespace

    from ml_platform_symbolic.prediction_intervals import PredictionInterval

    point = SimpleNamespace(
        schema={"target": {"column": "y", "unit": "1"}}, predict=lambda *args, **kwargs: np.array([1e308])
    )
    interval = PredictionInterval(point, {"quantile": 1e308, "unit": "1"})
    with pytest.raises(ValueError, match="endpoints are nonfinite"):
        interval.predict(pd.DataFrame({"x": [1.0]}))


def test_cleanup_failure_keeps_primary_error_and_is_not_retried(monkeypatch):
    from ml_platform_symbolic import worker_process as lifecycle

    class OwnedFixture:
        returncode = None
        pid = 1001

    fixture = OwnedFixture()
    calls = []

    def denied(process):
        calls.append(process.pid)
        raise PermissionError("controlled stop denial; no operating-system command")

    monkeypatch.setattr(lifecycle.subprocess, "Popen", lambda *args, **kwargs: fixture)
    monkeypatch.setattr(lifecycle, "_stop_and_reap", denied)
    with pytest.raises(RuntimeError, match="original cancellation") as caught:
        with lifecycle.worker_process(["controlled-fixture"]):
            raise RuntimeError("original cancellation")
    assert "cleanup unconfirmed" in caught.value.__notes__[0]
    with pytest.raises(PermissionError):
        lifecycle.stop_worker(fixture)
    assert calls == [1001]
