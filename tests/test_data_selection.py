import copy
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from current_flow import explicit_choice, make_study, prepare_discover, study_flow
from ml_platform_symbolic import (
    ImplicitRelation,
    audit_hypotheses,
    choose_hypothesis,
    compare_equations,
    create_study,
    export_outputs,
    finalize_hypothesis,
    prepare_problem,
    read_report_evidence,
    select_representatives,
)
from ml_platform_symbolic.assets import verify_assets
from ml_platform_symbolic.config import resolve_config
from ml_platform_symbolic.data import digest, load_prepared, prepare, read_json, write_json
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.hypotheses import load_prediction
from ml_platform_symbolic.implicit import relation_variables
from ml_platform_symbolic.metrics import prediction_metrics


def test_final_targets_do_not_change_selection(synthetic_problem, tmp_path):
    _, _, first_study = study_flow(synthetic_problem, tmp_path / 'first', purpose='local_prediction', engineering_tolerance={"value": 1e-4, "unit": "1"})
    _, first_decision = explicit_choice(first_study, tmp_path / 'first')
    first = finalize_hypothesis(first_study, first_decision, run_dir=tmp_path / 'first/audit')
    frame = pd.read_csv(synthetic_problem['data']['local_path'])
    split = pd.read_csv(synthetic_problem['split']['file'])
    frame.loc[split.partition == 'final', 'y'] += 1000
    frame.to_csv(synthetic_problem['data']['local_path'], index=False)
    _, _, second_study = study_flow(synthetic_problem, tmp_path / 'second', purpose='local_prediction', engineering_tolerance={"value": 1e-4, "unit": "1"})
    _, second_decision = explicit_choice(second_study, tmp_path / 'second')
    second = finalize_hypothesis(second_study, second_decision, run_dir=tmp_path / 'second/audit')
    first_model = load_prediction(first.artifacts['model_bundle'])
    second_model = load_prediction(second.artifacts['model_bundle'])
    assert first_model.equation == second_model.equation
    assert first_model.record['candidate_id'] == second_model.record['candidate_id']
    assert first.extra['selected_id'] != second.extra['selected_id']  # Independent published attempts have separate identity.
    assert second.metrics['final_rmse'] > 900


@pytest.mark.parametrize("deferred", [False, True])
def test_final_label_validation_and_access_begin_at_explicit_audit(synthetic_problem, tmp_path, deferred):
    cfg = synthetic_problem
    cfg["search"]["engines"] = []
    cfg["data"]["domain"] = {"y": [0, 20]}
    table = Path(cfg["data"]["local_path"])
    frame = pd.read_csv(table)
    frame.loc[frame.sample_id.eq("r59"), "y"] = 123456.125
    release = None
    if deferred:
        cfg["split"]["final_labels"] = "deferred"
        final = pd.read_csv(cfg["split"]["file"]).partition.eq("final")
        release = tmp_path / "released.csv"
        frame.loc[final, ["sample_id", "y"]].iloc[::-1].to_csv(release, index=False)
        frame.loc[final, "y"] = np.nan
    frame.to_csv(table, index=False)

    from ml_platform_symbolic.input_review import review_inputs

    assert review_inputs(cfg)["status"] == "inputs_valid"
    study_plan = {"problem": cfg, "final_history": "declared_unseen",
                  "sources": [{"manual": {"id": "model", "expression": "x"}}]}
    study = create_study(study_plan, run_dir=tmp_path / "study")
    assert not load_study(study)[0]["final_exposure"]["same_data_exposed"]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=[])
    decision = choose_hypothesis(comparison, run_dir=tmp_path / "decision", reason="Fixed candidate",
                                 audit_ids=["model@manual"])
    with pytest.raises(ValueError, match=r"r59.*123456\.125"):
        audit_hypotheses(study, decision, run_dir=tmp_path / "audit", final_labels=release)
    assert not (tmp_path / "audit" / "audit.json").exists()
    opened = create_study(study_plan, run_dir=tmp_path / "after-label-read")
    exposure = load_study(opened)[0]["final_exposure"]
    assert exposure["same_data_exposed"] and any(
        event["state"] == "read" and event.get("overlapping_rows", 0) for event in exposure["evidence"]
    )


def test_missing_relative_reference_leaves_deferred_labels_unopened(synthetic_problem, tmp_path):
    config = synthetic_problem
    config["split"]["final_labels"] = "deferred"
    config["search"].update(engines=["mean"], seeds=[7])
    table, split = Path(config["data"]["local_path"]), pd.read_csv(config["split"]["file"])
    frame = pd.read_csv(table)
    final = split.partition.eq("final")
    labels = tmp_path / "labels.csv"
    released = frame.loc[final, ["sample_id", "y"]]
    frame.loc[final, "y"] = np.nan
    frame.to_csv(table, index=False)
    prepared, discoveries = prepare_discover(config, tmp_path)
    study = create_study({
        "prepared_run": prepared["run"], "final_history": "declared_unseen",
        "sources": [{"discovery": str(discoveries[0]["summary"])},
                    {"manual": {"id": "exact", "expression": "2*x*x+1"}}],
        "prediction_comparison": {"reference": {"engine": "mean", "seed": 7}, "region": "all",
                                  "minimum_rmse_improvement": {"value": 0.1, "unit": "1"}},
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    relative = read_json(comparison / "comparison.json")["prediction_comparison"]
    reference = relative["reference_id"]
    without_reference = choose_hypothesis(comparison, audit_ids=["exact@manual"], reason="Omitted fixed reference",
                                         run_dir=tmp_path / "without-reference")
    with_reference = choose_hypothesis(comparison, audit_ids=["exact@manual", reference], reason="Fixed pair",
                                      run_dir=tmp_path / "with-reference")
    released.to_csv(labels, index=False)
    rejected = tmp_path / "rejected"
    with pytest.raises(ValueError, match="outside the frozen audit subjects"):
        audit_hypotheses(study, without_reference, run_dir=rejected, final_labels=labels)
    assert not rejected.exists()
    measured = audit_hypotheses(study, with_reference, run_dir=tmp_path / "accepted", final_labels=labels)
    saved = read_json(measured / "audit.json")
    assert saved["final_evidence_role"] == "holdout under explicit user declaration"
    assert saved["exposure"]["released_labels"]["status"] == "read"
    [comparison_result] = [row for row in saved["prediction_comparison"]["results"] if row["id"] == "exact@manual"]
    assert comparison_result["status"] == "threshold_met"


@pytest.mark.parametrize("case", ["empty_final_region", "external_prediction_guard"])
def test_relative_only_audit_checks_inputs_before_opening_targets(synthetic_problem, tmp_path, case):
    config = synthetic_problem
    config["search"].update(engines=["mean"], seeds=[7])
    options = {}
    if case == "external_prediction_guard":
        observations = tmp_path / "external.csv"
        observations.write_text("sample_id,group,x,y\nfresh,anew,0,3\n", encoding="utf-8")
        options["external"] = write_json(tmp_path / "external.json", {
            "table": observations.name, "units": {"x": "1", "y": "1"},
            "source": "Provisioned test observation", "history": "declared_unseen",
        })
    else:
        config["split"]["final_labels"] = "deferred"
        source = Path(config["data"]["local_path"])
        frame = pd.read_csv(source)
        final = pd.read_csv(config["split"]["file"]).partition.eq("final")
        labels = tmp_path / "released-final.csv"
        frame.loc[final, ["sample_id", "y"]].to_csv(labels, index=False)
        frame.loc[final, "y"] = np.nan
        frame.to_csv(source, index=False)
        options["final_labels"] = labels
    external = "external" in options
    prepared, discoveries = prepare_discover(config, tmp_path)
    plan = {
        "prepared_run": prepared["run"], "final_history": "declared_unseen",
        "sources": [{"discovery": str(discoveries[0]["summary"])}, {"manual": {
            "id": "candidate",
            "expression": "1/x" if external else "2*x*x+1",
        }}],
        "regions": {"scope": {"x": [-2, 3.2] if external else [0.5, 2.4]}},
        "prediction_comparison": {"reference": {"engine": "mean", "seed": 7}, "region": "scope",
                                  "minimum_rmse_improvement": {"value": .1, "unit": "1"}},
    }
    def fixed_comparison(study_plan, directory, *, selects_residual=False):
        study = create_study(study_plan, run_dir=tmp_path / directory / "study")
        comparison = compare_equations(study, run_dir=tmp_path / directory / "comparison", by_method=True)
        if selects_residual:
            residual_id, = (record["id"] for record in load_study(study)[1] if record["kind"] == "implicit")
            choice = {"audit_ids": [residual_id]}
        else:
            choice = {"candidate_id": "candidate@manual"}
        decision = choose_hypothesis(comparison, **choice, reason="Freeze observation audit subjects",
                                     run_dir=tmp_path / directory / "decision")
        return study, decision

    study, decision = fixed_comparison(plan, "relative-only")
    target = tmp_path / "unopened"
    reason = "covers every comparison row" if external else "No observations in the frozen comparison region"
    with pytest.raises(ValueError, match=reason):
        audit_hypotheses(study, decision, run_dir=target, **options)
    assert not target.exists()

    schema = next(record["applicable_schema"] for record in load_study(study)[1] if record["id"] == "candidate@manual")
    residual = parse_expression(f"target*target-{schema['variables'][0]['id']}", relation_variables(schema), trainable=False)
    path = ImplicitRelation.bind({"id": "ambiguous", "kind": "implicit", "residual": residual}, schema).save(
        tmp_path / "ambiguous.json",
    )
    plan = {**plan, "sources": [*plan["sources"], {"relation": str(path), "candidate_id": "ambiguous"}]}
    study, decision = fixed_comparison(plan, "relative-with-residual-in-pool")
    target = tmp_path / "unopened-with-residual-in-pool"
    with pytest.raises(ValueError, match=reason):
        audit_hypotheses(study, decision, run_dir=target, **options)
    assert not target.exists()

    study, decision = fixed_comparison({**plan, "engineering_tolerance": {"value": 100, "unit": "1"}}, "mixed")
    output = audit_hypotheses(study, decision, run_dir=tmp_path / "mixed-audit", **options)
    saved = read_json(output / "audit.json")
    assert saved["exposure"]["status"] == "read" and not saved["exposure"]["prior_use"]
    assert saved["final_evidence_role"].startswith("External audit under explicit unused" if external
                                                   else "holdout under explicit")
    [relative] = [item for item in saved["prediction_comparison"]["results"] if item["id"] == "candidate@manual"]
    assert relative["status"] == "not_assessable"
    assert any(item.get("prediction_support", {}).get("established") is True for item in saved["results"])

    study, decision = fixed_comparison(plan, "named-residual", selects_residual=True)
    output = audit_hypotheses(study, decision, run_dir=tmp_path / "named-residual-audit", **options)
    saved = read_json(output / "audit.json")
    [relation] = saved["results"]
    assert relation["native_residual_evidence"]["residual_rms"] > 0
    assert "target_metrics" not in relation
    [relative] = saved["prediction_comparison"]["results"]
    assert relative["status"] == "not_assessable"
    report = export_outputs(tmp_path / "named-residual" / "comparison", output_dir=tmp_path / "residual-report",
                            decision_dir=decision, audit_dir=output, figures=False, include_html=not external)
    tables = read_report_evidence(report, subjects=[relation["id"]],
                                  tables=["audit_residuals", "audit_residual_rows"])["tables"]
    [summary] = tables["audit_residuals"]["rows"]
    points = tables["audit_residual_rows"]["rows"]
    if external:
        expected_ids = ["fresh"]
        expected_residuals = [9.]
    else:
        expected_rows = pd.read_csv(labels).merge(frame[["sample_id", "x"]], on="sample_id")
        expected_ids = list(expected_rows.sample_id)
        expected_residuals = list(expected_rows.y ** 2 - expected_rows.x)
        assert (report / "report.html").is_file()
    assert [point["sample_id"] for point in points] == expected_ids
    assert summary["source_sha256"] == digest(output / "audit.json")
    assert summary["unit"] == "1" and summary["n_finite"] == len(points)
    assert summary["residual_rms"] == pytest.approx(np.linalg.norm(expected_residuals) / np.sqrt(len(points)))
    with (report / "tables" / "audit_residual_rows.csv").open(encoding="utf-8-sig", newline="") as stream:
        exported = list(csv.DictReader(stream))
    assert [row["sample_id"] for row in exported] == expected_ids
    assert all(point["valid"] for point in points)
    np.testing.assert_allclose([float(row["residual"]) for row in exported], expected_residuals)


def test_absolute_audit_rejects_no_predictions_but_keeps_descriptive_and_partial_audits(synthetic_problem, tmp_path):
    synthetic_problem["search"]["engines"] = []
    external = tmp_path / "external.csv"
    external.write_text("sample_id,group,x,y\nzero,new,0,3\n", encoding="utf-8")
    request = write_json(tmp_path / "external.json", {
        "table": external.name, "units": {"x": "1", "y": "1"},
        "source": "Provisioned test observation", "history": "declared_unseen",
    })
    plan = {"problem": synthetic_problem, "regions": {"usable": {"x": [.75, 1.25]}},
            "sources": [{"manual": {"id": "candidate", "expression": "1/x"}}]}

    def fixed_audit(study_plan, name):
        study = create_study(study_plan, run_dir=tmp_path / name / "study")
        comparison = compare_equations(study, run_dir=tmp_path / name / "comparison")
        decision = choose_hypothesis(comparison, candidate_id="candidate@manual", reason="Freeze supplied predictor",
                                     run_dir=tmp_path / name / "decision")
        return study, decision

    study, decision = fixed_audit({**plan, "engineering_tolerance": {"value": .1, "unit": "1"}}, "absolute")
    skipped = tmp_path / "skipped"
    with pytest.raises(ValueError, match="No frozen predictor is valid"):
        audit_hypotheses(study, decision, run_dir=skipped, external=request)
    assert not skipped.exists()

    descriptive_study, descriptive_decision = fixed_audit(plan, "descriptive")
    output = audit_hypotheses(descriptive_study, descriptive_decision, run_dir=tmp_path / "descriptive-audit",
                              external=request)
    saved = read_json(output / "audit.json")
    assert saved["exposure"]["status"] == "read" and not saved["exposure"]["prior_use"]
    assert saved["final_evidence_role"].startswith("External audit under explicit unused")
    assert saved["results"][0]["coverage"] == 0

    external.write_text("sample_id,group,x,y\npartial-0,another,0,3\npartial-1,another,1,1\n", encoding="utf-8")
    output = audit_hypotheses(study, decision, run_dir=tmp_path / "partial-audit", external=request)
    [partial] = read_json(output / "audit.json")["results"]
    assert partial["coverage"] == .5 and not partial["prediction_support"]["established"]
    assert partial["regions"]["usable"]["rmse"] == 0


def test_preparation_publishes_only_valid_plan_and_retains_study_attributes(synthetic_problem, tmp_path):
    cfg = synthetic_problem
    cfg["search"]["engines"] = []
    source = Path(cfg["data"]["local_path"])
    frame = pd.read_csv(source)
    frame.assign(season=np.where(np.arange(len(frame)) % 2, "001", "002")).to_csv(source, index=False)
    output = tmp_path / "prepare"
    invalid = {"regions": {"invalid": {"missing": [0, 1]}}}
    with pytest.raises(ValueError, match="original feature columns"):
        prepare_problem(cfg, run_dir=output, study_plan=invalid)
    assert not output.exists()
    study_output = tmp_path / "study"
    source_formula = {"manual": {"id": "model", "expression": "x"}}
    with pytest.raises(ValueError, match="original feature columns"):
        create_study({**invalid, "problem": cfg, "sources": [source_formula]}, run_dir=study_output)
    assert not study_output.exists()
    plan = {"strata_column": "season", "comparison_risk": {"aggregation": "equal_groups", "group_column": "season"}}
    refs = prepare_problem(cfg, run_dir=output, study_plan=plan)
    source.unlink()
    Path(cfg["split"]["file"]).unlink()
    study = create_study({**plan, "prepared_run": refs["run"], "sources": [source_formula]}, run_dir=study_output)
    context, _, rows, arrays = load_study(study)
    assert context["comparison_risk"]["group_column"] == "season"
    assert set(arrays["frozen_strata"]) == {"001", "002"}
    assert rows[0]["metrics"]["selection"]["risk"]["n_groups"] == 2


def test_fixed_split_records_the_bytes_actually_read(synthetic_problem, tmp_path, monkeypatch):
    from ml_platform_symbolic import data

    cfg = synthetic_problem
    cfg["search"]["engines"] = []
    path = Path(cfg["split"]["file"])
    original = pd.read_csv(path)
    original_digest = digest(path)
    changed = original.replace({"selection": "final", "final": "selection"})
    reader = data.read_observations

    def replace_split(source, **options):
        result = reader(source, **options)
        if Path(source) == path:
            changed.to_csv(path, index=False)
        return result

    monkeypatch.setattr(data, "read_observations", replace_split)
    refs = prepare_problem(cfg, run_dir=tmp_path / "prepared")
    assert digest(path) != original_digest
    assert read_json(refs["run"])["split_sha256"] == original_digest
    assert load_prepared(refs, data.load_prepared_run(refs)[1], "selection", record_use=False)[2].tolist() == (
        original.loc[original.partition.eq("selection"), "sample_id"].tolist()
    )


@pytest.mark.parametrize("kind", ["group_leak", "missing_id", "duplicate_id"])
def test_bad_splits_rejected(synthetic_problem, tmp_path, kind):
    cfg = copy.deepcopy(synthetic_problem)
    path = cfg["split"]["file"]
    split = pd.read_csv(path)
    if kind == "group_leak":
        split.loc[0, "partition"] = "final"
    elif kind == "missing_id":
        split = split.iloc[1:]
    else:
        split.loc[0, "sample_id"] = split.loc[1, "sample_id"]
    split.to_csv(path, index=False)
    with pytest.raises(ValueError):
        prepare(resolve_config(cfg), tmp_path / "prepare")


def test_invalid_rows_never_removed_and_constant_r2():
    assert prediction_metrics(np.ones(3), np.array([1.0, 1.0, np.nan]))["rmse"] is None
    assert prediction_metrics(np.ones(3), np.ones(3))["r2"] is None


def test_missing_engine_and_changed_partition_are_not_silently_accepted(synthetic_problem, tmp_path):
    from ml_platform_symbolic import freeze_discovery_comparison
    from ml_platform_symbolic.engines.runner import run_discovery, summarize_discoveries
    cfg = resolve_config(synthetic_problem)
    cfg['search'].update(engines=['dictionary', 'linear'], allow_partial_engines=True)
    root = tmp_path / 'analysis'
    refs = prepare(cfg, root / 'prepare')
    provenance = read_json(refs['run'])
    run_discovery(refs, 'dictionary', 42, root / 'discover/dictionary/42')
    summarize_discoveries(refs, root)
    summary = read_json(root / 'discovery_results.json')
    assert any(r['engine'] == 'linear' and r['status'] == 'not_run' for r in summary['results'])
    with pytest.raises(ValueError, match='missing discoveries'):
        freeze_discovery_comparison(refs, root)
    assert not (root / 'comparison').exists()
    with open(refs['train'], 'ab') as file:
        file.write(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        load_prepared(refs, provenance, 'train')


@pytest.mark.parametrize('stage', ['study', 'finalize'])
def test_cross_prepared_stage_artifacts_are_rejected(synthetic_problem, tmp_path, stage):
    refs, discoveries, first = study_flow(synthetic_problem, tmp_path / 'first', purpose='local_prediction', engineering_tolerance={"value": 1e-4, "unit": "1"})
    _, decision = explicit_choice(first, tmp_path / 'first')
    frame = pd.read_csv(synthetic_problem['data']['local_path'])
    frame['x'] *= 10
    frame.to_csv(synthetic_problem['data']['local_path'], index=False)
    other_refs, other_discoveries = prepare_discover(synthetic_problem, tmp_path / 'other')
    if stage == 'study':
        with pytest.raises(ValueError, match='prepared run identity mismatch'):
            make_study(other_refs, discoveries, tmp_path / 'cross-study')
    else:
        other = make_study(other_refs, other_discoveries, tmp_path / 'other/study')
        with pytest.raises(ValueError, match='bound to this study'):
            finalize_hypothesis(other, decision, run_dir=tmp_path / 'cross-final')
        assert not (tmp_path / 'cross-final').exists()


def test_discovery_summary_is_bound_to_candidate_file(synthetic_problem, tmp_path):
    refs, discoveries = prepare_discover(synthetic_problem, tmp_path / 'run')
    candidates = Path(discoveries[0]['candidates'])
    candidates.write_bytes(candidates.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='candidates checksum mismatch'):
        make_study(refs, discoveries, tmp_path / 'study')


def test_asset_manifest_corruption_is_rejected(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    weight = root / "weights.bin"
    weight.write_bytes(b"test-only bytes, not a native checkpoint")
    manifest = write_json(
        tmp_path / "manifest.json",
        {
            "engine": "test_engine",
            "source": "unit-test fixture",
            "source_revision": "fixture-v1",
            "directory": "model",
            "files": [{"path": "weights.bin", "size_bytes": weight.stat().st_size, "sha256": digest(weight)}],
        },
    )
    assert verify_assets(manifest, "test_engine")[0] == root
    weight.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum/size"):
        verify_assets(manifest, "test_engine")




def test_unavailable_native_output_does_not_count_as_scalar_comparison(synthetic_problem, tmp_path):
    refs, discoveries = prepare_discover(synthetic_problem, tmp_path / 'run')
    summary = read_json(discoveries[0]['summary'])
    summary['portable_status'] = 'unavailable'
    write_json(discoveries[0]['summary'], summary)
    study = make_study(refs, discoveries, tmp_path / 'study')
    _, records, rows, _ = load_study(study)
    returned = summary['native_outputs']
    assert {record['native_output_id'] for record in records} == {output['native_output_id'] for output in returned}
    assert all(record['kind'] == 'native_result' for record in records)
    assert all(not row['eligible'] and row['prediction_available'] is False for row in rows)
    assert all(record['native_admission']['status'] == output['admission']['status']
               for record, output in zip(records, returned, strict=True))
    assert select_representatives(records, rows) == {}
