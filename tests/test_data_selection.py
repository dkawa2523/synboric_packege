import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from current_flow import explicit_choice, make_study, prepare_discover, study_flow
from ml_platform_symbolic import finalize_hypothesis, select_representatives
from ml_platform_symbolic.assets import verify_assets
from ml_platform_symbolic.config import _resolve_config as resolve_config
from ml_platform_symbolic.data import digest, load_prepared, prepare, read_json, write_json
from ml_platform_symbolic.equation_evaluation import load_study
from ml_platform_symbolic.hypotheses import load_prediction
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
    assert load_prediction(first.artifacts['model_bundle']).equation == load_prediction(second.artifacts['model_bundle']).equation
    assert first.extra['selected_id'] == second.extra['selected_id']
    assert second.metrics['final_rmse'] > 900


@pytest.mark.parametrize("kind", ["group_leak", "missing_id", "duplicate_id"])
def test_bad_splits_rejected(synthetic_config, tmp_path, kind):
    cfg = copy.deepcopy(synthetic_config)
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


def test_missing_engine_and_changed_partition_are_not_silently_accepted(synthetic_config, tmp_path):
    from ml_platform_symbolic.engines.runner import run_discovery, summarize_discoveries
    from ml_platform_symbolic.equation_comparison import compare_discoveries
    cfg = resolve_config(synthetic_config)
    cfg['search'].update(engines=['dictionary', 'linear'], allow_partial_engines=True)
    root = tmp_path / 'analysis'
    refs = prepare(cfg, root / 'prepare')
    provenance = read_json(refs['run'])
    run_discovery(refs, 'dictionary', 42, root / 'discover/dictionary/42')
    summarize_discoveries(refs, root)
    summary = read_json(root / 'discovery_results.json')
    assert any(r['engine'] == 'linear' and r['status'] == 'not_run' for r in summary['results'])
    with pytest.raises(ValueError, match='missing discoveries'):
        compare_discoveries(refs, root)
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
