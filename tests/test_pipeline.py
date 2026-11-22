import copy
from pathlib import Path

import pandas as pd
import pytest
from current_flow import explicit_choice, study_flow
from ml_platform_spdml.symbolic import report_symbolic_result
from ml_platform_symbolic import (
    finalize_hypothesis,
    load_prediction,
    prepare_problem,
    run_discovery,
    run_task,
    select_representatives,
)
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.equation_evaluation import load_study
from problem_fixtures import public_input


def test_run_reload_infer_and_transport(synthetic_config, tmp_path):
    from unittest.mock import Mock

    import numpy as np
    refs, discoveries, study = study_flow(synthetic_config, tmp_path / 'run', purpose='local_prediction', engineering_tolerance=1e-4)
    assert Path(discoveries[0]['summary']).is_file()
    _, decision = explicit_choice(study, tmp_path / 'run')
    result = finalize_hypothesis(study, decision, run_dir=tmp_path / 'run/audit')
    assert result.metrics['final_rmse'] < 1e-5
    frame = pd.read_csv(synthetic_config['data']['local_path'])
    model = load_prediction(result.artifacts['model_bundle'])
    assert model.metadata['origin']['summary'] == read_json(discoveries[0]['summary'])
    _, records, rows, _ = load_study(study)
    assert all(row['n_nodes'] > 0 for row in rows if row['eligible'])
    prediction = model.predict(frame)
    inferred = run_task({'task': 'symbolic_infer', 'data': {'local_path': synthetic_config['data']['local_path']},
                         'model': {'local_model_path': str(result.artifacts['model_bundle'])}}, run_dir=tmp_path / 'infer')
    np.testing.assert_allclose(pd.read_csv(inferred.tables['predictions']).prediction, prediction)
    with pytest.raises(ValueError, match='new'):
        prepare_problem(public_input(synthetic_config), run_dir=tmp_path / 'run')
    task = Mock()
    report_symbolic_result(task, result)
    assert {call.kwargs['name'] for call in task.upload_artifact.call_args_list} == set(result.artifacts) | set(result.tables) | set(result.plots)
    task.connect.assert_not_called()
    assert task.get_logger.return_value.report_scalar.call_count == len(result.metrics)


def test_all_invalid_is_failure_with_inspectable_leaderboard(synthetic_config, tmp_path):
    cfg = copy.deepcopy(synthetic_config)
    cfg['constraints'] = {'max_nodes': 1, 'require_units': True}
    cfg['data']['units']['y'] = 's'
    _, _, study = study_flow(cfg, tmp_path / 'invalid')
    _, records, rows, _ = load_study(study)
    assert records and rows and not any(row['eligible'] for row in rows)
    assert select_representatives(records, rows) == {}
    assert (study / 'numerical.json').is_file()
    assert not (tmp_path / 'invalid/final_access.json').exists()


def test_explicit_partial_engine_failure(synthetic_config, tmp_path):
    cfg = copy.deepcopy(synthetic_config)
    cfg['search'].update(engines=['dictionary', 'physo'], engine_options={'physo': {'not_an_option': True}}, allow_partial_engines=True)
    _, discoveries, study = study_flow(cfg, tmp_path / 'partial')
    blocked = read_json(discoveries[1]['summary'])
    assert blocked['status'] == 'blocked'
    assert blocked['native_execution_status'] == 'not_started'
    assert 'termination_reason' not in blocked
    _, records, rows, _ = load_study(study)
    failed = [r for r in records if r['origin']['engine'] == 'physo']
    assert failed and failed[0]['kind'] == 'native_result'
    assert not next(row for row in rows if row['id'] == failed[0]['id'])['eligible']




def test_public_discovery_uses_only_frozen_problem(synthetic_config, tmp_path):
    import sys

    from ml_platform_symbolic.data import digest

    raw = public_input(synthetic_config)
    raw["data"]["units"] = {"x": "cm", "y": "m"}
    refs = prepare_problem(raw, run_dir=tmp_path / "prepared")
    before = digest(refs["run"])
    # A caller's mutable input is no longer an input to discovery.
    raw["requirements"]["allowed_operators"] = ["log"]
    raw["data"]["units"]["x"] = "s"
    result = run_discovery(Path(refs["run"]).parent, "dictionary", 42, tmp_path / "discover")
    summary, job = read_json(result["summary"]), read_json(tmp_path / "discover/job.json")
    assert summary["status"] == "ok"
    assert summary["prepared_sha256"] == before == digest(refs["run"])
    assert job["operators"] != ["log"]
    assert job["public_units"]["x"] == "cm"
    assert summary["python_executable"] == sys.executable


def test_discovery_rejects_unprepared_engine_before_worker(synthetic_config, tmp_path, monkeypatch):
    from ml_platform_symbolic.engines import runner

    refs = prepare_problem(public_input(synthetic_config), run_dir=tmp_path / "prepared")
    monkeypatch.setattr(runner, "worker_process", lambda *a, **k: pytest.fail("Unprepared engine reached worker"))
    with pytest.raises(ValueError, match="prepared plan"):
        run_discovery(refs, "linear", 42, tmp_path / "unplanned")


def test_removed_stage_config_does_not_start_or_create_output(synthetic_config, tmp_path):
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match="stage configuration was removed"):
        run_task({"task": "symbolic_stage", "run": {"stage": "discover"}, "data": synthetic_config["data"]}, run_dir=output)
    assert not output.exists()
