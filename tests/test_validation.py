import numpy as np
import pandas as pd
import pytest

from ml_platform_symbolic import prepare_problem, prepare_validation
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.validation import run_validation_fold


SLOPE = {"id": "slope", "expression": "a*x", "parameters": {"a": {"value": 1., "unit": "1", "trainable": True}}}


def test_rolling_fit_uses_complete_windows_and_pooled_tail(synthetic_problem, tmp_path):
    from ml_platform_symbolic import run_validation
    path = synthetic_problem["data"]["local_path"]
    frame = pd.read_csv(path)
    frame["time"] = np.repeat(np.arange(20), 3)
    frame.to_csv(path, index=False)
    plan = {"scoring": {"primary": "abs_error_p95"}, "validation": {
        "method": "rolling", "time_column": "time", "train_size": 3, "gap": 1, "test_size": 3,
        "target": "fixed_structure_fit", "structures": [SLOPE]}}
    refs = prepare_problem(synthetic_problem, study_plan=plan, run_dir=tmp_path / "parent")
    result = read_json(run_validation(refs, run_dir=tmp_path / "cv") / "result.json")
    errors = []
    for fold, start in zip(result["folds"], (4, 7), strict=True):
        train = frame[frame.time.between(start - 4, start - 2)]
        held = frame[frame.time.between(start, start + 2)]
        assert fold["train"] == train.sample_id.tolist()
        assert fold["assessment"] == held.sample_id.tolist()
        slope = (train.x @ train.y) / (train.x @ train.x)
        errors.extend(abs(slope * held.x - held.y))
    assert result["unassessed_train_ids"] == frame[frame.time.isin([0, 1, 2, 3, 10, 11])].sample_id.tolist()
    assert result["summaries"][0]["scores"]["abs_error_p95"] == pytest.approx(sorted(errors)[17])


def test_group_validation_uses_only_parent_train_and_separates_inner_selection(synthetic_problem, tmp_path):
    synthetic_problem["search"].update(engines=["mean"], seeds=[7])
    options = {"method": "group_kfold", "group_column": "group", "target": "discovery",
               "n_splits": 3, "inner_splits": 2, "repeats": 2, "seed": 7}
    refs = prepare_problem(synthetic_problem, run_dir=tmp_path / "parent", study_plan={"validation": options})
    directory = prepare_validation(refs, run_dir=tmp_path / "cv")
    folds = read_json(directory / "validation.json")["folds"]
    run_validation_fold(directory, 0, 0)
    prepared = directory / "repeat-0" / "fold-0" / "prepare"
    with np.load(prepared / "train.npz") as saved:
        assert saved["row_ids"].tolist() == folds[0]["train"]
    with np.load(prepared / "selection.npz") as saved:
        assert saved["row_ids"].tolist() == folds[0]["selection"]
    for repeat in range(2):
        run = [item for item in folds if item["repeat"] == repeat]
        assert len(run) == 3
        assert sorted(row for item in run for row in item["assessment"]) == sorted(f"r{i}" for i in range(36))
        for item in run:
            groups = [{int(row[1:]) // 3 for row in item[key]} for key in ("train", "selection", "assessment")]
            assert all(groups) and set.union(*groups) == set(range(12))
            assert sum(map(len, groups)) == 12


def test_forward_validation_preserves_tied_times_and_gap(synthetic_problem, tmp_path):
    path = synthetic_problem["data"]["local_path"]
    frame = pd.read_csv(path)
    frame["time"] = np.repeat(pd.date_range("2024-01-01", periods=20), 3)
    frame.to_csv(path, index=False)
    options = {"method": "forward", "time_column": "time", "target": "fixed_structure_fit",
               "structures": [SLOPE], "n_splits": 3, "gap": 1}
    refs = prepare_problem(synthetic_problem, run_dir=tmp_path / "parent", study_plan={"validation": options})
    directory = prepare_validation(refs, run_dir=tmp_path / "cv")
    rows = read_json(directory / "validation.json")["folds"]
    for index, item in enumerate(rows):
        assert item["selection"] == []
        assert item["train"] == [f"r{i}" for i in range(6 + 9 * index)]
        assert item["assessment"] == [f"r{i}" for i in range(9 + 9 * index, 18 + 9 * index)]
    from ml_platform_symbolic import run_validation
    result = read_json(run_validation(refs, run_dir=directory) / "result.json")
    with np.load(directory / "repeat-0/fold-0/prepare/selection.npz") as saved:
        assert not len(saved["row_ids"])
    assert result["unassessed_train_ids"] == [f"r{i}" for i in range(9)]
    source = frame.set_index("sample_id")
    errors = []
    for item in rows:
        train, held = source.loc[item["train"]], source.loc[item["assessment"]]
        slope = (train.x @ train.y) / (train.x @ train.x)
        errors.extend((held.x * slope - held.y) ** 2)
    assert result["summaries"][0]["scores"]["rmse"] == pytest.approx(np.sqrt(np.mean(errors)))


def test_kfold_rejects_crossing_declared_groups(synthetic_problem, tmp_path):
    plan = {"validation": {"method": "kfold", "target": "fixed_structure_fit", "structures": [SLOPE], "n_splits": 3}}
    refs = prepare_problem(synthetic_problem, run_dir=tmp_path / "parent", study_plan=plan)
    with pytest.raises(ValueError, match="independent observation group"):
        prepare_validation(refs, run_dir=tmp_path / "cv")


@pytest.mark.parametrize("method,sizes", [("forward", {"n_splits": 3}), ("rolling", {"train_size": 3, "test_size": 2})])
def test_exact_time_readings_keep_the_same_windows(synthetic_problem, tmp_path, method, sizes):
    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    options = {"method": method, "time_column": "time", "target": "fixed_structure_fit",
               "structures": [SLOPE], "gap": 1, **sizes}
    schedules = []
    for unit in ("nanoseconds", "seconds", "iso"):
        readings = []
        for index in range(len(frame)):
            ns = index // 3 + 1
            # Equivalent decimal spellings at the same instant and distinct instants 1 ns apart.
            token = str(1700000000000000000 + ns) if unit == "nanoseconds" else f"1700000000.{ns:09d}"
            if unit == "iso":
                # One picosecond per step. The same instants also have an offset spelling.
                date = "2024-01-02T03:04:05" if index % 3 else "2024-01-02T04:04:05"
                token = f"{date}.{ns:012d}" + ("0Z" if index % 3 else "+01:00")
            readings.append(token + ("0" if unit == "seconds" and index % 3 else ""))
        frame.assign(time=readings).to_csv(synthetic_problem["data"]["local_path"], index=False)
        parent = prepare_problem(synthetic_problem, run_dir=tmp_path / unit, study_plan={"validation": options})
        experiment = prepare_validation(parent, run_dir=tmp_path / (unit + "-cv"))
        schedule = read_json(experiment / "validation.json")
        assert schedule["assignment_attributes"]["time"]["r1"] == readings[1]
        schedules.append(schedule["folds"])
    assert schedules[0] == schedules[1] == schedules[2]
    for fold in schedules[0]:
        last_train, first_test = int(fold["train"][-1][1:]), int(fold["assessment"][0][1:])
        assert first_test == last_train + 4  # One complete timestamp of three readings in the gap.


def test_prespecified_structure_fits_only_outer_training_rows(synthetic_problem, tmp_path):
    options = {"method": "group_kfold", "group_column": "group", "target": "fixed_structure_fit",
               "n_splits": 3, "structures": [SLOPE]}
    refs = prepare_problem(synthetic_problem, run_dir=tmp_path / "parent", study_plan={"validation": options})
    experiment = prepare_validation(refs, run_dir=tmp_path / "cv")
    saved = read_json(run_validation_fold(experiment, 0, 0))
    split = read_json(experiment / "validation.json")["folds"][0]
    original = pd.read_csv(synthetic_problem["data"]["local_path"]).set_index("sample_id")
    train, held = original.loc[split["train"]], original.loc[split["assessment"]]
    slope = (train.x @ train.y) / (train.x @ train.x)
    expected = np.sqrt(np.mean((held.x * slope - held.y) ** 2))
    assert saved["scores"]["slope@manual"]["rmse"] == pytest.approx(expected)


def test_nested_group_cv_freezes_inner_choice_before_outer_labels(synthetic_problem, tmp_path):
    from ml_platform_symbolic import run_validation

    options = {"method": "group_kfold", "group_column": "group", "target": "fixed_structure_fit",
               "n_splits": 2, "reference": "slope", "tuning": {"n_splits": 2}, "structures": [
                   {"id": name, "expression": expression, "parameters": {
                       "a": {"value": 1., "unit": "1", "trainable": True}}}
                   for name, expression in (("slope", "a*x"), ("square", "1+a*x*x"))]}
    plan = {"validation": options, "scoring": {"primary": "mae"}}
    refs = prepare_problem(synthetic_problem, run_dir=tmp_path / "parent", study_plan=plan)
    output = run_validation(refs, run_dir=tmp_path / "cv")
    saved = read_json(output / "result.json")
    assert saved["planned_trials"] == 2 * (2 * 2 + 2)
    assert saved["planned_outer_predictions"] == 72
    contrast, = saved["contrasts"]
    assert contrast["metric"] == "mae" and contrast["improvement"] > 0
    assert contrast["reference_score"] == saved["summaries"][1]["scores"]["mae"]
    assert saved["summaries"][0]["scores"]["mae"] == pytest.approx(0, abs=1e-7)
    for fold, row in zip(saved["folds"], (r for r in saved["runs"] if r["procedure"] == "tuned"), strict=True):
        assert row["chosen_setting"] == "square"
        assert row["inner_scores"]["square"]["mae"] < row["inner_scores"]["slope"]["mae"]
        assert set(x for part in fold["inner"] for x in part["assessment"]) == set(fold["train"])
    frame = pd.read_csv(synthetic_problem["data"]["local_path"], dtype=str)
    held = frame.sample_id.isin(saved["folds"][0]["assessment"])
    frame.loc[held, "y"] = (frame.loc[held, "y"].astype(float) + 100).astype(str)
    frame.to_csv(synthetic_problem["data"]["local_path"], index=False)
    changed = prepare_problem(synthetic_problem, run_dir=tmp_path / "perturbed", study_plan=plan)
    experiment = prepare_validation(changed, run_dir=tmp_path / "changed")
    assessment = run_validation_fold(experiment, 0, 0)
    decision = read_json(assessment.with_name("tuning.json"))
    assert decision["scores"] == saved["runs"][0]["inner_scores"]
    assert decision["winner"] == "square"
    assert read_json(assessment)["scores"]["tuned"]["mae"] == pytest.approx(100)
    assert run_validation_fold(experiment, 0, 0) == assessment


@pytest.mark.parametrize("engines", [["mean"], ["linear", "mean"], ["mean", "linear"]])
def test_discovery_group_cv_runs_selection_and_matches_external_mean(synthetic_problem, tmp_path, engines):
    from ml_platform_symbolic import run_validation

    synthetic_problem["search"].update(engines=engines, seeds=[7])
    synthetic_problem["requirements"]["max_nodes"] = 1
    table = synthetic_problem["data"]["local_path"]
    frame = pd.read_csv(table)
    frame["regime"] = np.where(frame.index % 3 == 0, "rare", "frequent")
    frame.to_csv(table, index=False)
    options = {"method": "group_kfold", "group_column": "group", "target": "discovery",
               "n_splits": 2, "inner_splits": 2}
    plan = {"validation": options, "comparison_risk": {"aggregation": "equal_groups", "group_column": "regime"}}
    refs = prepare_problem(synthetic_problem, run_dir=tmp_path / "parent", study_plan=plan)
    directory = run_validation(refs, run_dir=tmp_path / "cv")
    result = read_json(directory / "result.json")
    summaries = {s["procedure"]: s for s in result["summaries"]}
    assert (summaries["mean/7"]["n_assessed"], summaries["mean/7"]["n_valid"]) == (2, 36)
    if "linear" in engines:
        assert summaries["linear/7"]["scores"] is None
        assert all("No eligible" in r["reason"] for r in result["runs"] if r["procedure"] == "linear/7")
    source = frame.set_index("sample_id")
    errors = []
    for assignment, subject in zip(result["folds"], result["subjects"], strict=True):
        expected = source.loc[assignment["train"]].y.mean()
        held = source.loc[assignment["assessment"]]
        points = pd.read_csv(directory / subject["table"])
        assert points["sample_id"].tolist() == list(held.index) and points["valid"].all()
        np.testing.assert_allclose(points["predicted"], expected)
        errors.append(held.assign(squared_error=(held.y - expected) ** 2))
    expected_rmse = np.sqrt(pd.concat(errors).groupby("regime").squared_error.mean().mean())
    assert summaries["mean/7"]["scores"]["rmse"] == pytest.approx(expected_rmse)


@pytest.mark.parametrize("reference", [None, "slope"])
def test_no_eligible_inner_setting_completes_with_its_own_reason(synthetic_problem, tmp_path, reference):
    from ml_platform_symbolic import export_outputs, run_validation

    synthetic_problem["requirements"]["max_nodes"] = 1
    options = {"method": "group_kfold", "group_column": "group", "n_splits": 2, "target": "fixed_structure_fit",
               "tuning": {"n_splits": 2}, "structures": [SLOPE, {**SLOPE, "id": "square", "expression": "a*x*x"}]}
    if reference:
        options["reference"] = reference
    parent = prepare_problem(synthetic_problem, study_plan={"validation": options}, run_dir=tmp_path / "parent")
    directory = run_validation(parent, run_dir=tmp_path / "experiment")
    result = read_json(directory / "result.json")
    assert result["execution"]["status"] == "validation_finished"
    assert result["execution"]["scored_procedure_repeats"] == 0
    for run in result["runs"]:
        assert run["n_valid"] == 0 and run["subject_id"] is None
        if run["procedure"] == "tuned":
            assert run["chosen_setting"] is None and "inner validation" in run["reason"]
        else:
            assert run["chosen_setting"] == reference and run["trial"]["requirement_status"] is False
    assert all(row["n_planned"] == 36 and row["scores"] is None for row in result["summaries"])
    output = export_outputs(directory, output_dir=tmp_path / "report", figures=False)
    table = pd.read_csv(output / "tables/validation_summaries.csv").set_index("procedure")
    assert "inner validation" in table.loc["tuned", "reason"] and table.loc["tuned", "n_valid"] == 0


def test_partial_collection_preserves_planned_rows_and_enforces_required_operators(synthetic_problem, tmp_path):
    from ml_platform_symbolic import compare_validation

    synthetic_problem.setdefault("requirements", {})["allowed_operators"] = ["add", "mul"]
    parameter = {"a": {"value": 1., "unit": "1", "trainable": True}}
    options = {"method": "group_kfold", "group_column": "group", "target": "fixed_structure_fit", "n_splits": 2,
               "structures": [{"id": "slope", "expression": "a*x", "parameters": parameter},
                              {"id": "power", "expression": "a*x**2", "parameters": parameter}]}
    refs = prepare_problem(synthetic_problem, run_dir=tmp_path / "parent", study_plan={"validation": options})
    experiment = prepare_validation(refs, run_dir=tmp_path / "cv")
    saved = read_json(run_validation_fold(experiment, 0, 0))
    assert "power@manual" not in saved["artifacts"] and "operator" in saved["scores"]["power@manual"]["reason"]
    collection = read_json(compare_validation(experiment, run_dir=tmp_path / "partial") / "result.json")
    assert all(row["n_planned"] == 36 and row["scores"] is None for row in collection["summaries"])
    assert [row["n_assessed"] for row in collection["summaries"]] == [1, 0]
    assert [(row["n_groups_valid"], row["n_groups_planned"]) for row in collection["summaries"]] == [(6, 12), (0, 12)]


def test_failed_fold_retries_independently_and_completed_corruption_is_rejected(synthetic_problem, tmp_path, monkeypatch, capsys):
    import json
    import sys
    from pathlib import Path
    from ml_platform_symbolic import run_validation, validation
    from ml_platform_symbolic.__main__ import main

    options = {"method": "group_kfold", "group_column": "group", "target": "fixed_structure_fit",
               "n_splits": 2, "structures": [SLOPE]}
    parent = prepare_problem(synthetic_problem, run_dir=tmp_path / "parent", study_plan={"validation": options})
    experiment = tmp_path / "cv"
    calls = []
    fit = validation._fit_structures

    def interrupted(child, refs, options):
        calls.append(child.parent.name)
        if len(calls) == 1:
            raise RuntimeError("controlled fit failure")
        return fit(child, refs, options)

    monkeypatch.setattr(validation, "_fit_structures", interrupted)
    monkeypatch.setattr(sys, "argv", ["symbolic", "cross-validate", str(parent["run"]), "--run-dir", str(experiment)])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 1
    receipt = json.loads(capsys.readouterr().out)
    first = read_json(Path(receipt["output"]) / "result.json")
    assert receipt["execution"] == first["execution"] and first["execution"]["status"] == "validation_incomplete"
    assert first["runs"][0]["reason"] == "controlled fit failure"
    assert first["summaries"][0]["scores"] is None
    main()
    receipt = json.loads(capsys.readouterr().out)
    second = read_json(Path(receipt["output"]) / "result.json")
    assert receipt["execution"] == second["execution"] and second["execution"]["status"] == "validation_finished"
    assert second["summaries"][0]["n_valid"] == 36
    assert calls == ["fold-0", "fold-1", "fold-0"]
    assessment = run_validation_fold(experiment, 0, 1)
    table = read_json(assessment)["artifacts"]["slope@manual"]["table"]
    with (assessment.parent / table).open("ab") as stream:
        stream.write(b"0")
    with pytest.raises(ValueError, match="evidence changed"):
        run_validation(parent, run_dir=experiment)
    assert calls == ["fold-0", "fold-1", "fold-0"]


def test_one_invalid_future_prediction_preserves_ids_units_and_group_denominator(synthetic_problem, tmp_path):
    from ml_platform_symbolic import run_validation
    from ml_platform_symbolic.validation import validation_observations, validation_points

    data = synthetic_problem["data"]
    frame = pd.read_csv(data["local_path"])
    frame["sample_id"] = [f"{i:03}" for i in range(len(frame))]
    frame["time"] = frame["group"]
    frame["y"] = 2 * np.sqrt(frame.x)
    frame.loc[35, "x"] = -1
    frame.to_csv(data["local_path"], index=False)
    split_path = synthetic_problem["split"]["file"]
    pd.read_csv(split_path).assign(sample_id=frame.sample_id).to_csv(split_path, index=False)
    data["units"]["y"] = "cm"
    # Manual expressions and coefficients use the Problem's canonical coordinates.
    structure = {"id": "root", "expression": "a*sqrt(x)", "parameters": {"a": {"unit": "m", "value": .01, "trainable": True}}}
    synthetic_problem["requirements"]["allowed_operators"] = ["mul", "sqrt"]
    plan = {"comparison_risk": {"aggregation": "equal_groups", "group_column": "group"},
            "validation": {"method": "forward", "time_column": "time", "target": "fixed_structure_fit",
                           "structures": [structure], "n_splits": 3}}
    parent = prepare_problem(synthetic_problem, run_dir=tmp_path / "parent", study_plan=plan)
    out = run_validation(parent, run_dir=tmp_path / "cv")
    result = read_json(out / "result.json")
    row, = result["summaries"]
    assert (row["n_planned"], row["n_valid"], row["n_groups_planned"], row["n_groups_valid"]) == (27, 26, 9, 8)
    assert row["scores"]["mae"] is None
    subject = result["subjects"][-1]
    observations = validation_observations(out / result["observation_sets"][subject["observations"]]["file"])
    points = validation_points(observations, out / subject["table"]).set_index("sample_id")
    assert result["unit"] == "cm"
    assert points.loc["034", "observed"] == pytest.approx(frame.loc[34, "y"])
    assert float(points.loc["034", "predicted"]) == pytest.approx(frame.loc[34, "y"])
    assert not points.loc["035", "valid"] and points.loc["035", "invalid_reason"]
