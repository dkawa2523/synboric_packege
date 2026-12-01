from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import create_study, prepare_problem
from ml_platform_symbolic.data import digest, load_prepared, load_prepared_run, read_json, value_digest, write_json
from ml_platform_symbolic.stability import (
    compare_stability,
    prepare_stability,
    read_stability_result,
    run_stability_fit,
)


def problem(tmp_path, *, identity_columns=False, engines=("linear",)):
    x = np.arange(1, 13, dtype=float)
    frame = pd.DataFrame({"sample_id": [f"s{i}" for i in range(12)], "group": np.repeat(np.arange(6), 2),
                          "condition": ["edge", "routine"]*6, "x": x, "y": 2*x+1})
    table, split = tmp_path / "data.csv", tmp_path / "split.csv"
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train"]*6+["selection"]*4+["final"]*2).to_csv(split, index=False)
    metadata = write_json(tmp_path / "metadata.json", {"title": "Constructed deterministic linear observations for stability",
                                                       "observation_kind": "synthetic", "table_sha256": digest(table)})
    cfg = {"data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                     "source_metadata": str(metadata), "units": {"x": "1", "y": "1"}},
           "split": {"file": str(split), "group_column": "group"},
           "search": {"engines": list(engines), "seeds": [7]}, "requirements": {"max_nodes": 20}}
    if identity_columns:
        cfg["data"]["id_columns"] = ["sample_id", "group", "condition"]
    return prepare_problem(cfg, run_dir=tmp_path / "prepared")


def plan(**kwargs):
    return {"mode": "crossed", "unit": "group", "resample_seeds": [2, 3], "search_seeds": [7, 8], **kwargs}


@pytest.mark.parametrize("operation,extension", [("discover", "json"), ("fit", "yaml")])
def test_stability_children_keep_the_declared_selection_boundary(tmp_path, operation, extension):
    import json
    import subprocess
    import sys
    from decimal import Decimal

    from ml_platform_symbolic import freeze_discovery_comparison, prepare_discovery_task, run_task_discovery
    from ml_platform_symbolic.equation_evaluation import load_study

    refs = problem(tmp_path)
    bound = "7.00000000000000001"
    settings = plan(mode="search", resample_seeds=[0], search_seeds=[7], operation=operation,
                    study_plan={"regions": {"edge": {"x": ["ENDPOINT", 10]}}})
    if operation == "fit":
        source = create_study({"prepared_run": refs["run"], "sources": [{"manual": {
            "id": "line", "expression": "a*x", "parameters": {"a": {"value": 1, "trainable": True, "unit": "1"}}}}]},
            run_dir=tmp_path / "source-study")
        settings["fit"] = {"study": str(source), "ids": ["line@manual"]}
    path = tmp_path / f"stability.{extension}"
    if extension == "yaml":
        import yaml
        text = yaml.safe_dump(settings).replace("ENDPOINT", bound)
    else:
        text = json.dumps(settings).replace('"ENDPOINT"', bound)
    path.write_text(text, encoding="utf-8")
    cli = [sys.executable, "-m", "ml_platform_symbolic"]
    experiment = tmp_path / "experiment"
    subprocess.run([*cli, "stability-prepare", refs["run"], "--options", path, "--run-dir", experiment], check=True)
    manifest = read_json(experiment / "experiment.json", parse_float=Decimal)
    assert manifest["plan"]["study_plan"]["regions"]["edge"]["x"][0] == Decimal(bound)
    run, = manifest["runs"]
    prepared = experiment / run["prepared"]
    task = experiment / run["task"]
    assert read_json(prepared.parent / "study_plan.json", parse_float=Decimal)["regions"]["edge"]["x"][0] == Decimal(bound)
    if operation == "discover":
        prepare_discovery_task(prepared, run_dir=task)
        run_task_discovery(task, "linear", 7)
        freeze_discovery_comparison(task)
        studies = [task / "study"]
    else:
        subprocess.run([*cli, "stability-fit", experiment, "--id", run["run_id"]], check=True)
        studies = [task / "initial-study", task / "study"]
    for study in studies:
        context, _, rows, arrays = load_study(study)
        assert context["regions"]["edge"]["x"][0] == bound
        keep = np.isin(arrays["selection_ids"], ["s7", "s8", "s9"])
        assert list(arrays["selection_ids"][~keep]) == ["s6"]
        for i, row in enumerate(rows):
            metric = row["regions"]["edge"]
            assert metric["n_rows"] == 3
            errors = arrays[f"c{i}_selection_prediction"][keep] - arrays["selection_y"][keep]
            assert metric["rmse"] == pytest.approx(np.sqrt(np.mean(errors**2)))
    result_dir = compare_stability(experiment, run_dir=tmp_path / "result")
    experiment.rename(tmp_path / "detached-experiment")
    raw = read_json(result_dir / "result.json", parse_float=Decimal)
    assert raw["assumptions"]["plan"]["study_plan"]["regions"]["edge"]["x"][0] == Decimal(bound)
    saved = read_stability_result(result_dir)
    assert saved["assumptions"]["plan"]["study_plan"]["regions"]["edge"]["x"][0] == bound


def test_draws_keep_exact_selection_and_never_copy_final(tmp_path):
    refs = problem(tmp_path)
    directory = prepare_stability(refs, plan(study_plan={"data_kind": "Constructed deterministic observations; not equipment measurements",
                                                        "final_history": "known_exposed"}), run_dir=tmp_path / "experiment")
    manifest = read_json(directory / "experiment.json")
    assert len(manifest["runs"]) == 4
    snapshot = manifest["observation_context"]
    assert snapshot["source_metadata"]["observation_kind"] == "synthetic"
    assert snapshot["final_history"] == "known_exposed" and snapshot["final_exposure"]["same_data_exposed"]
    assert snapshot["available_rows"]["train"]["sample_ids"] == [f"s{i}" for i in range(6)]
    assert snapshot["available_rows"]["selection"]["sample_ids"] == [f"s{i}" for i in range(6, 10)]
    _, original = load_prepared_run(refs)
    original_selection = load_prepared(refs, original, "selection", include_source=True)
    observed, train_files = [], {}
    for run in manifest["runs"]:
        child_refs, child = load_prepared_run(directory / run["prepared"])
        assert "final" not in child_refs
        assert child_refs["selection"] == refs["selection"]
        assert not (Path(child_refs["run"]).parent / "final.npz").exists()
        for actual, expected in zip(load_prepared(child_refs, child, "selection", include_source=True), original_selection, strict=True):
            assert np.array_equal(actual, expected)
        parent = child["stability_parent"]
        draw = manifest["draws"][str(run["resample_seed"])]
        observed.append(draw["source_sample_ids"])
        train_files.setdefault(run["resample_seed"], set()).add(child_refs["train"])
        assert value_digest(draw) == parent["draw_sha256"]
        assert draw["sample_ids"] == load_prepared(child_refs, child, "train")[2].tolist()
        assert len(draw["source_sample_ids"]) == 6
        assert len(set(load_prepared(child_refs, child, "train")[2])) == 6
    assert observed[0] == observed[1]  # Same draw, independent search seed.
    assert all(len(files) == 1 for files in train_files.values())
    assert len(set().union(*train_files.values())) == 2
    # Different random seeds may legitimately draw the same finite multiset.
    assert {r["resample_seed"] for r in manifest["runs"]} == {2, 3}
    empty = compare_stability(directory, run_dir=tmp_path / "not-run")
    result = read_json(empty / "result.json")
    assert result["counts"] == {"scheduled": 4, "completed": 0, "valid": 0, "failed": 4}
    assert not result["final_accessed"]
    assert result["observation_context"] == snapshot and all("data_use" not in run for run in result["runs"])
    # A detached unexecuted experiment still explains its parent and all planned conditions.
    from ml_platform_symbolic import export_outputs
    from ml_platform_symbolic.reporting import load_report_view

    moved = tmp_path / "moved"
    moved.mkdir()
    Path(refs["run"]).parent.rename(moved / "prepared")
    directory = directory.rename(moved / "experiment")
    for name in ("data.csv", "split.csv", "metadata.json"):
        (tmp_path / name).rename(tmp_path / ("hidden-" + name))
    moved_result = compare_stability(directory, run_dir=tmp_path / "moved-result")
    assert read_stability_result(moved_result)["counts"] == result["counts"]
    assert read_stability_result(empty)["observation_context"] == snapshot
    view = load_report_view(empty)
    assert view["data_kind"] == snapshot["data_kind"] and view["observation_context"] == snapshot
    tables = {table["id"]: table for section in view["sections"] for table in section["tables"]}
    assert tables["observation_context_summary"]["rows"][0]["n_available_rows"] == 6
    conditions = next(table for table in tables.values() if table["id"].endswith("_repetition_conditions"))
    assert conditions["rows"][0]["resample_seeds"] == [2, 3] and conditions["rows"][0]["search_seeds"] == [7, 8]
    output = export_outputs(empty, output_dir=tmp_path / "detached-output", figures=False)
    assert (output / "report.html").is_file() and (output / "tables/observation_context_summary.csv").is_file()


def test_fixed_structure_refit_retains_training_binding(tmp_path):
    refs = problem(tmp_path)
    source = create_study({"prepared_run": refs["run"], "sources": [{"manual": {
        "id": "line", "expression": "a*x+b", "parameters": {
            "a": {"value": 0., "trainable": True, "unit": "1"},
            "b": {"value": 0., "trainable": True, "unit": "1"}}}}]}, run_dir=tmp_path / "source")
    experiment = prepare_stability(refs, plan(mode="resample", search_seeds=[7], operation="fit",
        fit={"study": str(source), "ids": ["line@manual"]},
        study_plan={"data_kind": "Constructed fixed-structure fit experiment", "final_history": "known_exposed",
                    "scoring": {"primary": "abs_error_p95"}}), run_dir=tmp_path / "experiment")
    manifest = read_json(experiment / "experiment.json")
    from ml_platform_symbolic.equation_evaluation.api import load_study

    assert manifest["fit_source"] == {"study_sha256": digest(source / "study.json"),
        "subjects": {record["id"]: value_digest(record)
                     for record in load_study(source)[1]}}
    # The same path and subject ID cannot silently turn into another fixed structure.
    replacement = create_study({"prepared_run": refs["run"], "sources": [{"manual": {
        "id": "line", "expression": "a*x*x+b", "parameters": {
            "a": {"value": 0., "trainable": True, "unit": "1"},
            "b": {"value": 0., "trainable": True, "unit": "1"}}}}]}, run_dir=tmp_path / "replacement")
    original = tmp_path / "source-original"
    source.rename(original)
    replacement.rename(source)
    with pytest.raises(ValueError, match="fixed-fit source Study changed"):
        run_stability_fit(experiment, manifest["runs"][0]["run_id"])
    assert not (experiment / manifest["runs"][0]["task"]).exists()
    source.rename(replacement)
    original.rename(source)
    for run in manifest["runs"]:
        run_stability_fit(experiment, run["run_id"])

    first = manifest["runs"][0]
    task = experiment / first["task"]
    study = task / "study"
    authentic = task / "authentic-study"
    study.rename(authentic)
    create_study({"prepared_run": str(experiment / first["prepared"]),
                  "sources": [{"manual": {"id": "unfitted", "expression": "x*x"}}]}, run_dir=study)
    rejected = read_stability_result(compare_stability(experiment, run_dir=tmp_path / "wrong-child"))
    assert rejected["counts"] == {"scheduled": 2, "completed": 1, "valid": 1, "failed": 1}
    failed = rejected["runs"][0]
    assert failed["status"] == "failed" and not failed["subjects"]
    assert "differs from its saved fitted subjects" in failed["reason"]
    study.rename(task / "wrong-study")
    authentic.rename(study)

    relocated = tmp_path / "relocated"
    relocated.mkdir()
    for name in ("prepared", "source", "experiment"):
        (tmp_path / name).rename(relocated / name)
    result_dir = compare_stability(relocated / "experiment", run_dir=tmp_path / "result")
    result = read_json(result_dir / "result.json")
    assert result["counts"]["completed"] == 2, result["runs"]
    assert all(s["selection"]["rmse"] < 1e-6 for r in result["runs"] for s in r["subjects"])
    assert all(s["fit_training_binding_preserved"] for r in result["runs"] for s in r["subjects"])
    assert read_stability_result(result_dir)["counts"] == result["counts"]
    assert read_stability_result(result_dir)["fit_source"] == manifest["fit_source"]
    from ml_platform_symbolic.reporting import load_report_view

    view = load_report_view(result_dir)
    assert view["scoring"]["primary"] == "abs_error_p95"
    [figure] = [item for item in view["plots"]["figures"] if item.get("detail_kind") == "recurrence"]
    assert figure["geometry"] == "category" and figure["bar_axis"] == "x"
    assert [row["x"] for row in figure["rows"]] == [family["n"] for family in result["families"]]
    assert all(row["denominator"] == result["counts"]["scheduled"] for row in figure["rows"])
    snapshot = result["observation_context"]
    for run in result["runs"]:
        actual = run["data_use"]
        assert actual["prepared_sha256"] == run["prepared_sha256"] != snapshot["prepared_sha256"]
        assert actual["train_draw_sha256"] == value_digest(result["draws"][str(run["resample_seed"])])
        assert actual["selection_sha256"] == result["source"]["selection_sha256"]
        assert actual["data_kind"] == "Constructed fixed-structure fit experiment" and actual["final_history"] == "known_exposed"
    import shutil

    changed = tmp_path / "changed-draw"
    shutil.copytree(result_dir, changed)
    payload = read_json(changed / "result.json")
    payload["draws"][str(payload["runs"][0]["resample_seed"])]["source_sample_ids"][0] = "outside-parent-Train"
    write_json(changed / "result.json", payload)
    inventory = read_json(changed / "manifest.json")
    inventory["files"]["result.json"] = digest(changed / "result.json")
    write_json(changed / "manifest.json", inventory)
    with pytest.raises(ValueError, match="frozen parent Train"):
        read_stability_result(changed)
    (result_dir / "result.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        read_stability_result(result_dir)


def test_declared_groups_cannot_silently_become_independent_rows(tmp_path):
    with pytest.raises(ValueError, match="groups must be resampled"):
        prepare_stability(problem(tmp_path), plan(unit="row"), run_dir=tmp_path / "bad")


def test_generated_draw_labels_do_not_collide_with_parent_observations(tmp_path):
    from ml_platform_symbolic.data import observation_index

    x = np.arange(1., 8.)
    frame = pd.DataFrame(dict(sample_id=["a", "b", "c", "draw0:c", "probe", "p", "q"], x=x, y=2*x,
                              group=["demo"]*3 + ["draw0:demo"]*2 + ["future"]*2))
    table, split = tmp_path / "observations.csv", tmp_path / "split.csv"
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train"]*3 + ["selection"]*2 + ["final"]*2).to_csv(split, index=False)
    refs = prepare_problem({"data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                                    "units": {"x": "1", "y": "1"}},
                            "split": {"file": str(split), "group_column": "group"},
                            "search": {"engines": ["linear"], "seeds": [7]}}, run_dir=tmp_path / "prepared")
    experiment = prepare_stability(refs, plan(mode="resample", resample_seeds=[0], search_seeds=[7]),
                                   run_dir=tmp_path / "experiment")
    saved = read_json(experiment / "experiment.json")
    [run] = saved["runs"]
    _, child = load_prepared_run(experiment / run["prepared"])
    index = observation_index(child)
    assert len(set(index["sample_id"])) == len(index["sample_id"]) == 5
    assert index["source_sample_id"].tolist() == frame.sample_id.iloc[:5].tolist()
    assert index["group"][-2:].tolist() == ["draw0:demo"]*2
    assert len(set(index["group"][:3])) == 1 and index["group"][0] != index["group"][-1]
    result = read_stability_result(compare_stability(experiment, run_dir=tmp_path / "result"))
    assert result["draws"]["0"]["sample_ids"] == index["sample_id"][:3].tolist()


def test_independent_risk_metadata_and_generated_draw_identities_reach_the_child_study(tmp_path):
    from ml_platform_symbolic.data import frozen_labels, observation_index
    from ml_platform_symbolic.equation_evaluation.api import load_study

    experiment = prepare_stability(problem(tmp_path, identity_columns=True),
        plan(mode="resample", resample_seeds=[2], search_seeds=[7],
             study_plan={"comparison_risk": {"aggregation": "equal_groups", "group_column": "condition"}}),
        run_dir=tmp_path / "experiment")
    manifest = read_json(experiment / "experiment.json")
    [run] = manifest["runs"]
    draw = manifest["draws"][str(run["resample_seed"])]
    prepared = experiment / run["prepared"]
    refs, child = load_prepared_run(prepared)
    index = observation_index(child)
    train_ids = load_prepared(refs, child, "train")[2].tolist()
    assert index["sample_id"][:len(train_ids)].tolist() == train_ids == draw["sample_ids"]
    assert index["group"][:len(train_ids)].tolist() == draw["groups"]
    assert len(set(train_ids)) == len(train_ids) and all(identifier.startswith("draw") for identifier in train_ids)
    assert set(frozen_labels(child, "condition")["label"]) == {"edge", "routine"}
    child_plan = read_json(prepared.parent / "study_plan.json")
    study = create_study({**child_plan, "prepared_run": str(prepared), "sources": [{"manual": {
        "id": "line", "expression": "2*x+1"}}]}, run_dir=experiment / run["task"] / "study")
    context, _, rows, _ = load_study(study)
    assert context["comparison_risk"]["group_column"] == "condition"
    assert rows[0]["metrics"]["selection"]["rmse"] == 0.
    assert rows[0]["metrics"]["selection"]["risk"]["n_groups"] == 2


def test_one_corrupt_child_retains_the_remaining_scheduled_experiment(tmp_path):
    experiment = prepare_stability(problem(tmp_path), plan(), run_dir=tmp_path / "experiment")
    runs = read_json(experiment / "experiment.json")["runs"]
    (experiment / runs[0]["prepared"]).write_text("{}", encoding="utf-8")
    result = read_json(compare_stability(experiment, run_dir=tmp_path / "result") / "result.json")
    assert len(result["runs"]) == len(runs)
    assert result["runs"][0]["status"] == "failed"
    assert "preparation is missing or changed" in result["runs"][0]["reason"]
    assert all(run["status"] == "not_run" for run in result["runs"][1:])


def test_foreign_preparation_with_identical_selection_is_rejected(tmp_path):
    import shutil

    refs = problem(tmp_path)
    experiment = prepare_stability(refs, plan(), run_dir=tmp_path / "experiment")
    first, second = read_json(experiment / "experiment.json")["runs"][:2]
    study = create_study({"prepared_run": str(experiment / first["prepared"]), "sources": [
        {"manual": {"id": "line", "expression": "2*x+1"}}]},
        run_dir=experiment / first["task"] / "study")
    shutil.copytree(study, experiment / second["task"] / "study")
    result = read_json(compare_stability(experiment, run_dir=tmp_path / "result") / "result.json")
    assert result["runs"][0]["status"] == "partial"  # No scheduled discovery summaries.
    assert result["runs"][1]["status"] == "failed"
    assert "scheduled preparation" in result["runs"][1]["reason"]
    assert result["runs"][1]["subjects"] == []


@pytest.mark.parametrize("fit", [
    {"study": "source", "ids": []}, {"study": "source", "ids": ["x", "x"]},
    {"study": "source", "ids": ["x"], "estimator": "unknown"},
    {"study": "source", "ids": ["x"], "options": []},
    {"study": "source", "ids": ["x"], "implicit_refit": True},
])
def test_incomplete_fixed_structure_plan_fails_before_scheduling(tmp_path, fit):
    with pytest.raises(ValueError, match="Stability|stability"):
        prepare_stability(problem(tmp_path), plan(operation="fit", fit=fit), run_dir=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def calibrated_problem(tmp_path, unit, *, target_role=None):
    """Prepare public observations using the ordinary frozen quantity boundary."""
    x = np.arange(1, 13, dtype=float)
    frame = pd.DataFrame({"sample_id": [f"c{i}" for i in range(12)],
                          "group": np.repeat(np.arange(6), 2), "x": x, "y": 2*x+1})
    table, split = tmp_path / "data.csv", tmp_path / "split.csv"
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train"]*6+["selection"]*4+["final"]*2).to_csv(split, index=False)
    data = {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
            "units": {"x": unit if target_role is None else "1", "y": unit}}
    if target_role is not None:
        data["coordinate_roles"] = {"y": target_role}
    return prepare_problem({"data": data, "split": {"file": str(split), "group_column": "group"},
                            "search": {"engines": ["linear"], "seeds": [7]}, "requirements": {"max_nodes": 30}},
                           run_dir=tmp_path / "prepared")


def completed_manual_stability(refs, tmp_path, manual):
    experiment = prepare_stability(refs, plan(mode="search", resample_seeds=[0], search_seeds=[7]),
                                   run_dir=tmp_path / "experiment")
    [run] = read_json(experiment / "experiment.json")["runs"]
    create_study({"prepared_run": str(experiment / run["prepared"]), "sources": [{"manual": manual}]},
                 run_dir=experiment / run["task"] / "study")
    return experiment


def test_public_stability_aggregation_keeps_representable_subnormal_maps(tmp_path, monkeypatch):
    from ml_platform_symbolic.units import ATOMS, ZERO, Unit

    scale = 1e-320
    monkeypatch.setitem(ATOMS, "stability_tiny", Unit(ZERO, scale_exact=scale))
    refs = calibrated_problem(tmp_path, "stability_tiny")
    experiment = completed_manual_stability(refs, tmp_path, {"id": "twice", "expression": "2*x"})
    # The analysis must use the saved unit definition, without a live registry.
    monkeypatch.delitem(ATOMS, "stability_tiny")
    with np.errstate(over="ignore"):
        assert not np.isfinite(np.divide(1., scale))
    result_dir = compare_stability(experiment, run_dir=tmp_path / "result")
    result = read_stability_result(result_dir)
    np.testing.assert_array_equal(result["selection"]["source_points"], [[7], [8], [9], [10]])
    np.testing.assert_array_equal(result["selection"]["observed"], [15, 17, 19, 21])
    subject = result["runs"][0]["subjects"][0]
    assert subject["selection_valid"] == [True]*4
    assert subject["selection_prediction"] == [14, 16, 18, 20]
    assert subject["selection_residual"] == [1]*4
    assert subject["selection"]["rmse"] == pytest.approx(1., rel=1e-3)
    assert subject["selection"]["mae"] == pytest.approx(1., rel=1e-3)
    assert 0 < subject["working_metrics"]["rmse"] < np.finfo(float).tiny
    assert result["counts"]["completed"] == 1


def test_reversed_affine_target_keeps_signed_residuals_and_positive_widths(tmp_path, monkeypatch):
    from ml_platform_symbolic.units import ATOMS, ZERO, Unit

    monkeypatch.setitem(ATOMS, "stability_reversed", Unit(ZERO, scale_exact=-2., offset_exact=100.))
    refs = calibrated_problem(tmp_path, "stability_reversed", target_role="value")
    # Public y=2*x maps to working y=100-4*x.  The observed public y is2*x+1.
    manual = {"id": "twice", "expression": "a*x+b", "parameters": {
        "a": {"value": -4., "trainable": False, "unit": "1", "coordinate_role": "difference"},
        "b": {"value": 100., "trainable": False, "unit": "1", "coordinate_role": "value"}}}
    experiment = completed_manual_stability(refs, tmp_path, manual)
    monkeypatch.delitem(ATOMS, "stability_reversed")
    result = read_stability_result(compare_stability(experiment, run_dir=tmp_path / "result"))
    subject = result["runs"][0]["subjects"][0]
    assert result["selection"]["observed"] == [15, 17, 19, 21]
    assert subject["selection_prediction"] == [14, 16, 18, 20]
    assert subject["selection_residual"] == [1]*4
    assert subject["working_metrics"]["rmse"] == 2.
    assert subject["selection"]["rmse"] == 1.
    assert subject["selection"]["mae"] == 1.
    assert subject["selection"]["abs_error_p95"] == 1.
    summary = subject["selection"]["residual_summary"]
    assert summary["bias"] == 1.
    assert all(item["value"] == 1. for item in summary["absolute_error_quantiles"])


def known_site_problem(tmp_path, *, grouped):
    sites = np.repeat(["site0", "site1", "site2", "site3"], 3)
    x = np.repeat([.1, .7, 1.3, 1.9], 3)
    frame = pd.DataFrame({"sample_id": [f"r{i}" for i in range(12)], "site": sites, "x": x, "y": 2*x+1})
    table, split = tmp_path / "data.csv", tmp_path / "split.csv"
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train"]*6+["selection"]*3+["final"]*3).to_csv(split, index=False)
    covariance = {sample: [[.01*(i+1)]] for i, sample in enumerate(frame.sample_id)}
    return prepare_problem({
        "data": {"local_path": str(table), "feature_columns": ["x"], "target_column": "y",
                 "units": {"x": "1", "y": "1"}, "id_columns": ["site"]},
        "split": {"file": str(split), **({"group_column": "site"} if grouped else {})},
        "search": {"engines": ["linear"], "seeds": [7]},
        "observation_model": {"target_meaning": "latent_relation_response",
                              "assumptions": "Independent Gaussian row errors and shared true inputs within each declared site",
                              "errors": {"kind": "gaussian_eiv", "columns": ["y"], "units": {"y": "1"},
                                         "covariance": {"kind": "known", "by_sample": covariance,
                                                        "replicate_site_column": "site"}}}},
        run_dir=tmp_path / "prepared")


def test_known_covariance_site_cannot_be_split_into_independent_bootstrap_rows(tmp_path):
    refs = known_site_problem(tmp_path, grouped=False)
    with pytest.raises(ValueError, match="independent groups must be resampled together"):
        prepare_stability(refs, plan(mode="resample", unit="row", resample_seeds=[0], search_seeds=[7]),
                          run_dir=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    # Search-only repeats do not resample or rename the measured rows/sites.
    unchanged = prepare_stability(refs, plan(mode="search", unit="row", resample_seeds=[0], search_seeds=[7]),
                                  run_dir=tmp_path / "unchanged")
    run = read_json(unchanged / "experiment.json")["runs"][0]
    child_refs, child = load_prepared_run(unchanged / run["prepared"])
    assert load_prepared(child_refs, child, "train")[2].tolist() == [f"r{i}" for i in range(6)]


def test_known_by_sample_covariance_remaps_draw_ids_and_preserves_whole_sites(tmp_path):
    from ml_platform_symbolic.data import frozen_labels, observation_cohort, observation_index

    refs = known_site_problem(tmp_path, grouped=True)
    _, parent = load_prepared_run(refs)
    parent_covariance = parent["config"]["observation_model"]["errors"]["covariance"]["by_sample"]
    parent_selection = load_prepared(refs, parent, "selection", include_source=True)
    experiment = prepare_stability(refs, plan(mode="resample", resample_seeds=[0], search_seeds=[7]),
                                   run_dir=tmp_path / "experiment")
    manifest = read_json(experiment / "experiment.json")
    [run] = manifest["runs"]
    draw = manifest["draws"][str(run["resample_seed"])]
    child_refs, child = load_prepared_run(experiment / run["prepared"])
    child_train = load_prepared(child_refs, child, "train")
    originals = draw["source_sample_ids"]
    occurrences = draw["occurrences"]
    assert len(child_train[2]) == 6 and len(set(child_train[2])) == 6
    assert len(set(originals)) == 3  # Seed0draws the same whole Train site twice.
    source_use = observation_cohort(child, "train")
    assert source_use["sample_ids"] == ["r3", "r4", "r5"] and source_use["groups"] == ["site1"]
    labels = frozen_labels(child, "site")
    sites = dict(zip(labels["sample_id"], labels["label"], strict=True))
    groups = observation_index(child)
    groups = dict(zip(groups["sample_id"], groups["group"], strict=True))
    child_covariance = child["config"]["observation_model"]["errors"]["covariance"]["by_sample"]
    expected_ids = set(child_train[2]) | set(parent_selection[2])
    assert set(child_covariance) == expected_ids
    for actual, original in zip(child_train[2], originals, strict=True):
        assert child_covariance[actual] == parent_covariance[original]
        assert sites[actual] == groups[actual]
    generated_groups = set()
    for occurrence in set(occurrences):
        source_ids = [original for original, draw in zip(originals, occurrences, strict=True) if draw == occurrence]
        assert set(source_ids) == {"r3", "r4", "r5"}
        [group] = {groups[actual] for actual, draw in zip(child_train[2], occurrences, strict=True) if draw == occurrence}
        generated_groups.add(group)
    assert len(generated_groups) == len(set(occurrences)) and not {"site1", "site2"} & generated_groups
    for actual, expected in zip(load_prepared(child_refs, child, "selection", include_source=True), parent_selection, strict=True):
        np.testing.assert_array_equal(actual, expected)
    for sample_id in parent_selection[2]:
        assert sites[sample_id] == "site2" and child_covariance[sample_id] == parent_covariance[sample_id]
    assert parent_covariance == load_prepared_run(refs)[1]["config"]["observation_model"]["errors"]["covariance"]["by_sample"]
