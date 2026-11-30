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
from ml_platform_symbolic.problem import load_problem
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


def set_source_metadata(cfg, path, **metadata):
    metadata.update(table_sha256=digest(cfg["data"]["local_path"]), split_sha256=digest(cfg["split"]["file"]))
    cfg["data"]["source_metadata"] = str(write_json(path, metadata))
    return path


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
    assert document["requirements"]["allowed_operators"] == resolved["search"]["operators"]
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
    metadata = set_source_metadata(cfg, tmp_path / "metadata.json", final_history="known_exposed")
    plan = {"problem": cfg, "sources": [{"manual": {"id": "given", "expression": "x"}}]}
    if declared is not None:
        plan["final_history"] = declared
    study = create_study(plan, run_dir=tmp_path / "study")
    context, _, _, _ = load_study(study)
    assert context["source_metadata"]["final_history"] == "known_exposed"
    assert context["final_exposure"]["same_data_exposed"]
    metadata.unlink()
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    audit = score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison)
    assert read_json(audit / "audit.json")["final_evidence_role"].startswith("post-selection audit")


def test_source_metadata_is_explicitly_bound_and_known_exposure_follows_copies(tmp_path):
    from ml_platform_symbolic import prepare_problem

    cfg, frame = problem(tmp_path)
    metadata = set_source_metadata(cfg, tmp_path / "metadata.json", final_history="known_exposed")
    unbound = deepcopy(cfg)
    del unbound["data"]["source_metadata"]
    plan = {"problem": unbound, "sources": [{"manual": {"id": "given", "expression": "x"}}]}
    unknown = create_study(plan, run_dir=tmp_path / "unbound")
    assert "source_metadata" not in load_study(unknown)[0]
    assert not load_study(unknown)[0]["final_exposure"]["same_data_exposed"]
    wrong = tmp_path / "wrong-table.csv"
    frame.assign(y=frame.y + 5).to_csv(wrong, index=False)
    mismatch = deepcopy(cfg)
    mismatch["data"]["local_path"] = str(wrong)
    with pytest.raises(ValueError, match="metadata must match"):
        prepare_problem(mismatch, run_dir=tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()

    prepare_problem(cfg, run_dir=tmp_path / "declared")
    metadata.unlink()
    copy = tmp_path / "copied-table.csv"
    copy.write_bytes(Path(cfg["data"]["local_path"]).read_bytes())
    unbound["data"]["local_path"] = str(copy)
    later = create_study({**plan, "final_history": "declared_unseen"}, run_dir=tmp_path / "later")
    exposure = load_study(later)[0]["final_exposure"]
    assert exposure["same_data_exposed"] and exposure["status"].startswith("known prior")
    assert any(event["state"] == "declared_known_exposed" for event in exposure["evidence"])


def test_declared_exposure_follows_the_observations_instead_of_the_csv_path(tmp_path):
    cfg, frame = problem(tmp_path)
    cfg["data"]["observation_identity"] = {"namespace": "acquisition-1"}
    plan = {"problem": cfg, "sources": [{"manual": {"id": "given", "expression": "x"}}]}
    create_study({**plan, "final_history": "known_exposed"}, run_dir=tmp_path / "known")

    source = Path(cfg["data"]["local_path"])
    same = tmp_path / "duplicate.csv"
    same.write_bytes(source.read_bytes())
    cfg["data"]["local_path"] = str(same)
    repeat = create_study({**plan, "final_history": "declared_unseen"}, run_dir=tmp_path / "repeat")
    assert load_study(repeat)[0]["final_exposure"]["same_data_exposed"]
    cfg["data"]["observation_identity"]["namespace"] = "renamed acquisition declaration"
    redeclared = create_study({**plan, "final_history": "declared_unseen"}, run_dir=tmp_path / "redeclared")
    exposure = load_study(redeclared)[0]["final_exposure"]
    assert not exposure["same_data_exposed"]
    assert any(event.get("measurement_history_unresolved") for event in exposure["evidence"])

    frame.assign(x=frame.x + .02, y=frame.y + .04).to_csv(source, index=False)
    cfg["data"].update(local_path=str(source), observation_identity={"namespace": "acquisition-2"})
    independent = create_study({**plan, "final_history": "declared_unseen"}, run_dir=tmp_path / "independent")
    assert not load_study(independent)[0]["final_exposure"]["same_data_exposed"]


def test_source_bytes_with_conflicting_observation_meanings_are_unresolved(tmp_path, monkeypatch):
    from ml_platform_symbolic import selection
    from ml_platform_symbolic.selection import EXTERNAL_EXPOSED, EXTERNAL_HOLDOUT, load_audit

    cfg, _ = problem(tmp_path)
    cfg["data"]["units"] = {"x": "m", "y": "m"}
    study = create_study({"problem": cfg, "sources": [{"manual": {"id": "given", "expression": "x"}}]},
                         run_dir=tmp_path / "study")
    compare = compare_equations(study, run_dir=tmp_path / "compare")
    choice = choose_hypothesis(compare, run_dir=tmp_path / "choice",
                               candidate_id="given@manual", reason="Fixed identity")

    def audit(name, unit, values, namespace):
        table = tmp_path / f"{name}.csv"
        pd.DataFrame({"sample_id": ["external-1", "external-2"], "x": values, "y": values}).to_csv(table, index=False)
        request = write_json(tmp_path / f"{name}.json", {
            "table": table.name, "source": namespace, "units": {"x": unit, "y": unit},
            "history": "declared_unseen", "observation_identity": {"namespace": namespace},
        })
        return load_audit(audit_hypotheses(study, choice, run_dir=tmp_path / f"audit-{name}", external=request))[0]

    preflight = selection.external_audit_inputs

    def replace_after_preflight(external, *args, **kwargs):
        inputs = preflight(external, *args, **kwargs)
        replacement = tmp_path / "updated.csv"
        replacement.write_text("sample_id,x,y\nexternal-1,0.1,31\nexternal-2,0.2,32\n", encoding="utf-8")
        replacement.replace(external["table"])
        return inputs

    with monkeypatch.context() as patch:
        patch.setattr(selection, "external_audit_inputs", replace_after_preflight)
        first = audit("metres", "m", [.1, .2], "first acquisition")
    conflict = audit("centimetres", "cm", [.1, .2], "second acquisition")
    reissued = audit("reissue", "cm", [10, 20], "first acquisition")
    assert first["final_evidence_role"] == EXTERNAL_HOLDOUT
    assert first["results"][0]["target_metrics"]["rmse"] == 0
    assert reissued["final_evidence_role"] == EXTERNAL_EXPOSED
    assert conflict["final_evidence_role"] == "External observation audit; relevant observation history or site applicability unresolved"
    a, b, c = (item["observation_use"][0] for item in (first, conflict, reissued))
    assert a["data_sha256"] == b["data_sha256"]
    assert a["source_scope_sha256"] != b["source_scope_sha256"]
    assert a["collection_sha256"] == c["collection_sha256"] != b["collection_sha256"]
    [prior] = conflict["exposure"]["prior_use"]
    assert prior["measurement_history_unresolved"] and not prior["overlapping_rows"]


def test_reordered_source_fingerprint_retains_the_unit_definition(tmp_path):
    from ml_platform_symbolic.data import load_prepared_run

    cfg, frame = problem(tmp_path)
    cfg["data"]["units"] = {"x": "labScale", "y": "labScale"}
    plan = {"problem": cfg, "sources": [{"manual": {"id": "given", "expression": "x"}}]}

    def study(factor, history, observations):
        table = tmp_path / f"table-{factor}.csv"
        observations.to_csv(table, index=False)
        cfg["data"].update(local_path=str(table), unit_definitions=[{
            "id": "lab:scale", "symbols": ["labScale"], "reference": "m",
            "multiplier": str(factor), "source": "Laboratory coordinate",
        }])
        return load_study(create_study({**plan, "final_history": history}, run_dir=tmp_path / f"study-{factor}"))[0]

    first = study(2, "known_exposed", frame)
    later = study(3, "declared_unseen", frame.iloc[::-1])
    assert first["final_exposure"]["same_data_exposed"]
    assert not later["final_exposure"]["same_data_exposed"]
    _, a = load_prepared_run(first["prepared"])
    _, b = load_prepared_run(later["prepared"])
    assert a["data_sha256"] != b["data_sha256"]
    assert a["observation_source_scope_sha256"] != b["observation_source_scope_sha256"]
    assert a["observation_collection_sha256"] != b["observation_collection_sha256"]


@pytest.mark.parametrize("deferred", [False, True])
def test_prepared_final_recognizes_previously_audited_measurements_after_opening(tmp_path, deferred):
    from ml_platform_symbolic.selection import EXTERNAL_HOLDOUT, FINAL_AUDIT, load_audit

    cfg, frame = problem(tmp_path)
    cfg["data"]["units"] = {"x": "m", "y": "m"}
    sources = [{"manual": {"id": "given", "expression": "x"}}]
    plan = {"problem": cfg, "sources": sources, "final_history": "declared_unseen"}

    def frozen_choice(study, prefix):
        comparison = compare_equations(study, run_dir=tmp_path / (prefix + "-comparison"))
        return choose_hypothesis(comparison, run_dir=tmp_path / (prefix + "-choice"),
                                 candidate_id="given@manual", reason="Fixed identity predictor")

    original = create_study(plan, run_dir=tmp_path / "original")
    external = tmp_path / "external.csv"
    new_rows = pd.DataFrame({"sample_id": ["new-a", "new-b"], "x": [.35, .7], "y": [.35, .7]})
    (new_rows.assign(x=100 * new_rows.x, y=100 * new_rows.y)).to_csv(external, index=False)
    request = write_json(tmp_path / "external.json", {"table": external.name, "source": "Two new measurements",
                         "units": {"x": "cm", "y": "cm"}, "history": "declared_unseen"})
    original_audit, _ = load_audit(audit_hypotheses(original, frozen_choice(original, "original"),
                                                  run_dir=tmp_path / "external-audit", external=request))
    assert original_audit["final_evidence_role"] == EXTERNAL_HOLDOUT

    copied = tmp_path / "other-source.csv"
    split = tmp_path / "other-split.csv"
    known = frame.loc[:47, ["sample_id", "x", "y"]]
    rows = pd.concat([known, new_rows.assign(y="") if deferred else new_rows], ignore_index=True)
    rows.to_csv(copied, index=False)
    rows[["sample_id"]].assign(partition=["train"] * 36 + ["selection"] * 12 + ["final"] * 2).to_csv(split, index=False)
    cfg["data"]["local_path"] = str(copied)
    cfg["split"].update(file=str(split), final_labels="deferred" if deferred else "present")
    release = tmp_path / "released.csv" if deferred else None
    if release is not None:
        new_rows[["sample_id", "y"]].to_csv(release, index=False)
    prepared = create_study(plan, run_dir=tmp_path / "other-study")
    assert not load_study(prepared)[0]["final_exposure"]["same_data_exposed"]
    final, _ = load_audit(audit_hypotheses(prepared, frozen_choice(prepared, "other"),
                                         run_dir=tmp_path / "final-audit", final_labels=release))
    assert final["final_evidence_role"] == FINAL_AUDIT
    assert final["results"][0]["target_metrics"]["rmse"] == 0.0
    assert final["observation_use"][0]["collection_sha256"] == original_audit["observation_use"][0]["collection_sha256"]
    assert any(item["partition"] == "external" and item["overlapping_rows"] == 2 for item in final["exposure"]["prior_use"])
    assert final["exposure"]["prior_exposure"]["same_data_exposed"]


@pytest.mark.parametrize("published,working,role,train,limits,scale,tolerance,unit_values", [
    ("cm", "m", None, [5, 10, 15, 20], [25, 35], .01, .15, [("m", [.25, .35]), ("cm", [25, 35])]),
    ("degC", "K", "value", [-3, -2, -1, 0], [0, 100], 1, 50, [("degC", [0, 100]), ("degF", [32, 212])]),
    ("L", "m**3", None, [.05, .1, .15, .2], [.25, .35], .001, .00015, [("L", [.25, .35]), ("dm**3", [.25, .35])]),
    ("MeV", "J", None, [.05, .1, .15, .2], [.25, .35], 1.602176634e-13, 2.4e-14,
     [("MeV", [.25, .35]), ("keV", [250, 350])]),
    ("arcmin", "rad", "value", [3, 5, 7, 9], [13, 17], np.pi / 10800, .002,
     [("arcmin", [13, 17]), ("arcsec", [780, 1020])]),
])
def test_external_audit_units_preserve_inclusive_bounds_and_observation_use(
    tmp_path, published, working, role, train, limits, scale, tolerance, unit_values,
):
    from ml_platform_symbolic import prepare_problem, run_discovery
    from ml_platform_symbolic.selection import EXTERNAL_EXPOSED, EXTERNAL_HOLDOUT, load_audit

    source, split = tmp_path / "table.csv", tmp_path / "split.csv"
    points = train + train[:2] + limits
    rows = pd.DataFrame({"sample_id": [f"r{i}" for i in range(8)], "x": points, "y": points})
    rows.to_csv(source, index=False)
    rows[["sample_id"]].assign(partition=["train"] * 4 + ["selection"] * 2 + ["final"] * 2).to_csv(split, index=False)
    problem = {"data": {"local_path": str(source), "feature_columns": ["x"], "target_column": "y",
                         "units": dict.fromkeys(("x", "y"), published), "domain": {"x": [min(train), limits[1]]},
                         "coordinate_roles": dict.fromkeys(("x", "y"), role) if role else {}},
               "split": {"file": str(split)}, "search": {"engines": ["mean"], "seeds": [7]}}
    prepared = prepare_problem(problem, run_dir=tmp_path / "prepared")
    baseline = run_discovery(prepared, "mean", 7, tmp_path / "mean")
    study = create_study({"prepared_run": prepared["run"], "purpose": "local_prediction",
                          "sources": [{"discovery": str(baseline["summary"])},
                                      {"manual": {"id": "exact", "expression": "x"}}],
                          "regions": {"window": {"x": limits}},
                          "prediction_comparison": {"reference": {"engine": "mean", "seed": 7}, "region": "window",
                                                    "minimum_rmse_improvement": {"value": tolerance, "unit": working}}},
                         run_dir=tmp_path / "study")
    comparison = compare_equations(study, by_method=True, run_dir=tmp_path / "comparison")
    decision = choose_hypothesis(comparison, candidate_id="exact@manual", reason="Frozen predictor and baseline",
                                 run_dir=tmp_path / "choice")

    def audit(unit, values, name):
        table = tmp_path / f"{name}.csv"
        source = pd.DataFrame({"sample_id": ["inside", "edge"], "x": values, "y": values})
        (source.iloc[::-1] if name == "table-1" else source).to_csv(table, index=False)
        request = write_json(tmp_path / f"{name}.json", {"table": table.name, "source": "Reissued physical readings",
                             "units": dict.fromkeys(("x", "y"), unit), "history": "declared_unseen"})
        path = audit_hypotheses(study, decision, run_dir=tmp_path / f"audit-{name}", external=request)
        saved, _ = load_audit(path)
        [criterion] = [row for row in saved["prediction_comparison"]["results"] if row["id"] == "exact@manual"]
        with np.load(path / "predictions.npz") as arrays:
            membership = arrays["prediction_comparison_region"].tolist()
        return saved, criterion, membership

    first, second = [audit(unit, values, f"table-{index}") for index, (unit, values) in enumerate(unit_values)]
    assert first[0]["final_evidence_role"] == EXTERNAL_HOLDOUT
    assert second[0]["final_evidence_role"] == EXTERNAL_EXPOSED
    assert first[0]["observation_use"][0]["collection_sha256"] == second[0]["observation_use"][0]["collection_sha256"]
    assert first[1:] == second[1:]
    assert second[1]["status"] == "threshold_met" and second[2] == [True, True]
    independent_improvement = scale * np.mean((np.asarray(limits) - np.mean(train)) ** 2) ** .5
    assert second[1]["rmse_improvement"] == pytest.approx(independent_improvement, rel=1e-7)
    if working == "m":
        changed, criterion, membership = audit("cm", [25, np.nextafter(35., np.inf)], "changed")
        assert changed["final_evidence_role"] == EXTERNAL_HOLDOUT
        assert criterion["status"] == "threshold_not_met" and membership == [True, False]
    if published == "arcmin":
        changed, criterion, membership = audit("arcsec", [780, "1020.00000000000000000000001"], "changed-angle")
        assert changed["final_evidence_role"] == EXTERNAL_HOLDOUT
        assert changed["observation_use"][0]["collection_sha256"] != first[0]["observation_use"][0]["collection_sha256"]
        assert changed["exposure"]["prior_use"] == []
        assert (criterion, membership) == first[1:]


def test_site_history_follows_physical_sites_when_table_columns_change(tmp_path):
    cfg, frame = problem(tmp_path, grouped=True)
    cfg["data"]["observation_identity"] = {"namespace": "experiment", "site": "fixture-site", "group": "batch"}
    cfg["observation_model"] = {"target_meaning": "observed_response", "replicate_site_column": "site"}
    frame = frame.assign(site="location-" + frame.group)
    frame.to_csv(cfg["data"]["local_path"], index=False)
    plan = {"problem": cfg, "sources": [{"manual": {"id": "given", "expression": "x"}}]}
    create_study({**plan, "final_history": "known_exposed"}, run_dir=tmp_path / "known-sites")

    aliases = frame.rename(columns={"site": "position"}).assign(
        sample_id="new-" + frame.sample_id, group="new-" + frame.group, y=frame.y + .001)
    aliases.to_csv(tmp_path / "followup.csv", index=False)
    aliases[["sample_id"]].assign(partition=["train"] * 36 + ["selection"] * 12 + ["final"] * 12).to_csv(
        tmp_path / "followup-split.csv", index=False)
    cfg["data"]["local_path"] = str(tmp_path / "followup.csv")
    cfg["split"]["file"] = str(tmp_path / "followup-split.csv")
    cfg["observation_model"]["replicate_site_column"] = "position"
    repeat = create_study({**plan, "final_history": "declared_unseen"}, run_dir=tmp_path / "followup")
    exposure = load_study(repeat)[0]["final_exposure"]
    [previous] = exposure["evidence"]
    assert exposure["same_data_exposed"] and previous["state"] == "declared_known_exposed"
    assert previous["overlapping_rows"] == previous["overlapping_groups"] == 0
    assert previous["overlapping_sites"] == 4 and previous["same_observed_target"]

    cfg["data"]["observation_identity"]["target"] = "another measurement"
    other_target = create_study({**plan, "final_history": "declared_unseen"}, run_dir=tmp_path / "other-target")
    [previous] = load_study(other_target)[0]["final_exposure"]["evidence"]
    assert previous["overlapping_sites"] == 4 and not previous["same_observed_target"]

    cfg["data"]["observation_identity"]["namespace"] = "separate experiment"
    independent = create_study({**plan, "final_history": "declared_unseen"}, run_dir=tmp_path / "independent")
    assert not load_study(independent)[0]["final_exposure"]["same_data_exposed"]


@pytest.mark.parametrize("source_history", ["known_exposed", "unknown"])
def test_same_data_discovery_import_preserves_only_known_source_exposure(tmp_path, source_history):
    import shutil

    from ml_platform_symbolic import score_representatives
    from ml_platform_symbolic.data import prepare
    from ml_platform_symbolic.engines.runner import run_discovery

    cfg, _ = problem(tmp_path)
    cfg["search"]["engines"] = ["mean"]
    set_source_metadata(cfg, tmp_path / "metadata.json", final_history=source_history, unrelated="not copied")
    native = prepare(resolve_public_config(cfg), tmp_path / "native/prepare")
    discovery = run_discovery(native, "mean", 42, tmp_path / "native/discover")
    fresh_raw = tmp_path / "fresh-raw"
    fresh_raw.mkdir()
    copied = deepcopy(cfg)
    del copied["data"]["source_metadata"]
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
    inherited = records[0]["origin"]["observation_use"]
    assert any(item.get("state") == "declared_known_exposed" for item in inherited) == known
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
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    audit_dir = score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison)
    audit = read_json(audit_dir / "audit.json")
    [row] = audit["results"]
    assert row["prediction_support"]["established"] is True
    assert row["strata_prediction_support"]["reference"]["established"] is True
    assert row["strata_prediction_support"]["changed_condition"]["established"] is False
    assert row["strata"]["changed_condition"]["rmse"] == pytest.approx(0.2)
    assert audit["final_evidence_role"] == "holdout under explicit user declaration"


def test_pending_final_claim_cannot_be_reported_as_first_exposure(tmp_path):
    from ml_platform_symbolic import compare_equations, export_outputs, score_representatives
    from ml_platform_symbolic.data import load_prepared_run, observation_access, observation_cohort
    from ml_platform_symbolic.reporting import load_report_view

    cfg, _ = problem(tmp_path)
    study = create_study({"problem": cfg, "sources": [{"manual": {"id": "given", "expression": "x"}}],
                          "final_history": "declared_unseen"}, run_dir=tmp_path / "study")
    context, _, _, _ = load_study(study)
    comparison = compare_equations(study, run_dir=tmp_path / "compare", by_method=True)
    _, provenance = load_prepared_run(context["prepared"])
    reservation = observation_access(observation_cohort(provenance, "final"), reserve=True)
    audit = score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison)
    assert read_json(audit / "audit.json")["final_evidence_role"].startswith("post-selection audit")
    output = export_outputs(comparison, output_dir=tmp_path / "output", audit_dir=audit, figures=False)
    exposure = load_report_view(output)["exposure"]["audit_at_execution"]
    assert not exposure["prior_exposure"]["same_data_exposed"]
    assert exposure["prior_exposure"]["status"] == "possible prior observation exposure; use was reserved"
    assert any(event.get("access_id") == reservation["reservation"] and event["state"] == "reserved"
               for event in exposure["prior_exposure"]["evidence"])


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
    set_source_metadata(cfg, tmp_path / "metadata.json", final_history="known_exposed")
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
        assert any(item.get("state") == "declared_known_exposed" for item in frozen_origin["observation_use"])
        assert record["origin"] == {
            **frozen_origin,
            "bundle": str(package / received["manifest"]["subjects"][engine]["file"]),
            "metadata": {**frozen_origin.get("metadata", {}), **received["predictions"][engine].metadata},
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
    assert explicit_result["pair_scope"]["pairs"] == [["point0@manual", "point23@manual"]]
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
