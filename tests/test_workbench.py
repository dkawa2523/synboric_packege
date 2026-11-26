from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import fit_hypotheses, render_report
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.equation_comparison import compare_equations
from ml_platform_symbolic.equation_evaluation import create_study, load_study
from ml_platform_symbolic.expressions import evaluate, inspect_equation, parse_expression
from ml_platform_symbolic.fitting import fit_coefficients
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction
from ml_platform_symbolic.selection import choose_hypothesis, finalize_hypothesis
from ml_platform_symbolic.units import canonical_unit


def plan(config):
    return {
        "problem": config,
        "purpose": "local_prediction",
        "engineering_tolerance": {"value": 0.01, "unit": canonical_unit(config["data"]["units"][config["data"]["target_column"]])},
        "sources": [
            {
                "manual": {
                    "id": "quadratic",
                    "expression": "a*x*x+b",
                    "parameters": {
                        "a": {"value": 2.0, "trainable": True, "bounds": [0, 5], "unit": "1"},
                        "b": {"value": 1.0, "trainable": True, "bounds": [-5, 5], "unit": "1"},
                    },
                }
            },
            {"manual": {"id": "linear", "expression": "2*x+1"}},
        ],
    }


def test_manual_study_compare_choose_finalize(synthetic_problem, tmp_path):
    native_input = plan(synthetic_problem)
    original = deepcopy(native_input)
    study = create_study(native_input, run_dir=tmp_path / "study")
    assert native_input == original
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=["quadratic@manual", "linear@manual"])
    info = read_json(comparison / "comparison.json")
    assert len(info["pairs"]) == 1
    assert info["pairs"][0]["prediction_rms_difference"] > 1
    assert not (study / "decision.json").exists()
    choice = choose_hypothesis(
        comparison,
        run_dir=tmp_path / "choice",
        candidate_id="quadratic@manual",
        reason="The declared formula meets the predeclared local prediction tolerance",
    )
    result = finalize_hypothesis(study, choice, run_dir=tmp_path / "final")
    model = load_prediction(result.artifacts["model_bundle"])
    frame = pd.read_csv(synthetic_problem["data"]["local_path"])
    np.testing.assert_allclose(model.predict(frame), frame.y)


def test_missing_support_defers_valid_equation(synthetic_problem, tmp_path):
    config = plan(synthetic_problem)
    config["required_analyses"] = ["interval"]
    study = create_study(config, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=["quadratic@manual", "linear@manual"])
    choice = choose_hypothesis(
        comparison,
        run_dir=tmp_path / "choice",
        candidate_id="quadratic@manual",
        reason="Keep the valid equation while evidence is not yet computed",
    )
    decision = read_json(choice / "decision.json")
    assert decision["status"] == "defer"
    assert read_json(comparison / "comparison.json")["candidates"][0]["eligible"]
    with pytest.raises(ValueError, match="adopted"):
        finalize_hypothesis(study, choice, run_dir=tmp_path / "final")


def test_final_exposure_is_shared_by_studies_of_one_prepared_context(synthetic_problem, tmp_path):
    config = plan(synthetic_problem)
    config["final_history"] = "declared_unseen"
    first = create_study(config, run_dir=tmp_path / "first")
    context = load_study(first)[0]
    prepared = context["prepared"]["run"]
    # Both studies exist before the first Final access, so finalization must re-read
    # the common authority, rather than trust either study's frozen history alone.
    second = create_study(
        {
            "prepared_run": prepared,
            "sources": config["sources"],
            "engineering_tolerance": {"value": 0.01, "unit": "1"},
            "final_history": "declared_unseen",
        },
        run_dir=tmp_path / "second",
    )
    choices = []
    for index, study in enumerate((first, second)):
        comparison = compare_equations(study, run_dir=tmp_path / f"comparison{index}", pair_ids=["quadratic@manual", "linear@manual"])
        choices.append(choose_hypothesis(
            comparison,
            run_dir=tmp_path / f"choice{index}",
            candidate_id="quadratic@manual",
            reason="Local prediction under the frozen tolerance",
        ))
    for index, (study, choice) in enumerate(zip((first, second), choices, strict=True)):
        result = finalize_hypothesis(study, choice, run_dir=tmp_path / f"final{index}")
        role = load_prediction(result.artifacts["model_bundle"]).metadata["final_evidence_role"]
        assert role.startswith("holdout" if index == 0 else "post-selection audit")
    third = create_study(
        {"prepared_run": prepared, "sources": config["sources"], "final_history": "declared_unseen"},
        run_dir=tmp_path / "third",
    )
    assert load_study(third)[0]["final_exposure"]["same_data_exposed"]


def test_domain_hole_is_not_simplified_or_dropped(synthetic_problem, tmp_path):
    config = plan(synthetic_problem)
    config["problem"]["data"]["domain"] = {"x": [0.2, 3]}
    config["sources"] = [
        {"manual": {"id": "hole", "expression": "(x*x-1)/(x-1)"}},
        {"manual": {"id": "line", "expression": "x+1"}},
    ]
    study = create_study(config, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=["hole@manual", "line@manual"])
    result = read_json(comparison / "comparison.json")
    assert result["pairs"][0]["equivalence"] == "domain counterexample"
    assert result["pairs"][0]["counterexample_X"] == [1.0]
    assert not result["candidates"][0]["eligible"]


def test_post_final_choice_defers_until_new_independent_calibration_and_keeps_its_history(synthetic_problem, tmp_path):
    from pathlib import Path

    from ml_platform_symbolic import (
        assess_prediction_use,
        audit_hypotheses,
        calibrate_prediction,
        export_result,
        load_result,
    )
    from ml_platform_symbolic.reporting import load_report_view

    cfg = deepcopy(synthetic_problem)
    frame = pd.read_csv(cfg["data"]["local_path"])
    frame.loc[48:, "y"] += 1  # A changed Final condition, invisible to Selection.
    frame.to_csv(cfg["data"]["local_path"], index=False)
    study = create_study({
        "problem": cfg, "purpose": "local_prediction", "final_history": "declared_unseen",
        "engineering_tolerance": {"value": 2, "unit": canonical_unit(cfg["data"]["units"][cfg["data"]["target_column"]])},
        "sources": [{"manual": {"id": "a", "expression": "2*x*x+1"}},
                    {"manual": {"id": "b", "expression": "2*x*x+2"}}],
    }, run_dir=tmp_path / "study")
    context = load_study(study)[0]
    original_study = (study / "study.json").read_bytes()
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=["a@manual", "b@manual"])
    first = choose_hypothesis(
        comparison, run_dir=tmp_path / "first", candidate_id="a@manual",
        reason="A is exact on Selection; freeze before Final", audit_ids=["a@manual", "b@manual"],
    )
    assert not read_json(first / "decision.json")["final_exposure_at_choice"]["same_data_exposed"]
    audit = audit_hypotheses(study, first, run_dir=tmp_path / "audit")
    scored = {row["id"]: row["target_metrics"]["rmse"] for row in read_json(audit / "audit.json")["results"]}
    assert scored["a@manual"] == pytest.approx(1)
    assert scored["b@manual"] < 1e-12
    marker = Path(context["prepared"]["run"]).parent.parent / "final_access.json"
    first_claim = marker.read_bytes()
    revised = choose_hypothesis(
        comparison, run_dir=tmp_path / "revised", candidate_id="b@manual",
        reason="After observing Final, explore the alternative B",
    )
    revised_decision = read_json(revised / "decision.json")
    assert revised_decision["status"] == "defer"
    assert revised_decision["final_exposure_at_choice"]["same_data_exposed"]
    assert any("Final was exposed after" in reason for reason in revised_decision["missing_support"])
    assert "Exploratory" in revised_decision["use_scope"]
    assert marker.read_bytes() == first_claim
    assert (study / "study.json").read_bytes() == original_study
    with pytest.raises(ValueError, match="adopted"):
        finalize_hypothesis(study, revised, run_dir=tmp_path / "premature-revised")

    policy = dict(alpha=.2, exchangeability="exchangeable_groups", group_column="group",
                  observation_model="Separate independent calibration groups for the now frozen B",
                  max_width=.1, unit="1")
    pending = choose_hypothesis(
        comparison, run_dir=tmp_path / "pending", candidate_id="b@manual",
        reason="Freeze B before collecting independent calibration", calibration_plan=policy,
    )
    assert read_json(pending / "decision.json")["status"] == "frozen_prediction"
    with pytest.raises(ValueError, match="adopted"):
        finalize_hypothesis(study, pending, run_dir=tmp_path / "premature-calibration")
    x = np.linspace(.5, 1.8, 30)
    calibration = tmp_path / "calibration.csv"
    pd.DataFrame({"sample_id": [f"cal-{i}" for i in range(len(x))],
                  "group": [f"cal-group-{i // 3}" for i in range(len(x))],
                  "x": x, "y": 2*x*x+2+.02}).to_csv(calibration, index=False)
    interval = calibrate_prediction(
        study, pending, calibration, run_dir=tmp_path / "interval",
        **{key: policy[key] for key in ("alpha", "exchangeability", "group_column", "observation_model")},
    )
    use = assess_prediction_use(pending, interval, run_dir=tmp_path / "use")
    decision = read_json(use / "decision.json")
    assert decision["status"] == "adopt"
    assert decision["final_exposure_at_choice"] == revised_decision["final_exposure_at_choice"]
    assert "Exploratory" in decision["use_scope"] and "does not preserve nominal coverage" in decision["use_scope"]
    result = finalize_hypothesis(study, use, run_dir=tmp_path / "finalized")
    model = load_prediction(result.artifacts["model_bundle"])
    assert model.metadata["decision"] == decision
    assert model.metadata["final_evidence_role"].startswith("post-selection audit")
    probes = pd.DataFrame({"x": [.5, 1., 1.5]})
    np.testing.assert_array_equal(model.predict(probes), 2*probes.x.to_numpy()**2+2)
    final_dir = result.artifacts["result_summary"].parent
    view = load_report_view(comparison, decision_dir=use, audit_dir=final_dir)
    assert view["decision"] == decision
    assert "unchanged" not in view["audit"]["label"]
    assert "No reselection" not in view["audit"]["rows"]["b@manual"]["prediction_support"]["scope"]
    assert not view["exposure"]["selection_snapshot"]["same_data_exposed"]
    assert view["exposure"]["current_access_record"]
    package = export_result(
        comparison, run_dir=tmp_path / "handoff", decision_dir=use, audit_dir=final_dir,
        subjects={"chosen": "b@manual"}, prediction_interval=interval,
    )
    detached = load_result(package)
    assert detached["view"]["decision"] == decision
    assert detached["predictions"]["chosen"].metadata["decision"]["final_exposure_at_choice"]["same_data_exposed"]
    np.testing.assert_array_equal(detached["predictions"]["chosen"].predict(probes), model.predict(probes))


@pytest.mark.parametrize("evaluation_mode", ["holdout", "exploratory"])
def test_declared_prior_exposure_keeps_scoped_use_without_a_blanket_adoption_ban(synthetic_problem, tmp_path, evaluation_mode):
    cfg = deepcopy(synthetic_problem)
    cfg["evaluation"] = {"mode": evaluation_mode}
    if evaluation_mode == "exploratory":
        split = pd.read_csv(cfg["split"]["file"])
        split.loc[split.partition == "final", "partition"] = "selection"
        split.to_csv(cfg["split"]["file"], index=False)
    study = create_study({
        "problem": cfg, "purpose": "local_prediction", "final_history": "known_exposed",
        "engineering_tolerance": {"value": .01, "unit": canonical_unit(cfg["data"]["units"][cfg["data"]["target_column"]])},
        "sources": [{"manual": {"id": "given", "expression": "2*x*x+1"}}],
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison")
    choice = choose_hypothesis(comparison, run_dir=tmp_path / "choice", candidate_id="given@manual",
                               reason="Declared development judgment on already exposed observations")
    decision = read_json(choice / "decision.json")
    assert decision["status"] == "adopt"
    assert decision["final_exposure_at_choice"]["same_data_exposed"]
    assert "no unused Final evidence" in decision["use_scope"]
    assert not list(tmp_path.rglob("final_access.json"))


def test_study_detects_changed_evidence(synthetic_problem, tmp_path):
    study = create_study(plan(synthetic_problem), run_dir=tmp_path / "study")
    with (study / "hypotheses.json").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="evidence changed"):
        compare_equations(study, run_dir=tmp_path / "comparison", pair_ids=["quadratic@manual", "linear@manual"])


def test_added_axis_is_retained_but_new_context_cannot_reuse_it(synthetic_problem, tmp_path):
    from ml_platform_symbolic import evaluate_equations
    from ml_platform_symbolic.equation_evaluation.api import register_evaluator

    first = create_study(plan(synthetic_problem), run_dir=tmp_path / "first")
    # An explicitly missing extension produces an unavailable saved job; this
    # tests stale-context rejection without pretending a backend computed values.
    register_evaluator("future_axis", axis="future_axis", module="missing_future_axis_fixture", options=set())
    result = evaluate_equations(first, {"kind": "future_axis"}, run_dir=tmp_path / "axis")
    comparison = compare_equations(first, run_dir=tmp_path / "comparison", evaluations=[result], pair_ids=["quadratic@manual", "linear@manual"])
    assert read_json(comparison / "comparison.json")["analyses"][0]["result"]["outcome"] == "unavailable"
    changed = plan(synthetic_problem)
    changed["slices"] = {"different": {"feature": "x", "at": {}, "grid": [1, 2]}}
    second = create_study(changed, run_dir=tmp_path / "second")
    with pytest.raises(ValueError, match="context/pool changed"):
        compare_equations(second, run_dir=tmp_path / "stale", evaluations=[result], pair_ids=["quadratic@manual", "linear@manual"])


def test_named_fit_and_readout_preserve_original_evidence(synthetic_problem, tmp_path):
    config = plan(synthetic_problem)
    config["question"] = "Local prediction <script>unsafe</script>"
    config["sources"][0]["manual"]["parameters"]["a"]["value"] = 0.5
    config["slices"] = {"operating": {"feature": "x", "at": {}, "grid": [0.5, 1, 2]}}
    original = create_study(config, run_dir=tmp_path / "source")
    records_before = read_json(original / "hypotheses.json")
    fits = fit_hypotheses(original, run_dir=tmp_path / "fit", ids=["quadratic@manual"])
    artifact = read_json(fits / "fits.json")["artifacts"][0]
    context = load_study(original)[0]
    new = create_study(
        {
            "prepared_run": context["prepared"]["run"],
            "sources": [{"derived": artifact}],
            "question": config["question"],
        },
        run_dir=tmp_path / "new",
    )
    assert load_study(new)[2][0]["metrics"]["selection"]["rmse"] < 1e-7
    assert read_json(original / "hypotheses.json") == records_before
    comparison = compare_equations(original, run_dir=tmp_path / "comparison", pair_ids=["quadratic@manual", "linear@manual"])
    before = (comparison / "comparison.json").read_bytes()
    report = render_report(comparison, output=tmp_path / "report.html")
    assert "&lt;script&gt;unsafe&lt;/script&gt;" in report.read_text(encoding="utf-8")
    assert (comparison / "comparison.json").read_bytes() == before


def test_tied_coefficients_keep_identity_and_fixed_literals():
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    parameters = {
        "a": {"value": 1.0, "trainable": True, "bounds": [0, 10], "unit": "1"},
        "b": {"value": 1.0, "trainable": False, "bounds": [0, 10], "unit": "1", "tied_to": "a"},
    }
    equation = parse_expression("b*x0+2*a", variables, trainable=False, parameters=parameters)
    original = deepcopy(equation)
    X = np.linspace(0.2, 2, 20).reshape(-1, 1)
    result = fit_coefficients(equation, X, 3 * X[:, 0] + 6, variables)
    assert inspect_equation(result, variables)["n_parameters"] == 1
    assert result["parameters"]["b"]["value"] == result["parameters"]["a"]["value"]
    np.testing.assert_allclose(evaluate(result, X, variables), 3 * X[:, 0] + 6)
    assert equation == original


def test_tied_alias_bounds_restrict_the_fitted_coordinate():
    variables = [{"id": "x0", "column": "x", "unit": "1"}]
    parameters = {
        "a": {"value": 0.5, "trainable": True, "bounds": [0, 10], "unit": "1"},
        "b": {"value": 0.5, "trainable": False, "bounds": [0, 1], "unit": "1", "tied_to": "a"},
    }
    equation = parse_expression("a*x0+b", variables, trainable=False, parameters=parameters)
    X = np.linspace(0.2, 2, 20).reshape(-1, 1)
    fitted = fit_coefficients(equation, X, 3 * X[:, 0] + 3, variables)
    assert fitted["parameters"]["a"]["value"] == pytest.approx(1, abs=1e-7)
    assert fitted["parameters"]["b"]["value"] <= 1


def test_bundle_restrictions_exposure_and_unknown_parity_are_preserved(synthetic_problem, tmp_path):
    config = plan(synthetic_problem)
    config["problem"]["data"]["domain"] = {"x": [0.5, 3], "y": [0, 100]}
    first = create_study(config, run_dir=tmp_path / "first")
    context, records, _, _ = load_study(first)
    provenance = read_json(context["prepared"]["run"])
    schema = {
        "variables": context["variables"],
        "target": {"column": "y", "unit": "1", "domain": [0, 25]},
        "feature_ranges": context["feature_ranges"],
    }
    bundle = save_prediction(tmp_path / "prior.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": records[0]["equation"]}, schema, {"provenance": provenance, "final_metrics": {"rmse": 0.0}}))
    study = create_study(
        {
            "prepared_run": context["prepared"]["run"],
            "sources": [{"bundle": str(bundle)}],
            "engineering_tolerance": {"value": 0.01, "unit": "1"},
            "final_history": "declared_unseen",
            "slices": {"test": {"feature": "x", "at": {}, "grid": [4.0]}},
        },
        run_dir=tmp_path / "reanalysis",
    )
    ctx, imported, rows, arrays = load_study(study)
    assert rows[0]["native_fidelity"] == "unverified"
    assert not arrays["c0_slice_test_valid"][0]
    assert ctx["final_exposure"]["same_data_exposed"]
    comparison = compare_equations(study, run_dir=tmp_path / "comparison")
    choice = choose_hypothesis(
        comparison,
        run_dir=tmp_path / "choice",
        candidate_id=imported[0]["id"],
        reason="Portable local prediction only; prior Final exposure explicitly retained",
    )
    result = finalize_hypothesis(study, choice, run_dir=tmp_path / "audit")
    restored = load_prediction(result.artifacts["model_bundle"])
    assert restored.schema["target"]["domain"] == [0, 25]
    assert restored.metadata["final_evidence_role"].startswith("post-selection audit")
    with pytest.raises(ValueError, match="declared domain"):
        restored.predict(pd.DataFrame({"x": [4.0]}))


def test_representatives_share_one_rule_without_adoption_or_mutation():
    from copy import deepcopy

    from ml_platform_symbolic import select_representatives

    records = [{"id": name, "origin": {"engine": engine, "seed": seed}}
               for name, engine, seed in [("b", "a", 17), ("a", "a", 17), ("invalid", "a", 17),
                                           ("other", "a", 29), ("bad", "failed", 17)]]
    rows = [{"eligible": eligible, "metrics": {"selection": {"rmse": error}}}
            for eligible, error in [(True, 1.0), (True, 1.0), (False, 0.0), (True, 2.0), (True, float("inf"))]]
    before = deepcopy(records), deepcopy(rows)
    chosen = select_representatives(records, rows)
    assert {key: pair[0]["id"] for key, pair in chosen.items()} == {("a", 17): "a", ("a", 29): "other"}
    assert (records, rows) == before


def test_basic_example_is_selection_only_and_exports_graphs(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    output = tmp_path / "basic"
    subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "examples/basic.py"),
                    "--output", str(output)], check=True)
    result = read_json(output / "calculation/summary.json")
    assert result["partition"] == "Selection" and not result["final_accessed"]
    assert {row["method"] for row in result["representatives"]} == {"mean", "linear", "dictionary"}
    assert (output / "equations.txt").is_file() and list((output / "figures").rglob("*.png"))
    assert (output / "tables/subjects.csv").is_file()
    assert not list(output.rglob("final_access.json")) and not (output / "calculation/final").exists()


@pytest.mark.parametrize("history", ["unknown", "known_exposed", "declared_unseen"])
def test_representative_test_scoring_preserves_indices_and_never_refits(synthetic_problem, tmp_path, monkeypatch, history):
    import runpy
    from pathlib import Path

    from ml_platform_symbolic import hypotheses, score_representatives

    config = plan(synthetic_problem)
    config["sources"].reverse()  # Winner has original index 1, not zero.
    config["final_history"] = history
    study = create_study(config, run_dir=tmp_path / "study")
    _, records, _, _ = load_study(study)
    before = (study / "study.json").read_bytes()
    calls = []
    predict = hypotheses.evaluate_prediction

    def tracked(record, *args, **kwargs):
        calls.append(record["id"])
        return predict(record, *args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("Final scoring must not fit")

    monkeypatch.setattr(hypotheses, "evaluate_prediction", tracked)
    monkeypatch.setattr("ml_platform_symbolic.fitting.fit_coefficients", forbidden)
    score = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks/score.py"))["main"]
    output = tmp_path / "score"
    score(study, output)
    audit = read_json(output / "test/audit.json")
    assert calls == [records[1]["id"]]
    assert audit["results"][0]["source_index"] == 1
    expected = "holdout under explicit" if history == "declared_unseen" else "post-selection audit"
    assert audit["final_evidence_role"].startswith(expected)
    assert not audit["selection_changed"] and not audit["refit"]
    with np.load(output / "test/predictions.npz") as arrays:
        assert "c1_prediction" in arrays and "c0_prediction" not in arrays
        from ml_platform_symbolic.reporting import load_report_view
        view = load_report_view(output / "output")
        assert set(view["audit"]["rows"]) == {records[1]["id"]}
        assert [card["id"] for card in view["subjects"] if card["id"] in view["display_ids"]] == [records[1]["id"]]
        scatter = view["audit"]["rows"][records[1]["id"]]["prediction_scatter"]
        np.testing.assert_array_equal(scatter["predicted"], arrays["c1_prediction"])
        np.testing.assert_array_equal(scatter["observed"], arrays["observed"])
    assert (study / "study.json").read_bytes() == before
    assert (output / "summary.csv").is_file()
    assert all(row.get("reason") != "No eligible finite Selection candidate"
               for row in read_json(output / "summary.json")["attempts"] if row["status"] == "scored")
    assert list((output / "output/figures").rglob("*.png"))
    again = score_representatives(study, run_dir=tmp_path / "again")
    assert read_json(again / "audit.json")["final_evidence_role"].startswith("post-selection audit")


def test_representative_scoring_refuses_selection_as_test(tmp_path, monkeypatch):
    from ml_platform_symbolic import selection

    monkeypatch.setattr(selection, "load_study", lambda _: (
        {"prepared": {}}, [{"id": "one", "origin": {"engine": "linear", "seed": 17}}],
        [{"eligible": True, "metrics": {"selection": {"rmse": 0.0}}}], {}))
    with pytest.raises(ValueError, match="no Final partition"):
        selection.score_representatives(tmp_path, run_dir=tmp_path / "score")
    assert not (tmp_path / "score").exists()


def test_all_ineligible_benchmark_keeps_attempts_without_test_access(synthetic_problem, tmp_path):
    import runpy
    from pathlib import Path

    config = plan(synthetic_problem)
    config["sources"] = [{"manual": {"id": "undefined", "expression": "x/(x-x)"}}]
    study = create_study(config, run_dir=tmp_path / "study")
    score = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks/score.py"))["main"]
    output = tmp_path / "score"
    score(study, output)
    summary = read_json(output / "summary.json")
    assert summary["attempts"] and all(row["status"] == "no_eligible_candidate" for row in summary["attempts"])
    assert summary["partition"] is None and not summary["final_accessed"]
    assert all("invalid coverage" in row["reason"] for row in summary["attempts"])
    assert not list(tmp_path.rglob("final_access.json"))
    assert not (output / "test").exists()


def test_benchmark_audit_summary_survives_render_failure(synthetic_problem, tmp_path, monkeypatch):
    import runpy
    from pathlib import Path

    study = create_study(plan(synthetic_problem), run_dir=tmp_path / "study")
    score = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks/score.py"))["main"]
    output = tmp_path / "score"

    def fail_render(*args, **kwargs):
        raise OSError("render failed")

    with monkeypatch.context() as failure:
        failure.setitem(score.__globals__, "export_outputs", fail_render)
        with pytest.raises(OSError, match="render failed"):
            score(study, output)
    summary = read_json(output / "summary.json")
    assert summary["final_accessed"] and not summary["refit"] and not summary["selection_changed"]
    assert (output / "summary.csv").is_file()
    assert (output / "test/predictions.npz").is_file()
    assert summary["partitions"]["final"] == {"n_rows": 12, "n_groups": 4}

    def forbidden(*args, **kwargs):
        raise AssertionError("Re-rendering may only read frozen evidence")

    monkeypatch.setitem(score.__globals__, "score_representatives", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.data.load_prepared", forbidden)
    context, _, _, _ = load_study(study)
    Path(context["prepared"]["run"]).unlink()
    Path(context["prepared"]["final"]).unlink()
    comparison, audit = output / "comparison", output / "test"
    recovered = tmp_path / "recovered"
    score(None, recovered, comparison=comparison, saved_audit=audit)
    reproduced = read_json(recovered / "summary.json")
    assert reproduced == {**summary, "final_read_in_this_run": False}
    assert (recovered / "output" / "metadata" / "report.json").is_file()

    with (audit / "predictions.npz").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="Final audit predictions changed"):
        score(None, tmp_path / "invalid", comparison=comparison, saved_audit=audit)


def test_external_audit_converts_units_retains_invalid_rows_and_reuses_saved_results(synthetic_problem, tmp_path, monkeypatch):
    import runpy
    from pathlib import Path

    from ml_platform_symbolic import data

    cfg = synthetic_problem
    cfg["data"].update(units={"x": "m", "y": "m"}, domain={"x": [0, 3]})
    table = Path(cfg["data"]["local_path"])
    pd.read_csv(table).assign(regime="routine").to_csv(table, index=False)
    study = create_study({
        "problem": cfg, "sources": [{"manual": {"id": "f", "expression": "x"}}],
        "engineering_tolerance": {"value": 5, "unit": "cm"}, "strata_column": "regime",
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    observations = tmp_path / "new.csv"
    pd.DataFrame({
        "sample_id": ["new01", "new02", "new03"], "x": [100, 300, 400], "y": [100, 300, 400],
        "group": ["newA", "newA", "newB"], "regime": ["routine", "routine", "outside"],
    }).to_csv(observations, index=False)
    external = data.write_json(tmp_path / "external.json", {
        "table": observations.name, "source": "Separate instrument batch", "units": {"x": "cm", "y": "cm"},
    })

    def forbidden(*args, **kwargs):
        raise AssertionError("External audit must not load the original prepared partitions or fit coefficients")

    monkeypatch.setattr(data, "load_prepared", forbidden)
    monkeypatch.setattr("ml_platform_symbolic.fitting.fit_coefficients", forbidden)
    score = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks/score.py"))["main"]
    output = tmp_path / "score"
    score(None, output, comparison=comparison, external=external)
    summary = read_json(output / "summary.json")
    assert summary["partition"] == "External" and not summary["final_accessed"]
    assert summary["external_read_in_this_run"] and not summary["refit"] and not summary["selection_changed"]
    assert summary["external_observations"]["n_rows"] == 3 and summary["external_observations"]["n_groups"] == 2
    assert summary["attempts"][0]["external_rmse_max"] == pytest.approx(0.05)
    assert summary["attempts"][0]["coverage"] == pytest.approx(2 / 3)
    assert summary["attempts"][0]["prediction_support"] is False
    evidence = summary["strata"]["f@manual"]
    assert evidence["routine"]["prediction_support"]["established"] is True
    assert evidence["outside"]["prediction_support"]["established"] is False
    assert summary["train_ranges"]["n_rows"] == {"in_range": 1, "out_of_range": 1, "invalid_inputs": 1}
    assert summary["train_range_metrics"]["f@manual"]["in_range"]["prediction_support"]["established"]
    extrapolation = summary["train_range_metrics"]["f@manual"]["out_of_range"]
    assert extrapolation["coverage"] == 1 and extrapolation["prediction_support"]["established"] is True
    invalid = summary["train_range_metrics"]["f@manual"]["invalid_inputs"]
    assert invalid["coverage"] == 0 and invalid["prediction_support"]["established"] is False
    assert not list(tmp_path.rglob("final_access.json"))
    with np.load(output / "test/predictions.npz") as saved:
        np.testing.assert_array_equal(saved["c0_valid"], [True, True, False])
        np.testing.assert_array_equal(saved["observed"], [1, 3, 4])
        np.testing.assert_array_equal(saved["train_range"], ["in_range", "out_of_range", "invalid_inputs"])
    readout = read_json(output / "output" / "metadata/report.json")
    [figure] = [figure for figure in readout["plots"]["figures"]
                if figure["kind"] == "observed_prediction" and figure.get("partition") == "External"]
    figure_entry = read_json(output / "output/metadata/output_index.json")["figures"][figure["id"]]
    points = output / "output" / figure_entry["files"]["csv"]
    assert list(pd.read_csv(points)["train_range"]) == ["in_range", "out_of_range", "invalid_inputs"]
    observations.unlink()
    external.unlink()
    replay = tmp_path / "replay"
    score(None, replay, comparison=comparison, saved_audit=output / "test")
    assert read_json(replay / "summary.json") == {**summary, "external_read_in_this_run": False}


def test_external_audit_rejects_observed_target_outside_working_domain(synthetic_problem, tmp_path, monkeypatch):
    from ml_platform_symbolic import score_representatives
    from ml_platform_symbolic.data import write_json

    synthetic_problem["data"].update(units={"x": "1", "y": "m"}, domain={"y": [0, 20]})
    study = create_study({
        "problem": synthetic_problem,
        "sources": [{"manual": {"id": "f", "expression": "a", "parameters": {
            "a": {"value": 10, "trainable": False, "unit": "m"},
        }}}],
        "engineering_tolerance": {"value": 15, "unit": canonical_unit(synthetic_problem["data"]["units"][synthetic_problem["data"]["target_column"]])},
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    observations = tmp_path / "external.csv"
    pd.DataFrame({
        "sample_id": ["valid-new", "out-of-domain"], "group": ["new", "new"],
        "x": [1.0, 1.0], "y": [1000, 2200],
    }).to_csv(observations, index=False)
    request = write_json(tmp_path / "external.json", {
        "table": observations.name, "source": "Separate instrument batch", "units": {"x": "1", "y": "cm"},
    })

    def forbidden(*args, **kwargs):
        raise AssertionError("Conflicting external target measurements must be rejected before prediction")

    monkeypatch.setattr("ml_platform_symbolic.hypotheses.evaluate_prediction", forbidden)
    audit = tmp_path / "audit"
    with pytest.raises(ValueError, match=r"External observed target 'y' outside declared domain.*out-of-domain"):
        score_representatives(study, run_dir=audit, comparison_dir=comparison, external=request)
    assert (audit / "frozen_pool.json").is_file()
    assert not (audit / "audit.json").exists()
    assert not (audit / "predictions.npz").exists()


def test_external_audit_readout_keeps_working_validity_when_public_values_overflow(synthetic_problem, tmp_path):
    from ml_platform_symbolic import export_outputs, score_representatives
    from ml_platform_symbolic.data import digest, write_json

    synthetic_problem["data"].update(units={"x": "m", "y": "mm"})
    study = create_study({
        "problem": synthetic_problem,
        "sources": [{"manual": {"id": "f", "expression": "x"}}],
        "engineering_tolerance": {"value": 1e306, "unit": canonical_unit(synthetic_problem["data"]["units"][synthetic_problem["data"]["target_column"]])},
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    observations = tmp_path / "external.csv"
    pd.DataFrame({
        "sample_id": ["small", "large"], "group": ["new", "new"],
        "x": [1.0, 1e306], "y": [1.0, 2e306],
    }).to_csv(observations, index=False)
    request = write_json(tmp_path / "external.json", {
        "table": observations.name, "source": "Separate numerical batch", "units": {"x": "m", "y": "m"},
    })
    audit = score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison, external=request)
    before = {path: digest(path) for path in audit.iterdir() if path.is_file()}
    measured = read_json(audit / "audit.json")["results"][0]
    assert measured["prediction_support"]["established"] is True
    assert measured["coverage"] == 1 and measured["target_metrics"]["rmse"] == pytest.approx(np.sqrt(.5) * 1e306)

    output = export_outputs(comparison, output_dir=tmp_path / "output", audit_dir=audit)
    view = read_json(output / "metadata/report.json")
    row = view["audit"]["rows"]["f@manual"]
    assert row["prediction_support"]["established"] is True
    assert row["prediction_support"]["observed_rmse"] is None and row["prediction_support"]["criteria"]["rmse_max"] is None
    assert "cannot be represented" in row["prediction_support"]["display_reason"]
    assert row["coverage"] == 1 and row["prediction_scatter"]["valid"] == [True, True]
    assert row["prediction_scatter"]["predicted"] == [1000.0, None]
    assert "cannot be represented" in row["prediction_scatter"]["display_reason"]
    [figure] = [figure for figure in view["plots"]["figures"]
                if figure["kind"] == "observed_prediction" and figure.get("partition") == "External"]
    figure_entry = read_json(output / "metadata/output_index.json")["figures"][figure["id"]]
    path = output / figure_entry["files"]["csv"]
    points = pd.read_csv(path, keep_default_na=False)
    assert points.sample_id.tolist() == ["small", "large"]
    assert points.valid.tolist() == [True, True] and points.plotted.tolist() == [True, False]
    assert (output / figure_entry["files"]["png"]).is_file()
    assert {path: digest(path) for path in before} == before


@pytest.mark.parametrize("case,match", [
    ("sample", "External sample IDs overlap"),
    ("group", "External group IDs overlap"),
    ("units", "Incompatible unit"),
])
def test_external_audit_rejects_overlap_and_incompatible_units(synthetic_problem, tmp_path, case, match):
    from ml_platform_symbolic import score_representatives
    from ml_platform_symbolic.data import write_json

    study = create_study({
        "problem": synthetic_problem, "sources": [{"manual": {"id": "f", "expression": "2*x*x+1"}}],
    }, run_dir=tmp_path / "study")
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
    observations = tmp_path / "new.csv"
    pd.DataFrame({
        "sample_id": ["r0" if case == "sample" else "new0"],
        "group": ["0" if case == "group" else "new-group"], "x": [2.0], "y": [9.0],
    }).to_csv(observations, index=False)
    request = write_json(tmp_path / "new.json", {
        "table": observations.name, "source": "grouped lab batch",
        "units": {"x": "s" if case == "units" else "1", "y": "1"},
    })
    with pytest.raises(ValueError, match=match):
        score_representatives(study, run_dir=tmp_path / "audit", comparison_dir=comparison, external=request)
    assert not (tmp_path / "audit").exists()


def test_benchmark_twenty_candidates_compares_all_five_frozen_representatives(synthetic_problem, tmp_path, monkeypatch):
    import runpy
    from pathlib import Path

    from ml_platform_symbolic import equation_comparison, selection

    config = plan(synthetic_problem)
    config["sources"] = [
        {"manual": {"id": f"m{method}_c{candidate}", "expression": f"2*x*x+{1 + candidate + method / 10}"}}
        for method in range(5) for candidate in range(4)
    ]
    study = create_study(config, run_dir=tmp_path / "study")
    real_load = load_study

    def method_origins(path):
        context, records, rows, arrays = real_load(path)
        for record in records:
            record["origin"] = {**record["origin"], "engine": record["id"].split("_")[0], "seed": 17}
        return context, records, rows, arrays

    # The fixture supplies five method origins; equations and stored predictions
    # are real common-study outputs, not substituted comparison results.
    monkeypatch.setattr(selection, "load_study", method_origins)
    monkeypatch.setattr(equation_comparison, "load_study", method_origins)
    score = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks/score.py"))["main"]
    monkeypatch.setitem(score.__globals__, "load_study", method_origins)
    output = tmp_path / "score"
    score(study, output)
    frozen = read_json(output / "test/frozen_pool.json")["scored_ids"]
    comparison = read_json(output / "comparison/comparison.json")
    pairs = comparison["pairs"]
    assert len(frozen) == 5 and len(pairs) == 10
    assert {p[k] for p in pairs for k in ("left", "right")} == set(frozen)
    assert all("_c0@" in identifier for identifier in frozen)
    assert len(read_json(output / "summary.json")["attempts"]) == 5


@pytest.mark.parametrize("different_data", [False, True])
def test_multiple_prepared_sources_keep_common_identity_gate(synthetic_config, tmp_path, different_data):
    """Distinct prepared hashes may share one problem, never different observations."""
    from ml_platform_symbolic import select_representatives
    from ml_platform_symbolic.config import _resolve_config as resolve_config
    from ml_platform_symbolic.data import digest, prepare
    from ml_platform_symbolic.engines.runner import run_discovery

    cfg = deepcopy(synthetic_config)
    table = pd.read_csv(cfg["data"]["local_path"])
    split = pd.read_csv(cfg["split"]["file"])
    split = split[split.partition != "final"]
    table = table[table.sample_id.isin(split.sample_id)]
    table.to_csv(cfg["data"]["local_path"], index=False)
    split.to_csv(cfg["split"]["file"], index=False)
    cfg["evaluation"]["mode"] = "exploratory"
    prepared_hashes, sources, prepared = [], [], []
    for method in ("mean", "linear"):
        local = deepcopy(cfg)
        if different_data and method == "linear":
            other = tmp_path / "different.csv"
            table.assign(x=table.x * 2).to_csv(other, index=False)
            local["data"]["local_path"] = str(other)
        local["search"].update(engines=[method], seeds=[17])
        refs = prepare(resolve_config(local), tmp_path / method / "prepare")
        prepared.append(refs)
        prepared_hashes.append(digest(refs["run"]))
        discovery = run_discovery(refs, method, 17, tmp_path / method / "discover")
        sources.append({"discovery": str(discovery["summary"]), "prepared_run": str(refs["run"])})
    assert prepared_hashes[0] != prepared_hashes[1]
    request = {"prepared_run": prepared[0]["run"], "sources": sources,
               "purpose": "local_prediction", "final_history": "known_exposed"}
    output = tmp_path / "study"
    if different_data:
        with pytest.raises(ValueError, match="Discovery data/split/units/domain/fixed information differs"):
            create_study(request, run_dir=output)
        assert not (output / "study.json").exists()
    else:
        study = create_study(request, run_dir=output)
        context, records, rows, _ = load_study(study)
        assert set(select_representatives(records, rows)) == {("mean", 17), ("linear", 17)}
        assert "final" not in context["prepared"]
        assert {record["origin"]["prepared_run"] for record in records} == {str(refs["run"]) for refs in prepared}
    assert not list(tmp_path.rglob("final_access.json"))
    assert not list(tmp_path.rglob("final.npz"))
