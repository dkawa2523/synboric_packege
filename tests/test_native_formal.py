"""Native numerical refusal remains readable mathematical evidence, never an executable repair."""

import json
from copy import deepcopy

import numpy as np
import pytest
from ml_platform_symbolic.data import read_json, value_digest
from ml_platform_symbolic.engines.base import (
    DiscoveryRequest,
    ExportError,
    checked_candidate,
    native_input_context,
    native_output,
)
from ml_platform_symbolic.execution_views import bind_view, verify_subject
from ml_platform_symbolic.expressions import parse_expression
from ml_platform_symbolic.formula import (
    analyze_formula,
    bind_formula,
    mathematical_declaration,
    native_declaration,
    read_formula_analysis,
)

VARIABLES = [{"id": "x0", "column": "x", "unit": "1", "domain": [-1, 1]}]
SCHEMA = {"variables": VARIABLES, "target": {"column": "y", "unit": "1"}}


def request():
    return DiscoveryRequest(np.array([[-0.5], [0.5]]), np.array([1., 2.]), np.array(["left", "right"]),
                            VARIABLES, SCHEMA["target"], ["exp", "div"], {"probes": []}, 3, {})


@pytest.mark.parametrize("retained", [True, False])
def test_original_admission_rejects_contradictory_evidence(retained):
    from ml_platform_symbolic.engines.base import DiscoveryResult, result_evidence, validate_result_evidence

    r = request()
    equation = parse_expression("x0", VARIABLES, trainable=False)
    candidate = checked_candidate("0", equation, r, lambda rows: rows[:, 0])
    original = native_output("0", r, {"formula": "x0"}, candidate=candidate)
    candidates = [candidate] if retained else []
    summary = result_evidence(DiscoveryResult(candidates, "ok", {
        "native_outputs": [original],
        "native_output_context": native_input_context(r, r.variables, r.target),
    }), r._probe_tables, r.variables)
    bad = deepcopy(summary)
    bad["native_outputs"][0]["admission"]["check"]["passed"] = False
    with pytest.raises(ValueError, match="accepted numerical evidence"):
        validate_result_evidence(candidates, bad, r.variables)
    if retained:
        bad = deepcopy(summary)
        bad["native_outputs"][0]["admission"]["check"]["reference_predictions"]["values"][0] += 1.0
        with pytest.raises(ValueError, match="original return"):
            validate_result_evidence(candidates, bad, r.variables)


def test_native_fidelity_shares_only_the_same_frozen_probe_cohort(synthetic_problem, tmp_path, monkeypatch):
    from dataclasses import replace

    from ml_platform_symbolic.data import load_prepared_run
    from ml_platform_symbolic.engines import base, runner
    from ml_platform_symbolic.stage import prepare_problem

    synthetic_problem["search"]["engines"] = ["pysr"]
    refs, provenance = load_prepared_run(prepare_problem(synthetic_problem, run_dir=tmp_path / "prepared"))
    request = runner.discovery_request(runner.discovery_job(refs, provenance, "pysr", 3))
    equation = {"schema_version": 3, "ast": {"var": "x0"}, "parameters": {}}

    calls = []
    original = base.region_points

    def region_points(X, *args, **kwargs):
        calls.append(X)
        return original(X, *args, **kwargs)

    monkeypatch.setattr(base, "region_points", region_points)
    first = checked_candidate(0, equation, request, lambda X: X[:, 0])
    second = checked_candidate(1, equation, request, lambda X: X[:, 0])
    assert len(calls) == 1 and first.native_check == second.native_check
    probe_id = first.native_check["probe_table_id"]
    table = request._probe_tables[probe_id]
    expected = np.random.default_rng(3).permutation(len(request.X))[:64]
    assert table["train_row_ids"] == request.row_ids[expected].tolist()
    assert table["X"][:len(expected)] == request.X[expected].tolist()
    assert first.native_check["train_points"] == len(expected)

    replaced = replace(request, X=request.X + 1)
    different = checked_candidate(2, equation, replaced, lambda X: X[:, 0])
    assert len(calls) == 2 and calls[-1] is replaced.X
    assert different.native_check["probe_table_id"] != probe_id

    request.y = np.full_like(request.y, 5.)
    changed = checked_candidate(3, equation, request, lambda X: X[:, 0])
    assert len(calls) == 3
    assert changed.native_check["absolute_scale"] == 0


def test_refused_real_formula_has_math_without_prediction_and_cannot_rebind_or_transform_around_refusal(tmp_path):
    r = request()
    equation = parse_expression("exp(a/x0)", VARIABLES, trainable=False, parameters={
        "a": {"value": 1., "trainable": True, "unit": "1", "bounds": [.1, 2.]}})
    with pytest.raises(ExportError) as caught:
        checked_candidate(4, equation, r, lambda X: np.exp(1 / X[:, 0]))
    output = native_output(4, r, {"prefix": ["exp", "div", "a", "x0"],
                                            "parameters": deepcopy(equation["parameters"])},
                           error=caught.value, semantics={"basis": "ordinary exp and division"})
    assert output["admission"]["stage"] == "ieee_composition_eligibility"
    input_context = native_input_context(r, VARIABLES, SCHEMA["target"])
    output["native_context_sha256"] = value_digest(input_context)
    declaration = native_declaration(output, SCHEMA, identifier="refused", source_constraints=r.limits)
    native_record = {"id": "refused", "kind": "native_result", "native_output_id": output["native_output_id"],
                     "formal_declaration": declaration,
                     "origin": {"summary": {"native_outputs": [output], "native_output_context": input_context}}}
    declaration = mathematical_declaration(native_record)
    saved = analyze_formula({"source": declaration, "options": {
        "forms": ["factor"], "boundaries": [{"kind": "derivative", "variable": "x"}],
        "compare": [declaration],
        "paths": [{"id": "p", "at": {"x": 0}, "direction": {"x": 1}, "steps": [-1, 1], "path_unit": "1"}],
        "quantities": {"coefficient": {"definition": {"expression": "a"}, "unit": "1"},
                       "response": {"definition": {"prediction_at": {"x": .5}}, "unit": "1"}},
    }}, run_dir=tmp_path / "analysis")
    frozen, result = read_formula_analysis(saved)
    assert result["boundaries"][0]["outcome"] == "ok"
    assert result["native_output_id"] == "4"
    assert "working_check_domain" in frozen["source"]["native_evidence"]["input_context"]
    assert result["native_admission"]["status"] == "rejected"
    assert "prediction" not in result and not (saved / "prediction.json").exists()
    assert result["paths"][0]["outcome"] == "unavailable"
    [comparison] = result["equivalence"]
    assert comparison["coefficient_scope"] == "fixed" and comparison["equality_status"] == "proved_equal", comparison["equality_evidence"]
    assert "sampled_comparisons" not in comparison and comparison["sampled_comparison_unavailable_reason"]
    quantities = {item["quantity_id"]: item for item in result["quantities"]}
    assert quantities["coefficient"]["value"] == 1. and quantities["coefficient"]["valid"]
    assert quantities["coefficient"]["compiled_definition"]["ast"] == {"param": "a"}
    assert quantities["coefficient"]["native_admission"] == result["native_admission"]
    assert quantities["coefficient"]["native_state"] == result["native_state"]
    assert quantities["coefficient"]["mathematical_state"] == result["mathematical_state"]
    assert quantities["coefficient"]["numerical_availability"] == result["numerical_availability"]
    assert not quantities["response"]["valid"] and "Prediction" in quantities["response"]["reason"]
    transformed = result["transformations"][0]
    assert transformed["outcome"] == "ok" and "prediction" not in transformed
    with pytest.raises(ValueError, match="numerical execution is unavailable"):
        bind_formula(saved, {}, run_dir=tmp_path / "blocked")
    derived = analyze_formula(saved / transformed["formula"], run_dir=tmp_path / "reanalysis")
    _, again = read_formula_analysis(derived)
    assert again["native_admission"] == result["native_admission"] and "prediction" not in again
    record = bind_view({"id": "refused", "kind": "native_result", "native_output_id": output["native_output_id"],
                        "formal_declaration": frozen, "applicable_schema": frozen["schema"],
                        "origin": {"summary": {"native_outputs": [output], "native_output_context": input_context}}})
    interpretation = mathematical_declaration(record)
    assert interpretation["equation"] == frozen["equation"]
    assert interpretation["source"]["subject"] == record["subject"]
    assert interpretation["source"]["native_admission"] == frozen["source"]["native_admission"]
    from ml_platform_symbolic.question_results import _quantity_row
    coefficient = _quantity_row(record, frozen["schema"], {"id": "a", "definition": {"expression": "a"}, "unit": "1"})
    assert coefficient["value"] == 1. and coefficient["native_output_id"] == output["native_output_id"]
    assert coefficient["native_admission"]["status"] == "rejected"
    from ml_platform_symbolic.hypothesis_storage import execution_record, write_hypotheses
    from ml_platform_symbolic.profile_evidence import native_output_evidence

    closed = execution_record(record)
    native_file = write_hypotheses(tmp_path / "native-record.json", [closed])
    reopened = analyze_formula(native_file, run_dir=tmp_path / "from-native-record")
    _, reopened_result = read_formula_analysis(reopened)
    assert reopened_result["native_output_id"] == output["native_output_id"] and "prediction" not in reopened_result
    damaged = deepcopy(closed)
    damaged["native_evidence"]["input_context"]["inputs"][0]["unit"] = "m"
    with pytest.raises(ValueError, match="input coordinates"):
        native_output_evidence(damaged)
    changed = deepcopy(record)
    changed["formal_declaration"]["equation"]["ast"] = {"const": 1.}
    with pytest.raises(ValueError, match="Frozen"):
        verify_subject(changed)


def test_failed_parity_keeps_values_masks_and_run_shared_probe_rows():
    r = request()
    equation = parse_expression("x0", VARIABLES, trainable=False)
    with pytest.raises(ExportError) as caught:
        checked_candidate(0, equation, r, lambda X: X[:, 0] + 10.)
    evidence = caught.value.details
    assert evidence["check"]["passed"] is False
    table = r._probe_tables[evidence["probe_table_id"]]
    assert set(table["train_row_ids"]) == {"left", "right"}
    X = np.asarray(table["X"])[evidence["row_indices"]]
    np.testing.assert_array_equal(evidence["portable"]["values"], X[:, 0])
    np.testing.assert_array_equal(evidence["native"]["values"], X[:, 0] + 10.)
    assert evidence["strict_valid"] == [True] * len(X)
    with pytest.raises(ExportError):
        checked_candidate(1, equation, r, lambda X: X[:, 0] + 1.)
    assert len(r._probe_tables) == 1


def test_failed_ieee_comparison_is_serializable_without_erasing_nonfinite_class():
    from ml_platform_symbolic.engines.base import _require_parity

    with pytest.raises(ExportError) as caught:
        _require_parity(np.array([1.]), np.array([np.inf]), 1.)
    check = caught.value.details["check"]
    assert check["passed"] is False and check["max_abs_error"]["ieee_class"] == "+inf"
    json.dumps(caught.value.details, allow_nan=False)


def test_dimension_refusal_keeps_completed_native_check_probe_closure():
    from ml_platform_symbolic.profile_evidence import native_output_evidence

    r = request()
    equation = parse_expression("a*x0+b", VARIABLES, trainable=False, parameters={
        "a": {"value": 1., "trainable": True, "unit": None},
        "b": {"value": 2., "trainable": False, "unit": "m"},
    })
    with pytest.raises(ExportError) as caught:
        checked_candidate(0, equation, r, lambda X: X[:, 0] + 2.)
    assert caught.value.stage == "common_coefficient_unit_validation"
    check = caught.value.details["check"]
    assert check["passed"] is True
    output = native_output(0, r, {"expression": "a*x0+b"}, error=caught.value)
    context = native_input_context(r, VARIABLES, SCHEMA["target"])
    output["native_context_sha256"] = value_digest(context)
    evidence = native_output_evidence({"native_output_id": output["native_output_id"], "origin": {"summary": {
        "native_outputs": [output], "native_output_context": context, "native_probe_tables": r._probe_tables}}})
    assert set(evidence["probe_tables"][check["probe_table_id"]]["train_row_ids"]) == set(r.row_ids)


@pytest.mark.native
def test_actual_physo_refusal_preserves_native_tokens_before_formal_analysis(tmp_path):
    from ml_platform_symbolic.engines.physo import _export, _formal_semantics, _native_program
    from physo.physym.library import Library
    from physo.physym.program import Program

    library = Library(args_make_tokens={
        "op_names": ["exp", "div"], "use_protected_ops": False,
        "input_var_ids": {"x0": 0}, "input_var_units": {"x0": [0.]},
        "constants": {"one": 1.}, "constants_units": {"one": [0.]},
    }, superparent_units=[0.])
    program = Program([library.lib_name_to_token[name] for name in ("exp", "div", "one", "x0")], library)
    r = request()
    equation = _export(program, VARIABLES, {})
    with pytest.raises(ExportError) as caught:
        checked_candidate(0, equation, r, lambda X: np.zeros(len(X)))
    original = _native_program(program, 0, program.free_consts.class_values.detach().cpu().numpy())
    assert original["tokens"][2]["fixed_const"] == 1.
    assert original["tokens"][3]["var_id"] == 0
    output = native_output(0, r, original, error=caught.value, semantics=_formal_semantics(program))
    protected_library = Library(args_make_tokens={
        "op_names": ["exp", "div"], "use_protected_ops": True,
        "input_var_ids": {"x0": 0}, "input_var_units": {"x0": [0.]},
        "constants": {"one": 1.}, "constants_units": {"one": [0.]},
    }, superparent_units=[0.])
    protected = Program([protected_library.lib_name_to_token[name] for name in ("exp", "div", "one", "x0")], protected_library)
    assert _formal_semantics(protected) is None
    input_context = native_input_context(r, VARIABLES, SCHEMA["target"])
    output["native_context_sha256"] = value_digest(input_context)
    declaration = native_declaration(output, SCHEMA, identifier="actual-physo")
    record = {"id": "actual-physo", "kind": "native_result", "native_output_id": output["native_output_id"],
              "formal_declaration": declaration,
              "origin": {"summary": {"native_outputs": [output], "native_output_context": input_context}}}
    saved = analyze_formula(record, run_dir=tmp_path / "actual-physo")
    _, result = read_formula_analysis(saved)
    assert result["native_admission"]["status"] == "rejected" and "prediction" not in result


def test_public_bounded_pool_archives_accepted_native_as_closed_mathematics(synthetic_problem, tmp_path):
    from ml_platform_symbolic import (
        compare_equations,
        create_study,
        evaluate_equations,
        export_result,
        load_result,
        prepare_problem,
        run_discovery,
    )
    from ml_platform_symbolic.data import read_json, write_json
    from ml_platform_symbolic.equation_evaluation import load_study

    config = deepcopy(synthetic_problem)
    config["search"].update(engines=["linear"], candidate_pool_policy="pareto_diverse", max_export_candidates=1)
    sender = tmp_path / "sender"
    sender.mkdir()
    refs = prepare_problem(deepcopy(config), run_dir=sender / "prepared")
    run_discovery(refs, "linear", 42, sender / "discovery")
    summary_path = sender / "discovery" / "engine_summary.json"
    summary = read_json(summary_path)
    assert summary["candidate_pool"]["retained"] == 1 and summary["candidate_pool"]["emitted"] == 2
    study = create_study({"prepared_run": refs["run"], "sources": [{"discovery": str(summary_path)}]},
                         run_dir=sender / "study")
    _, records, rows, _ = load_study(study)
    [archive] = [record for record in records if record["kind"] == "native_result"]
    [executable] = [record for record in records if record["kind"] == "explicit"]
    assert archive["native_admission"]["status"] == "accepted" and archive["native_check"]["passed"] is True
    [original_output] = [output for output in summary["native_outputs"]
                         if output["native_output_id"] == archive["native_output_id"]]
    probe_table_id = original_output["admission"]["check"]["probe_table_id"]
    original_probe_table = summary["native_probe_tables"][probe_table_id]
    assert original_probe_table["train_row_ids"]
    assert archive["numerical_availability"]["stage"] == "comparison_pool_allocation"
    assert next(row for row in rows if row["id"] == archive["id"])["prediction_available"] is False
    comparison = compare_equations(study, run_dir=sender / "comparison", by_method=True)
    assert read_json(comparison / "comparison.json")["display_ids"] == [executable["id"]]
    math = evaluate_equations(study, {"kind": "interpretation", "ids": [archive["id"]],
                                     "math": {"forms": ["factor"]}}, run_dir=sender / "math")
    mathematical_result = read_json(math / "result.json")
    assert mathematical_result["results"], mathematical_result.get("reason", mathematical_result.get("error"))
    [answer] = mathematical_result["results"]
    assert "Confirmed relation prerequisite failure" not in answer["numerical_reason"]
    assert "comparison_pool_allocation" in answer["numerical_reason"]
    standalone = analyze_formula(archive, run_dir=sender / "standalone")
    _, original = read_formula_analysis(standalone)
    assert original["native_admission"]["status"] == "accepted" and "prediction" not in original
    package = export_result(standalone, subjects={"archived": archive["id"]}, figures=False,
                            run_dir=tmp_path / "package")
    write_json(summary_path, {**summary, "status": "failed"})
    with pytest.raises(ValueError):
        create_study({"prepared_run": refs["run"], "sources": [{"discovery": str(summary_path)}]},
                     run_dir=tmp_path / "failed-with-retained-study")
    write_json(summary_path, summary)
    with (summary_path.parent / "portable_candidates.jsonl").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError):
        create_study({"prepared_run": refs["run"], "sources": [{"discovery": str(summary_path)}]},
                     run_dir=tmp_path / "damaged-archive-study")
    sender.rename(tmp_path / "removed-sender")
    received = load_result(package)
    declaration = read_json(received["formulas"]["archived"])
    evidence = declaration["source"]["native_evidence"]
    assert evidence["output"]["native"]["coefficients"]
    assert evidence["input_context"]["inputs"]
    assert evidence["output"]["admission"]["check"]["probe_table_id"] == probe_table_id
    assert evidence["probe_tables"] == {probe_table_id: original_probe_table}
    assert declaration["source"]["native_admission"]["status"] == "accepted"
    assert declaration["source"]["numerical_availability"]["status"] == "unavailable"
    replay = analyze_formula(declaration, run_dir=tmp_path / "replayed")
    assert read_formula_analysis(replay)[0]["source"]["native_evidence"] == evidence
    damaged = deepcopy(declaration)
    damaged["source"]["native_evidence"]["probe_tables"].clear()
    with pytest.raises(ValueError, match="probe coordinates"):
        analyze_formula(damaged, run_dir=tmp_path / "missing-original-probes")
    with pytest.raises(ValueError, match="numerical execution is unavailable"):
        bind_formula(declaration, {}, run_dir=tmp_path / "blocked-archive")


def test_standalone_transformed_native_keeps_original_check_and_probe_closure_after_handoff(tmp_path):
    from ml_platform_symbolic import export_result, load_result
    from ml_platform_symbolic.engines.base import native_input_context

    r = request()
    equation = parse_expression("(a*x0+a)/a", VARIABLES, parameters={
        "a": {"value": 1., "trainable": True, "unit": "1", "bounds": [.5, 2.]}}, trainable=False)
    with pytest.raises(ExportError) as caught:
        checked_candidate(0, equation, r, lambda X: X[:, 0] + 2.)
    output = native_output(0, r,
        {"prefix": ["div", "add", "mul", "a", "x0", "a", "a"], "coefficients": [1.]},
        error=caught.value, semantics={"basis": "ordinary affine/rational program"})
    context = native_input_context(r, VARIABLES, SCHEMA["target"])
    output["native_context_sha256"] = value_digest(context)
    declaration = native_declaration(output, SCHEMA, identifier="original-program")
    record = {"id": declaration["id"], "kind": "native_result", "native_output_id": output["native_output_id"],
              "formal_declaration": declaration,
              "origin": {"summary": {"native_outputs": [output], "native_output_context": context,
                                      "native_probe_tables": r._probe_tables}}}
    sender = tmp_path / "sender"
    sender.mkdir()
    analysis = analyze_formula({"source": record, "options": {"forms": ["cancel"]}}, run_dir=sender / "analysis")
    _, result = read_formula_analysis(analysis)
    transformed = result["transformations"][0]
    derived = analyze_formula(analysis / transformed["formula"], run_dir=sender / "derived")
    declared, answer = read_formula_analysis(derived)
    state = declared["source"]["mathematical_state"]
    assert not state["same_as_original_formal_state"] and not state["native_check_applies_to_current_state"]
    assert state["native_numeric_equivalence"] == "not_checked_for_this_state"
    assert declared["equation"]["guards"] and declared["equation"]["parameters"]["a"]["bounds"] == [.5, 2.]
    assert declared["source"]["native_admission"]["status"] == "rejected" and "prediction" not in answer
    package = export_result(derived, subjects={"derived": declared["id"]}, figures=False, run_dir=tmp_path / "handoff")
    # Original native admission and this transformed mathematical state must
    # remain distinct in the ordinary equation media, not only in HTML/pool.
    import csv
    import json

    from ml_platform_symbolic.equation_output import latex_name
    from ml_platform_symbolic.reporting import load_report_view

    card = next(card for card in load_report_view(derived)["subjects"] if card["id"] == declared["id"])
    [equation_row] = [row for row in read_json(package / "metadata/equations.json") if row["candidate_id"] == card["id"]]
    with (package / "tables/equations.csv").open(encoding="utf-8", newline="") as stream:
        [csv_row] = [row for row in csv.DictReader(stream) if row["candidate_id"] == card["id"]]
    text = (package / "equations.txt").read_text(encoding="utf-8")
    tex = (package / "metadata/equations.tex").read_text(encoding="utf-8")
    for key in ("native_admission", "numerical_availability", "native_state", "mathematical_state"):
        assert equation_row[key] == card[key] == declared["source"][key]
        assert json.loads(csv_row[key]) == card[key]
        line = key + ": " + json.dumps(card[key], ensure_ascii=False, allow_nan=False)
        assert line in text and latex_name(line) in tex
    sender.rename(tmp_path / "removed-sender")
    received = read_json(load_result(package)["formulas"]["derived"])
    evidence = received["source"]["native_evidence"]
    assert evidence["output"]["native"]["coefficients"] == [1.]
    assert evidence["output"]["admission"]["stage"] == "native_portable_parity"
    table_id = evidence["output"]["admission"]["details"]["probe_table_id"]
    assert evidence["probe_tables"][table_id]["train_row_ids"]
    assert evidence["input_context"] == context
    replay = analyze_formula(received, run_dir=tmp_path / "replayed")
    assert read_formula_analysis(replay)[0]["source"]["native_evidence"] == evidence
    for field, replacement in {
        "native_admission": {"status": "accepted", "stage": "invented_pass"},
        "numerical_availability": {"status": "unavailable", "stage": "invented", "reason": "invented"},
        "formal_semantics": {"interpretation": "native numerical equivalence proved"},
    }.items():
        changed = deepcopy(received)
        changed["source"][field] = replacement
        with pytest.raises(ValueError, match="Native formal"):
            analyze_formula(changed, run_dir=tmp_path / ("changed-" + field))
        del changed["source"][field]
        with pytest.raises(ValueError, match="Native formal"):
            analyze_formula(changed, run_dir=tmp_path / ("missing-" + field))
    changed = deepcopy(received)
    for field in ("native_admission", "native_output_id", "native_evidence"):
        del changed["source"][field]
    with pytest.raises(ValueError, match="Native formal"):
        analyze_formula(changed, run_dir=tmp_path / "removed-native-identity-fields")
    changed = deepcopy(received)
    changed["id"] += "/new-point"
    changed["equation"]["parameters"]["a"]["value"] = 1.5
    with pytest.raises(ValueError, match="state"):
        analyze_formula(changed, run_dir=tmp_path / "stale-point-binding")
    with pytest.raises(ValueError, match="numerical execution is unavailable"):
        bind_formula(received, {}, run_dir=tmp_path / "blocked-derived")


@pytest.mark.parametrize("eligibility_only", [True, False])
def test_public_native_math_keeps_nonadmission_strength(synthetic_problem, tmp_path, eligibility_only):
    from ml_platform_symbolic import create_study, evaluate_equations, prepare_problem
    from ml_platform_symbolic.data import digest, load_partition, load_prepared_run, read_json, write_json
    from ml_platform_symbolic.engines.base import native_input_context, rejected_export
    from ml_platform_symbolic.engines.runner import discovery_job
    from ml_platform_symbolic.equation_evaluation import load_study

    refs = prepare_problem(deepcopy(synthetic_problem), run_dir=tmp_path / "prepared")
    refs, provenance = load_prepared_run(refs)
    X, y, ids = load_partition(refs["train"])
    variables, target = provenance["variables"], provenance["target"]
    r = DiscoveryRequest(X, y, ids, variables, target, ["exp", "div", "add"], {"probes": []}, 42, {})
    expression = "exp(1/x0)" if eligibility_only else "x0"
    equation = parse_expression(expression, variables, trainable=False)
    with pytest.raises(ExportError) as caught:
        checked_candidate(0, equation, r, lambda rows: rows[:, 0] + 10.)
    output = native_output(0, r, {"expression": expression},
                          error=caught.value, semantics={"basis": "ordinary real operators of the supplied checked program"})
    context = native_input_context(r, variables, target)
    output["native_context_sha256"] = value_digest(context)
    job = discovery_job(refs, provenance, "linear", 42)
    job["engine"] = "checked_program_fixture"
    job_path = write_json(tmp_path / "job.json", job)
    summary = write_json(tmp_path / "engine_summary.json", {
        "engine": "checked_program_fixture", "seed": 42, "status": "failed", "native_execution_status": "completed",
        "portable_status": "unavailable", "native_candidates": 1, "exported_candidates": 0, "selection_candidates": 0,
        "reason": str(caught.value), "prepared_sha256": digest(refs["run"]), "job_sha256": digest(job_path),
        "constraint_application": {}, "capability_declaration": {"constraints": {}}, "response_enforcement": None,
        "native_outputs": [output], "native_output_context": context, "native_probe_tables": getattr(r, "_probe_tables", {}),
        "rejected_exports": [rejected_export(output, index=0)]})
    study = create_study({"prepared_run": refs["run"], "sources": [{"discovery": str(summary)}]}, run_dir=tmp_path / "study")
    _, [record], _, _ = load_study(study)
    assert record["native_check"]["passed"] is (None if eligibility_only else False)
    route = {"id": "requested-but-unavailable", "at": {"x": 0.}, "direction": {"x": 1.}, "steps": [0.5, 1.], "path_unit": "1"}
    analysis = evaluate_equations(study, {"kind": "interpretation", "ids": [record["id"]], "math": {"forms": ["factor"]}, "paths": [route]},
                                  run_dir=tmp_path / "math")
    result = read_json(analysis / "result.json")
    assert result["results"], result.get("reason")
    [answer] = result["results"]
    assert answer["math"]["outcome"] == "ok" and "prediction" not in answer["math"]
    assert "Confirmed relation prerequisite failure" not in answer["numerical_reason"]
    assert caught.value.stage in answer["numerical_reason"]
    assert answer["native_admission"]["status"] == "rejected"
    saved_path, = result["answers"]
    assert saved_path["status"] == "unavailable" and saved_path["request"] == route

    import csv

    from ml_platform_symbolic import compare_equations, export_outputs

    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[analysis])
    output = export_outputs(comparison, output_dir=tmp_path / "output", figures=False)
    with next((output / "tables").glob("*_path_answers.csv")).open(encoding="utf-8-sig", newline="") as stream:
        [row] = csv.DictReader(stream)
    assert row["saved_answer_id"] == saved_path["id"] and row["analysis_sha256"] == digest(analysis / "result.json")
    assert row["path_id"] == route["id"] and row["answer_status"] == "unavailable"
    assert row["answer_reason"] == saved_path["reason"] and row["prediction"] == ""
    assert route["id"] in (output / "README.txt").read_text(encoding="utf-8")


def test_e2e_policy_archives_original_accepted_point_without_reintroducing_execution(tmp_path):
    from ml_platform_symbolic.engines.base import archive_native_outputs, native_input_context
    from ml_platform_symbolic.engines.e2e import export_candidate

    r = request()
    equation = export_candidate("add,x_0,1.0", VARIABLES, [0.], [1.])
    original = checked_candidate(0, equation, r, lambda X: X[:, 0] + 1.)
    output = native_output(0, r, {"prefix": "add,x_0,1.0", "refinement_type": "NoRef"},
                           candidate=original, semantics={"basis": "E2E original prefix with frozen unit scaler"})
    archive_native_outputs([output], {original.candidate_id: original.equation}, {original.candidate_id + "/response-fit"},
        stage="explicit_response_admission_policy", reason="Originals excluded by explicit response/domain policy")
    assert output["admission"]["status"] == "accepted" and output["admission"]["check"]["passed"]
    assert output["formal_equation"] == original.equation
    context = native_input_context(r, VARIABLES, SCHEMA["target"], normalization={"X_mean": [0.], "X_scale": [1.]})
    output["native_context_sha256"] = value_digest(context)
    declaration = native_declaration(output, SCHEMA, identifier="e2e-archived-original")
    record = {"id": declaration["id"], "kind": "native_result", "native_output_id": output["native_output_id"],
              "formal_declaration": declaration,
              "origin": {"summary": {"native_outputs": [output], "native_output_context": context,
                                      "native_probe_tables": r._probe_tables}}}
    run = analyze_formula(record, run_dir=tmp_path / "math")
    saved, result = read_formula_analysis(run)
    assert result["native_admission"]["status"] == "accepted" and "prediction" not in result
    assert saved["source"]["numerical_availability"]["stage"] == "explicit_response_admission_policy"
    with pytest.raises(ValueError, match="numerical execution is unavailable"):
        bind_formula(run, {}, run_dir=tmp_path / "not-a-policy-bypass")
