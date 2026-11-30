"""Ordinary E2E template dispatch, without importing native torch in unit checks."""
import json
from contextlib import nullcontext
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.engines import e2e
from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryRequest, DiscoveryResult, checked_candidate, native_input_context, native_output
from ml_platform_symbolic.engines.e2e_template import prepare_known_affine
from ml_platform_symbolic.expressions import evaluate, inspect_equation
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction


def request():
    X = np.linspace(-1, 1, 35)[:, None]
    call = {"slot": "h", "args": [{"var": "x"}]}
    template = {
        "coordinate_space": "working",
        "ast": {"op": "add", "args": [{"var": "x"}, {"op": "mul", "args": [{"const": -2}, call]}]},
        "components": {},
        "parameters": {},
        "slots": {
            "h": {
                "arguments": [{"name": "u", "unit": "1"}],
                "unit": "1",
                "allowed_operators": ["mul", "add", "sub", "div"],
                "max_nodes": 20,
            }
        },
        "knowledge": {"kind": "hypothesis", "statement": "Known affine outer"},
    }
    return DiscoveryRequest(
        X,
        X[:, 0] - 2 * 2.3 * X[:, 0],
        np.arange(len(X)),
        [{"id": "x", "column": "x", "unit": "1", "domain": [-1, 1]}],
        {"column": "y", "unit": "1"},
        ["add", "sub", "mul", "div", "exp", "log"],
        {"max_nodes": 30, "response_mode": "search", "probes": [{"x": 1.0}], "response_bounds": [-3.7, -3.5]},
        7,
        {},
        equation_template=template,
    )


def native_stub(monkeypatch, *, empty=False):
    calls, parents = [], []

    def native(proposed, context, _prepared):
        calls.append((proposed, context))
        raw = e2e.export_candidate("mul,0.4,x_0", proposed.variables, [0.0], [2.0])
        parent = checked_candidate(0, raw, proposed, lambda X: 0.4 * X[:, 0] / 2.0, reference="Fixture slot linear coefficient")
        parent.details["refinement_type"] = "NoRef"
        parents.append(deepcopy(parent))
        return DiscoveryResult(
            [] if empty else [parent],
            "failed" if empty else "ok",
            {"complexity_budget": {"max_nodes": proposed.limits["max_nodes"]},
             "native_outputs": [] if empty else [native_output(0, proposed, {"prefix": "mul,0.4,x_0"}, candidate=parent)],
             "native_output_context": native_input_context(proposed, proposed.variables, proposed.target)},
        )

    monkeypatch.setattr(e2e, "_discover", native)
    monkeypatch.setattr(e2e, "torch_thread_scope", lambda options: nullcontext())
    return calls, parents


def test_ordinary_e2e_dispatches_identified_observations_then_original_response_fit(tmp_path, monkeypatch):
    calls, parents = native_stub(monkeypatch)
    r = request()
    saved = deepcopy(r)
    result = e2e.discover(r, DiscoveryContext(tmp_path, assets_dir=tmp_path))
    assert result.status == "ok"
    assert len(calls) == 1
    reduced, native_context = calls[0]
    np.testing.assert_allclose(reduced.y, 2.3 * r.X[:, 0], atol=1e-15)
    assert reduced.X is r.X and reduced.row_ids is r.row_ids
    assert reduced.domain is r.domain and reduced.variables is r.variables
    assert reduced.equation_template is None and reduced.fixed_constants == {}
    assert reduced.limits["response_mode"] == "filter" and reduced.limits["probes"] == []
    assert native_context.checkpoint is None
    candidate = result.candidates[0]
    assert candidate.candidate_id == "0/known-affine-fit"
    assert candidate.origin == "derived" and candidate.native_check["reference_predictions"] is None
    assert candidate.parent == {"candidate_id": "0", "equation_sha256": parents[0].native_check["equation_sha256"]}
    assert candidate.fit["response_fit_applied"] is True
    np.testing.assert_allclose(evaluate(candidate.equation, r.X, r.variables), r.y, atol=2e-6)
    archive = json.loads((tmp_path / "known_affine_native/candidates.json").read_text())
    assert archive[0]["equation"] == parents[0].equation
    native_summary = json.loads((tmp_path / "known_affine_native/summary.json").read_text())
    original = native_summary["native_outputs"][0]["admission"]
    assert original["checked_equation"] == archive[0]["equation"]
    assert original["check"]["equation_sha256"] == candidate.parent["equation_sha256"]
    assert original["check"]["probe_table_id"] in native_summary["native_probe_tables"]
    assert result.summary["decoder_conditioned_on_outer_ast"] is False
    assert result.summary["decoder_conditioned_on_response"] is False
    assert r.equation_template == saved.equation_template
    np.testing.assert_array_equal(r.y, saved.y)
    schema = {"variables": r.variables, "target": r.target, "feature_ranges": [[-1, 1]]}
    path = save_prediction(tmp_path / "saved.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": candidate.equation}, schema, {"native_check": candidate.native_check, "coefficient_unit_inference": candidate.coefficient_unit_inference}))
    np.testing.assert_array_equal(
        load_prediction(path).predict(pd.DataFrame(r.X, columns=["x"])), evaluate(candidate.equation, r.X, r.variables)
    )


def test_rejected_slot_keeps_its_checked_state_when_formal_view_uses_the_outer_response(tmp_path, monkeypatch):
    from ml_platform_symbolic.engines.base import ExportError

    r = request()
    def native(proposed, context, _prepared):
        slot = e2e.export_candidate("x_0", proposed.variables, [0.0], [1.0])
        with pytest.raises(ExportError) as rejected:
            checked_candidate(0, slot, proposed, lambda X: X[:, 0] + 10)
        output = native_output(0, proposed, {"prefix": "x_0"}, error=rejected.value,
                               semantics={"basis": "fixture slot expression"})
        return DiscoveryResult([], "failed", {"native_outputs": [output],
            "native_output_context": native_input_context(proposed, proposed.variables, proposed.target)})

    monkeypatch.setattr(e2e, "_discover", native)
    monkeypatch.setattr(e2e, "torch_thread_scope", lambda opts: nullcontext())
    result = e2e.discover(r, DiscoveryContext(tmp_path, assets_dir=tmp_path))
    [output] = result.summary["native_outputs"]
    assert output["admission"]["status"] == "rejected" and not result.candidates
    slot = output["admission"]["checked_equation"]
    whole = output["formal_equation"]
    np.testing.assert_allclose(evaluate(slot, r.X, r.variables), r.X[:, 0])
    np.testing.assert_allclose(evaluate(whole, r.X, r.variables), -r.X[:, 0])


def test_actual_exported_normalization_and_source_budget_are_preserved(tmp_path, monkeypatch):
    native_stub(monkeypatch)
    r = request()
    r.limits["max_nodes"] = 11
    reduced, plan = prepare_known_affine(r, DiscoveryContext(tmp_path))
    assert reduced.limits["max_nodes"] == 7
    result = e2e.discover(r, DiscoveryContext(tmp_path, assets_dir=tmp_path))
    eq = result.candidates[0].equation
    assert inspect_equation(eq, r.variables)["n_nodes"] == 11
    normalization = [p for p in eq["parameters"].values() if p.get("origin") == "train_normalization"]
    assert sorted(p["value"] for p in normalization) == [0.0, 2.0]
    assert all(p["trainable"] is False for p in normalization)
    r.limits["max_nodes"] = 10
    result = e2e.discover(r, DiscoveryContext(tmp_path / "small", assets_dir=tmp_path))
    assert not result.candidates
    assert "complexity" in result.summary["attempts"][0]["reason"]


def test_identical_shared_calls_use_one_fitted_vector_and_mse_identity(tmp_path, monkeypatch):
    native_stub(monkeypatch)
    r = request()
    call = {"slot": "h", "args": [{"var": "x"}]}
    r.equation_template["ast"] = {"op": "add", "args": [deepcopy(call), deepcopy(call)]}
    r.y = 4.6 * r.X[:, 0]
    r.limits.update(max_nodes=15, response_bounds=[4.5, 4.7])
    proposed, plan = prepare_known_affine(r, DiscoveryContext(tmp_path))
    assert plan["calls"] == 2 and proposed.limits["max_nodes"] == 7
    for values in [np.zeros(len(r.y)), np.ones(len(r.y)), np.sin(r.X[:, 0])]:
        assert np.mean((2 * values - r.y) ** 2) == pytest.approx(4 * np.mean((values - proposed.y) ** 2))
    result = e2e.discover(r, DiscoveryContext(tmp_path, assets_dir=tmp_path))
    assert len([p for p in result.candidates[0].equation["parameters"].values() if p["trainable"]]) == 1


@pytest.mark.parametrize(
    "mode",
    [
        "variable_slope",
        "nonlinear",
        "different_binding",
        "unknown_coefficient",
        "zero_slope",
        "invalid_offset",
        "multiple_slots",
        "nonunit",
        "missing_normalization_ops",
    ],
)
def test_unsupported_rejected_before_native(tmp_path, monkeypatch, mode):
    calls, _ = native_stub(monkeypatch)
    r = request()
    ast = r.equation_template["ast"]
    if mode == "variable_slope":
        ast["args"][1]["args"][0] = {"var": "x"}
    if mode == "nonlinear":
        r.equation_template["ast"] = {"op": "exp", "args": [ast]}
    if mode == "different_binding":
        ast["args"][1]["args"][1]["args"] = [{"op": "mul", "args": [{"const": 2}, {"var": "x"}]}]
    if mode == "unknown_coefficient":
        ast["args"][1]["args"][0] = {"param": "a"}
        r.equation_template["parameters"] = {"a": {"value": 2.0, "trainable": True, "unit": "1"}}
    if mode == "zero_slope":
        ast["args"][1]["args"][0] = {"const": 0}
    if mode == "invalid_offset":
        ast["args"][0] = {"op": "log", "args": [{"var": "x"}]}
    if mode == "multiple_slots":
        r.equation_template["slots"]["g"] = deepcopy(r.equation_template["slots"]["h"])
    if mode == "nonunit":
        r.variables[0]["unit"] = "m"
    if mode == "missing_normalization_ops":
        r.equation_template["slots"]["h"]["allowed_operators"] = ["mul"]
    with pytest.raises((ValueError, NotImplementedError)):
        e2e.discover(r, DiscoveryContext(tmp_path, assets_dir=tmp_path))
    assert calls == []


def test_float64_observation_reconstruction_is_separate_from_constant_problem(tmp_path):
    r = request()
    r.y = np.ones(len(r.y))
    r.equation_template["ast"]["args"][0] = {"const": 1e30}
    with pytest.raises(ValueError, match="resolution"):
        e2e.validate_request(r, DiscoveryContext(tmp_path))
    r = request()
    r.equation_template["ast"] = {"slot": "h", "args": [{"var": "x"}]}
    r.limits.update(probes=[], response_bounds=[None, None])
    r.y = np.zeros(len(r.y))
    e2e.validate_request(r, DiscoveryContext(tmp_path))
    r.y = np.ones(len(r.y))
    e2e.validate_request(r, DiscoveryContext(tmp_path))


def test_source_conversion_counts_every_call_and_the_target_only_once(tmp_path, monkeypatch):
    calls, _ = native_stub(monkeypatch)
    r = request()
    call = {"slot": "h", "args": [{"var": "x"}]}
    r.equation_template["ast"] = {"op": "add", "args": [deepcopy(call), deepcopy(call)]}
    r.equation_template["slots"]["h"]["max_nodes"] = 7
    r.y = 4.6 * r.X[:, 0]
    r.limits.update(max_nodes=21, response_bounds=[4.5, 4.7])
    scale = {"problem_unit": "1", "source_unit": "pct", "scale": 0.01, "offset": 0.0}
    provenance = {"unit_coordinates": {"columns": {"x": scale, "y": scale}}}
    ctx = DiscoveryContext(tmp_path, assets_dir=tmp_path, provenance=provenance)
    reduced, plan = prepare_known_affine(r, ctx)
    assert reduced.limits["max_nodes"] == 9
    assert plan["slot_working_node_budget"] == 7
    assert plan["fixed_outer_source_nodes"] == 3
    result = e2e.discover(r, ctx)
    assert len(calls) == 1 and result.status == "ok"
    candidate = result.candidates[0]
    np.testing.assert_allclose(evaluate(candidate.equation, r.X, r.variables), r.y, atol=2e-6)
    assert candidate.details["source_n_nodes"] == 21
    schema = {**provenance, "variables": r.variables, "target": r.target, "feature_ranges": [[-1, 1]]}
    model = load_prediction(save_prediction(tmp_path / "percent.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": candidate.equation}, schema, {})))
    np.testing.assert_allclose(model.predict(pd.DataFrame(r.X * 100, columns=["x"])), r.y * 100, atol=2e-4)


def test_frozen_affine_chart_counts_the_known_offset_and_the_slot(tmp_path, monkeypatch):
    from ml_platform_symbolic.coordinates import source_equation

    native_stub(monkeypatch)
    r = request()
    r.limits["max_nodes"] = 19
    source = {"id": "source", "column": "raw", "unit": "1"}
    geometry = {
        "source_variables": [source],
        "map": {
            "kind": "affine_chart",
            "source_columns": ["raw"],
            "target_columns": ["x"],
            "forward": {"matrix": [[2.0]], "offset": [0.25]},
        },
    }
    ctx = DiscoveryContext(tmp_path, assets_dir=tmp_path, provenance={"input_geometry": geometry})
    reduced, plan = prepare_known_affine(r, ctx)
    assert plan["fixed_outer_source_nodes"] == 8 and reduced.limits["max_nodes"] == 11
    result = e2e.discover(r, ctx)
    candidate = result.candidates[0]
    assert candidate.details["source_n_nodes"] == 19
    equation, variables = source_equation(candidate.equation, plan["coordinate_context"])
    np.testing.assert_allclose(evaluate(equation, (r.X - 0.25) / 2, variables), r.y, atol=2e-6)


def test_outside_original_domain_is_rejected_early(tmp_path, monkeypatch):
    calls, _ = native_stub(monkeypatch)
    r = request()
    r.variables[0]["domain"] = [-0.5, 0.5]
    with pytest.raises(ValueError):
        e2e.discover(r, DiscoveryContext(tmp_path, assets_dir=tmp_path))
    assert calls == []


def test_decoder_applies_the_source_and_working_limits_independently():
    from types import SimpleNamespace

    from ml_platform_symbolic.engines.e2e_prefix import PrefixMask

    torch = pytest.importorskip("torch")
    tokens = {name: i for i, name in enumerate(("<EOS>", "mul", "1", "x_0"))}
    env = SimpleNamespace(
        equation_word2id=tokens,
        equation_encoder=SimpleNamespace(all_operators={"mul": 2}),
        float_encoder=SimpleNamespace(mantissa_len=1),
    )
    prefix = torch.tensor([[tokens["<EOS>"], tokens["mul"], tokens["1"]]])
    logits = torch.zeros((1, len(tokens)))
    for source, working, expected in [(9, 7, True), (8, 20, False), (20, 6, False)]:
        mask = PrefixMask(env, source, local_max_nodes=working, variable_costs={"x_0": 7})
        masked = mask(prefix, logits, remaining=3)
        assert bool(torch.isfinite(masked[0, tokens["x_0"]])) is expected
        assert torch.isfinite(masked[0, tokens["1"]])


def test_decoder_can_finish_with_two_different_normalization_costs():
    from types import SimpleNamespace

    from ml_platform_symbolic.engines.e2e_prefix import PrefixMask

    torch = pytest.importorskip("torch")
    tokens = {name: i for i, name in enumerate(("<EOS>", "mul", "x_0", "x_1"))}
    env = SimpleNamespace(
        equation_word2id=tokens,
        equation_encoder=SimpleNamespace(all_operators={"mul": 2}),
        float_encoder=SimpleNamespace(mantissa_len=1),
    )
    mask = PrefixMask(env, 13, local_max_nodes=7, variable_costs={"x_0": 7, "x_1": 5},
                      local_variable_costs={"x_0": 1, "x_1": 5})
    logits = torch.zeros((1, len(tokens)))
    first = mask(torch.tensor([[tokens["<EOS>"]]]), logits, remaining=5)
    assert torch.isfinite(first[0, tokens["mul"]])
    prefix = torch.tensor([[tokens["<EOS>"], tokens["mul"], tokens["x_0"]]])
    second = mask(prefix, logits, remaining=3)
    assert torch.isfinite(second[0, tokens["x_1"]]) and not torch.isfinite(second[0, tokens["x_0"]])


@pytest.mark.native
def test_native_known_affine_source_and_working_limits(tmp_path):
    from pathlib import Path

    pytest.importorskip("symbolicregression")
    assets = Path("pretrained/e2e").resolve()
    if not (assets / "manifest.json").is_file():
        pytest.skip("Pinned E2E assets required")
    r = request()
    call = {"slot": "h", "args": [{"var": "x"}]}
    r.equation_template["ast"] = {"op": "add", "args": [deepcopy(call), deepcopy(call)]}
    r.equation_template["slots"]["h"]["max_nodes"] = 13
    r.y = 4.6 * r.X[:, 0]
    r.limits.update(max_nodes=33, response_bounds=[4.5, 4.7])
    r.options.update(beam_size=20, n_trees_to_refine=12, refinement_seconds=3, max_generated_output_len=64)
    scale = {"problem_unit": "1", "source_unit": "pct", "scale": 0.01, "offset": 0.0}
    ctx = DiscoveryContext(tmp_path, assets_dir=assets, provenance={"unit_coordinates": {"columns": {"x": scale, "y": scale}}})
    result = e2e.discover(r, ctx)
    native = json.loads((tmp_path / "known_affine_native/summary.json").read_text())
    budget = native["complexity_budget"]
    assert budget["slot_working_max_nodes"] == 13 and budget["max_nodes"] == 15
    assert budget["variable_token_costs"] == {"x_0": 7} and budget["output_cost"] == 0
    assert budget["processed_rows"] and budget["masked_token_choices"]
    assert result.status == "ok" and result.candidates
    assert all(c.details["source_n_nodes"] <= 33 for c in result.candidates)
    assert min(np.sqrt(np.mean((evaluate(c.equation, r.X, r.variables) - r.y) ** 2))
               for c in result.candidates) < 1e-4


def test_no_native_pool_no_fallback_and_completed_fit_checkpoint(tmp_path, monkeypatch):
    native_stub(monkeypatch, empty=True)
    r = request()
    result = e2e.discover(r, DiscoveryContext(tmp_path / "empty", assets_dir=tmp_path))
    assert result.status == "failed" and not result.candidates
    assert result.summary["termination"] == "no_native_slot_candidates"
    native_stub(monkeypatch)
    checkpoints = []
    result = e2e.discover(r, DiscoveryContext(tmp_path / "done", assets_dir=tmp_path, checkpoint=checkpoints.append))
    assert checkpoints and checkpoints[0].candidates[0].candidate_id.endswith("/known-affine-fit")

    def unavailable(_snapshot):
        raise OSError("checkpoint disk unavailable")

    interrupted_save = e2e.discover(r, DiscoveryContext(tmp_path / "no-save", assets_dir=tmp_path, checkpoint=unavailable))
    assert interrupted_save.status == result.status == "ok" and interrupted_save.candidates == result.candidates
    assert interrupted_save.summary["checkpoint_error"] == "OSError: checkpoint disk unavailable"

    calls, _ = native_stub(monkeypatch)
    result = e2e.discover(r, DiscoveryContext(tmp_path / "expired", assets_dir=tmp_path, deadline=0.0))
    assert result.status == "partial" and result.summary["unattempted_candidates"] == 1


def test_original_outer_operation_order_roundtrip_prevents_false_equivalence(tmp_path):
    r = request()
    call = {"slot": "h", "args": [{"var": "x"}]}
    r.equation_template["ast"] = {
        "op": "sub",
        "args": [{"op": "add", "args": [call, {"const": 1e16}]}, {"const": 1e16}],
    }
    r.y = np.ones(len(r.y))
    with pytest.raises(ValueError, match="resolution"):
        e2e.validate_request(r, DiscoveryContext(tmp_path))


def test_forbidden_variables_in_known_outer_are_not_deferred_to_post_filter(tmp_path, monkeypatch):
    calls, _ = native_stub(monkeypatch)
    r = request()
    r.limits["allowed_variables"] = []
    with pytest.raises(NotImplementedError, match="Known outer AST references forbidden"):
        e2e.discover(r, DiscoveryContext(tmp_path, assets_dir=tmp_path))
    assert calls == []


def test_explicit_original_hard_enforcement_is_not_leaked_into_internal_filter(tmp_path, monkeypatch):
    calls, _ = native_stub(monkeypatch)
    r = request()
    r.limits["response_enforcement"] = "hard"
    result = e2e.discover(r, DiscoveryContext(tmp_path, assets_dir=tmp_path))
    assert result.candidates
    assert calls[0][0].limits["response_enforcement"] is None
    assert r.limits["response_enforcement"] == "hard"
    assert result.candidates[0].fit["finite_point_feasible"] is True
    assert result.summary["attempts"][0]["solver"]["solver"] == "SLSQP"
