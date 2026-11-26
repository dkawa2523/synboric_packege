from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.engines.base import Candidate, DiscoveryContext, DiscoveryRequest
from ml_platform_symbolic.engines.e2e import export_candidate, validate_request
from ml_platform_symbolic.engines.e2e_response import fit_responses, prepare_response_fit
from ml_platform_symbolic.expressions import evaluate
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction


def request(limits,options=None):
 X=np.linspace(-1,1,20)[:,None]
 return DiscoveryRequest(X,-2*X[:,0],np.arange(20),[{'id':'x0','column':'x','unit':'1','domain':[-2,2]}],{'column':'y','unit':'1'},['add','mul','sub','div'],{'max_nodes':40,'response_mode':'search',**limits},17,options or {})


def candidate(r,text,name='raw',kind='NoRef'):
 return Candidate(name,'e2e',17,export_candidate(text,r.variables,[0.],[1.]),{'passed':True,'refinement_type':kind})


def fit(r,pool,tmp_path):
 return fit_responses(pool,r,DiscoveryContext(tmp_path),prepare_response_fit(r))


def test_response_coefficient_search_changes_fit_not_native_and_saves(tmp_path):
 r=request({'response_checks':[{'feature':'x','order':1,'sign':1,'step':.1,'tolerance':1e-10,'points':[{'x':-.5},{'x':.5}]}]})
 pool=[candidate(r,'mul,-2.0,x_0')]
 original=deepcopy(pool)
 variants,meta=fit(r,pool,tmp_path)
 assert len(variants)==1 and meta['supplied']==meta['attempted']==1
 assert not meta['decoder_conditioned_on_response'] and pool==original
 v=variants[0]
 assert v.equation['arithmetic']=='strict_real'
 assert v.native_check['finite_point_feasible']
 assert 'not native predictor parity' in v.native_check['kind']
 assert not np.allclose(evaluate(v.equation,r.X,r.variables),evaluate(pool[0].equation,r.X,r.variables))
 schema={'variables':r.variables,'target':r.target,'feature_ranges':[[-1,1]]}
 save_prediction(tmp_path/'derived.json', Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": v.equation}, schema, {}))
 np.testing.assert_allclose(load_prediction(tmp_path/'derived.json').predict(pd.DataFrame({'x':r.X[:,0]})),evaluate(v.equation,r.X,r.variables))
 for name in ['x0_mean','x0_scale']:
  assert v.equation['parameters'][name]==pool[0].equation['parameters'][name]


def test_all_supplied_structures_attempted_and_impossible_fixed_retained(tmp_path):
 r=request({'probes':[{'x':0.}],'response_bounds':[1.,1.]})
 r.y[:]=0
 pool=[candidate(r,'0','best-raw'),candidate(r,'2.0','flexible','BFGS')]
 variants,meta=fit(r,pool,tmp_path)
 assert meta['supplied']==meta['attempted']==2 and meta['accepted']==1
 assert variants[0].native_check['parent_id']=='flexible'
 assert meta['attempts'][0]['status']=='no_accepted_fit'
 assert 'fixed-parameter' in meta['attempts'][0]['reason']
 assert pool[0].equation['ast']=={'const':0.0}


def test_contradiction_and_unbounded_probe_rejected_before_native(tmp_path):
 r=request({'probes':[{'x':0.}],'response_bounds':[2.,1.]})
 with pytest.raises(ValueError,match='Contradictory'):
  validate_request(r,DiscoveryContext(tmp_path))
 r.limits['response_bounds']=[None,None]
 with pytest.raises(NotImplementedError,match='finite bound'):
  validate_request(r,DiscoveryContext(tmp_path))


def test_feasible_best_not_reported_as_converged(tmp_path):
 r=request({'probes':[{'x':0.}],'response_bounds':[0.,2.]},{'response_max_nfev':1})
 variants,meta=fit(r,[candidate(r,'1.0')],tmp_path)
 assert len(variants)==1
 assert variants[0].native_check['finite_point_feasible'] is True
 assert variants[0].native_check['solver_converged'] is False


def test_fixed_feasible_has_no_solver_success(tmp_path):
 r=request({'probes':[{'x':0.}],'response_bounds':[0.,0.]})
 variants,meta=fit(r,[candidate(r,'0')],tmp_path)
 assert variants[0].native_check['solver_converged'] is None


def test_entire_stencil_must_be_inside_joint_domain():
 r=request({'response_checks':[{'feature':'x','order':1,'sign':1,'step':.1,'tolerance':0.,'points':[{'x':1.}]}]})
 r.domain={'kind':'box','columns':['x'],'bounds':[[-1,1]]}
 with pytest.raises(ValueError,match='stencil outside'):
  prepare_response_fit(r)


def test_filter_path_unchanged_and_deadline_does_not_hide_unattempted(tmp_path):
 r=request({'probes':[{'x':0.}],'response_bounds':[0.,0.]})
 r.limits['response_mode']='filter'
 assert prepare_response_fit(r) is None
 r.limits['response_mode']='search'
 pool=[candidate(r,'0','a'),candidate(r,'1.0','b')]
 original=deepcopy(pool)
 variants,meta=fit_responses(pool,r,DiscoveryContext(tmp_path,deadline=0.),prepare_response_fit(r))
 assert variants==[] and pool==original
 assert meta['supplied']==2 and meta['attempted']==0 and not meta['complete']
 assert all(x['status']=='not_attempted_deadline' for x in meta['attempts'])


@pytest.mark.parametrize("present", [False, True])
def test_optional_size_limit_matches_native_unbounded_semantics(tmp_path, present):
 r=request({'probes':[{'x':0.}],'response_bounds':[0.,0.]})
 if present:
  r.limits['max_nodes']=None
 else:
  r.limits.pop('max_nodes')
 variants,meta=fit(r,[candidate(r,'0')],tmp_path)
 assert len(variants)==1 and meta['accepted']==1
 assert variants[0].native_check['source_n_nodes']==1


@pytest.mark.native
@pytest.mark.parametrize("require_proof", [False, True])
def test_e2e_checkpoints_exported_candidates_then_completed_hard_fit(tmp_path, require_proof):
    import json

    from ml_platform_symbolic import (
     compare_equations,
     export_outputs,
     prepare_problem,
     run_discovery,
     select_representatives,
    )
    from ml_platform_symbolic.config import _resolve_config
    from ml_platform_symbolic.data import prepare, read_json, write_json
    from ml_platform_symbolic.engines.e2e import discover
    from ml_platform_symbolic.engines.progress import load_progress, save_progress
    from ml_platform_symbolic.engines.runner import (
     _finalize_discovery,
     _persist_result,
     discovery_job,
     discovery_request,
    )
    from ml_platform_symbolic.equation_evaluation import create_study, load_study
    from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction


    pytest.importorskip("symbolicregression")
    assets = Path("pretrained/e2e").resolve()
    if not (assets / "manifest.json").is_file():
        pytest.skip("fixed E2E assets unavailable")
    r = request({"probes": [{"x": 0.}], "response_bounds": [-20., 20.]},
                {"beam_size": 3, "n_trees_to_refine": 2, "refinement_seconds": 0.5})
    if require_proof:
        r.options["rational_domain_admission"] = {
            "column": "x", "interval": [-1., 1.], "max_calls": 1000, "max_total_operations": 1000000,
        }
    x = np.concatenate((r.X[:, 0], np.linspace(0.1, 0.9, 10), np.linspace(-0.9, -0.1, 10)))
    table = pd.DataFrame({"sample_id": [f"r{i}" for i in range(len(x))], "x": x, "y": -2 * x})
    table.to_csv(tmp_path / "table.csv", index=False)
    table[["sample_id"]].assign(partition=["train"] * len(r.X) + ["selection"] * 10 + ["final"] * 10).to_csv(
        tmp_path / "split.csv", index=False,
    )
    config = {'data': {'local_path': str(tmp_path / 'table.csv'), 'target_column': 'y', 'feature_columns': ['x'], 'units': {'x': '1', 'y': '1'}, 'domain': {'x': [-2, 2]}}, 'split': {'file': str(tmp_path / 'split.csv')}, 'search': {'engines': ['e2e'], 'seeds': [r.seed], 'response_mode': 'search', 'engine_options': {'e2e': r.options}}, 'requirements': {'max_nodes': 40, 'require_units': False, 'allowed_operators': r.operators, 'required_responses': {'points': r.limits['probes'], 'bounds': r.limits['response_bounds']}}}
    # The direct adapter fixture exercises its default enforcement, while the
    # public worker below freezes the same hard intent at the public boundary.
    cfg = _resolve_config({
        "data": deepcopy(config["data"]),
        "split": deepcopy(config["split"]),
        "search": {
            "engines": ["e2e"], "seeds": [r.seed], "response_mode": "search",
            "engine_options": {"e2e": r.options}, "operators": r.operators,
        },
        "constraints": {
            "max_nodes": 40, "require_units": False,
            "probes": r.limits["probes"], "response_bounds": r.limits["response_bounds"],
        },
    })
    refs = prepare(cfg, tmp_path / "prepared")
    provenance = read_json(refs["run"])
    job = discovery_job(refs, provenance, "e2e", r.seed)
    path = write_json(tmp_path / "job.json", job)
    r = discovery_request(job)
    snapshots = []

    def checkpoint(snapshot):
        snapshots.append(snapshot)
        return save_progress(path, snapshot, {})

    context = DiscoveryContext(tmp_path, assets_dir=assets, checkpoint=checkpoint)
    result = discover(r, context)
    stages = [snapshot.summary["checkpoint_stage"] for snapshot in snapshots]
    assert result.candidates and "response_fit" in stages
    for evidence in [*snapshots, result]:
        for candidate in evidence.candidates:
            assert candidate.native_check["response_fit_applied"] is (candidate.native_check["refinement_type"] == "response-fit")
    if require_proof:
        assert set(stages) == {"response_fit"}
        assert all(c.native_check["rational_domain_admission"]["proof"]["status"] == "safe"
                   for snapshot in snapshots for c in snapshot.candidates)
    else:
        assert stages[0] == "native_refinement"
        assert stages.index("native_export") < stages.index("response_fit")
    response = snapshots[stages.index("response_fit")]
    assert any(c.native_check.get("finite_point_feasible") for c in response.candidates)
    for snapshot in (item for item in snapshots if "response_fit" in item.summary):
        assert snapshot.status == "partial" and not snapshot.summary["response_fit"]["complete"]
        assert all(c.native_check.get("passed") for c in snapshot.candidates)
    saved, _, _ = load_progress(path, r.variables)
    assert {c.native_check["response_fit_applied"] for c in saved.candidates} == ({True} if require_proof else {False, True})

    summary = _persist_result(result, path, job, r, context, None, r.operators)
    records = [json.loads(line) for line in Path(summary["portable_candidates"]).read_text().splitlines()]
    assert {row["native_check"]["response_fit_applied"] for row in records} == ({True} if require_proof else {False, True})
    if not require_proof:
        summary_path = _finalize_discovery(summary, path, job)["summary"]
        sources = [{"discovery": str(summary_path), "prepared_run": refs["run"]}]
        study = create_study({"prepared_run": refs["run"], "sources": sources}, run_dir=tmp_path / "study")
        _, records, rows, _ = load_study(study)
        verified = {record["id"]: record["native_check"]["response_fit_applied"] for record in records}
        original = [row for row in rows if not verified[row["id"]]
                    and row["requirement_failures"] == ["native_response_fit:not_applied"]]
        assert original and all(not row["eligible"] and row["metrics"]["selection"]["rmse"] is not None for row in original)
        compared = compare_equations(study, run_dir=tmp_path / "comparison", by_method=True)
        displayed = read_json(compared / "comparison.json")["display_ids"]
        assert displayed and all(verified[candidate_id] for candidate_id in displayed)

        # The checkpoint oracle above calls the adapter directly. Exercise the
        # same frozen problem through the public preparation and real worker too.
        public_root = tmp_path / "public-worker"
        public_config = deepcopy(config)
        public_config["model_assets"] = {"e2e": {"manifest_file": str(assets / "manifest.json")}}
        public_refs = prepare_problem(public_config, run_dir=public_root / "prepared")
        discovery = run_discovery(public_refs, "e2e", r.seed, public_root / "discover")
        worker_summary = read_json(discovery["summary"])
        assert worker_summary["status"] == "ok" and worker_summary["native_execution_status"] == "completed", worker_summary
        assert worker_summary["worker_returncode"] == 0
        worker_job = read_json(public_root / "discover/job.json")
        assert worker_job["engine"] == "e2e" and worker_job["seed"] == r.seed
        assert worker_job["train"] == public_refs["train"]
        assert worker_job["asset_manifest"] == str(assets / "manifest.json")
        assert worker_job["options"] == worker_summary["resolved_native_profile"]["options"] == job["options"]
        # Public input freezes the same hard intent instead of relying on the
        # E2E adapter's default used by the direct numerical fixture above.
        assert job["limits"]["response_enforcement"] is None
        assert worker_job["limits"]["response_enforcement"] == "hard"
        assert worker_summary["response_enforcement"]["effective"] == read_json(summary_path)["response_enforcement"]["effective"] == "hard"
        assert {key: value for key, value in worker_job["limits"].items() if key != "response_enforcement"} == {
            key: value for key, value in job["limits"].items() if key != "response_enforcement"}
        assert worker_job["operators"] == job["operators"]
        assert worker_job["max_export_candidates"] == job["max_export_candidates"]
        assert worker_job["candidate_pool_policy"] == job["candidate_pool_policy"] == "all"
        assert worker_summary["input_rows"] == worker_summary["native_effective_rows"] == len(r.X) == 20
        assert worker_summary["native_input_columns"] == ["x"]
        assert worker_summary["candidate_pool"]["limit"] is None
        assert not worker_summary["candidate_pool"]["discarded_from_comparison_ids"]
        with np.load(worker_job["train"]) as train:
            np.testing.assert_array_equal(train["row_ids"], table.sample_id.iloc[:20])
            np.testing.assert_array_equal(train["X"], r.X)
            np.testing.assert_array_equal(train["y"], r.y)
        public_study = create_study({"prepared_run": public_refs["run"],
            "sources": [{"discovery": discovery["summary"]}], "purpose": "local_prediction",
            "final_history": "known_exposed"}, run_dir=public_root / "study")
        public_context, public_records, public_rows, public_arrays = load_study(public_study)
        assert len(public_records) == worker_summary["exported_candidates"] == worker_summary["candidate_pool"]["emitted"] == worker_summary["candidate_pool"]["retained"]
        np.testing.assert_array_equal(public_arrays["train_ids"], table.sample_id.iloc[:20])
        np.testing.assert_array_equal(public_arrays["selection_ids"], table.sample_id.iloc[20:30])
        # Final remains available for a later explicit audit; it is not scored here.
        assert public_context["prepared"]["final"] == public_refs["final"]
        assert all("final" not in key.split("_") for key in public_arrays)
        assert all("final" not in row["metrics"] for row in public_rows)
        representatives = select_representatives(public_records, public_rows)
        assert set(representatives) == {("e2e", r.seed)}
        selected, _ = representatives[("e2e", r.seed)]
        assert selected["native_check"]["response_fit_applied"]
        public_comparison = compare_equations(public_study, run_dir=public_root / "comparison", by_method=True)
        assert read_json(public_comparison / "comparison.json")["display_ids"] == [selected["id"]]
        output = export_outputs(public_comparison, output_dir=public_root / "output", figures=False)
        assert len(pd.read_csv(output / "tables/subjects.csv")) == len(public_records)
        index = next(index for index, record in enumerate(public_records) if record["id"] == selected["id"])
        bundle = save_prediction(public_root / "prediction.json", Prediction(selected, selected["origin"]))
        predictor = load_prediction(bundle)
        for partition in ("train", "selection"):
            values, valid = predictor.evaluate_working(public_arrays[partition + "_X"])
            np.testing.assert_array_equal(values, public_arrays[f"c{index}_{partition}_prediction"])
            np.testing.assert_array_equal(valid, public_arrays[f"c{index}_{partition}_valid"])
        assert not list(tmp_path.rglob("final_access.json"))
