"""The same finite conditions guide search and remain independently testable."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from ml_platform_symbolic.config import resolve_config
from ml_platform_symbolic.constraints import prediction_constraints
from ml_platform_symbolic.expressions import evaluate, parse_expression
from ml_platform_symbolic.response_search import compile_response_constraints, response_penalty


@pytest.mark.parametrize("measurement,count,expected", [
    ("direct", 0, False), ("direct", 5, True),
    ("finite_witness", 0, None), ("finite_witness", 3, True), ("unknown", None, None),
])
def test_observed_constraint_activity_preserves_its_measurement_across_checkpoint(tmp_path, measurement, count, expected):
    import hashlib
    import json

    from ml_platform_symbolic.engines.base import DiscoveryResult, constraint_activity, result_evidence
    from ml_platform_symbolic.engines.progress import load_progress, save_progress

    fact = constraint_activity(measurement, count, unit="recorded probe events",
                               stage="search_fitness", source="test objective observation")
    assert fact["evaluated"] is expected
    summary = {"constraint_activity": {"required_responses": fact}, "native_execution_status": "running"}
    result = DiscoveryResult([], "partial", summary)
    job = tmp_path / "job.json"
    job.write_text('{"variables": []}')
    assert save_progress(job, result, {}, {})
    restored, _, _ = load_progress(job, [])
    assert restored.summary["constraint_activity"]["required_responses"] == fact
    fact["evaluated"] = expected is not True
    with pytest.raises(ValueError, match="contradicts"):
        result_evidence(result, {}, [])
    with pytest.raises(ValueError, match="contradicts"):
        save_progress(job, result, {}, {})

    path = tmp_path / "completed_progress.json"
    record = json.loads(path.read_text())
    record["payload"]["summary"]["constraint_activity"]["required_responses"] = fact
    encoded = json.dumps(record["payload"], allow_nan=False, sort_keys=True).encode()
    record["sha256"] = hashlib.sha256(encoded).hexdigest()
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="contradicts"):
        load_progress(job, [])


@pytest.mark.parametrize("changes", [
    {"count": -1}, {"count": True}, {"count": 1.5}, {"count": None}, {"measurement": "claimed"},
    {"measurement": "unknown", "count": 0}, {"source": ""}, {"stage": ""}, {"stage": "postcheck"}, {"unit": None}, {"evaluated": 1},
])
def test_observed_constraint_activity_rejects_unmeasured_or_inconsistent_claims(changes):
    from ml_platform_symbolic.engines.base import constraint_activity, validate_constraint_activity

    fact = constraint_activity("direct", 1, unit="callback calls", stage="coefficient_optimization", source="counter")
    with pytest.raises(ValueError):
        validate_constraint_activity({"required_responses": {**fact, **changes}})
    with pytest.raises(ValueError, match="never started"):
        validate_constraint_activity({"required_responses": fact}, native_execution_status="not_started")


def test_exact_response_points_survive_preparation_and_bind_search_evidence(synthetic_problem, tmp_path):
    import json
    from fractions import Fraction

    from ml_platform_symbolic import prepare_problem
    from ml_platform_symbolic.candidate_pool import search_activity_checks
    from ml_platform_symbolic.data import read_json
    from ml_platform_symbolic.engines.runner import discovery_job, discovery_request

    synthetic_problem["search"]["engines"] = ["pysr"]
    synthetic_problem["requirements"]["required_responses"] = {"points": [{"x": "EXACT_POINT"}], "bounds": [-50, 50]}
    jobs = []
    for index, authored in enumerate(("0.500000000000000001", "0.500000000000000002")):
        config = tmp_path / f"problem-{index}.json"
        config.write_text(json.dumps(synthetic_problem).replace('"EXACT_POINT"', authored), encoding="utf-8")
        refs = prepare_problem(config, run_dir=tmp_path / f"prepared-{index}")
        job = discovery_job(refs, read_json(refs["run"]), "pysr", 42)
        compiled = compile_response_constraints(discovery_request(job, record_use=False))
        assert compiled["points"] == [[0.5]]
        assert compiled["exact_points"] == [[str(Fraction(authored))]]
        jobs.append(job)
    application = {"response_enforcement": {"effective": "hard", "stage": "search_fitness"}}
    [check] = search_activity_checks({}, jobs[0]["limits"], application, source_constraints=jobs[1]["limits"])
    assert check["status"] == "not_established"


def test_additional_study_postcheck_keeps_exact_authored_points_and_threshold(synthetic_problem, tmp_path):
    import json

    from ml_platform_symbolic import create_study
    from ml_platform_symbolic.equation_evaluation.api import load_study

    plan = {"problem": synthetic_problem, "sources": [{"manual": {"id": "line", "expression": "x"}}],
            "additional_constraints": {"probes": [{"x": "PROBE"}], "response_bounds": ["LOWER", None]}}
    source = tmp_path / "study.json"
    serialized = json.dumps(plan).replace('"PROBE"', "1.000000000000000001").replace('"LOWER"', "1.000000000000000002")
    source.write_text(serialized, encoding="utf-8")
    study = create_study(source, run_dir=tmp_path / "study")
    context, _, [row], _ = load_study(study)
    projected = context["constraint_application"]["additional_response_constraints"]
    assert projected["probes"] == [{"x": 1.0}] and projected["response_bounds"] == [1.0, None]
    assert projected["exact_probes"] == [["1000000000000000001/1000000000000000000"]]
    [check] = [item for item in row["checks"] if item["name"] == "probe_response"]
    assert check["status"] == "fail" and check["point_origin"] == "additional_study"


@pytest.mark.parametrize("invalid_flag", ["false", 0, 1, None])
def test_response_fit_candidate_rejects_nonboolean_application_evidence(invalid_flag):
    from ml_platform_symbolic.engines.base import DiscoveryRequest, DiscoveryResult, checked_candidate, result_evidence

    X = np.arange(3.)[:, None]
    variables = [{"id": "x0", "column": "x", "unit": "1", "domain": [0, 2]}]
    request = DiscoveryRequest(X, X[:, 0], np.arange(3), variables, {"unit": "1"}, ["add"], {}, 1, {})
    candidate = checked_candidate("ordinary", parse_expression("x0", variables), request,
                                  lambda X: X[:, 0], origin="constructed")
    candidate.fit["response_fit_applied"] = invalid_flag
    with pytest.raises(ValueError, match="response_fit_applied must be a boolean"):
        result_evidence(DiscoveryResult([candidate], "ok", {}), request._probe_tables, variables)


def request(sign=1, order=1):
    return SimpleNamespace(
        X=np.arange(5, dtype=float)[:, None], y=np.arange(5, dtype=float),
        variables=[{"id": "x0", "column": "x", "unit": "1", "domain": [-5, 5]}],
        target={"unit": "1", "domain": [-20, 20]},
        limits={"probes": [{"x": 0}], "response_bounds": [-1, 1],
                "response_checks": [{"feature": "x", "order": order, "sign": sign,
                    "step": 0.1, "tolerance": 1e-8, "points": [{"x": 1}, {"x": 2}]}]})


@pytest.mark.parametrize("sign,order", [(1, 1), (-1, 1), (1, 2), (-1, 2)])
def test_search_penalty_matches_existing_checker_at_same_points(sign, order):
    r = request(sign, order)
    compiled = compile_response_constraints(r)
    for slope in (-1, 1):
        equation = parse_expression(f"{slope} * x0 ** {order}", r.variables, trainable=False)

        def predict(points):
            return evaluate(equation, points, r.variables)

        checks = prediction_constraints(predict, r.variables, r.target, r.limits, equations=[equation])
        loss = response_penalty(predict(np.asarray(compiled["points"])), compiled)
        assert (loss == 0) == all(c["status"] == "pass" for c in checks)


def test_invalid_points_never_improve_search_score():
    compiled = compile_response_constraints(request())
    values = np.zeros(len(compiled["points"]))
    values[-1] = np.nan
    assert np.isinf(response_penalty(values, compiled))


@pytest.mark.parametrize("point,bounds,nominal,violation,reason", [
    (1., [.5, None], 0., .5, "Executable prediction"),
    (-1., [None, -.5], 0., .5, "Executable prediction"),
    (-1., [0., None], 0., 1., "Scientific enclosure"),
    (2., [2., 2.], 2., 0., None),
])
def test_hard_point_requires_enclosed_and_executable_bounds(point, bounds, nominal, violation, reason):
    from ml_platform_symbolic.estimation import fit_response_checks
    from ml_platform_symbolic.response_search import response_feasible, response_residuals, response_values

    r = request()
    r.target["domain"] = None
    r.limits = {"probes": [{"x": point}], "response_bounds": bounds}
    compiled = compile_response_constraints(r)
    equation = parse_expression("(1e16 + x0) - 1e16", r.variables, trainable=False)

    def predict(points):
        return evaluate(equation, points, r.variables)

    values = predict(np.asarray(compiled["points"]))
    assert values.tolist() == [nominal]
    assert response_feasible(values, compiled, equation=equation, variables=r.variables) == (violation == 0.)
    [checked] = prediction_constraints(predict, r.variables, r.target, r.limits, equations=[equation])
    assert checked["status"] == ("pass" if violation == 0. else "fail")
    assert checked["worst_prediction"] == nominal and checked["max_violation"] == violation
    assert checked["reason"] is None if reason is None else checked["reason"].startswith(reason)
    if point == 1.:
        assert response_values(values, compiled, normalized=False, equation=equation,
                               variables=r.variables).tolist() == [0.]
        assert not response_feasible([1.], compiled, equation=equation, variables=r.variables, check_portable=True)
        assert response_residuals(values, compiled, equation=equation, variables=r.variables).tolist() == [0.]
        assert fit_response_checks(equation, r.variables, compiled, "soft") == {"soft": True}


def test_search_scale_does_not_use_selection_or_final():
    r = request()
    compiled = compile_response_constraints(r)
    assert compiled["data_scale"] == pytest.approx(np.std(r.y))
    assert all(t["scale"] > 0 for t in compiled["terms"])


def test_unsupported_search_constraints_are_not_silently_filtered():
    from ml_platform_symbolic.engines.runner import engine_input_issues
    job = {"engine": "example", "operators": ["add"], "limits": {
        "response_mode": "search", "probes": [{"x": 0}], "response_bounds": [0, None]}}
    capability = {"operators": ["add"], "requires_assets": False}
    assert engine_input_issues(job, capability)[0]["status"] == "unsupported"
    job["limits"]["response_mode"] = "filter"
    assert engine_input_issues(job, capability) == []
    job["limits"]["response_mode"] = "search"
    capability["search_constraints"] = ["probes", "response_bounds"]
    assert engine_input_issues(job, capability) == []


def test_response_probes_do_not_add_undeclared_domain_search(synthetic_problem, tmp_path):
    from ml_platform_symbolic.data import load_partition, prepare, read_json
    from ml_platform_symbolic.domains import validation_constraints
    from ml_platform_symbolic.engines.runner import discovery_job

    synthetic_problem["data"]["domain"] = {"x": [0, 4]}
    synthetic_problem["requirements"]["required_responses"].update(points=[{"x": 0.5}], bounds=[0, 40])
    refs = prepare(resolve_config(synthetic_problem), tmp_path / "prepared")
    provenance = read_json(refs["run"])
    job = discovery_job(refs, provenance, "dictionary", 42)
    X, _, _ = load_partition(refs["train"])
    checked = validation_constraints(
        {"constraints": job["limits"], "split": {"seed": job["split_seed"]}},
        job["variables"], job["target"], X, domain=job["execution_domain"],
    )
    search_points = {tuple(row.values()) for row in job["limits"]["probes"]}
    check_points = {tuple(row.values()) for row in checked["probes"]}
    assert search_points == check_points
    assert search_points == {(0.5,)}
    assert "domain_probes" not in job["limits"]
    validity_points = {tuple(row.values()) for row in checked["domain_probes"]}
    assert (0.0,) in validity_points and (4.0,) in validity_points


@pytest.mark.parametrize("engine", ["flash_ansr"])
def test_pretrained_response_search_is_explicitly_unsupported(engine):
    from ml_platform_symbolic.engines.registry import get_engine
    from ml_platform_symbolic.engines.runner import engine_input_issues

    job = {"engine": engine, "operators": ["add"], "asset_manifest": "not_loaded.json",
           "limits": {"response_mode": "search", "probes": [{"x": 0}], "response_bounds": [0, 1]}}
    issues = engine_input_issues(job, get_engine(engine).capabilities())
    assert issues and issues[0]["status"] == "unsupported"
    assert "No filter-only fallback" in issues[0]["reason"]
    job["limits"]["response_mode"] = "filter"
    assert engine_input_issues(job, get_engine(engine).capabilities()) == []


def test_e2e_response_search_accepts_declared_conditions():
    from ml_platform_symbolic.engines.registry import get_engine
    from ml_platform_symbolic.engines.runner import engine_input_issues

    capabilities = get_engine("e2e").capabilities()
    job = {"engine": "e2e", "operators": ["add"], "asset_manifest": "not_loaded.json",
           "limits": {"response_mode": "search", "probes": [{"x": 0}], "response_bounds": [0, 1]}}
    assert engine_input_issues(job, capabilities) == []
    job["limits"]["response_mode"] = "filter"
    assert engine_input_issues(job, capabilities) == []


def test_finite_condition_pass_does_not_hide_violation_between_points():
    from ml_platform_symbolic.response_search import response_feasible

    r = request()
    r.target["domain"] = None
    r.limits = {"probes": [{"x": -1.0}, {"x": 1.0}], "response_bounds": [0, None]}
    declared = compile_response_constraints(r)

    def narrow_dip(points):
        return 1.0 - 2.0 * np.exp(-np.square(points[:, 0] / 0.01))

    assert response_feasible(narrow_dip(np.asarray(declared["points"])), declared)
    # An evaluation-only point detects an unobserved violation. It does not
    # retroactively make the declared finite checks a global guarantee.
    r.limits = {**r.limits, "probes": [{"x": 0.0}]}
    evaluation = compile_response_constraints(r)
    assert not response_feasible(narrow_dip(np.asarray(evaluation["points"])), evaluation)


def test_derivative_stencil_outside_declared_domain_is_rejected():
    r = request()
    r.variables[0]["domain"] = [0, 2]
    r.limits["response_checks"][0]["points"] = [{"x": 0}]
    with pytest.raises(ValueError):
        compile_response_constraints(r)


def test_large_offset_derivative_distinguishes_opaque_samples_and_frozen_expression():
    from ml_platform_symbolic.response_search import response_feasible, response_values

    r = request()
    r.target["domain"] = None
    check = {**r.limits["response_checks"][0], "step": 0.01, "tolerance": 0., "points": [{"x": 1.}]}
    r.limits = {"response_checks": [check]}
    compiled = compile_response_constraints(r)
    high_offset = 99999999.99999997
    next_lower = np.nextafter(high_offset, 0.)

    def predict(points):
        return np.where(points[:, 0] <= 1., high_offset, next_lower)

    points = np.asarray(compiled["points"])
    nominal = predict(points)
    assert response_values(nominal, compiled, normalized=False)[0] == (next_lower - high_offset) / 0.02 < 0
    opaque = prediction_constraints(predict, r.variables, r.target, r.limits)[0]
    assert opaque["status"] == "unknown" and opaque["worst_response"] is None
    assert not response_feasible(nominal, compiled)

    equation = parse_expression(f"{high_offset!r} - 1e-9 * (x0 - 1)", r.variables, trainable=False, declared=True)

    def frozen(points):
        return evaluate(equation, points, r.variables)

    assert np.all(frozen(points) == high_offset)
    [observed] = prediction_constraints(frozen, r.variables, r.target, r.limits, equations=[equation])
    assert observed["status"] == "fail" and observed["worst_response"] == -1e-9
    assert not response_feasible(frozen(points), compiled, equation=equation, variables=r.variables)


def test_stencil_that_rounds_to_same_center_is_rejected_in_search_and_postcheck():
    r = request()
    r.variables[0]["domain"] = None
    r.limits = {"response_checks": [{**r.limits["response_checks"][0], "step": 1., "points": [{"x": 1e20}]}]}
    with pytest.raises(ValueError, match="stencil collapses"):
        compile_response_constraints(r)
    with pytest.raises(ValueError, match="stencil collapses"):
        prediction_constraints(lambda points: -points[:, 0], r.variables, r.target, r.limits)


def test_rasr_native_response_refinement_supported_but_template_is_not():
    from ml_platform_symbolic.engines.rasr import capabilities, validate_request
    from ml_platform_symbolic.engines.runner import engine_input_issues

    job = {"engine": "rasr", "operators": ["add"], "asset_manifest": "not_loaded.json",
           "limits": {"response_mode": "search", "probes": [{"x": 0}], "response_bounds": [0, 1]}}
    assert engine_input_issues(job, capabilities()) == []
    r = request()
    r.options = {}
    r.equation_template = None
    assert validate_request(r, None) is None
    r.equation_template = {"relation": "f(x)"}
    with pytest.raises(ValueError, match="does not implement equation templates"):
        validate_request(r, None)


@pytest.mark.parametrize("target_domain", [None, [-2, 2]])
def test_explicit_response_scope_is_not_widened_by_domain_validity(target_domain):
    from ml_platform_symbolic.domains import validation_constraints
    from ml_platform_symbolic.engines.runner import engine_input_issues
    from ml_platform_symbolic.response_search import requested_response_constraints
    r = request()
    r.target["domain"] = target_domain
    explicit = {"probes": [{"x": 0}], "response_bounds": [-1, 1], "response_checks": []}
    r.limits = validation_constraints({"constraints": explicit, "split": {"seed": 17}},
                                     r.variables, r.target, r.X)
    assert r.limits["probes"] == explicit["probes"] == [{"x": 0}]
    assert r.limits["response_checks"] == []
    assert len(r.limits["domain_probes"]) > 1
    compiled = compile_response_constraints(r)
    points = np.asarray(compiled["points"])
    # x exceeds the RESPONSE bound elsewhere but is finite over the domain.
    checks = prediction_constraints(lambda x: x[:, 0], r.variables, r.target, r.limits)
    assert next(c for c in checks if c['name'] == 'probe_response')['status'] == 'pass'
    assert (response_penalty(points[:, 0], compiled) == 0) is (target_domain is None)
    assert next(c for c in checks if c['name'] == 'domain_prediction_validity')['status'] == 'pass'
    # Automatic finite probes still reject an invalid result, without imposing
    # an unknown response bound there. No point is discarded.
    def invalid(x):
        return np.where(abs(x[:, 0]) >= 5, np.nan, x[:, 0])
    assert np.isinf(response_penalty(invalid(points), compiled))
    assert next(c for c in prediction_constraints(invalid, r.variables, r.target, r.limits)
                if c['name'] == 'domain_prediction_validity')['status'] == 'fail'
    # Domain-only jobs do not become unsupported response-search requests.
    domain_only = {"domain_probes": r.limits['domain_probes'], "response_mode": "search"}
    assert requested_response_constraints(domain_only) == []
    assert engine_input_issues({'engine': 'test', 'operators': ['add'], 'limits': domain_only},
                               {'operators': ['add'], 'requires_assets': False}) == []


def test_public_box_sampling_is_data_free_and_deterministic(synthetic_problem):
    cfg = deepcopy(synthetic_problem)
    cfg['data'].update(local_path='never-read.csv', units={'x': 'cm', 'y': 'm'}, domain={'x': [0, 100]})
    spec = {'domain': {'x': [0, 100]}, 'points': 8, 'corners': 2, 'seed': 17}
    cfg['requirements'] = {'required_responses': {'points': [{'x': 50}, {'x': 50}], 'sampling': spec,
        'checks': [{'feature': 'x', 'order': 1, 'sign': 1, 'step': 10,
                    'tolerance': 0, 'sampling': spec, 'points': [{'x': 50}]}]}}
    resolved = resolve_config(cfg)
    assert cfg['requirements']['required_responses']['points'] == [{'x': 50}, {'x': 50}]
    assert resolved['constraints']['probes'][:2] == [{'x': 50}, {'x': 50}]
    assert len(resolved['constraints']['probes']) == 12
    check = resolved['constraints']['response_checks'][0]
    assert check['step'] == 10
    assert min(p['x'] for p in check['points']) == pytest.approx(10)
    assert max(p['x'] for p in check['points']) == pytest.approx(90)
    assert resolve_config(cfg) == resolved
    assert 'sampling' not in check and 'probe_sampling' not in resolved['constraints']
    assert resolved['_sampling_provenance'][0]['declaration'] == spec
    assert resolved['_sampling_provenance'][0]['coordinate_units']['x'] == 'cm'
    assert len(resolved['_sampling_provenance']) == 2


def test_sampling_keeps_feature_order_and_full_directional_stencils():
    from ml_platform_symbolic.response_sampling import materialize_response_sampling
    spec = {'domain': {'a': [-2, 2], 'b': [10, 20]}, 'points': 8, 'corners': 4, 'seed': 2}
    check = {'direction': {'a': -2, 'b': 1}, 'path_unit': 's', 'step': .25, 'sampling': spec}
    cfg = {'data': {'feature_columns': ['b', 'a']}, 'constraints': {'response_checks': [check]}}
    points = materialize_response_sampling(cfg)['constraints']['response_checks'][0]['points']
    assert len(points) == 12 and list(points[0]) == ['b', 'a']
    for p in points:
        for sign in (-1, 1):
            assert -2 <= p['a'] + sign * .25 * -2 <= 2
            assert 10 <= p['b'] + sign * .25 <= 20


@pytest.mark.parametrize('change', [{'points': 3}, {'points': 8192}, {'corners': 1},
    {'seed': -1}, {'domain': {'wrong': [0, 1]}}, {'domain': {'x': [0, .1]}}])
def test_sampling_rejects_invalid_budgets_and_empty_stencil_box(change):
    from ml_platform_symbolic.response_sampling import materialize_response_sampling
    spec = {'domain': {'x': [0, 1]}, 'points': 8, 'corners': 2, 'seed': 0, **change}
    cfg = {'data': {'feature_columns': ['x']}, 'constraints': {'response_checks': [
        {'feature': 'x', 'step': .1, 'sampling': spec}]}}
    with pytest.raises(ValueError):
        materialize_response_sampling(cfg)


def test_sampling_provenance_survives_in_memory_prepare(synthetic_problem, tmp_path):
    from ml_platform_symbolic.data import prepare, read_json

    raw = deepcopy(synthetic_problem)
    raw['requirements'] = {'required_responses': {'sampling': {
        'domain': {'x': [-1, 1]}, 'points': 4, 'corners': 2, 'seed': 8}}}
    cfg = resolve_config(raw)
    refs = prepare(cfg, tmp_path/'sampled')
    stored = read_json(refs['run'])
    assert stored['config']['_sampling_provenance'] == cfg['_sampling_provenance']
    assert stored['requirements']['required_responses']['points'] == cfg['constraints']['probes']


def test_sampling_affine_temperature_coordinates_preserve_stencil(synthetic_problem, tmp_path):
    from ml_platform_symbolic.data import prepare, read_json

    raw = deepcopy(synthetic_problem)
    raw['data'].update(units={'x': 'degC', 'y': 'm'}, domain={'x': [0, 100]}, coordinate_roles={'x': 'value'})
    raw['requirements'] = {'required_responses': {'checks': [{'feature': 'x', 'order': 1,
        'sign': 1, 'step': 10, 'tolerance': 0, 'sampling': {
            'domain': {'x': [0, 100]}, 'points': 4, 'corners': 2, 'seed': 1}}]}}
    cfg = resolve_config(raw)
    prepared = read_json(prepare(cfg, tmp_path / 'temperature')["run"])
    [check] = prepared['requirements']['required_responses']['checks']
    assert cfg['data']['units']['x'] == 'K'
    assert check['step'] == 10
    assert min(p['x'] for p in check['points']) == pytest.approx(283.15)
    assert max(p['x'] for p in check['points']) == pytest.approx(363.15)
    low, _, high = np.asarray(check['working_stencil'])
    assert np.min(low) == pytest.approx(273.15)
    assert np.max(high) == pytest.approx(373.15)


@pytest.mark.parametrize('box,step', [([-1e308, 1e308], .1), ([0, .2], .1)])
def test_sampling_rejects_unrepresentable_stencil_or_overflow_box(box, step):
    from ml_platform_symbolic.response_sampling import materialize_response_sampling
    cfg = {'data': {'feature_columns': ['x']}, 'constraints': {'response_checks': [
        {'feature': 'x', 'step': step, 'sampling': {
            'domain': {'x': box}, 'points': 4, 'corners': 2, 'seed': 0}}]}}
    with pytest.raises(ValueError):
        materialize_response_sampling(cfg)


def test_sampling_rounds_generated_center_inward_without_changing_explicit_points():
    import math

    from ml_platform_symbolic.response_sampling import materialize_response_sampling
    explicit = {'x': -.9 + .3}
    cfg = {'data': {'feature_columns': ['x']}, 'constraints': {'response_checks': [
        {'feature': 'x', 'step': .3, 'points': [explicit], 'sampling': {
            'domain': {'x': [-.9, 2]}, 'points': 4, 'corners': 2, 'seed': 0}}]}}
    result = materialize_response_sampling(cfg)['constraints']['response_checks'][0]
    assert result['points'][0] == explicit and result['step'] == .3
    generated = result['points'][1:]
    assert len(generated) == 6
    assert min(p['x'] for p in generated) == math.nextafter(-.9 + .3, math.inf)
    assert all(p['x'] - .3 >= -.9 and p['x'] + .3 <= 2 for p in generated)


def test_input_width_capability_is_not_variable_restriction():
    from ml_platform_symbolic.profile_evidence import search_application
    job = {"limits": {"allowed_variables": ["x0"]}, "options": {}}
    result = search_application(job, {"constraints": {"variables": "accepts input width up to 17"}})
    assert result["allowed_variables"].startswith("post-filtered only")
    assert "17" not in result["allowed_variables"]


