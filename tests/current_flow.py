"""Test helpers for the frozen Train/Selection stages and explicit adoption."""
from copy import deepcopy
from pathlib import Path

from ml_platform_symbolic import compare_equations, create_study, prepare_problem, run_discovery, select_representatives
from ml_platform_symbolic.data import read_json
from ml_platform_symbolic.equation_evaluation import load_study


def prepare_discover(config, root):
    root = Path(root)
    refs = prepare_problem(deepcopy(config), run_dir=root / 'prepare')
    search = read_json(refs['run'])['config']['search']
    discoveries = []
    for engine in search['engines']:
        for seed in search['seeds']:
            discoveries.append(run_discovery(refs, engine, seed, root / 'discover' / engine / str(seed)))
    return refs, discoveries


def make_study(refs, discoveries, directory, **plan):
    return create_study({'prepared_run': refs['run'], 'sources': [{'discovery': str(d['summary'])} for d in discoveries],
                         **plan}, run_dir=directory)


def study_flow(config, root, **plan):
    """Stop after Train/Selection; callers explicitly choose any subsequent step."""
    refs, discoveries = prepare_discover(config, root)
    study = make_study(refs, discoveries, Path(root) / 'study', **plan)
    return refs, discoveries, study


def explicit_choice(study, root):
    """Explicit test-only adoption based on supplied study's predeclared tolerance."""
    from ml_platform_symbolic import choose_hypothesis
    context, records, rows, _ = load_study(study)
    metric = context["scoring"]["primary"]
    representatives = select_representatives(records, rows, metric=metric)
    if not representatives:
        raise ValueError('No eligible Selection representatives')
    selected = min(representatives.values(), key=lambda item: (item[1]['metrics']['selection'][metric], item[0]['id']))[0]
    comparison = compare_equations(study, run_dir=Path(root) / 'comparison', pair_ids=[])
    decision = choose_hypothesis(comparison, run_dir=Path(root) / 'decision', candidate_id=selected['id'],
                                 reason='Explicit test choice under predeclared local prediction tolerance')
    return comparison, decision


def frozen_interval_fixture(point, decision, *, quantile, unit, settings=None):
    """Supply a current data-only interval for frozen unit tests."""
    from ml_platform_symbolic.data import digest, value_digest, write_json
    from ml_platform_symbolic.hypotheses import load_prediction
    from ml_platform_symbolic.prediction_intervals import (
        COVERAGE_OBSERVATIONS, INTERVAL_SCHEMA, _calibration_binding, _calibration_support, _coverage_scope,
    )

    model = load_prediction(point)
    choice = read_json(decision)
    settings = settings or {"alpha": .1, "exchangeability": "independent_rows", "group_column": None,
                            "observation_model": "Synthetic frozen interval fixture"}
    ids = [f"old-{i}" for i in range(10, 30)]
    target = model.schema["target"]
    coordinate = (model.schema.get("unit_coordinates") or {}).get("columns", {}).get(target["column"], {
        "source_unit": target.get("unit"), "problem_unit": target.get("unit"),
        "scale": 1., "offset": 0.,
    })
    coordinate = {**coordinate, "coordinate_role": target.get("coordinate_role")}
    admission = {"target": target, "coordinate": coordinate, "gaussian_eiv": False,
                 "declared_target_domains": model.schema.get("declared_target_domains", [])}
    point_record = read_json(point)
    point_record["metadata"]["observation_admission_sha256"] = value_digest(admission)
    write_json(point, point_record)
    cohort = {"source": str(point.with_name("fixture.csv")), "data_sha256": value_digest("frozen-fixture"),
              "split_sha256": None, "collection_sha256": None, "target": model.schema["target"]["column"],
              "partition": "calibration", "identity": None, "group_column": None,
              "sample_ids": ids, "groups": [], "site_column": None, "sites": []}
    access = {"reservation": "fixture", "status": "read", "prior_use": [], "observation_identity": None,
              "partition": "calibration", "cohort_sha256": value_digest(cohort)}
    decision_sha256 = digest(decision)
    binding = _calibration_binding(decision_sha256, cohort, settings, {})
    support = _calibration_support(model.record, cohort, access, binding)
    interval = write_json(point.with_name("interval.json"), {
        "schema_version": INTERVAL_SCHEMA, "kind": "split_conformal_observation_interval",
        "prediction_sha256": digest(point), "decision_sha256": decision_sha256,
        "candidate_id": choice["selected_id"], "study_sha256": choice["study_sha256"],
        "quantile": quantile, "unit": unit, **settings,
        "observation_cohort": cohort, "exposure": access, "calibration_support": support,
        "input_units": {}, "calibration_sha256": cohort["data_sha256"], "calibration_ids": ids,
        "calibration_groups": ids, "prepared_final": None,
        "observation_admission": admission,
        "calibration_unit_ids": ids, "calibration_scores": [quantile] * len(ids),
        "n_calibration_units": len(ids), "n_rows": len(ids), "rank": 19,
        "coverage_scope": _coverage_scope(support, settings["group_column"]), "limits": "Fixed coordinate fixture",
    })
    write_json(point.with_name(COVERAGE_OBSERVATIONS), {"interval_sha256": digest(interval), "observations": []})
    return interval
