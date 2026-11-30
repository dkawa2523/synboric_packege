import json
from copy import deepcopy

import pytest
from ml_platform_symbolic.config import load_config, resolve_config


def test_json_scientific_numbers_remain_numeric(synthetic_problem, tmp_path):
    synthetic_problem["search"]["max_wall_seconds"] = 1e-6
    path = tmp_path / "config.json"
    path.write_text(json.dumps(synthetic_problem), encoding="utf-8")
    resolved = resolve_config(deepcopy(load_config(path)))
    assert resolved["search"]["max_wall_seconds"] == 0.000001


@pytest.mark.parametrize("suffix", ["json", "yaml"])
def test_problem_file_keeps_distinct_real_boundaries_with_same_float(synthetic_problem, tmp_path, suffix):
    import yaml
    from ml_platform_symbolic import analyze_formula, create_study, read_formula_analysis
    from ml_platform_symbolic.equation_evaluation import load_study
    from ml_platform_symbolic.formula import mathematical_declaration

    synthetic_problem["data"]["domain"] = {"x": ["BOUND", 3.5]}
    plan = {"problem": synthetic_problem, "sources": [{"manual": {"id": "pole", "expression": "1/(x-0.49)"}}]}
    for label, boundary, expected in (("same", "0.49", "refuted"), ("later", "0.49000000000000000001", "proved")):
        path = tmp_path / f"{label}.{suffix}"
        text = json.dumps(plan).replace('"BOUND"', boundary) if suffix == "json" else yaml.safe_dump(plan).replace("BOUND", boundary)
        path.write_text(text, encoding="utf-8")
        study = create_study(path, run_dir=tmp_path / f"{label}-study")
        context, records, *_ = load_study(study)
        assert context["variables"][0]["domain"][0] == 0.49
        request = {"source": mathematical_declaration(records[0], context), "options": {"properties": [{"kind": "defined"}]}}
        analysis = analyze_formula(request, run_dir=tmp_path / f"{label}-analysis")
        assert read_formula_analysis(analysis)[1]["properties"][0]["status"] == expected


def test_problem_has_one_requirement_authority_and_a_nonmutating_reader(synthetic_problem, tmp_path):
    from ml_platform_symbolic.data import prepare
    from ml_platform_symbolic.problem import load_problem, problem_requirements

    incoming = deepcopy(synthetic_problem)
    incoming["requirements"] = {"allowed_operators": ["add", "mul"], "require_units": False}
    cfg = resolve_config(incoming)
    refs = prepare(cfg, tmp_path / "prepared")
    problem = load_problem(refs["run"])
    assert problem["requirements"]["allowed_operators"] == ["add", "mul"]
    assert "operators" not in problem["config"]["search"]
    assert "fixed_constants" not in problem["config"]["data"]
    assert "constraints" not in problem["config"]
    before = deepcopy(problem)
    assert problem_requirements(problem)["declaration"]["allowed_operators"] == ["add", "mul"]
    assert problem == before
    corrupt = deepcopy(problem)
    corrupt["requirements"]["allowed_operators"] = ["div"]
    with pytest.raises(ValueError, match="changed"):
        problem_requirements(corrupt)
    duplicate = deepcopy(problem)
    duplicate["config"]["search"]["operators"] = ["div"]
    with pytest.raises(ValueError, match="under requirements only"):
        problem_requirements(duplicate)
    ambiguous = tmp_path / "duplicate.json"
    ambiguous.write_text('{"config": {}, ' + json.dumps(problem).removeprefix("{"), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON setting: config"):
        load_problem(ambiguous)
    incoming["search"]["operators"] = ["add", "mul"]
    with pytest.raises(ValueError, match="under requirements only"):
        resolve_config(incoming)


def test_sampling_keeps_authored_point_and_distinct_generated_corner(synthetic_problem, tmp_path):
    from ml_platform_symbolic import prepare_problem
    from ml_platform_symbolic.problem import load_problem

    synthetic_problem["requirements"]["required_responses"] = {
        "points": [{"x": "AUTHORED"}],
        "bounds": [0, None],
        "sampling": {"domain": {"x": [0.6, 0.7]}, "points": 2, "corners": 2, "seed": 9},
    }
    path = tmp_path / "sampled.json"
    path.write_text(json.dumps(synthetic_problem).replace('"AUTHORED"', "0.600000000000000001"), encoding="utf-8")
    refs = prepare_problem(path, run_dir=tmp_path / "prepared")
    requirements = load_problem(refs["run"])["requirements"]
    points = requirements["declaration"]["required_responses"]["points"]
    assert points[0] == {"x": "0.600000000000000001"}
    assert {"x": 0.6} in points[1:]
    assert requirements["required_responses"]["points"].count({"x": 0.6}) == 2


@pytest.mark.parametrize("key", ["selection_policy", "relative_tolerance", "absolute_tolerance", "acceptable_rmse", "coefficient_fit"])
def test_unused_evaluation_controls_are_rejected_as_new_input(synthetic_problem, key):
    synthetic_problem["evaluation"][key] = "unused"
    with pytest.raises(ValueError, match="Unknown evaluation settings.*" + key):
        resolve_config(deepcopy(synthetic_problem))


@pytest.mark.parametrize("section,key,value", [
    (None, "constraints", {"max_nodes": 10}),
    ("search", "operators", ["add"]),
    ("data", "fixed_constants", {}),
    ("data", "source_units", {"x": "1"}),
])
def test_new_problem_rejects_fields_owned_by_preparation(synthetic_problem, section, key, value):
    config = deepcopy(synthetic_problem)
    (config if section is None else config[section])[key] = value
    with pytest.raises(ValueError):
        resolve_config(config)


def test_new_problem_requires_an_explicit_method_and_owns_no_python(synthetic_problem):
    config = deepcopy(synthetic_problem)
    del config["search"]["engines"]
    with pytest.raises(ValueError, match="explicitly"):
        resolve_config(config)
    config = deepcopy(synthetic_problem)
    config["search"]["runtimes"] = {"dictionary": {"python": "/another/python"}}
    with pytest.raises(ValueError, match="calling environment"):
        resolve_config(config)


def test_allowed_variables_maps_original_names_even_when_they_match_internal_ids(synthetic_problem):
    synthetic_problem["data"].update(feature_columns=["x1", "x0"], units={})
    synthetic_problem["requirements"]["allowed_variables"] = ["x1"]
    assert resolve_config(synthetic_problem)["constraints"]["allowed_variables"] == ["x0"]

    synthetic_problem["data"]["feature_columns"] = ["first", "second"]
    with pytest.raises(ValueError, match="original public column names"):
        resolve_config(synthetic_problem)


def test_public_project_units_are_frozen_with_kind_and_declared_domain(synthetic_problem, tmp_path):
    from fractions import Fraction

    from ml_platform_symbolic.data import load_prepared_run
    from ml_platform_symbolic.stage import prepare_problem
    from ml_platform_symbolic.units import unit_policy, unit_spec

    synthetic_problem["data"].update(
        units={"x": "lab_aliquot", "y": "1"},
        quantity_kinds={"x": "aliquot volume"},
        domain={"x": [0.5, 3.0]},
        unit_definitions=[{"id": "lab:aliquot_volume", "symbols": ["lab_aliquot"], "reference": "L",
                           "multiplier": "1/400", "source": "Declared exact aliquot volume"}],
    )
    path = tmp_path / "problem.json"
    path.write_text(json.dumps(synthetic_problem), encoding="utf-8")
    prepared = prepare_problem(path, run_dir=tmp_path / "prepared")
    _, provenance = load_prepared_run(prepared)
    assert provenance["variables"][0]["quantity_kind"] == "aliquot volume"
    assert provenance["variables"][0]["domain"] == [1.25e-6, 7.5e-6]
    column = provenance["unit_coordinates"]["columns"]["x"]
    assert column["origin"] == "unit"
    declarations = provenance["input_geometry"]["declared_domains"]
    assert any(region.get("bounds") and [Fraction(str(value)) for value in region["bounds"][0]] == [Fraction(1, 2), 3]
               and region["units"]["x"] == "lab_aliquot" for region in declarations)
    assert "unit_definitions" not in provenance["config"]["data"]
    assert unit_spec("lab_aliquot") is None
    with unit_policy(provenance):
        assert unit_spec("lab_aliquot").scale_exact == Fraction(1, 400000)


def test_project_units_and_quantity_kinds_reject_ambiguous_config(synthetic_problem):
    synthetic_problem["data"]["unit_definitions"] = {}
    with pytest.raises(ValueError, match="must be a list"):
        resolve_config(synthetic_problem)
    synthetic_problem["data"]["unit_definitions"] = []
    synthetic_problem["data"]["quantity_kinds"] = {"not_a_column": "energy"}
    with pytest.raises(ValueError, match="data.quantity_kinds"):
        resolve_config(synthetic_problem)


@pytest.mark.parametrize("inline", [False, True])
def test_combined_study_freezes_referenced_project_unit(synthetic_problem, tmp_path, inline):
    from ml_platform_symbolic.data import load_prepared_run
    from ml_platform_symbolic.equation_evaluation.api import create_study, load_study
    from ml_platform_symbolic.stage import prepare_problem

    synthetic_problem["data"].update(units={"x": "m", "y": "m"}, unit_definitions=[
        {"id": "lab:threshold_length", "symbols": ["lab_threshold"], "reference": "m",
         "multiplier": "1/101", "source": "Declared precision unit"},
        {"id": "lab:other_length", "symbols": ["lab_other"], "reference": "m",
         "multiplier": "1/203", "source": "Unrelated declared unit"},
    ])
    plan = {"engineering_tolerance": {"value": 3, "unit": "lab_threshold"}}
    if inline:
        study = create_study({**plan, "problem": synthetic_problem, "sources": [
            {"manual": {"id": "identity", "expression": "x"}},
        ]}, run_dir=tmp_path / "study")
        context = load_study(study)[0]
        assert context["engineering_tolerance"] == 3 / 101
    else:
        prepared = prepare_problem(synthetic_problem, run_dir=tmp_path / "prepared", study_plan=plan)
        _, context = load_prepared_run(prepared)
    definitions = context["unit_coordinates"]["unit_definitions"]
    assert "lab_threshold" in definitions
    assert "lab_other" not in definitions
