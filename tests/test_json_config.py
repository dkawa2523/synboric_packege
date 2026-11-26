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


def test_problem_has_one_requirement_authority_and_a_nonmutating_reader(synthetic_problem, tmp_path):
    from copy import deepcopy

    from ml_platform_symbolic.data import prepare, read_json
    from ml_platform_symbolic.problem import problem_config

    incoming = deepcopy(synthetic_problem)
    incoming["requirements"] = {"allowed_operators": ["add", "mul"], "require_units": False}
    cfg = resolve_config(incoming)
    refs = prepare(cfg, tmp_path / "prepared")
    problem = read_json(refs["run"])
    assert problem["requirements"]["allowed_operators"] == ["add", "mul"]
    assert "operators" not in problem["config"]["search"]
    assert "fixed_constants" not in problem["config"]["data"]
    assert "constraints" not in problem["config"]
    before = deepcopy(problem)
    assert problem_config(problem) == cfg
    assert problem == before
    corrupt = deepcopy(problem)
    corrupt["requirements"]["allowed_operators"] = ["div"]
    with pytest.raises(ValueError, match="changed"):
        problem_config(corrupt)
    incoming["search"]["operators"] = ["add", "mul"]
    with pytest.raises(ValueError, match="legacy"):
        resolve_config(incoming)


@pytest.mark.parametrize("key", ["selection_policy", "relative_tolerance", "absolute_tolerance", "acceptable_rmse", "coefficient_fit"])
def test_unused_evaluation_controls_are_rejected_as_new_input(synthetic_problem, key):
    synthetic_problem["evaluation"][key] = "unused"
    with pytest.raises(ValueError, match="Unknown evaluation settings.*" + key):
        resolve_config(deepcopy(synthetic_problem))


@pytest.mark.parametrize("section,key,value", [
    (None, "task", "symbolic_pipeline"),
    (None, "constraints", {"max_nodes": 10}),
    ("search", "operators", ["add"]),
    ("data", "fixed_constants", {}),
    ("data", "source_units", {"x": "1"}),
])
def test_new_problem_rejects_obsolete_input(synthetic_problem, section, key, value):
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
