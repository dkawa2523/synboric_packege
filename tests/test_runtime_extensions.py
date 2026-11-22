"""External-adapter workflow and actionable worker initialization failures."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from ml_platform_symbolic.data import read_json, write_json


def test_question_extensions_preserve_bound_masks_and_full_output(synthetic_config, tmp_path):
    """Real example backends exercise the existing worker, comparison and output."""
    import csv

    import numpy as np
    from problem_fixtures import public_input
    from ml_platform_symbolic import compare_equations, create_study, evaluate_equations, export_outputs
    from ml_platform_symbolic.equation_evaluation.api import load_study, register_evaluator

    config = public_input(synthetic_config)
    config["data"] = {**config["data"], "units": {"x": "m", "y": "m"}}
    config["requirements"] = {"allowed_operators": ["add", "mul"], "require_units": True}
    config["domain"] = {"kind": "box", "bounds": [[0, 4]]}
    study = create_study({"problem": config, "sources": [{"manual": {"id": "identity", "expression": "x"}}],
                          "final_history": "known_exposed"}, run_dir=tmp_path / "study")
    register_evaluator("finite_path_fixture", axis="finite_path", module="examples.extensions.feasible_response_evaluator",
                       options={"direction", "points", "step", "path_unit", "output_unit"})
    register_evaluator("empirical_fixture", axis="residual", module="examples.extensions.residual_quantiles_evaluator",
                       options=set())
    finite = evaluate_equations(study, "finite_path_fixture", run_dir=tmp_path / "finite", options={
        "direction": {"x": 1}, "points": [{"x": .1}, {"x": 2}, {"x": 3.9}],
        "step": .2, "path_unit": "m", "output_unit": "m",
    })
    finite_question = read_json(finite / "result.json")["results"][0]["questions"][0]
    assert finite_question["status"] == "undetermined"
    assert finite_question["n_points"] == 3 and finite_question["n_valid"] == 1
    assert finite_question["values"][0] is None and finite_question["values"][2] is None
    assert finite_question["values"][1] == pytest.approx(1.)
    empirical = evaluate_equations(study, "empirical_fixture", run_dir=tmp_path / "empirical")
    question = read_json(empirical / "result.json")["results"][0]["questions"][0]
    _, _, _, arrays = load_study(study)
    np.testing.assert_allclose([question["values"][key] for key in ("q25", "median", "q75")],
                               np.quantile(arrays["c0_selection_residual"], [.25, .5, .75]))
    comparison = compare_equations(study, run_dir=tmp_path / "comparison", evaluations=[finite, empirical])
    output = export_outputs(comparison, output_dir=tmp_path / "output", figures=False)
    replay = export_outputs(output, output_dir=tmp_path / "replay", figures=False)
    with (replay / "tables/quantities.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    row = next(r for r in rows if r["kind"] == "empirical_residual_quantiles")
    assert json.loads(row["values"]) == question["values"]
    assert row["data_role"] == "selection" and int(row["n_rows"]) == question["n_rows"]
    assert json.loads(row["details"])["values"] == question["values"]
    text = (replay / "equations.txt").read_text(encoding="utf-8")
    assert "empirical_residual_quantiles" in text and "q25" in text
    assert "endpoints=None" not in text and "quantity intervals" not in text
    assert not list(tmp_path.rglob("final_access.json"))


def test_external_adapter_runs_discovery_analysis_and_portable_reload(tmp_path):
    # Source regression, not installed-wheel acceptance. The example uses a real
    # NumPy fit and actual discovery/evaluator subprocesses without optional SR.
    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(root / "examples/extensions/installed_extension"), str(root / "pkgs/symbolic/src"), *sys.path]
    )
    output = tmp_path / "extension"
    result = subprocess.run(
        [sys.executable, str(root / "examples/extensions/runtime.py"), "--output", str(output)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    verified = read_json(output / "verification.json")
    assert verified["native_status"] == "completed"
    assert verified["evaluation"]["outcome"] == "ok"
    assert verified["max_absolute_error"] < 1e-10
    assert read_json(output / "study/resolved.json")["final_history"] == "known_exposed"
    assert read_json(output / "discovery/job.json")["runtime_extensions"] == [verified["runtime"]]
    assert read_json(output / "prepared/run.json")["input_geometry"]["domain"]["implementation"] == verified["runtime"]


@pytest.mark.parametrize("next_stage", ["same", "not_declared", "changed_source", "different_declaration"])
def test_container_stage_binds_explicit_extensions_before_work(tmp_path, next_stage):
    module = "task_extension_fixture"
    source = tmp_path / f"{module}.py"
    source.write_text("__version__ = '1'\ndef initialize():\n    pass\n", encoding="utf-8")
    declaration = write_json(tmp_path / "extensions.json", [{"module": module, "version": "1"}])
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path])}
    script = (
        "import json,sys; from scripts.container_stage import initialize_extensions; "
        "from ml_platform_symbolic.data import read_json; "
        "print(json.dumps(initialize_extensions(sys.argv[1] or None, "
        "frozen=read_json(sys.argv[2]) if len(sys.argv)>2 else None)))"
    )
    initial = subprocess.run([sys.executable, "-c", script, str(declaration)], env=environment,
                             capture_output=True, text=True, check=True, timeout=30)
    frozen = write_json(tmp_path / "frozen.json", json.loads(initial.stdout))
    if next_stage == "changed_source":
        source.write_text("__version__ = '1'\ndef initialize():\n    raise RuntimeError('must not execute')\n", encoding="utf-8")
    if next_stage == "different_declaration":
        write_json(declaration, [{"module": "not_authorized", "version": "1"}])
    result = subprocess.run(
        [sys.executable, "-c", script, "" if next_stage == "not_declared" else str(declaration), str(frozen)],
        env=environment, capture_output=True, text=True, check=False, timeout=30,
    )
    if next_stage == "same":
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == read_json(frozen)
    else:
        assert result.returncode != 0
        assert any(message in result.stderr for message in (
            "differ from this prepared task", "differs from its trusted initialization", "implementation files changed"
        ))
        assert "RuntimeError: must not execute" not in result.stderr


@pytest.mark.parametrize("failure", ["missing_module", "changed_helper"])
def test_worker_preserves_extension_initialization_error(tmp_path, failure):
    module = "third_party_audit_extension"
    extension = tmp_path / f"{module}.py"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join([str(tmp_path), *sys.path])
    declaration = {"module": module, "version": "1.0"}
    if failure == "changed_helper":
        extension.write_text(
            "__version__ = '1.0'\n__implementation_files__ = ['helper.py']\ndef initialize():\n    pass\n",
            encoding="utf-8",
        )
        helper = tmp_path / "helper.py"
        helper.write_text("VALUE = 1\n", encoding="utf-8")
        initialized = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json; from ml_platform_symbolic.domains import register_runtime_extension; "
                f"print(json.dumps(register_runtime_extension('{module}', '1.0')))",
            ],
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        declaration = json.loads(initialized.stdout)
        # Keep entrypoint and version unchanged: helper drift alone must fail.
        helper.write_text("VALUE = 2\n", encoding="utf-8")
    job = write_json(
        tmp_path / "job.json",
        {"engine": "dictionary", "seed": 0, "runtime_extensions": [declaration]},
    )
    result = subprocess.run(
        [sys.executable, "-m", "ml_platform_symbolic.engines.worker", str(job)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    summary = read_json(tmp_path / "engine_summary.json")
    assert summary["status"] == "failed"
    expected = module if failure == "missing_module" else "implementation files changed"
    assert expected in summary["reason"]
    assert not (tmp_path / "candidates.jsonl").exists()


@pytest.mark.parametrize("changed", ["source", "helper"])
def test_saved_extension_domain_rejects_changed_implementation_after_reload(tmp_path, changed):
    """A stable bundle cannot silently acquire a broader domain after an update."""
    module = "saved_region_extension"
    extension = tmp_path / f"{module}.py"
    original = (
        "import saved_region_helper as helper\n"
        "__version__ = '1.0'\n__implementation_files__ = ['saved_region_helper.py']\n"
        "def contains(X, settings):\n    return (X[:, 0] >= 0) & (X[:, 0] <= helper.UPPER)\n"
        "def initialize():\n"
        "    from ml_platform_symbolic.domains import register_region\n"
        "    register_region('saved_interval', '1', contains=contains)\n"
    )
    extension.write_text(original, encoding="utf-8")
    helper = tmp_path / "saved_region_helper.py"
    helper.write_text("UPPER = 1.0\n", encoding="utf-8")
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONPATH"] = os.pathsep.join([str(tmp_path), *sys.path])
    script = tmp_path / "replay.py"
    script.write_text('''
import sys
from pathlib import Path

import pandas as pd
from ml_platform_symbolic import load_model, load_prediction
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.domains import register_runtime_extension
from ml_platform_symbolic.hypotheses import Prediction, save_prediction
from ml_platform_symbolic.model import save_model

root, mode = Path(sys.argv[1]), sys.argv[2]
if mode != "uninitialized":
    declaration = register_runtime_extension("saved_region_extension", "1.0")
if mode == "save":
    variables = [{"id": "x0", "column": "x", "unit": "1", "domain": None}]
    geometry = {"schema_version": 1, "source_variables": variables, "map": None,
                "domain": {"kind": "extension", "columns": ["x"], "name": "saved_interval",
                           "version": "1", "settings": {}}}
    schema = {"variables": variables, "target": {"column": "y", "unit": "1"},
              "feature_ranges": [[0, 1]], "input_geometry": geometry}
    equation = {"schema_version": 1, "ast": {"var": "x0"}, "parameters": {}}
    record = {"id": "point", "kind": "explicit", "equation": equation, "native_check": {"passed": True}}
    save_model(root / "model.zip", equation, schema, {})
    save_prediction(root / "prediction.json", Prediction.bind(record, schema, {}))
    assert "implementation" not in schema["input_geometry"]["domain"]
    assert load_model(root / "model.zip").schema["input_geometry"]["domain"]["implementation"] == declaration
    write_json(root / "saved.json", {"extension": declaration, "files": {
        name: digest(root / name) for name in ("model.zip", "prediction.json")}})
saved = read_json(root / "saved.json")
for name, checksum in saved["files"].items():
    assert digest(root / name) == checksum
    model = load_model(root / name) if name.endswith(".zip") else load_prediction(root / name)
    if mode == "uninitialized":
        assert "saved_region_extension" not in sys.modules
        expected = "install explicitly"
    elif mode == "changed":
        assert saved["extension"]["implementation_sha256"] != declaration["implementation_sha256"]
        expected = "implementation differs from the frozen domain"
    else:
        assert model.predict(pd.DataFrame({"x": [.25, .75]})).tolist() == [.25, .75]
        expected = "outside the declared original-coordinate domain"
    try:
        model.predict(pd.DataFrame({"x": [1.5]}))
    except ValueError as error:
        assert expected in str(error), (name, str(error))
    else:
        raise AssertionError((name, mode, "changed or unavailable domain was used"))
print(mode + " passed")
''', encoding="utf-8")

    def run(mode):
        result = subprocess.run([sys.executable, str(script), str(tmp_path), mode], env=environment,
                                capture_output=True, text=True, timeout=30, check=False)
        assert result.returncode == 0, result.stdout + result.stderr

    run("save")
    run("uninitialized")
    run("unchanged")
    if changed == "source":
        extension.write_text(original.replace("<= helper.UPPER", "<= (helper.UPPER + 1.0)"), encoding="utf-8")
    else:
        helper.write_text("UPPER = 2.0\n", encoding="utf-8")
    run("changed")
