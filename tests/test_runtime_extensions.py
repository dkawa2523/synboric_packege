"""External-adapter workflow and actionable worker initialization failures."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from ml_platform_symbolic import export_outputs
from ml_platform_symbolic.data import read_json, write_json


def test_initializer_failure_never_advertises_partially_registered_hooks(tmp_path, monkeypatch):
    from ml_platform_symbolic import domains
    from ml_platform_symbolic.engines.registry import engine_modules
    from ml_platform_symbolic.equation_evaluation.api import evaluation_method

    module = "partially_initialized_fixture"
    (tmp_path / f"{module}.py").write_text(
        "import os\n"
        "__version__ = '1'\n"
        "def discover(request): pass\n"
        "def capabilities(): pass\n"
        "def initialize():\n"
        "    from ml_platform_symbolic.domains import register_region\n"
        "    from ml_platform_symbolic.engines.registry import register_engine\n"
        "    from ml_platform_symbolic.equation_evaluation.api import register_evaluator\n"
        "    register_region('atomic-fixture', '1', contains=lambda *_: True)\n"
        "    register_engine('atomic_fixture', __name__)\n"
        "    register_evaluator('atomic_fixture', module=__name__, axis='analysis', options=[])\n"
        "    if os.getenv('FAIL_INITIALIZER'): raise RuntimeError('initializer failed')\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(domains, "_INSTALLED_EXTENSIONS", domains._INSTALLED_EXTENSIONS)
    monkeypatch.setenv("FAIL_INITIALIZER", "1")
    region = {"kind": "extension", "name": "atomic-fixture", "version": "1"}
    with pytest.raises(RuntimeError, match="initializer failed"):
        domains.register_runtime_extension(module, "1")
    assert "atomic_fixture" not in engine_modules()
    with pytest.raises(ValueError, match="not registered"):
        evaluation_method("atomic_fixture")
    with pytest.raises(ValueError, match="unavailable"):
        domains.freeze_region(region)
    assert module not in {value["module"] for value in domains.runtime_extensions()}

    monkeypatch.delenv("FAIL_INITIALIZER")
    installed = domains.register_runtime_extension(module, "1")
    assert engine_modules()["atomic_fixture"] == module
    assert evaluation_method("atomic_fixture")[-1] == installed
    assert domains.freeze_region(region)["implementation"] == installed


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
    assert read_json(output / "analysis/job.json")["runtime_extensions"] == [verified["runtime"]]
    assert verified["evaluation"]["backend_source_sha256"] == verified["runtime"]["sha256"]
    assert read_json(output / "prepared/run.json")["input_geometry"]["domain"]["implementation"] == verified["runtime"]

    question, = verified["evaluation"]["results"][0]["questions"]
    assert question["status"] == "undetermined"
    assert question["valid"] == [True, False, True]
    assert question["values"][1] is None
    assert [question["values"][i] for i in (0, 2)] == pytest.approx([2.1, 4.9])
    replay = export_outputs(output / "output", output_dir=tmp_path / "replay", figures=False)
    tables = read_json(replay / "metadata/tables.json")
    answers = []
    for table in tables:
        if {"kind", "points", "values", "valid"} <= set(table["columns"]):
            with (replay / "tables" / f"{table['id']}.csv").open(encoding="utf-8", newline="") as stream:
                answers.extend((table["id"], row) for row in csv.DictReader(stream)
                               if row["kind"] == "extension_sampled_response")
    (table_id, answer), = answers
    assert answer["status"] == question["status"] and answer["unit"] == "1"
    for field in ("points", "values", "valid"):
        assert json.loads(answer[field]) == question[field]
    text = (replay / "metadata" / f"{table_id}.txt").read_text(encoding="utf-8")
    assert "extension_sampled_response" in text and "undetermined" in text and "null" in text


@pytest.mark.parametrize("next_stage", ["same", "not_declared", "changed_source", "different_declaration", "null_frozen"])
def test_container_stage_binds_explicit_extensions_before_work(synthetic_problem, tmp_path, next_stage):
    module = "task_extension_fixture"
    source = tmp_path / f"{module}.py"
    source.write_text("__version__ = '1'\ndef initialize():\n    pass\n", encoding="utf-8")
    declaration = write_json(tmp_path / "extensions.json", [{"module": module, "version": "1"}])
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path])}
    root = Path(__file__).resolve().parents[1]
    stage = [sys.executable, str(root / "scripts/container_stage.py")]
    extension_option = ["--runtime-extensions", str(declaration)]
    problem = write_json(tmp_path / "problem.json", synthetic_problem)
    prepared = tmp_path / "prepared"
    result = subprocess.run(
        [*stage, "prepare", "--config", str(problem), "--run-dir", str(prepared), *extension_option],
        env=environment, capture_output=True, text=True, timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    state = read_json(prepared / "state.json")
    frozen = state["runtime_extensions"]
    if next_stage == "null_frozen":
        state["runtime_extensions"] = None
        write_json(prepared / "state.json", state)
    if next_stage == "changed_source":
        source.write_text("__version__ = '1'\ndef initialize():\n    raise RuntimeError('must not execute')\n", encoding="utf-8")
    if next_stage == "different_declaration":
        write_json(declaration, [{"module": "not_authorized", "version": "1"}])
    flags = [] if next_stage == "not_declared" else extension_option
    result = subprocess.run(
        [*stage, "discover", "--run-dir", str(prepared), "--engine", "dictionary", "--seed", "42", *flags],
        env=environment, capture_output=True, text=True, timeout=45,
    )
    discovery = prepared / "discover/dictionary/42"
    if next_stage == "same":
        assert result.returncode == 0, result.stdout + result.stderr
        assert read_json(discovery / "job.json")["runtime_extensions"] == frozen
        assert read_json(discovery / "engine_summary.json")["native_execution_status"] == "completed"
    else:
        assert result.returncode != 0
        assert any(message in result.stderr for message in (
            "differ from this prepared task", "differs from its trusted initialization", "implementation files changed"
        ))
        assert "RuntimeError: must not execute" not in result.stderr
        assert not discovery.exists()


@pytest.mark.parametrize("failure", ["missing_module", "changed_helper", "missing_declarations"])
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
    options = {"engine": "dictionary", "seed": 0}
    if failure != "missing_declarations":
        options["runtime_extensions"] = [declaration]
    job = write_json(tmp_path / "job.json", options)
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
    expected = {"missing_module": module, "changed_helper": "implementation files changed",
                "missing_declarations": "runtime_extensions"}[failure]
    assert expected in summary["reason"]
    assert not (tmp_path / "candidates.jsonl").exists()


@pytest.mark.parametrize("changed", ["source", "helper"])
@pytest.mark.parametrize("domain_location", ["geometry", "execution"])
def test_saved_extension_domain_rejects_changed_implementation_after_reload(tmp_path, changed, domain_location):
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
from ml_platform_symbolic import (
    analyze_formula, export_result, load_prediction, load_result,
    read_formula_analysis, read_formula_request,
)
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.domains import register_runtime_extension
from ml_platform_symbolic.hypotheses import Prediction, save_prediction
from ml_platform_symbolic.implicit import ImplicitRelation, load_relation

root, mode, domain_location = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
include_native = domain_location == "execution" and sys.argv[4] == "source"

def extension_domain(schema):
    if domain_location == "geometry":
        return schema["input_geometry"]["domain"]
    assert schema.get("input_geometry") is None
    return schema["execution_domain"]

if mode not in {"uninitialized", "unchanged"}:
    declaration = register_runtime_extension("saved_region_extension", "1.0")
if mode == "save":
    variables = [{"id": "x0", "column": "x", "unit": "1", "domain": None}]
    domain = {"kind": "extension", "columns": ["x"], "name": "saved_interval",
              "version": "1", "settings": {}}
    schema = {"variables": variables, "target": {"column": "y", "unit": "1"},
              "feature_ranges": [[0, 1]]}
    if domain_location == "geometry":
        schema["input_geometry"] = {"schema_version": 1, "source_variables": variables,
                                    "map": None, "domain": domain}
    else:
        schema["execution_domain"] = domain
    equation = {"schema_version": 3, "ast": {"var": "x0"}, "parameters": {}}
    record = {"id": "point", "kind": "explicit", "equation": equation, "native_check": {"passed": True}}
    save_prediction(root / "prediction.json", Prediction.bind(record, schema, {}))
    save_prediction(root / "rhs-source.json", Prediction.bind({**record, "id": "rhs-point"}, schema, {}))
    bound_schema = load_prediction(root / "prediction.json").schema
    residual = {"schema_version": 3, "ast": {"op": "sub", "args": [{"var": "target"}, {"var": "x0"}]},
                "parameters": {}}
    relation = ImplicitRelation.bind({"id": "relation", "kind": "implicit", "residual": residual,
        "prediction_unavailable_reason": "No declared branch"}, bound_schema)
    relation.save(root / "relation.json")
    (root / "unrelated_region_extension.py").write_text(
        "__version__ = '1.0'\\ndef initialize():\\n    pass\\n", encoding="utf-8")
    register_runtime_extension("unrelated_region_extension", "1.0")
    analysis = analyze_formula({"source": str(root / "prediction.json"),
                                "options": {"compare": [str(root / "rhs-source.json")]}}, run_dir=root / "analysis")
    export_result(analysis, subjects={"point": "point"}, run_dir=root / "received-result", figures=False)
    (root / "rhs-source.json").rename(root / "hidden-rhs-source.json")
    if include_native:
        import numpy as np
        from ml_platform_symbolic.engines.base import (
            DiscoveryRequest, ExportError, checked_candidate, native_input_context, native_output,
        )
        from ml_platform_symbolic.expressions import parse_expression
        from ml_platform_symbolic.formula import native_declaration
        from ml_platform_symbolic.data import value_digest

        request = DiscoveryRequest(np.array([[.25], [.75]]), np.array([1.25, 1.75]), np.array(["left", "right"]),
            variables, schema["target"], ["add", "mul"], {"probes": []}, 0, {}, domain=bound_schema["execution_domain"])
        parameters = {"a": {"value": 1., "trainable": True, "unit": "1", "bounds": [.5, 1.5]}}
        checked = parse_expression("a*x0", variables, parameters=parameters, trainable=False)
        formal = parse_expression("a*x0+1", variables, parameters=parameters, trainable=False)
        try:
            checked_candidate("native_extension_fixture", 0, checked, request, lambda rows: rows[:, 0]+1.)
        except ExportError as error:
            assert error.stage == "native_portable_parity"
            output = native_output("native_extension_fixture", 0, request, {"expression": "a*x0+1"},
                error=error, formal_equation=formal, semantics={"basis": "ordinary real addition and multiplication"})
        else:
            raise AssertionError("Controlled mismatched equations must fail native parity")
        context = native_input_context(request, variables, schema["target"])
        output["native_context_sha256"] = value_digest(context)
        native_formula_declaration = native_declaration(output, bound_schema, identifier="native")
        native_record = {"id": "native", "kind": "native_result", "native_output_id": output["native_output_id"],
            "formal_declaration": native_formula_declaration, "origin": {"summary": {"native_outputs": [output],
                "native_output_context": context, "native_probe_tables": request._native_probe_tables}}}
        native_analysis = analyze_formula({"source": native_record, "options": {"quantities": {
            "coefficient": {"unit": "1", "definition": {"expression": "a"}}}}}, run_dir=root / "native-analysis")
        export_result(native_analysis, subjects={"native": "native"}, figures=False, run_dir=root / "native-result")
        write_json(root / "native-saved.json", {"files": {name: digest(root / name) for name in (
            "native-analysis/formula.json", "native-analysis/result.json", "native-result/result_manifest.json")}})
    assert "implementation" not in extension_domain(schema)
    write_json(root / "saved.json", {"extension": declaration, "files": {
        name: digest(root / name) for name in ("prediction.json",)}})
saved = read_json(root / "saved.json")
relation = load_relation(root / "relation.json", "relation")
assert extension_domain(relation.schema)["implementation"] == saved["extension"]
left, mathematical = read_formula_analysis(root / "analysis")
options = read_formula_request(root / "analysis")
comparison, = options["compare"]
assert comparison["source"]["kind"] == "formula_declaration"
assert comparison["source"]["id"] == "rhs-point"
assert extension_domain(comparison["source"]["schema"])["implementation"] == saved["extension"]
assert mathematical["comparison_predictions"][0]["outcome"] == "ok"
assert not (root / "rhs-source.json").exists()
received = load_result(root / "received-result", load_predictors=False)
entry = received["manifest"]["subjects"]["point"]
point_operation = next(operation for operation in entry["operations"] if operation["id"] == "point_prediction")
assert entry["runtime"]["extensions"] == [saved["extension"]]
[template] = received["formula_templates"].values()
assert template["runtime"]["extensions"] == [saved["extension"]]
assert "initialize_runtime_extensions" in point_operation["file_next_action"]
if include_native:
    native_formula, native_answer = read_formula_analysis(root / "native-analysis")
    assert extension_domain(native_formula["schema"])["implementation"] == saved["extension"]
    native_received = load_result(root / "native-result", load_predictors=False)
    native_capabilities = native_received["manifest"]["subjects"]["native"]["capabilities"]
    assert native_capabilities["formula_analysis"] and not native_capabilities["numerical_binding"]
    assert not native_capabilities["prediction"] and native_received["predictions"] == {}
    [native_quantity] = native_answer["quantities"]
    assert native_quantity["valid"] and native_quantity["value"] == 1. and native_quantity["unit"] == "1"
    for key in ("native_admission", "numerical_availability", "native_state", "mathematical_state"):
        assert native_quantity[key] == native_answer[key] == native_formula["source"][key]
    assert native_answer["native_admission"]["status"] == "rejected"
    for name, checksum in read_json(root / "native-saved.json")["files"].items():
        assert digest(root / name) == checksum
if mode in {"uninitialized", "unchanged"}:
    assert "saved_region_extension" not in sys.modules
    assert "unrelated_region_extension" not in sys.modules
if mode == "unchanged":
    import os
    import shutil
    os.chdir(root)
    pd.DataFrame({"sample_id": ["001", "002"], "x": [.25, .75]}).to_csv("new-input.csv", index=False)
    shutil.copy2(root / "received-result" / entry["file"], Path(entry["file"]).name)
    exec(point_operation["file_next_action"], {})
    assert "saved_region_extension" in sys.modules and "unrelated_region_extension" not in sys.modules
    predicted = pd.read_csv("predictions/predictions.csv", dtype={"sample_id": str})
    assert predicted.sample_id.tolist() == ["001", "002"]
    assert predicted.prediction.tolist() == [.25, .75]
    replay = analyze_formula({"source": str(template["source"]), "options": template["options"]},
                             run_dir=root / "replayed-comparison")
    replay_answer, = read_json(replay / "result.json")["equivalence"]
    original_answer, = mathematical["equivalence"]
    assert replay_answer["outcome"] == original_answer["outcome"]
    assert replay_answer["left_binding"]["schema_sha256"] == original_answer["left_binding"]["schema_sha256"]
    assert replay_answer["right_binding"] == original_answer["right_binding"]
    for key in ("mathematical_equality", "equality_status", "domain_evidence", "reason"):
        assert replay_answer.get(key) == original_answer.get(key)
if mode == "uninitialized":
    relation_error = "install explicitly"
elif mode == "changed":
    relation_error = "implementation differs from the frozen domain"
else:
    assert relation.residual(pd.DataFrame({"x": [.25], "y": [.25]})).tolist() == [0.]
    relation_error = "domain"
try:
    relation.residual(pd.DataFrame({"x": [1.5], "y": [1.5]}))
except ValueError as error:
    assert relation_error in str(error), str(error)
else:
    raise AssertionError((mode, "implicit relation lost its frozen input domain"))
for name, checksum in saved["files"].items():
    assert digest(root / name) == checksum
    model = load_prediction(root / name)
    assert extension_domain(model.schema)["implementation"] == saved["extension"]
    if mode == "uninitialized":
        assert "saved_region_extension" not in sys.modules
        expected = "install explicitly"
    elif mode == "changed":
        assert saved["extension"]["implementation_sha256"] != declaration["implementation_sha256"]
        expected = "implementation differs from the frozen domain"
    else:
        assert model.predict(pd.DataFrame({"x": [.25, .75]})).tolist() == [.25, .75]
        rows = model.evaluate_rows(pd.DataFrame({"x": [.25, 1.5]}))
        assert rows.valid.tolist() == [True, False]
        assert rows.invalid_reason.iloc[1] == ("outside_declared_input_domain" if domain_location == "geometry"
                                               else "outside_declared_execution_input_domain")
        expected = ("original-coordinate" if domain_location == "geometry" else
                    "Prediction is undefined/outside domain")
    try:
        model.predict(pd.DataFrame({"x": [1.5]}))
    except ValueError as error:
        assert expected in str(error), (name, str(error))
    else:
        raise AssertionError((name, mode, "changed or unavailable domain was used"))
print(mode + " passed")
''', encoding="utf-8")

    def run(mode):
        result = subprocess.run([sys.executable, str(script), str(tmp_path), mode, domain_location, changed], env=environment,
                                capture_output=True, text=True, timeout=120, check=False)
        assert result.returncode == 0, result.stdout + result.stderr

    run("save")
    run("uninitialized")
    run("unchanged")
    if changed == "source":
        extension.write_text(original.replace("<= helper.UPPER", "<= (helper.UPPER + 1.0)"), encoding="utf-8")
    else:
        helper.write_text("UPPER = 2.0\n", encoding="utf-8")
    run("changed")
