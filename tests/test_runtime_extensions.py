"""External-adapter workflow and actionable worker initialization failures."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import export_outputs
from ml_platform_symbolic.data import digest, read_json, write_json


def test_external_polynomial_checks_its_degree_and_retains_unconverted_fit(tmp_path, monkeypatch):
    from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryRequest

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/extensions/installed_extension"))
    import workbench_demo_extension as extension

    X = np.arange(4.).reshape(-1, 1)
    request = DiscoveryRequest(X, X[:, 0] ** 2, np.arange(4), [{"id": "x0", "column": "x", "unit": "1"}],
                               {"unit": "1"}, ["add", "mul"], {}, 0, {"degree": 2})
    context = DiscoveryContext(tmp_path)
    with pytest.raises(ValueError, match="pow_int"):
        extension.validate_request(request, context)
    request.operators.append("pow_int")

    def failed_conversion(self):
        raise ValueError("Unrepresentable basis conversion")

    monkeypatch.setattr(np.polynomial.Polynomial, "convert", failed_conversion)
    result = extension.discover(request, context)
    assert result.status == "failed" and not result.candidates
    assert result.summary["native_execution_status"] == "completed"
    original, = result.summary["native_outputs"]
    assert original["admission"]["stage"] == "equation_construction"
    assert original["admission"]["reason"] == "Unrepresentable basis conversion"
    assert len(original["native"]["native_coefficients"]) == 3 and "formal_equation" not in original
    assert read_json(result.native_artifacts["native_fit"]) == original["native"]


def test_initializer_failure_never_advertises_partially_registered_hooks(tmp_path, monkeypatch):
    from ml_platform_symbolic import domains
    from ml_platform_symbolic.engines.registry import engine_modules
    from ml_platform_symbolic.equation_evaluation.api import evaluation_method

    module = "partially_initialized_fixture"
    (tmp_path / f"{module}.py").write_text(
        "import os\n"
        "__version__ = '1'\n"
        "def discover(request): pass\n"
        "def capabilities(): return {'operators': ['add'], 'requires_assets': False}\n"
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


def test_registered_adapter_and_helpers_are_covered_by_owner(tmp_path, monkeypatch):
    from ml_platform_symbolic import domains

    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(domains, "_INSTALLED_EXTENSIONS", domains._INSTALLED_EXTENSIONS)
    (tmp_path / "native_helper.py").write_text("value = 1\n")
    (tmp_path / "implemented_search.py").write_text("def discover(request, context): pass\n")
    (tmp_path / "reviewed_adapter.py").write_text(
        "__implementation_files__ = ['native_helper.py']\n"
        "from implemented_search import discover\n"
        "def capabilities(): return {'operators':['add'], 'requires_assets':False}\n")
    for name, files in (("missing_helper_owner", ["reviewed_adapter.py", "implemented_search.py"]),
                        ("missing_hook_owner", ["reviewed_adapter.py", "native_helper.py"]),
                        ("complete_owner", ["reviewed_adapter.py", "native_helper.py", "implemented_search.py"])):
        (tmp_path / f"{name}.py").write_text(
            f"__version__ = '1'\n__implementation_files__ = {files!r}\n"
            "def initialize():\n"
            "    from ml_platform_symbolic.engines.registry import register_engine\n"
            "    register_engine('owned_review_fixture', 'reviewed_adapter')\n")
    for name in ("missing_helper_owner", "missing_hook_owner"):
        with pytest.raises(ValueError, match="adapter and its declared helpers"):
            domains.register_runtime_extension(name, "1")
    owner = domains.register_runtime_extension("complete_owner", "1")
    from ml_platform_symbolic._version import runtime_identity
    from ml_platform_symbolic.engines.registry import engine_implementation
    from ml_platform_symbolic.engines.runner import verify_recovery_runtime

    engine = "owned_review_fixture"
    job = {"engine": engine, "runtime_extensions": [owner], "implementation": engine_implementation(engine, runtime_identity()),
           "preflight": {"decision": {"asset_verification": {"status": "not_requested", "manifest_sha256": None, "files_verified": 0}}}}
    verify_recovery_runtime(job)
    (tmp_path / "native_helper.py").write_text("value = 2\n")
    with pytest.raises(ValueError, match="implementation files changed"):
        verify_recovery_runtime(job)


def test_renewed_task_and_sdk_review_only_the_intended_seed_and_implementation(synthetic_problem, tmp_path):
    from shutil import copytree

    name, engine = "trial_review_extension", "reviewed_fixture"
    source = tmp_path / f"{name}.py"
    declarations = tmp_path / "extensions.json"
    problem = tmp_path / "problem.json"
    synthetic_problem["search"].update(engines=[engine], seeds=[0, 1], allow_partial_engines=True)
    write_json(problem, synthetic_problem)
    template = (
        "from ml_platform_symbolic.engines.base import DiscoveryResult\n"
        "__version__ = VERSION\n"
        "def initialize():\n"
        "    import numpy as np\n"
        "    from ml_platform_symbolic.domains import register_region\n"
        "    from ml_platform_symbolic.engines.registry import register_engine\n"
        "    register_region('trial_review_region', '1', contains=lambda X, _: np.ones(len(X), dtype=bool))\n"
        "    register_engine('reviewed_fixture', __name__)\n"
        "def capabilities(): return {'operators':['add'], 'requires_assets':False}\n"
        "def validate_request(request, context):\n"
        "    if request.seed == 0 and __version__ == '1': raise ValueError('seed zero rejected by v1')\n"
        "def discover(request, context): return DiscoveryResult([], 'ok', {'native_execution_status':'completed'})\n"
    )
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                   "PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path])}
    stage_command = [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/container_stage.py")]

    def install(version):
        source.write_text(template.replace("VERSION", repr(version)))
        write_json(declarations, [{"module": name, "version": version}])

    def stage(directory, action, *args):
        subprocess.run([*stage_command, action, "--run-dir", str(directory), *map(str, args),
                        "--runtime-extensions", str(declarations)], env=environment, check=True)
        return read_json(directory / "state.json")

    first = tmp_path / "first"
    install("1")
    initial = stage(first, "prepare", "--config", problem)
    assert initial["blocked"] == {f"{engine}/0": "seed zero rejected by v1"}
    stage(first, "discover", "--engine", engine, "--seed", 1)
    assert read_json(first / "discover" / engine / "1/engine_summary.json")["native_execution_status"] == "completed"
    stage(first, "summarize")
    blocked_job = first / "discover" / engine / "0/job.json"
    assert read_json(blocked_job)["implementation"]["extension"]["version"] == "1"
    assert read_json(blocked_job.with_name("engine_summary.json"))["native_execution_status"] == "not_started"
    blocked_hash = digest(blocked_job)
    prepared = first / "prepare"
    prior_review = digest(prepared / "input_review.json")
    synthetic_problem["search"]["seeds"].reverse()
    write_json(problem, synthetic_problem)
    assert stage(tmp_path / "reordered", "prepare", "--config", problem)["blocked"] == initial["blocked"]
    domain_problem = write_json(tmp_path / "domain-problem.json", {
        **synthetic_problem, "domain": {"kind": "extension", "space_id": "instrument", "columns": ["x"],
                                       "name": "trial_review_region", "version": "1", "settings": {}}})
    domain_run = tmp_path / "original-domain"
    stage(domain_run, "prepare", "--config", domain_problem)
    install("2")
    reuse = tmp_path / "reuse"
    fresh = stage(tmp_path / "fresh", "prepare", "--config", problem)
    moved = copytree(prepared, tmp_path / "relocated-preparation")
    Path(synthetic_problem["data"]["local_path"]).rename(tmp_path / "retired-source.csv")
    renewed = stage(reuse, "prepare", "--prepared", moved)
    assert renewed["prepared_sha256"] == initial["prepared_sha256"]
    assert renewed["blocked"] == fresh["blocked"] == {}
    renewed_attempts = read_json(reuse / renewed["review"])["attempts"]
    fresh_attempts = read_json(tmp_path / "fresh" / fresh["review"])["attempts"]
    assert fresh_attempts.keys() == renewed_attempts.keys()
    for key, attempt in renewed_attempts.items():
        assert attempt["prepared_sha256"] == renewed["prepared_sha256"]
        assert fresh_attempts[key] == {**attempt, "prepared_sha256": fresh["prepared_sha256"]}
    assert renewed["review_sha256"] != prior_review == digest(prepared / "input_review.json")
    assert digest(blocked_job) == blocked_hash
    stage(reuse, "discover", "--engine", engine, "--seed", 0)
    job = read_json(reuse / "discover" / engine / "0/job.json")
    assert job["implementation"]["extension"]["version"] == "2"
    assert read_json(reuse / "discover" / engine / "0/engine_summary.json")["native_execution_status"] == "completed"
    sdk = tmp_path / "sdk"
    subprocess.run([sys.executable, "-m", "ml_platform_symbolic", "discover", str(prepared),
                    "--engine", engine, "--seed", "0", "--run-dir", str(sdk),
                    "--runtime-extensions", str(declarations)], env=environment, check=True)
    assert read_json(sdk / "engine_summary.json")["native_execution_status"] == "completed"
    assert read_json(sdk / "job.json")["preflight"] == job["preflight"]
    # Same preparation and seed, with the earlier implementation's otherwise valid publication.
    copytree(first / "discover" / engine / "1", reuse / "discover" / engine / "1")
    wrong = subprocess.run(
        [*stage_command, "compare", "--run-dir", str(reuse), "--runtime-extensions", str(declarations)],
        env=environment, capture_output=True, text=True,
    )
    assert wrong.returncode != 0 and "differs from the scheduled attempt" in wrong.stderr
    assert not (reuse / "comparison").exists()
    mismatch = subprocess.run(
        [*stage_command, "prepare", "--prepared", str(domain_run / "prepare"), "--run-dir", str(tmp_path / "wrong-domain"),
         "--runtime-extensions", str(declarations)], env=environment, capture_output=True, text=True)
    assert mismatch.returncode != 0 and "implementation differs from the frozen domain" in mismatch.stderr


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
        timeout=180,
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

    subjects = verified["subjects"]
    expected = {"f": [2.1, 4.9], "g": [2., 4.]}
    receiver = output / "receiver"
    package = receiver / "result"
    manifest = read_json(package / "result_manifest.json")
    assert {name: entry["source_id"] for name, entry in manifest["subjects"].items()} == subjects
    assert read_json(output / "choice/decision.json")["selected_id"] == subjects["f"]
    source = read_json(output / "discovery/engine_summary.json")
    original, = source["native_outputs"]
    assert original["candidate_id"] == original["native_output_id"] == "0"
    assert original["native"] == read_json(output / "discovery/numpy_native_fit.json")
    assert original["admission"]["status"] == "accepted"
    compared = read_json(output / "comparison/comparison.json")
    search, manual = [next(r for r in compared["method_summaries"] if r["representative_id"] == subjects[name])
                      for name in ("f", "g")]
    assert search["n_nodes"] == 11 and manual["n_nodes"] == 5
    assert search["n_train_rows"] == 48 and search["native_work"] == {"completed_least_squares_fits": 1}
    assert search["wall_seconds"] > 0 and manual["engine"] == "manual" and manual["native_work"] is None
    selection = pd.read_csv(output / "data.csv").merge(pd.read_csv(output / "split.csv")).query("partition == 'selection'")
    quadratic_rms = np.sqrt(np.mean((.4 * selection.x ** 2) ** 2))
    assert search["selection_n_valid"] == manual["selection_n_valid"] == len(selection) == 16
    assert search["selection"]["rmse"] < 1e-12 and manual["selection"]["rmse"] == pytest.approx(quadratic_rms)
    pair, = compared["pairs"]
    assert {pair["left"], pair["right"]} == set(subjects.values())
    assert pair["prediction_rms_difference"] == pytest.approx(quadratic_rms)

    questions = {r["id"]: r["questions"][0] for r in verified["evaluation"]["results"]}
    endpoints = {r["id"]: {q["quantity_id"]: q["value"] for q in r["quantities"] if q["valid"] and q["unit"] == "1"}
                 for r in read_json(output / "endpoints/result.json")["results"]}
    for name, identifier in subjects.items():
        question = questions[identifier]
        assert question["status"] == "undetermined" and question["valid"] == [True, False, True]
        assert question["values"][1] is None
        assert [question["values"][i] for i in (0, 2)] == pytest.approx(expected[name])
        assert [endpoints[identifier][key] for key in ("left_response", "right_response")] == pytest.approx(expected[name])
        points = pd.read_csv(receiver / f"{name}-points/predictions.csv")
        assert points.sample_id.tolist() == ["left", "gap", "right"] and points.valid.tolist() == question["valid"]
        assert points.prediction[[0, 2]].tolist() == pytest.approx(expected[name])
        assert pd.isna(points.prediction[1]) and points.invalid_reason[1] == "outside_declared_input_domain"
        difference = pd.read_csv(receiver / f"{name}-difference/predictions.csv").iloc[0]
        assert difference.valid and difference.left_row_index == 0 and difference.right_row_index == 2
        assert difference.difference == pytest.approx(expected[name][1] - expected[name][0])
        assert difference.difference_unit == 1
        inputs = pd.read_csv(receiver / f"{name}-difference/inputs.csv")
        assert inputs.to_dict("list") == {"sample_id": ["left", "gap", "right"], "x": [.5, 1.1, 1.5]}
        info = read_json(receiver / f"{name}-difference/prediction_info.json")
        assert info["input_artifact"]["selected_subject"] == name and info["response_pairs"] == [["left", "right"]]
        assert info["consumed_inputs"]["input_units"] == {"x": "1"}
    assert verified["difference_between_responses"] == pytest.approx(.8)

    replay = export_outputs(package, output_dir=tmp_path / "replay", figures=False)
    tables = read_json(replay / "metadata/tables.json")
    answers = []
    for table in tables:
        if {"kind", "points", "values", "valid"} <= set(table["columns"]):
            with (replay / "tables" / f"{table['id']}.csv").open(encoding="utf-8", newline="") as stream:
                answers.extend((table["id"], row) for row in csv.DictReader(stream)
                               if row["kind"] == "extension_sampled_response")
    assert len(answers) == len(questions) == 2
    for table_id, answer in answers:
        assert answer["status"] == "undetermined" and answer["unit"] == "1"
        assert any(all(json.loads(answer[field]) == question[field] for field in ("points", "values", "valid"))
                   for question in questions.values())
        text = (replay / "metadata" / f"{table_id}.txt").read_text(encoding="utf-8")
        assert "extension_sampled_response" in text and "undetermined" in text and "null" in text

    cli = [sys.executable, "-m", "ml_platform_symbolic"]
    extensions = ["--runtime-extensions", str(receiver / "extensions.json")]
    audit = tmp_path / "audit"
    report = tmp_path / "audit-output"
    subprocess.run([*cli, "audit", str(output / "study"), "--comparison", str(output / "comparison"),
                    *extensions, "--run-dir", str(audit)],
                   cwd=tmp_path, env=environment, check=True, timeout=180)
    scored = read_json(audit / "audit.json")
    frozen = read_json(audit / "frozen_pool.json")
    assert scored["final_history"] == "known_exposed" and scored["exposure"]["status"] == "read"
    assert not scored["selection_changed"] and not scored["refit"]
    assert frozen["scope"] == "representatives" and frozen["decision_sha256"] is None
    assert frozen["scored_ids"] == compared["display_ids"] == [row["id"] for row in scored["results"]]
    subprocess.run([*cli, "outputs", str(output / "comparison"), "--audit", str(audit), "--output", str(report),
                    *extensions, "--no-figures"], cwd=tmp_path, env=environment, check=True, timeout=180)
    metrics = pd.read_csv(report / "tables/audit_metrics.csv")
    final = metrics.loc[(metrics.subset == "all") & (metrics.partition == "Final")].set_index("subject_id")
    assert set(final.index) == set(subjects.values()) and set(final.history) == {"known_exposed"}
    for row in scored["results"]:
        assert final.loc[row["id"], "rmse"] == pytest.approx(row["target_metrics"]["rmse"])

    hidden = output.rename(tmp_path / "hidden-producer")
    received = (hidden / "receiver").rename(tmp_path / "received")
    for name, values in expected.items():
        subprocess.run([sys.executable, "-m", "ml_platform_symbolic", "predict", "result", "--subject", name,
                        "--data", "new-input.csv", "--units", "units.json", "--pairs", "pairs.json",
                        "--runtime-extensions", "extensions.json", "--run-dir", f"{name}-relocated"],
                       cwd=received, env=environment, check=True, timeout=60)
        relocated, = pd.read_csv(received / f"{name}-relocated/predictions.csv").itertuples()
        assert relocated.valid and relocated.difference == pytest.approx(values[1] - values[0])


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
        [sys.executable, "-m", "ml_platform_symbolic.engines.worker", str(job), "--job-sha256", digest(job)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    summary = read_json(tmp_path / "worker_result.json")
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
            checked_candidate(0, checked, request, lambda rows: rows[:, 0]+1.)
        except ExportError as error:
            assert error.stage == "native_portable_parity"
            output = native_output(0, request, {"expression": "a*x0+1"},
                error=error, formal_equation=formal, semantics={"basis": "ordinary real addition and multiplication"})
        else:
            raise AssertionError("Controlled mismatched equations must fail native parity")
        context = native_input_context(request, variables, schema["target"])
        output["native_context_sha256"] = value_digest(context)
        native_formula_declaration = native_declaration(output, bound_schema, identifier="native")
        native_record = {"id": "native", "kind": "native_result", "native_output_id": output["native_output_id"],
            "formal_declaration": native_formula_declaration, "origin": {"summary": {"native_outputs": [output],
                "native_output_context": context, "native_probe_tables": request._probe_tables}}}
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
