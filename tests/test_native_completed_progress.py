"""Real native checkpoints and injected process interruption, no fabricated hypotheses."""
from problem_fixtures import public_study_input

import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.config import _resolve_config as resolve_config
from ml_platform_symbolic.data import prepare, read_json, write_json
from ml_platform_symbolic.engines import runner
from ml_platform_symbolic.equation_evaluation import create_study, load_study


@pytest.mark.native
@pytest.mark.parametrize("exit_kind", ["wall", "crash"])
@pytest.mark.parametrize("engine", ["physo", "parfam", "e2e"])
def test_real_completed_native_work_survives_process_interruption(tmp_path, monkeypatch, exit_kind, engine):
    pytest.importorskip("symbolicregression" if engine == "e2e" else engine)
    assets = Path("pretrained/e2e/manifest.json").resolve()
    if engine == "e2e" and not assets.is_file():
        pytest.skip("fixed E2E assets unavailable")
    x = np.linspace(0.2, 2.0, 72)
    y = 0.37 + 1.43 * np.exp(-0.81 * x) + np.random.default_rng(551).normal(0, 0.03, len(x))
    frame = pd.DataFrame({"sample_id": [f"r{i}" for i in range(len(x))], "x": x, "y": y})
    frame.to_csv(tmp_path / "table.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"] * 48 + ["selection"] * 12 + ["final"] * 12).to_csv(
        tmp_path / "split.csv", index=False
    )
    engine_options = {
        "physo": {"epochs": 1000, "batch_size": 64, "max_n_evaluations": 100000, "constants_per_unit": 2},
        "parfam": {"family": "polynomial", "degree": 1, "maxiter": 12, "repetitions": 30},
        "e2e": {"beam_size": 16, "n_trees_to_refine": 12, "refinement_seconds": 2},
    }
    cfg = resolve_config(
        {
            "data": {
                "local_path": str(tmp_path / "table.csv"),
                "target_column": "y",
                "feature_columns": ["x"],
                "units": {"x": "1", "y": "1"},
                "domain": {"x": [0.2, 2.0]},
            },
            "split": {"file": str(tmp_path / "split.csv")},
            "search": {
                "engines": [engine],
                "seeds": [0],
                "max_wall_seconds": 60,
                "allow_partial_engines": True,
                "operators": ["add", "sub", "mul", "div", "exp", "sin", "pow_int"],
                "engine_options": {engine: engine_options[engine]},
            },
            "constraints": {"max_nodes": 100 if engine == "e2e" else 16},
            **({"model_assets": {"e2e": {"manifest_file": str(assets)}}} if engine == "e2e" else {}),
        }
    )
    refs = prepare(cfg, tmp_path / "prepared")
    provenance = read_json(refs["run"])
    directory = tmp_path / "native"
    real_popen = runner.subprocess.Popen

    class Interrupted:
        def __init__(self, *args, **kwargs):
            self.process = real_popen(*args, **kwargs)
            self.interruption_injected = False

        def __getattr__(self, name):
            return getattr(self.process, name)

        def wait(self, timeout=None):
            if timeout is None or self.interruption_injected:
                return self.process.wait(timeout=timeout)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                checkpoint = directory / "completed_progress.json"
                if checkpoint.is_file() and (engine != "e2e" or any(
                    candidate["native_check"].get("refinement_type") == "BFGS"
                    for candidate in read_json(checkpoint)["payload"]["candidates"]
                )):
                    # Inject the search interruption once; cleanup must reap the real process.
                    self.interruption_injected = True
                    if exit_kind == "wall":
                        raise subprocess.TimeoutExpired(self.process.args, timeout)
                    self.process.kill()
                    return self.process.wait()
                if self.process.poll() is not None:
                    return self.process.returncode
                time.sleep(0.05)
            raise subprocess.TimeoutExpired(self.process.args, timeout)

    monkeypatch.setattr(runner.subprocess, "Popen", Interrupted)
    artifacts = runner.run_discovery(refs, engine, 0, directory)
    summary = read_json(artifacts["summary"])
    assert summary["status"] == "partial", summary
    assert summary["native_execution_status"] == ("interrupted" if exit_kind == "wall" else "failed")
    assert summary["termination_reason"] == ("hard_wall_limit" if exit_kind == "wall" else "native_failure")
    assert read_json(summary["original_execution"]["artifact"])["status"] in {"failed", "timeout"}
    if engine == "physo":
        assert summary["native_work"]["optimizer_steps"] >= 1
    elif engine == "parfam":
        assert summary["checkpoint_stage"] == "completed native family"
        assert summary["native_completed_family_fits"] >= 1
        assert summary["native_family_evaluations"] > 0
        assert not summary["native_fit_completed"]
    else:
        assert summary["checkpoint_stage"] == "native_refinement"
        assert summary["native_refinement_counts"]["BFGS"] >= 1
        assert summary["native_refinement_counts"]["NoRef"] >= 1
    assert summary["exported_candidates"] > 0
    sources = [{"discovery": artifacts["summary"], "prepared_run": refs["run"]}]
    study = create_study(public_study_input({"prepared_run": refs["run"], "sources": sources}), run_dir=tmp_path / "study")
    _, records, rows, _ = load_study(study)
    assert any(v["kind"] == "explicit" for v in records)
    assert all(v["origin"]["summary"]["status"] == "partial" for v in records)
    assert not (tmp_path / "final_access.json").exists()
    write_json(
        tmp_path / "native_progress_control.json",
        {
            "scope": "Actual first completed native work followed by injected interruption; no convergence claim.",
            "summary": summary,
            "records": len(records),
            "eligible": sum(v["eligible"] for v in rows),
            "Final_used": False,
        },
    )
