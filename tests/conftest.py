import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session", autouse=True)
def source_workers():
    """Source tests and their Python workers execute the same checkout.

    Pytest's pythonpath changes sys.path, not the environment inherited by
    workers. Installed-package acceptance explicitly clears these variables.
    """
    project = Path(__file__).resolve().parents[1]
    roots = [str(project / "pkgs/symbolic/src"), str(project / "pkgs/spdml_layer/src")]
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PYTHONPATH", os.pathsep.join([*roots, *filter(None, [os.environ.get("PYTHONPATH")])]))
        yield


@pytest.fixture
def bounded_pool_job():
    from ml_platform_symbolic.engines.registry import engine_capabilities, get_engine
    from ml_platform_symbolic.profile_evidence import search_application

    def job(engine, request):
        caps = engine_capabilities(get_engine(engine))
        values = {"engine": engine, "seed": request.seed, "split_seed": request.seed,
                  "device": "cpu", "operators": request.operators, "limits": request.limits,
                  "candidate_pool_policy": "pareto_diverse", "max_export_candidates": 1}
        values["preflight"] = {"decision": {"capabilities": caps, "constraint_application": search_application(values, caps)}}
        return values

    return job


@pytest.fixture
def synthetic_problem(tmp_path):
    x = np.linspace(0.5, 3, 60)
    frame = pd.DataFrame(
        {"sample_id": [f"r{i}" for i in range(60)], "group": np.repeat(np.arange(20), 3), "x": x, "y": 2 * x * x + 1}
    )
    labels = np.repeat(["train"] * 12 + ["selection"] * 4 + ["final"] * 4, 3)
    table, split = tmp_path / "table.csv", tmp_path / "split.csv"
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=labels).to_csv(split, index=False)
    return {
        "data": {
            "local_path": str(table),
            "target_column": "y",
            "feature_columns": ["x"],
            "units": {"x": "1", "y": "1"},
        },
        "split": {"file": str(split), "group_column": "group"},
        "search": {"engines": ["dictionary"], "max_wall_seconds": 20},
        "evaluation": {"mode": "holdout"},
        "requirements": {"max_nodes": 30, "required_responses": {}},
    }
