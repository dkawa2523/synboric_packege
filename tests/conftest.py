import os
from copy import deepcopy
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
def synthetic_config(tmp_path):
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
        "constraints": {"max_nodes": 30},
    }


@pytest.fixture
def synthetic_problem(synthetic_config):
    """Declare public input over the same frozen synthetic observations."""
    return {
        "data": deepcopy(synthetic_config["data"]),
        "split": deepcopy(synthetic_config["split"]),
        "search": {"engines": ["dictionary"], "max_wall_seconds": 20},
        "evaluation": {"mode": "holdout"},
        "requirements": {"max_nodes": 30, "required_responses": {}},
    }
