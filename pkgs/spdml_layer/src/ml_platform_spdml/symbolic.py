"""Optional transport for symbolic RunResult. Copy beside the platform's reports.py.

Call only with an explicitly created local/offline or authorized live Task.
This module owns SDK use; the numerical package never creates a Task.
"""

from pathlib import Path

import pandas as pd


def report_symbolic_result(task, result):
    """Upload an explicit saved result without choosing or registering a model."""
    logger = task.get_logger()
    for name, path in {**result.artifacts, **result.tables, **result.plots}.items():
        uploaded = task.upload_artifact(name=name, artifact_object=str(Path(path)), wait_on_upload=True)
        if uploaded is False:
            raise RuntimeError(f"Artifact upload failed: {name}")
    for name, value in result.metrics.items():
        logger.report_scalar(title="Symbolic", series=name, value=value, iteration=0)
    for name, path in result.tables.items():
        if Path(path).suffix.lower() == ".csv":
            logger.report_table(title="Symbolic", series=name, iteration=0, table_plot=pd.read_csv(path))
    logger.report_text(f"Symbolic result: {result.run_dir}")
    logger.flush(wait=True)
