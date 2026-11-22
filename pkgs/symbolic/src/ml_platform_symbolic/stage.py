"""Explicit preparation and inference entrypoints; discovery consumes prepared data only."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ml_platform_core.result import RunResult

from .config import load_config, resolve_config
from .data import digest, prepare, public_unit, read_json, write_json
from .hypotheses import load_prediction
from .model import load_model


def infer(cfg, directory):
    path = Path(cfg["model"]["local_model_path"])
    model = load_model(path) if path.suffix == ".zip" else load_prediction(path)
    from .data import read_observations

    frame = read_observations(cfg["data"]["local_path"], identifiers=(), optional_identifiers=cfg["data"]["id_columns"])
    units = cfg["data"]["units"]
    target_column = model.schema["target"].get("column")
    output_unit = units.get(target_column)
    input_units = {k: v for k, v in units.items() if k != target_column}
    prediction = model.predict(frame, units=input_units, output_unit=output_unit)
    output = pd.DataFrame({"row_index": np.arange(len(frame)), "prediction": prediction})
    for column in cfg["data"]["id_columns"]:
        if column in frame:
            output[column] = frame[column]
    path = directory / "predictions.csv"
    output.to_csv(path, index=False)
    X = model.input_matrix(frame, input_units)
    ranges = model.schema.get("feature_ranges")
    outside = None if ranges is None else ((np.asarray(ranges)[:, 0] > X) | (np.asarray(ranges)[:, 1] < X)).any(axis=1)
    summary = {
        "status": "ok",
        "n_rows": len(frame),
        "input_units": input_units,
        "prediction_unit": output_unit
        if output_unit is not None
        else public_unit(model.schema, model.schema["target"]),
        "out_of_range_rows": None if outside is None else int(outside.sum()),
        "model_sha256": digest(cfg["model"]["local_model_path"]),
    }
    return RunResult(
        directory,
        artifacts={"result_summary": write_json(directory / "result_summary.json", summary)},
        tables={"predictions": path},
        extra=summary,
    )


def prepare_problem(config, *, run_dir, study_plan=None):
    """Freeze one public problem and review its native requests without searching."""
    from .input_review import review_prepared

    raw = load_config(config) if isinstance(config, (str, Path)) else config
    cfg = resolve_config(raw)
    plan = None
    if study_plan is not None:
        from .equation_evaluation.api import validate_study_plan

        plan = load_config(study_plan) if isinstance(study_plan, (str, Path)) else dict(study_plan)
        validate_study_plan(plan)
        if {"prepared_run", "problem", "sources"} & set(plan):
            raise ValueError("The study plan uses this preparation and its discovery sources")
    directory = Path(run_dir).resolve()
    if directory.exists():
        raise ValueError(f"Preparation run_dir must be new: {directory}")
    refs = prepare(cfg, directory)
    provenance = read_json(refs["run"])
    if plan is not None:
        from .equation_evaluation.api import resolve_study_inputs

        resolve_study_inputs(plan, refs, provenance)
        refs["study_plan"] = str(write_json(Path(refs["run"]).with_name("study_plan.json"), plan))
    review = review_prepared(refs)
    refs["review"] = str(write_json(Path(refs["run"]).with_name("input_review.json"), review))
    provenance["preparation"] = {"review_sha256": digest(refs["review"])}
    if "study_plan" in refs:
        provenance["preparation"]["study_plan_sha256"] = digest(refs["study_plan"])
    write_json(refs["run"], provenance)
    return refs


def run_task(config: Mapping[str, Any], *, run_dir: Path) -> RunResult:
    """Inference transport only; scientific stages have explicit public functions."""
    if config.get("task") != "symbolic_infer":
        raise ValueError("Use prepare_problem and run_discovery with a frozen preparation; stage configuration was removed")
    if set(config) != {"task", "data", "model"}:
        raise ValueError("Inference accepts task, data and model only")
    data, model = config["data"], config["model"]
    if (not isinstance(data, Mapping) or set(data) - {"local_path", "units", "id_columns"}
            or not isinstance(model, Mapping) or set(model) != {"local_model_path"}):
        raise ValueError("Inference needs a data.local_path, optional units/id_columns and model.local_model_path")
    if any(not isinstance(value, (str, Path)) or not str(value) for value in (data.get("local_path"), model["local_model_path"])):
        raise ValueError("Inference data and model paths must be nonempty")
    units, identifiers = data.get("units", {}), data.get("id_columns", [])
    if (not isinstance(units, dict) or any(not isinstance(k, str) or not isinstance(v, (str, type(None))) or v == ""
                                           for k, v in units.items())):
        raise ValueError("Inference units must map column names to nonempty labels or null")
    if (not isinstance(identifiers, list) or any(not isinstance(value, str) or not value for value in identifiers)
            or len(set(identifiers)) != len(identifiers)):
        raise ValueError("Inference id_columns must contain distinct nonempty names")
    cfg = {"data": {"local_path": data["local_path"], "units": units, "id_columns": identifiers}, "model": model}
    directory = Path(run_dir).resolve()
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f"run_dir must be new or empty: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    return infer(cfg, directory)
