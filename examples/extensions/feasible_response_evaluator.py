"""Example explicit evaluator extension: response along a feasible physical path.

Installed/imported intentionally by the caller, never unpickled from a model.
No selection, fitting, Final reads or physical sign assertions live here.
"""

import numpy as np
import pandas as pd
from ml_platform_symbolic import Prediction
from ml_platform_symbolic.coordinates import input_variables
from ml_platform_symbolic.units import convert_width, public_unit


def run(context, records, rows, arrays, directory, options):
    columns = [v["column"] for v in input_variables(context)]
    if set(options["direction"]) != set(columns):
        raise ValueError("Path direction names all source columns, including zeros")
    center = np.asarray([[p[c] for c in columns] for p in options["points"]], float)
    direction = np.asarray([options["direction"][c] for c in columns], float)
    step = float(options["step"])
    if not np.isfinite(step) or step <= 0 or not np.isfinite(center).all() or not np.isfinite(direction).all():
        raise ValueError("Finite public points/direction and a positive finite path step are required")
    points = [pd.DataFrame(center + amount * step * direction, columns=columns) for amount in (-1, 0, 1)]
    results = []
    for record, row in zip(records, rows, strict=True):
        if options.get("ids") and record["id"] not in options["ids"]:
            continue
        if not row["prediction_available"]:
            results.append(
                {
                    "id": record["id"],
                    "outcome": "unavailable",
                    "reason": "Residual-only view has no target response",
                    "questions": [],
                }
            )
            continue
        prediction = Prediction(record, {})
        target_unit = prediction.schema["target"].get("unit")
        values = [prediction.evaluate(frame, output_unit=target_unit) for frame in points]
        valid = np.logical_and.reduce([pair[1] for pair in values])
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            response = (values[2][0] - values[0][0]) / (2 * step)
        response = convert_width(response, target_unit, options["output_unit"])
        valid &= np.isfinite(response)
        result = {
            "kind": "finite_path_response",
            "status": "established" if valid.all() else "undetermined",
            "definition": "symmetric finite-step response along declared feasible source path; model property, not causal effect or global derivative",
            "points": options["points"],
            "direction": options["direction"],
            "input_units": {v["column"]: public_unit(prediction.schema, v)
                            for v in input_variables(prediction.schema)},
            "step": step,
            "path_unit": options["path_unit"],
            "output_unit": options["output_unit"],
            "values": [float(v) if ok else None for v, ok in zip(response, valid, strict=True)],
            "unit": f"({options['output_unit']})/({options['path_unit']})",
            "n_valid": int(valid.sum()),
            "n_points": len(valid),
        }
        results.append({"id": record["id"], "outcome": "ok" if valid.all() else "unavailable", "questions": [result]})
    return {
        "outcome": "ok" if any(r["outcome"] == "ok" for r in results) else "unavailable",
        "result_kind": "behavior.feasible_path/v1",
        "results": results,
        "assumptions": "Caller supplied public-coordinate points and direction per path unit, output increment units and a finite step. The bound predictor checks every stencil row; infeasible or undefined rows remain masked. No fit, infinitesimal derivative or causal sign claim.",
    }
