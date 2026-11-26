"""Actual Effector0.6 effects with explicit common frames, centering and absolute level."""

from importlib.metadata import version

import numpy as np

from ...hypotheses import evaluate_prediction
from ..numerical import finite_jacobian, prerequisite_failure, study_region_mask


def _finite(values):
    return [float(value) if np.isfinite(value) else None for value in np.asarray(values)]


def run(context, records, rows, arrays, directory, options):
    import effector

    if version("effector") != "0.6.0":
        raise ValueError("This verified bridge requires effector0.6.0")
    kind = options.get("kind", "rhale")
    if kind not in {"ale", "rhale"}:
        raise ValueError("Effector kind is ale or rhale")
    center = options.get("centering", "zero_start")
    if center not in {False, "zero_start", "zero_integral"}:
        raise ValueError("Centering is false, zero_start or zero_integral")
    bins, grid_points = options.get("bins", 8), options.get("grid_points", 33)
    if type(bins) is not int or not 2 <= bins <= 64 or type(grid_points) is not int or not 2 <= grid_points <= 256:
        raise ValueError("Explicit Fixed bins2..64 and grid_points2..256 required")
    role = context["data_roles"]["behavior_reference"]
    X = arrays[role + "_X"]
    variables, target = context["variables"], context["target"]
    columns = [v["column"] for v in variables]
    features = options.get("features", columns)
    if not set(features) <= set(columns):
        raise ValueError("Effect features use execution-coordinate column names")
    limits = np.vstack([X.min(axis=0), X.max(axis=0)])
    schema = {"feature_names": columns, "feature_types": ["continuous"] * len(columns), "target_name": target["column"]}
    results = []
    for record, row in zip(records, rows, strict=True):
        if options.get("ids") and record["id"] not in options["ids"]:
            continue
        failure = prerequisite_failure(record, row)
        if failure:
            results.append({"id": record["id"], "outcome": "unavailable", "reason": failure})
            continue

        if row.get("prediction_available") is False:
            results.append(
                {"id": record["id"], "outcome": "unavailable", "reason": "Behavior effects require an X-only prediction view"}
            )
            continue

        def model(points, record=record):
            prediction, valid = evaluate_prediction(record, points)
            return np.where(valid, prediction, np.nan)

        def jacobian(points, record=record):
            return finite_jacobian(
                record, points, variables, target, context["working_derivative_steps"],
                automatic=context["automatic_working_derivative_steps"],
            )

        kwargs = {
            "data": X,
            "model": model,
            "nof_instances": "all",
            "axis_limits": limits,
            "schema": schema,
            "random_state": 42,
        }
        engine = (
            effector.RHALE(**kwargs, model_jac=jacobian, data_effect=jacobian(X))
            if kind == "rhale"
            else effector.ALE(**kwargs)
        )
        if not np.array_equal(engine.indices, np.arange(len(X))):
            raise ValueError("Native axis limits/ingestion changed rows; mask alignment not established")
        curves, states = [], []
        for feature in features:
            k = columns.index(feature)
            if limits[0, k] == limits[1, k]:
                states.append({"feature": feature, "region": None, "outcome": "not_applicable",
                               "reason": "Constant reference feature; no continuous effect frame"})
                continue
            grid = np.linspace(limits[0, k], limits[1, k], grid_points)
            try:
                engine.fit(k, centering=center,
                           binning_method=effector.axis_partitioning.Fixed(nof_bins=bins, min_points_per_bin=0))
                engine.eval(k, grid, centering=center)
            except (ValueError, AssertionError, FloatingPointError) as error:
                states.append({"feature": feature, "region": None, "outcome": "unavailable", "reason": str(error)})
                continue
            for name in context["regions"]:
                mask = study_region_mask(context, arrays, role, name)
                if mask.sum() < 2:
                    states.append({"feature": feature, "region": name, "outcome": "unavailable",
                                   "n_reference_rows": int(mask.sum()), "reason": "Fewer than two reference rows"})
                    continue
                try:
                    effect = np.asarray(engine.eval(k, grid, centering=center, mask=mask))
                    heter = np.asarray(engine.eval_heter(k, grid, mask=mask))
                    # Fixed-version summary is for THIS feature and mask, not the
                    # last cache entry left by a different region or centering.
                    summary = engine._summary(k, mask)
                    native_limits = np.asarray(summary["limits"])
                    counts = np.histogram(X[mask, k], bins=native_limits)[0]
                    locations = np.clip(np.searchsorted(native_limits, grid, side="right") - 1, 0, len(counts)-1)
                    supported = counts[locations] > 0
                    valid, heter_valid = np.isfinite(effect), np.isfinite(heter)
                    state = "ok" if valid.all() else "partial" if valid.any() else "unavailable"
                    curve = {
                        "feature": feature, "region": name, "outcome": state,
                        "reason": None if valid.all() else "Nonfinite native values retained; no reference rows dropped",
                        "x": grid.tolist(), "effect": _finite(effect), "valid": valid.tolist(),
                        "supported": supported.tolist(), "heterogeneity": _finite(heter),
                        "heterogeneity_valid": heter_valid.tolist(), "native_bin_limits": native_limits.tolist(),
                        "points_per_bin": counts.tolist(), "grid_bin_index": locations.tolist(),
                        "bin_effect": _finite(summary["bin_effect"]),
                        "bin_effect_valid": np.isfinite(summary["bin_effect"]).tolist(),
                        "bin_variance": _finite(summary["bin_variance"]),
                        "bin_variance_valid": np.isfinite(summary["bin_variance"]).tolist(),
                        "bin_effect_unit": f"{target['unit']}/{variables[k]['unit']}",
                        "n_reference_rows": int(mask.sum()), "centering": center,
                        "effect_unit": target["unit"], "input_unit": variables[k]["unit"],
                        "heterogeneity_unit": f"({target['unit']}/{variables[k]['unit']})^2",
                        "heterogeneity_meaning": "conditional slope variance, not coefficient CI or predictive uncertainty",
                        "empty_bins": "Native interpolation may fill empty bins; supported=false remains unsupported",
                    }
                    curves.append(curve)
                    states.append({key: curve[key] for key in ("feature", "region", "outcome", "reason", "n_reference_rows")})
                except (ValueError, AssertionError, FloatingPointError) as error:
                    states.append({"feature": feature, "region": name, "outcome": "unavailable", "reason": str(error)})
        prediction = model(X)
        results.append(
            {
                "id": record["id"],
                "outcome": "ok" if curves and all(curve["outcome"] == "ok" for curve in curves)
                and not any(state["outcome"] == "unavailable" for state in states) else "partial" if curves else "unavailable",
                "reason": "; ".join(state["reason"] for state in states if state.get("reason")) or None,
                "curves": curves, "curve_states": states,
                "absolute_reference_X": X[0].tolist(),
                "absolute_reference_prediction": float(prediction[0]) if np.isfinite(prediction[0]) else None,
                "mean_prediction": float(np.mean(prediction)) if np.isfinite(prediction).all() else None,
                "reference_role": role,
                "jacobian_method": ("working-coordinate finite differences (one-sided at valid boundaries)"
                                    if kind == "rhale" else "native ALE finite changes"),
            }
        )
    return {
        "outcome": "ok" if results and all(r["outcome"] == "ok" for r in results) else "partial" if any(r.get("curves") for r in results) else "unavailable",
        "result_kind": "behavior.effects/v2",
        "method_variant": kind,
        "version": version("effector"),
        "license": "MIT",
        "axis_limits": limits.tolist(),
        "binning": {"kind": "Fixed", "count": bins},
        "reference_role": role,
        "results": results,
        "scope": "conditional effects on declared reference data; no causal or global physics guarantee",
    }
