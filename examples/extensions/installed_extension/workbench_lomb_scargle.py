"""Floating-mean Lomb–Scargle search on an explicitly supplied frequency grid in Hz."""

from time import monotonic

import numpy as np

__version__ = "1.0.0"


def initialize():
    from ml_platform_symbolic.engines.registry import register_engine

    register_engine("lomb_scargle", __name__)


def capabilities():
    return dict(
        role="Compare a single periodic component and a fitted offset on irregular time observations",
        operators=["add", "mul", "sin", "cos"],
        supported_options=["frequencies_hz"],
        fit_risks=["rows", "equal_groups"],
        constraints={
            "operators": "fixed harmonic basis checked before fitting",
            "allowed_variables": "requires one permitted time coordinate",
            "units": "seconds and declared target units in the native basis; common equation checked after export",
            "max_nodes": "postchecked in the original input coordinates",
        },
        requires_assets=False,
        devices=["cpu"],
    )


def validate_request(request, context):
    from ml_platform_symbolic.engines.base import validate_options
    from ml_platform_symbolic.units import unit_spec

    validate_options(request.options, {"frequencies_hz"})
    if len(request.variables) != 1 or request.variables[0].get("unit") != "s":
        raise ValueError("Lomb–Scargle requires one time input in working seconds")
    allowed = request.limits.get("allowed_variables")
    if allowed is not None and request.variables[0]["id"] not in allowed:
        raise ValueError("The time input must be an allowed variable")
    if unit_spec(request.target.get("unit")) is None:
        raise ValueError("Lomb–Scargle needs a declared target unit for its offset and amplitudes")
    if missing := set(capabilities()["operators"]).difference(request.operators):
        raise ValueError(f"The sinusoidal basis requires the missing operators {sorted(missing)}")
    grid = request.options.get("frequencies_hz")
    if not isinstance(grid, list) or not grid or not all(type(f) in (float, int) for f in grid):
        raise ValueError("Declare frequencies_hz as a nonempty ordered list of numbers in cycles per second")
    try:
        frequency = np.asarray(grid, dtype=np.float64)
    except OverflowError as error:
        raise ValueError("frequencies_hz must be representable in float64") from error
    if (not np.isfinite(frequency).all() or np.any(frequency <= 0)
            or np.any(frequency[1:] <= frequency[:-1]) or np.any(frequency > np.finfo(float).max / (2 * np.pi))):
        raise ValueError("frequencies_hz must be positive, finite, strictly increasing and representable in rad/s")
    return frequency


def harmonic_equation(request, frequency, coefficients):
    from ml_platform_symbolic.units import quantity_role

    unit = request.target["unit"]
    role = quantity_role(request.target)
    parameters = {}
    for name, value in zip(("offset", "sine", "cosine"), coefficients, strict=True):
        parameters[name] = dict(value=float(value), unit=unit, trainable=True, bounds=[None, None],
                                origin="astropy_frequency_conditional_least_squares")
        if role is not None:
            parameters[name]["coordinate_role"] = role if name == "offset" else "difference"
    parameters["omega"] = dict(value=float(2 * np.pi * frequency), unit="rad/s", trainable=False,
                               bounds=[None, None], origin="selected_on_train_from_declared_frequency_grid")
    angle = {"op": "mul", "args": [{"param": "omega"}, {"var": request.variables[0]["id"]}]}
    ast = {"param": "offset"}
    for op, amplitude in (("sin", "sine"), ("cos", "cosine")):
        term = {"op": "mul", "args": [{"param": amplitude}, {"op": op, "args": [angle]}]}
        ast = {"op": "add", "args": [ast, term]}
    return dict(schema_version=3, ast=ast, parameters=parameters)


def discover(request, context):
    import astropy
    from astropy.timeseries import LombScargle
    from ml_platform_symbolic.data import write_json
    from ml_platform_symbolic.engines.base import (
        DiscoveryResult, checked_candidate, native_input_context, native_output, rejected_export, validated_request,
    )

    grid = validated_request(request, context, validate_request)
    weights = request.weights
    if weights is not None and (not np.isfinite(weights).all() or np.any(weights <= 0)):
        raise ValueError("All Train fit weights must be positive and finite")
    dy = None if weights is None else 1 / np.sqrt(weights)
    native = LombScargle(request.X[:, 0], request.y, dy=dy, fit_mean=True, center_data=False,
                         nterms=1, normalization="standard")
    survey = dict(algorithm="astropy.timeseries.LombScargle", version=astropy.__version__, method="chi2",
                  fit_mean=True, center_data=False, nterms=1, normalization="standard",
                  time_unit="s", frequency_unit="Hz", frequencies_hz=grid.tolist(), scores=[],
                  weighting="equal rows" if dy is None else "declared Train fit weights via dy = 1/sqrt(weight)")
    best = None
    power_calls = 0
    reason = None
    interrupted = False
    if np.all(request.y == request.y[0]):
        reason = "Constant Train target has zero reference residual and no defined standard periodogram"
    else:
        for frequency in grid:
            if context.deadline is not None and monotonic() >= context.deadline:
                interrupted = True
                best = None
                reason = "Deadline reached before completing the declared grid; no frequency selected"
                break
            score = {"frequency_hz": float(frequency)}
            survey["scores"].append(score)
            try:
                score["rank"] = int(np.linalg.matrix_rank(native.design_matrix(frequency)))
                if score["rank"] < 3:
                    raise ValueError("Train harmonic design has rank below three")
                power_calls += 1
                power = float(native.power(frequency, method="chi2"))
                if not np.isfinite(power):
                    raise ValueError("Native standard periodogram power is nonfinite")
            except (np.linalg.LinAlgError, ValueError, FloatingPointError) as error:
                score.update(power=None, reason=str(error))
                continue
            score["power"] = power
            if best is None or power > best["power"]:
                best = score
        if best is None and not interrupted:
            reason = "No declared frequency produced a full-rank finite Train periodogram score"

    outputs, candidates, rejected = [], [], []
    coefficient_fits = 0
    parity_model_calls = 0
    if best is not None:
        frequency = best["frequency_hz"]
        original = dict(frequency_hz=frequency, power=best["power"], coefficient_order=["offset", "sine", "cosine"])
        equation = None
        stage = "native_coefficient_fit"
        try:
            coefficient_fits += 1
            coefficients = native.model_parameters(frequency, units=False)
            original["coefficients"] = coefficients.tolist()
            if not np.isfinite(coefficients).all():
                raise ValueError("Nonfinite fitted harmonic coefficients")
            stage = "equation_construction"
            equation = harmonic_equation(request, frequency, coefficients)

            def predict_native(X):
                nonlocal parity_model_calls
                parity_model_calls += 1
                return native.model(X[:, 0], frequency)

            candidate = checked_candidate(0, equation, request, predict_native,
                                          reference="astropy.timeseries.LombScargle.model")
        except (np.linalg.LinAlgError, ValueError, FloatingPointError, OverflowError) as error:
            output = native_output(0, request, original, error=error, equation=equation, stage=stage,
                                   semantics={"basis": "offset + sine*sin(2*pi*f*t) + cosine*cos(2*pi*f*t)"})
            rejected.append(rejected_export(output))
            reason = str(error)
        else:
            output = native_output(0, request, original, candidate=candidate)
            candidates.append(candidate)
        outputs.append(output)
    survey["selected"] = best
    survey["reason"] = reason
    survey["evaluated_entire_grid"] = len(survey["scores"]) == len(grid)
    artifact = write_json(context.work_dir / "periodogram.json", survey)
    # A constant series or a wholly rank-deficient grid has no identified
    # periodic component. The search completed without an executable return.
    unidentifiable = all(score.get("rank", 3) < 3 for score in survey["scores"])
    status = "ok" if candidates or unidentifiable else "failed"
    if interrupted:
        status = "partial"
    return DiscoveryResult(
        candidates, status,
        dict(native_execution_status="interrupted" if interrupted else "completed",
             reason=reason, native_effective_rows=len(request.X),
             native_work={"declared_frequencies": len(grid), "rank_checks": len(survey["scores"]),
                          "periodogram_scores_attempted": power_calls, "selected_coefficient_fits_attempted": coefficient_fits,
                          "native_model_calls_for_parity": parity_model_calls},
             native_outputs=outputs, rejected_exports=rejected,
             native_output_context=native_input_context(request, request.variables, request.target)),
        {"periodogram": str(artifact)},
    )
