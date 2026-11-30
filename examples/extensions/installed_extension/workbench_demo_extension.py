"""Installed extension example: disconnected region and real NumPy polynomial fit.

This is a declared polynomial family, not general symbolic discovery. Initialization
is explicitly requested by the application/CLI; model loading never imports it.
"""

import numpy as np

__version__ = "1.0.0"


def contains(X, settings):
    return np.logical_or.reduce([(X[:, 0] >= a) & (X[:, 0] <= b) for a, b in settings["intervals"]])


def validation_points(seed, settings):
    return [[value] for interval in settings["intervals"] for value in interval]


def initialize():
    from ml_platform_symbolic.domains import register_region
    from ml_platform_symbolic.engines.registry import register_engine
    from ml_platform_symbolic.equation_evaluation.api import register_evaluator

    register_region("demo_disconnected", __version__, contains=contains, validation_points=validation_points)
    register_engine("numpy_polynomial_demo", __name__)
    register_evaluator("region_membership_demo", axis="domain_membership", module=__name__, options={"points"})


def capabilities():
    return dict(
        role="Fit a declared univariate polynomial family on Train using NumPy least squares",
        operators=["add", "mul", "pow_int"],
        supported_options=["degree"],
        constraints={"operators": "verify the declared degree fits the allowed operators before fitting",
                     "units": "postchecked", "domain": "provided feasible points", "max_nodes": "postchecked"},
        requires_assets=False,
        devices=["cpu"],
    )


def validate_request(request, context):
    from ml_platform_symbolic.engines.base import validate_options

    validate_options(request.options, {"degree"})
    degree = request.options.get("degree", 2)
    if request.X.shape[1] != 1 or type(degree) is not int or not 1 <= degree <= 4:
        raise ValueError("Example supports one input and an explicitly chosen degree1..4")
    # The example deliberately has a narrow, truthful unit boundary. A production
    # adapter can use the common dimensional helpers for its own native basis.
    if request.variables[0].get("unit") != "1" or request.target.get("unit") != "1":
        raise ValueError("Demo polynomial coefficients are dimensionless only")
    required_operators = {"add", "mul"} | ({"pow_int"} if degree > 1 else set())
    if missing := required_operators.difference(request.operators):
        raise ValueError(f"Degree {degree} polynomial requires operators {sorted(missing)}")
    return degree


def polynomial_equation(coefficients, variable):
    if not np.isfinite(coefficients).all():
        raise ValueError("Power-basis conversion produced a nonfinite coefficient")
    terms, parameters = [], {}
    for power, value in enumerate(coefficients):
        name = f"c{power}"
        parameters[name] = dict(
            value=float(value), unit="1", trainable=True, origin="numpy_polynomial_fit", bounds=[None, None]
        )
        term = {"param": name}
        if power:
            feature = {"var": variable}
            if power > 1:
                feature = {"op": "pow_int", "args": [feature, {"const": power}]}
            term = {"op": "mul", "args": [term, feature]}
        terms.append(term)
    ast = terms[0]
    for term in terms[1:]:
        ast = {"op": "add", "args": [ast, term]}
    return dict(schema_version=3, ast=ast, parameters=parameters)


def discover(request, context):
    from ml_platform_symbolic.data import write_json
    from ml_platform_symbolic.engines.base import (
        DiscoveryResult,
        checked_candidate,
        native_input_context,
        native_output,
        rejected_export,
        validated_request,
    )

    degree = validated_request(request, context, validate_request)
    native = np.polynomial.Polynomial.fit(request.X[:, 0], request.y, degree)
    original = dict(
        algorithm="numpy.polynomial.Polynomial.fit", numpy_version=np.__version__,
        degree=degree, native_coefficients=native.coef.tolist(),
        domain=native.domain.tolist(), window=native.window.tolist(),
    )
    semantics = {"basis": "NumPy power basis with an affine domain-to-window map; exported coefficients use x directly"}
    candidates, rejected = [], []
    equation = None
    try:
        equation = polynomial_equation(native.convert().coef, request.variables[0]["id"])
        candidate = checked_candidate(0, equation, request, lambda X: native(X[:, 0]))
    except (ValueError, TypeError, OverflowError, FloatingPointError) as error:
        output = native_output(0, request, original, error=error, equation=equation, semantics=semantics)
        rejected.append(rejected_export(output))
    else:
        output = native_output(0, request, original, candidate=candidate, semantics=semantics)
        candidates.append(candidate)
    artifact = write_json(context.work_dir / "numpy_native_fit.json", output["native"])
    return DiscoveryResult(
        candidates,
        "ok" if candidates else "failed",
        dict(native_execution_status="completed", effective_degree=degree, native_effective_rows=len(request.X),
             native_work={"completed_least_squares_fits": 1}, native_outputs=[output], rejected_exports=rejected,
             native_output_context=native_input_context(request, request.variables, request.target)),
        {"native_fit": str(artifact)},
    )


def run(context, records, rows, arrays, directory, options):
    import pandas as pd
    from ml_platform_symbolic import Prediction
    from ml_platform_symbolic.coordinates import execution_region
    from ml_platform_symbolic.domains import region_mask

    region = execution_region(context.get("input_geometry"), context["variables"])
    reference_mask = region_mask(arrays["domain_X"], region)
    points = options["points"]
    if not isinstance(points, list) or not points or not all(type(x) in (float, int) and np.isfinite(x) for x in points):
        raise ValueError("Declare a nonempty list of finite input points")
    column = context["variables"][0]["column"]
    frame = pd.DataFrame({column: points})
    results = []
    for record in records:
        values, valid = Prediction(record, {}).evaluate(frame)
        answer = dict(
            kind="extension_sampled_response",
            status="established" if valid.all() else "undetermined",
            points=[{column: value} for value in points],
            values=[float(value) if ok else None for value, ok in zip(values, valid, strict=True)],
            valid=valid.tolist(),
            unit="1",
        )
        results.append(dict(id=record["id"], outcome="ok", n_points=len(reference_mask),
                            all_feasible=bool(reference_mask.all()), questions=[answer]))
    return dict(
        outcome="ok",
        result_kind="domain.membership/v1",
        results=results,
        scope="Declared finite points checked against the frozen extension region and formula",
    )
