"""Real TorchSISSO feature expansion and sparse regression; full-precision bridge."""

import hashlib
import sys
from copy import deepcopy
from fractions import Fraction
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import write_json
from ..domains import region_points
from ..expressions import inspect_equation, parse_expression
from ..units import DIMENSION_NAMES, require_canonical, unit_dimensions
from .base import (
    DiscoveryResult,
    checked_candidate,
    constraint_activity,
    native_input_context,
    native_input_indices,
    validated_request,
    native_output,
    rejected_export,
    validate_options,
)

NATIVE_NAMES = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "exp": "exp",
    "log": "ln",
    "sin": "sin",
    "cos": "cos",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
}
OPERATORS = {*NATIVE_NAMES, "pow_int"}


SUPPORTED_OPTIONS = {
    "dimensional",
    "k",
    "n_expansion",
    "n_term",
    "response_max_iterations",
}


def capabilities():
    return {
        "role": '記述子展開・screening・疎回帰。少数記述子の説明を探す。',
        "input_projection": True,
        "unit_search": {'defaults': {'dimensional': True}, 'choices': {'dimensional': [True]}, 'templates': True},
        "equation_template": True,
        "fixed_constants": "template_only",
        "template_scope": "one affine shared slot with identical arguments or multiple unary variable calls; fixed signed gains and known offset; a cancelled slot intercept is fixed to zero; dimensional only; hard finite-point response conditions use original observations",
        "supported_options": sorted(SUPPORTED_OPTIONS),
        "operators": sorted(OPERATORS),
        "requires_assets": False,
        "search_constraints": ["probes", "response_bounds", "response_checks"],
        "response_enforcement": {"default": "hard", "supported": ["hard"], "stage": "constrained-SIS subset coefficient optimization and residual update"},
        "constraints": {
            "operators": "native descriptor operators; required affine add/mul checked before search",
            "units": "explicit dimensional mode: rejects unreachable basic dimensions before native expansion, then native target-dimension descriptor filter, dimensionless coefficients and target-unit intercept; nondimensional mode: coefficient units unknown; common structural check",
            "max_nodes": "source AST descriptor/combination budget before native affine coefficient fits; feature expansion intermediates not bounded",
            "variables": "disallowed columns excluded before native search; full-schema export/prediction checked",
            "allowed_variables": "native input-column subset with original IDs; no constant-only or mapped-input/template subset fallback",
            "probes": "finite-point hard constrained coefficient fit for each explored SIS subset; no global guarantee",
            "response_bounds": "hard coefficient constraints within subset search",
            "response_checks": "finite-step hard coefficient constraints within subset search; not analytic derivative proof",
        },
    }


def _equation(names, coefficients, intercept, variables, target_unit=None, *, fit_intercept=True):
    parameters = {
        "intercept": {
            "value": float(intercept),
            "trainable": fit_intercept,
            "bounds": [None, None] if fit_intercept else [0., 0.],
            "unit": target_unit,
            "origin": "native_regression_solve" if fit_intercept else "fixed_representative_of_cancelled_shared_slot_intercept",
        }
    }
    root = {"param": "intercept"}
    for index, (name, value) in enumerate(zip(names, coefficients, strict=True)):
        descriptor = parse_expression(name.replace("ln(", "log("), variables, trainable=False)
        key = f"c{index}"
        parameters[key] = {
            "value": float(value),
            "trainable": True,
            "origin": "native_regression_solve",
            "bounds": [None, None],
            "unit": "1" if target_unit is not None else None,
        }
        root = {"op": "add", "args": [root, {"op": "mul", "args": [{"param": key}, descriptor["ast"]]}]}
    equation = {"schema_version": 3, "ast": root, "parameters": parameters}
    inspect_equation(equation, variables)
    return equation


def dimensional_vectors(variables, target):
    definitions = [*variables, target]
    for definition in definitions:
        require_canonical(definition.get("unit"))
    vectors = [unit_dimensions(definition.get("unit")) for definition in definitions]
    if any(vector is None for vector in vectors):
        raise ValueError("TorchSISSO dimensional mode requires known feature and target unit labels")
    return vectors[:-1], vectors[-1]


def target_outside_dimension_span(inputs, target):
    """In the fixed native expansion, every descriptor vector lies in this span.

    The native builder uses symbolic basic dimensions. Its operators retain a
    dimension, add/subtract vectors, take rational multiples or return zero.
    Fixed outer coefficients and the target-unit intercept are not descriptor
    inputs. Angles, cycles and coordinate roles remain common equation checks.
    """
    pivots = [None] * len(target)
    for index, vector in enumerate([*inputs, target]):
        remainder = [Fraction(power) for power in vector]
        for column, pivot in enumerate(pivots):
            if remainder[column] == 0:
                continue
            if pivot is None:
                if index == len(inputs):
                    return True
                pivots[column] = remainder
                break
            weight = remainder[column] / pivot[column]
            remainder = [value - weight * basis for value, basis in zip(remainder, pivot, strict=True)]
    return False


def dimensional_features(frame, operators, expansion, device, variables, target):
    """Bridge known unit vectors to the native builder's existing SymPy unit field.

    Version0.1.8 calls symbols(strings), which makes 'm/s' an atomic label rather
    than m/s. Supply its intended internal products BEFORE native expansion; no
    feature/optimizer formula is substituted. Original values/labels are unchanged.
    """
    import sympy as sp
    from TorchSisso.DimensionalFeatureSpaceConstruction import feature_space_construction

    input_vectors, target_vector = dimensional_vectors(variables, target)
    bases = sp.symbols(" ".join(DIMENSION_NAMES), positive=True)

    def unit(vector):
        return (
            sp.prod(base ** sp.Rational(power) for base, power in zip(bases, vector, strict=True))
            if any(vector)
            else sp.Symbol("1")
        )

    dimensions = [unit(vector) for vector in input_vectors]
    builder = feature_space_construction(
        frame.copy(),
        operators=operators,
        no_of_operators=expansion,
        device=device,
        initial_screening=None,
        dimensionality=[str(d) for d in dimensions],
    )
    builder.dimensionality = dimensions
    return (*builder.feature_expansion(), unit(target_vector))


def dimensional_models(regressor):
    """Observe actual native solves; retain full coefficients without display parsing."""
    module = import_module("TorchSisso.Regressor_dimension")
    if (
        hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        != "7decf02d0e659d401927c376845909a04d06f42456afd0475d39bf9ffbe96db7"
    ):
        raise ValueError("Dimensional coefficient observation requires the reviewed TorchSisso0.1.8 source")
    one, higher = [], []
    outer_code = type(regressor).regressor_fit.__code__
    higher_code = type(regressor).higher_dimension.__code__

    def first(values):
        index = int(values["selected_index"])
        one.append(
            {
                "indices": [index],
                "coefficients": [(values["coef"][1] / regressor.x_std[index]).item()],
                "intercept": float(values["intercept"]),
                "term_count": 1,
            }
        )

    def observe(frame, event, arg):
        if frame.f_code is higher_code:
            if event == "call" and not one:
                first(frame.f_back.f_locals)  # Before the outer intercept is overwritten.
            elif event == "return" and arg is not None:
                values = frame.f_locals
                higher.append(
                    {
                        "indices": values["indices_min"].reshape(-1).detach().cpu().tolist(),
                        "coefficients": values["non_std_coeff"].reshape(-1).detach().cpu().tolist(),
                        "intercept": float(values["non_std_intercept"]),
                        "term_count": int(values["iteration"]),
                    }
                )
        elif frame.f_code is outer_code and event == "return" and arg is not None and not one:
            first(frame.f_locals)

    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        regressor.regressor_fit()
    finally:
        sys.setprofile(previous)
    models = [*one, *higher]
    if not models or any(not np.isfinite([*m["coefficients"], m["intercept"]]).all() for m in models):
        raise ValueError("Native dimensional regression did not return finite full-precision models")
    return models


def usable_descriptors(expanded, names, *, fit_intercept=True):
    """Keep finite directions after the scaling appropriate to the fitted mean.

    A centered fit discards Train constants. In a fit through the origin a
    constant nonzero descriptor still contributes to the observed mean.
    """
    import torch

    if fit_intercept:
        deviation = expanded.std(dim=0)
    else:
        from .torchsisso_response import origin_feature_scale

        deviation = origin_feature_scale(expanded)
    keep = torch.isfinite(expanded).all(dim=0) & torch.isfinite(deviation) & (deviation > 0)
    indices = keep.nonzero(as_tuple=True)[0].detach().cpu().tolist()
    removed = [name for index, name in enumerate(names) if not bool(keep[index])]
    if not indices:
        raise ValueError("No generated descriptor has a finite nonzero native Train scale")
    return expanded[:, indices], [names[index] for index in indices], indices, removed


def prepare_response_search(request):
    from ..domains import region_mask, validate_input_domain
    from ..response_search import (
        response_input_domain,
        compile_response_constraints,
        requested_response_constraints,
        response_bounds,
        response_enforcement,
    )

    response_enforcement(request.limits, capabilities())
    if request.limits.get("response_mode", "search") != "search" or not requested_response_constraints(request.limits):
        return None
    if request.domain is not None and request.domain["columns"] != [v["column"] for v in request.variables]:
        raise ValueError("TorchSISSO response domain column order differs")
    validate_input_domain(request.X, request.variables)
    if not region_mask(request.X, response_input_domain(request)).all():
        raise ValueError("TorchSISSO Train outside declared joint domain")
    compiled = compile_response_constraints(request)
    if not compiled["terms"]:
        raise ValueError("TorchSISSO response search needs bounded conditions")
    lower, upper = response_bounds(compiled)
    if not np.any(np.isfinite(lower) | np.isfinite(upper)):
        raise NotImplementedError("Unbounded validity probes alone are not constrained coefficient search")
    return compiled


def validate_request(request, context):
    """Check options, dimensional reachability and Train variance without importing TorchSISSO."""
    feature_indices = native_input_indices(request, context)
    from .torchsisso_template import prepare
    template = prepare(request, context)
    if request.fixed_constants and template is None:
        raise NotImplementedError("TorchSISSO uses fixed constants inside a declared equation template")
    validate_options(request.options, SUPPORTED_OPTIONS)
    operators = template.operators if template else request.operators
    if not {"add", "mul"} <= set(operators):
        raise NotImplementedError("TorchSISSO native affine descriptor models require add and mul in the allowed operators")
    compiled = prepare_response_search(request)
    if template:
        template.validate_response(compiled)
    iterations = request.options.get("response_max_iterations", 200)
    if type(iterations) is not int or iterations < 1:
        raise ValueError("TorchSISSO response_max_iterations must be a positive integer")
    dimensional = request.options.get("dimensional", False)
    if type(dimensional) is not bool:
        raise ValueError("TorchSISSO dimensional must be true or false")
    feature_module = (
        "TorchSisso.DimensionalFeatureSpaceConstruction" if dimensional else "TorchSisso.FeatureSpaceConstruction"
    )
    if any(
        type(request.options.get(name, default)) is not int or request.options.get(name, default) < 1
        for name, default in [("n_expansion", 2), ("n_term", 3), ("k", 10)]
    ):
        raise ValueError("TorchSISSO expansion/term/SIS counts must be positive integers; outer resource limits apply")
    if dimensional:
        variables = template.variables if template else [request.variables[i] for i in feature_indices]
        target = template.target if template else request.target
        inputs, output = dimensional_vectors(variables, target)
        if target_outside_dimension_span(inputs, output):
            scope = "slot formal inputs" if template else "effective inputs"
            units = ", ".join(f"{v['column']} [{v['unit']}]" for v in variables)
            raise ValueError(
                f"TorchSISSO dimensional mode cannot generate a descriptor with target unit {target['unit']!r}: "
                f"outside the rational span of the basic dimensions of {scope} ({units})"
            )
    variance_X = template.X if template else request.X[:, feature_indices]
    variance_y = template.y if template else request.y
    if np.any(np.ptp(variance_X, axis=0) == 0) or ((template is None or template.fit_intercept) and np.ptp(variance_y) == 0):
        raise ValueError(
            "TorchSISSO zero-variance columns/target must be excluded explicitly; use mean for constant target"
        )
    return dimensional, feature_module, feature_indices, template, compiled


def discover(request, context):
    dimensional, feature_module, feature_indices, template, compiled = validated_request(request, context, validate_request)
    native_variables = template.variables if template else [request.variables[i] for i in feature_indices]
    native_target = template.target if template else request.target
    native_X = template.X if template else request.X[:, feature_indices]
    native_y = template.y if template else request.y
    search_operators = template.operators if template else request.operators
    import torch
    from TorchSisso.FeatureSpaceConstruction import feature_space_construction
    from TorchSisso.Regressor import Regressor

    native_module = import_module("TorchSisso.Regressor")

    if dimensional:
        from TorchSisso.Regressor_dimension import Regressor

        native_module = import_module("TorchSisso.Regressor_dimension")
    if version("TorchSisso") != "0.1.8" or (
        not dimensional and getattr(Regressor, "symbolic_handoff_precision_version", None) != 1
    ):
        raise ValueError("Requires instrumented TorchSisso 0.1.8; rebuild the classic profile")
    if (getattr(Regressor, "symbolic_handoff_budget_version", None) != 1
            or getattr(Regressor, "symbolic_handoff_batches_version", None) != 1):
        raise ValueError("Rebuild classic runtime with the pinned TorchSISSO source budget and batched solve extension")
    expected_native = ("7decf02d0e659d401927c376845909a04d06f42456afd0475d39bf9ffbe96db7" if dimensional else
                       "2afd04cbe76046a6ff67ed177fa9f5f0c48c610989aa4787b81d568b38231dad")
    if hashlib.sha256(Path(native_module.__file__).read_bytes()).hexdigest() != expected_native:
        raise ValueError("Unreviewed TorchSISSO regression source; rebuild pinned source-budget runtime")
    from .torchsisso_budget import FEATURE_PATCHED_HASHES, SOLVE_BATCH_BYTES, NodeBudget

    feature_path = Path(import_module(feature_module).__file__)
    feature_source = hashlib.sha256(feature_path.read_bytes()).hexdigest()
    if feature_source != FEATURE_PATCHED_HASHES[feature_path.name]:
        raise ValueError("Rebuild classic runtime with the reviewed TorchSISSO feature-pair extension")
    from ..coordinates import source_complexity_costs, source_equation

    coordinate_context = {**context.provenance, "variables": request.variables,
                          "target": {"column": "target", **request.target}}
    variable_costs, output_cost = source_complexity_costs(coordinate_context)
    def descriptor_cost(name):
        equation = parse_expression(name.replace("ln(", "log("), request.variables, trainable=False)
        def count(node):
            return variable_costs[node["var"]] if "var" in node else 1 + sum(count(c) for c in node.get("args", []))
        return count(equation["ast"])
    budget = template.budget() if template else NodeBudget(request.limits["max_nodes"] - output_cost, descriptor_cost)
    torch.manual_seed(request.seed)
    torch.set_num_threads(1)
    np.random.seed(request.seed)
    native_operators = [NATIVE_NAMES[op] for op in search_operators if op in NATIVE_NAMES]
    if "pow_int" in search_operators:
        native_operators.extend(["pow(2)", "pow(3)", "pow(4)"])
    distinct_calls = template is not None and template.distinct_calls
    fit_intercept = template is None or template.fit_intercept
    # Dimensional expansion does not read targets unless initial screening is
    # enabled. Its placeholder column never reaches the observation-level fit.
    expansion_target = np.zeros(len(native_X)) if distinct_calls else native_y
    frame = pd.DataFrame(np.column_stack([expansion_target, native_X]),
                         columns=["target", *[v["id"] for v in native_variables]])
    response = None
    if compiled is not None or not fit_intercept:
        from ..expressions import evaluate
        from ..response_search import equation_response_steps, response_feasible
        from .torchsisso_oracle import descriptor_values
        from .torchsisso_response import ResponseSearch

        def descriptor_steps(name):
            descriptor = parse_expression(name.replace("ln(", "log("), request.variables, trainable=False)
            return equation_response_steps([descriptor], request.variables, compiled)

        def model_feasible(selected, intercept, coefficients):
            equation = _equation(selected, coefficients, intercept, request.variables)
            return response_feasible(
                evaluate(equation, np.asarray(compiled["points"]), request.variables), compiled,
                equation=equation, variables=request.variables,
            )

        response = (template.response(compiled, context.device, request.options.get("response_max_iterations", 200))
            if template else ResponseSearch(compiled,
            lambda names: descriptor_values(names, np.asarray(compiled["points"]), request.variables, device=context.device).detach().cpu().numpy(),
            request.options.get("response_max_iterations", 200),
            descriptor_steps=descriptor_steps, model_feasibility=model_feasible))
    def fit_native(regressor):
        try:
            regressor.regressor_fit()
        finally:
            if response is not None:
                write_json(context.work_dir / "torchsisso_response.json", {
                    "compiled": compiled, "reduced_compiled": response.compiled if template else None, "subset_counts": dict(response.counts),
                    "failure_examples": response.failure_examples,
                    "models": response.models,
                    "scope": ("finite-point hard constrained-SIS" if compiled is not None else
                              "shared-slot intercept cancels; zero-intercept subset fits"),
                    "fit_intercept": fit_intercept})
        return regressor.portable_models_
    expansion = request.options.get("n_expansion", 2)
    if dimensional:
        expanded, y, names, unit_vectors, target_dimension = dimensional_features(
            frame, native_operators, expansion, context.device, native_variables, native_target
        )
        raw_descriptor_count = len(names)
        descriptor_rows = int(expanded.shape[0])
        if distinct_calls:
            expanded = template.design(expanded)
            y = torch.as_tensor(native_y, dtype=expanded.dtype, device=expanded.device)
        expanded, names, kept, removed = usable_descriptors(expanded, names, fit_intercept=fit_intercept)
        unit_vectors = [unit_vectors[index] for index in kept]
        if target_dimension not in unit_vectors:
            raise ValueError("Native dimensional expansion contains no descriptor with the target dimension")
        regressor = Regressor(
            expanded,
            y,
            names,
            unit_vectors,
            dimension=request.options.get("n_term", 3),
            sis_features=request.options.get("k", 10),
            device=context.device,
            output_dim=target_dimension,
            node_budget=budget, response_search=response,
        )
        models = fit_native(regressor) if response is not None else dimensional_models(regressor)
        expanded, names = regressor.x, regressor.names
    else:
        expanded, y, names = feature_space_construction(
            native_operators, frame.copy(), expansion, context.device
        ).feature_space()
        raw_descriptor_count = len(names)
        descriptor_rows = int(expanded.shape[0])
        expanded, names, _, removed = usable_descriptors(expanded, names)
        regressor = Regressor(
            expanded, y, names, request.options.get("n_term", 3), request.options.get("k", 10), context.device, False, node_budget=budget, response_search=response
        )
        models = fit_native(regressor)
        expanded, names = regressor.x, regressor.names
    fit_rows = int(regressor.x.shape[0])
    target_rows = int(regressor.y.shape[0])
    if descriptor_rows != len(native_X) or fit_rows != target_rows or fit_rows != len(native_y):
        raise ValueError("TorchSISSO descriptor expansion or coefficient fit changed the supplied observation rows")
    from .torchsisso_oracle import descriptor_values

    # Dimensional selection stays in the native builder. Replay only retained
    # descriptors on new points so one invalid row cannot remove a descriptor.
    extra = region_points(request.X, request.variables, request.seed, request.domain, request.limits.get("probes", []),
                          observed_train=True)
    write_json(context.work_dir / "torchsisso_native.json", {
        "stage": "native_return_before_export", "models": models, "descriptor_names": names,
        "input_context": native_input_context(request, native_variables, native_target),
    })
    candidates, rejected, native_outputs = [], [], []
    for index, model in enumerate(models):
        equation = None
        stage = "native_model_export"
        native_model = deepcopy(model)
        try:
            columns = [int(i) for i in model["indices"]]
            native_model["descriptors"] = [names[i] for i in columns]
            stage = "equation_construction"
            equation = _equation(
                [names[i] for i in columns],
                model["coefficients"],
                model["intercept"],
                native_variables if template else request.variables,
                native_target["unit"] if dimensional else None,
                fit_intercept=fit_intercept,
            )
            if template:
                equation = template.export(equation)
            else:
                equation["schema_version"] = 3
                equation["arithmetic"] = "numpy_ieee"
            selected_names = [names[i] for i in columns]
            stage = "native_descriptor_replay"
            replayed = descriptor_values(selected_names, native_X, native_variables, device=context.device)
            design = template.design(replayed) if template else replayed
            if not torch.allclose(design, expanded[:, columns], rtol=1e-12, atol=1e-12):
                raise ValueError("Native descriptor replay changed retained Train feature values")

            coefficients = torch.as_tensor(model["coefficients"], dtype=expanded.dtype, device=expanded.device)

            def fitted_values(features, coefficients=coefficients, intercept=model["intercept"]):
                return (features @ coefficients + intercept).detach().cpu().numpy()

            if distinct_calls:
                from ..numerical_fidelity import compare_predictions

                full_train = template.restore(tuple(np.split(fitted_values(replayed), len(template.calls))), request.X)
                reduced_train = template.train_offset + template.scale * fitted_values(design)
                check = compare_predictions(full_train, reduced_train, scale=template.output_signal_scale, relative_tolerance=1e-10)
                if not (np.isfinite(full_train).all() and (check["passed"] or np.array_equal(full_train, reduced_train))):
                    raise ValueError("Float64 cannot resolve the shared-call TorchSISSO loss reduction")

            def native_predict(X, descriptors=selected_names):
                points = template.transform(X) if template else X[:, feature_indices]
                fresh = descriptor_values(descriptors, points, native_variables, device=context.device)
                prediction = fitted_values(fresh)
                if distinct_calls:
                    prediction = tuple(np.split(prediction, len(template.calls)))
                return template.restore(prediction, X) if template else prediction

            stage = "source_coordinate_export"
            public_equation, public_variables = source_equation(equation, coordinate_context)
            if inspect_equation(public_equation, public_variables)["n_nodes"] > request.limits["max_nodes"]:
                raise RuntimeError("TorchSISSO affine fit violated source-coordinate search budget")
            stage = "common_candidate_validation"
            parity_scale = template.output_signal_scale if not fit_intercept else None
            candidate = checked_candidate(index, deepcopy(equation), request, native_predict, parity_scale=parity_scale,
                reference="TorchSISSO selected descriptor replay with fitted affine weights and declared outer mapping")
            if compiled is not None:
                stage = "portable_response_postcheck"
                from ..expressions import evaluate
                from ..response_search import response_feasible
                if not response_feasible(
                    evaluate(equation, np.asarray(compiled["points"]), request.variables), compiled,
                    equation=equation, variables=request.variables,
                ):
                    raise ValueError("Portable constrained-SIS output failed original finite-point conditions")
                candidate.fit.update(finite_point_feasible=True, solver_converged=model["optimizer_converged"],
                    response_stage="constrained-SIS subset coefficient optimization", solver=model["solver"])
            candidates.append(candidate)
            native_outputs.append(native_output(index, request, native_model, candidate=candidate,
                semantics={"basis": "pinned native descriptor replay and affine full-precision weights"}))
        except (ValueError, TypeError) as exc:
            output = native_output(index, request, native_model, error=exc, equation=equation,
                stage=stage, semantics={"basis": "pinned native descriptor operator mapping and whole-template export"})
            native_outputs.append(output)
            rejected.append({"index": index, "reason": str(exc),
                "stage": output["admission"]["stage"], "native_output_id": output["native_output_id"],
                "native_model": native_model,
                "inputs": [{key: variable.get(key) for key in ("id", "column", "unit", "coordinate_role")} for variable in native_variables],
                "target": deepcopy(native_target), "coordinates": "native working inputs and target",
                "dimensional": dimensional,
                "coefficient_semantics": "Original native affine descriptor weights and intercept; no rounding, refit or portable equation implied",
                "scope": "Rejected native export evidence only; cannot be used as a Prediction"})
    raw = write_json(
        context.work_dir / "torchsisso_native.json",
        {
            "models": [{**model, "descriptors": [names[int(i)] for i in model["indices"]]} for model in models],
            "native_dtype": str(expanded.dtype),
            "validation_probe_count": len(extra),
            "validation_probe_scope": "declared input geometry; observed geometry reuses Train rows, not independent data",
            "oracle": "pinned native operator replay of selected descriptors, checked against the original native Train features; no search/refit",
            "rejected_exports": rejected,
            "removed_degenerate_train_descriptors": removed,
            "dimensional": dimensional,
            "input_units": {v["id"]: v["unit"] for v in native_variables},
            "target_dimension": str(target_dimension) if dimensional else None,
            "coefficient_units": "dimensionless native target-dimension descriptor weights; intercept has target unit"
            if dimensional
            else "unknown",
        },
    )
    response_activity = None if compiled is None else constraint_activity(
        "direct", response.feasibility_solves, unit="subset feasibility LP calls with the declared response conditions",
        stage="coefficient_optimization", source="Counter at the constrained-SIS subset coefficient feasibility LP solve",
    )
    return DiscoveryResult(
        candidates,
        "ok" if candidates else "failed",
        {
            "version": version("TorchSisso"),
            "adapter_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch_version": torch.__version__,
            "native_source_sha256": hashlib.sha256(Path(native_module.__file__).read_bytes()).hexdigest(),
            "native_feature_source_sha256": feature_source,
            "native_candidates": len(models),
            "equation_template": None if template is None else {
                "scope": capabilities()["template_scope"], "slot": template.name,
                "shared_calls": len(template.calls), "fixed_slot_gains": template.gains, "loss_reference_scale": template.scale,
                "slot_intercept": "fitted" if fit_intercept else "unidentifiable through the outer formula; representative zero",
                "descriptor_call_rows": descriptor_rows, "joint_observation_rows": fit_rows,
                "descriptor_design": "weighted sum of shared descriptors per observation divided by loss reference scale"
                if distinct_calls else "one descriptor row per observation",
                "loss_equivalence": "original y SSE = loss reference scale squared times composed-design SSE in real arithmetic; Float64 composition checked",
                "reduction_check": template.reduction_check,
                "reduced_resolution_check": template.reduced_resolution_check,
                "objective_scale": template.loss_scale,
                "native_stages": ("dimensional descriptor expansion and SIS subset search; "
                                  + ("intercept fitted in the subset solve" if fit_intercept else
                                     "uncentred SIS and sparse linear solve through the origin")),
                "constraints": "slot and fully expanded source AST budgets before subset solve; original-y finite-point feasibility in constrained-SIS",
            },
            "response_search": None if compiled is None else {
                "subset_counts": dict(response.counts), "failure_examples": response.failure_examples,
                "execution": response_activity,
                "lineage": "TorchSISSO 0.1.8 + constrained-SIS extension",
                "scope": "declared finite points; SIS screening remains heuristic, all screened singleton candidates fit; feasible residual enters next SIS",
                "max_iterations_per_solver": response.max_iterations},
            "source_complexity_budget": {"max_nodes": request.limits["max_nodes"], "variable_costs": variable_costs,
                                         "output_cost": output_cost, "combination_events": regressor.node_budget_events,
                                         "solve_batch_target_bytes": SOLVE_BATCH_BYTES,
                                         "scope": "all native ordered combinations filtered before bounded batches of the same least-squares solve; single-solve workspace and intermediate feature bank are separate"},
            "dimensional": dimensional,
            "target_dimension": str(target_dimension) if dimensional else None,
            "public_output_unit": request.target["unit"],
            "coefficient_units": "1; intercept=" + native_target["unit"] if dimensional else "unknown",
            "expanded_features": len(names),
            "native_work": {
                "expanded_descriptors": raw_descriptor_count,
                "descriptors_retained_for_regression": len(names),
                "proposed_descriptor_combinations": sum(event["proposed"] for event in regressor.node_budget_events),
                "size_admitted_descriptor_combinations": sum(event["feasible"] for event in regressor.node_budget_events),
                "feature_pair_storage": "native order by upper-triangular indices; full descriptor bank remains materialized",
                "scope": "Features in the materialized expansion; proposed ordered combinations through the visited native subset stages",
            },
            "removed_degenerate_train_descriptors": removed,
            "native_search_operators": native_operators,
            "native_dtype": str(expanded.dtype),
            "input_rows": len(request.X),
            "native_effective_rows": fit_rows,
            "native_row_evidence": {"expanded_descriptor_rows": descriptor_rows, "regressor_design_rows": fit_rows,
                                    "regressor_target_rows": target_rows},
            "native_input_variables": [v["id"] for v in native_variables],
            "native_input_columns": [v["column"] for v in native_variables],
            "export_precision": "observed native solve indices, raw-scale full coefficients/intercept; no rounded display parsing"
            if dimensional
            else "instrumented native indices, raw-scale full coefficients/intercept; no rounded display parsing",
            "native_check_scope": "native selected descriptors on Train and declared-domain validation points; raw IEEE masks retained, common real validity separate",
            "validation_probe_count": len(extra),
            "validation_probe_scope": "declared input geometry; observed geometry reuses Train rows, not independent data",
            "rejected_exports": [rejected_export(output, index=i) for i, output in enumerate(native_outputs) if output["admission"]["status"] == "rejected"],
            "native_outputs": native_outputs,
            "native_output_context": native_input_context(request, native_variables, native_target),
            "constraint_support": capabilities()["constraints"],
            "constraint_activity": {"required_responses": response_activity} if response_activity is not None else {},
        },
        {"native_models": str(raw), **({"response_search": str(context.work_dir / "torchsisso_response.json")} if response is not None else {})},
    )
