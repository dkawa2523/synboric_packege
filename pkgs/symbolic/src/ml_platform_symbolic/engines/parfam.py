"""Actual ParFam fitted families and winner variants; no common coefficient fitting."""

import hashlib
import inspect
import time
from copy import deepcopy
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ..data import write_json
from ..expression_graph import compact_equation, polynomial_node
from ..expressions import inspect_equation
from .base import DiscoveryResult, ExportError, archive_native_outputs, checked_candidate, constraint_activity, native_input_context, native_input_indices, native_output, rejected_export, validate_options, validated_request
from .parfam_budget import family_parameters as _model_parameters
from .parfam_budget import monomial_enumeration, sparse_polynomial_options, started_family
from .torch_runtime import thread_count, torch_dtype_scope, torch_thread_scope


def _native_family(model, raw, name, parameters):
    values = raw.detach().cpu().numpy() if hasattr(raw, "detach") else np.asarray(raw)
    return {"variant": name,
            "coefficients": [float(v) if np.isfinite(v) else str(float(v)) for v in values.reshape(-1)],
            "model_parameters": _model_parameters(parameters),
            "function_order": [getattr(f, "__name__", str(f)) for f in model.function_names],
            "denominator_normalization": bool(model.normalize_denom),
            "stabilize_denominator": bool(model.stabilize),
            "monomials": {key: getattr(model, key) for key in (
                "monomial_list_input_numerator", "monomial_list_input_denominator",
                "monomial_list_output_numerator", "monomial_list_output_denominator")}}


SUPPORTED_OPTIONS = {
    "threads",
    "objective",
    "candidate_scope",
    "degree",
    "denominator_degree",
    "family",
    "family_search",
    "function_power",
    "functions",
    "input_degree",
    "max_active_functions",
    "max_active_parameters",
    "max_family_fits",
    "maxiter",
    "repetitions",
    "seconds",
    "sparse_polynomial",
}


def capabilities():
    return {
        "role": '指定した多項式・有理式・関数族の連続最適化。指定族と訪問範囲が探索を限定する。',
        "input_projection": True,
        "supported_options": sorted(SUPPORTED_OPTIONS),
        "response_enforcement": {"default": "hard", "supported": ['hard'], "stage": "native family coefficient optimization and selection"},
        "operators": ["add", "sub", "mul", "div", "pow_int", "sin", "cos", "exp", "log", "sqrt"],
        "requires_assets": False,
        "equation_template": True,
        "family_search": "fixed keeps one configured family; up_to searches bounded degree families. Default polynomial=fixed, rational=up_to; Complete includes lower-degree extension",
        "sparse_polynomial": "optional up_to extension with bounded affine/nonlinear supports and a declared intercept policy, fitted as restricted native polynomials; no equation template",
        "search_constraints": ["response_bounds", "response_checks", "probes"],
        "constraints": {
            "equation_template": "one shared slot, fixed outer parameters; native coefficient-family search in the full strict-real composition against original y; nested slots, outer free parameters and mapped coordinates rejected",
            "operators": "required native polynomial topology (add and mul), optional rational division and explicitly configured ordinary torch functions checked before fit",
            "functions_and_denominators": "strict pointwise division and elementary functions in native fitting, selection, reduction and portable replay; domain violations propagate per row",
            "units": "unknown fitted coefficient units; portable post-filter",
            "max_nodes": "source AST family-size filtering before coefficient fit; extends Complete/Max with missing lower-degree families, preserves original order/repetitions and fixed No mode, rejects an empty feasible set; active-parameter count remains a stopping preference",
            "variables": "disallowed columns excluded before native search; full-schema export/prediction checked",
            "allowed_variables": "native input-column subset with original IDs; no constant-only or mapped-input/template subset fallback",
            "probes": "declared-point finite predictions required during coefficient search and native family/reduction selection; post-filter only in explicit filter mode",
            "response_bounds": "explicit SLSQP inequalities/equalities in native coefficient fitting and pruning refits; strict feasibility in native family/reduction selection; declared points only",
            "response_checks": "finite-step response inequalities/equalities passed to SLSQP coefficient fitting and pruning refits; strict feasibility in native family/reduction selection; no global guarantee",
        },
    }


def _export(model, values, variables, function_names, *, reduced=False):
    """Native monomial/block order, including native denominator normalization."""
    coefficients = np.asarray(values, dtype=float).reshape(-1)
    if not np.isfinite(coefficients).all() or model.stabilize:
        raise ValueError("ParFam export requires finite coefficients and ordinary division throughout native fitting")
    parameters = {}

    def polynomial(powers, block, offset, features, normalize=False):
        block = np.asarray(block)
        if len(powers) != len(block):
            raise ValueError("Unexpected ParFam coefficient block")
        if normalize and model.normalize_denom:
            norm = np.linalg.norm(block)
            if not np.isfinite(norm) or norm == 0:
                raise ValueError("Zero/invalid native denominator coefficient norm")
            block = block / norm
        terms = []
        for index, (indices, value) in enumerate(zip(powers, block, strict=True)):
            key = f"c{offset + index}"
            parameters[key] = {
                "value": float(value),
                "trainable": True,
                "bounds": [None, None],
                "unit": None,
                "origin": "native_normalized_denominator_coordinate"
                if normalize and model.normalize_denom
                else "native_coefficient_block",
            }
            if reduced and coefficients[offset + index] == 0:
                parameters[key].update(trainable=False, bounds=[0.0, 0.0], origin="native_reduction_inactive_zero")
            if normalize and model.normalize_denom:
                parameters[key].update(
                    native_value=float(coefficients[offset + index]),
                    normalization_group=f"denominator_{offset}",
                    normalization_norm=float(norm),
                    normalization_target=1.0,
                )
            powers = []
            for feature_index, exponent in enumerate(indices):
                if int(exponent) != exponent or exponent < 0:
                    raise ValueError("Invalid native monomial exponent")
                if exponent:
                    powers.append([feature_index, int(exponent)])
            terms.append({"coefficient": {"param": key}, "powers": powers})
        return polynomial_node(features, terms) if terms else {"const": 0}

    features = [{"var": v["id"]} for v in variables]
    hidden = list(features)
    for i, name in enumerate(function_names * model.width):
        offset = i * model.n_coefficients_first_layer
        length = model.n_coefficients_first_layer_numerator
        numerator = polynomial(
            model.monomial_list_input_numerator, coefficients[offset : offset + length], offset, features
        )
        if model.degree_input_denominator:
            start, end = offset + length, offset + model.n_coefficients_first_layer
            denominator = polynomial(
                model.monomial_list_input_denominator, coefficients[start:end], start, features, True
            )
            argument = {"op": "div", "args": [numerator, denominator]}
        else:
            argument = numerator
        hidden.append({"op": name, "args": [argument]})
    start = len(coefficients) - model.n_coefficients_last_layer
    end = (
        len(coefficients) - model.n_coefficients_last_layer_denominator
        if model.degree_output_denominator
        else len(coefficients)
    )
    numerator = polynomial(model.monomial_list_output_numerator, coefficients[start:end], start, hidden)
    if model.degree_output_denominator:
        denominator = polynomial(model.monomial_list_output_denominator, coefficients[end:], end, hidden, True)
        root = {"op": "div", "args": [numerator, denominator]}
    else:
        root = numerator
    equation = compact_equation(
        {"schema_version": 3, "ast": root, "parameters": parameters}
    )
    inspect_equation(equation, variables)
    from ..parameters import validate_coefficient_values

    validate_coefficient_values(equation)
    return equation


def family_search(options, family):
    mode = options.get("family_search", "fixed" if family == "polynomial" else "up_to")
    if not isinstance(mode, str) or mode not in {"fixed", "up_to"}:
        raise ValueError("ParFam family_search must be fixed or up_to")
    return mode


def validate_request(request, context):
    """Check prepared Train input without importing or running the native engine."""
    from ..response_search import compile_response_constraints, requested_response_constraints, response_bounds, response_enforcement
    response_enforcement(request.limits, capabilities())
    indices = native_input_indices(request, context)
    if request.equation_template is not None:
        from .parfam_template import validate_template_scope
        validate_template_scope(request.equation_template, context)
    validate_options(
        request.options,
        SUPPORTED_OPTIONS,
    )
    if request.options.get("objective") not in {None, "mse"}:
        raise ValueError("ParFam objective, when supplied, must be 'mse'")
    family = request.options.get("family", "rational")
    if family not in {"polynomial", "rational"}:
        raise ValueError("ParFam family must be polynomial or rational")
    mode = family_search(request.options, family)
    degree = request.options.get("degree", 2)
    input_degree = request.options.get("input_degree", 2)
    denominator_degree = request.options.get("denominator_degree", 1) if family == "rational" else 0
    functions = (
        request.options.get("functions", [op for op in ("sin", "cos", "exp", "log", "sqrt") if op in request.operators])
        if family == "rational"
        else []
    )
    if any(f not in {"sin", "cos", "exp", "log", "sqrt"} or f not in request.operators for f in functions):
        raise ValueError("ParFam elementary functions must be requested ordinary sin/cos/exp/log/sqrt")
    if not all(type(v) is int and 1 <= v <= 3 for v in (degree, input_degree)) or (
        type(denominator_degree) is not int or not 0 <= denominator_degree <= 2
    ):
        raise ValueError("ParFam numerator/input degree1..3 and denominator degree0..2 required")
    if not {"add", "mul"} <= set(request.operators):
        raise NotImplementedError("ParFam coefficient-weighted polynomial families require add and mul in the common allowed operators")
    if denominator_degree and "div" not in request.operators:
        raise ValueError("Requested rational family requires div in the common allowed operators")
    sparse = sparse_polynomial_options(request.options, mode, degree, len(indices), request.equation_template is not None)
    active_functions = request.options.get("max_active_functions", len(functions))
    function_power = request.options.get("function_power", 1)
    scope = request.options.get("candidate_scope", "completed_families")
    if (
        type(active_functions) is not int
        or not 0 <= active_functions <= len(functions)
        or type(function_power) is not int
        or not 1 <= function_power <= 3
    ):
        raise ValueError("Invalid native active-function count or function_power")
    if scope not in {"winner", "completed_families"}:
        raise ValueError("ParFam candidate_scope must be winner or completed_families")
    for key in ("maxiter", "repetitions", "max_active_parameters", "max_family_fits"):
        if key in request.options and (type(request.options[key]) is not int or request.options[key] < 1):
            raise ValueError(f"parfam {key} must be a positive integer")
    if "seconds" in request.options:
        seconds = request.options["seconds"]
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not np.isfinite(seconds) or seconds <= 0:
            raise ValueError("parfam seconds must be positive and finite")
    thread_count(request.options)
    compiled = response_points = None
    constrained = (request.limits.get("response_mode", "search") == "search"
                   and bool(requested_response_constraints(request.limits)))
    if request.equation_template is not None or constrained or request.options.get("objective") == "mse":
        compiled = compile_response_constraints(request if constrained else replace(request, limits={}))
        if compiled["points"]:
            response_points = np.asarray(compiled["points"])
            response_bounds(compiled)  # Simultaneous hard bounds must be feasible before native execution.
            compiled = {
                **compiled,
                "points": response_points[:, indices].tolist(),
                "exact_points": [[row[index] for index in indices] for row in compiled["exact_points"]],
            }
    plan = getattr(context, "constraint_plan", None)
    if plan is not None:
        plan["family_topology"] = {
            "family": family, "search": mode, "degree": degree, "input_degree": input_degree,
            "denominator_degree": denominator_degree, "functions": list(functions), "sparse_polynomial": sparse,
        }
        if "max_family_fits" in request.options:
            plan["family_topology"]["max_family_fits"] = request.options["max_family_fits"]
    settings = family, degree, input_degree, denominator_degree, functions, active_functions, function_power, scope, sparse
    return settings, indices, compiled, response_points


def discover(request, context):
    validated = validated_request(request, context, validate_request)
    from .parfam_template import native_template_scope
    with (torch_thread_scope(request.options), torch_dtype_scope("float64"),
          native_template_scope(request, context, _export)):
        return _discover(request, context, validated)


def _discover(request, context, validated):
    settings, feature_indices, compiled, response_points = validated
    family, degree, input_degree, denominator_degree, functions, active_functions, function_power, scope, sparse = settings
    native_variables = [request.variables[i] for i in feature_indices]
    import parfam.train as native_train
    import sympy as sp
    import torch
    from parfam import ParFamWrapper
    from parfam.parfam_torch import ParFamTorch
    from parfam import parfam_torch as native_tensor

    if (getattr(native_train, "symbolic_handoff_pointwise_version", None) != 1
            or getattr(native_tensor, "symbolic_handoff_pointwise_version", None) != 1):
        raise ValueError("Rebuild the classic Docker profile for pinned ParFam pointwise arithmetic and stop evidence")
    from ..coordinates import source_complexity_costs, source_equation
    from ..response_search import response_feasible
    from .parfam_budget import family_budget
    from .parfam_objective import ResponseObjective

    objective = None
    fit_failure = None
    search_responses = request.limits.get("response_mode", "search") == "search"
    if compiled is not None:
        if (getattr(native_train, "symbolic_handoff_objective_version", None) != 3
                or getattr(native_tensor, "symbolic_handoff_objective_version", None) != 3):
            raise ValueError("Rebuild classic profile for ParFam search-time response objective plumbing")
        if request.equation_template is not None:
            if (getattr(native_train, "symbolic_handoff_fit_failure_version", None) != 1
                    or getattr(native_tensor, "symbolic_handoff_fit_failure_version", None) != 1):
                raise ValueError("Rebuild classic profile for ParFam explicit template fit failures")
    torch.manual_seed(request.seed)
    np.random.seed(request.seed)
    coordinate_context = {**context.provenance, "variables": request.variables,
                          "target": {"column": "target", **request.target}}
    costs, output_cost = source_complexity_costs(coordinate_context)

    def candidate_equation(model, coefficients, *, reduced=False):
        values = torch.as_tensor(coefficients, dtype=torch.float64).detach().cpu().numpy()
        return (model.equation(values, reduced=reduced) if request.equation_template is not None else _export(
            model, values, native_variables, [getattr(f, "__name__", str(f)) for f in model.function_names],
            reduced=reduced,
        ))

    if compiled is not None:
        objective = ResponseObjective(compiled, candidate_equation=candidate_equation, variables=native_variables)
        objective.enforce = search_responses and bool(compiled["terms"])
        objective.reject_nonfinite_gradients = request.equation_template is not None
    response_active = objective is not None and search_responses and bool(objective.compiled["points"])

    def export_variant(index, name, model, raw):
        coefficients = torch.as_tensor(raw, dtype=torch.float64, device=context.device).detach().clone()
        equation = candidate_equation(model, coefficients, reduced=name == "winner_reduced")
        public_equation, public_variables = source_equation(equation, coordinate_context)
        if inspect_equation(public_equation, public_variables)["n_nodes"] > request.limits["max_nodes"]:
            raise RuntimeError("ParFam fitted family violated source-coordinate search budget")

        def predict(X):
            values = torch.as_tensor(X[:, feature_indices], dtype=torch.float64, device=context.device)
            return model.predict(coefficients, values).detach().cpu().numpy().reshape(-1)

        candidate = checked_candidate(index, deepcopy(equation), request, predict, native_ieee=False,
            reference="ParFam model.predict with frozen full-precision coefficients and selected input columns")
        candidate.native_check["division_policy"] = "strict-real pointwise native arithmetic; invalid intermediates propagate"
        return candidate

    def make_wrapper():
        fitted = ParFamWrapper(
            iterate=family_search(request.options, family) == "up_to",
            functions=[getattr(torch, f) for f in functions],
            function_names=[getattr(sp, f) for f in functions],
            degree_input_numerator=input_degree,
            degree_output_numerator=degree,
            degree_input_denominator=denominator_degree,
            degree_output_denominator=denominator_degree,
            maximal_n_active_base_functions=active_functions,
            degree_output_numerator_specific=[function_power] * len(functions),
            degree_output_denominator_specific=[function_power] * len(functions),
            maximal_potence=degree,
            separate_test_set=False,
            device=context.device,
        )
        fitted.config["TRAININGPARAMETERS"]["stabilize_denominator"] = "False"
        fitted.config["TRAININGPARAMETERS"]["parallel"] = "False"
        fitted.config["TRAININGPARAMETERS"]["target_noise"] = "0.0"
        fitted.config["TRAININGPARAMETERS"]["feature_noise"] = "0.0"
        return fitted

    family_fits, failed_family_fits, family_budget_audit = [], [], []
    source_budget = {"max_nodes": request.limits["max_nodes"], "variable_costs": costs,
                     "output_cost": output_cost, "families": family_budget_audit,
                     "family_search": family_search(request.options, family),
                     "family_enumeration": "native families plus missing lower-degree topologies in Complete/Max; fixed No unchanged; original order and repetitions retained; not exhaustive formula enumeration",
                     "fit_status_scope": "Actual family-fit calls recorded at this saved point only. A finite result is not solver convergence or common admissibility; not_started means no fit start was recorded in this snapshot."}
    if "max_family_fits" in request.options:
        source_budget["max_family_fits"] = request.options["max_family_fits"]
    if sparse is not None:
        source_budget["sparse_polynomial"] = {
            **sparse, "variable_order": [v["id"] for v in native_variables],
            "scope": "declared affine, nonlinear and intercept supports added after the original native families",
        }
    family_exports, family_native_outputs = {}, {}
    snapshot_candidates = []
    snapshot_count = 0
    saved_candidates = saved_native_outputs = 0
    snapshot_error = None
    snapshot_capped = False
    last_snapshot = -np.inf
    checkpoint_seconds = 0.0
    family_parity_seconds = 0.0
    native_training = native_train.hyperparameter_training
    native_search = native_train.run_jobs_sequentially
    native_schedule = {}
    native_clock = native_train.time
    signature = inspect.signature(native_training)
    semantics = {"basis": "pinned ParFam monomial order and coefficient normalization; strict pointwise Torch arithmetic"}

    def export_family(index):
        if index not in family_exports:
            item = family_fits[index]
            if item["finite"]:
                try:
                    family_exports[index] = export_variant(index + 2, f"completed_family_{index}", item["model"], item["coefficients"])
                except (ValueError, TypeError) as exc:
                    family_exports[index] = exc
            else:
                equation = None
                try:
                    equation = candidate_equation(item["model"], item["coefficients"])
                except (ValueError, TypeError):
                    pass  # The raw returned state still supplies the reason and coefficients.
                family_exports[index] = ExportError("Native family fit did not return finite training and validation losses and coefficients",
                                                    stage="native_family_fit", equation=equation)
            exported = family_exports[index]
            original = _native_family(item["model"], item["coefficients"], f"completed_family_{index}", item["parameters"])
            family_native_outputs[index + 2] = native_output(index + 2, request, original,
                error=exported if isinstance(exported, Exception) else None,
                candidate=None if isinstance(exported, Exception) else exported, semantics=semantics)
        return family_exports[index]

    def snapshot_candidate(candidate, name, output):
        if response_points is not None:
            from ..expressions import evaluate

            if not response_feasible(evaluate(candidate.equation, response_points, request.variables), objective.compiled,
                                     equation=candidate.equation, variables=native_variables):
                archive_native_outputs([output], {candidate.candidate_id: candidate.equation}, set(),
                    stage="checkpoint_response_postcheck",
                    reason="Returned native parameters failed the requested finite-point response conditions")
                return
        snapshot_candidates.append((candidate, name))

    def measured_work():
        return {
            **native_schedule,
            "completed_family_fits": len(family_fits) + len(failed_family_fits),
            "objective_evaluations_in_completed_family_fits": (
                sum(item["native_evaluations"] for item in family_fits)
                + sum(item["native_evaluations"] for item in failed_family_fits)
            ),
            "winner_refinement_optimizer_starts": sum(row["optimizer_started"] for row in finetuning_rows),
            "scope": "Completed native family fits and observed optimizer starts; work in unfinished fits is unknown",
        }

    def response_activity():
        if not response_active:
            return {}
        calls = objective.response_evaluations
        return {"required_responses": constraint_activity(
            "direct", calls, unit="response probe evaluations", stage="search",
            source="Counter across ParFam family coefficient optimization and native family selection",
        )}

    def save_completed(*, flush=False):
        nonlocal snapshot_count, saved_candidates, saved_native_outputs, last_snapshot, snapshot_error, snapshot_capped, checkpoint_seconds
        if (snapshot_capped or (len(snapshot_candidates) == saved_candidates and len(family_native_outputs) == saved_native_outputs)
                or (not flush and time.monotonic() - last_snapshot < 5.0)):
            return
        started = time.monotonic()
        try:
            saved = context.checkpoint(DiscoveryResult(
                [candidate for candidate, _ in snapshot_candidates], "partial",
                {"native_fit_completed": False, "returned_scope": scope,
                  "native_outputs": list(family_native_outputs.values()),
                  "native_output_context": native_input_context(request, native_variables, request.target),
                 "source_complexity_budget": source_budget,
                 "native_completed_family_fits": len(family_fits),
                 "native_family_evaluations": sum(item["native_evaluations"] for item in family_fits),
                 "native_work": measured_work(), "constraint_activity": response_activity(),
                 "native_input_columns": [v["column"] for v in native_variables], "input_rows": len(request.X),
                 "variants": {candidate.candidate_id: name for candidate, name in snapshot_candidates},
                 "checkpoint_stage": "completed native family" if scope == "completed_families" else "native winner before reduction",
                 "snapshot_count": snapshot_count + 1,
                 "family_parity_seconds": family_parity_seconds,
                 "checkpoint_seconds_before_save": checkpoint_seconds},
            ))
        except OSError as exc:
            snapshot_error = str(exc)  # Keep the prior validated snapshot and continue the native fit.
        else:
            if saved is False:
                snapshot_capped = True
                snapshot_error = "Completed progress exceeds data resource limit; prior snapshot retained"
            else:
                snapshot_count += 1
                saved_native_outputs = len(family_native_outputs)
                saved_candidates = len(snapshot_candidates)
                snapshot_error = None
        finally:
            last_snapshot = time.monotonic()
            checkpoint_seconds += last_snapshot - started

    def search_clock():
        # Publication and moved export/parity work must not spend the native fit's
        # seconds budget. The outer worker hard limit still measures actual time.
        return native_clock() - checkpoint_seconds - family_parity_seconds

    def observe_training(*args, **kwargs):
        nonlocal family_parity_seconds
        arguments = signature.bind(*args, **kwargs).arguments
        observed_at = time.monotonic()
        family_record = started_family(family_budget_audit, arguments["model_parameters"])
        family_parity_seconds += time.monotonic() - observed_at
        original_setup = native_train.setup_model
        models, row_usage = [], []

        def observe_setup(*setup_args, **setup_kwargs):
            model = original_setup(*setup_args, **setup_kwargs)
            models.append(model)
            caller = inspect.currentframe().f_back
            if caller.f_code is not inspect.unwrap(native_training).__code__:
                raise ValueError("Unexpected ParFam family setup caller; cannot observe native row usage")
            local = caller.f_locals
            row_usage.append({
                "supplied_train_rows": len(local["x"]),
                "coefficient_fit_rows": len(local["x_train"]),
                "internal_validation_rows": len(local["x_val"]),
                "subsampled_out_rows": len(local["x"]) - len(local["x_val"]) - len(local["x_train"]),
                "max_dataset_length": int(local["max_dataset_length"]),
                "split_seed": int(local["seed"]),
                "scope": "actual native family arrays after internal split and optional subsampling; not common Selection",
            })
            del caller
            return model

        native_train.setup_model = observe_setup
        try:
            result = native_training(*args, **kwargs)
        except BaseException:
            family_record["fit_status"] = "interrupted"
            raise
        finally:
            native_train.setup_model = original_setup
        if len(models) != 1:
            raise ValueError("Unexpected pinned ParFam family model construction; inspect native API")
        coefficients = (None if request.equation_template is not None and result[4] is None
                        else torch.as_tensor(result[4]).detach().clone())
        observed_at = time.monotonic()
        finite = coefficients is not None and (
                np.isfinite(float(result[0])) and np.isfinite(float(result[1]))
                and bool(torch.isfinite(coefficients).all()))
        family_record.update(fit_status="finite_result" if finite else "no_finite_result",
                             native_training_seconds=float(result[3]), native_evaluations=int(result[5]),
                             native_training_loss=float(result[0]) if np.isfinite(float(result[0])) else None,
                             native_internal_validation_loss=float(result[1]) if np.isfinite(float(result[1])) else None)
        family_parity_seconds += time.monotonic() - observed_at
        if request.equation_template is not None and not finite:
            failed_family_fits.append({"reason": "No finite native family fit",
                "parameters": _model_parameters(arguments["model_parameters"]),
                "native_training_seconds": float(result[3]), "native_evaluations": int(result[5]),
                "row_usage": row_usage[0]})
            return result
        family_fits.append(
            {
                "parameters": deepcopy(arguments["model_parameters"]),
                "model": models[0],
                "coefficients": coefficients,
                "native_training_seconds": float(result[3]),
                "native_evaluations": int(result[5]),
                "native_internal_validation_loss": float(result[1]),
                "finite": finite,
                "row_usage": row_usage[0],
            }
        )
        if context.checkpoint is not None and scope == "completed_families" and not snapshot_capped:
            started = time.monotonic()
            index = len(family_fits) - 1
            candidate = export_family(index)
            if not isinstance(candidate, Exception):
                snapshot_candidate(candidate, f"completed_family_{index}", family_native_outputs[index + 2])
            family_parity_seconds += time.monotonic() - started
            save_completed()
        return result  # Same native optimization, budget and native family selection.

    def observe_search(*args, **kwargs):
        nonlocal family_parity_seconds
        result = native_search(*args, **kwargs, evidence=native_schedule)
        if context.checkpoint is None:
            return result
        if scope == "winner" and result[4] is not None:
            started = time.monotonic()
            # Replay the exact coefficients chosen by the pinned native search,
            # with their completed family model, before winner finetuning starts.
            raw, parameters = result[4:6]
            model = next((item["model"] for item in family_fits
                          if item["parameters"] == parameters and torch.equal(item["coefficients"], raw)), None)
            if model is not None:
                original = _native_family(model, raw, "winner_full", parameters)
                try:
                    candidate = export_variant(0, "winner_full", model, raw)
                except (ValueError, TypeError) as error:
                    output = native_output(0, request, original, error=error, semantics=semantics)
                else:
                    output = native_output(0, request, original, candidate=candidate, semantics=semantics)
                    snapshot_candidate(candidate, "winner_full", output)
                family_native_outputs[0] = output
            family_parity_seconds += time.monotonic() - started
        save_completed(flush=True)
        return result

    finetuning_rows = []
    native_finetune = native_train.finetune_coeffs
    finetune_signature = inspect.signature(native_finetune)

    def observe_finetune(*args, **kwargs):
        arguments = finetune_signature.bind(*args, **kwargs)
        arguments.apply_defaults()
        record = {"supplied_rows": len(arguments.arguments["x_train"]),
                  "max_dataset_length": int(arguments.arguments["max_dataset_length"]),
                  "coefficient_fit_rows": 0, "optimizer_started": False}
        original_evaluator = native_train.Evaluator

        def observe_evaluator(*values, **options):
            caller = inspect.currentframe().f_back
            if caller.f_code is not native_finetune.__code__:
                raise ValueError("Unexpected native finetuning evaluator caller")
            record.update(coefficient_fit_rows=len(caller.f_locals["x_train"]), optimizer_started=True)
            del caller
            return original_evaluator(*values, **options)

        native_train.Evaluator = observe_evaluator
        try:
            return native_finetune(*args, **kwargs)
        finally:
            native_train.Evaluator = original_evaluator
            finetuning_rows.append(record)

    native_train.finetune_coeffs = observe_finetune
    native_train.hyperparameter_training = observe_training
    native_train.time = search_clock
    native_train.run_jobs_sequentially = observe_search
    original_functions = native_train.function_dict
    original_names = native_train.function_name_dict
    try:
        fitted = make_wrapper()
        source_budget["function_aliases"] = dict(zip(fitted.function_names_str, functions, strict=True))
        with (
            monomial_enumeration(ParFamTorch),
            family_budget(
                native_train, request.limits["max_nodes"], [costs[v["id"]] for v in native_variables],
                output_cost, audit=family_budget_audit, sparse=sparse, degree=degree,
                ordinary=request.equation_template is None,
                max_family_fits=request.options.get("max_family_fits"),
            ),
        ):
            fitted.fit(
                request.X[:, feature_indices],
                request.y,
                time_limit=request.options.get("seconds", request.limits["max_wall_seconds"] * 0.8),
                seed=request.seed,
                normalization=False,
                custom_loss=objective,
                maxiter1=request.options.get("maxiter", 50),
                repetitions=request.options.get("repetitions", 1),
                max_n_active_parameters=request.options.get("max_active_parameters", 12),
            )
    except Exception as exc:
        errors = tuple(cls for cls in (getattr(native_train, "NoFiniteFamilyError", None),
                       getattr(native_train, "NonfiniteGradientError", None)) if isinstance(cls, type))
        if not isinstance(exc, errors):
            raise
        fit_failure = str(exc)
    finally:
        native_train.hyperparameter_training = native_training
        native_train.finetune_coeffs = native_finetune
        native_train.run_jobs_sequentially = native_search
        native_train.time = native_clock
        native_train.function_dict = original_functions
        native_train.function_name_dict = original_names
    if not family_budget_audit and fit_failure is None:
        raise RuntimeError("ParFam family size gate was bypassed")
    activity = response_activity()
    response_execution = activity.get("required_responses")
    termination = native_schedule.get("termination_reason")
    budget_exhausted = termination in {"native_time_limit", "native_evaluation_limit"}
    native_status = "budget_exhausted" if budget_exhausted else "failed" if fit_failure else "completed"
    reason = {
        "native_time_limit": "The native family loop stopped at its time limit",
        "native_evaluation_limit": "The native family loop stopped at its objective-evaluation limit",
    }.get(termination, fit_failure)
    if fit_failure is not None and not any(item["finite"] for item in family_fits):
        for index in range(len(family_fits)):
            export_family(index)
        native_outputs = list(family_native_outputs.values())
        failure_path = write_json(context.work_dir / "parfam_native.json", {
            "failure": fit_failure, "failed_family_fits": failed_family_fits,
            "returned_states": [output["native"] for output in native_outputs],
            "source_complexity_budget": source_budget,
            "nonfinite_gradient_fits": getattr(objective, "nonfinite_gradient_fits", 0),
            "nonfinite_result_fits": getattr(objective, "nonfinite_result_fits", 0)})
        return DiscoveryResult([], "failed", {"reason": reason, "termination_reason": termination,
            "source_complexity_budget": source_budget,
            "native_fit_completed": False, "native_execution_status": native_status,
            "native_outputs": native_outputs,
            "native_output_context": native_input_context(request, native_variables, request.target),
            "native_completed_family_fits": len(family_fits),
            "native_work": measured_work(), "constraint_activity": activity,
            **({"response_search": {"execution": response_execution}} if response_execution is not None else {}),
            "failed_family_fits": failed_family_fits,
            "nonfinite_gradient_fits": getattr(objective, "nonfinite_gradient_fits", 0),
            "nonfinite_result_fits": getattr(objective, "nonfinite_result_fits", 0),
            "gradient_failure_policy": "nonfinite autodiff rejects that local fit; no numerical fallback",
            "runtime_fit_failure_version": getattr(native_train, "symbolic_handoff_fit_failure_version", None)},
            {"model": failure_path})
    retained = min((r for r in family_fits if r["finite"]), key=lambda r: r["native_internal_validation_loss"]) if fit_failure else None
    model = retained["model"] if retained is not None else fitted.model
    winner_parameters = retained["parameters"] if retained is not None else fitted.best_model_parameters
    if model.stabilize:
        raise ValueError("Native ParFam unexpectedly enabled protected denominator stabilization")
    function_names = [getattr(f, "__name__", str(f)) for f in model.function_names]
    candidates, rejected = [], []
    variants = ([] if fit_failure else
                [("winner_full", model, fitted.coefficients), ("winner_reduced", model, fitted.coefficients_reduced)])
    if scope == "completed_families" or fit_failure:
        for index, record in enumerate(family_fits):
            native_model = record["model"]
            variants.append((f"completed_family_{index}", native_model, record["coefficients"]))
    native_path = write_json(
        context.work_dir / "parfam_native.json",
        {
            "model_parameters": _model_parameters(winner_parameters),
            "returned_states": [_native_family(native_model, raw, name,
                family_fits[int(name.rsplit("_", 1)[1])]["parameters"]
                if name.startswith("completed_family_") else winner_parameters)
                for name, native_model, raw in variants],
            "coefficients": {
                name: [
                    float(v) if np.isfinite(v) else str(float(v))
                    for v in torch.as_tensor(raw).reshape(-1).cpu().numpy()
                ]
                for name, _, raw in variants
            },
            "denominator_normalization": bool(model.normalize_denom),
            "stabilize_denominator": bool(model.stabilize),
            "function_order": function_names,
            "completed_families": [
                {
                    "index": i,
                    "row_usage": record["row_usage"],
                    "model_parameters": _model_parameters(record["parameters"]),
                    "function_order": [getattr(f, "__name__", str(f)) for f in record["model"].function_names],
                    "denominator_normalization": bool(record["model"].normalize_denom),
                    "native_training_seconds": record["native_training_seconds"],
                    "native_evaluations": record["native_evaluations"],
                    "native_internal_validation_loss": record["native_internal_validation_loss"]
                    if np.isfinite(record["native_internal_validation_loss"])
                    else None,
                }
                for i, record in enumerate(family_fits)
            ],
            "candidate_scope": scope,
            "family_scope": "completed native family fits before wrapper winner selection/reduction; includes last completed fit even if native search then stops on its internal budget; no new optimizer call",
            "monomials": {
                name: getattr(model, name)
                for name in [
                    "monomial_list_input_numerator",
                    "monomial_list_input_denominator",
                    "monomial_list_output_numerator",
                    "monomial_list_output_denominator",
                ]
            },
        },
    )
    native_outputs = []
    for index, (name, native_model, raw) in enumerate(variants):
        original = _native_family(native_model, raw, name,
            family_fits[int(name.rsplit("_", 1)[1])]["parameters"] if name.startswith("completed_family_") else winner_parameters)
        if name.startswith("completed_family_"):
            exported = export_family(index if fit_failure else index - 2)
        else:
            try:
                exported = export_variant(index, name, native_model, raw)
            except (ValueError, TypeError) as exc:
                exported = exc
        if isinstance(exported, Exception):
            output = native_output(index, request, original, error=exported, semantics=semantics)
            rejected.append(rejected_export(output, variant=name))
        else:
            candidate = replace(exported, candidate_id=str(index))
            candidates.append(candidate)
            output = native_output(index, request, original, candidate=candidate, semantics=semantics)
        native_outputs.append(output)
    return DiscoveryResult(
        candidates,
        ("partial" if fit_failure else "ok") if candidates else "failed",
        {
            "version": version("parfam"),
            "source_revision": "e10379a0e19238b50178492c48da0d0444d4898f",
            "license": "MIT",
            "torch_version": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "native_parallel": False,
            "native_dtype": "float64",
            "native_candidates": len(variants),
            "source_complexity_budget": source_budget,
            "native_fit_completed": native_status == "completed",
            "native_execution_status": native_status,
            "termination_reason": termination,
            "reason": reason,
            "returned_scope": "completed_families_before_failure" if fit_failure else scope,
            "failed_family_fits": failed_family_fits,
            "nonfinite_gradient_fits": getattr(objective, "nonfinite_gradient_fits", 0),
            "nonfinite_result_fits": getattr(objective, "nonfinite_result_fits", 0),
            "gradient_failure_policy": ("nonfinite autodiff rejects that local fit; no numerical fallback"
                                        if request.equation_template is not None else "native unchanged"),
            "runtime_fit_failure_version": getattr(native_train, "symbolic_handoff_fit_failure_version", None),
            "native_completed_family_fits": len(family_fits),
            "completed_checkpoint": {"snapshots": snapshot_count, "saved_candidates": saved_candidates,
                                     "family_parity_seconds": family_parity_seconds, "save_seconds": checkpoint_seconds,
                                     "error": snapshot_error,
                                     "scope": "data-only portable candidates; export and save excluded from native seconds only"},
            "family_row_usage": [record["row_usage"] for record in family_fits],
            "finetuning_row_usage": finetuning_rows,
            "row_usage_scope": "wrapper sets family cap to supplied Train length; native internal 80/20 uses every fitting-partition row; winner finetuning is a separate stage with its own 5000-row cap",
            "native_family_evaluations": sum(record["native_evaluations"] for record in family_fits),
            "native_work": measured_work(),
            "constraint_activity": activity,
            "max_active_functions": active_functions,
            "function_power": function_power,
            "variants": {str(i): name for i, (name, _, _) in enumerate(variants)},
            "template_search": ({"slot": next(iter(request.equation_template["slots"])),
                                 "loss_target": "original observed y",
                                 "arithmetic": "strict_real",
                                 "coefficient_sharing": "one native coefficient vector shared across all slot calls",
                                 "scope": "one slot; fixed outer parameters; no nested slots or mapped coordinates"}
                                if request.equation_template is not None else None),
            "family": family,
            "native_model_parameters": _model_parameters(winner_parameters),
            "native_train_source_sha256": hashlib.sha256(Path(native_train.__file__).read_bytes()).hexdigest(),
            "ordinary_division": True,
            "normalization": False,
            "function_semantics": {
                name: f"ordinary torch.{name}, via native wrapper public custom-function extension; no clipping/abs substitution"
                for name in functions
            },
            "native_search_seconds": request.options.get("seconds", request.limits["max_wall_seconds"] * 0.8),
            "input_rows": len(request.X),
            "native_input_variables": [v["id"] for v in native_variables],
            "native_input_columns": [v["column"] for v in native_variables],
            "rejected_exports": rejected,
            "native_outputs": native_outputs,
            "native_output_context": native_input_context(request, native_variables, request.target),
            "constraint_support": capabilities()["constraints"],
            "response_search": {
                **({"execution": response_execution} if response_execution is not None else {}),
                "mode": ("native family search with explicitly constrained SLSQP coefficients" if response_active else "scaled_MSE_without_response_penalty") if objective else "not_requested",
                "objective_calls": objective.calls if objective else 0,
                "objective": "Train scaled MSE without native coefficient regularization, subject to declared response bounds; native family enumeration and basin hopping retained" if response_active else ("Train scaled MSE" if objective else "native default"),
                "runtime_patch_version": getattr(native_train, "symbolic_handoff_objective_version", None),
                "coefficient_solver": "SLSQP (replaces native BFGS/LBFGS); native refit reinitialization count and early-stop threshold retained" if response_active else "native BFGS/LBFGS",
                "invalid_response_solves": getattr(objective, "invalid_response_solves", 0),
                "constrained_solves": getattr(objective, "constrained_solves", 0),
                "infeasible_solves": getattr(objective, "infeasible_solves", 0),
                "feasible_returns": getattr(objective, "constrained_solves", 0) - getattr(objective, "infeasible_solves", 0),
                "solver_outcomes": getattr(objective, "solver_outcomes", {}),
                "optimizer_result_count": sum(v["returned"] for v in getattr(objective, "solver_outcomes", {}).values()),
                "no_free_parameter_solves": getattr(objective, "no_free_parameter_solves", 0),
                "solver_outcome_scope": "solver_outcomes denominator is optimizer_result_count, not constrained_solves. constrained_solves counts coefficient-solving requests; one request can yield a primary result plus retry. basinhopping counts its best-local result only, not every internal solve. feasible_returns uses constrained_solves denominator; none establishes per-output candidate convergence",
                "scope": "declared finite probe/response points; independent final verification required",
            },
        },
        {"model": native_path},
    )
