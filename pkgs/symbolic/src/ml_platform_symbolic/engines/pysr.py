"""Native PySR search and operator restrictions; common selection stays outside."""

import ast
import math
import time
from importlib.metadata import version

import numpy as np

from ..coordinates import source_complexity_costs, source_equation
from ..data import write_json
from ..expressions import inspect_equation, parse_expression
from ..response_search import requested_response_constraints
from .base import ExportError, _evidence_data, _number_evidence, native_input_context, native_output, rejected_export, DiscoveryResult, _require_parity, checked_candidate, constraint_activity, validate_options, validated_request
from .base import native_input_indices as native_feature_indices

OPERATORS = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "neg": "neg",
    "sqrt": "sqrt",
    "log": "log",
    "exp": "exp",
    "abs": "abs",
    "sin": "sin",
    "cos": "cos",
    "tanh": "tanh",
    "sinh": "sinh",
    "cosh": "cosh",
    "pow": "^",
    "pow_int": ("square", "cube"),
}
BINARY = {"add", "sub", "mul", "div", "pow"}


def native_operator_lists(operators):
    """Return the native binary/unary order used by fit, export and template fitness."""
    binary = [OPERATORS[op] for op in operators if op in BINARY]
    unary = [
        name
        for op in operators
        if op not in BINARY
        for name in (OPERATORS[op] if isinstance(OPERATORS[op], tuple) else (OPERATORS[op],))
    ]
    return binary, unary


def _nested_reciprocal_evaluator():
    """Use the original Julia expression and a separately identified raw context."""
    from pysr.julia_helpers import jl_array
    from pysr.julia_import import jl

    native_versions = jl.seval("""
        (string(Base.pkgversion(SymbolicRegression)),
         string(Base.pkgversion(parentmodule(SymbolicRegression.EvalContext))))
    """)
    if version("pysr") != "2.7.2" or tuple(native_versions) != ("2.7.2", "2.13.0"):
        raise ValueError("PySR nested reciprocal raw parity requires reviewed PySR/Julia evaluator versions")
    evaluate = jl.seval("""
        (expression, X, raw) -> begin
            context = raw ? SymbolicRegression.EvalContext(early_exit=Val(false), use_fused=Val(false)) : nothing
            SymbolicRegression.eval_tree_array(expression, X; eval_context=context)
        end
    """)

    def predict(expression, X, valid, scale, public_predict):
        output, complete = evaluate(expression, jl_array(X.T), True)
        if not complete:
            raise ExportError("PySR Julia nested reciprocal raw evaluation was incomplete",
                              stage="native_oracle_evaluation", details={"native": _number_evidence(output)})
        raw = np.asarray(output, dtype=float)
        if valid.any():
            X_valid = X[valid]
            default, complete = evaluate(expression, jl_array(X_valid.T), False)
            if not complete:
                raise ExportError("PySR default Julia evaluation was incomplete on common-valid probes",
                    stage="native_oracle_evaluation", details={"native": _number_evidence(default),
                    "comparison_row_indices": np.flatnonzero(valid).tolist()})
            public = np.broadcast_to(np.asarray(public_predict(X_valid), dtype=float), (len(X_valid),))
            for label, expected in (("default Julia evaluation", np.asarray(default, dtype=float)),
                                    ("PySR predict", public)):
                try:
                    _require_parity(expected, raw[valid], scale, signed_zero=True)
                except ValueError as exc:
                    raise ExportError(f"{label} disagrees on common-valid probes: {exc}",
                        stage="native_raw_context_parity", details={**getattr(exc, "details", {}),
                            "native_oracle": label, "comparison_row_indices": np.flatnonzero(valid).tolist(),
                            "native": _number_evidence(expected), "raw_diagnostic": _number_evidence(raw[valid])}) from exc
        return raw

    return predict


def export_expression(text, variables):
    """PySR ConstantNode values are fitted, including powers; square/cube are operators."""
    parameters = {}

    class NativeConstants(ast.NodeTransformer):
        def constant(self, value):
            key = f"c{len(parameters)}"
            parameters[key] = {
                "value": float(value),
                "trainable": True,
                "bounds": [None, None],
                "unit": None,
                "origin": "pysr_native_constant_node",
            }
            return ast.Name(id=key, ctx=ast.Load())

        def visit_Constant(self, node):
            if type(node.value) not in {int, float}:
                raise ValueError("Unsupported native constant")
            return ast.copy_location(self.constant(node.value), node)

        def visit_UnaryOp(self, node):
            if isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
                return ast.copy_location(self.constant(-node.operand.value), node)
            return self.generic_visit(node)

    class IntegerPowers(ast.NodeTransformer):
        def visit_Call(self, node):
            node = self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id in {"square", "cube"}:
                if len(node.args) != 1 or node.keywords:
                    raise ValueError("Malformed native integer-power operator")
                return ast.BinOp(node.args[0], ast.Pow(), ast.Constant(2 if node.func.id == "square" else 3))
            return node

    tree = NativeConstants().visit(ast.parse(text.replace("^", "**"), mode="eval"))
    tree = IntegerPowers().visit(tree)  # Structural exponents are inserted AFTER fitted leaves.
    return parse_expression(ast.unparse(ast.fix_missing_locations(tree)), variables, parameters=parameters)


def _native_node(node, depth=0):
    """Capture actual Julia Node fields without formatting or operator rewriting."""
    if depth > 128:
        raise ValueError("Native PySR tree exceeds capture depth")
    degree = int(node.degree)
    if degree == 0:
        if bool(node.constant):
            value = float(node.val)
            return {"degree": 0, "constant": True, "value": value if math.isfinite(value) else str(value),
                    "float64_hex": value.hex()}
        return {"degree": 0, "constant": False, "feature": int(node.feature)}
    if degree not in {1, 2}:
        raise ValueError("Unsupported native PySR node arity")
    return {"degree": degree, "operator_index": int(node.op),
            "children": [_native_node(child, depth + 1) for child in ([node.l] if degree == 1 else [node.l, node.r])]}


def native_constraints(options, requested):
    """Canonical task operator names map to explicit native profile restrictions."""

    def names(op):
        if op not in requested:
            raise ValueError(f"PySR native restriction refers to an inactive operator: {op}")
        return OPERATORS[op] if isinstance(OPERATORS[op], tuple) else (OPERATORS[op],)

    arguments, nested = {}, {}
    for op, limit in options.get("operator_constraints", {}).items():
        arity = 2 if op in BINARY else 1
        limits = limit if isinstance(limit, (list, tuple)) else [limit]
        if len(limits) != arity or any(type(v) is not int or v == 0 or v < -1 for v in limits):
            raise ValueError(
                "Native operator argument limits are positive integers or -1; binary limits need two values"
            )
        for name in names(op):
            arguments[name] = tuple(limits) if arity == 2 else limits[0]
    for outer, inner in options.get("nested_constraints", {}).items():
        for native_outer in names(outer):
            nested[native_outer] = {}
            for op, count in inner.items():
                if type(count) is not int or count < 0:
                    raise ValueError("Native nesting counts must be nonnegative integers")
                for name in names(op):
                    nested[native_outer][name] = count
    if "pow" in requested:
        arguments.setdefault("^", (-1, 1))
    return arguments, nested


SUPPORTED_OPTIONS = {
    "unit_mode",
    "dimensional_constraint_penalty",
    "dimensionless_constants_only",
    "parallelism",
    "deterministic",
    "procs",
    "constraint_weight",
    "objective",
    "max_evals",
    "maxdepth",
    "ncycles_per_iteration",
    "nested_constraints",
    "niterations",
    "operator_constraints",
    "optimizer_f_calls_limit",
    "population_size",
    "populations",
    "seconds",
    "template_parameter_initialization",
}


def execution_options(options):
    """Keep serial reproducibility by default; parallel search is explicit."""
    parallelism = options.get("parallelism", "serial")
    if not isinstance(parallelism, str) or parallelism not in {"serial", "multithreading", "multiprocessing"}:
        raise ValueError("PySR parallelism must be serial, multithreading or multiprocessing")
    deterministic = options.get("deterministic", parallelism == "serial")
    if type(deterministic) is not bool or (deterministic and parallelism != "serial"):
        raise ValueError("PySR deterministic must be boolean and true requires serial execution")
    result = {"parallelism": parallelism, "deterministic": deterministic}
    if "procs" in options:
        procs = options["procs"]
        if parallelism != "multiprocessing" or (procs is not None and (type(procs) is not int or procs <= 0)):
            raise ValueError("PySR procs requires multiprocessing and a positive integer or null")
        result["procs"] = procs
    return result


def unit_profile(request):
    """Native unit search is explicit; units themselves come only from the common schema."""
    mode = request.options.get("unit_mode")
    if mode is not None and (not isinstance(mode, str) or mode not in {"soft", "hard"}):
        raise ValueError("PySR unit_mode must be soft, hard or null")
    keys = {"dimensional_constraint_penalty", "dimensionless_constants_only"}
    if mode is None:
        if keys & request.options.keys():
            raise ValueError("PySR unit options require explicit unit_mode")
        return {}, {}, {"mode": "post_check_only", "native_units": False}
    dimensionless = request.options.get("dimensionless_constants_only", False)
    if type(dimensionless) is not bool:
        raise ValueError("dimensionless_constants_only must be boolean")
    if mode == "hard" and "dimensional_constraint_penalty" in request.options:
        raise ValueError("dimensional_constraint_penalty applies only to soft unit_mode")
    penalty = request.options.get("dimensional_constraint_penalty", 1000.0)
    if isinstance(penalty, bool) or not isinstance(penalty, (int, float)) or not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("dimensional_constraint_penalty must be positive and finite")
    from ..units import SI_BASE_UNITS, require_canonical, unit_dimensions

    def native_unit(definition):
        label = definition.get("unit")
        require_canonical(label)
        vector = unit_dimensions(label)
        if vector is None:
            raise ValueError("PySR native unit search requires known canonical input and target units; unknown is not dimensionless")
        terms = [f"{base}^({power.numerator}/{power.denominator})"
                 for base, power in zip(SI_BASE_UNITS, vector, strict=True) if power]
        return " * ".join(terms) or "1"

    indices = native_feature_indices(request)
    inputs = [native_unit(request.variables[i]) for i in indices]
    output = native_unit(request.target)
    model = {"dimensional_constraint_penalty": float("inf") if mode == "hard" else float(penalty),
             "dimensionless_constants_only": dimensionless}
    fit = {"X_units": inputs, "y_units": output}
    evidence = {"mode": mode, "native_units": True, "native_variable_ids": [request.variables[i]["id"] for i in indices],
                "X_units": inputs, "y_units": output, "dimensionless_constants_only": dimensionless,
                "penalty": float(penalty) if mode == "soft" else None,
                "stage": "native structure fitness and coefficient optimization, including custom response loss",
                "constant_semantics": "dimensionless" if dimensionless else "native wildcard units; coefficient dimensions exported only when uniquely implied by coherent basic-unit AST constraints; not physical parameter identification",
                "scope": "dimensional consistency under native constant assumptions; common structural checks retained; not a physical-law guarantee"}
    template = request.equation_template
    if template is not None:
        from ..constraints import dimensions
        from ..equation_templates import _compile

        if not template.get("slots"):
            raise ValueError("PySR template unit search requires declared unknown slots")
        # The fixed composition is checked once; native fitness checks every
        # proposed slot against its declared formal and output dimensions.
        for parameter in template.get("parameters", {}).values():
            native_unit(parameter)
        outer = _compile(template, {}, placeholders=True)[0]
        status, reasons = dimensions(outer, request.variables, request.target)
        if status != "pass":
            raise ValueError("PySR template unit search requires a dimensionally established outer form: "
                             + "; ".join(reasons))
        evidence["slots"] = {
            name: {"X_units": [native_unit(argument) for argument in slot["arguments"]],
                   "y_units": native_unit(slot)}
            for name, slot in template["slots"].items()
        }
        evidence["stage"] = "native per-slot dimensional fitness inside full-expression loss and joint constant optimization"
        evidence["scope"] += "; fixed outer form checked from declared slot and parameter units"
        # Passing full-template X_units to the ordinary native regularizer is
        # unsupported. The custom loss uses its pinned per-tree API instead.
        fit = {}
    return model, fit, evidence


def capabilities():
    return {
        "fit_risks": ["rows", "equal_groups"],
        "role": '式木の進化探索と係数最適化。演算構成と精度・式サイズの異なる候補を探す。',
        "input_projection": True,
        "unit_search": {'defaults': {'unit_mode': 'hard'}, 'choices': {'unit_mode': ['soft', 'hard']}, 'templates': True},
        "response_enforcement": {"default": "soft", "supported": ['soft', 'hard'], "stage": "native structure fitness and constant optimization"},
        "supported_options": sorted(SUPPORTED_OPTIONS),
        "operators": list(OPERATORS),
        "equation_template": True,
        "template_guards": "Hard native objective and constant optimization at every call on full Train and included finite response points",
        "fixed_constants": "template_only",
        "constraints": {
            "operators": "enforced during search",
            "max_nodes": "weighted native source-coordinate size for ordinary expressions; template full-size fitness gate includes fixed skeleton and repeated calls",
            "native_operator_profile": "optional per-argument/nesting restrictions enforced by PySR; not additional common output requirements",
            "units": "default common structural check; explicit unit_mode soft/hard applies native dimensional fitness to ordinary expressions or each declared template slot inside the full-expression objective",
            "variables": "disallowed input columns excluded before native search; response points projected after full-schema validation; subset with templates unsupported; full-schema export rechecked",
            "allowed_variables": "disallowed input columns excluded before native search; response points projected after full-schema validation; subset with templates unsupported; full-schema export rechecked",
            "probes": "native finite-point objective in search mode; explicit filter mode is post-check only",
            "response_checks": "native finite-step objective in search mode; no global guarantee",
            "search_target_domain": "hard native fitness at independently generated Train-domain points",
            "equation_template": "native fixed structure/shared slots; full source AST, local slot size and per-slot operators hard-gated in search fitness before prediction; outer parameter bounds enforced during initialization, mutation and joint constant optimization; units and exported expression rechecked after search",
        },
        "search_constraints": ["response_bounds", "response_checks", "probes", "search_target_domain"],
        "requires_assets": False,
    }


def validate_request(request, context):
    """Lower options and templates without loading PySR or Julia."""
    validate_options(
        request.options,
        SUPPORTED_OPTIONS,
    )
    execution_options(request.options)
    unit_profile(request)
    feature_indices = native_feature_indices(request, context)
    unsupported = set(request.operators) - set(OPERATORS)
    if unsupported:
        raise ValueError(f"PySR adapter does not support: {unsupported}")
    binary, unary = native_operator_lists(request.operators)
    arguments, nested = native_constraints(request.options, request.operators)
    depth = request.options.get("maxdepth", 20)
    seconds = request.options.get("seconds", request.limits["max_wall_seconds"] * 0.8)
    if type(depth) is not int or not 1 <= depth <= 20 or (
        isinstance(seconds, bool) or not isinstance(seconds, (int, float))
        or not 0 < seconds < request.limits["max_wall_seconds"]
    ):
        raise ValueError("PySR maxdepth must be1..20 and native seconds positive and below the hard worker cap")
    from .pysr_objective import native_response_objective

    template = getattr(request, "equation_template", None)
    if getattr(request, "fixed_constants", {}) and template is None:
        raise NotImplementedError("PySR required fixed constants are supported only within an equation_template")
    template_mapping, expression_options = None, {}
    if "template_parameter_initialization" in request.options:
        if template is None or request.options["template_parameter_initialization"] != "native":
            raise ValueError("template_parameter_initialization only accepts 'native' with equation_template")
    if template is not None:
        from .pysr_template import template_specification

        spec, template_mapping = template_specification(
            template,
            request.variables,
            request.operators,
            parameter_initialization=request.options.get("template_parameter_initialization"),
        )
        if spec.get("parameter_bounds") and request.options.get("parallelism") == "multiprocessing":
            raise NotImplementedError("PySR bounded templates support serial and multithreading; Julia subprocesses cannot load the bounded template extension")
        if spec.get("parameter_bounds"):
            expression_options["batching"] = False  # Fit bounded coefficients against the entire Train set.
    budget = source_search_budget(request, context)
    _, _, variable_costs, output_cost = budget
    source_weights = {request.variables[i]["id"]: cost for i, cost in zip(feature_indices, variable_costs, strict=True)}
    response_options, response_evidence = native_response_objective(
        request, variable_costs=source_weights, output_cost=output_cost
    )
    expression_options.update(response_options)
    if getattr(request, "weights", None) is not None or response_evidence.get("template_guards"):
        expression_options["batching"] = False
    for key in ('niterations', 'populations', 'population_size', 'ncycles_per_iteration', 'max_evals'):
        if key == 'max_evals' and request.options.get(key) is None:
            continue
        if key in request.options and (type(request.options[key]) is not int or request.options[key] < 1):
            raise ValueError(f"pysr {key} must be a positive integer")
    optimizer_limit = request.options.get("optimizer_f_calls_limit")
    if optimizer_limit is not None and (type(optimizer_limit) is not int or optimizer_limit < 0):
        raise ValueError("PySR optimizer_f_calls_limit must be a nonnegative integer or null")
    return (binary, unary, arguments, nested, depth, seconds, template, template_mapping, expression_options,
            spec if template is not None else None, budget, response_evidence, feature_indices)


def source_search_budget(request, context):
    """Native weighted size is the source AST size minus a fixed output map."""
    schema = {**context.provenance, "variables": request.variables,
              "target": {"column": "target", **request.target}}
    variable_costs, output_cost = source_complexity_costs(schema)
    limit = request.limits["max_nodes"]
    if type(limit) is not int or limit - output_cost < 7:
        raise ValueError("PySR requires at least 7 source nodes after the fixed output-coordinate overhead")
    weights = [variable_costs[request.variables[i]["id"]] for i in native_feature_indices(request, context)]
    return schema, limit - output_cost, weights, output_cost


def can_recover(context):
    from .pysr_recovery import available

    return available(context.work_dir)


def recover(request, context):
    return _discover(request, context, recovering=True)


def discover(request, context):
    return _discover(request, context, recovering=False)


def _discover(request, context, *, recovering):
    started = time.monotonic()
    (binary, unary, arguments, nested, depth, seconds, template, template_mapping, expression_options,
     spec, budget, response_evidence, feature_indices) = validated_request(request, context, validate_request)
    if recovering and template is not None:
        raise NotImplementedError("PySR template recovery needs Julia state; CSV-only recovery is unsupported")
    if template is not None and version("pysr") != "2.7.2":
        raise NotImplementedError("PySR native template extraction is verified only for pinned version 2.7.2")

    coordinate_context, native_maxsize, variable_costs, output_cost = budget

    from pysr import PySRRegressor

    box_runtime = None
    if template is not None:
        if "initial_values" in spec:
            from .pysr_template_spec import DeclaredTemplateExpressionSpec

            expression_options["expression_spec"] = DeclaredTemplateExpressionSpec(**spec)
            if spec.get("parameter_bounds"):
                from .pysr_template_spec import bounded_runtime

                box_runtime = bounded_runtime()
        else:
            from pysr import TemplateExpressionSpec

            expression_options["expression_spec"] = TemplateExpressionSpec(**spec)
    imported = time.monotonic()
    search_limits = {
        "niterations": request.options.get("niterations", 100),
        "populations": request.options.get("populations", 8),
        "population_size": request.options.get("population_size", 40),
        "ncycles_per_iteration": request.options.get("ncycles_per_iteration", 380),
        "max_evals": request.options.get("max_evals"),
        "optimizer_f_calls_limit": request.options.get("optimizer_f_calls_limit"),
        "timeout_in_seconds": seconds,
    }
    execution = execution_options(request.options)
    unit_options, unit_fit, unit_evidence = unit_profile(request)
    from .pysr_recovery import begin_run, recovered_run
    recovery = None
    run_id = None if recovering else begin_run(context.work_dir)
    model = PySRRegressor(
        run_id=run_id,
        **unit_options,
        **execution,
        **expression_options,
        **search_limits,
        binary_operators=binary,
        unary_operators=unary,
        maxsize=native_maxsize,
        complexity_of_operators={name: (2 if name in {"square", "cube"} else 1) for name in binary + unary},
        complexity_of_constants=1,
        maxdepth=depth,
        constraints=arguments or None,
        nested_constraints=nested or None,
        random_state=request.seed,
        precision=64,
        progress=False,
        verbosity=0,
        output_directory=str(context.work_dir / "native"),
    )
    fit_started = time.monotonic()
    if recovering:
        snapshot, recovery = recovered_run(context.work_dir)
        model = PySRRegressor.from_file(
            run_directory=str(snapshot), binary_operators=binary, unary_operators=unary,
            n_features_in=len(feature_indices),
            feature_names_in=[request.variables[i]["id"] for i in feature_indices], precision=64,
        )
    else:
        if getattr(request, "weights", None) is not None:
            unit_fit["weights"] = request.weights
        model.fit(request.X[:, feature_indices], request.y, **unit_fit,
                  variable_names=[request.variables[i]["id"] for i in feature_indices],
                  complexity_of_variables=variable_costs if template is None else [1] * len(feature_indices))
    fit_finished = time.monotonic()
    activity = {}
    if guard_scope := response_evidence.get("template_guards"):
        finite_losses = int(np.isfinite(model.equations_["loss"]).sum())
        activity["template_guards"] = {**guard_scope, **constraint_activity(
            "finite_witness", finite_losses, unit="returned finite guarded native objectives", stage="search_fitness",
            source="PySR Hall of Fame loss under the guarded objective used for search and constant optimization; every finite row passed the guards",
        )}
    if response_evidence["search_response_constraints"]:
        # The pinned native front stores evaluated custom objectives. In this
        # objective no finite value can bypass the additional probe evaluation.
        # An empty or nonfinite front does not establish that probes were absent.
        finite_losses = None if recovering else int(np.isfinite(model.equations_["loss"]).sum())
        response_evidence["execution"] = constraint_activity(
            "unknown" if recovering else "finite_witness", finite_losses,
            unit="returned finite native objectives requiring probe evaluation", stage="search_fitness",
            source=("CSV recovery has no original guarded-objective execution record" if recovering else
                    "PySR Hall of Fame loss under the configured search objective; every finite row requires its probe evaluations"),
        )
        if requested_response_constraints(request.limits) and request.limits.get("response_mode", "search") == "search":
            activity["required_responses"] = response_evidence["execution"]
        if request.limits.get("search_target_domain") and any(
            term["name"] == "target_domain_validity" for term in response_evidence["terms"]
        ):
            activity["search_target_domain"] = response_evidence["execution"]
    native_states, original_trees = {}, {}
    capture_hof, capture_reason = None, None
    if template is None and not recovering:
        try:
            state = model.julia_state_
            if state is not None:
                capture_hof = state[1]
            else:
                capture_reason = "Original Julia Hall of Fame unavailable"
        except Exception as error:
            # A read-only native-state capture must not change the established
            # numerical export path. Its missing evidence remains explicit.
            capture_reason = f"{type(error).__name__}: {error}"
    for index, row in model.equations_.iterrows():
        original = {"index": int(index), "equation": row["equation"],
                    "loss": float(row["loss"]) if math.isfinite(float(row["loss"])) else str(float(row["loss"])),
                    "complexity": int(row["complexity"]), "template": template is not None}
        try:
            if template is not None:
                from pysr.julia_import import jl
                original["slots"] = {name: _native_node(jl.SymbolicRegression.get_tree(
                    getattr(row["julia_expression"].trees, native_name)))
                    for name, native_name in template_mapping["slots"].items()}
                original["outer_parameters"] = {name: float(list(getattr(
                    row["julia_expression"].metadata.parameters, native_name))[0])
                    for name, native_name in template_mapping["parameters"].items()}
            elif capture_hof is not None:
                from pysr.julia_import import jl

                tree = jl.SymbolicRegression.get_tree(capture_hof.members[int(row["complexity"]) - 1].tree)
                original["tree"] = _native_node(tree)
                original_trees[int(index)] = tree
            else:
                if recovering:
                    original["capture_scope"] = "Recovered native CSV literal state"
                else:
                    original["capture_unavailable_reason"] = capture_reason or "Original Julia Hall of Fame unavailable"
        except Exception as error:
            original["capture_unavailable_reason"] = f"{type(error).__name__}: {error}"
        native_states[int(index)] = _evidence_data(original)
    raw = write_json(
        context.work_dir / "pysr_native.json",
        {
            "native_states": list(native_states.values()),
            "equations": [
                {
                    "index": int(index),
                    "equation": row["equation"],
                    "loss": float(row["loss"]) if math.isfinite(float(row["loss"])) else None,
                    "loss_status": "finite" if math.isfinite(float(row["loss"])) else str(float(row["loss"])),
                    "complexity": int(row["complexity"]),
                }
                for index, row in model.equations_.iterrows()
            ],
            "operator_constraints": arguments,
            "nested_constraints": nested,
            "input_context": native_input_context(request, [request.variables[i] for i in feature_indices], request.target),
        },
    )
    candidates, rejected, template_evidence, native_outputs = [], [], {}, []
    coefficient_unit_evidence = {}
    nested_evaluate = native_hof = None

    def nested_predictions(X, valid, scale, *, complexity, predict):
        nonlocal nested_evaluate, native_hof
        if nested_evaluate is None:
            evaluator = _nested_reciprocal_evaluator()
            state = model.julia_state_
            if state is None:
                raise ValueError("Original PySR Julia Hall of Fame unavailable for nested reciprocal parity")
            native_hof = state[1]
            nested_evaluate = evaluator
        return nested_evaluate(native_hof.members[complexity - 1].tree, X, valid, scale, predict)

    for index, row in model.equations_.iterrows():
        original = native_states[int(index)]
        equation, formal_equation, stage = None, None, "equation_construction"
        semantics = {"basis": "pinned PySR ordinary operator mapping and whole-template export",
                     "native_arithmetic": "Julia/PySR native; real interpretation is not a numerical admission"}
        if template is None and int(index) in original_trees:
            from .pysr_template import export_slot_tree
            try:
                formal_equation = export_slot_tree(original_trees[int(index)],
                    [{"name": request.variables[i]["id"], "unit": request.variables[i].get("unit")}
                     for i in feature_indices], {1: unary, 2: binary})
                for parameter in formal_equation["parameters"].values():
                    parameter["origin"] = "pysr_native_constant_node"
                if unit_evidence.get("dimensionless_constants_only"):
                    for parameter in formal_equation["parameters"].values():
                        parameter["unit"] = "1"
            except Exception as error:
                semantics = None
                original["formal_unavailable_reason"] = f"{type(error).__name__}: {error}"
        elif not recovering and template is None:
            semantics = None
        nonfinite_objective = not math.isfinite(float(row["loss"]))
        try:
            if template is None:
                equation = export_expression(row["equation"], request.variables)
                if unit_evidence.get("dimensionless_constants_only"):
                    for parameter in equation["parameters"].values():
                        parameter["unit"] = "1"
            else:
                from .pysr_template import export_template

                equation, evidence = export_template(
                    row["julia_expression"],
                    template,
                    template_mapping,
                    {1: unary, 2: binary},
                    variables=request.variables,
                    target=request.target,
                    dimensionless_constants_only=unit_evidence.get("dimensionless_constants_only", False),
                )
                template_evidence[str(index)] = evidence
                failures = [
                    check["name"] for check in evidence["checks"] if check.get("required") and check["status"] != "pass"
                ]
                if failures:
                    raise ValueError("Template candidate does not satisfy required checks: " + ", ".join(failures))
            if nonfinite_objective:
                raise ExportError("Native objective is nonfinite; infeasible or invalid candidate",
                                  stage="native_objective", equation=equation,
                                  details={"native_loss": str(float(row["loss"]))})
            stage = "source_coordinate_export"
            public_equation, public_variables = source_equation(equation, coordinate_context)
            source_nodes = inspect_equation(public_equation, public_variables)["n_nodes"]
            if source_nodes > request.limits["max_nodes"]:
                raise RuntimeError("PySR native search violated its source-coordinate node budget")
            def predict(X, *, index=index):
                return model.predict(X[:, feature_indices], index=index)

            def nested_predict(X, valid, scale, *, index=index, complexity=int(row["complexity"])):
                return nested_predictions(
                    X[:, feature_indices], valid, scale, complexity=complexity,
                    predict=lambda native_X: model.predict(native_X, index=index),
                )

            candidate = checked_candidate(
                index, equation, request, predict,
                reference=("PySR.predict on the recovered Hall of Fame CSV expression" if recovering else
                           "PySR.predict on the fitted Hall of Fame row with pinned Julia raw diagnostics when applicable"),
                nested_ieee_predict=nested_predict if template is None and not recovering else None,
                nested_ieee_powers=(2, 3),
            )
            coefficient_unit_evidence[str(index)] = candidate.coefficient_unit_inference or {}
            if candidate.native_check.get("raw_reversed_batch_checked"):
                candidate.native_check["comparison_semantics"] = (
                    "Julia raw diagnostic signed-zero, signed-Inf, and NaN masks. "
                    "Default Julia and PySR predict parity on common-valid rows only."
                )
                candidate.native_check["native_arithmetic_source"] = (
                    "Original Julia Hall of Fame expression with early exit and fusion disabled for raw diagnostics."
                )
            candidates.append(candidate)
            native_outputs.append(native_output(index, request, original, candidate=candidate, semantics=semantics))
        except (ValueError, TypeError) as exc:
            output = native_output(index, request, original, error=exc, equation=equation,
                                   stage=stage, semantics=semantics, formal_equation=formal_equation)
            native_outputs.append(output)
            rejected.append(rejected_export(output, index=int(index)))
    return DiscoveryResult(
        candidates,
        ("partial" if recovering else "ok") if candidates else "failed",
        {
            "native_recovery": recovery,
            "native_execution_status": "unknown" if recovering else "completed",
            "version": version("pysr"),
            "juliacall": version("juliacall"),
            "native_search_operators": {"binary": binary, "unary": unary},
            "native_operator_constraints": arguments,
            "native_nested_constraints": nested,
            "native_search_seconds_limit": seconds,
            "native_search_limits": search_limits,
            "source_complexity_budget": {"max_nodes": request.limits["max_nodes"], "native_maxsize": native_maxsize,
                                         "variable_costs": variable_costs, "output_cost": output_cost,
                                         "square_cube_cost": 2},
            "native_execution_options": execution,
            "unit_search": unit_evidence,
            "coefficient_unit_inference": coefficient_unit_evidence,
            "native_input_variables": [request.variables[i]["id"] for i in feature_indices],
            "native_input_columns": [request.variables[i]["column"] for i in feature_indices],
            "input_rows": None if recovering else len(request.X),
            "native_work": {
                "search_fit_seconds": None if recovering else fit_finished - fit_started,
                "returned_hall_of_fame_rows": len(model.equations_),
                "mutation_or_objective_calls": None,
                "scope": "Native fit call and returned Hall of Fame; no mutation or objective-call counter",
            },
            "native_work_observation": ("Recovered CSV hypotheses after stopped worker; no search performed during recovery and original progress/stop counts unknown." if recovering else "Configured ceilings and measured fit time only; actual mutation/evaluation counts and stop criterion are not reported by this adapter. A returned fit is not proof of convergence."),
            "fit_elapsed_seconds": None if recovering else time.monotonic() - started,
            "recovery_elapsed_seconds": time.monotonic() - started if recovering else None,
            "native_import_seconds": imported - started,
            "native_search_fit_seconds": None if recovering else fit_finished - fit_started,
            "native_export_seconds": time.monotonic() - fit_finished,
            "native_candidates": len(model.equations_),
            "rejected_exports": rejected,
            "native_outputs": native_outputs,
            "native_output_context": native_input_context(request, [request.variables[i] for i in feature_indices], request.target),
            "template_evidence": template_evidence,
            "template_native_support": {
                "outer_structure": "enforced during native search",
                "shared_slots": "one native slot identity across all calls",
                "slot_operators": "native full-expression loss gate; the joint search may propose disallowed intermediate trees",
                "slot_max_nodes": "native full-expression loss gate counts each portable slot AST including power exponent literals; export rechecks",
                **({"guards": activity["template_guards"]} if "template_guards" in activity else {}),
                "outer_parameter_initialization": (
                    "declared values through Julia's template parameter initializer" if "initial_values" in spec
                    else "native sampling explicitly requested" if spec["parameters"]
                    else "no free outer parameters"
                ),
                "outer_parameter_bounds": (
                    "closed-box L-BFGS-B during joint constant optimization; feasible initial values, mutations and restarts"
                    if spec.get("parameter_bounds") else "no requested bounds on free outer parameters"
                ),
                **({"outer_parameter_bounds_runtime": box_runtime} if box_runtime is not None else {}),
                "export": "actual Julia slot Node values and parameter vectors; no equation string parsing",
            }
            if template is not None
            else None,
            "constraint_support": capabilities()["constraints"],
            "response_search": response_evidence,
            "constraint_activity": activity,
            "native_check_source": (
                "PySRRegressor.predict(index=...) versus composed full-precision native slot Nodes and parameters"
                if template is not None
                else "PySRRegressor.predict(index=...) versus unsimplified equation AST; reviewed nested "
                     "reciprocals may also use the original Julia Hall of Fame and separate raw diagnostics"
            ),
        },
        {"native_models": raw},
    )
