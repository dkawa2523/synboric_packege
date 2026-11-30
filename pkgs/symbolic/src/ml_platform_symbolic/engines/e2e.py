"""Pinned Meta E2E transformer inference and strict original-coordinate export."""

import inspect
import math
import random
import re
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, replace
from importlib.metadata import version

import numpy as np

from ..data import digest, write_json
from ..expressions import inspect_equation
from .base import (
    DiscoveryResult,
    ExportError,
    archive_native_outputs,
    checked_candidate,
    native_input_context,
    native_input_indices,
    native_output,
    rejected_export,
    validate_options,
    validated_request,
)
from .torch_runtime import thread_count, torch_thread_scope

SOURCE_REVISION = "c4144c99d078dd611795338e24fb3da49a32b9d8"
MODEL_SHA256 = "169569a0648ae1a4f1ac2bbb376fa5ebb70ebce4bfcf23d6666323596990ff91"
NATIVE_WRAPPER_SHA256 = "77a10194ad158a555de6ad8d1077c73aac33512d86ffd4b6cd56dfb00ff96229"
BINARY = {"add", "sub", "mul", "div"}
UNARY = {
    "abs": "abs",
    "sqrt": "sqrt",
    "log": "log",
    "exp": "exp",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "arcsin": "asin",
    "arccos": "acos",
    "arctan": "atan",
}


SUPPORTED_OPTIONS = {
    "threads",
    "response_max_nfev",
    "rational_domain_admission",
    "beam_size",
    "operator_mask",
    "max_generated_output_len",
    "max_input_points",
    "max_train_rows",
    "generation_batch_size",
    "n_trees_to_refine",
    "refinement_seconds",
}


def capabilities():
    return {
        "role": '固定事前学習モデルの式提案と係数refinement。提案分布と資産に依存する。',
        "supported_options": sorted(SUPPORTED_OPTIONS),
        "input_projection": True,
        "rational_domain_admission": "opt-in source-interval divisor proof at SLSQP best-iterate retention and return; requires finite-point response search; not decoder conditioning",
        "response_enforcement": {"default": "hard", "supported": ['hard'], "stage": "exported candidate coefficient optimization; decoder not conditioned"},
        "operators": [*sorted(BINARY), *UNARY.values(), "pow_int"],
        "requires_assets": True,
        "equation_template": True,
        "fixed_constants": "template_only",
        "search_constraints": ["probes", "response_bounds", "response_checks"],
        "constraints": {
            "operators": "operator_mask defaults true and restricts decoder operator tokens; explicit false is a post-check-only control; portable full expression including normalization still post-filtered",
            "units": "native unit guidance unsupported; train normalization units preserved, coefficient units unknown",
            "max_nodes": "native prefix completion budget includes frozen source coordinates and fixed E2E normalization; export verification retained",
            "variables": "1..10 selected Train columns; original column IDs retained on export",
            "allowed_variables": "explicit subset projected before normalization, encoder and refinement; decoder masks padded tokens",
            "rows": "default resource guard 1024 rows; explicit max_train_rows=null uses all bags under outer wall/memory limits; no subsampling",
            "probes": "explicit finite-point constraints during SLSQP coefficient search over every exported structure; decoder not response-conditioned",
            "response_bounds": "finite-point hard bounds during coefficient optimization; no global guarantee",
            "response_checks": "finite-step conditions during coefficient optimization; not decoder conditioning or analytic derivative proof",
            "pretraining_overlap": "unknown; pretrained weights inference only, no fine-tuning",
            "equation_template": "limited exact affine observed slot h(X); separate working-slot and full source-AST generation caps; original outer-AST coefficient fit afterwards; no template-conditioned decoder",
        },
    }


def _native_tree_record(node):
    from symbolicregression.envs.generators import Node, NodeList

    if isinstance(node, NodeList):
        return {"native_type": "NodeList", "n_outputs": len(node.nodes),
                "outputs": [_native_tree_record(output) for output in node.nodes]}
    if not isinstance(node, Node):
        raise TypeError(f"Unsupported E2E native tree type: {type(node).__module__}.{type(node).__name__}")
    value = node.value.item() if isinstance(node.value, np.generic) else node.value
    if isinstance(value, float) and not np.isfinite(value):
        value = str(value)
    return {"native_type": "Node", "value": value,
            "node_evaluation_options": {"use_abs": getattr(node.params, "use_abs", None)},
            "children": [_native_tree_record(child) for child in node.children]}


def identity_normalization(variable, mean, scale):
    """Preserve arithmetic, dimensions and the distinction between value and difference."""
    return (variable.get("unit") == "1" and variable.get("coordinate_role") is None
            and mean == 0 and not np.signbit(mean) and scale == 1)


def normalization_scope(request, indices, mean, scale):
    """Separate the inputs visible to the encoder from legal expression leaves."""
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(np.asarray(scale) <= 0):
        raise ValueError("E2E fixed Train normalization must be finite with positive scales")
    costs, allowed_leaves = [], []
    allow_normalization = {"sub", "div"} <= set(request.operators)
    for index, center, width in zip(indices, mean, scale, strict=True):
        variable = request.variables[index]
        identity = identity_normalization(variable, center, width)
        if identity or allow_normalization:
            allowed_leaves.append(variable["id"])
        costs.append(0 if identity else 4)
    if not allowed_leaves:
        raise NotImplementedError(
            "E2E fixed Train normalization leaves no admissible input token; "
            "nonidentity input leaves need sub and div in the common full-expression operator restriction"
        )
    return costs, allowed_leaves


def export_candidate(prefix, variables, mean, scale):
    """Keep integer/operator literals fixed; decimal native coefficient slots may refit."""
    tokens = prefix.split(",") if isinstance(prefix, str) else list(prefix)
    mean, scale = np.asarray(mean), np.asarray(scale)
    if mean.shape != (len(variables),) or scale.shape != mean.shape:
        raise ValueError("E2E normalization width mismatch")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("E2E normalization must be finite with positive scales")
    parameters, cursor = {}, 0

    def variable(index):
        if not 0 <= index < len(variables):
            raise ValueError("E2E native variable is outside supplied feature width")
        definition = variables[index]
        if identity_normalization(definition, mean[index], scale[index]):
            return {"var": definition["id"]}
        for suffix, value in (("mean", mean[index]), ("scale", scale[index])):
            parameters[f"x{index}_{suffix}"] = {
                "value": float(value),
                "trainable": False,
                "bounds": [None, None],
                "unit": definition["unit"],
                "origin": "train_normalization",
            }
        return {
            "op": "div",
            "args": [
                {"op": "sub", "args": [{"var": definition["id"]}, {"param": f"x{index}_mean"}]},
                {"param": f"x{index}_scale"},
            ],
        }

    def parse():
        nonlocal cursor
        if cursor >= len(tokens):
            raise ValueError("Truncated E2E prefix")
        position, token = cursor, str(tokens[cursor])
        cursor += 1
        if token in BINARY:
            return {"op": token, "args": [parse(), parse()]}
        if token in UNARY:
            return {"op": UNARY[token], "args": [parse()]}
        if token == "inv":
            return {"op": "div", "args": [{"const": 1}, parse()]}
        if token in {"pow2", "pow3"}:
            return {"op": "pow_int", "args": [parse(), {"const": int(token[-1])}]}
        if token.startswith("x_") and token[2:].isdigit():
            return variable(int(token[2:]))
        # General pow can contain fitted exponents and is deliberately unsupported.
        # Native decimal slots are exactly those eligible for upstream BFGS; integer
        # leaves are fixed by upstream function_to_skeleton(skeletonize_integers=False).
        try:
            value = float(token)
        except ValueError as exc:
            raise ValueError(f"Unsupported E2E operator/literal: {token}") from exc
        if not np.isfinite(value):
            raise ValueError("Nonfinite E2E literal")
        if token.lstrip("-").isdigit():
            return {"const": value}
        key = f"c{position}"
        parameters[key] = {
            "value": value,
            "trainable": True,
            "bounds": [None, None],
            "unit": None,
            "origin": "native_decimal_coefficient",
        }
        return {"param": key}

    # NumExpr uses IEEE arithmetic, including exp(-inf)==0. Preserve its raw
    # semantics for parity; the common evaluator still rejects invalid real
    # intermediates and keeps those rows in the shared constraint/score checks.
    equation = {"schema_version": 3, "ast": parse(), "parameters": parameters, "arithmetic": "numpy_ieee"}
    if cursor != len(tokens):
        raise ValueError("Trailing E2E prefix tokens")
    inspect_equation(equation, variables)
    return equation


def validate_request(request, context):
    """Check prepared Train input without importing or running the native engine."""
    if request.equation_template is None:
        return _prepare_request(request, context), None
    from .e2e_template import prepare_known_affine

    proposed, plan = prepare_known_affine(request, context)
    return _prepare_request(proposed, context, slot_max_nodes=plan["slot_working_node_budget"]), (proposed, plan)


def _prepare_request(request, context, *, slot_max_nodes=None):
    if request.fixed_constants:
        raise NotImplementedError("E2E does not support named fixed physical constants; none are silently ignored")
    validate_options(
        request.options,
        SUPPORTED_OPTIONS,
    )
    row_limit = request.options.get("max_train_rows", 1024)
    if row_limit is not None and (type(row_limit) is not int or row_limit < 2):
        raise ValueError("E2E max_train_rows must be an integer >=2 or null for all rows under external budgets")
    if request.X.ndim == 2 and request.X.shape[1] > 10 and request.limits.get("allowed_variables") is None:
        raise NotImplementedError("E2E supports at most 10 columns; no silent feature selection")
    if row_limit is not None and len(request.X) > row_limit:
        raise NotImplementedError(
            "E2E exceeds configured max_train_rows resource guard; set an explicit limit or null, no silent subsampling"
        )
    if (
        request.X.ndim != 2
        or request.X.shape[1] < 1
        or len(request.X) < 2
        or request.y.shape != (len(request.X),)
        or not np.isfinite(request.X).all()
        or not np.isfinite(request.y).all()
    ):
        raise ValueError("E2E requires finite X/y and at least 2 Train rows; no silent subsampling")
    if len(request.variables) != request.X.shape[1]:
        raise ValueError("E2E variable definitions must match all supplied columns")
    feature_indices = native_input_indices(request, context)
    if len(feature_indices) > 10:
        raise NotImplementedError("E2E supports at most 10 native inputs; restrict columns explicitly")
    if context.device != "cpu":
        raise NotImplementedError("This verified E2E profile supports CPU only")
    if type(request.options.get("operator_mask", True)) is not bool:
        raise ValueError("E2E operator_mask must be boolean")
    defaults = {"generation_batch_size": 1, "beam_size": 8, "max_input_points": 200, "n_trees_to_refine": 8, "max_generated_output_len": 128}
    options = {key: request.options.get(key, value) for key, value in defaults.items()}
    for key, value in options.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"E2E {key} must be a positive integer")
    if options["max_generated_output_len"] < 2:
        raise ValueError("E2E output length must include the initial and end tokens (at least 2)")
    if options["max_input_points"] > 200 or options["max_generated_output_len"] > 200:
        raise ValueError("E2E released checkpoint supports at most 200 points per bag and output tokens")
    if options["beam_size"] * options["max_generated_output_len"] > 100000:
        raise ValueError("E2E beam/output budget exceeds native batching support")
    seconds = request.options.get("refinement_seconds", 2.0)
    if isinstance(seconds, bool) or not isinstance(seconds, int | float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("E2E refinement_seconds must be positive and finite")
    budget = request.options.get("response_max_nfev", 1000)
    if type(budget) is not int or budget < 1:
        raise ValueError("E2E response_max_nfev must be a positive integer")
    from .e2e_response import prepare_response_fit
    compiled = prepare_response_fit(request)
    from .e2e_domain import prepare_admission
    prepare_admission(request, context, compiled)
    thread_count(request.options)
    from ..coordinates import source_complexity_costs

    coordinate_context = {**context.provenance, "variables": request.variables,
                          "target": {"column": "target", **request.target}}
    # The slot is an intermediate: the original target conversion is counted
    # once in the known outer AST and never on each copy of the slot.
    source_costs, output_cost = source_complexity_costs(coordinate_context, residual=slot_max_nodes is not None)
    max_nodes = request.limits.get("max_nodes")
    if max_nodes is not None and (type(max_nodes) is not int or max_nodes < output_cost + 1):
        raise ValueError("E2E max_nodes cannot fit the source-coordinate output expression")
    checked_leaves = None
    if not {"sub", "div"} <= set(request.operators):
        # The dense finite, unweighted StandardScaler starts with a Float64
        # sum. At mean +0 its centering and variance correction are identities.
        # This bounded check keeps public preflight independent of sklearn.
        X = np.asarray(request.X[:, feature_indices], dtype=np.float64)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            mean = np.sum(X, axis=0) / len(X)
            variance = np.sum(np.square(X), axis=0) / len(X)
            scale = np.sqrt(np.where(variance == 0, 1., variance))
        _, checked_leaves = normalization_scope(request, feature_indices, mean, scale)
    plan = getattr(context, "constraint_plan", None)
    if plan is not None:
        permitted = set(checked_leaves) if checked_leaves is not None else {request.variables[i]["id"] for i in feature_indices}
        plan["encoder_input_columns"] = [request.variables[i]["column"] for i in feature_indices]
        plan["decoder_input_columns"] = [request.variables[i]["column"] for i in feature_indices if request.variables[i]["id"] in permitted]
        plan["operator_mask"] = request.options.get("operator_mask", True)
    budget = coordinate_context, source_costs, output_cost, slot_max_nodes, checked_leaves
    return options, seconds, feature_indices, compiled, budget


class VariableTokenMask:
    """Native positional variable tokens mapped to unchanged prepared variable IDs."""
    def __init__(self, token_ids, variables, allowed_variables=None):
        ids = [v['id'] for v in variables]
        if len(ids) != len(set(ids)):
            raise ValueError('E2E variable IDs must be unique')
        allowed = set(ids if allowed_variables is None else allowed_variables)
        if allowed - set(ids):
            raise ValueError('E2E allowed_variables must name prepared original variable IDs')
        self.mapping = {f'x_{i}': name for i, name in enumerate(ids)}
        if set(self.mapping) - set(token_ids):
            raise ValueError('Pinned E2E vocabulary lacks a supplied variable token')
        tokens = {t for t in token_ids if re.fullmatch(r'x_[0-9]+', t)}
        self.forbidden_tokens = sorted(t for t in tokens if self.mapping.get(t) not in allowed)
        self.padding_tokens = sorted(tokens - set(self.mapping))
        self.forbidden = sorted({token_ids[t] for t in self.forbidden_tokens})
        self.allowed_variables = sorted(allowed)
        self.steps = 0

    def __call__(self, prefixes, logits, remaining=None):
        import torch
        result = logits.clone()
        result[:, self.forbidden] = -float('inf')
        if not torch.isfinite(result).any(dim=1).all():
            raise ValueError('Variable mask leaves no finite next-token logits')
        self.steps += len(result)
        return result

    def metadata(self):
        return {'allowed_variables': self.allowed_variables, 'token_to_original_id': self.mapping,
                'forbidden_variable_tokens': self.forbidden_tokens, 'padding_tokens': self.padding_tokens,
                'processed_rows': self.steps,
                'scope': 'decoder variable tokens in the supplied native input schema'}


@contextmanager
def full_data_refinement(refiner_class, expected_rows, observations, *, on_start=None, on_complete=None):
    """Pinned E2E BFGS uses every supplied row. Isolated worker only.

    Native refinement success/convergence is not implied by receiving all rows.
    The class hook is process-global and restored even after native exceptions.
    """
    original = refiner_class.go
    required = {"env", "tree", "coeffs0", "X", "y", "downsample", "stop_after"}
    if not required <= set(inspect.signature(original).parameters):
        raise ValueError("Unsupported pinned E2E BFGS refinement signature")

    def go(self, env, tree, coeffs0, X, y, downsample=-1, stop_after=10):
        if len(X) != expected_rows or len(y) != expected_rows:
            observations.append({"input_rows": len(X), "optimizer_rows": None, "optimizer_target_rows": None, "row_status": "row_violation", "native_error_type": None, "downsample": -1})
            raise ValueError("E2E coefficient optimizer must receive every Train row")
        if on_start is not None:
            on_start(inspect.currentframe().f_back)
        completed = False
        error_type = None
        try:
            result = original(self, env, tree, coeffs0, X, y, downsample=-1, stop_after=stop_after)
            completed = True
        except Exception as exc:
            error_type = type(exc).__name__
            raise
        finally:
            has_X, has_y = hasattr(self, 'X'), hasattr(self, 'y')
            rows = len(self.X) if has_X else None
            targets = len(self.y) if has_y else None
            not_started = not completed and not has_X and not has_y
            valid = has_X and has_y and rows == expected_rows and targets == expected_rows
            status = 'not_started' if not_started else ('full_train' if valid else 'row_violation')
            observations.append({'input_rows': len(X), 'optimizer_rows': rows,
                                 'optimizer_target_rows': targets, 'downsample': -1,
                                 'row_status': status, 'native_error_type': error_type})
            if status == 'row_violation':
                raise ValueError('E2E effective optimizer tensors do not contain all Train rows')
        if on_complete is not None and result is not None:
            on_complete(result)
        return result

    refiner_class.go = go
    try:
        yield
    finally:
        refiner_class.go = original


@contextmanager
def refinement_best_tracking(module):
    """Correct pinned native best-value bookkeeping inside an isolated worker only."""
    import hashlib
    from pathlib import Path
    expected = "070abf1b238d52dce25c913ca628168021da9e52346e926098e31e964e13f9a4"
    if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
        raise ValueError("Unreviewed E2E refinement source; best-value patch not applied")
    original = module.TimedFun
    calls = []

    class BestTimedFun(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            calls.append(self)

        def fun(self, x, *args):
            previous_x = None if self.best_x is None else np.array(self.best_x, copy=True)
            previous_value = self.best_fun_value
            value = super().fun(x, *args)  # Native clock, objective and history are unchanged.
            if np.isfinite(value) and (previous_x is None or value < previous_value):
                self.best_fun_value = value
                self.best_x = np.array(x, copy=True)
            else:
                self.best_fun_value, self.best_x = previous_value, previous_x
            return value

    module.TimedFun = BestTimedFun
    try:
        yield calls
    finally:
        module.TimedFun = original


def generate_all_bags(model, inputs, batch_size, observations):
    """Preserve bag order and every output; sampling RNG ordering depends on batch size."""
    outputs = []
    for start in range(0, len(inputs), batch_size):
        chunk = inputs[start:start + batch_size]
        result = model(chunk)
        if len(result) != len(chunk):
            raise ValueError("E2E must return an output list for every supplied bag")
        outputs.extend(result)
        observations.append({"first_bag": start, "bags": len(chunk),
                             "rows": sum(len(bag) for bag in chunk), "candidate_count": sum(map(len, result))})
    return outputs


def save_e2e_checkpoint(context, result):
    try:
        if context.checkpoint(result) is False:
            return False, "Snapshot exceeded the progress size limit; previous complete evidence kept"
    except OSError as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return True, None


def discover(request, context):
    prepared, template = validated_request(request, context, validate_request)
    if template is not None:
        from .e2e_template import discover_known_affine
        proposed, plan = template
        return discover_known_affine(request, context, proposed, plan, prepared)
    return _run(request, context, prepared)


def _run(request, context, prepared):
    if context.assets_dir is None:
        raise ValueError("E2E requires verified local assets; run explicit asset setup first")
    with torch_thread_scope(request.options):
        return _discover(request, context, prepared)


def _discover(request, context, prepared):
    options, seconds, feature_indices, compiled, budget = prepared
    coordinate_context, source_costs, output_cost, slot_max_nodes, checked_leaves = budget
    from sklearn.preprocessing import StandardScaler

    native_X = request.X[:, feature_indices]
    scaler = StandardScaler().fit(native_X)
    normalization_nodes, allowed_leaves = normalization_scope(request, feature_indices, scaler.mean_, scaler.scale_)
    if checked_leaves is not None and checked_leaves != allowed_leaves:
        raise ValueError("E2E native scaler disagrees with preflight about admissible normalized input leaves")
    checkpoint = context.assets_dir / "model1.pt"
    if digest(checkpoint) != MODEL_SHA256:
        raise ValueError("E2E requires the exact reviewed official model1.pt checkpoint")

    import torch
    from symbolicregression.model import SymbolicTransformerRegressor
    from symbolicregression.model import utils_wrapper as refinement_module
    BFGSRefinement = refinement_module.BFGSRefinement

    torch.manual_seed(request.seed)
    np.random.seed(request.seed)
    random.seed(request.seed)
    start = time.monotonic()
    # Official release is a whole-model pickle, never load arbitrary user checkpoints.
    model = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.to("cpu").eval()
    model.device = torch.device("cpu")
    model.env.params.cpu = True
    if model.env.params.max_input_dimension != 10 or model.env.params.max_output_dimension != 1:
        raise ValueError("Unexpected E2E checkpoint dimensions")
    model.beam_type = "sampling"
    model.beam_size = options["beam_size"]
    model.max_generated_output_len = options["max_generated_output_len"]
    from ..coordinates import source_complexity
    from .e2e_prefix import PrefixMask
    from .operator_mask import OperatorMask
    from .operator_mask import metadata as mask_metadata

    native_variables = [request.variables[i] for i in feature_indices]
    variable_mask = VariableTokenMask(model.env.equation_word2id, native_variables, allowed_leaves)
    if not getattr(model.decoder, "symbolic_operator_mask_supported", False):
        raise ValueError("E2E runtime lacks the reviewed decoder-mask hook; rebuild the pinned profile")
    if getattr(model.decoder, "symbolic_prefix_mask_version", None) != 2:
        raise ValueError("E2E requires pinned decoder prefix hook v2; rebuild the e2e runtime image")
    max_nodes = request.limits.get("max_nodes")
    native_variable_costs = {f"x_{i}": source_costs[v["id"]] + cost
                             for i, (v, cost) in enumerate(zip(native_variables, normalization_nodes, strict=True))}
    local_variable_costs = {f"x_{i}": 1 + cost for i, cost in enumerate(normalization_nodes)}
    prefix_mask = PrefixMask(model.env, max_nodes, local_max_nodes=slot_max_nodes, variable_costs=native_variable_costs,
                             local_variable_costs=local_variable_costs, output_cost=output_cost,
                             supported_operators=BINARY | set(UNARY) | {"inv", "pow2", "pow3"})
    operator_mask = None
    if request.options.get("operator_mask", True):
        mapping = {**{op: op for op in BINARY}, **UNARY, "inv": "div", "pow2": "pow_int", "pow3": "pow_int"}
        operator_mask = OperatorMask(
            model.env.equation_word2id,
            [op for op, arity in model.env.equation_encoder.all_operators.items() if arity > 0],
            mapping,
            request.operators,
        )

    def decoder_mask(prefixes, logits, remaining=None):
        if operator_mask is not None:
            logits = operator_mask(prefixes, logits, remaining)
        logits = variable_mask(prefixes, logits, remaining)
        return prefix_mask(prefixes, logits, remaining)

    model.decoder.symbolic_operator_mask = decoder_mask

    load_seconds = time.monotonic() - start
    scaled = scaler.transform(native_X)
    generation_calls, refinement_calls, generation_batches, optimizer_calls = [], [], [], []

    class ObservedGeneration:
        # Preserve native bags; bound simultaneous generation without dropping any bag.
        def __getattr__(self, name):
            return getattr(model, name)

        def __call__(self, inputs):
            sizes = [len(bag) for bag in inputs]
            generation_calls.append(
                {
                    "bags": len(sizes),
                    "rows": sum(sizes),
                    "minimum_bag_rows": min(sizes, default=0),
                    "maximum_bag_rows": max(sizes, default=0),
                }
            )
            if sum(sizes) != len(request.X):
                raise ValueError("E2E native generation did not receive all Train rows")
            return generate_all_bags(model, inputs, options["generation_batch_size"], generation_batches)

    fitted = SymbolicTransformerRegressor(
        model=ObservedGeneration(),
        max_input_points=options["max_input_points"],
        max_number_bags=-1,
        n_trees_to_refine=options["n_trees_to_refine"],
        stop_refinement_after=seconds,
        rescale=False,
    )
    native_refine = fitted.refine

    def export_native(tree, prefix, refinement_type):
        equation = None
        try:
            equation = export_candidate(prefix, native_variables, scaler.mean_, scaler.scale_)
            public_nodes = source_complexity(equation, coordinate_context, residual=slot_max_nodes is not None)
            if max_nodes is not None and public_nodes > max_nodes:
                raise RuntimeError("E2E generated expression violated its source-coordinate search budget")
            if slot_max_nodes is not None and inspect_equation(equation, request.variables)["n_nodes"] > slot_max_nodes:
                raise RuntimeError("E2E generated expression violated its working slot search budget")
            oracle = model.env.simplifier.tree_to_numexpr_fn(tree)
            candidate = checked_candidate(
                "e2e", 0, equation, request,
                lambda X: np.asarray(oracle(scaler.transform(X[:, feature_indices])))[:, 0],
            )
            candidate.native_check.update(refinement_type=refinement_type, source_n_nodes=public_nodes)
            if compiled is not None:
                candidate.native_check["response_fit_applied"] = False
            return candidate
        except (ValueError, TypeError, OverflowError) as exc:
            return exc if isinstance(exc, ExportError) else ExportError(str(exc), stage="equation_construction", equation=equation)

    checkpoint_error = None

    def measured_work():
        rows = [call["optimizer_rows"] for call in optimizer_calls if call["optimizer_rows"] is not None]
        return {
            "generated_bags": sum(call["bags"] for call in generation_batches),
            "generation_batches": len(generation_batches),
            "optimizer_calls": len(optimizer_calls),
            "optimizer_observed_rows_min": min(rows, default=None),
            "optimizer_observed_rows_max": max(rows, default=None),
            "scope": "Completed native generation batches and observed BFGS calls, excluding the separate response fit",
        }

    def save_checkpoint(candidates, summary):
        nonlocal checkpoint_error
        saved, error = save_e2e_checkpoint(context, DiscoveryResult(candidates, "partial", {
            "native_output_context": native_input_context(request, native_variables, request.target,
                normalization={"X_mean": scaler.mean_.tolist(), "X_scale": scaler.scale_.tolist(), "fit_role": "Train only"}),
            "native_probe_tables": getattr(request, "_native_probe_tables", {}),
            "source_revision": SOURCE_REVISION, "native_execution_status": "running",
            "input_rows": len(request.X), "native_work": measured_work(),
            "constraint_support": capabilities()["constraints"], **summary,
        }))
        if error:
            checkpoint_error = error
        return saved

    progress_candidates, progress_outputs, export_cache = [], [], {}
    counts = {"NoRef": 0, "BFGS": 0}
    last_native_save, saved_count, saved_output_count, native_checkpoint_seconds = -math.inf, 0, 0, 0.0
    saved_bfgs = progress_disabled = False
    observe_native = context.checkpoint is not None and request.options.get("rational_domain_admission") is None
    if observe_native:
        try:
            source = inspect.getsourcefile(native_refine)
            observe_native = source is not None and digest(source) == NATIVE_WRAPPER_SHA256
        except OSError:
            observe_native = False
        if not observe_native:
            checkpoint_error = "Unreviewed E2E refinement source; intermediate native snapshots unavailable"

    def checkpoint_native(completed, kind):
        nonlocal last_native_save, saved_count, saved_output_count, saved_bfgs, progress_disabled
        if progress_disabled:
            return
        for tree in completed:
            counts[kind] += 1
            prefix = tree.prefix()
            exported = export_native(tree, prefix, kind)
            export_cache[id(tree), prefix, kind] = exported
            original = {"native_rank": len(progress_outputs), "prefix": prefix,
                        "tree": _native_tree_record(tree), "refinement_type": kind}
            semantics = {"basis": "pinned E2E prefix operator mapping with frozen Train scaler",
                         "normalization_ref": "native_output_context.normalization"}
            if not isinstance(exported, Exception):
                candidate = replace(exported, candidate_id=f"e2e/{request.seed}/completed/{len(progress_candidates)}")
                progress_candidates.append(candidate)
                output = native_output("e2e", len(progress_outputs), request, original, candidate=candidate, semantics=semantics)
            else:
                output = native_output("e2e", len(progress_outputs), request, original, error=exported, semantics=semantics)
            progress_outputs.append(output)
        now = time.monotonic()
        has_bfgs = kind == "BFGS" and len(progress_candidates) > saved_count
        if ((len(progress_candidates) == saved_count and len(progress_outputs) == saved_output_count)
                or (now - last_native_save < 5 and (saved_bfgs or not has_bfgs))):
            return
        saved = save_checkpoint(list(progress_candidates), {
            "checkpoint_stage": "native_refinement",
            "native_outputs": progress_outputs,
            "native_candidates": sum(counts.values()),
            "native_refinement_counts": dict(counts),
            "refinement_attempts_completed": len(optimizer_calls),
            "candidate_order": "completion order; final native R2 ranking pending",
            "native_effective_rows": len(request.X),
        })
        if saved is True:
            saved_output_count = len(progress_outputs)
        last_native_save = now
        if saved is False:
            progress_disabled = True
        elif saved:
            saved_count = len(progress_candidates)
            saved_bfgs = saved_bfgs or has_bfgs

    def observe_completed(completed, kind):
        nonlocal progress_disabled, checkpoint_error, native_checkpoint_seconds
        started = time.monotonic()
        try:
            checkpoint_native(completed, kind)
        except Exception as exc:
            # Native catches errors from go() as failed refinement. Keep checkpoint
            # errors outside that decision and let terminal export use its own checks.
            checkpoint_error = f"{type(exc).__name__}: {exc}"
            progress_disabled = True
        finally:
            native_checkpoint_seconds += time.monotonic() - started

    def before_refinement(caller):
        nonlocal progress_disabled, checkpoint_error
        if counts["NoRef"] or progress_disabled:
            return
        # The pinned caller has finished native skeleton deduplication here.
        # Read those exact objects without replaying selection or ranking.
        completed = caller.f_locals.get("candidates")
        if caller.f_code is not native_refine.__func__.__code__ or not isinstance(completed, list):
            checkpoint_error = "E2E BFGS caller differs from reviewed native refinement"
            progress_disabled = True
            return
        observe_completed((item["predicted_tree"] for item in completed), "NoRef")

    def observed_refine(X, y, trees, *args, **kwargs):
        refinement_calls.append({"input_rows": len(X), "target_rows": len(y), "proposed_trees": len(trees)})
        if len(X) != len(request.X) or len(y) != len(request.y):
            raise ValueError("E2E native refinement did not receive all Train rows")
        return native_refine(X, y, trees, *args, **kwargs)

    fitted.refine = observed_refine
    start = time.monotonic()
    on_complete = (lambda tree: observe_completed((tree,), "BFGS")) if observe_native else None
    with (full_data_refinement(BFGSRefinement, len(request.X), optimizer_calls,
                              on_start=before_refinement if observe_native else None, on_complete=on_complete),
          refinement_best_tracking(refinement_module) as best_calls):
        fitted.fit(scaled.copy(), request.y.copy().reshape(-1, 1))
    if any(row["row_status"] == "row_violation" for row in optimizer_calls):
        raise ValueError("E2E coefficient refinement silently changed Train rows")
    fit_seconds = time.monotonic() - start
    if fitted.top_k_features != [list(range(len(feature_indices)))]:
        raise ValueError("E2E unexpectedly selected/reordered input features")
    returned_states = [{"native_rank": rank, "prefix": item["predicted_tree"].prefix(),
                        "tree": _native_tree_record(item["predicted_tree"]), "refinement_type": item["refinement_type"]}
                       for rank, item in enumerate(fitted.tree.get(0) or [])]
    write_json(context.work_dir / "e2e_native.json", {
        "stage": "native_return_before_export", "candidates": returned_states,
        "X_mean": scaler.mean_.tolist(), "X_scale": scaler.scale_.tolist(),
        "X_variables": [v["id"] for v in native_variables],
    })
    candidates, rejected, records, native_outputs = [], [], [], []
    for rank, native in enumerate(fitted.tree.get(0) or []):
        tree = native["predicted_tree"]
        kind = native["refinement_type"]
        prefix = tree.prefix()
        original = {"native_rank": rank, "prefix": prefix, "tree": _native_tree_record(tree), "refinement_type": kind}
        records.append(original)
        exported = export_cache.get((id(tree), prefix, kind))
        if exported is None:
            exported = export_native(tree, prefix, kind)
        semantics = {"basis": "pinned E2E prefix operator mapping with frozen Train scaler",
                     "normalization_ref": "native_output_context.normalization"}
        if isinstance(exported, Exception):
            output = native_output("e2e", rank, request, original, error=exported, semantics=semantics)
            rejected.append(rejected_export(output, native_rank=rank))
        else:
            candidate = replace(exported, candidate_id=f"e2e/{request.seed}/{rank}")
            candidates.append(candidate)
            output = native_output("e2e", rank, request, original, candidate=candidate, semantics=semantics)
        native_outputs.append(output)
    native_points = {candidate.candidate_id: deepcopy(candidate.equation) for candidate in candidates}
    native_portable = None
    from .e2e_response import fit_responses
    response = None
    if compiled is not None:
        native_portable = write_json(context.work_dir / "e2e_original_candidates.json", [asdict(c) for c in candidates])
        # Explicit admission applies to every returned candidate. Native originals
        # remain archived, never an unproved fallback around the opt-in policy.
        originals = [] if request.options.get("rational_domain_admission") is not None else candidates
        last_snapshot, saved_variant = -math.inf, False

        def checkpoint_response(accepted, evaluations):
            nonlocal last_snapshot, saved_variant
            now = time.monotonic()
            if not (originals or accepted) or (now - last_snapshot < 5 and (saved_variant or not accepted)):
                return
            execution = {"evaluated": True if evaluations else None, "count": evaluations,
                         "unit": "coefficient constraint callback evaluations through this checkpoint"}
            summary = {
                "native_candidates": len(records), "native_outputs": native_outputs,
                "checkpoint_stage": "response_fit" if accepted else "native_export",
                "response_fit": {"supplied": len(candidates), "accepted": len(accepted), "complete": False,
                    "execution": execution},
                "constraint_activity": {"required_responses": execution},
            }
            saved = save_checkpoint([*originals, *accepted], summary)
            if saved is not None:
                saved_variant = saved_variant or bool(accepted) or saved is False
            last_snapshot = now

        on_accepted = checkpoint_response if context.checkpoint is not None else None
        if on_accepted is not None:
            on_accepted([], 0)
        derived, response = fit_responses(candidates, request, context, compiled, on_accepted=on_accepted)
        candidates = originals + derived
    executable_ids = {candidate.candidate_id for candidate in candidates}
    archive_native_outputs(native_outputs, native_points, executable_ids,
        stage="explicit_response_admission_policy",
        reason="Original native point retained as mathematical evidence; explicit response/domain policy admits derived fits only")
    ledger = write_json(
        context.work_dir / "e2e_native.json",
        {
            "candidates": records,
            "X_mean": scaler.mean_.tolist(),
            "X_scale": scaler.scale_.tolist(),
            "X_variables": [v["id"] for v in native_variables],
            "native_predictor": "pinned env.simplifier.tree_to_numexpr_fn; avoids upstream sklearn predict keyword bug",
        },
    )
    return DiscoveryResult(
        candidates,
        "partial" if response is not None and not response["complete"] else "ok" if candidates else "failed",
        {
            "source_revision": SOURCE_REVISION,
            "response_fit": response,
            "constraint_activity": {"required_responses": response["execution"]} if response is not None else {},
            "native_work": measured_work(),
            **({"checkpoint_error": checkpoint_error} if checkpoint_error else {}),
            "native_best_tracking": {
                "implementation": "pinned TimedFun finite-best correction; independent worker scope",
                "optimizer_calls": len(best_calls),
                "calls_with_finite_best": sum(call.best_x is not None for call in best_calls),
                "scope": "best objective value actually observed, not solver convergence; NoRef retained",
            },
            "operator_mask": {
                **mask_metadata(operator_mask),
                "score_semantics": "beam scores retain raw pretrained log-probability; prefix grammar/variable/size masks restrict sampling; operator restriction follows enabled flag; adapter does not export sampling log-probabilities",
            },
            "runtime_patch": "PyTorch2 EOS boolean mask; corrected finite best-value tracking; bounded bag batches alter sampling RNG ordering; BFGS uses full Train instead of prefix1024; scalar grammar and source AST budget restrict generation; pretrained weights unchanged",
            "code_license": "Apache-2.0",
            "model_license": "no separate weights license confirmed; official download only",
            "torch": torch.__version__,
            "scikit_learn": version("scikit-learn"),
            "sympytorch": version("sympytorch"),
            "numexpr": version("numexpr"),
            "model_sha256": MODEL_SHA256,
            "torch_threads": torch.get_num_threads(),
            "model_load_seconds": load_seconds,
            "native_fit_seconds": fit_seconds - native_checkpoint_seconds,
            "native_checkpoint_seconds": native_checkpoint_seconds,
            "native_candidates": len(records),
            "native_refinement_counts": {
                kind: sum(record["refinement_type"] == kind for record in records) for kind in ("NoRef", "BFGS")
            },
            "refinement_failures": (
                "Upstream suppresses individual BFGS failure reasons; zero BFGS outputs is not refinement success. "
                "Native NoRef candidates are retained independently."
            ),
            "rejected_exports": rejected,
            "native_outputs": native_outputs,
            "native_output_context": native_input_context(request, native_variables, request.target, normalization={"X_mean": scaler.mean_.tolist(), "X_scale": scaler.scale_.tolist(), "fit_role": "Train only"}),
            "native_probe_tables": getattr(request, "_native_probe_tables", {}),
            "input_rows": len(request.X),
            "native_effective_rows": len(request.X),
            "native_input_variables": [v["id"] for v in native_variables],
            "native_input_columns": [v["column"] for v in native_variables],
            "bags": sum(call["bags"] for call in generation_calls),
            "variable_mask": variable_mask.metadata(),
            "complexity_budget": {"max_nodes": max_nodes, "coordinate_scope": "source numerical expression AST",
                                  "variable_token_costs": native_variable_costs, "output_cost": output_cost,
                                  "slot_working_max_nodes": slot_max_nodes,
                                  "processed_rows": prefix_mask.rows, "masked_token_choices": prefix_mask.masked_choices,
                                  "scope": "generation grammar and source AST size; not physical dimensions or response constraints"},
            "native_row_usage": {"generation_calls": generation_calls, "generation_batches": generation_batches,
                                 "refinement_calls": refinement_calls, "optimizer_calls": optimizer_calls},
            "max_train_rows": request.options.get("max_train_rows", 1024),
            "effective_search_options": {
                **options,
                "refinement_seconds": seconds,
                "beam_type": "sampling",
                "max_number_bags": -1,
                "source_features": request.X.shape[1],
                "supplied_features": len(feature_indices),
            },
            "budget_semantics": "beam_size is native samples per bag plus greedy, not beam search width; all bags generated and all Train rows used for refinement; refinement_seconds is native per-tree refinement limit",
            "generation": "seeded native sampling plus greedy candidate; pretrained weights unchanged; batch-size changes can change RNG consumption and candidates",
            "transforms": "train-only StandardScaler; fixed original-coordinate mean/scale; no target scaling",
            "coefficient_policy": "native decimal slots free; integer/operator literals and normalization fixed",
            "constraint_support": capabilities()["constraints"],
        },
        {"native_candidates": ledger, **({"native_original_candidates": native_portable} if native_portable is not None else {})},
    )
