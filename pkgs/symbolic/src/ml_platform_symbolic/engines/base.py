from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..domains import expression_bounds, region_points
from ..expression_graph import expanded_equation
from ..expressions import evaluate, evaluate_native
from ..numerical_fidelity import compare_predictions, signal_scale


@dataclass
class DiscoveryRequest:
    X: np.ndarray
    y: np.ndarray
    row_ids: np.ndarray
    variables: list[dict]
    target: dict
    operators: list[str]
    limits: dict
    seed: int
    options: dict
    fixed_constants: dict = field(default_factory=dict)
    domain: dict | None = None
    equation_template: dict | None = None
    weights: np.ndarray | None = None
    input_geometry: dict | None = None


@dataclass
class DiscoveryContext:
    work_dir: Path
    device: str = "cpu"
    assets_dir: Path | None = None
    provenance: dict = field(default_factory=dict)
    checkpoint: Callable | None = None
    deadline: float | None = None
    constraint_plan: dict = field(default_factory=dict)
    _validation: tuple | None = field(default=None, init=False, repr=False)


def validated_request(request, context, validate):
    """Consume the lowering already checked for this subprocess request."""
    saved = getattr(context, "_validation", None)
    if saved is not None and saved[0] is request and saved[1] is validate:
        context._validation = None
        return saved[2]
    return validate(request, context)


@dataclass
class Candidate:
    candidate_id: str
    engine: str
    seed: int
    equation: dict
    native_check: dict


@dataclass
class DiscoveryResult:
    candidates: list[Candidate]
    status: str
    summary: dict
    native_artifacts: dict = field(default_factory=dict)


def _evidence_data(value):
    """Keep failed IEEE quantities data-only without silently losing their class."""
    if isinstance(value, np.ndarray):
        return _evidence_data(value.tolist())
    if isinstance(value, np.generic):
        return _evidence_data(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return {"value": None, "ieee_class": "nan" if np.isnan(value) else "+inf" if value > 0 else "-inf"}
    if isinstance(value, dict):
        return {key: _evidence_data(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_evidence_data(item) for item in value]
    return value


class ExportError(ValueError):
    """A rejected export, retaining the check that failed and its exact subject."""

    def __init__(self, reason, *, stage, equation=None, details=None):
        super().__init__(reason)
        self.stage = stage
        self.equation = deepcopy(equation)
        self.details = _evidence_data(details or {})


def native_output(engine, index, request, native, *, candidate=None, error=None,
                  equation=None, stage="equation_construction", semantics=None, formal_equation=None):
    """Freeze one returned native object independently of numerical admission."""
    output_id = f"{engine}/{request.seed}/{index}"
    from ..data import value_digest

    native = _evidence_data(native)
    item = {"native_output_id": output_id, "candidate_id": output_id,
            "native_snapshot_sha256": value_digest(native),
            "native": deepcopy(native)}
    if candidate is not None:
        item["candidate_id"] = candidate.candidate_id
        item["admission"] = {"status": "accepted", "stage": "common_candidate_validation",
                             "check": deepcopy(candidate.native_check)}
    else:
        item["admission"] = {"status": "rejected", "stage": getattr(error, "stage", stage),
                             "reason": str(error), "details": deepcopy(getattr(error, "details", {}))}
        item["numerical_availability"] = {"status": "unavailable", "stage": item["admission"]["stage"],
                                          "reason": str(error)}
        formal = formal_equation or getattr(error, "equation", None) or equation
        if formal is not None and semantics is not None:
            item["formal_equation"] = deepcopy(formal)
            checked = getattr(error, "equation", None) or equation
            if checked is not None and checked != formal:
                item["admission"]["checked_equation"] = deepcopy(checked)
    if semantics is not None:
        item["formal_semantics"] = {"interpretation": "formal real interpretation; not native Float equivalence",
                                    **deepcopy(semantics)}
    if candidate is None and "formal_equation" not in item:
        item["formal_unavailable_reason"] = (
            native.get("formal_unavailable_reason") or native.get("capture_unavailable_reason")
            or ("Native operator/wrapper/input-map semantics have not been reviewed" if semantics is None else
                "No complete mathematical syntax was exported: " + str(error)))
    return item


def rejected_export(output, **position):
    admission = output["admission"]
    return {**position, "native_output_id": output["native_output_id"],
            "stage": admission["stage"], "reason": admission["reason"]}


def archive_native_outputs(outputs, points, executable_ids, *, stage, reason):
    """Retain accepted original formulas when an explicit pool/policy omits them."""
    for output in outputs:
        identifier = output["candidate_id"]
        if output["admission"]["status"] != "accepted" or identifier in executable_ids:
            continue
        if identifier in points:
            output["formal_equation"] = deepcopy(points[identifier])
            output.setdefault("formal_semantics", {
                "interpretation": "formal real interpretation of the checked portable expression",
                "basis": "Saved accepted expression; finite native parity is not native real equivalence"})
            output["numerical_availability"] = {"status": "unavailable", "stage": stage, "reason": reason}
        elif "numerical_availability" not in output:
            output["numerical_availability"] = {"status": "unavailable", "stage": "native_output_archive",
                "reason": "Original native output is not among the returned execution candidates"}


def native_input_context(request, variables, target, **details):
    """One run-scoped map of actual native coordinates to the common problem."""
    return {"inputs": deepcopy(variables), "target": deepcopy(target),
            "coordinates": "native working inputs/target; explicit maps are retained below",
            "working_inputs": deepcopy(request.variables), "working_target": deepcopy(request.target),
            "working_check_domain": deepcopy(getattr(request, "domain", None)),
            "working_check_domain_coordinates": "common working inputs before native projection/normalization/slot maps",
            "working_check_stage": "structural IEEE eligibility and numerical admission, only when the recorded output stage reaches them",
            "configured_check_probes": deepcopy(request.limits.get("probes", [])),
            "template": deepcopy(getattr(request, "equation_template", None)),
            "fixed_constants": deepcopy(getattr(request, "fixed_constants", {})),
            **deepcopy(details)}


def _number_evidence(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    return {"values": [float(value) if np.isfinite(value) else None for value in values],
            "classes": ["nan" if np.isnan(value) else "-inf" if np.isneginf(value) else
                        "+inf" if np.isposinf(value) else "-zero" if value == 0 and np.signbit(value)
                        else "finite" for value in values]}


def _probe_table(request, X, points):
    from ..data import value_digest

    row_ids = getattr(request, "row_ids", None)
    table = {"X": np.asarray(X, dtype=float).tolist(),
             "variables": [variable["id"] for variable in request.variables],
             "train_row_ids": [str(row_ids[i]) for i in points] if row_ids is not None else None,
             "train_row_positions": list(map(int, points)),
             "generated_start": len(points), "seed": request.seed,
             "generated_policy": "region_points: declared domain/interior/boundary/configured probes",
             "domain": deepcopy(getattr(request, "domain", None)), "configured_probes": deepcopy(request.limits.get("probes", []))}
    identity = value_digest(table)
    if not hasattr(request, "_native_probe_tables"):
        request._native_probe_tables = {}
    request._native_probe_tables.setdefault(identity, table)
    return identity


def _parity_inputs(request, *, need_scale):
    domain = getattr(request, "domain", None)
    probes = request.limits.get("probes", [])
    arrays = (request.X, request.y, getattr(request, "row_ids", None))
    scope = (request.seed, request.variables, domain, probes)
    # Probe providers on extension domains can evaluate caller code. Share only
    # built-in cohorts over owned, read-only arrays from the frozen request.
    builtin = domain is None or domain["kind"] in {"box", "affine", "observed"} or (
        domain["kind"] == "pullback" and domain["source_domain"]["kind"] in {"box", "affine", "observed"}
    )
    frozen = getattr(request, "_frozen_inputs", None)
    reusable = builtin and frozen is not None and all(
        a is b and not a.flags.writeable for a, b in zip(arrays, frozen, strict=True)
    )
    cached = getattr(request, "_parity_inputs", None)
    if (reusable and cached is not None and all(a is b for a, b in zip(cached[0], arrays, strict=True))
            and cached[1] == scope):
        evidence = cached[2]
    else:
        points = np.random.default_rng(request.seed).permutation(len(request.X))[:64]
        extra = region_points(request.X, request.variables, request.seed, domain, probes, observed_train=True)
        X = np.vstack([request.X[points], extra])
        evidence = [X, len(points), _probe_table(request, X, points), None]
        if reusable:
            request._parity_inputs = (arrays, deepcopy(scope), evidence)
    if need_scale and evidence[3] is None:
        evidence[3] = signal_scale(request.y)
    return evidence


def _check_ieee_compositions(equation, variables, *, nested_ieee_powers=None):
    """Identify the narrow nested-denominator case eligible for raw parity."""

    equation = expanded_equation(equation)
    needs_raw_parity = False

    def reviewed_arithmetic(node):
        args = node.get("args", [])
        op = node.get("op")
        if op == "pow_int":
            return args[1].get("const") in nested_ieee_powers and reviewed_arithmetic(args[0])
        return op in {None, "add", "sub", "mul", "div"} and all(map(reviewed_arithmetic, args))

    def visit(node):
        nonlocal needs_raw_parity
        children = node.get("args", [])
        risks = [visit(child) for child in children]
        op = node.get("op")
        if op in {"exp", "tanh", "atan"} and any(risks):
            raise ValueError(
                "Unsupported IEEE-to-finite composition: domain bounds do not exclude an inner singularity"
            )
        if op in {"pow", "pow_int", "rootn"} and risks[0]:
            low, high = expression_bounds(children[1], equation["parameters"], variables)
            if low <= 0:
                raise ValueError("Unsupported IEEE-to-finite power of an undefined inner expression")
        if op in {"pow", "pow_int", "rootn"}:
            exponent_low, _ = expression_bounds(children[1], equation["parameters"], variables)
            base_low, base_high = expression_bounds(children[0], equation["parameters"], variables)
            bounds = expression_bounds(node, equation["parameters"], variables)
            return any(risks) or (exponent_low < 0 and base_low <= 0 <= base_high) or not all(np.isfinite(bounds))
        if op == "div":
            if risks[1]:
                if nested_ieee_powers is None:
                    raise ValueError("Unsupported nested reciprocal IEEE semantics")
                needs_raw_parity = True
            low, high = expression_bounds(children[1], equation["parameters"], variables)
            bounds = expression_bounds(node, equation["parameters"], variables)
            return any(risks) or low <= 0 <= high or not all(np.isfinite(bounds))
        if op in {"add", "sub", "mul", "sinh", "cosh"}:
            return any(risks) or not all(np.isfinite(expression_bounds(node, equation["parameters"], variables)))
        if op == "log":
            low, high = expression_bounds(children[0], equation["parameters"], variables)
            return any(risks) or low <= 0 <= high
        if op == "exp":
            _, high = expression_bounds(children[0], equation["parameters"], variables)
            return any(risks) or high > np.log(np.finfo(float).max)
        if op == "atanh":
            low, high = expression_bounds(children[0], equation["parameters"], variables)
            return any(risks) or low <= -1 <= high or low <= 1 <= high
        return any(risks)

    visit(equation["ast"])
    if needs_raw_parity and not reviewed_arithmetic(equation["ast"]):
        raise ValueError("Unsupported nested reciprocal IEEE semantics outside reviewed arithmetic")
    return needs_raw_parity


def _require_parity(native, portable, scale, *, signed_zero=False):
    check = compare_predictions(native, portable, scale=scale)
    if not check["passed"]:
        if check["resolution_limited"]:
            raise ExportError("Float64 precision cannot resolve the requested native/export signal tolerance",
                              stage="native_portable_parity", details={"check": check})
        raise ExportError("Native/export predictions do not agree on signal-scaled numerical/IEEE boundaries",
                          stage="native_portable_parity", details={"check": check})
    if signed_zero:
        zero_signs_match = all(np.array_equal(
            (native == 0) & (np.signbit(native) == negative),
            (portable == 0) & (np.signbit(portable) == negative),
        ) for negative in (False, True))
        if not zero_signs_match:
            raise ExportError("Native/export raw predictions do not agree on signed-zero masks",
                              stage="native_portable_parity", details={"check": check})
        check["signed_zero_masks_match"] = True
    return check


def _checked_candidate(
    engine, index, equation, request, native_predict, *, native_ieee=True, parity_scale=None,
    nested_ieee_predict=None, nested_ieee_powers=(),
):
    domain = getattr(request, "domain", None)
    use_raw = False
    if native_ieee and equation.get("arithmetic", "strict_real") == "strict_real":
        from ..domains import domain_variables

        try:
            use_raw = _check_ieee_compositions(
                equation, domain_variables(request.variables, domain),
                nested_ieee_powers=nested_ieee_powers if nested_ieee_predict is not None else None,
            )
        except ValueError as error:
            raise ExportError(str(error), stage="ieee_composition_eligibility", equation=equation,
                              details={"scope": "Conservative structural numerical admission check; not a real-algebraic refutation"}) from error
    if use_raw:
        equation = {**equation, "schema_version": 3, "arithmetic": "numpy_ieee"}
    cohort, n_train_points, probe_table_id, default_scale = _parity_inputs(request, need_scale=parity_scale is None)
    X = cohort.copy()
    scale = default_scale if parity_scale is None else float(parity_scale)
    if not np.isfinite(scale) or scale < 0:
        raise ValueError("Native/export numerical comparison scale must be nonnegative and finite")
    strict = evaluate(equation, X, request.variables)
    valid = np.isfinite(strict)
    if use_raw and not valid.any():
        raise ValueError("Nested reciprocal export has no common-valid parity probe")
    predict = nested_ieee_predict if use_raw else lambda rows, _valid, _scale: native_predict(rows)

    def prediction(rows, mask, indices):
        try:
            return np.broadcast_to(np.asarray(predict(rows, mask, scale), dtype=float), (len(rows),))
        except ExportError as error:
            error.details.update(probe_table_id=probe_table_id, batch_row_indices=list(map(int, indices)))
            raise

    native = prediction(X, valid, range(len(X)))
    portable = evaluate_native(equation, X, request.variables)

    def parity(left, right, indices, *, signed_zero=False):
        try:
            return _require_parity(left, right, scale, signed_zero=signed_zero)
        except ExportError as error:
            error.details.update(probe_table_id=probe_table_id, row_indices=list(map(int, indices)),
                                 native=_number_evidence(left), portable=_number_evidence(right),
                                 strict_valid=valid[np.asarray(indices, dtype=int)].tolist())
            raise

    check = parity(native, portable, range(len(X)), signed_zero=use_raw)
    if use_raw:
        parity(prediction(X[::-1], valid[::-1], range(len(X) - 1, -1, -1))[::-1], portable, range(len(X)), signed_zero=True)
        # Separate every probed invalid row and one valid control row. The raw
        # path is only used for pointwise operators, and these checks catch a
        # batch-wide invalidity policy or finite revival that depends on neighbors.
        singleton = [*np.flatnonzero(~valid), np.flatnonzero(valid)[0]]
        solo = np.asarray([prediction(X[i:i + 1], valid[i:i + 1], [i])[0] for i in singleton])
        parity(solo, portable[singleton], singleton, signed_zero=True)
        check.update(raw_reversed_batch_checked=True, raw_singleton_points=len(singleton),
                     raw_finite_common_invalid_points=int((np.isfinite(native) & ~valid).sum()))
    check.update(
        {
            "probe_table_id": probe_table_id,
            "train_points": n_train_points,
            "boundary_and_configured_points": len(cohort) - n_train_points,
            "scope": "train plus independent declared-domain/interior/boundary/configured probes; no global equivalence proof",
            "division_policy": (
                "explicit NumPy IEEE raw parity; common prediction separately masks invalid real intermediates"
                if equation.get("arithmetic") == "numpy_ieee"
                else "strict real; invalid intermediates propagate; checks respect declared input domain"
            )
            if native_ieee
            else "common evaluator oracle",
        }
    )
    check.update(
        domain_probe_policy=domain.get("kind") if domain else "declared box/probe policy",
        arithmetic=equation.get("arithmetic", "strict_real"),
        comparison_semantics="declared native arithmetic, including signed Inf/NaN masks",
        common_prediction_semantics="finite real-domain projection; invalid intermediate rows retained separately",
        common_real_domain_valid_points=int(valid.sum()),
    )
    if any(parameter.get("unit") is None for parameter in equation["parameters"].values()):
        from ..parameters import complete_coefficient_units

        equation, evidence = complete_coefficient_units(equation, request.variables, request.target)
        check["coefficient_unit_inference"] = evidence
        if evidence["status"] == "inconsistent":
            raise ExportError("Exported equation has inconsistent structural coefficient dimensions",
                              stage="common_coefficient_unit_validation", equation=equation,
                              details={"coefficient_unit_inference": evidence, "check": check})
    return Candidate(f"{engine}/{request.seed}/{index}", engine, request.seed, equation, check)


def checked_candidate(engine, index, equation, request, native_predict, **options):
    try:
        return _checked_candidate(engine, index, equation, request, native_predict, **options)
    except ExportError as error:
        if error.equation is None:
            error.equation = deepcopy(equation)
        raise
    except (ValueError, TypeError, OverflowError) as error:
        raise ExportError(str(error), stage="common_candidate_validation", equation=equation) from error


def validate_options(options, allowed):
    unknown = set(options) - set(allowed)
    if unknown:
        raise ValueError(f"Unsupported native options: {sorted(unknown)}; allowed: {sorted(allowed)}")


def effective_input_variables(job, capabilities):
    """Resolve the declared native projection without changing the common schema."""
    allowed = job["limits"].get("allowed_variables")
    return [v for v in job.get("variables", [])
            if allowed is None or not capabilities.get("input_projection") or v["id"] in allowed]


def native_input_indices(request, context=None):
    """Select native columns only; common coordinates, domain and IDs remain full."""
    ids = [v["id"] for v in request.variables]
    allowed = request.limits.get("allowed_variables")
    if allowed is not None and (not isinstance(allowed, list) or any(v not in ids for v in allowed)):
        raise ValueError("allowed_variables must contain existing variable IDs")
    geometry = context.provenance.get("input_geometry") if context is not None else None
    if allowed is not None and geometry and geometry.get("map"):
        from ..coordinates import mapped_allowed_variables

        source_allowed = request.limits.get("source_allowed_variables")
        if source_allowed is None or mapped_allowed_variables(source_allowed, geometry, request.variables) != allowed:
            raise NotImplementedError("Source variable restrictions with mapped inputs require a resolved working-axis projection")
    indices = [i for i, name in enumerate(ids) if allowed is None or name in allowed]
    if not indices:
        raise NotImplementedError("This native search needs at least one allowed input; constant-only search is unsupported")
    if len(indices) != len(ids) and request.equation_template is not None:
        raise NotImplementedError("Input-subset search with an equation template is unsupported")
    return indices
