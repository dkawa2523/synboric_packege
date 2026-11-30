from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..domains import expression_bounds, region_points
from ..expression_graph import expanded_equation
from ..expressions import evaluate, evaluate_native, inspect_equation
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
    _probe_tables: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self):
        if "equation_template" in self.limits:
            raise ValueError("Declare the adapter equation template in DiscoveryRequest.equation_template")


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
    equation: dict
    native_check: dict
    origin: str = "native"
    parent: dict | None = None
    fit: dict = field(default_factory=dict)
    coefficient_unit_inference: dict | None = None
    domain_certificate: dict | None = None
    details: dict = field(default_factory=dict)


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


def native_output(index, request, native, *, candidate=None, error=None,
                  equation=None, stage="equation_construction", semantics=None, formal_equation=None):
    """Freeze one returned native object independently of numerical admission."""
    output_id = str(index)
    from ..data import value_digest

    native = _evidence_data(native)
    item = {"native_output_id": output_id, "candidate_id": output_id,
            "native_snapshot_sha256": value_digest(native),
            "working_schema_sha256": value_digest({"variables": request.variables, "target": request.target}),
            "native": deepcopy(native)}
    if candidate is not None:
        item["candidate_id"] = candidate.candidate_id
        item["admission"] = {"status": "accepted", "stage": "common_candidate_validation",
                             "origin": candidate.origin,
                             "check": deepcopy(candidate.native_check),
                             "checked_equation": deepcopy(candidate.equation)}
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


def _probe_ids(candidates, outputs):
    from ..profile_evidence import _native_probe_table_ids

    candidate_tables = {candidate.native_check.get("probe_table_id") for candidate in candidates}
    if None in candidate_tables:
        raise ValueError("Candidate has no probe table reference")
    return (candidate_tables
            | set().union(*(_native_probe_table_ids(output) for output in outputs)))


def _validate_check(check, origin, equation_sha256, table):
    if (check.get("passed") is not True or check.get("equation_sha256") != equation_sha256
            or not isinstance(check.get("reference"), str) or not check["reference"]):
        raise ValueError("Candidate has no accepted numerical evidence for its exact equation state")
    count = len(table["X"])
    mask = check.get("real_valid", [])
    if len(mask) != count or any(type(valid) is not bool for valid in mask):
        raise ValueError("Candidate validity evidence differs from the probe table")
    reference = check.get("reference_predictions")
    if origin == "native" or reference is not None:
        if (not isinstance(reference, dict) or len(reference["values"]) != count
                or len(reference["classes"]) != count):
            raise ValueError("Candidate reference predictions differ from the probe table")


def constraint_activity(measurement, count, *, unit, stage, source):
    """Describe observed work, including what a zero can establish."""
    if measurement not in ("direct", "finite_witness", "unknown"):
        raise ValueError("Unknown constraint activity measurement")
    if stage not in ("generation", "search_fitness", "coefficient_optimization", "search"):
        raise ValueError("Constraint activity requires an actual search stage")
    if any(not isinstance(value, str) or not value.strip() for value in (unit, source)):
        raise ValueError("Constraint activity requires its unit and measurement source")
    if measurement == "unknown":
        if count is not None:
            raise ValueError("Unknown constraint activity cannot have an observed count")
        evaluated = None
    else:
        if type(count) is not int or count < 0:
            raise ValueError("Measured constraint activity requires a nonnegative integer count")
        evaluated = count > 0
        if measurement == "finite_witness" and count == 0:
            evaluated = None
    return {"measurement": measurement, "count": count, "unit": unit, "stage": stage,
            "source": source, "evaluated": evaluated}


def validate_constraint_activity(activity, *, native_execution_status=None):
    if not isinstance(activity, dict):
        raise ValueError("Constraint activity must map each requirement to its measured work")
    for requirement, observed in activity.items():
        if (not isinstance(requirement, str) or not requirement.strip() or not isinstance(observed, dict)
                or not {"measurement", "count", "unit", "stage", "source", "evaluated"} <= observed.keys()):
            raise ValueError("Incomplete constraint activity evidence")
        fact = constraint_activity(observed["measurement"], observed["count"], unit=observed["unit"],
                                   stage=observed["stage"], source=observed["source"])
        if observed["evaluated"] is not fact["evaluated"]:
            raise ValueError("Constraint activity evaluated flag contradicts its measurement and count")
        if native_execution_status == "not_started" and fact["evaluated"] is True:
            raise ValueError("A trial that never started cannot report observed constraint activity")


def validate_result_evidence(candidates, summary, variables):
    """Check the same saved evidence on completion, recovery and Study import."""
    from ..data import value_digest

    validate_constraint_activity(summary.get("constraint_activity", {}),
                                 native_execution_status=summary.get("native_execution_status"))
    outputs = summary.get("native_outputs", [])
    tables = summary["native_probe_tables"]
    if _probe_ids(candidates, outputs) - tables.keys():
        raise ValueError("Candidate evidence is missing a referenced probe table")
    if any(value_digest(table) != identity for identity, table in tables.items()):
        raise ValueError("Candidate probe table checksum mismatch")
    identifiers = [candidate.candidate_id for candidate in candidates]
    output_ids = [output["native_output_id"] for output in outputs]
    for ids in (identifiers, output_ids):
        if any(not isinstance(identifier, str) or not identifier.strip() for identifier in ids) or len(ids) != len(set(ids)):
            raise ValueError("Duplicate or empty trial-local candidate/output identity")
    original_states = {}
    if outputs:
        native_context = summary.get("native_output_context")
        if not isinstance(native_context, dict) or not native_context:
            raise ValueError("Returned native records require their actual native input context")
        identity = value_digest(native_context)
        for output in outputs:
            if (value_digest(output["native"]) != output["native_snapshot_sha256"]
                    or output["native_context_sha256"] != identity):
                raise ValueError("Original return differs from its saved input/snapshot binding")
            admission = output["admission"]
            if admission["status"] == "accepted":
                local_id = output["candidate_id"]
                state = value_digest(admission["checked_equation"])
                check = admission["check"]
                table = tables[check["probe_table_id"]]
                if (local_id in original_states
                        or output["working_schema_sha256"] != table["working_schema_sha256"]):
                    raise ValueError("Original return differs from its checked candidate state")
                origin = admission["origin"]
                if origin not in {"native", "constructed"}:
                    raise ValueError("Original return cannot claim the fit evidence of a derived state")
                _validate_check(check, origin, state, table)
                original_states[local_id] = (state, origin, check)
            elif admission["status"] != "rejected":
                raise ValueError("Invalid original return admission status")
    states = {candidate.candidate_id: value_digest(candidate.equation) for candidate in candidates}
    parents = {}
    for candidate in candidates:
        identifier = candidate.candidate_id
        check = candidate.native_check
        if not isinstance(candidate.fit, dict):
            raise ValueError("Candidate fit evidence must be a mapping")
        if "response_fit_applied" in candidate.fit and type(candidate.fit["response_fit_applied"]) is not bool:
            raise ValueError("Candidate response_fit_applied must be a boolean when present")
        inspect_equation(candidate.equation, variables)
        _validate_check(check, candidate.origin, states[identifier], tables[check["probe_table_id"]])
        if identifier in original_states and original_states[identifier] != (states[identifier], candidate.origin, check):
            raise ValueError("Candidate differs from the checked state of its original return")
        if candidate.origin == "native" and identifier not in original_states:
            raise ValueError("Native candidate has no matching accepted original return")
        if candidate.origin not in {"native", "constructed", "derived"}:
            raise ValueError("Invalid discovery candidate origin")
        parent = candidate.parent
        if candidate.origin == "derived":
            if not isinstance(parent, dict):
                raise ValueError("Derived candidate has no parent state")
            parent_id = parent["candidate_id"]
            parent_state = states.get(parent_id, original_states.get(parent_id, (None,))[0])
            if parent_state is None or parent["equation_sha256"] != parent_state:
                raise ValueError("Derived candidate parent does not resolve to its checked state")
            parents[identifier] = parent_id
        elif parent is not None:
            raise ValueError("Only derived candidates may refer to a parent")
    resolved = set()
    for identifier in parents:
        path = set()
        while identifier in parents and identifier not in resolved:
            if identifier in path:
                raise ValueError("Cycle in derived candidate parents")
            path.add(identifier)
            identifier = parents[identifier]
        resolved.update(path)


def result_evidence(result, tables, variables):
    """Freeze the evidence actually referenced by one publication."""
    from ..data import value_digest
    from ..profile_evidence import validate_discovery_outcome

    validate_discovery_outcome(result.status, len(result.candidates), result.summary)
    summary = result.summary.copy()
    outputs = [output.copy() for output in summary.get("native_outputs", [])]
    if outputs:
        context = summary.get("native_output_context")
        identity = value_digest(context)
        for output in outputs:
            output["native_context_sha256"] = identity
        summary["native_outputs"] = outputs
    table_ids = _probe_ids(result.candidates, outputs)
    if table_ids - tables.keys():
        raise ValueError("Candidate evidence is missing a referenced probe table")
    summary["native_probe_tables"] = {identity: tables[identity] for identity in sorted(table_ids)}
    validate_result_evidence(result.candidates, summary, variables)
    return summary


def native_input_context(request, variables, target, **details):
    """One run-scoped map of actual native coordinates to the common problem."""
    return {"inputs": deepcopy(variables), "target": deepcopy(target),
            "coordinates": "native working inputs/target; explicit maps are retained below",
            "working_inputs": deepcopy(request.variables), "working_target": deepcopy(request.target),
            "working_check_domain": deepcopy(request.domain),
            "working_check_domain_coordinates": "common working inputs before native projection/normalization/slot maps",
            "working_check_stage": "structural IEEE eligibility and numerical admission, only when the recorded output stage reaches them",
            "configured_check_probes": deepcopy(request.limits.get("probes", [])),
            "template": deepcopy(request.equation_template),
            "fixed_constants": deepcopy(request.fixed_constants),
            **deepcopy(details)}


def _number_evidence(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    return {"values": [float(value) if np.isfinite(value) else None for value in values],
            "classes": ["nan" if np.isnan(value) else "-inf" if np.isneginf(value) else
                        "+inf" if np.isposinf(value) else "-zero" if value == 0 and np.signbit(value)
                        else "finite" for value in values]}


def _probe_table(request, X, points):
    from ..data import value_digest

    table = {"X": np.asarray(X, dtype=float).tolist(),
             "variables": [variable["id"] for variable in request.variables],
             "working_schema_sha256": value_digest({"variables": request.variables, "target": request.target}),
             "train_row_ids": [str(request.row_ids[i]) for i in points],
             "train_row_positions": list(map(int, points)),
             "generated_start": len(points), "seed": request.seed,
             "generated_policy": "region_points: declared domain/interior/boundary/configured probes",
             "domain": deepcopy(request.domain), "configured_probes": deepcopy(request.limits.get("probes", []))}
    identity = value_digest(table)
    request._probe_tables.setdefault(identity, table)
    return identity


def _parity_inputs(request, *, need_scale):
    domain = request.domain
    probes = request.limits.get("probes", [])
    arrays = (request.X, request.y, request.row_ids)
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
    index, equation, request, native_predict, *, native_ieee=True, parity_scale=None,
    nested_ieee_predict=None, nested_ieee_powers=(), origin="native", parent=None,
    reference=None, retain_reference=False,
):
    from ..data import value_digest

    if origin not in {"native", "constructed", "derived"} or (origin == "derived") != (parent is not None):
        raise ValueError("Derived candidates require a parent; other origins cannot declare one")
    request = getattr(request, "_comparison_request", request)
    domain = request.domain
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
            else "strict real comparison",
        }
    )
    check.update(
        domain_probe_policy=domain.get("kind") if domain else "declared box/probe policy",
        arithmetic=equation.get("arithmetic", "strict_real"),
        comparison_semantics="declared native arithmetic, including signed Inf/NaN masks",
        common_prediction_semantics="finite real-domain projection; invalid intermediate rows retained separately",
        common_real_domain_valid_points=int(valid.sum()),
    )
    unit_inference = None
    if any(parameter.get("unit") is None for parameter in equation["parameters"].values()):
        from ..parameters import complete_coefficient_units

        equation, unit_inference = complete_coefficient_units(equation, request.variables, request.target)
        if unit_inference["status"] == "inconsistent":
            raise ExportError("Exported equation has inconsistent structural coefficient dimensions",
                              stage="common_coefficient_unit_validation", equation=equation,
                              details={"coefficient_unit_inference": unit_inference, "check": check})
    check.update(
        equation_sha256=value_digest(equation),
        reference=reference or {"native": "native_predictor", "constructed": "common_evaluator",
                                "derived": "common_evaluator_after_fit"}[origin],
        reference_predictions=_number_evidence(native) if origin == "native" or retain_reference else None,
        real_valid=valid.tolist(),
    )
    parent_ref = ({"candidate_id": parent.candidate_id, "equation_sha256": value_digest(parent.equation)}
                  if parent is not None else None)
    return Candidate(str(index), deepcopy(equation), check, origin, parent_ref, coefficient_unit_inference=unit_inference)


def checked_candidate(index, equation, request, native_predict, **options):
    try:
        return _checked_candidate(index, equation, request, native_predict, **options)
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
