"""Explicit interpretation computations on frozen hypotheses and permitted rows.

Mathematical/representation summaries are not causal or mechanistic explanations.
The renderer consumes these values; it never executes the hypotheses itself.
"""

from copy import deepcopy
from fractions import Fraction

import numpy as np
import pandas as pd

from ...constraints import equation_unit
from ...coordinates import source_equation
from ...data import input_variables, model_matrix, model_output, public_unit, value_digest
from ...domains import rational_domain_check, validate_bounds
from ...equation_output import condition_text, format_equation
from ...expression_graph import expanded_equation
from ...expressions import equation_text, evaluate, inspect_equation
from ...hypotheses import prediction_equations
from ...operators import operand_guard
from ...parameters import free_parameter_names, infer_quantity_unit
from ...units import coherent_unit_label
from ...hypotheses import evaluate_prediction
from ..numerical import input_reference_geometry, prerequisite_failure, source_public


def _paths(context, options, schema):
    columns = [v["column"] for v in input_variables(schema)]
    units = {v["column"]: public_unit(schema, v) for v in input_variables(schema)}
    paths, names = [], set()
    for spec in options.get("paths", []):
        name = spec.get("id")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Interpretation paths need unique nonempty string IDs within one analysis")
        names.add(name)
        if (
            set(spec) - {"id", "at", "direction", "steps", "path_unit", "scope"}
            or set(spec.get("at", {})) != set(columns)
            or set(spec.get("direction", {})) != set(columns)
        ):
            raise ValueError("Path fixes every source column, direction, steps, units and assumptions")
        steps = np.asarray(spec["steps"], dtype=float)
        if (
            steps.ndim != 1
            or not len(steps)
            or not np.isfinite(steps).all()
            or len(steps) > 301
            or not spec.get("path_unit")
        ):
            raise ValueError("Path needs1..301finite steps and a declared parameter unit")
        points = np.array([[spec["at"][c] + t * spec["direction"][c] for c in columns] for t in steps])
        if not np.isfinite(points).all():
            raise ValueError("Path inputs are not finite")
        frame = pd.DataFrame(points, columns=columns)
        try:
            X = model_matrix(frame, schema, allow_invalid=True)
            reasons = [None if valid else "Outside declared input domain or unrepresentable chart coordinate"
                       for valid in np.isfinite(X).all(axis=1)]
        except ValueError:
            X = np.full((len(points), len(schema["variables"])), np.nan)
            reasons = []
            for i in range(len(points)):
                try:
                    X[i] = model_matrix(frame.iloc[i:i + 1], schema, allow_invalid=True)[0]
                    reasons.append(None if np.isfinite(X[i]).all() else "Outside declared input domain or unrepresentable chart coordinate")
                except ValueError as exc:
                    reasons.append(str(exc))
        with np.errstate(over="ignore", invalid="ignore"):
            step_widths = [float(width) if np.isfinite(width) else None for width in np.diff(steps)]
        paths.append(
            (
                {
                    **deepcopy(spec),
                    "input_units": units,
                    "step_widths": step_widths,
                    "source_points": points.tolist(),
                    "source_columns": columns,
                    "input_valid": np.isfinite(X).all(axis=1).tolist(),
                    "input_invalid_reason": reasons,
                    "scope": spec.get(
                        "scope",
                        "User-declared source path; domain membership checked, joint observational support and causal meaning not certified",
                    ),
                },
                X,
            )
        )
    return paths


def _parts(node):
    if node.get("op") in {"add", "sub"}:
        left, right = node["args"]
        terms = _parts(left)
        rest = _parts(right)
        return terms + (rest if node["op"] == "add" else [{"op": "neg", "args": [v]} for v in rest])
    return [node]


def _mathematics(equation):
    counts, parameters = {}, equation["parameters"]

    def visit(node):
        if "op" in node:
            counts[node["op"]] = counts.get(node["op"], 0) + 1
            for child in node.get("args", []):
                visit(child)

    visit(equation["ast"])
    notes = ["Top-level mathematical form: " + equation["ast"].get("op", "literal/variable")]
    notes.append("Operators in subexpressions: " + ", ".join(f"{name}×{n}" for name, n in sorted(counts.items())))
    if "sin" in counts or "cos" in counts:
        notes.append(
            "Trigonometric subexpressions do not establish periodicity of the whole relation or a physical mechanism"
        )
    if "div" in counts:
        notes.append(
            "Division requires its denominators to be defined/nonzero; finite sampled checks are not a global guarantee"
        )
    if any(p.get("unit") is None for p in parameters.values()):
        notes.append(
            "Some coefficient units are unknown: physical parameter interpretation is unavailable for those coefficients"
        )
    return notes


def _sampled_condition(values, ids, prediction_valid, relation, lower, upper):
    finite = np.isfinite(values)
    allowed = np.ones(len(values), dtype=bool)
    if relation == "nonzero":
        allowed = values != lower
    elif relation in {"open", "closed"}:
        allowed = values > lower if relation == "open" else values >= lower
        if upper is not None:
            allowed &= values < upper if relation == "open" else values <= upper
    violations = finite & ~allowed
    boundary_distance = None
    if lower is not None and finite.any():
        distances = np.where(finite, abs(values - lower), np.inf)
        if upper is not None:
            distances = np.minimum(distances, np.where(finite, abs(values - upper), np.inf))
        closest = int(np.argmin(distances))
        boundary_distance = {
            "sample_id": str(ids[closest]), "value": float(values[closest]), "distance": float(distances[closest]),
        }
    invalid = np.flatnonzero(~finite)
    failed = np.flatnonzero(violations)
    return dict(
        n_rows=len(values), n_operand_finite=int(finite.sum()), n_guard_pass=int((finite & allowed).sum()),
        n_prediction_valid=int(np.count_nonzero(prediction_valid)),
        n_nonfinite_operand=int(len(invalid)), n_violating=int(len(failed)),
        minimum=float(values[finite].min()) if finite.any() else None,
        maximum=float(values[finite].max()) if finite.any() else None,
        nearest_boundary=boundary_distance,
        nonfinite_operand_sample_id=str(ids[invalid[0]]) if len(invalid) else None,
        guard_violation_sample_id=str(ids[failed[0]]) if len(failed) else None,
    )


def _conditions(equation, index, variables, arrays, schema=None):
    equation = expanded_equation(equation)
    conditions = []
    named_variables = [{**v, "column": v["column"] + "_work"} for v in variables]

    def visit(node, path):
        args = node.get("args", [])
        for i, arg in enumerate(args):
            visit(arg, [*path, i])
        spec = operand_guard(node)
        if spec is None:
            return
        operand_index, relation, lower, upper = spec
        operand = node if operand_index is None else args[operand_index]
        part = {**equation, "ast": operand}
        condition = dict(
            operator_path=path, path=path if operand_index is None else [*path, operand_index],
            operator=node["op"], relation=relation, lower=lower, upper=upper, coordinates="working",
        )
        try:
            stats = inspect_equation(part, variables)
        except ValueError as exc:
            # A valid shared AST can expand beyond the standalone tree execution limit.
            conditions.append(dict(condition, unavailable_reason=str(exc), sample={}))
            return
        unit, errors = equation_unit(part, variables)
        if schema is not None:
            try:
                # Reuse frozen INPUT substitutions only. Residual rendering
                # leaves output scale/offset out of this operand expression.
                source, source_variables = source_equation(part, schema, residual=True)
                condition["source_formula"] = format_equation(source, source_variables, format="display")
                condition["source_coordinates"] = "public source inputs; operand value and guard bounds remain in working coordinates"
            except (ValueError, NotImplementedError, KeyError, OverflowError) as exc:
                condition["source_unavailable_reason"] = str(exc)
        finite_rows = {}
        for partition in ("train", "selection"):
            X, ids = (arrays[f"{partition}_{field}"] for field in ("X", "ids"))
            prediction_valid = arrays[f"c{index}_{partition}_valid"]
            finite_rows[partition] = _sampled_condition(
                evaluate(part, X, variables), ids, prediction_valid, relation, lower, upper,
            )
        conditions.append(dict(condition,
            formula=equation_text(part, named_variables, parameter_names=True),
            unit=coherent_unit_label(unit) if unit is not None and not errors else None,
            inputs=[v["column"] for v in variables if v["id"] in stats["variables"]],
            parameters=sorted(stats["parameters"]), free_parameters=free_parameter_names(part),
            dependency="input-dependent" if stats["variables"] else
            "free coefficients" if stats["n_parameters"] else "fixed at saved values",
            sample=finite_rows,
        ))

    visit(equation["ast"], [])
    for condition in conditions:
        condition["condition_text"] = condition_text(condition)
        condition["source_condition_text"] = condition_text(condition, source=True) if condition.get("source_formula") else None
    return conditions


def _rational_request(options, schema):
    if "rational_interval" not in options:
        return None
    request = options["rational_interval"]
    if not isinstance(request, dict) or not {"column", "unit", "interval"} <= request.keys() or set(request) - {
        "column", "unit", "interval", "at", "monotonicity",
    }:
        raise ValueError("rational_interval needs column, unit, interval and any fixed inputs in at")
    variables = {v["column"]: v for v in input_variables(schema)}
    column = request["column"]
    if not isinstance(column, str) or column not in variables or request["unit"] != public_unit(schema, variables[column]):
        raise ValueError("The rational interval must name a source input and its saved public unit")
    bounds = request["interval"]
    validate_bounds(bounds)
    if None in bounds:
        raise ValueError("The rational interval needs finite closed endpoints")
    fixed = request.get("at", {})
    if not isinstance(fixed, dict) or set(fixed) != variables.keys() - {column}:
        raise ValueError("Fix every other source input explicitly in at, using its saved public unit")
    for value in fixed.values():
        validate_bounds([value, value])
        if value is None:
            raise ValueError("Fixed source inputs must be finite")
    if "monotonicity" in request and request["monotonicity"] not in ("nondecreasing", "nonincreasing"):
        raise ValueError("Monotonicity must be nondecreasing or nonincreasing")
    return request


def _rational_input_scope(request, schema, applicable):
    """Check the whole exact 1D slice in the applicable axis-aligned input domain."""
    geometry = applicable.get("input_geometry") or schema.get("input_geometry") or {}
    variables = input_variables(schema)
    columns = [v["column"] for v in variables]
    unit_map = (schema.get("unit_coordinates") or {}).get("columns", {})
    points = []
    for endpoint in request["interval"]:
        values = {**request.get("at", {}), request["column"]: endpoint}
        points.append([
            Fraction(unit_map.get(c, {}).get("scale", 1)) * Fraction(values[c])
            + Fraction(unit_map.get(c, {}).get("offset", 0)) for c in columns
        ])

    def contains(points, bounds):
        for values, limits in zip(zip(*points, strict=True), bounds, strict=True):
            if limits is not None:
                low, high = limits
                if ((low is not None and min(values) < Fraction(low))
                        or (high is not None and max(values) > Fraction(high))):
                    return False
        return True

    def region_contains(region):
        if region["kind"] == "intersection":
            return all(region_contains(child) for child in region["regions"])
        if (region["kind"] not in {"box", "observed"} or region["columns"] != columns
                or region.get("equalities") or region.get("inequalities")):
            raise NotImplementedError("Interval membership requires observed or box input bounds")
        return contains(points, region.get("bounds", [None] * len(columns)))

    if not contains(points, [v.get("domain") for v in variables]) or (
        geometry.get("domain") and not region_contains(geometry["domain"])
    ):
        return False
    mapping = geometry.get("map")
    if mapping is not None:
        forward = mapping["forward"]
        points = [
            [sum(a * Fraction(b) for a, b in zip(point, row, strict=True)) + Fraction(offset)
             for row, offset in zip(forward["matrix"], forward["offset"], strict=True)]
            for point in points
        ]
    return contains(points, [v.get("domain") for v in applicable.get("variables", schema["variables"])])


def _rational_interval(equation, schema, applicable, request):
    evidence = {
        "request": deepcopy(request), "coordinates": "public source input and output units",
        "fixed_input_units": {v["column"]: public_unit(schema, v) for v in input_variables(schema)
                              if v["column"] != request["column"]},
        "output_unit": public_unit(schema, schema["target"]),
        "working_equation_sha256": value_digest(equation), "stage": "frozen equation audit after study",
        "scope": "Exact real arithmetic on the declared input slice and frozen coefficients. "
                 "Target-domain membership, IEEE finiteness, conditioning and observational support are separate.",
    }
    if "monotonicity" in request:
        evidence["monotonicity"] = {"direction": request["monotonicity"], "status": "unavailable",
                                   "reason": "defined_rational_expression_not_established"}
    try:
        if not _rational_input_scope(request, schema, applicable):
            return dict(evidence, status="out_of_scope", reason="outside_applicable_input_bounds")
        source, variables = source_equation(equation, schema)
        column, = [v for v in variables if v["column"] == request["column"]]
        fixed = {v["id"]: request.get("at", {})[v["column"]] for v in variables if v != column}

        def substitute(node):
            if node.get("var") in fixed:
                return {"const": fixed[node["var"]]}
            args = node.get("args")
            return {**node, "args": [substitute(child) for child in args]} if args else node

        source["ast"] = substitute(source["ast"])
        if "definitions" in source:
            source["definitions"] = {name: substitute(node) for name, node in source["definitions"].items()}
        proof = rational_domain_check(
            source, [{**column, "domain": request["interval"]}], monotonicity=request.get("monotonicity"),
        )
        return {
            **evidence, **proof, "source_slice_equation_sha256": value_digest(source),
            "scope": evidence["scope"],
        }
    except NotImplementedError as error:
        return dict(evidence, status="out_of_scope", reason=str(error))
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        return dict(evidence, status="unknown", reason="source_composition_failed", detail=str(error))


def _term_values(equation, record, context, arrays, schema, reference):
    expanded = expanded_equation(equation)
    nodes = _parts(expanded["ast"])
    additive = len(nodes) > 1
    if not additive and expanded["ast"].get("op") == "div":
        nodes = expanded["ast"]["args"]
        names = ["numerator", "denominator"]
        scope = "Numerator/denominator values in native coordinates; no additive contribution allocation"
    else:
        names = [f"term{i + 1}" for i in range(len(nodes))]
        scope = (
            "Values of additive terms in THIS expression only"
            if additive
            else "Whole nested expression only; additive decomposition is unavailable"
        )
    terms = []
    X = np.vstack([reference, arrays["selection_X"]])
    # Subexpression values do not authorize execution outside the full relation's
    # source/context domain intersection. Reuse the same numerical authority.
    _, admissible = evaluate_prediction(record, X)
    for name, node in zip(names, nodes, strict=True):
        part = {**expanded, "ast": node}
        values = evaluate(part, X, context["variables"])
        spec, errors = equation_unit(part, context["variables"])
        label = coherent_unit_label(spec) if spec is not None and not errors else "unknown / unverified dimensions"
        # A product can have a determined dimension even while its individual
        # factors remain ambiguous. Ask the original relation, never the term
        # as a new independent constraint system, and save the consequence.
        unit_evidence = infer_quantity_unit(expanded, context["variables"], context["target"], node)
        if unit_evidence["status"] == "unique":
            label = unit_evidence["unit"]
        output_part = additive or len(nodes) == 1
        converted = model_output(values, schema, difference=additive) if output_part else values
        finite = np.isfinite(converted) & admissible
        terms.append(
            dict(
                name=name,
                formula=equation_text(
                    part, [{**v, "column": v["column"] + "_work"} for v in context["variables"]], parameter_names=True
                ),
                formula_coordinates="working",
                reference_value=float(converted[0]) if finite[0] else None,
                min=float(np.min(converted[1:])) if finite[1:].all() else None,
                max=float(np.max(converted[1:])) if finite[1:].all() else None,
                n_valid=int(finite[1:].sum()),
                n_rows=len(arrays["selection_X"]),
                unit_evidence={**unit_evidence, "working_equation_sha256": value_digest(equation)},
                unit=f"{'additive difference-scale' if additive else 'whole output coordinate'} {public_unit(schema, context['target'])}; inferred native term unit {label}"
                if output_part
                else label,
                meaning="Representation-dependent numerical term, not physical importance. Unknown dimensional compatibility does not authorize a physical contribution.",
            )
        )
    match = None
    if additive:
        total = evaluate(expanded, X, context["variables"])
        with np.errstate(over="ignore", invalid="ignore"):
            summed = sum(evaluate({**expanded, "ast": n}, X, context["variables"]) for n in nodes)
            discrepancy = np.abs(total - summed)
        valid = np.isfinite(total) & np.isfinite(summed) & admissible
        match = dict(
            n_valid=int(valid.sum()),
            n_rows=len(X),
            max_roundoff_difference=float(np.max(discrepancy[valid])) if valid.any() and np.isfinite(discrepancy[valid]).all() else None,
            meaning="This syntactic sum reconstructs the same expression at these points; not unique/causal contributions",
        )
    return terms, scope, match


def run(context, records, rows, arrays, directory, options):
    schema = {
        key: context[key] for key in ("variables", "target", "unit_coordinates", "input_geometry") if key in context
    }
    interval = _rational_request(options, schema)
    conditions_only = options.get("conditions_only", False)
    paths = []
    if not conditions_only:
        paths = _paths(context, options, schema)
        columns = [v["column"] for v in input_variables(schema)]
        train_public = source_public(arrays["train_X"], schema, source=arrays.get("train_source_X"))
        for spec, _ in paths:
            spec["reference_geometry"] = input_reference_geometry(train_public, spec["source_points"], columns)
        reference_public = options.get("reference", dict(zip(columns, train_public[0].tolist(), strict=True)))
        if set(reference_public) != set(columns):
            raise ValueError("Reference must fix every original column")
        reference = model_matrix(pd.DataFrame([reference_public]), schema)
    results = []
    for index, (record, row) in enumerate(zip(records, rows, strict=True)):
        if options.get("ids") and record["id"] not in options["ids"]:
            continue
        equations = prediction_equations(record)
        proofs = {}
        if interval is not None:
            proofs["rational_interval"] = [
                dict(_rational_interval(equation, schema, row.get("applicable_schema", {}), interval),
                     equation_index=i, subject=record.get("subject"))
                for i, equation in enumerate(equations)
            ]
        failure = prerequisite_failure(record, row)
        if failure:
            results.append(
                dict(id=record["id"], outcome="unavailable", reason=failure, mathematics=[], terms=[], paths=[],
                     conditions=[], **proofs)
            )
            continue
        conditions = [
            dict(condition, equation_index=equation_index)
            for equation_index, equation in enumerate(equations)
            for condition in _conditions(equation, index, context["variables"], arrays, schema)
        ]
        if conditions_only:
            results.append(dict(
                id=record["id"], outcome="ok" if equations else "unavailable",
                reason=None if equations else "No X-only prediction",
                conditions=conditions, mathematics=[], terms=[], paths=[], **proofs,
            ))
            continue
        item = dict(
            id=record["id"],
            outcome="ok",
            mathematics=[],
            terms=[],
            paths=[],
            conditions=conditions,
            **proofs,
            reference=reference_public,
            reference_scope="Explicit point or first actually observed Train row, not a measured zero baseline",
            identifiability="Parameter/structure identifiability not established by prediction error. Conditional profiles, if provided separately, retain their own assumptions.",
            **{key: deepcopy(row[key]) for key in ("coefficient_unit_inference", "component_coefficient_units")
               if key in row},
        )
        if record["kind"] == "implicit":
            item["mathematics"] = [
                "Implicit R(X,y)=0; residual scale is arbitrary and not a cross-equation target loss"
            ]
        if record["kind"] == "explicit":
            item["mathematics"] = _mathematics(expanded_equation(equations[0]))
            try:
                item["terms"], item["decomposition_scope"], item["term_sum_check"] = _term_values(
                    equations[0], record, context, arrays, schema, reference
                )
            except ValueError as exc:
                item["decomposition_scope"] = "Term values unavailable in the requested coordinate: " + str(exc)
        elif record["kind"] == "ensemble":
            item["mathematics"] = [
                "Native-weighted formula view; individual members/weights/duplicates remain authoritative",
                "A structural empirical quantile is not an observation interval or mechanism probability",
            ]
            item["decomposition_scope"] = "No additive attribution across different member formulas"
        if not equations:
            item.update(
                outcome="unavailable",
                reason=record.get(
                    "prediction_unavailable_reason", record.get("unavailable_reason", "No target-free prediction")
                ),
                decomposition_scope="Native relation retained; no invented target prediction",
            )
        else:
            for spec, X in paths:
                input_valid = np.asarray(spec["input_valid"])
                prediction = np.full(len(X), np.nan)
                valid = np.zeros(len(X), dtype=bool)
                if input_valid.any():
                    prediction[input_valid], valid[input_valid] = evaluate_prediction(
                        record, X[input_valid]
                    )
                try:
                    public = np.asarray(model_output(prediction, schema))
                except ValueError:
                    public = np.full(len(prediction), np.nan)
                    for i in np.flatnonzero(valid):
                        try:
                            public[i] = model_output(prediction[i], schema)
                        except ValueError:
                            continue
                prediction_valid = valid & np.isfinite(public)
                item["paths"].append(
                    {
                        **spec,
                        "prediction": [float(v) if ok else None for v, ok in zip(public, prediction_valid, strict=True)],
                        "invalid_reason": [None if ok else spec["input_invalid_reason"][i] or (
                            "Prediction cannot be represented in public unit" if valid[i] else "Undefined or outside candidate domain"
                        ) for i, ok in enumerate(prediction_valid)],
                        "valid": prediction_valid.tolist(),
                        "coverage": float(prediction_valid.mean()),
                        "unit": public_unit(schema, context["target"]),
                    }
                )
        results.append(item)
    return dict(
        outcome="ok" if any(r["outcome"] == "ok" for r in results) else "unavailable",
        result_kind="interpretation.readout/v1",
        results=results,
        condition_scope="Per-operand finite checks on frozen observation rows and saved coefficients. The range uses finite operand values; the prediction mask applies to the whole candidate. Distances are in operand coordinates and do not certify conditioning or validity between points.",
        data_role="Frozen Train and Selection observation rows" if conditions_only else
        "Train reference / Selection term distribution / explicitly requested feasible paths; no Final",
        options=options,
        meaning="Mathematical/model-property evidence only. Representation-dependent parts, no inferred mechanism or causal attribution",
    )
