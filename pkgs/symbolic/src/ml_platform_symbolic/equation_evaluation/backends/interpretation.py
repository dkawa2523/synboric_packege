"""Explicit interpretation computations on frozen hypotheses and permitted rows.

Mathematical/representation summaries are not causal or mechanistic explanations.
The renderer consumes these values; it never executes the hypotheses itself.
"""

from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import numpy as np

from ...constraints import equation_unit
from ...coordinates import exact_chart, in_request_coordinates, prediction_schema, source_axis_bounds, source_equation
from ...data import input_variables, observation_columns, public_unit, value_digest
from ...domains import observation_bounds
from ...equation_output import condition_text, format_equation
from ...expression_graph import expanded_equation, structure_pattern_results
from ...expressions import equation_text, evaluate, inspect_equation
from ...hypotheses import Prediction, _prediction_evaluation, observed_input_valid, prediction_equations
from ...operators import guard_mask, operand_guard
from ...parameters import free_parameter_names, infer_quantity_unit, parameter_table
from ...rational_domain import check_source
from ...units import _decimal_fraction, coherent_unit_label, public_to_working_coefficients
from ..numerical import (
    analytic_partials,
    input_membership,
    input_reference_geometry,
    path_derivative,
    path_local_exponent,
    path_readings,
    path_step_widths,
    path_secants,
    prerequisite_failure,
    public_points,
    public_prediction,
    source_public,
)


def describe_parts(equation, variables, target=None):
    """One AST-owned identity for equation legends, term rows and exports."""
    from ...formula import _parts as parts

    return parts(equation, variables, target)


def _path_requests(options):
    declarations = options.get("paths", [])
    if not isinstance(declarations, list) or any(not isinstance(spec, dict) for spec in declarations):
        raise ValueError("Paths must be an explicit list of objects")
    names = [spec.get("id") for spec in declarations]
    if any(not isinstance(name, str) or not name.strip() for name in names) or len(set(names)) != len(names):
        raise ValueError("Interpretation paths need unique nonempty string IDs within one analysis")
    return declarations


def study_paths(context, options):
    """Resolve the declared Study slices into the saved analysis request."""
    paths = list(_path_requests(options))
    columns = [variable["column"] for variable in input_variables(context)]
    for name, saved in context.get("slices", {}).items():
        feature = saved["feature"]
        paths.append({
            "id": name, "at": {**saved["at"], feature: 0.0},
            "direction": {c: float(c == feature) for c in columns}, "steps": saved["grid"],
            "path_unit": saved["input_units"][feature],
            **({"derivative_step": saved["derivative_step"]} if "derivative_step" in saved else {}),
            "scope": "Explicit Study slice; domain membership checked, joint observational support not established",
        })
    return _path_requests({"paths": paths})


def interpretation_schema(context):
    schema = {key: context[key] for key in ("variables", "target", "unit_coordinates", "input_geometry", "public_units")
              if key in context}
    return in_request_coordinates(schema, context.get("coordinates"))


def study_formula(record, context):
    """Use the request's public coordinates without changing the frozen equation."""
    from ...formula import _validate_declaration, mathematical_declaration

    declaration = mathematical_declaration(record, context)
    if record["kind"] == "explicit":
        declaration["schema"] = in_request_coordinates(declaration["schema"], context.get("coordinates"))
        _validate_declaration(declaration)
    return declaration


def _paths(context, options, schema):
    columns = [v["column"] for v in input_variables(schema)]
    units = {v["column"]: public_unit(schema, v) for v in input_variables(schema)}
    paths = []
    for spec in _path_requests(options):
        if (
            set(spec) - {"id", "at", "direction", "steps", "path_unit", "scope", "derivative_step", "local_exponent",
                         "analytic_orders", "horizontal_scale"}
            or set(spec.get("at", {})) != set(columns)
            or set(spec.get("direction", {})) != set(columns)
        ):
            raise ValueError("Path fixes every source column, direction, steps, units and assumptions")
        varying = [column for column in columns if _decimal_fraction(spec["direction"][column]) != 0]
        for value in spec["at"].values():
            _decimal_fraction(value)
        if not varying:
            raise ValueError("Path direction must be nonzero")
        analytic_orders = spec.get("analytic_orders", [])
        if "analytic_orders" in spec and (len(varying) != 1 or not isinstance(analytic_orders, list) or not analytic_orders
                or any(type(order) is not int or order not in (1, 2) for order in analytic_orders)
                or len(set(analytic_orders)) != len(analytic_orders)):
            raise ValueError("Path analytic_orders is a unique nonempty subset of [1, 2] for one varying input")
        h = None
        if "derivative_step" in spec:
            h = float(_decimal_fraction(spec["derivative_step"]))
            if not np.isfinite(h) or h <= 0 or h / 2 == 0:
                raise ValueError("Path derivative_step must be a positive finite representable path-unit increment")
        if "local_exponent" in spec:
            origins = spec["local_exponent"]
            if (not isinstance(origins, dict) or set(origins) != {"input_origin", "output_origin"}
                    or any(not np.isfinite(float(_decimal_fraction(value))) for value in origins.values())
                    or (h is None or not spec.get("path_unit")) and 1 not in analytic_orders
                    or len(varying) != 1 or not units[varying[0]]
                    or not public_unit(schema, schema["target"])):
                raise ValueError("A local exponent needs one varying input, known public units, a first derivative request, and finite input_origin and output_origin")
        steps = np.asarray(spec["steps"], dtype=float)
        if (
            steps.ndim != 1
            or not len(steps)
            or not np.isfinite(steps).all()
            or len(steps) > 301
            or "path_unit" not in spec
            or (spec["path_unit"] is not None and (not isinstance(spec["path_unit"], str) or not spec["path_unit"].strip()))
        ):
            raise ValueError("Path needs1..301finite steps and a declared parameter unit")
        readings = path_readings(spec, columns)
        points = np.asarray(readings, dtype=float)
        if not np.isfinite(points).all():
            raise ValueError("Path inputs are not finite")
        scale = spec.get("horizontal_scale", "linear")
        if (scale not in ("linear", "log") or scale == "log" and
                (len(varying) != 1 or not (points[:, columns.index(varying[0])] > 0).all())):
            raise ValueError("A logarithmic horizontal scale requires a single varying public input with strictly positive sampled values")
        X, evidence = public_points(readings, schema)
        step_widths = [float(width) if np.isfinite(width) else None for width in path_step_widths(spec["steps"])]
        paths.append(
            (
                {
                    **deepcopy(spec),
                    **evidence,
                    "input_units": units,
                    "step_widths": step_widths,
                    "source_points": points.tolist(),
                    "source_columns": columns,
                    "path_identity": value_digest({
                        "study_sha256": context.get("study_sha256") or context.get("formula_context_sha256"),
                        "source_columns": columns, "source_points": points.tolist(), "input_units": units,
                        "at": spec["at"], "direction": spec["direction"],
                        "steps": spec["steps"], "path_unit": spec["path_unit"],
                        "target": schema["target"], "unit_coordinates": schema.get("unit_coordinates"),
                    }),
                    "scope": spec.get(
                        "scope",
                        "User-declared source path; domain membership checked, joint observational support and causal meaning not certified",
                    ),
                },
                X,
            )
        )
    return paths


def add_path_rates(record, X, spec, schema, path):
    """Append each explicitly requested derivative quantity to its original saved path."""
    if "derivative_step" in spec:
        path["derivative"] = path_derivative(record, spec, schema)
    if orders := spec.get("analytic_orders"):
        column, = (name for name, direction in spec["direction"].items() if _decimal_fraction(direction) != 0)
        path["analytic_derivatives"] = analytic_partials(record, X, path, [[column] * order for order in orders], schema,
                                                         exponent_origins=spec.get("local_exponent"))
    if "local_exponent" in spec:
        path["local_exponent"] = path_local_exponent(spec, path)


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
    allowed = guard_mask(values, relation, lower, upper)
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


def _conditions(equation, index, variables, arrays, schema=None, *, residual=False):
    equation = expanded_equation(equation)
    conditions = []
    named_variables = [{**v, "column": v["column"] + "_work"} for v in variables]

    def add_condition(operand, condition):
        relation, lower, upper = (condition[k] for k in ("relation", "lower", "upper"))
        part = {key: value for key, value in equation.items() if key != "guards"} | {"ast": operand}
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
            if residual:
                X = np.column_stack([X, arrays[f"{partition}_y"]])
            prediction_valid = arrays[f"c{index}_{partition}_native_residual_valid" if residual else f"c{index}_{partition}_valid"]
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

    def visit(node, path):
        args = node.get("args", [])
        for i, arg in enumerate(args):
            visit(arg, [*path, i])
        spec = operand_guard(node)
        if spec is not None:
            operand_index, relation, lower, upper = spec
            operand = node if operand_index is None else args[operand_index]
            add_condition(operand, dict(
                operator_path=path, path=path if operand_index is None else [*path, operand_index],
                operator=node["op"], relation=relation, lower=lower, upper=upper, coordinates="working",
            ))

    visit(equation["ast"], [])
    for i, guard in enumerate(equation.get("guards", [])):
        if guard["relation"] == "quantity":
            part = {key: value for key, value in equation.items() if key != "guards"} | {"ast": guard["expression"]}
            spec, errors = equation_unit(part, variables)
            conditions.append({"operator_path": ["guards", i], "path": ["guards", i, "expression"],
                               "operator": "retained_quantity", "relation": "quantity", "coordinates": "working",
                               "formula": equation_text(part, named_variables, parameter_names=True),
                               "unit": coherent_unit_label(spec) if spec is not None and not errors else None,
                               "unit_errors": errors, "sample": {}, "origin": deepcopy(guard.get("origin")),
                               "condition_text": "Retained original quantity constraints only; not a numeric validity check"})
            continue
        add_condition(guard["expression"], dict(
            operator_path=["guards", i], path=["guards", i, "expression"], operator="retained_guard",
            relation=guard["relation"], lower=guard.get("lower"), upper=guard.get("upper"),
            coordinates="working", origin=deepcopy(guard.get("origin")),
        ))
    for condition in conditions:
        if condition["relation"] == "quantity":
            continue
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
    bounds = observation_bounds(request["interval"])
    if None in bounds:
        raise ValueError("The rational interval needs finite closed endpoints")
    fixed = request.get("at", {})
    if not isinstance(fixed, dict) or set(fixed) != variables.keys() - {column}:
        raise ValueError("Fix every other source input explicitly in at, using its saved public unit")
    for value in fixed.values():
        if value is None:
            raise ValueError("Fixed source inputs must be finite")
        _decimal_fraction(value)
    if "monotonicity" in request and request["monotonicity"] not in ("nondecreasing", "nonincreasing"):
        raise ValueError("Monotonicity must be nondecreasing or nonincreasing")
    return request


def _interval_definition(request):
    return {"at": {}, **request}


def answer_requests(context, options):
    """Freeze the interpretation questions before the worker starts."""
    requests = [{"kind": "path_execution", "request_item": f"paths/{index}", "request": spec}
                for index, spec in enumerate(_path_requests(options))]
    if interval := _rational_request(options, interpretation_schema(context)):
        requests.append({"kind": "rational_interval", "request_item": "rational_interval",
                         "request": _interval_definition(interval)})
    for field, declarations in options.get("math", {}).items():
        if isinstance(declarations, (dict, list)):
            items = declarations.items() if isinstance(declarations, dict) else enumerate(declarations)
            requests.extend({"kind": "formula_question", "request_item": f"math/{field}/{key}", "request": spec}
                            for key, spec in items)
        else:
            requests.append({"kind": "formula_question", "request_item": f"math/{field}", "request": declarations})
    return requests


def required_answers(requests, context, *, purpose=None):
    """Resolve use criteria using the same public definitions as the producer."""
    resolved = []
    for entry in requests:
        if (not isinstance(entry, dict) or not {"kind", "request"} <= entry.keys()
                or set(entry) - {"kind", "request", "subject"}
                or not isinstance(entry["request"], dict)):
            raise ValueError("Each required answer needs a kind and its public request")
        kind, request = entry["kind"], entry["request"]
        subject = entry.get("subject", "fit" if purpose == "parameter_interpretation" else "source")
        if (subject not in ("source", "fit", "family") or subject != "source" and purpose != "parameter_interpretation"
                or subject == "family" and kind != "rational_interval"):
            raise ValueError("Required answers use the source, or for coefficient interpretation the fit or a rational coefficient family")
        if kind == "rational_interval":
            request = _interval_definition(_rational_request({kind: request}, context))
        elif kind == "path_execution":
            _paths({}, {"paths": [request]}, context)
        else:
            raise ValueError("Required answer kind is rational_interval or path_execution")
        entry = {"kind": kind, "request": deepcopy(request), **({"subject": subject} if subject != "source" else {})}
        if entry in resolved:
            raise ValueError("Duplicate required answer")
        resolved.append(entry)
    return resolved


def fit_requirement_requests(context):
    return [entry for entry in context.get("required_answers", []) if entry.get("subject") in ("fit", "family")]


def _family_requirements(request):
    column = request["column"]
    scope = {"domain": {column: request["interval"]}, "at": request["at"], "coefficients": "family"}
    claims = [{**scope, "kind": "defined"}]
    if direction := request.get("monotonicity"):
        claims.append({**scope, "kind": "monotonicity", "variable": column, "direction": direction})
    return claims


def fit_requirement_evidence(record, context):
    """Compute the same required path and rational evidence on the named fit."""
    schema = prediction_schema(record)
    evidence = []
    for entry in fit_requirement_requests(context):
        request = entry["request"]
        try:
            if entry["subject"] == "family":
                from ...formula import _property

                declaration = study_formula(record, context)
                item = {"properties": [_property(declaration, claim) for claim in _family_requirements(request)]}
            elif entry["kind"] == "path_execution":
                [(spec, points)] = _paths(context, {"paths": [request]}, schema)
                item = {"paths": [_evaluated_path(record, schema, spec, points)]}
            else:
                proof = _rational_interval(record["equation"], schema, schema, request)
                item = {"rational_interval": [{**proof, "equation_index": 0, "subject": record["subject"]}]}
        except (ValueError, TypeError, KeyError, ArithmeticError, NotImplementedError) as error:
            item = {"reason": str(error) or type(error).__name__}
        evidence.append({"id": record["id"], "subject": record["subject"], **item})
    return evidence


def fitted_answers(result, requests):
    """Index fit-bound evidence with the same answer and evidence-reference model."""
    from ...question_results import saved_answer

    answers = []
    for index, owner in enumerate(result.get("results", [])):
        record = owner.get("prediction_record")
        if record is None:
            if owner.get("fit_requirements"):
                raise ValueError("Fit answers have no named fitted subject")
            continue
        for j, (item, requirement) in enumerate(zip(owner.get("fit_requirements", []), requests, strict=True)):
            if item.get("id") != record["id"] or item.get("subject") != record["subject"]:
                raise ValueError("Required answer evidence refers to a different fitted subject")
            identifier = f"required_fit_answers/{j}"
            prefix = ["results", index, "fit_requirements", j]
            if requirement["subject"] == "family":
                request = requirement["request"]
                claims = item.get("properties", [])
                if claims and [claim.get("request") for claim in claims] != _family_requirements(request):
                    raise ValueError("Saved required family proof differs from its frozen request")
                resolved = None
                if claims:
                    statuses = {claim["status"] for claim in claims}
                    status = "established" if statuses == {"proved"} else "refuted" if "refuted" in statuses else "undetermined"
                    resolved = {"status": status, "reason": ("Exact proof covers the declared coefficient family"
                        if status == "established" else "The required coefficient family claim was not established")}
                answer = saved_answer(requirement["kind"], identifier, request, record["id"], record["subject"],
                    prefix + ["properties"] if claims else None, resolved, item.get("reason"))
                answer["evidence_kind"] = "exact_real_coefficient_family"
            else:
                [answer] = saved_answers({"results": [item]}, [{**requirement, "request_item": identifier}], [record])
                if reference := answer["evidence_ref"]:
                    answer["evidence_ref"] = [*prefix, *reference[2:]]
                answer["id"] = value_digest({key: answer[key] for key in ("kind", "request", "subject", "subject_id", "request_item")})
            answers.append(answer)
    return answers


def saved_answers(result, requests, targets):
    """Bind the answer states to the frozen subjects and archived evidence paths."""
    from ...question_results import saved_answer

    owners = {item["id"]: (index, item) for index, item in enumerate(result["results"])}
    answers = []
    for record in targets:
        subject = record.get("subject")
        owner_index, owner = owners.get(record["id"], (None, {}))
        for plan in requests:
            request = plan["request"]
            status, reason = "unavailable", (owner.get("reason") or owner.get("numerical_reason")
                                               or result.get("reason") or "The requested result was not produced")
            reference = None
            if plan["kind"] == "formula_question":
                if "math_artifacts" not in owner:
                    math_reason = (owner.get("math") or {}).get("reason") or reason
                    answers.append(saved_answer(plan["kind"], plan["request_item"], request, record["id"],
                                                subject, None, None, math_reason))
                continue
            if plan["kind"] == "path_execution":
                evidence_kind = "finite_saved_prediction_points"
                for index, path in enumerate(owner.get("paths", [])):
                    if path["id"] != request.get("id"):
                        continue
                    reference = ["results", owner_index, "paths", index]
                    if path.get("outcome") == "unavailable":
                        reason = path["reason"]
                    else:
                        if any(path.get(key) != value for key, value in request.items()):
                            raise ValueError("Saved path points differ from the declared request")
                        valid = path["valid"]
                        columns = path["source_columns"]
                        if (set(columns) != set(request["at"]) or len(set(columns)) != len(columns)
                                or path["source_points"] != np.asarray(path_readings(request, columns), dtype=float).tolist()
                                or not valid or len(valid) != len(request["steps"])
                                or len(valid) != len(path["prediction"])):
                            raise ValueError("Saved path validity differs from its requested points or predictions")
                        for ok, value in zip(valid, path["prediction"], strict=True):
                            valid_value = type(value) in (int, float) and np.isfinite(value)
                            if type(ok) is not bool or ok != valid_value or not ok and value is not None:
                                raise ValueError("Path prediction and validity disagree")
                        status, reason = (("established", "Every specified path point has a valid prediction") if all(valid)
                                          else ("refuted", "At least one specified path point has no valid prediction"))
                    break
            else:
                evidence_kind = "exact_real_rational_slice"
                proofs = owner.get("rational_interval", [])
                equations = prediction_equations(record)
                if len(proofs) == len(equations) == 1:
                    proof = proofs[0]
                    if (proof["equation_index"] != 0 or proof["subject"] != subject
                            or proof["working_equation_sha256"] != value_digest(equations[0])
                            or _interval_definition(proof["request"]) != request):
                        raise ValueError("Saved rational interval evidence differs from its frozen subject or request")
                    reference = ["results", owner_index, "rational_interval", 0]
                    outcome = proof["status"]
                    status = "refuted" if outcome == "unsafe" else "undetermined"
                    reason = f"Required rational interval safety was not established: {outcome}"
                    if outcome == "safe" and proof.get("source_slice_equation_sha256"):
                        direction = request.get("monotonicity")
                        monotonicity = proof.get("monotonicity", {})
                        if direction is None or (monotonicity.get("direction") == direction and monotonicity.get("status") == "proven"):
                            status, reason = "established", "Required exact rational interval evidence established"
                        else:
                            status = "refuted" if monotonicity.get("status") == "refuted" else "undetermined"
                            reason = f"Required rational interval monotonicity was not established: {monotonicity.get('status')}"
                elif proofs:
                    reason = "Rational interval support requires one frozen prediction equation"
            identity = {"kind": plan["kind"], "request": request, "subject": subject, "subject_id": record["id"]}
            answers.append({**identity, "id": value_digest(identity), "request_item": plan["request_item"],
                            "status": status, "reason": reason, "evidence_kind": evidence_kind, "evidence_ref": reference})
    return answers


def answer_targets(records, options):
    ids = options.get("ids")
    return [record for record in records if ids is None or record["id"] in ids]


def _rational_input_scope(request, schema, applicable):
    """Check the whole exact 1D slice in the applicable axis-aligned input domain."""
    from ...formula import _axis_regions, _independent_execution_regions

    geometry = applicable.get("input_geometry") or schema.get("input_geometry") or {}
    applicable = {**schema, **applicable, "input_geometry": geometry}
    variables = input_variables(schema)
    columns = [v["column"] for v in variables]
    unit_maps = [public_to_working_coefficients(schema, variable, require_exact=True) for variable in variables]
    if any(not isinstance(value, int | float | Fraction) for unit_map in unit_maps for value in unit_map):
        raise NotImplementedError("Rational interval needs rational source-coordinate conversions")
    points = []
    for endpoint in request["interval"]:
        values = {**request.get("at", {}), request["column"]: endpoint}
        points.append([
            Fraction(scale) * Fraction(str(values[c])) + Fraction(offset)
            for c, (scale, offset) in zip(columns, unit_maps, strict=True)
        ])

    def contains(points, bounds):
        for values, limits in zip(zip(*points, strict=True), bounds, strict=True):
            if limits is not None:
                low, high = limits
                if ((low is not None and min(values) < low)
                        or (high is not None and max(values) > high)):
                    return False
        return True

    if _axis_regions(geometry.get("domain")) is None:
        raise NotImplementedError("Interval membership requires observed or box input bounds")
    if not contains(points, source_axis_bounds(applicable)):
        return False
    mapping = geometry.get("map")
    if mapping is not None:
        forward = exact_chart(applicable, "forward")
        if any(not isinstance(value, Fraction) for row in [*forward["matrix"], forward["offset"]] for value in row):
            raise NotImplementedError("Rational interval needs a rational original chart")
        points = [
            [sum(a * b for a, b in zip(point, row, strict=True)) + offset
             for row, offset in zip(forward["matrix"], forward["offset"], strict=True)]
            for point in points
        ]
    if mapping is not None and not contains(points, [
        [None if value is None else Fraction(str(value)) for value in variable.get("domain") or [None, None]]
        for variable in applicable["variables"]
    ]):
        return False
    for region in _independent_execution_regions(applicable):
        if _axis_regions(region) is None:
            raise NotImplementedError("Interval membership requires independent execution bounds")
        bounds = [None if limits is None else [None if value is None else Fraction(str(value)) for value in limits]
                  for limits in region.get("bounds", [None] * len(points[0]))]
        if not contains(points, bounds):
            return False
    return True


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
        proof = check_source(equation, schema, column=request["column"], interval=request["interval"],
                             at=request.get("at"), monotonicity=request.get("monotonicity"))
        source_hash = proof.pop("source_equation_sha256", None)
        return {
            **evidence, **proof, **({"source_slice_equation_sha256": source_hash} if source_hash else {}),
            "scope": evidence["scope"],
        }
    except NotImplementedError as error:
        return dict(evidence, status="out_of_scope", reason=str(error))
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        return dict(evidence, status="unknown", reason="source_composition_failed", detail=str(error))


def _finite_values(values, valid):
    return [float(v) if ok and np.isfinite(v) else None for v, ok in zip(values, valid, strict=True)]


def _evaluated_path(record, schema, spec, X):
    public, valid, working, input_valid, whole_valid = public_prediction(
        record, X, schema, source_points=path_readings(spec, spec["source_columns"]),
    )
    unit = public_unit(schema, schema["target"])
    return {
        **spec, "input_valid": input_valid.tolist(), "whole_prediction_valid": whole_valid.tolist(),
        "prediction": _finite_values(public, valid), "valid": valid.tolist(), "coverage": float(valid.mean()), "unit": unit,
        "working_prediction": _finite_values(working, whole_valid), "working_valid": whole_valid.tolist(),
        "working_unit": schema["target"].get("unit"), "working_coordinate_role": schema["target"].get("coordinate_role"),
        "output_schema_sha256": value_digest({key: schema.get(key) for key in ("target", "unit_coordinates", "public_units")}),
        "output_conversion": "Working values use the frozen target affine map once; contrasts use its signed scale without the origin",
        "invalid_reason": [None if ok else spec["input_invalid_reason"][i] or (
            "Outside candidate input domain" if not input_valid[i] else
            "Prediction cannot be represented in public unit" if whole_valid[i] else "Undefined or outside target domain")
            for i, ok in enumerate(valid)],
        "secants": path_secants(working, valid, spec["steps"], schema=schema, unit=
                                f"{unit}/{spec['path_unit']}" if unit is not None and spec["path_unit"] is not None else None),
    }


def _structure(equation, variables):
    expanded = expanded_equation(equation)
    stats = inspect_equation(expanded, variables)
    positions = {}

    def visit(node, path, parent=None, operand=None):
        if "param" in node:
            positions.setdefault(node["param"], []).append({"path": path, "operator": parent, "operand": operand})
        for i, child in enumerate(node.get("args", [])):
            visit(child, [*path, i], node.get("op"), i)

    visit(expanded["ast"], [])
    return {
        "top_operator": expanded["ast"].get("op", "literal/variable"),
        "operators": sorted(stats["operators"]),
        "active_inputs": [v["column"] for v in variables if v["id"] in stats["variables"]],
        "parameter_positions": positions,
        "parameter_references": [{key: p[key] for key in ("name", "role", "referenced_in_value", "referenced_in_domain", "referenced_in_quantity", "numeric_free")}
                                 for p in parameter_table(equation)],
        "arithmetic": stats["arithmetic"],
        "meaning": "Syntactic roles in the frozen equation; no inferred mechanism, causal importance or unique decomposition",
    }


def _public_structure(record, equations, patterns=()):
    """List syntax of the frozen public-input value and guard trees separately."""
    def unavailable(reason):
        return {"status": "unavailable", "reason": reason,
                **({"patterns": structure_pattern_results(patterns, (), reason)} if patterns else {})}

    if not equations:
        return unavailable("No saved target prediction equation")
    schema = prediction_schema(record)
    components, value_trees = [], []
    for index, equation in enumerate(equations):
        try:
            source, variables = source_equation(equation, schema)
            tree = expanded_equation(source)
        except (ValueError, KeyError, NotImplementedError, OverflowError) as exc:
            return unavailable(str(exc))
        value = inspect_equation({key: val for key, val in tree.items() if key != "guards"}, variables)
        guards = []
        for guard in tree.get("guards", []):
            check = inspect_equation({**tree, "ast": guard["expression"], "guards": []}, variables)
            guards.append({"relation": guard["relation"], "operators": sorted(check["operators"]),
                           "inputs": [var["column"] for var in variables if var["id"] in check["variables"]]})
        components.append({"equation_index": index, "operators": sorted(value["operators"]), "guards": guards,
                           "inputs": [var["column"] for var in variables if var["id"] in value["variables"]]})
        if patterns:
            value_trees.append((tree["ast"], {var["id"]: var["column"] for var in variables}))
    return {"status": "ok", "components": components,
            **({"patterns": structure_pattern_results(patterns, value_trees),
                "pattern_scope": "Exact ordered syntax in original public-input value trees; guards are reported separately"}
               if patterns else {})}


def _term_values(equation, record, context, arrays, schema, reference=None, *, observed_admitted=None,
                 reference_admitted=None):
    return sample_parts(equation, record, context, arrays["selection_X"], arrays["selection_ids"], schema, reference,
                        observed_admitted=observed_admitted, reference_admitted=reference_admitted)


def sample_parts(equation, record, context, observed_X, sample_ids, schema, reference=None, *, partition="selection",
                 observed_admitted=None, reference_admitted=None):
    """Evaluate query/observation parts with separate operand and whole masks."""
    expanded = expanded_equation(equation)
    descriptors = describe_parts(equation, context["variables"], context["target"])
    nodes = [item["equation"]["ast"] for item in descriptors]
    additive = len(nodes) > 1 and all(item["role"] == "additive_term" for item in descriptors)
    if not additive and expanded["ast"].get("op") == "div":
        nodes, names = expanded["ast"]["args"], ["numerator", "denominator"]
        scope = "Numerator/denominator values in working coordinates; not additive contributions"
    else:
        names = [f"term{i + 1}" for i in range(len(nodes))]
        scope = "Syntactic additive terms in working coordinates" if additive else "Whole nested expression; no additive decomposition"
    X = np.vstack([reference, observed_X]) if reference is not None else observed_X
    offset = int(reference is not None)
    applicable = prediction_schema(record)
    admitted = input_membership(observed_X, applicable) if observed_admitted is None else observed_admitted
    if reference is not None:
        reference_mask = input_membership(reference, applicable) if reference_admitted is None else [reference_admitted]
        admitted = np.concatenate([reference_mask, admitted])
    whole_values, input_valid, expression_valid, target_valid = _prediction_evaluation(record, X, input_admitted=admitted)
    whole_valid = input_valid & expression_valid & target_valid
    terms, raw = [], []
    for descriptor, name, node in zip(descriptors, names, nodes, strict=True):
        part = {key: value for key, value in expanded.items() if key != "guards"} | {"ast": node}
        values = evaluate(part, X, context["variables"])
        operand_valid = input_valid & np.isfinite(values)
        comparison_valid = operand_valid & whole_valid
        spec, errors = equation_unit(part, context["variables"])
        label = coherent_unit_label(spec) if spec is not None and not errors else None
        unit_evidence = infer_quantity_unit(expanded, context["variables"], context["target"], node)
        if unit_evidence["status"] == "unique":
            label = unit_evidence["unit"]
        selection_values, selected = values[offset:], operand_valid[offset:]
        term = {
            "name": name,
            "component_id": descriptor["id"], "ast_path": descriptor["ast_path"],
            "role": descriptor["role"], "sign": descriptor["sign"],
            "formula": equation_text(part, [{**v, "column": v["column"] + "_work"} for v in context["variables"]], parameter_names=True),
            "formula_coordinates": "working", "coordinates": "working", "unit": label,
            "partition": partition, "sample_ids": list(sample_ids),
            "values": _finite_values(selection_values, operand_valid[offset:]),
            "input_valid": input_valid[offset:].tolist(), "operand_valid": operand_valid[offset:].tolist(),
            "whole_prediction_valid": whole_valid[offset:].tolist(), "comparison_valid": comparison_valid[offset:].tolist(),
            "min": float(selection_values.min()) if len(selected) and selected.all() else None,
            "max": float(selection_values.max()) if len(selected) and selected.all() else None,
            "n_valid": int(selected.sum()), "n_rows": len(observed_X),
            "unit_evidence": {**unit_evidence, "working_equation_sha256": value_digest(equation)},
            "meaning": "Representation-dependent numerical part. Operand validity and whole-prediction validity are separate; not physical importance",
        }
        if reference is not None:
            relative_valid = selected & operand_valid[0]
            with np.errstate(all="ignore"):
                relative = selection_values - values[0]
            relative_valid &= np.isfinite(relative)
            relative_comparison_valid = relative_valid & comparison_valid[offset:] & comparison_valid[0]
            term.update(reference_value=float(values[0]) if operand_valid[0] else None,
                        reference_valid=bool(operand_valid[0]), reference_whole_prediction_valid=bool(whole_valid[0]),
                        reference_comparison_valid=bool(comparison_valid[0]),
                        relative_values=_finite_values(relative, relative_valid), relative_valid=relative_valid.tolist(),
                        relative_comparison_valid=relative_comparison_valid.tolist(),
                        relative_meaning="Term(x) minus term(explicit reference), in the same working quantity; not a ratio")
        terms.append(term)
        raw.append(values)
    match = None
    if additive:
        with np.errstate(all="ignore"):
            summed = sum(raw)
            difference = whole_values - summed
        valid = whole_valid & np.isfinite(summed) & np.isfinite(difference)
        match = {
            "n_valid": int(valid[offset:].sum()), "n_rows": len(observed_X), "coordinates": "working",
            "residual": _finite_values(difference[offset:], valid[offset:]), "valid": valid[offset:].tolist(),
            "max_roundoff_difference": float(abs(difference[valid]).max()) if valid.any() else None,
            "meaning": "Original whole prediction minus sum of syntactic terms; Float reconstruction error, not an unexplained mechanism",
        }
        if reference is not None:
            with np.errstate(all="ignore"):
                relative_residual = (whole_values[offset:] - whole_values[0]) - sum(v[offset:] - v[0] for v in raw)
            relative_valid = valid[offset:] & valid[0] & np.isfinite(relative_residual)
            match.update(relative_residual=_finite_values(relative_residual, relative_valid), relative_valid=relative_valid.tolist())
    return terms, scope, match


def _path_bands(results, paths, ids):
    """Summarize the same explicit candidate cohort at every saved public path point."""
    by_id = {item["id"]: item for item in results}
    for specification, _ in paths:
        identity = specification["path_identity"]
        cohort = [next((path for path in by_id.get(subject, {}).get("paths", [])
                        if path.get("id") == specification["id"] and path.get("path_identity") == identity), None) for subject in ids]
        binding = {"path_id": specification["id"], "path_identity": identity, "subject_ids": ids,
                   "scope": "Min/max and population variance of the same frozen candidate predictions at common declared inputs. Train shading is the marginal range of the swept input."}
        if any(path is None for path in cohort):
            yield {**binding, "outcome": "unavailable", "reason": "A declared candidate lacks a frozen numerical response for this path"}
            continue
        unit = cohort[0]["unit"]
        if any(path["source_points"] != specification["source_points"] or path["unit"] != unit for path in cohort):
            raise ValueError("Candidate range requires an identical ordered public grid and output unit")
        rows = []
        for i, point in enumerate(specification["source_points"]):
            valid = [subject for subject, path in zip(ids, cohort, strict=True) if path["valid"][i]]
            row = {"point_index": i, "source_point": point, "lower": None, "upper": None, "variance": None,
                   "valid": len(valid) == len(ids), "valid_subject_ids": valid}
            if row["valid"]:
                values = np.asarray([path["prediction"][i] for path in cohort], dtype=float)
                scale = float(np.max(np.abs(values)))
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    spread = float(np.var(values / scale)) if scale else 0.0
                    variance = float((np.sqrt(spread) * scale) ** np.float64(2))
                row.update(lower=float(values.min()), upper=float(values.max()),
                           variance=variance if np.isfinite(variance) and (variance != 0 or spread == 0) else None)
            else:
                row["reason"] = "At least one member of the declared cohort has no valid prediction"
            rows.append(row)
        yield {**binding, "outcome": "ok", "unit": unit, "rows": rows}


def run(context, records, rows, arrays, directory, options):
    from ...formula import _sample_surfaces, _surface_inputs
    from ..comparative import comparative_evidence
    from ..sensitivity import sobol_indices

    schema = interpretation_schema(context)
    interval = _rational_request(options, schema)
    paths = _paths(context, options, schema)
    surface_specs = _surface_inputs(schema, options.get("surfaces", []))
    columns = [v["column"] for v in input_variables(schema)]
    if paths:
        train_public = source_public(arrays["train_X"], schema, source=arrays["train_source_X"])
        for spec, _ in paths:
            spec["reference_geometry"] = input_reference_geometry(train_public, spec["source_points"], columns)
    reference_public, reference, reference_points = options.get("reference"), None, None
    if reference_public is not None:
        if not isinstance(reference_public, dict) or set(reference_public) != set(columns):
            raise ValueError("Reference must explicitly fix every original column")
        reference_points = [[reference_public[c] for c in columns]]
        reference, _ = public_points(reference_points, schema)
    input_units = observation_columns(context)["input_units"]
    results = []
    for index, (record, row) in enumerate(zip(records, rows, strict=True)):
        if options.get("ids") and record["id"] not in options["ids"]:
            continue
        equations = prediction_equations(record)
        conditions = [dict(condition, equation_index=i, component="prediction")
                      for i, equation in enumerate(equations)
                      for condition in _conditions(equation, index, context["variables"], arrays, schema)]
        structure = [_structure(eq, context["variables"]) for eq in equations]
        if record["kind"] == "implicit":
            residual_variables = [*context["variables"], {"id": "target", **context["target"]}]
            conditions.extend(dict(condition, component="implicit_residual") for condition in
                              _conditions(record["residual"], index, residual_variables, arrays, schema, residual=True))
            structure.append({**_structure(record["residual"], residual_variables), "component": "implicit_residual"})
        item = {
            "id": record["id"], "subject": record.get("subject"), "outcome": "ok", "mathematics": [],
            "structure": structure, "public_structure": _public_structure(record, equations, options.get("structure_patterns", ())),
            "terms": [], "paths": [], "conditions": conditions,
            "identifiability": "Prediction error does not establish parameter/structure identifiability; optional fixed-structure profiles retain their assumptions",
            "output_coordinate": deepcopy((schema.get("unit_coordinates") or {}).get("columns", {}).get(schema["target"]["column"])),
            **{key: deepcopy(row[key]) for key in ("coefficient_unit_inference", "component_coefficient_units") if key in row},
        }
        if reference_public is not None:
            item.update(reference=reference_public,
                        reference_input_units={variable["column"]: public_unit(schema, variable) for variable in input_variables(schema)},
                        reference_scope="Explicit public input point; relative terms are differences from this point only")
        if interval is not None:
            item["rational_interval"] = [dict(_rational_interval(eq, schema, row.get("applicable_schema", {}), interval),
                                              equation_index=i, subject=record.get("subject")) for i, eq in enumerate(equations)]
        failure = prerequisite_failure(record, row)
        reference_admitted = None
        if record["kind"] == "explicit":
            item["mathematics"] = _mathematics(expanded_equation(equations[0]))
            if not failure:
                admitted = observed_input_valid(
                    prediction_schema(record), arrays["selection_X"], arrays["selection_source_X"],
                    arrays["selection_input_text"], units=input_units,
                )
                if "selection_input_observation_valid" in arrays:
                    admitted &= arrays["selection_input_observation_valid"]
                if reference is not None:
                    _, _, _, reference_valid, _ = public_prediction(record, reference, schema, source_points=reference_points)
                    reference_admitted = bool(reference_valid[0])
                item["terms"], item["decomposition_scope"], item["term_sum_check"] = _term_values(
                    equations[0], record, context, arrays, schema, reference,
                    observed_admitted=admitted, reference_admitted=reference_admitted,
                )
        elif record["kind"] == "ensemble":
            item["mathematics"] = ["Frozen ensemble execution view; members, weights and duplicate identities retained",
                                   "Structural quantiles are not observation intervals or mechanism probabilities"]
            item["decomposition_scope"] = "No additive attribution across different member formulas"
        elif record["kind"] == "implicit":
            item["mathematics"] = ["Implicit R(X,y)=0; arbitrary residual scale is not a cross-relation target loss"]
        formal = None
        if record["kind"] in {"explicit", "native_result"}:
            from ...formula import (
                _COMPARISON_SETTINGS,
                analyze_formula,
                read_formula_analysis,
            )

            try:
                formal = study_formula(record, context)
            except ValueError as error:
                if "math" in options:
                    item["math"] = {"outcome": "unavailable", "reason": str(error)}
            else:
                if record["kind"] == "native_result":
                    item["mathematics"] = _mathematics(expanded_equation(formal["equation"]))
                    item["structure"] = [_structure(formal["equation"], formal["schema"]["variables"])]
                    item["formal_semantics"] = deepcopy(formal["source"]["formal_semantics"])
                    item["native_admission"] = deepcopy(formal["source"]["native_admission"])
                    item["native_output_id"] = formal["source"]["native_output_id"]
                if "math" in options:
                    math_directory = Path(directory) / "math" / f"{index:03d}"
                    mathematical_options = deepcopy(options["math"])
                    known = {candidate["id"]: candidate for candidate in records}
                    mathematical_options["compare"] = [
                        {"source": study_formula(known[reference["subject"]], context),
                         **{key: deepcopy(reference[key]) for key in _COMPARISON_SETTINGS if key in reference}}
                        for reference in mathematical_options.get("compare", [])]
                    analyze_formula({"source": formal, "options": mathematical_options}, run_dir=math_directory)
                    _, item["math"] = read_formula_analysis(math_directory)
                    item["math_artifacts"] = math_directory.relative_to(Path(directory)).as_posix()
        if failure or not equations:
            reason = failure or record.get("prediction_unavailable_reason", record.get("unavailable_reason", "No X-only prediction"))
            if formal is not None and record["kind"] == "native_result":
                item.update(numerical_outcome="unavailable", numerical_reason=reason)
                item["paths"] = [{"id": spec["id"], "outcome": "unavailable", "reason": reason} for spec, _ in paths]
            else:
                item.update(outcome="unavailable", reason=reason)
            if "sobol" in options:
                item["sobol"] = {**sobol_indices(options["sobol"], None, schema), "reason": reason}
            if surface_specs:
                item["surfaces"] = [{"id": surface["id"], "outcome": "unavailable", "reason": reason,
                                    "request_index": index, "request": deepcopy(request)}
                                    for index, (surface, _, _, _, request) in enumerate(surface_specs)]
        else:
            if "sobol" in options:
                item["sobol"] = sobol_indices(options["sobol"], Prediction(record, {}), schema)
            if surface_specs:
                item["surfaces"] = _sample_surfaces(record, schema, surface_specs)
            for spec, X in paths:
                path = _evaluated_path(record, schema, spec, X)
                add_path_rates(record, X, spec, schema, path)
                if record["kind"] == "explicit":
                    path["terms"], path["decomposition_scope"], path["term_sum_check"] = sample_parts(
                        equations[0], record, context, X, [f"{spec['id']}:{i}" for i in range(len(X))],
                        schema, reference, partition="explicit_path", observed_admitted=np.asarray(path["input_valid"], dtype=bool),
                        reference_admitted=reference_admitted,
                    )
                item["paths"].append(path)
        results.append(item)
    result = {
        "outcome": "ok" if any(r["outcome"] == "ok" for r in results) else "unavailable",
        "result_kind": "interpretation.readout/v3", "results": results,
        "condition_scope": "Per-operand finite checks at frozen observation rows; not continuity or global validity between points",
        "data_role": "Train/Selection conditions, Selection absolute term values, explicit references/paths only; no Final",
        "options": options,
        "meaning": "Mathematical/model-property evidence only; representation-dependent parts, no inferred mechanism or causal attribution",
    }
    if options.get("candidate_band"):
        result["path_bands"] = list(_path_bands(results, paths, options["ids"]))
    if {"distance", "sensitivity_fingerprint", "disagreement"} & options.keys():
        result.update(comparative_evidence(options, records, results, schema, paths, surface_specs))
    if any(item["terms"] for item in results):
        result["term_inputs"] = {
            "role": "Selection", "columns": columns,
            "input_units": {variable["column"]: public_unit(schema, variable) for variable in input_variables(schema)},
            "source_points": source_public(arrays["selection_X"], schema,
                                            source=arrays["selection_source_X"]).tolist(),
            "sample_ids": arrays["selection_ids"].tolist(),
        }
    requests = answer_requests(context, options)
    if "answer_requests" in context and context["answer_requests"] != requests:
        raise ValueError("Worker interpretation questions differ from the frozen request")
    result["answers"] = saved_answers(result, requests, answer_targets(records, options))
    return result
