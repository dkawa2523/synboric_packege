"""Shared-domain distances and sensitivity for already sampled frozen equations."""

from itertools import combinations_with_replacement
from math import frexp, fsum, isclose, isfinite, ldexp
from sys import float_info

import numpy as np

from ..coordinates import prediction_schema, source_equation
from ..data import input_variables, model_output, public_unit, value_digest
from ..expression_graph import expanded_equation
from ..hypotheses import prediction_equations
from ..units import output_difference


def _number(value):
    return type(value) in (int, float) and abs(value) <= float_info.max and isfinite(value)


def validate_comparative_options(options, schema, paths, surfaces):
    """Resolve references to declared coordinate sets and analytic derivatives before work starts."""
    path_records = {}
    for path, _ in paths:
        column = next((name for name, direction in path["direction"].items() if direction), None)
        path_records[path["id"]] = [[column] * order for order in path.get("analytic_orders", [])]
    surface_records = {surface["id"]: surface.get("derivatives", []) for surface in surfaces}
    available = {"path": path_records, "surface": surface_records}
    input_units = {variable["column"]: public_unit(schema, variable) for variable in input_variables(schema)}
    output_unit = public_unit(schema, schema["target"])
    ids = options.get("ids", [])

    def scale(spec, unit):
        return (isinstance(spec, dict) and set(spec) == {"value", "unit"} and unit
                and spec["unit"] == unit and _number(spec["value"]) and spec["value"] > 0)

    for field in ("distance", "sensitivity_fingerprint"):
        if field not in options:
            continue
        request = options[field]
        distance = field == "distance"
        allowed = {"domains", "input_scales", "output_scale"} | ({"structure"} if distance else set())
        if not isinstance(request, dict) or set(request) - allowed or len(ids) < (2 if distance else 1):
            raise ValueError(f"{field} requires a declaration and explicit frozen IDs")
        structure = request.get("structure", False)
        domains = request.get("domains", [])
        if (type(structure) is not bool or not isinstance(domains, list) or not (structure or domains)
                or (not domains and set(request) - {"structure", "domains"})):
            raise ValueError(f"{field} needs at least one domain or explicit structure distance")
        required_inputs, domain_keys = set(), set()
        for domain in domains:
            if (not isinstance(domain, dict) or not {"kind", "id"} <= set(domain) <= {"kind", "id", "derivatives"}
                    or domain["kind"] not in ("path", "surface") or not isinstance(domain["id"], str)
                    or domain["id"] not in available[domain["kind"]]
                    or (domain["kind"], domain["id"]) in domain_keys):
                raise ValueError(f"{field} domains must reference unique declared path or surface IDs")
            domain_keys.add((domain["kind"], domain["id"]))
            derivatives = domain.get("derivatives", [])
            if (not isinstance(derivatives, list) or (not distance and not derivatives)
                    or any(order not in available[domain["kind"]][domain["id"]] for order in derivatives)
                    or len({tuple(order) for order in derivatives}) != len(derivatives)):
                raise ValueError(f"{field} derivatives must be unique analytic derivative sequences declared on the domain")
            required_inputs.update(column for order in derivatives for column in order)
        if domains and not scale(request.get("output_scale"), output_unit):
            raise ValueError(f"{field} requires a finite positive output increment scale in the public unit")
        inputs = request.get("input_scales", {})
        if (not isinstance(inputs, dict) or set(inputs) != required_inputs
                or not all(scale(spec, input_units[name]) for name, spec in inputs.items())):
            raise ValueError(f"{field} requires a finite positive public increment scale for each derivative input")

    if "disagreement" in options:
        request = options["disagreement"]
        if not isinstance(request, dict) or set(request) - {"surfaces", "weights"} or len(ids) < 2:
            raise ValueError("disagreement requires at least two explicit frozen IDs and a surface declaration")
        requested = request.get("surfaces")
        if (not isinstance(requested, list) or not requested
                or any(not isinstance(name, str) or name not in surface_records for name in requested)
                or len(set(requested)) != len(requested) or not output_unit):
            raise ValueError("disagreement requires unique declared surface IDs and a known public output unit")
        if "weights" in request:
            weights = request["weights"]
            if (not isinstance(weights, dict) or set(weights) != set(ids)
                    or any(not _number(value) or not 0 <= value <= 1 for value in weights.values())
                    or not isclose(fsum(weights.values()), 1.0, abs_tol=1e-12, rel_tol=0.0)):
                raise ValueError("disagreement weights must label every frozen subject and be nonnegative and sum to one")


# Bounded exact ordered tree edit (unit insertion/deletion/relabel); unlike a
# subtree alignment, removing a node promotes its children in their order.
_MAX_TREE_EDIT_CELLS = 2_000_000


def _ordered_tree(record):
    equations = prediction_equations(record)
    if len(equations) != 1 or record["kind"] != "explicit":
        return None, "An explicit single public-coordinate value AST is required"
    try:
        equation, variables = source_equation(equations[0], prediction_schema(record))
        tree = expanded_equation(equation)["ast"]
        names = {variable["id"]: variable["column"] for variable in variables}
        parameters, labels, starts = {}, [None], [0]

        def visit(node):
            if "op" in node:
                label = ("operator", node["op"])
            elif "var" in node:
                label = ("input", names[node["var"]])
            elif "param" in node:
                label = ("coefficient", parameters.setdefault(node["param"], len(parameters)))
            else:
                label = ("literal", node["const"])
            start = len(labels)
            for child in node.get("args", []):
                visit(child)
            labels.append(label)
            starts.append(start)

        visit(tree)
    except (ValueError, KeyError, NotImplementedError, OverflowError) as error:
        return None, str(error)
    root_by_start = {start: end for end, start in enumerate(starts) if end}
    return (labels, starts, sorted(root_by_start.values())), None


def _tree_edit(left, right):
    labels_a, start_a, roots_a = left
    labels_b, start_b, roots_b = right
    if labels_a == labels_b and start_a == start_b:
        return 0, 0
    cells_a = sum(end - start_a[end] + 1 for end in roots_a)
    cells_b = sum(end - start_b[end] + 1 for end in roots_b)
    cells = cells_a * cells_b
    if cells > _MAX_TREE_EDIT_CELLS:
        return None, cells
    trees = [[0] * len(labels_b) for _ in labels_a]
    for end_a in roots_a:
        first_a = start_a[end_a] - 1
        for end_b in roots_b:
            first_b = start_b[end_b] - 1
            forest = [list(range(end_b - first_b + 1))] + [
                [i] + [0] * (end_b - first_b) for i in range(1, end_a - first_a + 1)]
            for a in range(first_a + 1, end_a + 1):
                i = a - first_a
                for b in range(first_b + 1, end_b + 1):
                    j = b - first_b
                    edit = min(forest[i - 1][j], forest[i][j - 1]) + 1
                    if start_a[a] == first_a + 1 and start_b[b] == first_b + 1:
                        forest[i][j] = trees[a][b] = min(edit, forest[i - 1][j - 1] + (labels_a[a] != labels_b[b]))
                    else:
                        forest[i][j] = min(edit, forest[start_a[a] - first_a - 1][start_b[b] - first_b - 1] + trees[a][b])
    return trees[-1][-1], cells


def _structural_rows(ids, records):
    trees = {identifier: _ordered_tree(records[identifier]) for identifier in ids}
    known_hashes = {identifier: value_digest(tree[:2]) for identifier, (tree, _) in trees.items() if tree is not None}
    for left, right in combinations_with_replacement(ids, 2):
        a, problem_a = trees[left]
        b, problem_b = trees[right]
        row = {"metric": "structure", "domain_kind": None, "domain_id": None, "domain_identity": None,
               "derivative_columns": [], "left": left, "right": right, "unit": "1", "n_total": None, "n_used": None}
        if a is None or b is None:
            reasons = {key: reason for key, reason in ((left, problem_a), (right, problem_b)) if reason}
            yield {**row, "status": "unavailable", "value": None,
                   "reason": "At least one frozen subject has no comparable value AST", "subject_reasons": reasons}
            continue
        sizes = [len(tree[0]) - 1 for tree in (a, b)]
        edits, cells = _tree_edit(a, b)
        available = edits is not None
        yield {**row, "status": "ok" if available else "unavailable", "value": edits / max(sizes) if available else None,
               "reason": None if available else f"Ordered forest edit requires {cells:,} cells above the {_MAX_TREE_EDIT_CELLS:,}-cell pair budget",
               "edits": edits, "node_counts": sizes, "ordered_forest_cells": cells,
               "ordered_tree_sha256": [known_hashes[left], known_hashes[right]]}


def _scaled(value, factors, divisor):
    """Apply positive factors without intermediate overflow or underflow."""
    if not value:
        return 0.0
    mantissa, exponent = frexp(value)
    for factor in factors:
        part, power = frexp(factor)
        mantissa *= part
        exponent += power
    part, power = frexp(divisor)
    try:
        result = ldexp(mantissa / part, exponent - power)
    except OverflowError:
        return None
    return result if isfinite(result) and result != 0.0 else None


def _rms(left, right, factors, divisor):
    if right is None:
        values, extra = left, []
    else:
        with np.errstate(over="ignore"):
            values = left - right
        extra = []
        if not np.isfinite(values).all():
            scale = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))))
            values, extra = left / scale - right / scale, [scale]
    scale = float(np.max(np.abs(values)))
    rms = float(np.sqrt(np.mean(np.square(values / scale)))) if scale else 0.0
    return _scaled(rms, [scale, *extra, *factors], divisor)


def _support(ids, owners, template, kind, columns):
    """One intersection mask for every subject/pair within the same metric and domain."""
    masks, values, failures = [], {}, {}
    count = len(template["source_points"])
    for identifier in ids:
        sample = next((item for item in owners[identifier].get(kind + "s", [])
                       if item["id"] == template["id"]), {})
        if sample.get(kind + "_identity") != template[kind + "_identity"]:
            failures[identifier] = sample.get("reason") or owners[identifier].get("reason") or "Saved domain samples are unavailable"
            masks.append(np.zeros(count, dtype=bool))
            continue
        if columns:
            entries = sample.get("analytic_derivatives" if kind == "path" else "derivatives", [])
            derivative = next((entry for entry in entries if entry["columns"] == columns), None)
            if derivative is None:
                failures[identifier] = "The requested analytic derivative is unavailable"
                masks.append(np.zeros(count, dtype=bool))
                continue
            values[identifier] = np.asarray(derivative["values"], dtype=float)
            mask = derivative["valid"]
            if not any(mask):
                failures[identifier] = next((reason for reason in derivative["invalid_reason"] if reason),
                                            "No valid analytic derivative on the declared points")
        else:
            values[identifier] = np.asarray(sample["working_prediction"], dtype=float)
            mask = sample["valid"]
            if not any(mask):
                failures[identifier] = "No valid public response on the declared points"
        masks.append(np.asarray(mask, dtype=bool) & np.isfinite(values[identifier]))
    return masks, values, failures


def _metric(columns, *, distance):
    if distance:
        return "derivative" if columns else "semantic"
    if len(columns) == 1:
        return "sensitivity"
    return "curvature" if columns[0] == columns[1] else "interaction"


def _metric_rows(request, ids, owners, templates, schema, *, distance):
    supports, rows = [], []
    for domain in request.get("domains", []):
        kind, name = domain["kind"], domain["id"]
        template = templates[kind][name]
        for columns in ([[]] if distance else []) + domain.get("derivatives", []):
            masks, values, failures = _support(ids, owners, template, kind, columns)
            common = np.logical_and.reduce(masks)
            points = np.flatnonzero(common).tolist()
            binding = {"domain_kind": kind, "domain_id": name, "domain_identity": template[kind + "_identity"],
                       "derivative_columns": columns, "n_total": len(common), "n_used": len(points), "unit": "1"}
            supports.append({**binding, "used_point_indices": points,
                             "valid_counts": {identifier: int(mask.sum()) for identifier, mask in zip(ids, masks, strict=True)},
                             "subject_reasons": failures})
            if distance:
                targets = [{"left": left, "right": right} for left, right in combinations_with_replacement(ids, 2)]
            else:
                targets = [{"subject_id": identifier} for identifier in ids]
            metric = _metric(columns, distance=distance)
            factors = [request["input_scales"][column]["value"] for column in columns]
            if not columns:
                factors = [abs(output_difference(1.0, schema))]
            for target in targets:
                value = None
                if points:
                    a = values[target["left"] if distance else target["subject_id"]][common]
                    b = values[target["right"]][common] if distance else None
                    value = _rms(a, b, factors, request["output_scale"]["value"])
                rows.append({**binding, **target, "metric": metric, "value": value,
                             "status": "ok" if value is not None else "unavailable",
                             "reason": None if value is not None else ("No common valid point in the frozen subject cohort"
                                        if not points else "The normalized RMS is not representable")})
    return supports, rows


def _spread(values, weights, schema):
    scale = float(np.max(np.abs(values)))
    normalized = values / scale if scale else values
    # Center the differences before squaring. A large common offset should not
    # contribute to the model spread when the center rounds in working units.
    with np.errstate(over="ignore"):
        gaps = values - values[0]
    gap_scale = float(np.max(np.abs(gaps)))
    if not isfinite(gap_scale):
        gaps, gap_scale = normalized - normalized[0], scale
    elif gap_scale:
        gaps = gaps / gap_scale
    center = float(np.dot(weights, gaps))
    rms = float(np.linalg.norm(np.sqrt(weights) * (gaps - center)))
    try:
        mean = model_output(float(np.clip(np.dot(weights, normalized), normalized.min(), normalized.max()) * scale), schema)
        spread = _scaled(rms, [gap_scale, abs(output_difference(1.0, schema))], 1.0)
    except ValueError:
        return None, None
    return mean, spread


def comparative_evidence(options, records, results, schema, paths, surfaces):
    """Project common samples into requested metrics before results are saved."""
    ids = options["ids"]
    owners = {item["id"]: item for item in results}
    templates = {"path": {path["id"]: path for path, _ in paths},
                 "surface": {surface["id"]: surface for surface, *_ in surfaces}}
    result = {}
    for field in ("distance", "sensitivity_fingerprint"):
        if field not in options:
            continue
        request = options[field]
        distance = field == "distance"
        supports, rows = _metric_rows(request, ids, owners, templates, schema, distance=distance)
        scope = "Equal-weight RMS on the common valid subset of each declared domain and quantity."
        structure_scope = None
        if request.get("structure"):
            rows.extend(_structural_rows(ids, {item["id"]: item for item in records}))
            structure_scope = ("Ordered public value AST after expansion. Divide the unit-cost node insertion, deletion and "
                               "relabeling count by the larger node count. Coefficient names are numbered in first occurrence order. "
                               "Guards and coefficient values remain separate.")
        result[field] = {"request": request, "subject_ids": ids, "supports": supports, "rows": rows,
                         "scope": scope if supports else structure_scope,
                         **({"structure_scope": structure_scope, "max_ordered_forest_cells": _MAX_TREE_EDIT_CELLS} if structure_scope else {})}
    if "disagreement" in options:
        request = options["disagreement"]
        declared = request.get("weights") or dict.fromkeys(ids, 1.0 / len(ids))
        total = fsum(declared.values())
        weights = {identifier: declared[identifier] / total for identifier in ids}
        contributing = [identifier for identifier in ids if weights[identifier] > 0]
        numeric_weights = np.asarray([weights[identifier] for identifier in contributing], dtype=float)
        grids = []
        for name in request["surfaces"]:
            template = templates["surface"][name]
            masks, values, failures = _support(ids, owners, template, "surface", [])
            columns = template["source_columns"]
            rows = []
            for i, point in enumerate(template["source_points"]):
                valid_ids = [identifier for identifier, mask in zip(ids, masks, strict=True) if mask[i]]
                mean, spread = (None, None)
                complete = set(contributing) <= set(valid_ids)
                if complete:
                    mean, spread = _spread(np.asarray([values[identifier][i] for identifier in contributing]), numeric_weights, schema)
                valid = mean is not None and spread is not None
                rows.append({"point_index": i, "point": dict(zip(columns, point, strict=True)),
                             "input_reading": dict(zip(columns, template["input_readings"][i], strict=True)), "mean": mean, "spread": spread,
                             "valid": valid, "valid_subject_ids": valid_ids, "reason": None if valid else (
                                 "At least one positive-weight subject is invalid at the point" if not complete
                                 else "The public mean or spread is not representable")})
            grids.append({**{key: template[key] for key in ("surface_identity", "axes", "at", "input_units", "input_reading_units", "source_columns",
                                                           "grid_shape", "unit")}, "surface_id": name, "weights": weights,
                          "subject_ids": ids, "rows": rows, "n_total": len(rows), "n_used": sum(row["valid"] for row in rows),
                          "subject_reasons": failures})
        result["disagreement"] = {"request": request, "subject_ids": ids, "grids": grids,
                                  "scope": "Weighted prediction mean and population standard deviation at common declared "
                                           "points of all positive-weight subjects. Validity of zero-weight subjects is retained. "
                                           "Weights express the declared comparison "
                                           "design. Predictive uncertainty and experiment feasibility require separate evidence."}
    return result


def validate_comparative_evidence(result, request):
    """Check saved answer membership and shared support without model execution."""
    ids = request.get("ids", [])
    options = result.get("options", {})
    for field in ("distance", "sensitivity_fingerprint", "disagreement", "sobol"):
        if options.get(field) != request.get(field):
            raise ValueError(f"Saved {field} options differ from the original request")

    for field in ("distance", "sensitivity_fingerprint"):
        evidence = result.get(field)
        spec = request.get(field)
        if spec is None and evidence is None:
            continue
        if (not isinstance(evidence, dict) or evidence.get("request") != spec or evidence.get("subject_ids") != ids
                or not isinstance(evidence.get("rows"), list) or not isinstance(evidence.get("supports"), list)):
            raise ValueError(f"Saved {field} evidence differs from its request or frozen subjects")
        distance = field == "distance"
        expected = [(domain["kind"], domain["id"], columns)
                    for domain in spec.get("domains", [])
                    for columns in ([[]] if distance else []) + domain.get("derivatives", [])]
        supports = evidence["supports"]
        targets = [{"left": left, "right": right} for left, right in combinations_with_replacement(ids, 2)] if distance else [
            {"subject_id": identifier} for identifier in ids]
        domains, planned = [], []
        for support in supports:
            kind, identifier, columns = (support[key] for key in ("domain_kind", "domain_id", "derivative_columns"))
            domains.append((kind, identifier, columns))
            points, counts = support["used_point_indices"], support["valid_counts"]
            count = support["n_total"]
            if (type(count) is not int or count <= 0 or any(type(point) is not int or not 0 <= point < count for point in points)
                    or points != sorted(set(points)) or support["n_used"] != len(points) or set(counts) != set(ids)
                    or any(type(n) is not int or not len(points) <= n <= count for n in counts.values())):
                raise ValueError(f"Saved {field} has invalid domain support")
            sample_masks = []
            for owner in result["results"]:
                if owner["id"] not in ids:
                    continue
                sample = next((saved for saved in owner.get(kind + "s", []) if saved["id"] == identifier), {})
                if sample.get(kind + "_identity") is None:
                    expected_mask = []
                elif sample[kind + "_identity"] != support["domain_identity"] or len(sample["source_points"]) != count:
                    raise ValueError(f"Saved {field} is not bound to its domain samples")
                elif columns:
                    entry = next((entry for entry in sample.get("analytic_derivatives" if kind == "path" else "derivatives", [])
                                  if entry["columns"] == columns), {})
                    expected_mask = entry.get("valid", [])
                else:
                    expected_mask = sample["valid"]
                if counts[owner["id"]] != sum(expected_mask):
                    raise ValueError(f"Saved {field} differs from its subject sample mask")
                sample_masks.append(expected_mask or [False] * count)
            if len(sample_masks) != len(ids) or np.flatnonzero(np.logical_and.reduce(sample_masks)).tolist() != points:
                raise ValueError(f"Saved {field} lost its common support mask")
            binding = {key: support[key] for key in ("domain_kind", "domain_id", "domain_identity", "derivative_columns", "n_total", "n_used", "unit")}
            planned.extend({**binding, **target, "metric": _metric(columns, distance=distance)} for target in targets)
        if domains != expected:
            raise ValueError(f"Saved {field} does not cover its requested domain metrics")
        if distance and spec.get("structure"):
            planned.extend({**target, "metric": "structure", "unit": "1"} for target in targets)
        if len(planned) != len(evidence["rows"]):
            raise ValueError(f"Saved {field} rows do not cover the requested subjects and pairs")
        for binding, row in zip(planned, evidence["rows"], strict=True):
            value = row.get("value")
            if (any(row.get(key) != expected for key, expected in binding.items())
                    or row.get("status") not in ("ok", "unavailable")
                    or (row["status"] == "ok" and (not _number(value) or value < 0 or row.get("reason") is not None))
                    or (row["status"] == "unavailable" and (value is not None or not row.get("reason")))):
                raise ValueError(f"Saved {field} row has a bad subject, value, status or reason")

    disagreement = result.get("disagreement")
    spec = request.get("disagreement")
    if spec is not None or disagreement is not None:
        if (not isinstance(disagreement, dict) or disagreement.get("request") != spec or disagreement.get("subject_ids") != ids
                or [grid.get("surface_id") for grid in disagreement.get("grids", [])] != spec["surfaces"]):
            raise ValueError("Saved disagreement differs from the requested frozen cohort or grids")
        for grid in disagreement["grids"]:
            name = grid["surface_id"]
            samples = {owner["id"]: next((saved for saved in owner.get("surfaces", [])
                        if saved["id"] == name and saved.get("outcome") == "ok"), {}) for owner in result["results"]}
            weight_spec = spec.get("weights") or dict.fromkeys(ids, 1.0 / len(ids))
            total = fsum(weight_spec.values())
            if (grid["weights"] != {identifier: weight_spec[identifier] / total for identifier in ids}
                    or grid["subject_ids"] != ids or grid["n_total"] != len(grid["rows"])):
                raise ValueError("Saved disagreement weights, frozen subjects or row counts differ")
            contributing = {identifier for identifier in ids if grid["weights"][identifier] > 0}
            for sample in samples.values():
                if sample and (sample["surface_identity"] != grid["surface_identity"] or sample["unit"] != grid["unit"]
                               or len(sample["source_points"]) != grid["n_total"]):
                    raise ValueError("Saved disagreement is not bound to its source grids")
            for index, row in enumerate(grid["rows"]):
                valid_ids = [identifier for identifier in ids if samples[identifier] and samples[identifier]["valid"][index]]
                if (row["point_index"] != index or row["valid_subject_ids"] != valid_ids
                        or type(row["valid"]) is not bool or row["valid"] != (row.get("reason") is None)
                        or row["valid"] and (not contributing <= set(valid_ids) or not _number(row.get("mean"))
                                            or not _number(row.get("spread")) or row["spread"] < 0)
                        or any(row["point"] != dict(zip(sample["source_columns"], sample["source_points"][index], strict=True))
                               for sample in samples.values() if sample)):
                    raise ValueError("Saved disagreement has an invalid source point, mask or value")
            if grid["n_used"] != sum(row["valid"] for row in grid["rows"]):
                raise ValueError("Saved disagreement finite row count differs")

    for owner in result["results"]:
        sobol = owner.get("sobol")
        spec = request.get("sobol")
        if spec is None and sobol is None:
            continue
        if (not isinstance(sobol, dict) or sobol.get("request") != spec or owner["id"] not in ids
                or sobol.get("base_size") != spec["base_size"] or sobol.get("seed") != spec["seed"]
                or sobol.get("outcome") not in ("ok", "unavailable")
                or set(sobol.get("columns", [])) != set(spec["independent_uniform"])):
            raise ValueError("Saved Sobol evidence differs from its frozen subject or independent distribution")
        rows = sobol.get("rows", [])
        if (sobol["outcome"] == "ok" and ([row.get("column") for row in rows] != sobol["columns"]
                or any(not _number(row.get(key)) for row in rows for key in ("first_order", "total_order")))
                or sobol["outcome"] == "unavailable" and (rows or not sobol.get("reason"))):
            raise ValueError("Saved Sobol result has invalid indices or has lost its unavailable reason")
