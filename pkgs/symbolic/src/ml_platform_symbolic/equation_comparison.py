"""Compare saved evidence and compose explicit Selection studies; never fit or adopt."""

from __future__ import annotations

from copy import deepcopy
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .data import digest, read_json, value_digest, write_json
from .equation_evaluation.api import load_study
from .equation_evaluation.numerical import study_region_mask, train_range_labels
from .expression_graph import expanded_equation
from .hypotheses import prediction_equations
from .metrics import (
    _mark_pareto,
    comparison_risk_summary,
    comparison_weights,
    mean_squared_error_contrast,
    prediction_metrics,
    squared_error_contrast,
)
from .question_results import resolved_questions, same_quantity_binding, same_question
from .selection import COMPARISON_SCHEMA, SELECTION_REPRESENTATIVE_RULE, frozen_prediction_comparison
from .units import output_difference, public_unit


def compare_discoveries(prepared, root, *, study_plan=None, output_dir=None):
    """Evaluate discoveries in one frozen Selection study, then compare saved evidence."""
    from . import create_study, evaluate_equations, export_outputs
    from .data import load_prepared_run
    from .engines.runner import discovery_records
    from .equation_evaluation.api import open_study_evidence, validate_study_plan
    from .selection import select_representatives

    refs, _ = load_prepared_run(prepared)
    root = Path(root)
    saved_plan = read_json(refs["study_plan"]) if "study_plan" in refs else {}
    if study_plan is not None and "study_plan" in refs and value_digest(study_plan) != value_digest(saved_plan):
        raise ValueError("Study plan differs from the prepared run")
    plan = saved_plan if study_plan is None else study_plan
    validate_study_plan(plan)
    if {"prepared_run", "problem", "sources"} & set(plan):
        raise ValueError("The comparison uses this prepared problem and discovery sources")
    discoveries, summaries = discovery_records(refs, root)
    missing = [f"{engine}/{row['seed']}" for engine, rows in summaries.items()
               for row in rows if row["status"] == "not_run"]
    if missing:
        raise ValueError("Cannot compare missing discoveries: " + ", ".join(missing))
    study = create_study(
        {"purpose": "local_prediction", "question": "Compare equations on fixed Selection rows.",
         **plan, "prepared_run": refs["run"],
         "sources": [{"discovery": ref["summary"]} for ref in discoveries]},
        run_dir=root / "study")
    with open_study_evidence(study) as (_, records, rows, _):
        representative_ids = [record["id"] for record, _ in select_representatives(records, rows).values()]
    evaluations = []
    if representative_ids:
        evaluations.append(evaluate_equations(study, {'kind': 'interpretation', 'ids': representative_ids}, run_dir=root / "equation-conditions"))
    comparison = compare_equations(study, run_dir=root / "comparison", by_method=True, evaluations=evaluations)
    frozen = read_json(comparison / "comparison.json")
    output = export_outputs(comparison, output_dir=output_dir if output_dir is not None else root / "outputs")
    write_json(root / "comparison_summary.json", {
        "partition": "Selection", "final_accessed": False, "adoption_performed": False,
        "rule": frozen["display_rule"], "display_ids": frozen["display_ids"], "output": str(output),
        "study_plan_sha256": value_digest(plan), "all_candidates": str(study),
        "discovery_complete": all(row["status"] == "ok" for rows in summaries.values() for row in rows),
    })
    return output


def canonical(equation, *, scaffold=False):
    """Syntactic scaffold or frozen expression, never an algebraic/domain equivalence proof."""
    equation = expanded_equation(equation)
    parameters, names = equation["parameters"], {}

    def parameter(name):
        seen = set()
        while parameters[name].get("tied_to"):
            if name in seen:
                raise ValueError("Cyclic tied parameters")
            seen.add(name)
            name = parameters[name]["tied_to"]
        return name

    keys = {}

    def sorting_key(node):
        # Nested repr(list[str]) repeatedly quotes/escapes child strings and
        # grows exponentially with depth. Keep a bounded structural key instead.
        marker = id(node)
        if marker in keys:
            return keys[marker]
        if "param" in node:
            p = parameters[parameter(node["param"])]
            result = ("free",) if scaffold and p["trainable"] else ("const", float(p["value"]))
        elif "const" in node:
            result = ("const", float(node["const"]))
        elif "var" in node:
            result = ("var", node["var"])
        else:
            children = [sorting_key(c) for c in node["args"]]
            result = (node["op"], tuple(sorted(children) if node["op"] in {"add", "mul"} else children))
        keys[marker] = result
        return result

    def visit(node):
        if "param" in node:
            name = parameter(node["param"])
            p = parameters[name]
            if scaffold and p["trainable"]:
                names.setdefault(name, len(names))
                return ["free", names[name]]
            return ["const", float(p["value"])]
        if "const" in node:
            return ["const", float(node["const"])]
        if "var" in node:
            return ["var", node["var"]]
        children = node["args"]
        if node["op"] in {"add", "mul"}:
            children = sorted(children, key=sorting_key)
        return [node["op"], *[visit(c) for c in children]]

    return visit(equation["ast"])


def _finite(value):
    return float(value) if np.isfinite(value) else None


def _difference(left, right, left_valid, right_valid):
    joint = left_valid & right_valid & np.isfinite(left) & np.isfinite(right)
    with np.errstate(over="ignore", invalid="ignore"):
        difference = left - right
    valid = joint & np.isfinite(difference)
    return np.where(valid, difference, np.nan), joint, valid


def _question_comparisons(analyses, pair_subjects):
    """Compare saved questions across runs; identical copies retain every source reference."""
    saved = {}
    for analysis in analyses:
        if analysis["result"].get("outcome") != "ok":
            continue
        for index, question in enumerate(resolved_questions(analysis["result"])):
            if question["candidate_id"] not in pair_subjects:
                continue
            key = value_digest(question)
            entry = saved.setdefault(key, {"question": question, "sha256": key, "sources": []})
            version = question.get("inference_policy_version")
            policy = "current" if (
                analysis["result"].get("result_kind") == "evidence.profile/v1"
            ) else "external"
            entry["sources"].append({"analysis_path": analysis.get("path"),
                "analysis_sha256": analysis.get("sha256"), "question_index": index,
                "inference_policy_version": version, "inference_policy": policy})
    output = []
    for a, b in combinations(saved.values(), 2):
        left, right = a["question"], b["question"]
        if left["candidate_id"] == right["candidate_id"] or left.get("kind") != right.get("kind"):
            continue
        common = {"left": left["candidate_id"], "right": right["candidate_id"],
                  "left_question_sha256": a["sha256"], "right_question_sha256": b["sha256"],
                  "left_sources": a["sources"], "right_sources": b["sources"]}
        if left.get("kind") == "conditional_interval":
            if left.get("quantity") != right.get("quantity"):
                continue
            conditions_match = same_question(left, right)
            bindings_match = same_quantity_binding(left.get("quantity_binding"), right.get("quantity_binding"))
            comparable = conditions_match and bindings_match
            output.append({**common, "axis": "conditional_quantity", "quantity": left["quantity"],
                "comparable": comparable,
                "reason": ("Inference requests/units/assumptions differ; these intervals answer different questions" if not conditions_match else
                           "Quantity structure bindings differ and no common subject correspondence is declared" if not bindings_match else None),
                "left_question_id": left.get("question_id"), "right_question_id": right.get("question_id"),
                "definition": left.get("definition"), "quantity_binding": left.get("quantity_binding"), "unit": left.get("unit"),
                "left_request": left.get("request"), "right_request": right.get("request"),
                "left_quantity_binding": left.get("quantity_binding"), "right_quantity_binding": right.get("quantity_binding"),
                "left_endpoints": left.get("endpoints"), "right_endpoints": right.get("endpoints"),
                "left_status": left["status"], "right_status": right["status"],
                "left_fit_artifact": left.get("fit_artifact"), "left_fit_sha256": left.get("fit_sha256"),
                "right_fit_artifact": right.get("fit_artifact"), "right_fit_sha256": right.get("fit_sha256"),
                "meaning": ("Same declared quantity and matched assumptions; interval overlap is not equivalence or superiority"
                            if comparable else "Requests and bindings retained for inspection; no matched interval comparison")})
        elif left.get("kind") == "finite_path_response":
            keys = ("points", "direction", "input_units", "step", "path_unit", "output_unit", "unit")
            if (left.get("status") != "established" or right.get("status") != "established"
                    or not left.get("input_units")
                    or any(left.get(key) != right.get(key) for key in keys)):
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                difference = np.asarray(left["values"]) - np.asarray(right["values"])
            output.append({**common, "axis": "feasible_response_difference",
                "rms_difference": prediction_metrics(np.asarray(left["values"]), np.asarray(right["values"]))["rmse"],
                "max_abs_difference": _finite(np.max(abs(difference))), "n_points": len(difference),
                "unit": left["unit"], "direction": left["direction"],
                "meaning": "equal-weight declared feasible path points only; response similarity is not accuracy or causal agreement"})
    return output


def _quantity_comparisons(analyses, pair_subjects):
    """Match frozen point quantities across files, retaining duplicate references."""
    saved = {}
    for analysis in analyses:
        data = analysis["result"]
        if data.get("result_kind") != "quantity.values/v1":
            continue
        for subject in data.get("results", []):
            if subject["id"] not in pair_subjects:
                continue
            for index, quantity in enumerate(subject["quantities"]):
                key = value_digest({"subject": subject["id"], "quantity": quantity})
                item = saved.setdefault(key, {"subject": subject["id"], "quantity": quantity, "sources": []})
                item["sources"].append({"analysis_path": analysis.get("path"), "analysis_sha256": analysis.get("sha256"),
                                        "quantity_index": index})
    results = []
    for left, right in combinations(saved.values(), 2):
        a, b = left["quantity"], right["quantity"]
        if left["subject"] == right["subject"] or a["quantity_id"] != b["quantity_id"]:
            continue
        comparable = (a.get("unit") == b.get("unit") and a.get("coordinate_role") == b.get("coordinate_role")
                      and same_quantity_binding(a.get("quantity_binding"), b.get("quantity_binding")))
        available = comparable and a["valid"] and b["valid"]
        delta = _finite(a["value"] - b["value"]) if available else None
        results.append({"axis": "quantity_point", "left": left["subject"], "right": right["subject"],
            "left_sources": left["sources"], "right_sources": right["sources"],
            "quantity": a["quantity_id"], "unit": a.get("unit"), "coordinate_role": "difference",
            "left_value": a["value"], "right_value": b["value"], "difference": delta,
            "left_status": a["status"], "right_status": b["status"], "comparable": comparable,
            "left_definition": a["definition"], "right_definition": b["definition"],
            "left_quantity_binding": a.get("quantity_binding"), "right_quantity_binding": b.get("quantity_binding"),
            "reason": ("Definitions/bindings are not declared comparable; equal names alone are insufficient" if not comparable else
                       "Both quantity values must be valid and their difference representable" if delta is None else None),
            "meaning": "Difference of the same explicitly defined quantity at frozen states; no inference or physical superiority claim"})
    return results


def _analysis_comparisons(analyses, pair_subjects):
    """Differences of stored, explicitly matched estimands; no model calls or fitting."""
    results = []
    for analysis in analyses:
        data = analysis["result"]
        if data.get("result_kind") == "quantity.values/v1":
            continue
        if data["outcome"] not in {"ok", "partial"}:
            continue
        for left, right in combinations([r for r in data.get("results", []) if r["outcome"] in {"ok", "partial"}], 2):
            if not {left["id"], right["id"]} <= pair_subjects:
                continue
            if data.get("result_kind") == "behavior.effects/v2":
                for a in left["curves"]:
                    for b in right["curves"]:
                        keys = (
                            "feature",
                            "region",
                            "centering",
                            "x",
                            "native_bin_limits",
                            "points_per_bin",
                            "effect_unit",
                        )
                        if any(a[k] != b[k] for k in keys):
                            continue
                        mask = (np.asarray(a["valid"], dtype=bool) & np.asarray(b["valid"], dtype=bool)
                                & np.asarray(a["supported"], dtype=bool) & np.asarray(b["supported"], dtype=bool))
                        metric = prediction_metrics(np.asarray(a["effect"], dtype=float), np.asarray(b["effect"], dtype=float), valid=mask)
                        results.append(
                            {
                                "axis": "behavior",
                                "left": left["id"],
                                "right": right["id"],
                                "feature": a["feature"],
                                "region": a["region"],
                                "centering": a["centering"],
                                "curve_grid_rms_difference": metric["rmse"], "valid": mask.tolist(),
                                "reason": metric.get("reason"),
                                "mean_prediction_difference": (_finite(left["mean_prediction"] - right["mean_prediction"])
                                                               if left.get("mean_prediction") is not None and right.get("mean_prediction") is not None else None),
                                "unit": a["effect_unit"],
                                "meaning": "equal-weight stored grid; centered effects and absolute prediction levels kept separate",
                            }
                        )
    results.extend(_question_comparisons(analyses, pair_subjects))
    results.extend(_quantity_comparisons(analyses, pair_subjects))
    return results



def _pair_mathematics(analyses, pair_subjects, records):
    """Quote only saved mathematical answers bound to these exact equation states."""
    known = {record["id"]: record for record in records}
    evidence = {}
    for analysis in analyses:
        data = analysis["result"]
        request = data.get("request", {})
        if request.get("kind") != "interpretation":
            continue
        references = request.get("math", {}).get("compare", [])
        sources = data.get("request_subjects", {})
        for item_index, item in enumerate(data.get("results", [])):
            if "math" not in item:
                continue
            left = item["id"]
            entries = (item.get("math") or {}).get("equivalence", [])
            for entry_index, (entry, reference) in enumerate(zip(entries, references, strict=True)):
                right = reference["subject"]
                if left == right or not {left, right} <= pair_subjects:
                    continue
                if any(name not in sources or value_digest(sources[name]) != value_digest(known[name]) for name in (left, right)):
                    raise ValueError("Saved mathematical pair belongs to a different frozen Study subject state")
                evidence.setdefault(frozenset((left, right)), []).append({
                    **deepcopy(entry), "left": left, "right": right,
                    "request": deepcopy(request["math"]), "request_sha256": data["request_sha256"],
                    "source": {"analysis_path": analysis["path"], "analysis_sha256": analysis["sha256"],
                               "item_index": item_index, "equivalence_index": entry_index,
                               "math_artifacts": item.get("math_artifacts")},
                })
    return evidence


def _path_comparisons(analyses, pair_subjects, schema):
    """Match exact public paths across saved jobs; every original source remains bound."""
    saved = {}
    output_schema = value_digest({key: schema.get(key) for key in ("target", "unit_coordinates", "public_units")})
    for analysis in analyses:
        data = analysis["result"]
        if data.get("result_kind") != "interpretation.readout/v3":
            continue
        for item in data.get("results", []):
            if item["id"] not in pair_subjects:
                continue
            for index, path in enumerate(item.get("paths", [])):
                if path.get("outcome") == "unavailable":
                    continue
                if (path.get("output_schema_sha256") != output_schema
                        or path.get("working_unit") != schema["target"].get("unit")
                        or path.get("working_coordinate_role") != schema["target"].get("coordinate_role")
                        or path.get("unit") != public_unit(schema, schema["target"])):
                    raise ValueError("Saved path target units, quantity role or frozen output coordinates differ from this Study")
                identity = path["path_identity"]
                signature = value_digest({"candidate": item["id"], "path_identity": identity, "path_id": path["id"],
                                          "prediction": path["prediction"], "valid": path["valid"],
                                          "working_prediction": path["working_prediction"], "working_valid": path["working_valid"],
                                          "output_schema_sha256": output_schema,
                                          "derivative": path.get("derivative"), "secants": path.get("secants"),
                                          "horizontal_scale": path.get("horizontal_scale"),
                                          "analytic_derivatives": path.get("analytic_derivatives")})
                entry = saved.setdefault(signature, {"id": item["id"], "path": path, "sources": []})
                entry["sources"].append({"analysis_path": analysis["path"], "analysis_sha256": analysis["sha256"],
                                         "path_index": index, "path_id": path["id"]})
    output = []
    for left, right in combinations(saved.values(), 2):
        a, b = left["path"], right["path"]
        if left["id"] == right["id"] or a["path_identity"] != b["path_identity"]:
            continue
        shared = {source["analysis_sha256"] for source in left["sources"]} & {source["analysis_sha256"] for source in right["sources"]}
        if shared and a["id"] != b["id"]:
            continue
        av, bv = (np.asarray([np.nan if value is None else value for value in path["working_prediction"]], dtype=float) for path in (a, b))
        working_difference, joint, working_valid = _difference(av, bv, np.asarray(a["working_valid"]), np.asarray(b["working_valid"]))
        difference = np.full(len(working_difference), np.nan)
        for i in np.flatnonzero(working_valid):
            try:
                difference[i] = output_difference(working_difference[i], schema)
            except ValueError:
                continue
        valid = working_valid & np.isfinite(difference)
        index = int(np.nanargmax(abs(difference))) if valid.any() and np.array_equal(joint, valid) else None
        result = {
            "axis": "path_response_difference", "left": left["id"], "right": right["id"],
            "path_identity": a["path_identity"], "path_id": a["id"],
            "left_sources": left["sources"], "right_sources": right["sources"],
            "analysis_sha256": next(iter(shared)) if len(shared) == 1 else None,
            "steps": a["steps"], "path_unit": a["path_unit"], "unit": a["unit"],
            "difference": [float(value) if ok else None for value, ok in zip(difference, valid, strict=True)],
            "joint_prediction_valid": joint.tolist(), "valid": valid.tolist(),
            "joint_public_prediction_valid": (np.asarray(a["valid"]) & np.asarray(b["valid"])).tolist(),
            "working_difference_valid": working_valid.tolist(),
            "output_schema_sha256": output_schema,
            "difference_definition": "Saved working left prediction minus right prediction, converted by the same Study's signed target scale once without affine origin; no prediction re-execution",
            "common_coverage": float(joint.mean()), "difference_coverage": float(valid.mean()),
            "difference_reason": "Some valid working predictions have an unrepresentable working or public contrast" if np.any(joint & ~valid) else None,
            "maximum_difference": float(abs(difference[index])) if index is not None else None,
            "maximum_point": dict(zip(a["source_columns"], a["source_points"][index], strict=True)) if index is not None else None,
            "meaning": "Disagreement at exact saved public path points only; no accuracy, continuity, causal or optimum-experiment guarantee",
        }
        for key in ("secants", "derivative"):
            first, second = a.get(key), b.get(key)
            if not first or not second or first.get("unit") != second.get("unit") or (key == "derivative" and first.get("step") != second.get("step")):
                continue
            x, y = (np.asarray([np.nan if v is None else v for v in item["values"]], dtype=float) for item in (first, second))
            delta, both, finite = _difference(x, y, np.asarray(first["valid"]), np.asarray(second["valid"]))
            result[key + "_difference"] = {
                "values": [float(v) if ok else None for v, ok in zip(delta, finite, strict=True)],
                "valid": finite.tolist(), "joint_valid": both.tolist(), "unit": first["unit"],
                "definition": "left minus right at identical saved path coordinates and numerical settings",
            }
        result["analytic_differences"] = _analytic_differences(a.get("analytic_derivatives", []), b.get("analytic_derivatives", []))
        output.append(result)
    return output


def _analytic_differences(left, right):
    rates = {(tuple(rate["columns"]), rate["unit"]): rate for rate in right}
    results = []
    for a in left:
        columns, unit = a["columns"], a["unit"]
        b = rates.get((tuple(columns), unit))
        if b is None:
            continue
        x, y = (np.asarray(rate["values"], dtype=float) for rate in (a, b))
        delta, both, finite = _difference(x, y, np.asarray(a["valid"]), np.asarray(b["valid"]))
        results.append({"columns": columns, "unit": unit, "left": a, "right": b,
                        "values": [float(value) if ok else None for value, ok in zip(delta, finite, strict=True)],
                        "valid": finite.tolist(), "joint_valid": both.tolist(),
                        "definition": "Left minus right of saved analytic partial derivatives at identical public coordinates"})
    return results


def _labeled_members(labels):
    names, ordinal, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    members = np.split(np.argsort(ordinal, kind="stable"), np.cumsum(sizes)[:-1])
    return list(zip(names.tolist(), members, strict=True)) if len(names) else []


def _surface_comparisons(analyses, pair_subjects, schema):
    """Subtract stored working values only on identical explicitly declared grids."""
    saved = []
    output_schema = value_digest({key: schema.get(key) for key in ("target", "unit_coordinates", "public_units")})
    for analysis in analyses:
        if analysis["result"].get("result_kind") != "interpretation.readout/v3":
            continue
        for item in analysis["result"].get("results", []):
            if item["id"] not in pair_subjects:
                continue
            for branch, owner in (("interpretation", item), ("math", item.get("math") or {})):
                for index, surface in enumerate(owner.get("surfaces", [])):
                    if surface.get("outcome") == "unavailable":
                        continue
                    if (surface.get("output_schema_sha256") != output_schema
                            or surface.get("working_unit") != schema["target"].get("unit")
                            or surface.get("working_coordinate_role") != schema["target"].get("coordinate_role")
                            or surface.get("unit") != public_unit(schema, schema["target"])):
                        raise ValueError("Saved surface target units, role or frozen output coordinates differ from this Study")
                    saved.append((item["id"], surface, {"analysis_sha256": analysis["sha256"], "surface_index": index, "branch": branch}))
    results = []
    for (left, a, left_source), (right, b, right_source) in combinations(saved, 2):
        if left == right or a["surface_identity"] != b["surface_identity"]:
            continue
        if left_source["analysis_sha256"] == right_source["analysis_sha256"] and (
                a["id"] != b["id"] or left_source["branch"] != right_source["branch"]):
            continue
        first, second = (np.asarray([np.nan if v is None else v for v in s["working_prediction"]]) for s in (a, b))
        delta, joint, working_valid = _difference(first, second, np.asarray(a["working_valid"]), np.asarray(b["working_valid"]))
        public = np.full(len(delta), np.nan)
        for index in np.flatnonzero(working_valid):
            try:
                public[index] = output_difference(delta[index], schema)
            except ValueError:
                continue
        valid = working_valid & np.isfinite(public)
        results.append({"axis": "surface_response_difference", "left": left, "right": right,
                        "surface_identity": a["surface_identity"], "surface_id": a["id"],
                        "axes": a["axes"], "at": a["at"], "source_columns": a["source_columns"], "input_units": a.get("input_units"),
                        "source_points": a["source_points"], "grid_shape": a["grid_shape"],
                        "unit": a["unit"], "difference": [float(v) if ok else None for v, ok in zip(public, valid, strict=True)],
                        "valid": valid.tolist(), "joint_prediction_valid": joint.tolist(),
                        "joint_public_prediction_valid": (np.asarray(a["valid"]) & np.asarray(b["valid"])).tolist(),
                        "left_prediction": a["prediction"], "right_prediction": b["prediction"],
                        "left_prediction_valid": a["valid"], "right_prediction_valid": b["valid"],
                        "analytic_differences": _analytic_differences(a.get("derivatives", []), b.get("derivatives", [])),
                        "working_difference_valid": working_valid.tolist(),
                        "left_source": left_source, "right_source": right_source,
                        "output_schema_sha256": output_schema,
                        "difference_definition": "Stored working left minus right; same frozen signed output scale once, no affine origin or re-execution",
                        "meaning": "Disagreement on the exact saved grid; not error, mechanism or global equivalence"})
    return results


def observation_segments(*, strata=None, regions=None, train_range=None):
    """Named observation subsets in frozen row order, including empty ranges."""
    segments = []
    if strata is not None:
        segments.extend(("stratum", name, rows) for name, rows in _labeled_members(strata))
    if regions is not None:
        segments.extend(("region", name, rows) for name, rows in regions.items())
    if train_range is not None:
        segments.extend(
            ("train_range", name, train_range == name) for name in ("in_range", "out_of_range", "invalid_inputs")
        )
    return segments


def _paired_scores(left, right, joint, weights, contrasts):
    if not len(joint) or not (weights > 0).any():
        reason = "No positively weighted observations in this subset"
        return None, reason, None, reason
    if not joint.all():
        reason = "Invalid coverage; no intersection-only score substituted"
        return None, reason, None, reason
    score = prediction_metrics(left, right, valid=joint, weights=weights)
    loss, loss_reason = mean_squared_error_contrast(*contrasts, weights=weights)
    return score["rmse"], score["reason"] if score["rmse"] is None else None, loss, loss_reason


def observation_pair(predictions, prediction_valid, *, observed, weights, sample_ids, group_labels=None,
                     groups=(), segments=(), risk=None, risk_groups=None):
    """Summarize two frozen prediction arrays against the same observation rows."""
    left, right = predictions
    lv, rv = prediction_valid
    difference, joint, difference_valid = _difference(left, right, lv, rv)

    # (right-left) * (2*observed-left-right) avoids both rounded residuals and
    # individual square overflow. The aggregate retains its own representation.
    significand, exponent = squared_error_contrast(observed, left, right)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        loss_difference = np.ldexp(significand, exponent)
    loss_valid = joint & np.isfinite(loss_difference) & ((significand == 0) | (loss_difference != 0))
    loss_difference = np.where(loss_valid, loss_difference, np.nan)

    def subset(members):
        paired = joint[members]
        labels = None if risk_groups is None else risk_groups[members]
        subset_weights = weights[members] if risk is None else comparison_weights(risk, labels, len(paired))
        rms, rms_reason, loss, loss_reason = _paired_scores(
            left[members], right[members], paired, subset_weights, (significand[members], exponent[members]),
        )
        return {
            "n_rows": len(paired),
            "n_left_valid": int(lv[members].sum()),
            "n_right_valid": int(rv[members].sum()),
            "n_prediction_valid": int(paired.sum()),
            "n_difference_valid": int(difference_valid[members].sum()),
            "n_squared_error_difference_valid": int(loss_valid[members].sum()),
            "prediction_rms_difference": rms,
            "reason": rms_reason,
            "paired_mse_difference": loss,
            "paired_mse_difference_reason": loss_reason,
            **({"risk": comparison_risk_summary(risk, labels, len(paired), group_universe=risk_groups)} if risk is not None else {}),
        }

    def coverage(mask):
        return float(np.average(mask, weights=relative_weights)) if relative_weights is not None else None

    relative_weights = weights / weights.max() if (weights > 0).any() else None
    maximum = int(np.argmax(abs(difference))) if difference_valid.all() and len(difference) else None
    summary = {
        **subset(slice(None)),
        "coverage_left": coverage(lv),
        "coverage_right": coverage(rv),
        "common_coverage": coverage(joint),
        "difference_coverage": coverage(difference_valid),
        "difference_reason": "Some finite prediction differences exceed float64" if np.any(joint & ~difference_valid) else None,
        "squared_error_difference_reason": (
            "Some jointly valid rows have a squared-error difference outside the representable float64 range"
            if np.any(joint & ~loss_valid) else None
        ),
        "maximum_prediction_difference": float(abs(difference[maximum])) if maximum is not None else None,
        "maximum_difference_sample_id": str(sample_ids[maximum]) if maximum is not None else None,
        "maximum_difference_group": str(group_labels[maximum]) if maximum is not None and group_labels is not None else None,
        "groups": [{"group": label, **subset(members)} for label, members in groups],
        "segments": [{"kind": kind, "label": name, **subset(members)} for kind, name, members in segments],
    }
    return summary, {
        "difference": difference,
        "joint_valid": joint,
        "difference_valid": difference_valid,
        "squared_error_difference": loss_difference,
        "squared_error_difference_valid": loss_valid,
    }


def _simpler_alternatives(records, candidates, representatives):
    by_run = {}
    for record, candidate in zip(records, candidates, strict=True):
        origin = record.get("origin", {})
        by_run.setdefault((origin.get("engine"), origin.get("seed")), []).append(candidate)
    alternatives = []
    for run, (record, _) in representatives.items():
        pool = by_run[run]
        representative = next(candidate for candidate in pool if candidate["id"] == record["id"])
        simpler = [
            dict(candidate) for candidate in pool
            if candidate["eligible"] and candidate["n_nodes"] < representative["n_nodes"]
            and candidate["applicable_schema"] == representative["applicable_schema"]
        ]
        _mark_pareto(simpler)
        for candidate in sorted(simpler, key=lambda item: (item["n_nodes"], item["rmse"], item["id"])):
            if candidate["pareto"]:
                alternatives.append({
                    "representative_id": representative["id"],
                    "alternative_id": candidate["id"],
                    "representative_n_nodes": representative["n_nodes"],
                    "alternative_n_nodes": candidate["n_nodes"],
                    "nodes_saved": representative["n_nodes"] - candidate["n_nodes"],
                    "representative_rmse": representative["rmse"],
                    "alternative_rmse": candidate["rmse"],
                    "rmse_increase": candidate["rmse"] - representative["rmse"],
                })
    return alternatives


def _method_groups(context, records, candidates, representatives):
    """Save membership and dominance once in Selection's original metric coordinates."""
    groups, attempts, unbound = {}, {}, []
    evaluation = {key: context.get(key) for key in ("data_sha256", "split_sha256", "comparison_risk", "purpose")}

    def append(key, candidate, state, conditions):
        members, states, _ = groups.setdefault(key, ([], [], conditions))
        members.append(candidate)
        states.append(state)

    for record, candidate in zip(records, candidates, strict=True):
        origin = record.get("origin", {})
        method, seed = origin.get("engine"), origin.get("seed")
        if method is None or seed is None:
            continue
        application = candidate.get("constraint_application") or {}
        conditions = {key: application.get(key) for key in (
            "requirements_ref", "requested", "additional_evaluation_conditions", "search_requirements_ref",
            "search_response_mode", "search_application", "response_enforcement",
        )}
        schema = candidate.get("applicable_schema")
        summary = origin.get("summary", {})
        profile_sha256 = (origin.get("profile_evidence") or {}).get("summary_sha256")
        attempt = (method, seed, profile_sha256, summary.get("prepared_sha256")) if profile_sha256 else None
        if attempt:
            conditions["discovery_summary_sha256"] = profile_sha256
        fingerprint = value_digest([schema, evaluation, conditions])
        group_key = (method, seed, fingerprint)
        state = {key: summary[key] for key in (
            "status", "native_execution_status", "reason", "termination_reason", "portable_status",
            "exported_candidates", "selection_candidates",
        ) if key in summary}
        if isinstance(summary.get("native_outputs"), list):
            state["native_output_records"] = len(summary["native_outputs"])
        if schema is None and attempt:
            unbound.append((attempt, group_key, candidate, state, conditions))
        else:
            if attempt and schema is not None:
                attempts.setdefault(attempt, set()).add(group_key)
            append(group_key, candidate, state, conditions)
    for attempt, group_key, candidate, state, conditions in unbound:
        matched = attempts.get(attempt, ())
        # A ledger row without an evaluated schema belongs to a group only
        # when its exact discovery identifies one compatible candidate group.
        append(next(iter(matched)) if len(matched) == 1 else group_key, candidate, state, conditions)
    result = []
    for (method, seed, fingerprint), (members, states, conditions) in groups.items():
        cohort = [{key: member[key] for key in ("id", "eligible", "rmse", "n_nodes")}
                  for member in sorted(members, key=lambda row: row["index"])]
        _mark_pareto(cohort)
        representative = representatives.get((method, seed))
        ids = [row["id"] for row in cohort]
        representative_id = representative[0]["id"] if representative and representative[0]["id"] in ids else None
        result.append({"id": f"method_{len(result) + 1}", "method": method, "seed": seed,
            "condition_sha256": fingerprint, "evaluation": evaluation, "conditions": conditions,
            "candidate_ids": ids, "representative_id": representative_id,
            "pareto_ids": [row["id"] for row in cohort if row["pareto"]],
            "execution_states": list({value_digest(state): state for state in states if state}.values())})
    return result


def _cross_method_pareto(context, records, candidates, representatives):
    """Compare discovery candidates on the same Selection conditions and prepared plan."""
    batches, excluded = {}, []
    evaluation = {key: context.get(key) for key in ("data_sha256", "split_sha256", "comparison_risk", "purpose")}
    evaluation.update(requirements=context.get("config", {}).get("constraints"),
                      additional_conditions=context.get("constraint_application", {}).get("additional", {}))
    representative_ids = {record["id"] for record, _ in representatives.values()}
    for record, candidate in zip(records, candidates, strict=True):
        origin = record.get("origin", {})
        method, seed, summary = origin.get("engine"), origin.get("seed"), origin.get("summary", {})
        prepared = summary.get("prepared_sha256")
        if method is None or seed is None or not prepared:
            excluded.append({"candidate_id": record["id"], "reason": "No frozen method, seed and prepared discovery plan"})
            continue
        conditions = {key: origin.get(key) for key in ("search_requirements_ref", "search_response_mode")}
        key = (prepared, seed, value_digest(conditions))
        schemas, unbound, _ = batches.setdefault(key, ({}, [], conditions))
        binding = (candidate, method, summary)
        schema = candidate.get("applicable_schema")
        if schema is None:
            unbound.append(binding)
            continue
        # The prepared plan freezes input and target unit maps. Extra unit
        # definitions introduced by an equation's coefficients are not axes.
        coordinates = {key: value for key, value in schema.get("unit_coordinates", {}).items()
                       if key != "unit_definitions"}
        schema_sha256 = value_digest({**schema, "unit_coordinates": coordinates})
        schemas.setdefault(schema_sha256, []).append(binding)

    fronts = []
    for (prepared, seed, _), (schemas, unbound, conditions) in batches.items():
        if len(schemas) != 1:
            excluded.extend({"candidate_id": row["id"], "reason": "No unique evaluated schema for this discovery plan and seed"}
                            for row, _, _ in unbound)
        for schema_sha256, bound in schemas.items():
            members = [*bound, *unbound] if len(schemas) == 1 else bound
            methods = list(dict.fromkeys(method for _, method, _ in members))
            scored_methods = {method for candidate, method, _ in bound if all(
                candidate[key] is not None and np.isfinite(candidate[key]) for key in ("rmse", "n_nodes")
            )}
            if len(scored_methods) < 2:
                excluded.extend({"candidate_id": row["id"], "reason": "Fewer than two methods have comparable finite Selection scores"}
                                for row, _, _ in members)
                continue
            members.sort(key=lambda item: item[0]["index"])
            cohort = [{key: candidate[key] for key in ("id", "eligible", "rmse", "n_nodes")}
                      for candidate, _, _ in members]
            _mark_pareto(cohort)
            attempts = {value_digest([method, summary.get("job_sha256")]): {
                "method": method, **{key: summary[key] for key in (
                    "status", "native_execution_status", "reason", "termination_reason", "job_sha256",
                    "resolved_native_profile", "exported_candidates", "selection_candidates",
                ) if key in summary},
            } for _, method, summary in members}
            fronts.append({"id": f"cross_method_{len(fronts) + 1}", "seed": seed,
                           "prepared_sha256": prepared, "applicable_schema_sha256": schema_sha256,
                           "evaluation": evaluation, "conditions": conditions, "attempts": list(attempts.values()),
                           "methods": methods, "candidate_ids": [row["id"] for row in cohort],
                           "pareto_ids": [row["id"] for row in cohort if row["pareto"]],
                           "representative_ids": [row["id"] for row in cohort if row["id"] in representative_ids]})
    return {"fronts": fronts, "excluded": excluded,
            "reason": None if fronts else "No two methods have comparable finite scores in the same frozen discovery plan, seed and Selection conditions"}


def _method_summaries(context, records, rows, representatives, alternatives, arrays):
    """One factual readout per supplied method/seed, including unsuccessful attempts."""
    groups = {}
    for index, (record, row) in enumerate(zip(records, rows, strict=True)):
        origin = record.get("origin", {})
        groups.setdefault((origin.get("engine"), origin.get("seed")), []).append((index, record, row))
    explicit = context.get("prediction_comparison")
    summaries = []
    for (engine, seed), members in groups.items():
        supplied = [record.get("origin", {}).get("summary", {}) for _, record, _ in members]
        native = next((item for item in supplied if item), {})
        representative = representatives.get((engine, seed))
        chosen, chosen_row = representative if representative is not None else (None, None)
        reference_key = (explicit["reference"]["engine"], explicit["reference"]["seed"]) if explicit else ("linear", seed)
        reference = representatives.get(reference_key)
        reference_group = groups.get(reference_key, [])
        source_runs = {value_digest({key: record.get("origin", {}).get(key)
                                    for key in ("summary", "prepared_run", "artifact", "bundle", "derived")})
                       for _, record, _ in reference_group}
        reference_reason = None
        if len(source_runs) > 1:
            reference, reference_reason = None, "Reference method/seed contains multiple supplied source runs; no substitute"
        elif reference is None:
            reference_reason = "Declared reference has no eligible representative; no substitute" if explicit else \
                "No unique eligible linear representative with the same seed; no substitute"
        improvement, comparison_status = None, "not_assessable"
        if chosen is not None and reference is not None:
            reference_record, reference_row = reference
            i = next(i for i, r, _ in members if r["id"] == chosen["id"])
            j = next(i for i, r, _ in reference_group if r["id"] == reference_record["id"])
            valid = arrays[f"c{i}_selection_valid"] & arrays[f"c{j}_selection_valid"]
            region = study_region_mask(context, arrays, "selection", explicit["region"]) if explicit else np.ones(len(valid), bool)
            left = reference_row.get("regions", {}).get(explicit["region"], {}) if explicit else reference_row["metrics"]["selection"]
            right = chosen_row.get("regions", {}).get(explicit["region"], {}) if explicit else chosen_row["metrics"]["selection"]
            if region.any() and valid[region].all() and left.get("rmse") is not None and right.get("rmse") is not None:
                improvement = _finite(left["rmse"] - right["rmse"])
                comparison_status = "reference" if chosen["id"] == reference_record["id"] else \
                    "descriptive_difference" if improvement is not None else "not_assessable"
            else:
                reference_reason = "Both fixed predictions must be valid on every row of the same nonempty region"
        metrics = chosen_row.get("metrics", {}).get("selection", {}) if chosen_row else None
        selection_valid = (arrays[f"c{next(i for i, r, _ in members if r['id'] == chosen['id'])}_selection_valid"]
                           if chosen is not None else None)
        summaries.append({
            "engine": engine, "seed": seed,
            "role": native.get("role") or native.get("capability_declaration", {}).get("role"),
            "status": native.get("status", "supplied"), "native_execution_status": native.get("native_execution_status"),
            "reason": native.get("reason") or (None if chosen else "No eligible finite Selection representative"),
            "candidate_ids": [record["id"] for _, record, _ in members],
            "n_candidates": sum(record["kind"] != "native_result" for _, record, _ in members),
            "n_eligible": sum(bool(row.get("eligible")) for _, _, row in members),
            "representative_id": chosen["id"] if chosen else None,
            "selection": metrics,
            "selection_n_rows": len(selection_valid) if selection_valid is not None else None,
            "selection_n_valid": int(np.count_nonzero(selection_valid)) if selection_valid is not None else None,
            "n_nodes": chosen_row.get("n_nodes") if chosen_row else None,
            "n_free": chosen_row.get("n_parameters") if chosen_row else None,
            "n_train_rows": native.get("native_effective_rows", native.get("train_rows", native.get("n_train_rows"))),
            "supplied_train_rows": native.get("input_rows"),
            "study_train_rows": len(arrays["train_X"]),
            "wall_seconds": native.get("wall_seconds"), "native_work": native.get("native_work"),
            "reference_id": reference[0]["id"] if reference else None,
            "reference_reason": reference_reason, "reference_rule": "declared prediction_comparison" if explicit else "same-seed linear only",
            "region": explicit["region"] if explicit else "all",
            "rmse_improvement": improvement, "comparison_status": comparison_status,
            "rmse_improvement_definition": "reference RMSE minus candidate RMSE on the same declared nonempty Selection region and weights",
            "simpler_alternative_ids": [a["alternative_id"] for a in alternatives
                                        if chosen is not None and a["representative_id"] == chosen["id"]],
            "scope": "This supplied method/seed and frozen observations only; no stability, general superiority or causal claim",
        })
    return summaries


def compare_equations(study_dir, *, run_dir, evaluations=(), pair_ids=None, by_method=False, cross_method_pareto=False):
    """Store one display set. In normal runs, freeze one Selection representative per engine/seed."""
    from .equation_evaluation.api import read_evaluation_result
    from .selection import select_representatives

    if not isinstance(cross_method_pareto, bool):
        raise ValueError("cross_method_pareto requires true or false")
    context, records, rows, arrays = load_study(study_dir)
    known = {record["id"] for record in records}
    method_representatives = select_representatives(records, rows)
    if by_method and pair_ids is not None:
        raise ValueError("Use by_method for all frozen method representatives, or explicit pair_ids, not both")
    if by_method:
        pair_ids = [record["id"] for record, _ in method_representatives.values()]
    elif pair_ids is None:
        if len(records) > 1:
            raise ValueError(
                "Choose explicit pair_ids for comparison, or pair_ids=[] for individual reading only. "
                "Available IDs: " + ", ".join(record["id"] for record in records)
            )
        pair_ids = [record["id"] for record in records]
    if (not isinstance(pair_ids, (list, tuple)) or any(not isinstance(item, str) for item in pair_ids)
            or len(set(pair_ids)) != len(pair_ids) or not set(pair_ids) <= known):
        raise ValueError("Pair subjects must be unique IDs from this immutable study")
    display_ids, pair_subjects = list(pair_ids), set(pair_ids)
    frozen = [value_digest(record["equation"]) if record["kind"] == "explicit" else None for record in records]
    directory = Path(run_dir).resolve()
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise ValueError(f"Output must be new/empty: {directory}")
    study_hash = digest(Path(study_dir) / "study.json")
    analyses = []
    for path in evaluations:
        path = Path(path)
        path = path / "result.json" if path.is_dir() else path
        result = read_evaluation_result(path)
        if result["study_sha256"] != study_hash:
            raise ValueError("Evaluation context/pool changed; stale evidence cannot be compared")
        analyses.append({"path": str(path.resolve()), "sha256": digest(path), "result": result})
    mathematical_pairs = _pair_mathematics(analyses, pair_subjects, records)
    candidates, families = [], {}
    for index, (record, row) in enumerate(zip(records, rows, strict=True)):
        metrics = row.get("metrics", {}).get("selection", {})
        item = {
            **row,
            "candidate_id": record["id"],
            "index": index,
            "rmse": metrics.get("rmse"),
            "mae": metrics.get("mae"),
            "n_nodes": row.get("n_nodes"),
            "n_parameters": row.get("n_parameters"),
            "family": None,
        }
        if record["kind"] == "explicit":
            family = "syntax-" + value_digest(canonical(record["equation"], scaffold=True))[:12]
            item["family"] = family
            families.setdefault(family, []).append(record["id"])
        candidates.append(item)
    weights = arrays["selection_weights"]
    sample_ids = arrays["selection_ids"]
    group_labels = arrays.get("selection_groups")
    groups = _labeled_members(group_labels) if group_labels is not None else []
    segments = observation_segments(
        strata=arrays.get("selection_strata"),
        regions={name: study_region_mask(context, arrays, "selection", name)
                 for name, bounds in context["regions"].items() if name != "all" or bounds},
        train_range=(train_range_labels(arrays["selection_X"], context["feature_ranges"])
                     if "feature_ranges" in context else None),
    )
    pairs, pair_arrays = [], {}
    for i, j in combinations([k for k, r in enumerate(records) if r["id"] in pair_subjects], 2):
        if not prediction_equations(records[i]) or not prediction_equations(records[j]):
            continue
        a, b = arrays[f"c{i}_selection_prediction"], arrays[f"c{j}_selection_prediction"]
        av, bv = arrays[f"c{i}_selection_valid"], arrays[f"c{j}_selection_valid"]
        entry, evidence = observation_pair(
            (a, b), (av, bv), observed=arrays["selection_y"], weights=weights, sample_ids=sample_ids, group_labels=group_labels,
            groups=groups, segments=segments,
            risk=context.get("comparison_risk", {}), risk_groups=arrays.get("selection_risk_groups"),
        )
        pair_key = f"pair_{len(pairs)}"
        pair_arrays[pair_key + "_selection"] = evidence["difference"]
        pair_arrays[pair_key + "_selection_valid"] = evidence["difference_valid"]
        pair_arrays[pair_key + "_selection_joint_valid"] = evidence["joint_valid"]
        for name in ("squared_error_difference", "squared_error_difference_valid"):
            pair_arrays[f"{pair_key}_selection_{name}"] = evidence[name]
        rms = entry["prediction_rms_difference"]
        entry["selection_groups"] = entry.pop("groups")
        entry["selection_segments"] = entry.pop("segments")
        tolerance = context["engineering_tolerance"]
        ratio, ratio_reason = None, None
        if rms is None:
            ratio_reason = "Prediction RMS difference unavailable"
        elif tolerance is None:
            ratio_reason = "Engineering tolerance not specified"
        else:
            ratio = _finite(rms / tolerance)
            if ratio is None:
                ratio_reason = "Ratio overflow; finite prediction RMS difference retained"
        equivalent = frozen[i] is not None and frozen[i] == frozen[j]
        same_domain = rows[i]["applicable_schema"] == rows[j]["applicable_schema"]
        row = {
            **entry,
            "left": records[i]["id"],
            "right": records[j]["id"],
            "array_key": pair_key,
            "engineering_scale_ratio": ratio,
            "engineering_scale_ratio_reason": ratio_reason,
            "paired_mse_difference_unit": f"({context['target']['unit']})^2",
            "target_unit": context["target"]["unit"],
            "equivalence": "identical frozen AST" if equivalent and same_domain else "inconclusive",
            "mathematics": [{**answer, "orientation": "same_as_pair" if answer["left"] == records[i]["id"] else "opposite_to_pair"}
                            for answer in mathematical_pairs.get(frozenset((records[i]["id"], records[j]["id"])), [])],
            "equivalence_scope": "identical saved equation and applicable schema, including arithmetic and parameters"
            if equivalent and same_domain
            else "No domain-qualified algebraic proof performed",
            "same_scaffold": candidates[i]["family"] == candidates[j]["family"]
            if candidates[i]["family"] is not None and candidates[j]["family"] is not None
            else None,
            "scientific_hypotheses": [context.get("hypothesis_groups", {}).get(records[k]["id"]) for k in (i, j)],
        }
        pa, pb = arrays[f"c{i}_domain_prediction"], arrays[f"c{j}_domain_prediction"]
        holes = np.flatnonzero(np.isfinite(pa) != np.isfinite(pb))
        if len(holes):
            row["equivalence"] = "domain counterexample"
            row["equivalence_scope"] = "One frozen expression is undefined at a permitted shared probe"
            row["counterexample_X"] = arrays["domain_X"][int(holes[0])].tolist()
        has_derivatives = all(f"c{k}_selection_jacobian" in arrays for k in (i, j))
        ja = arrays.get(f"c{i}_selection_jacobian")
        jb = arrays.get(f"c{j}_selection_jacobian")
        row["sensitivity_status"] = (
            "computed from stored derivatives" if has_derivatives else "not requested; no derivatives inferred"
        )
        row["sensitivity_difference"] = (
            [
                {
                    "feature": v["column"],
                    "unit": f"{context['target']['unit']}/{v['unit']}",
                    "rms": prediction_metrics(ja[:, k], jb[:, k], weights=weights)["rmse"]
                    if np.isfinite(ja[:, k]).all() and np.isfinite(jb[:, k]).all()
                    else None,
                    "method": context["derivative_method"],
                }
                for k, v in enumerate(context["derivative_variables"])
            ]
            if has_derivatives
            else []
        )
        row["slice_differences"] = {}
        for name in context["slices"]:
            key = pair_key + "_slice_" + name
            difference, joint, valid = _difference(
                arrays[f"c{i}_slice_{name}_prediction"], arrays[f"c{j}_slice_{name}_prediction"],
                arrays[f"c{i}_slice_{name}_valid"], arrays[f"c{j}_slice_{name}_valid"],
            )
            pair_arrays[key], pair_arrays[key + "_joint_valid"], pair_arrays[key + "_valid"] = difference, joint, valid
            row["slice_differences"][name] = key
        pairs.append(row)
    recurrence = []
    by_id = {r["id"]: r for r in records}
    for family, members in families.items():
        runs = {
            (by_id[m]["origin"].get("engine"), by_id[m]["origin"].get("seed"))
            for m in members
            if by_id[m]["origin"].get("engine") is not None and by_id[m]["origin"].get("seed") is not None
        }
        unknown = sum(
            by_id[m]["origin"].get("engine") is None or by_id[m]["origin"].get("seed") is None for m in members
        )
        recurrence.append(
            {
                "family": family,
                "members": members,
                "distinct_source_runs": len(runs),
                "unknown_source_members": unknown,
                "meaning": "syntactic family occurrence; no posterior probability or mechanism claim",
            }
        )
    result = {
        "schema_version": COMPARISON_SCHEMA,
        "study": str(Path(study_dir).resolve()),
        "study_sha256": study_hash,
        "purpose": context["purpose"],
        "engineering_tolerance": context["engineering_tolerance"],
        "comparison_risk": context.get("comparison_risk", {}),
        "display_ids": display_ids,
        "display_rule": SELECTION_REPRESENTATIVE_RULE if by_method else
            "Explicit comparison subjects; empty display_ids means individual reading only, no pair comparison",
        "candidates": candidates,
        "method_groups": _method_groups(context, records, candidates, method_representatives),
        "simpler_alternatives": _simpler_alternatives(records, candidates, method_representatives) if by_method else [],
        "pairs": pairs,
        "pair_scope": {
            "ids": [record["id"] for record in records if record["id"] in pair_subjects],
            "mode": "all frozen method representatives" if by_method else
                "explicit subjects; other pairs uncomputed, not zero" if pair_ids else
                "individual reading only; no pairs requested",
            "all_candidate_evaluations_retained": True,
        },
        "families": recurrence,
        "analyses": analyses,
        "analysis_comparisons": (_analysis_comparisons(analyses, pair_subjects)
                                 + _path_comparisons(analyses, pair_subjects, context)
                                 + _surface_comparisons(analyses, pair_subjects, context)),
        "interpretation": "Similarity is not accuracy or physical superiority; no hypothesis selected",
    }
    result["unavailable_prediction_comparisons"] = [
        {
            "left": a["id"],
            "right": b["id"],
            "reason": "At least one native output has no X-only prediction; residuals are not target losses",
        }
        for a, b in combinations([r for r in records if r["id"] in pair_subjects], 2)
        if not prediction_equations(a) or not prediction_equations(b)
    ]
    result["scientific_hypotheses"] = context.get("hypothesis_groups", {})
    if cross_method_pareto:
        result["cross_method_pareto"] = _cross_method_pareto(context, records, candidates, method_representatives)
    if by_method and (prediction_comparison := frozen_prediction_comparison(context, method_representatives)):
        result["prediction_comparison"] = prediction_comparison
    result["method_summaries"] = _method_summaries(
        context, records, rows, method_representatives, result["simpler_alternatives"], arrays,
    ) if by_method else []
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".comparison-", dir=directory.parent) as temporary:
        staged = Path(temporary) / "comparison"
        staged.mkdir()
        np.savez_compressed(staged / "pair_arrays.npz", **pair_arrays)
        result["pair_arrays_sha256"] = digest(staged / "pair_arrays.npz")
        write_json(staged / "comparison.json", result)
        if directory.exists():
            directory.rmdir()  # Refuses to remove a concurrent writer's nonempty output.
        staged.rename(directory)
    return directory
