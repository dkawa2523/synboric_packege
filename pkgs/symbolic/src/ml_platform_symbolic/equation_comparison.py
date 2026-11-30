"""Compare saved evidence and compose explicit Selection studies; never fit or adopt."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .data import digest, read_json, relative_reference, value_digest, write_json
from .equation_evaluation.api import open_study_evidence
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
from .question_results import quantity_correspondence, resolved_questions, same_interval_conditions
from .selection import (
    COMPARISON_SCHEMA, SELECTION_REPRESENTATIVE_RULE, frozen_prediction_comparison, matched_rmse_improvement,
    missing_reference_answers, reference_group, selection_conditions, selection_groups,
)
from .units import apply_quantity_map, output_difference, public_unit


def freeze_discovery_comparison(prepared, root, *, study_plan=None, interpretation=False):
    """Freeze Selection or resume from completed evidence for the same task."""
    from . import create_study, evaluate_equations
    from .data import load_prepared_run
    from .engines.runner import discovery_records
    from .equation_evaluation.api import read_evaluation_result, validate_study_plan
    from .selection import read_comparison, select_representatives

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
    study = root / "study"
    request = {"purpose": "local_prediction", "question": "Compare equations on fixed Selection rows.",
               **plan, "prepared_run": refs["run"],
               "sources": [{"discovery": ref["summary"]} for ref in discoveries]}
    if study.exists():
        expected_sources = {str(Path(ref["summary"]).resolve()): digest(ref["summary"]) for ref in discoveries}
        with open_study_evidence(study, verify_sources=True) as (context, _, _, _):
            saved_request = read_json(study / "request.json")
            subjects = saved_request.pop("sources")
            saved_request.pop("prepared_run")
            wanted_plan = {key: value for key, value in request.items() if key not in {"sources", "prepared_run"}}
            if (saved_request != wanted_plan or context["prepared_sha256"] != digest(refs["run"])
                    or len(subjects) != len(expected_sources)
                    or any(set(subject) != {"discovery"} for subject in subjects)
                    or any(context["source_bindings"].get(path) != sha for path, sha in expected_sources.items())):
                raise ValueError("Saved Study belongs to a different discovery comparison")
    else:
        create_study(request, run_dir=study)
    study_hash = digest(study / "study.json")
    evaluations = []
    if interpretation:
        with open_study_evidence(study) as (_, records, rows, _):
            representative_ids = [record["id"] for record, _ in select_representatives(records, rows).values()]
        if representative_ids:
            evaluation = root / "equation-conditions"
            if evaluation.exists():
                saved_evaluation = read_evaluation_result(evaluation)
                if (saved_evaluation["study_sha256"] != study_hash
                        or saved_evaluation["request"]["kind"] != "interpretation"
                        or saved_evaluation["request"]["ids"] != representative_ids):
                    raise ValueError("Saved interpretation belongs to a different discovery comparison")
            else:
                with TemporaryDirectory(prefix=".conditions-", dir=root) as temporary:
                    staged = Path(temporary) / "evaluation"
                    evaluate_equations(study, {"kind": "interpretation", "ids": representative_ids}, run_dir=staged)
                    read_evaluation_result(staged)
                    staged.rename(evaluation)
            evaluations.append(evaluation)
    comparison = root / "comparison"
    comparison_file = comparison / "comparison.json"
    if not comparison.exists():
        compare_equations(study, run_dir=comparison, by_method=True, evaluations=evaluations)
    frozen = read_comparison(comparison_file)
    if (Path(frozen["study"]) != study.resolve() or frozen["study_sha256"] != study_hash
            or frozen["display_rule"] != SELECTION_REPRESENTATIVE_RULE
            or [(item["path"], item["sha256"]) for item in frozen["analyses"]]
               != [(str((path / "result.json").resolve()), digest(path / "result.json")) for path in evaluations]):
        raise ValueError("Saved comparison belongs to different Study evidence or interpretation")
    comparison_hash = digest(comparison_file)
    summary_path = root / "comparison_summary.json"
    previous = read_json(summary_path) if summary_path.is_file() else {}
    if previous and previous.get("comparison_sha256") != comparison_hash:
        raise ValueError("Saved comparison differs from its Selection completion record")
    analysis_status = None
    if interpretation:
        analysis = frozen["analyses"][0]["result"] if frozen["analyses"] else {
            "outcome": "unavailable", "reason": "No eligible Selection representative",
        }
        analysis_status = {key: analysis.get(key) for key in ("outcome", "reason", "worker_exit_code")}
    write_json(summary_path, {
        "partition": "Selection", "final_accessed": False, "adoption_performed": False,
        "rule": frozen["display_rule"], "display_ids": frozen["display_ids"],
        "comparison_sha256": comparison_hash, "output": previous.get("output"),
        "discovery_complete": all(row["status"] == "ok" for rows in summaries.values() for row in rows),
        **({"interpretation": analysis_status} if interpretation else {}),
    })
    return comparison


def publish_discovery_comparison(root, *, output_dir=None):
    from . import export_outputs

    root = Path(root)
    comparison = root / "comparison"
    summary_path = root / "comparison_summary.json"
    summary = read_json(summary_path)
    if digest(comparison / "comparison.json") != summary["comparison_sha256"]:
        raise ValueError("Saved comparison differs from its Selection completion record")
    output = export_outputs(comparison, output_dir=output_dir if output_dir is not None else root / "outputs")
    write_json(summary_path, {**summary, "output": str(output)})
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


def _ordered_evidence_pairs(entries, pairs, subject, group=lambda item: None):
    grouped = defaultdict(dict)
    for entry in entries:
        grouped[subject(entry)].setdefault(group(entry), []).append(entry)
    for left, right in pairs:
        for key, left_entries in grouped[left].items():
            for a in left_entries:
                for b in grouped[right].get(key, []):
                    yield a, b


def _quantity_coordinates(left, right, comparable):
    return {"unit": left.get("unit") if comparable else None,
            "left_unit": left.get("unit"), "right_unit": right.get("unit"),
            "left_coordinate_role": left.get("coordinate_role"), "right_coordinate_role": right.get("coordinate_role")}


def _converted_quantity(value, transform):
    if value is None:
        return None
    try:
        return apply_quantity_map(value, *transform)
    except ValueError:
        return None


def _question_comparisons(analyses, pair_subjects, pairs, schema):
    """Compare saved questions across runs; identical copies retain every source reference."""
    saved = {}
    for analysis in analyses:
        data = analysis["result"]
        observations = data.get("observation_context") or {}
        train_context = {key: observations.get(key) for key in
                         ("observation_identity", "data_sha256", "split_sha256")}
        train_context.update({key: (observations.get(key) or {}).get("train")
                              for key in ("partitions", "available_rows")})
        train_sha256 = value_digest(train_context)
        references = [(item_index, question_index)
                      for item_index, item in enumerate(data.get("results", []))
                      for question_index, _ in enumerate(item.get("questions") or [])]
        answers = {tuple(answer["evidence_ref"]): answer["id"]
                   for answer in data.get("answers", []) if answer.get("kind") == "conditional_interval" and answer["evidence_ref"]}
        for question, (item_index, question_index) in zip(resolved_questions(data), references, strict=True):
            if question.get("kind") != "conditional_interval" or question["candidate_id"] not in pair_subjects:
                continue
            question_sha256 = value_digest(question)
            key = (question_sha256, train_sha256)
            entry = saved.setdefault(key, {"question": question, "sha256": question_sha256,
                                          "sources": [], "train_sha256": train_sha256})
            version = question.get("inference_policy_version")
            policy = "current" if (
                analysis["result"].get("result_kind") == "evidence.profile/v1"
            ) else "external"
            evidence_path = ["results", item_index, "questions", question_index]
            entry["sources"].append({"analysis_path": analysis.get("path"),
                "analysis_sha256": analysis.get("sha256"),
                "evidence_path": evidence_path, "saved_answer_id": answers.get(tuple(evidence_path)),
                "inference_policy_version": version, "inference_policy": policy})
    output = []
    for a, b in _ordered_evidence_pairs(saved.values(), pairs, lambda item: item["question"]["candidate_id"],
                                        lambda item: item["question"].get("quantity")):
        left, right = a["question"], b["question"]
        transform, reason = quantity_correspondence(left, right, schema)
        if reason is None:
            if not same_interval_conditions(left, right):
                reason = "Inference request assumptions differ"
            elif a["train_sha256"] != b["train_sha256"]:
                reason = "Inference refers to different Train observations"
        comparable = reason is None
        right_endpoints = right.get("endpoints")
        converted = ([_converted_quantity(value, transform) for value in right_endpoints]
                     if comparable and right_endpoints is not None else None)
        if converted is not None and any(source is not None and target is None
                                         for source, target in zip(right_endpoints, converted, strict=True)):
            reason = "A right interval endpoint cannot be represented in the comparison unit"
            converted = None
        output.append({"left": left["candidate_id"], "right": right["candidate_id"],
            "left_question_sha256": a["sha256"], "right_question_sha256": b["sha256"],
            "left_sources": a["sources"], "right_sources": b["sources"],
            "axis": "conditional_quantity", "quantity": left["quantity"], "comparable": comparable,
            "quantity_corresponds": transform is not None,
            "reason": reason,
            "left_question_id": left.get("question_id"), "right_question_id": right.get("question_id"),
            **_quantity_coordinates(left, right, comparable),
            "left_definition": left.get("definition"), "right_definition": right.get("definition"),
            "left_request": left.get("request"), "right_request": right.get("request"),
            "left_quantity_binding": left.get("quantity_binding"), "right_quantity_binding": right.get("quantity_binding"),
            "left_endpoints": left.get("endpoints"), "right_endpoints": right_endpoints,
            "right_endpoints_in_comparison_unit": converted if left.get("unit") != right.get("unit") else None,
            "left_status": left["status"], "right_status": right["status"],
            "left_fit_artifact": left.get("fit_artifact"), "left_fit_sha256": left.get("fit_sha256"),
            "right_fit_artifact": right.get("fit_artifact"), "right_fit_sha256": right.get("fit_sha256"),
            "meaning": ("Same declared quantity and matched inference assumptions"
                        if comparable else "Separate results with their original inference assumptions")})
    return output


def _quantity_comparisons(analyses, pair_subjects, pairs, schema):
    """Match frozen point quantities across files, retaining duplicate references."""
    saved = {}
    for analysis in analyses:
        data = analysis["result"]
        if data.get("result_kind") != "quantity.values/v1":
            continue
        answers = {tuple(answer["evidence_ref"]): answer["id"]
                   for answer in data["answers"] if answer["evidence_ref"]}
        for subject_index, subject in enumerate(data.get("results", [])):
            if subject["id"] not in pair_subjects:
                continue
            for index, quantity in enumerate(subject["quantities"]):
                key = value_digest({"subject": subject["id"], "quantity": quantity})
                item = saved.setdefault(key, {"subject": subject["id"], "quantity": quantity, "sources": []})
                evidence_path = ["results", subject_index, "quantities", index]
                item["sources"].append({"analysis_path": analysis.get("path"), "analysis_sha256": analysis.get("sha256"),
                                        "evidence_path": evidence_path,
                                        "saved_answer_id": answers[tuple(evidence_path)]})
    results = []
    for left, right in _ordered_evidence_pairs(saved.values(), pairs, lambda item: item["subject"],
                                               lambda item: item["quantity"]["quantity_id"]):
        a, b = left["quantity"], right["quantity"]
        transform, reason = quantity_correspondence(a, b, schema)
        comparable = reason is None
        converted = _converted_quantity(b["value"], transform) if comparable and b["valid"] else None
        delta = _finite(a["value"] - converted) if a["valid"] and converted is not None else None
        if comparable and delta is None:
            reason = ("Both quantity operands must be available" if not a["valid"] or not b["valid"]
                      else "The right value or ordered difference is not representable in the comparison unit")
        results.append({"axis": "quantity_point", "left": left["subject"], "right": right["subject"],
            "left_sources": left["sources"], "right_sources": right["sources"],
            "quantity": a["quantity_id"], **_quantity_coordinates(a, b, comparable),
            "coordinate_role": "difference" if comparable else None,
            "left_value": a["value"], "right_value": b["value"], "difference": delta,
            "right_value_in_comparison_unit": converted if a.get("unit") != b.get("unit") else None,
            "left_status": a["status"], "right_status": b["status"], "comparable": comparable,
            "left_definition": a["definition"], "right_definition": b["definition"],
            "left_quantity_binding": a.get("quantity_binding"), "right_quantity_binding": b.get("quantity_binding"),
            "reason": reason,
            "meaning": ("Ordered difference of the same quantity at frozen states"
                        if comparable else "Separate frozen operands with no established correspondence")})
    return results


def _analysis_comparisons(analyses, pairs, schema=None):
    """Differences of stored, explicitly matched estimands; no model calls or fitting."""
    results = []
    pair_subjects = {identifier for pair in pairs for identifier in pair}
    for analysis in analyses:
        data = analysis["result"]
        if data.get("result_kind") != "behavior.effects/v2" or data["outcome"] not in {"ok", "partial"}:
            continue
        entries = (row for row in data.get("results", []) if row["outcome"] in {"ok", "partial"})
        for left, right in _ordered_evidence_pairs(entries, pairs, lambda item: item["id"]):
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
    quantities = [*_question_comparisons(analyses, pair_subjects, pairs, schema),
                  *_quantity_comparisons(analyses, pair_subjects, pairs, schema)]
    for row in quantities:
        if row.get("quantity_corresponds", row["comparable"]):
            left, right = (row[side + "_quantity_binding"] for side in ("left", "right"))
            common = left.get("common_quantity_sha256")
            meaning = (common if common and common == right.get("common_quantity_sha256")
                       else [left["kind"], left["sha256"]])
            row["quantity_group_sha256"] = value_digest([
                row["quantity"], meaning, row["left_coordinate_role"], row["left"], row["right"]])
    results.extend(quantities)
    return results



def _pair_mathematics(analyses, pairs, records):
    """Quote only saved mathematical answers bound to these exact equation states."""
    known = {record["id"]: record for record in records}
    evidence = {}
    requested = {frozenset(pair) for pair in pairs}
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
                if frozenset((left, right)) not in requested:
                    continue
                if any(name not in sources or value_digest(sources[name]) != value_digest(known[name]) for name in (left, right)):
                    raise ValueError("Saved mathematical pair belongs to a different frozen Study subject state")
                evidence.setdefault(frozenset((left, right)), []).append({
                    **deepcopy(entry), "left": left, "right": right,
                    "request": deepcopy(request["math"]), "request_sha256": data["request_sha256"],
                    "source": {"analysis_sha256": analysis["sha256"],
                               "item_index": item_index, "equivalence_index": entry_index,
                               "math_artifacts": item.get("math_artifacts")},
                })
    return evidence


def _path_comparisons(analyses, pairs, schema):
    """Match exact public paths across saved jobs; every original source remains bound."""
    saved = {}
    pair_subjects = {identifier for pair in pairs for identifier in pair}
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
    for left, right in _ordered_evidence_pairs(saved.values(), pairs, lambda item: item["id"]):
        a, b = left["path"], right["path"]
        if a["path_identity"] != b["path_identity"]:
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


def _surface_comparisons(analyses, pairs, schema):
    """Subtract stored working values only on identical explicitly declared grids."""
    saved = []
    pair_subjects = {identifier for pair in pairs for identifier in pair}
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
    for (left, a, left_source), (right, b, right_source) in _ordered_evidence_pairs(saved, pairs, lambda item: item[0]):
        if a["surface_identity"] != b["surface_identity"]:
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
                        "input_readings": a["input_readings"], "input_reading_units": a["input_reading_units"],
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


def _simpler_alternatives(candidates, representatives, groups):
    alternatives = []
    for run, (record, _) in representatives.items():
        pool = [candidates[index] for index in groups[run]]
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


def _method_groups(context, records, candidates, representatives, groups):
    """Save membership and dominance once in Selection's original metric coordinates."""
    evaluation = {key: context.get(key) for key in ("data_sha256", "split_sha256", "comparison_risk", "purpose")}
    result = []
    for key, indices in groups.items():
        method, seed, attempt, fingerprint = key
        if method is None or seed is None:
            continue
        cohort = [{field: candidates[index][field] for field in ("id", "eligible", "rmse", "n_nodes")}
                  for index in indices]
        _mark_pareto(cohort)
        representative = representatives.get(key)
        evaluated = next((candidates[index] for index in indices if candidates[index].get("applicable_schema")),
                         candidates[indices[0]])
        states = {}
        for index in indices:
            summary = records[index].get("origin", {}).get("summary", {})
            state = {field: summary[field] for field in (
                "status", "native_execution_status", "reason", "termination_reason", "portable_status",
                "exported_candidates", "selection_candidates",
            ) if field in summary}
            if isinstance(summary.get("native_outputs"), list):
                state["native_output_records"] = len(summary["native_outputs"])
            if state:
                states[value_digest(state)] = state
        result.append({"id": f"method_{len(result) + 1}", "method": method, "seed": seed, "attempt_id": attempt,
            "condition_sha256": fingerprint, "evaluation": evaluation, "conditions": selection_conditions(evaluated),
            "candidate_ids": [row["id"] for row in cohort],
            "representative_id": representative[0]["id"] if representative else None,
            "pareto_ids": [row["id"] for row in cohort if row["pareto"]],
            "execution_states": list(states.values())})
    return result


def _cross_method_pareto(context, records, candidates, representatives):
    """Compare discovery candidates on the same Selection conditions and prepared plan."""
    batches, excluded = {}, []
    evaluation = {key: context.get(key) for key in ("data_sha256", "split_sha256", "comparison_risk", "purpose")}
    evaluation.update(requirements=context.get("requirements"),
                      additional_conditions=context.get("constraint_application", {}).get("additional", {}))
    representative_ids = {record["id"] for record, _ in representatives.values()}
    for record, candidate in zip(records, candidates, strict=True):
        origin = record.get("origin", {})
        method, seed, attempt = origin.get("engine"), origin.get("seed"), origin.get("attempt_id")
        summary = origin.get("summary", {})
        prepared = summary.get("prepared_sha256")
        if method is None or seed is None or not attempt or not prepared:
            excluded.append({"candidate_id": record["id"], "reason": "No frozen discovery attempt and prepared plan"})
            continue
        conditions = {key: origin.get(key) for key in ("search_requirements_ref", "search_response_mode")}
        key = (prepared, seed, value_digest(conditions))
        schemas, unbound, _ = batches.setdefault(key, ({}, [], conditions))
        binding = (candidate, method, {**summary, "attempt_id": attempt})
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
            attempts = {summary["attempt_id"]: {
                "method": method, **{key: summary[key] for key in (
                    "status", "native_execution_status", "reason", "termination_reason", "job_sha256", "attempt_id",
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


def _method_summaries(context, records, rows, representatives, groups, alternatives, arrays):
    """One readout per supplied attempt and applicability, including failures."""
    indices = {record["id"]: index for index, record in enumerate(records)}
    explicit = context.get("prediction_comparison")
    summaries = []
    for key, members in groups.items():
        engine, seed, attempt, condition = key
        native = records[members[0]].get("origin", {}).get("summary", {})
        representative = representatives.get(key)
        chosen, chosen_row = representative if representative is not None else (None, None)
        selector = explicit["reference"] if explicit else {"engine": "linear", "seed": seed}
        reference_key, reference_reason = reference_group(groups, selector)
        reference = representatives.get(reference_key)
        if reference is None and reference_reason is None:
            reference_reason = "Reference group has no eligible Selection representative"
        if reference is None:
            if explicit is None:
                reference_reason = "Linear reference with the same seed unavailable: " + reference_reason
            reference_reason += "; no substitute"
        improvement, comparison_status = None, "not_assessable"
        if chosen is not None and reference is not None:
            reference_record, reference_row = reference
            i, j = indices[chosen["id"]], indices[reference_record["id"]]
            valid = arrays[f"c{i}_selection_valid"] & arrays[f"c{j}_selection_valid"]
            region = study_region_mask(context, arrays, "selection", explicit["region"]) if explicit else np.ones(len(valid), bool)
            if explicit and (explicit["region"] != "all" or explicit["bounds"]):
                left, right = (row["regions"][explicit["region"]] for row in (reference_row, chosen_row))
            else:
                left, right = (row["metrics"]["selection"] for row in (reference_row, chosen_row))
            improvement, reference_reason = matched_rmse_improvement(
                left["rmse"], right["rmse"], n_rows=int(region.sum()), n_joint_valid=int(valid[region].sum()),
            )
            if improvement is not None:
                comparison_status = "reference" if chosen["id"] == reference_record["id"] else "descriptive_difference"
        metrics = chosen_row.get("metrics", {}).get("selection", {}) if chosen_row else None
        selection_valid = (arrays[f"c{indices[chosen['id']]}_selection_valid"]
                           if chosen is not None else None)
        summaries.append({
            "engine": engine, "seed": seed, "attempt_id": attempt, "condition_sha256": condition,
            "role": native.get("role") or native.get("capability_declaration", {}).get("role"),
            "status": native.get("status", "supplied"), "native_execution_status": native.get("native_execution_status"),
            "reason": native.get("reason") or (None if chosen else "No eligible finite Selection representative"),
            "candidate_ids": [records[index]["id"] for index in members],
            "n_candidates": sum(records[index]["kind"] != "native_result" for index in members),
            "n_eligible": sum(bool(rows[index].get("eligible")) for index in members),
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


def compare_equations(study_dir, *, run_dir, evaluations=(), pair_ids=None, pairs=None,
                      by_method=False, cross_method_pareto=False):
    """Compare fixed Selection representatives, all pairs of a subject set, or ordered pairs."""
    with open_study_evidence(study_dir, verify_sources=True) as evidence:
        return _compare_equations(study_dir, evidence, run_dir=run_dir, evaluations=evaluations,
                                  pair_ids=pair_ids, pairs=pairs, by_method=by_method,
                                  cross_method_pareto=cross_method_pareto)


def _comparison_request(records, representatives, *, pair_ids, pairs, by_method):
    known = {record["id"] for record in records}
    if sum((by_method, pair_ids is not None, pairs is not None)) > 1:
        raise ValueError("Choose by_method, a pair_ids subject set, or ordered pairs")
    if pairs is not None:
        if (not isinstance(pairs, (list, tuple)) or not pairs
                or any(not isinstance(pair, (list, tuple)) or len(pair) != 2
                       or any(not isinstance(identifier, str) or identifier not in known for identifier in pair)
                       or pair[0] == pair[1] for pair in pairs)):
            raise ValueError("Ordered pairs require two distinct immutable Study subject IDs per pair")
        if len({frozenset(pair) for pair in pairs}) != len(pairs):
            raise ValueError("Each pair of subjects can be requested once; select its left and right order")
        display = list(dict.fromkeys(identifier for pair in pairs for identifier in pair))
        return display, [tuple(pair) for pair in pairs], "explicit ordered pairs"
    if by_method:
        pair_ids = [record["id"] for record, _ in representatives.values()]
    elif pair_ids is None:
        if len(records) > 1:
            raise ValueError("Choose a comparison scope. Available IDs: " + ", ".join(record["id"] for record in records))
        pair_ids = [record["id"] for record in records]
    if (not isinstance(pair_ids, (list, tuple)) or any(not isinstance(item, str) for item in pair_ids)
            or len(set(pair_ids)) != len(pair_ids) or not set(pair_ids) <= known):
        raise ValueError("Pair subjects must be unique IDs from this immutable study")
    requested = set(pair_ids)
    ordered = [record["id"] for record in records if record["id"] in requested]
    mode = ("all frozen method representatives" if by_method else
            "all pairs of explicit subjects" if pair_ids else "individual reading only")
    return list(pair_ids), list(combinations(ordered, 2)), mode


def _compare_equations(study_dir, evidence, *, run_dir, evaluations, pair_ids, pairs, by_method, cross_method_pareto):
    from .equation_evaluation.api import read_evaluation_result
    from .selection import select_representatives

    if not isinstance(cross_method_pareto, bool):
        raise ValueError("cross_method_pareto requires true or false")
    context, records, rows, arrays = evidence
    method_members = selection_groups(records, rows)
    method_representatives = select_representatives(records, rows, groups=method_members)
    display_ids, ordered_pairs, pair_mode = _comparison_request(
        records, method_representatives, pair_ids=pair_ids, pairs=pairs, by_method=by_method)
    indices = {record["id"]: index for index, record in enumerate(records)}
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
        analyses.append({"path": relative_reference(directory, path), "sha256": digest(path), "result": result})
    mathematical_pairs = _pair_mathematics(analyses, ordered_pairs, records)
    candidates = []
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
            item["family"] = "syntax-" + value_digest(canonical(record["equation"], scaffold=True))[:12]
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
    pairs, unavailable, pair_arrays = [], [], {}
    for left, right in ordered_pairs:
        i, j = indices[left], indices[right]
        if not prediction_equations(records[i]) or not prediction_equations(records[j]):
            unavailable.append({"left": left, "right": right,
                                "reason": "At least one subject has no X-only prediction; compare its declared relation separately"})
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
            "frozen_state_equal": equivalent and same_domain,
            "mathematics": [{**answer, "orientation": "same_as_pair" if answer["left"] == records[i]["id"] else "opposite_to_pair"}
                            for answer in mathematical_pairs.get(frozenset((records[i]["id"], records[j]["id"])), [])],
            "same_scaffold": candidates[i]["family"] == candidates[j]["family"]
            if candidates[i]["family"] is not None and candidates[j]["family"] is not None
            else None,
            "scientific_hypotheses": [context.get("hypothesis_groups", {}).get(records[k]["id"]) for k in (i, j)],
        }
        left_valid, right_valid = arrays[f"c{i}_domain_valid"], arrays[f"c{j}_domain_valid"]
        distinct = np.flatnonzero(left_valid != right_valid)
        if len(distinct):
            index = int(distinct[0])
            row["execution_probe_difference"] = {
                "working_point": arrays["domain_X"][index].tolist(), "point_index": index,
                "left_valid": bool(left_valid[index]), "right_valid": bool(right_valid[index]),
                "scope": "Finite frozen execution at a shared numerical probe",
            }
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
    result = {
        "schema_version": COMPARISON_SCHEMA,
        "study": relative_reference(directory, study_dir),
        "study_sha256": study_hash,
        "purpose": context["purpose"],
        "engineering_tolerance": context["engineering_tolerance"],
        "comparison_risk": context.get("comparison_risk", {}),
        "display_ids": display_ids,
        "display_rule": SELECTION_REPRESENTATIVE_RULE if by_method else pair_mode,
        "candidates": candidates,
        "method_groups": _method_groups(context, records, candidates, method_representatives, method_members),
        "simpler_alternatives": _simpler_alternatives(candidates, method_representatives, method_members) if by_method else [],
        "pairs": pairs,
        "pair_scope": {
            "ids": display_ids, "pairs": [list(pair) for pair in ordered_pairs], "mode": pair_mode,
            "all_candidate_evaluations_retained": True,
        },
        "analyses": analyses,
        "analysis_comparisons": (_analysis_comparisons(analyses, ordered_pairs, context)
                                 + _path_comparisons(analyses, ordered_pairs, context)
                                 + _surface_comparisons(analyses, ordered_pairs, context)),
        "interpretation": "Similarity is not accuracy or physical superiority; no hypothesis selected",
    }
    result["unavailable_prediction_comparisons"] = unavailable
    result["scientific_hypotheses"] = context.get("hypothesis_groups", {})
    if cross_method_pareto:
        result["cross_method_pareto"] = _cross_method_pareto(context, records, candidates, method_representatives)
    if by_method and (prediction_comparison := frozen_prediction_comparison(context, method_representatives, method_members)):
        result["prediction_comparison"] = prediction_comparison
        if prediction_comparison["reference_id"] is None:
            result["prediction_comparison_unavailable"] = {
                "protocol": prediction_comparison, "n_rows": None, "partition": "Audit plan",
                "scope": "Reference availability determined from the frozen Selection comparison; no audit observations used",
                "results": missing_reference_answers(display_ids, prediction_comparison["reference_unavailable_reason"]),
            }
    result["method_summaries"] = _method_summaries(
        context, records, rows, method_representatives, method_members, result["simpler_alternatives"], arrays,
    ) if by_method else []
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".comparison-", dir=directory.parent) as temporary:
        staged = Path(temporary) / "comparison"
        staged.mkdir()
        pair_arrays["comparison_sha256"] = np.asarray(value_digest(result))
        np.savez_compressed(staged / "pair_arrays.npz", **pair_arrays)
        result["pair_arrays_sha256"] = digest(staged / "pair_arrays.npz")
        write_json(staged / "comparison.json", result)
        if directory.exists():
            directory.rmdir()  # Refuses to remove a concurrent writer's nonempty output.
        staged.rename(directory)
    return directory
