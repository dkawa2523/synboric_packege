"""Compare saved evidence and compose explicit Selection studies; never fit or adopt."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .data import digest, read_json, value_digest, write_json
from .equation_evaluation.api import load_study
from .equation_evaluation.numerical import study_region_mask, train_range_labels
from .expression_graph import expanded_equation
from .hypotheses import prediction_equations
from .metrics import _mark_pareto, mean_squared_error_contrast, prediction_metrics, squared_error_contrast
from .question_results import resolved_questions, same_question
from .selection import SELECTION_REPRESENTATIVE_RULE, frozen_prediction_comparison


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
        evaluations.append(evaluate_equations(
            study, "interpretation", run_dir=root / "equation-conditions",
            options={"ids": representative_ids, "conditions_only": True},
        ))
    comparison = compare_equations(study, run_dir=root / "comparison", by_method=True, evaluations=evaluations)
    frozen = read_json(comparison / "comparison.json")
    output = export_outputs(comparison, output_dir=output_dir if output_dir is not None else root / "outputs")
    write_json(root / "comparison_summary.json", {
        "partition": "Selection", "final_accessed": False, "adoption_performed": False,
        "rule": frozen["display_rule"], "representative_ids": frozen["display_ids"], "output": str(output),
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
            if left.get("quantity") != right.get("quantity") or not same_question(left, right):
                continue
            if not left.get("quantity_binding") or left["quantity_binding"] != right.get("quantity_binding"):
                continue
            output.append({**common, "axis": "conditional_quantity", "quantity": left["quantity"],
                "definition": left.get("definition"), "quantity_binding": left["quantity_binding"], "unit": left.get("unit"),
                "left_endpoints": left.get("endpoints"), "right_endpoints": right.get("endpoints"),
                "left_status": left["status"], "right_status": right["status"],
                "left_fit_artifact": left.get("fit_artifact"), "left_fit_sha256": left.get("fit_sha256"),
                "right_fit_artifact": right.get("fit_artifact"), "right_fit_sha256": right.get("fit_sha256"),
                "meaning": "same saved quantity meaning, structure/target binding and assumptions; interval overlap is not equivalence or superiority"})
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


def _analysis_comparisons(analyses, pair_subjects):
    """Differences of stored, explicitly matched estimands; no model calls or fitting."""
    results = []
    for analysis in analyses:
        data = analysis["result"]
        if data["outcome"] != "ok":
            continue
        for left, right in combinations([r for r in data.get("results", []) if r["outcome"] == "ok"], 2):
            if not {left["id"], right["id"]} <= pair_subjects:
                continue
            if data.get("result_kind") == "behavior.effects/v1":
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
                        results.append(
                            {
                                "axis": "behavior",
                                "left": left["id"],
                                "right": right["id"],
                                "feature": a["feature"],
                                "region": a["region"],
                                "centering": a["centering"],
                                "curve_grid_rms_difference": prediction_metrics(
                                    np.asarray(a["effect"]), np.asarray(b["effect"])
                                )["rmse"],
                                "mean_prediction_difference": _finite(left["mean_prediction"] - right["mean_prediction"]),
                                "unit": a["effect_unit"],
                                "meaning": "equal-weight stored grid; centered effects and absolute prediction levels kept separate",
                            }
                        )
    results.extend(_question_comparisons(analyses, pair_subjects))
    return results


def _path_comparisons(analyses, pair_subjects):
    """Compare stored same-point public-coordinate curves; no new predictions."""
    output = []
    for analysis in analyses:
        data = analysis["result"]
        if data.get("result_kind") != "interpretation.readout/v1":
            continue
        for left, right in combinations(data.get("results", []), 2):
            if left["id"] not in pair_subjects or right["id"] not in pair_subjects:
                continue
            for a in left.get("paths", []):
                for b in right.get("paths", []):
                    keys = ("id", "at", "direction", "steps", "path_unit", "input_units", "source_points", "unit")
                    if any(a.get(k) != b.get(k) for k in keys):
                        continue
                    av = np.asarray([np.nan if v is None else v for v in a["prediction"]])
                    bv = np.asarray([np.nan if v is None else v for v in b["prediction"]])
                    difference, joint, valid = _difference(av, bv, np.asarray(a["valid"]), np.asarray(b["valid"]))
                    index = int(np.nanargmax(abs(difference))) if valid.any() and np.array_equal(joint, valid) else None
                    output.append(
                        dict(
                            axis="path_response_difference",
                            left=left["id"],
                            right=right["id"],
                            path_id=a["id"],
                            analysis_sha256=analysis["sha256"],
                            steps=a["steps"],
                            path_unit=a["path_unit"],
                            unit=a["unit"],
                            difference=[float(v) if np.isfinite(v) else None for v in difference],
                            joint_prediction_valid=joint.tolist(),
                            valid=valid.tolist(),
                            common_coverage=float(joint.mean()),
                            difference_coverage=float(valid.mean()),
                            difference_reason="Some finite prediction differences exceed float64" if np.any(joint & ~valid) else None,
                            maximum_difference=float(abs(difference[index])) if index is not None else None,
                            maximum_point=dict(zip(a["source_columns"], a["source_points"][index], strict=True))
                            if index is not None
                            else None,
                            meaning="Largest valid disagreement among requested feasible grid points only; invalid coverage shown separately. Not an optimum experiment or causal recommendation.",
                        )
                    )
    return output


def _labeled_members(labels):
    names, ordinal, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    members = np.split(np.argsort(ordinal, kind="stable"), np.cumsum(sizes)[:-1])
    return list(zip(names.tolist(), members, strict=True)) if len(names) else []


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
                     groups=(), segments=()):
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
        rms, rms_reason, loss, loss_reason = _paired_scores(
            left[members], right[members], paired, weights[members], (significand[members], exponent[members]),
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


def compare_equations(study_dir, *, run_dir, evaluations=(), pair_ids=None, by_method=False):
    """Store one display set. In normal runs, freeze one Selection representative per engine/seed."""
    from .selection import select_representatives

    context, records, rows, arrays = load_study(study_dir)
    known = {record["id"] for record in records}
    method_representatives = select_representatives(records, rows) if by_method else {}
    display_ids = [record["id"] for record, _ in method_representatives.values()] if by_method else None
    if by_method and pair_ids is None:
        pair_ids = display_ids
    if pair_ids is not None and (len(set(pair_ids)) != len(pair_ids) or not set(pair_ids) <= known):
        raise ValueError("Pair subjects must be unique IDs from this immutable study")
    pair_subjects = known if pair_ids is None else set(pair_ids)
    frozen = [value_digest(record["equation"]) if record["kind"] == "explicit" else None for record in records]
    directory = Path(run_dir).resolve()
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise ValueError(f"Output must be new/empty: {directory}")
    study_hash = digest(Path(study_dir) / "study.json")
    analyses = []
    for path in evaluations:
        path = Path(path)
        path = path / "result.json" if path.is_dir() else path
        result = read_json(path)
        if result["study_sha256"] != study_hash:
            raise ValueError("Evaluation context/pool changed; stale evidence cannot be compared")
        analyses.append({"path": str(path.resolve()), "sha256": digest(path), "result": result})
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
    _mark_pareto(candidates)
    if display_ids is None:
        display_ids = []
        seen = set()
        for item in sorted(candidates, key=lambda r: (r["rmse"] is None, r["rmse"] or 0, r["id"])):
            family = item["family"] or item["kind"]
            if item["eligible"] and family not in seen:
                display_ids.append(item["id"])
                seen.add(family)
            if len(display_ids) == 3:
                break
    bounded_display = pair_ids is None and len(records) > 16
    if bounded_display:
        # Retain every individual candidate. Only pairwise display calculations
        # are bounded; users can explicitly request any other/all subjects.
        ranked = sorted((r for r in candidates if r["rmse"] is not None), key=lambda r: (r["rmse"], r["candidate_id"]))
        selected = [r["id"] for r in ranked if r["id"] in display_ids]
        if ranked and ranked[-1]["candidate_id"] not in selected:
            selected.append(ranked[-1]["candidate_id"])
        pair_subjects = set(selected)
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
        "schema_version": 1,
        "study": str(Path(study_dir).resolve()),
        "study_sha256": study_hash,
        "purpose": context["purpose"],
        "engineering_tolerance": context["engineering_tolerance"],
        "display_ids": display_ids,
        "display_rule": SELECTION_REPRESENTATIVE_RULE if by_method else "Lowest eligible stored Selection error by distinct syntax or relation kind, up to three displayed. All candidates retained.",
        "candidates": candidates,
        "simpler_alternatives": _simpler_alternatives(records, candidates, method_representatives),
        "pairs": pairs,
        "pair_scope": {
            "ids": [record["id"] for record in records if record["id"] in pair_subjects],
            "mode": "bounded default display subjects; other pairs uncomputed, not zero"
            if bounded_display
            else "all subjects"
            if pair_ids is None
            else "explicit subjects; other pairs uncomputed, not zero",
            "default_rule": "For pools above16: lowest Selection-error eligible members of up to3 syntax groups plus one highest-error finite candidate. Display computation only, no adoption; explicit pair_ids overrides."
            if bounded_display
            else None,
            "all_candidate_evaluations_retained": True,
        },
        "families": recurrence,
        "analyses": analyses,
        "analysis_comparisons": _analysis_comparisons(analyses, pair_subjects) + _path_comparisons(analyses, pair_subjects),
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
    if by_method and (prediction_comparison := frozen_prediction_comparison(context, method_representatives)):
        result["prediction_comparison"] = prediction_comparison
    representatives = []
    for members in families.values():
        members = [row for row in candidates if row["id"] in members and row["eligible"]]
        if members:
            representatives.append(min(members, key=lambda r: (r["n_nodes"], r["rmse"], r["id"]))["id"])
    annotated = {}
    for row in candidates:
        annotation = context.get("hypothesis_groups", {}).get(row["id"])
        if annotation and row["eligible"]:
            annotated.setdefault(annotation["label"], []).append(row)
    if annotated:
        representatives = [min(items, key=lambda r: (r["rmse"], r["id"]))["id"] for items in annotated.values()]
    representatives += [
        r["id"] for r in candidates if r["eligible"] and r["kind"] != "explicit" and r["id"] not in representatives
    ]
    result["representative_ids"] = representatives
    result["representative_rule"] = (
        "user-labeled hypothesis: lowest Selection error display member; otherwise smallest eligible syntax member; non-explicit prediction views retained. Display only, not adoption or proof of mechanism"
    )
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
