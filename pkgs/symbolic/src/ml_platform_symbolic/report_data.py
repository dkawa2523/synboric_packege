"""Read-only presentation view of stored scientific evidence.

This module formats coordinates, checks artifact identities and assembles values.
It never predicts, fits, scores or decides scientific adoption.
"""

from pathlib import Path

import numpy as np

from .data import digest, input_variables, model_output, public_unit, read_json, value_digest
from .equation_evaluation.api import open_study_evidence, read_final_claim
from .equation_evaluation.numerical import source_public
from .equation_output import condition_text, equation_outputs
from .question_results import resolved_questions
from .selection import load_audit
from .units import conversion, unit_policy


def _display_unit_labels(schema, display_units):
    """Label public-coordinate values only; never convert or establish dimensions.

    Raw labels can supplement unknown/unit-1 identity coordinates. For physical
    coordinates the declared label must name the SAME numeric coordinate, not
    merely a dimensionally compatible unit. Frozen source maps remain authority.
    """
    definitions = [*input_variables(schema), schema["target"]]
    by_column = {item["column"]: item for item in definitions}
    if not isinstance(display_units, dict) or set(display_units) - set(by_column):
        raise ValueError("Display units must map known public columns to source labels")
    labels = {}
    for column, label in display_units.items():
        if not isinstance(label, str) or not label.strip() or "\n" in label:
            raise ValueError("Display units require nonempty single-line source labels")
        definition = by_column[column]
        public = public_unit(schema, definition)
        frozen = (schema.get("unit_coordinates") or {}).get("columns", {}).get(column, {})
        if public in (None, "1"):
            if (frozen.get("scale", 1) != 1 or frozen.get("offset", 0) != 0
                    or definition.get("unit") not in (None, "1")):
                raise ValueError(f"Display label for {column} cannot relabel transformed coordinates")
            labels[column] = f"{label} source label; model={public or 'unknown'}"
        else:
            with unit_policy(schema):
                scale, offset = conversion(label, public)
            if abs(scale - 1) > 1e-14 or offset != 0:
                raise ValueError(f"Display label for {column} differs from plotted coordinate {public}")
            labels[column] = label
    return labels


def _equation_fields(output):
    saved = output or {}
    return dict(formula=saved.get("text"), public_formula=saved.get("public_text"),
                parameters=saved.get("parameters", []), equation_output=output)


def _metrics(values, schema):
    if values is None:
        return None
    result = dict(values)
    for key in ("rmse", "mae"):
        if values.get(key) is not None:
            result[key] = _public_number(values[key], schema, difference=True)
            if result[key] is None:
                result["reason"] = "Saved metric cannot be represented in the public unit"
    return result


def _public_number(value, schema, *, difference=False):
    if value is None or not np.isfinite(value):
        return None
    try:
        return float(model_output(value, schema, difference=difference))
    except ValueError:
        return None


def _counterexample_point(values, schema):
    """Label a saved working witness and format its frozen source coordinates."""
    if "counterexample_X" not in values:
        return {}
    working = schema.get("variables", [])
    result = dict(counterexample_coordinates="working inputs",
                  counterexample_working_columns=[v["column"] for v in working],
                  counterexample_working_units=[v.get("unit") for v in working],
                  counterexample_inputs=None, counterexample_input_units=None,
                  counterexample_input_coordinates="public source inputs",
                  counterexample_conversion_reason=None)
    try:
        point = np.asarray(values["counterexample_X"], dtype=float)
        if point.shape != (len(working),) or not np.isfinite(point).all():
            raise ValueError("Saved witness is not a finite point in the frozen working schema")
        if not schema.get("input_geometry"):
            raise ValueError("Frozen input geometry is unavailable; public witness coordinates are not inferred")
        variables = input_variables(schema)
        with np.errstate(over="ignore", invalid="ignore"):
            public = source_public(point[None, :], schema)[0]
        if public.shape != (len(variables),) or not np.isfinite(public).all():
            raise ValueError("Saved witness cannot be represented in public source coordinates")
        result.update(counterexample_inputs={v["column"]: float(x) for v, x in zip(variables, public, strict=True)},
                      counterexample_input_units={v["column"]: public_unit(schema, v) for v in variables})
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        result["counterexample_conversion_reason"] = str(exc)
    return result


def _public_pair_metrics(values, schema):
    result = dict(values)
    result.update(_counterexample_point(values, schema))
    for key in ("prediction_rms_difference", "maximum_prediction_difference"):
        if key in values:
            result[key] = _public_number(values[key], schema, difference=True)
    if "paired_mse_difference" in values:
        converted_once = _public_number(values["paired_mse_difference"], schema, difference=True)
        loss = _public_number(converted_once, schema, difference=True)
        result["paired_mse_difference"] = loss
        unit = public_unit(schema, schema["target"])
        result["paired_mse_difference_unit"] = f"({unit})^2" if unit is not None else None
        if values["paired_mse_difference"] is not None and loss is None:
            result["paired_mse_difference_reason"] = "Saved loss contrast cannot be represented in the public unit"
    if values.get("prediction_rms_difference") is not None and result["prediction_rms_difference"] is None:
        result["reason"] = "Saved prediction RMS difference cannot be represented in the public unit"
    if values.get("maximum_prediction_difference") is not None and result["maximum_prediction_difference"] is None:
        result["difference_reason"] = "Saved maximum prediction difference cannot be represented in the public unit"
    return result


def _public_values(values, schema, *, difference=False):
    try:
        return np.asarray(model_output(values, schema, difference=difference))
    except ValueError:
        # One display conversion can be outside float64 without invalidating
        # the otherwise usable coordinates or the saved calculation.
        return np.asarray([_public_number(value, schema, difference=difference) for value in values], dtype=float)


def _public_difference(values, mask, schema, *, squared=False):
    saved = mask & np.isfinite(values)
    public = _public_values(np.where(saved, values, np.nan), schema, difference=True)
    if squared:
        public = _public_values(public, schema, difference=True)
    valid = saved & np.isfinite(public)
    return [float(value) if ok else None for value, ok in zip(public, valid, strict=True)], saved.tolist(), valid.tolist()


def _audit_support(support, schema):
    if support is not None:
        support = {**support, "criteria": dict(support.get("criteria", {}))}
        for quantities, key in ((support, "observed_rmse"), (support["criteria"], "rmse_max")):
            if quantities.get(key) is not None:
                quantities[key] = _public_number(quantities[key], schema, difference=True)
                if quantities[key] is None:
                    support["display_reason"] = "Saved RMSE or limit cannot be represented in the public unit"
        support["unit"] = public_unit(schema, schema["target"])
    return support


def _audit_scatter(scatter, schema, fields, *, difference=False):
    """Project the saved points while retaining the original prediction mask."""
    result = dict(scatter)
    for field in fields:
        values = np.asarray(scatter[field], dtype=float)
        public = _public_values(values, schema, difference=difference)
        if (np.isfinite(values) & ~np.isfinite(public)).any():
            result["display_reason"] = "Some saved finite coordinates cannot be represented in the public unit"
        result[field] = public.tolist()
    return result


def _audit_quantities(row, schema):
    """One working-to-public difference conversion for all audit displays."""
    scatter = row.get("prediction_scatter")
    residual = row.get("residual_scatter")
    converted = {}
    if scatter is not None:
        converted["prediction_scatter"] = _audit_scatter(scatter, schema, ("observed", "predicted"))
    if residual is not None:
        converted["residual_scatter"] = _audit_scatter(residual, schema, ("y",), difference=True)
    for key in ("strata", "train_range", "regions"):
        if key in row:
            converted[key] = {name: _metrics(values, schema) for name, values in row[key].items()}
        support_key = f"{key}_prediction_support"
        if support_key in row:
            converted[support_key] = {
                name: _audit_support(evidence, schema) for name, evidence in row[support_key].items()
            }
    return {
        **row,
        "strata": {},
        **converted,
        "target_metrics": _metrics(row.get("target_metrics"), schema),
        "prediction_support": _audit_support(row.get("prediction_support"), schema),
    }


def _public_mapping(context):
    schema = {
        key: context[key] for key in ("variables", "target", "unit_coordinates", "input_geometry") if key in context
    }
    source = input_variables(schema)
    lines, columns = [], []
    frozen = (context.get("unit_coordinates") or {}).get("columns", {})
    for variable in source:
        name = variable["column"]
        unit = public_unit(schema, variable)
        item = frozen.get(name, {})
        a, b = item.get("scale", 1.0), item.get("offset", 0.0)
        lines.append(
            f"{name}_work [{variable.get('unit') or 'unknown'}] = {a:g} * {name} [{unit or 'unknown'}] + ({b:g})"
        )
        columns.append(
            dict(
                column=name,
                public_unit=unit,
                working_unit=variable.get("unit"),
                scale=a,
                offset=b,
                coordinate_role=variable.get("coordinate_role"),
            )
        )
    mapping = (context.get("input_geometry") or {}).get("map")
    if mapping:
        if mapping.get("kind") != "affine_chart":
            lines.append("Public formula conversion unavailable for this map; no physical equation invented")
        else:
            for name, row, b in zip(
                mapping["target_columns"], mapping["forward"]["matrix"], mapping["forward"]["offset"], strict=True
            ):
                expression = " + ".join(f"({a:g}) * {v['column']}_work" for a, v in zip(row, source, strict=True) if a)
                lines.append(f"{name}_work = {expression or '0'} + ({b:g})")
    target = context["target"]
    item = frozen.get(target["column"], {})
    a, b = item.get("scale", 1.0), item.get("offset", 0.0)
    target_unit = public_unit(schema, target)
    lines.append(
        f"{target['column']}_work [{target.get('unit') or 'unknown'}] = {a:g} * {target['column']} [{target_unit or 'unknown'}] + ({b:g})"
    )
    output = f"{target['column']} [{target_unit or 'unknown'}] = (F_work - ({b:g})) / ({a:g})"
    return schema, columns, lines, output


def _input_distance_view(evidence, arrays, ids, *, partition, prefix=""):
    if evidence is None:
        return None
    groups = arrays.get(prefix + "groups" if prefix else "group", [None] * len(ids))
    values, status, marginal, constant = (
        arrays[f"{prefix}input_distance{suffix}"] for suffix in (
            "", "_status", "_outside_marginal_range", "_constant_feature_changed",
        )
    )
    if not len(ids) == len(values) == len(status) == len(marginal) == len(constant) == len(groups) == evidence["n_rows"]:
        raise ValueError(f"Saved {partition} input distances do not align with observation IDs")
    return {
        **evidence, "partition": partition,
        "rows": [
            dict(sample_id=str(sid), group=str(group) if group is not None else None,
                 input_distance=float(value) if np.isfinite(value) else None, input_distance_status=str(state),
                 outside_train_marginal_range=bool(outside) if outside >= 0 else None,
                 changed_train_constant_input=bool(changed) if changed >= 0 else None)
            for sid, group, value, state, outside, changed in zip(ids, groups, values, status, marginal, constant, strict=True)
        ],
    }


def _audit_pair_evidence(audit, arrays, sample_ids, schema):
    pairs = []
    n_rows = len(sample_ids)

    def vector(key):
        values = arrays[key]
        if values.shape != (n_rows,):
            raise ValueError(f"Saved audit pair evidence differs from the observation IDs: {key}")
        return values

    for summary in audit.get("pairs", []):
        key = summary["array_key"]
        pair = {field: summary[field] for field in ("left", "right")}
        pair["joint_prediction_valid"] = vector(f"{key}_joint_valid").tolist()
        for quantity in ("difference", "squared_error_difference"):
            pair[quantity], pair[f"working_{quantity}_valid"], pair[f"{quantity}_valid"] = _public_difference(
                vector(f"{key}_{quantity}"), vector(f"{key}_{quantity}_valid"), schema,
                squared=quantity == "squared_error_difference",
            )
        pairs.append(pair)
    if not pairs:
        return None

    source = arrays["pair_inputs"]
    variables = input_variables(schema)
    if source.shape != (n_rows, len(variables)):
        raise ValueError("Saved audit pair inputs do not align with public input columns and observation IDs")
    return {
        "sample_id": sample_ids.tolist(),
        "observed": _public_values(vector("observed"), schema).tolist(),
        "inputs": {variable["column"]: source[:, index].tolist() for index, variable in enumerate(variables)},
        "regions": {name: vector(key).tolist() for name, key in audit.get("region_masks", {}).items()},
        "pairs": pairs,
        **{key: vector(key).tolist() for key in ("group", "strata", "train_range") if key in arrays},
    }


def _audit_view(directory, comparison, decision, decision_hash, records, *, comparison_hash, schema):
    if directory is None:
        return {"provided": False, "label": "Final監査未読込。この表示からFinal支持を判断できません。", "rows": {}}
    directory = Path(directory)
    support = directory / "audit_support.json"
    raw = directory / "audit.json"
    summary = directory / "result_summary.json"
    finalized = read_json(summary) if summary.exists() else None
    data = None
    if finalized is not None and finalized.get("audit_path"):
        if (decision is None or finalized.get("decision") != decision
                or finalized.get("selected_id") != decision.get("selected_id")):
            raise ValueError("Final result and displayed decision differ")
        if digest(directory / "frozen_prediction.json") != finalized["frozen_prediction_sha256"]:
            raise ValueError("Frozen prediction changed")
        data = {
            "study_sha256": decision["study_sha256"], "decision_sha256": decision_hash,
            "audit_path": str(directory / finalized["audit_path"]),
            "audit_sha256": finalized["audit_sha256"],
            "scope": "Frozen predictor evaluated on stored Final observations; see its recorded exposure at choice",
        }
        support = summary
    if data is not None or support.exists() or raw.exists():
        if data is None:
            data = read_json(support) if support.exists() else None
        if data is None:
            audit, pool = load_audit(directory)
            explicit_ids = (decision or {}).get("audit_ids")
            if pool.get("decision_sha256") is not None:
                if not explicit_ids:
                    raise ValueError("Full-pool audit requires its explicit support assessment")
                if (pool["decision_sha256"] != decision_hash or pool["scored_ids"] != explicit_ids
                        or decision["comparison_sha256"] != comparison_hash):
                    raise ValueError("Explicit audit subjects differ from the frozen decision/comparison")
                scope = "Explicit Selection hypotheses evaluated on the stored observations"
            elif "scored_indices" not in pool:
                raise ValueError("Full-pool audit requires its explicit support assessment")
            else:
                scope = "Frozen Selection representatives evaluated on the stored observations"
            if pool.get("comparison_sha256") is not None and pool["comparison_sha256"] != comparison_hash:
                raise ValueError("Final audit uses a different frozen representative comparison")
            if pool.get("scored_ids") != [pool["ids"][i] for i in pool["scored_indices"]]:
                raise ValueError("Frozen representative indices differ")
            if pool["scored_ids"] != [row["id"] for row in audit["results"]]:
                raise ValueError("Scored representatives differ from frozen choice")
            data = {"study_sha256": audit["study_sha256"], "decision_sha256": decision_hash,
                    "audit_path": str(raw), "audit_sha256": digest(raw), "results": audit["results"],
                    "scope": scope}
            support = raw
        else:
            audit_path = Path(data["audit_path"])
            if audit_path.name != "audit.json" or digest(audit_path) != data["audit_sha256"]:
                raise ValueError("Final audit changed after support assessment")
            audit, pool = load_audit(audit_path.parent)
            if finalized is not None and finalized.get("audit_path"):
                if (pool.get("decision_sha256") != decision_hash
                        or pool.get("scored_ids") != [decision["selected_id"]]
                        or pool.get("scored_ids") != [row["id"] for row in audit["results"]]
                        or pool["scored_ids"] != [pool["ids"][i] for i in pool["scored_indices"]]
                        or audit.get("external_observations") is not None):
                    raise ValueError("Final audit subjects differ from the adopted predictor")
                data["results"] = audit["results"]
        if data["study_sha256"] != comparison["study_sha256"] or data["decision_sha256"] != decision_hash:
            raise ValueError("Final support belongs to a different study/decision")
        if audit["study_sha256"] != comparison["study_sha256"]:
            raise ValueError("Final audit study differs")
        if audit.get("pairs") and pool.get("comparison_sha256") != comparison_hash:
            raise ValueError("Audit pairs use a different frozen comparison")
        external = audit.get("external_observations")
        partition = "External" if external is not None else "Final"
        rows = {row["id"]: row for row in data["results"]}
        prediction_path = Path(data["audit_path"]).with_name("predictions.npz")
        input_distance = pair_evidence = None
        with np.load(prediction_path, allow_pickle=False) as arrays:
            observed = arrays["observed"]
            sample_ids = arrays["sample_id"]
            input_distance = _input_distance_view(
                audit.get("input_distance"), arrays, sample_ids, partition=partition,
            )
            if audit.get("pairs"):
                pair_evidence = _audit_pair_evidence(audit, arrays, sample_ids, schema)
            train_range = arrays["train_range"].tolist() if "train_range" in arrays else None
            if train_range is not None and len(train_range) != len(sample_ids):
                raise ValueError(f"Stored {partition} range labels have a different length")
            for index, candidate_id in enumerate(pool["ids"]):
                prefix = f"c{index}"
                if candidate_id not in rows or f"{prefix}_prediction" not in arrays:
                    continue
                prediction, valid = arrays[f"{prefix}_prediction"], arrays[f"{prefix}_valid"]
                if not len(observed) == len(prediction) == len(valid) == len(sample_ids):
                    raise ValueError(f"Stored {partition} plot coordinates have different lengths")
                rows[candidate_id]["prediction_scatter"] = dict(
                    observed=observed.tolist(), predicted=prediction.tolist(), valid=valid.tolist(),
                    sample_id=sample_ids.tolist(), scope=audit["final_evidence_role"],
                    **({"train_range": train_range} if train_range is not None else {}))
                residual = arrays[f"{prefix}_residual"]
                if len(residual) != len(observed):
                    raise ValueError(f"Stored {partition} residual has a different length")
                rows[candidate_id]["residual_scatter"] = dict(y=residual.tolist(), valid=valid.tolist())
        if not set(rows) <= {record["id"] for record in records}:
            raise ValueError("Audit contains different hypotheses")
        pairs = [
            {
                **_public_pair_metrics(pair, schema),
                **{key: [_public_pair_metrics(subset, schema) for subset in pair.get(key, [])]
                   for key in ("groups", "segments")},
            }
            for pair in audit.get("pairs", [])
        ]
        return dict(
            provided=True,
            label=data["scope"],
            partition=partition,
            history=audit.get("final_history"),
            role=audit["final_evidence_role"],
            rows=rows,
            source=str(support.resolve()),
            source_sha256=digest(support),
            **({"external_observations": external, "history_scope": audit.get("history_scope")} if external is not None else {}),
            **({"train_ranges": audit["train_ranges"]} if "train_ranges" in audit else {}),
            **({"input_distance": input_distance} if input_distance is not None else {}),
            **({"pairs": pairs} if pairs else {}),
            **({"pair_evidence": pair_evidence} if pair_evidence is not None else {}),
        )
    path = directory / "result_summary.json"
    if not path.exists():
        raise ValueError(
            "Use a finalized result or explicitly assessed audit_support; raw audit metrics are not an adoption decision"
        )
    data = read_json(path)
    if decision is None:
        raise ValueError("Final result display requires the explicitly bound decision")
    if data.get("decision") != decision or data.get("selected_id") != decision.get("selected_id"):
        raise ValueError("Final result and displayed decision differ")
    if digest(directory / "frozen_prediction.json") != data["frozen_prediction_sha256"]:
        raise ValueError("Frozen prediction changed")
    if data["final_metrics"] is not None:
        raise ValueError("Final result is missing its saved audit reference")
    return {"provided": False, "label": data["final_evidence_role"], "rows": {}}


def _interpretation_views(analysis_sources, comparisons):
    """Preserve each saved analysis and bind its recorded source paths."""
    interpretations, sources = {}, {}
    for source in analysis_sources.values():
        analysis = source["result"]
        if analysis.get("result_kind") != "interpretation.readout/v1":
            continue
        fingerprint = source["sha256"]
        sources[fingerprint] = {}
        for item in analysis.get("results", []):
            saved = {
                **item,
                "analysis_sha256": fingerprint,
                "conditions": [
                    {**condition, "condition_text": condition_text(condition),
                     "source_condition_text": condition_text(condition, source=True) if condition.get("source_formula") else None}
                    for condition in item.get("conditions", [])
                ],
                "paths": [
                    {**path, "display_id": f"{fingerprint}:{index}"}
                    for index, path in enumerate(item.get("paths", []))
                ],
            }
            interpretations.setdefault(item["id"], []).append(saved)
            sources[fingerprint][item["id"]] = saved
    bound = []
    definition_keys = ("id", "at", "direction", "steps", "path_unit", "input_units", "source_points", "unit")
    for item in comparisons:
        if item.get("axis") != "path_response_difference":
            bound.append(item)
            continue
        matches = []
        for fingerprint, records in sources.items():
            if item["analysis_sha256"] != fingerprint:
                continue
            left = records.get(item["left"], {}).get("paths", [])
            right = records.get(item["right"], {}).get("paths", [])
            for a in left:
                if a.get("id") != item.get("path_id") or any(
                    a.get(key) != item.get(key) for key in ("steps", "path_unit", "unit")
                ):
                    continue
                for b in right:
                    if all(a.get(key) == b.get(key) for key in definition_keys):
                        matches.append(a["display_id"])
        bound.append({
            **item,
            "path_display_id": matches[0] if len(matches) == 1 else None,
            "path_binding": "same saved analysis" if len(matches) == 1 else
            "Stored path source is ambiguous or unavailable; retained without overlay",
        })
    return interpretations, bound


def _selection_pair_evidence(primary_dir, primary, supplemental_dir, supplemental, shown, arrays, schema, points, observed):
    """Project the saved rowwise differences for displayed subjects only."""
    shown = set(shown)
    pairs = {}
    sample_ids = arrays["selection_ids"].tolist()
    n_rows = len(sample_ids)
    for folder, comparison in ((primary_dir, primary), (supplemental_dir, supplemental)):
        if not comparison or not any({p["left"], p["right"]} <= shown for p in comparison["pairs"]):
            continue
        with np.load(Path(folder) / "pair_arrays.npz", allow_pickle=False) as evidence:
            for pair in comparison["pairs"]:
                ids = (pair["left"], pair["right"])
                if not set(ids) <= shown or ids in pairs:
                    continue
                key = pair["array_key"] + "_selection"
                difference = evidence[key]
                saved_valid = evidence[key + "_valid"]
                joint = evidence[key + "_joint_valid"]
                if any(value.shape != (n_rows,) for value in (difference, joint, saved_valid)):
                    raise ValueError("Saved pair evidence does not align with the frozen Selection rows")
                public, working_valid, valid = _public_difference(difference, saved_valid, schema)
                pairs[ids] = {
                    "left": ids[0], "right": ids[1],
                    "difference": public,
                    "joint_prediction_valid": joint.tolist(),
                    "working_difference_valid": working_valid,
                    "difference_valid": valid,
                }
                loss_key = key + "_squared_error_difference"
                loss, loss_valid = evidence[loss_key], evidence[loss_key + "_valid"]
                if loss.shape != (n_rows,) or loss_valid.shape != (n_rows,):
                    raise ValueError("Saved loss differences do not align with the frozen Selection rows")
                public, working_valid, valid = _public_difference(loss, loss_valid, schema, squared=True)
                pairs[ids].update(squared_error_difference=public, working_squared_error_difference_valid=working_valid,
                                  squared_error_difference_valid=valid)
    if not pairs:
        return None
    group_labels = arrays.get("selection_groups")
    return {
        "sample_id": sample_ids,
        "group": group_labels.tolist() if group_labels is not None else [None] * n_rows,
        "observed": observed.copy(),
        "inputs": {
            variable["column"]: _public_values(points[:, index], {**schema, "target": variable}).tolist()
            for index, variable in enumerate(input_variables(schema))
        },
        "pairs": list(pairs.values()),
    }


def _slice_pair_rows(context, records, arrays, schema, comparisons):
    """Project the saved predictions and differences at the declared slice points."""
    slices = context.get("slices", {})
    if not slices:
        return []
    indices = {record["id"]: i for i, record in enumerate(records)}
    unit = public_unit(schema, schema["target"])
    rows, seen = [], set()
    for directory, comparison in comparisons:
        if not comparison or not any(pair.get("slice_differences") for pair in comparison["pairs"]):
            continue
        with np.load(Path(directory) / "pair_arrays.npz", allow_pickle=False) as evidence:
            for pair in comparison["pairs"]:
                left, right = pair["left"], pair["right"]
                for name, key in pair.get("slice_differences", {}).items():
                    identity = (left, right, name)
                    if identity in seen:
                        continue
                    seen.add(identity)
                    spec = slices[name]
                    working = np.asarray(spec["X"], dtype=float)
                    in_domain = np.isfinite(working).all(axis=1)
                    variables = input_variables(schema)
                    points = spec["source_points"]
                    input_units = spec["input_units"]
                    saved_fields = [f"c{indices[cid]}_slice_{name}" for cid in (left, right)]
                    lp, rp = (arrays[f"{field}_prediction"] for field in saved_fields)
                    lv, rv = (arrays[f"{field}_valid"] for field in saved_fields)
                    difference = evidence[key]
                    working_valid = evidence[key + "_valid"] & np.isfinite(difference)
                    joint = evidence[key + "_joint_valid"]
                    if any(value.shape != (len(points),) for value in (in_domain, lp, rp, lv, rv, joint, working_valid)):
                        raise ValueError("Saved slice evidence does not align with the declared input points")
                    vleft = _public_values(np.where(lv, lp, np.nan), schema)
                    vright = _public_values(np.where(rv, rp, np.nan), schema)
                    public = _public_values(np.where(working_valid, difference, np.nan), schema, difference=True)
                    columns = [v["column"] for v in variables]
                    for i, point in enumerate(points):
                        rows.append({
                            "left": left, "right": right, "slice": name, "point_index": i,
                            "feature": spec["feature"], "inputs": dict(zip(columns, point, strict=True)),
                            "input_coordinates": "public source inputs",
                            "input_units": input_units, "input_valid": bool(in_domain[i]),
                            "left_prediction": float(vleft[i]) if np.isfinite(vleft[i]) else None,
                            "right_prediction": float(vright[i]) if np.isfinite(vright[i]) else None,
                            "left_valid": bool(lv[i]), "right_valid": bool(rv[i]), "joint_prediction_valid": bool(joint[i]),
                            "left_minus_right": float(public[i]) if np.isfinite(public[i]) else None,
                            "working_difference_valid": bool(working_valid[i]), "difference_valid": bool(np.isfinite(public[i])),
                            "unit": unit,
                        })
    return rows


def _verify_comparison(path, comparison, *, primary=None):
    """Check saved comparison evidence without resolving any new comparison."""
    if primary is None:
        if digest(Path(comparison["study"]) / "study.json") != comparison["study_sha256"]:
            raise ValueError("Comparison context changed")
    elif (comparison["study_sha256"] != primary["study_sha256"]
          or comparison["candidates"] != primary["candidates"]):
        raise ValueError("Supplement must preserve the exact frozen hypothesis/numerical pool")
    if digest(path.parent / "pair_arrays.npz") != comparison["pair_arrays_sha256"]:
        raise ValueError("Pair evidence changed" if primary is None else "Supplementary comparison evidence changed")
    for analysis in comparison["analyses"]:
        if digest(analysis["path"]) != analysis["sha256"]:
            raise ValueError("Analysis evidence changed" if primary is None else "Supplementary analysis changed")


def _read_decision(directory, comparison_hash, records):
    if directory is None:
        return None, None
    path = Path(directory) / "decision.json"
    decision, fingerprint = read_json(path), digest(path)
    if decision["comparison_sha256"] != comparison_hash:
        raise ValueError("Decision belongs to different comparison evidence")
    selected = next((r for r in records if r["id"] == decision.get("selected_id")), None)
    if selected is not None and selected.get("subject") != decision.get("subject"):
        raise ValueError("Displayed decision execution view differs")
    return decision, fingerprint


def _read_interval(directory, coverage, decision, decision_hash, study_hash):
    if directory is None and decision and decision.get("interval_sha256"):
        directory = decision.get("interval_path")
        if directory is None:
            raise ValueError("Provide the calibration artifact assessed by the displayed use decision")
    if coverage is not None and directory is None:
        raise ValueError("Coverage requires its named prediction interval")
    if directory is None:
        return None
    from .prediction_intervals import read_interval_evidence

    interval, _, fingerprint = read_interval_evidence(
        directory, decision=decision, decision_sha256=decision_hash,
    )
    if interval.get("study_sha256") != study_hash:
        raise ValueError("Prediction interval belongs to another immutable study")
    interval = {**interval, "artifact_sha256": fingerprint, "heldout": read_json(coverage) if coverage else None}
    if coverage and interval["heldout"]["interval_sha256"] != fingerprint:
        raise ValueError("Coverage belongs to another calibration")
    return interval


def _card_equations(record, row, context, summary, inference):
    """Keep explicit, ensemble, implicit and native-only equation evidence distinct."""
    fields = {"members": []}
    if record["kind"] == "explicit":
        fields.update(_equation_fields(equation_outputs(record["equation"], context, n_nodes=row.get("n_nodes"))))
    elif record["kind"] == "ensemble":
        fields["formula"] = "Native ensemble: " + str(record.get("execution_view", record.get("prediction_view")))
        fields["uncertainty_scope"] = record.get("uncertainty_scope")
        # Exact serialized-state groups only. They are not algebraic or mechanism groups.
        groups = {}
        for index, member in enumerate(record["members"]):
            group = value_digest(member["equation"])
            groups.setdefault(group, []).append(index)
        for index, member in enumerate(record["members"]):
            group = value_digest(member["equation"])
            indices = groups[group]
            fields["members"].append(
                dict(
                    index=index,
                    id=member.get("candidate_id", member.get("id", str(index))),
                    weight=member["weight"],
                    exact_state_group=group[:12],
                    group_count=len(indices),
                    group_mass=sum(record["members"][i]["weight"] for i in indices),
                    participates="positive native mass" if member["weight"] > 0 else "retained zero-mass member",
                    **_equation_fields(equation_outputs(member["equation"], context)),
                    native_check=member.get("native_check"),
                    coefficient_unit_inference=(inference if len(record["members"]) == 1
                        else row["component_coefficient_units"][index]),
                )
            )
    elif record["kind"] == "implicit":
        fields["residual"] = dict(
            **_equation_fields(equation_outputs(record["residual"], context, residual=True)),
            evidence=row.get("residual_evidence"),
            branch={k: v for k, v in record.get("native_member", {}).items() if k not in {"residual", "predictor"}},
            prediction_unavailable_reason=record.get("prediction_unavailable_reason"),
        )
        fields.update(_equation_fields(equation_outputs(record.get("predictor"), context)))
    elif record["kind"] == "native_result":
        fields["native_result"] = {
            "native_execution_status": summary.get("native_execution_status", "unverified"),
            "portable_status": summary.get("portable_status", "not recorded"),
            "prediction_status": "unavailable",
            "required_semantics": "not evaluated without a faithful executable view; unavailable is not a failed law",
            "retained_native_record": record["native_payload"],
            "scope": "Saved native result fields only. Referenced binaries/assets are not executed or implicitly bundled; no portable equation is invented.",
        }
    return fields


def _candidate_cards(context, records, rows, comparison, arrays, *, schema, audit, interpretations,
                     questions, output_rule, mappings, observed):
    """Project saved candidate, equation and Selection evidence into public coordinates."""
    array_names = set(arrays.files)
    unit = public_unit(schema, context["target"])
    cards, budget_owners, budget_fingerprints = [], {}, {}
    for record, row, compared in zip(records, rows, comparison["candidates"], strict=True):
        origin = record.get("origin", {})
        summary = origin.get("summary", {})
        estimator = (origin.get("fit") or {}).get("method")
        method = origin.get("engine")
        if estimator:
            fitted = {"least_squares": "Least-squares fit", "linear_deming": "Deming regression fit"}.get(
                estimator, str(estimator) + " fit")
            method = f"{method} / {fitted}" if method else fitted
        card = dict(
            id=record["id"],
            kind=record["kind"],
            subject=record.get("subject"),
            method=method or "unverified source",
            seed=origin.get("seed"),
            variant=record.get("variant"),
            syntax=compared.get("family"),
            hypothesis=context.get("hypothesis_groups", {}).get(record["id"]),
            eligible=row["eligible"],
            reason=row.get("reason"),
            native_check=record.get("native_check"),
            coefficient_unit_inference=row.get("coefficient_unit_inference"),
            selection=_metrics(row.get("metrics", {}).get("selection"), schema),
            complexity=dict(nodes=row.get("n_nodes"), free=row.get("n_parameters")),
            applicable_schema=row.get("applicable_schema"),
            checks=row.get("checks", []),
            constraint_application=row.get("constraint_application"),
            response_evaluation=row["response_evaluation"],
            selection_strata={
                name: _metrics(value, schema) for name, value in row.get("strata", {}).get("selection", {}).items()
            },
            selection_groups={name: _metrics(value, schema) for name, value in row.get("groups", {}).items()},
            final=audit["rows"].get(record["id"]),
            interpretation=next(iter(interpretations.get(record["id"], [])), None),
            interpretations=interpretations.get(record["id"], []),
            template=row.get("template"),
            local_parameter_identifiability=row.get("local_parameter_identifiability"),
            questions=[q for q in questions if q["candidate_id"] == record["id"]],
            execution_view=record.get("execution_view"),
            source=dict(
                status=summary.get("status", "not recorded"),
                native_execution_status=summary.get("native_execution_status"),
                wall_seconds=summary.get("wall_seconds"),
                response_enforcement=(row.get("constraint_application") or {}).get("response_enforcement"),
                recovery_seconds=summary.get("recovery_seconds"),
                reason=summary.get("reason", record.get("unavailable_reason")),
                termination=summary.get("termination_reason"),
                native_work=summary.get("native_work"),
                scope=summary.get("checkpoint_scope", summary.get("work_scope")),
                fit=origin.get("fit"),
                knowledge=origin.get("knowledge"),
                artifacts=summary.get("native_artifacts", origin.get("artifact")),
                effective_profile=summary.get("resolved_native_profile"),
                requested_max_nodes=(summary.get("requested_constraints") or {}).get(
                    "max_nodes", (summary.get("source_complexity_budget") or {}).get("max_nodes")),
                source_complexity_budget=summary.get("source_complexity_budget"),
                profile_evidence=origin.get("profile_evidence"),
            ),
            parameters=[],
            formula=None,
            public_formula=None,
            public_rule=output_rule,
            mappings=mappings,
            residual=None,
            members=[],
        )
        budget = summary.get("source_complexity_budget")
        if budget is not None:
            key = id(budget)
            if key not in budget_fingerprints:
                budget_fingerprints[key] = value_digest(budget)
            fingerprint = budget_fingerprints[key]
            if fingerprint in budget_owners:
                card["source"].pop("source_complexity_budget")
                card["source"]["source_complexity_budget_ref"] = budget_owners[fingerprint]
            else:
                budget_owners[fingerprint] = record["id"]
        card.update(_card_equations(record, row, context, summary, card["coefficient_unit_inference"]))
        if row.get("response_validation") is not None:
            response = row["response_validation"]
            request = context["response_validation"]
            card["response_validation"] = {
                **response,
                "pairs": request["pairs"],
                "unit": unit,
                "metrics": _metrics(response["metrics"], schema),
                "max_rmse": float(model_output(request["max_rmse"], schema, difference=True)),
                **{
                    key: [
                        float(model_output(v, schema, difference=True)) if v is not None else None
                        for v in response[key]
                    ]
                    for key in ("observed_difference", "predicted_difference")
                },
            }
        if record.get("source_schema"):
            card["source_schema"] = record["source_schema"]
        # Stored Selection residual scatter, formatted in public coordinates only.
        i = len(cards)
        prediction_key, residual_key = f"c{i}_selection_prediction", f"c{i}_selection_residual"
        has_prediction, has_residual = prediction_key in array_names, residual_key in array_names
        if has_prediction or has_residual:
            valid = arrays[f"c{i}_selection_valid"].tolist()
        if has_prediction:
            card["prediction_scatter"] = dict(
                observed=observed.copy(),
                predicted=_public_values(arrays[prediction_key], schema).tolist(),
                valid=valid,
                scope="Stored Selection rows; no Final data opened or predictions recomputed",
            )
        if has_residual:
            residual = _public_values(arrays[residual_key], schema, difference=True)
            card["residual_scatter"] = dict(
                y=residual.tolist(),
                valid=valid.copy() if has_prediction else valid,
                y_label=f"observed - prediction [{unit}]",
                scope="Selection rows at their actual covariates; not fixed-condition causal response",
            )
        cards.append(card)
    return cards


def _display_subjects(comparison, cards, representative_ids, decision):
    """Read the frozen display subjects or an explicit presentation override."""
    known_ids = {c["id"] for c in cards}
    saved_ids, saved_rule = comparison["display_ids"], comparison["display_rule"]
    if len(set(saved_ids)) != len(saved_ids) or not set(saved_ids) <= known_ids:
        raise ValueError("Frozen comparison display IDs differ from this pool")
    if representative_ids is not None:
        chosen = list(representative_ids)
        if len(set(chosen)) != len(chosen) or not set(chosen) <= known_ids:
            raise ValueError("Display IDs must be unique subjects from this pool")
        display_rule = "Explicit presentation override. Saved comparison and any adoption remain unchanged."
    else:
        chosen, display_rule = list(saved_ids), saved_rule
    selected_id = (decision or {}).get("selected_id")
    if selected_id and selected_id not in chosen:
        chosen.insert(0, selected_id)
    return chosen, display_rule


def build_report_view(
    comparison_dir,
    *,
    decision_dir=None,
    representative_ids=None,
    prediction_interval=None,
    coverage=None,
    audit_dir=None,
    supplemental_comparison=None,
    display_units=None,
):
    path = Path(comparison_dir) / "comparison.json"
    comparison = read_json(path)
    with open_study_evidence(comparison["study"]) as evidence:
        return _assemble_report_view(
            path, comparison, evidence, decision_dir=decision_dir, representative_ids=representative_ids,
            prediction_interval=prediction_interval, coverage=coverage, audit_dir=audit_dir,
            supplemental_comparison=supplemental_comparison, display_units=display_units,
        )


def _assemble_report_view(path, comparison, evidence, *, decision_dir, representative_ids, prediction_interval,
                          coverage, audit_dir, supplemental_comparison, display_units):
    comparison_dir = path.parent
    comparison_hash = digest(path)
    context, records, rows, arrays = evidence
    _verify_comparison(path, comparison)
    decision, decision_hash = _read_decision(decision_dir, comparison_hash, records)
    schema, columns, mappings, output_rule = _public_mapping(context)
    audit = _audit_view(audit_dir, comparison, decision, decision_hash, records, comparison_hash=comparison_hash,
                        schema=schema)
    unit = public_unit(schema, context["target"])
    display = context.get("display_units", {}) if display_units is None else display_units
    labels = _display_unit_labels(schema, display)
    audit = {
        **audit,
        "rows": {key: _audit_quantities(row, schema) for key, row in audit["rows"].items()},
        "unit": unit,
        "quantity_coordinate": "public",
    }
    interval = _read_interval(prediction_interval, coverage, decision, decision_hash, comparison["study_sha256"])
    supplemental = None
    if supplemental_comparison is not None:
        supplemental_path = Path(supplemental_comparison) / "comparison.json"
        supplemental = read_json(supplemental_path)
        _verify_comparison(supplemental_path, supplemental, primary=comparison)
    # A supplement adds evidence. It never replaces the evidence that supported
    # the frozen decision or suppresses an existing analysis/limitation.
    analysis_sources = {a["sha256"]: a for a in [*comparison["analyses"], *(supplemental or {}).get("analyses", [])]}
    # Frozen primary evidence remains authoritative for overlapping pairs;
    # same-pool supplementary comparisons add the missing requested pairs.
    display_pairs = {
        (pair["left"], pair["right"]): pair for pair in [*(supplemental or {}).get("pairs", []), *comparison["pairs"]]
    }
    analyses = [{**a["result"], "analysis_sha256": a["sha256"]} for a in analysis_sources.values()]
    analysis_comparisons = {
        value_digest(item): item
        for item in [*comparison["analysis_comparisons"], *(supplemental["analysis_comparisons"] if supplemental else [])]
    }
    interpretations, analysis_comparisons = _interpretation_views(analysis_sources, analysis_comparisons.values())
    questions = [q for analysis in analyses for q in resolved_questions(analysis)]
    from .coordinates import source_input_values

    points = arrays.get("selection_source_X")
    if points is None:
        points = source_input_values(arrays["selection_X"], context.get("input_geometry"))
    variable = input_variables(schema)[0]
    x_schema = {**schema, "target": variable}
    observed = _public_values(arrays["selection_y"], schema).tolist()
    residual_axis = {
        "x": _public_values(points[:, 0], x_schema).tolist(),
        "x_label": f"{variable['column']} [{labels.get(variable['column'], public_unit(schema, variable))}]",
        "scope": "Selection rows at their actual covariates; not fixed-condition causal response",
    }
    cards = _candidate_cards(
        context, records, rows, comparison, arrays, schema=schema, audit=audit, interpretations=interpretations,
        questions=questions, output_rule=output_rule, mappings=mappings, observed=observed,
    )
    chosen, display_rule = _display_subjects(comparison, cards, representative_ids, decision)
    claim = read_final_claim(Path(context["prepared"]["run"]).parent.parent / "final_access.json")
    candidate_cards = {card["id"]: card for card in cards}
    slice_rows = _slice_pair_rows(
        context, records, arrays, schema,
        [(comparison_dir, comparison), (supplemental_comparison, supplemental)],
    )
    selection_distance = _input_distance_view(
        context.get("selection_input_distance"), arrays, arrays["selection_ids"], partition="Selection",
        prefix="selection_",
    )
    tolerance = _public_number(context["engineering_tolerance"], schema, difference=True)
    tolerance_display = {}
    if context["engineering_tolerance"] is not None and tolerance is None:
        tolerance_display["engineering_tolerance_display_reason"] = "Saved tolerance cannot be represented in the public unit"
    return dict(
        schema_version=1,
        question=context["question"],
        purpose=context["purpose"],
        data_kind=context.get("data_kind"),
        unit=unit,
        unit_label=labels.get(context["target"]["column"]),
        display_units=dict(display),
        display_unit_scope="Source labels only; no conversion or dimensional validation" if display else None,
        working_unit=context["target"].get("unit"),
        engineering_tolerance=tolerance,
        **tolerance_display,
        columns=columns,
        mappings=mappings,
        geometry=context.get("input_geometry"),
        observation_model=context.get("observation_model"),
        study_sha256=comparison["study_sha256"],
        comparison_sha256=comparison_hash,
        selection_rows=len(observed),
        **({"selection_input_distance": selection_distance} if selection_distance is not None else {}),
        decision=decision,
        decision_sha256=decision_hash,
        audit=audit,
        interval=interval,
        exposure=dict(
            selection_snapshot={
                **context["final_exposure"],
                "declared_history": context.get("final_history", "unknown"),
            },
            current_access_record=claim is not None,
            current_record=claim,
        ),
        residual_axis=residual_axis,
        candidates=cards,
        simpler_alternatives=[
            {
                **entry,
                **{key: _public_number(entry[key], schema, difference=True)
                   for key in ("representative_rmse", "alternative_rmse", "rmse_increase")},
                "alternative_formula": candidate_cards[entry["alternative_id"]].get("public_formula")
                or candidate_cards[entry["alternative_id"]].get("formula"),
                "unit": unit,
            }
            for entry in comparison["simpler_alternatives"]
        ],
        display_ids=chosen,
        display_rule=display_rule,
        pair_display_scope="Frozen primary pairs plus explicitly requested same-pool supplemental pairs. Primary retained on overlap; supplemental results are display evidence, not a changed adoption decision.",
        pairs=[
            {
                **_public_pair_metrics(pair, schema),
                **{key: [_public_pair_metrics(segment, schema) for segment in pair.get(key, [])]
                   for key in ("selection_groups", "selection_segments")},
                "target_unit": unit,
            }
            for pair in display_pairs.values()
        ],
        selection_pair_evidence=_selection_pair_evidence(
            comparison_dir, comparison, supplemental_comparison, supplemental, chosen, arrays, schema, points, observed,
        ),
        **({"slice_pair_rows": slice_rows} if slice_rows else {}),
        analysis_comparisons=analysis_comparisons,
        analyses=[
            {
                **{
                    k: v
                    for k, v in analysis.items()
                    if k != "results" or analysis.get("result_kind") != "interpretation.readout/v1"
                },
                "results_location": "candidate interpretation cards; original frozen evaluator artifact retained"
                if analysis.get("result_kind") == "interpretation.readout/v1"
                else "native analysis payload",
            }
            for analysis in analyses
        ],
        evidence_notes=[],
        context={
            key: context.get(key)
            for key in (
                "variables", "target", "unit_coordinates", "data_roles", "constraint_application", "runtime",
                "data_sha256", "split_sha256", "group_column", "strata_column",
            )
        },
        supplemental_comparison_sha256=digest(Path(supplemental_comparison) / "comparison.json")
        if supplemental_comparison
        else None,
    )
