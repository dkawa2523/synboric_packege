"""Plot projections for saved, explicitly requested analyses."""

from decimal import Decimal
from math import isfinite

from .data import value_digest
from .equation_output import latex_name


def _axis(name, unit):
    return f"{name} [{unit}]" if unit else name


def _tex(symbol, unit):
    return symbol + (r"\;[" + latex_name(unit) + "]" if unit else "")


def _number(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and isfinite(value)


def _point(source, x, y, valid, *, series=None, **metadata):
    coordinates = [x, y, *[metadata[key] for key in ("z", "x_end") if key in metadata]]
    drawable = valid is True and all(map(_number, coordinates))
    identifier = source.get("candidate_id", source.get("subject_id"))
    return {**source, "series": series or identifier or "Saved values", "candidate_id": identifier,
            "x": x, "y": y, "valid": valid, "plotted": drawable,
            "plot_reason": (None if drawable else source.get("reason") or source.get("invalid_reason")
                or ("Stored invalid or unsupported value" if valid is not True else "Missing saved coordinate")),
            **metadata}


def _groups(rows, key):
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(key(row), []).append((index, row))
    return groups.values()


def _digest(row, *keys):
    return value_digest({key: row.get(key) for key in keys})


def _named_coordinates(row):
    point = row.get("point")
    if isinstance(point, dict):
        return point
    columns = row.get("source_columns")
    return dict(zip(columns, point, strict=True)) if columns is not None and point is not None else {}


def _path_axis(example, *, parameter=False):
    condition = example.get("condition") or example
    feature = condition.get("feature")
    varying = ([feature] if feature else
        [name for name, slope in (condition.get("direction") or {}).items() if _number(slope) and slope != 0])
    if not parameter and len(varying) == 1 and varying[0] in _named_coordinates(example):
        name = varying[0]
        unit = (condition.get("input_units") or {}).get(name)
        return _axis(name, unit), _tex(latex_name(name), unit), lambda row: _named_coordinates(row).get(name)
    unit = example.get("path_unit") or condition.get("path_unit")
    return _axis("Path parameter t", unit), _tex("t", unit), lambda row: row.get("step")


def _path_key(row):
    return _digest(row, "subject_id", "analysis_sha256", "path_identity", "path_id", "request_item", "unit")


def _path_range(points):
    values = [row[key] for row in points for key in ("x", "x_end") if _number(row.get(key))]
    return {"axis_ranges": {"x": [min(values), max(values)]}} if values else {}


def _physical_path_options(example):
    condition = example.get("condition") or example
    name = next((name for name, slope in (condition.get("direction") or {}).items() if slope), None)
    varying = sum(bool(slope) for slope in (condition.get("direction") or {}).values())
    ranges = condition.get("train_ranges") or (condition.get("reference_geometry") or {}).get("ranges", [])
    bounds = next(([row["min"], row["max"]] for row in ranges if row["column"] == name), None) if varying == 1 else None
    return {**({"reference_x_range": bounds} if bounds and bounds[0] < bounds[1] else {}),
            **({"x_scale": "log"} if condition.get("horizontal_scale") == "log" and varying == 1 else {})}


def _partial_tex(target, columns):
    power = "" if len(columns) == 1 else "^{" + str(len(columns)) + "}"
    denominator = (r"\partial " + latex_name(columns[0]) + power if len(set(columns)) == 1
                   else "".join(r"\partial " + latex_name(column) for column in columns))
    return r"\frac{\partial" + power + r"\widehat{" + latex_name(target) + "}}{" + denominator + "}"


def _cohort_path(rows, target, group):
    first = rows[0]
    if first.get("status") != "ok":
        return
    x_label, x_tex, coordinate = _path_axis(first)
    ids = first["subject_ids"]
    symbol = r"\widehat{" + latex_name(target) + "}"
    options = {"geometry": "line", "series_order": ids, **_physical_path_options(first)}
    path = " · " + first["path_id"]
    response = [_point({**row, "reason": row["members"][j]["reason"]}, coordinate(row), row["members"][j]["prediction"],
                       row["members"][j]["valid"], series=identifier, candidate_id=identifier)
                for j, identifier in enumerate(ids) for row in rows]
    options.update(_path_range(response))
    axis = {"x": x_tex, "y": _tex(symbol, first.get("unit"))}
    ylabel = _axis(f"Predicted {target}", first.get("unit"))
    yield "cohort_response", ("Conditional response" + path, x_label, ylabel, response,
                              {**options, "axis_latex": axis, "panel_group": group})
    bands = [{**point, "band_valid": point["valid"] and row["valid"],
              "band_lower": row["lower"], "band_upper": row["upper"]}
             for point, row in zip(response[:len(rows)], rows, strict=True)]
    yield "candidate_band", ("Candidate prediction range" + path, x_label, ylabel, bands + response[len(rows):],
                             {**options, "axis_latex": axis})
    specs = [(d["columns"], d["order"], d["unit"]) for d in first["members"][0]["analytic_derivatives"]]
    for columns, order, unit in specs:
        points = []
        for j, identifier in enumerate(ids):
            for row in rows:
                member = row["members"][j]
                value = next((d for d in member["analytic_derivatives"]
                              if d["columns"] == columns and d["order"] == order and d["unit"] == unit), {})
                points.append(_point({**row, "reason": value.get("reason")}, coordinate(row), value.get("value"),
                                     value.get("valid"), series=identifier, candidate_id=identifier,
                                     derivative_definition=value.get("definition")))
        yield f"cohort_partial_{order}", (f"{'First' if order == 1 else 'Second'} partial derivative" + path,
            x_label, _axis(f"Derivative of {target}", unit), points,
            {**options, "axis_latex": {"x": x_tex, "y": _tex(_partial_tex(target, columns), unit)}, "reference": "zero",
             **({"panel_group": group} if order == 1 else {})})


def _structure_chart(rows):
    subjects = list(dict.fromkeys(row["subject_id"] for row in rows))
    patterns = list(dict.fromkeys(row["pattern_id"] for row in rows))
    pattern_labels = {row["pattern_id"]: row["label"] for row in rows}
    points = [_point(row, subjects.index(row["subject_id"]) + 1, len(patterns) - patterns.index(row["pattern_id"]),
                     row["present"] is not None, z=None if row["present"] is None else int(row["present"]))
              for row in rows]
    return ("Declared structure matches", "Equation", "AST pattern", points,
            {"geometry": "grid", "label_cells": True, "value_label": "Pattern presence",
             "x_ticks": [{"value": i, "label": f"f{i}", "subject_id": key} for i, key in enumerate(subjects, 1)],
             "y_ticks": [{"value": i, "label": pattern_labels[key]} for i, key in enumerate(reversed(patterns), 1)],
             "binary_cells": True})


def _sobol_chart(rows):
    saved = [row for row in rows if "column" in row]
    if not saved:
        return None
    series = {"first_order": "First-order", "total_order": "Total-order"}
    points = [_point(row, i, row.get(key), _number(row.get(key)), series=label, series_label=label)
              for key, label in series.items() for i, row in enumerate(saved, 1)]
    return ("Sobol sensitivity", "Public input", "Sobol index [1]", points,
            {"geometry": "category", "bar_axis": "y", "series_order": list(series.values()),
             "x_ticks": [{"value": i, "label": row["column"]} for i, row in enumerate(saved, 1)]})


def _path_plot(kind, rows, target):
    first = rows[0]
    x_label, x_tex, coordinate = _path_axis(first, parameter=kind in {"derivative", "secants"})
    unit = first.get("unit")
    symbol = r"\widehat{" + latex_name(target) + "}"
    if kind == "path":
        title, y_label, y_tex = "Conditional response", _axis(f"Predicted {target}", unit), symbol
        points = [_point(row, coordinate(row), row.get("prediction"), row.get("valid")) for row in rows]
    elif kind == "derivative":
        title, y_label, y_tex = "Numerical path derivative", _axis(f"d{target} / dt", unit), r"\frac{d" + symbol + "}{dt}"
        points = [_point(row, coordinate(row), row.get("value"), row.get("valid")) for row in rows]
    elif kind == "secants":
        title, y_label, y_tex = "Saved secant slopes", _axis(f"Δ{target} / Δt", unit), r"\frac{\Delta " + symbol + r"}{\Delta t}"
        points = [_point(row, row.get("left_step"), row.get("value"), row.get("valid"), x_end=row.get("right_step")) for row in rows]
    elif kind == "analytic_partial":
        columns = first["derivative_columns"]
        order = len(columns)
        title = f"{'First' if order == 1 else 'Second'} partial derivative"
        y_label, y_tex = _axis(f"Partial derivative of {target}", unit), _partial_tex(target, columns)
        points = [_point(row, coordinate(row), row.get("value"), row.get("valid")) for row in rows]
    elif kind == "local_exponent":
        input_name = first.get("input") or "input"
        title, y_label = "Local response exponent", _axis("n", unit)
        y_tex = r"n = \frac{d\log(" + symbol + r"-y_0)}{d\log(" + latex_name(input_name) + r"-x_0)}"
        if first.get("expression_latex"):
            y_tex = "n = " + first["expression_latex"]
        points = [_point(row, coordinate(row), row.get("value"), row.get("valid")) for row in rows]
    else:
        title, y_label = "Conditional prediction difference", _axis(f"Δ{target} (left − right)", unit)
        y_tex = r"\Delta " + symbol + r"\;" + latex_name("(left − right)")
        points = [_point(row, coordinate(row), row.get("difference"), row.get("valid"),
                         series=f"{row['left']} − {row['right']}") for row in rows]
    path_id = first.get("path_id")
    return (title + (f" · {path_id}" if path_id else ""), x_label, y_label, points,
            {"geometry": "line", "axis_latex": {"x": x_tex, "y": _tex(y_tex, unit)},
             **_path_range(points),
             **(_physical_path_options(first) if kind not in {"derivative", "secants"} else {}),
             **({"reference": "zero"} if kind in {"path_difference", "derivative", "secants", "analytic_partial"} else {})})


def _sampled_comparison(rows, target):
    first = rows[0]
    left, right = first["pair_left"], first["pair_right"]
    x_label, x_tex, coordinate = _path_axis(first)
    unit = first.get("unit")
    path = first.get("path_id")
    name = f" · {path}" if path else ""
    binding = [{**row, "left_value": row.get("left"), "right_value": row.get("right"), "left": left, "right": right} for row in rows]
    points = [_point(row, coordinate(row), row[f"{side}_value"],
                     row.get(f"{side}_valid") is True and row.get("comparison_domain_valid") is not False,
                     series=row[side], candidate_id=row[side], operand=side)
              for side in ("left", "right") for row in binding]
    yield ("sampled_response", ("Responses on common declared path" + name, x_label, _axis(f"Predicted {target}", unit), points,
            {"geometry": "line", "axis_latex": {"x": x_tex, "y": _tex(r"\widehat{" + latex_name(target) + "}", unit)},
             **_path_range(points)}))
    yield "path_difference", _path_plot("path_difference", binding, target)


def _declared_slice(rows, target):
    binding = [{**row, "point": row["inputs"], "path_id": row["slice"],
                "pair_left": row["left"], "pair_right": row["right"],
                "left": row["left_prediction"], "right": row["right_prediction"],
                "difference": row["left_minus_right"], "valid": row["difference_valid"],
                "comparison_domain_valid": row["input_valid"]} for row in rows]
    yield from _sampled_comparison(binding, target)


def _matched_path(rows, target):
    if rows[0]["quantity"] == "derivative":
        first = rows[0]
        x_label, x_tex, coordinate = _path_axis(first)
        path = first.get("path_id")
        title = "Numerical path derivatives" + (f" · {path}" if path else "")
        y_label = _axis(f"d{target} / dt", first.get("unit"))
        y_tex = _tex(r"\frac{d\widehat{" + latex_name(target) + r"}}{dt}", first.get("unit"))
        points = [
            _point({**row, "reason": row[side + "_derivative_reason"]}, coordinate(row),
                   row[side + "_derivative"], row[side + "_derivative_valid"],
                   series=row[side], candidate_id=row[side], operand=side)
            for side in ("left", "right") for row in rows
        ]
        yield "path_derivatives", (title, x_label, y_label, points,
            {"geometry": "line", "reference": "zero", "axis_latex": {"x": x_tex, "y": y_tex}, **_path_range(points)})
        return
    binding = [{**row, "pair_left": row["left"], "pair_right": row["right"],
        "left": row["left_prediction"], "right": row["right_prediction"],
        "left_valid": row["left_prediction_valid"], "right_valid": row["right_prediction_valid"]} for row in rows]
    yield from _sampled_comparison(binding, target)


def _surface_plot(kind, rows, target):
    first = rows[0]
    condition = first.get("condition") or {}
    axes = condition.get("axes", [])
    if not isinstance(axes, list) or len(axes) != 2:
        return None
    x, y = axes
    if not x.get("column") or not y.get("column"):
        return None
    x_name, y_name = x["column"], y["column"]
    x_unit, y_unit = x.get("unit"), y.get("unit")
    field, mask, unit_key, title, label = {
        "surface": ("prediction", "valid", "unit", "Conditional response surface", f"Predicted {target}"),
        "surface_difference": ("difference", "valid", "unit", "Conditional difference surface", f"Δ{target} (left − right)"),
        "finite_contrast": ("contrast", "contrast_valid", "contrast_unit", "Finite four-point contrast", f"Four-point Δ{target}"),
        "surface_partial": ("value", "valid", "unit",
                            "Mixed partial derivative" if len(set(first.get("derivative_columns", []))) > 1 else "Local sensitivity",
                            "Signed partial derivative"),
    }[kind]
    if field not in first:
        return None
    series = f"{first['left']} − {first['right']}" if kind == "surface_difference" else None
    points = [_point(row, _named_coordinates(row).get(x_name), _named_coordinates(row).get(y_name), row.get(mask),
                     series=series, z=row.get(field), source_prediction_valid=row.get("valid")) for row in rows]
    surface = first.get("surface_id")
    columns = first.get("derivative_columns")
    if columns:
        title += " · " + " × ".join(columns)
        label = ("∂" if len(columns) == 1 else "∂²") + target + "/" + "".join("∂" + column for column in columns)
    return (title + (f" · {surface}" if surface else ""), _axis(x_name, x_unit), _axis(y_name, y_unit), points,
            {"geometry": "grid", "value_label": _axis(label, first.get(unit_key)),
             "axis_latex": {"x": _tex(latex_name(x_name), x_unit), "y": _tex(latex_name(y_name), y_unit)},
             **({"value_latex": _tex(_partial_tex(target, columns), first.get(unit_key)), "zero_guide": True} if columns else {}),
             **({"color_center": 0} if kind != "surface" else {})})


def _effect_plot(kind, rows, target):
    first = rows[0]
    feature, region, unit = first["feature"], first["region"], first.get("unit")
    method = (first.get("method_variant") or "").upper()
    axis_unit = first.get("input_unit")
    x_label = _axis(f"{feature} (native coordinate)", axis_unit)
    if kind == "effect_support":
        points = [_point(row, row.get("left"), row.get("count"), row.get("valid"), x_end=row.get("right")) for row in rows]
        return (f"{method} bin support · {region}", x_label, "Reference rows", points, {"geometry": "line"})
    title, label = (("Local effect", f"Effect on {target}") if kind == "effect" else
                    ("Conditional slope variance", "Slope variance"))
    points = [_point(row, row.get("x"), row.get("value"), row.get("valid") is True and row.get("supported") is True,
                     source_valid=row.get("valid")) for row in rows]
    return (f"{method} {title.lower()} · {region}", x_label, _axis(label + " (native)", unit), points,
            {"geometry": "line", **({"reference": "zero"} if kind == "effect" else {})})


def _recurrence(rows):
    denominator = rows[0].get("denominator")
    if not _number(denominator) or denominator <= 0:
        return None
    ticks = [{"value": row["family"], "label": f"Family {row['family']}"} for row in rows]
    points = [_point(row, row.get("n"), row["family"], True, series="Structure families") for row in rows]
    return ("Structure recurrence", f"Runs recorded (of {denominator} scheduled)", "Structure family", points,
            {"geometry": "category", "bar_axis": "x", "y_ticks": ticks})


def _bootstrap(rows):
    first = rows[0]
    quantity = first.get("quantity_label") or first.get("quantity") or first.get("question_id") or "Quantity"
    points = [_point(row, row.get("draw"), row.get("value"), row.get("valid")) for row in rows]
    return "Saved bootstrap estimates", "Scheduled draw index", _axis(quantity, first.get("unit")), points, {}


def _measurement_plot(kind, rows):
    ticks = [{"value": i, "label": row.get("candidate_point_id") or row["measurement_id"]} for i, row in enumerate(rows, 1)]
    if not all(tick["label"] for tick in ticks):
        return None
    options = {"geometry": "category", "y_ticks": ticks}
    unit = rows[0].get("proxy_unit")
    if kind == "rival_refit":
        points = [_point(row, row.get("total_increment"), i, row.get("valid"),
                         left=row.get("subject_id"), right=row.get("rival"), series="Rival refit") for i, row in enumerate(rows, 1)]
        return ("Rival refit under candidate measurements", "Saved objective increment", "Measurement candidate", points,
                {**options, "bar_axis": "x"})
    points = [_point({**row, "reason": row.get(stage + "_reason")}, row.get(stage), i,
                     row.get(stage + "_status") == "ok", series=label, series_label=label, measurement_stage=stage)
              for stage, label in (("before", "Baseline"), ("after", "With candidate")) for i, row in enumerate(rows, 1)]
    frame = "Feasible-coordinate" if kind == "feasible_information_proxy" else "Ambient-coordinate"
    quantity = rows[0].get("quantity_name") or rows[0].get("quantity_id") or "Quantity"
    return f"{frame} variance proxy", _axis(quantity + " variance proxy", unit), "Measurement candidate", points, options


def _roundoff(rows):
    first = rows[0]
    x_label, x_tex, coordinate = _path_axis(first)
    unit = first.get("unit")
    points = []
    for row in rows:
        precision = row.get("signed_error")
        number = Decimal(str(precision)) if precision is not None else None
        converted = float(number) if number is not None else None
        if number is not None and (not isfinite(converted) or (converted == 0 and not number.is_zero())):
            points.append(_point(row, coordinate(row), None, row.get("valid"), plot_reason="Saved precision value outside the range of the chart scale"))
        else:
            points.append(_point(row, coordinate(row), converted, row.get("valid")))
    return ("Float rounding error", x_label, _axis("Float − high-precision reference", unit), points,
            {"geometry": "line", "reference": "zero", "axis_latex": {"x": x_tex}})


def project_detail_plots(view, cards, add):
    """Link plotted rows back to their original table and requested condition."""
    tables = {table["id"]: table for section in view.get("sections", []) for table in section["tables"]}
    schema = view.get("context") or {}
    target = (schema.get("target") or {}).get("column") or "output"
    rate_groups = {}
    for index, row in enumerate(tables.get("path_rate_points", {}).get("rows", ())):
        key = _digest(row, "subject_id", "analysis_sha256", "path_identity", "path_id")
        rate_groups.setdefault(key, []).append((index, row))

    def emit(table, serial, kind, indexed, spec, *, rate_rows=()):
        if spec is None:
            return
        title, x_label, y_label, rows, options = spec
        if not any(row["plotted"] for row in rows):
            return
        ids = list(dict.fromkeys(identifier for row in rows for identifier in
            (row.get("candidate_id"), row.get("fit_subject_id"), row.get("left"), row.get("right"), *(row.get("subject_ids") or ()))
            if isinstance(identifier, str) and identifier in cards))
        refs = [{"table_id": table["id"], "row_indices": [index for index, _ in indexed]}]
        if rate_rows:
            refs.append({"table_id": "path_rate_points", "row_indices": [index for index, _ in rate_rows]})
        pair = [{"subject_ids": [rows[0]["left"], rows[0]["right"]]}] if all(rows[0].get(side) in cards for side in ("left", "right")) else []
        if kind == "structure_patterns" or kind == "candidate_band" or kind.startswith("cohort_"):
            pair = [{"subject_ids": ids}]
        scope = (rows[0].get("scope") if rate_rows else None) or table.get("scope") or rows[0].get("meaning") or "Saved values at the declared conditions. See evidence rows for conditions and validity."
        add(f"{table['id']}_{kind}_{serial}", "detail", title, x_label, y_label, rows,
            detail_kind=kind, collection="request", subject_ids=ids, comparison_groups=pair, scope=scope,
            source_table=table["id"], answer_refs=refs, answer=table.get("role") == "answer", **options)

    for table in tables.values():
        kind = table.get("detail")
        if kind is None:
            continue
        key = {
            "path": _path_key,
            "declared_slice": lambda row: _digest(row, "left", "right", "slice", "unit"),
            "path_difference": lambda row: _digest(row, "left", "right", "path_identity", "path_id", "left_sources", "right_sources", "unit", "quantity"),
            "surface_difference": lambda row: _digest(row, "left", "right", "surface_identity", "surface_id", "left_source", "right_source", "unit", "quantity"),
            "surface_partial": lambda row: _digest(row, "subject_id", "surface_id", "derivative_columns", "unit"),
            "bootstrap": lambda row: _digest(row, "subject_id", "question_id", "quantity", "unit"),
            "rival_refit": lambda row: _digest(row, "subject_id", "rival", "request_id", "baseline_subject", "rival_baseline_subject"),
            "ambient_information_proxy": lambda row: _digest(row, "subject_id", "request_id", "quantity_id", "quantity_definition", "proxy_unit", "baseline_subject"),
            "feasible_information_proxy": lambda row: _digest(row, "subject_id", "request_id", "quantity_id", "quantity_definition", "proxy_unit", "baseline_subject"),
        }.get(kind, lambda row: None)
        for serial, indexed in enumerate(_groups(table["rows"], key), 1):
            rows = [row for _, row in indexed]
            if not rows:
                continue
            if kind == "surface_difference" and rows[0].get("quantity", "prediction") != "prediction":
                continue
            if kind == "path_difference" and rows[0].get("quantity", "prediction") != "prediction":
                if rows[0]["quantity"] == "derivative" and all(
                    "left_derivative" in row and "right_derivative" in row for row in rows
                ):
                    for name, spec in _matched_path(rows, target):
                        emit(table, serial, name, indexed, spec)
                continue
            if kind == "candidate_band":
                for name, spec in _cohort_path(rows, target, table["id"]):
                    emit(table, serial, name, indexed, spec)
            elif kind == "structure_patterns":
                emit(table, serial, kind, indexed, _structure_chart(rows))
            elif kind == "sobol":
                emit(table, serial, kind, indexed, _sobol_chart(rows))
            elif kind == "sampled_comparison":
                if rows[0].get("pair_left") not in cards or rows[0].get("pair_right") not in cards:
                    continue
                for name, spec in _sampled_comparison(rows, target):
                    emit(table, serial, name, indexed, spec)
            elif kind == "declared_slice":
                for name, spec in _declared_slice(rows, target):
                    emit(table, serial, name, indexed, spec)
            elif kind == "path_difference" and all("left_prediction" in row and "right_prediction" in row for row in rows):
                for name, spec in _matched_path(rows, target):
                    emit(table, serial, name, indexed, spec)
            elif kind in {"path", "path_difference"}:
                emit(table, serial, kind, indexed, _path_plot(kind, rows, target))
                if kind != "path" or not rows[0].get("analysis_sha256"):
                    continue
                binding = _digest(rows[0], "subject_id", "analysis_sha256", "path_identity", "path_id")
                rates = rate_groups.get(binding, [])
                for quantity in ("derivative", "secants", "local_exponent"):
                    saved = [(index, row) for index, row in rates if row["quantity"] == quantity]
                    if saved:
                        emit(table, serial, quantity, indexed, _path_plot(quantity, [row for _, row in saved], target), rate_rows=saved)
                analytic = [(index, row) for index, row in rates if row["quantity"] == "analytic_partial"]
                for order, subset in enumerate(_groups(analytic, lambda item: tuple(item[1]["derivative_columns"])), 1):
                    saved = [item for _, item in subset]
                    emit(table, f"{serial}_{order}", "analytic_partial", indexed,
                         _path_plot("analytic_partial", [row for _, row in saved], target), rate_rows=saved)
            elif kind in {"surface", "surface_difference", "surface_partial"}:
                emit(table, serial, kind, indexed, _surface_plot(kind, rows, target))
                if kind == "surface":
                    emit(table, serial, "finite_contrast", indexed, _surface_plot("finite_contrast", rows, target))
            elif kind in {"effect", "effect_variance", "effect_support"}:
                emit(table, serial, kind, indexed, _effect_plot(kind, rows, target))
            elif kind == "recurrence":
                emit(table, serial, kind, indexed, _recurrence(rows))
            elif kind == "bootstrap":
                emit(table, serial, kind, indexed, _bootstrap(rows))
            elif kind == "roundoff":
                emit(table, serial, kind, indexed, _roundoff(rows))
            elif kind in {"rival_refit", "ambient_information_proxy", "feasible_information_proxy"}:
                if kind == "rival_refit" and (rows[0].get("subject_id") not in cards or rows[0].get("rival") not in cards):
                    continue
                emit(table, serial, kind, indexed, _measurement_plot(kind, rows))
