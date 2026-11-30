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
                              {**options, "axis_latex": axis, "panel_group": group, "panel_layout": "vertical"})
    if first.get("show_band", True):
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
             "panel_group": group, "panel_layout": "vertical"})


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


def _equation_ticks(subjects):
    return [{"value": i, "label": f"f{i}", "subject_id": identifier} for i, identifier in enumerate(subjects, 1)]


def _distance_chart(rows, upper, panel):
    first = rows[0]
    subjects = first["subject_ids"]
    position = {identifier: i for i, identifier in enumerate(subjects, 1)}
    points = [_point(row, position[left], len(subjects) + 1 - position[right], _number(row["value"]), z=row["value"],
                     x_subject_id=left, y_subject_id=right,
                     cell_label=format(row["value"], ".3g") if _number(row["value"]) else None)
              for row in rows for left, right in ([(row["left"], row["right"])] if row["left"] == row["right"] else
                    [(row["left"], row["right"]), (row["right"], row["left"])])]
    name = {"semantic": "Prediction RMS distance", "derivative": "Analytic partial RMS distance", "structure": "Ordered AST edit distance"}[first["metric"]]
    domain = (first.get("domain_id") or "").replace("_", " ")
    title = " · ".join(filter(None, [name, " × ".join(first.get("derivative_columns") or []), domain]))
    ticks = _equation_ticks(subjects)
    reverse_ticks = [{**entry, "value": len(subjects) + 1 - entry["value"]} for entry in reversed(ticks)]
    return title, "Equation", "Equation", points, {"geometry": "grid", "x_ticks": ticks, "y_ticks": reverse_ticks,
            "label_cells": True, "value_label": name + " [1]", "color_range": [0, upper], "panel_group": panel,
            "panel_layout": "horizontal", "share_color_key": True}


def _fingerprint_chart(rows, upper):
    subjects = rows[0]["subject_ids"]
    measures = list(dict.fromkeys(tuple(row["derivative_columns"]) for row in rows))
    index = {quantity: len(measures) - i for i, quantity in enumerate(measures)}
    positions = {identifier: i for i, identifier in enumerate(subjects, 1)}
    points = [_point(row, positions[row["subject_id"]], index[tuple(row["derivative_columns"])],
                     _number(row["value"]), z=row["value"]) for row in rows]
    labels = [{"value": value, "label": " × ".join(columns)} for columns, value in index.items()]
    return ("RMS sensitivity and interaction · " + rows[0]["domain_id"], "Equation", "Input for analytic partial",
            points, {"geometry": "grid", "x_ticks": _equation_ticks(subjects), "y_ticks": labels,
                     "label_cells": True, "value_label": "Dimensionless RMS [1]", "color_range": [0, upper]})


def _frequency_chart(rows):
    methods = list(dict.fromkeys(row["method"] for row in rows))
    labels = {row["pattern_id"]: row["label"] for row in rows}
    patterns = {key: i for i, key in enumerate(reversed(labels), 1)}
    points = [_point(row, methods.index(row["method"]) + 1, patterns[row["pattern_id"]], row["n_assessed"] > 0,
                     z=row["rate_lower"], cell_label=f"{row['n_present']}/{row['n_scheduled']}") for row in rows]
    mode = {"search": "search seed", "resample": "Train resampling", "crossed": "search seed × Train resampling"}[rows[0]["mode"]]
    return ("Structure frequency · " + mode, "Method", "Declared AST pattern", points,
            {"geometry": "grid", "label_cells": True, "value_label": "Confirmed fraction of scheduled runs", "color_range": [0, 1],
             "x_ticks": [{"value": i, "label": method} for i, method in enumerate(methods, 1)],
             "y_ticks": [{"value": i, "label": labels[key]} for key, i in patterns.items()]})


def _physical_consistency(rows):
    categories = {"Not evaluated": ("—", "#e8edf1", False), "Unresolved": ("?", "#dac4a4", False),
                  "Invalid rows": ("I", "#8f4d19", True), "Violation": ("×", "#a62829", True),
                  "Finite check": ("F", "#9cc5e0", False), "Verified": ("V", "#166497", True), "Proved": ("P", "#006d60", True)}
    shown = {key: value for key, value in categories.items() if any(row["status"] == key for row in rows)}
    subjects = rows[0]["subject_ids"]
    checks = {row["check"]: row["label"] for row in rows}
    points = [_point(row, subjects.index(row["subject_id"]) + 1, len(checks) + 1 - row["check"], True,
                     z=list(shown).index(row["status"]), cell_label=shown[row["status"]][0]) for row in rows]
    return "Physical consistency", "Equation", "Saved check", points, {
        "geometry": "grid", "label_cells": True, "x_ticks": _equation_ticks(subjects),
        "y_ticks": [{"value": len(checks) + 1 - i, "label": f"{i} · {label}"} for i, label in checks.items()],
        "color_categories": [{"label": label, "color": value[1], "light_text": value[2]} for label, value in shown.items()]}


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
                         series="Left − right") for row in rows]
    path_id = first.get("path_id")
    equation_ids = [first["left"], first["right"]] if kind == "path_difference" else [first["subject_id"]]
    return (title + (f" · {path_id}" if path_id else ""), x_label, y_label, points,
            {"geometry": "line", "title_subject_ids": equation_ids, "axis_latex": {"x": x_tex, "y": _tex(y_tex, unit)},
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
    if rows[0]["quantity"] in {"derivative", "analytic_partial"}:
        first = rows[0]
        x_label, x_tex, coordinate = _path_axis(first)
        path = first.get("path_id")
        columns = first.get("derivative_columns")
        kind = "Matched analytic partials" if columns else "Numerical path derivatives"
        title = kind + (f" · {path}" if path else "")
        y_label = _axis(f"Partial derivative of {target}" if columns else f"d{target} / dt", first.get("unit"))
        y_tex = _tex(_partial_tex(target, columns) if columns else r"\frac{d\widehat{" + latex_name(target) + r"}}{dt}", first.get("unit"))
        points = [
            _point({**row, "reason": row[side + "_derivative_reason"]}, coordinate(row),
                   row[side + "_derivative"], row[side + "_derivative_valid"],
                   series=row[side], candidate_id=row[side], operand=side)
            for side in ("left", "right") for row in rows
        ]
        yield "path_derivatives", (title, x_label, y_label, points,
            {"geometry": "line", "reference": "zero", "axis_latex": {"x": x_tex, "y": y_tex},
             **_physical_path_options(first), **_path_range(points)})
        if columns:
            yield "path_partial_difference", ("Difference of analytic partials" + (f" · {path}" if path else ""), x_label,
                _axis("Left − right", first.get("unit")),
                [_point(row, coordinate(row), row["difference"], row["valid"], series="Left − right") for row in rows],
                {"geometry": "line", "reference": "zero", "axis_latex": {"x": x_tex},
                 "title_subject_ids": [first["left"], first["right"]], **_physical_path_options(first), **_path_range(points)})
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
    reading_units = condition.get("input_reading_units") or {}

    def coordinate(axis):
        from .units import _decimal_fraction

        name = axis["column"]
        symbol = latex_name(name)
        if name not in reading_units:
            return [_named_coordinates(row).get(name) for row in rows], _axis(name, axis.get("unit")), _tex(symbol, axis.get("unit"))
        unit = reading_units[name]
        raw = [row["input_reading"][name] for row in rows]
        readings = [_decimal_fraction(value) for value in raw]
        values = [float(value) for value in raw]
        if len(set(readings)) != len(set(values)):
            origin = min(readings)
            label = str(raw[readings.index(origin)])
            values = [float(value - origin) for value in readings]
            name += f" − ({label})"
            symbol += r"-\left(" + label + r"\right)"
        return values, _axis(name, unit), _tex(symbol, unit)

    x_values, x_label, x_tex = coordinate(x)
    y_values, y_label, y_tex = coordinate(y)
    field, mask, unit_key, title, label = {
        "surface": ("prediction", "valid", "unit", "Conditional response surface", f"Predicted {target}"),
        "surface_difference": ("difference", "valid", "unit", "Conditional difference surface", f"Δ{target} (left − right)"),
        "disagreement": ("spread", "valid", "unit", "Model disagreement", "Weighted prediction SD"),
        "finite_contrast": ("contrast", "contrast_valid", "contrast_unit", "Finite four-point contrast", f"Four-point Δ{target}"),
        "surface_partial": ("value", "valid", "unit",
                            "Mixed partial derivative" if len(set(first.get("derivative_columns", []))) > 1 else "Local sensitivity",
                            "Signed partial derivative"),
    }[kind]
    if field not in first:
        return None
    series = "Left − right" if kind == "surface_difference" else None
    points = [_point(row, x_value, y_value, row.get(mask), series=series, z=row.get(field),
                     source_prediction_valid=row.get("valid"))
              for row, x_value, y_value in zip(rows, x_values, y_values, strict=True)]
    surface = first.get("surface_id")
    columns = first.get("derivative_columns")
    if columns:
        derivative = ("∂" if len(columns) == 1 else "∂²") + target + "/" + "".join("∂" + column for column in columns)
        title = ("Difference of analytic partials" if kind == "surface_difference" else title) + " · " + " × ".join(columns)
        label = f"Δ({derivative})" if kind == "surface_difference" else derivative
    quantity = _partial_tex(target, columns) if columns else None
    if quantity and kind == "surface_difference":
        quantity = r"\Delta\left(" + quantity + r"\right)"
    context = ({"title_subject_ids": [first["left"], first["right"]]} if kind == "surface_difference" else
               {"title_subject_ids": [first["subject_id"]], "series_order": first.get("surface_subject_order", [])}
               if first.get("subject_id") else {})
    return (title + (f" · {surface}" if surface else ""), x_label, y_label, points,
            {"geometry": "grid", "value_label": _axis(label, first.get(unit_key)),
             **context,
             "axis_latex": {"x": x_tex, "y": y_tex},
             **({"value_latex": _tex(quantity, first.get(unit_key)), "zero_guide": True} if columns else {}),
             **({"color_center": 0} if kind in {"surface_difference", "surface_partial", "finite_contrast"} else {})})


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


def project_detail_plots(view, cards, add, unavailable):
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
        ids = list(dict.fromkeys(identifier for row in rows for identifier in
            (row.get("candidate_id"), row.get("fit_subject_id"), row.get("left"), row.get("right"), *(row.get("subject_ids") or ()))
            if isinstance(identifier, str) and identifier in cards))
        refs = [{"table_id": table["id"], "row_indices": [index for index, _ in indexed]}]
        if rate_rows:
            refs.append({"table_id": "path_rate_points", "row_indices": [index for index, _ in rate_rows]})
        pair = [{"subject_ids": [rows[0]["left"], rows[0]["right"]]}] if all(rows[0].get(side) in cards for side in ("left", "right")) else []
        if kind in {"structure_patterns", "candidate_band", "distance", "sensitivity_fingerprint", "disagreement", "physical_consistency"} or kind.startswith("cohort_"):
            pair = [{"subject_ids": ids}]
        if not any(row["plotted"] for row in rows):
            reasons = list(dict.fromkeys(row["plot_reason"] for row in rows if row.get("plot_reason")))
            unavailable.append({"collection": "request", "kind": kind, "title": title, "source_table": table["id"],
                                "subject_ids": ids, "reason": "; ".join(reasons) or "No drawable saved values"})
            if options.get("geometry") != "grid" or not any(_number(row["x"]) and _number(row["y"]) for row in rows):
                return
        scope = (rows[0].get("scope") if rate_rows else None) or table.get("scope") or rows[0].get("meaning") or "Saved values at the declared conditions. See evidence rows for conditions and validity."
        collection = "comparison" if kind == "physical_consistency" else "request"
        add(f"{table['id']}_{kind}_{serial}", "detail", title, x_label, y_label, rows,
            detail_kind=kind, collection=collection, subject_ids=ids, comparison_groups=pair, scope=scope,
            source_table=table["id"], answer_refs=refs, answer=table.get("role") == "answer", **options)

    surface_limits = {}
    cohort_paths = set()
    for table in tables.values():
        if table.get("detail") == "surface_partial":
            for row in table["rows"]:
                key = _digest(row, "surface_id", "condition", "derivative_columns", "unit")
                if row["valid"] and _number(row["value"]):
                    surface_limits[key] = max(surface_limits.get(key, 0), abs(row["value"]))
        elif table.get("detail") == "candidate_band":
            cohort_paths.update((row["analysis_sha256"], row["path_id"], row["path_identity"]) for row in table["rows"]
                                if row.get("analysis_sha256") and row.get("status") == "ok")

    for table in tables.values():
        kind = table.get("detail")
        if kind is None:
            continue
        key = {
            "path": _path_key,
            "declared_slice": lambda row: _digest(row, "left", "right", "slice", "unit"),
            "path_difference": lambda row: _digest(row, "left", "right", "path_identity", "path_id", "left_sources", "right_sources", "unit", "quantity", "derivative_columns"),
            "surface_difference": lambda row: _digest(row, "left", "right", "surface_identity", "surface_id", "left_source", "right_source", "unit", "quantity", "derivative_columns"),
            "surface_partial": lambda row: _digest(row, "subject_id", "surface_id", "derivative_columns", "unit"),
            "distance": lambda row: _digest(row, "metric", "domain_kind", "domain_id", "derivative_columns"),
            "sensitivity_fingerprint": lambda row: _digest(row, "domain_kind", "domain_id"),
            "bootstrap": lambda row: _digest(row, "subject_id", "question_id", "quantity", "unit"),
            "rival_refit": lambda row: _digest(row, "subject_id", "rival", "request_id", "baseline_subject", "rival_baseline_subject"),
            "ambient_information_proxy": lambda row: _digest(row, "subject_id", "request_id", "quantity_id", "quantity_definition", "proxy_unit", "baseline_subject"),
            "feasible_information_proxy": lambda row: _digest(row, "subject_id", "request_id", "quantity_id", "quantity_definition", "proxy_unit", "baseline_subject"),
        }.get(kind, lambda row: None)
        for serial, indexed in enumerate(_groups(table["rows"], key), 1):
            rows = [row for _, row in indexed]
            if not rows:
                continue
            shared_path = (rows[0].get("analysis_sha256"), rows[0].get("path_id"), rows[0].get("path_identity")) in cohort_paths
            if kind == "path_difference" and rows[0].get("quantity", "prediction") != "prediction":
                if rows[0]["quantity"] in {"derivative", "analytic_partial"} and all(
                    "left_derivative" in row and "right_derivative" in row for row in rows
                ):
                    for name, spec in _matched_path(rows, target):
                        if shared_path and name == "path_derivatives" and rows[0]["quantity"] == "analytic_partial":
                            continue
                        emit(table, serial, name, indexed, spec)
                continue
            if kind == "candidate_band":
                for name, spec in _cohort_path(rows, target, table["id"]):
                    emit(table, serial, name, indexed, spec)
            elif kind == "structure_patterns":
                emit(table, serial, kind, indexed, _structure_chart(rows))
            elif kind == "sobol":
                emit(table, serial, kind, indexed, _sobol_chart(rows))
            elif kind == "distance":
                first = rows[0]
                upper = max((r["value"] for r in table["rows"] if r["metric"] == first["metric"]
                             and r.get("derivative_columns") == first.get("derivative_columns") and _number(r["value"])), default=0)
                panel = None if first["metric"] == "structure" else table["id"] + "_" + _digest(first, "metric", "derivative_columns")[:12]
                emit(table, serial, kind, indexed, _distance_chart(rows, upper, panel))
            elif kind == "sensitivity_fingerprint":
                upper = max((r["value"] for r in table["rows"] if _number(r["value"])), default=0)
                emit(table, serial, kind, indexed, _fingerprint_chart(rows, upper))
            elif kind == "structure_frequency":
                emit(table, serial, kind, indexed, _frequency_chart(rows))
            elif kind == "physical_consistency":
                emit(table, serial, kind, indexed, _physical_consistency(rows))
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
                    if shared_path and name == "sampled_response":
                        continue
                    emit(table, serial, name, indexed, spec)
            elif kind in {"path", "path_difference"}:
                if kind == "path" and rows[0].get("point_index") is None:
                    continue
                if kind != "path" or not shared_path:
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
                for order, subset in enumerate(_groups(analytic if not shared_path else [], lambda item: tuple(item[1]["derivative_columns"])), 1):
                    saved = [item for _, item in subset]
                    emit(table, f"{serial}_{order}", "analytic_partial", indexed,
                         _path_plot("analytic_partial", [row for _, row in saved], target), rate_rows=saved)
            elif kind in {"surface", "surface_difference", "surface_partial", "disagreement"}:
                spec = _surface_plot(kind, rows, target)
                if kind == "surface_partial" and spec:
                    limit = surface_limits.get(_digest(rows[0], "surface_id", "condition", "derivative_columns", "unit"), 0)
                    spec[-1]["color_range"] = [-limit, limit]
                emit(table, serial, kind, indexed, spec)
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
