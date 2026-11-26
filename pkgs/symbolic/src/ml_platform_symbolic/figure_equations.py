"""Attach a readable equation key to a static chart, outside its data frame."""

import xml.etree.ElementTree as ET

from .math_render import render_math_equations, validate_math_svg


def _references(figure):
    if figure["kind"] == "selection_tradeoff" and figure["collection"] == "method":
        return []
    subject_ids = figure.get("formula_subject_ids", figure.get("subject_ids", []))
    order = dict.fromkeys([*figure.get("series_order", []), *subject_ids])
    return [(identifier, index) for index, identifier in enumerate(order, 1) if identifier in subject_ids]


def prepare_equation_keys(figures, subjects):
    """Freeze display-only formulas and numbering from the original saved states."""
    keys, unique = {}, {}
    for figure in figures:
        entries = []
        for identifier, index in _references(figure):
            subject = subjects.get(identifier) or {}
            if subject.get("kind") == "ensemble":
                continue
            output = subject.get("equation_output") or (subject.get("residual") or {}).get("equation_output") or {}
            readable = output.get("readable") or {}
            # The approximation sign comes from the existing fitted display
            # form. Original names and the actual coefficient ledger stay saved.
            lines = readable.get("approximate_lines") if output.get("parameters") else None
            lines = lines or readable.get("symbolic_lines") or []
            if not lines:
                continue
            label = rf"f_{{{index}}}"
            entry = [unique.setdefault(tex, f"chart-math-{len(unique)}") for tex in (label, *lines)]
            entries.append((identifier, *entry))
        if entries:
            keys[figure["id"]] = entries
    rendered = render_math_equations([{"id": key, "latex": latex} for latex, key in unique.items()], width_px=640)
    return {key: [(identifier, *(rendered[asset] for asset in assets)) for identifier, *assets in entries]
            for key, entries in keys.items()}


def attach_equation_key(svg, equations):
    """Use intact chart geometry and local equation glyphs in one portable image."""
    if not equations:
        return svg
    chart = ET.fromstring(svg)
    namespace = "{http://www.w3.org/2000/svg}"
    width, height = float(chart.get("width")), float(chart.get("height"))
    y = height
    panel = ET.SubElement(chart, namespace + "g", {"data-equation-key": "true"})
    background = ET.SubElement(panel, namespace + "rect", {"x": "0", "y": str(y), "width": str(width), "fill": "white"})
    ET.SubElement(panel, namespace + "line", {"x1": "16", "x2": str(width - 16), "y1": str(y), "y2": str(y), "stroke": "#dce3eb"})
    y += 12

    def insert(asset, x, row_y, ref):
        scale = min(1., (width - x - 16.) / asset["width"])
        size = asset["height"] * scale
        glyph = ET.fromstring(validate_math_svg(asset["svg"], ref))
        glyph.attrib.update(x=str(x), y=str(row_y), width=f"{asset['width'] * scale}px", height=f"{size}px")
        panel.append(glyph)
        return size

    for position, (identifier, label, *lines) in enumerate(equations):
        insert(label, 18, y + 3, f"figure-label-{position}")
        for line_index, line in enumerate(lines):
            size = insert(line, 62, y, f"figure-formula-{position}-{line_index}")
            panel[-1].attrib.update({"data-chart-equation": identifier, "data-equation-line": str(line_index)})
            y += max(20., size) + 2.
        y += 6.
    background.set("height", str(y - height))
    chart.set("height", str(y))
    chart.set("viewBox", f"0 0 {width} {y}")
    return validate_math_svg(ET.tostring(chart, encoding="unicode"), "chart-with-equations-" + str(chart.get("data-figure-id")))
