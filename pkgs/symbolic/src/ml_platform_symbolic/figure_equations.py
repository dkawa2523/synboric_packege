"""Bind equation references and display formulas to saved plot subjects."""

import xml.etree.ElementTree as ET
from functools import lru_cache
from math import ceil

from .math_render import render_math_equations, validate_math_svg


def equation_references(figure):
    if figure["kind"] == "selection_tradeoff" and figure["collection"] == "method":
        return []
    subject_ids = figure.get("formula_subject_ids", figure.get("subject_ids", []))
    order = dict.fromkeys([*figure.get("series_order", []), *subject_ids])
    return [(identifier, index) for index, identifier in enumerate(order, 1) if identifier in subject_ids]


def equation_lines(subject):
    """Use the existing display form without changing the saved evaluation AST."""
    if subject.get("kind") == "ensemble":
        return []
    output = subject.get("equation_output") or (subject.get("residual") or {}).get("equation_output") or {}
    readable = output.get("readable") or {}
    lines = readable.get("approximate_lines") if output.get("parameters") else None
    return lines or readable.get("symbolic_lines") or []


def _method_label(subject):
    from .equation_output import latex_name

    method = subject.get("method")
    labels = {"mean": "Mean", "linear": "Linear", "dictionary": "Dictionary", "pysr": "PySR",
              "physo": "PhySO", "torchsisso": "TorchSISSO", "parfam": "ParFam", "e2e": "E2E"}
    return latex_name(labels.get(method, method or subject.get("state_role") or "Equation"))


@lru_cache(maxsize=1)
def _equations_file_label():
    return render_math_equations([{"id": "equations-file",
                                   "latex": r"\text{Exact coefficients and conditions: equations.txt}"}])["equations-file"]


def prepare_equation_keys(figures, subjects):
    """Freeze display-only formulas and numbering from the original saved states."""
    keys, unique = {}, {}
    for figure in figures:
        entries = []
        comparison = figure["collection"] == "comparison"
        for identifier, index in equation_references(figure):
            subject = subjects.get(identifier)
            if subject is None:
                continue
            lines = equation_lines(subject)
            if not lines and not comparison:
                continue
            label = rf"f_{{{index}}}"
            display = lines
            if comparison:
                display = [_method_label(subject), *lines]
                if not lines:
                    message = (r"\text{Member equations and weights: equations.txt}" if subject.get("kind") == "ensemble"
                               else r"\text{No saved equation for this state}")
                    display.append(message)
            entry = [unique.setdefault(tex, f"chart-math-{len(unique)}") for tex in (label, *display)]
            entries.append((identifier, *entry))
        if entries:
            keys[figure["id"]] = entries
    rendered = render_math_equations([{"id": key, "latex": latex} for latex, key in unique.items()], width_px=640)
    return {key: [(identifier, *(rendered[asset] for asset in assets)) for identifier, *assets in entries]
            for key, entries in keys.items()}


def _comparison_card_width(equations):
    return max(max(method["width"] + 59, *(line["width"] + 16 for line in lines))
               for _, _, method, *lines in equations)


def comparison_width(equations):
    """Allow two columns at the natural TeX size for several wide formulas."""
    width = ceil(2 * _comparison_card_width(equations) + 66) if len(equations) > 1 else 1000
    return max(1000, min(1360, width))


def _comparison_columns(equations, width):
    margin, gap = 20., 26.
    columns = 2 if len(equations) > 1 and 2 * _comparison_card_width(equations) <= width - 2 * margin - gap else 1
    return columns, (width - 2 * margin - (columns - 1) * gap) / columns


def comparison_header_height(equations, width):
    """Reserve a title strip when one or two complete equations fit above the plot."""
    if not 1 <= len(equations) <= 2:
        return 0
    columns, card_width = _comparison_columns(equations, width)
    if columns != len(equations) or _comparison_card_width(equations) > card_width:
        return 0
    heights = [max(29., max(label["height"], method["height"]) + 12.)
               + sum(max(20., line["height"]) + 2. for line in lines) + 14.
               for _, label, method, *lines in equations]
    height = ceil(12. + max(heights) + _equations_file_label()["height"] + 10.)
    return height if height <= 160 else 0


def attach_equation_key(svg, equations, *, comparison=False):
    """Use intact chart geometry and local equation glyphs in one portable image."""
    if not equations:
        return svg
    chart = ET.fromstring(svg)
    namespace = "{http://www.w3.org/2000/svg}"
    width, height = float(chart.get("width")), float(chart.get("height"))
    header = chart.get("data-equation-header-top")
    y = start = float(header) if header is not None else height
    position_name = "header" if header is not None else "below"
    panel = ET.SubElement(chart, namespace + "g", {"data-equation-key": "true", "data-equation-position": position_name})
    background = ET.SubElement(panel, namespace + "rect", {
        "x": "0", "y": str(y), "width": str(width), "fill": "#f7fafb" if header is not None else "white"})
    ET.SubElement(panel, namespace + "line", {"x1": "16", "x2": str(width - 16), "y1": str(y), "y2": str(y), "stroke": "#dce3eb"})
    y += 12

    def insert(asset, x, row_y, ref, available=None):
        scale = min(1., (width - x - 16. if available is None else available) / asset["width"])
        size = asset["height"] * scale
        glyph = ET.fromstring(validate_math_svg(asset["svg"], ref))
        glyph.attrib.update(x=str(x), y=str(row_y), width=f"{asset['width'] * scale}px", height=f"{size}px")
        panel.append(glyph)
        return size

    if comparison:
        gap, margin = 26., 20.
        columns, column_width = _comparison_columns(equations, width)
        bottoms = [y] * columns
        for position, (identifier, label, method, *lines) in enumerate(equations):
            column = min(range(columns), key=bottoms.__getitem__)
            x, top = margin + column * (column_width + gap), bottoms[column]
            label_size = insert(label, x + 8, top + 5, f"figure-label-{position}", 36.)
            method_size = insert(method, x + 51, top + 5, f"figure-method-{position}", column_width - 59.)
            row = top + max(29., max(label_size, method_size) + 12.)
            for index, line in enumerate(lines):
                size = insert(line, x + 8, row, f"figure-formula-{position}-{index}", column_width - 16.)
                panel[-1].attrib.update({"data-chart-equation": identifier, "data-equation-line": str(index)})
                row += max(20., size) + 2.
            ET.SubElement(panel, namespace + "line", {
                "x1": str(x), "x2": str(x + column_width), "y1": str(row + 4.), "y2": str(row + 4.),
                "stroke": "#dce3eb",
            })
            bottoms[column] = row + 14.
        y = max(bottoms)
        y += insert(_equations_file_label(), margin + 8., y, "figure-equations-file") + 10.
    else:
        for position, (identifier, label, *lines) in enumerate(equations):
            insert(label, 18, y + 3, f"figure-label-{position}")
            for index, line in enumerate(lines):
                size = insert(line, 62, y, f"figure-formula-{position}-{index}")
                panel[-1].attrib.update({"data-chart-equation": identifier, "data-equation-line": str(index)})
                y += max(20., size) + 2.
            y += 6.
    background.set("height", str(y - start))
    if header is None:
        chart.set("height", str(y))
        chart.set("viewBox", f"0 0 {width} {y}")
    return validate_math_svg(ET.tostring(chart, encoding="unicode"), "chart-with-equations-" + str(chart.get("data-figure-id")))
