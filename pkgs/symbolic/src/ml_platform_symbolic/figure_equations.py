"""Bind equation references and display formulas to saved plot subjects."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from math import ceil

from .math_render import render_math_equations, validate_math_svg


def equation_references(figure):
    if figure["kind"] == "selection_tradeoff" and figure["collection"] == "method":
        return []
    subject_ids = figure.get("formula_subject_ids", figure.get("subject_ids", []))
    order = dict.fromkeys([*figure.get("series_order", []), *subject_ids])
    if (symbols := figure.get("equation_symbols")) is not None:
        return [(identifier, symbols[identifier]) for identifier in order if identifier in symbols]
    return [(identifier, index) for index, identifier in enumerate(order, 1) if identifier in subject_ids]


def equation_output(subject):
    return subject.get("equation_output") or (subject.get("residual") or {}).get("equation_output") or {}


def equation_lines(subject, *, exact=False):
    """Use the existing display form without changing the saved evaluation AST."""
    output = equation_output(subject)
    readable = output.get("readable") or {}
    lines = readable.get("approximate_lines") if output.get("parameters") and not (exact or readable.get("subexpressions")) else None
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


def _origin_lines(subject, source, index):
    from .equation_output import latex_name

    origin = subject["figure_origin"]
    source_output = equation_output(source)
    heading = latex_name("Original equation") + (rf"\quad f_{{{index}}}" if index is not None else "")
    lines = [heading, *equation_lines(source, exact=True)]
    if len(lines) == 1 and source_output.get("public_display_text"):
        lines.append(latex_name(source_output["public_display_text"]))
    readable = source_output.get("readable", {})
    parts = {part["id"]: part for part in readable.get("parts", [])}
    removed_parts = origin.get("removed_parts", [])
    if removed_parts and readable.get("part_assembly_latex"):
        lines.append(readable["part_assembly_latex"])
    for removed in removed_parts:
        part = parts.get(removed["id"])
        path = ".".join(map(str, removed["ast_path"])) or "root"
        if part:
            lines.append(latex_name("Removed") + r"\;" + part["symbol_latex"] + r"\;"
                         + latex_name(f"(working AST path {path})"))
            lines.extend(part["readable"]["symbolic_lines"])
        else:
            lines.append(latex_name(f"Removed {removed['name']} (working AST path {path})"))
            lines.append(latex_name(removed["formula"]))
    for name, value in origin.get("fixed_parameters", {}).items():
        setting = f"{value['value']} [{value['unit']}]" if isinstance(value, dict) else str(value)
        lines.append(latex_name(f"Fixed coefficient {name} = {setting}"))
    return lines


@dataclass(frozen=True)
class EquationKey:
    identifier: str
    symbol: str
    label: dict
    heading: dict
    lines: tuple
    origin_id: str | None
    origin_lines: tuple


def prepare_equation_keys(figures, subjects, symbols):
    """Freeze display-only formulas and numbering from the original saved states."""
    from .equation_output import latex_name

    keys, unique, entries_by_id = {}, {}, {}

    def asset(tex):
        return unique.setdefault(tex, f"chart-math-{len(unique)}")

    for figure in figures:
        entries = []
        for identifier, index in equation_references(figure):
            subject = subjects.get(identifier)
            if subject is None:
                continue
            exact = figure["collection"] != "comparison"
            instance = (identifier, index, exact)
            if instance not in entries_by_id:
                lines = equation_lines(subject, exact=exact)
                if not lines:
                    execution = subject.get("execution_view") or {}
                    name = execution.get("name")
                    if name == "weighted_quantile":
                        q = execution["settings"]["q"]
                        lines = [latex_name(f"Weighted quantile (q = {q}) of saved member predictions")]
                    elif name == "weighted_mean":
                        lines = [latex_name("Weighted mean of saved member predictions")]
                    else:
                        lines = [latex_name("No saved equation for this state")]
                origin_id = (subject.get("figure_origin") or {}).get("subject_id")
                origin = _origin_lines(subject, subjects[origin_id], symbols.get(origin_id)) if origin_id in subjects else []
                entries_by_id[instance] = (asset(rf"f_{{{index}}}"), asset(_method_label(subject)),
                                           [asset(line) for line in lines], origin_id, [asset(line) for line in origin])
            entries.append(instance)
        if entries:
            keys[figure["id"]] = entries
    rendered = render_math_equations([{"id": key, "latex": latex} for latex, key in unique.items()], width_px=640)
    entries = {instance: EquationKey(instance[0], f"f{instance[1]}", rendered[label], rendered[heading],
                                     tuple(rendered[key] for key in lines), origin_id,
                                     tuple(rendered[key] for key in origin))
               for instance, (label, heading, lines, origin_id, origin) in entries_by_id.items()}
    return {key: [entries[instance] for instance in ids] for key, ids in keys.items()}


def _comparison_card_width(equations):
    return max(max(card.label["width"] + card.heading["width"] + 28,
                   *(line["width"] + 16 for line in (*card.lines, *card.origin_lines)))
               for card in equations)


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
    heights = [max(29., max(card.label["height"], card.heading["height"]) + 12.)
               + sum(max(20., line["height"]) + 2. for line in (*card.lines, *card.origin_lines)) + 14.
               + (8. if card.origin_lines else 0.) for card in equations]
    height = ceil(12. + max(heights) + _equations_file_label()["height"] + 10.)
    return height if height <= 160 else 0


def attach_equation_key(svg, equations):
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

    gap, margin = 26., 20.
    columns, column_width = _comparison_columns(equations, width)
    bottoms = [y] * columns
    for position, card in enumerate(equations):
        column = min(range(columns), key=bottoms.__getitem__)
        x, top = margin + column * (column_width + gap), bottoms[column]
        label_size = insert(card.label, x + 8, top + 5, f"figure-label-{position}")
        panel[-1].attrib.update({"data-equation-subject": card.identifier, "data-equation-symbol": card.symbol})
        heading_x = 20. + card.label["width"]
        heading_size = insert(card.heading, x + heading_x, top + 5, f"figure-heading-{position}", column_width - heading_x - 8.)
        row = top + max(29., max(label_size, heading_size) + 12.)
        for index, line in enumerate(card.lines):
            size = insert(line, x + 8, row, f"figure-formula-{position}-{index}", column_width - 16.)
            panel[-1].attrib.update({"data-chart-equation": card.identifier, "data-equation-line": str(index)})
            row += max(20., size) + 2.
        if card.origin_lines:
            row += 8.
            for index, line in enumerate(card.origin_lines):
                size = insert(line, x + 8, row, f"figure-origin-{position}-{index}", column_width - 16.)
                panel[-1].attrib.update({"data-original-equation": card.origin_id, "data-derived-equation": card.identifier})
                row += max(20., size) + 2.
        ET.SubElement(panel, namespace + "line", {
            "x1": str(x), "x2": str(x + column_width), "y1": str(row + 4.), "y2": str(row + 4.),
            "stroke": "#dce3eb",
        })
        bottoms[column] = row + 14.
    y = max(bottoms)
    y += insert(_equations_file_label(), margin + 8., y, "figure-equations-file") + 10.
    background.set("height", str(y - start))
    if header is None:
        chart.set("height", str(y))
        chart.set("viewBox", f"0 0 {width} {y}")
    return validate_math_svg(ET.tostring(chart, encoding="unicode"), "chart-with-equations-" + str(chart.get("data-figure-id")))
