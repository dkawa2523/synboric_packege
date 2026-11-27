"""Static figures and their exact source tables from the frozen report."""

import colorsys
import csv
import hashlib
import io
import json
import os
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path


def method_color(method):
    """Stable method identity, independent of the viewed candidates."""
    name = str(method).lower()
    known = {"pysr": "#005a9c", "parfam": "#b84a00", "torchsisso": "#6c4c9a",
             "e2e": "#006d60", "physo": "#755000", "mean": "#596c78", "linear": "#152532"}
    if name in known:
        return known[name]
    hue = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) / 2**32
    return "#" + "".join(f"{round(value * 255):02x}" for value in colorsys.hls_to_rgb(hue, 0.38, 0.65))


def build_plot_data(view):
    """Resolve the frozen figure data without accessing any calculation sources."""
    from .report_data import REPORT_SCHEMA, resolve_plot_data

    if view.get("schema_version") != REPORT_SCHEMA or "plots" not in view:
        raise ValueError("Figures require the current projected report view")
    return resolve_plot_data(view)


def _csv_bytes(rows):
    from .reporting import csv_cell

    fields = list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({key: csv_cell(value) for key, value in row.items()})
    return stream.getvalue().encode("utf-8")


def _figure_text(figure, csv_file, method_conditions, subjects, symbols):
    """Keep figure-specific conditions and refer to the single exact row table."""
    from .figure_equations import equation_output, equation_references

    metadata = {key: value for key, value in figure.items() if key not in {"rows", "models"}}
    if method_conditions is not None:
        metadata["method_conditions"] = method_conditions
    references = []
    for identifier, index in equation_references(figure):
        if identifier not in subjects:
            continue
        subject = subjects[identifier]
        output = equation_output(subject)
        reference = {"id": identifier, "label": figure.get("series_labels", {}).get(identifier, subject.get("label")),
                     "figure_symbol": f"f{index}", "method": subject.get("method"), "state_role": subject.get("state_role"),
                     "equations_table": "tables/equations.csv"}
        if output:
            reference["public_equation"] = output.get("public_text")
            reference["subexpressions"] = output.get("readable", {}).get("subexpressions", [])
        if origin := subject.get("figure_origin"):
            source = equation_output(subjects[origin["subject_id"]])
            index = symbols.get(origin["subject_id"])
            reference["original_equation"] = {**origin, "public_equation": source.get("public_text"),
                                             "figure_symbol": f"f{index}" if index is not None else None}
        references.append(reference)
    if references:
        metadata["equation_references"] = references
    return "\n".join([
        figure["title"], "", f"All saved rows are in {csv_file}.",
        "Complete equations and conditions are in equations.txt and tables/equations.csv.",
        "", json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), "",
    ])


def _file_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", value):
        raise ValueError("Figure and method group IDs must be safe filenames")
    return value


def _figure_directory(figure):
    collection = figure["collection"]
    group = figure.get("method_group_id")
    if collection == "method":
        directory = Path("figures", "methods", _file_id(group))
        return directory if figure["kind"] == "selection_tradeoff" else directory / "candidates"
    if collection == "individual":
        return Path("figures", "equations")
    if collection == "comparison":
        directory = Path("figures", "comparison")
        return directory / "candidates" if figure.get("candidate_scope") == "cross_method" else directory
    if collection == "request":
        return Path("figures", "requests")
    raise ValueError(f"Unknown saved figure collection: {collection}")


def _write_panels(groups, directory, axes, keys, inventory):
    from resvg_py import svg_to_bytes

    from .figure_equations import attach_equation_key
    from .figure_render import render_figure

    svg_ns = "{http://www.w3.org/2000/svg}"
    for group, panels in groups.items():
        if len(panels) < 2:
            continue
        first = panels[0]
        across = first.get("panel_layout") == "horizontal"
        columns = 2 if across else 1
        width = 580 if across else 940
        x = y = row_height = 0
        entry = _figure_directory(first)
        combined = ET.Element(svg_ns + "svg", {"width": str(width * columns), "role": "img", "data-figure-id": group})
        ET.SubElement(combined, svg_ns + "title").text = " · ".join(figure["title"] for figure in panels)
        ET.SubElement(combined, svg_ns + "rect", {"width": "100%", "height": "100%", "fill": "white"})
        group_keys = {}
        for index, figure in enumerate(panels):
            selected = keys.get(figure["id"], [])
            for card in selected:
                group_keys.setdefault(card.identifier, card)
            files = inventory[figure["id"]]
            csv_path = Path(os.path.relpath(files["files"]["csv"], entry)).as_posix()
            shown = {**figure, "hide_color_key": len(panels) == 2 and first.get("share_color_key") and index == 0,
                     "panel_heading_lines": 2 if across else 1}
            svg = render_figure(shown, csv_path, files["csv_sha256"], width=width, axes=axes.get(figure["id"]),
                                equation_ids=[card.identifier for card in selected])
            node = ET.fromstring(svg)
            node.attrib.update(x=str(x), y=str(y))
            combined.append(node)
            x += width
            row_height = max(row_height, int(float(node.get("height"))))
            if x == width * columns or index == len(panels) - 1:
                y += row_height
                x = row_height = 0
        combined.attrib.update(height=str(y), viewBox=f"0 0 {width * columns} {y}")
        svg = attach_equation_key(ET.tostring(combined, encoding="unicode"), list(group_keys.values()))
        svg_path = entry / (_file_id(group) + "_panels.svg")
        png_path = svg_path.with_suffix(".png")
        (directory / svg_path).parent.mkdir(parents=True, exist_ok=True)
        (directory / svg_path).write_text(svg, encoding="utf-8")
        (directory / png_path).write_bytes(svg_to_bytes(svg_string=svg, zoom=1.5, font_family="DejaVu Sans"))
        for figure in panels:
            inventory[figure["id"]]["files"].update(panel_svg=svg_path.as_posix(), panel_png=png_path.as_posix())


def write_figures(plot_data, directory, *, table_rows, display_ids, images, axes=None, subjects=None):
    """Write complete source rows and optional images into the owned report stage."""
    from .data import value_digest

    display_ids = set(display_ids)
    subjects = subjects or {}
    symbols = plot_data.get("equation_symbols", {})
    equation_keys = {}
    if images and subjects:
        from .figure_equations import prepare_equation_keys

        shown = [figure for figure in plot_data["figures"]
                 if figure["collection"] in {"comparison", "request"} or display_ids.intersection(figure.get("subject_ids", []))]
        equation_keys = prepare_equation_keys(shown, subjects, symbols)
    group_conditions = {group["id"]: {key: group[key] for key in ("method", "seed", "condition_sha256",
                                                                    "evaluation", "conditions")}
                        for group in plot_data.get("method_groups", [])}
    inventory, panel_groups = {}, defaultdict(list)
    for figure in plot_data["figures"]:
        identifier = _file_id(figure["id"])
        if identifier in inventory:
            raise ValueError("Figure IDs must be unique")
        image_dir = _figure_directory(figure)
        collection, kind = figure["collection"], figure["kind"]
        method_candidates = collection == "method" and kind == "selection_tradeoff"
        rows = figure["rows"]
        table_id = figure.get("source_table")
        source_rows = table_rows.get(table_id)
        source_file = Path("tables", _file_id(table_id) + ".csv") if source_rows is not None else None
        if (source_file is not None and (directory / source_file).is_file() and
                (source_rows is rows or value_digest(source_rows) == value_digest(rows))):
            csv_file = source_file
            csv_bytes = (directory / csv_file).read_bytes()
        else:
            csv_file = Path("tables", "figures", identifier + ".csv")
            csv_bytes = _csv_bytes(rows)
            (directory / csv_file).parent.mkdir(parents=True, exist_ok=True)
            (directory / csv_file).write_bytes(csv_bytes)
        text_file = Path("metadata", "figures", identifier + ".txt")
        sha = hashlib.sha256(csv_bytes).hexdigest()
        files = {"csv": csv_file.as_posix(), "txt": text_file.as_posix()}
        (directory / text_file).parent.mkdir(parents=True, exist_ok=True)
        conditions = group_conditions.get(figure.get("method_group_id"))
        (directory / text_file).write_text(_figure_text(figure, files["csv"], conditions, subjects, symbols), encoding="utf-8")
        subject_ids = figure.get("subject_ids") or []
        candidate_chart = collection == "individual" or collection == "method" and not method_candidates
        image_requested = images and (not candidate_chart or bool(display_ids.intersection(subject_ids)))
        plotted_count = sum(row.get("plotted") is True for row in rows)
        image_available = plotted_count > 0
        if image_requested and image_available:
            from resvg_py import svg_to_bytes

            from .figure_equations import attach_equation_key, comparison_header_height, comparison_width
            from .figure_render import render_figure

            csv_link = Path(os.path.relpath(csv_file, image_dir)).as_posix()
            key = equation_keys.get(identifier, [])
            comparison = collection == "comparison"
            width = comparison_width(key) if comparison else 1000
            diagnostics = kind in {"observed_prediction", "residual", "selection_pair_difference"}
            header = comparison_header_height(key, width) if comparison and diagnostics else 0
            svg = render_figure(figure, csv_link, sha, width=width, axes=(axes or {}).get(identifier),
                                equation_ids=[card.identifier for card in key], equation_header=header)
            svg = attach_equation_key(svg, key)
            (directory / image_dir).mkdir(parents=True, exist_ok=True)
            svg_path = image_dir / (identifier + ".svg")
            png_path = image_dir / (identifier + ".png")
            (directory / svg_path).write_text(svg, encoding="utf-8")
            (directory / png_path).write_bytes(svg_to_bytes(svg_string=svg, zoom=1.5, font_family="DejaVu Sans"))
            files.update(png=png_path.as_posix(), svg=svg_path.as_posix())
        if image_requested and figure.get("panel_group"):
            panel_groups[figure["panel_group"]].append(figure)
        inventory[identifier] = {
            "kind": kind, "title": figure["title"], "collection": collection, "partition": figure.get("partition"),
            "method_group_id": figure.get("method_group_id"), "subject_ids": subject_ids, "csv_sha256": sha,
            "row_count": len(rows), "plotted_count": plotted_count,
            "files": files,
        }
    if panel_groups:
        _write_panels(panel_groups, directory, axes or {}, equation_keys, inventory)
    return inventory
