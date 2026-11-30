"""Static figures and their exact source tables from the frozen report."""

import colorsys
import hashlib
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


def _figure_columns(rows):
    return list(dict.fromkeys(key for row in rows for key in row))


def _figure_csv_digest(rows):
    from types import SimpleNamespace

    from .reporting import _encode_csv

    checksum = hashlib.sha256()
    _encode_csv(SimpleNamespace(write=lambda line: checksum.update(line.encode("utf-8"))), rows, _figure_columns(rows))
    return checksum.hexdigest()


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


def _write_asset(directory, path, content, file_hashes):
    (directory / path).write_bytes(content)
    file_hashes[path.as_posix()] = hashlib.sha256(content).hexdigest()


def _write_panels(groups, directory, axes, keys, inventory, font, file_hashes):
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
                                equation_ids=[card.identifier for card in selected], font=font)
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
        _write_asset(directory, svg_path, svg.encode("utf-8"), file_hashes)
        _write_asset(directory, png_path, svg_to_bytes(svg_string=svg, zoom=1.5, font_family="DejaVu Sans"), file_hashes)
        for figure in panels:
            inventory[figure["id"]]["files"].update(panel_svg=svg_path.as_posix(), panel_png=png_path.as_posix())


def write_figures(plot_data, directory, *, display_ids, images, source_tables=None, file_hashes=None,
                  axes=None, subjects=None, font=None):
    """Write complete source rows and optional images into the owned report stage."""
    from .reporting import _write_csv

    source_tables = source_tables or {}
    file_hashes = {} if file_hashes is None else file_hashes
    display_ids = set(display_ids)
    subjects = subjects or {}
    symbols = plot_data.get("equation_symbols", {})
    selected = [figure for figure in plot_data["figures"] if images and (
        figure["collection"] in {"comparison", "request"}
        or (figure["collection"] == "method" and figure["kind"] == "selection_tradeoff")
        or display_ids.intersection(figure.get("subject_ids", [])))]
    image_ids = {figure["id"] for figure in selected}
    if selected and font is None:
        from .figure_render import glyph_atlas

        font = glyph_atlas(selected)
    equation_keys = {}
    if selected and subjects:
        from .figure_equations import prepare_equation_keys

        equation_keys = prepare_equation_keys(selected, subjects, symbols)
    group_conditions = {group["id"]: {key: group[key] for key in ("method", "seed", "attempt_id", "condition_sha256",
                                                                    "evaluation", "conditions") if key in group}
                        for group in plot_data.get("method_groups", [])}
    inventory, panel_groups = {}, defaultdict(list)
    for figure in plot_data["figures"]:
        identifier = _file_id(figure["id"])
        if identifier in inventory:
            raise ValueError("Figure IDs must be unique")
        image_dir = _figure_directory(figure)
        collection, kind = figure["collection"], figure["kind"]
        rows = figure["rows"]
        if source := source_tables.get(figure["id"]):
            csv_file, sha = source
        else:
            csv_file = Path("tables", "figures", identifier + ".csv")
            (directory / csv_file).parent.mkdir(parents=True, exist_ok=True)
            sha = _write_csv(directory / csv_file, rows, _figure_columns(rows))
            file_hashes[csv_file.as_posix()] = sha
        text_file = Path("metadata", "figures", identifier + ".txt")
        files = {"csv": csv_file.as_posix(), "txt": text_file.as_posix()}
        (directory / text_file).parent.mkdir(parents=True, exist_ok=True)
        conditions = group_conditions.get(figure.get("method_group_id"))
        description = _figure_text(figure, files["csv"], conditions, subjects, symbols)
        _write_asset(directory, text_file, description.encode("utf-8"), file_hashes)
        subject_ids = figure.get("subject_ids") or []
        image_requested = identifier in image_ids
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
                                equation_ids=[card.identifier for card in key], equation_header=header, font=font)
            svg = attach_equation_key(svg, key)
            (directory / image_dir).mkdir(parents=True, exist_ok=True)
            svg_path = image_dir / (identifier + ".svg")
            png_path = image_dir / (identifier + ".png")
            _write_asset(directory, svg_path, svg.encode("utf-8"), file_hashes)
            _write_asset(directory, png_path, svg_to_bytes(svg_string=svg, zoom=1.5, font_family="DejaVu Sans"), file_hashes)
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
        _write_panels(panel_groups, directory, axes or {}, equation_keys, inventory, font, file_hashes)
    return inventory
