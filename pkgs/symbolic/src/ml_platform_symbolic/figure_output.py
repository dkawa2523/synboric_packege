"""Static figures and their exact source tables from the frozen report."""

import colorsys
import csv
import hashlib
import io
import json
import os
import re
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


def _figure_text(figure, csv_file, method_conditions, subjects):
    """Keep figure-specific conditions and refer to the single exact row table."""
    metadata = {key: value for key, value in figure.items() if key not in {"rows", "models"}}
    if method_conditions is not None:
        metadata["method_conditions"] = method_conditions
    if not (figure["kind"] == "selection_tradeoff" and figure["collection"] == "method"):
        labels = figure.get("series_labels", {})
        metadata["equation_references"] = [
            {"id": identifier, "label": labels.get(identifier, subjects[identifier].get("label")),
             "state_role": subjects[identifier].get("state_role"),
             "equations_table": "tables/equations.csv"}
            for identifier in figure.get("subject_ids", []) if identifier in subjects
        ]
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
        return Path("figures", "comparison")
    if collection == "request":
        return Path("figures", "requests")
    raise ValueError(f"Unknown saved figure collection: {collection}")


def write_figures(plot_data, directory, *, table_rows, display_ids, images, axes=None, subjects=None):
    """Write complete source rows and optional images into the owned report stage."""
    from .data import value_digest

    display_ids = set(display_ids)
    subjects = subjects or {}
    equation_keys = {}
    if images and subjects:
        from .figure_equations import prepare_equation_keys

        shown = [figure for figure in plot_data["figures"]
                 if figure["collection"] in {"comparison", "request"} or display_ids.intersection(figure.get("subject_ids", []))]
        equation_keys = prepare_equation_keys(shown, subjects)
    group_conditions = {group["id"]: {key: group[key] for key in ("method", "seed", "condition_sha256",
                                                                    "evaluation", "conditions")}
                        for group in plot_data.get("method_groups", [])}
    inventory = {}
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
        (directory / text_file).write_text(_figure_text(figure, files["csv"], conditions, subjects), encoding="utf-8")
        subject_ids = figure.get("subject_ids") or []
        candidate_chart = collection == "individual" or collection == "method" and not method_candidates
        image_requested = images and (not candidate_chart or bool(display_ids.intersection(subject_ids)))
        plotted_count = sum(row.get("plotted") is True for row in rows)
        image_available = plotted_count > 0
        if image_requested and image_available:
            from resvg_py import svg_to_bytes

            from .figure_equations import attach_equation_key
            from .figure_render import render_figure

            csv_link = Path(os.path.relpath(csv_file, image_dir)).as_posix()
            key = equation_keys.get(identifier, [])
            svg = render_figure(figure, csv_link, sha, axes=(axes or {}).get(identifier),
                                equation_ids=[entry[0] for entry in key])
            svg = attach_equation_key(svg, key)
            (directory / image_dir).mkdir(parents=True, exist_ok=True)
            svg_path = image_dir / (identifier + ".svg")
            png_path = image_dir / (identifier + ".png")
            (directory / svg_path).write_text(svg, encoding="utf-8")
            (directory / png_path).write_bytes(svg_to_bytes(svg_string=svg, zoom=1.5, font_family="DejaVu Sans"))
            files.update(png=png_path.as_posix(), svg=svg_path.as_posix())
        inventory[identifier] = {
            "kind": kind, "title": figure["title"], "collection": collection, "partition": figure.get("partition"),
            "method_group_id": figure.get("method_group_id"), "subject_ids": subject_ids, "csv_sha256": sha,
            "row_count": len(rows), "plotted_count": plotted_count,
            "files": files,
        }
    return inventory
