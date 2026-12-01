"""I/O adapter for the one Node/browser saved-value geometry implementation."""

import json
import os
import shutil
import subprocess
from itertools import islice
from pathlib import Path
from tempfile import TemporaryFile

from .math_render import figure_glyph_atlas, validate_math_svg

DIRECTORY = Path(__file__).parent


def renderer_source():
    return "\n".join((DIRECTORY / name).read_text(encoding="utf-8") for name in ("figure_detail.js", "figure_render.js"))


def glyph_atlas(figures):
    # The Node/browser renderer owns the visible labels. Collect their union
    # without asking Node to parse all saved observations in one JSON document.
    with TemporaryFile(mode="w+", encoding="utf-8", newline="\n") as requests:
        for figure in figures:
            metadata = {key: value for key, value in figure.items() if key != "rows"}
            if "diagnostic" in figure:
                # Diagnostic rows have one series, method and no cell labels.
                # All geometry values stay in their evidence blocks.
                rows = iter(figure["rows"][:1])
            else:
                rows = iter(figure.get("rows", ()))
            batch = list(islice(rows, 2048))
            while True:
                requests.write(_request({"operation": "glyphs", "figures": [{**metadata, "rows": batch}]}))
                batch = list(islice(rows, 2048))
                if not batch:
                    break
        requests.seek(0)
        output = _run_renderer(stdin=requests)
    return figure_glyph_atlas(_response(line) for line in output.splitlines())


def _request(payload):
    return json.dumps(payload, ensure_ascii=True, allow_nan=False) + "\n"


def _run_renderer(**input_options):
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Figures/HTML require the existing Node 24.18.0 profile; text/CSV remain available")
    environment = {key: value for key, value in os.environ.items() if key not in {"NODE_PATH", "NODE_OPTIONS"}}
    completed = subprocess.run([node, "--max-old-space-size=512", str(DIRECTORY / "figure_render.mjs")],
        **input_options, capture_output=True,
        text=True, encoding="utf-8", env=environment, timeout=120, check=False)
    if completed.returncode:
        raise RuntimeError("Saved figure rendering failed: " + completed.stderr[-6000:])
    return completed.stdout


def _response(line):
    result = json.loads(line)
    if "error" in result:
        error = ValueError if result["error"]["kind"] == "Error" else RuntimeError
        raise error("Saved figure rendering failed: " + result["error"]["message"])
    return result["result"]


def call_renderer(payload):
    return _response(_run_renderer(input=_request(payload)))


def _axis_notation(figure, target):
    from .equation_output import latex_name

    from .metrics import POINT_METRICS

    observed = "{" + target + r"}_{\mathrm{obs}}"
    predicted = r"\widehat{" + target + "}"
    partition = latex_name(figure.get("partition") or "Selection")
    quantities = {
        "expression_size": r"N_{\mathrm{AST}}",
        **{key: spec.latex + "_{" + partition + "}" for key, spec in POINT_METRICS.items()},
        "observed": observed,
        "predicted": predicted,
        "residual": observed + "-" + predicted,
        "observed_change": r"\Delta " + observed,
        "predicted_change": r"\Delta " + predicted,
        "prediction_difference": predicted + r"_{\mathrm{left}}-" + predicted + r"_{\mathrm{right}}",
    }
    symbols = figure.get("equation_symbols", {})
    if figure["kind"] == "selection_pair_difference" and all(figure.get(side) in symbols for side in ("left", "right")):
        quantities["prediction_difference"] = "-".join(rf"f_{{{symbols[figure[side]]}}}" for side in ("left", "right"))
    labels = {}
    for axis in ("x", "y"):
        specification = (figure.get("axes") or {}).get(axis, {})
        symbol = quantities.get(specification.get("quantity"))
        if symbol:
            unit = specification.get("label") or specification.get("unit")
            labels[axis] = symbol + (r"\;[" + latex_name(unit) + "]" if unit else "")
    return labels | figure.get("axis_latex", {})


def prepare_axes(figures, view):
    """Typeset plot quantities and comparison labels from the saved display formulas."""
    from .equation_output import latex_name
    from .figure_equations import equation_lines, equation_references
    from .math_render import render_math_equations, svg_dimensions

    name = ((view.get("context") or {}).get("target") or {}).get("column")
    target = name if isinstance(name, str) and len(name) == 1 and name.isascii() and name.isalpha() else latex_name(name or "y")
    specifications = {figure["id"]: _axis_notation(figure, target) for figure in figures}
    subjects = {subject["id"]: subject for subject in view.get("subjects", [])}
    for figure in figures:
        labels = specifications[figure["id"]]
        if figure.get("value_latex"):
            labels["color"] = figure["value_latex"]
        matrix_ticks = any(tick.get("subject_id") for key in ("x_ticks", "y_ticks") for tick in figure.get(key, []))
        if figure["collection"] != "comparison" and not matrix_ticks:
            continue
        if figure["kind"] == "prediction_distance_matrix":
            distance = r"\mathrm{RMS}(f_i-f_j)"
            unit = figure["rows"][0].get("unit")
            if figure.get("normalization"):
                distance += r"/\tau"
            labels["color"] = distance + (r"\;[" + latex_name(unit) + "]" if unit else "")
        for identifier, index in equation_references(figure):
            if identifier not in subjects:
                continue
            symbol = rf"f_{{{index}}}"
            labels[f"ref:f{index}"] = symbol
            if figure["kind"] not in {"selection_tradeoff", "prediction_distance_matrix"}:
                continue
            lines = equation_lines(subjects[identifier])
            if len(lines) == 1:
                labels[f"inline:f{index}"] = symbol + r"\colon\;" + lines[0]
    keys = {tex: f"quantity-{index}" for index, tex in enumerate(dict.fromkeys(
        tex for axes in specifications.values() for tex in axes.values()))}
    images = render_math_equations([{"id": key, "latex": tex} for tex, key in keys.items()], width_px=960)
    assets = {}
    for tex, key in keys.items():
        svg = images[key]["svg"]
        width, height = svg_dimensions(svg)
        assets[tex] = {"svg": svg, "width": width, "height": height}
    return {identifier: {axis: assets[tex] for axis, tex in axes.items()}
            for identifier, axes in specifications.items() if axes}


def render_figure(figure, csv_name, csv_sha256, *, width=1000, axes=None, equation_ids=(), equation_header=0, font=None):
    svg = call_renderer({"figure": {**figure, "rows": list(figure["rows"])}, "font": glyph_atlas([figure]) if font is None else font,
        "options": {"width": width, "csv": csv_name, "sha": csv_sha256, "axisMath": axes,
                    "equationIds": equation_ids, "equationHeader": equation_header}})
    return validate_math_svg(svg, "figure-" + figure["id"])
