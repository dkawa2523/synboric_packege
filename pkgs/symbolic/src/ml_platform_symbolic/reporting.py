"""Readable files and optional interactive reports from saved calculation evidence."""

import base64
import csv
import gzip
import html
import json
import math
import re
import tempfile
from collections import defaultdict
from pathlib import Path

from .report_data import REPORT_SCHEMA, build_formula_view, build_report_view, build_statistical_view

OUTPUT_LAYOUT = 13


def load_report_view(
    comparison_dir,
    *,
    decision_dir=None,
    show_ids=None,
    prediction_interval=None,
    coverage=None,
    audit_dir=None,
    supplemental_comparison=None,
    display_units=None,
):
    """Read the existing evidence boundary, without loading predictor runtimes."""
    if Path(comparison_dir).is_file():
        if any(value is not None for value in (decision_dir, prediction_interval, coverage,
                                               audit_dir, supplemental_comparison, display_units)):
            raise ValueError("An analysis file keeps its frozen subjects and conditions")
        return _show_analysis(build_statistical_view(comparison_dir), show_ids)
    root = Path(comparison_dir).resolve()
    if (root / "manifest.json").is_file():
        from .data import read_json

        kind = read_json(root / "manifest.json").get("kind")
        if kind in {"formula_analysis", "formula_binding", "stability_result", "equation_evaluation", "finite_measurement_plan"}:
            if any(value is not None for value in (decision_dir, prediction_interval, coverage,
                                                   audit_dir, supplemental_comparison, display_units)):
                raise ValueError("A saved analysis keeps its frozen subjects/conditions; request a new analysis to change them")
            view = build_formula_view(root) if kind.startswith("formula_") else build_statistical_view(root)
            return _show_analysis(view, show_ids)
    if (Path(comparison_dir) / "result_manifest.json").is_file():
        if any(
            value is not None
            for value in (
                decision_dir,
                coverage,
                audit_dir,
                supplemental_comparison,
                display_units,
            )
        ):
            raise ValueError("A detached result keeps its frozen evidence; do not mix new decision/audit sources")
        from .portable_results import load_result

        received = load_result(root, load_predictors=False)
        if prediction_interval is not None and (received["manifest"].get("interval") != "interval"
                or Path(prediction_interval).resolve() != root / "interval"):
            raise ValueError("A detached result accepts only its owned calibrated interval; do not mix another calibration")
        return _show_analysis(received["view"], show_ids)
    # Presentation bundles are replayable without loading original data or runtimes.
    root = Path(comparison_dir).resolve()
    index_name, report_name = "metadata/output_index.json", "metadata/report.json"
    if (root / index_name).is_file():
        if any(value is not None for value in (decision_dir, prediction_interval,
                                               coverage, audit_dir, supplemental_comparison, display_units)):
            raise ValueError("A saved output keeps its frozen evidence; do not mix new decision/audit sources")
        from .data import digest, read_json

        index = read_json(root / index_name)
        if index.get("layout_version") != OUTPUT_LAYOUT or report_name not in index.get("files", {}):
            raise ValueError("Saved output index does not identify its report data")
        for name, expected in index["files"].items():
            path = (root / name).resolve()
            if not path.is_relative_to(root) or not path.is_file() or digest(path) != expected:
                raise ValueError(f"Saved output artifact changed or missing: {name}")
        report_path = root / report_name
        if report_path.stat().st_size > 100_000_000:
            raise ValueError(f"Report entry {report_path}: {report_path.stat().st_size} bytes exceeds 100000000 bytes")
        view = read_json(report_path)
        if view.get("schema_version") != REPORT_SCHEMA:
            raise ValueError("Unsupported saved report format; generate a fresh output")
        from .report_data import resolve_report_view

        view = resolve_report_view(view)
        return _show_analysis(view, show_ids)
    return build_report_view(
        comparison_dir,
        decision_dir=decision_dir,
        show_ids=show_ids,
        prediction_interval=prediction_interval,
        coverage=coverage,
        audit_dir=audit_dir,
        supplemental_comparison=supplemental_comparison,
        display_units=display_units,
    )


def _show_analysis(view, show_ids):
    if show_ids is not None:
        if (not isinstance(show_ids, (list, tuple)) or len(set(show_ids)) != len(show_ids)
                or not set(show_ids) <= {card["id"] for card in view["subjects"]}):
            raise ValueError("Display IDs must be unique frozen analysis subjects")
        view["display_ids"] = list(show_ids)
        view["display_rule"] = "Explicit display subjects only; the frozen analysis and full candidate pool are unchanged"
    return view


def render_report(comparison_dir, *, output, **view_options):
    output = Path(output)
    if output.exists():
        raise ValueError("Report output already exists; preserve earlier readout")
    return render_report_data(load_report_view(comparison_dir, **view_options), output=output)


def normalize_report_data(value, _memo=None):
    """JSON display convention only; validity/evidence remains explicitly stored."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (dict, list, tuple)):
        memo = {} if _memo is None else _memo
        if id(value) in memo:
            return memo[id(value)]
        result = {} if isinstance(value, dict) else []
        memo[id(value)] = result
        if isinstance(value, dict):
            result.update((key, normalize_report_data(item, memo)) for key, item in value.items())
        else:
            result.extend(normalize_report_data(item, memo) for item in value)
        return result
    return value


def _figure_presentation(figure, known, saved_files):
    """One saved-row index; no target/viewport SVG cross product."""
    from hashlib import sha256

    from .figure_output import _csv_bytes

    files = saved_files.get("files", {})
    source = files.get("csv", "embedded:" + figure["id"])
    sha = saved_files.get("csv_sha256") or sha256(_csv_bytes(figure["rows"])).hexdigest()
    presentation = {"csv": source, "sha": sha, "row_count": len(figure["rows"]), "files": files}
    if figure["collection"] != "request":
        return presentation

    common, by_subject, paired = [], defaultdict(list), []
    fields = ("candidate_id", "subject_id", "fit_subject_id", "left", "right",
              "left_fit_subject_id", "right_fit_subject_id", "rival", "saved_candidate_id")
    for index, row in enumerate(figure["rows"]):
        subjects = {row[key] for key in fields if isinstance(row.get(key), str) and row[key] in known}
        if not subjects and figure.get("candidate_id") in known:
            subjects.add(figure["candidate_id"])
        if all(isinstance(row.get(key), str) and row[key] in known for key in ("left", "right")):
            paired.append(index)
        if not subjects:
            common.append(index)
        for identifier in sorted(subjects):
            by_subject[identifier].append(index)
    groups = []
    for group in figure.get("comparison_groups", []):
        ids = group.get("subject_ids")
        if not isinstance(ids, list) or any(not isinstance(identifier, str) or identifier not in known for identifier in ids):
            raise ValueError("Figure comparison groups must reference saved subjects")
        groups.append(sorted(set(ids)))
    scope = figure.get("source_subject_ids")
    if scope is not None and (not isinstance(scope, list) or any(
            not isinstance(identifier, str) or identifier not in known for identifier in scope)):
        raise ValueError("Figure applicability must reference saved subjects")
    presentation["selection"] = {"common": common, "subjects": dict(by_subject), "groups": groups,
                                 "paired": paired, "scope": None if scope is None else sorted(set(scope))}
    return presentation


def _html_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _write_html_chunk(identifier, value, write, encoder):
    if identifier.startswith("saved-owner-"):
        text = _html_json(value)
        data = text.encode("utf-8")
        # Keep small owners directly readable. Compress only substantial raw
        # evidence, preserving the separate lazy JSON owners in the report.
        if len(data) >= 256_000:
            compressed = base64.b64encode(gzip.compress(data, compresslevel=6, mtime=0))
            if len(compressed) < len(data):
                write('<script id="' + identifier + '" type="application/octet-stream" data-saved-encoding="gzip">')
                write(compressed.decode("ascii"))
                write('</script>\n')
                return
        write('<script id="' + identifier + '" type="application/json">')
        write(text)
    else:
        write('<script id="' + identifier + '" type="application/json">')
        for piece in encoder.iterencode(value):
            write(piece.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))
    write('</script>\n')


def _html_assets(view, axes=None):
    """Store equation SVG and table payloads once, parsed only when requested."""
    assets, asset_index, chunks = {}, {}, []

    def register_asset(svg):
        from .math_render import validate_math_svg

        svg = validate_math_svg(svg, "shared-equation-image")
        if svg not in asset_index:
            identity = "eqi" + str(len(assets))
            asset_index[svg] = identity
            assets[identity] = svg
        return asset_index[svg]

    def embed(value):
        identifier = "saved-owner-" + str(len(chunks))
        chunks.append((identifier, value))
        return {"embedded_element": identifier}

    view = {**view, "attachments": [{**attachment,
        **({"result": embed(attachment["result"])} if "result" in attachment else {})}
        for attachment in view.get("attachments", [])]}
    if "hypotheses" in view:
        view["hypotheses"] = dict(view["hypotheses"])
    for key in ("contexts", "records"):
        owner = view.get("hypotheses") or {}
        if key in owner:
            owner[key] = [embed(item) for item in owner[key]]
    if "sources" in view:
        view["sources"] = [embed(item) for item in view["sources"]]
    if "shared_table_values" in view:
        view["shared_table_values"] = embed(view["shared_table_values"])

    memo = {}

    def visit(value):
        if isinstance(value, (dict, list)) and id(value) in memo:
            return memo[id(value)]
        if isinstance(value, dict):
            result = {}
            memo[id(value)] = result
            for key, item in value.items():
                if key in {"symbolic_svg", "approximate_svg"}:
                    result[key.removesuffix("_svg") + "_asset_ids"] = [register_asset(svg) for svg in item]
                elif key == "row_storage":
                    result[key] = {name: content for name, content in item.items() if name not in {"values", "chunks"}}
                    for field in ("values", "chunks"):
                        if field in item:
                            identity = "saved-table-" + str(len(chunks))
                            chunks.append((identity, item[field]))
                            result[key][field + "_element"] = identity
                else:
                    result[key] = visit(item)
            return result
        elif isinstance(value, list):
            result = []
            memo[id(value)] = result
            result.extend(visit(item) for item in value)
            return result
        return value

    view = visit(view)
    for figure_id, labels in (axes or {}).items():
        view["presentation"]["figures"][figure_id]["axis_math"] = {
            axis: register_asset(label["svg"]) for axis, label in labels.items()}
    from .math_render import compile_math_atlas

    assets, glyphs = compile_math_atlas(assets)
    math_elements = {}
    for identity, asset in assets.items():
        element_id = "saved-math-" + str(len(chunks))
        chunks.append((element_id, asset))
        math_elements[identity] = element_id
    view["math_assets"] = math_elements
    view["math_glyphs_element"] = "math-glyph-atlas"
    chunks.append(("math-glyph-atlas", glyphs))
    return view, chunks


def render_report_data(view, *, output, plots=None, figure_inventory=None, axes=None):
    """Render an already materialized view without opening data/model sources."""
    if view.get("schema_version") != REPORT_SCHEMA:
        raise ValueError("Unsupported report view; generate the current saved readout")
    output = Path(output)
    if output.exists():
        raise ValueError("Report output already exists; preserve earlier readout")
    # Data cannot terminate the script element or inject markup.

    from .figure_equations import equation_references
    from .figure_output import build_plot_data
    from .figure_render import glyph_atlas, prepare_axes, renderer_source
    from .report_data import pack_report_view

    plot_data = build_plot_data(view) if plots is None else plots
    comparison_ids = {identifier for figure in plot_data["figures"] if figure["collection"] == "comparison"
                      for identifier, _ in equation_references(figure)}
    payload_view = prepare_math_view(view, comparison_ids=comparison_ids)
    if axes is None:
        axes = prepare_axes(plot_data["figures"], view)
    inventory = {} if figure_inventory is None else figure_inventory
    known = {subject["id"] for subject in payload_view["subjects"]}
    presentation = {"figures": {figure["id"]: _figure_presentation(figure, known, inventory.get(figure["id"], {}))
                                for figure in plot_data["figures"]}}
    available = []
    for alias, entry in (payload_view.get("reuse") or {}).get("subjects", {}).items():
        path = (output.parent / entry["file"]).resolve()
        if path.is_relative_to(output.parent.resolve()) and path.is_file():
            available.append(alias)
    presentation["reuse_available_aliases"] = available
    interval = (payload_view.get("reuse") or {}).get("interval_artifact")
    presentation["reuse_interval_available"] = bool(interval) and all(
        (path := (output.parent / interval[key]).resolve()).is_relative_to(output.parent.resolve()) and path.is_file()
        for key in ("file", "prediction_file"))
    payload_view["presentation"] = presentation
    payload_view = pack_report_view(payload_view)
    payload_view, chunks = _html_assets(payload_view, axes)
    font = glyph_atlas(plot_data["figures"]) if plot_data["figures"] else {}
    chunks.append(("figure-glyphs", font))
    payload = _html_json(payload_view)
    template = Path(__file__).with_name("report_template.html").read_text(encoding="utf-8")
    replacements = {"@@QUESTION@@": html.escape(view["question"]), "@@DATA@@": payload,
                    "@@FIGURE_RENDERER@@": renderer_source()}
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".html-", suffix=".tmp", delete=False) as stream:
        staged = Path(stream.name)
        try:
            def write(value):
                nonlocal written
                content = value.encode("utf-8")
                written += len(content)
                if written > 100_000_000:
                    raise ValueError(f"Report entry {output}: {written} bytes exceeds 100000000 bytes")
                stream.write(content)

            for part in re.split(r"(@@(?:QUESTION|DATA|CHUNKS|FIGURE_RENDERER)@@)", template):
                if part == "@@CHUNKS@@":
                    for identifier, value in chunks:
                        _write_html_chunk(identifier, value, write, encoder)
                else:
                    write(replacements.get(part, part))
        except BaseException:
            stream.close()
            staged.unlink(missing_ok=True)
            raise
    staged.replace(output)
    return output


def prepare_math_view(view, *, comparison_ids=()):
    """Typeset saved equations only; the returned view is independent of the source."""
    view = normalize_report_data(view)
    outputs = []
    for card in view.get("subjects", []):
        fitted = card.get("id") in comparison_ids
        outputs.append((card.get("equation_output"), fitted))
        outputs.append(((card.get("residual") or {}).get("equation_output"), fitted))
        outputs.extend((member.get("equation_output"), fitted) for member in card.get("members", []))
    items, assignments, keys_by_latex = [], [], {}
    for index, (output, fitted) in enumerate(outputs):
        readable = (output or {}).get("readable")
        if not readable:
            continue
        formats = ("symbolic", "approximate") if fitted and output.get("parameters") else ("symbolic",)
        for kind in formats:
            lines = readable.get(kind + "_lines", [])
            field = kind + "_svg"
            if field in readable:
                from .math_render import validate_math_svg

                saved = readable[field]
                if not isinstance(saved, list) or len(saved) != len(lines):
                    raise ValueError("Saved equation SVG lines differ from the complete display equation")
                readable[field] = [
                    validate_math_svg(svg, f"saved-{index}-{kind}-{line}") for line, svg in enumerate(saved)]
                continue
            keys = []
            for latex in lines:
                if latex not in keys_by_latex:
                    key = f"equation-{len(items)}"
                    keys_by_latex[latex] = key
                    items.append({"id": key, "latex": latex})
                keys.append(keys_by_latex[latex])
            if keys:
                assignments.append((readable, field, keys))
    if items:
        from .math_render import render_math_equations

        rendered = render_math_equations(items, width_px=960)
        for readable, field, keys in assignments:
            readable[field] = [rendered[key]["svg"] for key in keys]
            readable["renderer"] = rendered[keys[0]]["renderer"]
    return view


def csv_cell(value):
    """Spreadsheet-safe display cell; exact original values stay in JSON."""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    if isinstance(value, str) and (value.startswith(("\t", "\r", "\n")) or
                                   value.lstrip().startswith(("=", "+", "-", "@"))):
        return "'" + value
    return value


def _write_csv(path, rows, fields):
    """Nested evidence stays JSON; blanks mean missing, never numeric zero."""
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_cell(value) for key, value in row.items()})




def _source_budget(card, cards):
    """Resolve the saved owner or its shared presentation reference."""
    source = card.get("source") or {}
    if reference := source.get("source_complexity_budget_ref"):
        owner = cards.get(reference)
        if owner is None or "source_complexity_budget" not in (owner.get("source") or {}):
            raise ValueError("Saved source-family evidence reference is missing")
        return owner["source"]["source_complexity_budget"] or {}
    return source.get("source_complexity_budget") or {}


def export_output_data(view, *, output_dir, figures=True, include_html=True):
    """Publish views beside an existing calculation, without changing its evidence.

    A calculation-only directory is allowed. Existing presentation files are never
    overwritten. All rendering finishes first; failed publication rolls back only
    the newly published files, leaving calculation records untouched.
    """
    if view.get("schema_version") != REPORT_SCHEMA:
        raise ValueError("Unsupported report view; generate the current saved readout")
    directory = Path(output_dir)
    def check_destination():
        if directory.exists() and (not directory.is_dir() or directory.is_symlink() or
                                   any(p.name not in {"calculation", "comparisons"} or
                                       not p.is_dir() or p.is_symlink() for p in directory.iterdir())):
            raise ValueError("Output directory already exists with result files; preserve earlier readout")
    check_destination()
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".result-", dir=directory.parent) as temporary:
        staged = Path(temporary) / "result"
        _write_output_data(view, output_dir=staged, figures=figures, include_html=include_html,
                           readout_directory=directory)
        check_destination()
        if not directory.exists():
            staged.rename(directory)
        else:
            published = []
            try:
                for path in staged.iterdir():
                    target = directory / path.name
                    if target.exists():
                        raise ValueError("Output file already exists; preserve earlier readout")
                    path.rename(target)
                    published.append(target)
            except BaseException:
                for path in reversed(published):
                    path.rename(staged / path.name)
                raise
    return directory


def _write_equation_tables(view, equations, candidate_numbers, card_by_id, tables):
    """Project saved equation, coefficient, family and quantity rows."""
    identity_fields = ["candidate_id", "method", "kind", "component", "member_index", "member_id", "weight", "eligible"]
    equation_fields = list(dict.fromkeys([*identity_fields, *(key for row in equations for key in row)]))
    _write_csv(tables / "equations.csv", [{**row, "candidate_number": candidate_numbers[row["candidate_id"]]} for row in equations], [*equation_fields, "candidate_number"])
    search_rows, seen_searches = [], set()
    for card in view["subjects"]:
        budget = _source_budget(card, card_by_id)
        key = (card.get("method"), card.get("seed"), json.dumps(budget, sort_keys=True))
        if key in seen_searches:
            continue
        seen_searches.add(key)
        for index, family in enumerate(budget.get("families", [])):
            search_rows.append({"source_candidate_id": card["id"], "method": card.get("method"),
                                "seed": card.get("seed"), "family_index": index,
                                "max_source_nodes": budget.get("max_nodes"),
                                "source_nodes": family.get("nodes") if family.get("node_count_kind") == "expanded_source_ast" else None,
                                "recorded_gate_value": family.get("nodes") if "node_count_kind" not in family else None,
                                "exclusion_reason": family.get("exclusion_reason"),
                                "slot_nodes": family.get("slot_nodes"), "slot_max_nodes": family.get("slot_max_nodes"),
                                "disallowed_slot_operators": family.get("disallowed_slot_operators"),
                                "included_before_fit": family.get("included"),
                                "origin": family.get("origin"), "degrees": family.get("degrees"),
                                "parameters": family.get("parameters"),
                                "declared_functions": [budget.get("function_aliases", {}).get(name, name)
                                                       for name in (family.get("parameters") or {}).get("function_names", [])],
                                "fit_status": family.get("fit_status", "not_recorded"),
                                "native_training_loss": family.get("native_training_loss"),
                                "native_internal_validation_loss": family.get("native_internal_validation_loss"),
                                "native_evaluations": family.get("native_evaluations")})
    if search_rows:
        _write_csv(tables / "search_families.csv", search_rows, list(search_rows[0]))
    parameters = [{**{key: row.get(key) for key in identity_fields}, **parameter,
                   "dimensionally_implied_unit": (row.get("coefficient_unit_inference") or {}).get("units", {}).get(parameter["name"]),
                   "unit_inference_status": (row.get("coefficient_unit_inference") or {}).get("status"),
                   "unit_inference_basis": (row.get("coefficient_unit_inference") or {}).get("basis")}
                  for row in equations for parameter in row["parameters"]]
    _write_csv(tables / "parameters.csv", parameters,
               [*identity_fields, "name", "value", "value_status", "unit", "unit_origin", "coordinate_role", "role",
                "tied_to", "bounds", "origin", "native_value", "normalization_group", "normalization_norm", "normalization_target",
                "referenced_in_value", "referenced_in_domain", "referenced_in_quantity", "referenced_in_feasible_set", "numeric_free",
                "dimensionally_implied_unit", "unit_inference_status", "unit_inference_basis"])
    parts = []
    for row in equations:
        readable = row.get("readable") or {}
        if reference := row.get("readable_ref"):
            readable = view
            for step in reference["view_path"]:
                readable = readable[step]
        parts.extend({"candidate_id": row["candidate_id"], "component": row["component"], "member_index": row["member_index"], **part}
                     for part in readable.get("parts", []))
    if parts:
        _write_csv(tables / "parts.csv", parts, list(dict.fromkeys(key for row in parts for key in row)))
    return parameters


def _write_equation_details(view, equations, templates, directory):
    """Render exact saved working/public equations and coefficient provenance."""
    from .equation_output import latex_name, template_lines

    text = [str(view["question"]), "", "Stored equations and coefficients; presentation only.",
            "All candidates are retained. Eligibility, display order and scientific adoption are distinct.",
            "Missing values remain missing. No metrics, responses, uncertainty or predictions were recomputed.", ""]
    tex = ["% LaTeX fragments require amsmath; labels are escaped text.",
           "% Equations are display only. See equations.json for exact AST, units and arithmetic semantics.",
           "% Parameters refer to working coordinates. Unknown units are not dimensionless."]
    native_states = ("native_admission", "numerical_availability", "native_state", "mathematical_state")
    for row in equations:
        identity = f"{row['candidate_id']} / {row['component']}"
        if row["member_index"] is not None:
            identity += f" / member {row['member_index']} (weight={row['weight']!r})"
        text.extend([identity, f"Method: {row['method']}; eligible: {row['eligible']}; {row['display_status']}",
                     "Public: " + (row.get("public_text") or "unavailable"),
                     "Working: " + (row.get("text") or "unavailable")])
        for field in ("state_role", "prediction_available", *native_states, "native_result", "execution_view", "subject", "uncertainty_scope", "branch", "prediction_unavailable_reason", "coefficient_unit_inference", "readable_ref"):
            if row.get(field) is not None or field in native_states and field in row:
                text.append(f"{field}: " + json.dumps(row[field], ensure_ascii=False, allow_nan=False))
        tex.append(r"\[" + latex_name(identity) + r"\]")
        for field in ("state_role", "prediction_available", *native_states, "execution_view", "uncertainty_scope", "branch", "prediction_unavailable_reason"):
            if row.get(field) is not None or field in native_states and field in row:
                tex.append(r"\noindent " + latex_name(field + ": " + json.dumps(row[field], ensure_ascii=False)) + r"\par")
        for coordinate in ("public_latex", "latex"):
            if row.get(coordinate):
                tex.append(r"\[" + row[coordinate] + r"\]")
        for coordinates, field in (("public", "public_domain_conditions"), ("working", "domain_conditions")):
            if row.get(field):
                line = coordinates + " domain guards: " + "; ".join(row[field])
                text.append(line)
                tex.append(r"\noindent " + latex_name(line) + r"\par")
            elif coordinates == "public" and not row.get("public_text"):
                line = ("Public-coordinate equation/guards unavailable; use the saved working equation, input map and conditions."
                        if row.get("text") else "No public or working equation is available for this component; no executable equation is implied.")
                text.append(line)
                tex.append(r"\noindent " + latex_name(line) + r"\par")
        for title, value in (("Stored coefficient declarations", (row.get("equation") or {}).get("parameters")),
                             ("Saved subject conditions", row.get("subject_conditions"))):
            if value:
                line = title + ": " + json.dumps(value, ensure_ascii=False, allow_nan=False)
                text.append(line)
                tex.append(r"\noindent " + latex_name(line) + r"\par")
        if not row.get("latex"):
            tex.append(r"\[" + latex_name(row["display_status"]) + r"\]")
        for parameter in row["parameters"]:
            line = (f"  {parameter['name']} = {parameter['value']!r}; unit={parameter.get('unit') or 'unknown'}; "
                    f"role={parameter.get('role')}; tied_to={parameter.get('tied_to')}; "
                    f"bounds={parameter.get('bounds')}; origin={parameter.get('origin')}")
            for field in ("native_value", "normalization_group", "normalization_norm", "normalization_target"):
                if field in parameter:
                    line += f"; {field}={parameter[field]!r}"
            text.append(line)
            tex.append(r"\[" + latex_name(line.strip()) + r"\]")
        text.extend(template_lines(templates.get(row["candidate_id"])))
        text.extend([*row["semantic_notes"], ""])
        tex.extend(r"\noindent " + latex_name(note) + r"\par" for note in row["semantic_notes"])
    (directory / "equations.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    (directory / "metadata" / "equations.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")




def _operation_lines(operation, subject):
    """Read the same saved operation guide as HTML; never infer its capability."""
    lines = ["", "操作: " + operation["title"]]
    output = ((subject.get("residual") or {}).get("equation_output") if operation["id"] == "relation_residual" else
              subject.get("equation_output")) or {}
    expression = output.get("public_text") or output.get("text")
    if expression:
        lines.append("この操作の式: " + expression)
    else:
        lines.append("この操作の対象: " + subject["display_name"] + " / " + subject["kind"] +
                     " / 保存した実行view " + json.dumps(subject.get("execution_view"), ensure_ascii=False))
    if subject["kind"] == "ensemble":
        for member in subject.get("members", []):
            output = member.get("equation_output") or {}
            lines.append("  member " + str(member["index"]) + " / 保存重み " + str(member.get("weight")) + ": " +
                         str(output.get("public_text") or output.get("text") or "portable式は保存されていません"))
            guards = output.get("public_domain_conditions") or output.get("domain_conditions") or []
            lines.append("  member固有guard [" + ("public" if output.get("public_domain_conditions") else "working") + "]: " +
                         ("; ".join(guards) if guards else "保存したportable式の追加guardなし" if output else "元の実行物で確認が必要"))
        lines.append("memberを単一の式へ簡約せず、保存した実行viewと各memberの有効性を使います。重み0からguard無視を推論しません。")
    for column in operation["required_columns"]:
        unit = " [" + str(column["unit"]) + "]" if column.get("unit") is not None else ""
        lines.append("必要列: " + column["column"] + unit + " / " + column["role"])
        if column.get("declared_working_domain") is not None:
            lines.append("  元の宣言域 [" + str(column["working_unit"]) + "; " + column["domain_coordinates"] + "]: " +
                         json.dumps(column["declared_working_domain"], ensure_ascii=False))
    if operation["input_kind"] == "csv":
        lines.append("ID: " + operation["identifier"]["meaning"])
    if operation.get("csv_example"):
        lines.extend([operation["input_meaning"], "CSV書式:", operation["csv_example"].rstrip()])
    else:
        lines.append(operation["input_meaning"])
    if operation.get("missing_parameters"):
        lines.append("明示bindが必要な係数: " + ", ".join(operation["missing_parameters"]))
    lines.extend(["演算guard [" + operation["guard_coordinates"] + "]: " + operation["guard_summary"],
                  operation["domain_meaning"], operation["selection_meaning"],
                  "無効時: " + operation["invalid_meaning"],
                  "出力の量: " + operation["output_meaning"], operation["support_meaning"]])
    for title, field in (("フォルダー一式からの手順:", "next_action"),
                         ("個別ファイルからの手順:", "file_next_action")):
        if operation.get(field):
            lines.extend([title, operation[field]])
    return lines


def _readout_reuse_lines(view, directory):
    """Explain readout-only reuse from saved subjects and verified local artifacts."""
    from .data import digest

    table_ids = {table["id"] for section in view["sections"] for table in section["tables"]}
    lines = ["この出力は読解資料です。名前付き実行ファイルを同梱したpackageではありません。",
             "prediction_availableは保存した式状態の数値実行可能性で、実行ファイルの同梱判定ではありません。",
             "対象IDはtables/subjects.csv、完全な凍結schemaはmetadata/report.jsonで確認します。",
             "点値の入力に観測targetは不要です。陰関係の残差はtargetも必要で、未値式は明示bindが必要です。",
             "新入力の有限実行と、元観測の精度・用途支持を区別してください。"]
    if "subject_inputs" in table_ids:
        lines.append("元problemの公開入力・操作別の入力roleと単位: tables/subject_inputs.csv。native_resultの列は実行用入力ではありません。")
    if any(subject["kind"] == "native_result" for subject in view["subjects"]):
        lines.append("native_resultは非可搬の実行記録です。packageへ保存して読み返せますが、予測や再計算の実行物にはなりません。")
    if "subject_conditions" in table_ids:
        lines.append("元guardと係数条件: tables/subject_conditions.csv")
    interval = view.get("interval")
    if interval:
        decision = view.get("decision") or {}
        interval_path = decision.get("interval_path")
        if isinstance(interval_path, str):
            artifact = Path(interval_path).resolve()
            root = directory.resolve()
            interval_file = artifact / "interval.json"
            if (artifact.is_relative_to(root) and interval_file.is_file()
                    and (artifact / "prediction.json").is_file()
                    and digest(interval_file) == interval.get("artifact_sha256")):
                relative = artifact.relative_to(root).as_posix()
                inputs = [row for section in view["sections"] for table in section["tables"]
                          if table["id"] == "subject_inputs" for row in table["rows"]]
                units = {row["column"]: row["public_unit"] for row in inputs
                         if row["subject_id"] == interval["candidate_id"]}
                lines.extend(["", "この出力内に実在する、表示した校正と同じ利用物: " + relative,
                    "読み込む単位はinterval.jsonとprediction.jsonのあるdirectory全体です。2fileを一組で保持します。",
                    "公開入力と実単位: " + json.dumps(units, ensure_ascii=False),
                    "このREADMEのあるdirectoryを作業場所にし、新CSVと未作成の保存先を指定する例:",
                    "from ml_platform_symbolic import predict_csv",
                    "predict_csv(" + repr(relative) + ", 'new-input.csv', interval=True, units=" + repr(units)
                    + ", output_unit=" + repr(view.get("unit")) + ", run_dir='new-interval-predictions')",
                    "新結果のREADME.txt・inputs.csv・predictions.csv・prediction_info.jsonを一組で渡します。",
                    "この計算は元校正を保持した新入力の実行で、新観測の被覆監査ではありません。"])
        decision_name = "ASSESSED_DECISION" if decision.get("interval_sha256") else "SAVED_DECISION"
        arguments = ["              decision_dir=" + repr(decision_name), "prediction_interval='SAVED_INTERVAL'"]
        if interval.get("heldout"):
            arguments.append("coverage='SAVED_COVERAGE.json'")
        if (view.get("audit") or {}).get("provided"):
            arguments.append("audit_dir='FINALIZED_RESULT'")
        lines.extend(["", "校正物も含む完全packageを作る場合は、送信者が次の元保存対象を指定します:",
            "元比較directory、表示した判断に対応するdecision directory、同じinterval directoryの2file。",
            "被覆監査とFinalも引き継ぐ場合は、対応するcoverage JSONとfinalized result directoryも必要です。",
            "下の大文字の保存先を実際の元保存対象へ、対象IDをtables/subjects.csvから選んで置き換えます。",
            "from ml_platform_symbolic import export_result",
            "export_result('SAVED_COMPARISON', subjects={'chosen': 'SUBJECT_ID'}, run_dir='NEW_PACKAGE',",
            ", ".join(arguments) + ")",
            "校正済み判断に別校正を混ぜたり、読む資料だけから校正2fileを再構成したりしません。"])
    else:
        lines.extend(["", "保存した対象をpackageとして渡す操作（native実行記録は読取のみ。このREADMEのあるdirectoryを作業場所にする）:",
            "SUBJECT_IDをtables/subjects.csvの対象IDへ置き換え、subjectsに受取名と対象を明示します。",
            "from ml_platform_symbolic import export_result",
            "export_result('.', subjects={'chosen': 'SUBJECT_ID'}, run_dir='../received-result')",
            "元入力はこの読解directory全体です。metadata/と全保存表を保ち、HTMLだけを入力にしません。",
            "新packageのREADME.txtに、実際に同梱したファイル・必要な依存と対象別の手順が出ます。native実行記録は読取手順のみで、利用可能な式には入力例と実行操作が付きます。",
            "未値式や予測枝のない関係を点予測器に変換せず、同梱を採用とも扱いません。"])
    return lines


def _primary_table_lines(table, row_indices, shown_conditions):
    """Read the same primary rows and required conditions as the HTML answer."""
    labels = {column["key"]: column["label"] for column in table["columns"]}
    keys = table["primary_columns"] or list(labels)
    rows = [table["rows"][index] for index in row_indices]
    lines = [table["title"]]
    if "condition_summary" not in keys:
        for value in dict.fromkeys(row["condition_summary"] for row in rows if row.get("condition_summary")):
            if value not in shown_conditions:
                lines.append("必要条件: " + value)
                shown_conditions.add(value)
    for row in rows:
        lines.append("; ".join(labels.get(key, key) + ": " + json.dumps(row.get(key), ensure_ascii=False, allow_nan=False)
                               for key in keys))
    if table.get("scope"):
        lines.append("対象範囲: " + table["scope"])
    return lines


def _write_output_data(view, *, output_dir, figures=True, include_html=True, readout_directory=None):
    """Publish the single materialized answer projection and its complete evidence."""
    from .data import digest, value_digest, write_json
    from .equation_output import equation_rows
    from .figure_output import build_plot_data, write_figures
    from .report_data import pack_report_view

    directory = Path(output_dir)
    if directory.is_symlink() or directory.exists() and not directory.is_dir():
        raise ValueError("Output stage must be an owned directory")
    generated = ("tables", "metadata", "figures", "report.html", "README.txt", "equations.txt")
    if any((directory / name).exists() or (directory / name).is_symlink() for name in generated):
        raise ValueError("Output stage already contains presentation files; preserve earlier readout")
    view = normalize_report_data(view)
    # The public writer owns an unpublished temporary directory. A portable
    # writer may already have placed its selected scientific members here.
    directory.mkdir(parents=True, exist_ok=True)
    tables, metadata = directory / "tables", directory / "metadata"
    tables.mkdir()
    metadata.mkdir()
    saved_report = pack_report_view(view)
    write_json(metadata / "report.json", saved_report, indent=None, max_bytes=100_000_000)
    report_reference = {"artifact": "metadata/report.json", "sha256": digest(metadata / "report.json")}
    write_json(metadata / "analysis_evidence.json", view["attachments"], indent=None)
    (metadata / "analysis_evidence.txt").write_text(json.dumps(view["attachments"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    equations = equation_rows(view, report_reference=report_reference)
    write_json(metadata / "equations.json", equations, indent=None)
    by_id = {subject["id"]: subject for subject in view["subjects"]}
    numbers = {subject["id"]: i for i, subject in enumerate(view["subjects"], 1)}
    _write_equation_tables(view, equations, numbers, by_id, tables)
    _write_equation_details(view, equations, {s["id"]: s.get("template") for s in view["subjects"]}, directory)
    catalog = [{"id": subject["id"], "label": subject["label"], "display_name": subject["display_name"], "state_role": subject["state_role"], "kind": subject["kind"],
                "formula": subject.get("formula_display"), "method": subject.get("method"),
                "eligible": subject.get("eligible"), "reason": subject.get("reason"),
                "prediction_available": subject.get("prediction_available"), "conditions": subject.get("conditions"),
                "subject": subject.get("subject"), "execution_view": subject.get("execution_view"),
                "evidence_id": subject.get("evidence_id"),
                "run_status": (subject.get("source") or {}).get("status"),
                "run_wall_seconds": (subject.get("source") or {}).get("wall_seconds")} for subject in view["subjects"]]
    _write_csv(tables / "subjects.csv", catalog, list(catalog[0]) if catalog else ["id", "label", "kind", "formula"])
    table_inventory = []
    exported_table_rows = {}
    for section in [*view["sections"], *[{"id": request["id"], "tables": request.get("tables", [])} for request in view.get("requests", [])]]:
        for table in section["tables"]:
            rows = table["rows"]
            if table["id"] == "execution_states":
                subjects = {card["id"]: card for card in saved_report["subjects"]}
                rows = []
                for original in table["rows"]:
                    row = dict(original)
                    source_index = subjects[row["subject_id"]]["source_ref"]
                    source = saved_report["sources"][source_index]
                    for field in ("rejected_exports", "profile_evidence", "source_complexity_budget"):
                        if field not in row:
                            continue
                        path = ["sources", source_index, field]
                        owner = source.get(field)
                        if field == "source_complexity_budget" and "source_complexity_budget_context" in source:
                            context_index = source["source_complexity_budget_context"]
                            path = ["hypotheses", "contexts", context_index, "origin", "summary", field]
                            owner = saved_report["hypotheses"]["contexts"][context_index]["origin"]["summary"][field]
                        if value_digest(owner) != value_digest(row[field]):
                            raise ValueError("Execution evidence differs from its saved report owner")
                        row[field] = {**report_reference, "reader": "read_json", "path": path,
                                      "value_sha256": value_digest(row[field])}
                    rows.append(row)
            fields = list(dict.fromkeys([column["key"] for column in table["columns"]] +
                                       [key for row in rows for key in row]))
            _write_csv(tables / (table["id"] + ".csv"), rows, fields)
            exported_table_rows[table["id"]] = rows
            text = [table["title"], "条件: " + str(table.get("scope") or "保存した解析要求を参照"), ""]
            for row in rows:
                text.extend(key + ": " + json.dumps(row.get(key), ensure_ascii=False, allow_nan=False) for key in fields)
                text.append("")
            (metadata / (table["id"] + ".txt")).write_text("\n".join(text) + "\n", encoding="utf-8")
            table_inventory.append({"id": table["id"], "section": section["id"], "title": table["title"],
                                    "rows": len(table["rows"]), "columns": fields, "primary_columns": table.get("primary_columns", []),
                                    "role": table["role"], "request_ids": section.get("request_ids", []),
                                    "evidence_id": section.get("evidence_id")})
    write_json(metadata / "tables.json", table_inventory)
    plot_data = build_plot_data(view)
    axes = {}
    if include_html or figures and plot_data["figures"]:
        from .figure_render import prepare_axes

        axes = prepare_axes(plot_data["figures"], view)
    figure_inventory = write_figures(plot_data, directory, table_rows=exported_table_rows,
                                     display_ids=view.get("display_ids", []), images=figures, axes=axes,
                                     subjects={subject["id"]: subject for subject in view["subjects"]})
    if include_html:
        render_report_data(view, output=directory / "report.html", plots=plot_data, figure_inventory=figure_inventory,
                           axes=axes)
    lines = [view["question"], "", "report.html: 今回の問い、対象式・数量、条件、答え、根拠。" if include_html else
             "HTML: この出力では省略。主回答と完全値はtables/、式と条件はequations.txtを参照。",
             "tables/: HTMLと同じ主表および全保存列。metadata/: 完全な根拠・数式・条件。",
             "表示は探索・予測・fit・採点・採用を実行しません。式の同梱・表示と運用採用は別です。", "", "対象式:"]
    if figure_inventory:
        lines[3:3] = ["手法内と式間比較の図・元データはmetadata/output_index.jsonのfiguresを参照。",
                      "別の式の画像発行はoutputs --showにその式のIDを指定して再出力します。" if figures else
                      "独立PNG/SVGは省略されています。図の元CSVと条件TXTを参照。"]
    lines.extend(s["display_name"] + " | " + s["state_role"] + " | " + s["id"] + " | " + str(s.get("formula_display") or s["kind"]) for s in view["subjects"])
    lines.extend(["", "問いと保存された答え:"])
    all_tables = {table["id"]: table for section in [*view["sections"], *view.get("requests", [])]
                  for table in section.get("tables", [])}
    for identifier in view["reading_order"]:
        section = next(section for section in view["sections"] if section["id"] == identifier)
        for item in section["answer_items"]:
            lines.extend(["", item["title"]])
            shown_conditions = set()
            for reference in item["answer_refs"]:
                table = all_tables[reference["table_id"]]
                lines.extend(_primary_table_lines(table, reference["row_indices"], shown_conditions))
            for identifier in item["condition_table_ids"]:
                table = all_tables[identifier]
                lines.append("関連する元の条件: " + table["title"] + " | tables/" + identifier
                             + ".csv | metadata/" + identifier + ".txt")
    lines.extend(["", "保存と次の利用:"])
    reuse = view.get("reuse") or {}
    if not reuse:
        lines.extend(_readout_reuse_lines(view, Path(readout_directory) if readout_directory is not None else directory))
    elif (reuse.get("subjects") or reuse.get("interval_artifact")) and not any(
            (directory / entry["file"]).is_file() for entry in reuse.get("subjects", {}).values()) and not all(
            (directory / "interval" / name).is_file() for name in ("interval.json", "prediction.json")):
        lines.append("このdirectoryは元packageの読解再出力です。下の操作には元の完全packageが必要です。")
    runtime = reuse.get("runtime") or {}
    if runtime:
        package = runtime.get("package") or {}
        lines.extend(["", "受取側の実行環境:",
                      str(package.get("name")) + " " + str(package.get("version")),
                      str(runtime.get("installation") or ""), str(runtime.get("rendering") or ""),
                      "拡張の扱い: " + str(runtime.get("extensions") or "")])
    if reuse.get("operations"):
        lines.extend(["", "操作ごとに必要なもの:"])
        lines.extend(str(name) + ": " + str(requirement) for name, requirement in reuse["operations"].items())
    if reuse.get("quantity_actions"):
        lines.extend(["", "回答した数量と同じ式状態を使う操作:"])
        for action in reuse["quantity_actions"]:
            lines.extend(["数量: " + str(action["quantity_id"]),
                          "対象状態: " + str(action["target_subject_id"]),
                          "回答参照: " + json.dumps(action["answer_ref"], ensure_ascii=False),
                          "実行物: " + str(action["status"]) + " / " + str(action.get("included_alias") or action.get("reason") or ""),
                          str(action.get("scope") or "")])
            if action.get("include_action"):
                lines.extend(["名前付き実行物を明示して持ち出す操作:", action["include_action"]])
            if action.get("next_action"):
                lines.extend(["同じ状態で数量の点値を解析する操作:", action["next_action"]])
    interval_artifact = reuse.get("interval_artifact")
    if interval_artifact:
        available = all((directory / "interval" / name).is_file() for name in ("interval.json", "prediction.json"))
        lines.extend(["", ("同梱した予測区間: " if available else "元の完全packageで使う予測区間: ") + interval_artifact["file"],
                      "元の校正条件: " + json.dumps(interval_artifact.get("conditions"), ensure_ascii=False),
                      "区間の実行依存: " + json.dumps(interval_artifact.get("runtime"), ensure_ascii=False)])
        if interval_artifact.get("operation"):
            lines.extend(_operation_lines(interval_artifact["operation"], by_id[interval_artifact["subject_id"]]))
    for alias, entry in (view.get("reuse") or {}).get("subjects", {}).items():
        subject = by_id[entry["source_id"]]
        available = (directory / entry["file"]).is_file()
        lines.extend(["", "持出し名: " + alias + " → " + subject["display_name"] + " | " + subject["state_role"],
                      ("包内ファイル: " if available else "元の完全package内のファイル: ") + entry["file"]])
        extensions = (entry.get("runtime") or {}).get("extensions", [])
        lines.append("この対象に必要なdomain拡張: " + (", ".join(item["module"] + "@" + item["version"] for item in extensions) or "なし"))
        if not available:
            lines.append("この閲覧directoryへ実行物を複製していません。元の完全packageを別に保持してください。")
        for operation in entry.get("operations", []):
            lines.extend(_operation_lines(operation, subject))
    lines.extend(["", "全保存表:"] + [t["id"] + " | " + t["role"] + " | " + t["title"] + " | " + str(t["rows"]) + "行" for t in table_inventory])
    (directory / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    files = {path.relative_to(directory).as_posix(): digest(path) for path in sorted(directory.rglob("*")) if path.is_file()}
    write_json(metadata / "output_index.json", {"layout_version": OUTPUT_LAYOUT,
        "scope": "One saved answer projection; rendering executes no scientific analysis.",
        "study_sha256": view.get("study_sha256"), "comparison_sha256": view.get("comparison_sha256"),
        "files": files, "figures": figure_inventory, "unavailable": plot_data["unavailable"], "tables": table_inventory,
        "csv_scope": "Spreadsheet formula-like strings are apostrophe-prefixed; JSON preserves exact values."})
    return directory



def export_outputs(comparison_dir, *, output_dir, figures=True, include_html=True, **view_options):
    """Comparison or verified detached result to text/LaTeX/tables/plot files."""
    return export_output_data(load_report_view(comparison_dir, **view_options), output_dir=output_dir,
                              figures=figures, include_html=include_html)
