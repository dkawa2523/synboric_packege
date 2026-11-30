"""Readable files and optional interactive reports from saved calculation evidence."""

import base64
import csv
import gzip
import hashlib
import html
import json
import math
import re
import tempfile
from collections import defaultdict
from functools import cache
from pathlib import Path
from types import SimpleNamespace

from .publication import cached, checkpoint, publication
from .report_data import ANALYSIS_MEMBER_NAMES, REPORT_SCHEMA, build_report_view, build_statistical_view
from .report_storage import (
    EVIDENCE_DIRECTORY, EVIDENCE_GROUPS, INDEX_NAME, MEDIA_NAME, OUTPUT_LAYOUT, PAGE_FILE, REPORT_NAME, TABLE_GROUPS,
    ReportDocument, _report_inventory, figure_subjects, report_entry_limit, write_inventory, write_report_document,
)


def read_report_evidence(output, *, subjects=(), tables=(), answers=(), figures=(), attachments=()):
    """Read the saved catalog or the evidence needed for explicitly chosen items.

    Named tables return all their rows. Answer-linked tables carry the original
    row indices of the selected rows. Figures keep their saved points and model
    references. A named attachment retrieves the original saved analysis payload.
    """
    report, manifest = _open_evidence(output, selective=True)
    with report.batch_reads():
        return _read_evidence(report, manifest, subjects=subjects, tables=tables, answers=answers,
                              figures=figures, attachments=attachments)


def _open_evidence(output, *, selective=False):
    from .report_data import _check_report_version

    directory, inventory, manifest = _report_inventory(output, selective=selective)
    report = ReportDocument(directory, inventory, manifest, selective=selective)
    _check_report_version(report.identity)
    return report, manifest


def _evidence_identity(report):
    return {key: report.identity[key] for key in ("comparison_sha256", "study_sha256", "artifact_kind")
            if key in report.identity}


def _read_evidence(report, manifest, *, subjects=(), tables=(), answers=(), figures=(), attachments=()):
    from .report_data import (
        _report_source, _report_table_resolver, _resolve_plot_figure,
        _report_record_resolver, _resolve_plot_model, _resolve_report_card, _resolve_request_subject_attachment,
        _row_subject_ids, _saved_owner,
    )

    requested = dict(zip(EVIDENCE_GROUPS, (subjects, tables, answers, figures, attachments), strict=True))
    for ids in requested.values():
        if (not isinstance(ids, (list, tuple)) or any(not isinstance(identity, str) for identity in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("Evidence IDs within each group must be distinct strings")

    identity = _evidence_identity(report)
    if not any(requested.values()):
        catalog = {key: list(report.index[key]) for key in requested}
        catalog["answers"] = [{"id": identifier, "title": item["title"], "request_item": item["request_item"]}
                              for identifier, item in report.index["answers"].items()]
        return {**identity, "integrity_scope": "catalog", "catalog": catalog}
    for key, ids in requested.items():
        if unknown := [identifier for identifier in ids if identifier not in report.index[key]]:
            raise ValueError(f"Unknown saved {key} IDs: {sorted(unknown)}")

    def indexed(group, identifier, path, *, descendants=True):
        value = report.get(path, descendants=descendants)
        if not isinstance(value, dict) or value.get("id") != identifier:
            raise ValueError(f"Saved {group} identity differs from its index: {identifier}")
        return value

    def position(group, identifier):
        index = report.index[group].get(identifier)
        if type(index) is not int or index < 0:
            raise ValueError(f"Invalid saved {group} location: {identifier}")
        return index

    @cache
    def table_path(identity):
        if identity not in report.index["tables"]:
            return None
        path = report.index["tables"][identity]
        if (not isinstance(path, list) or len(path) != 4 or path[0] not in TABLE_GROUPS
                or path[2] != "tables" or any(type(path[i]) is not int or path[i] < 0 for i in (1, 3))):
            raise ValueError("Invalid saved table location: " + identity)
        return tuple(path)

    def table(identity):
        path = table_path(identity)
        return None if path is None else indexed("table", identity, path, descendants=False)

    def table_chunk(identity, block):
        return report.get((*table_path(identity), "row_storage", "chunks", block))

    def card(identity):
        return indexed("subject", identity, ("subjects", position("subjects", identity)))

    def context(reference):
        return report.get(("hypotheses", "contexts", reference))

    def source(reference):
        saved = _saved_owner(lambda i: report.get(("sources", i)), reference, "Invalid shared report source reference")
        return _report_source(saved, context)

    def display(kind, reference):
        return report.get(("equation_display", kind, reference))

    record = _report_record_resolver(lambda i: report.get(("hypotheses", "records", i)), context,
                                     lambda i: report.get(("hypotheses", "context_sha256s", i)))

    def shared(reference):
        return report.get(("shared_table_values", reference))

    def source_by_subject(identity):
        if identity in report.index["subjects"] and "source_ref" in (owner := card(identity)):
            return source(owner["source_ref"])
        return {}

    @cache
    def resolve_card(identity):
        item = _resolve_report_card(card(identity), source, record, display)
        item_source = item.get("source") or {}
        if item_source.get("source_complexity_budget_ref"):
            item_source["source_complexity_budget"] = _source_budget(item_source, source_by_subject)
        return item

    resolve_table = _report_table_resolver(shared, source, table_chunk=table_chunk)

    @cache
    def checked_table(identifier, indices=None):
        value = table(identifier)
        if value is None:
            raise ValueError("Missing saved scientific table: " + identifier)
        return resolve_table(value, indices)

    resolved_subjects = {identifier: resolve_card(identifier) for identifier in subjects}
    def include_subject(identifier):
        resolved_subjects.setdefault(identifier, resolve_card(identifier))
        return resolved_subjects[identifier]

    @cache
    def model(identifier):
        if not isinstance(identifier, str):
            raise ValueError("Invalid saved figure model reference")
        value = report.get(("plots", "models", identifier))
        return _resolve_plot_model(value, include_subject)

    selected_figures = dict.fromkeys(figures)
    resolved_answers, required_rows = {}, {}
    condition_subjects, related_sources = defaultdict(set), {}
    for identifier in answers:
        location = report.index["answers"][identifier]
        path = location.get("path") if isinstance(location, dict) else None
        if not isinstance(path, list) or len(path) != 2 or any(type(step) is not int or step < 0 for step in path):
            raise ValueError("Invalid saved answer location: " + identifier)
        item = indexed("answer", identifier, ("sections", path[0], "answer_items", path[1]))
        if any(location.get(key) != item[key] for key in ("title", "request_item")):
            raise ValueError("Saved answer description differs from its index: " + identifier)
        scope = set(item["subject_ids"]) | set(item.get("comparison_subject_ids", ())) | set(item["target_subject_ids"])
        if any(identifier not in report.index["subjects"] for identifier in scope):
            raise ValueError("Saved answer references a missing subject: " + identifier)
        for linked in (*item["answer_refs"], *item["detail_refs"]):
            key, indices = linked["table_id"], linked["row_indices"]
            rows = checked_table(key, tuple(indices))["rows"]
            required_rows.setdefault(key, set()).update(indices)
            for row in rows:
                scope.update(_row_subject_ids(row, report.index["subjects"]))
        for identifier_in_scope in sorted(scope, key=report.index["subjects"].__getitem__):
            include_subject(identifier_in_scope)
        for key in item["condition_table_ids"]:
            condition_subjects[key].update(scope)
        selected_figures.update(dict.fromkeys(item["figure_ids"]))
        resolved_answers[identifier] = item
        for evidence_id in item["evidence_ids"]:
            index = position("attachments", evidence_id)
            metadata = report.get(("attachments", index), descendants=False)
            if metadata["id"] != evidence_id:
                raise ValueError("Saved answer source differs from its index: " + evidence_id)
            related_sources[evidence_id] = {key: val for key, val in metadata.items() if key != "result"}

    resolved_figures = {}
    for identifier in selected_figures:
        saved = indexed("figure", identifier, ("plots", "figures", position("figures", identifier)))
        for subject_id in figure_subjects(saved):
            subject = include_subject(subject_id)
            if origin := subject.get("figure_origin"):
                include_subject(origin["subject_id"])
        resolved_figures[identifier] = _resolve_plot_figure(saved, model, lambda tid: checked_table(tid)["rows"], shared,
            lambda tid, indices: checked_table(tid, tuple(indices))["rows"])
    for key, scope in condition_subjects.items():
        selected = required_rows.setdefault(key, set())
        for index, row in enumerate(checked_table(key)["rows"]):
            involved = set(_row_subject_ids(row, report.index["subjects"]))
            if not involved or involved & scope:
                selected.add(index)

    resolved_tables = {identifier: checked_table(identifier) for identifier in tables}
    for key, indices in required_rows.items():
        if key not in resolved_tables:
            ordered = sorted(indices)
            resolved_tables[key] = {**checked_table(key, tuple(ordered)), "row_indices": ordered}
    resolved_attachments = {}
    for identifier in attachments:
        saved = indexed("attachment", identifier, ("attachments", position("attachments", identifier)))
        resolved_attachments[identifier] = _resolve_request_subject_attachment(saved, record)
    figure_context = {}
    if resolved_figures:
        figure_context["context"] = report.get(("context",)) if "context" in report.fields else {}
        group_ids = {figure.get("method_group_id") for figure in resolved_figures.values()} - {None}
        if group_ids:
            figure_context["method_groups"] = report.method_context(group_ids)
    execution = _report_execution(report.directory, manifest, report, resolved_subjects, resolved_answers)
    return {**identity, "integrity_scope": "selected_evidence", "subjects": resolved_subjects, "tables": resolved_tables,
            "answers": resolved_answers, "figures": resolved_figures, "answer_sources": related_sources,
            "attachments": resolved_attachments, "execution": execution, **figure_context}


def list_subject_figures(output, subject):
    """Find the saved figures for one exact subject without reading their observations."""
    report, _ = _open_evidence(output, selective=True)
    with report.batch_reads():
        descriptions = []
        for identifier in report.subject_figures(subject):
            position = report.index["figures"].get(identifier)
            if type(position) is not int or position < 0:
                raise ValueError("Invalid saved figure location")
            figure = report.get(("plots", "figures", position), descendants=False)
            subjects = figure_subjects(figure)
            if figure["id"] != identifier or subject not in subjects:
                raise ValueError("Saved subject figure catalog differs from its figure")
            descriptions.append({**{field: figure[field] for field in
                ("id", "title", "kind", "collection", "partition", "method_group_id") if field in figure},
                "subject_ids": subjects})
        return {**_evidence_identity(report), "subject_id": subject,
                "integrity_scope": "subject_figure_catalog", "figures": descriptions}


def export_figure_evidence(output, *, output_dir, figures=(), all_figures=False):
    """Write standalone saved row tables and complete equation/condition notes for named figures."""
    from .publication import publish_new

    report, manifest = _open_evidence(output, selective=not all_figures)
    directory = Path(output_dir).absolute()
    if directory.exists() or directory.is_symlink():
        raise ValueError("Figure evidence output already exists; choose a new directory")
    if directory.resolve().is_relative_to(report.directory):
        raise ValueError("Figure evidence must be written outside the frozen publication")
    if bool(figures) == bool(all_figures):
        raise ValueError("Choose named figures or all_figures")
    catalog = report.index["figures"]
    chosen = catalog if all_figures else list(figures)
    if len(set(chosen)) != len(chosen) or any(identifier not in catalog for identifier in chosen):
        raise ValueError("Choose distinct saved figure IDs from the catalog")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".figure-evidence-", dir=directory.parent) as temporary:
        staged = Path(temporary) / "figures"
        staged.mkdir()
        with report.batch_reads():
            for identifier in chosen:
                _export_one_figure(staged, identifier, report, manifest)
                report.release()
        publish_new(staged, directory)
    return directory


def _export_one_figure(staged, identifier, report, manifest):
    from .figure_output import _figure_columns, _file_id

    name = _file_id(identifier)
    evidence = _read_evidence(report, manifest, figures=[identifier])
    figure = evidence.pop("figures")[identifier]
    rows = figure.pop("rows")
    sha = _write_csv(staged / (name + ".csv"), rows, _figure_columns(rows))
    escaped = [{name: value for name, value in row.items() if isinstance(value, str) and csv_cell(value) != value}
               for row in rows]
    note = {"figure": figure,
            "original_csv_strings": {str(i): cells for i, cells in enumerate(escaped) if cells}, "rows_csv": name + ".csv", "rows_csv_sha256": sha,
            "row_count": len(rows), **evidence}
    with (staged / (name + ".txt")).open("x", encoding="utf-8") as stream:
        json.dump(note, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _report_execution(directory, manifest, report, subjects, answers):
    if manifest is None:
        return {}
    from .portable_results import _entry_limit, _execution_entry_limits, _subject_entry, _verify_entry

    members = {}
    for alias, stored in manifest["subjects"].items():
        if stored["source_id"] in subjects:
            item = _subject_entry(manifest["subjects"], alias)
            _verify_entry(directory, manifest["execution_files"], item["file"], _entry_limit(item["kind"]))
            members[alias] = item
    selected_rows = {(ref["table_id"], index) for answer in answers.values() for ref in answer["answer_refs"]
                     for index in ref["row_indices"]}
    actions = []
    if selected_rows:
        for action in report.get(("reuse", "quantity_actions")):
            ref = action["answer_ref"]
            if (ref["table_id"], ref["row_index"]) in selected_rows:
                if action.get("included_alias") is not None:
                    item = members.get(action["included_alias"])
                    if item is None or item["file"] != action["file"] or item["source_id"] != action["target_subject_id"]:
                        raise ValueError("Saved answer references a different packaged execution state")
                actions.append(action)
    result = {"subjects": members, "quantity_actions": actions}
    chosen = (manifest["execution"]["decision"] or {}).get("selected_id")
    if manifest.get("interval") and chosen in subjects:
        interval = report.get(("reuse", "interval_artifact"))
        entries = _execution_entry_limits({}, interval=True)
        if (interval["subject_id"] != chosen
                or {interval["file"], interval["prediction_file"], interval["coverage_observations_file"]} != entries.keys()):
            raise ValueError("Saved interval guide differs from its frozen subject and packaged files")
        for name, limit in entries.items():
            _verify_entry(directory, manifest["execution_files"], name, limit)
        result["interval"] = interval
    return result


def verify_report(output):
    """Check all published file bytes and the report inventory without loading every answer."""
    from .portable_results import _result_file_limits, _verify_entry

    directory, inventory, manifest = _report_inventory(output)
    report = ReportDocument(directory, inventory, manifest)
    limits = {} if manifest is None else _result_file_limits(directory, manifest, inventory)
    report.verify_packs()
    report.method_context(report.method_positions)
    report.release()
    for name in report.files:
        if name not in {REPORT_NAME, PAGE_FILE, MEDIA_NAME} and not name.startswith(EVIDENCE_DIRECTORY):
            _verify_entry(directory, report.files, name, limits.get(name, report_entry_limit(name)))
    from .figure_output import verify_diagnostic_sources
    bindings = verify_diagnostic_sources(directory, inventory, report)
    return {"integrity_scope": "complete_inventory_bytes", "files_checked": len(report.files),
            "diagnostic_bindings_checked": bindings,
            "artifact_kind": report.identity.get("artifact_kind")}


def load_report_view(
    comparison_dir,
    *,
    decision_dir=None,
    show_ids=None,
    prediction_interval=None,
    coverage=None,
    audit_dir=None,
    supplemental_comparison=None, _defer_diagnostics=False,
):
    """Read the existing evidence boundary, without loading predictor runtimes."""
    if Path(comparison_dir).is_file():
        if any(value is not None for value in (decision_dir, prediction_interval, coverage,
                                               audit_dir, supplemental_comparison)):
            raise ValueError("An analysis file keeps its frozen subjects and conditions")
        return _show_analysis(build_statistical_view(comparison_dir), show_ids)
    root = Path(comparison_dir).resolve()
    if (root / "manifest.json").is_file():
        from .data import read_json

        kind = read_json(root / "manifest.json").get("kind")
        if kind in ANALYSIS_MEMBER_NAMES:
            if any(value is not None for value in (decision_dir, prediction_interval, coverage,
                                                   audit_dir, supplemental_comparison)):
                raise ValueError("A saved analysis keeps its frozen subjects/conditions; request a new analysis to change them")
            return _show_analysis(build_statistical_view(root), show_ids)
    if (root / "result_manifest.json").is_file():
        if any(
            value is not None
            for value in (
                decision_dir,
                prediction_interval,
                coverage,
                audit_dir,
                supplemental_comparison,
            )
        ):
            raise ValueError("A detached result keeps its frozen evidence; it accepts only display options")
        from .portable_results import load_result

        received = load_result(root, load_predictors=False, _defer_diagnostics=_defer_diagnostics)
        return _show_analysis(received["view"], show_ids)
    # Presentation bundles are replayable without loading original data or runtimes.
    index_path = root / INDEX_NAME
    if index_path.is_file() or index_path.is_symlink():
        if any(value is not None for value in (decision_dir, prediction_interval,
                                               coverage, audit_dir, supplemental_comparison)):
            raise ValueError("A saved output keeps its frozen evidence; do not mix new decision/audit sources")
        from .data import digest
        from .report_data import resolve_report_view

        directory, inventory, manifest = _report_inventory(root)
        report = ReportDocument(directory, inventory, manifest)
        for name, expected in report.files.items():
            if name in {REPORT_NAME, PAGE_FILE, MEDIA_NAME} or name.startswith(EVIDENCE_DIRECTORY):
                continue  # The report reader verifies these bytes while reading the evidence.
            path = (directory / name).resolve()
            if not path.is_relative_to(directory) or not path.is_file() or digest(path) != expected:
                raise ValueError(f"Saved output artifact changed or missing: {name}")
        return _show_analysis(resolve_report_view(report.get(()), _defer_diagnostics=_defer_diagnostics), show_ids)
    return build_report_view(
        comparison_dir,
        decision_dir=decision_dir,
        show_ids=show_ids,
        prediction_interval=prediction_interval,
        coverage=coverage,
        audit_dir=audit_dir,
        supplemental_comparison=supplemental_comparison, _defer_diagnostics=_defer_diagnostics,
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
    return render_report_data(load_report_view(comparison_dir, _defer_diagnostics=True, **view_options), output=output)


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
    from .figure_output import _figure_csv_digest

    files = saved_files.get("files", {})
    source = files.get("csv", "embedded:" + figure["id"])
    sha = saved_files.get("csv_sha256") or _figure_csv_digest(figure["rows"])
    presentation = {"csv": source, "sha": sha, "row_count": len(figure["rows"]), "files": files}
    if "diagnostic_source" in saved_files:
        presentation["diagnostic_source"] = saved_files["diagnostic_source"]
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
    def parts():
        for piece in encoder.iterencode(value):
            yield piece.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")

    if identifier.startswith("saved-owner-"):
        pieces, prefix = iter(parts()), bytearray()
        for piece in pieces:
            prefix.extend(piece.encode("utf-8"))
            if len(prefix) >= 256_000:
                break
        else:
            write('<script id="' + identifier + '" type="application/json">')
            write(prefix.decode("utf-8"))
            write('</script>\n')
            return
        # Keep the compressor and Base64 writer bounded even for a large owner.
        count = len(prefix)
        with tempfile.SpooledTemporaryFile(max_size=4_000_000) as archive:
            with gzip.GzipFile(fileobj=archive, mode="wb", compresslevel=6, mtime=0) as compressed:
                compressed.write(prefix)
                for piece in pieces:
                    packet = piece.encode("utf-8")
                    count += len(packet)
                    compressed.write(packet)
            if 4 * ((archive.tell() + 2) // 3) < count:
                write('<script id="' + identifier + '" type="application/octet-stream" data-saved-encoding="gzip">')
                archive.seek(0)
                for block in iter(lambda: archive.read(3 * 65_536), b""):
                    write(base64.b64encode(block).decode("ascii"))
                write('</script>\n')
                return
    write('<script id="' + identifier + '" type="application/json">')
    for piece in parts():
        write(piece)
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
        view["shared_table_values"] = [embed(item) for item in view["shared_table_values"]]
    for field in ("audit", "analysis_comparisons"):
        if field in view:
            view[field] = embed(view[field])
    if "equation_display" in view:
        view["equation_display"] = {kind: embed(rows) for kind, rows in view["equation_display"].items()}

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
                    result[key] = {**item, "chunks": [embed(chunk) for chunk in item["chunks"]]}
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


def render_report_data(view, *, output, figure_inventory=None, axes=None, figure_font=None, packed=None):
    """Render an already materialized view without opening data/model sources."""
    if view.get("schema_version") != REPORT_SCHEMA:
        raise ValueError("Unsupported report view; generate the current saved readout")
    output = Path(output)
    if output.exists():
        raise ValueError("Report output already exists; preserve earlier readout")
    # Data cannot terminate the script element or inject markup.

    from .figure_equations import equation_references
    from .figure_render import glyph_atlas, prepare_axes, renderer_source
    from .report_data import pack_report_view

    plot_data = view["plots"]
    comparison_ids = {identifier for figure in plot_data["figures"] if figure["collection"] == "comparison"
                      for identifier, _ in equation_references(figure)}
    if packed is None:
        packed = pack_report_view(normalize_report_data(view))
    payload_view = prepare_math_view(packed, comparison_ids=comparison_ids)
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
        for key in ("file", "prediction_file", "coverage_observations_file"))
    payload_view["presentation"] = presentation
    payload_view, chunks = _html_assets(payload_view, axes)
    if figure_font is None:
        figure_font = glyph_atlas(plot_data["figures"]) if plot_data["figures"] else {}
    chunks.append(("figure-glyphs", figure_font))
    payload = _html_json(payload_view)
    template = Path(__file__).with_name("report_template.html").read_text(encoding="utf-8")
    replacements = {"@@QUESTION@@": html.escape(view["question"]), "@@DATA@@": payload,
                    "@@FIGURE_RENDERER@@": renderer_source()}
    output.parent.mkdir(parents=True, exist_ok=True)
    encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".html-", suffix=".tmp", delete=False) as stream:
        staged = Path(stream.name)
        try:
            def write(value):
                stream.write(value.encode("utf-8"))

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
    """Copy and typeset the equation display without walking the scientific evidence."""
    texts = (view.get("equation_display") or {}).get("texts", [])
    outputs = []

    def copy_card(card, fitted):
        item = dict(card)
        if output := card.get("equation_output"):
            item["equation_output"] = {**output}
            if readable := output.get("readable"):
                display = dict(readable)
                item["equation_output"]["readable"] = display
                outputs.append((display, fitted and bool(output.get("parameters_refs", output.get("parameters")))))
        if card.get("residual"):
            item["residual"] = copy_card(card["residual"], fitted)
        if card.get("members"):
            item["members"] = [copy_card(member, fitted) for member in card["members"]]
        return item

    view = {**view, "subjects": [copy_card(card, card.get("id") in comparison_ids)
                                 for card in view.get("subjects", [])]}
    items, assignments, keys_by_latex = [], [], {}
    for index, (readable, fitted) in enumerate(outputs):
        formats = ("symbolic", "approximate") if fitted else ("symbolic",)
        for kind in formats:
            key = kind + "_lines"
            refs = readable.get("display_fields", {}).get(key)
            lines = [texts[i]["value"] for i in refs] if refs is not None else readable.get(key, [])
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


def _encode_csv(stream, rows, fields):
    """Nested evidence stays JSON; blanks mean missing, never numeric zero."""
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: csv_cell(value) for key, value in row.items()})


def _write_csv(path, rows, fields):
    if saved := cached(path):
        return saved
    checksum = hashlib.sha256()
    with path.open("xb") as stream:
        def write(line):
            data = line.encode("utf-8")
            stream.write(data)
            checksum.update(data)

        _encode_csv(SimpleNamespace(write=write), rows, fields)
    return checkpoint(path, checksum.hexdigest())




def _source_budget(source, source_by_subject):
    """Resolve the saved owner or its shared presentation reference."""
    if reference := source.get("source_complexity_budget_ref"):
        owner = source_by_subject(reference)
        if "source_complexity_budget" not in owner:
            raise ValueError("Saved source-family evidence reference is missing")
        return owner["source_complexity_budget"] or {}
    return source.get("source_complexity_budget") or {}


def export_output_data(view, *, output_dir, figures=True, include_html=True):
    """Render a complete view in private and publish one new result directory."""
    if view.get("schema_version") != REPORT_SCHEMA:
        raise ValueError("Unsupported report view; generate the current saved readout")
    directory = Path(output_dir)
    with publication(directory, view, {"kind": "outputs", "figures": figures, "html": include_html}) as state:
        if state is not None:
            _write_output_data(view, output_dir=state.stage, figures=figures, include_html=include_html, resuming=True)
    return directory


def _write_equation_tables(view, equations, candidate_numbers, card_by_id, tables, file_hashes):
    """Project saved equation, coefficient, family and quantity rows."""
    identity_fields = ["candidate_id", "method", "kind", "component", "member_index", "member_id", "weight", "eligible"]
    equation_fields = list(dict.fromkeys([*identity_fields, *(key for row in equations for key in row)]))
    identified = [{**row, "candidate_number": candidate_numbers[row["candidate_id"]]} for row in equations]
    file_hashes["tables/equations.csv"] = _write_csv(tables / "equations.csv", identified, [*equation_fields, "candidate_number"])
    search_rows, seen_searches = [], set()

    def source_by_subject(identity):
        return card_by_id.get(identity, {}).get("source") or {}

    for card in view["subjects"]:
        budget = _source_budget(card.get("source") or {}, source_by_subject)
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
        file_hashes["tables/search_families.csv"] = _write_csv(tables / "search_families.csv", search_rows, list(search_rows[0]))
    parameters = [{**{key: row.get(key) for key in identity_fields}, **parameter,
                   "dimensionally_implied_unit": (row.get("coefficient_unit_inference") or {}).get("units", {}).get(parameter["name"]),
                   "unit_inference_status": (row.get("coefficient_unit_inference") or {}).get("status"),
                   "unit_inference_basis": (row.get("coefficient_unit_inference") or {}).get("basis")}
                  for row in equations for parameter in row["parameters"]]
    parameter_fields = [*identity_fields, "name", "value", "value_status", "unit", "unit_origin", "coordinate_role", "role",
                        "tied_to", "bounds", "origin", "native_value", "normalization_group", "normalization_norm", "normalization_target",
                        "referenced_in_value", "referenced_in_domain", "referenced_in_quantity", "referenced_in_feasible_set", "numeric_free",
                        "dimensionally_implied_unit", "unit_inference_status", "unit_inference_basis"]
    file_hashes["tables/parameters.csv"] = _write_csv(tables / "parameters.csv", parameters, parameter_fields)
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
        file_hashes["tables/parts.csv"] = _write_csv(tables / "parts.csv", parts,
                                                   list(dict.fromkeys(key for row in parts for key in row)))


def _write_equation_details(view, equations, templates, directory):
    """Render exact saved working/public equations and coefficient provenance."""
    from .equation_output import latex_name, template_lines

    text = [str(view["question"]), "", "Stored equations and coefficients; presentation only.",
            "All candidates are retained. Eligibility, display order and scientific adoption are distinct.",
            "Missing values remain missing. No metrics, responses, uncertainty or predictions were recomputed.", ""]
    tex = ["% LaTeX fragments require amsmath; labels are escaped text.",
           "% Equations are display only. See equations.json for exact AST, units and arithmetic semantics.",
           "% Parameters refer to working coordinates. Unknown units are not dimensionless."]
    native_states = ("native_admission", "numerical_availability", "native_state", "mathematical_state",
                     "native_fidelity", "discovery_origin", "discovery_parent", "discovery_parent_subject_id",
                     "discovery_fit", "domain_certificate")
    for row in equations:
        identity = f"{row['candidate_id']} / {row['component']}"
        if row["member_index"] is not None:
            identity += f" / member {row['member_index']} (weight={row['weight']!r})"
        text.extend([identity, f"Method: {row['method']}; eligible: {row['eligible']}; {row['display_status']}",
                     "Public: " + (row.get("public_text") or "unavailable"),
                     "Working: " + (row.get("text") or "unavailable")])
        for field in ("state_role", "prediction_available", *native_states, "native_result", "execution_view", "subject", "uncertainty_scope", "prediction_unavailable_reason", "coefficient_unit_inference", "readable_ref"):
            if row.get(field) is not None or field in native_states and field in row:
                text.append(f"{field}: " + json.dumps(row[field], ensure_ascii=False, allow_nan=False))
        tex.append(r"\[" + latex_name(identity) + r"\]")
        for field in ("state_role", "prediction_available", *native_states, "execution_view", "uncertainty_scope", "prediction_unavailable_reason"):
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
                             ("Declared domains", row.get("declared_domains")),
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
        if column.get("domain_conversion_unresolved"):
            lines.append("  宣言域の座標換算が未確定: " + column["domain_conversion_unresolved"])
        if column.get("declared_public_domain") is not None:
            lines.append("  公開入力の軸範囲 [" + str(column["unit"]) + "]: " +
                         json.dumps(column["declared_public_domain"], ensure_ascii=False))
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


def _readout_reuse_lines(view):
    """Explain how to return to the saved calculation to package an interval."""
    table_ids = {table["id"] for section in view["sections"] for table in section["tables"]}
    lines = ["この出力は読解資料です。名前付き実行ファイルを同梱したpackageではありません。",
             "prediction_availableは保存した式状態の数値実行可能性で、実行ファイルの同梱判定ではありません。",
             "対象IDはtables/subjects.csv、凍結schemaはevidenceの対象式指定で確認します。",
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
        arguments = ["prediction_interval='SAVED_INTERVAL'"]
        if decision := view.get("decision"):
            decision_source = "ASSESSED_DECISION" if decision.get("frozen_choice_sha256") else "SAVED_DECISION"
            arguments.append(f"decision_dir='{decision_source}'")
        if interval.get("heldout"):
            arguments.append("coverage='SAVED_COVERAGE.json'")
        if (view.get("audit") or {}).get("provided"):
            arguments.append("audit_dir='FINALIZED_RESULT'")
        lines.extend(["", "校正物も含む完全packageを作る場合は、送信者が次の元保存対象を指定します:",
            "元の比較と、校正の3ファイルがそろったフォルダーを使います。",
            "判断・被覆監査・Finalを引き継ぐ場合は、それぞれ表示した根拠の保存先を使います。",
            "下の大文字の保存先を実際の元保存対象へ、対象IDをtables/subjects.csvから選んで置き換えます。",
            "from ml_platform_symbolic import export_result",
            "export_result('SAVED_COMPARISON', subjects={'chosen': 'SUBJECT_ID'}, run_dir='NEW_PACKAGE',",
            "              " + ", ".join(arguments) + ")"])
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


def _write_output_data(view, *, output_dir, figures=True, include_html=True, resuming=False):
    """Publish the single materialized answer projection and its complete evidence."""
    from .data import digest, value_digest, write_json
    from .equation_output import equation_rows
    from .figure_output import write_figures
    from .report_data import pack_report_view

    directory = Path(output_dir)
    if directory.is_symlink() or directory.exists() and not directory.is_dir():
        raise ValueError("Output stage must be an owned directory")
    generated = ("tables", "metadata", "figures", "report.html", "README.txt", "equations.txt")
    if not resuming and any((directory / name).exists() or (directory / name).is_symlink() for name in generated):
        raise ValueError("Output stage already contains presentation files; preserve earlier readout")
    view = normalize_report_data(view)
    # The public writer owns an unpublished temporary directory. A portable
    # writer may already have placed its selected scientific members here.
    directory.mkdir(parents=True, exist_ok=True)
    tables, metadata = directory / "tables", directory / "metadata"
    tables.mkdir(exist_ok=resuming)
    metadata.mkdir(exist_ok=resuming)
    files = {}
    saved_report = pack_report_view(view)
    report_path = write_report_document(directory, saved_report, file_hashes=files)
    report_reference = {"artifact": REPORT_NAME, "sha256": digest(report_path)}
    files[REPORT_NAME] = report_reference["sha256"]
    equations = equation_rows(view, report_reference=report_reference)
    if not cached(metadata / "equations.json"):
        write_json(metadata / "equations.json", equations, indent=None)
        checkpoint(metadata / "equations.json")
    by_id = {subject["id"]: subject for subject in view["subjects"]}
    numbers = {subject["id"]: i for i, subject in enumerate(view["subjects"], 1)}
    _write_equation_tables(view, equations, numbers, by_id, tables, files)
    if not (cached(directory / "equations.txt") and cached(metadata / "equations.tex")):
        _write_equation_details(view, equations, {s["id"]: s.get("template") for s in view["subjects"]}, directory)
        checkpoint(directory / "equations.txt")
        checkpoint(metadata / "equations.tex")
    catalog = [{"id": subject["id"], "label": subject["label"], "display_name": subject["display_name"], "state_role": subject["state_role"], "kind": subject["kind"],
                "formula": subject.get("formula_display"), "method": subject.get("method"),
                "eligible": subject.get("eligible"), "reason": subject.get("reason"),
                "prediction_available": subject.get("prediction_available"), "conditions": subject.get("conditions"),
                "subject": subject.get("subject"), "execution_view": subject.get("execution_view"),
                "evidence_id": subject.get("evidence_id"),
                "run_status": (subject.get("source") or {}).get("status"),
                "run_wall_seconds": (subject.get("source") or {}).get("wall_seconds")} for subject in view["subjects"]]
    files["tables/subjects.csv"] = _write_csv(tables / "subjects.csv", catalog, list(catalog[0]) if catalog else ["id", "label", "kind", "formula"])
    table_inventory = []
    exported_tables = {}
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
                        row[field] = {**report_reference, "reader": "read_report_document", "path": path,
                                      "value_sha256": value_digest(row[field])}
                    rows.append(row)
            fields = list(dict.fromkeys([column["key"] for column in table["columns"]] +
                                       [key for row in rows for key in row]))
            csv_path = Path("tables", table["id"] + ".csv")
            checksum = _write_csv(directory / csv_path, rows, fields)
            files[csv_path.as_posix()] = checksum
            if rows is table["rows"]:
                exported_tables[table["id"]] = (csv_path, checksum)
            table_files = {"csv": csv_path.as_posix()}
            if table["role"] not in {"figure_rows", "diagnostic_data"}:
                text_path = Path("metadata", table["id"] + ".txt")
                if not cached(directory / text_path):
                    with (directory / text_path).open("w", encoding="utf-8", newline="\n") as text:
                        text.write(table["title"] + "\n条件: " + str(table.get("scope") or "保存した解析要求を参照") + "\n\n")
                        for row in rows:
                            for key in fields:
                                text.write(key + ": " + json.dumps(row.get(key), ensure_ascii=False, allow_nan=False) + "\n")
                            text.write("\n")
                    checkpoint(directory / text_path)
                table_files["txt"] = text_path.as_posix()
            table_inventory.append({"id": table["id"], "section": section["id"], "title": table["title"],
                                    "rows": len(table["rows"]), "columns": fields, "primary_columns": table.get("primary_columns", []),
                                    "role": table["role"], "request_ids": section.get("request_ids", []),
                                    "evidence_id": section.get("evidence_id"), "files": table_files})
    write_json(metadata / "tables.json", table_inventory)
    plot_data = view["plots"]
    axes = {}
    figure_font = None
    if include_html or figures and plot_data["figures"]:
        from .figure_render import glyph_atlas, prepare_axes

        axes = prepare_axes(plot_data["figures"], view)
        if include_html and plot_data["figures"]:
            figure_font = glyph_atlas(plot_data["figures"])
    figure_sources = {figure["id"]: exported_tables[figure["source_table"]]
                      for figure in saved_report["plots"]["figures"]
                      if "row_storage" not in figure and figure.get("source_table") in exported_tables}
    figure_inventory = write_figures(plot_data, directory, source_tables=figure_sources, observation_tables=exported_tables, file_hashes=files,
                                     display_ids=view.get("display_ids", []), images=figures, axes=axes,
                                     subjects={subject["id"]: subject for subject in view["subjects"]}, font=figure_font)
    if include_html and not cached(directory / "report.html"):
        render_report_data(view, output=directory / "report.html", figure_inventory=figure_inventory, axes=axes,
                           figure_font=figure_font, packed=saved_report)
        checkpoint(directory / "report.html")
    lines = [view["question"], "", "report.html: 今回の問い、対象式・数量、条件、答え、根拠。" if include_html else
             "HTML: この出力では省略。主回答と完全値はtables/、式と条件はequations.txtを参照。",
             "tables/: HTMLと同じ主表および全保存列。metadata/: 完全な根拠・数式・条件。",
             "保存した回答・表・図は python -m ml_platform_symbolic evidence OUTPUT で選び、照合できます。",
             "表示は探索・予測・fit・採点・採用を実行しません。式の同梱・表示と運用採用は別です。", "", "対象式:"]
    if figure_inventory:
        lines[3:3] = ["図と元表の対応はmetadata/output_index.jsonのfiguresにあります。対象式の図は evidence OUTPUT --figures-for SUBJECT_ID で一覧できます。単独で渡す図は python -m ml_platform_symbolic evidence OUTPUT --figure FIGURE_ID --output one-figure で全行と条件を書き出します。",
                      "別の式の画像発行はoutputs --showにその式のIDを指定して再出力します。" if figures else
                      "独立PNG/SVGは省略されています。図の元CSVと条件TXTを参照。"]
    lines.extend(s["display_name"] + " | " + s["state_role"] + " | " + s["id"] + " | " + str(s.get("formula_display") or s["kind"]) for s in view["subjects"])
    lines.extend(["", "問いと保存された答え:"])
    all_tables = {table["id"]: table for section in [*view["sections"], *view.get("requests", [])]
                  for table in section.get("tables", [])}
    published_tables = {table["id"]: table["files"] for table in table_inventory}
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
                lines.append("関連する元の条件: " + " | ".join([table["title"], *published_tables[identifier].values()]))
    lines.extend(["", "保存と次の利用:"])
    reuse = view.get("reuse") or {}
    if not reuse:
        lines.extend(_readout_reuse_lines(view))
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
        for item in view.get("requests", []):
            request = item["request"]
            if extension := request.get("runtime_extension"):
                lines.extend(["", "解析再実行の拡張: " + request["kind"],
                              "信頼する実装を受取側で明示登録: " + json.dumps(extension, ensure_ascii=False)])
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
        keys = ("file", "prediction_file", "coverage_observations_file")
        available = all((directory / interval_artifact[key]).is_file() for key in keys)
        lines.extend(["", ("同梱した予測区間: " if available else "元の完全packageで使う予測区間: ") + interval_artifact["file"],
                      "元の校正条件: " + json.dumps(interval_artifact.get("conditions"), ensure_ascii=False),
                      "区間の実行依存: " + json.dumps(interval_artifact.get("runtime"), ensure_ascii=False)])
        lines.append("被覆監査の観測履歴は " + interval_artifact["coverage_observations_file"]
                     + " に保存しています。校正結果・凍結式・この履歴を同じフォルダーに置きます。")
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
    lines.extend(["", "全保存表:"] + [t["id"] + " | " + t["role"] + " | " + t["title"] + " | " + str(t["rows"]) + "行 | "
                                      + " | ".join(t["files"].values()) for t in table_inventory])
    (directory / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for path in sorted(directory.rglob("*")):
        name = path.relative_to(directory).as_posix()
        if path.is_file() and name not in files and name not in {INDEX_NAME, MEDIA_NAME, "result_manifest.json"}:
            files[name] = digest(path)
    write_inventory(directory, {"layout_version": OUTPUT_LAYOUT,
        "scope": "One saved answer projection; rendering executes no scientific analysis.",
        "study_sha256": view.get("study_sha256"), "comparison_sha256": view.get("comparison_sha256"),
        "files": files, "figures": figure_inventory, "unavailable": plot_data["unavailable"], "tables": table_inventory,
        "csv_scope": "Spreadsheet formula-like strings are apostrophe-prefixed; JSON preserves exact values."},
    )
    return files



def export_outputs(comparison_dir, *, output_dir, figures=True, include_html=True, **view_options):
    """Comparison or verified detached result to text/LaTeX/tables/plot files."""
    view = load_report_view(comparison_dir, _defer_diagnostics=True, **view_options)
    return export_output_data(view, output_dir=output_dir, figures=figures, include_html=include_html)
