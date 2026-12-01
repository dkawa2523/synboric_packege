"""Read-only presentation view of stored scientific evidence.

This module formats coordinates, checks artifact identities and assembles values.
It never predicts, fits, scores or decides scientific adoption.
"""

import json
import math
from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np

from .data import digest, input_variables, model_output, observation_columns, observation_text, public_unit, read_json, value_digest
from .detail_plots import project_detail_plots
from .metrics import ERROR_METRICS, POINT_METRICS, public_prediction_metrics
from .equation_evaluation.api import _observation_context, open_study_evidence
from .equation_evaluation.numerical import public_points, source_public
from .equation_output import condition_text, equation_outputs
from .question_results import resolved_questions
from .selection import AUDIT_SCOPE, EXTERNAL_EXPOSED, EXTERNAL_HOLDOUT, load_comparison_audit, read_comparison
from .units import Unit, coherent_unit_label, output_difference, unit_policy, unit_spec

REPORT_SCHEMA = 18
ANALYSIS_MEMBER_NAMES = {
    "equation_evaluation": "result.json",
    "formula_analysis": "result.json",
    "formula_binding": "result.json",
    "stability_result": "result.json",
    "validation_result": "result.json",
    "finite_measurement_plan": "measurement_plan.json",
}


def _report_tables(view):
    return [table for owner in [*view.get("sections", []), *view.get("requests", [])]
            for table in owner.get("tables", [])]


def _storage_key(value):
    # Storage equality retains float/int/bool and signed zero. It does not
    # identify scientific subjects or simplify mathematical expressions.
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


_OUTPUT_FIELDS = {"formula": ("text",), "public_formula": ("public_text",), "parameters": ("parameters",),
                  "formula_display": ("public_display_text", "display_text"),
                  "conditions": ("public_domain_conditions", "domain_conditions")}

_EQUATION_TEXT_FIELDS = ("text", "latex", "display_text", "public_text", "public_latex", "public_display_text",
                         "domain_conditions", "public_domain_conditions", "semantic_notes")
_READABLE_TEXT_FIELDS = ("symbolic_latex", "approximate_latex", "symbolic_lines", "approximate_lines", "exact_text", "notes")
_DISPLAY_TABLES = ("parameters", "symbols", "conditions", "texts")
_CARD_RECORD_FIELDS = ("applicable_schema", "native_check", "subject", "execution_view", "coefficient_unit_inference",
                       "native_admission", "native_state", "mathematical_state", "numerical_availability",
                       "discovery_origin", "discovery_parent", "discovery_fit", "domain_certificate")


def _display_owner():
    return {"rows": {kind: [] for kind in _DISPLAY_TABLES}, "indices": {kind: {} for kind in _DISPLAY_TABLES}}


def _display_reference(owner, kind, row):
    key = _storage_key(row)
    if key not in owner["indices"][kind]:
        owner["indices"][kind][key] = len(owner["rows"][kind])
        owner["rows"][kind].append(row)
    return owner["indices"][kind][key]


def _pack_display_text(item, fields, owner, *, line_fields=()):
    result, references = dict(item), {}
    for key in fields:
        if key in item:
            references[key] = ([_display_reference(owner, "texts", {"value": line}) for line in item[key]]
                               if key in line_fields else _display_reference(owner, "texts", {"value": item[key]}))
            result.pop(key)
    if references:
        result["display_fields"] = references
    return result


def _pack_readable(readable, owner):
    result = _pack_display_text(readable, _READABLE_TEXT_FIELDS, owner, line_fields=("symbolic_lines", "approximate_lines"))
    if "symbols" in readable:
        symbols = []
        for row in readable["symbols"]:
            if row.get("kind") == "parameter":
                labels = {key: row[key] for key in ("symbol", "symbol_latex", "kind", "id") if key in row}
                parameter = {key: value for key, value in row.items() if key not in labels}
                row = {**labels, "parameter_ref": _display_reference(owner, "parameters", parameter)}
            symbols.append(_display_reference(owner, "symbols", row))
        result.pop("symbols")
        result["symbol_refs"] = symbols
    if "parts" in readable:
        result["parts"] = [{**part, **({"readable": _pack_readable(part["readable"], owner)}
                            if isinstance(part.get("readable"), dict) else {})} for part in readable["parts"]]
    return result


def _pack_display_output(output, owner):
    result = _pack_display_text(output, _EQUATION_TEXT_FIELDS, owner)
    for field, kind in (("parameters", "parameters"), ("domain_condition_rows", "conditions")):
        if field in output:
            result.pop(field)
            result[field + "_refs"] = [_display_reference(owner, kind, row) for row in output[field]]
    if isinstance(output.get("readable"), dict):
        result["readable"] = _pack_readable(output["readable"], owner)
    return result


def _display_rows(saved):
    if (not isinstance(saved, dict) or set(saved) != set(_DISPLAY_TABLES)
            or any(not isinstance(rows, list) for rows in saved.values())):
        raise ValueError("Unsupported equation display storage")
    return saved


def _saved_owner(load, reference, reason):
    if type(reference) is not int or reference < 0:
        raise ValueError(reason)
    try:
        return load(reference)
    except (IndexError, KeyError) as error:
        raise ValueError(reason) from error


def _display_row(display, kind, reference):
    reason = "Invalid equation display " + kind + " reference"
    row = _saved_owner(lambda index: display(kind, index), reference, reason)
    if not isinstance(row, dict):
        raise ValueError(reason)
    # Display sharing never aliases mutable state between two candidate views.
    def independent(value):
        if isinstance(value, dict):
            return {key: independent(item) for key, item in value.items()}
        if isinstance(value, list):
            return [independent(item) for item in value]
        return value

    return independent(row)


def _resolve_display_text(item, fields, tables, *, line_fields=()):
    result = dict(item)
    references = result.pop("display_fields", {})
    if not isinstance(references, dict) or set(references) - set(fields) or set(references) & set(result):
        raise ValueError("Invalid equation display field reference")
    for key, reference in references.items():
        if isinstance(reference, list):
            if key not in line_fields:
                raise ValueError("Invalid saved equation line references")
            lines = [_display_row(tables, "texts", index) for index in reference]
            if any(set(row) != {"value"} or not isinstance(row["value"], str) for row in lines):
                raise ValueError("Invalid saved equation display line")
            result[key] = [row["value"] for row in lines]
            continue
        row = _display_row(tables, "texts", reference)
        if set(row) != {"value"}:
            raise ValueError("Invalid equation display text owner")
        result[key] = row["value"]
    return result


def _resolve_readable(readable, tables):
    result = _resolve_display_text(readable, _READABLE_TEXT_FIELDS, tables, line_fields=("symbolic_lines", "approximate_lines"))
    if "symbol_refs" in result:
        if "symbols" in result or not isinstance(result["symbol_refs"], list):
            raise ValueError("Invalid equation symbol references")
        symbols = []
        for reference in result.pop("symbol_refs"):
            row = _display_row(tables, "symbols", reference)
            if "parameter_ref" in row:
                parameter = _display_row(tables, "parameters", row.pop("parameter_ref"))
                if set(parameter) & set(row):
                    raise ValueError("Equation symbol overrides its coefficient owner")
                row = {**parameter, **row}
            symbols.append(row)
        result["symbols"] = symbols
    if "parts" in result:
        result["parts"] = [{**part, **({"readable": _resolve_readable(part["readable"], tables)}
                            if isinstance(part.get("readable"), dict) else {})} for part in result["parts"]]
    return result


def _resolve_display_output(output, tables):
    result = _resolve_display_text(output, _EQUATION_TEXT_FIELDS, tables)
    for field, kind in (("parameters", "parameters"), ("domain_condition_rows", "conditions")):
        reference_field = field + "_refs"
        if reference_field in result:
            if field in result or not isinstance(result[reference_field], list):
                raise ValueError("Invalid equation component display references")
            result[field] = [_display_row(tables, kind, reference) for reference in result.pop(reference_field)]
    if isinstance(result.get("readable"), dict):
        result["readable"] = _resolve_readable(result["readable"], tables)
    return result


def _pack_request_subjects(attachments, hypotheses):
    """Reference an identical frozen request snapshot, never identify it by ID alone."""
    from .hypothesis_storage import unpack_hypotheses

    if hypotheses is None or not any(isinstance(item.get("result"), dict) and item["result"].get("request_subjects")
                                     for item in attachments):
        return list(attachments)
    records = unpack_hypotheses(hypotheses)
    by_id = defaultdict(list)
    for index, record in enumerate(records):
        by_id[record["id"]].append(index)
    result = []
    for attachment in attachments:
        evidence = attachment.get("result")
        requested = evidence.get("request_subjects") if isinstance(evidence, dict) else None
        if not isinstance(requested, dict):
            result.append(attachment)
            continue
        retained, references = {}, {}
        for identifier, snapshot in requested.items():
            encoded = _storage_key(snapshot)
            index = next((index for index in by_id[identifier] if _storage_key(records[index]) == encoded), None)
            if index is None:
                retained[identifier] = snapshot
            else:
                references[identifier] = {"record_index": index, "record_sha256": hypotheses["records"][index]["sha256"]}
        if references:
            saved = {key: value for key, value in evidence.items() if key != "request_subjects"}
            if retained:
                saved["request_subjects"] = retained
            result.append({**attachment, "result": saved, "request_subject_refs": references})
        else:
            result.append(attachment)
    return result


def _resolve_request_subject_attachment(attachment, record):
    if "request_subject_refs" not in attachment:
        return attachment
    references, evidence = attachment["request_subject_refs"], attachment.get("result")
    if not isinstance(references, dict) or not references or not isinstance(evidence, dict):
        raise ValueError("Invalid saved request subject references")
    requested = dict(evidence.get("request_subjects", {}))
    for identifier, reference in references.items():
        if not isinstance(reference, dict) or set(reference) != {"record_index", "record_sha256"}:
            raise ValueError("Invalid saved request subject reference")
        snapshot, checksum = _saved_owner(record, reference["record_index"], "Invalid saved request subject location")
        if identifier in requested or snapshot["id"] != identifier or reference["record_sha256"] != checksum:
            raise ValueError("Saved request subject state differs from its frozen owner")
        requested[identifier] = deepcopy(snapshot)
    return {**{key: value for key, value in attachment.items() if key != "request_subject_refs"},
            "result": {**evidence, "request_subjects": requested}}


def _report_record_resolver(records, contexts, digests):
    from .hypothesis_storage import checked_context_digest, resolve_hypothesis_entry

    @cache
    def context(index):
        reason = "Invalid report hypothesis context location"
        saved = _saved_owner(contexts, index, reason)
        expected = _saved_owner(digests, index, reason)
        return saved, checked_context_digest(saved, expected)

    @cache
    def record(index):
        saved = _saved_owner(records, index, "Invalid subject frozen record reference")
        return resolve_hypothesis_entry(saved, context)

    return record


def _pack_equation_item(item, private=None, record_index=None, equation_path=None, display=None):
    """Alias existing display fields to this item's one equation output owner."""
    result = dict(item)
    if private is not None and item.get("record_index") == record_index and "record_sha256" in item:
        fields = [key for key in _CARD_RECORD_FIELDS if key in item and key in private
                  and _storage_key(item[key]) == _storage_key(private[key])]
        if fields:
            result = {key: value for key, value in result.items() if key not in fields}
            result["record_fields"] = fields
        native = item.get("native_result") or {}
        outputs = (private.get("origin") or {}).get("summary", {}).get("native_outputs", [])
        for output_index, saved in enumerate(outputs):
            if (native.get("native_output_id") == saved.get("native_output_id")
                    and native.get("native_snapshot_sha256") == saved.get("native_snapshot_sha256")
                    and "admission" in native and _storage_key(native["admission"]) == _storage_key(saved.get("admission"))):
                result["native_result"] = {**{key: value for key, value in native.items() if key != "admission"},
                                           "admission_output_ref": output_index}
                break
    output = item.get("equation_output")
    if isinstance(output, dict):
        output, aliases = dict(output), {}
        for key, choices in _OUTPUT_FIELDS.items():
            if key not in result:
                continue
            for owner_key in choices:
                if owner_key in output and _storage_key(result[key]) == _storage_key(output[owner_key]):
                    aliases[key] = owner_key
                    result.pop(key)
                    break
        if aliases:
            result["output_fields"] = aliases
        if private is not None and equation_path is not None and "equation" in output:
            equation = private
            try:
                for key in equation_path:
                    equation = equation[key]
            except (KeyError, IndexError, TypeError):
                equation = None
            if equation is not None and _storage_key(output["equation"]) == _storage_key(equation):
                output.pop("equation")
                output["equation_record_path"] = [record_index, *equation_path]
        result["equation_output"] = _pack_display_output(output, display) if display is not None else output
    if isinstance(item.get("residual"), dict):
        result["residual"] = _pack_equation_item(item["residual"], private, record_index, ["residual"], display)
    if isinstance(item.get("members"), list):
        result["members"] = [_pack_equation_item(member, private, record_index, ["members", index, "equation"], display)
                             for index, member in enumerate(item["members"])]
    return result


def _resolve_equation_item(item, record, *, record_index=None, equation_path=None, display):
    if record_index is None:
        record_index = item.get("record_index")
        equation_path = (["formal_declaration", "equation"] if item.get("kind") == "native_result" else
                         ["predictor"] if item.get("kind") == "implicit" else ["equation"])
    result = dict(item)
    native = item.get("native_result") or {}
    owner = None
    if record_index is not None:
        owner, sha256 = record(record_index)
        if "record_index" in item and item.get("record_sha256") != sha256:
            raise ValueError("Subject frozen record state differs from its owner")
    if owner is None and ("record_fields" in item or "admission_output_ref" in native):
        raise ValueError("Subject has no frozen record owner")
    if "record_fields" in result:
        fields = result.pop("record_fields")
        if (not isinstance(fields, list) or any(key not in _CARD_RECORD_FIELDS for key in fields)
                or len(fields) != len(set(fields)) or set(fields) & set(result)):
            raise ValueError("Invalid subject frozen record field reference")
        if set(fields) - set(owner):
            raise ValueError("Subject frozen record field is missing")
        result.update({key: deepcopy(owner[key]) for key in fields})
    if "admission_output_ref" in native:
        reference = native["admission_output_ref"]
        outputs = (owner.get("origin") or {}).get("summary", {}).get("native_outputs", [])
        if ("admission" in native or type(reference) is not int or not 0 <= reference < len(outputs)
                or native.get("native_output_id") != outputs[reference].get("native_output_id")
                or native.get("native_snapshot_sha256") != outputs[reference].get("native_snapshot_sha256")
                or "admission" not in outputs[reference]):
            raise ValueError("Native admission differs from its frozen output owner")
        result["native_result"] = {**{key: value for key, value in native.items() if key != "admission_output_ref"},
                                   "admission": deepcopy(outputs[reference]["admission"])}
    output = item.get("equation_output")
    if isinstance(output, dict):
        output = _resolve_display_output(output, display)
        if "equation_record_path" in output:
            path = output.pop("equation_record_path")
            reason = "Invalid frozen equation record reference"
            if owner is None or not isinstance(path, list) or len(path) < 2 or path != [record_index, *equation_path]:
                raise ValueError(reason)
            equation = owner
            try:
                for key in path[1:]:
                    if type(key) not in (str, int):
                        raise ValueError("Invalid equation component path")
                    equation = equation[key]
            except (KeyError, IndexError, TypeError) as error:
                raise ValueError("Frozen equation component is missing") from error
            output["equation"] = equation
        result["equation_output"] = output
        aliases = result.pop("output_fields", {})
        if not isinstance(aliases, dict):
            raise ValueError("Invalid equation output field references")
        for key, owner_key in aliases.items():
            if key in result or key not in _OUTPUT_FIELDS or owner_key not in _OUTPUT_FIELDS[key] or owner_key not in output:
                raise ValueError("Invalid equation output field reference")
            result[key] = output[owner_key]
    elif "output_fields" in item:
        raise ValueError("Display fields have no equation output owner")
    if isinstance(item.get("residual"), dict):
        result["residual"] = _resolve_equation_item(item["residual"], record, record_index=record_index, equation_path=["residual"], display=display)
    if isinstance(item.get("members"), list):
        result["members"] = [_resolve_equation_item(member, record, record_index=record_index,
                             equation_path=["members", index, "equation"], display=display) for index, member in enumerate(item["members"])]
    return result


def _pack_table_rows(table):
    """Bind each independently readable row block to its table and column schema."""
    rows = table.get("rows", [])
    keys = list(dict.fromkeys(key for row in rows for key in row))
    schema_sha = value_digest({"table_id": table["id"], "keys": keys, "row_count": len(rows)})
    chunks = []
    starts = range(0, len(rows), 512)
    candidate_blocks = table.get("role") == "diagnostic_data" and "candidate_id" in keys
    if candidate_blocks:
        starts = []
        for index, row in enumerate(rows):
            if (not starts or index - starts[-1] == 1024
                    or row["candidate_id"] != rows[index - 1]["candidate_id"]):
                starts.append(index)
    for i, offset in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(rows)
        values, index, matrix = [], {}, []
        for row in rows[offset:end]:
            cells = []
            for key in keys:
                if key not in row:
                    cells.append(-1)  # absent field, distinct from a saved null
                    continue
                value = row[key]
                encoded = _storage_key(value)
                reference = index.get(encoded)
                if reference is None:
                    reference = len(values)
                    index[encoded] = reference
                    values.append(value)
                cells.append(reference)
            matrix.append(cells)
        content = {"table_id": table["id"], "schema_sha256": schema_sha,
                   "offset": offset, "count": len(matrix), "rows": matrix, "values": values}
        chunks.append({**content, "sha256": value_digest(content)})
    return {"schema_version": 2, "keys": keys, "schema_sha256": schema_sha,
            "row_count": len(rows), "chunks": chunks, **({"starts": starts} if candidate_blocks else {})}


def _share_table_values(storages):
    """Store repeated substantial values once across scientific tables."""
    positions, shared = {}, []
    encode = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode
    for storage in storages:
        for index, value in enumerate(storage["values"]):
            if not isinstance(value, (dict, list, str)):
                continue
            encoded = encode(value)
            if len(encoded.encode("utf-8")) < 64:
                # A short value costs less than storing and resolving references.
                continue
            previous = positions.get(encoded)
            if previous is None:
                positions[encoded] = storage, index
                continue
            if isinstance(previous, tuple):
                first, first_index = previous
                previous = len(shared)
                shared.append(first["values"][first_index])
                first["values"][first_index] = None
                first.setdefault("shared_values", []).append([first_index, previous])
                positions[encoded] = previous
            storage["values"][index] = None
            storage.setdefault("shared_values", []).append([index, previous])
    return shared


def _table_chunk_rows(table_id, keys, schema_sha, chunk, offset, count, shared_value, positions):
    if (not isinstance(chunk, dict)
            or set(chunk) - {"shared_values"} != {"table_id", "schema_sha256", "offset", "count", "rows", "values", "sha256"}
            or chunk["table_id"] != table_id or chunk["schema_sha256"] != schema_sha
            or type(chunk["offset"]) is not int or chunk["offset"] != offset
            or type(chunk["count"]) is not int or chunk["count"] != count
            or not isinstance(chunk["values"], list) or not isinstance(chunk["rows"], list) or len(chunk["rows"]) != count):
        raise ValueError("Scientific table chunk order/count differs: " + table_id)
    from .hypothesis_storage import _shared

    values = list(chunk["values"])
    references = chunk.get("shared_values", [])
    local_indices = set()
    if not isinstance(references, list):
        raise ValueError("Invalid shared scientific table values")
    for reference in references:
        if (not isinstance(reference, list) or len(reference) != 2
                or type(reference[0]) is not int or not 0 <= reference[0] < len(values)
                or reference[0] in local_indices or values[reference[0]] is not None):
            raise ValueError("Invalid shared scientific table value reference")
        local, owner = reference
        local_indices.add(local)
        values[local] = _saved_owner(shared_value, owner, "Invalid shared scientific table value reference")
    values = _shared(values, {})
    content = {key: value for key, value in chunk.items() if key not in {"shared_values", "sha256"}}
    if chunk["sha256"] != value_digest({**content, "values": values}):
        raise ValueError("Scientific table chunk checksum differs: " + table_id)
    rows = []
    for position in positions:
        cells = chunk["rows"][position]
        if (not isinstance(cells, list) or len(cells) != len(keys)
                or any(type(cell) is not int or not -1 <= cell < len(values) for cell in cells)):
            raise ValueError("Scientific table cell reference differs: " + table_id)
        rows.append({key: values[cell] for key, cell in zip(keys, cells, strict=True) if cell != -1})
    return rows


def _resolve_table_rows(table, shared_value, *, indices=None, read_chunk=None):
    storage = table.get("row_storage")
    if (not isinstance(storage, dict) or "rows" in table
            or set(storage) - {"starts"} != {"schema_version", "keys", "schema_sha256", "row_count", "chunks"}
            or type(storage["schema_version"]) is not int or storage["schema_version"] != 2 or type(storage["row_count"]) is not int
            or storage["row_count"] < 0 or not isinstance(storage["keys"], list)
            or any(not isinstance(key, str) for key in storage["keys"]) or len(set(storage["keys"])) != len(storage["keys"])
            or not isinstance(storage["chunks"], list)):
        raise ValueError("Unsupported scientific table row storage")
    table_id, keys, count = table["id"], storage["keys"], storage["row_count"]
    schema_sha = value_digest({"table_id": table_id, "keys": keys, "row_count": count})
    if storage["schema_sha256"] != schema_sha:
        raise ValueError("Scientific table schema checksum differs: " + table_id)
    from bisect import bisect_right

    starts = storage.get("starts", range(0, count, 512))
    if (not isinstance(starts, (list, range)) or len(starts) != len(storage["chunks"])
            or bool(starts) != bool(count) or starts and starts[0] != 0
            or any(type(i) is not int for i in starts)):
        raise ValueError("Invalid saved table block ranges: " + table_id)
    ends = [*starts[1:], count] if starts else []
    if any(not 0 < end - start <= 1024 for start, end in zip(starts, ends, strict=True)):
        raise ValueError("Invalid saved table block length: " + table_id)
    if read_chunk is None:
        read_chunk = storage["chunks"].__getitem__
    if indices is None:
        rows = []
        for block, offset in enumerate(starts):
            size = ends[block] - offset
            rows.extend(_table_chunk_rows(table_id, keys, schema_sha, read_chunk(block), offset, size, shared_value, range(size)))
        return rows
    grouped = {}
    for index in indices:
        if type(index) is not int or not 0 <= index < count:
            raise ValueError("Saved answer references an unavailable table row: " + table_id)
        block = bisect_right(starts, index) - 1
        position = index - starts[block]
        grouped.setdefault(block, []).append(position)
    saved = {}
    for block, positions in grouped.items():
        offset = starts[block]
        rows = _table_chunk_rows(table_id, keys, schema_sha, read_chunk(block), offset, ends[block] - offset,
                                 shared_value, positions)
        saved.update(zip((offset + index for index in positions), rows, strict=True))
    return [saved[index] for index in indices]


def _resolve_plot_model(model, subject):
    resolved = dict(model)
    if "subject_fields" not in resolved:
        return resolved
    card = subject(resolved["candidate_id"])
    if card is None:
        raise ValueError("Plot model references a missing subject")
    for key, path in resolved.pop("subject_fields").items():
        item = card
        for step in path:
            item = item[step]
        resolved[key] = item
    return resolved


def _resolve_plot_figure(figure, model, table_rows, shared_value, selected_rows=None, *, defer=False):
    if {"rows", "models", "row_indices"}.intersection(figure):
        raise ValueError("Unsupported normalized figure storage")
    projected = dict(figure)
    try:
        projected["models"] = [model(identifier) for identifier in projected.pop("model_ids")]
    except KeyError as error:
        raise ValueError("Figure references a missing model") from error
    if "diagnostic" in figure:
        from .diagnostic_rows import DiagnosticRows, diagnostic_row

        binding = figure["diagnostic"]
        count, start = binding["count"], binding["start"]
        if (type(count) is not int or type(start) is not int or min(start, count) < 0
                or binding["ordinate"] not in {"prediction", "residual"}):
            raise ValueError("Invalid diagnostic row range")
        observations = table_rows(binding["observations"])
        if observations is None or len(observations) != count:
            raise ValueError("Diagnostic rows differ from the saved observation set")
        if defer:
            projected["rows"] = DiagnosticRows(observations, table_rows(figure["source_table"]), binding,
                                               figure["candidate_id"], figure["partition"])
            return projected
        candidates = (selected_rows(figure["source_table"], range(start, start + count)) if selected_rows
                      else table_rows(figure["source_table"])[start:start + count])
        projected["rows"] = [diagnostic_row(o, c, binding, figure["candidate_id"], figure["partition"], i)
                             for i, (o, c) in enumerate(zip(observations, candidates, strict=True))]
    elif "row_storage" in figure:
        storage = projected.pop("row_storage")
        projected["rows"] = _resolve_table_rows({"id": "figure_" + figure["id"], "row_storage": storage}, shared_value)
    else:
        identifier = figure.get("source_table")
        projected["rows"] = table_rows(identifier)
        if projected["rows"] is None:
            raise ValueError("Figure references a missing scientific table: " + str(identifier))
    return projected


def _resolve_plot_data(plots, subjects, table_rows, shared_value, *, defer=False):
    """Bind the packed figures to their saved models and exact rows."""
    owners = plots.get("models")
    if not isinstance(owners, dict):
        raise ValueError("Unsupported normalized plot models")
    subjects = {card["id"]: card for card in subjects}
    models = {identifier: _resolve_plot_model(model, subjects.get) for identifier, model in owners.items()}
    figures = [_resolve_plot_figure(figure, models.__getitem__, table_rows.get, shared_value, defer=defer) for figure in plots["figures"]]
    return {**plots, "models": list(models.values()), "figures": figures}


def pack_report_view(view):
    """Normalize only existing report owners at the publication boundary.

    All subjects, answers, table rows and invalid values remain present. Display
    selection and named executable exports never reduce the saved collection.
    """
    if view.get("schema_version") != REPORT_SCHEMA or "storage_version" in view:
        raise ValueError("Report storage requires the current materialized view")
    packed = dict(view)
    packed["storage_version"] = 5
    table_ids = [table["id"] for table in _report_tables(view)]
    if len(set(table_ids)) != len(table_ids):
        raise ValueError("Report scientific table IDs must be unique")
    sources, source_index, source_by_subject = [], {}, {}
    display = _display_owner()
    cards = []
    pool = view.get("hypotheses", {}).get("records", [])
    for card in view.get("subjects", []):
        index = card.get("record_index")
        private = ({**view["hypotheses"]["contexts"][pool[index]["context"]], **pool[index]["record"]}
                   if type(index) is int and 0 <= index < len(pool) else None)
        path = (["formal_declaration", "equation"] if card.get("kind") == "native_result" else
                ["predictor"] if card.get("kind") == "implicit" else ["equation"])
        item = _pack_equation_item(card, private, index, path, display)
        if isinstance(card.get("source"), dict):
            encoded = _storage_key(card["source"])
            reference = source_index.get(encoded)
            if reference is None:
                reference = len(sources)
                source_index[encoded] = reference
                sources.append(dict(card["source"]))
            source_by_subject[card["id"]] = reference
            item.pop("source")
            item["source_ref"] = reference
        cards.append(item)
    # The existing budget_ref still relates cards. Its one owner can in turn
    # reuse the identical budget already retained in the frozen run context.
    budget_contexts = {}
    for index, context in enumerate(view.get("hypotheses", {}).get("contexts", [])):
        budget = context.get("origin", {}).get("summary", {}).get("source_complexity_budget")
        if budget is not None:
            budget_contexts.setdefault(_storage_key(budget), index)
    for source in sources:
        if source.get("source_complexity_budget") is not None:
            context = budget_contexts.get(_storage_key(source["source_complexity_budget"]))
            if context is not None:
                source.pop("source_complexity_budget")
                source["source_complexity_budget_context"] = context
    packed["sources"], packed["subjects"] = sources, cards
    packed["equation_display"] = display["rows"]
    if "attachments" in view:
        packed["attachments"] = _pack_request_subjects(view["attachments"], view.get("hypotheses"))
    table_rows = {table["id"]: table.get("rows", []) for table in _report_tables(view)}
    for group in ("sections", "requests"):
        owners = []
        for owner in view.get(group, []):
            tables = []
            for table in owner.get("tables", []):
                rows = table.get("rows", [])
                item = {key: value for key, value in table.items() if key != "rows"}
                if table["id"] == "execution_states":
                    rows = [{"subject_id": row["subject_id"], "method": row.get("method"),
                             "source_ref": source_by_subject[row["subject_id"]]} for row in rows]
                tables.append({**item, "row_storage": _pack_table_rows({**item, "rows": rows})})
            owners.append({**owner, "tables": tables} if "tables" in owner else dict(owner))
        packed[group] = owners
    plots = view["plots"]
    model_owners, model_index = {}, {}
    subjects = {card["id"]: card for card in view.get("subjects", [])}
    def model_ref(model):
        encoded = _storage_key(model)
        if encoded in model_index:
            return model_index[encoded]
        identifier = "model_" + str(len(model_owners))
        item, fields = dict(model), {}
        card = subjects.get(model.get("candidate_id"), {})
        paths = {"parameters": ["equation_output", "parameters"], "readable": ["equation_output", "readable"],
                 "formula": ["equation_output", "public_text"], "display_formula": ["equation_output", "public_display_text"],
                 **{key: [key] for key in ("method", "label", "display_name", "state_role", "conditions", "guard_summary",
                                          "guard_coordinates", "condition_ids", "part_conditions", "mappings", "template", "target_name")}}
        for key, path in paths.items():
            source = card
            try:
                for step in path:
                    source = source[step]
            except (KeyError, TypeError):
                continue
            if key in item and _storage_key(item[key]) == _storage_key(source):
                fields[key] = path
                item.pop(key)
        if fields:
            item["subject_fields"] = fields
        model_owners[identifier] = item
        model_index[encoded] = identifier
        return identifier
    for model in plots["models"]:
        model_ref(model)
    figures = []
    for figure in plots["figures"]:
        item = {key: value for key, value in figure.items() if key not in {"rows", "models"}}
        item["model_ids"] = [model_ref(model) for model in figure["models"]]
        rows, source = figure["rows"], table_rows.get(figure.get("source_table"))
        if "diagnostic" in figure:
            from .diagnostic_rows import DiagnosticRows

            binding = figure["diagnostic"]
            reference = DiagnosticRows(table_rows[binding["observations"]], source, binding,
                                       figure["candidate_id"], figure["partition"])
            if not isinstance(rows, DiagnosticRows) and (len(rows) != len(reference)
                    or any(_storage_key(row) != _storage_key(saved) for row, saved in zip(rows, reference, strict=True))):
                raise ValueError("Figure rows differ from their saved diagnostic columns")
        elif (source is None or (rows is not source and _storage_key(rows) != _storage_key(source))):
            # Existing source_table may identify an answer while the figure has
            # additional saved layout columns. Keep that distinct projection.
            item["row_storage"] = _pack_table_rows({"id": "figure_" + figure["id"], "rows": rows})
        figures.append(item)
    packed["plots"] = {**plots, "models": model_owners, "figures": figures}
    storages = [table["row_storage"] for table in _report_tables(packed)]
    storages.extend(figure["row_storage"] for figure in figures if "row_storage" in figure)
    shared_values = _share_table_values(chunk for storage in storages for chunk in storage["chunks"])
    if shared_values:
        packed["shared_table_values"] = shared_values
    return packed


def _check_report_version(view):
    if view.get("schema_version") != REPORT_SCHEMA:
        raise ValueError("Unsupported saved report format; generate a fresh output")
    if type(view.get("storage_version")) is not int or view["storage_version"] != 5:
        raise ValueError("Unsupported normalized report storage")


def _check_report_storage(view):
    _check_report_version(view)
    if not isinstance(view.get("sources"), list):
        raise ValueError("Unsupported normalized report storage")


def _report_source(saved, contexts):
    item = dict(saved)
    if "source_complexity_budget_context" in item:
        reference = item.pop("source_complexity_budget_context")
        context = _saved_owner(contexts, reference, "Invalid run context for the source complexity budget")
        try:
            item["source_complexity_budget"] = context["origin"]["summary"]["source_complexity_budget"]
        except KeyError as error:
            raise ValueError("Referenced run context has no source complexity budget") from error
    return item


def _resolve_report_card(card, source, record, display):
    item = {key: value for key, value in card.items() if key != "source_ref"}
    if "source_ref" in card:
        item["source"] = source(card["source_ref"])
    return _resolve_equation_item(item, record, display=display)


def _resolve_report_table(table, shared_value, source, *, indices=None, read_chunk=None):
    rows = _resolve_table_rows(table, shared_value, indices=indices, read_chunk=read_chunk)
    if table["id"] == "execution_states":
        rows = [{**source(row["source_ref"]), **{key: item for key, item in row.items() if key != "source_ref"}}
                for row in rows]
    return {**{key: item for key, item in table.items() if key != "row_storage"}, "rows": rows}


def _report_table_resolver(shared_value, source, *, table_chunk=None):
    resolved = {}

    def resolve(table, indices=None):
        identifier = table["id"]
        identity = (identifier, None if indices is None else tuple(indices))
        if identity not in resolved:
            read_chunk = None if table_chunk is None else lambda block: table_chunk(identifier, block)
            resolved[identity] = _resolve_report_table(table, shared_value, source,
                                                        indices=indices, read_chunk=read_chunk)
        return resolved[identity]

    return resolve


def resolve_report_view(view, *, _defer_diagnostics=False):
    """Validate and resolve the current normalized, data-only report document."""
    _check_report_storage(view)
    shared_values = view.get("shared_table_values", [])
    if not isinstance(shared_values, list):
        raise ValueError("Invalid shared scientific table values")
    result = {key: item for key, item in view.items() if key not in {"storage_version", "sources", "equation_display"}}
    display_rows = _display_rows(view.get("equation_display"))
    shared_value = shared_values.__getitem__
    hypotheses = view["hypotheses"]
    contexts = hypotheses["contexts"].__getitem__
    sources = [_report_source(saved, contexts) for saved in view["sources"]]
    def source(reference):
        if type(reference) is not int or not 0 <= reference < len(sources):
            raise ValueError("Invalid shared report source reference")
        return sources[reference]
    record = _report_record_resolver(hypotheses["records"].__getitem__, contexts, hypotheses["context_sha256s"].__getitem__)

    def display(kind, reference):
        return display_rows[kind][reference]

    result["subjects"] = [_resolve_report_card(card, source, record, display)
                          for card in view.get("subjects", [])]
    if "attachments" in view:
        result["attachments"] = [_resolve_request_subject_attachment(item, record) for item in view["attachments"]]
    resolve_table = _report_table_resolver(shared_value, source)

    for group in ("sections", "requests"):
        owners = []
        for owner in view.get(group, []):
            tables = [resolve_table(table) for table in owner.get("tables", [])]
            owners.append({**owner, "tables": tables} if "tables" in owner else dict(owner))
        result[group] = owners
    table_rows = {table["id"]: table["rows"] for table in _report_tables(result)}
    result["plots"] = _resolve_plot_data(view["plots"], result["subjects"], table_rows, shared_value, defer=_defer_diagnostics)
    result.pop("shared_table_values", None)
    return result


def _observation_metric_row(metrics, subject_id, unit, report, **scope):
    metrics = metrics or {}
    risk = metrics.get("risk") or {}
    residual = metrics.get("residual_summary") or {}
    quantiles = {item["probability"]: item.get("value") for item in residual.get("absolute_error_quantiles", [])}
    return {"subject_id": subject_id, "unit": unit, **scope,
            "risk": deepcopy(risk), "risk_summary": _risk_summary(risk) if risk else None,
            **{key: metrics.get(key) for key in report}, "reason": metrics.get("reason"),
            "aggregation": risk.get("aggregation"), "group_column": risk.get("group_column"),
            "n_rows": residual.get("n_rows", risk.get("n_rows", metrics.get("n_rows"))),
            "n_valid": residual.get("n_valid", metrics.get("n_valid")), "n_groups": risk.get("n_groups"),
            "groups": risk.get("groups"), "parent_group_count": risk.get("parent_group_count"),
            "missing_groups": risk.get("missing_groups"), "subset_policy": risk.get("subset_policy"),
            "bias": residual.get("bias"), "abs_error_p50": quantiles.get(.5), "abs_error_p90": quantiles.get(.9),
            "abs_error_p99": quantiles.get(.99),
            "quantile_method": residual.get("quantile_method"), "tolerance": residual.get("tolerance"),
            "exceedance_fraction": residual.get("exceedance_fraction"),
            "residual_reason": residual.get("reason"), "residual_definition": residual.get("residual_definition")}


def _observation_columns(report):
    return [("subject_id", "式ID"), ("partition", "観測区画"), ("subset", "条件"),
            ("aggregation", "集約単位"), ("group_column", "集約する群の列"),
            ("risk_summary", "評価指標の集約対象と重み"),
            ("n_rows", "全行数"), ("n_valid", "有効行数"), ("n_groups", "群数"),
            ("parent_group_count", "親partitionの群数"), ("missing_groups", "このsubsetにない親の群"),
            *((key, POINT_METRICS[key].label) for key in report), ("unit", "差の単位"),
            ("bias", "観測−予測の平均"), ("abs_error_p50", "絶対誤差p50"), ("abs_error_p90", "絶対誤差p90"),
            ("abs_error_p99", "絶対誤差p99"),
            ("tolerance", "事前の許容差τ"), ("exceedance_fraction", "τの超過率"),
            ("quantile_method", "分位方式"), ("reason", "指標の理由"), ("residual_reason", "残差集約の理由")]


def _readout_table(identifier, title, columns, rows, *, scope="", plots=(), primary_columns=(), role="answer", detail=None):
    """One rectangular semantic projection for every output format."""
    columns = list(columns)
    known = {key for key, _ in columns}
    columns.extend((key, key) for key in dict.fromkeys(key for row in rows for key in row) if key not in known)
    return {"id": identifier, "title": title,
            "columns": [{"key": key, "label": label} for key, label in columns],
            "rows": rows, "scope": scope, "primary_columns": list(primary_columns), "role": role,
            **({"detail": detail} if detail else {}),
            **({"plots": list(plots)} if plots else {})}



def _property_row(value):
    """Readable claim and declared symbols; no symbolic inference."""
    request = value.get("request") or {}
    kind = request.get("kind", value.get("kind"))
    relation = {"nonnegative": "非負", "positive": "正", "nonpositive": "非正", "negative": "負"}
    direction = {"increasing": "単調増加", "decreasing": "単調減少",
                 "nondecreasing": "単調非減少", "nonincreasing": "単調非増加"}
    if kind == "sign":
        claim = relation.get(request.get("relation"), str(request.get("relation", kind)))
    elif kind == "monotonicity":
        claim = str(request.get("variable", "宣言変数")) + "について" + direction.get(request.get("direction"), str(request.get("direction", kind)))
    elif kind == "range" and "bounds" in request:
        bounds = [f"{bound['value']} [{bound['unit']}]" if bound is not None else "指定なし" for bound in request["bounds"]]
        claim = "出力範囲 " + " ～ ".join(bounds)
    else:
        claim = str(kind or value.get("id") or "保存した性質")
    bindings = value.get("symbol_bindings") or {}
    domain = []
    for symbol, bounds in (value.get("domain") or {}).items():
        binding = bindings.get(symbol, {})
        name = binding.get("input", binding.get("parameter", symbol))
        unit = binding.get("unit")
        domain.append(str(name) + (" [" + str(unit) + "]" if unit else " [単位はschema参照]") + " ∈ " + str(bounds))
    joint = value.get("joint_input_premises") or {}
    domain.extend(joint.get("display_conditions", []))
    if joint:
        domain.extend(f"{column} = {point} [{value['input_units'][column]}]" for column, point in request.get("at", {}).items())
    proxy = "outer_box_evidence" in value
    return {**value, "claim": claim, "domain_display": "; ".join(domain),
            "domain_scope_display": "代理検査の外側box。元の可行族とは別" if proxy else "元の要求で指定した領域と係数条件",
            "claim_scope_display": ("元の可行族についての主張は未確定。外側boxの反例を元族の反例にはしません。" if proxy else
                                    "元の定義条件を満たす対象についての結論"),
            "coefficient_scope_display": {"family": "宣言係数族の全体", "bound": "保存した指定係数値",
                "fixed": "保存した指定係数値"}.get(value.get("coefficient_scope"), value.get("coefficient_scope")),
            "status_display": {"proved": "成立を証明", "refuted": "反例あり", "unknown": "未確定",
                "inapplicable": "この条件では対象外"}.get(value.get("status"), value.get("status"))}


def _quantity_row(value):
    """Unbound is a declared quantity lacking coefficients, not a false formula."""
    definition = value.get("definition") or {}
    definition_display = definition.get("expression")
    response = value.get("response_quantity") or (value.get("compiled_definition") or {}).get("response_quantity") or {}
    calculation_display = (response.get("display_expression") or response.get("display_latex") or
                           response.get("expression") or response.get("latex") or definition.get("expression"))
    point_response = value.get("point_response") or (value.get("compiled_definition") or {}).get("point_response") or {}
    if point_response:
        point_expression = (point_response.get("display_expression") or point_response.get("display_latex") or
                            point_response.get("expression") or point_response.get("latex"))
        if point_expression is not None:
            calculation_display = str(point_expression) + "（保存係数点）"
    units = definition.get("input_units") or {}

    def point_text(point):
        return ", ".join(str(column) + "=" + str(number) + (" [" + str(units[column]) + "]" if column in units else "")
                         for column, number in (point or {}).items())

    if definition_display is None:
        for operation in ("derivative_at", "limit_at"):
            if operation in definition:
                declared = definition[operation]
                side = {"left": "左側", "right": "右側", "both": "両側"}.get(declared.get("side"), declared.get("side"))
                definition_display = (("dF/d" + str(declared.get("column"))) if operation == "derivative_at" else
                                      "Fの極限（" + str(declared.get("column")) + "）")
                definition_display += " | " + point_text(declared.get("point")) + ("（" + str(side) + "）" if side else "")
                break
    if definition_display is None and "prediction_at" in definition:
        definition_display = "F(" + point_text(definition["prediction_at"]) + ")"
    quantity_name = (value.get("quantity_label") or value.get("label") or
                     (value.get("compiled_definition") or {}).get("label") or value.get("quantity_id"))
    status = value.get("status") or ("computed" if value.get("valid") is True else "unavailable" if value.get("valid") is False else None)
    family = value.get("coefficient_family") or (value.get("compiled_definition") or {}).get("coefficient_family") or {}
    family_status = {"proved": "宣言条件だけで同じ値", "refuted": "宣言族では一定でない", "unknown": "宣言族での一定性は未確定"}.get(family.get("status"), family.get("status"))
    if family.get("status") == "refuted" and family.get("definition_status") == "refuted":
        family_status = "宣言族に数量が定義できない状態あり"
    return {**value, "family_status": family.get("status"), "family_value": family.get("constant_value"),
            "family_status_display": family_status,
            **({"inference_scope_display": "保存された区間要求と対象状態（基準fitは保存参照を確認）"} if value.get("kind") == "conditional_interval" else
               {"point_scope_display": "係数未指定の数量宣言（数値の係数点は未確定）" if status == "unbound" else
                                       "要求元の保存係数点での値" if status == "computed" else "要求対象の数量宣言（回答状態は保存参照を確認）"}),
            "family_claim_display": "元の宣言係数族の全可行状態で、数量が定義され同じ値になるか",
            "family_definition_status": family.get("definition_status"), "family_nonempty_status": family.get("nonempty_status"),
            "family_counterexample": deepcopy(family.get("counterexample")),
            "family_expression": family.get("constant_expression"), "family_reason": family.get("reason"),
            "quantity_name": quantity_name,
            "quantity_display": ((str(quantity_name) + " = " + str(definition_display)) if quantity_name and definition_display
                                 else definition_display or quantity_name),
            "definition_display": definition_display,
            "calculation_display": calculation_display,
            "status_display": {"computed": "算出済み", "unbound": "係数未指定", "unavailable": "算出不可",
                               "established": "区間を保存", "undetermined": "未確定"}.get(status, status),
            "value_display": "係数未指定" if status == "unbound" else value.get("value")}


def _target_state_text(row, subjects):
    original = subjects.get(row.get("subject_id"))
    fitted = subjects.get(row.get("fit_subject_id"))
    name = original.get("display_name") if original else row.get("subject_id")
    if fitted:
        return str(name) + " → " + str(fitted["display_name"])
    if name and row.get("kind") == "conditional_interval":
        return str(name) + " · 解析の対象状態（基準fitの保存参照なし）"
    return str(name) + " · 要求元の保存状態" if name else "保存された対象状態を参照"


def _endpoint_kind_label(kind):
    return {"likelihood_threshold": "尤度閾値", "parameter_bound": "係数境界",
            "feasible_boundary": "可行域境界", "enclosure_witness": "外側評価の根拠",
            "scan_limit": "走査範囲端", "unavailable": "未確認"}.get(kind, str(kind) if kind is not None else "端種別は未保存")


def _interval_result_text(row):
    parts = []
    statistical = row.get("statistical_support")
    validation = row.get("endpoint_validation") or {}
    scope = row.get("numerical_scope") or row.get("scope")
    local = (isinstance(scope, dict) and scope.get("extent") == "local_numerical"
             and "maximum_unprobed_gap" in validation)
    if _finite(row.get("optimum_value")):
        parts.append("基準fit Q ≈" + format(row["optimum_value"], ".6g"))
    elif row.get("optimum_value_reason"):
        parts.append("基準fit Q点値は利用不可: " + str(row["optimum_value_reason"]))
    endpoints = row.get("endpoints")
    if statistical is not None:
        if statistical["status"] == "established":
            level = format(statistical["confidence_level"] * 100, ".6g")
            components = " ∪ ".join("[" + ", ".join(
                format(value, ".6g") if value is not None else ("−∞" if i == 0 else "∞")
                for i, value in enumerate(bounds)) + "]" for bounds in statistical["components"]) or "∅"
            parts.append(level + "% 信頼集合 " + components + "（固定傾き検定）")
            if statistical.get("reason"):
                parts.append(statistical["reason"])
        else:
            parts.append("指定水準の信頼集合は未確定 · " + statistical["reason"])
        if row.get("accepted_endpoints"):
            parts.append("局所の尤度差による数値交差")
    elif row.get("status") == "established" and isinstance(endpoints, (list, tuple)) and len(endpoints) == 2:
        level = format(row["confidence_level"] * 100, ".6g") + "%" if _finite(row.get("confidence_level")) else "保存水準の"
        text = ", ".join("≈" + format(value, ".6g") if _finite(value) else str(value) for value in endpoints)
        parts.append(level + ("局所数値の" if local else "") + "条件付き区間 [" + text + "]")
    else:
        parts.append("区間は未確立" + ("（回答記録なし）" if row.get("answer_available") is False else ""))
    kinds = row.get("endpoint_kinds") or {}
    accepted = row.get("accepted_endpoints") or {}
    reasons = validation.get("reasons") or {}
    gaps = validation.get("maximum_unprobed_gap") or {}
    if kinds or accepted:
        for side, label in (("left", "下端"), ("right", "上端")):
            value = accepted.get(side)
            text = label + ": " + _endpoint_kind_label(kinds.get(side))
            if (statistical is not None or row.get("status") != "established") and _finite(value):
                text += "（受理済み≈" + format(value, ".6g") + "）"
            if local and _finite(gaps.get(side)):
                text += " · 最大未評価幅≈" + format(gaps[side], ".6g")
                if row.get("unit"):
                    text += " " + str(row["unit"])
            if reasons.get(side):
                text += " · " + str(reasons[side])
            parts.append(text)
    return " / ".join(parts)


def _risk_summary(risk):
    """Describe the saved aggregation, never infer independent replicates."""
    aggregation = risk.get("aggregation")
    text = {"rows": "観測行を等重み", "equal_groups": "各群を等重み"}.get(aggregation, str(aggregation or "集約未保存"))
    parts = [text]
    if risk.get("group_column"):
        parts.append("集約群=" + str(risk["group_column"]))
    if risk.get("n_rows") is not None:
        parts.append("全" + str(risk["n_rows"]) + "行")
    if risk.get("n_groups") is not None:
        parts.append(str(risk["n_groups"]) + "群")
    return " / ".join(parts)


def _prediction_interval_context(interval):
    """One saved calibration/audit meaning shared by point and coverage figures."""
    heldout = interval.get("heldout") or {}
    saved = heldout.get("rows") or {}
    schema = heldout.get("schema") or {}
    public = public_unit(schema, schema["target"]) if schema.get("target") else None
    context = {key: deepcopy(interval.get(key)) for key in ("alpha", "exchangeability", "n_calibration_units", "group_column",
                                                            "coverage_scope", "calibration_support", "limits")}
    context.update(audit_role="別指定の保存評価CSVに対する被覆監査", unit=public or saved.get("unit") or heldout.get("unit") or interval.get("unit"),
        coordinates="public target" if public else "saved working target", working_unit=saved.get("unit"), source_coordinates=saved.get("coordinates"),
        conditions=deepcopy(heldout.get("conditions")), evaluation_sha256=heldout.get("evaluation_sha256"), calibration_sha256=interval.get("calibration_sha256"))
    unit = {"exchangeable_groups": "群", "exchangeable_rows": "行"}.get(interval.get("exchangeability"), "校正単位")
    summary = "予測区間 " + ("α=" + str(interval["alpha"]) if interval.get("alpha") is not None else "α未保存")
    summary += " / 校正 " + (str(interval["n_calibration_units"]) + unit if interval.get("n_calibration_units") is not None else "単位数未保存")
    summary += " / 保存監査" + (" " + str(heldout["n_rows"]) + "行" if heldout.get("n_rows") is not None else "") + "（係数CIとは別）"
    if interval.get("exchangeability") == "exchangeable_groups":
        summary += " / 名目対象は新しい交換可能群の全観測の同時被覆。行被覆率をその保証としない"
    return context, summary


def _quantity_columns():
    return [("target_state_display", "対象の式と係数状態"), ("quantity_display", "数量名・元の定義"),
            ("subject_id", "対象式"), ("quantity_id", "数量ID"), ("id", "元の数量ID"), ("quantity_name", "数量名"),
            ("definition_display", "元の数量定義"), ("calculation_display", "この式での計算用表現"), ("value_display", "保存点値"), ("unit", "単位"),
            ("status_display", "点値の状態"), ("point_scope_display", "どの状態の値か"), ("reason", "理由"), ("definition", "元の定義"),
            ("value", "全精度値"), ("coordinate_role", "数量role"), ("quantity_kind", "数量種別"), ("status", "保存状態"),
            ("valid", "数値有効性"), ("missing_parameters", "未値の係数"),
            ("point_response", "保存係数点での機能的数量と根拠"),
            ("family_status_display", "宣言族での一定性"), ("family_claim_display", "族についての問い"),
            ("family_status", "保存された族の結論"), ("family_value", "Θでの保存定数"),
            ("family_expression", "Θでの記号定数"), ("family_reason", "一定性の根拠・未確定理由")]


def _equality_row(value):
    agreement = [{"path_id": sample["path_id"], **{key: data for key, data in sample["numerical_agreement"].items()
                  if key not in {"within_tolerance", "working_allowance"}}}
                 for sample in value.get("sampled_comparisons", []) if "numerical_agreement" in sample]
    finite = [f"{item['path_id']} · " + {True: "全点が許容内", False: "許容外の点あり", None: "判定未確定"}[
        item["all_requested_points_agree"]] for item in agreement]
    if value.get("sampled_comparison_unavailable_reason"):
        finite.append(value["sampled_comparison_unavailable_reason"])
    return {**value, "equality_status_display": {"proved_equal": "等しさを証明", "refuted": "反例あり",
        "unknown": "未確定", "inapplicable": "この条件では対象外"}.get(value.get("equality_status"), value.get("equality_status")),
        "whole_domain_substitution_display": {"proved": "指定D全域で代替可能と確認", "refuted": "指定D全域では代替不可の根拠あり",
            "unknown": "指定D全域での代替は未確定"}.get((value.get("whole_domain_substitution") or {}).get("status")),
        "finite_tolerance_display": " / ".join(finite) if finite else None,
        "finite_tolerance_answers": agreement,
        "coefficient_scope_display": {"fixed": "保存した指定係数値", "family": "宣言した係数族"}.get(value.get("coefficient_scope"), value.get("coefficient_scope"))}


def _counterexample_rows(witness, association):
    """Expose exact bound witnesses saved by the mathematics owner, without conversion."""
    bindings = witness.get("bindings") or {}
    rows = []
    for entry in bindings.get("inputs", []):
        public = entry.get("public_exact")
        rows.append({**association, "kind": "入力", "point": entry.get("point"), "name": entry.get("column"),
            "exact_value": public if public is not None else entry.get("working_exact"),
            "unit": entry.get("public_unit") if public is not None else entry.get("working_unit"),
            "coordinates": "公開入力" if public is not None else "保存working座標",
            "conversion_reason": entry.get("conversion_reason"), "symbol": entry.get("symbol"),
            "variable_id": entry.get("variable_id")})
    for side, coefficients in (bindings.get("coefficients") or {}).items():
        for entry in coefficients:
            rows.append({**association, "kind": "係数", "side": "対象の式" if association.get("witness_subject_id") else side,
                "binding_side": side, "point": entry.get("point"),
                "name": entry.get("name"), "exact_value": entry.get("value_exact"), "unit": entry.get("unit"),
                "coordinates": "元の宣言係数座標", "symbol": entry.get("symbol"),
                "role": entry.get("role"), "tied_to": entry.get("tied_to")})
    for side, entry in (bindings.get("values") or {}).items():
        public = entry.get("public_exact")
        role = (bindings.get("values_role") or {}).get(side)
        label = {"left_formula": "左の式", "right_formula": "右の式", "formula_value": "対象式の値",
                 "first_point": "左点の式値", "second_point": "右点の式値",
                 "left_minus_right": "左−右", "second_minus_first": "右点−左点"}.get(role, "保存値 " + side)
        rows.append({**association, "kind": "式の差" if side == "difference" else "式の値", "side": side,
            "point": side if role in {"first_point", "second_point"} else None, "name": label,
            "values_role": role, "difference_definition": bindings.get("difference_definition"),
            "exact_value": public if public is not None else entry.get("working_exact"),
            "unit": entry.get("public_unit") if public is not None else entry.get("working_unit"),
            "coordinates": "公開出力" if public is not None else "保存working座標",
            "coordinate_role": entry.get("coordinate_role"), "conversion_reason": entry.get("conversion_reason")})
    return rows


def _admissibility_condition_rows(evidence, association):
    """List retained declarations, without assigning individual pass/fail states."""
    if not isinstance(evidence, dict):
        return [{**association, "condition_kind": "形式未確定の元宣言", "saved_declaration": deepcopy(evidence),
                 "quantity_unit": "不明", "coordinate_scope": "不明"}]
    common = {**association, "owner_status": evidence.get("status"), "owner_reason": evidence.get("reason"),
              "owner_scope": evidence.get("scope")}
    rows = []

    def emit(kind, declaration, index, *, parent=None, check_index=None, points=None, application_role=None):
        saved = declaration if isinstance(declaration, dict) else {}
        parent = parent if isinstance(parent, dict) else {}
        limits = saved.get("bounds", saved.get("response_bounds"))
        if kind == "target_support":
            limits = declaration
        lower, upper = limits if isinstance(limits, (list, tuple)) and len(limits) == 2 else (None, None)
        envelope = association.get("condition_coordinates") or {}
        units = saved.get("input_units", saved.get("point_units", envelope.get("input_units")))
        coordinates = saved.get("coordinates", saved.get("coordinate_scope", envelope.get("coordinates")))
        quantity_unit = saved.get("unit")
        if quantity_unit is None and kind in {"応答値の宣言条件", "target_support"}:
            quantity_unit = envelope.get("response_unit")
        enforcement = saved.get("enforcement", saved.get("response_enforcement",
            parent.get("enforcement", parent.get("response_enforcement"))))
        raw_points = points if isinstance(points, list) and points else [None]
        for point_index, point in enumerate(raw_points):
            row = {**common, "condition_index": index, "check_index": check_index,
                "point_index": point_index if isinstance(points, list) and points else None,
                "application_role": application_role,
                "condition_kind": kind, "enforcement": enforcement,
                "enforcement_display": enforcement if enforcement is not None else "不明",
                "quantity": saved.get("quantity"), "lower": lower, "upper": upper,
                "bounds": deepcopy(limits), "bounds_display": str(limits) if limits is not None else "不明",
                "quantity_unit": quantity_unit if quantity_unit is not None else "不明",
                "coordinate_scope": coordinates if coordinates is not None else "不明",
                "inputs": deepcopy(point), "input_units": deepcopy(units),
                **{key: deepcopy(saved.get(key)) for key in ("feature", "direction", "path_unit", "order", "sign", "step", "tolerance")},
                "saved_declaration": deepcopy(declaration)}
            if isinstance(point, dict):
                labels = []
                for column, value in point.items():
                    unit = units.get(column) if isinstance(units, dict) else None
                    row["input:" + str(column)] = deepcopy(value)
                    row["input_unit:" + str(column)] = unit if unit is not None else "不明"
                    labels.append(str(column) + "=" + str(value) + " [" + str(unit if unit is not None else "不明") + "]")
                row["inputs_display"] = "; ".join(labels) or "不明（入力列の保存なし）"
            else:
                row["inputs_display"] = "不明（入力の保存なし／形式未確定）"
            rows.append(row)

    declarations = evidence.get("conditions", [])
    if not isinstance(declarations, list):
        emit("形式未確定の元宣言", declarations, None)
    else:
        for index, declaration in enumerate(declarations):
            if isinstance(declaration, dict) and not declaration:
                continue  # Complete empty declarations remain in the owner evidence.
            if not isinstance(declaration, dict):
                emit("形式未確定の元宣言", declaration, index)
                continue
            represented = False
            limits = declaration.get("bounds", declaration.get("response_bounds"))
            bounded = limits is not None and not (isinstance(limits, (list, tuple)) and len(limits) == 2 and all(value is None for value in limits))
            point_keys = [key for key in ("points", "probes") if key in declaration and declaration[key] != []]
            if bounded or point_keys:
                point_keys = point_keys or [None]
                for point_key in point_keys:
                    emit("応答値の宣言条件", declaration, index, points=declaration.get(point_key) if point_key else None)
                represented = True
            for field in ("checks", "response_checks"):
                if field not in declaration:
                    continue
                checks = declaration[field]
                if not isinstance(checks, list):
                    emit("形式未確定の応答検査", checks, index, parent=declaration)
                    represented = True
                    continue
                for check_index, check in enumerate(checks):
                    emit("保存した応答検査", check, index, parent=declaration, check_index=check_index,
                         points=check.get("points") if isinstance(check, dict) else None)
                    represented = True
            response_keys = {"bounds", "response_bounds", "points", "probes", "checks", "response_checks", "enforcement", "response_enforcement"}
            if not represented and set(declaration) - response_keys:
                emit("その他の元宣言", declaration, index)
    stages = {"study_postcheck": "Studyの事後確認", "source_postcheck": "元の事後filter",
              "source_soft_objective": "元のsoft目的", "prepared_request": "準備時の応答要求"}
    for index, use in enumerate(evidence.get("evaluation_conditions", [])):
        condition = use["condition"]
        emit(stages.get(use["stage"], use["stage"]), condition, index, points=condition.get("points", condition.get("probes")),
             application_role="実験条件の参照。数学の宣言係数族への追加条件なし")
    for name, bounds in (evidence.get("coefficient_bounds") or {}).items():
        rows.append({**common, "condition_kind": "有効な係数上下限", "quantity": name,
                     "bounds": deepcopy(bounds), "bounds_display": str(bounds),
                     "quantity_unit": (evidence.get("coefficient_units") or {}).get(name) or "不明",
                     "coordinate_scope": "保存係数座標", "saved_declaration": deepcopy(bounds)})
    for name, declaration in (evidence.get("declared_bounds") or {}).items():
        saved = declaration if isinstance(declaration, dict) else {}
        rows.append({**common, "condition_kind": "元の係数宣言（可行上下限の確定とは別）", "quantity": name,
                     "bounds": deepcopy(saved.get("bounds")), "bounds_display": str(saved.get("bounds")),
                     "quantity_unit": saved.get("unit") if saved.get("unit") is not None else "不明",
                     "tied_to": saved.get("tied_to"), "coordinate_scope": "保存係数座標",
                     "saved_declaration": deepcopy(declaration)})
    for name, group in (evidence.get("normalization_groups") or {}).items():
        rows.append({**common, "condition_kind": "係数正規化の宣言", "quantity": name,
                     "coefficient_names": deepcopy(group.get("names")), "norm": group.get("norm"),
                     "native_norm": group.get("native_norm"), "quantity_unit": "群の単一単位は未定義",
                     "coefficient_units": deepcopy(evidence.get("coefficient_units")),
                     "coordinate_scope": "保存係数座標（native_normは由来）", "saved_declaration": deepcopy(group)})
    for key, label in (("coefficient_conditions", "元の係数guard"), ("input_guard_conditions", "元の入力guard")):
        for index, declaration in enumerate(evidence.get(key) or []):
            emit(label, declaration, index)
    target_support = evidence.get("target_support")
    if target_support is not None and not (isinstance(target_support, (list, tuple)) and len(target_support) == 2 and all(value is None for value in target_support)):
        emit("target_support", evidence["target_support"], None)
    if not rows and evidence.get("status") in {"unknown", "refuted"}:
        rows.append({**common, "condition_kind": "条件内容は元の保存根拠を参照", "quantity_unit": "不明", "coordinate_scope": "不明"})
    return rows


def _project_answer_conditions(view):
    """Associate each mathematical answer with its saved original restrictions."""
    subjects = {card["id"] for card in view["candidates"]}
    attachments = {item["id"]: item["result"] for item in view["attachments"]}
    catalog = next((table["rows"] for section in view["sections"] for table in section["tables"] if table["id"] == "subject_conditions"), [])
    for section in view["sections"]:
        rows = []
        owner = attachments.get(section.get("evidence_id"), {})
        path = section.get("evidence_path", [])
        parent_id = owner["results"][path[1]].get("id") if len(path) > 1 and path[0] == "results" else None
        source_id = (owner.get("request") or {}).get("source_id") or parent_id
        table_id = section["id"] + "_original_conditions"
        for table in section["tables"]:
            first = len(rows)
            for row_index, row in enumerate(table["rows"]):
                family = row.get("coefficient_family") or (row.get("compiled_definition") or {}).get("coefficient_family") or {}
                evidences = [(key, row[key]) for key in ("coefficient_admissibility", "family_admissibility") if key in row]
                if "coefficient_admissibility" in family:
                    evidences.append(("quantity_family_admissibility", family["coefficient_admissibility"]))
                for evidence_kind, evidence in evidences:
                    sides = [(side, evidence[side]) for side in ("left", "right") if isinstance(evidence, dict) and side in evidence]
                    for side, value in sides or [(None, evidence)]:
                        identifier = row.get(side) if side else row.get("subject_id", source_id)
                        association = {"answer_table_id": table["id"], "answer_row_index": row_index,
                            "subject_id": identifier if isinstance(identifier, str) and identifier in subjects else None, "source_subject": identifier,
                            "fit_subject_id": row.get("fit_subject_id"),
                            "question_id": row.get("id") if table["id"] == section["id"] + "_properties" else row.get("question_id", row.get("quantity_id")),
                            "evidence_side": side, "evidence_kind": evidence_kind,
                            "owner_attachment_id": section.get("evidence_id"), "owner_evidence_path": path}
                        projected = _admissibility_condition_rows(value, association)
                        for condition in projected:
                            matches = [saved for saved in catalog if (saved.get("subject_id") == condition.get("subject_id")
                                       or condition.get("subject_id") in saved.get("associated_subject_ids", []))
                                       and saved.get("saved_declaration") == condition.get("saved_declaration")]
                            if not matches:
                                continue
                            condition["condition_refs"] = [saved["condition_id"] for saved in matches]
                            condition["actual_application"] = "; ".join(dict.fromkeys(str(saved.get("condition_origin")) + ": " +
                                str(saved.get("actual_application") or "実適用段階は未保存") for saved in matches))
                            # Bind a coordinate only when all matching declarations agree.
                            keys = {"quantity_unit", "coordinate_scope", "input_units", "inputs_display"}
                            keys.update(key for saved in matches for key in saved if key.startswith("input_unit:"))
                            for key in keys:
                                values = [saved.get(key) for saved in matches]
                                if values and values[0] not in (None, "不明") and all(item == values[0] for item in values):
                                    condition[key] = deepcopy(values[0])
                        rows.extend(projected)
            if len(rows) > first:
                table["condition_table_ids"] = [table_id]
        if rows:
            section["tables"].append(_readout_table(table_id, "回答に関連する元の条件（条件ごとの合否ではない）",
                [("subject_id", "対象式"), ("question_id", "問い・数量"), ("evidence_side", "数学比較の側"),
                 ("condition_kind", "保存条件の種類"), ("inputs_display", "保存入力と明示単位"), ("quantity", "保存数量"),
                 ("bounds_display", "保存上下限"), ("enforcement_display", "要求したhard/soft"), ("actual_application", "保存された実適用段階"),
                 ("application_role", "この数学回答での役割"),
                 ("quantity_unit", "保存数量の単位"), ("coordinate_scope", "保存座標"),
                 ("owner_status", "元条件全体についての判定"), ("owner_reason", "全体判定の理由")], rows,
                primary_columns=["subject_id", "question_id", "evidence_side", "condition_kind", "inputs_display", "bounds_display", "enforcement_display", "actual_application", "application_role", "quantity_unit", "coordinate_scope"],
                role="condition", scope="関連する元宣言を列挙しています。全体の未確定は各条件の不成立を意味しません。未保存の単位・座標は推定しません。"))

def _local_parameter_condition_summary(local):
    """Name the saved ambient calculation; never substitute feasible directions."""
    role = local.get("data_role")
    parts = [{"selection": "Selection", "train": "Train"}.get(role, role)]
    if local.get("n_samples") is not None:
        parts.append("n=" + str(local["n_samples"]))
    if local.get("scope") == "explicit point equation at saved coefficients; all Selection inputs, unweighted":
        parts.append("unweighted")
    elif local.get("scope"):
        parts.append(local["scope"])
    method = local.get("method")
    if method:
        parts.append("境界内の有限差分・尺度付きJacobian SVD" if method ==
            "bounded finite-difference scaled coefficient Jacobian SVD" else method)
    if (local.get("sample_normalization") == "Jacobian divided by sqrt(n_samples); singular values use RMS sensitivity"
            or local.get("jacobian_coordinates") == "(d output / output_scale) / (d parameter / parameter_scale), divided by sqrt(n_samples)"):
        parts.append("Jacobian ÷ √n（RMS尺度）")
    coordinate_scope = local.get("coordinate_scope")
    if coordinate_scope:
        parts.append("ambient係数方向・可行接方向ではない" if coordinate_scope ==
            "Ambient free-coefficient coordinates with declared box bounds; native normalization constraints are not a feasible tangent-space calculation"
            else coordinate_scope)
    if local.get("interpretation_limit"):
        parts.append("局所・尺度/刻み依存。CI・大域同定の証明ではない")
    return " / ".join(str(part) for part in parts if part)


def _native_export_summary(source):
    """Summarize saved export attempts, without treating them as equations."""
    rejected = source.get("rejected_exports")
    if not rejected:
        return None
    stages = {"native_model_export": "native記録の出力", "equation_construction": "式構築",
        "native_descriptor_replay": "native記述子の再現", "source_coordinate_export": "元入力座標への出力",
        "common_candidate_validation": "共通の数値・式検証", "common_coefficient_unit_validation": "共通の係数単位検証",
        "portable_response_postcheck": "保存式の応答条件確認"}
    reasons = list(dict.fromkeys((stages.get(row.get("stage"), row.get("stage") or "段階未記録") + ": " +
        ("係数の次元条件が矛盾" if row.get("reason") == "Exported equation has inconsistent structural coefficient dimensions"
         else row.get("reason") or "理由未記録")) for row in rejected))
    native, exported = source.get("native_candidates"), source.get("exported_candidates")
    return " / ".join([*(["native生成" + str(native) + "件"] if native is not None else []),
        *(["可搬式" + str(exported) + "件"] if exported is not None else []),
        "変換拒否" + str(len(rejected)) + "件", *reasons])


def _project_axis_results(view, result, prefix):
    """Saved profiles and native behavior become the same tables in all formats."""
    def with_scan_gaps(rows, failures, value_key, connect):
        # Native scans can start at the optimum, visit endpoints, then scan a
        # grid. Keep that recorded order; a failed coordinate breaks every
        # adjacent segment that crosses it. Repeated gap rows reference the
        # same failure index and do not represent additional solver attempts.
        output, inserted = [], set()
        def gap(index, failed, prototype):
            return {**prototype, "x": failed["x"], value_key: None, "valid": False,
                "reason": failed.get("reason"), "source_point_index": None,
                "source_failure_index": index, "scan_failure": deepcopy(failed)}
        for position, row in enumerate(rows):
            if position and connect:
                previous = rows[position - 1]["x"]
                crossed = [(index, failed) for index, failed in enumerate(failures)
                           if _finite(previous) and _finite(row["x"]) and _finite(failed.get("x"))
                           and min(previous, row["x"]) <= failed["x"] <= max(previous, row["x"])]
                for index, failed in sorted(crossed, key=lambda item: item[1]["x"], reverse=previous > row["x"]):
                    output.append(gap(index, failed, row))
                    inserted.add(index)
            output.append(row)
        for index, failed in enumerate(failures):
            if index not in inserted:
                output.append(gap(index, failed, rows[-1] if rows else {}))
        return output

    tables = []
    cards = {card["id"]: card for card in view["candidates"]}
    for item_index, item in enumerate(result.get("results", [])):
        candidate = item.get("id")
        if candidate not in cards:
            continue
        base = f"{prefix}_subject_{item_index}"
        native = item.get("native") or {}
        questions = {question["question_id"]: question for question in item.get("questions", []) if question.get("question_id")}
        for profile_index, profile in enumerate([*native.get("profiles", []), *native.get("quantities", [])]):
            identifier = f"{base}_profile_{profile_index}"
            question = questions.get(profile.get("question_id", profile["name"]), {})
            quantity_id = profile.get("quantity_id", question.get("quantity"))
            declaration = ((result.get("request") or {}).get("quantities") or {}).get(quantity_id, {})
            quantity_label = declaration.get("label") or profile.get("quantity_label") or quantity_id or profile["name"]
            quantity_readout = _quantity_row(question or {"definition": profile.get("definition", {})})
            quantity_definition = quantity_readout.get("definition_display")
            quantity_calculation = quantity_readout.get("calculation_display")
            quantity_unit = question.get("unit", profile.get("unit"))
            quantity_axis = str(quantity_label) + (" = " + str(quantity_definition) if quantity_definition else "") + " [" + str(quantity_unit or "単位未確認") + "]"
            confidence = question.get("confidence_level", profile.get("confidence_level", native.get("confidence_level")))
            declared_question = ((result.get("request") or {}).get("questions") or {}).get(question.get("question_id"), {})
            conditions = {**declared_question, **question}
            statistical = question.get("statistical_support")
            inference_scope = deepcopy(question.get("numerical_scope") or question.get("scope", declared_question.get("scope")))
            extent = inference_scope.get("extent") if isinstance(inference_scope, dict) else None
            scope_label = {"full_parameter_domain": "全係数域での保存認定", "local_numerical": "局所の数値解"}.get(extent, "推論範囲は未保存" if inference_scope is None else "保存した推論範囲")
            condition_summary = _request_condition_summary(conditions, (result.get("request") or {}).get("method"))
            endpoint_validation = deepcopy(profile.get("endpoint_validation") or question.get("endpoint_validation"))
            endpoint_kinds = deepcopy((endpoint_validation or {}).get("endpoint_kinds") or profile.get("endpoint_kinds") or question.get("endpoint_kinds"))
            accepted_endpoints = deepcopy(profile.get("accepted_endpoints") or question.get("accepted_endpoints"))
            crossing_status = deepcopy(profile.get("crossing_status") or question.get("crossing_status"))
            endpoint_evidence = {"accepted_endpoints": accepted_endpoints, "endpoint_kinds": endpoint_kinds,
                "endpoint_validation": endpoint_validation, "crossing_status": crossing_status}
            if statistical is not None:
                endpoint_evidence.update(statistical_support=deepcopy(statistical), threshold_basis=profile.get("threshold_basis"))
            scope = scope_label + "。" + condition_summary + "。推論範囲の完全な宣言: " + json.dumps(inference_scope, ensure_ascii=False) +                 "。solver失敗はgap。端点だけの結果から曲線を補間しません。係数域の認定は入力全域・有限標本被覆の保証とは別です。"
            tables.append(_readout_table(identifier + "_state", "尤度profileの条件と成立状態",
                [("subject_id", "式ID"), ("name", "数量"), ("kind", "計算の種類"), ("unit", "単位"),
                 ("coordinate_role", "数量role"), ("confidence_level", "要求水準"),
                 ("threshold_increment", "保存閾値増分"), ("accepted_endpoints", "検証済み端点"),
                 *([("threshold_basis", "数値閾値の意味"), ("statistical_support", "信頼集合の統計的根拠")] if statistical is not None else []),
                 ("endpoint_kinds", "保存された端種別"), ("endpoint_validation", "端点の検証根拠"),
                 ("retcodes", "native終了状態"), ("crossing_status", "閾値交差状態"),
                 ("curve_sampling", "保存点を得た方法"), ("scan_failures", "失敗した走査点"),
                 ("inference_scope", "元の区間と同じ推論範囲"), ("condition_summary", "同じ区間の観測・誤差条件")],
                [{"subject_id": candidate, "inference_scope": inference_scope, "condition_summary": condition_summary, **{key: profile.get(key, native.get(key)) for key in
                  ("name", "kind", "unit", "coordinate_role", "confidence_level", "threshold_increment",
                   "retcodes", "curve_sampling", "scan_failures")}, **endpoint_evidence}], scope=scope, role="condition"))
            x, values = profile.get("x"), profile.get("delta_nll")
            if x is None or values is None:
                continue
            valid = profile.get("valid", [value is not None for value in values])
            if not len(x) == len(values) == len(valid):
                raise ValueError("Saved profile coordinate/value/mask lengths differ")
            fit_subject = item["prediction_record"]["id"] if isinstance(item.get("prediction_record"), dict) else None
            inference_contexts = [{"subject_id": candidate, "fit_subject_id": fit_subject,
                "subject_ids": list(dict.fromkeys(value for value in (candidate, fit_subject) if value)),
                "question_id": profile.get("question_id"), "scope": deepcopy(inference_scope), "condition_summary": condition_summary,
                "summary": str(inference_scope["meaning"])}] if isinstance(inference_scope, dict) and inference_scope.get("meaning") else []
            rows = [{"subject_id": candidate, "fit_subject_id": fit_subject, "name": profile["name"], "x": coordinate,
                     "delta_nll": value, "valid": mask, "source_point_index": i,
                     "reason": (profile.get("invalid_reason") or [None] * len(x))[i]}
                    for i, (coordinate, value, mask) in enumerate(zip(x, values, valid, strict=True))]
            sampling = deepcopy(profile.get("curve_sampling") or {})
            ordered = (len(x) > 1 and all(_finite(coordinate) for coordinate in x) and
                (all(left < right for left, right in zip(x[:-1], x[1:], strict=True)) or
                 all(left > right for left, right in zip(x[:-1], x[1:], strict=True))))
            line = sampling.get("kind") == "scan" and ordered
            line_omission = "保存横軸が有限・厳密単調でないため点表示" if sampling.get("kind") == "scan" and not ordered else None
            # Ordinary scan solvers keep failed attempts separately. Retain
            # their coordinates as invalid gaps rather than joining over them.
            rows = with_scan_gaps(rows, profile.get("scan_failures", []), "delta_nll", line)
            for row in rows:
                row.update(subject_id=candidate, fit_subject_id=fit_subject, name=profile["name"])
            tables.append(_readout_table(identifier, "尤度profile: " + profile["name"],
                [("subject_id", "式ID"), ("name", "数量"), ("x", "数量の値"), ("delta_nll", "Δ負対数尤度"),
                 ("valid", "保存点の有効性"), ("reason", "理由")], rows, scope=scope, role="evidence",
                plots=[{"kind": "profile", "x": "x", "y": "delta_nll", "series": "name", "line": line,
                        "answer": False,
                        "threshold": profile.get("threshold_increment", native.get("threshold_increment")),
                        "x_label": quantity_axis, "quantity_label": quantity_label, "quantity_definition": quantity_definition,
                        "quantity_calculation": quantity_calculation,
                        "quantity_unit": quantity_unit, "confidence_level": confidence if statistical is None else None,
                        "inference_scope": inference_scope, "inference_scope_label": scope_label, "inference_conditions": conditions,
                        "inference_contexts": inference_contexts, "inference_summary": [context["summary"] for context in inference_contexts],
                        "y_label": "Delta negative log likelihood [1]", "optimum_value": profile.get("optimum_value"),
                        "interval_endpoints": deepcopy(question.get("numerical_endpoints" if statistical is not None else "endpoints")),
                        **endpoint_evidence,
                        "endpoint_kind_labels": {side: _endpoint_kind_label((endpoint_kinds or {}).get(side)) for side in ("left", "right")},
                        "curve_sampling": sampling, "line_omission_reason": line_omission}]))
            names = profile.get("parameter_names", native.get("parameter_names", []))
            states = profile.get("parameters", [])
            if len(states) != len(x) or not names:
                continue
            declarations = {parameter["name"]: parameter for parameter in cards[candidate].get("parameters", [])}
            groups = {}
            for index, name in enumerate(names):
                declaration = declarations.get(name, {})
                groups.setdefault((declaration.get("unit") or ("unknown", name), declaration.get("coordinate_role")), []).append((index, name))
            for group_index, ((_unit, role), group) in enumerate(groups.items()):
                rows = []
                for index, name in group:
                    saved_rows = [{"subject_id": candidate, "fit_subject_id": fit_subject, "parameter": name, "x": coordinate,
                        "value": state[index] if state is not None else None, "valid": mask, "source_point_index": point_index,
                        "unit": declarations.get(name, {}).get("unit"), "coordinate_role": role}
                        for point_index, (coordinate, state, mask) in enumerate(zip(x, states, valid, strict=True))]
                    saved_rows = with_scan_gaps(saved_rows, profile.get("scan_failures", []), "value", line)
                    for saved_row in saved_rows:
                        saved_row.update(subject_id=candidate, fit_subject_id=fit_subject, parameter=name, unit=declarations.get(name, {}).get("unit"), coordinate_role=role)
                    rows.extend(saved_rows)
                tables.append(_readout_table(identifier + f"_compensation_{group_index}", "profileに沿う係数補償",
                    [("subject_id", "式ID"), ("parameter", "係数"), ("x", "profile数量"), ("value", "保存係数値"),
                     ("unit", "単位"), ("coordinate_role", "数量role"), ("valid", "有効性")], rows,
                    scope="各実solveで保存した係数。既知の同一単位・roleごとに図を分けます。大域的な係数交換・機構ではありません。", role="evidence",
                    ))
        if item.get("curve_states"):
            tables.append(_readout_table(base + "_curve_states", "全特徴・regionの解析状態",
                [("feature", "入力"), ("region", "参照region"), ("status", "状態"), ("outcome", "結果"), ("reason", "理由")],
                deepcopy(item["curve_states"]), role="evidence"))
        for curve_index, curve in enumerate(item.get("curves", [])):
            identifier = f"{base}_curve_{curve_index}"
            scope = "宣言した参照行上の条件付き効果。中心化は保存設定に従います。空binの補間は支持ではなく、傾き分散はCI・観測予測区間ではありません。"
            reference_role = item.get("reference_role", result.get("reference_role"))
            curve_conditions = {"subject_id": candidate, "feature": curve["feature"], "region": curve["region"],
                "reference_role": reference_role, "n_reference_rows": curve.get("n_reference_rows"),
                "centering": deepcopy(curve.get("centering")), "input_unit": curve["input_unit"],
                "method_variant": result.get("method_variant"), "jacobian_method": item.get("jacobian_method"),
                "effect_scope": result.get("scope"), "heterogeneity_meaning": curve.get("heterogeneity_meaning"),
                "empty_bins": curve.get("empty_bins")}
            labels = [str(result["method_variant"]).upper() if result.get("method_variant") else None,
                {"train": "Train", "selection": "Selection"}.get(reference_role, reference_role),
                "入力=" + str(curve["feature"]), "region=" + str(curve["region"])]
            if curve.get("n_reference_rows") is not None:
                labels.append("n=" + str(curve["n_reference_rows"]))
            if curve.get("centering") is not None:
                centering = curve["centering"]
                meaning = ({"zero_integral": "対象範囲内の等間隔点での効果平均を0へ調整",
                            "zero_start": "対象範囲の下端で効果を0へ調整"}.get(centering) if isinstance(centering, str) else None)
                labels.append("効果の中心化=" + ("なし" if centering is False else json.dumps(centering, ensure_ascii=False) if not isinstance(centering, str) else centering)
                              + ("（" + meaning + "）" if meaning else ""))
            labels.append("重み条件は未記録")
            if result.get("scope"):
                labels.append("条件付き関係・因果/全域物理保証なし" if result["scope"] ==
                    "conditional effects on declared reference data; no causal or global physics guarantee" else result["scope"])
            condition_summary = " / ".join(str(label) for label in labels if label)
            curve_conditions["condition_summary"] = condition_summary
            tables.append(_readout_table(identifier + "_conditions", "効果曲線の参照条件と絶対水準",
                [("subject_id", "式ID"), ("feature", "入力"), ("region", "参照region"), ("reference_role", "参照区画"),
                 ("n_reference_rows", "参照行数"), ("centering", "効果の中心化"), ("input_unit", "計算入力の単位"),
                 ("method_variant", "native手法"), ("jacobian_method", "傾きの計算方法"),
                 ("effect_scope", "条件付き効果の解釈範囲"), ("heterogeneity_meaning", "傾き分散の意味"),
                 ("empty_bins", "空binの扱い"), ("condition_summary", "参照条件と解釈"),
                 ("mean_prediction", "元参照区画全体の予測平均（region別ではない）"), ("unit", "平均の単位")],
                [{**curve_conditions, "mean_prediction": item.get("mean_prediction"),
                  "unit": view.get("working_unit")}],
                scope=scope + " mean_predictionは元参照区画全体の保存平均であり、各regionの平均ではありません。", role="condition"))
            for kind, field, validity, unit_key in (("effects", "effect", "valid", "effect_unit"),
                                                    ("heterogeneity", "heterogeneity", "heterogeneity_valid", "heterogeneity_unit")):
                summary = condition_summary
                if kind == "heterogeneity" and curve.get("heterogeneity_meaning"):
                    summary += " / " + ("条件付き傾きの分散・係数CI/予測不確かさではない" if curve["heterogeneity_meaning"] ==
                        "conditional slope variance, not coefficient CI or predictive uncertainty" else curve["heterogeneity_meaning"])
                rows = [{**curve_conditions, "condition_summary": summary,
                         "x": coordinate, "value": value, "valid": bool(mask),
                         "supported": curve["supported"][i], "unit": curve[unit_key]}
                        for i, (coordinate, value, mask) in enumerate(zip(curve["x"], curve[field], curve[validity], strict=True))]
                tables.append(_readout_table(identifier + "_" + kind, f"{kind}: {curve['feature']} / {curve['region']}",
                    [("subject_id", "式ID"), ("feature", "入力"), ("region", "region"), ("x", "入力値"),
                     ("value", "保存数量"), ("unit", "単位"), ("valid", "有効性"), ("supported", "参照支持"),
                     ("condition_summary", "参照条件と解釈")], rows,
                    scope=scope, detail="effect" if kind == "effects" else "effect_variance"))
            limits = curve["native_bin_limits"]
            rows = [{**curve_conditions, "left": left, "right": right, "count": count,
                     "valid": True} for left, right, count in zip(limits[:-1], limits[1:], curve["points_per_bin"], strict=True)]
            tables.append(_readout_table(identifier + "_support", "効果binの参照支持件数",
                [("subject_id", "式ID"), ("feature", "入力"), ("region", "region"), ("left", "左bin端"),
                 ("right", "右bin端"), ("count", "参照行数"), ("condition_summary", "対応する効果の参照条件")], rows,
                scope="保存native binの両端と支持件数。ゼロ件binも残します。", detail="effect_support"))
    for table in tables:
        table["role"] = "evidence"
    return tables


def _readout_path_identity(path):
    return value_digest({key: path.get(key) for key in ("at", "direction", "steps", "path_unit", "input_units", "source_points", "unit")})


def _path_answer_rows(common, path, *, formula=False):
    invalid_reasons = path.get("invalid_reason")
    identity = _readout_path_identity(path) if formula else path.get("path_identity")
    for index, value in enumerate(path["prediction"]):
        yield {**common, "point_index": index, "step": path["steps"][index],
               "point": path["source_points"][index], "prediction": value, "valid": path["valid"][index],
               "unit": path.get("unit"), "reason": invalid_reasons[index] if invalid_reasons else None,
               "at": deepcopy(path.get("at")), "direction": deepcopy(path.get("direction")), "path_unit": path.get("path_unit"),
               "path_identity": identity,
               "source_columns": path.get("source_columns"), "input_units": path.get("input_units"),
               "horizontal_scale": path.get("horizontal_scale"), "scope": path.get("scope"),
               "train_ranges": (path.get("reference_geometry") or {}).get("ranges", [])}


_PATH_ANSWER_COLUMNS = [("subject_id", "対象式"), ("path_id", "指定経路"), ("step", "経路座標"), ("point", "公開入力"),
                        ("prediction", "保存した出力"), ("unit", "出力単位"), ("valid", "実行有効性"), ("reason", "無効理由")]


def _project_saved_answers(view, result, section, request, analysis_sha256, answer_owner):
    from .question_results import answer_evidence

    owner_sha256, owner_path = answer_owner
    tables = {table["id"].removeprefix(section["id"] + "_"): table for table in section["tables"]}
    quantity_rows = {
        (suffix, row.get("subject_id"), row.get(key)): row
        for suffix, key in (("quantity_values", "quantity_id"), ("formula_quantities", "quantity_id"), ("intervals", "question_id"))
        for row in tables.get(suffix, {}).get("rows", [])
    }
    order, missing, paths, fitted_requirements = {}, [], [], []
    for answer in result.get("answers", []):
        field, _, name = answer.get("request_item", "").partition("/")
        if not name:
            continue
        order[answer["request_item"]] = None
        identifier = answer["subject_id"]
        if field != "math" and request.get("kind") == "formula" and identifier == result["id"]:
            identifier = request.get("source_id") or identifier
        common = {"subject_id": identifier, "request_item": answer["request_item"], "saved_answer_id": answer["id"],
                  "analysis_sha256": analysis_sha256, "answer_status": answer["status"], "answer_reason": answer["reason"],
                  "answer_available": answer["evidence_ref"] is not None, "requested_definition": answer["request"],
                  "answer_subject": answer["subject"], "evidence_ref": answer["evidence_ref"]}
        evidence = answer_evidence(result, answer)
        kind = answer["kind"]
        if field == "required_fit_answers":
            fitted_requirements.append({**common, "evidence_kind": answer["evidence_kind"], "evidence": deepcopy(evidence)})
            if kind == "path_execution" and isinstance(evidence, dict) and "prediction" in evidence:
                paths.extend(_path_answer_rows({**common, "path_id": evidence["id"]}, evidence))
            continue
        if kind in {"quantity_point", "conditional_interval"}:
            interval = kind == "conditional_interval"
            suffix = ("intervals" if interval else "formula_quantities" if request.get("kind") == "formula" else "quantity_values")
            table = tables.get(suffix)
            if table is None:
                columns = (_quantity_columns() if not interval else [("subject_id", "対象式"), ("question_id", "区間要求"),
                    ("quantity_display", "数量名・元の定義"), ("confidence_level", "信頼水準"),
                    ("condition_summary", "要求した区間の必要条件"), ("lower", "下端"), ("upper", "上端"), ("unit", "単位")])
                table = _readout_table(section["id"] + "_" + suffix, "要求した数量への回答", columns, [],
                    primary_columns=["subject_id", "quantity_display", "calculation_display", "value_display", "unit"])
                section["tables"].append(table)
                tables[suffix] = table
            row = quantity_rows.get((suffix, identifier, name)) or quantity_rows.get((suffix, None, name))
            if row is None and evidence is None:
                definition = answer["request"]
                quantity = name
                if interval:
                    quantity = definition["quantity"]
                    definition = request["quantities"][quantity]
                if "definitions" in definition:
                    definition = {**definition, "definition": definition["definitions"].get(identifier)}
                row = _quantity_row({"subject_id": identifier, "quantity_id": quantity, **definition,
                                     **({"kind": "conditional_interval"} if interval else {})})
                row["value_display"] = "回答記録なし"
                if interval:
                    row.update(question_id=name, confidence_level=answer["request"].get("confidence_level"),
                               condition_summary=_request_condition_summary(answer["request"], request.get("method")),
                               lower=None, upper=None)
                table["rows"].append(row)
                table["primary_columns"] = list(dict.fromkeys([*table["primary_columns"], "answer_reason"]))
            if row is not None:
                reference = answer["evidence_ref"]
                row.update(common, saved_answer_ref={
                    "analysis_sha256": owner_sha256,
                    "id": answer["id"],
                    "owner_path": list(owner_path),
                    "evidence_path": reference,
                })
            continue
        if field == "math" or evidence is None:
            missing.append(common)
            continue
        if kind == "formula_path" and "prediction" in evidence:
            if len(answer["evidence_ref"]) > 2:
                transformed = result["transformations"][answer["evidence_ref"][1]]
                card = next((candidate for candidate in view["candidates"] if candidate.get("source", {}).get("formula") == transformed["formula"]
                    and any(saved.get("analysis_sha256") == analysis_sha256 and saved.get("equation") == transformed["equation"]
                            for saved in candidate.get("interpretations", []))), None)
                if card is None:
                    continue
                common["subject_id"] = card["id"]
            paths.extend(_path_answer_rows({**common, "path_id": evidence["id"]}, evidence, formula=True))
            continue
        if kind in {"formula_path", "formula_surface"}:
            suffix = "numerical_requests" if evidence.get("outcome") == "unavailable" else f"surface_points_{answer['evidence_ref'][1]}"
            table = tables.get(suffix, {})
            for row in table.get("rows", []):
                if row["request_item"] == answer["request_item"]:
                    row.update(common)
            continue
        suffix = {"forms": "transformations", "compare": f"equivalence_{name}"}.get(field, field)
        table = tables.get(suffix, {})
        rows = table.get("rows", [])
        index = 0 if field == "compare" else answer["evidence_ref"][1]
        if index < len(rows):
            # Comparison and transformation rows have their own display subjects.
            rows[index].update({key: value for key, value in common.items() if key != "subject_id"})
    section["request_item_order"] = list(order)
    if fitted_requirements:
        section["tables"].append(_readout_table(section["id"] + "_required_fit_answers", "基準fitと係数族の用途条件への回答",
            [("subject_id", "名指しした基準fit"), ("request_item", "要求項目"), ("requested_definition", "元の要求"),
             ("answer_status", "回答状態"), ("answer_reason", "根拠・未確定の理由"), ("evidence_kind", "根拠の種類"),
             ("evidence", "保存した証拠")], fitted_requirements,
            primary_columns=["subject_id", "requested_definition", "answer_status", "answer_reason", "evidence_kind"]))
    if paths:
        section["tables"].append(_readout_table(section["id"] + "_path_answers", "指定した経路の各点に対する答え",
            _PATH_ANSWER_COLUMNS, paths,
            primary_columns=["subject_id", "path_id", "step", "point", "prediction", "unit", "valid", "reason"], detail="path"))
    if missing:
        section["tables"].append(_readout_table(section["id"] + "_unanswered", "回答記録のない要求項目",
            [("subject_id", "対象式"), ("request_item", "要求項目"), ("answer_available", "回答記録"),
             ("answer_reason", "未回答の理由"), ("requested_definition", "元の要求")], missing,
            primary_columns=["subject_id", "request_item", "answer_reason"]))
    for table in section["tables"]:
        known = {column["key"] for column in table["columns"]}
        if any("saved_answer_id" in row for row in table["rows"]):
            labels = {"request_item": "要求項目", "answer_available": "回答記録の有無", "answer_reason": "回答の理由",
                      "saved_answer_id": "保存回答ID"}
            table["columns"].extend({"key": key, "label": labels.get(key, key)}
                for key in dict.fromkeys(key for row in table["rows"] for key in row) if key not in known)


def _formula_comparison_subjects(view, result, directory=None):
    """Bind both sides to the existing catalog using their frozen declarations."""
    from .formula import coefficient_condition_metadata
    from .hypothesis_storage import unpack_hypotheses

    supplied = {"constraint_application": view["context"]["constraint_application"]} if "constraint_application" in view.get("context", {}) else None
    pool = result.get("comparison_formulas")
    if pool is None:
        return {}
    identifiers = {}
    for index, declaration in enumerate(unpack_hypotheses(pool)):
        fingerprint = value_digest(declaration)
        subject = (declaration.get("source") or {}).get("subject")
        card = next((candidate for candidate in view["candidates"]
            if (candidate.get("declaration_sha256", candidate.get("comparison_declaration_sha256")) == fingerprint)
            or ((candidate.get("record") or {}).get("kind") == "formula_declaration" and value_digest(candidate["record"]) == fingerprint)
            or (subject is not None and candidate.get("subject") == subject
                and (candidate.get("record") or {}).get("source_constraints") == (declaration.get("source") or {}).get("source_constraints")
                and coefficient_condition_metadata(candidate.get("record") or {}, supplied) == (declaration.get("source") or {}).get("metadata"))), None)
        if card is None:
            identifier = declaration["id"]
            if any(candidate["id"] == identifier for candidate in view["candidates"]):
                identifier += "/comparison/" + fingerprint
            card = _declaration_card(identifier, declaration["equation"], declaration["schema"], method="比較対象の宣言式",
                                     origin="Frozen right-hand comparison declaration; no search or fit", declaration=True)
            card.update(record=deepcopy(declaration), original_id=declaration["id"],
                        state_role="比較で指定した式の保存状態", comparison_declaration_sha256=fingerprint)
            saved = next((item for item in result.get("comparison_predictions", []) if item.get("right_index") == index), {})
            if directory is not None and saved.get("outcome") == "ok":
                from .hypotheses import read_prediction_evidence

                root = Path(directory).resolve()
                prediction_path = (root / saved["prediction"]).resolve()
                if not prediction_path.is_relative_to(root):
                    raise ValueError("Comparison Prediction must remain inside its verified formula artifact")
                record, _, _ = read_prediction_evidence(prediction_path)
                card.update(record=record, subject=record["subject"])
            elif saved:
                card["prediction_unavailable_reason"] = saved.get("reason")
            view["candidates"].append(card)
            view["display_ids"].append(identifier)
        identifiers[index] = card["id"]
    return identifiers


def _eiv_measurement_tables(view, result, prefix, *, main=False, original=None):
    """Project the same saved measurement vector, mean, residual and joint covariance."""
    evidence = result["eiv"]
    subject = result.get("candidate_id") or (result.get("prediction_record") or {}).get("id")
    record = result.get("prediction_record") or next((card.get("record") for card in view["candidates"] if card["id"] == subject), None)
    schema = (record.get("applicable_schema") or record.get("schema") or {}) if isinstance(record, dict) else {}
    fields = ("observed_X", "observed_y", "latent_X", "prediction", "residual", "covariance", "sample_ids", "measurement_columns", "latent_input_columns")
    if not schema or any(field not in evidence for field in fields):
        return [_readout_table(prefix + "_eiv_measurements", "元測定と解析内の潜在量への対応",
            [("subject_id", "対象fit"), ("reason", "保存対応の不足")],
            [{"subject_id": subject, "reason": "元測定・潜在量・残差・共分散または凍結座標の保存参照がありません。値を補いません。"}],
            primary_columns=["subject_id", "reason"])]
    definitions = {definition["column"]: definition for definition in [*input_variables(schema), schema["target"]]}
    columns = evidence["measurement_columns"]
    inputs = evidence["latent_input_columns"]
    schemas = {column: {**schema, "target": definitions[column]} for column in columns}
    units = {column: public_unit(schema, definitions[column]) for column in columns}
    original_positions = {column: index for index, column in enumerate(original["input_columns"])} if original else {}
    if original is not None and original["sample_ids"] != evidence["sample_ids"]:
        raise ValueError("Original Train readings differ from the EIV fit rows")
    measurements, covariance = [], []
    for index, sample in enumerate(evidence["sample_ids"]):
        common = {"subject_id": subject, "sample_id": sample,
                  **({"request_item": "fit"} if main else {}),
                  "replicate_site": evidence.get("replicate_sites", [None] * len(evidence["sample_ids"]))[index],
                  "error_group": evidence.get("error_groups", [None] * len(evidence["sample_ids"]))[index],
                  "covariance_kind": evidence.get("covariance_kind"), "scope": evidence.get("inference_scope")}
        for position, column in enumerate(columns):
            target = column == schema["target"]["column"]
            observed = evidence["observed_y"][index] if target else evidence["observed_X"][index][inputs.index(column)]
            mean = evidence["prediction"][index] if target else evidence["latent_X"][index][inputs.index(column)]
            residual = evidence["residual"][index][position]
            values = {"observed": _public_number(observed, schemas[column]), "fitted_mean": _public_number(mean, schemas[column]),
                      "raw_residual": _signed_number(residual, schemas[column])}
            if original is not None:
                values["original_reading"] = (original["target_text"][index] if target
                                              else original["input_text"][index][original_positions[column]])
                values["original_unit"] = original["target_unit"] if target else original["input_units"][column]
            measurements.append({**common, "measurement_column": column, **values, "unit": units[column],
                "mean_role": "解析内のモデル応答" if target else "解析内の潜在真入力",
                "coordinate_role": definitions[column].get("coordinate_role"), "residual_role": "difference",
                "observed_working": observed, "fitted_mean_working": mean, "raw_residual_working": residual,
                "working_unit": evidence.get("measurement_units", {}).get(column),
                "residual_definition": "元測定−解析内の潜在量/モデル平均",
                "conversion_reason": "保存値の公開単位変換を表現できません。working値を参照してください。" if any(value is None for value in values.values()) else None})
            for other_position, other in enumerate(columns):
                working = evidence["covariance"][index][position][other_position]
                converted, reason = None, None
                # Both orders express the same two-axis difference conversion.
                # A representable result must not be lost through a poor intermediate scale.
                for first, second in ((column, other), (other, column)):
                    try:
                        converted = float(output_difference(output_difference(working, schemas[first]), schemas[second]))
                        reason = None
                        break
                    except (ValueError, TypeError, OverflowError) as error:
                        reason = str(error)
                covariance.append({**common, "row_column": column, "column_column": other, "value": converted,
                    "unit": "Δ(" + str(units[column] or "単位不明") + ") · Δ(" + str(units[other] or "単位不明") + ")",
                    "working_value": working, "working_unit": str(evidence.get("measurement_units", {}).get(column)) + " · " + str(evidence.get("measurement_units", {}).get(other)),
                    "conversion_reason": reason})
    tables = [_readout_table(prefix + "_eiv_measurements", "同じ測定IDで読む元測定・潜在量・残差",
        [("subject_id", "対象fit"), ("sample_id", "測定ID"), ("measurement_column", "測定量"),
         *([("original_reading", "原表値"), ("original_unit", "原表単位")] if original is not None else []),
         ("observed", "元の観測値"), ("fitted_mean", "解析内の潜在量/モデル平均"), ("mean_role", "平均の役割"),
         ("raw_residual", "元測定−解析内平均"), ("unit", "物理単位"), ("replicate_site", "反復測定site"),
         ("error_group", "誤差群"), ("conversion_reason", "表示変換の不足")], measurements,
        primary_columns=["sample_id", "measurement_column", "observed", "fitted_mean", "raw_residual", "unit", "conversion_reason"],
        role="answer" if main else "evidence",

        scope="同じTrain測定に対する解析内fitです。latent inputの真値を観測した結果や、新入力での予測精度ではありません。残差は元測定−モデル平均。"),
        _readout_table(prefix + "_eiv_covariance", "同じ測定ID・列順で読む測定誤差の共分散Σ",
        [("subject_id", "対象fit"), ("sample_id", "測定ID"), ("row_column", "Σの行の測定量"), ("column_column", "Σの列の測定量"),
         ("value", "保存共分散（公開単位）"), ("unit", "単位の積"), ("covariance_kind", "既知/反復推定"),
         ("error_group", "誤差群"), ("conversion_reason", "変換不足")], covariance,
        primary_columns=["sample_id", "row_column", "column_column", "value", "unit", "covariance_kind", "conversion_reason"],
        role="evidence",
        scope="各測定ベクトルのjoint共分散です。対角以外を独立誤差へ落とさず、既知値と反復測定からの推定を区別します。係数の共分散や信頼区間ではありません。")]
    if problem := evidence.get("real_problem"):
        response = problem.get("response") or {}
        source_bounds = [{"column": name, "unit": definitions[name].get("unit"), "bounds": bounds}
                         for name, bounds in zip(inputs, problem["source_bounds"], strict=True)]
        tables.append(_readout_table(prefix + "_eiv_conditions", "同じ実測を使うEIVの可行条件",
            [("subject_id", "対象fit"), ("real_problem_sha256", "実測と可行条件の参照"),
             ("source_bounds", "潜在入力の元座標・域"), ("target_bounds", "潜在応答のworking域"),
             ("target_unit", "応答のworking単位"), ("fixed_response_points", "固定応答点数"),
             ("response_enforcement", "応答の適用")],
            [{"subject_id": subject, "real_problem_sha256": evidence["real_problem_sha256"],
              "source_bounds": source_bounds, "target_bounds": problem["target_bounds"], "target_unit": schema["target"].get("unit"),
              "fixed_response_points": len(response.get("points", [])), "response_enforcement": problem["response_enforcement"]}],
            role="condition", scope="潜在行はfitが変数として求めます。固定応答点と可行集合は、初期値を変更しても同じです。"))
    return tables


def _project_analysis(view, item, index):
    """Project an owner's saved answer, never execute or re-estimate it."""
    result = item["result"]
    prefix = f"analysis_{index:03d}"
    request = item.get("request", result.get("request")) or {}
    purpose = request.get("kind")
    titles = {"quantity": "指定した数量はどの値をとるか", "quantity_difference": "同じ観測から推定した二式の数量差はどこまでか",
        "group_fit": "共通の式形と共有・実験別係数を同じTrainでfitする",
        "interval": "指定した数量の条件付き区間はどこまでか",
        "measurement": "明示した追加測定で何を区別・推定できるか", "interpretation": "指定した条件で式はどう応答するか",
        "effects": "保存観測を参照した変化と支持はどうか", "structure": "保存した構造はどう対応するか",
        "formula": "宣言した式・数量・領域について何が分かるか"}
    has_response = any(request.get(key) for key in ("paths", "surfaces", "distance", "sensitivity_fingerprint", "disagreement", "sobol")) or any(
        row.get("paths") for row in result.get("results", []))
    if purpose == "interpretation" and not has_response:
        titles["interpretation"] = "保存した式の構造・成立条件と数学解析"
    title = titles.get(purpose, {"formula.analysis/v2": titles["formula"], "stability": "指定した反復で何が得られたか"}.get(result.get("result_kind")))
    if result.get("eiv"):
        title = "指定した測定誤差モデルでのfit結果はどうか"
    if result.get("kind") == "finite_measurement_plan":
        title = "どの有限測定条件を選んだか"
    section = {"id": prefix, "title": title or item["title"], "status": result.get("outcome"),
               "reason": result.get("reason"), "scope": result.get("scope", result.get("selection_scope", result.get("assumptions"))),
               "requested": bool(request), "request_kind": purpose, "evidence_id": prefix, "tables": [],
               "primary": purpose in titles or result.get("result_kind") in {"formula.analysis/v2", "stability"} or bool(result.get("eiv")) or result.get("kind") == "finite_measurement_plan"}
    tables = section["tables"]
    if (original := result.get("fit_observations")) is not None:
        tables.append(_original_observation_table(prefix + "_original_fit_observations", "Train",
                                                  original["sample_ids"], original, original.get("input_invalid_reason")))

    def add(name, title, columns, rows, **options):
        table = _readout_table(prefix + "_" + name, title, columns, rows, **options)
        if rows:
            tables.append(table)
        return table

    state_columns = [("status", "状態（この解析）"), ("reason", "理由")]

    if purpose == "group_fit":
        from .coordinates import prediction_schema
        from .expressions import equation_text

        declaration, fit = result["declaration"], result.get("fit") or {}
        basis = fit.get("affine_combinations") or {}
        summary, points = [], []
        for row in result["results"]:
            fit_id = row.get("prediction_record", {}).get("id")
            group = row["group"]
            summary.append({"subject_id": row["id"], "fit_subject_id": fit_id, "request_item": "group/" + group,
                "answer_available": True, "group": group, "group_column": declaration["group_column"],
                "shared_coefficients": fit.get("shared"), "group_coefficients": fit.get("by_group", {}).get(group),
                "representative_factors": basis.get("representative_factors"),
                "identified_combinations": {
                    equation_text({"ast": term["expression"], "parameters": {}}, [], parameter_names=True):
                    term["groups"][group] if "groups" in term else term["value"]
                    for term in basis.get("terms", [])
                } or None,
                "fit_risk": declaration["fit_risk"], "problem_sha256": fit.get("problem_sha256"),
                "n_train": len(row["sample_ids"]), "train_rmse": row.get("metrics", {}).get("rmse"),
                "status": row["outcome"], "reason": row["reason"]})
            if "predicted" in row:
                schema = prediction_schema(row.get("prediction_record") or result["request_subjects"][row["id"]])
                for sample, observed, prediction in zip(row["sample_ids"], row["observed"], row["predicted"], strict=True):
                    points.append({"subject_id": row["id"], "fit_subject_id": fit_id, "group": group, "sample_id": sample,
                        "observed": observed, "prediction": prediction, "unit": schema["target"].get("unit"),
                        "state": ("確認した係数の組合せによる凍結式" if basis else "凍結式") if fit_id else "可行な代表係数点"})
        add("group_fit", "共同fitと既知実験用の凍結式",
            [("subject_id", "要求元の式"), ("fit_subject_id", "既知実験用の式"), ("group_column", "実験列"), ("group", "実験ID"),
             ("shared_coefficients", "全Train実験で共有する値"), ("group_coefficients", "この実験の値"), ("fit_risk", "fit目的"),
             ("representative_factors", "代表点の値を表示した因子"), ("identified_combinations", "Trainで定まる係数の組合せ"),
             ("n_train", "実使用Train行"), ("train_rmse", "working座標でのTrain RMSE"), ("problem_sha256", "同じ共同fitの参照"), *state_columns],
            summary, primary_columns=["group", "fit_subject_id", "identified_combinations", "representative_factors",
                                      "shared_coefficients", "group_coefficients", "n_train", "status", "reason"],
            scope=result["scope"])
        add("group_fit_points", "実験ごとの同じTrain行での観測と予測",
            [("subject_id", "要求元の式"), ("fit_subject_id", "既知実験用の式"), ("group", "実験ID"), ("sample_id", "観測ID"),
             ("observed", "観測のworking値"), ("prediction", "予測のworking値"), ("unit", "working単位"), ("state", "予測の係数状態")],
            points, role="evidence", scope="共同fitのTrain行上の予測です。可行な代表係数点は観測から係数を分離できない場合の値です。")

    if purpose == "quantity_difference":
        left, right = result["pair"]
        summary, draws = [], []
        for answer in result["answers"]:
            quantity_id = answer["quantity_id"]
            definition = result["definitions"][quantity_id]
            definitions = definition.get("definitions") or {left: definition["definition"], right: definition["definition"]}
            summary.append({**answer, "request_item": "quantities/" + quantity_id, "answer_available": True,
                "quantity": definition.get("label") or quantity_id, "left_definition": definitions[left],
                "right_definition": definitions[right], "sampling_unit": request["sampling_unit"], "fit_risk": result["fit_risk"],
                "assumptions": request["assumptions"],
                "condition_summary": f"Train / {request['sampling_unit']} / fit {result['fit_risk']} / {request['draws']} draws / {request['confidence_level']:.6g}"})
            for draw in result["draws"]:
                operands = draw.get("operands", {})
                a, b = operands.get(left, {}), operands.get(right, {})
                draws.append({"quantity_id": quantity_id, "draw": draw["index"], "status": draw["status"], "left": left, "right": right,
                    "sampled_units": [result["units"][index]["id"] for index in draw["unit_indices"]],
                    "left_quantity": a.get("quantities", {}).get(quantity_id), "right_quantity": b.get("quantities", {}).get(quantity_id),
                    "left_coefficients": a.get("coefficients"), "right_coefficients": b.get("coefficients"),
                    "left_representative_factors": a.get("representative_factors"),
                    "right_representative_factors": b.get("representative_factors"),
                    "left_reason": a.get("quantity_failures", {}).get(quantity_id) or a.get("reason"),
                    "right_reason": b.get("quantity_failures", {}).get(quantity_id) or b.get("reason"),
                    "difference": draw.get("differences", {}).get(quantity_id), "reason": draw.get("reason")})
        add("quantity_difference", "順序付き数量差と対応再標本化の区間",
            [("quantity", "数量"), ("left", "左式"), ("right", "右式"), ("left_fit_id", "左の基準fit"), ("right_fit_id", "右の基準fit"),
             ("left_definition", "左の数量定義"), ("right_definition", "右の数量定義"), ("left_baseline", "左の基準値"),
             ("right_baseline", "右の基準値"), ("baseline_difference", "左−右の基準差"), ("unit", "差の単位"),
             ("endpoints", "対応drawの区間"), ("sampling_unit", "再標本化単位"), ("fit_risk", "fitで等重みにした対象"), ("confidence_level", "信頼水準"),
             ("successful_draws", "対応値のあるdraw"), ("planned_draws", "予定draw"), ("assumptions", "標本の仮定"), *state_columns],
            summary, primary_columns=["quantity", "left", "right", "left_fit_id", "right_fit_id", "baseline_difference",
                                      "unit", "endpoints", "successful_draws", "planned_draws", "status", "reason"], scope=result["scope"])
        add("paired_draws", "共通drawでの両式の量と差",
            [("quantity_id", "数量"), ("draw", "draw"), ("sampled_units", "選んだ元row/groupの順序"),
             ("left_quantity", "左の量"), ("right_quantity", "右の量"), ("difference", "左−右"),
             ("left_coefficients", "左の再fit係数"), ("right_coefficients", "右の再fit係数"),
             ("left_representative_factors", "左で代表点の値を表示した因子"),
             ("right_representative_factors", "右で代表点の値を表示した因子"),
             ("left_reason", "左の未確定理由"), ("right_reason", "右の未確定理由"), *state_columns],
            draws, role="evidence", scope="各drawで同じ元行または群を同じ順に両式へ渡します。反復は出現順を保持します。")

    if purpose == "interpretation" and result.get("answers"):
        from .question_results import answer_evidence

        path_answers, path_conditions, interval_answers = [], [], []
        analysis_sha256 = item.get("analysis_sha256") or result.get("analysis_sha256")
        for answer in result["answers"]:
            evidence = answer_evidence(result, answer)
            common = {"subject_id": answer["subject_id"], "request_item": answer["request_item"],
                      "saved_answer_id": answer["id"], "analysis_sha256": analysis_sha256,
                      "answer_subject": answer["subject"], "request": answer["request"],
                      "answer_status": answer["status"], "answer_reason": answer["reason"],
                      "answer_available": True, "evidence_kind": answer["evidence_kind"], "evidence_ref": answer["evidence_ref"]}
            if answer["kind"] == "path_execution":
                common["path_id"] = answer["request"]["id"]
                path_conditions.append({"subject_id": common["subject_id"], "path_id": common["path_id"],
                                        "request_item": common["request_item"], "saved_answer_id": common["saved_answer_id"],
                                        "request": common.pop("request")})
                if evidence and "prediction" in evidence:
                    path_answers.extend(_path_answer_rows(common, evidence))
                else:
                    path_answers.append({**common, "reason": answer["reason"], "valid": None})
            elif answer["kind"] == "rational_interval":
                interval_answers.append({**(evidence or {}), **common})
        answer_columns = [("answer_status", "保存回答の状態"), ("answer_reason", "判定の理由"), ("saved_answer_id", "保存回答ID")]
        path_table = add("path_answers", "指定した経路の各点に対する答え", [*_PATH_ANSWER_COLUMNS, *answer_columns], path_answers,
            primary_columns=["subject_id", "path_id", "step", "point", "prediction", "unit", "valid", "reason", "answer_status"],
            detail="path")
        if path_conditions:
            conditions = add("path_conditions", "実行可否を問うた元の経路",
                [("subject_id", "対象式"), ("path_id", "指定経路"), ("request", "指定した条件"),
                 ("saved_answer_id", "保存回答ID")], path_conditions, role="condition")
            path_table["condition_table_ids"] = [conditions["id"]]
        add("rational_interval", "指定した閉区間の定義域と単調性", [("subject_id", "対象式"), *answer_columns,
            ("request", "指定した条件"), ("status", "定義域の判定"), ("monotonicity", "単調性の証拠"), ("scope", "証明の範囲")], interval_answers,
            primary_columns=["subject_id", "request", "status", "monotonicity", "answer_status", "answer_reason"])

    sobol_owners = [result] if "sobol" in result else [owner for owner in result.get("results", []) if "sobol" in owner]
    for owner_index, owner in enumerate(sobol_owners):
        sobol = owner["sobol"]
        rows = [{**row, "subject_id": owner.get("id"), "request_item": "sobol",
                 "status": sobol["outcome"], "request": sobol["request"], "method": sobol["method"]}
                for row in (sobol["rows"] or [{"reason": sobol.get("reason")}])]
        add("sobol" if len(sobol_owners) == 1 else f"sobol_{owner_index}", "宣言した独立入力分布でのSobol感度",
            [("column", "公開入力"), ("first_order", "一次指数"), ("total_order", "全効果指数"),
             ("method", "推定法"), ("request", "分布・標本・seed"), *state_columns],
            rows, scope=sobol["scope"], detail="sobol")

    for key, title in (("distance", "同一の宣言領域における式の距離"),
                       ("sensitivity_fingerprint", "同一の宣言領域における無次元感度・交互作用")):
        if key not in result:
            continue
        saved = result[key]
        rows = [{**row, "request_item": key, "subject_ids": saved["subject_ids"], "answer_cohort_ids": saved["subject_ids"],
                 "request": saved["request"]}
                for row in saved["rows"]]
        subjects = [("left", "左式"), ("right", "右式")] if key == "distance" else [("subject_id", "対象式")]
        add(key, title, [*subjects, ("metric", "量"), ("domain_id", "宣言した領域"), ("derivative_columns", "微分する入力"),
            ("value", "保存値"), ("unit", "単位"), ("n_used", "全式で共通して有効な点数"),
            ("n_total", "宣言点数"), *state_columns], rows,
            scope=saved.get("scope"), detail=key)
        add(key + "_support", "全式の共通有効点と使用した領域",
            [("domain_id", "宣言した領域"), ("derivative_columns", "微分する入力"), ("n_total", "宣言点数"),
             ("n_used", "使用点数"), ("used_point_indices", "使用した格子点番号"), ("valid_counts", "式別有効点数"),
             ("subject_reasons", "式別未計算理由")],
            [{**row, "request_item": key, "subject_ids": saved["subject_ids"]} for row in saved.get("supports", [])], role="evidence")

    for grid_index, grid in enumerate(result.get("disagreement", {}).get("grids", [])):
        condition = {key: grid.get(key) for key in ("axes", "at", "input_units", "input_reading_units", "grid_shape", "surface_identity")}
        condition["axes"] = [{key: axis[key] for key in ("column", "unit")} for axis in grid["axes"]]
        rows = [{**row, "surface_id": grid["surface_id"], "subject_ids": grid["subject_ids"], "unit": grid["unit"],
                 "answer_cohort_ids": grid["subject_ids"], "condition": condition, "weights": grid["weights"],
                 "request_item": "disagreement"} for row in grid["rows"]]
        add(f"disagreement_{grid_index}", "固定した式の重み付き予測標準偏差",
            [("subject_ids", "固定した対象式"), ("input_reading", "指定した入力"), ("point", "公開入力"), ("mean", "重み付き平均"),
             ("spread", "重み付き標準偏差"), ("unit", "単位"), ("weights", "候補重み"),
             ("valid_subject_ids", "有効な候補"), ("valid", "有効性"), ("reason", "無効理由")], rows,
            scope="この固定候補群の予測の広がり。予測区間・精度・実験費用を表さない。", detail="disagreement")

    pattern_rows = [{"subject_id": owner["id"], "request_item": "structure_patterns/" + str(i), **row}
                    for owner in result.get("results", [])
                    for i, row in enumerate((owner.get("public_structure") or {}).get("patterns", []))]
    if pattern_rows:
        add("structure_patterns", "指定した公開座標ASTの部分構造",
            [("subject_id", "式"), ("label", "指定パターン"), ("present", "構造の有無"),
             ("matches", "元ASTで確認した場所と束縛"), ("reason", "未判定の理由")],
            pattern_rows, scope="元の公開座標ASTの照合。構文上の一致と物理機構の判断を区別する。", detail="structure_patterns")

    if result.get("path_bands") or (purpose == "interpretation" and len(result.get("results", [])) > 1):
        owners = {owner["id"]: owner for owner in result["results"]}
        bands = list(result.get("path_bands", []))
        if not bands:
            paths = {}
            for identifier, owner in owners.items():
                for path in owner.get("paths", []):
                    if path.get("path_identity") and path.get("outcome") != "unavailable":
                        paths.setdefault((path["id"], path["path_identity"]), {})[identifier] = path
            request_indices = {spec["id"]: i for i, spec in enumerate(request.get("paths", []))}
            for (name, identity), group in paths.items():
                if group.keys() != owners.keys():
                    continue
                route = next(iter(group.values()))
                bands.append({"path_id": name, "path_identity": identity, "subject_ids": list(owners), "outcome": "ok",
                              "unit": route["unit"], "scope": route.get("scope"), "request_index": request_indices.get(name),
                              "rows": [{"point_index": i, "source_point": point} for i, point in enumerate(route["source_points"])]})
        for band_index, band in enumerate(bands):
            identifiers = band["subject_ids"]
            rate_only = "request_index" in band
            request_item = f"paths/{band['request_index']}" if rate_only and band['request_index'] is not None else "candidate_band"
            binding = {"path_id": band["path_id"], "path_identity": band["path_identity"], "subject_ids": identifiers,
                       "answer_cohort_ids": identifiers, "status": band["outcome"], "request_item": request_item,
                       "analysis_sha256": item.get("analysis_sha256") or result.get("analysis_sha256"), "show_band": not rate_only}
            points = []
            if band["outcome"] == "ok":
                paths = [next(path for path in owners[key]["paths"] if path.get("id") == band["path_id"] and
                              path.get("path_identity") == band["path_identity"])
                         for key in identifiers]
                condition = {key: paths[0].get(key) for key in
                             ("source_columns", "input_units", "at", "direction", "path_unit", "horizontal_scale", "reference_geometry")}
                train = (condition.pop("reference_geometry") or {}).get("ranges", [])
                condition["train_ranges"] = train
                for row in band["rows"]:
                    i = row["point_index"]
                    points.append({**binding, **row, "unit": band["unit"], "step": paths[0]["steps"][i],
                        "point": dict(zip(paths[0]["source_columns"], row["source_point"], strict=True)),
                        "condition": condition, "members": [
                            {"subject_id": identifier, "prediction": path["prediction"][i], "valid": path["valid"][i],
                             "reason": path["invalid_reason"][i], "analytic_derivatives": [
                                 {"columns": d["columns"], "order": d["order"], "unit": d["unit"],
                                  "value": d["values"][i], "valid": d["valid"][i], "reason": d["invalid_reason"][i],
                                  "definition": d.get("definition")} for d in path.get("analytic_derivatives", [])]}
                            for identifier, path in zip(identifiers, paths, strict=True)]})
            else:
                points.append({**binding, "reason": band.get("reason")})
            band_columns = [] if rate_only else [("lower", "候補の最小値"), ("upper", "候補の最大値"),
                                                 ("variance", "候補予測の母分散"), ("valid_subject_ids", "有効な候補")]
            add(f"path_band_{band_index}", "共通経路上の応答と微分" if rate_only else "共通経路上の固定候補範囲",
                [("subject_ids", "固定した対象式"), ("point", "公開入力"), *band_columns, ("members", "各式の保存値"), *state_columns],
                points, scope=band["scope"], detail="candidate_band")

    surface_owners = [(request.get("source_id", result.get("id")), result)] if result.get("result_kind") == "formula.analysis/v2" else [
        (owner["id"], owner) for owner in result.get("results", []) if owner.get("surfaces")]
    surface_subjects = [identifier for identifier, _ in surface_owners]
    for owner_index, (identifier, owner) in enumerate(surface_owners):
        for surface_index, surface in enumerate(owner.get("surfaces", [])):
            if surface.get("outcome") == "unavailable":
                if purpose == "interpretation":
                    add(f"surface_{owner_index}_{surface_index}_unavailable", "指定格子での解析",
                        [("subject_id", "式"), ("surface_id", "格子"), *state_columns],
                        [{"subject_id": identifier, "surface_id": surface["id"],
                          "status": surface["outcome"], "reason": surface["reason"]}])
                continue
            condition = {key: surface[key] for key in ("axes", "at", "input_units", "input_reading_units", "grid_shape", "surface_identity")}
            condition["axes"] = [{key: axis[key] for key in ("column", "unit")} for axis in surface["axes"]]
            contrast = surface.get("interaction")
            if contrast is not None:
                condition.update(reference=contrast["reference"], contrast_meaning=contrast["meaning"])
            request_item = "surfaces/" + str(surface.get("request_index", surface_index))
            fields = ("prediction", "valid", "input_valid", "working_prediction", "working_valid", "input_invalid_reason")
            points = []
            for point_index, point in enumerate(surface["source_points"]):
                row = {"subject_id": identifier, "surface_id": surface["id"], "request_item": request_item,
                    "surface_subject_order": surface_subjects,
                    "point_index": point_index, "point": dict(zip(surface["source_columns"], point, strict=True)),
                    "input_reading": dict(zip(surface["source_columns"], surface["input_readings"][point_index], strict=True)),
                    "unit": surface["unit"], "working_unit": surface["working_unit"], "condition": condition,
                    **{key: surface[key][point_index] for key in fields}}
                if contrast is not None:
                    row.update(contrast=contrast["values"][point_index], contrast_valid=contrast["valid"][point_index],
                        contrast_working=contrast["working_values"][point_index], contrast_unit=contrast["unit"],
                        operands=[{"label": item["label"], "input_reading_units": item["input_reading_units"],
                            **{key: item[key][point_index] for key in
                            ("source_points", "input_readings", "prediction", "valid", "working_prediction", "working_valid",
                             "input_valid", "input_invalid_reason")}}
                            for item in contrast["operands"]])
                points.append(row)
            columns = [("subject_id", "対象式"), ("surface_id", "指定格子"), ("input_reading", "指定した入力"), ("point", "公開入力"),
                       ("prediction", "保存した出力"), ("unit", "出力単位"), ("valid", "有限実行")]
            if contrast is not None:
                columns.extend([("contrast", "四点有限差"), ("contrast_unit", "差の単位"), ("contrast_valid", "差の数値有効性")])
            columns.extend([("input_invalid_reason", "入力の無効理由"), ("condition", "格子の固定条件と入力単位")])
            title = "指定した格子の出力・四点有限差" if contrast is not None else "指定した格子の出力"
            table = f"surface_points_{surface_index}" if owner is result else f"surface_points_{owner_index}_{surface_index}"
            add(table, title, columns, points, scope=surface.get("scope"), detail="surface")
            for derivative_index, derivative in enumerate(surface.get("derivatives", [])):
                rows = [{"subject_id": identifier, "surface_id": surface["id"], "surface_subject_order": surface_subjects,
                         "request_item": request_item,
                         "point_index": i, "point": dict(zip(surface["source_columns"], point, strict=True)),
                         "input_reading": dict(zip(surface["source_columns"], surface["input_readings"][i], strict=True)),
                         "condition": condition, "derivative_columns": derivative["columns"], "order": derivative["order"],
                         "definition": derivative.get("definition"), "expression_latex": derivative.get("expression_latex"),
                         "method": derivative["method"], "unit": derivative["unit"],
                         "value": derivative["values"][i], "valid": derivative["valid"][i],
                         "reason": derivative["invalid_reason"][i]} for i, point in enumerate(surface["source_points"])]
                add(f"surface_partial_{owner_index}_{surface_index}_{derivative_index}", "指定格子上の解析偏微分",
                    [("subject_id", "式"), ("input_reading", "指定した入力"), ("point", "公開入力"), ("derivative_columns", "微分する入力"),
                     ("definition", "解析式"), ("value", "保存値"), ("unit", "単位"), ("valid", "有効性"), ("reason", "理由")],
                    rows, scope=surface.get("scope"), detail="surface_partial")

    def counterexample(name, witness, association):
        bindings = (witness or {}).get("bindings") or {}
        rows = _counterexample_rows(witness or {}, association)
        if not rows:
            return
        add(name, "元の名前・単位で読む厳密な反例",
            [("subject_id", "反例を適用する式"), ("claim", "反例が対象にする主張"), ("kind", "量の役割"), ("side", "値・係数の対象"),
             ("point", "比較する点"), ("name", "公開入力・係数・式"), ("exact_value", "保存された厳密値"),
             ("unit", "単位"), ("coordinates", "表示座標"), ("conversion_reason", "公開変換できない理由")], rows,
            primary_columns=[*(["subject_id"] if association.get("subject_id") else []),
                "claim", "kind", "side", "point", "name", "exact_value", "unit", "coordinates", "conversion_reason"],
            scope=bindings.get("arithmetic", "保存された厳密反例。Float実行や観測精度とは別です。"))
        feasibility = deepcopy(bindings.get("feasibility") or {})
        statuses = feasibility.pop("coefficient_admissibility", {}) or {}
        def side_name(side):
            return "対象の式" if association.get("witness_subject_id") else str(side)
        add(name + "_membership", "この反例が満たす元の領域・係数条件",
            [("subject_id", "反例を適用する式"), ("claim", "対象の主張"), ("requested_input_domain", "要求した入力域"), ("original_guard_status", "元式guard"),
             ("coefficient_status", "元の係数可行性"), ("membership_scope", "確認した範囲")],
            [{**association, **feasibility, "subject_bindings": deepcopy(bindings.get("subject_bindings")),
              "coefficient_membership_statuses": statuses,
              "original_guard_status": "; ".join(side_name(side) + ": " + str(status) for side, status in (feasibility.get("original_guards") or {}).items()),
              "coefficient_status": "; ".join(side_name(side) + ": " + str(status.get("status") if isinstance(status, dict) else status)
                                                 for side, status in statuses.items())}],
            primary_columns=[*(["subject_id"] if association.get("subject_id") else []),
                "claim", "requested_input_domain", "original_guard_status", "coefficient_status", "membership_scope"],
            scope="元の主張と反例の可行性に関する保存根拠。外側proxyの反例を元族へ移しません。")
    if result.get("kind") == "finite_measurement_plan":
        add("plan", "明示的に選んだ測定計画", [("measurement_id", "選択条件ID"), ("reason", "選択理由")],
            [{"measurement_id": identifier, "reason": result.get("reason")} for identifier in result["ids"]],
            primary_columns=["measurement_id", "reason"],
            scope="計画の保存はモデル採用・測定実施・観測取得ではありません。")

    if result.get("result_kind") == "formula.analysis/v2":
        comparison_subjects = _formula_comparison_subjects(view, result, item.get("formula_directory"))
        identifier = request.get("source_id", result.get("id"))
        structure = result.get("structure")
        if structure is not None:
            missing = result.get("missing_parameters", [])
            card = next((card for card in view["candidates"] if card["id"] == identifier), {})
            output = card.get("equation_output") or {}
            readable = output.get("readable") or {}
            active = set(output.get("active_inputs", []))
            variables = [{"name": symbol["name"], "unit": symbol.get("unit")} for symbol in readable.get("symbols", [])
                         if symbol.get("kind") == "input" and symbol.get("name") in active]
            add("formula_structure", "宣言式の構造と数値利用の準備状態",
                [("subject_id", "対象式"), ("variables_display", "表示式の入力・単位"), ("variable_coordinates", "表示式の入力座標"),
                 ("variables", "宣言ASTの変数ID"), ("parameters", "使用係数"),
                 ("operators", "演算"), ("n_nodes", "宣言座標のAST節点数"), ("n_parameters", "自由係数数"),
                 ("arithmetic", "数式の意味"), ("input_mapping", "保存された入力変換"),
                 ("missing_parameters", "式全体の数値実行に明示bindする係数")],
                [{"subject_id": identifier, **deepcopy(structure),
                  "variables_display": " / ".join(variable["name"] + " [" + str(variable["unit"] or "単位不明") + "]" for variable in variables),
                  "display_variables": variables,
                  "variable_coordinates": {"public": "公開入力座標", "working": "作業入力座標"}.get(readable.get("coordinates"), "保存式の座標を参照"),
                  "input_mapping": deepcopy(card.get("mappings")),
                  "missing_parameters": deepcopy(missing)}],
                primary_columns=["subject_id", "variables_display", "variable_coordinates", "missing_parameters"],
                scope="式の構造は係数値や観測なしで読めます。未要求の数値照会を未回答にはせず、未値係数は仮値で埋めません。")
            add("formula_parameters", "宣言した係数の値・役割・単位",
                [("subject_id", "対象式"), ("name", "係数"), ("role", "固定/自由の宣言"),
                 ("value", "保存係数値"), ("value_status", "値の指定状態"), ("unit", "係数単位"), ("bounds", "宣言上下限")],
                [{"subject_id": identifier, **deepcopy(parameter)} for parameter in card.get("parameters", [])],
                primary_columns=["subject_id", "name", "role", "value", "value_status", "unit", "bounds"],
                scope="宣言した値と単位です。観測からの推定値や物理量の同定を表しません。")
            units = result.get("coefficient_units") or {}
            add("formula_units", "構造的な単位解析への回答",
                [("subject_id", "対象式"), ("status", "構造的単位解析の状態"), ("units_display", "宣言単位に対する追加推定"), ("units", "追加で導けた係数単位"),
                 ("basis", "根拠と限界"), ("reason", "理由")],
                [{"subject_id": identifier, **deepcopy(units), "units_display":
                    "; ".join(str(name) + ": " + str(unit) for name, unit in (units.get("units") or {}).items())
                    or "宣言単位からの追加推定なし"}] if units else [],
                primary_columns=["subject_id", "status", "units_display", "reason"],
                scope="追加推定のunitsが空でも、宣言済み係数単位が無いという意味ではありません。")
            add("formula_parts", "部分式の構造と単位",
                [("subject_id", "対象式"), ("name", "部分式名"), ("formula", "元の部分式"),
                 ("role", "構文上の役割"), ("sign", "符号"), ("unit", "部分式の単位"), ("unit_evidence", "単位の根拠")],
                [{"subject_id": identifier, **{key: deepcopy(part.get(key)) for key in
                    ("id", "name", "formula", "role", "sign", "unit", "unit_evidence")}} for part in result.get("parts", [])],
                role="evidence", scope="元ASTの構造的分解です。物理機構や観測上の寄与率を推測しません。")
        transformed = []
        source_card = next((card for card in view["candidates"] if card["id"] == identifier), {})
        source_record = source_card.get("record") or {}
        transformation_schema = (source_record.get("applicable_schema") or source_record.get("schema")
            or (source_record.get("formal_declaration") or {}).get("schema")
            or source_card.get("applicable_schema") or view.get("context") or {})
        transformation_owner = item.get("analysis_sha256") or result.get("analysis_sha256")
        if transformation_owner is None and item.get("formula_directory") is not None:
            transformation_owner = digest(Path(item["formula_directory"]) / "result.json")
        for value in [*result.get("transformations", []), *result.get("reductions", [])]:
            card = next((c for c in view["candidates"] if transformation_owner and value.get("formula")
                and c.get("source", {}).get("formula") == value["formula"]
                and ((c.get("record") or {}).get("applicable_schema") or (c.get("record") or {}).get("schema")
                     or c.get("applicable_schema") or view.get("context") or {}) == transformation_schema
                and any(saved.get("analysis_sha256") == transformation_owner and saved.get("equation") == value.get("equation")
                        for saved in c.get("interpretations", []))), None)
            if card is not None and source_card and card is not source_card and value.get("outcome") == "ok":
                origin = {"subject_id": identifier, "kind": value["kind"]}
                if value.get("parent_equation_sha256"):
                    origin["parent_equation_sha256"] = value["parent_equation_sha256"]
                if value.get("removed_parts"):
                    origin["removed_parts"] = [{key: deepcopy(part[key]) for key in
                        ("id", "name", "formula", "role", "sign", "unit", "ast_path") if key in part}
                        for part in value["removed_parts"]]
                    origin["removed_parts_coordinates"] = "working"
                if value.get("fixed_parameters"):
                    origin["fixed_parameters"] = deepcopy(value["fixed_parameters"])
                card.setdefault("figure_origin", origin)
            output = (equation_outputs(value["equation"], transformation_schema, declaration=True, include_parts=False)
                      if value.get("equation") else {})
            preservation = value.get("domain_preservation") or {}
            transformed.append({"kind": value.get("kind"), "status": value.get("outcome"),
                                "reason": value.get("reason"), "source_subject_id": identifier,
                                "subject_id": card["id"] if card else identifier,
                                "subject_role": "保存された派生式" if card else "変形元（変形式は別の保存状態）",
                                "formula": value.get("formula"), "analysis_sha256": transformation_owner,
                                "equation_sha256": value_digest(value["equation"]) if value.get("equation") else None,
                                "schema_sha256": value_digest(transformation_schema),
                                "equation": value.get("display_expression") if value.get("kind") == "cse" else output.get("public_display_text"),
                                "definitions": deepcopy(value.get("display_definitions", value.get("definitions"))),
                                "symbol_bindings": deepcopy(value.get("display_symbol_bindings")),
                                "coordinates": value.get("display_coordinates", "public inputs and output; original coefficient meanings"),
                                "conditions": "; ".join(output.get("public_domain_conditions", output.get("domain_conditions", []))),
                                "domain_preservation": deepcopy(value.get("domain_preservation")),
                                "domain_preservation_display": {"proved": "元の実数域を保持", "refuted": "元の有効点を除く反例あり",
                                    "unknown": "元の実数域を保持するか未確定"}.get(preservation.get("status")),
                                "scope": value.get("equivalence_scope", value.get("scope"))})
        add("transformations", "元の条件を保つ数式変形", [("kind", "変形"), ("subject_id", "式ID"), ("subject_role", "式IDの役割"),
            ("source_subject_id", "変形元の式ID"), ("equation", "保存した変形式"), ("definitions", "変形に使った記号の定義"),
            *state_columns, ("conditions", "元の成立条件"), ("domain_preservation_display", "元の実数域を保持するか"),
            ("domain_preservation", "元の実数域の保存根拠・反例"), ("scope", "範囲")], transformed,
            primary_columns=["kind", "subject_id", "subject_role", "equation", *(["definitions"] if any(row["definitions"] for row in transformed) else []),
                             "status", "reason", "conditions", *(["domain_preservation_display"]
                                if any(row["domain_preservation"] for row in transformed) else [])])
        boundary_card = next((card for card in view["candidates"] if card["id"] == identifier), {})
        boundary_symbols = {symbol["id"]: symbol for symbol in
            ((boundary_card.get("equation_output") or {}).get("readable") or {}).get("symbols", [])
            if symbol.get("kind") == "input"}
        boundary_rows = []
        for boundary_index, value in enumerate(result.get("boundaries", [])):
            display = deepcopy(value.get("effective_request", value.get("request_public", value.get("request", {}))))
            input_bindings = {**boundary_symbols, **{binding["id"]: binding for binding in value.get("symbol_bindings", {}).values()
                if binding.get("kind") == "input" and "id" in binding}}
            symbol = input_bindings.get((value.get("request") or {}).get("variable"))
            if value.get("operation") is not None:
                display.setdefault("kind", value["operation"])
            if symbol is not None:
                display.update(variable=symbol["name"], input_unit=symbol.get("unit"))
            fixed = (value.get("request") or {}).get("at")
            if fixed:
                display["at"] = {input_bindings[name]["name"] if name in input_bindings else name: deepcopy(point) for name, point in fixed.items()}
                display["at_input_units"] = {input_bindings[name]["name"] if name in input_bindings else name:
                    input_bindings.get(name, {}).get("unit") for name in fixed}
            if value.get("coordinates") is not None:
                display["coordinates"] = value["coordinates"]
            if "value" in display and not isinstance(display["value"], dict):
                display["value_unit"] = value.get("output_unit")
            kind = {"limit": "極限", "derivative": "導関数", "series": "級数", "roots": "根", "extrema": "極値", "integral": "定積分"}.get(display.get("kind"), "数学要求")
            variable = str(display.get("variable", "変数未指定")) + " [" + str(display.get("input_unit") or "単位不明") + "]"
            details = [variable]
            if "point" in display:
                details.append("点=" + str(display["point"]))
            if "interval" in display:
                details.append("区間=" + json.dumps(display["interval"], ensure_ascii=False, allow_nan=False))
            if "side" in display:
                details.append({"+": "右側から", "-": "左側から", "+-": "両側から"}.get(display["side"], str(display["side"])))
            if "order" in display:
                details.append("次数=" + str(display["order"]))
            if "value" in display:
                details.append("式の値=" + str(display["value"]) + " [" + str(display.get("value_unit") or "単位不明") + "]")
            if display.get("at"):
                details.append("固定: " + "; ".join(str(name) + "=" + str(point) + " [" +
                    str(display["at_input_units"].get(name) or "単位不明") + "]" for name, point in display["at"].items()))
            coordinates = {"public source inputs and public output": "公開入力・公開出力座標"}.get(
                display.get("coordinates"), display.get("coordinates"))
            if coordinates:
                details.append(coordinates)
            answer = value.get("display_expression")
            if derivative := value.get("display_derivative"):
                answer = {"形式微分（成立証明とは別）": value.get("display_expression"),
                          "古典導関数の枝": [{"式": branch["expression"], "域": branch["domain"]}
                                             for branch in derivative.get("branches", [])],
                          "接合点の確認値": [{"点": point["point"], "値": point["value"]}
                                               for point in derivative.get("point_checks", []) if point.get("outcome") == "proved"],
                          "成立域": derivative.get("domain"), "証拠付き除外域": derivative.get("excluded_domain"),
                          "未証明域": derivative.get("unknown_domain")}
            if value.get("display_result") is not None:
                answer = {{"locations": "位置", "values": "値", "minimum": "最小値", "maximum": "最大値"}.get(key, key): item
                          for key, item in value["display_result"].items()}
            elif value.get("display_partial_result") is not None:
                answer = deepcopy(value["display_partial_result"])
            elif answer is None and value.get("expression") is not None:
                answer = {"計算用表現（元記号表示は未保存）": value["expression"]}
            if cases := value.get("display_coefficient_cases"):
                answer = {"係数条件ごとの根": [{"係数条件": case["condition"], "根の集合": case["roots"]}
                                                  for case in cases],
                          "全場合を解明": value.get("coefficient_cases_complete")}
            target = next((symbol for symbol in ((boundary_card.get("equation_output") or {}).get("readable") or {}).get("symbols", [])
                           if symbol.get("kind") == "target"), {})
            output_quantity = str(target.get("name", "出力")) + " [" + str(value.get("output_unit") or "単位不明") + "]"
            order = (value.get("request") or {}).get("order", 1)
            quantity = ("d" + ("^" + str(order) if order != 1 else "") + "(" + output_quantity + ") / d(" + variable + ")" +
                        ("^" + str(order) if order != 1 else "") if display.get("kind") == "derivative" else
                        "∫ " + output_quantity + " d(" + variable + ")" if display.get("kind") == "integral" else
                        "位置: " + variable + " / 値: " + output_quantity if display.get("kind") == "extrema" else
                        variable if display.get("kind") == "roots" else output_quantity)
            boundary_rows.append({**deepcopy(value), "subject_id": identifier, "request_item": "boundaries/" + str(boundary_index),
                "request_display": display, "answer_display": answer, "answer_quantity_display": quantity,
                "question_title": kind + " · " + " / ".join(details), "status": value.get("outcome")})
        add("boundaries", "境界・根・極値への答え", [("subject_id", "対象式"), ("request_display", "元の名前・単位で読む問い"),
            ("answer_display", "元の記号で読む答え"), ("answer_quantity_display", "答えの数量・単位（公開座標）"),
            ("request", "計算用の要求"), ("request_public", "元の公開要求"), ("expression", "計算用の答え"),
            *state_columns, ("display_admissible_domain", "元の記号で読む数学的成立域"),
            ("display_effective_domain", "解析対象域（要求区間と元条件）"),
            ("admissible_domain", "計算用の数学的成立域"), ("guards", "条件"),
            ("declared_input_domains", "宣言した適用域"), ("meaning", "解釈範囲")], boundary_rows,
            primary_columns=["subject_id", "request_display", "answer_display", "answer_quantity_display", "status", "reason", "display_effective_domain"])
        for equivalence_index, equivalence in enumerate(result.get("equivalence", [])):
            answer = _equality_row({**equivalence, "left": request.get("source_id", result.get("id")),
                "original_right_id": equivalence.get("right"), "right": comparison_subjects.get(equivalence.get("right_index"), equivalence.get("right")),
                "status": equivalence.get("outcome"), "request_item": "compare/" + str(equivalence_index)})
            add(f"equivalence_{equivalence_index}", "同値・反例・未確定", [("right", "比較対象"), ("equality_status_display", "共通実定義域での値の等しさ"),
                ("whole_domain_substitution_display", "指定D全域での代替可否"), ("whole_domain_definition", "D全域で両式が定義される根拠"),
                ("comparison_domain", "明示した比較領域Dと単位"),
                ("coefficient_scope_display", "係数の比較範囲"),
                ("mathematical_equality", "共通実数域での値の等しさ（未確定は空欄）"), ("equality_evidence", "方式・根拠・反例"),
                ("same_guard_descriptions", "guard構文の記述一致"),
                ("same_bound_domain_conditions", "束縛係数での元実数域条件の一致"),
                ("domain_evidence", "左・右の領域条件と係数scope"), ("domain_equivalence", "領域比較"),
                ("family_equivalence", "同じ係数座標での族の対応"), ("finite_tolerance_display", "指定有限点の許容判定"),
                ("finite_tolerance_answers", "許容判定の保存根拠"), ("request", "元の比較要求"),
                ("scope", "成立範囲"), *state_columns], [answer],
                primary_columns=["right", "equality_status_display", *(["whole_domain_substitution_display"] if equivalence.get("comparison_domain") else []),
                                 "coefficient_scope_display", "same_bound_domain_conditions", "domain_equivalence", "reason",
                                 *(["finite_tolerance_display"] if answer["finite_tolerance_display"] else [])])
            association = {"left": request.get("source_id", result.get("id")),
                "right": comparison_subjects.get(equivalence.get("right_index"), equivalence.get("right")),
                "request_item": "compare/" + str(equivalence_index), "claim": "共通実定義域で両式の値は一致するか"}
            counterexample(f"equivalence_{equivalence_index}_counterexample",
                           (equivalence.get("equality_evidence") or {}).get("counterexample"), association)
            for side, definition in (equivalence.get("whole_domain_definition") or {}).items():
                counterexample(f"equivalence_{equivalence_index}_{side}_domain_counterexample", definition.get("counterexample"),
                               {**association, "subject_id": association[side], "witness_subject_id": association[side],
                                "claim": side + "の式は指定D全域で定義されるか"})
            for sample_index, sample in enumerate(equivalence.get("sampled_comparisons", [])):
                count = len(sample.get("difference", []))
                path = next((p for p in result.get("paths", []) if p.get("id") == sample.get("path_id")), {})
                numerical = sample.get("numerical_agreement")
                tolerance_columns = [("within_tolerance", "許容内か"), ("working_allowance", "計算座標の許容幅"),
                    ("working_difference", "計算座標の左−右"), ("tolerance_working_unit", "許容幅と差の計算単位")] if numerical else []
                add(f"equivalence_points_{equivalence_index}_{sample_index}", "同じ有限点での値と差", [("point", "公開入力"),
                    ("left", "左の値"), ("right", "右の値"), ("difference", "左−右"),
                    ("left_valid", "左式の元条件で数値有効"), ("right_valid", "右式の元条件で数値有効"),
                    ("comparison_domain_valid", "指定した比較域D内"),
                    ("valid", "差の数値有効性"), ("reason", "理由"), *tolerance_columns],
                    [{"point": path.get("source_points", [None] * count)[i], "request_item": association["request_item"],
                      "pair_left": association["left"], "pair_right": association["right"], "unit": sample.get("unit"),
                      "path_id": sample.get("path_id"), "step": path.get("steps", [None] * count)[i],
                      "comparison_domain": equivalence.get("comparison_domain"),
                      **{key: path.get(key) for key in ("path_unit", "at", "direction", "input_units", "source_columns", "path_identity")},
                      **{key: sample.get(key, [None] * count)[i] for key in ("left", "right", "difference", "valid", "left_valid", "right_valid", "comparison_domain_valid")},
                      **({"within_tolerance": numerical["within_tolerance"][i], "working_allowance": numerical["working_allowance"][i],
                          "working_difference": sample["working_difference"][i], "tolerance_working_unit": numerical["working_unit"]} if numerical else {}),
                      "reason": sample.get("invalid_reason", [None] * count)[i]} for i in range(count)],
                    scope=sample.get("scope", "保存有限点の比較。点間・全域の同値証明ではありません。"), role="evidence", detail="sampled_comparison")
        add("properties", "指定した領域・係数族についての性質", [("id", "問いID"), ("claim", "問い・主張"),
            ("status_display", "主張の結論"), ("reason", "理由"), ("method", "根拠・方法"),
            ("domain_display", "元記号・単位での検査領域"), ("domain_scope_display", "検査領域と元の要求の関係"), ("claim_scope_display", "結論の対象範囲"), ("coefficient_scope_display", "係数の範囲"),
            ("request", "元の要求"), ("status", "保存状態"), ("domain", "元の記号による領域"),
            ("symbol_bindings", "記号と元の名前・単位の対応"), ("coefficient_scope", "保存した係数scope"),
            ("domain_policy", "全域／admissible域"), ("declared_domain_defined", "元の全域で定義されるか"),
            ("counterexample", "元の主張を破るwitness"), ("scope", "限界・範囲")],
            [_property_row({**value, **({"subject_id": request["source_id"]} if request.get("source_id") else {})}) for value in result.get("properties", [])],
            primary_columns=["claim", "status_display", "coefficient_scope_display", "domain_display", "domain_scope_display", "reason"])
        for property_index, value in enumerate(result.get("properties", [])):
            counterexample(f"property_{property_index}_counterexample", value.get("counterexample"),
                {"subject_id": request.get("source_id", result.get("id")), "request_item": "properties/" + str(property_index),
                 "witness_subject_id": request.get("source_id", result.get("id")),
                 "claim": _property_row(value)["claim"]})
        add("formula_quantities", "観測なしの数量定義と点値", _quantity_columns(),
            [_quantity_row(value) for value in result.get("quantities", [])],
            primary_columns=["quantity_display", "calculation_display", "value_display", "unit", "status_display", "reason"],
            scope="係数宣言からの数量です。観測による推定・CIではなく、未値を仮値で埋めません。")
        add("parameter_maps", "宣言した係数数量への写像", [("id", "数量ID"), ("expression", "数量の定義"),
            ("value", "保存点値"), ("valid", "数値有効性"), ("unit_evidence", "単位の根拠"),
            ("inverse", "明示した逆写像"), ("guards", "成立条件"), ("scope", "範囲")],
            [{key: value.get(key) for key in ("id", "expression", "value", "valid", "unit_evidence", "inverse", "guards", "scope")}
             for value in result.get("parameter_maps", [])],
            primary_columns=["id", "expression", "value", "valid", "guards"])
        dimensionless = result.get("dimensionless")
        if isinstance(dimensionless, dict):
            names = dimensionless.get("quantities", [])
            add("dimensionless", "無次元量の基底（物理法則ではない）",
                [("basis", "保存基底番号"), *[(name, name + "の指数") for name in names], *state_columns, ("meaning", "意味")],
                [{"basis": i, **dict(zip(names, powers, strict=True)), "status": dimensionless.get("outcome"),
                  "meaning": dimensionless.get("meaning")} for i, powers in enumerate(dimensionless.get("powers", []), 1)]
                or [{"status": dimensionless.get("outcome"), "reason": dimensionless.get("reason")}],
                primary_columns=["basis", *names, "status", "reason"])
        for perturbation_index, value in enumerate(result.get("perturbations", [])):
            changes = value.get("changes", {})
            if value.get("paths"):
                changes = {path["path_id"]: path for path in value["paths"]}
            if value.get("kind") == "syntactic_cancellation":
                changes = {value.get("path_id", "path"): value}
            rows = [{"kind": value.get("kind"), "condition": label, "point_index": i,
                     "value": number, "valid": change.get("valid", [False] * len(change.get("values", [])))[i],
                     "unit": change.get("unit", value.get("unit")), "request": value.get("request"),
                     "meaning": change.get("meaning", value.get("meaning", value.get("scope")))}
                    for label, change in changes.items() for i, number in enumerate(change.get("values", []))]
            add(f"perturbations_{perturbation_index}", "明示した有限変化／構文依存の相殺",
                [("kind", "数量の種類"), ("condition", "条件・経路"), ("point_index", "保存点"),
                 ("value", "保存値"), ("unit", "単位"), ("valid", "有効性"), ("request", "明示要求"), ("meaning", "意味")], rows,
                primary_columns=["kind", "condition", "point_index", "value", "unit", "valid"],
                scope="有限差・構文相殺・確率区間・数値誤差上界を混同しません。")
        terminal = []
        for field in ("paths", "surfaces"):
            for index, value in enumerate(result.get(field, [])):
                if value.get("outcome") != "unavailable":
                    continue
                terminal.append({"subject_id": request.get("source_id", result.get("id")),
                    "request_item": field + "/" + str(value.get("request_index", index)),
                    "kind": field, "id": value.get("id"), "status": value.get("outcome", "ok"),
                    "reason": value.get("reason"), "missing_parameters": value.get("missing_parameters"),
                    "request": value.get("request"), "answer_available": True})
        terminal.extend({"subject_id": request.get("source_id", result.get("id")), **deepcopy(value),
                         "status": value.get("outcome"), "answer_available": True}
                        for value in result.get("stability_components", []))
        add("numerical_requests", "指定した数値照会への回答・値不足の理由",
            [("subject_id", "対象式"), ("request_item", "要求項目"), ("status", "保存された回答状態"),
             ("reason", "値を出せない理由"), ("missing_parameters", "明示値が必要な係数"),
             ("request", "指定した照会"), ("answer_available", "回答記録の有無")], terminal,
            primary_columns=["subject_id", "request_item", "status", "reason", "missing_parameters"],
            scope="unavailableは照会に必要な値がないという回答です。式が偽であることや、未要求を意味しません。")
        for stability_index, value in enumerate(result.get("stability", [])):
            count = len(value.get("working_float", []))
            path = next((row for row in result.get("paths", []) if row.get("id") == value.get("path_id")), {})
            add(f"roundoff_{stability_index}", "同じbinary入力でのFloatと高精度参照", [("path_id", "経路"),
                ("point_index", "保存点番号"), ("float", "元Float値"), ("reference", "高精度参照"),
                ("signed_error", "Float−参照"), ("unit", "数量単位"), ("valid", "参照の有効性"),
                ("reason", "理由")], [{"path_id": value.get("path_id"), "point_index": i,
                    "subject_id": request.get("source_id", result.get("id")), "request_item": "stability/precision",
                    "step": path.get("steps", [None] * count)[i], "point": path.get("source_points", [None] * count)[i],
                    **{key: path.get(key) for key in ("path_unit", "at", "direction", "input_units", "source_columns", "path_identity")},
                    "float": value["working_float"][i], "reference": value.get("reference", [None] * count)[i],
                    "signed_error": value.get("signed_error", [None] * count)[i], "unit": value.get("unit"),
                    "valid": value.get("reference_valid", [False] * count)[i],
                    "reason": value.get("reason", [None] * count)[i] if isinstance(value.get("reason"), list) else value.get("reason")}
                    for i in range(count)], primary_columns=["path_id", "point_index", "float", "reference", "signed_error", "unit", "valid", "reason"],
                scope=value.get("scope", "元Predictionの修復や全領域の誤差保証ではありません。"), detail="roundoff")

    if result.get("runs") is not None:
        if result.get("counts"):
            add("experiment_summary", "予定した反復に何が保存されたか",
                [("scheduled", "予定run数"), ("completed", "完了・部分完了run数"), ("valid", "適格な代表を保存したrun数"),
                 ("failed", "未完了・未実行run数"), ("final_accessed", "この反復でFinalを開いたか")],
                [{**result["counts"], "final_accessed": result.get("final_accessed")}],
                primary_columns=["scheduled", "completed", "valid", "failed", "final_accessed"],
                scope="個々のrun状態とともに読む実行記録です。反復頻度は真式の確率や予測保証ではありません。")
        plan = (result.get("assumptions") or {}).get("plan") or {}
        add("repetition_conditions", "親の観測と予定した反復条件",
            [("mode", "変える対象"), ("unit", "Train再標本の単位"), ("resample_seeds", "予定した再標本seed"),
             ("search_seeds", "予定した探索seed"), ("operation", "各runの処理"), ("selection_scope", "共通に固定した観測"),
             ("fit_source", "準備時に固定したStudyと対象状態のhash"),
             ("uncertainty", "この反復が答える範囲")],
            [{**{key: deepcopy(plan.get(key)) for key in ("mode", "unit", "resample_seeds", "search_seeds", "operation")},
              "selection_scope": "親のSelectionを全runで固定。独立した反復検証ではありません。",
              "fit_source": deepcopy(result.get("fit_source")),
              "uncertainty": (result.get("assumptions") or {}).get("uncertainty")}], role="condition")
        add("runs", "全予定の実行と失敗", [("run_id", "実行ID"), ("resample_seed", "Train再標本seed"),
            ("search_seed", "探索seed"), ("status", "実行状態"), ("reason", "理由"), ("data_use", "実使用した観測の参照")],
            [{key: run.get(key) for key in ("run_id", "resample_seed", "search_seed", "status", "reason", "data_use")}
             for run in result["runs"]], scope=result.get("assumptions", ""), role="evidence")
        add("train_draws", "再標本化したTrainの行対応", [("resample_seed", "Train再標本seed"),
            ("source_sample_ids", "元観測のID"), ("sample_ids", "各抽出で使うID"),
            ("occurrences", "再標本化の出現順"), ("groups", "抽出後の独立群")],
            [{"resample_seed": seed, **draw} for seed, draw in result["draws"].items()], role="evidence")
        add("families", "構造族の出現（真式確率ではない）", [("family", "保存族"), ("n", "出現数"),
            ("denominator", "全予定run数"), ("subject_ids", "保存式ID"), ("meaning", "意味")],
            [{"family": i, **family} for i, family in enumerate(result.get("families", []), 1)],
            primary_columns=["family", "n", "denominator", "subject_ids", "meaning"], detail="recurrence")
        if saved := result.get("structure_patterns"):
            add("pattern_frequency", "予定runでの手法別パターン出現",
                [("method", "手法"), ("label", "明示パターン"), ("n_present", "一致"), ("n_absent", "不一致"),
                 ("n_scheduled", "予定"), ("n_unknown", "未判定"), ("n_failed", "失敗"),
                 ("n_not_run", "未実行"), ("n_no_representative", "適格式なし"), ("rate", "全件判定時の頻度"),
                 ("rate_lower", "確認済みの割合"), ("rate_upper", "未確認を含む可能範囲の上端")],
                [{**row, "mode": saved["mode"], "request_item": "structure_frequency"} for row in saved["rows"]],
                scope="手法ごとの固定代表を同じ規則で照合。分母は全予定runで、未判定は不一致に数えない。", detail="structure_frequency")
            add("pattern_run_evidence", "各反復で保存された式とパターン照合",
                [("run_id", "実行"), ("method", "手法"), ("subject_id", "固定式"), ("status", "状態"),
                 ("reason", "理由"), ("evidence", "元ASTでの照合と根拠")],
                [{**row, "run_id": run["run_id"], "request_item": "structure_frequency",
                  "search_seed": run["search_seed"], "resample_seed": run["resample_seed"]}
                 for run in result["runs"] for row in run.get("structure_patterns", [])], role="evidence")

    eiv = result.get("eiv")
    if eiv:
        tables.extend(_eiv_measurement_tables(view, result, prefix, main=True))
        subject = result.get("candidate_id") or (result.get("prediction_record") or {}).get("id")
        card = next((card for card in view["candidates"] if card["id"] == subject), {})
        error_origin = {"known": "joint測定誤差Σは既知", "replicates": "joint測定誤差Σは反復測定から推定"}.get(
            eiv.get("covariance_kind"), "測定誤差の由来は保存条件を確認")
        add("fit_coefficients", "このTrain fitで保存した係数点", [("subject_id", "対象fit"), ("name", "係数"),
            ("value", "推定した保存値"), ("unit", "係数の単位"), ("bounds", "元の宣言範囲"), ("role", "固定/自由/共有")],
            [{"subject_id": subject, "request_item": "fit", "condition_summary": "Train / 固定構造 / " + error_origin,
              **deepcopy(parameter)} for parameter in card.get("parameters", [])],
            primary_columns=["subject_id", "name", "value", "unit", "role"],
            scope="保存した測定誤差モデルとTrainに条件付く係数点です。係数CIや物理機構の成立ではありません。")
        solver = eiv.get("solver", {})
        add("solver", "fit実行と可行性（科学的支持とは別）", [("subject_id", "対象のfit"), ("success", "solver収束"),
            ("feasible", "可行性"), ("response_feasible", "応答要求の可行性"), ("message", "終了理由"),
            ("estimand", "推定対象"), ("covariance_kind", "測定誤差の由来")],
            [{"subject_id": subject, "request_item": "fit", **solver, "response_feasible": eiv.get("response_feasible"),
              "estimand": eiv.get("estimand"), "covariance_kind": eiv.get("covariance_kind")}],
            primary_columns=["subject_id", "success", "feasible", "response_feasible", "estimand", "covariance_kind"],
            scope=eiv.get("meaning", result.get("meaning", "")))
        for column_index, column in enumerate(eiv.get("measurement_columns", [])):
            values = eiv.get("whitened_residual", [])
            add(f"measurement_residual_{column_index}", "EIV joint白色化測定残差: " + column,
                [("subject_id", "対象のfit"), ("point_index", "保存Train行番号"), ("sample_id", "観測ID"), ("measurement_column", "測定列"),
                 ("value", "joint白色化残差"), ("unit", "単位"), ("valid", "有効性")],
                [{"subject_id": subject, "point_index": i + 1, "sample_id": eiv["sample_ids"][i], "measurement_column": column,
                  "value": row[column_index], "unit": "1", "valid": row[column_index] is not None}
                 for i, row in enumerate(values)],
                scope="宣言共分散とwhitening順序に依存するjoint数量。target予測残差・独立標準正規標本ではありません。行順は時間ではありません。",
                role="evidence",
                )

    rows = result.get("results", result.get("selected", []))
    rival_rows, information, quantities, intervals, draws, states, point_values, saved_answers = [], [], [], [], [], [], [], []
    feasible_information, feasible_quantities = [], []
    bootstrap = result.get("result_kind") == "evidence.bootstrap/v1"
    inference_design = (result.get("observation_context") or {}).get("coefficient_inference")
    for item_index, row in enumerate(rows):
        identifier = row.get("id")
        diagnostics = row.get("fit_diagnostics")
        fitted = row.get("prediction_record")
        fit_id = fitted.get("id") if isinstance(fitted, dict) else None
        if compatibility := row.get("observational_compatibility"):
            checked = add(f"observation_compatibility_{item_index}", "同じ基準fitの観測仮定との整合",
                [("fit_subject_id", "基準fit"), ("fit_sha256", "基準fitの指紋"), ("status", "整合の判定"),
                 ("level", "参照水準"), ("method", "参照方法"), ("statistic", "統計量"), ("degrees_of_freedom", "自由度"),
                 ("cutoff", "参照境界"), ("fit_statistic", "基準fitの絶対残差"), ("fit_degrees_of_freedom", "絶対残差の参照自由度"),
                 ("fit_cutoff", "絶対残差の参照境界"), ("reason", "判定理由"), ("scope", "根拠の範囲")],
                [{"fit_subject_id": fit_id, "fit_sha256": row.get("fit_sha256"), **compatibility}], role="evidence",
                primary_columns=["fit_subject_id", "status", "level", "statistic", "cutoff", "reason"])
            checked["answer_adjacent"] = True
        if diagnostics:
            fit_questions = [(index, question) for index, question in enumerate(row.get("questions", []))
                if fit_id is not None and diagnostics.get("fit_subject_id") == fit_id
                and row.get("fit_sha256") is not None and question.get("fit_sha256") == row["fit_sha256"]
                and diagnostics.get("inference_binding_sha256") is not None
                and (question.get("inference_validation") or {}).get("binding_sha256") == diagnostics["inference_binding_sha256"]
                and (question.get("request") or {}).get("observation_model")]
            noise_models = {value_digest(question["request"]["observation_model"]): question["request"]["observation_model"]
                            for _, question in fit_questions}
            fit_conditions = {"observation_model": deepcopy(next(iter(noise_models.values())))} if len(noise_models) == 1 else {}
            fit_request_binding = {"inference_conditions": fit_conditions,
                "inference_question_refs": [{"evidence_path": ["results", item_index, "questions", index],
                    "question_id": question.get("question_id"), "fit_sha256": question["fit_sha256"],
                    "request_sha256": value_digest(question["request"])} for index, question in fit_questions],
                "inference_condition_reason": None if len(noise_models) == 1 else
                    "同じfit/bindingに結び付いた一意の要求誤差条件を保存参照から確認できません。"}
            support = {"subject_id": identifier, "fit_subject_id": fit_id,
                "evidence_path": ["results", item_index, "fit_diagnostics"], **fit_request_binding}
            schema = (fitted.get("applicable_schema") or fitted.get("schema") or {}) if isinstance(fitted, dict) else {}
            metrics = diagnostics.get("observed_prediction_metrics") or {}
            support.update({"rmse": _public_number(metrics.get("rmse"), schema, difference=True) if schema else None,
                "mae": _public_number(metrics.get("mae"), schema, difference=True) if schema else None,
                "unit": public_unit(schema, schema["target"]) if schema else None,
                "n_valid": sum(bool(value) for value in diagnostics.get("valid", [])),
                "metrics_reason": metrics.get("reason") or diagnostics.get("reason"),
                "observed_prediction_metrics_working": deepcopy(diagnostics.get("observed_prediction_metrics"))})
            if any(metrics.get(name) is not None and support[name] is None for name in ("rmse", "mae")):
                support["metrics_reason"] = "公開差単位で表現できません。保存working指標と凍結座標を確認してください。"
            summary = add(f"fit_support_{item_index}", "同じTrain基準fitの観測Xでのtarget誤差（記述的）",
                [("subject_id", "要求元の式"), ("fit_subject_id", "同じTrain基準fit"), ("n_rows", "保存Train行数"),
                 ("rmse", "RMSE"), ("mae", "MAE"), ("unit", "target差の単位"), ("n_valid", "有効行数"), ("metrics_reason", "記述値の不足理由"),
                 ("observation_model", "宣言した誤差law"), ("nll", "同fitの負対数尤度"), ("nll_meaning", "NLLの意味"),
                 ("status", "保存状態"), ("reason", "不足理由"), ("scope", "解釈範囲")],
                [{**support, **{key: deepcopy(diagnostics.get(key)) for key in
                    ("n_rows", "observation_model", "nll", "nll_meaning", "status", "reason", "scope")}}], role="evidence",
                primary_columns=["fit_subject_id", "rmse", "mae", "unit", "n_rows", "n_valid", "metrics_reason"],
                scope="区間と同じfitの保存診断です。NLLだけから合否・p値・誤差lawの支持を作りません。")
            summary["answer_adjacent"] = True
            if diagnostics.get("sample_ids") is not None:
                samples = diagnostics.get("sample_ids") or []
                original = result["fit_observations"]
                if samples != original["sample_ids"]:
                    raise ValueError("Original Train readings differ from the profile fit rows")
                detail = []
                for index, sample in enumerate(samples):
                    detail.append({**support, "sample_id": sample,
                        "group": (diagnostics.get("groups") or [None] * len(samples))[index],
                        "observed": _public_number(diagnostics["observed_y"][index], schema) if schema else None,
                        "prediction": _public_number(diagnostics["prediction"][index], schema) if schema else None,
                        "residual": _signed_number(diagnostics["residual"][index], schema) if schema else None,
                        "observed_working": diagnostics["observed_y"][index], "prediction_working": diagnostics["prediction"][index],
                        "residual_working": diagnostics["residual"][index], "unit": public_unit(schema, schema["target"]) if schema else None,
                        "valid": diagnostics["valid"][index], "reason": diagnostics["invalid_reason"][index],
                        "working_input": diagnostics["X"][index], "input_columns": diagnostics["input_columns"],
                        "input_units": diagnostics["input_units"], "working_target_unit": diagnostics["target_unit"],
                        "residual_definition": "観測−同じ基準fitの予測",
                        "public_input": dict(zip(original["input_columns"], original["public_inputs"][index], strict=True)),
                        "original_input": dict(zip(original["input_columns"], original["input_text"][index], strict=True)),
                        "original_input_units": original["input_units"],
                        "original_target": original["target_text"][index],
                        "original_target_unit": original["target_unit"],
                        "observation_model": deepcopy(diagnostics.get("observation_model")), "data_role": "train"})
                add(f"fit_observations_{item_index}", "同じTrain基準fitの観測・予測・残差",
                    [("subject_id", "元の式"), ("fit_subject_id", "同じ基準fit"), ("sample_id", "観測ID"),
                     ("observed", "観測値"), ("prediction", "基準fitの予測"), ("residual", "観測−予測"),
                     ("original_input", "原表入力"), ("original_input_units", "原表入力単位"),
                     ("original_target", "原表目的値"), ("original_target_unit", "原表目的単位"),
                     ("public_input", "計算に用いた観測の公開座標"), ("working_input", "fitの作業座標"),
                     ("unit", "公開単位"), ("valid", "保存値の有効性"), ("reason", "無効理由")], detail,
                    role="evidence",
                    scope=diagnostics.get("scope", "同じTrain fitの保存値。未知データの精度ではありません。"))
        saved_eiv = (row.get("native") or {}).get("eiv")
        if saved_eiv and isinstance(fitted, dict):
            tables.extend(_eiv_measurement_tables(
                view, {"candidate_id": fit_id, "prediction_record": fitted, "eiv": saved_eiv},
                prefix + f"_fit_{item_index}", original=result.get("fit_observations"),
            ))
        states.append({"subject_id": identifier, "measurement_id": row.get("measurement_id"),
                       "status": row.get("outcome", row.get("status")), "reason": row.get("reason"),
                       "native_eclass": row.get("native_eclass")})
        point = row.get("point", {})
        common = {"subject_id": identifier, "measurement_id": row.get("measurement_id"),
                  "request_id": row.get("request_id"), "point": point.get("at"),
                  "cost": point.get("cost", {}).get("value"), "cost_unit": point.get("cost", {}).get("unit"),
                  "protocol": row.get("protocol"), "input_units": row.get("input_units"), "status": row.get("outcome"), "reason": row.get("reason")}
        if purpose == "measurement" or row.get("kind") in {"parameter_information", "rival_refit"}:
            baseline = (result.get("subjects") or {}).get(identifier) or {}
            real_fit = (result.get("real_fits") or {}).get(identifier) or {}
            baseline_subject = baseline.get("subject") if isinstance(baseline, dict) else None
            baseline_parameters = (baseline.get("equation") or {}).get("parameters") if isinstance(baseline, dict) else None
            common.update(request_item="measurement/" + str(row.get("measurement_id")), candidate_point_id=point.get("id"),
                baseline_subject=deepcopy(baseline_subject), baseline_parameters=deepcopy(baseline_parameters),
                baseline_owner_ref={"attachment_id": prefix, "evidence_path": ["subjects", identifier]},
                baseline_state_display=("測定解析のTrain基準fit · " + baseline_subject["relation_state_sha256"][:12]
                                        if baseline_subject else "基準fitの状態参照なし"),
                candidate_coordinates="measurement request input units", covariance=deepcopy(row.get("covariance")),
                source_X=deepcopy(row.get("source_X")), measurement_family=real_fit.get("family"),
                real_fit_scope=deepcopy(real_fit.get("inference_scope")),
                real_fit_owner_ref={"attachment_id": prefix, "evidence_path": ["real_fits", identifier]} if real_fit else None,
                simulation_role="宣言した仮想測定候補（観測を追加・取得した結果ではない）",
                question_title="指定候補の仮想測定で何を区別できるか" if row.get("kind") == "rival_refit" else "指定候補の仮想測定で数量・係数の局所情報はどう変わるか")
        for rival in row.get("rivals", []):
            refit = rival.get("refit") or {}
            rival_baseline = (result.get("subjects") or {}).get(rival.get("rival")) or {}
            rival_rows.append({**common, "rival": rival.get("rival"), "status": rival.get("outcome"),
                "rival_baseline_subject": deepcopy(rival_baseline.get("subject")) if isinstance(rival_baseline, dict) else None,
                "rival_baseline_owner_ref": {"attachment_id": prefix, "evidence_path": ["subjects", rival.get("rival")]},
                "reason": rival.get("reason"), "real_train_increment": refit.get("real_train_objective_increment", rival.get("real_train_objective_increment")),
                "virtual_increment": refit.get("virtual_mahalanobis_objective", rival.get("virtual_mahalanobis_objective")),
                "total_increment": rival.get("minimum_objective_increment"),
                "objective_scope": rival.get("scope"),
                "valid": rival.get("outcome") == "ok" and rival.get("minimum_objective_increment") is not None})
        if row.get("kind") == "parameter_information":
            information.append({**common, "rank_before": (row.get("before") or {}).get("rank"),
                "rank_after": (row.get("after") or {}).get("rank"), "parameter_names": row.get("parameter_names"),
                "parameter_scales": row.get("parameter_scales"), "increment": row.get("increment")})
            feasible = row.get("feasible_directions")
            if feasible:
                feasible_information.append({**common, "status": feasible.get("status"), "reason": feasible.get("reason"),
                    "dimension": feasible.get("dimension"), "rank_before": (feasible.get("before") or {}).get("rank"),
                    "rank_after": (feasible.get("after") or {}).get("rank"), "increment": feasible.get("increment"),
                    "scope": feasible.get("scope"), "direction_coordinates": feasible.get("direction_coordinates"),
                    "parameter_names": feasible.get("parameter_names"), "parameter_scales": feasible.get("parameter_scales"),
                    "equality_groups": feasible.get("equality_groups")})
        for quantity in row.get("quantities", []):
            if row.get("kind") != "parameter_information" and "value" in quantity:
                point_values.append({"subject_id": identifier, **quantity})
                continue
            compiled = quantity.get("definition") or {}
            declared = compiled.get("definition", compiled)
            readout = _quantity_row({"quantity_id": quantity.get("quantity_id"), "definition": declared,
                                     "compiled_definition": compiled, "unit": quantity.get("unit")})
            definition = {key: readout.get(key) for key in ("quantity_name", "quantity_display", "definition_display", "calculation_display")}
            quantities.append({**common, **definition, "quantity_id": quantity.get("quantity_id"), "unit": quantity.get("unit"),
                "proxy_unit": "(" + str(quantity["unit"]) + ")^2" if quantity.get("unit") else "単位未確認",
                "quantity_definition": deepcopy(declared), "compiled_definition": deepcopy(compiled), "baseline_value": quantity.get("value"),
                "before": quantity.get("before", {}).get("variance_proxy"), "after": quantity.get("after", {}).get("variance_proxy"),
                "before_status": quantity.get("before", {}).get("status"), "before_reason": quantity.get("before", {}).get("reason"),
                "after_status": quantity.get("after", {}).get("status"), "after_reason": quantity.get("after", {}).get("reason"),
                "status": quantity.get("after", {}).get("status"), "reason": quantity.get("after", {}).get("reason"),
                "scope": quantity.get("scope")})
            feasible = quantity.get("feasible")
            if feasible:
                feasible_quantities.append({**common, **definition, "quantity_id": quantity.get("quantity_id"), "unit": quantity.get("unit"),
                    "proxy_unit": "(" + str(quantity["unit"]) + ")^2" if quantity.get("unit") else "単位未確認",
                    "quantity_definition": deepcopy(declared), "compiled_definition": deepcopy(compiled), "baseline_value": quantity.get("value"),
                    "status": feasible.get("status"), "reason": feasible.get("reason"), "scope": feasible.get("scope"),
                    "before": (feasible.get("before") or {}).get("variance_proxy"),
                    "after": (feasible.get("after") or {}).get("variance_proxy"),
                    "before_status": (feasible.get("before") or {}).get("status"),
                    "before_reason": (feasible.get("before") or {}).get("reason"),
                    "after_status": (feasible.get("after") or {}).get("status"),
                    "after_reason": (feasible.get("after") or {}).get("reason")})
        for question in row.get("questions", []):
            if question.get("kind") != "conditional_interval":
                saved_answers.append({**deepcopy(question), "subject_id": identifier})
                continue
            quantity_declaration = ((result.get("request") or {}).get("quantities") or {}).get(question.get("quantity"))
            intervals.append(_quantity_row({"subject_id": identifier, "quantity_id": question.get("quantity"), **question,
                "quantity_label": (quantity_declaration.get("label") or question.get("quantity")) if quantity_declaration else None,
                "fit_subject_id": row["prediction_record"]["id"] if isinstance(row.get("prediction_record"), dict) else None,
                "condition_summary": _request_condition_summary({**(question.get("request") or {}),
                    **{key: deepcopy(question[key]) for key in ("scope", "confidence_level", "assumptions", "meaning") if key in question}}, request.get("method")),
                "planned_draws": question.get("planned_draws", row.get("planned_draws")),
                "successful_draws": question.get("successful_draws"),
                **({"coefficient_inference": inference_design} if inference_design is not None else {}),
                "lower": (question.get("endpoints") or [None, None])[0],
                "upper": (question.get("endpoints") or [None, None])[1]}))
            for draw in row.get("draws", []):
                question_id = question.get("question_id")
                value = (draw.get("quantities") or {}).get(question_id)
                failure = (draw.get("quantity_failures") or {}).get(question_id) or draw.get("reason")
                draws.append({"subject_id": identifier, "quantity": question.get("quantity"),
                    "question_id": question.get("question_id"), "draw": draw["index"], "value": value,
                    "quantity_definition": _quantity_row(question).get("definition_display"), "quantity_label": question.get("label") or question.get("quantity"),
                    "coordinate_role": question.get("coordinate_role"),
                    "unit": question.get("unit"), "status": draw.get("status"), "reason": failure,
                    "valid": draw.get("status") == "ok" and value is not None})
    add("quantity_values", "指定した数量の点値（CI前提を必要としない）", _quantity_columns(),
        [_quantity_row(value) for value in point_values],
        primary_columns=["target_state_display", "quantity_display", "calculation_display", "value_display", "unit", "status_display", "reason"])
    add("items", "全要求項目の実行状態", [("subject_id", "対象式"), ("measurement_id", "測定条件"), *state_columns,
        ("native_eclass", "native graph所属（全域同値ではない）")], states, role="evidence")
    add("rivals", "候補点・費用と競合の再fit", [("subject_id", "生成側の式"), ("rival", "競合式"),
        ("measurement_id", "候補条件"), ("point", "候補点"), ("cost", "費用"), ("cost_unit", "費用単位"),
        ("real_train_increment", "実Train目的増分"), ("virtual_increment", "仮想平均との不一致"),
        ("total_increment", "最小目的増分・計"), ("objective_scope", "競合再fitの目的と解釈範囲"), *state_columns, ("protocol", "測定protocol")], rival_rows,
        primary_columns=["subject_id", "rival", "measurement_id", "point", "cost", "cost_unit", "total_increment", "status", "reason"],
        scope="宣言した仮想平均と共分散に条件付きの競合再fit。実現改善・検定力・期待効用ではありません。", detail="rival_refit")
    add("information", "有限候補のambient係数座標での局所情報", [("subject_id", "対象式"), ("measurement_id", "候補条件"),
        ("point", "候補点"), ("cost", "費用"), ("cost_unit", "費用単位"), ("rank_before", "追加前rank"),
        ("rank_after", "追加後rank"), ("parameter_names", "係数"), ("parameter_scales", "尺度"), *state_columns], information,
        primary_columns=["subject_id", "measurement_id", "point", "cost", "cost_unit", "rank_before", "rank_after", "status", "reason"],
        scope="宣言した係数点のambient座標と測定モデルでの局所情報。可行接空間・CI・大域同定とは別です。")
    add("feasible_information", "有限候補の可行係数族での局所情報", [("subject_id", "対象式"),
        ("measurement_id", "候補条件"), ("dimension", "可行方向の次元"), ("rank_before", "追加前rank"),
        ("rank_after", "追加後rank"), *state_columns, ("scope", "対応する可行条件"),
        ("direction_coordinates", "方向座標"), ("parameter_scales", "明示尺度")], feasible_information,
        primary_columns=["subject_id", "measurement_id", "dimension", "rank_before", "rank_after", "status", "reason"])
    add("quantity_proxy", "目的量のambient局所分散proxy", [("subject_id", "対象式"), ("measurement_id", "候補条件"),
        ("quantity_id", "数量ID"), ("quantity_display", "数量・元の定義"), ("baseline_state_display", "この問いの基準fit"),
        ("baseline_value", "基準fitでの数量値"), ("unit", "数量の単位（proxyは二乗）"), ("before", "追加前proxy"),
        ("after", "追加後proxy"), ("proxy_unit", "分散proxyの単位"), ("before_status", "追加前状態"), ("before_reason", "追加前理由"),
        ("after_status", "追加後状態"), ("after_reason", "追加後理由"),
        ("point", "候補点"), ("cost", "費用"), ("scope", "範囲")], quantities,
        primary_columns=["subject_id", "measurement_id", "quantity_display", "baseline_state_display", "baseline_value", "unit", "before", "after", "proxy_unit", "before_status", "after_status", "after_reason"],
        scope="保存Train基準fit・測定protocolでの局所分散proxy。数量の点値、実現した分散減少、CI・有限標本被覆ではありません。", detail="ambient_information_proxy")
    add("feasible_quantity_proxy", "目的量の可行係数族での局所分散proxy", [("subject_id", "対象式"),
        ("measurement_id", "候補条件"), ("quantity_id", "数量ID"), ("quantity_display", "数量・元の定義"),
        ("baseline_state_display", "この問いの基準fit"), ("baseline_value", "基準fitでの数量値"), ("unit", "数量単位（proxyは二乗）"),
        ("before", "追加前proxy"), ("after", "追加後proxy"), ("proxy_unit", "分散proxyの単位"), *state_columns,
        ("before_status", "追加前状態"), ("before_reason", "追加前理由"),
        ("after_status", "追加後状態"), ("after_reason", "追加後理由"), ("scope", "範囲")], feasible_quantities,
        primary_columns=["subject_id", "measurement_id", "quantity_display", "baseline_state_display", "before", "after", "proxy_unit", "status", "reason"],
        detail="feasible_information_proxy")
    eiv_columns = ([("statistical_support", "信頼集合と統計的根拠"),
                    ("numerical_endpoints", "再標本化refitの記述分位点" if bootstrap else "局所尤度差の両交差"),
                    ("accepted_endpoints", "各方向の局所尤度差の交差"), ("threshold_basis", "局所尤度差の閾値条件")]
                   if any("statistical_support" in row for row in intervals) else [])
    design_columns = [("coefficient_inference", "構造の確定と係数推定に使った観測の関係")] if inference_design is not None else []
    add("intervals", "数量区間と全予定drawの成立状態", [("subject_id", "対象式"), ("question_id", "区間要求ID"),
        ("target_state_display", "対象の式と係数状態"), ("quantity_display", "数量名・元の定義"),
        ("fit_subject_id", "この解析内の基準fit"),
        ("quantity", "数量ID"), ("quantity_name", "数量名"), ("definition_display", "数量の定義"), ("optimum_value", "同じ解析の基準fit Q"),
        ("optimum_value_reason", "基準fit Q点値の未回答理由"), ("lower", "下端"), ("upper", "上端"), ("unit", "単位"),
        ("endpoints", "保存された条件付き区間"), ("condition_summary", "この区間の必要条件"), ("status_display", "回答状態"),
        ("confidence_level", "要求水準"), *eiv_columns, *design_columns, *state_columns, ("planned_draws", "全予定draw"),
        ("successful_draws", "成功draw"), ("monte_carlo_resolution", "MC解像度"), ("assumptions", "条件")], intervals,
        primary_columns=["target_state_display", "quantity_display", "optimum_value", "endpoints",
                         *(["numerical_endpoints"] if bootstrap else []), "unit", "condition_summary", "status_display", "reason"])
    if any(row.get("optimum_value") is not None for row in intervals):
        table = next(table for table in tables if table["id"] == prefix + "_intervals")
        table["scope"] = ("分位点は、この基準fitから生成した全予定の再標本化refitを記述します。統計的支持と元の要求水準は別欄で確認します。"
                          if bootstrap else "区間はこの解析内の基準fitに対する結果です。要求元の保存係数点・同梱Predictionをその点へ上書きしません。局所計算を大域最適・全域保証と呼びません。")
    fit_points = []
    cards = {card["id"]: card for card in view["candidates"]}
    for question in intervals:
        declarations = {parameter["name"]: parameter for parameter in cards.get(question["subject_id"], {}).get("parameters", [])}
        for name, fitted in (question.get("fit_parameters") or {}).items():
            parameter = declarations.get(name, {})
            fit_points.append({"subject_id": question["subject_id"], "question_id": question.get("question_id"),
                "fit_subject_id": question.get("fit_subject_id"),
                "quantity_id": question.get("quantity"), "parameter": name, "requested_value": parameter.get("value"),
                "profile_fit_value": fitted, "unit": parameter.get("unit"), "coordinate_role": parameter.get("coordinate_role"),
                "parameter_role": parameter.get("role"), "fit_artifact": question.get("fit_artifact"), "fit_sha256": question.get("fit_sha256"),
                "fit_feasible": (question.get("inference_validation") or {}).get("fit_feasible"), "scope": question.get("scope")})
    add("profile_fit_points", "要求元の係数点と、この区間解析の基準fit点",
        [("subject_id", "要求した式"), ("fit_subject_id", "解析内の基準fit"), ("question_id", "区間要求"), ("quantity_id", "数量"), ("parameter", "係数"),
         ("requested_value", "要求元の保存値"), ("profile_fit_value", "この解析の基準fit値"), ("unit", "係数の保存単位"),
         ("parameter_role", "固定/自由/共有"), ("fit_feasible", "保存したfit可行性"), ("fit_artifact", "fitの履歴参照"),
         ("fit_sha256", "保存fit SHA"), ("scope", "推論範囲")], fit_points,
        primary_columns=["subject_id", "fit_subject_id", "question_id", "parameter", "requested_value", "profile_fit_value", "unit", "fit_feasible"],
        scope="係数は元のworking座標です。基準fitは保存したTrain上の解析内状態で、要求元の式・同梱Predictionとは別です。fit履歴の外部pathをこの表示では開きません。", role="condition")
    add("draws", "全予定bootstrap draw", [("subject_id", "対象式"), ("question_id", "区間要求ID"),
        ("quantity", "数量"), ("quantity_definition", "数量の定義"), ("draw", "予定draw番号"), ("value", "保存値"), ("unit", "単位"), *state_columns], draws,
        scope="固定構造・plug-in潜在設計に条件付きの再生成・再fit。順番は時間ではなく、失敗drawを除外しません。", role="evidence", detail="bootstrap")
    add("saved_questions", "保存した拡張解析の回答", [("subject_id", "対象式"), ("kind", "回答の種類"),
        ("values", "保存値"), ("unit", "単位"), ("data_role", "使用した観測区画"), ("n_rows", "観測行数"),
        ("n_points", "指定点数"), ("n_valid", "有効点数"), *state_columns], saved_answers,
        primary_columns=["subject_id", "kind", "values", "unit", "data_role", "n_rows", "n_points", "n_valid", "status", "reason"])
    section["unavailable"] = [
        {"candidate_id": row.get("id"), "measurement_id": row.get("measurement_id"),
         "reason": row.get("reason") or "Requested item has no completed numerical result",
         "status": row.get("status", row.get("outcome"))}
        for row in rows if row.get("outcome") in {"failed", "unavailable"}]
    section["tables"].extend(_project_axis_results(view, result, prefix))
    analysis_sha256 = item.get("analysis_sha256") or result.get("analysis_sha256")
    if analysis_sha256 is None and item.get("formula_directory") is not None:
        analysis_sha256 = digest(Path(item["formula_directory"]) / "result.json")
    _project_saved_answers(view, result, section, request, analysis_sha256,
                           item.get("answer_owner", (analysis_sha256, ())))
    if purpose == "interpretation":
        section["primary"] = has_response or bool(section["unavailable"]) or any(
            table["role"] == "answer" and table["rows"] for table in section["tables"])
    if saved_answers:
        section["primary"] = True
    return section


def _project_interval_operand(row, side, attachments):
    """Follow the comparison's saved answer reference, without evaluating Q."""
    for reference in row.get(side + "_sources", []):
        for index, attachment in enumerate(attachments, 1):
            owner = attachment["result"]
            if owner.get("analysis_sha256") != reference.get("analysis_sha256"):
                continue
            path = reference["evidence_path"]
            _, item_index, _, question_index = path
            item = owner["results"][item_index]
            question = item["questions"][question_index]
            policy = ({"inference_policy_version": item["question_schema_version"]} if "question_schema_version" in item else {})
            if item["id"] != row[side] or value_digest({"candidate_id": item["id"], **question, **policy}) != row[side + "_question_sha256"]:
                raise ValueError("Saved comparison points to a different conditional interval")
            record = item.get("prediction_record")
            row.update({side + "_fit_subject_id": record.get("id") if isinstance(record, dict) else None,
                        **{side + "_" + key: deepcopy(question.get(key)) for key in (
                            "optimum_value", "optimum_value_reason", "definition", "response_quantity", "confidence_level",
                            "scope", "endpoint_kinds", "accepted_endpoints", "endpoint_validation", "crossing_status",
                            "statistical_support", "numerical_scope", "numerical_endpoints", "threshold_basis",
                            "fit_parameters", "fit_artifact", "fit_sha256")},
                        side + "_quantity_name": (((owner.get("request") or {}).get("quantities") or {}).get(question.get("quantity")) or {}).get("label") or question.get("quantity") or question.get("label"),
                        side + "_answer_ref": {"attachment_id": f"analysis_{index:03d}", "analysis_sha256": reference["analysis_sha256"],
                                                "evidence_path": path, "id": reference.get("saved_answer_id")},
                        side + "_state_scope": "要求元の保存係数状態と、この区間の解析内Train fitは別状態"})
            return
    row[side + "_state_reason"] = "比較元の保存回答参照を解決できないため、基準fit Qを補いません。"


def _comparison_answer_refs(row, sides=("left", "right")):
    return [{"id": ref["saved_answer_id"], "analysis_sha256": ref["analysis_sha256"]}
            for side in sides for ref in row.get(side + "_sources", []) if ref.get("saved_answer_id")]


def _comparison_quantity_ref(reference):
    if reference is None or not reference.get("id"):
        return None
    return {"analysis_sha256": reference["analysis_sha256"], "id": reference["id"],
            "owner_path": [], "evidence_path": reference["evidence_path"]}


def project_report_view(view, *, _defer_diagnostics=False):
    """Complete the sole semantic projection before any renderer is called."""
    if "subjects" in view:
        if view.get("schema_version") != REPORT_SCHEMA:
            raise ValueError("Expected the current complete report projection")
        if (not isinstance((view.get("plots") or {}).get("method_groups"), list)
                or any(not isinstance(section.get("answer_items"), list) for section in view.get("sections", []))):
            raise ValueError("Current report requires request-item readouts and explicit method groups")
        return view
    view = deepcopy(view)
    view["schema_version"] = REPORT_SCHEMA
    for card in view["candidates"]:
        if card.get("source"):
            card["source"]["native_export_summary"] = _native_export_summary(card["source"])
    analyses = view.pop("analyses", [])
    view["analysis_sources"] = [{key: analysis.get(key) for key in
        ("analysis_sha256", "analysis_path", "method", "result_kind", "outcome", "options", "reason")}
        for analysis in analyses]
    attachments = view.pop("artifact_readouts", [])
    attachments.extend({"title": analysis.get("method", "Saved analysis"), "result": analysis}
                       for analysis in analyses if not str(analysis.get("result_kind", "")).startswith("formula."))
    for attachment in attachments:
        _append_fit_subjects(view, attachment["result"])
    view["sections"] = [_project_analysis(view, item, i) for i, item in enumerate(attachments, 1)]
    if "validation_tables" in view:
        view["sections"].append({"id": "validation", "title": "交差検証の結果", "primary": True,
                                 "tables": view.pop("validation_tables")})
    view["attachments"] = [{"id": f"analysis_{i:03d}",
        **{key: value for key, value in item.items() if key not in {"result", "stored_result"}},
        "analysis_sha256": item.get("analysis_sha256") or item["result"].get("analysis_sha256"),
        "result": item.get("stored_result", item["result"])} for i, item in enumerate(attachments, 1)]
    for attachment in view["attachments"]:
        result = attachment["result"]
        if result.get("result_kind") != "interpretation.readout/v3":
            continue
        for item_index, item in enumerate(result.get("results", [])):
            if item.get("math_artifacts"):
                math_directory = None
                source_directory = attachment.get("source_directory")
                if source_directory is None and result.get("analysis_path"):
                    source_directory = Path(result["analysis_path"]).parent
                if source_directory is not None and item.get("math_artifacts"):
                    source_root = Path(source_directory).resolve()
                    math_directory = (source_root / item["math_artifacts"]).resolve()
                    if not math_directory.is_relative_to(source_root):
                        raise ValueError("Mathematical artifacts must remain inside their verified analysis")
                section = _project_analysis(view, {"title": str(item.get("id")) + " / 数学解析", "result": item["math"],
                    "formula_directory": math_directory,
                    "answer_owner": (attachment["analysis_sha256"], ("results", item_index, "math")),
                    "request": {"kind": "formula", "source_id": item.get("id"), "options": deepcopy((result.get("request") or {}).get("math", {}))}},
                                            len(view["sections"]) + 1)
                section.update(evidence_id=attachment["id"], evidence_path=["results", item_index, "math"])
                view["sections"].append(section)
    point_comparisons = [deepcopy(row) for row in view.get("analysis_comparisons", []) if row.get("axis") == "quantity_point"]
    interval_comparisons = [deepcopy(row) for row in view.get("analysis_comparisons", []) if row.get("axis") == "conditional_quantity"]
    comparison_tables = []
    if point_comparisons:
        quantity_values = (["left_value", "left_unit", "right_value", "right_unit"]
                           if any(not row["comparable"] or row.get("left_unit") != row.get("right_unit")
                                  for row in point_comparisons)
                           else ["left_value", "right_value"])
        for row in point_comparisons:
            row["saved_answer_refs"] = _comparison_answer_refs(row)
        comparison_tables.append(_readout_table("quantity_point_comparisons", "同じ明示数量の凍結点値比較",
            [("left", "左の式"), ("right", "右の式"), ("quantity", "数量ID"), ("unit", "比較単位"),
             ("left_value", "左の値"), ("left_unit", "左の単位"), ("left_coordinate_role", "左の値・差の区別"),
             ("right_value", "右の値"), ("right_unit", "右の単位"), ("right_coordinate_role", "右の値・差の区別"),
             ("right_value_in_comparison_unit", "比較単位へ換算した右の値"), ("difference", "左−右"),
             ("comparable", "定義・bindingの比較可否"), ("left_status", "左の状態"), ("right_status", "右の状態"),
             ("reason", "未比較・無効の理由"), ("left_definition", "左の明示定義"), ("right_definition", "右の明示定義"),
             ("saved_answer_refs", "左・右の保存回答")],
            point_comparisons,
            primary_columns=["left", "right", "quantity", *quantity_values, "difference", "unit", "comparable", "reason"],
            scope="両式の凍結状態を比較します。異なる尺度で同じ量を表した場合は、差を左の数量単位で示します。"))
    if interval_comparisons:
        operands = []
        for row in interval_comparisons:
            for side in ("left", "right"):
                endpoints = row.get(side + "_endpoints") or [None, None]
                row[side + "_lower"], row[side + "_upper"] = endpoints
                _project_interval_operand(row, side, attachments)
                question = {"subject_id": row[side], "fit_subject_id": row.get(side + "_fit_subject_id"),
                    "quantity_id": row.get("quantity"), "label": row.get(side + "_quantity_name"),
                    "question_id": row.get(side + "_question_id"),
                    "quantity_binding": deepcopy(row.get(side + "_quantity_binding")),
                    "kind": "conditional_interval", "definition": row.get(side + "_definition"),
                    "response_quantity": deepcopy(row.get(side + "_response_quantity")),
                    "confidence_level": row.get(side + "_confidence_level"), "scope": deepcopy(row.get(side + "_scope")),
                    "endpoint_kinds": deepcopy(row.get(side + "_endpoint_kinds")),
                    "accepted_endpoints": deepcopy(row.get(side + "_accepted_endpoints")),
                    "endpoint_validation": deepcopy(row.get(side + "_endpoint_validation")),
                    "crossing_status": deepcopy(row.get(side + "_crossing_status")),
                    "statistical_support": deepcopy(row.get(side + "_statistical_support")),
                    "numerical_scope": deepcopy(row.get(side + "_numerical_scope")),
                    "numerical_endpoints": deepcopy(row.get(side + "_numerical_endpoints")), "threshold_basis": row.get(side + "_threshold_basis"),
                    "optimum_value": row.get(side + "_optimum_value"), "optimum_value_reason": row.get(side + "_optimum_value_reason"),
                    "endpoints": deepcopy(row.get(side + "_endpoints")),
                    "unit": row[side + "_unit"], "coordinate_role": row[side + "_coordinate_role"],
                    "status": row.get(side + "_status"), "reason": row.get(side + "_state_reason") or row.get("reason"),
                    "request": deepcopy(row.get(side + "_request")), "left": row["left"], "right": row["right"],
                    "comparable": row.get("comparable"), "answer_ref": deepcopy(row.get(side + "_answer_ref")),
                    "saved_answer_refs": _comparison_answer_refs(row, (side,)),
                    "saved_answer_ref": _comparison_quantity_ref(row.get(side + "_answer_ref")),
                    "condition_summary": _request_condition_summary({**(row.get(side + "_request") or {}),
                        "scope": deepcopy(row.get(side + "_scope")), "confidence_level": row.get(side + "_confidence_level")}, None)}
                operands.append(_quantity_row(question))
            for operand in operands[-2:]:
                operand.update(left_fit_subject_id=row.get("left_fit_subject_id"),
                               right_fit_subject_id=row.get("right_fit_subject_id"))
        comparison_tables.append(_readout_table("quantity_interval_operands", "比較した両式の数量・基準fit・区間",
            [("target_state_display", "対象の式と係数状態"), ("quantity_display", "数量名・元の定義"),
             ("optimum_value", "解析内fitの点値"), ("endpoints", "保存された条件付き区間"), ("unit", "数量の単位"),
             *([("statistical_support", "信頼集合と統計的根拠"), ("numerical_endpoints", "局所尤度差の両交差"),
                ("accepted_endpoints", "各方向の局所尤度差の交差"), ("threshold_basis", "局所尤度差の閾値条件")]
               if any(row.get("statistical_support") is not None for row in operands) else []),
             ("condition_summary", "この区間の必要条件"), ("status_display", "回答状態"), ("reason", "不足・未比較の理由"),
             ("saved_answer_refs", "保存回答")], operands,
            primary_columns=["target_state_display", "quantity_display", "optimum_value", "endpoints", "unit", "condition_summary", "status_display", "reason"],
            scope="左右それぞれの元状態から解析内Train fitへの対応です。点値比較と区間の比較は異なる状態を対象とし、区間の重なりは優位や同等性の判定ではありません。"))
        comparison_tables.append(_readout_table("quantity_interval_comparisons", "同じ数量・推論条件の区間比較",
            [("left", "左の式"), ("right", "右の式"), ("quantity", "数量ID"), ("unit", "比較単位"),
             ("left_unit", "左の単位"), ("left_coordinate_role", "左の値・差の区別"),
             ("right_unit", "右の単位"), ("right_coordinate_role", "右の値・差の区別"),
             ("left_fit_subject_id", "左の解析内Train fit"), ("right_fit_subject_id", "右の解析内Train fit"),
             ("left_optimum_value", "左の基準fit Q"), ("right_optimum_value", "右の基準fit Q"),
             ("left_definition", "左の数量定義"), ("right_definition", "右の数量定義"),
             ("left_question_id", "左の区間要求"), ("right_question_id", "右の区間要求"),
             ("left_lower", "左の下端"), ("left_upper", "左の上端"), ("right_lower", "右の下端"),
             ("right_endpoints_in_comparison_unit", "比較単位へ換算した右の区間"),
             ("right_upper", "右の上端"), ("comparable", "比較可否"), ("reason", "未比較の理由"),
             ("left_status", "左の成立状態"), ("right_status", "右の成立状態"),
             ("left_request", "左の推論条件"), ("right_request", "右の推論条件"),
             ("meaning", "比較の意味・限界")], interval_comparisons,
            role="evidence",
            scope="区間の重なりは実用同等性・優位・機構の同一性を示しません。"))
    if comparison_tables:
        view["sections"].append({"id": "quantity_comparisons", "title": "数量の比較と比較可能性", "tables": comparison_tables})
    if view.get("selection_rows") is not None:
        summaries = {row.get("representative_id"): row for row in view.get("method_summaries", [])}
        rows = [{**summaries.get(card["id"], {}), "subject_id": card["id"], "method": card.get("method"),
                 "equation": (card.get("equation_output") or {}).get("public_display_text") or card.get("public_formula"),
                 "unit": view.get("unit"),
                 "nodes": (card.get("complexity") or {}).get("nodes"),
                 "eligible": card.get("eligible"), "execution_status": (card.get("source") or {}).get("status"),
                 "native_export_summary": (card.get("source") or {}).get("native_export_summary"),
                 "execution_label": ("利用者提示式・探索なし" if card.get("variant") == "manual" and not (card.get("source") or {}).get("fit")
                                      else (card.get("source") or {}).get("status")),
                 "reason": card.get("reason"), "n_rows": view["selection_rows"]}
                for card in view["candidates"] if "selection" in card]
        rows.extend({**summary, "subject_id": None, "method": summary.get("engine"),
                     "execution_status": summary.get("status"), "reason": summary.get("reason")}
                    for summary in view.get("method_summaries", []) if not summary.get("representative_id"))
        cards = {card["id"]: card for card in view["candidates"]}
        for row in rows:
            if row["subject_id"] is not None:
                card = cards[row["subject_id"]]
                row["eligibility_reason"] = card.get("reason")
                row.update(_observation_metric_row(card.get("selection"), card["id"], view.get("unit"), view["scoring"]["report"],
                                                  partition="Selection", subset="all"))
                if row["n_rows"] is None:
                    row["n_rows"] = view["selection_rows"]
        scoring = view["scoring"]
        metric_columns = [(key, POINT_METRICS[key].heading(view.get("unit")) + (" (primary)" if key == scoring["primary"] else ""))
                          for key in scoring["report"]]
        table = _readout_table("observation_summary", "同じ固定Selectionでの記述的比較",
            [("subject_id", "式ID"), ("method", "手法・出自"), ("equation", "保存した式"),
             *metric_columns, ("unit", "誤差単位"), ("n_rows", "全観測行数"),
             ("nodes", "元AST節点数"), ("eligible", "要求検査の適格性"),
             ("role", "手法の役割"), ("reference_id", "対照式"), ("comparison_metric", "比較指標"), ("improvement", "対照−この式"),
             ("n_valid", "有効観測行数"), ("selection_n_valid", "探索台帳の有効観測行数"), ("wall_seconds", "実行費用（秒）"),
             ("n_train_rows", "実使用Train行数"), ("supplied_train_rows", "native供給行数"),
             ("worker_train_rows", "worker読込Train行数"),
             ("risk_summary", "評価指標の集約対象と重み"),
             ("study_train_rows", "Study Train行数"), ("execution_status", "保存した実行状態"), ("execution_label", "出自・探索状態"),
             ("native_export_summary", "native生成と可搬式への変換"),
             ("eligibility_reason", "適格性の理由"), ("reason", "誤差の理由")], rows,
            primary_columns=["subject_id", "method", "equation", *scoring["report"], "unit", "n_valid", "risk_summary", "nodes", "eligible"]
                + (["native_export_summary"] if any(row.get("native_export_summary") for row in rows) else []),
            scope="表示対象は科学的採用とは別です。同じ観測での差を未知データの性能差や真式確率へ読み替えません。")
        view["sections"].insert(0, {"id": "observation_summary", "title": "今回の比較", "tables": [table]})
        residual_rows = deepcopy(rows)
        for row in residual_rows:
            selection = cards.get(row["subject_id"], {}).get("selection") or {}
            tails = (selection.get("residual_summary") or {}).get("absolute_error_quantiles", [])
            row["abs_error_p95"] = next((q["value"] for q in tails if q["probability"] == .95), None)
        residual_table = _readout_table("selection_residual_summary", "同じ観測での誤差・bias・裾・許容差",
            _observation_columns(dict.fromkeys([*scoring["report"], "abs_error_p95"])), residual_rows,
            primary_columns=["subject_id", "bias", "abs_error_p50", "abs_error_p90", "abs_error_p95", "tolerance", "exceedance_fraction", "unit", "risk_summary"],
            scope="保存したriskと分位方式。許容差未指定なら超過率は作りません。無効行を除いた良い指標にしません。")
        view["sections"][0]["tables"].append(residual_table)
        method_rows = []
        for summary in view.get("method_summaries", []):
            representative = cards.get(summary.get("representative_id")) or {}
            native_records = [cards[identifier] for identifier in summary["candidate_ids"]
                              if identifier in cards and cards[identifier].get("kind") == "native_result"]
            source_card = representative or (native_records[0] if len(native_records) == 1 else {})
            region = summary.get("region")
            regional = summary.get("reference_rule") == "declared prediction_comparison" or region not in {None, "all"}
            risk_metrics = ((representative.get("selection_regions") or {}).get(region) or {}) if regional else summary.get("selection") or {}
            status = {"reference": "対照自身", "descriptive_difference": "同条件の記述的な差", "not_assessable": "比較不能"}.get(
                summary.get("comparison_status"), summary.get("comparison_status"))
            reasons = list(dict.fromkeys(str(reason) for reason in
                (summary.get("reason"), summary.get("reference_reason"), representative.get("reason")) if reason))
            method_rows.append({**deepcopy(summary), "subject_id": summary.get("representative_id"), "method": summary.get("engine"),
                "saved_candidate_id": source_card.get("id") if source_card.get("kind") == "native_result" else None,
                "native_export_summary": (source_card.get("source") or {}).get("native_export_summary"),
                "risk": deepcopy(risk_metrics.get("risk")), "risk_summary": _risk_summary(risk_metrics["risk"]) if risk_metrics.get("risk") else None,
                "risk_source": {"subject_id": summary.get("representative_id"), "partition": "Selection", "region": region or "all",
                                "field": "selection_regions/" + str(region) if regional else "method_summaries/selection"},
                "unit": view.get("unit"), "eligible": representative.get("eligible"),
                "evaluation_display": " / ".join(str(value) for value in
                    (summary.get("status"), status, "比較領域=" + str(summary["region"]) if summary.get("region") is not None else None,
                     "要求適格" if representative.get("eligible") is True else "要求不適格" if representative.get("eligible") is False else None, *reasons) if value),
                "use_scope": "今回の手法・seed・観測条件に限る差と費用。用途の優位や未知データ性能は認定しません。"})
        if method_rows:
            view["sections"][0]["tables"].insert(0, _readout_table("method_usefulness", "手法の今回の利点・代償と比較できない理由",
                [("method", "手法"), ("attempt_id", "探索実行"), ("condition_sha256", "適用条件"),
                 ("subject_id", "今回の代表式"), ("reference_id", "同条件の対照式"),
                 ("comparison_metric", "比較指標"), ("improvement", "対照−当該式"), ("unit", "差の単位"), ("n_nodes", "元AST要素数"),
                 ("wall_seconds", "実行費用 [s]"), ("evaluation_display", "評価と未比較の理由"),
                 ("risk_summary", "保存Selectionの集約対象と重み"),
                 ("saved_candidate_id", "式ではないnative実行記録"), ("native_export_summary", "native生成と可搬式への変換"),
                 ("role", "手法一般の役割"), ("reference_rule", "対照の固定方法"), ("region", "比較領域"), ("use_scope", "判断できる範囲")],
                method_rows, primary_columns=["method", "subject_id", "reference_id", "comparison_metric", "improvement", "unit", "risk_summary", "n_nodes", "wall_seconds", "evaluation_display"]
                    + (["native_export_summary"] if any(row.get("native_export_summary") for row in method_rows) else []),
                scope="保存された同じSelection比較領域・重み・riskと固定対照による差です。対照なしを0改善へ補わず、手法一般の能力と今回の有用性を区別します。"))
        rejections, seen_rejections = [], set()
        native_cards = {card["record"]["native_output_id"]: card for card in cards.values()
                        if (card.get("record") or {}).get("native_output_id")}
        answer_table_id = "method_usefulness" if method_rows else "observation_summary"
        for index, answer in enumerate(method_rows or rows):
            source_card = cards.get(answer.get("subject_id") or answer.get("saved_candidate_id")) or {}
            source = source_card.get("source") or {}
            for rejected in source.get("rejected_exports") or []:
                owner_sha = (source.get("profile_evidence") or {}).get("summary_sha256")
                identity = (owner_sha, rejected.get("native_output_id") or value_digest(rejected))
                if identity in seen_rejections:
                    continue
                seen_rejections.add(identity)
                native_card = native_cards.get(rejected.get("native_output_id"))
                evidence = None
                if native_card is not None:
                    from .profile_evidence import native_output_evidence

                    evidence = native_output_evidence(native_card["record"])
                original = (evidence or {}).get("output", {})
                input_context = (evidence or {}).get("input_context", {})
                native_model = original.get("native") or rejected.get("native_model") or {}
                inputs = input_context.get("inputs", original.get("inputs", native_model.get("inputs", rejected.get("inputs"))))
                rejections.append({**deepcopy(rejected), "subject_id": native_card["id"] if native_card else source_card["id"],
                    "source_subject_id": source_card["id"], "method": source_card.get("method"),
                    "seed": source_card.get("seed"), "answer_table_id": answer_table_id, "answer_row_index": index,
                    "owner_summary_sha256": owner_sha,
                    "native_snapshot_sha256": original.get("native_snapshot_sha256"),
                    "native_descriptors": deepcopy(next((native_model[key] for key in ("descriptors", "descriptor", "prefix", "equation", "tree")
                                                         if key in native_model), None)),
                    "native_model": deepcopy(native_model), "inputs": deepcopy(inputs),
                    "target": deepcopy(input_context.get("target", original.get("target", native_model.get("target", rejected.get("target"))))),
                    "coordinates": input_context.get("coordinates", original.get("coordinates", native_model.get("coordinates", rejected.get("coordinates")))),
                    "native_input_context": deepcopy(input_context),
                    "admission": deepcopy(original.get("admission")), "probe_tables": deepcopy((evidence or {}).get("probe_tables", {})),
                    "formal_available": bool((native_card or {}).get("equation_output")),
                    "formal_unavailable_reason": ((native_card or {}).get("record") or {}).get("formal_unavailable_reason"),
                    "native_inputs_display": "; ".join(str(item.get("id")) + " → " + str(item.get("column")) +
                        " [" + str(item.get("unit") or "単位未記録") + "]" for item in inputs) if inputs is not None else None,
                    "interpretation": "この出自の実行が出力時に拒否したnativeモデルです。保存対象の予測式・採用式ではなく、Predictionとして実行できません。"})
        if rejections:
            view["sections"][0]["tables"].append(_readout_table("native_export_rejections", "予測式に変換できなかったnative出力の完全記録",
                [("subject_id", "元native式の保存対象"), ("source_subject_id", "手法比較の代表"), ("method", "native手法"), ("seed", "探索seed"), ("index", "元nativeモデル番号"),
                 ("stage", "拒否された段階"), ("reason", "元の拒否理由"), ("native_descriptors", "元native記述子（実行可能な式ではない）"),
                 ("native_inputs_display", "記述子の入力記号・列・計算単位"), ("native_model", "完全精度の元係数・切片・native状態"),
                 ("inputs", "元native入力定義"), ("target", "元native出力定義"), ("coordinates", "保存された座標"),
                 ("native_input_context", "実nativeと共通問題の入力・外枠・正規化対応"),
                 ("native_output_id", "返却native出力ID"), ("native_snapshot_sha256", "原状態の指紋"),
                 ("admission", "数値受理の検査と根拠"), ("probe_tables", "検査点と元行・生成由来"),
                 ("formal_available", "formal実数解釈の有無"), ("formal_unavailable_reason", "形式化できない理由"),
                 ("interpretation", "この記録の利用範囲")], rejections,
                role="evidence", primary_columns=["subject_id", "index", "stage", "reason", "native_descriptors", "native_inputs_display"],
                scope="保存したnative生成値と拒否段階の証拠です。係数・演算・入力単位を補修せず、可搬式が存在しない理由を示します。未記録の式・段階・単位は推定しません。"))
    audit = view.get("audit") or {}
    site_scope = audit.get("site_scope")
    partition = audit.get("partition") or ("External" if audit.get("external_observations") else "Final")
    residual_points = audit.pop("native_residual_rows", [])
    audit_rows, residuals = [], []
    for identifier, candidate in audit.get("rows", {}).items():
        if native := candidate.get("native_residual_evidence"):
            residuals.append({"subject_id": identifier, "partition": partition,
                "history": audit["history"], "role": audit["role"], "history_scope": audit["history_scope"],
                "source_sha256": audit["source_sha256"], **{key: value for key, value in native.items() if key != "quantity"},
                **native["quantity"]})
        for kind, subsets in (("all", {"all": candidate.get("target_metrics")}),
                              *((key, candidate.get(key, {})) for key in ("strata", "train_range", "regions"))):
            for label, metrics in subsets.items():
                if metrics is None:
                    continue
                support = (candidate.get("prediction_support") if kind == "all"
                           else candidate.get(f"{kind}_prediction_support", {}).get(label)) or {}
                audit_rows.append(_observation_metric_row(metrics, identifier, view.get("unit"), view["scoring"]["report"],
                    partition=partition, scope=kind, subset=label, history=audit.get("history"),
                    role=audit.get("role"), prediction_valid_fraction=candidate.get("coverage") if kind == "all" else metrics.get("coverage"),
                    prediction_support=support.get("established"), support_reason=support.get("reason"),
                    criterion_metric=(support.get("criteria") or {}).get("metric"), observed_score=support.get("observed_score"),
                    maximum_error=(support.get("criteria") or {}).get("maximum_error"),
                    **(site_scope or {})))
    audit_tables = []
    if release := audit.get("deferred_final_labels"):
        audit_tables.append(_readout_table("final_label_source", "準備後に受領したFinalラベル", [
            ("table", "実際のラベル出典"), ("sha256", "ラベルCSVの指紋"), ("id_column", "行ID列"),
            ("target_column", "観測target列"), ("source_unit", "入力元の単位"),
        ], [release], role="evidence",
            scope="Finalの入力とIDは準備済みの行を使い、ラベルはこの監査で同じIDへ結び付けました。"))
    if audit_rows:
        audit_tables.append(_readout_table("audit_metrics", "観測監査の点予測指標と有効予測率", _observation_columns(view["scoring"]["report"]) +
                [("prediction_valid_fraction", "予測を計算できた割合（区間被覆ではない）"),
                 ("criterion_metric", "監査指標"), ("observed_score", "実測誤差"), ("maximum_error", "誤差上限"), ("prediction_support", "誤差基準の充足"), ("support_reason", "判定理由"),
                 ("history", "観測の履歴"), ("role", "監査の役割")] +
                ([("site_scope", "宣言した地点範囲"), ("overlaps_prepared_sites", "準備済み地点との重複")] if site_scope else []), audit_rows,
                primary_columns=["subject_id", "partition", "history", "role"] +
                (list(site_scope) if site_scope else []) +
                ["subset", *view["scoring"]["report"], "criterion_metric", "observed_score", "unit", "risk_summary", "n_rows", "n_valid", "prediction_valid_fraction", "maximum_error", "prediction_support", "support_reason"],
                scope="露出済み・独立性不明を未使用testと呼びません。予測有効率と観測予測区間の被覆率は別です。"))
    if residuals:
        audit_tables.append(_readout_table("audit_residuals", "観測値を使う陰関係式の残差", [
            ("subject_id", "式ID"), ("partition", "観測区画"), ("history", "観測の履歴"), ("role", "監査の役割"),
            ("n_rows", "全行数"), ("n_finite", "有効な残差の行数"), ("residual_rms", "元残差のRMS"),
            ("unit", "元残差の作業単位"), ("unit_status", "単位の確認状態"), ("unit_reason", "単位の根拠"),
            ("unit_definition", "作業単位の定義"), ("coordinate_role", "残差の量の種類"),
            ("residual_rms_reason", "RMSの算出条件"), ("coordinates", "残差の計算座標"),
            ("scale_meaning", "元の残差尺度の解釈"), ("history_scope", "履歴の範囲"), ("source_sha256", "監査の指紋"),
        ], residuals, primary_columns=["subject_id", "partition", "history", "role", "n_rows", "n_finite",
                                       "residual_rms", "unit", "unit_reason", "residual_rms_reason"],
            scope="各式の元の残差を監査の全行で確認します。観測されたtargetを残差式の入力に使い、式固有の作業座標と尺度で保存します。"))
        audit_tables.append(_readout_table("audit_residual_rows", "陰関係式の残差と元の観測行", [
            ("subject_id", "式ID"), ("partition", "観測区画"), ("sample_id", "元の観測ID"),
            ("row_index", "監査内の行番号"), ("residual", "保存した元残差"), ("valid", "元残差の有効性"),
            ("source_sha256", "監査の指紋"),
        ], residual_points, role="evidence"))
    if relative := audit.get("prediction_comparison"):
        audit_tables.extend(_audit_prediction_comparison_tables(relative))
    if audit_tables:
        view["sections"].append({"id": "observation_audit", "title": "固定式の観測監査", "tables": audit_tables})
    tables = []
    for card in view["candidates"]:
        values = card.get("quantities", [])
        if values:
            tables.append(_readout_table("quantities_" + str(len(tables)), "凍結式での数量点値（区間推定とは別）",
                _quantity_columns(), [_quantity_row({"subject_id": card["id"], **value}) for value in values],
                primary_columns=["target_state_display", "quantity_display", "calculation_display", "value_display", "unit", "status_display", "reason"]))
        feasible = (card.get("local_parameter_identifiability") or {}).get("feasible_directions")
        if feasible:
            table = _readout_table("feasible_directions_" + str(len(tables)), "係数可行族の局所方向（ambient感度とは別）",
                [("subject_id", "式ID"), ("status", "解析状態"), ("reason", "理由"), ("dimension", "方向の次元"),
                 ("rank", "局所rank"), ("nullity", "局所nullity"), ("scope", "範囲"), ("meaning", "意味")],
                [{"subject_id": card["id"], **{key: feasible.get(key) for key in
                  ("status", "reason", "dimension", "rank", "nullity", "scope", "meaning")}}],
                primary_columns=["subject_id", "status", "dimension", "rank", "nullity", "reason"])
            tables.append(table)
            if feasible.get("status") == "computed":
                names = feasible["parameter_names"]
                tables.append(_readout_table("feasible_weights_" + str(len(tables)), "保存係数への可行方向の重み",
                    [("direction", "可行方向"), *[(name, name) for name in names]],
                    [{"direction": i, **dict(zip(names, weights, strict=True))}
                     for i, weights in enumerate(feasible.get("coefficient_directions", []), 1)],
                    primary_columns=["direction", *names],
                    scope="尺度: " + str(feasible.get("parameter_scales")) + "; " + str(feasible.get("direction_coordinates")) +
                    "。正則等式・box内点での局所解析。大域同定・CI・全不等式の接錐ではありません。"))
    if tables:
        view["sections"].insert(0, {"id": "quantity_values", "title": "指定した数量と係数可行族", "tables": tables})
    heldout = (view.get("interval") or {}).get("heldout")
    if heldout:
        table = _readout_table("interval_coverage", "条件別の観測被覆（条件別保証ではない）",
            [("name", "条件"), ("kind", "条件の種類"), ("n_rows", "全行数"), ("n_valid", "有効行数"),
             ("n_independent_units", "独立単位数"), ("row_coverage", "観測行の被覆率"),
             ("unit_coverage", "独立単位の同時被覆率"), ("invalid_ids", "無効ID"), ("uncovered_ids", "未被覆ID")],
            [{"subject_id": (view.get("interval") or {}).get("candidate_id"), **deepcopy(subset)} for subset in heldout.get("subsets", [])],
            primary_columns=["name", "n_rows", "n_valid", "n_independent_units", "row_coverage", "unit_coverage"],
            scope="重なるsubsetは独立反復ではありません。行被覆とgroup同時被覆の分母は別です。",
            )
        view["sections"].append({"id": "coverage", "title": "区間の独立監査", "tables": [table]})
    _project_comparison_answers(view)
    if view.get("selection_rows") is None:
        for key in ("selection_rows", "engineering_tolerance", "method_summaries", "simpler_alternatives",
                    "decision", "audit", "interval", "exposure", "study_sha256", "comparison_sha256", "decision_sha256"):
            view.pop(key, None)
    result = _finish_report_view(view)
    from .diagnostic_rows import DiagnosticRows
    owners = {table["id"]: table["rows"] for table in _report_tables(result)}
    for figure in result["plots"]["figures"]:
        if binding := figure.get("diagnostic"):
            rows = DiagnosticRows(owners[binding["observations"]], owners[figure["source_table"]], binding,
                                  figure["candidate_id"], figure["partition"])
            figure["rows"] = rows if _defer_diagnostics else list(rows)
    return result


def _equation_fields(output):
    saved = output or {}
    return dict(formula=saved.get("text"), public_formula=saved.get("public_text"),
                parameters=saved.get("parameters", []), equation_output=output)


def _metrics(values, schema):
    if values is None:
        return None
    result = public_prediction_metrics(values, schema)
    result["working_quantities"] = {"unit": schema["target"].get("unit"),
                                    **{key: values.get(key) for key in ERROR_METRICS},
                                    "residual_summary": deepcopy(values.get("residual_summary"))}
    return result


def _public_number(value, schema, *, difference=False):
    if value is None or not np.isfinite(value):
        return None
    try:
        return float(model_output(value, schema, difference=difference))
    except ValueError:
        return None


def _public_execution_probe(values, schema):
    """Present the saved numerical probe without evaluating either subject."""
    probe = values.get("execution_probe_difference")
    if probe is None:
        return {}
    working = schema.get("variables", [])
    result = dict(execution_probe_working_columns=[v["column"] for v in working],
                  execution_probe_working_units=[v.get("unit") for v in working],
                  execution_probe_public_inputs=None, execution_probe_public_units=None,
                  execution_probe_public_approximation=None,
                  execution_probe_conversion_reason=None)
    try:
        point = np.asarray(probe["working_point"], dtype=float)
        if point.shape != (len(working),) or not np.isfinite(point).all():
            raise ValueError("Saved witness is not a finite point in the frozen working schema")
        if not schema.get("input_geometry"):
            raise ValueError("Frozen input geometry is unavailable; public witness coordinates are not inferred")
        variables = input_variables(schema)
        with np.errstate(over="ignore", invalid="ignore"):
            public = source_public(point[None, :], schema)[0]
        if public.shape != (len(variables),) or not np.isfinite(public).all():
            raise ValueError("Saved witness cannot be represented in public source coordinates")
        public_values = {v["column"]: float(x) for v, x in zip(variables, public, strict=True)}
        result["execution_probe_public_units"] = {v["column"]: public_unit(schema, v) for v in variables}
        returned, _ = public_points(public[None, :], schema)
        if not (np.array_equal(point, returned[0]) and np.array_equal(np.signbit(point), np.signbit(returned[0]))):
            result["execution_probe_public_approximation"] = public_values
            raise ValueError("Public coordinate round-trip does not reproduce the saved working point exactly")
        result["execution_probe_public_inputs"] = public_values
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        result["execution_probe_conversion_reason"] = str(exc)
    return result


def _public_pair_metrics(values, schema):
    result = {**values, "target_unit": public_unit(schema, schema["target"]),
              "risk_summary": _risk_summary(values["risk"]) if values.get("risk") else None}
    if "history" in values:
        result["history_display"] = {"known_exposed": "既露出 (known_exposed)",
            "declared_unseen": "未使用と利用者が宣言 (declared_unseen)", "unknown": "以前の露出は不明 (unknown)",
            "used_for_comparison": "選択・比較に使用済み (used_for_comparison)"}.get(values["history"], values["history"])
    if values.get("scope") == "all" and values.get("partition"):
        role = {"Selection comparison; not an independent observation audit": "選択比較（独立監査ではない）",
                "post-selection audit; prior exposure not excluded": "選択後監査（以前の露出を否定できない）",
                "holdout under explicit user declaration": "利用者の未使用宣言に基づく局所holdout監査",
                EXTERNAL_HOLDOUT: "未使用宣言と照合可能な履歴に基づく外部監査",
                EXTERNAL_EXPOSED: "既使用が記録された外部観測の監査",
                "External existing-site observation audit": "既存サイトでの別観測の監査",
                "External observation audit": "外部観測の監査"}.get(values.get("role"), values.get("role"))
        result["condition_summary"] = " / ".join(str(item) for item in
            (values["partition"], result.get("history_display"), role, "全保存観測", result.get("risk_summary")) if item)
    result.update(_public_execution_probe(values, schema))
    for key in ("prediction_rms_difference", "maximum_prediction_difference"):
        if key in values:
            result[key] = _public_number(values[key], schema, difference=True)
    if "paired_mse_difference" in values:
        loss = _signed_number(values["paired_mse_difference"], schema, squared=True)
        result["paired_mse_difference"] = loss
        unit = public_unit(schema, schema["target"])
        result["paired_mse_difference_unit"] = f"({unit})^2" if unit is not None else None
        if values["paired_mse_difference"] is not None and loss is None:
            result["paired_mse_difference_reason"] = "Saved loss contrast cannot be represented in the public unit"
    if values.get("prediction_rms_difference") is not None and result["prediction_rms_difference"] is None:
        result["reason"] = "Saved prediction RMS difference cannot be represented in the public unit"
    if values.get("maximum_prediction_difference") is not None and result["maximum_prediction_difference"] is None:
        result["difference_reason"] = "Saved maximum prediction difference cannot be represented in the public unit"
    return result


def _public_values(values, schema, *, difference=False):
    try:
        return np.asarray(model_output(values, schema, difference=difference))
    except ValueError:
        # One display conversion can be outside float64 without invalidating
        # the otherwise usable coordinates or the saved calculation.
        return np.asarray([_public_number(value, schema, difference=difference) for value in values], dtype=float)


def _public_difference(values, mask, schema, *, squared=False):
    saved = mask & np.isfinite(values)
    public = _signed_values(np.where(saved, values, np.nan), schema, squared=squared)
    valid = saved & np.isfinite(public)
    return [float(value) if ok else None for value, ok in zip(public, valid, strict=True)], saved.tolist(), valid.tolist()


def _signed_number(value, schema, *, squared=False):
    if value is None or not np.isfinite(value):
        return None
    try:
        result = float(output_difference(value, schema, squared=squared))
        return result if np.isfinite(result) else None
    except ValueError:
        return None


def _signed_values(values, schema, *, squared=False):
    try:
        return np.asarray(output_difference(values, schema, squared=squared))
    except ValueError:
        return np.asarray([_signed_number(value, schema, squared=squared) for value in values], dtype=float)


def _audit_support(support, schema):
    if support is not None:
        support = {**support, "criteria": dict(support.get("criteria", {}))}
        for quantities, key in ((support, "observed_score"), (support["criteria"], "maximum_error")):
            if quantities.get(key) is not None:
                quantities[key] = _public_number(quantities[key], schema, difference=True)
                if quantities[key] is None:
                    support["display_reason"] = "Saved error or limit cannot be represented in the public unit"
        support["unit"] = public_unit(schema, schema["target"])
    return support


def _audit_prediction_comparison(evidence, schema, *, cohort=(), source_sha256):
    """Convert widths for presentation while retaining the saved judgment and its scale."""
    protocol = evidence["protocol"]
    minimum = protocol["minimum_improvement"]
    unit = public_unit(schema, schema["target"])
    rows = []
    for answer in evidence["results"]:
        working = {key: answer[key] for key in ("reference_score", "candidate_score", "improvement")}
        working["minimum_improvement"] = minimum["value"]
        public = {key: _public_number(value, schema, difference=True) for key, value in working.items()}
        reason = ("Some saved widths cannot be represented in the public unit; working values are retained"
                  if any(value is not None and public[key] is None for key, value in working.items()) else None)
        rows.append({**answer, **public, "working_values": working, "working_unit": minimum["unit"],
                     "subject_id": answer["id"], "reference_id": protocol["reference_id"],
                     "reference": protocol["reference"], "region": protocol["region"],
                     "bounds": protocol["bounds"], "bound_units": protocol["bound_units"],
                     "metric": protocol["metric"], "declared_minimum": protocol["declared_minimum_improvement"],
                     "n_rows": evidence["n_rows"], "partition": evidence["partition"],
                     "history": evidence.get("history"), "role": evidence.get("evidence_role"),
                     "unit": unit, "coordinate_role": "difference", "display_reason": reason,
                     "risk": evidence.get("risk"), "risk_summary": _risk_summary(evidence["risk"]) if evidence.get("risk") else None,
                     "source_sha256": source_sha256, "request_item": "prediction_comparison",
                     "answer_cohort_ids": list(dict.fromkeys(identifier for identifier in
                         (answer["id"], protocol["reference_id"]) if identifier is not None))})
    return {"scope": evidence["scope"], "rows": rows, "cohort": list(cohort)}


def _audit_prediction_comparison_tables(evidence):
    columns = [("subject_id", "対象式"), ("reference_id", "対照式"), ("partition", "観測区画"),
               ("region", "指定領域"), ("n_rows", "領域の行数"), ("n_joint_valid", "共同有効行数"),
               ("metric", "判定指標"), ("reference_score", "対照の誤差"), ("candidate_score", "対象の誤差"),
               ("improvement", "改善幅（対照−対象）"), ("minimum_improvement", "必要な改善幅"),
               ("unit", "差の単位"), ("status", "相対基準の判定"), ("reason", "理由"),
               ("risk_summary", "評価尺度"), ("history", "観測の履歴"), ("role", "監査の役割"),
               ("bounds", "領域の境界"), ("bound_units", "境界の公開単位"), ("reference", "指定した対照条件"),
               ("declared_minimum", "指定した値と単位"), ("working_values", "保存した作業座標の値"),
               ("working_unit", "作業単位"), ("display_reason", "表示値の欠測理由"), ("source_sha256", "保存根拠SHA-256")]
    main = _readout_table("audit_prediction_comparison", "対照に対する必要改善幅の判定", columns, evidence["rows"],
        primary_columns=[name for name, _ in columns[:14]], scope=evidence["scope"])
    if not evidence["cohort"]:
        return [main]
    cohort = _readout_table("audit_prediction_comparison_cohort", "相対基準で使用した領域の観測行",
        [("sample_id", "観測ID"), ("row_index", "監査配列の行位置（0始まり）")], evidence["cohort"], role="evidence")
    main["condition_table_ids"] = [cohort["id"]]
    return [main, cohort]


def _audit_scatter(scatter, schema, fields, *, difference=False):
    """Project the saved points while retaining the original prediction mask."""
    result = dict(scatter)
    for field in fields:
        values = np.asarray(scatter[field], dtype=float)
        public = _signed_values(values, schema) if difference else _public_values(values, schema)
        if (np.isfinite(values) & ~np.isfinite(public)).any():
            result["display_reason"] = "Some saved finite coordinates cannot be represented in the public unit"
        result[field] = public.tolist()
    return result


def _audit_quantities(row, schema):
    """One working-to-public difference conversion for all audit displays."""
    scatter = row.get("prediction_scatter")
    residual = row.get("residual_scatter")
    converted = {}
    if scatter is not None:
        converted["prediction_scatter"] = _audit_scatter(scatter, schema, ("observed", "predicted"))
    if residual is not None:
        converted["residual_scatter"] = _audit_scatter(residual, schema, ("y",), difference=True)
    for key in ("strata", "train_range", "regions"):
        if key in row:
            converted[key] = {name: _metrics(values, schema) for name, values in row[key].items()}
        support_key = f"{key}_prediction_support"
        if support_key in row:
            converted[support_key] = {
                name: _audit_support(evidence, schema) for name, evidence in row[support_key].items()
            }
    return {
        **row,
        "strata": {},
        **converted,
        "target_metrics": _metrics(row.get("target_metrics"), schema),
        "prediction_support": _audit_support(row.get("prediction_support"), schema),
    }


def _public_mapping(context):
    schema = {
        key: context[key] for key in ("variables", "target", "unit_coordinates", "input_geometry") if key in context
    }
    source = input_variables(schema)
    lines, columns = [], []
    frozen = (context.get("unit_coordinates") or {}).get("columns", {})
    for variable in source:
        name = variable["column"]
        unit = public_unit(schema, variable)
        item = frozen.get(name, {})
        a, b = item.get("scale", 1.0), item.get("offset", 0.0)
        lines.append(
            f"{name}_work [{variable.get('unit') or 'unknown'}] = {a:g} * {name} [{unit or 'unknown'}] + ({b:g})"
        )
        columns.append(
            dict(
                column=name,
                public_unit=unit,
                working_unit=variable.get("unit"),
                scale=a,
                offset=b,
                coordinate_role=variable.get("coordinate_role"),
            )
        )
    mapping = (context.get("input_geometry") or {}).get("map")
    if mapping:
        if mapping.get("kind") != "affine_chart":
            lines.append("Public formula conversion unavailable for this map; no physical equation invented")
        else:
            for name, row, b in zip(
                mapping["target_columns"], mapping["forward"]["matrix"], mapping["forward"]["offset"], strict=True
            ):
                expression = " + ".join(f"({a:g}) * {v['column']}_work" for a, v in zip(row, source, strict=True) if a)
                lines.append(f"{name}_work = {expression or '0'} + ({b:g})")
    target = context["target"]
    item = frozen.get(target["column"], {})
    a, b = item.get("scale", 1.0), item.get("offset", 0.0)
    target_unit = public_unit(schema, target)
    lines.append(
        f"{target['column']}_work [{target.get('unit') or 'unknown'}] = {a:g} * {target['column']} [{target_unit or 'unknown'}] + ({b:g})"
    )
    output = f"{target['column']} [{target_unit or 'unknown'}] = (F_work - ({b:g})) / ({a:g})"
    return schema, columns, lines, output


def _input_distance_view(evidence, arrays, ids, *, partition, prefix=""):
    if evidence is None:
        return None
    groups = arrays.get(prefix + "groups" if prefix else "group", [None] * len(ids))
    values, status, marginal, constant = (
        arrays[f"{prefix}input_distance{suffix}"] for suffix in (
            "", "_status", "_outside_marginal_range", "_constant_feature_changed",
        )
    )
    if not len(ids) == len(values) == len(status) == len(marginal) == len(constant) == len(groups) == evidence["n_rows"]:
        raise ValueError(f"Saved {partition} input distances do not align with observation IDs")
    return {
        **evidence, "partition": partition,
        "rows": [
            dict(sample_id=str(sid), group=str(group) if group is not None else None,
                 input_distance=float(value) if np.isfinite(value) else None, input_distance_status=str(state),
                 outside_train_marginal_range=bool(outside) if outside >= 0 else None,
                 changed_train_constant_input=bool(changed) if changed >= 0 else None)
            for sid, group, value, state, outside, changed in zip(ids, groups, values, status, marginal, constant, strict=True)
        ],
    }


def _audit_pair_evidence(audit, arrays, sample_ids, schema):
    pairs = []
    n_rows = len(sample_ids)

    def vector(key):
        values = arrays[key]
        if values.shape != (n_rows,):
            raise ValueError(f"Saved audit pair evidence differs from the observation IDs: {key}")
        return values

    for summary in audit.get("pairs", []):
        key = summary["array_key"]
        pair = {field: summary[field] for field in ("left", "right")}
        pair["joint_prediction_valid"] = vector(f"{key}_joint_valid").tolist()
        for quantity in ("difference", "squared_error_difference"):
            pair[quantity], pair[f"working_{quantity}_valid"], pair[f"{quantity}_valid"] = _public_difference(
                vector(f"{key}_{quantity}"), vector(f"{key}_{quantity}_valid"), schema,
                squared=quantity == "squared_error_difference",
            )
        pairs.append(pair)
    if not pairs:
        return None

    source = arrays["public_inputs"]
    variables = input_variables(schema)
    if source.shape != (n_rows, len(variables)):
        raise ValueError("Saved audit pair inputs do not align with public input columns and observation IDs")
    return {
        "sample_id": sample_ids.tolist(),
        "observed": _public_values(vector("observed"), schema).tolist(),
        "inputs": {variable["column"]: source[:, index].tolist() for index, variable in enumerate(variables)},
        "input_units": {variable["column"]: public_unit(schema, variable) for variable in variables},
        "regions": {name: vector(key).tolist() for name, key in audit.get("region_masks", {}).items()},
        "pairs": pairs,
        **{key: vector(key).tolist() for key in ("group", "strata", "train_range") if key in arrays},
    }


def _audit_view(directory, comparison, decision, decision_hash, records, *, comparison_hash, schema):
    if directory is None:
        return {"provided": False, "label": "Final監査未読込。この表示からFinal支持を判断できません。", "rows": {}}
    directory = Path(directory)
    summary = directory / "result_summary.json"
    audit_path = directory / "audit.json"
    if summary.exists():
        finalized = read_json(summary)
        if (decision is None or finalized.get("decision") != decision
                or finalized.get("selected_id") != decision.get("selected_id")):
            raise ValueError("Final result and displayed decision differ")
        from .hypotheses import read_prediction_evidence

        prediction = directory / "prediction.json"
        expected = finalized.pop("prediction_sha256", None)
        if not isinstance(expected, str):
            raise ValueError("Final prediction changed or is missing")
        try:
            predictor, _, metadata = read_prediction_evidence(prediction, expected_sha256=expected)
        except (OSError, ValueError) as error:
            raise ValueError("Final prediction changed, is missing, or is invalid") from error
        if (predictor["id"] != decision["selected_id"] or predictor["subject"] != decision["subject"]
                or metadata != finalized):
            raise ValueError("Final prediction differs from the saved adopted subject or result")
        reference = finalized.get("audit_path")
        if reference is None:
            if finalized["final_metrics"] is not None:
                raise ValueError("Final result is missing its saved audit reference")
            return {"provided": False, "label": finalized["final_evidence_role"], "rows": {}}
        audit_path = (directory / reference).resolve()
        if (Path(reference).is_absolute() or audit_path.name != "audit.json"
                or not audit_path.is_relative_to(directory.resolve())):
            raise ValueError("Final audit reference differs from the saved result")
        if not audit_path.is_file() or digest(audit_path) != finalized["audit_sha256"]:
            raise ValueError("Final audit changed")
    if audit_path.exists():
        audit, pool = load_comparison_audit(
            audit_path.parent, comparison, records, comparison_hash=comparison_hash,
            decision=decision, decision_hash=decision_hash,
        )
        scope = pool["scope"]
        if summary.exists() and scope != "adopted":
            raise ValueError("Final audit scope differs from the adopted predictor")
        audit_hash = digest(audit_path)
        external = audit.get("external_observations")
        partition = "External" if external is not None else "Final"
        pair_context = {"partition": partition,
                        "history": external["history"] if external is not None else audit.get("final_history"),
                        "history_scope": audit.get("history_scope"), "role": audit["final_evidence_role"],
                        "source_sha256": audit_hash}
        rows = {row["id"]: dict(row) for row in audit["results"]}
        prediction_path = audit_path.with_name("predictions.npz")
        input_distance = pair_evidence = prediction_comparison = None
        native_residual_rows = []
        with np.load(prediction_path, allow_pickle=False) as arrays:
            observed = arrays["observed"]
            sample_ids = arrays["sample_id"]
            if relative := audit.get("prediction_comparison"):
                mask = arrays["prediction_comparison_region"]
                if mask.shape != sample_ids.shape or mask.dtype.kind != "b" or np.count_nonzero(mask) != relative["n_rows"]:
                    raise ValueError("Stored prediction comparison differs from its observation cohort")
                cohort = [{"sample_id": str(sample_ids[i]), "row_index": int(i)} for i in np.flatnonzero(mask)]
                prediction_comparison = _audit_prediction_comparison(relative, schema, cohort=cohort, source_sha256=audit_hash)
            input_distance = _input_distance_view(
                audit.get("input_distance"), arrays, sample_ids, partition=partition,
            )
            if audit.get("pairs"):
                pair_evidence = _audit_pair_evidence(audit, arrays, sample_ids, schema)
            columns = audit["observation_columns"]
            input_text, target_text = observation_text(arrays, len(sample_ids), len(columns["input_columns"]))
            input_reasons = arrays["input_invalid_reason"] if "input_invalid_reason" in arrays else None
            if input_reasons is not None and input_reasons.shape != sample_ids.shape:
                raise ValueError("Stored audit input validity reasons differ from the observation rows")
            audit_observations = {"role": partition, "sample_id": sample_ids.tolist(),
                                  "source_points": arrays["public_inputs"].tolist(),
                                  "columns": [v["column"] for v in input_variables(schema)],
                                  "input_units": {v["column"]: public_unit(schema, v) for v in input_variables(schema)},
                                  "readings": {**columns, "input_text": input_text.tolist(), "target_text": target_text.tolist()},
                                  **({"coordinate_valid": (input_reasons == "").tolist(),
                                      "coordinate_reason": [reason or None for reason in input_reasons.tolist()]}
                                     if input_reasons is not None else {}),
                                  "scope": audit["final_evidence_role"]}
            train_range = arrays["train_range"].tolist() if "train_range" in arrays else None
            if train_range is not None and len(train_range) != len(sample_ids):
                raise ValueError(f"Stored {partition} range labels have a different length")
            for index, candidate_id in enumerate(pool["ids"]):
                prefix = f"c{index}"
                if candidate_id not in rows:
                    continue
                if evidence := rows[candidate_id].get("native_residual_evidence"):
                    residual = arrays[f"{prefix}_native_residual"]
                    valid = arrays[f"{prefix}_native_residual_valid"]
                    if (residual.shape != sample_ids.shape or valid.shape != sample_ids.shape or valid.dtype.kind != "b"
                            or evidence["n_rows"] != len(sample_ids) or evidence["n_finite"] != np.count_nonzero(valid)
                            or not np.isfinite(residual[valid]).all()):
                        raise ValueError(f"Stored {partition} native residual differs from its observation rows")
                    native_residual_rows.extend({
                        "subject_id": candidate_id, "partition": partition, "sample_id": str(sample_id),
                        "row_index": row_index, "residual": float(value) if np.isfinite(value) else None,
                        "valid": bool(is_valid), "source_sha256": audit_hash,
                    } for row_index, (sample_id, value, is_valid) in enumerate(zip(sample_ids, residual, valid, strict=True)))
                if f"{prefix}_prediction" not in arrays:
                    continue
                prediction, valid = arrays[f"{prefix}_prediction"], arrays[f"{prefix}_valid"]
                if not len(observed) == len(prediction) == len(valid) == len(sample_ids):
                    raise ValueError(f"Stored {partition} plot coordinates have different lengths")
                rows[candidate_id]["prediction_scatter"] = dict(
                    observed=observed.tolist(), predicted=prediction.tolist(), valid=valid.tolist(),
                    sample_id=sample_ids.tolist(), scope=audit["final_evidence_role"],
                    **({"train_range": train_range} if train_range is not None else {}))
                residual = arrays[f"{prefix}_residual"]
                if len(residual) != len(observed):
                    raise ValueError(f"Stored {partition} residual has a different length")
                rows[candidate_id]["residual_scatter"] = dict(y=residual.tolist(), valid=valid.tolist())
        if not set(rows) <= {record["id"] for record in records}:
            raise ValueError("Audit contains different hypotheses")
        pairs = [
            {
                **_public_pair_metrics({**pair, **pair_context, "scope": "all", "subset": "all"}, schema),
                **{key: [_public_pair_metrics(subset, schema) for subset in pair.get(key, [])]
                   for key in ("groups", "segments")},
            }
            for pair in audit.get("pairs", [])
        ]
        return dict(
            provided=True,
            label=AUDIT_SCOPE[scope],
            scope=scope,
            partition=partition,
            history=pair_context["history"],
            history_scope=audit.get("history_scope"),
            role=audit["final_evidence_role"],
            **({"site_scope": {key: external[key] for key in ("site_scope", "overlaps_prepared_sites")}}
               if external is not None and "site_scope" in external else {}),
            exposure=deepcopy(audit["exposure"]),
            observation_use=audit["observation_use"],
            observation_subject_ids=[row["id"] for row in audit["results"]],
            comparison_risk=deepcopy(audit.get("comparison_risk")),
            selection_changed=audit.get("selection_changed"), refit=audit.get("refit"),
            rows=rows,
            source=str(audit_path.resolve()),
            source_sha256=audit_hash, audit_sha256=audit_hash, observations=audit_observations,
            **({"external_observations": external} if external is not None else {}),
            **({"deferred_final_labels": audit["deferred_final_labels"]} if "deferred_final_labels" in audit else {}),
            **({"train_ranges": audit["train_ranges"]} if "train_ranges" in audit else {}),
            **({"input_distance": input_distance} if input_distance is not None else {}),
            **({"pairs": pairs} if pairs else {}),
            **({"pair_evidence": pair_evidence} if pair_evidence is not None else {}),
            **({"native_residual_rows": native_residual_rows} if native_residual_rows else {}),
            **({"prediction_comparison": prediction_comparison} if prediction_comparison is not None else {}),
        )
    raise ValueError("Provide a completed audit or final result directory")


def _interpretation_views(analysis_sources, comparisons):
    """Preserve each saved analysis and bind its recorded source paths."""
    interpretations, sources = {}, {}
    for source in analysis_sources.values():
        analysis = source["result"]
        if analysis.get("result_kind") != "interpretation.readout/v3":
            continue
        fingerprint = source["sha256"]
        sources[fingerprint] = {}
        for item in analysis.get("results", []):
            saved = {
                **item,
                "analysis_sha256": fingerprint,
                "analysis_path": source["path"],
                "conditions": [
                    {**condition, "condition_text": condition_text(condition),
                     "source_condition_text": condition_text(condition, source=True) if condition.get("source_formula") else None}
                    for condition in item.get("conditions", [])
                ],
                "paths": [
                    {**path, **({"display_id": path["path_identity"]} if path.get("path_identity") else {})}
                    for path in item.get("paths", [])
                ],
            }
            if item.get("terms") and analysis.get("term_inputs") is not None:
                saved["term_inputs"] = analysis["term_inputs"]
                saved["term_inputs_ref"] = {"analysis_sha256": fingerprint, "evidence_path": ["term_inputs"]}
            interpretations.setdefault(item["id"], []).append(saved)
            sources[fingerprint][item["id"]] = saved
    bound = []
    definition_keys = ("at", "direction", "steps", "path_unit", "input_units", "source_points", "unit")

    def source_paths(item, side):
        for ref in item[side + "_sources"]:
            paths = sources.get(ref["analysis_sha256"], {}).get(item[side], {}).get("paths", [])
            index = ref["path_index"]
            if 0 <= index < len(paths) and paths[index].get("id") == ref["path_id"]:
                yield paths[index]

    for item in comparisons:
        if item.get("axis") != "path_response_difference":
            bound.append(item)
            continue
        matches = {}
        right = list(source_paths(item, "right"))
        for a in source_paths(item, "left"):
            if a.get("path_identity") != item.get("path_identity"):
                continue
            for b in right:
                if a.get("path_identity") == b.get("path_identity") and all(
                    a.get(key) == b.get(key) for key in definition_keys
                ):
                    matches[a["display_id"]] = {key: a.get(key) for key in
                        (*definition_keys, "source_columns", "reference_geometry", "horizontal_scale")}
        bound.append({
            **item,
            "path_display_id": next(iter(matches)) if len(matches) == 1 else None,
            "path_conditions": next(iter(matches.values())) if len(matches) == 1 else None,
            "path_binding": "same frozen public path; original analyses retained" if len(matches) == 1 else
            "Stored path source is ambiguous or unavailable; retained without overlay",
        })
    return interpretations, bound


def _selection_pair_evidence(primary_dir, primary, supplemental_dir, supplemental, arrays, schema, points, observed):
    """Project every saved rowwise pair difference, never create another pair."""
    pairs = {}
    sample_ids = arrays["selection_ids"].tolist()
    n_rows = len(sample_ids)
    for folder, comparison in ((primary_dir, primary), (supplemental_dir, supplemental)):
        if not comparison or not comparison["pairs"]:
            continue
        with np.load(Path(folder) / "pair_arrays.npz", allow_pickle=False) as evidence:
            for pair in comparison["pairs"]:
                ids = (pair["left"], pair["right"])
                if ids in pairs:
                    continue
                key = pair["array_key"] + "_selection"
                difference = evidence[key]
                saved_valid = evidence[key + "_valid"]
                joint = evidence[key + "_joint_valid"]
                if any(value.shape != (n_rows,) for value in (difference, joint, saved_valid)):
                    raise ValueError("Saved pair evidence does not align with the frozen Selection rows")
                public, working_valid, valid = _public_difference(difference, saved_valid, schema)
                pairs[ids] = {
                    "left": ids[0], "right": ids[1],
                    "difference": public,
                    "joint_prediction_valid": joint.tolist(),
                    "working_difference_valid": working_valid,
                    "difference_valid": valid,
                }
                loss_key = key + "_squared_error_difference"
                loss, loss_valid = evidence[loss_key], evidence[loss_key + "_valid"]
                if loss.shape != (n_rows,) or loss_valid.shape != (n_rows,):
                    raise ValueError("Saved loss differences do not align with the frozen Selection rows")
                public, working_valid, valid = _public_difference(loss, loss_valid, schema, squared=True)
                pairs[ids].update(squared_error_difference=public, working_squared_error_difference_valid=working_valid,
                                  squared_error_difference_valid=valid)
    if not pairs:
        return None
    group_labels = arrays.get("selection_groups")
    return {
        "sample_id": sample_ids,
        "group": group_labels.tolist() if group_labels is not None else [None] * n_rows,
        "observed": observed.copy(),
        "inputs": {
            variable["column"]: _public_values(points[:, index], {**schema, "target": variable}).tolist()
            for index, variable in enumerate(input_variables(schema))
        },
        "input_units": {variable["column"]: public_unit(schema, variable) for variable in input_variables(schema)},
        "pairs": list(pairs.values()),
    }


def _slice_pair_rows(context, records, arrays, schema, comparisons):
    """Project the saved predictions and differences at the declared slice points."""
    slices = context.get("slices", {})
    if not slices:
        return []
    indices = {record["id"]: i for i, record in enumerate(records)}
    unit = public_unit(schema, schema["target"])
    rows, seen = [], set()
    for directory, comparison in comparisons:
        if not comparison or not any(pair.get("slice_differences") for pair in comparison["pairs"]):
            continue
        with np.load(Path(directory) / "pair_arrays.npz", allow_pickle=False) as evidence:
            for pair in comparison["pairs"]:
                left, right = pair["left"], pair["right"]
                for name, key in pair.get("slice_differences", {}).items():
                    identity = (left, right, name)
                    if identity in seen:
                        continue
                    seen.add(identity)
                    spec = slices[name]
                    in_domain = np.asarray(spec["input_valid"], dtype=bool)
                    variables = input_variables(schema)
                    points = spec["source_points"]
                    input_units = spec["input_units"]
                    saved_fields = [f"c{indices[cid]}_slice_{name}" for cid in (left, right)]
                    lp, rp = (arrays[f"{field}_prediction"] for field in saved_fields)
                    lv, rv = (arrays[f"{field}_valid"] for field in saved_fields)
                    difference = evidence[key]
                    working_valid = evidence[key + "_valid"] & np.isfinite(difference)
                    joint = evidence[key + "_joint_valid"]
                    if any(value.shape != (len(points),) for value in (in_domain, lp, rp, lv, rv, joint, working_valid)):
                        raise ValueError("Saved slice evidence does not align with the declared input points")
                    vleft = _public_values(np.where(lv, lp, np.nan), schema)
                    vright = _public_values(np.where(rv, rp, np.nan), schema)
                    public = _signed_values(np.where(working_valid, difference, np.nan), schema)
                    columns = [v["column"] for v in variables]
                    for i, point in enumerate(points):
                        rows.append({
                            "left": left, "right": right, "slice": name, "point_index": i,
                            "feature": spec["feature"], "inputs": dict(zip(columns, point, strict=True)),
                            "input_coordinates": "public source inputs",
                            "input_units": input_units, "input_valid": bool(in_domain[i]),
                            "left_prediction": float(vleft[i]) if np.isfinite(vleft[i]) else None,
                            "right_prediction": float(vright[i]) if np.isfinite(vright[i]) else None,
                            "left_valid": bool(lv[i]), "right_valid": bool(rv[i]), "joint_prediction_valid": bool(joint[i]),
                            "left_minus_right": float(public[i]) if np.isfinite(public[i]) else None,
                            "working_difference_valid": bool(working_valid[i]), "difference_valid": bool(np.isfinite(public[i])),
                            "unit": unit,
                        })
    return rows


def _verify_comparison(path, comparison, *, primary=None):
    """Check saved comparison evidence without resolving any new comparison."""
    if primary is None:
        if digest(Path(comparison["study"]) / "study.json") != comparison["study_sha256"]:
            raise ValueError("Comparison context changed")
    elif (comparison["study_sha256"] != primary["study_sha256"]
          or comparison["candidates"] != primary["candidates"]):
        raise ValueError("Supplement must preserve the exact frozen hypothesis/numerical pool")
    for analysis in comparison["analyses"]:
        if digest(analysis["path"]) != analysis["sha256"]:
            raise ValueError("Analysis evidence changed" if primary is None else "Supplementary analysis changed")


def _read_decision(directory, comparison_hash, records):
    if directory is None:
        return None, None
    path = Path(directory) / "decision.json"
    decision, fingerprint = read_json(path), digest(path)
    if decision["comparison_sha256"] != comparison_hash:
        raise ValueError("Decision belongs to different comparison evidence")
    selected = next((r for r in records if r["id"] == decision.get("selected_id")), None)
    if selected is not None and selected.get("subject") != decision.get("subject"):
        raise ValueError("Displayed decision execution view differs")
    return decision, fingerprint


def interval_directory(directory, decision, decision_dir):
    if directory is None and decision_dir is not None and decision and decision.get("interval_sha256"):
        if not decision.get("interval_path"):
            raise ValueError("Provide the calibration artifact assessed by the displayed use decision")
        directory = Path(decision_dir) / decision["interval_path"]
    return directory


def _read_interval(directory, coverage, decision, decision_hash, study_hash, *, decision_dir):
    directory = interval_directory(directory, decision, decision_dir)
    if coverage is not None and directory is None:
        raise ValueError("Coverage requires its named prediction interval")
    if directory is None:
        return None
    from .prediction_intervals import coverage_observation_use, read_interval_evidence

    interval, point, fingerprint = read_interval_evidence(
        directory, decision=decision, decision_sha256=decision_hash,
    )
    if interval.get("study_sha256") != study_hash:
        raise ValueError("Prediction interval belongs to another immutable study")
    interval = {**interval, "artifact_sha256": fingerprint, "heldout": read_json(coverage) if coverage else None}
    if coverage:
        coverage_observation_use(interval["heldout"], fingerprint, calibration=interval, schema=point["schema"])
    return interval


def _card_equations(record, row, context, summary, inference, *, include_parts=True):
    """Keep explicit, ensemble, implicit and native-only equation evidence distinct."""
    fields = {"members": []}
    if record["kind"] == "explicit":
        fields.update(_equation_fields(equation_outputs(record["equation"], context, n_nodes=row.get("n_nodes"), include_parts=include_parts)))
    elif record["kind"] == "ensemble":
        fields["formula"] = "Native ensemble: " + record["execution_view"]["name"]
        fields["uncertainty_scope"] = record.get("uncertainty_scope")
        # Exact serialized-state groups only. They are not algebraic or mechanism groups.
        groups = {}
        for index, member in enumerate(record["members"]):
            group = value_digest(member["equation"])
            groups.setdefault(group, []).append(index)
        for index, member in enumerate(record["members"]):
            group = value_digest(member["equation"])
            indices = groups[group]
            fields["members"].append(
                dict(
                    index=index,
                    id=member.get("candidate_id", member.get("id", str(index))),
                    weight=member["weight"],
                    exact_state_group=group[:12],
                    group_count=len(indices),
                    group_mass=sum(record["members"][i]["weight"] for i in indices),
                    participates="positive native mass" if member["weight"] > 0 else "retained zero-mass member",
                    **_equation_fields(equation_outputs(member["equation"], context, include_parts=include_parts)),
                    native_check=member.get("native_check"),
                    coefficient_unit_inference=(inference if len(record["members"]) == 1
                        else row["component_coefficient_units"][index]),
                )
            )
    elif record["kind"] == "implicit":
        fields["residual"] = dict(
            **_equation_fields(equation_outputs(record["residual"], context, residual=True, include_parts=include_parts)),
            evidence=row.get("residual_evidence"),
            prediction_unavailable_reason=record.get("prediction_unavailable_reason"),
        )
        fields.update(_equation_fields(equation_outputs(record.get("predictor"), context, include_parts=include_parts)))
    elif record["kind"] == "native_result":
        fields["native_result"] = {
            "native_execution_status": summary.get("native_execution_status", "unverified"),
            "portable_status": summary.get("portable_status", "not recorded"),
            "prediction_status": "unavailable",
            "required_semantics": "not evaluated without a faithful executable view; unavailable is not a failed law",
            "native_output_id": record.get("native_output_id"),
            "scope": "Saved native result fields only. Referenced binaries/assets are not executed or implicitly bundled; no portable equation is invented.",
        }
        if record.get("native_output_id"):
            from .profile_evidence import native_admission, native_output_evidence

            original = native_output_evidence(record)["output"]
            fields["native_result"].update(native_snapshot_sha256=original["native_snapshot_sha256"],
                admission=deepcopy(original["admission"]),
                formal_unavailable_reason=record.get("formal_unavailable_reason"))
            fields["native_admission"] = native_admission(original)
            fields["numerical_availability"] = deepcopy(original.get("numerical_availability"))
        else:
            fields["native_result"]["retained_native_record"] = record["origin"]["summary"]
        if record.get("formal_declaration") is not None:
            from .formula import mathematical_declaration

            declaration = mathematical_declaration(record, context)
            output = equation_outputs(declaration["equation"], declaration["schema"],
                                      declaration=True, include_parts=include_parts)
            fields.update(_equation_fields(output))
            fields["state_role"] = "native出力のformal実数解釈・数値実行は非受理"
            fields["native_admission"] = deepcopy((declaration.get("source") or {}).get("native_admission"))
            fields["native_result"]["formal_status"] = "verified interpretation; not numerical admission"
    return fields


def _candidate_cards(context, records, rows, comparison, arrays, *, schema, audit, interpretations,
                     questions, output_rule, mappings, observed, part_ids):
    """Project saved candidate, equation and Selection evidence into public coordinates."""
    array_names = set(arrays)
    unit = public_unit(schema, context["target"])
    cards, budget_owners, budget_fingerprints = [], {}, {}
    for record, row, compared in zip(records, rows, comparison["candidates"], strict=True):
        origin = record.get("origin", {})
        summary = origin.get("summary", {})
        estimator = (origin.get("fit") or {}).get("method")
        method = origin.get("engine")
        if estimator:
            fitted = {"least_squares": "Least-squares fit", "linear_deming": "Deming regression fit"}.get(
                estimator, str(estimator) + " fit")
            method = f"{method} / {fitted}" if method else fitted
        card = dict(
            id=record["id"],
            record=deepcopy(record),
            kind=record["kind"],
            subject=record.get("subject"),
            method=method or "unverified source",
            seed=origin.get("seed"),
            variant=record.get("variant"),
            syntax=compared.get("family"),
            hypothesis=context.get("hypothesis_groups", {}).get(record["id"]),
            eligible=row["eligible"],
            reason=row.get("reason"),
            native_check=record.get("native_check"),
            discovery_origin=record.get("discovery_origin"),
            discovery_parent=record.get("discovery_parent"),
            discovery_fit=record.get("discovery_fit"),
            domain_certificate=record.get("domain_certificate"),
            native_fidelity=row.get("native_fidelity"),
            coefficient_unit_inference=row.get("coefficient_unit_inference"),
            selection=_metrics(row.get("metrics", {}).get("selection"), schema),
            complexity=dict(nodes=row.get("n_nodes"), free=row.get("n_parameters")),
            applicable_schema=row.get("applicable_schema"),
            checks=row.get("checks", []),
            constraint_application=row.get("constraint_application"),
            response_evaluation=row["response_evaluation"],
            selection_strata={
                name: _metrics(value, schema) for name, value in row.get("strata", {}).get("selection", {}).items()
            },
            selection_groups={name: _metrics(value, schema) for name, value in row.get("groups", {}).items()},
            selection_regions={name: _metrics(value, schema) for name, value in row.get("regions", {}).items()},
            final=audit["rows"].get(record["id"]),
            interpretations=interpretations.get(record["id"], []),
            template=row.get("template"),
            local_parameter_identifiability=row.get("local_parameter_identifiability"),
            questions=[q for q in questions if q["candidate_id"] == record["id"]],
            quantities=deepcopy(row.get("quantities", [])),
            execution_view=record.get("execution_view"),
            source=dict(
                status=summary.get("status", "not recorded"),
                native_execution_status=summary.get("native_execution_status"),
                wall_seconds=summary.get("wall_seconds"),
                response_enforcement=(row.get("constraint_application") or {}).get("response_enforcement"),
                recovery_seconds=summary.get("recovery_seconds"),
                reason=summary.get("reason", record.get("unavailable_reason")),
                termination=summary.get("termination_reason"),
                native_work=summary.get("native_work"),
                scope=summary.get("checkpoint_scope", summary.get("work_scope")),
                fit=origin.get("fit"),
                knowledge=origin.get("knowledge"),
                artifacts=summary.get("native_artifacts", origin.get("artifact")),
                effective_profile=summary.get("resolved_native_profile"),
                requested_max_nodes=(summary.get("requested_constraints") or {}).get(
                    "max_nodes", (summary.get("source_complexity_budget") or {}).get("max_nodes")),
                source_complexity_budget=summary.get("source_complexity_budget"),
                profile_evidence=origin.get("profile_evidence"),
                native_candidates=summary.get("native_candidates"),
                exported_candidates=summary.get("exported_candidates"),
                rejected_exports=deepcopy(summary.get("rejected_exports")),
            ),
            parameters=[],
            formula=None,
            public_formula=None,
            public_rule=output_rule,
            mappings=mappings,
            residual=None,
            members=[],
        )
        budget = summary.get("source_complexity_budget")
        if budget is not None:
            key = id(budget)
            if key not in budget_fingerprints:
                budget_fingerprints[key] = value_digest(budget)
            fingerprint = budget_fingerprints[key]
            if fingerprint in budget_owners:
                card["source"].pop("source_complexity_budget")
                card["source"]["source_complexity_budget_ref"] = budget_owners[fingerprint]
            else:
                budget_owners[fingerprint] = record["id"]
        card.update(_card_equations(record, row, context, summary, card["coefficient_unit_inference"], include_parts=record["id"] in part_ids))
        if row.get("response_validation") is not None:
            response = row["response_validation"]
            request = context["response_validation"]
            card["response_validation"] = {
                **response,
                "pairs": request["pairs"],
                "unit": unit,
                "metrics": _metrics(response["metrics"], schema),
                "max_rmse": float(model_output(request["max_rmse"], schema, difference=True)),
                **{
                    key: [
                        _signed_number(v, schema) if v is not None else None
                        for v in response[key]
                    ]
                    for key in ("observed_difference", "predicted_difference")
                },
            }
        if record.get("source_schema"):
            card["source_schema"] = record["source_schema"]
        # Stored Selection residual scatter, formatted in public coordinates only.
        i = len(cards)
        prediction_key, residual_key = f"c{i}_selection_prediction", f"c{i}_selection_residual"
        has_prediction, has_residual = prediction_key in array_names, residual_key in array_names
        if has_prediction or has_residual:
            valid = arrays[f"c{i}_selection_valid"].tolist()
        if has_prediction:
            card["prediction_scatter"] = _audit_scatter(dict(
                observed=observed.copy(),
                sample_id=arrays["selection_ids"].tolist(),
                predicted=arrays[prediction_key].tolist(),
                valid=valid,
                scope="Stored Selection rows; no Final data opened or predictions recomputed",
            ), schema, ("predicted",))
        if has_residual:
            card["residual_scatter"] = _audit_scatter(dict(
                y=arrays[residual_key].tolist(),
                valid=valid.copy() if has_prediction else valid,
                y_label=f"observed - prediction [{unit}]",
                scope="Selection rows at their actual covariates; not fixed-condition causal response",
            ), schema, ("y",), difference=True)
        cards.append(card)
    return cards


def _display_subjects(comparison, cards, show_ids, decision):
    """Read the frozen display subjects or an explicit presentation override."""
    known_ids = {c["id"] for c in cards}
    saved_ids, saved_rule = comparison["display_ids"], comparison["display_rule"]
    if len(set(saved_ids)) != len(saved_ids) or not set(saved_ids) <= known_ids:
        raise ValueError("Frozen comparison display IDs differ from this pool")
    if show_ids is not None:
        chosen = list(show_ids)
        if len(set(chosen)) != len(chosen) or not set(chosen) <= known_ids:
            raise ValueError("Display IDs must be unique subjects from this pool")
        display_rule = "Explicit presentation override. Saved comparison and any adoption remain unchanged."
    else:
        chosen, display_rule = list(saved_ids), saved_rule
    selected_id = (decision or {}).get("selected_id")
    if selected_id and selected_id not in chosen:
        chosen.insert(0, selected_id)
    return chosen, display_rule


def build_report_view(
    comparison_dir,
    *,
    decision_dir=None,
    show_ids=None,
    prediction_interval=None,
    coverage=None,
    audit_dir=None,
    supplemental_comparison=None,
    _defer_diagnostics=False,
):
    path = Path(comparison_dir) / "comparison.json"
    comparison = read_comparison(path)
    with open_study_evidence(comparison["study"]) as evidence:
        return project_report_view(_assemble_report_view(
            path, comparison, evidence, decision_dir=decision_dir, show_ids=show_ids,
            prediction_interval=prediction_interval, coverage=coverage, audit_dir=audit_dir,
            supplemental_comparison=supplemental_comparison,
        ), _defer_diagnostics=_defer_diagnostics)


def _assemble_report_view(path, comparison, evidence, *, decision_dir, show_ids, prediction_interval,
                          coverage, audit_dir, supplemental_comparison):
    comparison_dir = path.parent
    comparison_hash = digest(path)
    context, records, rows, arrays = evidence
    _verify_comparison(path, comparison)
    decision, decision_hash = _read_decision(decision_dir, comparison_hash, records)
    schema, columns, mappings, output_rule = _public_mapping(context)
    audit = _audit_view(audit_dir, comparison, decision, decision_hash, records, comparison_hash=comparison_hash,
                        schema=schema)
    if "prediction_comparison" not in audit and (unavailable := comparison.get("prediction_comparison_unavailable")):
        audit["prediction_comparison"] = _audit_prediction_comparison(unavailable, schema, source_sha256=comparison_hash)
    unit = public_unit(schema, context["target"])
    audit = {
        **audit,
        "rows": {key: _audit_quantities(row, schema) for key, row in audit["rows"].items()},
        "unit": unit,
        "quantity_coordinate": "public",
    }
    interval = _read_interval(prediction_interval, coverage, decision, decision_hash, comparison["study_sha256"],
                              decision_dir=decision_dir)
    supplemental = None
    if supplemental_comparison is not None:
        supplemental_path = Path(supplemental_comparison) / "comparison.json"
        supplemental = read_comparison(supplemental_path)
        _verify_comparison(supplemental_path, supplemental, primary=comparison)
    cross_method_pareto = comparison.get("cross_method_pareto")
    if cross_method_pareto is None and supplemental is not None:
        cross_method_pareto = supplemental.get("cross_method_pareto")
    # A supplement adds evidence. It never replaces the evidence that supported
    # the frozen decision or suppresses an existing analysis/limitation.
    analysis_sources = {a["sha256"]: a for a in [*comparison["analyses"], *(supplemental or {}).get("analyses", [])]}
    # Frozen primary evidence remains authoritative for overlapping pairs;
    # same-pool supplementary comparisons add the missing requested pairs.
    display_pairs = {}
    pair_sources = [(path, comparison)]
    if supplemental is not None:
        pair_sources.insert(0, (supplemental_path, supplemental))
    for source_path, source in pair_sources:
        pair_context = {"partition": "Selection", "history": "used_for_comparison",
                        "history_scope": "These observations were used in this saved Selection comparison; no unused independent-audit claim",
                        "role": "Selection comparison; not an independent observation audit",
                        "source_sha256": digest(source_path), "comparison_scope": source["pair_scope"]["mode"]}
        for pair in source["pairs"]:
            display_pairs[pair["left"], pair["right"]] = {
                **_public_pair_metrics({**pair, **pair_context, "scope": "all", "subset": "all"}, schema),
                **{key: [_public_pair_metrics(subset, schema) for subset in pair.get(key, [])]
                   for key in ("selection_groups", "selection_segments")},
            }
    analyses = [{**a["result"], "analysis_sha256": a["sha256"], "analysis_path": a["path"]} for a in analysis_sources.values()]
    analysis_comparisons = {
        value_digest(item): item
        for item in [*comparison["analysis_comparisons"], *(supplemental["analysis_comparisons"] if supplemental else [])]
    }
    interpretations, analysis_comparisons = _interpretation_views(analysis_sources, analysis_comparisons.values())
    questions = [q for analysis in analyses for q in resolved_questions(analysis)]
    points = arrays["selection_source_X"]
    observed = _public_values(arrays["selection_y"], schema).tolist()
    cards = _candidate_cards(
        context, records, rows, comparison, arrays, schema=schema, audit=audit, interpretations=interpretations,
        questions=questions, output_rule=output_rule, mappings=mappings, observed=observed,
        part_ids=set(show_ids if show_ids is not None else comparison["display_ids"]) | set(interpretations) | ({decision["selected_id"]} if decision and decision.get("selected_id") else set()),
    )
    chosen, display_rule = _display_subjects(comparison, cards, show_ids, decision)
    if show_ids is None:
        requested = [identifier for identifier in context.get("parameter_evidence_ids", []) if identifier not in chosen]
        if requested:
            chosen.extend(requested)
            display_rule += " Explicitly requested coefficient evidence is also displayed; the frozen comparison cohort and pairs are unchanged."
    from .figure_output import method_color

    numbers = {candidate_id: i + 1 for i, candidate_id in enumerate(sorted(card["id"] for card in cards))}
    for card in cards:
        card["label"] = f"E{numbers[card['id']]}"
        card["color"] = method_color(card.get("method"))
    candidate_cards = {card["id"]: card for card in cards}
    slice_rows = _slice_pair_rows(
        context, records, arrays, schema,
        [(comparison_dir, comparison), (supplemental_comparison, supplemental)],
    )
    selection_distance = _input_distance_view(
        context.get("selection_input_distance"), arrays, arrays["selection_ids"], partition="Selection",
        prefix="selection_",
    )
    tolerance = _public_number(context["engineering_tolerance"], schema, difference=True)
    tolerance_display = {}
    if context["engineering_tolerance"] is not None and tolerance is None:
        tolerance_display["engineering_tolerance_display_reason"] = "Saved tolerance cannot be represented in the public unit"
    return dict(
        schema_version=REPORT_SCHEMA, artifact_kind="observation_comparison",
        observations=_observation_view(arrays, schema, audit),
        observation_context=_observation_context(context, arrays),
        question=context["question"],
        purpose=context["purpose"],
        data_kind=context.get("data_kind"),
        unit=unit,
        working_unit=context["target"].get("unit"),
        engineering_tolerance=tolerance,
        **tolerance_display,
        columns=columns,
        mappings=mappings,
        geometry=context.get("input_geometry"),
        observation_model=context.get("observation_model"),
        study_sha256=comparison["study_sha256"],
        comparison_sha256=comparison_hash,
        selection_rows=len(observed),
        **({"selection_input_distance": selection_distance} if selection_distance is not None else {}),
        decision=decision,
        decision_sha256=decision_hash,
        audit=audit,
        interval=interval,
        exposure=dict(
            selection_snapshot={
                **context["final_exposure"],
                "declared_history": context.get("final_history", "unknown"),
            },
            audit_at_execution=deepcopy(audit.get("exposure")),
        ),
        scoring=comparison["scoring"],
        method_groups=deepcopy(comparison["method_groups"]),
        cross_method_pareto=deepcopy(cross_method_pareto),
        method_summaries=[{
            **summary,
            "selection": _metrics(summary.get("selection"), schema),
            "improvement": _public_number(summary.get("improvement"), schema, difference=True),
            "unit": unit,
        } for summary in comparison.get("method_summaries", [])],
        pair_scope=comparison["pair_scope"],
        candidates=cards,
        simpler_alternatives=[
            {
                **entry,
                **{key: _public_number(entry[key], schema, difference=True)
                   for key in ("representative_score", "alternative_score", "score_increase")},
                "alternative_formula": candidate_cards[entry["alternative_id"]].get("public_formula")
                or candidate_cards[entry["alternative_id"]].get("formula"),
                "unit": unit,
            }
            for entry in comparison["simpler_alternatives"]
        ],
        comparison_subject_ids=list(comparison["display_ids"]),
        comparison_subject_rule=comparison["display_rule"],
        display_ids=chosen,
        display_rule=display_rule,
        pair_display_scope="Frozen primary pairs plus explicitly requested same-pool supplemental pairs. Primary retained on overlap; supplemental results are display evidence, not a changed adoption decision.",
        pairs=list(display_pairs.values()),
        unavailable_prediction_comparisons=[
            pair for saved in (comparison, supplemental) if saved
            for pair in saved.get("unavailable_prediction_comparisons", [])
        ],
        selection_pair_evidence=_selection_pair_evidence(
            comparison_dir, comparison, supplemental_comparison, supplemental, arrays, schema, points, observed,
        ),
        **({"slice_pair_rows": slice_rows} if slice_rows else {}),
        analysis_comparisons=analysis_comparisons,
        analyses=analyses,
        evidence_notes=[],
        context={
            key: context.get(key)
            for key in (
                "variables", "target", "unit_coordinates", "data_roles", "constraint_application", "runtime",
                "data_sha256", "split_sha256", "prepared_sha256", "group_column", "strata_column",
                "data_kind", "source_metadata", "partitions", "final_history", "final_exposure", "comparison_risk",
                "parameter_evidence_ids",
            )
        },
        supplemental_comparison_sha256=digest(Path(supplemental_comparison) / "comparison.json")
        if supplemental_comparison
        else None,
    )


def _observation_view(arrays, schema, audit):
    """Project frozen input coordinates; do not open Final or predict at new points."""
    columns = [v["column"] for v in input_variables(schema)]
    units = {v["column"]: public_unit(schema, v) for v in input_variables(schema)}
    original = observation_columns(schema)
    sets = []
    for partition, label in (("train", "Train"), ("selection", "Selection")):
        points = source_public(arrays[partition + "_X"], schema, source=arrays[partition + "_source_X"],
                               allow_invalid=True)
        input_text, target_text = observation_text(arrays, len(points), len(columns), prefix=partition + "_")
        input_reasons = arrays.get(partition + "_input_invalid_reason")
        sets.append({"role": label, "sample_id": arrays[partition + "_ids"].tolist(),
                     "source_points": points.tolist(), "columns": columns, "input_units": units,
                     "readings": {**original, "input_text": input_text.tolist(), "target_text": target_text.tolist()},
                     "coordinate_valid": (np.isfinite(points).all(axis=1)
                                          & np.asarray(arrays.get(partition + "_input_observation_valid", np.ones(len(points), dtype=bool)))).tolist(),
                     **({"coordinate_reason": [reason or None for reason in input_reasons.tolist()]}
                        if input_reasons is not None else {}),
                     "scope": "Frozen observed input coordinates; geometry is not a proof of joint support or accuracy"})
    if "observations" in audit:
        sets.append(audit["observations"])
    return {"available": True, "sets": sets, "default_axes": columns[:2]}


def _artifact_view(kind, question, schema, *, source):
    """Common saved readout, with absent scientific stages explicitly inapplicable."""
    _, columns, mappings, _ = _public_mapping(schema)
    target = schema.get("target", {})
    return {"schema_version": REPORT_SCHEMA, "artifact_kind": kind, "question": question, "purpose": kind,
            "data_kind": "Mathematical declaration; no observations" if kind == "formula_analysis" else "Saved analysis",
            "artifact_source": source, "unit": public_unit(schema, target), "working_unit": target.get("unit"),
             "columns": columns, "mappings": mappings, "context": schema, "candidates": [], "display_ids": [],
            "display_rule": "Explicit saved analysis subjects; no implicit selection or adoption",
            "observations": {"available": False, "sets": [], "default_axes": []},
             "pairs": [], "pair_scope": {"ids": [], "mode": "not applicable"},
            "pair_display_scope": "No observational pair comparison in this artifact",
             "analysis_comparisons": [], "analyses": [], "artifact_readouts": [], "evidence_notes": []}


def _declaration_card(identifier, equation, schema, *, method, origin, declaration=False):
    output = equation_outputs(equation, schema, declaration=declaration)
    _, _, mappings, rule = _public_mapping(schema)
    return {"id": identifier, "label": identifier, "kind": "explicit", "method": method,
            "source": {"origin_kind": "declaration", "knowledge": origin}, "variant": "declaration",
             "subject": None, "seed": None, "reason": None,
            "complexity": {"nodes": output["n_nodes"], "free": sum(p.get("numeric_free", p["role"] == "free") for p in output["parameters"])},
            "parameters": output["parameters"], "formula": output["text"], "public_formula": output["public_text"],
            "equation_output": output,
             "public_rule": rule,
             "mappings": mappings, "members": [], "residual": None, "checks": [], "questions": [],
            "interpretations": [], "color": "#455d6b"}


def _saved_subject_card(identifier, record, schema, *, method, origin):
    """Keep an ensemble/relation a real subject, never a substituted scalar."""
    if record["kind"] == "explicit":
        card = _declaration_card(identifier, record["equation"], schema, method=method, origin=origin)
    else:
        card = {"id": identifier, "label": identifier, "kind": record["kind"], "method": method,
                "source": {"origin_kind": "frozen_subject", "knowledge": origin}, "variant": record.get("variant"),
                "subject": record.get("subject"), "seed": None, "reason": None,
                "complexity": {}, "parameters": [],
                "formula": None, "public_formula": None, "equation_output": None, "residual": None,
                "members": [], "mappings": [], "public_rule": "Frozen saved execution view; no scalar substitute",
                "checks": [], "questions": [], "interpretations": [], "color": "#455d6b"}
        row = {"component_coefficient_units": record.get("component_coefficient_units", [
            member.get("coefficient_unit_inference", {}) for member in record.get("members", [])])}
        card.update(_card_equations(record, row, schema, {}, None))
    card.update(subject=record.get("subject"), execution_view=record.get("execution_view"), record=deepcopy(record))
    return card


def _append_fit_subjects(view, result):
    """Expose only the owner's named baseline fit, never trials or bootstrap draws."""
    from .coordinates import prediction_schema

    known = {card["id"]: card for card in view["candidates"]}
    for item in result.get("results", []):
        record = item.get("prediction_record")
        if not isinstance(record, dict) or (record.get("origin") or {}).get("kind") not in {"derived_fit", "group_fit"}:
            continue
        identifier = record["id"]
        if identifier in known:
            if value_digest(known[identifier].get("record")) != value_digest(record):
                raise ValueError("Named fit subject identity refers to different saved states")
            continue
        origin = record["origin"]
        parent = origin["parent"]["id"]
        group = origin.get("experiment")
        card = _saved_subject_card(identifier, record, prediction_schema(record), method="解析内Train fit",
                                  origin="Owner-verified baseline fit; request subject retained separately")
        card.update(role="analysis_fit", parent_id=parent,
                    state_role=("共同fitの既知実験 " + group["value"]) if group is not None else "解析内のTrain基準fit",
                    source={**card["source"], **deepcopy(origin)})
        view["candidates"].append(card)
        known[identifier] = card


def build_formula_view(directory):
    from .formula import read_formula_analysis, read_formula_request

    directory = Path(directory).resolve()
    declaration, result = read_formula_analysis(directory)
    saved_options = read_formula_request(directory)
    schema = declaration["schema"]
    reference = ({"reference": deepcopy(saved_options["reference"]),
                  "reference_scope": "Explicit public input point; relative terms are differences from this point only",
                  "reference_input_units": {variable["column"]: public_unit(schema, variable) for variable in input_variables(schema)}}
                 if "reference" in saved_options else {})
    source = {"path": str(directory), "manifest_sha256": digest(directory / "manifest.json"),
              "formula_sha256": result["formula_sha256"], "declaration_sha256": value_digest(declaration),
              "result_sha256": digest(directory / "result.json")}
    view = _artifact_view("formula_analysis", f"宣言式「{declaration['id']}」の構造・成立条件と明示した数量・数学要求への回答", schema, source=source)
    source_metadata = (declaration.get("source") or {}).get("metadata") or {}
    if "constraint_application" in source_metadata:
        view["context"] = {**view["context"], "constraint_application": deepcopy(source_metadata["constraint_application"])}
    output_equation = result.get("bound_equation", declaration["equation"])
    card = _declaration_card(declaration["id"], output_equation, schema, method="Declared formula",
                             origin="User declaration; no search or fit", declaration=True)
    card.update(record=deepcopy(declaration), declaration_sha256=value_digest(declaration), coefficient_unit_inference=result.get("coefficient_units"))
    analysis = {**result, "analysis_sha256": source["result_sha256"], "analysis_path": str(directory / "result.json"),
                "method": "formula", "terms": [], "paths": deepcopy(result.get("paths", [])), **deepcopy(reference),
                "conditions": [{"operator": "declared guard", "sample": {}, "source_condition_text": text,
                                "condition_text": text, "dependency": "Declared AST",
                                "unavailable_reason": "Symbolic condition; no observation count"}
                               for text in card["equation_output"]["domain_conditions"]]}
    for path in analysis["paths"]:
        if path.get("outcome") == "unavailable":
            continue
        identity = _readout_path_identity(path)
        path.update(path_identity=identity, display_id=identity)
    card["interpretations"] = [analysis]
    cards = [card]
    for index, transformed in enumerate([*result.get("transformations", []), *result.get("reductions", [])], 1):
        if transformed.get("outcome") != "ok" or not transformed.get("equation"):
            continue
        derived = _declaration_card(f"{declaration['id']}/derived/{index:03d}", transformed["equation"], schema,
                                    method="Mathematical " + transformed["kind"], origin="Explicit saved mathematical transformation", declaration=True)
        if transformed.get("formula"):
            declaration_path = (directory / transformed["formula"]).resolve()
            if not declaration_path.is_relative_to(directory):
                raise ValueError("Derived formula must remain inside its verified artifact")
            derived["record"] = read_json(declaration_path)
        saved = {**transformed, "analysis_sha256": source["result_sha256"], "method": "formula",
                 "terms": [], "paths": deepcopy(transformed.get("paths", [])), **deepcopy(reference)}
        for path in saved["paths"]:
            if path.get("outcome") == "unavailable":
                continue
            identity = _readout_path_identity(path)
            path.update(path_identity=identity, display_id=identity)
        derived["interpretations"] = [saved]
        derived["source"]["equivalence_scope"] = transformed.get("equivalence_scope", transformed.get("scope"))
        derived["source"]["formula"] = transformed.get("formula")
        derived["source"]["prediction"] = transformed.get("prediction")
        cards.append(derived)
    from .hypotheses import read_prediction_evidence
    for item, prediction in [(card, result.get("prediction")), *[(c, c["source"].get("prediction")) for c in cards[1:]]]:
        if prediction:
            prediction_path = (directory / prediction).resolve()
            if not prediction_path.is_relative_to(directory):
                raise ValueError("Formula prediction must remain inside its verified artifact")
            record, _, _ = read_prediction_evidence(prediction_path)
            item.update(subject=record["subject"], record=deepcopy(record))
    requested_result = {**result,
        "request": {"kind": "formula", "source_id": declaration["id"], "options": saved_options},
        "request_evidence": {"request_sha256": digest(directory / "request.json"),
                             "formula_sha256": result["formula_sha256"],
                             "declaration_sha256": value_digest(declaration), "subject_id": declaration["id"]}}
    view.update(candidates=cards, display_ids=[item["id"] for item in cards], analyses=[analysis],
                artifact_readouts=[{"title": "Mathematical analysis", "result": requested_result, "formula_directory": str(directory),
                                    "analysis_sha256": source["result_sha256"]}],
                missing_parameters=result.get("missing_parameters", []))
    return project_report_view(view)


def _build_statistical_view(directory):
    """Read each analysis owner's artifact; project stored values without rerunning it."""
    directory = Path(directory).resolve()
    if directory.is_file():
        manifest_path = directory.parent / "manifest.json"
        manifest = read_json(manifest_path) if manifest_path.is_file() else {}
        if ANALYSIS_MEMBER_NAMES.get(manifest.get("kind")) != directory.name:
            payload = read_json(directory)
            if payload.get("kind") == "derived_equation" and payload.get("variant") == "train_eiv_fit":
                return _eiv_view(directory)
            raise ValueError(f"Unsupported statistical result file: {directory.name}")
        directory = directory.parent
    else:
        manifest = read_json(directory / "manifest.json")
    kind = manifest.get("kind")
    if kind in {"formula_analysis", "formula_binding"}:
        return build_formula_view(directory)
    if kind == "finite_measurement_plan":
        from .measurement_design import read_measurement_plan
        return _evaluation_result_view(read_measurement_plan(directory), "measurement_plan", directory)
    if kind == "equation_evaluation":
        from .equation_evaluation.api import read_evaluation_result

        return _evaluation_result_view(read_evaluation_result(directory), kind, directory)
    if kind == "validation_result":
        return _validation_view(directory, manifest)
    if kind == "stability_result":
        from .hypotheses import read_prediction_evidence
        from .stability import read_stability_result

        result = read_stability_result(directory)
        source = {"path": str(directory), "manifest_sha256": digest(directory / "manifest.json"),
                  "result_sha256": digest(directory / "result.json")}
        subjects = [(run, subject) for run in result["runs"] for subject in run["subjects"]]
        evidence = []
        for run, subject in subjects:
            path = (directory / subject["prediction_path"]).resolve()
            if not path.is_relative_to(directory) or digest(path) != subject["prediction_sha256"]:
                raise ValueError("Stability prediction differs from the frozen result")
            record, schema, _ = read_prediction_evidence(path)
            evidence.append((run, subject, record, schema))
        schema = evidence[0][3] if evidence else {"variables": [], "target": {"unit": result["unit"], "column": "target"}}
        view = _artifact_view("stability", result["question"], schema, source=source)
        view.update(unit=result["unit"], scoring=result["observation_context"]["scoring"], columns=result["columns"], selection_rows=len(result["selection"]["sample_ids"]),
                    observation_context=deepcopy(result["observation_context"]),
                    data_kind=result["observation_context"]["data_kind"])
        selection = result["selection"]
        view["observations"] = {"available": True, "default_axes": [v["column"] for v in result["columns"]][:2],
                                "sets": [{"role": "Selection", "sample_id": selection["sample_ids"],
                                          "source_points": selection["source_points"],
                                          "columns": [v["column"] for v in result["columns"]],
                                          "input_units": {v["column"]: v["public_unit"] for v in result["columns"]},
                                          "scope": "Same frozen Selection for every experiment; no Final observations"}]}
        for run, subject, record, item_schema in evidence:
            method = subject.get("method") or record.get("origin", {}).get("engine") or "fixed-structure fit"
            if record["kind"] == "explicit":
                card = _declaration_card(subject["id"], record["equation"], item_schema, method=method,
                                         origin="Frozen repeated-experiment subject")
            else:
                card = {"id": subject["id"], "kind": record["kind"], "method": method,
                        "parameters": [], "members": [], "questions": [], "interpretations": [],
                        "formula": None, "public_formula": None, "residual": None,
                        "checks": [], "source": {}, "mappings": [], "public_rule": "Saved execution view"}
                row = {"component_coefficient_units": record.get("component_coefficient_units", [
                    member.get("coefficient_unit_inference", {}) for member in record.get("members", [])])}
                card.update(_card_equations(record, row, item_schema, {}, None))
            card.update(record=deepcopy(record), subject=record.get("subject"), execution_view=record.get("execution_view"),
                        seed=run["search_seed"], eligible=True, selection=subject["selection"], complexity=subject["complexity"],
                        source={"status": run["status"], "run_id": run["run_id"], "source_run": subject["source_run"],
                                "resample_seed": run["resample_seed"], "prediction_sha256": subject["prediction_sha256"]})
            predictions, valid = subject["selection_prediction"], subject["selection_valid"]
            if len(predictions) != len(selection["observed"]) or len(valid) != len(predictions):
                raise ValueError("Stability prediction rows differ from the frozen Selection")
            card["prediction_scatter"] = {"observed": selection["observed"], "predicted": predictions, "valid": valid,
                                          "sample_id": selection["sample_ids"], "scope": "Saved fixed Selection predictions"}
            if subject.get("selection_residual") is not None:
                card["residual_scatter"] = {"y": subject["selection_residual"], "valid": valid,
                                            "y_label": f"Observed - predicted [{result['unit']}]"}
            view["candidates"].append(card)
        from .figure_output import method_color
        for card in view["candidates"]:
            card["color"] = method_color(card["method"])
        view["display_ids"] = [card["id"] for card in view["candidates"]]
        view["artifact_readouts"] = [{"title": "Repeated experiments and all planned run states", "result": result}]
        return view
    raise ValueError(f"Unsupported statistical result artifact: {kind}")


def _eiv_view(path):
    from .eiv import read_eiv_fit

    result = read_eiv_fit(path)
    record = result["prediction_record"]
    from .coordinates import prediction_schema
    schema = prediction_schema(record)
    source = {"path": str(path), "result_sha256": digest(path)}
    view = _artifact_view("eiv_fit", "宣言した測定誤差モデルで固定構造をfitした結果（係数・潜在量・可行性）", schema, source=source)
    if "constraint_application" in result:
        view["context"] = {**view["context"], "constraint_application": deepcopy(result["constraint_application"])}
    evidence = result["eiv"]
    card = _declaration_card(result.get("candidate_id", record["id"]), record["equation"], schema,
                             method="Nonlinear EIV fit", origin="Train latent-relation fit; not a fixed-X conditional interval")
    card.update(record=deepcopy(record), subject=record["subject"], variant=result.get("variant"),
                source={"origin_kind": "train_eiv_fit", "solver_success": evidence.get("solver", {}).get("success"),
                        "reason": evidence.get("errors"), "knowledge": "Specified nonlinear measurement model"})
    view.update(candidates=[card], display_ids=[card["id"]], observation_context=deepcopy(result["observation_context"]),
                data_kind=result["observation_context"]["data_kind"],
                artifact_readouts=[{"title": "EIV fit, measurement model, latent values and solver evidence", "result": result}])
    try:
        raw = np.asarray(evidence["observed_X"], dtype=float)
        points = source_public(raw, schema, source=raw, allow_invalid=True)
        view["observations"] = {"available": True, "default_axes": [v["column"] for v in input_variables(schema)][:2],
                                "sets": [{"role": "Train", "sample_id": evidence["sample_ids"],
                                          "source_points": points.tolist(),
                                          "columns": [v["column"] for v in input_variables(schema)],
                                          "input_units": {v["column"]: public_unit(schema, v) for v in input_variables(schema)},
                                          "scope": "Observed EIV inputs, not fitted latent positions"}]}
    except ValueError as error:
        view["evidence_notes"].append("Public input projection unavailable: " + str(error))
    return view


def _evaluation_result_view(result, kind, source_path):
    # Request and owner-fit states have different scientific roles. Only the
    # requested frozen subjects become the catalog and named handoff choices.
    subjects = result.get("request_subjects", {}) if kind == "equation_evaluation" else result.get("subjects", {})
    if not isinstance(subjects, dict):
        raise ValueError("Saved analysis needs named frozen subjects")
    aliases, records = list(subjects), list(subjects.values())
    from .coordinates import prediction_schema
    schema = prediction_schema(records[0]) if records else {"variables": [], "target": {"column": "quantity", "unit": None}}
    request = result.get("request") or {}
    titles = {"quantity": "凍結式での明示数量の点値", "quantity_difference": "同じ観測を用いた二式の数量差",
              "group_fit": "共有・実験別係数の共同fit",
              "interval": "指定した数量区間と推論条件への回答",
              "measurement": "有限測定候補の費用・数量情報と保存された比較", "interpretation": "式の構造・成立条件・指定経路への回答",
              "effects": "宣言した参照観測に基づく効果と支持件数", "structure": "保存した式の構造比較への回答"}
    question = ("明示的に選んだ有限測定条件と計画の理由" if kind == "measurement_plan" else
                titles.get(request.get("kind"), "解析要求「" + str(request.get("kind")) + "」の保存回答"))
    result_file = source_path if source_path.is_file() else source_path / ("measurement_plan.json" if kind == "measurement_plan" else "result.json")
    view = _artifact_view(kind, question, schema, source={"path": str(source_path), "result_sha256": digest(result_file)})
    if "constraint_application" in result:
        view["context"] = {**view["context"], "constraint_application": deepcopy(result["constraint_application"])}
    view["purpose"] = request.get("kind", kind)
    view["purpose_label"] = question + (" / " + str(request["method"]) if request.get("method") else "")
    observations = result.get("observation_context")
    if observations is not None:
        view["observation_context"] = deepcopy(observations)
        view["data_kind"] = observations.get("data_kind")
    else:
        view["data_kind"] = "観測文脈のない保存解析。観測の由来・独立性を推定しません。"
    interpretations, _ = _interpretation_views({"saved": {"result": result, "path": str(result_file), "sha256": digest(result_file)}}, [])
    for alias, record in zip(aliases, records, strict=True):
        item_schema = prediction_schema(record)
        card = _saved_subject_card(alias, record, item_schema, method="要求した凍結式",
                                   origin="Frozen request subject; owner-fit states remain separate saved evidence")
        card.update(subject=record["subject"], interpretations=interpretations.get(alias, []))
        view["candidates"].append(card)
    _append_fit_subjects(view, result)
    # The reader has verified the inventory and scientific owner. Keep the disk
    # pool in the complete attachment instead of serializing expanded contexts
    # once per returned subject or fit state.
    saved_result = read_json(result_file)
    view.update(display_ids=[card["id"] for card in view["candidates"]],
                artifact_readouts=[{"title": question, "result": result, "stored_result": saved_result, "source_directory": str(result_file.parent),
                                    "analysis_sha256": digest(result_file)}])
    return view


def _validation_view(directory, manifest):
    from .hypotheses import read_prediction_evidence
    from .validation import read_validation_result, validation_observations, validation_points

    result = read_validation_result(directory)
    definitions = {"variables": [], "target": {"column": result["target"], "unit": result["unit"]}}
    question = result["question"] or "Predict held-out observations using the prespecified procedure"
    view = _artifact_view("cross_validation", question, definitions, source={
        "result_sha256": manifest["result_sha256"], "schedule_sha256": result["schedule_sha256"]})
    scoring = result["scoring"]
    view.update(data_kind="Cross-validation on the prepared Train population", scoring=scoring)
    tables = []
    tables.append(_readout_table("validation_plan", "評価対象と予定した実行",
        [("method", "分割方式"), ("target", "評価する学習手順"), ("parent_train_count", "親Train行数"),
         ("planned_trials", "予定fit・探索数"), ("planned_outer_predictions", "予定する取り置き予測数"),
         ("unassessed_train_ids", "取り置き対象外の元行"), ("risk", "観測の重み"),
         ("scoring", "主指標と報告指標"), ("final_history", "親Finalの宣言履歴"), ("parent_final_exposure", "親Finalの露出記録")],
        [{**result["options"], **{k: result[k] for k in ("parent_train_count", "planned_trials",
          "planned_outer_predictions", "unassessed_train_ids", "final_history", "parent_final_exposure")}, "risk": result["risk"],
          "scoring": scoring}], scope="Outer assessment uses only the original Train population."))
    for field, title in (("summaries", "反復別の全取り置き予測"), ("runs", "fold別の成績と実行状態")):
        rows = []
        for item in result[field]:
            scores = item["scores"] or {}
            rows.append({**{k: v for k, v in item.items() if k != "scores"},
                         **{k: scores.get(k) for k in scoring["report"]}, "unit": result["unit"],
                         "reason": item.get("reason") or scores.get("reason")})
        if field == "runs":
            for row in rows:
                row["series"] = f"{row['procedure']} / repeat {row['repeat']}"
        detail_columns = ([("fold", "外側fold"), ("subject_id", "凍結式"), ("chosen_setting", "内側で選んだ設定"),
                           ("fold_wall_seconds", "fold全体の費用 [s]")]
                          if field == "runs" else [("n_assessed", "完了fold"), ("n_folds", "予定fold")])
        columns = [("procedure", "学習・選択手順"), ("repeat", "反復"), *detail_columns,
                   *[(k, POINT_METRICS[k].heading(result["unit"])) for k in scoring["report"]],
                   ("n_valid", "有効行数"), ("n_planned", "予定行数")]
        if any("coverage_group_column" in row for row in rows):
            columns.extend([("coverage_group_column", "群の列"), ("n_groups_valid", "全行が有効な群数"),
                            ("n_groups_planned", "予定群数")])
        if field == "runs":
            columns.append(("trial", "試行・終了状態"))
        columns.append(("reason", "未算出理由"))
        tables.append(_readout_table("validation_" + field, title, columns, rows,
            plots=[{"kind": "fold_score", "evaluation_quantity": "outer_error", "x": "fold", "y": scoring["primary"],
                    "series": "series", "partition": "Outer assessment"}] if field == "runs" else [],
            scope=f"Primary metric {POINT_METRICS[scoring['primary']].label}. Population and weights are fixed by the plan."))
    if result["contrasts"]:
        tables.append(_readout_table("validation_contrasts", "同じ取り置き行での対照との差",
            [("procedure", "対象手順"), ("reference", "対照手順"), ("repeat", "反復"), ("metric", "評価指標"),
             ("reference_score", "対照の誤差"), ("candidate_score", "対象の誤差"), ("improvement", "対照−対象"),
             ("unit", "差の単位"), ("n_planned", "予定行数"), ("reason", "未算出理由")],
            [{**row, "unit": result["unit"]} for row in result["contrasts"]],
            scope="Descriptive paired difference on the same assessment population and weights."))
    observations = {key: validation_observations(directory / item["file"]) for key, item in result["observation_sets"].items()}
    for subject in result["subjects"]:
        record, schema, _ = read_prediction_evidence(directory / subject["prediction"])
        identifier = subject["id"]
        if record["id"] != subject["record_id"]:
            raise ValueError("Cross-validation prediction belongs to another subject")
        card = _saved_subject_card(identifier, record, schema, method=subject["procedure"],
                                   origin="Frozen outer-fold prediction")
        card.update(variant=record.get("variant"), seed=record.get("origin", {}).get("seed"))
        view["candidates"].append(card)
        frame = validation_points(observations[subject["observations"]], directory / subject["table"])
        rows = [{**row, "subject_id": identifier, "repeat": subject["repeat"], "fold": subject["fold"],
                 "predicted": float(row["predicted"]) if row["valid"] else None, "unit": result["unit"]}
                for row in frame.to_dict("records")]
        tables.append(_readout_table(identifier + "-points", "取り置き観測と凍結式の予測",
            [("subject_id", "式とfold"), ("sample_id", "元行"), ("observed", "観測"), ("predicted", "予測"),
             ("valid", "有効"), ("invalid_reason", "無効理由")],
            rows, role="evidence", scope="Outer assessment rows of one frozen fold.",
            plots=[{"kind": "observed_prediction", "evaluation_quantity": "outer_prediction",
                    "x": "observed", "y": "predicted", "series": "subject_id", "partition": "Outer assessment"}]))
    view["validation_tables"] = tables
    view["display_ids"] = [card["id"] for card in view["candidates"]]
    return view


def build_statistical_view(directory):
    return project_report_view(_build_statistical_view(directory))




def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _clean(value, _memo=None):
    _memo = {} if _memo is None else _memo
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        if id(value) not in _memo:
            _memo[id(value)] = {str(key): _clean(item, _memo) for key, item in value.items()}
        return _memo[id(value)]
    if isinstance(value, (list, tuple)):
        if id(value) not in _memo:
            _memo[id(value)] = [_clean(item, _memo) for item in value]
        return _memo[id(value)]
    return value


def _aligned(*values):
    if not all(isinstance(value, (list, tuple)) for value in values) or len({len(v) for v in values}) != 1:
        raise ValueError("Stored plot coordinates and validity masks must have equal lengths")


def _rows(series, x, y, valid, **extra):
    _aligned(x, y, valid)
    return [dict(series=series, point_index=i, x=a, y=b, valid=ok,
                 plotted=ok is True and _finite(a) and _finite(b),
                 plot_reason=None if ok is True and _finite(a) and _finite(b) else
                 "Stored invalid or unavailable row" if ok is not True else "Missing or nonfinite saved coordinate",
                 **extra)
            for i, (a, b, ok) in enumerate(zip(x, y, valid, strict=True))]


def _input_domain_summary(variables, region):
    """Describe saved numerical coordinates, without solving or boxing a region."""
    if region is None:
        region = {"kind": "box", "columns": [v["column"] for v in variables],
                  "units": {v["column"]: v.get("unit") for v in variables},
                  "bounds": [v.get("domain") for v in variables]}
        if not any(bounds is not None for bounds in region["bounds"]):
            return "指定なし"
    kind = region.get("kind")
    if kind == "intersection":
        return " ∩ ".join("(" + _input_domain_summary(variables, child) + ")" for child in region["regions"])
    if kind == "pullback":
        return "保存逆写像による元入力条件: " + _input_domain_summary(variables, region["source_domain"])
    if kind not in {"box", "affine", "observed"}:
        return (str(kind) + (" " + str(region.get("name")) + "/" + str(region.get("version")) if kind == "extension" else "")
                + "。実条件は保存した領域定義を参照（軸ごとの外側境界を全域とはしません）")
    columns = region["columns"]
    units = {v["column"]: v.get("unit") for v in variables} | (region.get("units") or {})
    labels = [str(column) + " [" + str(units.get(column) or "単位未確認") + "]" for column in columns]
    def number(value):
        return str(int(value)) if isinstance(value, (int, float)) and abs(value) < 1e12 and value == int(value) else str(value)

    conditions = []
    for name, bounds in zip(labels, region.get("bounds", [None] * len(columns)), strict=True):
        if bounds is not None and any(value is not None for value in bounds):
            conditions.append(name + " ∈ [" + number(bounds[0] if bounds[0] is not None else "−∞") + ", "
                              + number(bounds[1] if bounds[1] is not None else "+∞") + "]")
    for field in ("equalities", "inequalities"):
        saved = region.get(field) or {}
        rhs = saved.get("rhs", [])
        tolerances = saved.get("atol", 0)
        if not isinstance(tolerances, (list, tuple)):
            tolerances = [tolerances] * len(rhs)
        for coefficients, value, tolerance in zip(saved.get("matrix", []), rhs, tolerances, strict=True):
            expression = " + ".join(("" if coefficient == 1 else number(coefficient) + "·") + label
                                    for coefficient, label in zip(coefficients, labels, strict=True) if coefficient != 0) or "0"
            if field == "equalities":
                conditions.append(expression + " = " + number(value) if tolerance == 0 else "|(" + expression + ") − " + number(value) + "| ≤ " + number(tolerance))
            else:
                conditions.append("(" + expression + ") − " + number(value) + " ≤ " + number(tolerance))
    return "; ".join(conditions) if conditions else "指定なし"


def _formula_inputs(schema, *, public, residual=False):
    """Input names/units from the saved schema, independent of formula length."""
    variables = input_variables(schema) if public and "variables" in schema else schema.get("variables", [])
    if residual and schema.get("target"):
        variables = [*variables, schema["target"]]
    inputs = [{"column": variable["column"], "unit": public_unit(schema, variable) if public else variable.get("unit"),
               "coordinate_role": variable.get("coordinate_role")} for variable in variables]
    role = "公開入力（変換前の数値）" if public else "計算入力（変換後の数値）"
    names = ", ".join(item["column"] + " [" + str(item["unit"] or "単位未確認") + "]" for item in inputs)
    return {"formula_inputs": inputs, "formula_input_coordinates": "public source inputs" if public else "working execution inputs",
            "formula_input_summary": "図の式・項の" + role + ": " + (names or "入力列の保存なし")}


def _model_summaries(cards, *, external=False, include_readable=True):
    """Copy saved formulas and their parameters; never reconstruct a predictor."""
    from .figure_output import method_color

    result = {}
    for index, card in enumerate(cards, 1):
        method = card.get("method") or "unknown method"
        output = card.get("equation_output") or {}
        public = output.get("public_text") or card.get("public_formula")
        text = public or output.get("text") or card.get("formula")
        parameters = output.get("parameters", card.get("parameters", []))
        if card.get("kind") == "implicit" and not output:
            # Residual coefficients cannot be attached to an unrelated predictor.
            parameters = []
        components = []
        record = card.get("record") or {}
        schema = record.get("applicable_schema") or record.get("schema") or card.get("applicable_schema") or {}
        has_main_formula = bool(text) and card.get("kind") != "ensemble"
        main_inputs = _formula_inputs(schema, public=bool(public)) if has_main_formula else {}
        input_specs = []
        geometry = schema.get("input_geometry") or {}
        source_inputs = geometry.get("source_variables") or schema.get("variables") or []
        execution = schema.get("execution_domain")
        mapping = geometry.get("map")
        relation = "separate"
        if execution is None:
            relation, execution_summary = "not_separately_declared", None
        elif not mapping and source_inputs == schema.get("variables") and execution == geometry.get("domain"):
            relation, execution_summary = "same_as_source", "元入力域と同じ"
        elif (mapping and execution.get("kind") == "pullback" and execution.get("source_domain") == geometry.get("domain")
              and execution.get("inverse") == mapping.get("inverse")):
            relation, execution_summary = "pullback_of_source", "保存した座標変換で元入力域を判定"
        else:
            execution_summary = _input_domain_summary(schema.get("variables") or [], execution)
        declarations = card.get("declared_domains") or {}
        axis_limits = declarations.get("axis_limits") or {}
        source_region = geometry.get("domain")
        originals = geometry.get("declared_domains")
        if originals:
            source_region = originals[0] if len(originals) == 1 else {
                "kind": "intersection", "columns": [v["column"] for v in source_inputs], "regions": originals}
            source_inputs = [{**v, "domain": axis_limits.get(v["column"], {}).get("declared_working_domain")}
                             for v in source_inputs]
        chart_limits = declarations.get("chart_axis_limits")
        if chart_limits:
            limits_summary = _input_domain_summary(schema["variables"], None)
            execution_summary = " ∩ ".join(filter(None, [execution_summary, limits_summary]))
            relation = "separate"
        target = schema.get("target")
        if target and schema.get("declared_target_domains"):
            target = {**target, "domain": axis_limits.get(target["column"], {}).get("declared_working_domain"),
                      "declared_target_domains": schema["declared_target_domains"]}
        if card.get("kind") == "implicit" and card.get("residual"):
            residual = card["residual"].get("equation_output") or {}
            residual_formula = residual.get("public_text") or residual.get("text")
            component_inputs = _formula_inputs(schema, public=bool(residual.get("public_text")), residual=True) if residual_formula else {}
            if component_inputs:
                input_specs.append(component_inputs)
            components.append(dict(index="residual", label="Implicit residual R(X, y) = 0",
                                   weight=None, formula=residual_formula, **component_inputs,
                                   parameters=residual.get("parameters", []), readable=residual.get("readable") if include_readable else None))
        if card.get("kind") == "ensemble":
            text = "Native ensemble; execution view: " + str((card.get("execution_view") or {}).get("name", "not saved"))
            parameters = []
            for member in card.get("members", []):
                item = member.get("equation_output") or {}
                member_public = item.get("public_text") or member.get("public_formula")
                member_formula = member_public or item.get("text") or member.get("formula")
                component_inputs = _formula_inputs(schema, public=bool(member_public)) if member_formula else {}
                if component_inputs:
                    input_specs.append(component_inputs)
                components.append(dict(index=member.get("index"), label=f"Native ensemble member {member.get('index')}; weight={member.get('weight')!r}", weight=member.get("weight"),
                                       formula=member_formula, **component_inputs,
                                       readable=item.get("readable") if include_readable else None,
                                       parameters=item.get("parameters", member.get("parameters", []))))
        common_inputs = main_inputs or (input_specs[0] if input_specs and all(item == input_specs[0] for item in input_specs) else {})
        result[card["id"]] = dict(
            candidate_id=card["id"], number=index, method=method,
            label=card.get("label", card["id"]), color=method_color(method),
            display_name=card.get("display_name", card.get("label", card["id"])), state_role=card.get("state_role"),
            formula=text, display_formula=output.get("public_display_text") or (output.get("display_text") if not public else None),
            target_name=card.get("target_name"), coordinate="public" if public or (
                not has_main_formula and common_inputs.get("formula_input_coordinates") == "public source inputs") else "working", parameters=parameters,
            display_formula_label=("公開入力による式" if public else "計算座標による式") if has_main_formula else None,
            **common_inputs,
            input_domains=[{key: deepcopy(variable.get(key)) for key in ("id", "column", "unit", "domain", "coordinate_role")}
                           for variable in source_inputs],
            input_domain_coordinates="canonical source inputs before input geometry",
            input_domain_label="元入力域 D（各宣言に記載した単位）",
            input_domain_summary=_input_domain_summary(source_inputs, source_region),
            declared_input_domain=deepcopy(source_region),
            execution_domain=deepcopy(schema.get("execution_domain")),
            execution_domain_coordinates="frozen working input coordinates after input geometry",
            execution_domain_label="式の入力域（計算座標）", execution_domain_relation=relation,
            execution_domain_summary=execution_summary,
            target_domain=target, target_domain_coordinates="canonical target",
            conditions=deepcopy(card.get("conditions", [])), guard_summary=card.get("guard_summary"),
            guard_coordinates=card.get("guard_coordinates"), condition_ids=deepcopy(card.get("condition_ids", [])),
            part_conditions=deepcopy(card.get("part_conditions", [])),
            mappings=card.get("mappings", []), components=components, template=card.get("template"),
            readable=output.get("readable") if include_readable else None,
            eligible=card.get("eligible"), reason=card.get("reason"),
            variant=card.get("variant"), seed=card.get("seed"), selection=card.get("selection") or {},
            **{"external_metrics" if external else "final_metrics": (card.get("final") or {}).get("target_metrics") or {}},
        )
    return result



def _tradeoff_row(card, unit, metric, *, working=False, pareto=False, representative=False):
    score = card.get("selection") or {}
    saved = score.get("working_quantities") or {}
    x, y = (card.get("complexity") or {}).get("nodes"), (saved if working else score).get(metric)
    missing = [name for value, name in ((x, "expression size"), (y, f"Selection {POINT_METRICS[metric].label}")) if not _finite(value)]
    return {
        **_rows(card["id"], [x], [y], [not missing])[0],
        "plot_reason": "Missing or nonfinite saved " + " and ".join(missing) if missing else None,
        "candidate_id": card["id"], "unit": unit,
        "method": card.get("method"), "seed": card.get("seed"), "kind": card.get("kind"),
        "n_parameters": (card.get("complexity") or {}).get("free"),
        "eligible": card.get("eligible"), "pareto": pareto, "representative": representative,
        "risk": score.get("risk"), "metric": metric, "public_score": score.get(metric),
        "working_score": saved.get(metric), "working_unit": saved.get("unit"),
        "coordinate": "saved working target" if working else "public target",
        "reason": score.get("reason") or card.get("reason") or (card.get("source") or {}).get("reason"),
    }


def _tradeoff_units(cards, view, label, metric):
    # If a finite score overflows in public coordinates, use one known working
    # unit for the entire figure. Never substitute per-candidate units.
    scores = [card.get("selection") or {} for card in cards]
    finite = [(score, score.get("working_quantities") or {}) for score in scores
              if _finite(score.get(metric)) or _finite((score.get("working_quantities") or {}).get(metric))]
    units = {saved.get("unit") for _, saved in finite}
    if (any(not _finite(score.get(metric)) for score, _ in finite)
            and len(units) == 1 and None not in units and all(_finite(saved.get(metric)) for _, saved in finite)):
        working_unit = units.pop()
        return working_unit, f"{working_unit} (working)", True
    return view.get("unit"), label, False


def _axis(quantity, unit, *, label=None):
    return {"quantity": quantity, "unit": unit, **({"label": label} if label and label != unit else {})}


def _target_axes(view, label):
    """Distinguish value and increment labels without changing saved coordinates."""
    unit = view.get("unit")
    with unit_policy(view.get("context") or {}):
        spec = unit_spec(unit)
    difference_label = f"Δ{label}" if spec is not None and spec.offset else label
    return ({"x": _axis("observed", unit, label=label), "y": _axis("predicted", unit, label=label)},
            {"x": _axis("predicted", unit, label=label), "y": _axis("residual", unit, label=difference_label)},
            difference_label)


def _candidate_inventory(rows):
    drawn = [row for row in rows if row["plotted"]]
    n_pareto = sum(row["pareto"] for row in drawn)
    positions = Counter((row["x"], row["y"]) for row in drawn)
    return dict(n_plotted=len(drawn), n_pareto_plotted=n_pareto, n_other_plotted=len(drawn) - n_pareto,
                n_dominated_plotted=sum(row["eligible"] is True and not row["pareto"] for row in drawn),
                n_ineligible_plotted=sum(row["eligible"] is False for row in drawn),
                n_unknown_plotted=sum(row["eligible"] is None for row in drawn),
                n_distinct_positions=len(positions), n_undrawn=len(rows) - len(drawn),
                n_candidates=sum(row["kind"] != "native_result" for row in rows),
                n_eligible=sum(row["eligible"] is True for row in rows))


def _method_figures(view, cards, add, unavailable, unit):
    groups, candidate_groups = [], {}
    saved_groups = view.pop("method_groups", [])
    repetitions = Counter((group["method"], group["seed"]) for group in saved_groups)
    conditions_by_run = Counter(group.get("attempt_id") for group in saved_groups)
    for saved in saved_groups:
        group = dict(saved)
        method_id, ids = group["id"], group["candidate_ids"]
        pareto_ids = set(group["pareto_ids"])
        metric = view["scoring"]["primary"]
        number_unit, label, working = _tradeoff_units([cards[key] for key in ids], view, unit, metric)
        rows = [_tradeoff_row(cards[identifier], number_unit, metric, working=working, pareto=identifier in pareto_ids,
                             representative=identifier == group["representative_id"]) for identifier in ids]
        for index, row in enumerate(rows):
            row["point_index"] = index
        method, seed = group["method"], group["seed"]
        qualifier = ""
        if repetitions[(method, seed)] > 1 and group.get("attempt_id"):
            qualifier = " · Run " + group["attempt_id"][:10]
            if conditions_by_run[group["attempt_id"]] > 1:
                qualifier += " · Conditions " + (group["condition_sha256"] or "unevaluated")[:10]
        title = f"{method} candidates (seed {seed}){qualifier} · Selection"
        scope = "All saved candidates in this discovery attempt and applicability group. The Pareto front uses eligible finite Selection scores. The representative is fixed in the comparison."
        counts = _candidate_inventory(rows)
        group.update(scope=scope, figure_id=None, **counts,
                     status="available" if counts["n_plotted"] else "unavailable",
                     reason=None if counts["n_plotted"] else "No finite saved Selection error and source expression size",
                     candidate_table_id=f"{method_id}_candidates")
        for identifier in ids:
            candidate_groups[identifier] = method_id
        if counts["n_plotted"]:
            common = dict(collection="method", method_group_id=method_id, partition="Selection",
                source_table=group["candidate_table_id"], evaluation_quantity="absolute_target_level",
                x_label="Expression size [AST nodes]", y_label=f"Selection {POINT_METRICS[metric].label} [{label}]",
                y_scale="linear" if any(row["plotted"] and row["y"] == 0 for row in rows) else "log_or_symlog",
                axes={"x": _axis("expression_size", "nodes"), "y": _axis(metric, number_unit, label=label)},
                **({"purpose_relation": "outside_paired_response_adoption"}
                   if view.get("purpose") == "response_comparison" else {}))
            group["figure_id"] = add(f"{method_id}_tradeoff", "selection_tradeoff", title,
                                    rows=rows, subject_ids=ids, scope=scope, risk_contexts=_figure_risks(rows), **common)
        else:
            unavailable.append({"kind": "selection_tradeoff", "collection": "method", "method_group_id": method_id,
                                "subject_ids": ids, "reason": group["reason"]})
        table = _readout_table(group["candidate_table_id"], "Saved method candidates",
            [(key, key) for key in ("candidate_id", "kind", "x", "y", "unit", "n_parameters", "eligible", "pareto", "representative",
                                    "plotted", "reason", "plot_reason")],
            rows, role="evidence", scope=scope)
        view["sections"].append({"id": method_id, "title": title, "tables": [table]})
        groups.append(group)
    return groups, candidate_groups


def _cross_method_figures(view, cards, add, unit):
    from .figure_output import method_color

    saved = view.pop("cross_method_pareto", None)
    if saved is None:
        return None
    groups, tables = [], []
    scope = ("All saved records from matching discovery plans on the same Selection partition and evaluation conditions. "
             "The front uses eligible finite results. Fixed representatives remain unchanged.")
    for cohort in saved["fronts"]:
        group = dict(cohort)
        ids = cohort["candidate_ids"]
        pareto, representatives = set(cohort["pareto_ids"]), set(cohort["representative_ids"])
        metric = view["scoring"]["primary"]
        number_unit, label, working = _tradeoff_units([cards[key] for key in ids], view, unit, metric)
        rows = []
        for index, identifier in enumerate(ids):
            card = cards[identifier]
            row = _tradeoff_row(card, number_unit, metric, working=working, pareto=identifier in pareto,
                                representative=identifier in representatives)
            rows.append({**row, "point_index": index, "series": row["method"],
                         "formula": card.get("public_formula") or card.get("formula")})
        title = f"Cross-method candidate Pareto front · Seed {cohort['seed']} · Selection"
        table_id = f"{cohort['id']}_candidates"
        counts = _candidate_inventory(rows)
        group.update(scope=scope, **counts, candidate_table_id=table_id, figure_id=None,
                     reason=None if counts["n_plotted"] else "No finite drawable common Selection coordinates")
        if counts["n_plotted"]:
            methods = cohort["methods"]
            group["figure_id"] = add(f"{cohort['id']}_tradeoff", "selection_tradeoff", title,
                "Expression size [AST nodes]", f"Selection {POINT_METRICS[metric].label} [{label}]", rows, scope=scope,
                collection="comparison", subject_ids=ids, formula_subject_ids=[], source_table=table_id,
                candidate_scope="cross_method", partition="Selection",
                y_scale="log" if all(row["y"] > 0 for row in rows if row["plotted"]) else "linear",
                series_order=methods, series_colors={method: method_color(method) for method in methods},
                axes={"x": _axis("expression_size", "nodes"), "y": _axis(metric, number_unit, label=label)},
                comparison_conditions={key: cohort[key] for key in (
                    "seed", "prepared_sha256", "applicable_schema_sha256", "evaluation", "conditions", "attempts",
                )}, evaluation_quantity="absolute_target_level",
                **({"purpose_relation": "outside_paired_response_adoption"}
                   if view.get("purpose") == "response_comparison" else {}))
        tables.append(_readout_table(table_id, title,
            [(key, key) for key in ("candidate_id", "formula", "method", "seed", "kind", "x", "y", "unit",
                                    "n_parameters", "eligible", "pareto", "representative", "plotted", "reason", "plot_reason")],
            rows, role="evidence", scope=scope))
        groups.append(group)
    if saved["excluded"]:
        tables.append(_readout_table("cross_method_excluded", "Saved records outside comparable groups",
            [("candidate_id", "Equation"), ("reason", "Reason")], saved["excluded"], role="evidence", scope=scope))
    if tables:
        view["sections"].append({"id": "cross_method_pareto", "title": "Cross-method candidate Pareto", "tables": tables})
    return {"groups": groups, "reason": saved["reason"], "excluded_table_id": "cross_method_excluded" if saved["excluded"] else None}


def _figure_risks(rows):
    return [{"subject_id": row["candidate_id"], "subject_ids": [row["candidate_id"]],
             "risk": row["risk"], "summary": _risk_summary(row["risk"])} for row in rows if row.get("risk")]


def _observation_figures(view, cards, candidate_groups, add, unavailable, unit):
    from .diagnostic_rows import DiagnosticRows, candidate_values

    observed_tables, result_tables = {}, {}
    original_tables = {table["id"]: table for table in _report_tables(view) if table["id"].startswith("original_observations_")}
    extended = set()
    audit = view.get("audit") or {}
    partition = audit.get("partition") or "Final"
    observation_sets = (view.get("observations") or {}).get("sets", [])
    observations = {item["role"]: item for item in observation_sets}
    if len(observations) != len(observation_sets):
        raise ValueError("Observation diagnostics require an unambiguous frozen cohort for each partition")
    prediction_axes, residual_axes, difference_label = _target_axes(view, unit)
    requested_diagnostics = set(view.get("comparison_subject_ids") or view.get("display_ids", []))
    for number, card in enumerate(cards.values(), 1):
        candidate_id = card["id"]
        group = candidate_groups.get(candidate_id)
        collection = "method" if group is not None else "individual"
        if "selection" not in card and not card.get("final"):
            continue
        for role, owner in (("Selection", card), (partition, card.get("final"))):
            if owner is None:
                continue
            saved, residual = owner.get("prediction_scatter"), owner.get("residual_scatter")
            if saved is None:
                unavailable.append({"kind": "observed_prediction", "collection": collection,
                    "method_group_id": group, "subject_ids": [candidate_id], "partition": role,
                    "reason": "Point predictions are unavailable for this saved equation state and partition"})
                continue
            observation = observations.get(role, {})
            sample_ids = saved.get("sample_id", observation.get("sample_id"))
            if sample_ids is not None and observation.get("sample_id") is not None and sample_ids != observation["sample_id"]:
                raise ValueError("Saved point predictions differ from the frozen observation rows")
            aligned = [saved["observed"], saved["predicted"], saved["valid"]]
            aligned += [items for items in (sample_ids, observation.get("source_points"), observation.get("coordinate_valid"),
                                            observation.get("coordinate_reason"), saved.get("train_range")) if items is not None]
            if residual:
                aligned.extend([residual["y"], residual["valid"]])
            _aligned(*aligned)
            # The observation set (including source units, IDs and input validity) is fixed per role in this report.
            # A candidate may supply its own observed display coordinate or IDs, even for the same partition.
            identity = (role, value_digest([sample_ids, _clean(saved["observed"])]))
            if identity not in observed_tables:
                table_id = "diagnostic_observations_" + str(len(observed_tables) + 1)
                original_id = "original_observations_" + role.lower()
                original = original_tables.get(original_id)
                if original is not None and original_id not in extended:
                    table_id = original_id
                    extended.add(original_id)
                points = []
                for i, observed in enumerate(saved["observed"]):
                    row = {"point_index": i, "sample_id": sample_ids[i] if sample_ids is not None else None, "observed": observed}
                    if observation.get("source_points") is not None:
                        row.update(inputs=dict(zip(observation["columns"], observation["source_points"][i], strict=True)),
                                   input_units=observation["input_units"])
                    if observation.get("coordinate_valid") is not None:
                        row["input_coordinates_valid"] = observation["coordinate_valid"][i]
                    if observation.get("coordinate_reason") is not None:
                        row["coordinate_reason"] = observation["coordinate_reason"][i]
                    if original is not None:
                        reading = original["rows"][i]
                        if reading["sample_id"] != row["sample_id"]:
                            raise ValueError("Original observation differs from the saved diagnostic row")
                        row.update({key: reading[key] for key in ("original_input", "original_input_units",
                            "target_column", "original_target", "original_target_unit", "input_invalid_reason")})
                    points.append(row)
                if table_id == original_id:
                    original["rows"] = points
                    known = {column["key"] for column in original["columns"]}
                    original["columns"].extend({"key": key, "label": key}
                        for key in dict.fromkeys(key for row in points for key in row) if key not in known)
                observed_tables[identity] = table_id, points
            obs_id, points = observed_tables[identity]
            values_id = "diagnostic_candidates_" + role.lower()
            values = result_tables.setdefault(values_id, [])
            start = len(values)
            values.extend(candidate_values(saved, residual, points, candidate_id, role, card.get("method"), view.get("unit"), obs_id))
            binding = {"observations": obs_id, "start": start, "count": len(points)}
            for kind, x, y, valid, ref, title, xlabel, ylabel, axes in (
                ("observed_prediction", saved["observed"], saved["predicted"], saved["valid"], "identity",
                 "Observed vs predicted", f"Observed [{unit}]", f"Predicted [{unit}]", prediction_axes),
                ("residual", saved["predicted"], residual["y"] if residual else None, residual["valid"] if residual else None,
                 "zero", "Residuals", f"Predicted [{unit}]", f"Observed - predicted [{difference_label}]", residual_axes),
            ):
                if y is None:
                    unavailable.append({"kind": kind, "collection": collection, "method_group_id": group,
                        "subject_ids": [candidate_id], "partition": role, "reason": "Residuals were not saved"})
                    continue
                recipe = {**binding, "ordinate": "prediction" if kind == "observed_prediction" else "residual"}
                rows = DiagnosticRows(points, values, recipe, candidate_id, role)
                risk = (owner.get("selection") or owner.get("metrics") or {}).get("risk")
                if role != "Selection":
                    risk = risk or audit.get("comparison_risk")
                add(f"{kind}_{number}_{role.lower()}", kind, f"{title} · {role}", xlabel, ylabel, rows,
                    scope=("Saved Selection values at actual observation rows" if role == "Selection"
                           else audit.get("role") or f"Saved {role} audit"), collection=collection,
                    subject_ids=[candidate_id], candidate_id=candidate_id, method_group_id=group,
                    partition=role, reference=ref, evaluation_quantity="absolute_target_level",
                    source_table=values_id, diagnostic=recipe,
                    axes=axes,
                    **({"risk_contexts": _figure_risks([{"candidate_id": candidate_id, "risk": risk}])} if risk else {}),
                    **({"observation_history": audit.get("history"), "observation_role": audit.get("role"),
                        "observation_history_scope": audit.get("history_scope")} if role != "Selection" else {}),
                    **({"purpose_relation": "outside_paired_response_adoption"} if view.get("purpose") == "response_comparison" else {}))
                if kind != "residual" or candidate_id not in requested_diagnostics or observation.get("source_points") is None:
                    continue
                from .equation_output import latex_name

                for feature_index, name in enumerate(observation["columns"], 1):
                    input_unit = observation["input_units"].get(name)
                    xlabel = f"{name} [{input_unit}]" if input_unit else name
                    input_recipe = {**recipe, "input_column": name, "input_unit": input_unit}
                    by_input = DiagnosticRows(points, values, input_recipe, candidate_id, role)
                    add(f"residual_input_{number}_{role.lower()}_{feature_index}", "residual_by_input",
                        f"Residuals by {name} · {role}", xlabel, ylabel, by_input,
                        scope="Observed minus predicted residual at the same saved observation, against one public input.",
                        collection=collection, subject_ids=[candidate_id], candidate_id=candidate_id, method_group_id=group,
                        partition=role, reference="zero", source_table=values_id, diagnostic=input_recipe, axes={"y": residual_axes["y"]},
                        axis_latex={"x": latex_name(name) + (r"\;[" + latex_name(input_unit) + "]" if input_unit else "")})

    tables = [_readout_table(identifier, title, [], rows, role="diagnostic_data",
                             scope="Frozen rows used by the observation diagnostics.")
              for identifier, title, rows in
              [*((key, "Diagnostic observation rows · " + role, rows)
                 for (role, _), (key, rows) in observed_tables.items() if key not in extended),
               *((key, "Saved candidate predictions and residuals · " + key.rsplit("_", 1)[1], rows)
                 for key, rows in result_tables.items())]]
    if tables:
        view["sections"].append({"id": "diagnostic_values", "title": "Observation diagnostics", "tables": tables})


def _prediction_distance_matrix(ids, cards, groups, summaries, add, *, labels=None, tolerance=None):
    """Arrange saved full-pair Selection RMS values on one verified observation set."""
    if len(ids) < 2:
        return None
    distances = {}
    common = None
    partition = "Selection"
    for left, right in combinations(ids, 2):
        forward, reverse = (left, right, partition), (right, left, partition)
        if (forward in groups) == (reverse in groups):
            return None
        key = forward if forward in groups else reverse
        points, pair = groups[key], summaries.get(key, {})
        unit, risk, source = (pair.get(field) for field in ("target_unit", "risk", "source_sha256"))
        value = pair.get("prediction_rms_difference")
        if (not _finite(value) or value < 0 or not unit or not source or not risk
                or risk.get("aggregation") not in {"rows", "equal_groups"}
                or pair.get("scope") != "all"
                or pair.get("n_rows") != len(points) or pair.get("n_prediction_valid") != len(points)):
            return None
        sample_ids = [row.get("sample_id") for row in points]
        if (not sample_ids or None in sample_ids or len(set(sample_ids)) != len(sample_ids)
                or any(row.get("joint_prediction_valid") is not True or row.get("difference_valid") is not True
                       or row.get("unit") != unit for row in points)):
            return None
        binding = (sample_ids, unit, risk, source)
        # Every pair in this saved comparison uses the same frozen Selection
        # row/group arrays. Equal ordered IDs and risk therefore imply equal weights.
        if common is None:
            common = binding
        elif binding != common:
            return None
        ratio = pair.get("engineering_scale_ratio")
        usable_ratio = _finite(ratio) and ratio >= 0 and (ratio > 0 or value == 0)
        distances[frozenset((left, right))] = (value, ratio if usable_ratio else None, list(key[:2]))

    sample_ids, unit, risk, source = common
    normalized = _finite(tolerance) and tolerance > 0 and all(ratio is not None for _, ratio, _ in distances.values())
    value_label = "Prediction RMS / engineering tolerance [1]" if normalized else f"Prediction RMS distance [{unit}]"
    normalization = {"value": tolerance, "unit": unit, "basis": "Saved engineering scale ratio"} if normalized else None
    if labels is None:
        aliases = [cards[key]["label"] for key in ids]
        occurrences = Counter(aliases)
        labels = {key: f"{label}-{index}" if occurrences[label] > 1 else label
                  for index, (key, label) in enumerate(zip(ids, aliases, strict=True), 1)}
    axis_labels = [labels[key] for key in ids]
    rows = []
    for index, left in enumerate(ids):
        for column, right in enumerate(ids, 1):
            distance, ratio, pair_ids = (0.0, 0.0, None) if left == right else distances[frozenset((left, right))]
            point = _rows("Prediction RMS distance", [column], [len(ids) - index], [True])[0]
            rows.append({**point, "point_index": len(rows), "left": left, "right": right,
                         "z": ratio if normalized else distance, "unit": "1" if normalized else unit,
                         "prediction_rms_difference": distance, "prediction_rms_difference_unit": unit,
                         "normalization": normalization, "partition": partition, "n_observations": len(sample_ids),
                         "source_pair_ids": pair_ids, "distance_basis": "self difference" if pair_ids is None else "saved pair RMS",
                         "source_sha256": source})
    return add("comparison_prediction_distance", "prediction_distance_matrix",
               "Prediction RMS distance · Selection", "Column equation", "Row equation", rows,
               collection="comparison", subject_ids=ids, partition=partition, geometry="grid",
               value_label=value_label, label_cells=True, normalization=normalization,
               x_ticks=[{"value": i, "label": label, "subject_id": identifier}
                        for i, (label, identifier) in enumerate(zip(axis_labels, ids, strict=True), 1)],
               y_ticks=[{"value": i, "label": label, "subject_id": identifier}
                        for i, (label, identifier) in enumerate(zip(reversed(axis_labels), reversed(ids), strict=True), 1)],
               risk=risk, observation_ids=sample_ids, source_sha256=source, pair_metrics_table="pair_metrics",
               pair_points_table="observation_pair_points",
               scope="Saved pair RMS values on the same ordered Selection observations and weights. "
                     + ("Cells use the same declared engineering tolerance as a scale. " if normalized else "")
                     + "Diagonal cells show zero self-difference.")


def _diagnostic_ranges(rows, kind):
    x_min, x_max = math.inf, -math.inf
    y_min, y_max = (0.0, 0.0) if kind == "residual" else (math.inf, -math.inf)
    for row in rows:
        if row["plotted"]:
            x_min, x_max = min(x_min, row["x"]), max(x_max, row["x"])
            y_min, y_max = min(y_min, row["y"]), max(y_max, row["y"])
    if kind == "observed_prediction":
        extent = [min(x_min, y_min), max(x_max, y_max)] if x_min <= x_max else None
        return {"x": extent, "y": extent}
    return {"x": [x_min, x_max] if x_min <= x_max else None, "y": [y_min, y_max]}


def _comparison_observations(view, ids, labels, observations, add):
    audit = view.get("audit") or {}
    context = view.get("context") or {}
    source = (audit.get("external_observations") or {})
    partitions = []
    if view.get("selection_rows") is not None:
        partitions.append({"partition": "Selection", "n_rows": view["selection_rows"],
                           "source_sha256": context.get("data_sha256"), "split_sha256": context.get("split_sha256"),
                           "role": "Selection comparison", "history": "used_for_comparison",
                           "risk": context.get("comparison_risk")})
    if audit.get("provided") and audit.get("partition"):
        sample_ids = (audit.get("observations") or {}).get("sample_id")
        source_sha256 = source.get("table_sha256") if audit["partition"] == "External" else context.get("data_sha256")
        partitions.append({"partition": audit["partition"], "source_sha256": source_sha256,
                           "audit_sha256": audit.get("audit_sha256"), "n_rows": len(sample_ids) if sample_ids is not None else None,
                           "risk": audit.get("comparison_risk"),
                           **{key: audit.get(key) for key in ("role", "history", "history_scope")}})
    if any(row["partition"] == "Audit plan" for row in (audit.get("prediction_comparison") or {}).get("rows", [])):
        partitions.append({"partition": "Audit plan", "role": "Audit criterion could not be assessed"})
    for partition in partitions:
        role = partition["partition"]
        partition["diagnostics"] = []
        if len(ids) < 2:
            continue
        ranges = {}
        for kind in ("observed_prediction", "residual"):
            rows = (row for subject_id in ids for row in
                    observations.get((role, subject_id, kind), {}).get("rows", ()))
            ranges[kind] = _diagnostic_ranges(rows, kind)
        for index, subject_id in enumerate(ids, 1):
            entry = {"subject_id": subject_id}
            partition["diagnostics"].append(entry)
            for kind, title in (("observed_prediction", "Observed vs predicted"), ("residual", "Residuals")):
                saved = observations.get((role, subject_id, kind))
                entry[f"{kind}_id"] = None
                if saved is None:
                    entry[f"{kind}_reason"] = ("Point predictions are unavailable for this saved equation state and partition"
                                                if kind == "observed_prediction" else "Residuals were not saved for this equation and partition")
                    continue
                identifier = f"comparison_{kind}_{index}_{role.lower()}"
                entry[f"{kind}_id"] = add(identifier, kind, f"{title} · {role}",
                    saved["x_label"], saved["y_label"], saved["rows"],
                    scope=saved["scope"], collection="comparison", subject_ids=[subject_id],
                    candidate_id=subject_id, partition=role, reference=saved["reference"],
                    axis_ranges={key: value for key, value in ranges[kind].items() if value is not None},
                    axes=saved["axes"], source_table=saved["source_table"], diagnostic=saved["diagnostic"],
                    series_order=ids, series_labels=labels, title_subject_ids=[subject_id],
                    **{key: saved[key] for key in ("risk_contexts", "observation_history", "observation_role",
                                                   "observation_history_scope", "evaluation_quantity",
                                                   "purpose_relation") if key in saved},
                    source_sha256=partition["source_sha256"], split_sha256=partition.get("split_sha256"))
    return partitions


def _comparison_figures(view, cards, observations, add, unit):
    ids = view.get("comparison_subject_ids", [])
    scope = view.get("pair_scope") or {}
    mode = scope.get("mode")
    tables = {table["id"]: table for section in view.get("sections", []) for table in section["tables"]}
    mathematical_pairs = defaultdict(list)
    if view.get("artifact_kind") == "formula_analysis":
        for key, table in tables.items():
            for row in table["rows"]:
                left, right = row.get("left"), row.get("right")
                if ("equality_status_display" in row and (row.get("request_item") or "").startswith("compare/")
                        and left in cards and right in cards and left != right):
                    mathematical_pairs[left, right].append(key)
        if mathematical_pairs:
            ids = list(dict.fromkeys(identifier for pair in mathematical_pairs for identifier in pair))
            mode = "Explicit mathematical comparison"
    missing_pairs = view.pop("unavailable_prediction_comparisons", [])
    saved_pairs = [*view.get("pairs", []), *((view.get("audit") or {}).get("pairs", []))]
    comparison_order = list(dict.fromkeys([*ids, *(pair[side] for pair in [*saved_pairs, *missing_pairs]
                                      for side in ("left", "right") if pair[side] in cards)]))
    cohort = set(ids)
    aliases = {key: cards[key]["label"] for key in comparison_order}
    occurrences = Counter(aliases.values())
    labels = {key: (label if occurrences[label] == 1 else label + "·" + value_digest(key)[:6])
              for key, label in aliases.items()}
    _, _, difference_label = _target_axes(view, unit)
    overview_figure_ids = []
    if len(ids) > 1 and view["artifact_kind"] == "observation_comparison":
        by_method = mode == "all frozen method representatives"
        metric = view["scoring"]["primary"]
        number_unit, label, working = _tradeoff_units([cards[key] for key in ids], view, difference_label, metric)
        rows = [_tradeoff_row(cards[key], number_unit, metric, working=working, representative=by_method) for key in ids]
        for index, row in enumerate(rows):
            row["point_index"] = index
        if any(row["plotted"] for row in rows):
            overview_figure_ids.append(add("comparison_tradeoff", "selection_tradeoff",
                "Error vs expression size · Selection",
                "Expression size [AST nodes]", f"Selection {POINT_METRICS[metric].label} [{label}]", rows,
                scope="Same saved Selection partition. Only the saved comparison cohort is included.",
                collection="comparison", subject_ids=ids, candidate_scope="representatives" if by_method else "explicit",
                risk_contexts=_figure_risks(rows), partition="Selection", series_order=ids, series_labels=labels,
                y_scale="linear" if any(row["plotted"] and row["y"] == 0 for row in rows) else "log_or_symlog",
                axes={"x": _axis("expression_size", "nodes"), "y": _axis(metric, number_unit, label=label)},
                **({"purpose_relation": "outside_paired_response_adoption"} if view.get("purpose") == "response_comparison" else {})))
    active = bool(ids or mode == "all frozen method representatives" or view.get("pairs"))
    partitions = _comparison_observations(view, ids, labels, observations, add) if active else []
    sources = {
        table["id"]: table["rows"] for section in view.get("sections", []) for table in section["tables"]
        if table["id"] in {"observation_pair_points", "audit_pair_points"}
    }
    pair_figures = {}
    summaries = {(pair["left"], pair["right"], pair.get("partition", "Selection")): pair for pair in saved_pairs}
    for key, table_rows in sources.items():
        groups = defaultdict(list)
        for row in table_rows:
            groups[row["left"], row["right"], row.get("partition", "Selection")].append(row)
        if key == "observation_pair_points":
            matrix = _prediction_distance_matrix(ids, cards, groups, summaries, add, labels=labels,
                                                 tolerance=view.get("engineering_tolerance"))
            if matrix is not None:
                overview_figure_ids.append(matrix)
        cohort_ranges = {}
        for (left, right, partition), values in groups.items():
            if left in cohort and right in cohort:
                low, high = cohort_ranges.get(partition, (0.0, 0.0))
                for row in values:
                    value = row["left_minus_right"]
                    if row["difference_valid"] is True and _finite(value):
                        low, high = min(low, value), max(high, value)
                cohort_ranges[partition] = [low, high]
        for (left, right, partition), values in groups.items():
            series = f"{labels.get(left, cards[left]['label'])} − {labels.get(right, cards[right]['label'])}"
            rows = _rows(series, list(range(1, len(values) + 1)), [row["left_minus_right"] for row in values],
                         [row["difference_valid"] for row in values])
            rows = [{**source, **row, "partition": partition} for source, row in zip(values, rows, strict=True)]
            for row in rows:
                if not row["plotted"]:
                    if not row["joint_prediction_valid"]:
                        row["plot_reason"] = "Both predictions were not valid on this observation"
                    elif not row["working_difference_valid"]:
                        row["plot_reason"] = "Saved working-coordinate difference was unrepresentable"
                    else:
                        row["plot_reason"] = "Saved difference is unrepresentable in the public unit"
            summary = summaries.get((left, right, partition)) or {}
            pair_figures[left, right, partition] = add(
                f"comparison_pair_{len(pair_figures) + 1}", "selection_pair_difference",
                f"Prediction difference · {partition}", "Observation index",
                f"Prediction difference [{difference_label}]", rows, collection="comparison", subject_ids=[left, right],
                left=left, right=right, partition=partition, source_table=key, reference="zero",
                series_order=comparison_order, series_labels=labels, title_subject_ids=[left, right],
                axes={"x": _axis("row_index", None), "y": _axis("prediction_difference", view.get("unit"), label=difference_label)},
                **({"axis_ranges": {"x": [1, len(rows)], "y": cohort_ranges[partition]}}
                   if left in cohort and right in cohort and partition in cohort_ranges else {}),
                scope="Saved left minus right for the same observation rows. Observation index is not a time axis.",
                **{key: summary[key] for key in ("history", "history_scope", "role", "risk", "source_sha256", "comparison_scope")
                   if key in summary})
    reasons = {(pair["left"], pair["right"], "Selection"): pair["reason"]
               for pair in missing_pairs}
    pairs = []
    for left, right, partition in dict.fromkeys([*pair_figures, *summaries, *reasons]):
        key = (left, right, partition)
        figure_id = pair_figures.get(key)
        summary = {name: summaries[key][name] for name in (
            "n_rows", "n_prediction_valid", "n_difference_valid", "prediction_rms_difference", "paired_mse_difference",
            "target_unit", "paired_mse_difference_unit", "paired_mse_difference_reason", "reason",
            "scope", "risk", "source_sha256", "comparison_scope",
        ) if key in summaries and name in summaries[key]}
        pairs.append({"left": left, "right": right, "partition": partition, "figure_id": figure_id,
                      "summary": summary, "reason": (reasons.get(key) or summary.get("reason") or
                                  "No saved row-level prediction differences for this pair and partition") if figure_id is None else None})
    pairs.extend({"left": left, "right": right, "partition": None, "figure_id": None,
                  "detail_table_ids": table_ids} for (left, right), table_ids in mathematical_pairs.items())
    references = {row["reference_id"] for row in view.get("method_summaries", []) if row.get("reference_id") in ids}
    return dict(active=active, subject_ids=ids, overview_figure_ids=overview_figure_ids,
                partitions=partitions, pairs=pairs, scope=mode, labels=labels,
                reference_id=next(iter(references)) if len(references) == 1 else None,
                conditions_table_ids=[key for key in ("observation_context_summary", "subject_conditions") if key in tables],
                metrics_table_ids=[key for key in ("observation_summary", "method_usefulness", "audit_metrics",
                                                    "audit_prediction_comparison", "simpler_alternatives", "use_decision") if key in tables],
                details_table_ids=[key for key in ("comparison_structure", "physical_consistency") if key in tables],
                distance_reason=("A distance matrix needs the same ordered Selection rows, risk and valid predictions for every fixed pair."
                                 if len(ids) > 1 and "comparison_prediction_distance" not in overview_figure_ids else None))


def _request_figures(view, cards, add):
    """Keep requested plots using their ordinary table evidence and standard point geometry."""
    for section in view.get("sections", []):
        for table in section["tables"]:
            specs = table.pop("plots", ())
            for index, spec in enumerate(specs, 1):
                kind = spec["kind"]
                if kind not in {"observed_prediction", "profile", "fold_score"}:
                    continue
                rows = []
                for point, source in enumerate(spec.get("rows", table["rows"])):
                    x, y = source.get(spec["x"]), source.get(spec["y"])
                    valid = source.get("valid", True)
                    if kind == "profile" and _finite(y):
                        y = 2.0 * y
                        if not _finite(y):
                            y, valid = None, False
                    row = {**source, **_rows(source.get(spec["series"], table["id"]), [x], [y], [valid])[0],
                           "point_index": point}
                    row["candidate_id"] = source.get("candidate_id", source.get("subject_id"))
                    rows.append(row)
                if not rows:
                    continue
                ids = list(dict.fromkeys(identifier for row in rows for identifier in _row_subject_ids(row, cards)))
                quantity = spec.get("evaluation_quantity")
                title = {"outer_prediction": "Observed vs predicted", "outer_error": "Error by fold",
                         "prediction_interval_audit": "Prediction interval audit",
                         "paired_response_change": "Observed vs predicted change"}.get(
                             quantity, "Likelihood profile")
                role = spec.get("partition")
                if role == "保存被覆監査":
                    role = "Coverage audit"
                unit = rows[0].get("plot_unit", rows[0].get("unit", spec.get("quantity_unit"))) or "unknown unit"
                axes = spec.get("axes")
                if quantity == "paired_response_change":
                    x_label, y_label = (f"Observed change (second - first) [{unit}]", f"Predicted change [{unit}]")
                    axes = {"x": _axis("observed_change", unit), "y": _axis("predicted_change", unit)}
                elif quantity == "outer_prediction":
                    x_label, y_label = f"Observed [{unit}]", f"Predicted [{unit}]"
                    axes = {"x": _axis("observed", unit), "y": _axis("predicted", unit)}
                elif quantity == "outer_error":
                    x_label, y_label = "Fold", POINT_METRICS[spec["y"]].heading(unit)
                    axes = {"x": _axis("fold", None), "y": _axis(spec["y"], unit)}
                elif quantity == "prediction_interval_audit":
                    x_label, y_label = (f"Observed [{unit}]", f"Prediction with interval [{unit}]")
                    axes = {"x": _axis("observed", unit), "y": _axis("predicted", unit)}
                else:
                    name = spec.get("quantity_label") or rows[0].get("name") or "Quantity"
                    x_label, y_label = f"{name} [{unit}]", "−2Δ log L"
                metadata = {key: value for key, value in spec.items() if key not in {
                    "kind", "title", "x", "y", "x_label", "y_label", "series", "rows", "partition", "labels", "answer", "axes",
                }}
                if kind == "profile":
                    threshold = metadata.get("threshold")
                    endpoint = deepcopy(metadata.get("endpoint_validation") or {})
                    fit_ids = list(dict.fromkeys(row["fit_subject_id"] for row in rows if row.get("fit_subject_id") in cards))
                    metadata.update(axis_latex={"y": r"-2\Delta\log L"},
                                    source_threshold_delta_nll=threshold,
                                    likelihood_quantity="-2 log L + 2 log L at the named baseline fit",
                                    formula_subject_ids=fit_ids or ids)
                    if _finite(threshold):
                        metadata["threshold"] = 2.0 * threshold if _finite(2.0 * threshold) else None
                    if endpoint.get("delta_nll"):
                        metadata["profile_endpoint_y"] = {
                            side: 2.0 * value if _finite(value) and _finite(2.0 * value) else None
                            for side, value in endpoint["delta_nll"].items()
                        }
                add(f"{table['id']}_{index}", kind, " · ".join(part for part in (title, role) if part),
                    x_label, y_label, rows, scope=table.get("scope", ""), collection="request",
                    subject_ids=ids, partition=role, source_table=table["id"],
                    title_subject_ids=metadata.get("formula_subject_ids", ids),
                    answer=spec.get("answer", table["role"] == "answer"), **({"axes": axes} if axes else {}), **metadata)


def _project_plot_data(view):
    """Project saved groups, candidate observations and explicitly compared pairs."""
    figures, unavailable = [], []
    unit = view.get("unit") or "unknown unit"
    cards = {card["id"]: card for card in view.get("candidates", [])}
    audit = view.get("audit") or {}
    external = audit.get("external_observations")
    models = _model_summaries(cards.values(), external=external is not None, include_readable=False)

    def add(identifier, kind, title, x_label, y_label, rows, *, subject_ids, scope, **metadata):
        figures.append(dict(id=identifier, kind=kind, title=title, x_label=x_label, y_label=y_label,
                            rows=rows, scope=scope, subject_ids=subject_ids,
                            models=[models[key] for key in subject_ids if key in models], **metadata))
        return identifier

    _, _, difference_label = _target_axes(view, unit)
    groups, candidate_groups = _method_figures(view, cards, add, unavailable, difference_label)
    cross_method_pareto = _cross_method_figures(view, cards, add, difference_label)
    _observation_figures(view, cards, candidate_groups, add, unavailable, unit)
    observations = {(figure["partition"], figure["candidate_id"], figure["kind"]): figure
                    for figure in figures if figure["kind"] in {"observed_prediction", "residual"}}
    comparison = _comparison_figures(view, cards, observations, add, unit)
    if cross_method_pareto is not None:
        comparison.update(active=True, cross_method_pareto=cross_method_pareto)
    _request_figures(view, cards, add)
    project_detail_plots(view, cards, add, unavailable)
    details = defaultdict(list)
    for figure in figures:
        if figure.get("detail_kind") == "physical_consistency":
            comparison["overview_figure_ids"].append(figure["id"])
        if figure["collection"] == "request":
            for group in figure.get("comparison_groups", []):
                details[frozenset(group["subject_ids"])].append(figure)
            labels = comparison["labels"]
            if (figure.get("detail_kind") in {"sampled_response", "path_derivatives"}
                    and figure.get("comparison_groups") and set(figure["subject_ids"]) <= labels.keys()):
                figure.update(series_order=list(labels), series_labels=labels)
    for pair in comparison["pairs"]:
        figures_for_pair = details[frozenset((pair["left"], pair["right"]))]
        pair["detail_figure_ids"] = list(dict.fromkeys(figure["id"] for figure in figures_for_pair))
        pair["detail_table_ids"] = list(dict.fromkeys([*pair.get("detail_table_ids", []),
                    *(figure["source_table"] for figure in figures_for_pair)]))

    # Preserve comparison numbers and assign the remaining symbols from the
    # full subject catalog before any candidate or figure filtering.
    from .figure_equations import equation_references

    ordered = dict.fromkeys([*comparison["labels"], *cards])
    equation_symbols = {identifier: index for index, identifier in enumerate(ordered, 1)}
    for figure in figures:
        figure["equation_symbols"] = {identifier: equation_symbols[identifier]
            for identifier, _ in equation_references(figure) if identifier in cards}
    return _clean(dict(schema_version=2, figures=figures, method_groups=groups, comparison=comparison,
                       equation_symbols=equation_symbols, unavailable=unavailable, models=list(models.values()),
                       provenance={key: view.get(key) for key in
                           ("study_sha256", "comparison_sha256", "decision_sha256", "purpose", "unit")},
                       scope="Frozen evidence only; no prediction, fit, score, selection or Final access.",
                       **({"external_observations": external} if external is not None else {})))


def _subject_alias(card):
    """Stable for one frozen state, independent of a report's order or subset."""
    subject = card.get("subject")
    if subject:
        identity = {key: subject.get(key) for key in
                    ("relation_state_sha256", "view", "settings_ref", "schema_sha256")}
    else:
        output = card.get("equation_output") or {}
        identity = {"kind": card.get("kind"), "id": card["id"],
                    "formula": output.get("public_text") or card.get("public_formula"),
                    "parameters": card.get("parameters"), "residual": card.get("residual"),
                    "members": card.get("members")}
    return "E" + value_digest(identity)[:8]


def _subject_name(card):
    """Use declared names and source roles, never infer physical meaning from AST."""
    record = card.get("record") or {}
    hypothesis = card.get("hypothesis") or {}
    if hypothesis.get("label"):
        return hypothesis["label"]
    if card.get("role") == "analysis_fit":
        return str(card.get("parent_id") or record["id"]) + " · Train基準fit"
    name = record.get("id") or card["id"]
    if record.get("discovery_origin"):
        origin = record["origin"]
        name = f"{origin['engine']}/{origin['seed']}/{record['candidate_id']}"
    elif not record.get("native_output_id"):
        name = record.get("candidate_id") or name
    if card.get("variant") in {"manual", "declaration"} or card.get("method") == "Declared formula":
        return str(name)
    return str(card.get("method") or card.get("kind") or "式") + " · " + str(name)


def _project_subject_conditions(view):
    """One readable catalog of execution guards and retained original declarations."""
    from .formula import coefficient_condition_metadata

    rows = []
    premise_rows, fit_rows = {}, {}
    for card in view["candidates"]:
        def execution_guards(target, output, role, path, subject_id=card["id"], **association):
            public = output.get("public_display_text") is not None and "public_domain_conditions" in output
            target["conditions"] = deepcopy(output.get("public_domain_conditions" if public else "domain_conditions", []))
            target["guard_coordinates"] = ("public" if public else "working") if output else None
            text = "; ".join(target["conditions"])
            target["guard_summary"] = ((text if len(text) <= 140 else str(len(target["conditions"])) + "件の実行guard・対象定義参照") +
                                      (" [working]" if not public else "")) if text else None
            for index, guard in enumerate(output.get("domain_condition_rows", [])):
                rows.append({"subject_id": subject_id, "condition_kind": "式の実行guard", "condition_index": index,
                    "equation_role": role, "source_path": path, **association, **deepcopy(guard)})

        execution_guards(card, card.get("equation_output") or {}, "prediction", "equation_output.domain_condition_rows")
        residual = card.get("residual")
        if residual:
            execution_guards(residual, residual.get("equation_output") or {}, "residual", "residual.equation_output.domain_condition_rows")
        for position, member in enumerate(card.get("members", [])):
            index = member.get("index", position)
            execution_guards(member, member.get("equation_output") or {}, "ensemble_member", f"members/{index}/equation_output.domain_condition_rows",
                member_index=index, member_weight=member.get("weight"), execution_view=deepcopy(card.get("execution_view")),
                condition_origin="保存ensemble memberの実行guard",
                membership_scope="保存実行viewにおける個別memberの条件。全memberのguardを合成した入力域ではありません。")
        record = card.get("record") or {}
        schema = record.get("applicable_schema") or record.get("schema") or card.get("applicable_schema") or view.get("context") or {}
        if "variables" in schema and card.get("kind") != "native_result":
            from .coordinates import declared_axis_domains, input_variables
            from .data import public_unit

            geometry = schema.get("input_geometry") or {}
            axis_domains = declared_axis_domains(schema)
            declarations = {}
            for variable in [*input_variables(schema), *([schema["target"]] if schema.get("target") else [])]:
                name = variable["column"]
                if any(value is not None for value in axis_domains[name].values()):
                    declarations[name] = {**axis_domains[name], "public_unit": public_unit(schema, variable),
                                          "working_unit": variable.get("unit")}
            conditions = {key: value for key, value in {
                "axis_limits": declarations, "source_regions": geometry.get("declared_domains") or geometry.get("domain"),
                "chart_axis_limits": {v["column"]: {"bounds": v["domain"], "unit": v.get("unit")}
                                      for v in schema["variables"] if geometry.get("map") and v.get("domain") is not None},
                "working_region": schema.get("execution_domain"), "target_limits": schema.get("declared_target_domains"),
                "input_map": geometry.get("declared_map") or geometry.get("map"),
            }.items() if value}
            if conditions:
                card["declared_domains"] = conditions
        supplied = {"constraint_application": view["context"]["constraint_application"]} if "constraint_application" in view.get("context", {}) else None
        metadata = coefficient_condition_metadata(record, supplied)
        origin = record.get("origin") or {}
        premise = metadata.get("declared_response_premise")
        if premise is not None:
            identity = value_digest(premise)
            if identity not in premise_rows:
                schema = premise.get("schema") or {}
                coordinates = {"coordinates": premise.get("coordinates"),
                               "input_units": {column["column"]: column.get("unit") for column in schema.get("variables", [])},
                               "response_unit": schema.get("target", {}).get("unit")}
                premise_rows[identity] = _admissibility_condition_rows({"conditions": [premise]}, {
                    "subject_id": card["id"], "condition_origin": "元の係数族に対する宣言",
                    "source_path": "declared_response_premise", "application_stage": "coefficient_premise",
                    "condition_coordinates": coordinates, "response_unit": coordinates["response_unit"],
                    "declared_input_domain": {column["column"]: column.get("domain") for column in schema.get("variables", [])},
                    "declared_execution_domain": schema.get("execution_domain"), "premise_sha256": identity})
                rows.extend(premise_rows[identity])
            for row in premise_rows[identity]:
                row.setdefault("associated_subject_ids", []).append(card["id"])
        response = origin.get("fit_response")
        if response is not None and response["compiled"] is not None:
            problem = origin.get("problem_sha256")
            binding = (problem or origin.get("fit_sha256") or card["id"], value_digest(response))
            if binding in fit_rows:
                for row in fit_rows[binding]:
                    row["associated_subject_ids"].append(card["id"])
            else:
                schema = record.get("applicable_schema") or card.get("applicable_schema") or {}
                variables = schema.get("variables") or record.get("variables", [])
                units = {column["column"]: column.get("unit") for column in variables}
                target = schema.get("target") or record.get("target") or {}
                compiled = response["compiled"]
                conditions = [(response["enforcement"], compiled)]
                conditions.extend((mode, compiled[key]) for key, mode in (("soft_response", "soft"), ("post_response", "filter"))
                                  if key in compiled)
                owned = []
                default_stage = [] if compiled.get("source_premise_sha256") else ["study_coefficient_requirement"]
                association = {"subject_id": card["id"], "condition_origin": "保存されたfit",
                    "source_path": "origin/fit_response", "coordinate_scope": "working",
                    "input_units": units, "response_unit": target.get("unit"),
                    "response_coordinate_role": target.get("coordinate_role"),
                    "problem_sha256": problem, "fit_sha256": origin.get("fit_sha256"),
                    "premise_sha256": compiled.get("source_premise_sha256")}
                for enforcement, condition in conditions:
                    for term in condition["terms"]:
                        points = [dict(zip(units, condition["points"][point], strict=True)) for point in term["indices"]]
                        point_text = " / ".join(", ".join(f"{name}={value} [{units[name]}]" for name, value in point.items())
                                                for point in points)
                        owned.append({**association, "associated_subject_ids": [card["id"]],
                            "condition_kind": "係数fitで解決した条件",
                            "application_stage": "coefficient_fit" if enforcement in {"hard", "soft"} else "postcheck",
                            "actual_application": enforcement,
                            "quantity": term["name"], "inputs_display": point_text, "term_role": term["role"],
                            "source_stages": deepcopy(term.get("origins", default_stage if enforcement == "hard" else ["study_coefficient_requirement"])),
                            "bounds_display": str([term["lower"], term["upper"]]), "term": deepcopy(term),
                            "inputs": points})
                support = compiled.get("target_support")
                if support is not None:
                    owned.append({**association, "associated_subject_ids": [card["id"]], "condition_kind": "fitで確認した応答の支持域",
                        "source_path": "origin/fit_response/compiled/target_support", "application_stage": "coefficient_fit",
                        "actual_application": "hard", "term_role": "target_support", "quantity": target.get("column"),
                        "source_stages": ["study_target_support"],
                        "inputs_display": f"保存したworking入力 {len(support['points'])} 点",
                        "bounds_display": str(support["bounds"]), "scope": "保存した有限点における応答域",
                        "bounds": support["bounds"], "inputs": support["points"], "input_columns": list(units)})
                fit_rows[binding] = owned
                rows.extend(owned)
        card["coefficient_condition_rows"] = deepcopy(metadata.get("coefficient_condition_rows", []))
        for index, condition in enumerate(card["coefficient_condition_rows"]):
            # The execution guard rows above already retain this input condition
            # with the actual prediction/member role and public coordinate.
            if condition.get("kind") == "input_guard":
                continue
            rows.append({"subject_id": card["id"], "condition_kind": "元の宣言係数条件", "condition_origin": "元の式の係数宣言",
                "source_path": "coefficient_condition_rows/" + str(index), **deepcopy(condition)})
        native = card.get("constraint_application") or {}
        for stage, field, label in (("search_plan", "search_plan", "探索での適用設定"),
                                    ("search", "search_application", "対象別に保存した探索/fitへの適用"),
                                    ("native_capability", "native_declaration", "native能力の宣言（今回の実適用とは別）")):
            facts = native.get(field)
            if stage == "search" and isinstance(facts, dict) and "response_enforcement" in native:
                facts = {**facts, "response_enforcement": native["response_enforcement"]}
            if isinstance(facts, str):
                rows.append({"subject_id": card["id"], "condition_kind": label, "condition_origin": "対象別の保存探索記録",
                    "source_path": "candidate.constraint_application/" + field, "application_stage": stage,
                    "actual_application": None, "owner_status": "not_established", "owner_reason": facts, "text": facts})
                continue
            for name, fact in (facts or {}).items():
                execution = (fact.get("execution") or {}) if isinstance(fact, dict) else {}
                rows.append({"subject_id": card["id"], "condition_kind": label, "condition_origin": "対象別の保存探索記録",
                    "source_path": "candidate.constraint_application/" + field + "/" + name, "quantity": name,
                    "application_stage": stage, "actual_application": str(fact) if stage == "search" and execution.get("evaluated") is True else None,
                    "text": str(fact),
                    "requested_constraints_ref": "candidate.constraint_application/search_requirements_ref",
                    "source_requirements_ref": deepcopy(native.get("search_requirements_ref")),
                    "search_conditions_match": native.get("search_conditions_match")})
        for index, check in enumerate(native.get("evaluation") or []):
            search_evidence = check.get("stage") == "search_evidence"
            rows.append({"subject_id": card["id"],
                "condition_kind": "要求段階での実施根拠の照合" if search_evidence else "保存出力への事後確認",
                "condition_origin": "対象別の保存評価記録",
                "source_path": "candidate.constraint_application/evaluation/" + str(index), "quantity": check.get("name"),
                "application_stage": "search_evidence" if search_evidence else "postcheck",
                "actual_application": check.get("method"), "owner_status": check.get("status"),
                "owner_reason": check.get("reason"), "saved_check": deepcopy(check),
                "scope": "Saved evidence of the requested search stage" if search_evidence else native.get("meaning")})
        applications = [("継承した元宣言", value, "inherited_constraint_applications/" + str(index))
                        for index, value in enumerate(metadata.get("inherited_constraint_applications", []))]
        if "constraint_application" in metadata:
            applications.append(("保存された適用宣言", metadata["constraint_application"], "constraint_application"))
        for source, container in (("record", record), ("record.source", record.get("source") or {})):
            if "source_constraints" in container:
                applications.append(("元の探索制約", {"discovery_constraints": container["source_constraints"]}, source + "/source_constraints"))
        for origin, application, path in applications:
            declarations = [(name, application[name]) for name in ("discovery_constraints", "additional") if name in application] if isinstance(application, dict) else [("unknown", application)]
            if isinstance(application, dict) and not declarations and application:
                declarations = [("declaration", application)]
            for name, declaration in declarations:
                source_request = name == "discovery_constraints" and isinstance(declaration, dict)
                native_match = (source_request and native.get("search_conditions_match") is True
                                and native.get("search_requirements_ref") is not None
                                and native.get("requested") == declaration)
                coordinates_key = "additional_condition_coordinates" if name == "additional" else "condition_coordinates"
                association = {"subject_id": card["id"], "condition_origin": origin, "source_path": path + "/" + name,
                    "requested_enforcement": declaration.get("response_enforcement", declaration.get("enforcement")) if isinstance(declaration, dict) else None,
                    "actual_application": ("元の探索要求。実適用は対象別の保存探索/fit記録、事後確認は別記" if native_match else
                                           application.get("kind") if isinstance(application, dict) else None),
                    "application_stage": "source_request" if source_request else "additional_postcheck" if name == "additional" else None,
                    "search_application": deepcopy(native.get("search_application")) if native_match else
                                          deepcopy(application.get("search_application")) if isinstance(application, dict) else None,
                    "condition_coordinates": deepcopy(application.get(coordinates_key)) if isinstance(application, dict) else None}
                response_keys = {"bounds", "response_bounds", "points", "probes", "checks", "response_checks", "enforcement", "response_enforcement"}
                if source_request:
                    structural = {key: value for key, value in declaration.items() if key not in response_keys and value is not None}
                    for key, value in structural.items():
                        rows.append({**association, "condition_kind": "元の構造・単位要求", "quantity": key,
                            "text": str(value) if isinstance(value, (bool, int, float, str)) else "元の保存宣言を参照",
                            "saved_declaration": {key: deepcopy(value)}})
                    response = {key: value for key, value in declaration.items() if key in response_keys}
                else:
                    response = declaration
                projected = _admissibility_condition_rows({"conditions": [response]}, association)
                if source_request:
                    for condition in projected:
                        condition["saved_declaration"] = deepcopy(declaration)
                rows.extend(projected)
    if rows:
        for index, row in enumerate(rows):
            row["condition_id"] = "condition_" + value_digest({"index": index, **row})[:16]
        keys = list(dict.fromkeys(key for row in rows for key in row))
        labels = {"subject_id": "対象式", "condition_kind": "条件の種類", "condition_origin": "条件の由来", "text": "実行条件",
                  "quantity": "数量", "inputs_display": "指定入力と単位", "bounds_display": "指定上下限", "quantity_unit": "数量単位",
                  "coordinate_scope": "条件の座標", "coordinates": "実行条件の座標", "actual_application": "保存された実適用段階",
                  "response_unit": "応答のworking単位", "source_stages": "条件の元段階", "term_role": "項の役割",
                  "application_stage": "宣言・適用・確認の役割", "scope": "この条件の範囲",
                  "enforcement_display": "要求したhard/soft", "source_path": "元条件の保存位置",
                  "equation_role": "実行式の役割", "member_index": "ensemble member", "member_weight": "保存重み",
                  "execution_view": "元の保存実行view", "membership_scope": "member条件の意味"}
        table = _readout_table("subject_conditions", "式の定義と関連する元の宣言条件", [(key, labels.get(key, key)) for key in keys], rows,
            primary_columns=[key for key in ("subject_id", "equation_role", "member_index", "member_weight", "condition_kind", "condition_origin", "application_stage", "text", "enforcement_display", "actual_application", "quantity", "term_role", "source_stages", "inputs_display", "bounds_display", "quantity_unit", "response_unit", "coordinate_scope", "coordinates") if key in keys],
            role="condition", scope="実行guard、元の要求、有限点検査は異なる条件です。列挙は充足・全域保証の証明ではありません。未保存の単位・座標は不明です。")
        view["sections"].append({"id": "subject_definitions", "title": "式の定義と元の条件", "tables": [table]})
        for card in view["candidates"]:
            card["condition_ids"] = [row["condition_id"] for row in rows
                                     if row["subject_id"] == card["id"] or card["id"] in row.get("associated_subject_ids", [])]
            output = card.get("equation_output") or {}
            parts = (output.get("readable") or {}).get("parts", [])
            if not parts or not output.get("equation"):
                continue
            from .expression_graph import expanded_equation

            equation_sha = value_digest(expanded_equation(output["equation"]))
            bindings = []
            for guard in rows:
                if (guard["subject_id"] != card["id"] or guard.get("coordinates") != "working"
                        or guard.get("equation_role") != "prediction" or guard.get("equation_sha256") != equation_sha
                        or "operand_ast" not in guard):
                    continue
                matched = [part for part in parts if value_digest(part["equation"]["ast"]) == value_digest(guard["operand_ast"])
                           and (guard.get("ast_path") == part["ast_path"] or guard.get("kind") == "declared_guard")]
                if guard.get("kind") == "declared_guard" and len(matched) != 1:
                    continue
                for part in matched:
                    short = (part["symbol"] + " ≠ 0" if guard.get("relation") == "nonzero" and guard.get("lower") == 0
                             else condition_text({**guard, "formula": part["symbol"]}))
                    bindings.append({"condition_id": guard["condition_id"], "part_id": part["id"],
                        "part_role": part["role"], "part_symbol": part["symbol"], "ast_path": part["ast_path"],
                        "equation_sha256": equation_sha, "coordinates": "working", "short_text": short,
                        "condition_role": "whole equation execution; operand validity is separate"})
            card["part_conditions"] = bindings


def _original_observation_table(identifier, role, sample_ids, original, reasons=None):
    if reasons is None:
        reasons = [None] * len(sample_ids)
    points = [
        {"sample_id": sample,
         "original_input": dict(zip(original["input_columns"], inputs, strict=True)),
         "original_input_units": original["input_units"],
         "target_column": original["target_column"], "original_target": target,
         "original_target_unit": original["target_unit"], "input_invalid_reason": reason}
        for sample, inputs, target, reason in zip(sample_ids, original["input_text"], original["target_text"], reasons, strict=True)
    ]
    return _readout_table(
        identifier, f"原表の使用列と単位 · {role}",
        [("sample_id", "観測ID"), ("original_input", "原表入力"), ("original_input_units", "原表入力単位"),
         ("target_column", "目的列"), ("original_target", "原表目的値"), ("original_target_unit", "原表目的単位"),
         ("input_invalid_reason", "通常予測での入力無効理由")],
        points, role="evidence",
        scope="使用列の原表値と実単位を保持した表です。図の座標と観測IDで照合できます。EIVが使う測定と潜在条件は測定誤差の表を参照します。",
    )


def _project_observation_context(view):
    """Explain the frozen available observations, without claiming they were used."""
    tables = []
    for observation in (view.get("observations") or {}).get("sets", []):
        original = observation.pop("readings", None)
        if original is None:
            continue
        role = observation["role"]
        tables.append(_original_observation_table(f"original_observations_{role.lower()}", role,
                                                  observation["sample_id"], original, observation.get("coordinate_reason")))
    snapshot = view.get("observation_context")
    if snapshot is None:
        if tables:
            view["sections"].append({"id": "observation_context", "title": "観測の原表値", "tables": tables})
        return
    roles = snapshot.get("available_rows") or {}
    rows = []
    for role, available in roles.items():
        groups = available.get("groups")
        rows.append({"data_role": role, "data_kind": snapshot.get("data_kind"),
            "source_metadata": deepcopy(snapshot.get("source_metadata")), "n_available_rows": len(available.get("sample_ids", [])),
            "observation_identity": deepcopy(snapshot.get("observation_identity")),
            "n_available_groups": len(set(groups)) if groups is not None else None,
            "sample_ids": deepcopy(available.get("sample_ids")), "groups": deepcopy(groups),
            "replicate_site": deepcopy(available.get("replicate_site")), "error_group": deepcopy(available.get("error_group")),
            "group_column": snapshot.get("group_column"), "strata_column": snapshot.get("strata_column"),
            "data_roles": deepcopy(snapshot.get("data_roles")), "split_definition": deepcopy(snapshot.get("split_definition")),
            "partitions": deepcopy(snapshot.get("partitions")), "final_history": snapshot.get("final_history"),
            "data_sha256": snapshot.get("data_sha256"), "split_sha256": snapshot.get("split_sha256"),
            "usage_scope": "元解析に利用可能だった凍結観測。実使用は各回答のdata_role/reference_roleで確認"})
    if not rows:
        rows = [{"data_kind": snapshot.get("data_kind"), "source_metadata": deepcopy(snapshot.get("source_metadata")),
                 "usage_scope": "観測行の保存なし。式のみの計算へ観測支持を付け加えません。"}]
    table = _readout_table("observation_context_summary", "何の観測を利用可能として解析したか",
        [("data_kind", "観測の種別・宣言"), ("source_metadata", "観測の出典・由来"), ("data_role", "利用可能だった区画"),
         ("observation_identity", "観測元・測定量・群の照合ID"),
         ("n_available_rows", "利用可能行数"), ("n_available_groups", "利用可能群数"), ("group_column", "独立単位に使う群列"),
         ("usage_scope", "今回の実使用との区別"), ("final_history", "Finalの宣言履歴")], rows,
        primary_columns=["data_kind", "data_role", "n_available_rows", "n_available_groups", "observation_identity", "usage_scope"], role="condition",
        scope="観測値の同梱・独立性の証明・全行の使用を意味しません。元表の出典と分割、実際の要求条件を区別します。")
    view["sections"].append({"id": "observation_context", "title": "観測の由来と解析で使える区画", "tables": [table, *tables]})


def _project_quantity_families(view):
    """Keep point quantities and quantified family claims as different answers."""
    subjects = {card["id"]: card for card in view["candidates"]}
    for section in view["sections"]:
        families = []
        for table in section["tables"]:
            for index, row in enumerate(table["rows"]):
                if row.get("family_status") is None:
                    continue
                subject_id = row.get("subject_id")
                conditions = (subjects.get(subject_id) or {}).get("coefficient_condition_rows", [])
                families.append({"subject_id": row.get("subject_id"), "fit_subject_id": row.get("fit_subject_id"),
                    "quantity_id": row.get("quantity_id"), "quantity_name": row.get("quantity_name"),
                    "definition_display": row.get("definition_display"), "unit": row.get("unit"),
                    "claim": row.get("family_claim_display"), "status": row["family_status"],
                    "status_display": row.get("family_status_display"), "constant_value": row.get("family_value"),
                    "constant_expression": row.get("family_expression"), "definition_status": row.get("family_definition_status"),
                    "nonempty_status": row.get("family_nonempty_status"), "counterexample": deepcopy(row.get("family_counterexample")),
                    "family_conditions": deepcopy(conditions),
                    "family_conditions_display": "; ".join(condition["text"] for condition in conditions if condition.get("text")),
                    "family_conditions_scope": "元の式の係数宣言と元guard。非空性・hard応答条件の充足をこの列だけで認定しません。",
                    "reason": row.get("family_reason"), "point_answer_table": table["id"], "point_answer_row": index})
        if families:
            table = _readout_table(section["id"] + "_quantity_family", "宣言した係数族全体について数量は一定か",
                [("subject_id", "対象式"), ("quantity_name", "数量"), ("claim", "族全体に関する問い"),
                 ("status_display", "族についての結論"), ("constant_value", "宣言条件だけから定まる値"), ("unit", "単位"),
                 ("family_conditions_display", "この結論の元の係数条件Θ"), ("family_conditions", "元の宣言条件と保存座標"),
                 ("nonempty_status", "族の非空性の保存結論"), ("definition_status", "族全体での定義の保存結論"),
                 ("counterexample", "異なる可行状態・定義不能の証拠"), ("reason", "根拠・未確定理由")], families,
                primary_columns=["subject_id", "quantity_name", "status_display", "constant_value", "unit", "family_conditions_display"],
                scope="点係数での値や観測による推定とは別の命題です。族内非一定は点値の否定ではなく、未確定は反証ではありません。")
            section["tables"].append(table)


def _saved_request_subjects(result):
    """Read the owner's explicit targets, never infer them from a display subset."""
    targets = result.get("request_subjects")
    request = result.get("request") or {}
    if isinstance(targets, dict):
        return list(targets)
    if request.get("kind") == "formula" and isinstance(request.get("source_id"), str):
        return [request["source_id"]]
    if isinstance(request.get("ids"), list):
        return list(request["ids"])
    if isinstance(result.get("candidate_id"), str):
        return [result["candidate_id"]]
    return None


def _row_subject_ids(row, known):
    return list(dict.fromkeys(row[key] for key in ("subject_id", "candidate_id", "fit_subject_id", "left", "right",
        "left_fit_subject_id", "right_fit_subject_id", "left_fit_id", "right_fit_id", "rival", "saved_candidate_id",
        "representative_id", "alternative_id")
        if isinstance(row.get(key), str) and row[key] in known))


def _organize_answer_items(view):
    """Arrange existing answer rows by requested item; references contain no new result."""
    known = {subject["id"] for subject in view["subjects"]}
    all_figures = view["plots"]["figures"]
    for section in view["sections"]:
        items, row_items = {}, {}
        tables = {table["id"]: table for table in section["tables"]}
        method_table = "method_usefulness" if "method_usefulness" in tables else "observation_summary"

        def item(key, title, *, items=items, section=section):
            return items.setdefault(key, {"id": section["id"] + "/" + value_digest(key)[:16], "request_item": key[0],
                "title": title, "target_subject_ids": [], "subject_ids": [], "answer_refs": [], "detail_refs": [],
                "figure_ids": [], "condition_table_ids": [], "evidence_ids": list(section["evidence_ids"])})

        def reference(target, field, table_id, index):
            entry = next((entry for entry in target[field] if entry["table_id"] == table_id), None)
            if entry is None:
                entry = {"table_id": table_id, "row_indices": []}
                target[field].append(entry)
            entry["row_indices"].append(index)

        structural = {table_id for table_id in tables if any(table_id.endswith("_" + suffix)
            for suffix in ("formula_structure", "formula_units", "formula_parameters"))}
        explicit_formula = section.get("request_kind") == "formula" and any(row.get("request_item") for table in tables.values() for row in table["rows"])
        for table in tables.values():
            if table["role"] != "answer":
                continue
            if (explicit_formula and table["id"] in structural
                    or section["id"] == "observation_summary" and table["id"] != method_table):
                continue
            for index, row in enumerate(table["rows"]):
                if row.get("point_answer_table"):
                    continue
                cohort = tuple(identifier for identifier in row.get("answer_cohort_ids", []) if identifier in known)
                subjects = list(cohort) if cohort else _row_subject_ids(row, known)
                request_item = row.get("request_item") or ("questions/" + str(row["question_id"]) if row.get("question_id") else
                    "measurement/" + str(row["measurement_id"]) if row.get("measurement_id") else
                    "structure" if table["id"] in structural else table["id"])
                paired = (row.get("pair_left", row.get("left")), row.get("pair_right", row.get("right")), row.get("quantity_id", row.get("quantity"))) if row.get("left") and row.get("right") else None
                if section["id"] == "pair_answers" and paired:
                    request_item = "comparison"
                target_key = cohort or (paired or (row.get("subject_id"),) if row.get("request_item") or row.get("question_id") or paired else ())
                key = (request_item, target_key)
                title = ("二式の観測上の差と数学的な関係" if request_item == "comparison" else
                         "保存観測に対する固定構造fit・測定移動・可行性" if request_item == "fit" else
                         row.get("question_title") or row.get("quantity_display") or row.get("claim") or table["title"])
                target = item(key, title)
                row_refs = row.get("saved_answer_refs", [])
                if identifier := row.get("saved_answer_id"):
                    row_refs = [{"id": identifier, "analysis_sha256": row["analysis_sha256"]}, *row_refs]
                if row_refs:
                    refs = target.setdefault("saved_answer_refs", [])
                    refs.extend(ref for ref in row_refs if ref not in refs)
                target["target_subject_ids"] = list(dict.fromkeys([*target["target_subject_ids"], *subjects]))
                target["subject_ids"] = list(target["target_subject_ids"])
                if paired and all(identifier in known for identifier in paired[:2]):
                    target["comparison_subject_ids"] = list(paired[:2])
                elif table["id"] == "method_usefulness" or cohort:
                    target["comparison_subject_ids"] = list(target["target_subject_ids"])
                reference(target, "answer_refs", table["id"], index)
                row_items[table["id"], index] = target
                target["condition_table_ids"] = list(dict.fromkeys([*target["condition_table_ids"], *table.get("condition_table_ids", [])]))
        # Family claims and condition rows stay adjacent to the answer they actually reference.
        for table in tables.values():
            for index, row in enumerate(table["rows"]):
                if (table["id"], index) in row_items:
                    continue
                bound = (row.get("point_answer_table", row.get("answer_table_id")), row.get("point_answer_row", row.get("answer_row_index")))
                target = row_items.get(bound)
                if target is None:
                    request_item = row.get("request_item") or ("questions/" + str(row["question_id"]) if row.get("question_id") else None)
                    matches = [candidate for key, candidate in items.items() if request_item is not None and key[0] == request_item
                               and (not _row_subject_ids(row, known) or set(_row_subject_ids(row, known)) & set(candidate["target_subject_ids"]))]
                    target = matches[0] if len(matches) == 1 else None
                if target is not None:
                    reference(target, "answer_refs" if row.get("point_answer_table") else "detail_refs", table["id"], index)
                    row_items[table["id"], index] = target
                elif table["role"] != "answer" or table["id"] in structural:
                    fitted = row.get("fit_subject_id") or row.get("subject_id")
                    for candidate in items.values():
                        if fitted and fitted in candidate["target_subject_ids"]:
                            reference(candidate, "answer_refs" if table.get("answer_adjacent") else "detail_refs", table["id"], index)
        for figure in all_figures:
            linked = []
            for answer_ref in figure.get("answer_refs", []):
                linked.extend(row_items[answer_ref["table_id"], index] for index in answer_ref["row_indices"]
                              if (answer_ref["table_id"], index) in row_items)
            if not linked and figure.get("source_table") in tables:
                linked = [target for target in items.values() if any(ref["table_id"] == figure["source_table"]
                    for ref in [*target["answer_refs"], *target["detail_refs"]])]
            if not linked and figure.get("section_id") == section["id"] and not figure.get("supplementary"):
                if len(items) == 1:
                    linked = list(items.values())
            for target in linked:
                if figure["id"] not in target["figure_ids"]:
                    target["figure_ids"].append(figure["id"])
                base = set(target["target_subject_ids"])
                partners = [identifier for group in figure.get("comparison_groups", []) if base & set(group["subject_ids"])
                            for identifier in group["subject_ids"]]
                target["subject_ids"] = list(dict.fromkeys([*target["subject_ids"], *partners]))
        if (not items and section.get("requested")
                and not (section.get("request_kind") == "interpretation" and not section["primary"])):
            item(("request", ()), section["title"])["subject_ids"] = list(section["subject_ids"])
        order = {key: index for index, key in enumerate(section.get("request_item_order", []))}
        section["answer_items"] = sorted(items.values(), key=lambda value: order.get(value["request_item"], len(order)))


def _consolidate_quantity_answers(view):
    """Read one saved quantity comparison across owners, without making new pairs."""
    tables = {table["id"]: table for section in view["sections"] for table in section["tables"]}
    sections = {section["id"]: section for section in view["sections"]}
    figures = {figure["id"]: figure for figure in view["plots"]["figures"]}

    comparisons, membership = {}, {}
    for row in view.get("analysis_comparisons", []):
        key = row.get("quantity_group_sha256")
        if key is None:
            continue
        comparisons.setdefault(key, row)
        for ref in _comparison_answer_refs(row):
            groups = membership.setdefault((ref["analysis_sha256"], ref["id"]), {})
            groups[key] = None
    grouped, moved = {}, set()
    for section in view["sections"]:
        for item in section["answer_items"]:
            scopes = dict.fromkeys(key for ref in item.get("saved_answer_refs", [])
                                   for key in membership.get((ref["analysis_sha256"], ref["id"]), {}))
            for key in scopes:
                grouped.setdefault(key, []).append((section, item))

    for key, members in grouped.items():
        if len(members) < 2:
            continue
        host = sections["quantity_comparisons"]
        comparison = comparisons[key]
        pair = [comparison["left"], comparison["right"]]
        quantity = comparison["quantity"]
        item = {"id": host["id"] + "/quantity/" + key[:16],
                "request_item": "quantities/" + str(quantity), "request_items": [],
                "comparison_subject_ids": pair, "saved_answer_refs": [],
                "target_subject_ids": [], "subject_ids": [], "answer_refs": [], "detail_refs": [],
                "figure_ids": [], "condition_table_ids": [], "evidence_ids": []}
        refs = {"answer_refs": {}, "detail_refs": {}}
        for source, original in members:
            moved.add(original["id"])
            for field in ("target_subject_ids", "subject_ids", "figure_ids", "condition_table_ids", "evidence_ids"):
                item[field] = list(dict.fromkeys([*item[field], *original[field]]))
            item["saved_answer_refs"].extend(ref for ref in original["saved_answer_refs"] if ref not in item["saved_answer_refs"])
            item["request_items"] = list(dict.fromkeys([*item["request_items"], *original.get("request_items", [original["request_item"]])]))
            for field in refs:
                for ref in original[field]:
                    refs[field].setdefault(ref["table_id"], set()).update(ref["row_indices"])
            for field in ("request_ids", "evidence_ids", "subject_ids", "figure_ids"):
                host[field] = list(dict.fromkeys([*host.get(field, []), *source.get(field, [])]))
        item["comparison_subject_ids"] = list(dict.fromkeys([*pair, *item["target_subject_ids"]]))
        item["request_items"] = [request for request in item["request_items"] if request.startswith(("quantities/", "questions/"))]
        answers = [tables[table_id]["rows"][index] for table_id, indices in refs["answer_refs"].items() for index in indices]
        label = next((row["quantity_name"] for row in answers if row.get("quantity_name")), quantity)
        aspects = [label for label, present in (("元点", any("value_display" in row for row in answers)),
            ("推定", any(row.get("kind") == "conditional_interval" for row in answers)),
            ("宣言族", any(row.get("point_answer_table") for row in answers))) if present]
        item["title"] = str(label) + (" · " + "・".join(aspects) + "の対応" if aspects else "の比較")
        original_intervals = {(row["analysis_sha256"], row["saved_answer_id"])
            for table_id, indices in refs["answer_refs"].items() if table_id.endswith("_intervals")
            for index in indices for row in [tables[table_id]["rows"][index]] if row.get("saved_answer_id")}
        families = set()
        for table_id, indices in refs["answer_refs"].items():
            for index in sorted(indices):
                row = tables[table_id]["rows"][index]
                duplicate = table_id == "quantity_interval_operands" and any(
                    (ref["analysis_sha256"], ref["id"]) in original_intervals for ref in row["saved_answer_refs"])
                if row.get("point_answer_table") in tables:
                    point = tables[row["point_answer_table"]]["rows"][row["point_answer_row"]]
                    family = point.get("coefficient_family") or (point.get("compiled_definition") or {}).get("coefficient_family")
                    family_key = (row.get("subject_id"), value_digest(family)) if family else None
                    duplicate = duplicate or family_key is not None and family_key in families
                    if family_key is not None:
                        families.add(family_key)
                target = "detail_refs" if duplicate else "answer_refs"
                if target == "detail_refs":
                    refs[target].setdefault(table_id, set()).add(index)
                else:
                    item[target].append({"table_id": table_id, "row_indices": [index]})
        selected = {(ref["table_id"], index) for ref in item["answer_refs"] for index in ref["row_indices"]}
        combined = {}
        for ref in item["answer_refs"]:
            combined.setdefault(ref["table_id"], []).extend(ref["row_indices"])
        item["answer_refs"] = [{"table_id": table_id, "row_indices": indices} for table_id, indices in combined.items()]
        item["detail_refs"] = [{"table_id": table_id, "row_indices": [index for index in sorted(indices) if (table_id, index) not in selected]}
                               for table_id, indices in refs["detail_refs"].items()]
        item["detail_refs"] = [ref for ref in item["detail_refs"] if ref["row_indices"]]
        paired_figures = [figures[identifier] for identifier in item["figure_ids"] if
            figures[identifier].get("source_table") == "quantity_interval_operands" and
            all([row.get("left"), row.get("right")] == pair for row in figures[identifier]["rows"])]
        paired_states = {(row.get("subject_id"), row.get("fit_subject_id"), row.get("quantity_id"),
                          row.get("confidence_level"), row.get("lower"), row.get("upper"))
                         for figure in paired_figures for row in figure["rows"]}
        for identifier in item["figure_ids"]:
            figure = figures[identifier]
            if figure["kind"] == "quantity_interval" and figure not in paired_figures and paired_states:
                if all((row.get("subject_id"), row.get("fit_subject_id"), row.get("quantity_id"),
                        row.get("confidence_level"), row.get("lower"), row.get("upper")) in paired_states for row in figure["rows"]):
                    figure["supplementary"] = True
        host.setdefault("quantity_answer_items", []).append(item)
    for section in view["sections"]:
        section["answer_items"] = [item for item in section["answer_items"] if item["id"] not in moved]
        section["answer_items"].extend(section.pop("quantity_answer_items", []))
    view["reading_order"] = [identifier for identifier in view["reading_order"] if sections[identifier]["answer_items"]]
    for section in view["sections"]:
        if section["answer_items"] and any("request_items" in item for item in section["answer_items"]) and section["id"] not in view["reading_order"]:
            view["reading_order"].append(section["id"])


def _finish_report_view(view):
    """One public subject catalog and one evidence projection for every renderer."""
    from .hypotheses import point_prediction

    cards = view["candidates"]
    trial_subjects = {}
    for card in cards:
        record = card.get("record") or {}
        attempt = (record.get("origin") or {}).get("attempt_id")
        local = record.get("candidate_id")
        if attempt and local is not None and (record.get("discovery_origin") or record.get("native_output_id")):
            trial_subjects.setdefault((attempt, local), card["id"])
    for card in cards:
        record = card.get("record") or {}
        if parent := record.get("discovery_parent"):
            attempt = (record.get("origin") or {}).get("attempt_id")
            card["discovery_parent_subject_id"] = trial_subjects.get((attempt, parent["candidate_id"]))
        declared = record.get("formal_declaration") if record.get("kind") == "native_result" else record
        native_source = (declared or {}).get("source") or {}
        for field in ("native_admission", "numerical_availability", "native_state", "mathematical_state"):
            if native_source.get(field) is not None:
                card[field] = deepcopy(native_source[field])
        admission = card.get("native_admission")
        if admission is not None:
            # These are subject-local facts. Putting them in the shared run
            # source would expand the complete ledger once per returned state.
            has_formula = bool(card.get("equation_output"))
            mathematics = "native出力の実数解釈" if has_formula else "native返却原記録"
            current = card.get("mathematical_state") or {}
            if current.get("same_as_original_formal_state") is False:
                card["state_role"] = "native由来の別数学状態・元nativeとの数値同値は未検査"
            elif admission.get("status") == "accepted":
                card["state_role"] = "元チェック受理済み・比較pool外の" + ("数学的保存" if has_formula else "原記録")
            else:
                card["state_role"] = mathematics + "・数値実行未受理"
            if (card.get("numerical_availability") or {}).get("status") == "unavailable":
                card["prediction_unavailable_reason"] = card["numerical_availability"].get("reason")
        card["label"] = _subject_alias(card)
        card["display_name"] = _subject_name(card)
        if "state_role" not in card:
            discovery_role = {
                "native": "原返却から変換・保存点で数値照合",
                "constructed": "共通の式表現で構成",
                "derived": "親候補から係数をfitした状態",
            }.get(record.get("discovery_origin"))
            card["state_role"] = discovery_role or (
                "非可搬のnative実行記録・予測式なし" if card.get("kind") == "native_result" else
                "係数未指定の式宣言" if any(p.get("value_status") == "unspecified" for p in card.get("parameters", [])) else
                "要求元の保存状態" if view.get("artifact_kind") == "equation_evaluation" else "凍結された候補状態"
            )
        _, prediction_reason = point_prediction(record) if record else ([], "Saved display has no bound prediction subject")
        card["prediction_available"] = prediction_reason is None
        if prediction_reason is not None:
            card["prediction_unavailable_reason"] = card.get("prediction_unavailable_reason") or prediction_reason
        card["formula_display"] = (card.get("equation_output") or {}).get("public_display_text") or card.get("public_formula") or card.get("formula")
        record = card.get("record") or {}
        schema = record.get("applicable_schema") or record.get("schema") or card.get("applicable_schema") or view.get("context") or {}
        card["target_name"] = (schema.get("target") or {}).get("column")
    _project_subject_conditions(view)
    _project_observation_context(view)
    state_rows, local_rows = [], []
    requested_coefficients = set((view.get("context") or {}).get("parameter_evidence_ids", []))
    for card in cards:
        source = card.get("source") or {}
        if any(source.get(key) is not None for key in ("wall_seconds", "native_execution_status", "termination", "fit")):
            state_rows.append({"subject_id": card["id"], "method": card.get("method"), **source})
        local = card.get("local_parameter_identifiability")
        if local and card["id"] in requested_coefficients:
            local_rows.append({"subject_id": card["id"], **deepcopy(local),
                               "condition_summary": _local_parameter_condition_summary(local)})
    if state_rows:
        keys = list(dict.fromkeys(key for row in state_rows for key in row))
        table = _readout_table("execution_states", "探索・fitの実行状態と費用", [(key, key) for key in keys], state_rows,
            role="evidence",
            primary_columns=[key for key in ("subject_id", "method", "status", "native_execution_status", "native_export_summary", "wall_seconds", "termination", "reason") if key in keys],
            scope="計算完了・solver収束・可行性・用途支持は別の事実です。未記録の費用は補いません。")
        view["sections"].append({"id": "execution", "title": "出自と計算の記録", "tables": [table]})
    if local_rows:
        keys = list(dict.fromkeys(key for row in local_rows for key in row))
        table = _readout_table("local_coefficients", "保存した係数点での局所感度", [(key, key) for key in keys], local_rows,
            role="answer",
            primary_columns=[key for key in ("subject_id", "status", "rank", "nullity", "n_samples", "condition_summary", "reason") if key in keys],
            scope="保存点・尺度・有限差分解像度に依存する局所証拠。大域同定やCIではありません。")
        view["sections"].append({"id": "coefficients", "title": "明示した係数点と応答の局所関係", "tables": [table], "primary": True})
    requests = {}
    for attachment in view["attachments"]:
        result = attachment["result"]
        attachment["subject_ids"] = _saved_request_subjects(result)
        request = result.get("request")
        if request is not None:
            sha = value_digest(request)
            entry = requests.setdefault(sha, {"id": sha, "request": deepcopy(request), "owner_refs": [], "subject_ids": []})
            entry["owner_refs"].append({"attachment_id": attachment["id"], "evidence_path": ["request"]})
            if attachment["subject_ids"] is None:
                entry.setdefault("unattributed_owner_ids", []).append(attachment["id"])
            else:
                entry["subject_ids"] = list(dict.fromkeys([*entry["subject_ids"], *attachment["subject_ids"]]))
            if result.get("request_evidence"):
                entry.setdefault("source_refs", []).append(deepcopy(result["request_evidence"]))
    view["requests"] = list(requests.values())
    for request in view["requests"]:
        request["target_scope"] = ("要求対象の対応が未保存の根拠を含みます。全対象への適用とはみなしません。"
                                   if request.get("unattributed_owner_ids") else
                                   "保存された要求対象" if request["subject_ids"] else "保存された要求対象はありません。")
        request["tables"] = _request_condition_tables(request)
    view.pop("readout_summary", None)
    if view.get("decision"):
        decision = deepcopy(view["decision"])
        decision["subject_id"] = decision.get("selected_id")
        decision["history"] = decision.get("final_exposure_at_choice")
        design = [("coefficient_inference", "係数推定に使った観測と構造の確定"),
                  ("coefficient_fit", "選定した基準fitと観測の整合")] if "coefficient_inference" in decision else []
        table = _readout_table("use_decision", "指定した用途基準への判断", [(key, label) for key, label in
            (("subject_id", "対象式"), ("status", "用途の判断"), ("reason", "根拠"), ("use_scope", "利用範囲"),
             ("history", "判断時の観測露出"), ("missing_support", "不足する支持"),
             *design,
             ("selection_support", "保存Selectionの判定と作業座標の値"))], [decision],
            primary_columns=["subject_id", "status", "reason", "use_scope", "missing_support"],
            scope="採用・校正・監査の根拠は個別の条件に限られます。選択後の名目保証を補いません。")
        tables = [table]
        if decision.get("required_answer_support"):
            rows = [{**support, "subject_id": (support.get("subject") or {}).get("relation_ref", decision["selected_id"]),
                     "answer_ids": [match["answer_id"] for match in support["matches"]]}
                    for support in decision["required_answer_support"]]
            tables.append(_readout_table("use_required_answers", "必要とした回答と用途判断の根拠",
                [("subject_id", "対象式または基準fit"), ("fit_sha256", "基準fitの指紋"), ("requirement", "事前の必要条件"), ("status", "照合結果"),
                 ("reason", "判定理由"), ("answer_ids", "照合した保存回答ID"), ("matches", "保存回答の参照")], rows,
                primary_columns=["subject_id", "requirement", "status", "reason", "answer_ids"],
                scope="計算時の保存回答を、同じ式状態と指定条件について照合した結果です。"))
        view["sections"].insert(0, {"id": "use", "title": "用途への利用判断", "tables": tables})
    _project_subject_evidence(view)
    plot_data = _project_plot_data(view)
    subject_map = {card["id"]: card for card in cards}
    for figure in plot_data["figures"]:
        if figure.get("partition") == "External":
            figure["external_observations"] = deepcopy((view.get("audit") or {}).get("external_observations"))
    groups = {}
    table_sections = {table["id"]: section for section in view["sections"] for table in section["tables"]}
    for figure in plot_data["figures"]:
        if figure.get("source_table") and "diagnostic" not in figure:
            section = table_sections[figure["source_table"]]
        else:
            collection = figure["collection"]
            identifier, title = {"method": ("method_observation_values", "Method observation rows"),
                "individual": ("individual_observation_values", "Individual observation rows"),
                "comparison": ("comparison_figure_values", "Comparison figure values")}[collection]
            section = groups.setdefault(identifier, {"id": identifier, "title": title, "tables": []})
        if not figure.get("source_table"):
            rows = figure["rows"]
            keys = list(dict.fromkeys(key for row in rows for key in row))
            table = _readout_table("plot_" + figure["id"], figure["title"], [(key, key) for key in keys], rows,
                                  scope=figure["scope"], primary_columns=[key for key in
                                  ("candidate_id", "sample_id", "series", "x", "y", "valid", "plot_reason") if key in keys])
            table["role"] = "figure_rows"
            section["tables"].append(table)
            figure["source_table"] = table["id"]
            table_sections[table["id"]] = section
        figure["supplementary"] = not bool(figure.pop("answer", False))
        figure["evidence_ids"] = [section["evidence_id"]] if section.get("evidence_id") else []
        figure["section_id"] = section["id"]
        section.setdefault("figure_ids", []).append(figure["id"])
    view["sections"].extend(groups.values())
    _project_quantity_families(view)
    _project_answer_conditions(view)
    tables = {table["id"]: table for section in view["sections"] for table in section["tables"]}
    for table in tables.values():
        if any(row.get("point_scope_display") for row in table["rows"]) and table.get("primary_columns"):
            table["primary_columns"] = list(dict.fromkeys([*table["primary_columns"], "point_scope_display"]))
        related = [row["point_answer_table"] for row in table["rows"] if row.get("point_answer_table") in tables]
        if related:
            table["condition_table_ids"] = list(dict.fromkeys(identifier for reference in related
                for identifier in tables[reference].get("condition_table_ids", [])))
    evidence_keys = ("selection", "selection_groups", "selection_strata", "selection_regions", "final", "prediction_scatter", "residual_scatter",
                     "interpretations", "local_parameter_identifiability", "quantities", "questions", "response_validation")
    for card in cards:
        evidence = {key: card.pop(key) for key in evidence_keys if key in card}
        retained, references = [], []
        for interpretation in evidence.pop("interpretations", []):
            fingerprint = interpretation.get("analysis_sha256")
            owner = next((attachment for attachment in view["attachments"]
                          if fingerprint and (attachment["result"].get("analysis_sha256") == fingerprint or
                              (view.get("artifact_source") or {}).get("result_sha256") == fingerprint)), None)
            owner_path = None
            if owner:
                saved_owner = owner["result"]
                if saved_owner.get("result_kind") == "interpretation.readout/v3":
                    owner_path = next((["results", index] for index, item in enumerate(saved_owner.get("results", []))
                                       if item.get("id") == card["id"]), None)
                elif saved_owner.get("result_kind") == "formula.analysis/v2":
                    formula = (card.get("source") or {}).get("formula")
                    if formula:
                        owner_path = next(([field, index] for field in ("transformations", "reductions")
                            for index, item in enumerate(saved_owner.get(field, [])) if item.get("formula") == formula), None)
                    else:
                        owner_path = []
            if owner_path is not None:
                references.append({"attachment_id": owner["id"], "subject_id": card["id"],
                                   "evidence_path": owner_path, "analysis_sha256": fingerprint})
            else:
                retained.append(interpretation)
        if retained:
            evidence["interpretations"] = retained
        if references:
            card["interpretation_refs"] = references
        if evidence:
            identifier = "subject_" + value_digest(card["id"])
            card["evidence_id"] = identifier
            view["attachments"].append({"id": identifier, "title": card["label"] + " の完全な保存根拠", "subject_ids": [card["id"]], "result": evidence})
        card["formula_display"] = (card.get("equation_output") or {}).get("public_display_text") or card.get("public_formula") or card.get("formula")
    from .hypothesis_storage import pack_hypotheses
    records = []
    for card in cards:
        record = card.pop("record", None)
        if record is not None:
            card["record_index"] = len(records)
            records.append(record)
    view["hypotheses"] = pack_hypotheses(records)
    for card in cards:
        if "record_index" in card:
            card["record_sha256"] = view["hypotheses"]["records"][card["record_index"]]["sha256"]
    view["subjects"] = view.pop("candidates")
    view["plots"] = plot_data
    for section in view["sections"]:
        section["evidence_ids"] = list(dict.fromkeys([*([section["evidence_id"]] if section.get("evidence_id") else []),
                                                     *section.get("evidence_ids", [])]))
        section["subject_ids"] = list(dict.fromkeys(row[key] for table in section["tables"] for row in table["rows"]
            for key in ("subject_id", "candidate_id", "fit_subject_id", "left", "right", "left_fit_subject_id", "right_fit_subject_id", "saved_candidate_id", "representative_id", "alternative_id") if isinstance(row.get(key), str) and row[key] in subject_map))
        section.setdefault("condition", section.get("scope"))
        owner = next((a["result"] for a in view["attachments"] if a["id"] == section.get("evidence_id")), {})
        owner_ids = [r.get("id") for r in owner.get("results", [])]
        owner_ids += list(owner.get("request_subjects", {})) if isinstance(owner.get("request_subjects"), dict) else []
        owner_ids += list(owner.get("subjects", {})) if isinstance(owner.get("subjects"), dict) else []
        if (owner.get("request") or {}).get("source_id"):
            owner_ids.append(owner["request"]["source_id"])
        section["subject_ids"] = list(dict.fromkeys([*section["subject_ids"], *(i for i in owner_ids if i in subject_map)]))
        figure_subjects = [identifier for figure in plot_data["figures"] if figure.get("section_id") == section["id"]
                           for model in figure.get("models", []) for identifier in [model["candidate_id"]] if identifier in subject_map]
        section["subject_ids"] = list(dict.fromkeys([*section["subject_ids"], *figure_subjects]))
    for section in view["sections"]:
        section["request_ids"] = [request["id"] for request in view["requests"]
            if any(ref["attachment_id"] in section["evidence_ids"] for ref in request["owner_refs"])]
    primary_ids = (["response_answers", "use", "quantity_comparisons", "observation_audit"] if view.get("purpose") == "response_comparison" else
                   ["observation_summary", "pair_answers", "quantity_values", "quantity_comparisons", "use", "prediction_interval", "coverage", "observation_audit"])
    view["reading_order"] = [identifier for identifier in primary_ids if any(s["id"] == identifier for s in view["sections"])]
    view["reading_order"].extend(section["id"] for section in view["sections"]
                                if section.get("primary") and section["id"] not in view["reading_order"])
    for section in view["sections"]:
        for table in section["tables"]:
            for row in table["rows"]:
                original = subject_map.get(row.get("subject_id"))
                if (row.get("status") == "computed" and "point_scope_display" in row and original and
                        any(parameter.get("value_status") == "unspecified" for parameter in original.get("parameters", []))):
                    row["point_scope_display"] = "数量の定義に必要な係数宣言からの値（式全体の係数点は未確定）"
            if "target_state_display" in table["primary_columns"]:
                for row in table["rows"]:
                    row["target_state_display"] = _target_state_text(row, subject_map)
            if table["id"].endswith("_intervals") or table["id"] == "quantity_interval_operands":
                for row in table["rows"]:
                    row["result_display"] = _interval_result_text(row)
                table["primary_columns"] = ["target_state_display", "quantity_display", "result_display", "unit", "condition_summary"]
                if any(row.get("reason") or row.get("answer_reason") for row in table["rows"]):
                    table["primary_columns"].extend(["reason", "answer_reason"])
                table["columns"].append({"key": "result_display", "label": "同じ基準fitの数量値・条件付き区間"})
            known = {column["key"] for column in table["columns"]}
            table["columns"].extend({"key": key, "label": key} for key in dict.fromkeys(key for row in table["rows"] for key in row) if key not in known)
            if table["role"] == "answer" and any(row.get("subject_id") in subject_map and subject_map[row["subject_id"]].get("condition_ids") for row in table["rows"]):
                table["condition_table_ids"] = list(dict.fromkeys([*table.get("condition_table_ids", []), "subject_conditions"]))
    _organize_answer_items(view)
    _consolidate_quantity_answers(view)
    # Original declarations now belong to subject_conditions and the family
    # answers that use them. This projection-only list has no readout caller.
    for card in cards:
        card.pop("coefficient_condition_rows", None)
    view["purpose_label"] = view.get("purpose_label") or ("同じ固定観測での式・手法の比較" if view.get("artifact_kind") == "observation_comparison" else view["question"])
    return _clean(view)



def _project_comparison_answers(view):
    """Saved comparison/calibration answers, not reconstructed from their plots."""
    if view.get("purpose") == "response_comparison":
        summaries, points = [], []
        decision = view.get("decision") or {}
        for card in view["candidates"]:
            if "selection" not in card and card.get("response_validation") is None:
                continue
            saved = card.get("response_validation")
            if saved is None:
                summaries.append({"subject_id": card["id"], "request_item": "response_validation", "answer_available": False,
                                  "answer_reason": "指定した観測ペアへの応答回答が保存されていません。"})
                continue
            metrics = saved.get("metrics") or {}
            selected = decision.get("selected_id") == card["id"]
            summaries.append({"subject_id": card["id"], "request_item": "response_validation", "answer_available": True,
                **{key: deepcopy(saved.get(key)) for key in ("request_sha256", "data_role", "n_pairs", "n_valid_pairs", "n_observations", "unit", "max_rmse", "scope", "meaning")},
                "rmse": metrics.get("rmse"), "mae": metrics.get("mae"), "metric_reason": metrics.get("reason"),
                "use_status": decision.get("status") if selected else None,
                "use_scope": decision.get("use_scope") if selected else None,
                "response_support": deepcopy(decision.get("response_support")) if selected else None})
            for index, pair in enumerate(saved.get("pairs", [])):
                points.append({"subject_id": card["id"], "request_item": "response_validation", "pair_index": index, "first_sample": pair[0], "second_sample": pair[1],
                    "observed_difference": saved["observed_difference"][index], "predicted_difference": saved["predicted_difference"][index],
                    "valid": saved["valid"][index], "unit": saved.get("unit"), "direction": "second minus first",
                    "request_sha256": saved.get("request_sha256"), "scope": saved.get("scope")})
        tables = [_readout_table("response_answers", "指定した観測ペアの変化量に対する答え",
            [("subject_id", "対象式"), ("n_pairs", "指定ペア数"), ("n_valid_pairs", "有効ペア数"),
             ("rmse", "変化量のRMSE"), ("mae", "変化量のMAE"), ("unit", "変化量の単位"),
             ("max_rmse", "指定したRMSE上限"), ("use_status", "保存された用途判断"),
             ("scope", "答えた範囲"), ("answer_reason", "未回答理由")], summaries,
            primary_columns=["subject_id", "n_pairs", "n_valid_pairs", "rmse", "unit", "max_rmse", "use_status", "scope", "answer_reason"],
            scope="第2観測−第1観測の変化量だけの回答です。絶対値予測の誤差、因果、未観測経路、CIへ読み替えません。")]
        if points:
            point_table = _readout_table("response_observation_pairs", "指定した各ペアの観測差と予測差",
                [("subject_id", "対象式"), ("pair_index", "ペア番号"), ("first_sample", "第1観測ID"), ("second_sample", "第2観測ID"),
                 ("observed_difference", "観測の変化量"), ("predicted_difference", "予測の変化量"), ("unit", "単位"),
                 ("valid", "保存した有効性"), ("direction", "差の向き")], points,
                primary_columns=["subject_id", "first_sample", "second_sample", "observed_difference", "predicted_difference", "unit", "valid"],
                scope="保存された指定観測ペアの第2観測−第1観測。絶対水準の誤差や未観測変化への保証ではありません。")
            for subject_id in dict.fromkeys(row["subject_id"] for row in points):
                saved = next(card["response_validation"] for card in view["candidates"] if card["id"] == subject_id)
                point_table.setdefault("plots", []).append({"kind": "observed_prediction", "title": "指定観測ペアの変化量は再現できるか",
                    "x": "observed_difference", "y": "predicted_difference", "series": "subject_id",
                    "x_label": "観測の変化量（第2−第1） [" + str(saved.get("unit") or "単位未確認") + "]",
                    "y_label": "予測の変化量（第2−第1） [" + str(saved.get("unit") or "単位未確認") + "]",
                    "rows": [row for row in points if row["subject_id"] == subject_id], "reference": "identity", "answer": True,
                    "evaluation_quantity": "paired_response_change", "partition": {"selection": "Selection", "train": "Train"}.get(saved.get("data_role"), saved.get("data_role")),
                    "direction": "second minus first", "request_sha256": saved.get("request_sha256"),
                    "response_metrics": deepcopy(saved.get("metrics")), "response_scope": saved.get("scope"),
                    "response_n_pairs": saved.get("n_pairs"), "response_max_rmse": saved.get("max_rmse")})
            tables.append(point_table)
        view["sections"].append({"id": "response_answers", "title": "指定した入力変化への答え", "tables": tables})
        for section in view["sections"]:
            if section["id"] == "observation_summary":
                for table in section["tables"]:
                    table["role"] = "evidence"
            elif section["id"] == "observation_audit":
                section["title"] = "固定式の絶対水準の観測監査（指定ペアの応答差とは別）"
    tables = []
    pair_columns = [("left", "左の式"), ("right", "右の式"), ("partition", "観測区画"),
        ("history_display", "観測の履歴・使用"), ("history", "保存された履歴区分"), ("history_scope", "履歴の根拠と範囲"),
        ("role", "この比較の役割"), ("scope", "比較範囲"), ("subset", "対象条件"),
        ("condition_summary", "比較した観測の使用・履歴・集約条件"),
        ("risk_summary", "実際の集約対象と重み"), ("risk", "保存されたrisk"),
        ("source_sha256", "元比較・監査の指紋"), ("comparison_scope", "比較対象の固定方法"), ("n_rows", "全行数"),
        ("n_prediction_valid", "両予測が有効な行"), ("n_difference_valid", "差が有効な行"),
        ("prediction_rms_difference", "予測差のRMS"), ("maximum_prediction_difference", "最大の予測差"),
        ("target_unit", "予測差の単位"), ("paired_mse_difference", "左MSE−右MSE"),
        ("paired_mse_difference_unit", "MSE差の単位"), ("paired_mse_difference_reason", "誤差比較の理由"),
        ("frozen_state_check_display", "保存AST・係数・適用schemaの照合"),
        ("mathematics_display", "明示数学要求への回答と対象範囲"),
        ("execution_probe_difference", "共有probeでの有限実行の相違（作業座標）"),
        ("execution_probe_public_inputs", "共有probeの公開入力"),
        ("execution_probe_public_approximation", "共有probeの近似公開座標"),
        ("execution_probe_public_units", "共有probeの公開単位"),
        ("execution_probe_conversion_reason", "公開入力への変換結果の理由"), ("reason", "理由")]
    audit_partition = (view.get("audit") or {}).get("partition")
    for name, rows, title in (("pair_metrics", view.get("pairs", []), "Selection：選択・比較に使用した観測での二式比較"),
        ("audit_pair_metrics", (view.get("audit") or {}).get("pairs", []),
         str(audit_partition or "監査区画未保存") + "：固定式の観測監査での二式比較")):
        if rows:
            projected = []
            for saved in rows:
                answers = [_equality_row(entry) for entry in saved.get("mathematics", [])]
                mathematics = []
                for index, answer in enumerate(answers, 1):
                    domain = answer.get("comparison_domain") or {}
                    scope = ("公開入力域 " + str(domain["public_domain"]) + "; 単位 " + str(domain.get("input_units")) if domain else
                             (answer.get("equality_evidence") or {}).get("domain_scope") or answer.get("scope") or "元の数学要求を参照")
                    mathematics.append(str(index) + ": 共通実定義域の値: " + str(answer.get("equality_status_display") or "回答未確定") + " / "
                        + str(answer.get("coefficient_scope_display") or "係数scope未保存") + " / " + str(scope)
                        + (" / 指定D全域の代替: " + str(answer.get("whole_domain_substitution_display")) if domain else "")
                        + (" / " + answer["finite_tolerance_display"] if answer["finite_tolerance_display"] else ""))
                equal = saved.get("frozen_state_equal")
                frozen = {True: "保存状態が一致", False: "保存状態が異なる", None: "対象外"}[equal]
                projected.append({**deepcopy(saved), "frozen_state_check_display": frozen,
                    "mathematics_display": "\n".join(mathematics) if mathematics else "明示した数学要求の保存回答なし"})
            tables.append(_readout_table(name, title, pair_columns, projected,
                role="evidence" if view.get("purpose") == "response_comparison" else "answer",
                primary_columns=["left", "right", "prediction_rms_difference", "target_unit",
                    "paired_mse_difference", "paired_mse_difference_unit", "n_rows", "n_difference_valid", "reason"],
                scope="差の向きは左−右。保存した同じ観測・risk・maskに限る記述です。未知データでの優位や機構の証明ではありません。"))
    mathematics = [_equality_row({"pair_left": pair["left"], "pair_right": pair["right"], **deepcopy(entry)})
                   for pair in view.get("pairs", []) for entry in pair.get("mathematics", [])]
    if mathematics:
        tables.append(_readout_table("math_pair", "同じ対象へ結び付けた数学比較への答え",
            [("left", "数学比較の左の式"), ("right", "数学比較の右の式"), ("coefficient_scope_display", "係数の比較範囲"),
             ("equality_status_display", "共通実定義域での値の等しさ"), ("mathematical_equality", "保存した真偽（未確定は空欄）"),
             ("whole_domain_substitution_display", "指定D全域での代替可否"), ("comparison_domain", "指定した比較領域D"),
             ("whole_domain_definition", "D全域で両式が定義される根拠"), ("whole_domain_substitution", "全域代替の保存根拠"),
             ("same_bound_domain_conditions", "元の定義域条件も同じか"), ("domain_equivalence", "領域比較の範囲"),
             ("reason", "理由"), ("orientation", "観測比較の向きとの対応"), ("pair_left", "観測比較の左"),
             ("pair_right", "観測比較の右"), ("equality_evidence", "数学的根拠・反例"),
             ("family_equivalence", "同じ係数座標での族の対応"), ("finite_tolerance_display", "指定有限点の許容判定"),
             ("finite_tolerance_answers", "許容判定の保存根拠"),
             ("request", "完全な数学要求"), ("source", "元解析への参照")], mathematics,
            primary_columns=["left", "right", "coefficient_scope_display", "equality_status_display",
                *(["whole_domain_substitution_display"] if any(row.get("comparison_domain") for row in mathematics) else []),
                "same_bound_domain_conditions", "reason", "orientation",
                *(["finite_tolerance_display"] if any(row.get("finite_tolerance_display") for row in mathematics) else [])],
            scope="数学ownerの元の向きと条件を保持します。観測での誤差差や有限点の一致へ読み替えず、逆向きの符号を表示側で作りません。"))
    alternatives = deepcopy(view.get("simpler_alternatives", []))
    if alternatives:
        keys = list(dict.fromkeys(key for row in alternatives for key in row))
        tables.append(_readout_table("simpler_alternatives", "代表式より簡潔な保存対案", [(key, key) for key in keys], alternatives,
            primary_columns=[key for key in ("representative_id", "alternative_id", "alternative_formula", "metric", "nodes_saved", "score_increase", "unit") if key in keys],
            scope="固定Selectionでの保存比較です。簡潔さと誤差増加を示し、用途適合や真の機構は認定しません。"))
    if tables:
        view["sections"].append({"id": "pair_answers", "title": "二式は何が違うか", "tables": tables})
    interval = view.get("interval")
    if not interval:
        return
    calibration = {key: deepcopy(value) for key, value in interval.items() if key != "heldout"}
    calibration.update(subject_id=interval.get("candidate_id"), request_item="prediction_interval")
    tables = [_readout_table("calibration_summary", "どの予測区間を何で校正したか",
        [("candidate_id", "対象式"), ("alpha", "指定した未被覆確率α"), ("quantile", "保存した校正分位値"),
         ("unit", "幅の単位"), ("n_calibration_units", "独立な校正単位数"), ("coverage_scope", "名目水準の対象"),
         ("exchangeability", "交換可能性の要求"), ("group_column", "独立単位の列"), ("selection_status", "選択と露出"),
         ("calibration_support", "独立校正の根拠"), ("observation_admission", "観測値の受理条件"), ("limits", "保証の限界")],
        [calibration], primary_columns=["candidate_id", "alpha", "quantile", "unit", "n_calibration_units", "coverage_scope",
                                       "selection_status", "calibration_support", "observation_admission", "limits"],
        scope="校正・採用・独立監査は別の段階です。幅による採用後の名目保証や条件別保証を付け加えません。")]
    heldout = interval.get("heldout")
    if heldout:
        summary = {key: deepcopy(value) for key, value in heldout.items() if key not in {"rows", "subsets", "schema"}}
        summary.update(subject_id=interval.get("candidate_id"), request_item="prediction_interval")
        tables.append(_readout_table("interval_audit_summary", "独立監査で実際に含まれた観測・独立単位",
            [("candidate_id", "対象式"), ("n_rows", "全観測行数"), ("n_valid", "有効行数"),
             ("n_independent_units", "独立単位数"), ("row_coverage", "観測行の被覆率"),
             ("unit_coverage", "独立単位の同時被覆率"), ("mean_width", "保存区間の平均全幅"),
             ("unit", "幅の単位"), ("coverage_scope", "被覆の対象"), ("audit_independence", "独立監査の根拠"),
             ("coverage_reason", "被覆率を確定できない理由"), ("invalid_observation_ids", "観測受理条件を外れた行"),
             ("limits", "成立条件と限界")], [summary],
            primary_columns=["n_rows", "n_valid", "n_independent_units", "row_coverage", "unit_coverage", "mean_width", "unit",
                             "coverage_scope", "audit_independence", "coverage_reason", "limits"],
            scope="行と独立単位では分母が違います。監査の履歴・独立性は保存した条件を参照し、未使用データと推測しません。"))
        if heldout.get("rows"):
            saved = heldout["rows"]
            count = heldout["n_rows"]
            columns = ("sample_id", "group", "observed_source", "observed", "prediction", "lower", "upper", "valid", "covered",
                       "observation_valid", "observation_invalid_reason", "prediction_invalid_reason")
            if any(len(saved[key]) != count for key in columns) or any(len(values) != count for values in saved["inputs"].values()):
                raise ValueError("Saved interval audit columns differ from the declared observation count")
            rows = [{**{key: deepcopy(saved[key][index]) for key in columns},
                     "subject_id": interval.get("candidate_id"), "request_item": "prediction_interval",
                     "inputs": {column: deepcopy(values[index]) for column, values in saved["inputs"].items()},
                     **{key: deepcopy(saved[key]) for key in ("input_units", "observed_source_unit", "unit", "coordinates")}}
                    for index in range(count)]
            keys = list(dict.fromkeys(key for row in rows for key in row))
            table = _readout_table("interval_audit_points", "監査した全観測点・区間・有効性", [(key, key) for key in keys], rows)
            table["role"] = "evidence"
            schema = heldout.get("schema") or {}
            public = public_unit(schema, schema["target"]) if schema.get("target") else None
            target_coordinate = (schema.get("unit_coordinates") or {}).get("columns", {}).get(schema.get("target", {}).get("column"), {})
            plot_rows = []
            for row in rows:
                displayed = {key: _public_number(row[key], schema) if public is not None else row[key]
                             for key in ("observed", "prediction", "lower", "upper")}
                if public is not None and target_coordinate.get("scale", 1) < 0:
                    displayed["lower"], displayed["upper"] = displayed["upper"], displayed["lower"]
                plot_rows.append({**row, "plot_observed": displayed["observed"], "plot_prediction": displayed["prediction"],
                    "y_lower": displayed["lower"], "y_upper": displayed["upper"], "plot_unit": public or saved.get("unit"),
                    "display_coordinates": "public target" if public else "saved working target",
                    "display_conversion_reason": "公開単位変換で表現できない保存値あり" if public is not None and any(
                        row[key] is not None and displayed[key] is None for key in displayed) else None})
            unit = str(public or saved.get("unit") or "単位未確認")
            context, interval_summary = _prediction_interval_context(interval)
            table["plots"] = [{"kind": "observed_prediction", "title": "保存監査で予測区間は観測を含むか",
                "x": "plot_observed", "y": "plot_prediction", "series": "subject_id", "reference": "identity", "answer": True,
                "x_label": "監査の観測値（" + ("公開単位" if public else "保存計算座標") + "） [" + unit + "]",
                "y_label": "予測と予測区間（" + ("公開単位" if public else "保存計算座標") + "） [" + unit + "]",
                "rows": plot_rows,
                "evaluation_quantity": "prediction_interval_audit", "partition": "保存被覆監査", "interval_context": context,
                "interval_summary_label": interval_summary}]
            tables.append(table)
    view["sections"].append({"id": "prediction_interval", "title": "予測区間の校正と監査への答え", "tables": tables})



def _request_condition_summary(question, method):
    """Short wording for saved enums, without assuming missing scientific facts."""
    noise = question.get("observation_model") or {}
    labels = []
    if noise.get("data_role") == "train":
        labels.append("Train観測")
    conditioning = {"fixed_observed_X": "入力xは観測値を固定",
                    "fixed_latent_design_profiled": "潜在入力を固定設計として同時推定"}
    if noise.get("conditioning") in conditioning:
        labels.append(conditioning[noise["conditioning"]])
    if noise.get("independent_unit") == "row":
        labels.append("行ごとに独立")

    def sigma(key, dimensions, angle, cycle, label):
        if noise.get(key) is None:
            return
        unit = None
        if noise.get(dimensions) is not None and noise.get(angle) is not None and noise.get(cycle) is not None:
            try:
                unit = coherent_unit_label(Unit(noise[dimensions], angle=Fraction(noise[angle]),
                                               cycle=Fraction(noise[cycle]), role="difference"))
            except (TypeError, ValueError, ZeroDivisionError):
                pass
        labels.append(label + "=" + str(noise[key]) + " [" + (unit or "単位未確認") + "]")

    family = noise.get("family")
    if family == "iid_gaussian_known_sigma":
        labels.append("正規誤差")
        sigma("sigma_canonical", "dimensions", "angle", "cycle", "既知σ")
    elif family == "linear_deming_known_sigma":
        labels.append("入力・出力の正規測定誤差")
        sigma("sigma_x_canonical", "input_dimensions", "input_angle", "input_cycle", "入力" + str(noise.get("feature")) + "の既知σ")
        sigma("sigma_y_canonical", "target_dimensions", "target_angle", "target_cycle", "出力の既知σ")
    elif family == "gaussian_eiv":
        labels.append("入力・出力の同時正規測定誤差")
        covariance = {"known": "共分散は既知", "replicates": "共分散は反復測定から推定"}
        if noise.get("covariance_kind") in covariance:
            labels.append(covariance[noise["covariance_kind"]])
    elif family:
        labels.append("保存した観測モデル: " + str(family))
    confidence = question.get("confidence_level")
    if _finite(confidence):
        labels.append(f"要求した条件付き信頼水準 {confidence * 100:g}%")
    extent = (question.get("scope") or {}).get("extent")
    if extent in {"local_numerical", "full_parameter_domain"}:
        labels.append("要求範囲: " + {"local_numerical": "局所の数値解", "full_parameter_domain": "宣言した全係数域"}[extent])
    meaning = (question.get("scope") or {}).get("meaning")
    if meaning:
        labels.append("推論の意味・限界: " + str(meaning))
    assumptions = question.get("assumptions")
    if assumptions:
        labels.append({"Independent Gaussian rows, fixed replicate sites/error groups, plug-in latent design; local, no finite-sample guarantee":
                        "独立な正規測定を再生成・反復測定点/誤差群とplug-in潜在設計を固定・局所/有限標本保証なし"}.get(assumptions, assumptions)
                       if isinstance(assumptions, str) else json.dumps(assumptions, ensure_ascii=False))
    if question.get("meaning"):
        labels.append({"Both tails from all scheduled raw-replicate refits; covariance re-estimated each time; no finite-sample or full-domain guarantee":
                        "固定構造で各反復の係数・潜在量・共分散を再推定・全予定反復の百分位端点・全域保証なし"}.get(question["meaning"], question["meaning"])
                       if isinstance(question["meaning"], str) else json.dumps(question["meaning"], ensure_ascii=False))
    if method in {"profile", "bootstrap"}:
        labels.append({"profile": "尤度profile", "bootstrap": "再生成・再fitによる反復"}[method])
    return " / ".join(labels)


def _request_condition_tables(entry):
    request = entry["request"]
    options = request.get("options", {}) if request.get("kind") == "formula" else request
    quantities, questions = options.get("quantities", {}), options.get("questions", {})
    rows = []
    for question_id, question in questions.items():
        quantity_id = question.get("quantity")
        quantity = quantities.get(quantity_id, {})
        rows.append({"question_id": question_id, "quantity_id": quantity_id,
            "quantity_name": quantity.get("label") or quantity_id,
            "definition": quantity.get("definition"), "definitions": quantity.get("definitions"),
            "definition_display": _quantity_row(quantity).get("definition_display"), "unit": quantity.get("unit"),
            "quantity_kind": quantity.get("quantity_kind"),
            "confidence_level": question.get("confidence_level"), "observation_model": question.get("observation_model"),
            "scope": question.get("scope"), "method": request.get("method"), "request": question,
            "condition_summary": _request_condition_summary(question, request.get("method"))})
    covered = {row["quantity_id"] for row in rows}
    for quantity_id, quantity in quantities.items():
        if quantity_id not in covered:
            rows.append({"quantity_id": quantity_id, "quantity_name": quantity.get("label") or quantity_id,
                "definition": quantity.get("definition"), "definitions": quantity.get("definitions"),
                "definition_display": _quantity_row(quantity).get("definition_display"), "unit": quantity.get("unit"),
                "coordinate_role": quantity.get("coordinate_role"), "quantity_kind": quantity.get("quantity_kind")})
    expanded = []
    for row in rows:
        if row.get("definitions"):
            for subject, definition in row["definitions"].items():
                expanded.append({**row, "subject_id": subject, "definition": definition,
                    "definition_display": _quantity_row({"definition": definition}).get("definition_display")})
        else:
            expanded.append(row)
    rows = expanded
    if not rows:
        rows = [{"kind": request.get("kind"), "method": request.get("method"),
                 "source_id": request.get("source_id"), "request": request}]
    columns = [("subject_id", "対象式"), ("question_id", "区間要求"), ("quantity_id", "数量ID"), ("quantity_name", "数量名"),
        ("definition_display", "数量の定義"), ("unit", "単位"), ("quantity_kind", "数量種別"), ("confidence_level", "信頼水準 [0–1]"),
        ("condition_summary", "観測モデル・条件付き推論の要求"),
        ("observation_model", "観測・測定モデル"), ("scope", "推論が答える範囲"), ("method", "要求した方法"),
        ("source_id", "元の対象式"), ("request", "完全な要求")]
    used = {key for row in rows for key, value in row.items() if value is not None}
    columns = [(key, label) for key, label in columns if key in used]
    return [_readout_table("request_" + entry["id"][:16], "この回答の数量・要求条件", columns, rows,
        role="condition",
        primary_columns=[key for key in ("subject_id", "question_id", "quantity_name", "definition_display", "unit", "condition_summary", "method") if key in used],
        scope="元の保存要求です。同じ数量IDや同じ水準だけで異なる観測モデル・scopeの結果を同一視しません。")]


def _comparison_structure(view, cards):
    """Pivot already saved public AST syntax for the fixed comparison subjects."""
    ids = view.get("comparison_subject_ids", [])
    if len(ids) < 2:
        return None
    by_id = {}
    for identifier in ids:
        sources = [source for source in cards[identifier].get("interpretations", [])
                   if source.get("public_structure") is not None]
        if sources:
            entries = [source["public_structure"] for source in sources]
            by_id[identifier] = entries[0] if all(entry == entries[0] for entry in entries) else {
                "status": "unavailable", "reason": "Saved syntax summaries differ for this equation state"}
            by_id[identifier] = {**by_id[identifier],
                "analysis_sources": [source["analysis_sha256"] for source in sources if source.get("analysis_sha256")]}
    if not by_id:
        return None
    columns = [("syntax_kind", "Syntax"), ("feature", "Feature")]
    columns += [(f"equation_{i}", cards[identifier].get("label") or identifier) for i, identifier in enumerate(ids, 1)]
    rows = []
    parts = ("inputs", "operators")
    features = {(kind, name) for source in by_id.values() for component in source.get("components", [])
                for subtree in [component, *component["guards"]] for kind in parts for name in subtree[kind]}
    for kind, name in [("status", "Saved assessment"), *sorted(features)]:
        row = {"syntax_kind": kind, "feature": name, "subject_ids": ids, "cells": {}}
        for index, identifier in enumerate(ids, 1):
            saved = by_id.get(identifier) or {"status": "not_evaluated"}
            status = saved["status"]
            cell = {key: saved[key] for key in ("status", "reason", "analysis_sources") if key in saved}
            if kind == "status" or status != "ok":
                summary = {"ok": "Available", "unavailable": "Unavailable", "not_evaluated": "Not evaluated"}[status]
            else:
                values, guards = [], []
                for component in saved["components"]:
                    component_index = component["equation_index"] + 1
                    if name in component[kind]:
                        values.append(component_index)
                    for j, guard in enumerate(component["guards"], 1):
                        if name in guard[kind]:
                            guards.append({"component": component_index, "guard": j, "relation": guard["relation"]})
                cell.update(value_components=values, guards=guards)
                summary = " · ".join(part for part in ("Value" if values else "", "Guard" if guards else "") if part)
                summary = summary or "Absent"
            row[f"equation_{index}"] = summary
            row["cells"][identifier] = cell
        rows.append(row)
    return _readout_table("comparison_structure", "Frozen public-input expression structure", columns + [("cells", "Saved evidence")],
        rows, primary_columns=[key for key, _ in columns], role="evidence",
        scope="Value and guard syntax of the saved target prediction components. Absence requires a saved assessment. Component and guard ordinals are one-based.")


def _consistency_table(view, evidence):
    ids = view.get("comparison_subject_ids", [])
    if len(ids) < 2:
        return None
    checks = defaultdict(dict)
    for source in ("constraints", "response_checks", "domain_intervals"):
        for row in evidence[source]:
            identifier = row.get("subject_id")
            if identifier not in ids or row.get("status") == "not_evaluated":
                continue
            if source == "constraints" and (row.get("name") != "units" or row.get("required") is not True):
                continue
            label = "Rational domain" if source == "domain_intervals" else (row.get("name") or "Response check").replace("_", " ")
            if source == "response_checks" and row.get("point_origin"):
                label += " · " + str(row["point_origin"]).replace("_", " ")
            condition = {key: row[key] for key in ("point_origin", "points", "direction", "order", "sign", "step",
                "tolerance", "path_unit", "response_bounds", "request", "bounds_scope", "response_enforcement",
                "required") if key in row}
            identity = (source, label, value_digest(condition))
            status = row["status"]
            if source == "domain_intervals":
                shown = {"safe": "Proved", "unsafe": "Violation"}.get(status, "Unresolved")
            elif status == "pass":
                shown = "Finite check" if source == "response_checks" else "Verified"
            elif status == "fail":
                if row.get("n_invalid"):
                    shown = "Invalid rows"
                elif row.get("response_enforcement") == "soft" and row.get("required") is False:
                    shown = "Soft violation"
                else:
                    shown = "Violation"
            else:
                shown = "Unresolved"
            cell = {"assessment": shown, "condition": condition, "source_table": source, "evidence": row}
            checks[identity].setdefault(identifier, []).append(cell)
    rows = []
    for index, ((source, label, _), grid) in enumerate(checks.items(), 1):
        for identifier in ids:
            cells = grid.get(identifier, [])
            states = {cell["assessment"] for cell in cells}
            status = next(iter(states)) if len(states) == 1 else "Unresolved" if cells else "Not evaluated"
            rows.append({"subject_id": identifier, "subject_ids": ids, "check": index, "label": label, "status": status,
                         "source_table": source, "assessments": cells})
    return _readout_table("physical_consistency", "指定した制約と成立域の確認", [("subject_id", "対象式"), ("label", "要求"),
        ("status", "確認の強さ・状態"), ("assessments", "条件と元の証拠")], rows, role="evidence", detail="physical_consistency",
        scope="要求の条件ごとの確認。有限点での確認と全域の証明を区別する。") if rows else None


def _project_subject_evidence(view):
    """Ordinary tables for conditions and stored evidence previously isolated in cards."""
    groups = {name: [] for name in ("constraints", "domain_conditions", "domain_intervals", "observation_pair_points",
                                    "audit_pair_points", "pair_subset_metrics", "interpretation_summary", "interpretation_terms",
                                    "interpretation_term_reconstruction", "declared_slice_points", "input_reference_distance",
                                    "subject_inputs", "training_ranges", "subject_structure", "response_checks",
                                    "path_rate_points", "path_pair_points", "surface_pair_points")}

    def term_rows(saved, common, input_evidence):
        terms = saved.get("terms", [])
        input_evidence = input_evidence or {}
        points = input_evidence.get("source_points")
        columns = input_evidence.get("source_columns", input_evidence.get("columns"))
        units = input_evidence.get("input_units")
        sample_ids = input_evidence.get("sample_ids")
        if sample_ids is None and terms:
            sample_ids = terms[0].get("sample_ids")

        def point_rows(values):
            if sample_ids is not None:
                _aligned(values, sample_ids)
            if points is not None:
                _aligned(values, points)
                if columns is None:
                    raise ValueError("Saved term input points need named public input columns")
            return [
                {**({"sample_id": sample_ids[index]} if sample_ids is not None else {}),
                 **({"inputs": dict(zip(columns, points[index], strict=True)), "input_units": units,
                     "input_coordinates": "public source inputs"} if points is not None else {})}
                for index in range(len(values))
            ]

        for term_index, term in enumerate(terms):
            vectors = {"values": "value", "sample_ids": "sample_id", "relative_values": "relative_value",
                       **{key: key for key in ("input_valid", "operand_valid", "whole_prediction_valid", "comparison_valid",
                                               "relative_valid", "relative_comparison_valid")}}
            values = term.get("values", [])
            for key in vectors.keys() & term.keys():
                _aligned(values, term[key])
            if sample_ids is not None and "sample_ids" in term and term["sample_ids"] != sample_ids:
                raise ValueError("Saved term sample IDs differ from its public input evidence")
            metadata = {key: deepcopy(value) for key, value in term.items() if key not in vectors}
            for index, point in enumerate(point_rows(values)):
                groups["interpretation_terms"].append({**common, "term_index": term_index, "point_index": index, **metadata, **point,
                    **{column: deepcopy(term[key][index]) for key, column in vectors.items() if key in term}})
            if not values:
                groups["interpretation_terms"].append({**common, "term_index": term_index, "point_index": None, **deepcopy(term)})
        check = saved.get("term_sum_check")
        if check is not None:
            vector_keys = ("residual", "valid", "relative_residual", "relative_valid")
            metadata = {key: deepcopy(value) for key, value in check.items() if key not in vector_keys}
            residuals = check.get("residual", [])
            for key in vector_keys:
                if key in check:
                    _aligned(residuals, check[key])
            for index, point in enumerate(point_rows(residuals)):
                groups["interpretation_term_reconstruction"].append({**common, **metadata, **point, "point_index": index,
                    **{key: check[key][index] for key in vector_keys if key in check}})
            if not residuals:
                groups["interpretation_term_reconstruction"].append({**common, **deepcopy(check)})

    cards = {card["id"]: card for card in view["candidates"]}
    for identifier, card in cards.items():
        groups["response_checks"].extend({"subject_id": identifier, **deepcopy(row)} for row in card.get("response_evaluation", []))
        for index, check in enumerate(card.get("checks", [])):
            admission = card.get("domain_certificate") or {}
            proof_status = (admission.get("proof") or {}).get("status")
            groups["constraints"].append({"subject_id": identifier, "check_index": index, "evidence": deepcopy(check), **deepcopy(check),
                "native_domain_status": proof_status if isinstance(proof_status, str) else None,
                "native_domain_evidence": deepcopy(admission),
                "constraint_application": deepcopy(card.get("constraint_application"))})
        from .equation_output import template_rows
        groups["subject_structure"].extend({"subject_id": identifier, **row} for row in template_rows(card.get("template")))
        for analysis in card.get("interpretations", []):
            common = {"subject_id": identifier, "method": card.get("method"), "analysis_sha256": analysis.get("analysis_sha256"),
                      "analysis_path": analysis.get("analysis_path")}
            groups["interpretation_summary"].append({**common, **{key: deepcopy(analysis.get(key)) for key in
                ("structure", "reference", "reference_input_units", "decomposition_scope", "outcome", "reason")}})
            term_rows(analysis, common, analysis.get("term_inputs"))
            for path_index, path in enumerate(analysis.get("paths", [])):
                path_common = {**common, "path_id": path.get("id"), "path_index": path_index, "path_identity": path.get("path_identity")}
                groups["interpretation_summary"].append({**path_common, **{key: deepcopy(path.get(key)) for key in
                    ("at", "direction", "path_unit", "input_units", "steps", "decomposition_scope", "scope")}})
                term_rows(path, path_common, path)
                rates = [(kind, path.get(kind) or {}) for kind in ("derivative", "secants", "local_exponent")]
                rates.extend(("analytic_partial", derivative) for derivative in path.get("analytic_derivatives", []))
                for kind, saved in rates:
                    values = saved.get("values", [])
                    vectors = {key: saved[key] for key in ("valid", "invalid_reason", "left_index", "right_index",
                        "step_widths", "stencil_valid", "numerical_error") if key in saved}
                    for vector in vectors.values():
                        _aligned(values, vector)
                    steps = path.get("steps", [])
                    for index, value in enumerate(values):
                        row = {**path_common, "quantity": kind, "point_index": index, "value": value,
                            "unit": saved.get("unit"), "path_unit": path.get("path_unit"),
                            "at": path.get("at"), "direction": path.get("direction"), "input_units": path.get("input_units"),
                            "horizontal_scale": path.get("horizontal_scale"),
                            "train_ranges": (path.get("reference_geometry") or {}).get("ranges", []),
                            "scope": saved.get("scope") or saved.get("meaning"),
                            **{key: deepcopy(saved[key]) for key in ("method", "calculation", "derivative_step") if key in saved},
                            **{key: vector[index] for key, vector in vectors.items()}}
                        if steps:
                            if kind in {"derivative", "local_exponent", "analytic_partial"}:
                                row["step"] = steps[index]
                            elif "left_index" in row and "right_index" in row:
                                row.update(left_step=steps[row["left_index"]], right_step=steps[row["right_index"]])
                        if kind in {"local_exponent", "analytic_partial"}:
                            row.update({key: deepcopy(saved[key]) for key in
                                ("input", "input_origin", "output_origin", "input_unit", "output_unit", "definition", "expression_latex") if key in saved})
                            row["point"] = dict(zip(path["source_columns"], path["source_points"][index], strict=True))
                        if kind == "analytic_partial":
                            row.update(derivative_columns=saved["columns"], derivative_order=saved["order"],
                                       expression_latex=saved.get("expression_latex"))
                        groups["path_rate_points"].append(row)
            for condition in analysis.get("conditions", []):
                row = {**common, **deepcopy(condition)}
                for partition, sample in condition.get("sample", {}).items():
                    row.update({partition + "_" + key: value for key, value in sample.items() if key != "nearest_boundary"})
                    row.update({partition + "_nearest_boundary_" + key: value for key, value in (sample.get("nearest_boundary") or {}).items()})
                groups["domain_conditions"].append(row)
            groups["domain_intervals"].extend({**deepcopy(value), "proof_method": value.get("method"), **common}
                                               for value in analysis.get("rational_interval", []))
        record = card.get("record") or {}
        schema = record.get("applicable_schema") or record.get("schema") or card.get("applicable_schema") or view.get("context") or {}
        residual_input = (record.get("kind", card.get("kind")) == "implicit" and
            ((record.get("execution_view") or {}).get("name") == "residual" or record.get("predictor") is None))
        native_only = record.get("kind", card.get("kind")) == "native_result"
        inputs = [(variable, "保存した元problem入力（実行物なし）" if native_only else "関係Rの入力" if residual_input else "target予測の入力")
                  for variable in (input_variables(schema) if "variables" in schema else [])]
        if residual_input and schema.get("target"):
            inputs.append((schema["target"], "観測target（残差R評価に必要・X-only予測の入力ではない）"))
        from .coordinates import declared_axis_domains

        domains = declared_axis_domains(schema) if inputs else {}
        for index, (variable, input_role) in enumerate(inputs):
            coordinate = (schema.get("unit_coordinates") or {}).get("columns", {}).get(variable["column"], {})
            groups["subject_inputs"].append({"subject_id": identifier, "order": index + 1, "column": variable["column"],
                "input_role": input_role,
                **({"input_definition_scope": "元problemの公開入力定義です。拒否されたnative記述子のworking入力とは別で、予測の実行仕様ではありません。"} if native_only else {}),
                "public_unit": public_unit(schema, variable), **domains[variable["column"]],
                "working_unit": variable.get("unit"),
                "coordinate_scale": coordinate.get("scale", 1), "coordinate_offset": coordinate.get("offset", 0),
                "execution_view": card.get("execution_view"), "eligibility": card.get("eligible"),
                "operational_adoption": ((view.get("decision") or {}).get("status") if (view.get("decision") or {}).get("selected_id") == identifier else None),
                "joint_domain": (schema.get("input_geometry") or {}).get("domain") if variable is not schema.get("target") else None,
                "source_domain_declarations": ((schema.get("input_geometry") or {}).get("declared_domains")
                                               if variable is not schema.get("target") else schema.get("declared_target_domains"))})
        ranges = schema.get("feature_ranges") or []
        for index, (variable, bounds) in enumerate(zip(schema.get("variables", []), ranges, strict=False)):
            groups["training_ranges"].append({"subject_id": identifier, "column": variable["column"], "order": index + 1,
                "working_unit": variable.get("unit"), "working_train_range": deepcopy(bounds),
                "meaning": "保存した各列の学習範囲。joint支持・誤差保証・安全域ではありません。"})
    distances = {}
    for evidence in (view.get("selection_input_distance"), (view.get("audit") or {}).get("input_distance")):
        if evidence:
            for row in evidence.get("rows", []):
                saved = {"partition": evidence["partition"], **deepcopy(row),
                    "geometry_scope": {key: value for key, value in evidence.items() if key != "rows"}}
                groups["input_reference_distance"].append(saved)
                distances[evidence["partition"], row["sample_id"]] = saved
    evidence = view.get("selection_pair_evidence") or {}
    for pair in evidence.get("pairs", []):
        left, right = cards[pair["left"]], cards[pair["right"]]
        lp, rp = left.get("prediction_scatter") or {}, right.get("prediction_scatter") or {}
        for index, sample in enumerate(evidence["sample_id"]):
            row = {"left": pair["left"], "right": pair["right"], "sample_id": sample, "group": evidence["group"][index],
                "observed": evidence["observed"][index], "left_minus_right": pair["difference"][index], "unit": view.get("unit"),
                "inputs": {key: values[index] for key, values in evidence.get("inputs", {}).items()},
                "input_units": evidence.get("input_units", {}),
                **{key: pair[key][index] for key in ("joint_prediction_valid", "working_difference_valid", "difference_valid", "squared_error_difference", "working_squared_error_difference_valid", "squared_error_difference_valid")},
                "left_prediction": (lp.get("predicted") or [None] * len(evidence["sample_id"]))[index],
                "right_prediction": (rp.get("predicted") or [None] * len(evidence["sample_id"]))[index],
                "squared_error_difference_unit": str(view.get("unit")) + "^2"}
            row.update({key: value for key, value in distances.get(("Selection", str(sample)), {}).items() if key not in {"sample_id", "group"}})
            groups["observation_pair_points"].append(row)
    audit = view.get("audit") or {}
    evidence = audit.get("pair_evidence") or {}
    partition = audit.get("partition") or ("External" if audit.get("external_observations") else "Final")
    for pair in evidence.get("pairs", []):
        for index, sample in enumerate(evidence["sample_id"]):
            row = {"partition": partition, "point_index": index, "left": pair["left"], "right": pair["right"],
                "sample_id": sample, "observed": evidence["observed"][index], "unit": view.get("unit"),
                "left_minus_right": pair["difference"][index], "squared_error_difference_unit":
                    "(" + view["unit"] + ")^2" if view.get("unit") is not None else None,
                **{key: pair[key][index] for key in ("joint_prediction_valid", "working_difference_valid", "difference_valid",
                    "squared_error_difference", "working_squared_error_difference_valid", "squared_error_difference_valid")},
                "inputs": {key: values[index] for key, values in evidence.get("inputs", {}).items()},
                "input_units": evidence.get("input_units", {}),
                "regions": [name for name, values in evidence.get("regions", {}).items() if values[index]],
                **{key: evidence[key][index] for key in ("group", "strata", "train_range") if key in evidence},
                "history": (audit.get("external_observations") or {}).get("history", audit.get("history")),
                "source": (audit.get("external_observations") or {}).get("source", audit.get("source")),
                "audit_sha256": audit.get("audit_sha256")}
            distance = distances.get((partition, str(sample)), {})
            row.update({"input_distance_" + key if key in {"status", "reason"} else key: value
                for key, value in distance.items() if key not in {"partition", "sample_id", "group"}})
            groups["audit_pair_points"].append(row)
    for role, pairs, fields in (("Selection", view.get("pairs", []), ("selection_groups", "selection_segments")),
                               (partition, audit.get("pairs", []), ("groups", "segments"))):
        for pair in pairs:
            for field in fields:
                for subset in pair.get(field, []):
                    groups["pair_subset_metrics"].append({**deepcopy(subset),
                        **{key: deepcopy(pair[key]) for key in ("history", "history_display", "history_scope", "role", "source_sha256", "comparison_scope") if key in pair},
                        "partition": role,
                        "left": pair["left"], "right": pair["right"],
                        "scope": "group" if field.endswith("groups") else subset.get("kind", subset.get("scope")),
                        "subset": subset.get("group", subset.get("label", subset.get("name", subset.get("subset")))),
                        "unit": view.get("unit")})
    groups["declared_slice_points"] = deepcopy(view.get("slice_pair_rows", []))
    saved_paths = {(card["id"], analysis.get("analysis_sha256"), index): path
        for card in cards.values() for analysis in card.get("interpretations", [])
        for index, path in enumerate(analysis.get("paths", [])) if analysis.get("analysis_sha256")}
    for saved in view.get("analysis_comparisons", []):
        axis = saved.get("axis")
        if axis not in {"path_response_difference", "surface_response_difference"}:
            continue
        path = axis == "path_response_difference"
        conditions = (saved.get("path_conditions") or {}) if path else {
            key: saved.get(key) for key in ("axes", "at", "source_columns", "source_points", "grid_shape",
                                           "input_units", "input_reading_units")}
        if not path:
            conditions["axes"] = [{key: axis[key] for key in ("column", "unit")} for axis in conditions["axes"]]
        coordinates = conditions.get("source_points")
        common = {key: saved[key] for key in ("left", "right", "difference_definition", "meaning", "output_schema_sha256", "analysis_sha256",
            "path_id", "path_identity", "path_binding", "path_unit", "surface_id", "surface_identity",
            "left_sources", "right_sources", "left_source", "right_source") if key in saved}
        answers = [("prediction", {"values": saved["difference"], "valid": saved["valid"], "unit": saved["unit"],
                   "joint_valid": saved["joint_prediction_valid"], "working_valid": saved["working_difference_valid"]})]
        if path:
            answers.extend((key, saved[key + "_difference"]) for key in ("derivative", "secants") if key + "_difference" in saved)
        answers.extend(("analytic_partial", item) for item in saved.get("analytic_differences", []))
        operands = {}
        if path and coordinates is not None:
            for side in ("left", "right"):
                for source in saved.get(side + "_sources", []):
                    record = saved_paths.get((saved[side], source.get("analysis_sha256"), source.get("path_index")))
                    if (record is not None and record.get("id") == source.get("path_id")
                            and record.get("path_identity") == saved.get("path_identity")
                            and record.get("source_points") == coordinates and record.get("steps") == saved["steps"]
                            and record.get("source_columns") == conditions["source_columns"]):
                        _aligned(record["prediction"], record["valid"], saved["steps"])
                        operands[side] = record
                        break
        derivatives = {side: record["derivative"] for side, record in operands.items()} if "derivative_difference" in saved else {}
        for rate in derivatives.values():
            _aligned(rate["values"], rate["valid"], rate["invalid_reason"], saved["steps"])
        for quantity, item in answers:
            _aligned(item["values"], item["valid"], item["joint_valid"])
            point_rows = []
            for index, (value, valid, joint) in enumerate(zip(item["values"], item["valid"], item["joint_valid"], strict=True)):
                row = {**common, "quantity": quantity, "point_index": index, "difference": value, "valid": valid,
                    "joint_valid": joint, "unit": item.get("unit"), "condition": {key: value for key, value in conditions.items()
                        if key not in {"source_points", "steps"}}}
                if coordinates is not None:
                    row["point"] = dict(zip(conditions["source_columns"], coordinates[index], strict=True))
                if not path:
                    row["input_reading"] = dict(zip(conditions["source_columns"], saved["input_readings"][index], strict=True))
                if path:
                    row["step"] = saved["steps"][index]
                if quantity == "prediction":
                    row["working_difference_valid"] = item["working_valid"][index]
                    if "joint_public_prediction_valid" in saved:
                        row["joint_public_prediction_valid"] = saved["joint_public_prediction_valid"][index]
                    for side, record in operands.items():
                        row[side + "_prediction"] = record["prediction"][index]
                        row[side + "_prediction_valid"] = record["valid"][index]
                    if not path and "left_prediction" in saved:
                        row.update({key: saved[key][index] for key in
                            ("left_prediction", "right_prediction", "left_prediction_valid", "right_prediction_valid")})
                else:
                    row["definition"] = item.get("definition")
                    if quantity == "derivative":
                        for side, rate in derivatives.items():
                            row[side + "_derivative"] = rate["values"][index]
                            row[side + "_derivative_valid"] = rate["valid"][index]
                            row[side + "_derivative_reason"] = rate["invalid_reason"][index]
                            row[side + "_derivative_method"] = rate["method"]
                            row[side + "_derivative_step"] = rate["step"]
                    elif quantity == "analytic_partial":
                        row["derivative_columns"] = item["columns"]
                        for side in ("left", "right"):
                            rate = item[side]
                            row[side + "_derivative"] = rate["values"][index]
                            row[side + "_derivative_valid"] = rate["valid"][index]
                            row[side + "_derivative_reason"] = rate["invalid_reason"][index]
                            row[side + "_derivative_definition"] = rate.get("definition")
                point_rows.append(row)
            groups["path_pair_points" if path else "surface_pair_points"].extend(point_rows)
    labels = {"constraints": "制約ごとの保存検査と適用段階", "domain_conditions": "式の成立条件と観測ごとの検査",
        "domain_intervals": "保存した区間上の定義域証拠", "observation_pair_points": "同じ観測点での二式の全保存値",
        "audit_pair_points": "監査の同じ観測点での二式の全保存値", "pair_subset_metrics": "群・条件ごとの保存された二式比較",
        "interpretation_summary": "式の構造・明示基準・経路の対応", "interpretation_terms": "部分式の全保存値と個別mask",
        "interpretation_term_reconstruction": "式全体と加算項の再構成の保存差",
        "declared_slice_points": "明示した断面の全保存値とmask", "input_reference_distance": "入力配置と保存した学習距離",
        "subject_inputs": "保存対象の元problem入力・操作別入力列・単位・宣言域", "training_ranges": "保存した学習範囲（working座標）",
        "subject_structure": "既知外枠・固定項・共有関数・保存した局所式", "response_checks": "応答要求の保存検査と適用範囲",
        "path_rate_points": "指定経路の保存微分・割線・局所指数と有効性", "path_pair_points": "同じ指定経路での二式の差と元解析",
        "surface_pair_points": "同じ指定格子での二式の保存差"}
    tables = []
    for name, rows in groups.items():
        if not rows:
            continue
        keys = list(dict.fromkeys(key for row in rows for key in row))
        table = _readout_table(name, labels[name], [(key, key) for key in keys], rows,
            detail={"declared_slice_points": "declared_slice", "path_pair_points": "path_difference",
                    "surface_pair_points": "surface_difference"}.get(name))
        table["role"] = "evidence" if name not in {"subject_inputs", "training_ranges"} else "inputs"
        if name == "subject_inputs":
            table["primary_columns"] = ["subject_id", "order", "column", "input_role", "public_unit", "declared_public_domain", "eligibility", "operational_adoption"]
            table["scope"] = "input_roleで元problem入力と操作に必要な入力を区別します。native_resultには実行物がなく、拒否native記述子のworking入力定義はnative_export_rejectionsに別保存します。"
        if name == "training_ranges":
            table["scope"] = "working座標の各列の周辺範囲です。元入力のjoint支持・予測精度・運用安全性ではありません。"
        tables.append(table)
    if consistency := _consistency_table(view, groups):
        tables.append(consistency)
    structure = _comparison_structure(view, cards)
    if structure is not None:
        tables.append(structure)
    if tables:
        view["sections"].append({"id": "conditions_and_rows", "title": "対象の条件と完全な保存点", "tables": tables})
