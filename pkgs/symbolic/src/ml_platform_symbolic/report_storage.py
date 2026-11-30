"""A report index and its bounded, content-addressed scientific evidence."""

import gzip
import hashlib
import io
import json
import re
from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

from .report_pages import PAGE_FILE, ReportPages, key, write_pages
from .publication import cached, checkpoint, require_published
from .data import decode_json, read_json, write_json

REPORT_NAME = "metadata/report.json"
MEDIA_NAME = "metadata/output_index.json"
INDEX_NAME = "metadata/publication.json"
EVIDENCE_DIRECTORY = "metadata/evidence/"
REPORT_INDEX_BYTES = 100_000_000
REPORT_BLOCK_BYTES = 4_000_000
INLINE_BYTES = 256_000
OUTPUT_LAYOUT = 22
TABLE_GROUPS = ("sections", "requests")
METHOD_CONTEXT = ("id", "attempt_id", "method", "seed", "conditions", "condition_sha256", "evaluation")
EVIDENCE_GROUPS = ("subjects", "tables", "answers", "figures", "attachments")


def _slot(document, path):
    target = document
    for step in path:
        if ((isinstance(target, dict) and isinstance(step, str) and step in target)
                or (isinstance(target, list) and type(step) is int and 0 <= step < len(target))):
            target = target[step]
        else:
            raise ValueError(f"Saved report evidence path is unavailable: {list(path)}")
    return target


def _catalog_value(record):
    if (not isinstance(record, list) or len(record) != 3 or record[0] not in ("inline", "parts")
            or type(record[2]) is not bool or (record[0] == "parts" and (not isinstance(record[1], list) or not record[1]))):
        raise ValueError("Invalid saved report catalog record")
    return record


def _block_name(sha256):
    return EVIDENCE_DIRECTORY + sha256 + ".bin"


def _evidence_index(document):
    def by_id(items):
        pairs = list(items)
        index = dict(pairs)
        if len(index) != len(pairs):
            raise ValueError("Saved report evidence IDs must be unique within their group")
        return index

    return {
        "subjects": by_id((card["id"], i) for i, card in enumerate(document.get("subjects", []))),
        "tables": by_id((table["id"], [group, i, "tables", j])
              for group in TABLE_GROUPS for i, owner in enumerate(document.get(group, []))
              for j, table in enumerate(owner.get("tables", []))),
        "answers": by_id((item["id"], {"path": [i, j], "title": item["title"], "request_item": item["request_item"]})
                         for i, section in enumerate(document.get("sections", []))
                         for j, item in enumerate(section.get("answer_items", []))),
        "figures": by_id((figure["id"], i)
                         for i, figure in enumerate(document.get("plots", {}).get("figures", []))),
        "attachments": by_id((item["id"], i) for i, item in enumerate(document.get("attachments", []))),
    }


class _EvidenceWriter:
    """Place separately verifiable members into bounded content-addressed files."""

    def __init__(self, directory, file_hashes):
        self.directory = directory
        self.file_hashes = file_hashes
        self.packs = []
        self.buffer = bytearray()
        self.members = {}

    def flush(self):
        if not self.buffer:
            return
        checksum = hashlib.sha256(self.buffer).hexdigest()
        name = _block_name(checksum)
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if cached(path) != checksum:
            path.write_bytes(self.buffer)
            checkpoint(path, checksum)
        self.file_hashes[name] = checksum
        self.packs.append(checksum)
        self.buffer.clear()

    def add(self, content):
        compressed = gzip.compress(content, compresslevel=3, mtime=0)
        stored, encoding = (compressed, "gzip") if len(compressed) < len(content) else (content, "raw")
        checksum = hashlib.sha256(stored).hexdigest()
        if checksum not in self.members:
            if len(self.buffer) + len(stored) > REPORT_BLOCK_BYTES:
                self.flush()
            self.members[checksum] = (len(self.packs), len(self.buffer), len(stored))
            self.buffer.extend(stored)
        pack, offset, length = self.members[checksum]
        return {"pack": pack, "offset": offset, "length": length, "sha256": checksum,
                "encoding": encoding, "bytes": len(content)}


def _write_blocks(writer, value, *, inline_bytes):
    """Encode one logical owner independently, bounding decoded and stored parts."""
    encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    parts, buffer = [], bytearray()
    for token in encoder.iterencode(value):
        data = memoryview(token.encode("utf-8"))
        while data:
            if len(buffer) == REPORT_BLOCK_BYTES:
                parts.append(writer.add(buffer))
                buffer.clear()
            take = min(REPORT_BLOCK_BYTES - len(buffer), len(data))
            buffer.extend(data[:take])
            data = data[take:]
    if parts or len(buffer) >= inline_bytes:
        parts.append(writer.add(buffer))
    return parts


def write_report_document(directory, packed, *, file_hashes=None):
    """Keep table rows and attachments addressable in the canonical projection."""
    document = dict(packed)
    file_hashes = {} if file_hashes is None else file_hashes
    writer = _EvidenceWriter(directory, file_hashes)
    owners = []
    locations = set()
    copied = {()}

    def spill(path, *, inline_bytes=INLINE_BYTES):
        locations.add(path)
        value = _slot(document, path)
        if not isinstance(value, (dict, list, str)) or not (
                parts := _write_blocks(writer, value, inline_bytes=inline_bytes)):
            return
        owner = document
        for i, step in enumerate(path[:-1], 1):
            prefix = path[:i]
            if prefix not in copied:
                owner[step] = owner[step].copy()
                copied.add(prefix)
            owner = owner[step]
        owner[path[-1]] = None
        owners.append({"path": list(path), "parts": parts})

    def spill_rows(path):
        storage = _slot(document, path).get("row_storage")
        if storage is not None:
            for block in range(len(storage["chunks"])):
                spill((*path, "row_storage", "chunks", block), inline_bytes=1)
        spill(path, inline_bytes=1 if path[:2] == ("plots", "figures") else small_owner)

    # Address each independently readable owner. Its metadata page can hold small values inline.
    small_owner = min(INLINE_BYTES, 4096)
    for i in range(len(packed.get("subjects", []))):
        spill(("subjects", i), inline_bytes=small_owner)

    for group in TABLE_GROUPS:
        for i, item in enumerate(packed.get(group, [])):
            for j in range(len(item.get("tables", []))):
                spill_rows((group, i, "tables", j))
            for j in range(len(item.get("answer_items", []))):
                spill((group, i, "answer_items", j), inline_bytes=small_owner)
            for name in item:
                if name not in {"tables", "answer_items"}:
                    spill((group, i, name))
    for name, rows in packed["equation_display"].items():
        for i in range(len(rows)):
            spill(("equation_display", name, i), inline_bytes=small_owner)
    for i in range(len(packed["plots"].get("figures", []))):
        spill_rows(("plots", "figures", i))
    for identifier in packed["plots"].get("models", {}):
        spill(("plots", "models", identifier), inline_bytes=1)
    groups = packed["plots"].get("method_groups", [])
    positions = {group["id"]: i for i, group in enumerate(groups)}
    if len(positions) != len(groups):
        raise ValueError("Saved method groups must have distinct IDs")
    for i, group in enumerate(groups):
        for field, value in group.items():
            if field not in METHOD_CONTEXT and isinstance(value, (dict, list)):
                spill(("plots", "method_groups", i, field), inline_bytes=1)
        spill(("plots", "method_groups", i), inline_bytes=small_owner)
    for field in packed["plots"]:
        if field == "method_groups":
            locations.add(("plots", field))
        elif field not in {"figures", "models"}:
            spill(("plots", field))
    for i, attachment in enumerate(packed.get("attachments", [])):
        if "result" in attachment:
            spill(("attachments", i, "result"), inline_bytes=1)
    for name in ("contexts", "records"):
        for i in range(len(packed.get("hypotheses", {}).get(name, []))):
            spill(("hypotheses", name, i), inline_bytes=small_owner)
    for name in ("sources", "shared_table_values"):
        for i in range(len(packed.get(name, []))):
            spill((name, i), inline_bytes=small_owner)
    addressable = {"subjects", "sections", "requests", "equation_display", "hypotheses", "sources",
                   "shared_table_values", "plots", "attachments"}
    for field in packed:
        if field not in addressable and field not in IDENTITY_FIELDS:
            spill((field,), inline_bytes=small_owner)
        elif field in IDENTITY_FIELDS:
            locations.add((field,))
    writer.flush()
    locations.update(("attachments", i) for i in range(len(packed.get("attachments", []))))
    locations.update(("hypotheses", "context_sha256s", i)
                     for i in range(len(packed.get("hypotheses", {}).get("context_sha256s", []))))
    for owner in owners:
        for part in owner["parts"]:
            part["pack"] = writer.packs[part["pack"]]
    identity = {field: packed[field] for field in IDENTITY_FIELDS if field in packed}
    entries = _catalog_entries(document, owners, locations, _evidence_index(packed))
    entries.update({key("method_group", name): position for name, position in positions.items()})
    for subject, figures in figures_by_subject(packed["plots"]["figures"]).items():
        entries[key("subject_figures", subject)] = figures
    header = {"layout_version": OUTPUT_LAYOUT, "identity": identity, "fields": list(document),
              "pages": write_pages(directory, entries, REPORT_INDEX_BYTES)}
    file_hashes[PAGE_FILE] = header["pages"]["sha256"]
    return write_json(directory / REPORT_NAME, header, indent=None, max_bytes=REPORT_INDEX_BYTES)


IDENTITY_FIELDS = ("schema_version", "storage_version", "study_sha256", "comparison_sha256", "decision_sha256",
                   "artifact_kind", "artifact_source")


def _catalog_entries(document, owners, locations, index):
    """Store each inline value or external location once. Only full reads need the root skeleton."""
    skeleton = deepcopy(document)
    records = {tuple(owner["path"]): ["parts", owner["parts"]] for owner in owners}
    for path in sorted(locations, key=len, reverse=True):
        if path in records:
            continue
        # A small child of an external owner is already encoded inside its parent.
        if any(path[:i] in records and records[path[:i]][0] == "parts" for i in range(1, len(path))):
            continue
        parent = _slot(skeleton, path[:-1])
        records[path] = ["inline", parent[path[-1]]]
        parent[path[-1]] = None
    records[()] = ["inline", skeleton]
    children = _record_children(records)
    entries = {key("value", *path): [kind, value, path in children] for path, (kind, value) in records.items()}
    entries.update({key("children", *path): sorted(paths, key=lambda item: key("", *item))
                    for path, paths in children.items()})
    for group, values in index.items():
        entries[key("ids", group)] = list(values)
        entries.update({key("id", group, identifier): position for identifier, position in values.items()})
    return entries


def _record_children(records):
    children = defaultdict(list)
    for path in records:
        if path:
            parent = path[:-1]
            while parent not in records:
                parent = parent[:-1]
            children[parent].append(path[len(parent):])
    return children


def figure_subjects(figure):
    return list(dict.fromkeys([*figure.get("subject_ids", ()), *figure.get("equation_symbols", {})]))


def figures_by_subject(figures):
    by_subject = defaultdict(list)
    for figure in figures:
        for subject in figure_subjects(figure):
            by_subject[subject].append(figure["id"])
    return dict(by_subject)


class _CatalogGroup(Mapping):
    def __init__(self, pages, group):
        self.pages, self.group = pages, group

    def __getitem__(self, identifier):
        return self.pages.lookup(key("id", self.group, identifier))

    def __iter__(self):
        ids = self.pages.lookup(key("ids", self.group))
        if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids) or len(set(ids)) != len(ids):
            raise ValueError("Invalid saved report catalog IDs")
        return iter(ids)

    def __len__(self):
        return len(self.pages.lookup(key("ids", self.group)))


def report_entry_limit(name):
    if name in {REPORT_NAME, INDEX_NAME, MEDIA_NAME, PAGE_FILE}:
        return REPORT_INDEX_BYTES
    return REPORT_BLOCK_BYTES if name.startswith(EVIDENCE_DIRECTORY) else None


def _entry_path(directory, files, name, limit):
    path = directory / name
    if path.is_symlink() or not path.resolve().is_relative_to(directory) or name not in files or not path.is_file():
        raise ValueError(f"Saved report entry missing or outside publication: {name}")
    if path.stat().st_size > limit:
        raise ValueError(f"Saved report entry exceeds its byte bound: {name}")
    return path


def _read_entry(directory, files, name, limit):
    data = _entry_path(directory, files, name, limit).read_bytes()
    if hashlib.sha256(data).hexdigest() != files[name]:
        raise ValueError(f"Saved report artifact changed: {name}")
    return data


def write_inventory(directory, inventory):
    from .data import digest

    media = write_json(directory / MEDIA_NAME, inventory, max_bytes=REPORT_INDEX_BYTES)
    return write_json(directory / INDEX_NAME, {"layout_version": OUTPUT_LAYOUT,
        "files": {MEDIA_NAME: digest(media), REPORT_NAME: inventory["files"][REPORT_NAME]}})


def _inventory(directory, manifest, *, selective=False):
    path = directory / INDEX_NAME
    if manifest is None:
        _entry_path(directory, {INDEX_NAME: None}, INDEX_NAME, REPORT_INDEX_BYTES)
        root = read_json(path)
    else:
        root = decode_json(_read_entry(directory, {INDEX_NAME: manifest["publication_sha256"]}, INDEX_NAME, REPORT_INDEX_BYTES))
    if (not isinstance(root, dict) or root.get("layout_version") != OUTPUT_LAYOUT
            or not isinstance(root.get("files"), dict) or set(root["files"]) != {MEDIA_NAME, REPORT_NAME}
            or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in root["files"].values())):
        raise ValueError("Saved output index does not identify its current report")
    if selective:
        return root
    media = decode_json(_read_entry(directory, root["files"], MEDIA_NAME, REPORT_INDEX_BYTES))
    if (not isinstance(media, dict) or media.get("layout_version") != OUTPUT_LAYOUT
            or not isinstance(media.get("files"), dict) or media["files"].get(REPORT_NAME) != root["files"][REPORT_NAME]
            or MEDIA_NAME in media["files"] or INDEX_NAME in media["files"]):
        raise ValueError("Saved media index differs from its publication")
    media["files"][MEDIA_NAME] = root["files"][MEDIA_NAME]
    if manifest and any(media["files"].get(k) != v for k, v in manifest["execution_files"].items()):
        raise ValueError("Result execution members differ from the output inventory")
    return media


def _report_inventory(output, *, selective=False):
    output = Path(output)
    directory = (output.parent.parent if output.name == "report.json" and not output.is_dir() else output).resolve()
    require_published(directory)
    manifest_path = directory / "result_manifest.json"
    manifest = None
    if manifest_path.exists() or manifest_path.is_symlink():
        from .portable_results import _read_manifest

        manifest = _read_manifest(directory)
    return directory, _inventory(directory, manifest, selective=selective), manifest


def read_report_document(output, *, path=()):
    """Read the entire packed projection, or seek directly to a logical owner."""
    directory, inventory, manifest = _report_inventory(output, selective=bool(path))
    report = ReportDocument(directory, inventory, manifest, selective=bool(path))
    with report.batch_reads():
        return report.get(tuple(path))


class ReportDocument:
    """Verify the descriptor once and open each referenced evidence owner on demand."""

    def __init__(self, directory, inventory, manifest, *, selective=False):
        self.directory = directory
        self.files = inventory["files"]
        header = decode_json(_read_entry(directory, self.files, REPORT_NAME, REPORT_INDEX_BYTES))
        if not isinstance(header, dict) or header.get("layout_version") != OUTPUT_LAYOUT:
            raise ValueError("Invalid saved report index")
        self.identity = header["identity"]
        self.fields = header["fields"]
        if not isinstance(self.identity, dict) or not isinstance(self.fields, list):
            raise ValueError("Invalid saved report identity")
        if manifest is not None:
            from .portable_results import _verify_report_identity

            _verify_report_identity(self.identity, manifest)
        self.pages = ReportPages(directory, header["pages"], REPORT_INDEX_BYTES, complete=not selective)
        self.selective = selective
        self.loaded = {}
        self._open_range = None
        self.index = {group: _CatalogGroup(self.pages, group) for group in EVIDENCE_GROUPS}
        if selective:
            return
        if self.files.get(PAGE_FILE) != header["pages"]["sha256"]:
            raise ValueError("Invalid saved report index file reference")
        self.members = {}
        for name, checksum in self.files.items():
            if name.startswith(EVIDENCE_DIRECTORY):
                if not isinstance(checksum, str) or _block_name(checksum) != name:
                    raise ValueError("Invalid saved report evidence pack inventory")
                self.members[checksum] = {}
        self._read_catalog()
        del self.pages

    def subject_figures(self, subject):
        if not isinstance(subject, str) or subject not in self.index["subjects"]:
            raise ValueError(f"Unknown saved subject ID: {subject}")
        if self.selective:
            try:
                identifiers = self.pages.lookup(key("subject_figures", subject))
            except KeyError:
                identifiers = []
        else:
            identifiers = self.by_subject.get(subject, [])
        if (not isinstance(identifiers, list) or any(not isinstance(item, str) for item in identifiers)
                or len(set(identifiers)) != len(identifiers)):
            raise ValueError("Invalid saved subject figure catalog")
        return identifiers

    def method_context(self, identifiers):
        positions = []
        for identifier in identifiers:
            try:
                location = (self.pages.lookup(key("method_group", identifier)) if self.selective
                            else self.method_positions[identifier])
            except KeyError as error:
                raise ValueError("Missing saved figure method group") from error
            if type(location) is not int or location < 0:
                raise ValueError("Invalid saved method group location")
            positions.append((location, identifier))
        result = []
        for location, identifier in sorted(positions):
            group = self.get(("plots", "method_groups", location), descendants=False)
            if group["id"] != identifier:
                raise ValueError("Saved method group differs from its index")
            result.append({field: group[field] for field in METHOD_CONTEXT if field in group})
        return result

    def _read_catalog(self):
        records, children, ids = {}, {}, {}
        self.by_subject, self.method_positions = {}, {}
        index = {group: {} for group in EVIDENCE_GROUPS}
        for name, value in self.pages.entries():
            kind, *parts = decode_json(name)
            path = tuple(parts)
            if kind == "value":
                if any(type(step) not in (int, str) or (type(step) is int and step < 0) for step in path):
                    raise ValueError("Invalid saved report evidence owner")
                records[path] = _catalog_value(value)
            elif kind == "method_group" and len(path) == 1:
                self.method_positions[path[0]] = value
            elif kind == "subject_figures" and len(path) == 1:
                self.by_subject[path[0]] = value
            elif kind == "children":
                children[path] = list(map(tuple, value))
            elif kind == "id" and len(parts) == 2 and parts[0] in index:
                index[parts[0]][parts[1]] = value
            elif kind == "ids" and len(parts) == 1 and parts[0] in index:
                ids[parts[0]] = value
            else:
                raise ValueError("Invalid saved report index key")
        if () not in records or records[()][0] != "inline":
            raise ValueError("Missing saved report skeleton")
        expected = _record_children(records)
        if set(children) != set(expected) or any(
                set(children[path]) != set(paths) or len(children[path]) != len(paths) for path, paths in expected.items()):
            raise ValueError("Saved report child index differs from its records")
        self.records, self.children, self.owners = records, children, {}
        for path, (kind, value, has_children) in records.items():
            if has_children != (path in children):
                raise ValueError("Saved report child declaration differs")
            if kind == "inline":
                continue
            if kind != "parts" or not path or not isinstance(value, list) or not value:
                raise ValueError("Invalid saved report catalog record")
            self.owners[path] = value
            for part in value:
                self._validate_part(part)
                pack, offset = part["pack"], part["offset"]
                if self.members[pack].setdefault(offset, part) != part:
                    raise ValueError("Conflicting saved report evidence range")
        for members in self.members.values():
            end = 0
            for offset in sorted(members):
                if offset != end:
                    raise ValueError("Invalid saved report evidence range")
                end += members[offset]["length"]
            if not end:
                raise ValueError("Empty saved report evidence pack")
        for group, items in index.items():
            if group not in ids or set(ids[group]) != set(items) or len(ids[group]) != len(items):
                raise ValueError("Saved report catalog IDs differ")
            index[group] = {identifier: items[identifier] for identifier in ids[group]}
        self.index = index
        skeleton = records[()][1]
        if "method_groups" in skeleton.get("plots", {}):
            count = len(self.get(("plots", "method_groups"), descendants=False))
            if set(self.method_positions.values()) != set(range(count)) or len(self.method_positions) != count:
                raise ValueError("Saved method group index differs from the catalog")
            self.release()
        elif self.method_positions:
            raise ValueError("Unexpected saved method group index")
        if (list(skeleton) != self.fields or self.identity != {
                field: self._resolve((field,), False) for field in IDENTITY_FIELDS if field in skeleton}):
            raise ValueError("Saved report identity differs from its catalog")
        from .report_data import _check_report_storage, _display_rows

        _check_report_storage({**skeleton, **self.identity})
        _display_rows(skeleton.get("equation_display"))

    def _validate_part(self, part):
        if not isinstance(part, dict) or set(part) != {"pack", "offset", "length", "sha256", "bytes", "encoding"}:
            raise ValueError("Invalid saved report evidence block")
        size, encoding, sha = part["bytes"], part["encoding"], part["sha256"]
        pack, offset, length = part["pack"], part["offset"], part["length"]
        if (not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha)
                or type(size) is not int or not 0 < size <= REPORT_BLOCK_BYTES or encoding not in ("raw", "gzip")
                or not isinstance(pack, str) or not re.fullmatch(r"[0-9a-f]{64}", pack)
                or (not self.selective and pack not in self.members)
                or type(offset) is not int or offset < 0 or type(length) is not int or not 0 < length <= size
                or offset + length > REPORT_BLOCK_BYTES or (encoding == "raw" and length != size)):
            raise ValueError("Invalid saved report evidence block")

    @contextmanager
    def batch_reads(self):
        """Reuse up to four verified pack paths while writing successive figures."""
        with self.pages.reading() if self.selective else nullcontext(), ExitStack() as stack:
            streams = {}

            def open_range(name):
                if name not in streams:
                    if len(streams) == 4:
                        stack.close()
                        streams.clear()
                    path = _entry_path(self.directory, {name: None} if self.selective else self.files, name, REPORT_BLOCK_BYTES)
                    streams[name] = stack.enter_context(path.open("rb"))
                return streams[name]

            self._open_range = open_range
            try:
                yield
            finally:
                self._open_range = None

    def _read_part(self, part):
        name = _block_name(part["pack"])
        if self._open_range is None:
            handle = _entry_path(self.directory, {name: None} if self.selective else self.files, name, REPORT_BLOCK_BYTES).open("rb")
        else:
            handle = nullcontext(self._open_range(name))
        with handle as stream:
            stream.seek(part["offset"])
            data = stream.read(part["length"])
        if len(data) != part["length"] or hashlib.sha256(data).hexdigest() != part["sha256"]:
            raise ValueError(f"Saved report artifact changed: {name} at {part['offset']}")
        return data

    def _verified_pack(self, index):
        name = _block_name(index)
        data = _read_entry(self.directory, self.files, name, REPORT_BLOCK_BYTES)
        members = self.members[index]
        if sum(part["length"] for part in members.values()) != len(data):
            raise ValueError("Saved report evidence ranges differ from pack size: " + name)
        for offset, part in members.items():
            if hashlib.sha256(memoryview(data)[offset:offset + part["length"]]).hexdigest() != part["sha256"]:
                raise ValueError("Saved report evidence range checksum differs: " + name)
        return data

    def verify_packs(self):
        for index in self.members:
            self._verified_pack(index)

    def _load_all(self):
        # Scientific parts can be shared. Visit each physical pack once, preserving
        # logical part order even when a large owner crosses pack boundaries.
        consumers = defaultdict(list)
        for path, parts in self.owners.items():
            for index, part in enumerate(parts):
                consumers[(part["pack"], part["offset"])].append((path, index))
        values, pending, remaining = {}, {}, {}
        for checksum, members in self.members.items():
            data = self._verified_pack(checksum)
            for offset, part in members.items():
                raw = self._decode_part(part, data[offset:offset + part["length"]])
                for path, index in consumers.pop((checksum, offset)):
                    count = len(self.owners[path])
                    if count == 1:
                        values[path] = decode_json(raw)
                        continue
                    if path not in pending:
                        pending[path] = [None] * count
                        remaining[path] = count
                    pending[path][index] = raw
                    remaining[path] -= 1
                    if remaining[path] == 0:
                        values[path] = decode_json(b"".join(pending.pop(path)))
                        del remaining[path]
            del data, raw
        document = self._resolve((), True, materialized=values)
        if pending or values or consumers:
            raise ValueError("Incomplete saved report evidence traversal")
        if (self.method_positions != {group["id"]: i for i, group in enumerate(document["plots"].get("method_groups", []))}
                or self.by_subject != figures_by_subject(document["plots"]["figures"])
                or self.index != _evidence_index(document)):
            raise ValueError("Saved report catalog differs from its evidence owners")
        return document

    def release(self):
        """Release one figure's materialized values; keep the bounded metadata cache."""
        self.loaded.clear()

    def _decode_part(self, part, data):
        size = part["bytes"]
        if part["encoding"] == "gzip":
            try:
                with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
                    data = stream.read(size + 1)
            except (OSError, EOFError) as error:
                raise ValueError("Invalid compressed report evidence block") from error
        if len(data) != size:
            raise ValueError("Saved report evidence block has different decoded length")
        return data

    def _resolve(self, path, descendants, *, exact=False, materialized=None):
        for depth in range(len(path), len(path) - 1 if exact else -1, -1):
            prefix = path[:depth]
            try:
                record = self.pages.lookup(key("value", *prefix)) if self.selective else self.records[prefix]
                kind, payload, has_children = _catalog_value(record)
                break
            except KeyError:
                continue
        else:
            raise ValueError("Missing saved report index root")
        if kind == "parts":
            if self.selective:
                for part in payload:
                    self._validate_part(part)
            if materialized is not None:
                value = materialized.pop(prefix)
            else:
                raw = bytearray()
                for part in payload:
                    raw.extend(self._decode_part(part, self._read_part(part)))
                value = decode_json(raw)
        elif kind == "inline":
            value = deepcopy(payload)
        else:
            raise ValueError("Invalid saved report catalog owner")
        value = _slot(value, path[depth:])
        if has_children and descendants:
            children = self.pages.lookup(key("children", *prefix)) if self.selective else self.children[prefix]
            for suffix in children:
                if not isinstance(suffix, (tuple, list)) or not suffix or any(type(step) not in (int, str) for step in suffix):
                    raise ValueError("Invalid saved report child location")
                child = (*prefix, *suffix)
                if child[:len(path)] == path:
                    relative = child[len(path):]
                    parent = _slot(value, relative[:-1])
                    if _slot(parent, relative[-1:]) is not None:
                        raise ValueError("Saved report index overwrites an inline owner")
                    parent[relative[-1]] = self._resolve(child, True, exact=True, materialized=materialized)
        return value

    def get(self, path, *, descendants=True):
        if not path and descendants and not self.selective:
            return self._load_all()
        request = (path, descendants)
        if request not in self.loaded:
            self.loaded[request] = self._resolve(path, descendants)
        return self.loaded[request]
