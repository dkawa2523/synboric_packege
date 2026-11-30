"""A report index and its bounded, content-addressed scientific evidence."""

import gzip
import hashlib
import io
import json
import re
from collections import defaultdict
from pathlib import Path

from .data import decode_json, read_json, write_json

REPORT_NAME = "metadata/report.json"
INDEX_NAME = "metadata/output_index.json"
EVIDENCE_DIRECTORY = "metadata/evidence/"
REPORT_INDEX_BYTES = 100_000_000
REPORT_BLOCK_BYTES = 4_000_000
INLINE_BYTES = 256_000
OUTPUT_LAYOUT = 19
TABLE_GROUPS = ("sections", "requests")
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


def _write_blocks(directory, value, *, inline_bytes, file_hashes):
    """Encode large owners once in parts; small values stay in the index."""
    def save(content):
        compressed = gzip.compress(content, compresslevel=3, mtime=0)
        stored, encoding = (compressed, "gzip") if len(compressed) < len(content) else (content, "raw")
        sha256 = hashlib.sha256(stored).hexdigest()
        name = _block_name(sha256)
        if name not in file_hashes:
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(stored)
            file_hashes[name] = sha256
        return {"sha256": sha256, "bytes": len(content), "encoding": encoding}

    encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    parts, buffer = [], bytearray()
    for token in encoder.iterencode(value):
        data = memoryview(token.encode("utf-8"))
        while data:
            if len(buffer) == REPORT_BLOCK_BYTES:
                parts.append(save(buffer))
                buffer.clear()
            take = min(REPORT_BLOCK_BYTES - len(buffer), len(data))
            buffer.extend(data[:take])
            data = data[take:]
    if parts or len(buffer) >= inline_bytes:
        parts.append(save(buffer))
    return parts


def write_report_document(directory, packed, *, file_hashes=None):
    """Keep table rows and attachments addressable in the canonical projection."""
    document = dict(packed)
    file_hashes = {} if file_hashes is None else file_hashes
    owners = []
    copied = {()}

    def spill(path, *, inline_bytes=INLINE_BYTES):
        value = _slot(document, path)
        if not isinstance(value, (dict, list, str)) or not (
                parts := _write_blocks(directory, value, inline_bytes=inline_bytes, file_hashes=file_hashes)):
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
        spill(path, inline_bytes=small_owner)

    # Keep individually addressable records, tables and display rows out of
    # collective payloads. Small items can live in the hashed descriptor.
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
        spill(("plots", "models", identifier), inline_bytes=small_owner)
    for field in packed["plots"]:
        if field not in {"figures", "models"}:
            spill(("plots", field))
    for i, attachment in enumerate(packed.get("attachments", [])):
        if "result" in attachment:
            spill(("attachments", i, "result"))
    for name in ("contexts", "records"):
        for i in range(len(packed.get("hypotheses", {}).get(name, []))):
            spill(("hypotheses", name, i), inline_bytes=small_owner)
    for name in ("sources", "shared_table_values"):
        for i in range(len(packed.get(name, []))):
            spill((name, i), inline_bytes=small_owner)
    addressable = {"subjects", "sections", "requests", "equation_display", "hypotheses", "sources",
                   "shared_table_values", "plots", "attachments"}
    for key in packed:
        if key not in addressable:
            spill((key,))
    document["evidence_blocks"] = sorted(owners, key=lambda owner: len(owner["path"]))
    document["evidence_index"] = _evidence_index(packed)
    return write_json(directory / REPORT_NAME, document, indent=None, max_bytes=REPORT_INDEX_BYTES)


def report_entry_limit(name):
    if name in {REPORT_NAME, INDEX_NAME}:
        return REPORT_INDEX_BYTES
    return REPORT_BLOCK_BYTES if name.startswith(EVIDENCE_DIRECTORY) else None


def _read_entry(directory, files, name, limit):
    path = directory / name
    if path.is_symlink() or not path.resolve().is_relative_to(directory) or name not in files or not path.is_file():
        raise ValueError(f"Saved report entry missing or outside publication: {name}")
    if path.stat().st_size > limit:
        raise ValueError(f"Saved report entry exceeds its byte bound: {name}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != files[name]:
        raise ValueError(f"Saved report artifact changed: {name}")
    return data


def _report_inventory(output):
    output = Path(output)
    directory = (output.parent.parent if output.name == "report.json" and not output.is_dir() else output).resolve()
    manifest_path = directory / "result_manifest.json"
    if manifest_path.exists() or manifest_path.is_symlink():
        from .portable_results import _read_manifest, _result_output_index

        manifest = _read_manifest(directory)
        return directory, _result_output_index(directory, manifest), manifest
    index = directory / INDEX_NAME
    if index.is_symlink() or not index.resolve().is_relative_to(directory) or index.stat().st_size > REPORT_INDEX_BYTES:
        raise ValueError("Saved output inventory is outside its publication boundary")
    return directory, read_json(index), None


def read_report_document(output, *, path=()):
    """Read a packed report or one logical path, verifying the blocks it uses."""
    directory, inventory, manifest = _report_inventory(output)
    return _read_report_document(directory, inventory, tuple(path), manifest=manifest)


def _read_report_document(directory, inventory, path=(), *, manifest=None):
    return ReportDocument(directory, inventory, manifest).get(path)


class ReportDocument:
    """Verify the descriptor once and open each referenced evidence owner on demand."""

    def __init__(self, directory, inventory, manifest):
        self.directory = directory
        if (not isinstance(inventory, dict) or inventory.get("layout_version") != OUTPUT_LAYOUT
                or not isinstance(inventory.get("files"), dict)):
            raise ValueError("Saved output index does not identify its current report")
        self.files = inventory["files"]
        self.document = decode_json(_read_entry(directory, self.files, REPORT_NAME, REPORT_INDEX_BYTES))
        if not isinstance(self.document, dict):
            raise ValueError("Invalid saved report index")
        if manifest is not None:
            from .portable_results import _verify_report_identity

            _verify_report_identity(self.document, manifest)
        self.index = self.document.pop("evidence_index", None)
        if (not isinstance(self.index, dict) or set(self.index) != set(EVIDENCE_GROUPS)
                or any(not isinstance(entries, dict) for entries in self.index.values())):
            raise ValueError("Invalid saved evidence index")
        self.owners = self._owners(self.document.pop("evidence_blocks", None))
        self.children = defaultdict(list)
        for path in self.owners:
            for depth in range(len(path)):
                self.children[path[:depth]].append(path)

    def _owners(self, entries):
        if not isinstance(entries, list):
            raise ValueError("Saved report has no evidence block inventory")
        previous_depth, owners, names = 0, {}, set()
        for owner in entries:
            if not isinstance(owner, dict) or set(owner) != {"path", "parts"} or not isinstance(owner["path"], list):
                raise ValueError("Invalid saved report evidence owner")
            path = tuple(owner["path"])
            parts = owner["parts"]
            if (not path or any(type(step) not in {str, int} or (type(step) is int and step < 0) for step in path)
                    or path in owners or len(path) < previous_depth or not isinstance(parts, list) or not parts):
                raise ValueError("Invalid saved report evidence owner")
            owners[path] = parts
            previous_depth = len(path)
            for part in parts:
                if not isinstance(part, dict) or set(part) != {"sha256", "bytes", "encoding"}:
                    raise ValueError("Invalid saved report evidence block")
                sha256, size, encoding = part["sha256"], part["bytes"], part["encoding"]
                if (not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256)
                        or type(size) is not int or not 0 < size <= REPORT_BLOCK_BYTES or encoding not in {"raw", "gzip"}):
                    raise ValueError("Invalid saved report evidence block")
                name = _block_name(sha256)
                names.add(name)
                if self.files.get(name) != sha256:
                    raise ValueError(f"Saved report evidence is missing its inventory reference: {name}")
        if names != {name for name in self.files if name.startswith(EVIDENCE_DIRECTORY)}:
            raise ValueError("Saved report evidence block inventory has unreferenced entries")
        return owners

    def _load(self, path):
        parts = self.owners.get(path)
        if parts is None:
            return
        payload = bytearray()
        for part in parts:
            name, size = _block_name(part["sha256"]), part["bytes"]
            data = _read_entry(self.directory, self.files, name, REPORT_BLOCK_BYTES)
            if part["encoding"] == "gzip":
                try:
                    with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
                        data = stream.read(size + 1)
                except (OSError, EOFError) as error:
                    raise ValueError(f"Invalid compressed report evidence block: {name}") from error
            if len(data) != size:
                raise ValueError(f"Saved report evidence block has different decoded length: {name}")
            payload.extend(data)
        parent = _slot(self.document, path[:-1])
        if _slot(parent, path[-1:]) is not None:
            raise ValueError("Saved evidence block overwrites an inline owner")
        parent[path[-1]] = decode_json(payload)
        del self.owners[path]

    def get(self, path, *, descendants=True):
        for depth in range(1, len(path) + 1):
            self._load(path[:depth])
        if descendants:
            for child in self.children.get(path, ()):
                self._load(child)
        if not path and self.index != _evidence_index(self.document):
            raise ValueError("Saved report index differs from its evidence owners")
        return _slot(self.document, path)
