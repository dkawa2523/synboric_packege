"""Address candidate states and observation arrays in a single frozen Study."""

import hashlib
import json
import re
from collections.abc import Mapping
from contextlib import contextmanager
from io import BytesIO
from math import prod
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import numpy as np

from ..data import decode_json, write_json
from ..hypothesis_storage import (
    MAX_HYPOTHESIS_BYTES, _shared, checked_context_digest, pack_hypotheses,
    resolve_hypothesis_entry, validate_hypothesis,
)


STUDY_SCHEMA = 16
ARCHIVE = "evidence.zip"
_METADATA = ("request.json", "resolved.json")
_CANDIDATE_ARRAY = re.compile(r"c(\d+)_(.+)")


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _json(data):
    return decode_json(data.decode("utf-8"))


class _HashStream:
    def __init__(self, stream):
        self.stream = stream
        self.hash = hashlib.sha256()

    def read(self, length=-1):
        data = self.stream.read(length)
        self.hash.update(data)
        return data

    def write(self, data):
        self.hash.update(data)
        return self.stream.write(data)


def write_study_evidence(directory, records, rows, arrays):
    """Publish independently compressed members inside the existing atomic Study."""
    if len(records) != len(rows) or len({record["id"] for record in records}) != len(records):
        raise ValueError("Study requires unique aligned evidence and numerical rows")
    pool = pack_hypotheses(records)
    subjects, array_index = [], {}
    with ZipFile(directory / ARCHIVE, "w", compression=ZIP_DEFLATED) as archive:
        for i, context in enumerate(pool["contexts"]):
            data = _json_bytes(context)
            if len(data) > MAX_HYPOTHESIS_BYTES:
                raise ValueError("Shared Study context exceeds its reader limit")
            archive.writestr(f"context/{i}.json", data)
        for i, (record, entry, row) in enumerate(zip(records, pool["records"], rows, strict=True)):
            if row["id"] != record["id"]:
                raise ValueError("Study candidate and numerical row identities differ")
            state, numerical = _json_bytes(entry), _json_bytes(row)
            if max(len(state), len(numerical)) > MAX_HYPOTHESIS_BYTES:
                raise ValueError("Study subject evidence exceeds its reader limit")
            archive.writestr(f"subject/{i}/record.json", state)
            archive.writestr(f"subject/{i}/row.json", numerical)
            subjects.append({"id": record["id"], "context": entry["context"],
                             "record": _hash(state), "row": _hash(numerical)})
        for i, (name, value) in enumerate(arrays.items()):
            with archive.open(f"array/{i}.npy", "w", force_zip64=True) as stream:
                hashed = _HashStream(stream)
                np.lib.format.write_array(hashed, np.asarray(value), allow_pickle=False)
            array_index[name] = {"index": i, "sha256": hashed.hash.hexdigest()}
    with (directory / ARCHIVE).open("rb") as stream:
        archive_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(directory / "study.json", {
        "schema_version": STUDY_SCHEMA,
        "files": {name: _hash((directory / name).read_bytes()) for name in _METADATA},
        "archive_sha256": archive_sha,
        "subjects": subjects,
        "contexts": pool["context_sha256s"],
        "arrays": array_index,
    }, indent=None)


class _Arrays(Mapping):
    def __init__(self, archive, index, subjects):
        self._archive = archive
        self._loaded = {}
        self._entries = {}
        available = {source: local for local, source in enumerate(subjects)}
        for name, entry in index.items():
            match = _CANDIDATE_ARRAY.fullmatch(name)
            if match:
                source = int(match[1])
                if source not in available:
                    continue
                name = f"c{available[source]}_{match[2]}"
            self._entries[name] = entry

    def __getitem__(self, name):
        if name not in self._loaded:
            entry = self._entries[name]
            data = BytesIO()
            with self._archive.open(f"array/{entry['index']}.npy") as stream:
                hashed = _HashStream(stream)
                while chunk := hashed.read(1 << 20):
                    data.write(chunk)
            if hashed.hash.hexdigest() != entry["sha256"]:
                raise ValueError(f"Study numerical evidence changed: {name}")
            # An unverified header must never determine an allocation.
            data.seek(0)
            version = np.lib.format.read_magic(data)
            shape, fortran, dtype = np.lib.format._read_array_header(data, version)
            count, offset, buffer = prod(shape), data.tell(), data.getbuffer()
            if dtype.hasobject or any(width < 0 for width in shape) or count * dtype.itemsize != buffer.nbytes - offset:
                raise ValueError(f"Invalid Study numerical array shape or dtype: {name}")
            order = "F" if fortran else "C"
            self._loaded[name] = np.ndarray(shape, dtype=dtype, buffer=buffer, offset=offset, order=order)
        return self._loaded[name]

    def __contains__(self, name):
        return name in self._entries

    def __iter__(self):
        return iter(self._entries)

    def __len__(self):
        return len(self._entries)


def _manifest(data):
    def checksum(value):
        return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None

    manifest = _json(data)
    if (not isinstance(manifest, dict)
            or set(manifest) != {"schema_version", "files", "archive_sha256", "subjects", "contexts", "arrays"}
            or manifest["schema_version"] != STUDY_SCHEMA
            or not isinstance(manifest["files"], dict) or set(manifest["files"]) != set(_METADATA)
            or not all(checksum(value) for value in manifest["files"].values())
            or not checksum(manifest["archive_sha256"])
            or not isinstance(manifest["subjects"], list)
            or not isinstance(manifest["contexts"], list) or not all(map(checksum, manifest["contexts"]))
            or not isinstance(manifest["arrays"], dict)):
        raise ValueError("Unsupported Study evidence index")
    ids, context_indices, array_indices = set(), set(), set()
    for entry in manifest["subjects"]:
        if (not isinstance(entry, dict) or set(entry) != {"id", "context", "record", "row"}
                or not isinstance(entry["id"], str) or not entry["id"] or entry["id"] in ids
                or type(entry["context"]) is not int or not 0 <= entry["context"] < len(manifest["contexts"])
                or not checksum(entry["record"]) or not checksum(entry["row"])):
            raise ValueError("Invalid Study subject index")
        ids.add(entry["id"])
        context_indices.add(entry["context"])
    if context_indices != set(range(len(manifest["contexts"]))):
        raise ValueError("Unreferenced Study context")
    for entry in manifest["arrays"].values():
        if (not isinstance(entry, dict) or set(entry) != {"index", "sha256"}
                or type(entry["index"]) is not int or entry["index"] in array_indices
                or not checksum(entry["sha256"])):
            raise ValueError("Invalid Study numerical array index")
        array_indices.add(entry["index"])
    if array_indices != set(range(len(manifest["arrays"]))):
        raise ValueError("Invalid Study numerical array indices")
    return manifest


def _member(archive, name, checksum):
    if archive.getinfo(name).file_size > MAX_HYPOTHESIS_BYTES:
        raise ValueError(f"Study evidence exceeds its byte limit: {name}")
    content = archive.read(name)
    if _hash(content) != checksum:
        raise ValueError(f"Study evidence changed: {name}")
    return _json(content)


@contextmanager
def open_study_archive(directory, *, subjects=None, numerical_rows=True, complete=True):
    manifest_bytes = (directory / "study.json").read_bytes()
    manifest = _manifest(manifest_bytes)
    for name in _METADATA:
        data = (directory / name).read_bytes()
        if _hash(data) != manifest["files"][name]:
            raise ValueError(f"Study evidence changed: {name}")
    context = _json(data)
    catalog = [row["id"] for row in manifest["subjects"]]
    if subjects is not None and not subjects <= set(catalog):
        raise ValueError("Evaluation subject is absent from the frozen Study")
    positions = [index for index, identifier in enumerate(catalog) if subjects is None or identifier in subjects]
    contexts = {}
    with (directory / ARCHIVE).open("rb") as stream:
        if complete:
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["archive_sha256"]:
                raise ValueError("Study evidence changed: " + ARCHIVE)
            stream.seek(0)
        try:
            with ZipFile(stream, "r") as archive:
                inventory = archive.namelist()
                expected = {f"context/{i}.json" for i in range(len(manifest["contexts"]))}
                expected.update(f"subject/{i}/{part}.json" for i in range(len(catalog)) for part in ("record", "row"))
                expected.update(f"array/{i}.npy" for i in range(len(manifest["arrays"])))
                if set(inventory) != expected or len(inventory) != len(expected):
                    raise ValueError("Study archive inventory differs from its index")

                def shared(index):
                    if index not in contexts:
                        checksum = manifest["contexts"][index]
                        context = _member(archive, f"context/{index}.json", checksum)
                        checked_context_digest(context, checksum)
                        contexts[index] = _shared(context, {}), checksum
                    return contexts[index]

                records, rows = [], []
                for index in positions:
                    item = manifest["subjects"][index]
                    entry = _member(archive, f"subject/{index}/record.json", item["record"])
                    if entry.get("context") != item["context"]:
                        raise ValueError("Study subject context differs from its index")
                    record, _ = resolve_hypothesis_entry(entry, shared)
                    if record["id"] != catalog[index]:
                        raise ValueError("Study subject identity differs from its index")
                    validate_hypothesis(record)
                    records.append(record)
                    if numerical_rows:
                        row = _member(archive, f"subject/{index}/row.json", item["row"])
                        if row["id"] != catalog[index]:
                            raise ValueError("Study numerical row identity differs from its index")
                        rows.append(row)
                yield context, records, rows, _Arrays(archive, manifest["arrays"], positions), catalog, _hash(manifest_bytes)
        except BadZipFile as error:
            raise ValueError("Study archive is damaged: " + str(error)) from error
